//! Coarse-to-fine progressive resolution training for `PhotoTrainer`.
//!
//! Renders early geometry-formation steps at lower resolution (e.g. `0.5×` ->
//! `0.75×` -> `1.0×`), scales pinhole/OpenCV camera intrinsics `(fx, fy, cx, cy)`
//! proportionally with zero half-pixel shift, and caches area-averaged packed
//! target images per active stage with bounded host memory.
use crate::live::Error;
use burn::tensor::{Device, Int, Tensor, TensorData};
use glam::{DVec2, UVec2};
use pensieve_gpu::{Allocation, AllocationKind, Gpu};
use pensieve_io::dataset::View;
use pensieve_scene::camera::{Camera, Intrinsics};
use std::collections::{HashMap, VecDeque};

/// Default coarse-stage edge scale (`0.5×` edge = `0.25×` pixels).
pub const DEFAULT_COARSE_SCALE: f32 = 0.5;

/// Default medium-stage edge scale (`0.75×` edge = `0.5625×` pixels).
pub const DEFAULT_MEDIUM_SCALE: f32 = 0.75;

/// Minimum full-resolution short edge required before progressive downsampling
/// activates. Tiny synthetic fixtures (`< 128px`) stay at `1.0×`.
pub const MIN_PROGRESSIVE_SOURCE_EDGE: u32 = 128;

/// Hard lower bound on either scaled image edge during progressive training.
pub const MIN_PROGRESSIVE_SCALED_EDGE: u32 = 64;

/// Maximum GPU memory retained by the per-stage packed target image cache
/// (`48 MiB`, dynamically capped to at most `1/8` of the registered GPU budget).
pub(super) const DEFAULT_GPU_TARGET_CACHE_MAX_BYTES: usize = 48 * 1024 * 1024;

const MIN_PROGRESSIVE_TOTAL_STEPS: u32 = 200;
const MAX_COARSE_END_STEP: u32 = 1_200;
const MAX_MEDIUM_END_STEP: u32 = 2_400;

/// Coarse-to-fine progressive resolution schedule for `PhotoTrainer`.
///
/// The active resolution stage at step `k + 1` is a pure function of
/// `completed_steps = k` and this config, preserving bit-exact `N+M` resume
/// across stage transitions without adding volatile runtime state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProgressiveResolutionConfig {
    /// Enable multi-stage progressive resolution training.
    pub enabled: bool,
    /// Edge scale factor for `completed_steps < coarse_end_step`.
    pub coarse_scale: f32,
    /// Exclusive completed-step boundary ending the coarse stage.
    pub coarse_end_step: u32,
    /// Edge scale factor for `coarse_end_step <= completed_steps < medium_end_step`.
    pub medium_scale: f32,
    /// Exclusive completed-step boundary ending the medium stage (`>= medium_end_step`
    /// always trains at full `1.0×` target resolution).
    pub medium_end_step: u32,
    /// Views whose shorter full-resolution edge is smaller than this remain at `1.0×`.
    pub min_source_edge: u32,
    /// Minimum scaled edge length when downsampling is active.
    pub min_scaled_edge: u32,
}

impl Default for ProgressiveResolutionConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl ProgressiveResolutionConfig {
    /// Always render and supervise at full `1.0×` target resolution.
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            coarse_scale: 1.0,
            coarse_end_step: 0,
            medium_scale: 1.0,
            medium_end_step: 0,
            min_source_edge: MIN_PROGRESSIVE_SOURCE_EDGE,
            min_scaled_edge: MIN_PROGRESSIVE_SCALED_EDGE,
        }
    }

    /// Adapt a 3-stage coarse-to-fine schedule (`0.5×` -> `0.75×` -> `1.0×`) to
    /// a job's total step budget:
    ///
    /// - `< 200` steps: disabled (`1.0×` throughout for short smoke/unit runs).
    /// - `1,000` steps (Fast): `0..200` at `0.5×`, `200..350` at `0.75×`,
    ///   `350..1,000` (65%) at `1.0×` (step-400 opacity reset & SH2/SH3 at `1.0×`).
    /// - `3,000` steps (Balanced): `0..600` at `0.5×`, `600..1,050` at `0.75×`,
    ///   `1,050..3,000` (65%) at `1.0×` (all SH2/SH3 refinement at `1.0×`).
    /// - `7,000+` steps (Quality): `0..1,200` at `0.5×`, `1,200..2,400` at `0.75×`,
    ///   `2,400..` (>=65.7%) at `1.0×` (step-3000 opacity reset & full SH3 at `1.0×`).
    pub const fn for_total_steps(total_steps: u32) -> Self {
        if total_steps < MIN_PROGRESSIVE_TOTAL_STEPS {
            return Self::disabled();
        }
        let raw_coarse = total_steps / 5;
        let coarse_end_step = if raw_coarse > MAX_COARSE_END_STEP {
            MAX_COARSE_END_STEP
        } else {
            raw_coarse
        };
        let raw_medium = total_steps.saturating_mul(7) / 20;
        let medium_end_step = if raw_medium > MAX_MEDIUM_END_STEP {
            MAX_MEDIUM_END_STEP
        } else {
            raw_medium
        };
        Self {
            enabled: true,
            coarse_scale: DEFAULT_COARSE_SCALE,
            coarse_end_step,
            medium_scale: DEFAULT_MEDIUM_SCALE,
            medium_end_step,
            min_source_edge: MIN_PROGRESSIVE_SOURCE_EDGE,
            min_scaled_edge: MIN_PROGRESSIVE_SCALED_EDGE,
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !self.enabled {
            return Ok(());
        }
        if !self.coarse_scale.is_finite() || self.coarse_scale <= 0.0 || self.coarse_scale > 1.0 {
            return Err("coarse_scale must be finite in (0, 1]".into());
        }
        if !self.medium_scale.is_finite() || self.medium_scale <= 0.0 || self.medium_scale > 1.0 {
            return Err("medium_scale must be finite in (0, 1]".into());
        }
        if self.coarse_scale > self.medium_scale {
            return Err("coarse_scale must not exceed medium_scale".into());
        }
        if self.coarse_end_step > self.medium_end_step {
            return Err("coarse_end_step must not exceed medium_end_step".into());
        }
        if self.min_scaled_edge < super::MIN_SSIM_SIDE {
            return Err("min_scaled_edge must be at least MIN_SSIM_SIDE".into());
        }
        if self.min_source_edge < self.min_scaled_edge {
            return Err("min_source_edge must be at least min_scaled_edge".into());
        }
        Ok(())
    }

    /// Active downsampled stage `(stage_id, scale)` for `completed_steps`, or
    /// `None` when training at full `1.0×` resolution.
    pub fn stage_for_step(&self, completed_steps: u32) -> Option<(u8, f32)> {
        if !self.enabled {
            return None;
        }
        if completed_steps < self.coarse_end_step && self.coarse_scale < 1.0 {
            Some((0, self.coarse_scale))
        } else if completed_steps < self.medium_end_step && self.medium_scale < 1.0 {
            Some((1, self.medium_scale))
        } else {
            None
        }
    }

    /// Active nominal edge scale factor (`(0, 1]`) for `completed_steps`.
    pub fn scale_for_step(&self, completed_steps: u32) -> f32 {
        self.stage_for_step(completed_steps)
            .map_or(1.0, |(_, scale)| scale)
    }

    /// Target training raster size `(w, h)` for `completed_steps` given a view's
    /// full target resolution `full_size`.
    pub fn scaled_size_for_step(&self, completed_steps: u32, full_size: UVec2) -> UVec2 {
        if full_size.x == 0 || full_size.y == 0 {
            return full_size;
        }
        if full_size.x.min(full_size.y) < self.min_source_edge {
            return full_size;
        }
        let Some((_, scale)) = self.stage_for_step(completed_steps) else {
            return full_size;
        };
        let min_w = self.min_scaled_edge.min(full_size.x).max(1);
        let min_h = self.min_scaled_edge.min(full_size.y).max(1);
        let w =
            ((f64::from(full_size.x) * f64::from(scale)).round() as u32).clamp(min_w, full_size.x);
        let h =
            ((f64::from(full_size.y) * f64::from(scale)).round() as u32).clamp(min_h, full_size.y);
        UVec2::new(w, h)
    }
}

/// Scale a scene camera's intrinsics `(fx, fy, cx, cy)` proportionally from
/// `scene.intrinsics.size()` to `target_size`.
///
/// In corner-origin pixel coordinates where pixel `(i, j)` covers
/// `[i, i+1] × [j, j+1]` with center `(i + 0.5, j + 0.5)`, scaling both focal
/// length and principal point by `(w' / W, h' / H)` preserves the exact
/// normalized image-plane projection `(u' / w', v' / h') == (u / W, v / H)`
/// with zero 0.5px phase offset, while keeping normalized-coordinate lens
/// distortion parameters unchanged.
pub fn scale_camera_for_size(scene: Camera, target_size: UVec2) -> Result<Camera, Error> {
    let full = scene.intrinsics.size();
    if target_size == full {
        return Ok(scene);
    }
    if target_size.x == 0 || target_size.y == 0 {
        return Err("target camera size must be non-zero".into());
    }
    let scale = DVec2::new(
        f64::from(target_size.x) / f64::from(full.x),
        f64::from(target_size.y) / f64::from(full.y),
    );
    let intrinsics = Intrinsics::new(
        target_size,
        scene.intrinsics.focal() * scale,
        scene.intrinsics.center() * scale,
        scene.intrinsics.distortion(),
    )?;
    Ok(Camera {
        intrinsics,
        pose: scene.pose,
        clip: scene.clip,
    })
}

struct AxisFilter {
    spans: Vec<(usize, usize)>,
    weights: Vec<f32>,
}

impl AxisFilter {
    fn build(src_len: usize, dst_len: usize) -> Self {
        let mut spans = Vec::with_capacity(dst_len);
        let mut weights = Vec::new();
        let ratio = src_len as f64 / dst_len as f64;
        for d in 0..dst_len {
            let start = d as f64 * ratio;
            let end = (d + 1) as f64 * ratio;
            let i_start = start.floor() as usize;
            let i_end = (end.ceil() as usize).min(src_len).max(i_start + 1);
            let w_offset = weights.len();
            let mut sum = 0.0_f64;
            for i in i_start..i_end {
                let lo = start.max(i as f64);
                let hi = end.min((i + 1) as f64);
                let overlap = (hi - lo).max(0.0);
                sum += overlap;
                weights.push(overlap as f32);
            }
            if sum > 0.0 {
                let inv = (1.0 / sum) as f32;
                for w in &mut weights[w_offset..] {
                    *w *= inv;
                }
            }
            spans.push((i_start, i_end));
        }
        Self { spans, weights }
    }
}

/// Exact separable continuous-domain area-averaging (box) downsampler from RGB8
/// `[src_h, src_w, 3]` into packed RGBA8 `i32` (`[r, g, b, 255]` little-endian)
/// `[dst_h, dst_w]`.
///
/// Destination pixel `(x, y)` integrates the exact continuous source rectangle
/// `[x * W / w', (x + 1) * W / w'] × [y * H / h', (y + 1) * H / h']`, matching
/// [`scale_camera_for_size`] with zero 0.5px shift.
pub(super) fn downsample_rgb_area_packed(
    rgb: &[u8],
    src_size: UVec2,
    dst_size: UVec2,
) -> Result<Vec<i32>, Error> {
    let src_w = src_size.x as usize;
    let src_h = src_size.y as usize;
    let dst_w = dst_size.x as usize;
    let dst_h = dst_size.y as usize;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err("empty image dimensions".into());
    }
    if dst_w > src_w || dst_h > src_h {
        return Err("area downsampler requires dst_size <= src_size".into());
    }
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|px| px.checked_mul(3))
        .ok_or("source image dimensions overflow")?;
    if rgb.len() != expected {
        return Err("invalid RGB buffer length for downsampling".into());
    }

    if dst_w == src_w && dst_h == src_h {
        return Ok(rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[r, g, b]| i32::from_le_bytes([r, g, b, 255]))
            .collect());
    }

    let x_filter = AxisFilter::build(src_w, dst_w);
    let y_filter = AxisFilter::build(src_h, dst_h);

    // Pass 1: horizontal area average (`src_h × src_w` -> `src_h × dst_w`).
    let mut horiz = vec![0.0_f32; src_h * dst_w * 3];
    for sy in 0..src_h {
        let src_row = &rgb[sy * src_w * 3..(sy + 1) * src_w * 3];
        let dst_row = &mut horiz[sy * dst_w * 3..(sy + 1) * dst_w * 3];
        let mut w_cursor = 0usize;
        for (dx, &(x0, x1)) in x_filter.spans.iter().enumerate() {
            let mut r = 0.0_f32;
            let mut g = 0.0_f32;
            let mut b = 0.0_f32;
            for sx in x0..x1 {
                let w = x_filter.weights[w_cursor];
                w_cursor += 1;
                let base = sx * 3;
                r += f32::from(src_row[base]) * w;
                g += f32::from(src_row[base + 1]) * w;
                b += f32::from(src_row[base + 2]) * w;
            }
            let out = dx * 3;
            dst_row[out] = r;
            dst_row[out + 1] = g;
            dst_row[out + 2] = b;
        }
    }

    // Pass 2: vertical area average (`src_h × dst_w` -> `dst_h × dst_w` packed).
    let mut packed = Vec::with_capacity(dst_w * dst_h);
    let mut vy_cursor = 0usize;
    let mut row_acc = vec![0.0_f32; dst_w * 3];
    for &(y0, y1) in &y_filter.spans {
        row_acc.fill(0.0);
        for sy in y0..y1 {
            let w = y_filter.weights[vy_cursor];
            vy_cursor += 1;
            let src_row = &horiz[sy * dst_w * 3..(sy + 1) * dst_w * 3];
            for (acc, &val) in row_acc.iter_mut().zip(src_row.iter()) {
                *acc += val * w;
            }
        }
        for rgb_f in row_acc.as_chunks::<3>().0 {
            let r = rgb_f[0].clamp(0.0, 255.0).round() as u8;
            let g = rgb_f[1].clamp(0.0, 255.0).round() as u8;
            let b = rgb_f[2].clamp(0.0, 255.0).round() as u8;
            packed.push(i32::from_le_bytes([r, g, b, 255]));
        }
    }
    Ok(packed)
}

/// Active resolution stage key used to scope `GpuTargetCache` lifetime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TargetStage {
    Downsampled(u8),
    Full,
}

struct CachedGpuTarget {
    tensor: Tensor<2, Int>,
    bytes: usize,
    _charge: Option<Allocation>,
}

/// Bounded, `AllocationLedger`-accounted per-stage GPU cache of packed RGBA8
/// target images (`Tensor<2, Int>`, `[h, w]`).
///
/// Eliminates redundant per-step disk decode, CPU area downsampling/packing,
/// and Host->GPU uploads across both progressive downsampled stages (`0.5×`,
/// `0.75×`) and full-resolution training (`1.0×`). Clears automatically on
/// every resolution stage transition, config change, pause lock, memory
/// pressure fallback, or trainer drop so zero GPU bytes linger.
pub(super) struct GpuTargetCache {
    active_stage: Option<TargetStage>,
    max_bytes: usize,
    used_bytes: usize,
    hits: u64,
    misses: u64,
    entries: HashMap<(u64, u32, u32), CachedGpuTarget>,
    order: VecDeque<(u64, u32, u32)>,
}

impl Default for GpuTargetCache {
    fn default() -> Self {
        Self::new(DEFAULT_GPU_TARGET_CACHE_MAX_BYTES)
    }
}

impl GpuTargetCache {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            active_stage: None,
            max_bytes,
            used_bytes: 0,
            hits: 0,
            misses: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.active_stage = None;
        self.used_bytes = 0;
        self.entries.clear();
        self.order.clear();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    pub(super) fn active_stage(&self) -> Option<TargetStage> {
        self.active_stage
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(super) fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[cfg(test)]
    pub(super) fn hits(&self) -> u64 {
        self.hits
    }

    #[cfg(test)]
    pub(super) fn misses(&self) -> u64 {
        self.misses
    }

    #[cfg(test)]
    pub(super) fn contains_size(&self, w: u32, h: u32) -> bool {
        self.entries.keys().any(|&(_, ew, eh)| ew == w && eh == h)
    }

    fn effective_cap_bytes(&self) -> usize {
        match Gpu::global_ledger() {
            Some(ledger) => {
                let budget_cap = usize::try_from(ledger.budget().bytes() / 8).unwrap_or(usize::MAX);
                self.max_bytes.min(budget_cap)
            }
            None => self.max_bytes,
        }
    }

    pub(super) fn get_or_upload(
        &mut self,
        stage: TargetStage,
        view: &View,
        full_size: UVec2,
        target_size: UVec2,
        device: &Device,
    ) -> Result<Tensor<2, Int>, Error> {
        if self.active_stage != Some(stage) {
            self.clear();
            self.active_stage = Some(stage);
        }
        let key = (view.id().0, target_size.x, target_size.y);
        if let Some(cached) = self.entries.get(&key) {
            self.hits = self.hits.saturating_add(1);
            return Ok(cached.tensor.clone());
        }
        self.misses = self.misses.saturating_add(1);

        let rgb = view.decode()?.into_rgb8();
        if rgb.width() != full_size.x || rgb.height() != full_size.y {
            return Err("decoded view dimensions do not match camera".into());
        }
        let packed = if target_size == full_size {
            let raw = rgb.into_raw();
            let w = full_size.x as usize;
            let h = full_size.y as usize;
            if raw.len() != w * h * 3 {
                return Err("invalid decoded RGB buffer size".into());
            }
            raw.as_chunks::<3>()
                .0
                .iter()
                .map(|&[r, g, b]| i32::from_le_bytes([r, g, b, 255]))
                .collect()
        } else {
            downsample_rgb_area_packed(&rgb.into_raw(), full_size, target_size)?
        };
        let w = target_size.x as usize;
        let h = target_size.y as usize;
        let tensor = Tensor::<2, Int>::from_data(TensorData::new(packed, [h, w]), device);
        self.try_insert(key, tensor.clone(), w.saturating_mul(h).saturating_mul(4));
        Ok(tensor)
    }

    fn try_insert(&mut self, key: (u64, u32, u32), tensor: Tensor<2, Int>, entry_bytes: usize) {
        let effective_cap = self.effective_cap_bytes();
        if entry_bytes == 0 || entry_bytes > effective_cap {
            return;
        }
        while self.used_bytes.saturating_add(entry_bytes) > effective_cap {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
            }
        }
        let charge = match Gpu::global_ledger() {
            Some(ledger) => match ledger.reserve_kind(AllocationKind::Image, entry_bytes as u64) {
                Ok(res) => Some(res.commit()),
                Err(_) => return,
            },
            None => None,
        };
        let entry = CachedGpuTarget {
            tensor,
            bytes: entry_bytes,
            _charge: charge,
        };
        if let Some(prev) = self.entries.insert(key, entry) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.bytes);
        } else {
            self.order.push_back(key);
        }
        self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DensificationConfig, RenderCamera, sh_degree_interval_for_total_steps};
    use glam::DVec3;
    use pensieve_scene::camera::{ClipPlanes, Distortion, Pose};

    #[test]
    fn progressive_schedule_adapts_cleanly_across_presets_and_short_runs() {
        // Short smoke/unit runs disable progressive downsampling completely.
        for total in [1_u32, 8, 80, 199] {
            let cfg = ProgressiveResolutionConfig::for_total_steps(total);
            cfg.validate().unwrap();
            assert!(!cfg.enabled, "expected disabled for total={total}");
            assert_eq!(cfg.scale_for_step(0), 1.0);
            assert_eq!(
                cfg.scaled_size_for_step(0, UVec2::new(512, 288)),
                UVec2::new(512, 288)
            );
        }

        // Fast (1,000 steps): 0..200 @ 0.5x, 200..350 @ 0.75x, 350..1000 @ 1.0x (65% full).
        let fast = ProgressiveResolutionConfig::for_total_steps(1_000);
        fast.validate().unwrap();
        assert_eq!(fast.coarse_end_step, 200);
        assert_eq!(fast.medium_end_step, 350);
        assert_eq!(fast.stage_for_step(0), Some((0, 0.5)));
        assert_eq!(fast.stage_for_step(199), Some((0, 0.5)));
        assert_eq!(fast.stage_for_step(200), Some((1, 0.75)));
        assert_eq!(fast.stage_for_step(349), Some((1, 0.75)));
        assert_eq!(fast.stage_for_step(350), None);
        assert_eq!(fast.stage_for_step(999), None);
        assert_eq!(
            fast.scaled_size_for_step(0, UVec2::new(512, 288)),
            UVec2::new(256, 144)
        );
        assert_eq!(
            fast.scaled_size_for_step(200, UVec2::new(512, 288)),
            UVec2::new(384, 216)
        );
        assert_eq!(
            fast.scaled_size_for_step(350, UVec2::new(512, 288)),
            UVec2::new(512, 288)
        );

        // Balanced (3,000 steps): 0..600 @ 0.5x, 600..1050 @ 0.75x, 1050..3000 @ 1.0x (65% full).
        let balanced = ProgressiveResolutionConfig::for_total_steps(3_000);
        balanced.validate().unwrap();
        assert_eq!(balanced.coarse_end_step, 600);
        assert_eq!(balanced.medium_end_step, 1_050);
        assert_eq!(balanced.stage_for_step(599), Some((0, 0.5)));
        assert_eq!(balanced.stage_for_step(600), Some((1, 0.75)));
        assert_eq!(balanced.stage_for_step(1_049), Some((1, 0.75)));
        assert_eq!(balanced.stage_for_step(1_050), None);

        // Quality (7,000 steps): 0..1200 @ 0.5x, 1200..2400 @ 0.75x, 2400..7000 @ 1.0x (65.7% full).
        let quality = ProgressiveResolutionConfig::for_total_steps(7_000);
        quality.validate().unwrap();
        assert_eq!(quality.coarse_end_step, 1_200);
        assert_eq!(quality.medium_end_step, 2_400);
        assert_eq!(quality.stage_for_step(2_399), Some((1, 0.75)));
        assert_eq!(quality.stage_for_step(2_400), None);

        // Verify coordination with opacity_reset, refine_stop, and full SH3 window
        // across all three production presets.
        for total in [1_000_u32, 3_000, 7_000] {
            let res = ProgressiveResolutionConfig::for_total_steps(total);
            let densify = DensificationConfig::for_total_steps(total);
            let sh_interval = sh_degree_interval_for_total_steps(total);
            let full_sh3_start = sh_interval * 3;
            assert!(
                res.medium_end_step <= full_sh3_start,
                "full SH3 (step {full_sh3_start}) must train at 1.0x for total={total}"
            );
            assert!(
                res.medium_end_step < densify.refine_stop,
                "must have full-res densification before refine_stop for total={total}"
            );
            assert!(
                !densify.should_reset_opacity(res.coarse_end_step)
                    && !densify.should_reset_opacity(res.medium_end_step),
                "stage boundaries should not collide with opacity_reset for total={total}"
            );
            assert!(
                total - res.medium_end_step >= (total * 65) / 100,
                "at least 65% of steps must train at 1.0x for total={total}"
            );
        }
    }

    #[test]
    fn small_image_floor_and_config_validation() {
        let cfg = ProgressiveResolutionConfig::for_total_steps(3_000);
        // Any image with min(w, h) < 128 stays strictly at 1.0x.
        for tiny in [
            UVec2::new(8, 8),
            UVec2::new(16, 16),
            UVec2::new(64, 64),
            UVec2::new(127, 256),
            UVec2::new(512, 120),
        ] {
            assert_eq!(cfg.scaled_size_for_step(0, tiny), tiny);
            assert_eq!(cfg.scaled_size_for_step(700, tiny), tiny);
        }

        // Exactly 128x128 downsamples to 64x64 (coarse) and 96x96 (medium).
        assert_eq!(
            cfg.scaled_size_for_step(0, UVec2::new(128, 128)),
            UVec2::new(64, 64)
        );
        assert_eq!(
            cfg.scaled_size_for_step(600, UVec2::new(128, 128)),
            UVec2::new(96, 96)
        );

        // Panoramic image with short edge 140 clamped safely to >= 64 even at 0.3x.
        let custom = ProgressiveResolutionConfig {
            coarse_scale: 0.3,
            ..cfg
        };
        custom.validate().unwrap();
        let clamped = custom.scaled_size_for_step(0, UVec2::new(512, 140));
        assert!(clamped.x >= MIN_PROGRESSIVE_SCALED_EDGE);
        assert!(clamped.y >= MIN_PROGRESSIVE_SCALED_EDGE);

        // Reject invalid configs.
        for bad in [
            ProgressiveResolutionConfig {
                coarse_scale: 0.0,
                ..cfg
            },
            ProgressiveResolutionConfig {
                coarse_scale: 0.8,
                medium_scale: 0.6,
                ..cfg
            },
            ProgressiveResolutionConfig {
                coarse_end_step: 800,
                medium_end_step: 600,
                ..cfg
            },
            ProgressiveResolutionConfig {
                min_scaled_edge: 8,
                ..cfg
            },
            ProgressiveResolutionConfig {
                min_source_edge: 32,
                min_scaled_edge: 64,
                ..cfg
            },
        ] {
            assert!(bad.validate().is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn scaled_camera_preserves_pixel_center_projection_and_render_roundtrip() {
        let full_size = UVec2::new(512, 288);
        let pose = Pose::from_colmap([1.0, 0.0, 0.0, 0.0], DVec3::new(0.2, -0.1, 1.5)).unwrap();
        let clip = ClipPlanes::new(0.1, 100.0).unwrap();

        for distortion in [
            Distortion::None,
            Distortion::OpenCv {
                k1: -0.04,
                k2: 0.01,
                p1: 0.001,
                p2: -0.002,
            },
        ] {
            // Deliberately asymmetric principal point and non-square focal lengths.
            let full_cam = Camera {
                intrinsics: Intrinsics::new(
                    full_size,
                    DVec2::new(418.5, 421.25),
                    DVec2::new(261.75, 139.25),
                    distortion,
                )
                .unwrap(),
                pose,
                clip,
            };

            for scaled_size in [UVec2::new(256, 144), UVec2::new(384, 216)] {
                let scaled = scale_camera_for_size(full_cam, scaled_size).unwrap();
                let sx = f64::from(scaled_size.x) / f64::from(full_size.x);
                let sy = f64::from(scaled_size.y) / f64::from(full_size.y);

                assert_eq!(scaled.intrinsics.size(), scaled_size);
                assert_eq!(scaled.intrinsics.distortion(), distortion);
                assert_eq!(scaled.pose, full_cam.pose);
                assert_eq!(scaled.clip, full_cam.clip);
                assert!(
                    (scaled.intrinsics.focal().x - full_cam.intrinsics.focal().x * sx).abs()
                        < 1e-12
                );
                assert!(
                    (scaled.intrinsics.focal().y - full_cam.intrinsics.focal().y * sy).abs()
                        < 1e-12
                );
                assert!(
                    (scaled.intrinsics.center().x - full_cam.intrinsics.center().x * sx).abs()
                        < 1e-12
                );
                assert!(
                    (scaled.intrinsics.center().y - full_cam.intrinsics.center().y * sy).abs()
                        < 1e-12
                );

                // Normalized pinhole projection and NDC alignment across sample rays.
                for (xc, yc, zc) in [(0.0, 0.0, 2.0), (0.6, -0.35, 2.5), (-0.9, 0.5, 3.0)] {
                    let u_full =
                        full_cam.intrinsics.focal().x * (xc / zc) + full_cam.intrinsics.center().x;
                    let v_full =
                        full_cam.intrinsics.focal().y * (yc / zc) + full_cam.intrinsics.center().y;
                    let u_scaled =
                        scaled.intrinsics.focal().x * (xc / zc) + scaled.intrinsics.center().x;
                    let v_scaled =
                        scaled.intrinsics.focal().y * (yc / zc) + scaled.intrinsics.center().y;

                    let ndc_full = full_cam.intrinsics.screen_ndc(DVec2::new(u_full, v_full));
                    let ndc_scaled = scaled.intrinsics.screen_ndc(DVec2::new(u_scaled, v_scaled));
                    assert!(
                        ndc_full.distance(ndc_scaled) < 1e-12,
                        "NDC shift detected: full={ndc_full:?} scaled={ndc_scaled:?}"
                    );
                }

                // RenderCamera round-trip must preserve FOV and center_uv within sub-0.01px.
                let full_rc = RenderCamera::try_from(full_cam).unwrap();
                let scaled_rc = RenderCamera::try_from(scaled).unwrap();
                assert!((full_rc.raw.fov_x - scaled_rc.raw.fov_x).abs() < 1e-12);
                assert!((full_rc.raw.fov_y - scaled_rc.raw.fov_y).abs() < 1e-12);
                assert!(full_rc.raw.center_uv.distance(scaled_rc.raw.center_uv) < 1e-6);
            }
        }
    }

    #[test]
    fn area_downsampler_is_exact_and_phase_aligned() {
        // 1. Constant RGB image remains exact at both 0.5x and 0.75x.
        let src_size = UVec2::new(16, 12);
        let constant = [42_u8, 137, 211].repeat((src_size.x * src_size.y) as usize);
        let expected_pixel = i32::from_le_bytes([42, 137, 211, 255]);
        for dst_size in [UVec2::new(8, 6), UVec2::new(12, 9)] {
            let out = downsample_rgb_area_packed(&constant, src_size, dst_size).unwrap();
            assert_eq!(out.len(), (dst_size.x * dst_size.y) as usize);
            assert!(out.iter().all(|&p| p == expected_pixel));
        }

        // 2. Symmetric vertical split edge (left half 0, right half 200) must stay
        //    strictly symmetric around image center (zero 0.5px shift).
        let w = 16usize;
        let h = 8usize;
        let mut split = vec![0_u8; w * h * 3];
        for y in 0..h {
            for x in (w / 2)..w {
                let idx = (y * w + x) * 3;
                split[idx] = 200;
                split[idx + 1] = 200;
                split[idx + 2] = 200;
            }
        }
        // At 0.5x (8x4): cols 0..4 are 0, cols 4..8 are 200.
        let half = downsample_rgb_area_packed(&split, UVec2::new(16, 8), UVec2::new(8, 4)).unwrap();
        for y in 0..4 {
            for x in 0..8 {
                let [r, _, _, a] = half[y * 8 + x].to_le_bytes();
                assert_eq!(a, 255);
                assert_eq!(r, if x < 4 { 0 } else { 200 });
            }
        }
        // At 0.75x (12x6): cols 0..6 are 0, cols 6..12 are 200 (exact midpoint 8.0 in src).
        let three_q =
            downsample_rgb_area_packed(&split, UVec2::new(16, 8), UVec2::new(12, 6)).unwrap();
        for y in 0..6 {
            for x in 0..12 {
                let [r, _, _, a] = three_q[y * 12 + x].to_le_bytes();
                assert_eq!(a, 255);
                assert_eq!(r, if x < 6 { 0 } else { 200 });
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_target_cache_clears_on_stage_change_and_enforces_byte_budget() {
        if std::env::var_os("PENSIEVE_TARGET_CACHE_UNIT_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "photo::resolution::tests::gpu_target_cache_clears_on_stage_change_and_enforces_byte_budget",
                    "--nocapture",
                ])
                .env("PENSIEVE_TARGET_CACHE_UNIT_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }
        let source =
            pollster::block_on(pensieve_gpu::Source::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = crate::BrushViewer::attach(&gpu).unwrap();
        drop(preview);

        let device = Device::from(brush.device.clone());
        let mut cache = GpuTargetCache::new(64);
        cache.active_stage = Some(TargetStage::Downsampled(0));
        let t1 = Tensor::<2, Int>::from_data(TensorData::new(vec![1_i32; 8], [2, 4]), &device);
        let t2 = Tensor::<2, Int>::from_data(TensorData::new(vec![2_i32; 8], [2, 4]), &device);
        let t3 = Tensor::<2, Int>::from_data(TensorData::new(vec![3_i32; 8], [2, 4]), &device);
        // 8 i32 = 32 bytes per entry -> capacity is 2 entries.
        cache.try_insert((1, 4, 2), t1, 32);
        cache.try_insert((2, 4, 2), t2, 32);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), 64);

        // Inserting a third entry evicts key 1 (FIFO) to stay <= 64 bytes.
        cache.try_insert((3, 4, 2), t3, 32);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), 64);
        assert!(!cache.entries.contains_key(&(1, 4, 2)));
        assert!(cache.entries.contains_key(&(2, 4, 2)));
        assert!(cache.entries.contains_key(&(3, 4, 2)));

        // Clearing releases everything immediately and returns GPU ledger to zero.
        cache.clear();
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.used_bytes(), 0);
        drop(cache);
        drop(brush);
        gpu.handles().wait(None).unwrap();
        let dev = gpu.ledger().snapshot();
        assert_eq!((dev.active, dev.reserved), (0, 0));
    }
}
