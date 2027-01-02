//! Composite `0.8 L1 + 0.2 SSIM` RGB loss (Apache-2.0 `brush-loss`, zero LPIPS)
//! and adaptive 3DGS densification (clone / split) + pruning for `PhotoTrainer`.
use crate::{
    adam::{Adam, pool},
    live::Error,
};
use brush_loss::{ImageLossConfig, image_loss};
use brush_render::Splats;
use burn::tensor::{
    Bool, Device, IndexingUpdateOp::Assign, Int, Tensor, TensorData, activation::sigmoid, s,
};
use glam::{DVec3, Quat, UVec2, Vec3};
use pensieve_gpu::{Allocation, AllocationKind, GaussianLayout, Gpu};
use pensieve_io::dataset::View;
use pollster::block_on;
use std::f32::consts::FRAC_1_SQRT_2;

/// Standard 3DGS SSIM weight in `(1 - w) * L1 + w * (1 - SSIM)`.
pub const DEFAULT_SSIM_WEIGHT: f32 = 0.2;

/// Minimum image dimension required for `brush-loss`'s 11-tap Gaussian SSIM
/// window. Smaller images fall back to pure L1 to avoid boundary artifacts.
pub const MIN_SSIM_SIDE: u32 = 11;

const MIN_OPACITY_CLAMP: f32 = 1.0 / 255.0;
const OPACITY_RESET_TAIL_STEPS: u32 = 500;
const SHORT_RUN_OPACITY_RESET_MIN_STEPS: u32 = 900;
const MEDIUM_RUN_OPACITY_RESET_MIN_STEPS: u32 = 2_000;
const LONG_RUN_OPACITY_RESET_MIN_STEPS: u32 = 6_000;
const SHORT_RUN_OPACITY_RESET_EVERY: u32 = 400;
const SHORT_RUN_OPACITY_RESET_VALUE: f32 = 0.12;
const MEDIUM_RUN_OPACITY_RESET_EVERY: u32 = 1_000;
const MEDIUM_RUN_OPACITY_RESET_VALUE: f32 = 0.05;
const DEFAULT_ADAM_PRUNE_FRACTION: f32 = 0.06;
const MAX_ADAM_PRUNE_FRACTION: f32 = 0.5;
const DEFAULT_MIN_GROWTH_OPACITY: f32 = 0.05;
const DEFAULT_MAX_GROWTH_FRACTION: f32 = 0.20;
const DEFAULT_EVIDENCE_VIS_PRIOR: f32 = 4.0;
const EVIDENCE_OPACITY_EXPONENT: f32 = 0.35;
const ADAM_SATURATION_FLOOR: f32 = 0.05;
const ADAM_SCORE_BASE_WEIGHT: f32 = 0.25;
const ADAM_REF_EPS: f32 = 1e-12;
const MAX_SAFE_LOG_SCALE: f32 = 20.0;
const PRUNE_SCREEN_RADIUS_LIMIT: f32 = 1.5;

/// Adaptive densification, pruning, and composite loss configuration for
/// `PhotoTrainer`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DensificationConfig {
    /// Enable periodic adaptive clone / split / prune.
    pub enabled: bool,
    /// First training step eligible for refinement (inclusive, 1-based).
    pub refine_start: u32,
    /// Step interval between refinements.
    pub refine_every: u32,
    /// Last training step eligible for refinement (inclusive, 1-based).
    pub refine_stop: u32,
    /// Threshold on average view-space gradient magnitude (`grad_sum / vis_count`).
    pub growth_grad_threshold: f32,
    /// World-scale threshold as a fraction of scene extent separating split
    /// (`max_scale > extent * split_scale_fraction`) from clone.
    pub split_scale_fraction: f32,
    /// Fraction of eligible high-gradient splats selected per refine step.
    pub growth_select_fraction: f32,
    /// Minimum opacity `sigmoid(raw_opacity)` required for a surviving splat
    /// to be eligible for clone/split (`0.0` disables opacity gating).
    pub min_growth_opacity: f32,
    /// Smooth per-refine-step upper bound on added splats as a fraction of
    /// surviving splats (`0.0` disables the relative step budget cap).
    pub max_growth_fraction: f32,
    /// Multi-view observation prior `v0` in the evidence confidence weight
    /// `sqrt(vis / (vis + v0))` (`0.0` treats any positive visibility equally).
    pub evidence_vis_prior: f32,
    /// Minimum opacity `sigmoid(raw_opacity)` below which splats are pruned.
    pub prune_opacity_threshold: f32,
    /// Maximum world-space scale as a multiple of scene extent before pruning.
    pub max_world_scale_multiplier: f32,
    /// Maximum screen-space radius fraction before force-splitting (`0.0` disables).
    pub max_screen_radius: f32,
    /// Hard upper bound on total splat count (also bounded by GPU ledger).
    pub max_splats: u32,
    /// Guaranteed minimum surviving splats after pruning (at least 1).
    pub min_splats: u32,
    /// Conservative fraction of post-hard-prune surviving splats pruned per
    /// refine step using Adam's second-moment opacity statistics (`0.0` disables).
    pub adam_prune_fraction: f32,
    /// Optional opacity reset cadence (`0` disables).
    pub opacity_reset_every: u32,
    /// Optional inclusive upper step bound for opacity resets (`0` defaults to
    /// `refine_stop.saturating_sub(OPACITY_RESET_TAIL_STEPS)`). Always clamped
    /// to `refine_stop` so resets never fire outside the refinement window.
    pub opacity_reset_stop: u32,
    /// Upper opacity cap applied during an opacity reset.
    pub opacity_reset_value: f32,
    /// Weight `w` in `(1 - w) * L1 + w * (1 - SSIM)`.
    pub ssim_weight: f32,
}

impl Default for DensificationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            refine_start: 100,
            refine_every: 100,
            refine_stop: 15_000,
            growth_grad_threshold: 0.002,
            split_scale_fraction: 0.01,
            growth_select_fraction: 0.35,
            min_growth_opacity: DEFAULT_MIN_GROWTH_OPACITY,
            max_growth_fraction: DEFAULT_MAX_GROWTH_FRACTION,
            evidence_vis_prior: DEFAULT_EVIDENCE_VIS_PRIOR,
            prune_opacity_threshold: 0.005,
            max_world_scale_multiplier: 10.0,
            max_screen_radius: 0.5,
            max_splats: 1_000_000,
            min_splats: 1,
            adam_prune_fraction: DEFAULT_ADAM_PRUNE_FRACTION,
            opacity_reset_every: 3_000,
            opacity_reset_stop: 0,
            opacity_reset_value: 0.01,
            ssim_weight: DEFAULT_SSIM_WEIGHT,
        }
    }
}

impl DensificationConfig {
    /// Disable adaptive topology mutations while keeping `0.8 L1 + 0.2 SSIM`.
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    /// Adapt refine start/interval/stop, Adam second-moment pruning, and
    /// periodic opacity reset recovery windows cleanly to a job's total step
    /// budget.
    pub fn for_total_steps(total_steps: u32) -> Self {
        let mut config = Self::default();
        if total_steps >= 200 {
            config.refine_start = 100;
            config.refine_every = 100;
            config.refine_stop = (total_steps.saturating_mul(3) / 4).clamp(100, 15_000);
            if total_steps >= LONG_RUN_OPACITY_RESET_MIN_STEPS {
                config.opacity_reset_every = 3_000;
                config.opacity_reset_stop =
                    config.refine_stop.saturating_sub(OPACITY_RESET_TAIL_STEPS);
                config.opacity_reset_value = 0.01;
            } else if total_steps >= MEDIUM_RUN_OPACITY_RESET_MIN_STEPS {
                config.opacity_reset_every = MEDIUM_RUN_OPACITY_RESET_EVERY;
                config.opacity_reset_stop = total_steps
                    .saturating_sub(OPACITY_RESET_TAIL_STEPS)
                    .min(config.refine_stop);
                config.opacity_reset_value = MEDIUM_RUN_OPACITY_RESET_VALUE;
            } else if total_steps >= SHORT_RUN_OPACITY_RESET_MIN_STEPS {
                // Leave >= 500 recovery steps before `total_steps` and apply a
                // gentle opacity cap so foreground floaters clear without
                // dimming converged surfaces in 1k-step Fast runs.
                config.opacity_reset_every = SHORT_RUN_OPACITY_RESET_EVERY;
                config.opacity_reset_stop = total_steps
                    .saturating_sub(OPACITY_RESET_TAIL_STEPS)
                    .min(config.refine_stop);
                config.opacity_reset_value = SHORT_RUN_OPACITY_RESET_VALUE;
            } else {
                config.opacity_reset_every = 0;
                config.opacity_reset_stop = 0;
            }
        } else if total_steps >= 40 {
            let every = (total_steps / 4).clamp(20, 100);
            config.refine_start = every;
            config.refine_every = every;
            config.refine_stop = (total_steps.saturating_mul(3) / 4).max(every);
            config.opacity_reset_every = 0;
            config.opacity_reset_stop = 0;
        } else {
            // Very short smoke runs (< 40 steps) leave topology untouched unless
            // a caller configures an explicit schedule.
            config.refine_start = 100;
            config.refine_every = 100;
            config.refine_stop = 15_000;
            config.adam_prune_fraction = 0.0;
            config.opacity_reset_every = 0;
            config.opacity_reset_stop = 0;
        }
        config
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !self.ssim_weight.is_finite() || !(0.0..=1.0).contains(&self.ssim_weight) {
            return Err("ssim_weight must be finite in [0, 1]".into());
        }
        if !self.enabled {
            return Ok(());
        }
        if self.refine_every == 0 {
            return Err("refine_every must be positive".into());
        }
        if self.refine_start == 0 || self.refine_stop < self.refine_start {
            return Err("invalid refine_start/refine_stop range".into());
        }
        if !self.growth_grad_threshold.is_finite() || self.growth_grad_threshold < 0.0 {
            return Err("growth_grad_threshold must be finite and non-negative".into());
        }
        if !self.split_scale_fraction.is_finite() || self.split_scale_fraction <= 0.0 {
            return Err("split_scale_fraction must be finite and positive".into());
        }
        if !self.growth_select_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.growth_select_fraction)
        {
            return Err("growth_select_fraction must be finite in [0, 1]".into());
        }
        if !self.min_growth_opacity.is_finite() || !(0.0..1.0).contains(&self.min_growth_opacity) {
            return Err("min_growth_opacity must be finite in [0, 1)".into());
        }
        if !self.max_growth_fraction.is_finite() || !(0.0..=1.0).contains(&self.max_growth_fraction)
        {
            return Err("max_growth_fraction must be finite in [0, 1]".into());
        }
        if !self.evidence_vis_prior.is_finite() || self.evidence_vis_prior < 0.0 {
            return Err("evidence_vis_prior must be finite and non-negative".into());
        }
        if !self.prune_opacity_threshold.is_finite()
            || !(0.0..1.0).contains(&self.prune_opacity_threshold)
        {
            return Err("prune_opacity_threshold must be finite in [0, 1)".into());
        }
        if !self.max_world_scale_multiplier.is_finite() || self.max_world_scale_multiplier <= 0.0 {
            return Err("max_world_scale_multiplier must be finite and positive".into());
        }
        if !self.max_screen_radius.is_finite() || self.max_screen_radius < 0.0 {
            return Err("max_screen_radius must be finite and non-negative".into());
        }
        if self.max_splats == 0 || self.min_splats == 0 || self.min_splats > self.max_splats {
            return Err("invalid min_splats/max_splats bounds".into());
        }
        if !self.adam_prune_fraction.is_finite()
            || !(0.0..=MAX_ADAM_PRUNE_FRACTION).contains(&self.adam_prune_fraction)
        {
            return Err("adam_prune_fraction must be finite in [0, 0.5]".into());
        }
        if !self.opacity_reset_value.is_finite()
            || !(MIN_OPACITY_CLAMP..1.0 - MIN_OPACITY_CLAMP).contains(&self.opacity_reset_value)
        {
            return Err("opacity_reset_value out of valid range".into());
        }
        Ok(())
    }

    pub fn should_refine(&self, step: u32) -> bool {
        self.enabled
            && step >= self.refine_start
            && step <= self.refine_stop
            && (step - self.refine_start).is_multiple_of(self.refine_every)
    }

    pub fn should_reset_opacity(&self, step: u32) -> bool {
        if !self.enabled || self.opacity_reset_every == 0 {
            return false;
        }
        let stop = if self.opacity_reset_stop > 0 {
            self.opacity_reset_stop.min(self.refine_stop)
        } else {
            self.refine_stop.saturating_sub(OPACITY_RESET_TAIL_STEPS)
        };
        step >= self.opacity_reset_every
            && step <= stop
            && step.is_multiple_of(self.opacity_reset_every)
    }
}

/// Telemetry emitted after each adaptive densification / pruning pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefineSummary {
    pub step: u32,
    pub before: usize,
    pub pruned: usize,
    pub adam_pruned: usize,
    pub non_finite_pruned: usize,
    pub cloned: usize,
    pub split: usize,
    pub after: usize,
    pub opacity_reset: bool,
}

/// Device-resident per-splat statistics accumulated across views between
/// refinement boundaries inside preallocated `[capacity]` GPU buffers.
pub(super) struct DensifyStats {
    buffers: Option<[Tensor<1>; 3]>,
    active_len: usize,
    capacity: usize,
}

impl DensifyStats {
    pub(super) fn new(n: usize, device: &Device) -> Self {
        Self::with_capacity(n, n, device)
    }

    pub(super) fn with_capacity(active_len: usize, capacity: usize, device: &Device) -> Self {
        let cap = capacity.max(active_len);
        Self {
            buffers: Some([
                Tensor::zeros([cap], device),
                Tensor::zeros([cap], device),
                Tensor::zeros([cap], device),
            ]),
            active_len,
            capacity: cap,
        }
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    #[cfg(test)]
    pub(super) fn active_len(&self) -> usize {
        self.active_len
    }

    pub(super) fn accumulate(
        &mut self,
        refine_weight: Tensor<1>,
        visible: Tensor<1>,
        max_radius: Tensor<1>,
    ) {
        let [grad_sum, vis_count, max_rad] = self
            .buffers
            .take()
            .expect("DensifyStats buffers always present");
        let n = self.active_len;
        let (grad_sum, vis_count, max_rad) = pool::accumulate_densify_stats(
            grad_sum,
            vis_count,
            max_rad,
            refine_weight,
            visible,
            max_radius,
            n,
        );
        self.buffers = Some([grad_sum, vis_count, max_rad]);
    }

    /// Reuse backing buffers strictly in-place when `target_capacity == self.capacity`,
    /// zeroing `0..max(old_active, new_active)` via a single fused kernel; otherwise
    /// reallocate cleanly to `[target_capacity]`.
    pub(super) fn reset_for_capacity(
        &mut self,
        new_active: usize,
        target_capacity: usize,
        device: &Device,
    ) -> bool {
        let target_cap = target_capacity.max(new_active);
        if target_cap == self.capacity && new_active <= self.capacity {
            let [grad_sum, vis_count, max_rad] = self
                .buffers
                .take()
                .expect("DensifyStats buffers always present");
            let clear_len = self.active_len.max(new_active);
            let (grad_sum, vis_count, max_rad) =
                pool::zero_densify_stats(grad_sum, vis_count, max_rad, clear_len);
            self.buffers = Some([grad_sum, vis_count, max_rad]);
            self.active_len = new_active;
            true
        } else {
            *self = Self::with_capacity(new_active, target_cap, device);
            false
        }
    }

    pub(super) fn active_slices(&self) -> [Tensor<1>; 3] {
        let [grad_sum, vis_count, max_rad] = self
            .buffers
            .as_ref()
            .expect("DensifyStats buffers always present");
        let n = self.active_len;
        if self.capacity > n {
            [
                grad_sum.clone().slice(s![0..n]),
                vis_count.clone().slice(s![0..n]),
                max_rad.clone().slice(s![0..n]),
            ]
        } else {
            [grad_sum.clone(), vis_count.clone(), max_rad.clone()]
        }
    }

    pub(super) fn tensors(&self) -> [Tensor<1>; 3] {
        let [grad_sum, vis_count, max_rad] = self
            .buffers
            .as_ref()
            .expect("DensifyStats buffers always present");
        [grad_sum.clone(), vis_count.clone(), max_rad.clone()]
    }
}

/// Compute `(1 - w) * L1 + w * (1 - SSIM)` via Apache-2.0 `brush-loss`.
///
/// `brush_loss::image_loss` returns `mean(l1_w * L1 + ssim_w * SSIM)`. Passing
/// `l1_weight = 1 - w` and `ssim_weight = -w` ensures gradient descent
/// minimizes L1 and maximizes SSIM; adding `+w` restores the non-negative
/// standard 3DGS objective `(1 - w) * L1 + w * (1 - SSIM)`.
///
/// Images smaller than `MIN_SSIM_SIDE` (11px) fall back to pure L1 so the
/// 11-tap SSIM Gaussian window never triggers OOB artifacts or NaNs.
pub(super) fn photo_rgb_loss(
    pred: Tensor<3>,
    view: &View,
    size: UVec2,
    ssim_weight: f32,
) -> Result<Tensor<1>, Error> {
    if size.x == 0 || size.y == 0 {
        return Err("empty view image".into());
    }
    let rgb = view.decode()?.into_rgb8();
    if rgb.width() != size.x || rgb.height() != size.y {
        return Err("decoded view dimensions do not match camera".into());
    }
    let raw = rgb.into_raw();
    let w = size.x as usize;
    let h = size.y as usize;
    if raw.len() != w * h * 3 {
        return Err("invalid decoded RGB buffer size".into());
    }
    let effective_ssim = if size.x >= MIN_SSIM_SIDE && size.y >= MIN_SSIM_SIDE {
        ssim_weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if effective_ssim == 0.0 && (size.x < MIN_SSIM_SIDE || size.y < MIN_SSIM_SIDE) {
        let pixels: Vec<f32> = raw.into_iter().map(|b| f32::from(b) / 255.0).collect();
        let target = Tensor::<3>::from_data(TensorData::new(pixels, [h, w, 3]), &pred.device());
        return Ok((pred.slice(s![.., .., 0..3]) - target).abs().mean());
    }
    let packed: Vec<i32> = raw
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[r, g, b]| i32::from_le_bytes([r, g, b, 255]))
        .collect();
    let gt_packed =
        Tensor::<2, Int>::from_data(TensorData::new(packed, [h, w]), &pred.device().inner());
    Ok(composite_rgb_loss_from_packed(
        pred,
        gt_packed,
        size,
        effective_ssim,
    ))
}

pub(super) fn composite_rgb_loss_from_packed(
    pred: Tensor<3>,
    gt_packed: Tensor<2, Int>,
    size: UVec2,
    ssim_weight: f32,
) -> Tensor<1> {
    let effective_ssim = if size.x >= MIN_SSIM_SIDE && size.y >= MIN_SSIM_SIDE {
        ssim_weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let l1_weight = 1.0 - effective_ssim;
    let raw = image_loss(
        pred,
        gt_packed,
        ImageLossConfig {
            l1_weight,
            ssim_weight: -effective_ssim,
            composite_bg: None,
            mask: false,
            alpha_weight: 0.0,
        },
    );
    if effective_ssim > 0.0 {
        raw.add_scalar(effective_ssim)
    } else {
        raw
    }
}

#[cfg(test)]
fn read_vec(tensor: &Tensor<1>) -> Result<Vec<f32>, Error> {
    let data =
        block_on(tensor.clone().into_data_async()).map_err(|e| format!("readback: {e:?}"))?;
    data.try_to_vec::<f32>()
        .map_err(|e| format!("readback vec: {e:?}").into())
}

fn read_vec_2d(tensor: &Tensor<2>) -> Result<Vec<f32>, Error> {
    let data =
        block_on(tensor.clone().into_data_async()).map_err(|e| format!("readback: {e:?}"))?;
    data.try_to_vec::<f32>()
        .map_err(|e| format!("readback vec: {e:?}").into())
}

fn row_non_finite_2d(t: &Tensor<2>) -> Tensor<1, Bool> {
    t.clone().is_finite().bool_not().any_dim(1).squeeze_dim(1)
}

fn inv_sigmoid_tensor(x: Tensor<1>) -> Tensor<1> {
    (x.clone() / (1.0f32 - x)).log()
}

fn inv_sigmoid_scalar(x: f32) -> f32 {
    let clamped = x.clamp(MIN_OPACITY_CLAMP, 1.0 - MIN_OPACITY_CLAMP);
    (clamped / (1.0 - clamped)).ln()
}

fn sigmoid_scalar(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Saturation-compensated RMS gradient magnitude for `raw_opacity`:
/// converts Adam's logit-space second moment `v_opacity = E[(dL/do)^2]` into
/// an opacity-space sensitivity proxy `sqrt(v_opacity) / max(1 - alpha, 0.05)`.
fn adam_opacity_sensitivity(alpha: f32, v_opacity: f32) -> f32 {
    v_opacity.sqrt() / (1.0 - alpha).max(ADAM_SATURATION_FLOOR)
}

/// Compute the InstantGS-inspired second-moment opacity importance score for a
/// single Gaussian given its opacity logit, Adam second moment `v_opacity`
/// (`exp_avg_sq`), and the batch median sensitivity scale `ref_scale > 0`.
///
/// Strictly monotonic in both `alpha = sigmoid(raw_opacity)` and `v_opacity`:
/// high-opacity / high-second-moment splats score substantially higher than
/// low-opacity or low-second-moment redundant splats, while log-damping keeps
/// noisy low-opacity floaters from outranking converged opaque surfaces.
pub(super) fn adam_opacity_importance_score(
    raw_opacity: f32,
    v_opacity: f32,
    ref_scale: f32,
) -> Option<f32> {
    if !raw_opacity.is_finite()
        || !v_opacity.is_finite()
        || v_opacity < 0.0
        || !ref_scale.is_finite()
        || ref_scale <= 0.0
    {
        return None;
    }
    let alpha = sigmoid_scalar(raw_opacity);
    if !alpha.is_finite() {
        return None;
    }
    let sensitivity = adam_opacity_sensitivity(alpha, v_opacity);
    let score = alpha * alpha * (ADAM_SCORE_BASE_WEIGHT + (1.0 + sensitivity / ref_scale).ln());
    score.is_finite().then_some(score)
}

/// Select the lowest-importance surviving splats to prune using Adam's
/// `v_opacity` second moment, conservatively bounded by `prune_fraction` and
/// `min_keep`.
///
/// Safely degrades to an empty selection (0 pruned) whenever `prune_fraction`
/// is non-positive/non-finite, dimensions mismatch, `survivors.len() <= min_keep`,
/// any surviving splat has non-finite or negative `v_opacity`, or all surviving
/// splats have zero `v_opacity` (e.g. cold or freshly reset Adam state).
pub(crate) fn select_adam_second_moment_prune(
    survivors: &[usize],
    raw_opacities: &[f32],
    v_opacity: &[f32],
    prune_fraction: f32,
    min_keep: usize,
) -> Vec<usize> {
    if !prune_fraction.is_finite()
        || prune_fraction <= 0.0
        || v_opacity.len() != raw_opacities.len()
        || survivors.len() <= min_keep
    {
        return Vec::new();
    }
    let clamped_fraction = prune_fraction.min(MAX_ADAM_PRUNE_FRACTION);
    let target = ((survivors.len() as f32) * clamped_fraction).floor() as usize;
    let removable = target.min(survivors.len().saturating_sub(min_keep));
    if removable == 0 {
        return Vec::new();
    }

    let mut positive_sensitivities = Vec::with_capacity(survivors.len());
    for &idx in survivors {
        let Some(&raw_o) = raw_opacities.get(idx) else {
            return Vec::new();
        };
        let Some(&v) = v_opacity.get(idx) else {
            return Vec::new();
        };
        if !raw_o.is_finite() || !v.is_finite() || v < 0.0 {
            return Vec::new();
        }
        if v > 0.0 {
            let alpha = sigmoid_scalar(raw_o);
            let s = adam_opacity_sensitivity(alpha, v);
            if !s.is_finite() {
                return Vec::new();
            }
            positive_sensitivities.push(s);
        }
    }
    if positive_sensitivities.is_empty() {
        return Vec::new();
    }
    let mid = positive_sensitivities.len() / 2;
    let (_, median, _) = positive_sensitivities.select_nth_unstable_by(mid, f32::total_cmp);
    let ref_scale = (*median).max(ADAM_REF_EPS);

    let mut scored = Vec::with_capacity(survivors.len());
    for &idx in survivors {
        let Some(score) =
            adam_opacity_importance_score(raw_opacities[idx], v_opacity[idx], ref_scale)
        else {
            return Vec::new();
        };
        scored.push((idx, score));
    }
    let cmp = |a: &(usize, f32), b: &(usize, f32)| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0));
    if removable < scored.len() {
        scored.select_nth_unstable_by(removable - 1, cmp);
        scored.truncate(removable);
    }
    scored.sort_by(cmp);
    scored.into_iter().map(|(idx, _)| idx).collect()
}

/// Hamilton quaternion rotation `q * v * q^-1` for `[N, 4]` WXYZ unit
/// quaternions and `[N, 3]` local vectors.
pub(super) fn quaternion_vec_multiply(quaternions: Tensor<2>, vectors: Tensor<2>) -> Tensor<2> {
    let n = quaternions.dims()[0];
    let qw = quaternions.clone().slice([0..n, 0..1]);
    let qx = quaternions.clone().slice([0..n, 1..2]);
    let qy = quaternions.clone().slice([0..n, 2..3]);
    let qz = quaternions.slice([0..n, 3..4]);

    let vx = vectors.clone().slice([0..n, 0..1]);
    let vy = vectors.clone().slice([0..n, 1..2]);
    let vz = vectors.slice([0..n, 2..3]);

    let qw2 = qw.clone().powi_scalar(2);
    let qx2 = qx.clone().powi_scalar(2);
    let qy2 = qy.clone().powi_scalar(2);
    let qz2 = qz.clone().powi_scalar(2);

    let xy = qx.clone() * qy.clone();
    let xz = qx.clone() * qz.clone();
    let yz = qy.clone() * qz.clone();
    let wx = qw.clone() * qx;
    let wy = qw.clone() * qy;
    let wz = qw * qz;

    let x = (qw2.clone() + qx2.clone() - qy2.clone() - qz2.clone()) * vx.clone()
        + (xy.clone() * vy.clone() + xz.clone() * vz.clone() + wy.clone() * vz.clone()
            - wz.clone() * vy.clone())
            * 2.0;
    let y = (qw2.clone() - qx2.clone() + qy2.clone() - qz2.clone()) * vy.clone()
        + (xy * vx.clone() + yz.clone() * vz.clone() + wz * vx.clone() - wx.clone() * vz.clone())
            * 2.0;
    let z = (qw2 - qx2 - qy2 + qz2) * vz
        + (xz * vx.clone() + yz * vy.clone() + wx * vy - wy * vx) * 2.0;

    Tensor::cat(vec![x, y, z], 1)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GrowthCandidate {
    pub(crate) kept_pos: usize,
    pub(crate) orig_idx: usize,
    pub(crate) avg_grad: f32,
    pub(crate) evidence_score: f32,
    pub(crate) is_split: bool,
    pub(crate) oversized_screen: bool,
    pub(crate) screen_radius: f32,
}

/// InstantGS-inspired multi-view and opacity-weighted densification evidence
/// score for a surviving Gaussian:
///
/// `evidence = avg_grad * sqrt(vis / (vis + vis_prior)) * alpha^0.35`
///
/// Strictly monotonic in average view-space gradient magnitude, multi-view
/// observation count `vis`, and effective opacity `alpha`. Suppresses single-
/// view ghost spikes and translucent floaters so top-K densification budgets
/// concentrate on solid, multi-view under-reconstructed geometry while still
/// allowing moderate-opacity sparse-SfM boundaries to refine cleanly.
pub(crate) fn densify_evidence_score(
    avg_grad: f32,
    vis_count: f32,
    opacity: f32,
    vis_prior: f32,
) -> Option<f32> {
    if !avg_grad.is_finite()
        || avg_grad < 0.0
        || !vis_count.is_finite()
        || vis_count <= 0.0
        || !opacity.is_finite()
        || opacity <= 0.0
        || !vis_prior.is_finite()
        || vis_prior < 0.0
    {
        return None;
    }
    let alpha = opacity.clamp(0.0, 1.0);
    let vis_conf = if vis_prior > 0.0 {
        (vis_count / (vis_count + vis_prior)).sqrt()
    } else {
        1.0
    };
    let score = avg_grad * vis_conf * alpha.powf(EVIDENCE_OPACITY_EXPONENT);
    score.is_finite().then_some(score)
}

/// Gather, opacity-gate, score, and deterministically rank densification
/// candidates, returning `(ranked_candidates, growth_target)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_growth_candidates(
    survivors: &[usize],
    grad_sum: &[f32],
    vis_count: &[f32],
    max_radius: &[f32],
    raw_opacities: &[f32],
    transforms_host: &[f32],
    split_scale_threshold: f32,
    config: DensificationConfig,
    headroom: usize,
) -> (Vec<GrowthCandidate>, usize) {
    let mut candidates = Vec::new();
    for (kept_pos, &orig) in survivors.iter().enumerate() {
        let vis = vis_count[orig];
        if !vis.is_finite() || vis <= 0.0 {
            continue;
        }
        let opacity = sigmoid_scalar(raw_opacities[orig]);
        if !opacity.is_finite() || opacity < config.min_growth_opacity {
            continue;
        }
        let avg_grad = grad_sum[orig] / vis;
        let Some(evidence_score) =
            densify_evidence_score(avg_grad, vis, opacity, config.evidence_vis_prior)
        else {
            continue;
        };
        let screen_rad = if max_radius[orig].is_finite() {
            max_radius[orig]
        } else {
            0.0
        };
        let oversized_screen =
            config.max_screen_radius > 0.0 && screen_rad > config.max_screen_radius;
        if avg_grad < config.growth_grad_threshold && !oversized_screen {
            continue;
        }
        let row = &transforms_host[orig * 10..(orig + 1) * 10];
        let max_scale = row[7].max(row[8]).max(row[9]).min(MAX_SAFE_LOG_SCALE).exp();
        let is_split = oversized_screen || max_scale > split_scale_threshold;
        candidates.push(GrowthCandidate {
            kept_pos,
            orig_idx: orig,
            avg_grad,
            evidence_score,
            is_split,
            oversized_screen,
            screen_radius: screen_rad,
        });
    }

    let select_limit = if candidates.is_empty() || config.growth_select_fraction <= 0.0 {
        0
    } else {
        ((candidates.len() as f32) * config.growth_select_fraction)
            .ceil()
            .max(1.0) as usize
    };
    let step_budget = if config.max_growth_fraction > 0.0 {
        ((survivors.len() as f32) * config.max_growth_fraction)
            .ceil()
            .max(1.0) as usize
    } else {
        usize::MAX
    };
    let growth_target = candidates
        .len()
        .min(select_limit)
        .min(step_budget)
        .min(headroom);
    let cmp = |a: &GrowthCandidate, b: &GrowthCandidate| {
        b.oversized_screen
            .cmp(&a.oversized_screen)
            .then_with(|| b.evidence_score.total_cmp(&a.evidence_score))
            .then_with(|| b.avg_grad.total_cmp(&a.avg_grad))
            .then_with(|| a.kept_pos.cmp(&b.kept_pos))
    };
    if growth_target > 0 && growth_target < candidates.len() {
        candidates.select_nth_unstable_by(growth_target - 1, cmp);
        candidates[..growth_target].sort_by(cmp);
    } else if growth_target > 0 {
        candidates.sort_by(cmp);
    }
    (candidates, growth_target)
}

/// Compute per-axis scale shrinkage `k` and local offset factor along the
/// single principal (largest-scale) axis for covariance-preserving 1->2
/// Gaussian splitting.
///
/// Offsetting strictly along the single principal axis `p` with
/// `offset_p = sqrt(1 - k_p^2)` and leaving orthogonal axes at `k_j = 1, offset_j = 0`
/// satisfies exact 1st- and 2nd-moment mixture conservation
/// (`Sigma_parent = Sigma_child + d d^T`) with zero off-diagonal distortion
/// and avoids 3-axis diagonal tearing.
pub(crate) fn principal_axis_split_factors(
    log_scales: [f32; 3],
    screen_radius: f32,
    max_screen_radius: f32,
) -> ([f32; 3], [f32; 3]) {
    let mut principal = 0usize;
    if log_scales[1] > log_scales[principal] {
        principal = 1;
    }
    if log_scales[2] > log_scales[principal] {
        principal = 2;
    }
    let k_base = if max_screen_radius > 0.0
        && screen_radius.is_finite()
        && screen_radius > max_screen_radius
    {
        (max_screen_radius / screen_radius).clamp(0.1, FRAC_1_SQRT_2)
    } else {
        FRAC_1_SQRT_2
    };
    let offset_p = (1.0 - k_base * k_base).max(0.0).sqrt();
    let mut k = [1.0_f32; 3];
    let mut offset = [0.0_f32; 3];
    k[principal] = k_base;
    offset[principal] = offset_p;
    (k, offset)
}

/// Compute maximum splat count that can safely fit in the remaining GPU budget
/// alongside transient copy headroom during densification.
fn max_splats_for_vram_budget(current_n: usize, degree: u32, config_max: usize) -> usize {
    let Some(ledger) = Gpu::global_ledger() else {
        return current_n.min(config_max);
    };
    let budget_bytes = ledger.budget().bytes();
    let snap = ledger.snapshot();
    let available = budget_bytes.saturating_sub(snap.active.saturating_add(snap.reserved));
    let Some(unit) = GaussianLayout::estimate(1, degree) else {
        return current_n.min(config_max);
    };
    // During refine, we reserve new Parameters + transient Densification + new
    // Gradients stats while the old Parameters remain resident until swap.
    let per_splat = unit.total.saturating_mul(2).saturating_add(12).max(1);
    let max_fit = (available / per_splat) as usize;
    max_fit.min(config_max)
}

fn scene_center_and_extent(transforms: &[f32], fallback: (DVec3, DVec3)) -> (Vec3, f32) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut zs = Vec::new();
    for row in transforms.as_chunks::<10>().0 {
        if row[0].is_finite() && row[1].is_finite() && row[2].is_finite() {
            xs.push(row[0]);
            ys.push(row[1]);
            zs.push(row[2]);
        }
    }
    if xs.is_empty() {
        let (lo, hi) = fallback;
        let center = ((lo + hi) * 0.5).as_vec3();
        let extent = (hi - lo).max_element().max(1e-3) as f32;
        return (center, extent);
    }
    let axis_span = |vals: &mut [f32]| -> (f32, f32) {
        let n = vals.len();
        if n < 10 {
            let mut mn = vals[0];
            let mut mx = vals[0];
            for &v in &vals[1..] {
                if v.total_cmp(&mn).is_lt() {
                    mn = v;
                }
                if v.total_cmp(&mx).is_gt() {
                    mx = v;
                }
            }
            return (mn, mx);
        }
        let lo = (n as f32 * 0.1) as usize;
        let hi = ((n as f32 * 0.9) as usize).min(n - 1);
        let (_, lo_val, right) = vals.select_nth_unstable_by(lo, f32::total_cmp);
        let lo_v = *lo_val;
        let hi_v = if hi > lo {
            *right.select_nth_unstable_by(hi - lo - 1, f32::total_cmp).1
        } else {
            lo_v
        };
        (lo_v, hi_v)
    };
    let (x0, x1) = axis_span(&mut xs);
    let (y0, y1) = axis_span(&mut ys);
    let (z0, z1) = axis_span(&mut zs);
    let center = Vec3::new((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5);
    let extent = (x1 - x0).max(y1 - y0).max(z1 - z0).max(0.1);
    (center, extent)
}

fn expand_bounds_point(lo: &mut DVec3, hi: &mut DVec3, mean: Vec3, log_scales: [f32; 3]) {
    if !mean.is_finite() || !log_scales.iter().all(|v| v.is_finite()) {
        return;
    }
    let p = mean.as_dvec3();
    let max_log = log_scales[0]
        .max(log_scales[1])
        .max(log_scales[2])
        .min(MAX_SAFE_LOG_SCALE);
    let radius = 2.0 * f64::from(max_log).exp();
    if !radius.is_finite() {
        return;
    }
    *lo = (*lo).min(p - radius);
    *hi = (*hi).max(p + radius);
}

/// Rotate a local vector `v` by a unit WXYZ quaternion `q` matching GPU
/// `quaternion_vec_multiply`.
fn rotate_local_vec(raw_wxyz: [f32; 4], local: Vec3) -> Vec3 {
    let norm = (raw_wxyz[0] * raw_wxyz[0]
        + raw_wxyz[1] * raw_wxyz[1]
        + raw_wxyz[2] * raw_wxyz[2]
        + raw_wxyz[3] * raw_wxyz[3])
        .sqrt()
        .max(1e-32);
    let q = Quat::from_xyzw(
        raw_wxyz[1] / norm,
        raw_wxyz[2] / norm,
        raw_wxyz[3] / norm,
        raw_wxyz[0] / norm,
    );
    q * local
}

/// Compute post-refine world AABB directly on host from the pre-refine
/// `transforms_host` and the exact refine plan, eliminating the redundant
/// post-refine `[final_n, 10]` GPU->CPU sync & readback stall.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_bounds_from_refine_plan(
    transforms_host: &[f32],
    survivors: &[usize],
    split_kept_positions: &[i32],
    split_k_flat: &[f32],
    split_offset_flat: &[f32],
    clone_kept_positions: &[i32],
    sanitize_single_fallback: bool,
    center: Vec3,
    extent: f32,
    fallback: (DVec3, DVec3),
) -> (DVec3, DVec3) {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    if sanitize_single_fallback {
        let clean_scale = (extent * 0.05).max(1e-3).ln();
        expand_bounds_point(&mut lo, &mut hi, center, [clean_scale; 3]);
    } else {
        let mut is_split_parent = vec![false; survivors.len()];
        for &kp in split_kept_positions {
            if let Some(slot) = is_split_parent.get_mut(kp as usize) {
                *slot = true;
            }
        }
        for (kept_pos, &orig) in survivors.iter().enumerate() {
            if is_split_parent[kept_pos] {
                continue;
            }
            let row = &transforms_host[orig * 10..(orig + 1) * 10];
            if !row.iter().all(|v| v.is_finite()) {
                continue;
            }
            expand_bounds_point(
                &mut lo,
                &mut hi,
                Vec3::new(row[0], row[1], row[2]),
                [row[7], row[8], row[9]],
            );
        }
        for (idx, &kp) in split_kept_positions.iter().enumerate() {
            let orig = survivors[kp as usize];
            let row = &transforms_host[orig * 10..(orig + 1) * 10];
            let cur_mean = Vec3::new(row[0], row[1], row[2]);
            let cur_log = [row[7], row[8], row[9]];
            let cur_scales = Vec3::new(
                cur_log[0].min(MAX_SAFE_LOG_SCALE).exp(),
                cur_log[1].min(MAX_SAFE_LOG_SCALE).exp(),
                cur_log[2].min(MAX_SAFE_LOG_SCALE).exp(),
            );
            let k = &split_k_flat[idx * 3..(idx + 1) * 3];
            let off = &split_offset_flat[idx * 3..(idx + 1) * 3];
            let offset_local = Vec3::new(
                off[0] * cur_scales.x,
                off[1] * cur_scales.y,
                off[2] * cur_scales.z,
            );
            let offset_world = rotate_local_vec([row[3], row[4], row[5], row[6]], offset_local);
            let new_log = [
                cur_log[0] + k[0].ln(),
                cur_log[1] + k[1].ln(),
                cur_log[2] + k[2].ln(),
            ];
            expand_bounds_point(&mut lo, &mut hi, cur_mean - offset_world, new_log);
            expand_bounds_point(&mut lo, &mut hi, cur_mean + offset_world, new_log);
        }
        for &kp in clone_kept_positions {
            let orig = survivors[kp as usize];
            let row = &transforms_host[orig * 10..(orig + 1) * 10];
            let cur_mean = Vec3::new(row[0], row[1], row[2]);
            let cur_log = [row[7], row[8], row[9]];
            let cur_scales = Vec3::new(
                cur_log[0].min(MAX_SAFE_LOG_SCALE).exp(),
                cur_log[1].min(MAX_SAFE_LOG_SCALE).exp(),
                cur_log[2].min(MAX_SAFE_LOG_SCALE).exp(),
            );
            let nudge_world = rotate_local_vec([row[3], row[4], row[5], row[6]], cur_scales * 0.15);
            expand_bounds_point(&mut lo, &mut hi, cur_mean + nudge_world, cur_log);
        }
    }
    if lo.is_finite() && hi.is_finite() && lo.cmple(hi).all() {
        (lo, hi)
    } else {
        fallback
    }
}

pub(super) fn compute_bounds_from_transforms(
    transforms: &[f32],
    fallback: (DVec3, DVec3),
) -> (DVec3, DVec3) {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for row in transforms.as_chunks::<10>().0 {
        if !row.iter().all(|v| v.is_finite()) {
            continue;
        }
        expand_bounds_point(
            &mut lo,
            &mut hi,
            Vec3::new(row[0], row[1], row[2]),
            [row[7], row[8], row[9]],
        );
    }
    if lo.is_finite() && hi.is_finite() && lo.cmple(hi).all() {
        (lo, hi)
    } else {
        fallback
    }
}

pub(super) fn read_bounds_from_model(
    model: &Splats,
    fallback: (DVec3, DVec3),
) -> Result<(DVec3, DVec3), Error> {
    let host = read_vec_2d(&model.transforms.val().inner())?;
    Ok(compute_bounds_from_transforms(&host, fallback))
}

pub(super) struct RefineContext<'a> {
    pub step: u32,
    pub config: DensificationConfig,
    pub model: &'a mut Splats,
    pub adam: &'a mut Adam,
    pub stats: &'a mut Option<DensifyStats>,
    pub bounds: &'a mut (DVec3, DVec3),
    pub param_charge: &'a mut Allocation,
    pub stats_charge: &'a mut Option<Allocation>,
    pub adam_pool_charge: &'a mut Option<Allocation>,
    pub target_cache: &'a mut super::resolution::GpuTargetCache,
}

/// Execute one adaptive prune + clone + split pass with synchronized Adam
/// moment remapping, controlled preallocated buffer reuse, and GPU ledger
/// accounting.
pub(super) fn refine_photo_model(ctx: RefineContext<'_>) -> Result<Option<RefineSummary>, Error> {
    let Some(mut stats) = ctx.stats.take() else {
        return Ok(None);
    };
    let inner_device = ctx.model.device().inner();
    let [n, sh_count, _] = ctx.model.sh_coeffs.val().dims();
    if n == 0 {
        return Ok(None);
    }
    let degree = sh_count.isqrt().saturating_sub(1) as u32;

    let transforms_inner = ctx.model.transforms.val().inner();
    let sh_inner = ctx.model.sh_coeffs.val().inner();
    let opacities_inner = ctx.model.raw_opacities.val().inner();

    // Detect non-finite parameters across all three tensors on GPU without
    // reading back SH coefficients, then execute ONE batched GPU->CPU readback
    // covering transforms, opacities, stats, non-finite flags, and optional
    // Adam `v_opacity` instead of 7 separate synchronous round-trips.
    let non_finite_mask = row_non_finite_2d(&transforms_inner)
        .bool_or(row_non_finite_2d(&sh_inner.clone().flatten(1, 2)))
        .bool_or(row_non_finite_2d(&opacities_inner.clone().unsqueeze_dim(1)));
    let [grad_slice, vis_slice, rad_slice] = stats.active_slices();
    let v_opac_opt = if ctx.config.adam_prune_fraction > 0.0 {
        ctx.adam.opacity_second_moment(n)
    } else {
        None
    };
    let has_v_opac = v_opac_opt.is_some();
    let mut readback_cols = Vec::with_capacity(if has_v_opac { 7 } else { 6 });
    readback_cols.push(transforms_inner.clone());
    readback_cols.push(opacities_inner.clone().unsqueeze_dim(1));
    readback_cols.push(grad_slice.unsqueeze_dim(1));
    readback_cols.push(vis_slice.unsqueeze_dim(1));
    readback_cols.push(rad_slice.unsqueeze_dim(1));
    readback_cols.push(non_finite_mask.float().unsqueeze_dim(1));
    if let Some(v_tensor) = v_opac_opt {
        readback_cols.push(v_tensor.unsqueeze_dim(1));
    }
    let cols_per_row = if has_v_opac { 16usize } else { 15usize };
    let packed_host = read_vec_2d(&Tensor::cat(readback_cols, 1))?;
    if packed_host.len() != n * cols_per_row {
        return Err("inconsistent densification readback dimensions".into());
    }

    let mut transforms_host = Vec::with_capacity(n * 10);
    let mut raw_opacities = Vec::with_capacity(n);
    let mut grad_sum = Vec::with_capacity(n);
    let mut vis_count = Vec::with_capacity(n);
    let mut max_radius = Vec::with_capacity(n);
    let mut non_finite_vals = Vec::with_capacity(n);
    let mut v_opacity = if has_v_opac {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    for row in packed_host.chunks_exact(cols_per_row) {
        transforms_host.extend_from_slice(&row[0..10]);
        raw_opacities.push(row[10]);
        grad_sum.push(row[11]);
        vis_count.push(row[12]);
        max_radius.push(row[13]);
        non_finite_vals.push(row[14]);
        if has_v_opac {
            v_opacity.push(row[15]);
        }
    }

    let (center, extent) = scene_center_and_extent(&transforms_host, *ctx.bounds);
    let max_world_scale = extent * ctx.config.max_world_scale_multiplier;
    let max_world_dist = extent * 100.0;
    let split_scale_threshold = (extent * ctx.config.split_scale_fraction).max(1e-4);

    // 1. Prune mask: non-finite, low opacity, oversized world scale, out-of-bounds,
    // or screen-filling floaters.
    let mut prune = vec![false; n];
    let mut non_finite_flags = vec![false; n];
    let mut non_finite_pruned = 0usize;
    for i in 0..n {
        let is_non_finite = non_finite_vals[i] > 0.5;
        non_finite_flags[i] = is_non_finite;
        if is_non_finite {
            prune[i] = true;
            non_finite_pruned += 1;
            continue;
        }
        let opacity = sigmoid_scalar(raw_opacities[i]);
        let row = &transforms_host[i * 10..(i + 1) * 10];
        let max_log_scale = row[7].max(row[8]).max(row[9]);
        let scale_too_big =
            max_log_scale > MAX_SAFE_LOG_SCALE || max_log_scale.exp() > max_world_scale;
        let dist_too_big = (row[0] - center.x).abs() > max_world_dist
            || (row[1] - center.y).abs() > max_world_dist
            || (row[2] - center.z).abs() > max_world_dist;
        let screen_too_big = max_radius[i].is_finite() && max_radius[i] > PRUNE_SCREEN_RADIUS_LIMIT;
        if !opacity.is_finite()
            || opacity < ctx.config.prune_opacity_threshold
            || scale_too_big
            || dist_too_big
            || screen_too_big
        {
            prune[i] = true;
        }
    }

    // Guarantee non-empty floor (`min_splats >= 1`).
    let min_keep = (ctx.config.min_splats as usize).clamp(1, n);
    let mut survivors: Vec<usize> = (0..n).filter(|&i| !prune[i]).collect();

    // 1b. InstantGS-inspired Adam second-moment opacity pruning on surviving
    // splats (strictly after hard pruning, conservatively capped, and safely
    // skipped when `v_opacity` is unavailable, all-zero, or non-finite).
    let mut adam_pruned = 0usize;
    if ctx.config.adam_prune_fraction > 0.0 && survivors.len() > min_keep && v_opacity.len() == n {
        let selected = select_adam_second_moment_prune(
            &survivors,
            &raw_opacities,
            &v_opacity,
            ctx.config.adam_prune_fraction,
            min_keep,
        );
        if !selected.is_empty() {
            adam_pruned = selected.len();
            for idx in selected {
                prune[idx] = true;
            }
            survivors = (0..n).filter(|&i| !prune[i]).collect();
        }
    }

    if survivors.len() < min_keep {
        let mut rescue: Vec<usize> = (0..n)
            .filter(|&i| prune[i] && !non_finite_flags[i])
            .collect();
        rescue.sort_by(|&a, &b| {
            raw_opacities[b]
                .total_cmp(&raw_opacities[a])
                .then_with(|| a.cmp(&b))
        });
        for idx in rescue {
            if survivors.len() >= min_keep {
                break;
            }
            prune[idx] = false;
            survivors.push(idx);
        }
        survivors.sort_unstable();
    }
    let sanitize_single_fallback = survivors.is_empty();
    if sanitize_single_fallback {
        // Every splat was non-finite: keep slot 0 and replace with a clean
        // finite Gaussian below so the scene can never collapse to 0 splats.
        survivors.push(0);
        non_finite_pruned = non_finite_pruned.saturating_sub(1);
    }

    let kept_n = survivors.len();
    let pruned_count = n - kept_n;

    // 2. Evidence-guided selective classification, ranking, and step-budget gating.
    let max_allowed = max_splats_for_vram_budget(n, degree, ctx.config.max_splats as usize);
    let headroom = max_allowed.saturating_sub(kept_n);
    let (candidates, mut growth_target) = if sanitize_single_fallback {
        (Vec::new(), 0)
    } else {
        select_growth_candidates(
            &survivors,
            &grad_sum,
            &vis_count,
            &max_radius,
            &raw_opacities,
            &transforms_host,
            split_scale_threshold,
            ctx.config,
            headroom,
        )
    };

    // Reserve new GPU ledger allocations before creating replacement tensors.
    // Reuse preallocated stats capacity when `planned_n` fits, and reserve
    // optional `AllocationKind::Pool` slack for Adam's geometric `1.25×`
    // capacity (degrading gracefully to exact capacity under VRAM pressure).
    let ledger = Gpu::global_ledger().ok_or("no GPU")?;
    let cur_stats_cap = stats.capacity();
    let cur_adam_cap = ctx.adam.capacity();
    let adam_has_moments = ctx.adam.has_moments();
    let mut cleared_target_cache = false;
    let (
        new_param_charge,
        new_stats_charge,
        new_adam_pool_charge,
        transient_densify,
        stats_target_cap,
        adam_target_cap,
    ) = loop {
        let planned_n = kept_n + growth_target;
        let planned_max = max_allowed.max(planned_n);
        let planned_stats_cap = pool::plan_buffer_capacity(planned_n, cur_stats_cap, planned_max);
        let reuse_stats_charge = planned_stats_cap == cur_stats_cap;
        let param_bytes = GaussianLayout::estimate(planned_n as u64, degree)
            .ok_or("model too large")?
            .total;
        let stats_bytes = (planned_stats_cap as u64).saturating_mul(12);
        let reserved = (|| -> Option<(Allocation, Option<Allocation>, Allocation)> {
            let p = ledger
                .reserve_kind(AllocationKind::Parameters, param_bytes)
                .ok()?;
            let s = if reuse_stats_charge {
                None
            } else {
                Some(
                    ledger
                        .reserve_kind(AllocationKind::Gradients, stats_bytes)
                        .ok()?
                        .commit(),
                )
            };
            let d = ledger
                .reserve_kind(AllocationKind::Densification, param_bytes)
                .ok()?;
            Some((p.commit(), s, d.commit()))
        })();
        if let Some((p_charge, s_charge, d_charge)) = reserved {
            let (adam_cap, pool_charge) = if adam_has_moments {
                let desired_cap = pool::plan_buffer_capacity(planned_n, cur_adam_cap, planned_max);
                let slack_bytes = pool::adam_pool_slack_bytes(planned_n, desired_cap, sh_count);
                if slack_bytes > 0 {
                    match ledger.reserve_kind(AllocationKind::Pool, slack_bytes) {
                        Ok(res) => (desired_cap, Some(res.commit())),
                        Err(_) => (planned_n, None),
                    }
                } else {
                    (desired_cap, None)
                }
            } else {
                (0, None)
            };
            break (
                p_charge,
                s_charge,
                pool_charge,
                d_charge,
                planned_stats_cap,
                adam_cap,
            );
        }
        if !cleared_target_cache && !ctx.target_cache.is_empty() {
            // Reclaim GPU target cache before sacrificing densification growth.
            ctx.target_cache.clear();
            cleared_target_cache = true;
            continue;
        }
        if growth_target > 0 {
            growth_target /= 2;
        } else {
            // Even prune-only transient reservation could not fit: keep current
            // model intact and reset stats cleanly in-place without OOM.
            stats.reset_for_capacity(n, cur_stats_cap, &inner_device);
            *ctx.stats = Some(stats);
            return Ok(Some(RefineSummary {
                step: ctx.step,
                before: n,
                pruned: 0,
                adam_pruned: 0,
                non_finite_pruned: 0,
                cloned: 0,
                split: 0,
                after: n,
                opacity_reset: false,
            }));
        }
    };

    let selected = &candidates[..growth_target];
    let mut clone_positions: Vec<i32> = Vec::new();
    let mut clone_orig_indices: Vec<i32> = Vec::new();
    let mut split_positions: Vec<i32> = Vec::new();
    let mut split_orig_indices: Vec<i32> = Vec::new();
    let mut split_k_flat: Vec<f32> = Vec::new();
    let mut split_offset_flat: Vec<f32> = Vec::new();
    for c in selected {
        if c.is_split {
            split_positions.push(c.kept_pos as i32);
            split_orig_indices.push(c.orig_idx as i32);
            let row = &transforms_host[c.orig_idx * 10..(c.orig_idx + 1) * 10];
            let (k_axes, off_axes) = principal_axis_split_factors(
                [row[7], row[8], row[9]],
                c.screen_radius,
                ctx.config.max_screen_radius,
            );
            split_k_flat.extend_from_slice(&k_axes);
            split_offset_flat.extend_from_slice(&off_axes);
        } else {
            clone_positions.push(c.kept_pos as i32);
            clone_orig_indices.push(c.orig_idx as i32);
        }
    }

    let opacity_reset = ctx.config.should_reset_opacity(ctx.step);

    // 3. Apply prune + split + clone on inner tensors and synchronize Adam.
    let mut transforms = transforms_inner;
    let mut opacities = opacities_inner;

    if pruned_count > 0 {
        let kept_i32: Vec<i32> = survivors.iter().map(|&i| i as i32).collect();
        let idx = Tensor::<1, Int>::from_data(TensorData::new(kept_i32, [kept_n]), &inner_device);
        transforms = transforms.select(0, idx.clone());
        opacities = opacities.select(0, idx);
    }

    let appended = split_positions.len() + clone_positions.len();
    let final_n = kept_n + appended;

    // Single-pass fused GPU gather for `sh_coeffs` (`[N, sh_count, 3]`): replaces
    // up to 4 full-tensor select/cat copies with 1 allocation and 1 pass.
    let sh_coeffs = if sanitize_single_fallback {
        Tensor::<3>::zeros([1, sh_count, 3], &inner_device)
    } else if pruned_count == 0 && appended == 0 {
        sh_inner
    } else {
        let mut sh_src = Vec::with_capacity(final_n);
        sh_src.extend(survivors.iter().map(|&i| i as i32));
        sh_src.extend_from_slice(&split_orig_indices);
        sh_src.extend_from_slice(&clone_orig_indices);
        let sh_idx = Tensor::<1, Int>::from_data(TensorData::new(sh_src, [final_n]), &inner_device);
        pool::remap_rows(sh_inner, sh_idx, final_n, final_n)
    };

    if sanitize_single_fallback {
        let clean_scale = (extent * 0.05).max(1e-3).ln();
        transforms = Tensor::<2>::from_data(
            TensorData::new(
                vec![
                    center.x,
                    center.y,
                    center.z,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    clean_scale,
                    clean_scale,
                    clean_scale,
                ],
                [1, 10],
            ),
            &inner_device,
        );
        opacities = Tensor::<1>::from_floats([0.0], &inner_device);
    }

    let mut append_transforms: Vec<Tensor<2>> = Vec::new();
    let mut append_opac: Vec<Tensor<1>> = Vec::new();

    // Split: shrink scales along principal axis, move parent to -offset,
    // spawn child at +offset, and preserve transmittance.
    let split_tensor = if !split_positions.is_empty() {
        let n_split = split_positions.len();
        let split_idx = Tensor::<1, Int>::from_data(
            TensorData::new(split_positions.clone(), [n_split]),
            &inner_device,
        );
        let cur_t = transforms.clone().select(0, split_idx.clone());
        let cur_means = cur_t.clone().slice(s![.., 0..3]);
        let cur_rots_raw = cur_t.clone().slice(s![.., 3..7]);
        let rot_norm = cur_rots_raw
            .clone()
            .powi_scalar(2)
            .sum_dim(1)
            .sqrt()
            .clamp_min(1e-32);
        let cur_rots = cur_rots_raw.clone() / rot_norm;
        let cur_log_scales = cur_t.slice(s![.., 7..10]);
        let cur_scales = cur_log_scales.clone().clamp_max(MAX_SAFE_LOG_SCALE).exp();
        let cur_raw_opac = opacities.clone().select(0, split_idx.clone());

        let cur_opac = sigmoid(cur_raw_opac);
        let inv_opac: Tensor<1> = 1.0 - cur_opac;
        let new_opac: Tensor<1> = 1.0 - inv_opac.clamp_min(0.0).powf_scalar(FRAC_1_SQRT_2);
        let new_raw_opac =
            inv_sigmoid_tensor(new_opac.clamp(MIN_OPACITY_CLAMP, 1.0 - MIN_OPACITY_CLAMP));

        let k_safe = Tensor::<2>::from_data(
            TensorData::new(split_k_flat.clone(), [n_split, 3]),
            &inner_device,
        );
        let offset_factor = Tensor::<2>::from_data(
            TensorData::new(split_offset_flat.clone(), [n_split, 3]),
            &inner_device,
        );
        let offset_local = offset_factor * cur_scales;
        let offset_world = quaternion_vec_multiply(cur_rots.clone(), offset_local);
        let new_log_scales = cur_log_scales + k_safe.log();

        let parent_t = Tensor::cat(
            vec![
                cur_means.clone() - offset_world.clone(),
                cur_rots.clone(),
                new_log_scales.clone(),
            ],
            1,
        );
        transforms = transforms.select_assign(0, split_idx.clone(), parent_t, Assign);
        opacities = opacities.select_assign(0, split_idx.clone(), new_raw_opac.clone(), Assign);

        let child_t = Tensor::cat(vec![cur_means + offset_world, cur_rots, new_log_scales], 1);
        append_transforms.push(child_t);
        append_opac.push(new_raw_opac);
        Some(split_idx)
    } else {
        None
    };

    // Clone: duplicate small high-gradient Gaussians with a small deterministic
    // local offset so parent and clone diverge cleanly on the next step.
    if !clone_positions.is_empty() {
        let n_clone = clone_positions.len();
        let clone_idx = Tensor::<1, Int>::from_data(
            TensorData::new(clone_positions.clone(), [n_clone]),
            &inner_device,
        );
        let cur_t = transforms.clone().select(0, clone_idx.clone());
        let cur_means = cur_t.clone().slice(s![.., 0..3]);
        let cur_rots_raw = cur_t.clone().slice(s![.., 3..7]);
        let rot_norm = cur_rots_raw
            .clone()
            .powi_scalar(2)
            .sum_dim(1)
            .sqrt()
            .clamp_min(1e-32);
        let cur_rots = cur_rots_raw / rot_norm;
        let cur_log_scales = cur_t.slice(s![.., 7..10]);
        let cur_scales = cur_log_scales.clone().clamp_max(MAX_SAFE_LOG_SCALE).exp();
        let nudge_world = quaternion_vec_multiply(cur_rots.clone(), cur_scales.mul_scalar(0.15));
        let cloned_t = Tensor::cat(vec![cur_means + nudge_world, cur_rots, cur_log_scales], 1);
        let cloned_opac = opacities.clone().select(0, clone_idx);
        append_transforms.push(cloned_t);
        append_opac.push(cloned_opac);
    }

    if appended > 0 {
        let mut all_t = Vec::with_capacity(1 + append_transforms.len());
        all_t.push(transforms);
        all_t.extend(append_transforms);
        transforms = Tensor::cat(all_t, 0);

        let mut all_o = Vec::with_capacity(1 + append_opac.len());
        all_o.push(opacities);
        all_o.extend(append_opac);
        opacities = Tensor::cat(all_o, 0);
    }

    if opacity_reset {
        let cap = inv_sigmoid_scalar(ctx.config.opacity_reset_value);
        opacities = opacities.clamp_max(cap);
    }

    // Remap Adam moments in one fused pass (or strictly in-place when
    // `pruned_count == 0` and capacity already accommodates `final_n`).
    if adam_has_moments {
        let in_place_ok = !sanitize_single_fallback
            && pruned_count == 0
            && final_n <= cur_adam_cap
            && adam_target_cap == cur_adam_cap;
        if in_place_ok {
            ctx.adam.remap_pooled(
                &inner_device,
                n,
                final_n,
                adam_target_cap,
                0,
                None,
                split_tensor.as_ref(),
            );
        } else {
            let mut adam_src = vec![-1_i32; final_n];
            if !sanitize_single_fallback {
                for (kept_pos, &orig) in survivors.iter().enumerate() {
                    adam_src[kept_pos] = orig as i32;
                }
                for &kp in &split_positions {
                    adam_src[kp as usize] = -1;
                }
            }
            let adam_idx =
                Tensor::<1, Int>::from_data(TensorData::new(adam_src, [final_n]), &inner_device);
            ctx.adam.remap_pooled(
                &inner_device,
                n,
                final_n,
                adam_target_cap,
                if sanitize_single_fallback {
                    n
                } else {
                    pruned_count
                },
                Some(&adam_idx),
                split_tensor.as_ref(),
            );
        }
        if opacity_reset {
            ctx.adam.reset_opacity_moments(&inner_device, final_n);
        }
    }

    *ctx.bounds = compute_bounds_from_refine_plan(
        &transforms_host,
        &survivors,
        &split_positions,
        &split_k_flat,
        &split_offset_flat,
        &clone_positions,
        sanitize_single_fallback,
        center,
        extent,
        *ctx.bounds,
    );

    ctx.model.transforms = ctx
        .model
        .transforms
        .clone()
        .map(|_| Tensor::from_inner(transforms).require_grad());
    ctx.model.sh_coeffs = ctx
        .model
        .sh_coeffs
        .clone()
        .map(|_| Tensor::from_inner(sh_coeffs).require_grad());
    ctx.model.raw_opacities = ctx
        .model
        .raw_opacities
        .clone()
        .map(|_| Tensor::from_inner(opacities).require_grad());

    *ctx.param_charge = new_param_charge;
    if let Some(s_charge) = new_stats_charge {
        *ctx.stats_charge = Some(s_charge);
    }
    *ctx.adam_pool_charge = new_adam_pool_charge;
    stats.reset_for_capacity(final_n, stats_target_cap, &inner_device);
    *ctx.stats = Some(stats);
    drop(transient_densify);
    inner_device.memory_cleanup();

    Ok(Some(RefineSummary {
        step: ctx.step,
        before: n,
        pruned: pruned_count,
        adam_pruned,
        non_finite_pruned,
        cloned: clone_positions.len(),
        split: split_positions.len(),
        after: final_n,
        opacity_reset,
    }))
}

#[cfg(test)]
mod tests;
