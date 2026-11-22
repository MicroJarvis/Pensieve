//! Pixel score map → per-splat densify accum_weight (P5-F02 / S07.2 seam).
//!
//! C++ reference pin `9a24f099…`:
//! - `DensifyAccumMode::{None,Max,Sum,Avg}` (`Primitive.cuh:37-42`)
//! - Raster bwd: `w = alpha * T0`; Max/Sum/Avg of `map[pix] * w`
//!   (`RasterizationEval3DBwd_kernel.cuh:568-605`)
//! - Avg finalize: `num/den` in place (`DensifyScoring.cu:349-361`)
//!
//! Contributing layers match compositing / raster VJP acceptance
//! (`alpha > cutoff` and `next_T > early_out`). `DeviceF32` keeps num/den/max
//! in f32; `ReferenceF64` is diagnostic only. This path does **not** use
//! screen-gradient norms.
use crate::TrainingForwardState;
use crate::sort_raster::coverage_alpha;
use crate::tiles::error;
use spirula_core::{CancelToken, DomainError, ErrorCode};
use std::mem::size_of;

pub const RASTER_SCORE_CONTRACT_VERSION: u32 = 1;

fn range(field: &str) -> DomainError {
    error(
        ErrorCode::ValueOutOfRange,
        field,
        format!("raster score {field} out of range"),
    )
}

/// How pixel scores reduce to one value per source. Matches C++ enum values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DensifyAccumMode {
    None = 0,
    Max = 1,
    Sum = 2,
    Avg = 3,
}

impl DensifyAccumMode {
    pub fn parse(s: &str) -> Result<Self, DomainError> {
        match s {
            "none" => Ok(Self::None),
            "max" => Ok(Self::Max),
            "sum" => Ok(Self::Sum),
            "avg" | "average" | "mean" => Ok(Self::Avg),
            other => Err(error(
                ErrorCode::InvalidArgument,
                "densify_accum_mode",
                format!("unsupported densify_accum_mode: {other}"),
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Max => "max",
            Self::Sum => "sum",
            Self::Avg => "avg",
        }
    }

    pub fn lanes(self) -> usize {
        match self {
            Self::Avg => 2,
            _ => 1,
        }
    }
}

/// Provenance of the pixel map being consumed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScoreMapIdentity {
    /// Owner-published raw densify/score map (unprocessed).
    PublishedRaw,
    /// Explicit diagnostic / processed map; label must be non-empty.
    DiagnosticProcessed { label: String },
}

impl ScoreMapIdentity {
    pub fn validate(&self) -> Result<(), DomainError> {
        match self {
            Self::PublishedRaw => Ok(()),
            Self::DiagnosticProcessed { label } if !label.is_empty() => Ok(()),
            Self::DiagnosticProcessed { .. } => Err(error(
                ErrorCode::InvalidArgument,
                "score_map_identity",
                "diagnostic processed map requires a non-empty label",
            )),
        }
    }
}

/// Arithmetic used for coverage and densify reduction lanes.
///
/// - [`ReferenceF64`]: f64 coverage + f64 num/den/max (diagnostic; compositing/VJP).
/// - [`DeviceF32`]: f32 coverage **and** f32 num/den/max (matches WGSL / original
///   API reduction precision). Do not mix the two in one parity claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ScoreArithmetic {
    #[default]
    ReferenceF64,
    DeviceF32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasterScoreOptions {
    pub max_host_bytes: u64,
    /// Conservative tile-area visit bound: `Σ tile.count * tile_size²`
    /// (= `pairs * tile_size²` when every pair is binned). This is an upper
    /// bound on inner-loop iterations, not `processed_layers`.
    pub max_tile_area_visits: u64,
    /// When true, also track per-source peak `alpha*T` (C++ max_weight path).
    pub track_max_weight: bool,
    pub arithmetic: ScoreArithmetic,
}

impl Default for RasterScoreOptions {
    fn default() -> Self {
        Self {
            max_host_bytes: 256 << 20,
            max_tile_area_visits: 100_000_000,
            track_max_weight: true,
            arithmetic: ScoreArithmetic::ReferenceF64,
        }
    }
}

/// Upper bound on per-pixel pair probes: each tile's pairs are visited once
/// per pixel in that tile (`count * tile_size²`), summed over tiles.
pub fn tile_area_visit_bound(sorted: &crate::SortedRaster) -> Result<u64, DomainError> {
    tile_order_visit_bound(sorted.order())
}

pub(crate) fn tile_order_visit_bound(
    sorted: crate::sort_raster::TileOrder<'_>,
) -> Result<u64, DomainError> {
    let area = u64::from(sorted.tile_size)
        .checked_mul(u64::from(sorted.tile_size))
        .ok_or_else(|| range("tile_area"))?;
    let mut total = 0u64;
    for tr in sorted.tile_ranges {
        let add = u64::from(tr.count)
            .checked_mul(area)
            .ok_or_else(|| range("tile_area_visits"))?;
        total = total
            .checked_add(add)
            .ok_or_else(|| range("tile_area_visits"))?;
    }
    // Equivalent closed form when pairs are fully accounted in ranges.
    let closed = (sorted.pairs.len() as u64)
        .checked_mul(area)
        .ok_or_else(|| range("tile_area_visits"))?;
    if total != closed {
        return Err(error(
            ErrorCode::InvalidArgument,
            "tile_ranges",
            "tile range counts disagree with pair buffer length",
        ));
    }
    Ok(total)
}

fn host_byte_bounds(
    n: usize,
    mode: DensifyAccumMode,
    map_bytes: usize,
    pairs: u64,
) -> Result<(u64, u64), DomainError> {
    let score_bytes = n
        .checked_mul(size_of::<SourceRasterScore>())
        .ok_or_else(|| range("host_bytes"))?;
    let avg_bytes = if mode == DensifyAccumMode::Avg {
        n.checked_mul(2 * size_of::<f64>())
            .ok_or_else(|| range("host_bytes"))?
    } else {
        0
    };
    let retained = (score_bytes
        .checked_add(avg_bytes)
        .and_then(|v| v.checked_add(map_bytes))
        .and_then(|v| v.checked_add(512))
        .ok_or_else(|| range("host_bytes"))?) as u64;
    let peak = retained
        .checked_mul(2)
        .and_then(|v| v.checked_add(pairs.saturating_mul(16)))
        .and_then(|v| v.checked_add(8192))
        .ok_or_else(|| range("host_bytes"))?;
    Ok((retained, peak))
}

fn zeroed_f32(count: usize) -> Result<Vec<f32>, DomainError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "score_scratch",
            "raster score scratch reserve failed",
        )
    })?;
    values.resize(count, 0.0);
    Ok(values)
}

fn coverage_alpha_f32(
    projected: crate::ProjectedTileSplat,
    pixel: [f32; 2],
) -> Result<f32, DomainError> {
    let opacity = projected.opacity as f32;
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(range("raster_opacity"));
    }
    let xx = projected.covariance[0] as f32;
    let xy = projected.covariance[1] as f32;
    let yy = projected.covariance[2] as f32;
    let det = xx * yy - xy * xy;
    let dx = (projected.pixel[0] as f32) - pixel[0];
    let dy = (projected.pixel[1] as f32) - pixel[1];
    let sigma = 0.5 * ((yy / det) * dx * dx + (xx / det) * dy * dy) - (xy / det) * dx * dy;
    if !det.is_finite() || det <= 0.0 || !sigma.is_finite() {
        return Err(range("raster_sigma"));
    }
    if sigma < 0.0 {
        return Ok(0.0);
    }
    let alpha = opacity * (-sigma).exp();
    if !alpha.is_finite() {
        return Err(range("raster_alpha"));
    }
    Ok(alpha.min(0.999))
}

#[derive(Clone, Debug, PartialEq)]
pub struct SourceRasterScore {
    pub source_index: u32,
    /// Accumulated densify weight (Avg: quotient after finalize, else raw).
    pub accum_weight: f64,
    /// Peak visibility `alpha*T` when tracking is enabled; else 0.
    pub max_weight: f64,
    pub contributing_pixels: u32,
}

#[derive(Clone, Debug)]
pub struct RasterScoreOutput {
    pub contract_version: u32,
    pub mode: DensifyAccumMode,
    pub identity: ScoreMapIdentity,
    /// Which arithmetic produced these scores (f64 diagnostic vs f32 device).
    pub arithmetic: ScoreArithmetic,
    pub width: u32,
    pub height: u32,
    pub scores: Vec<SourceRasterScore>,
    /// Avg numerator/denominator prior to finalize (empty for other modes).
    /// For [`ScoreArithmetic::DeviceF32`], values are f32 results promoted to f64.
    pub avg_num: Vec<f64>,
    pub avg_den: Vec<f64>,
    pub processed_pixels: u64,
    pub processed_layers: u64,
    pub cutoff_skipped_layers: u64,
    pub early_out_pixels: u64,
    pub retained_host_bytes: u64,
    pub host_peak_bound_bytes: u64,
}

impl RasterScoreOutput {
    pub fn validate(&self, source_count: usize) -> Result<(), DomainError> {
        self.validate_cancellable(source_count, &CancelToken::new())
    }

    /// Validate large source arrays with the caller's cooperative cancellation.
    pub fn validate_cancellable(
        &self,
        source_count: usize,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        if self.contract_version != RASTER_SCORE_CONTRACT_VERSION {
            return Err(error(
                ErrorCode::UnsupportedVersion,
                "raster_score_version",
                "unsupported raster score contract",
            ));
        }
        self.identity.validate()?;
        if self.width == 0 || self.height == 0 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "extent",
                "raster score width/height must be nonzero",
            ));
        }
        if self.scores.len() != source_count {
            return Err(error(
                ErrorCode::InvalidArgument,
                "scores",
                "score count must match full source count",
            ));
        }
        if self.mode == DensifyAccumMode::Avg {
            if self.avg_num.len() != source_count || self.avg_den.len() != source_count {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "avg_lanes",
                    "avg mode requires planar num/den lanes",
                ));
            }
            for (i, (&num, &den)) in self.avg_num.iter().zip(&self.avg_den).enumerate() {
                if i.is_multiple_of(256) {
                    cancel.check()?;
                }
                if !num.is_finite() || !den.is_finite() || den < 0.0 {
                    return Err(error(
                        ErrorCode::ValueOutOfRange,
                        "avg_lanes",
                        "avg num/den must be finite with nonnegative denominator",
                    ));
                }
            }
        } else if !self.avg_num.is_empty() || !self.avg_den.is_empty() {
            return Err(error(
                ErrorCode::InvalidArgument,
                "avg_lanes",
                "non-avg mode must leave planar lanes empty",
            ));
        }
        let mut contrib_sum = 0u64;
        for (i, s) in self.scores.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            if s.source_index as usize != i
                || !s.accum_weight.is_finite()
                || !s.max_weight.is_finite()
                || s.max_weight < 0.0
                || s.max_weight > 1.0001
            {
                return Err(error(
                    ErrorCode::ValueOutOfRange,
                    "source_score",
                    "invalid per-source raster score",
                ));
            }
            contrib_sum = contrib_sum
                .checked_add(u64::from(s.contributing_pixels))
                .ok_or_else(|| range("contributing_pixels"))?;
        }
        if contrib_sum != self.processed_layers {
            return Err(error(
                ErrorCode::InvalidArgument,
                "processed_layers",
                "processed_layers must equal sum of per-source contributing_pixels",
            ));
        }
        let pixels = u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .ok_or_else(|| range("pixels"))?;
        if self.processed_pixels != pixels
            || self.early_out_pixels > pixels
            || self.host_peak_bound_bytes < self.retained_host_bytes
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "counters",
                "raster score counters or byte bounds are inconsistent",
            ));
        }
        cancel.check()
    }

    fn retained_from_capacities(&self) -> u64 {
        let scores = self.scores.capacity() * size_of::<SourceRasterScore>();
        let avg = (self.avg_num.capacity() + self.avg_den.capacity()) * size_of::<f64>();
        (scores + avg + 512) as u64
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_layer_f64(
    mode: DensifyAccumMode,
    track_max_weight: bool,
    src: usize,
    map_v: f64,
    w: f64,
    num: &mut [f64],
    den: &mut [f64],
    max_w: &mut [f64],
    contrib: &mut [u32],
    processed_layers: &mut u64,
) -> Result<(), DomainError> {
    let term = map_v * w;
    if !term.is_finite() || !w.is_finite() {
        return Err(range("accum_term"));
    }
    match mode {
        DensifyAccumMode::Max => {
            num[src] = num[src].max(term);
        }
        DensifyAccumMode::Sum => {
            num[src] += term;
        }
        DensifyAccumMode::Avg => {
            num[src] += term;
            den[src] += w;
        }
        DensifyAccumMode::None => unreachable!(),
    }
    if track_max_weight {
        max_w[src] = max_w[src].max(w);
    }
    contrib[src] = contrib[src].saturating_add(1);
    *processed_layers += 1;
    Ok(())
}

/// Original / WGSL reduction: all products and lane updates stay in f32.
#[allow(clippy::too_many_arguments)]
fn accumulate_layer_f32(
    mode: DensifyAccumMode,
    track_max_weight: bool,
    src: usize,
    map_v: f32,
    w: f32,
    num: &mut [f32],
    den: &mut [f32],
    max_w: &mut [f32],
    contrib: &mut [u32],
    processed_layers: &mut u64,
) -> Result<(), DomainError> {
    let term = map_v * w;
    if !term.is_finite() || !w.is_finite() {
        return Err(range("accum_term"));
    }
    match mode {
        DensifyAccumMode::Max => {
            num[src] = num[src].max(term);
        }
        DensifyAccumMode::Sum => {
            num[src] += term;
        }
        DensifyAccumMode::Avg => {
            num[src] += term;
            den[src] += w;
        }
        DensifyAccumMode::None => unreachable!(),
    }
    if track_max_weight {
        max_w[src] = max_w[src].max(w);
    }
    contrib[src] = contrib[src].saturating_add(1);
    *processed_layers += 1;
    Ok(())
}

pub struct CpuRasterScore;

impl CpuRasterScore {
    /// Consume a pixel score map into per-source densify statistics.
    pub fn run(
        state: &TrainingForwardState,
        score_map: &[f32],
        mode: DensifyAccumMode,
        identity: ScoreMapIdentity,
        options: RasterScoreOptions,
        cancel: &CancelToken,
    ) -> Result<RasterScoreOutput, DomainError> {
        cancel.check()?;
        identity.validate()?;
        if mode == DensifyAccumMode::None {
            return Err(error(
                ErrorCode::InvalidArgument,
                "densify_accum_mode",
                "raster score consumption requires Max/Sum/Avg (None rejects)",
            ));
        }
        let (Some(bins), Some(sorted)) = (&state.bins, &state.sorted) else {
            return Err(error(
                ErrorCode::InvalidArgument,
                "state",
                "raster score requires saved forward intermediates",
            ));
        };
        state.validate()?;
        let pixels = (state.width as usize)
            .checked_mul(state.height as usize)
            .ok_or_else(|| range("pixels"))?;
        if score_map.len() != pixels {
            return Err(error(
                ErrorCode::InvalidArgument,
                "score_map",
                format!(
                    "score map length {} != width*height {}",
                    score_map.len(),
                    pixels
                ),
            ));
        }
        if score_map.iter().any(|v| !v.is_finite()) {
            return Err(range("score_map_nonfinite"));
        }
        let n = bins.projected.len();
        let pairs = sorted.pairs.len() as u64;
        let visits = tile_area_visit_bound(sorted)?;
        if visits > options.max_tile_area_visits {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "tile_area_visits",
                format!(
                    "conservative tile-area visit bound {visits} exceeds budget {}",
                    options.max_tile_area_visits
                ),
            ));
        }
        let (retained_bound, peak) =
            host_byte_bounds(n, mode, std::mem::size_of_val(score_map), pairs)?;
        if peak > options.max_host_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "host_bytes",
                format!(
                    "raster score peak needs {peak} bytes, budget is {}",
                    options.max_host_bytes
                ),
            ));
        }

        let cutoff_f64 = state.image.alpha_cutoff;
        let early_f64 = state.image.early_out_transmittance;
        let cutoff_f32 = cutoff_f64 as f32;
        let early_f32 = early_f64 as f32;
        if options.arithmetic == ScoreArithmetic::DeviceF32
            && (!cutoff_f32.is_finite() || !early_f32.is_finite())
        {
            return Err(range("f32_threshold"));
        }

        let mut contrib = vec![0u32; n];
        let mut processed_layers = 0u64;
        let mut cutoff_skipped = 0u64;
        let mut early_out_pixels = 0u64;
        let mut scores = Vec::new();
        scores
            .try_reserve_exact(n)
            .map_err(|_| error(ErrorCode::AllocationFailed, "scores", "score reserve"))?;
        let (avg_num, avg_den) = match options.arithmetic {
            ScoreArithmetic::ReferenceF64 => {
                let mut num = vec![0.0_f64; n];
                let mut den = if mode == DensifyAccumMode::Avg {
                    vec![0.0_f64; n]
                } else {
                    Vec::new()
                };
                let mut max_w = vec![0.0_f64; n];
                for (pixel_index, &map_v) in score_map.iter().enumerate() {
                    cancel.check()?;
                    let x = (pixel_index as u32) % state.width;
                    let y = (pixel_index as u32) / state.width;
                    let tile = (y / sorted.tile_size) * bins.tiles_x + (x / sorted.tile_size);
                    let tile_range = sorted.tile_ranges[tile as usize];
                    let end = (tile_range.start + tile_range.count) as usize;
                    let px = [f64::from(x) + 0.5, f64::from(y) + 0.5];
                    let mut t = 1.0_f64;
                    for (layer_index, pair) in sorted.pairs[tile_range.start as usize..end]
                        .iter()
                        .enumerate()
                    {
                        if layer_index % 256 == 0 {
                            cancel.check()?;
                        }
                        let projected = bins.projected[pair.source_index as usize]
                            .as_ref()
                            .ok_or_else(|| range("pair_source"))?;
                        let alpha = coverage_alpha(*projected, px)?;
                        if alpha <= cutoff_f64 {
                            cutoff_skipped += 1;
                            continue;
                        }
                        let next_t = t * (1.0 - alpha);
                        if !next_t.is_finite() {
                            return Err(range("transmittance"));
                        }
                        if next_t <= early_f64 {
                            early_out_pixels += 1;
                            break;
                        }
                        accumulate_layer_f64(
                            mode,
                            options.track_max_weight,
                            pair.source_index as usize,
                            f64::from(map_v),
                            t * alpha,
                            &mut num,
                            &mut den,
                            &mut max_w,
                            &mut contrib,
                            &mut processed_layers,
                        )?;
                        t = next_t;
                    }
                }
                match mode {
                    DensifyAccumMode::Avg => {
                        for i in 0..n {
                            scores.push(SourceRasterScore {
                                source_index: i as u32,
                                accum_weight: if den[i] > 0.0 { num[i] / den[i] } else { 0.0 },
                                max_weight: max_w[i],
                                contributing_pixels: contrib[i],
                            });
                        }
                        (num, den)
                    }
                    _ => {
                        for i in 0..n {
                            scores.push(SourceRasterScore {
                                source_index: i as u32,
                                accum_weight: num[i],
                                max_weight: max_w[i],
                                contributing_pixels: contrib[i],
                            });
                        }
                        (Vec::new(), Vec::new())
                    }
                }
            }
            ScoreArithmetic::DeviceF32 => {
                // True f32 reduction lanes (WGSL / original API precision).
                let mut num = zeroed_f32(n)?;
                let mut den = if mode == DensifyAccumMode::Avg {
                    zeroed_f32(n)?
                } else {
                    Vec::new()
                };
                let mut max_w = zeroed_f32(n)?;
                // Original raster backward reduces each source over an 8x8
                // micro-tile before its global atomic. Keep those f32 partials;
                // a scene-wide row-major sum is a different rounding sequence.
                // Smaller diagnostic bin sizes retain their own tile boundary.
                let edge = sorted.tile_size.min(8);
                let mut local_num = zeroed_f32(n)?;
                let mut local_den = if mode == DensifyAccumMode::Avg {
                    zeroed_f32(n)?
                } else {
                    Vec::new()
                };
                for by in (0..state.height).step_by(edge as usize) {
                    for bx in (0..state.width).step_by(edge as usize) {
                        cancel.check()?;
                        let tile = (by / sorted.tile_size) * bins.tiles_x + bx / sorted.tile_size;
                        let tile_range = sorted.tile_ranges[tile as usize];
                        let end = (tile_range.start + tile_range.count) as usize;
                        for y in by..(by + edge).min(state.height) {
                            for x in bx..(bx + edge).min(state.width) {
                                let map_v = score_map[(y * state.width + x) as usize];
                                let px = [x as f32 + 0.5, y as f32 + 0.5];
                                let mut t = 1.0_f32;
                                for (layer_index, pair) in sorted.pairs
                                    [tile_range.start as usize..end]
                                    .iter()
                                    .enumerate()
                                {
                                    if layer_index % 256 == 0 {
                                        cancel.check()?;
                                    }
                                    let projected = bins.projected[pair.source_index as usize]
                                        .as_ref()
                                        .ok_or_else(|| range("pair_source"))?;
                                    let alpha = coverage_alpha_f32(*projected, px)?;
                                    if alpha <= cutoff_f32 {
                                        cutoff_skipped += 1;
                                        continue;
                                    }
                                    let next_t = t * (1.0 - alpha);
                                    if !next_t.is_finite() {
                                        return Err(range("transmittance"));
                                    }
                                    if next_t <= early_f32 {
                                        early_out_pixels += 1;
                                        break;
                                    }
                                    accumulate_layer_f32(
                                        mode,
                                        options.track_max_weight,
                                        pair.source_index as usize,
                                        map_v,
                                        t * alpha,
                                        &mut local_num,
                                        &mut local_den,
                                        &mut max_w,
                                        &mut contrib,
                                        &mut processed_layers,
                                    )?;
                                    t = next_t;
                                }
                            }
                        }
                        for (index, pair) in sorted.pairs[tile_range.start as usize..end]
                            .iter()
                            .enumerate()
                        {
                            if index.is_multiple_of(256) {
                                cancel.check()?;
                            }
                            let i = pair.source_index as usize;
                            match mode {
                                DensifyAccumMode::Max => num[i] = num[i].max(local_num[i]),
                                DensifyAccumMode::Sum => num[i] += local_num[i],
                                DensifyAccumMode::Avg => {
                                    num[i] += local_num[i];
                                    den[i] += local_den[i];
                                    local_den[i] = 0.0;
                                }
                                DensifyAccumMode::None => unreachable!(),
                            }
                            local_num[i] = 0.0;
                        }
                    }
                }
                match mode {
                    DensifyAccumMode::Avg => {
                        let mut avg_num = Vec::with_capacity(n);
                        let mut avg_den = Vec::with_capacity(n);
                        for i in 0..n {
                            let quot = if den[i] > 0.0 { num[i] / den[i] } else { 0.0 };
                            scores.push(SourceRasterScore {
                                source_index: i as u32,
                                accum_weight: f64::from(quot),
                                max_weight: f64::from(max_w[i]),
                                contributing_pixels: contrib[i],
                            });
                            avg_num.push(f64::from(num[i]));
                            avg_den.push(f64::from(den[i]));
                        }
                        (avg_num, avg_den)
                    }
                    _ => {
                        for i in 0..n {
                            scores.push(SourceRasterScore {
                                source_index: i as u32,
                                accum_weight: f64::from(num[i]),
                                max_weight: f64::from(max_w[i]),
                                contributing_pixels: contrib[i],
                            });
                        }
                        (Vec::new(), Vec::new())
                    }
                }
            }
        };

        let mut output = RasterScoreOutput {
            contract_version: RASTER_SCORE_CONTRACT_VERSION,
            mode,
            identity,
            arithmetic: options.arithmetic,
            width: state.width,
            height: state.height,
            scores,
            avg_num,
            avg_den,
            processed_pixels: pixels as u64,
            processed_layers,
            cutoff_skipped_layers: cutoff_skipped,
            early_out_pixels,
            retained_host_bytes: retained_bound,
            host_peak_bound_bytes: peak,
        };
        // Publish actual Vec capacities (may exceed exact n after reserve_exact).
        output.retained_host_bytes = output.retained_from_capacities().max(retained_bound);
        if output.retained_host_bytes > output.host_peak_bound_bytes {
            output.host_peak_bound_bytes = output.retained_host_bytes;
        }
        output.validate(n)?;
        cancel.check()?;
        Ok(output)
    }

    /// Fold a second camera/frame into an existing Max/Sum buffer (caller-owned).
    /// Avg must keep planar num/den and call [`finalize_avg`] once at the end.
    pub fn accumulate_frame(
        dest: &mut [f64],
        dest_den: &mut [f64],
        dest_max_w: &mut [f64],
        frame: &RasterScoreOutput,
    ) -> Result<(), DomainError> {
        if dest.len() != frame.scores.len() {
            return Err(error(
                ErrorCode::InvalidArgument,
                "accum_buffer",
                "destination length mismatches frame source count",
            ));
        }
        match frame.mode {
            DensifyAccumMode::Max => {
                for (d, s) in dest.iter_mut().zip(&frame.scores) {
                    *d = d.max(s.accum_weight);
                }
            }
            DensifyAccumMode::Sum => {
                for (d, s) in dest.iter_mut().zip(&frame.scores) {
                    *d += s.accum_weight;
                }
            }
            DensifyAccumMode::Avg => {
                if dest_den.len() != frame.avg_den.len() || frame.avg_num.len() != dest.len() {
                    return Err(error(
                        ErrorCode::InvalidArgument,
                        "avg_lanes",
                        "avg accumulate requires planar num/den",
                    ));
                }
                for i in 0..dest.len() {
                    dest[i] += frame.avg_num[i];
                    dest_den[i] += frame.avg_den[i];
                }
            }
            DensifyAccumMode::None => {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "mode",
                    "cannot accumulate None mode",
                ));
            }
        }
        if dest_max_w.len() == frame.scores.len() {
            for (d, s) in dest_max_w.iter_mut().zip(&frame.scores) {
                *d = d.max(s.max_weight);
            }
        }
        Ok(())
    }

    pub fn finalize_avg(num: &mut [f64], den: &[f64]) -> Result<(), DomainError> {
        if num.len() != den.len() {
            return Err(error(
                ErrorCode::InvalidArgument,
                "avg_finalize",
                "num/den length mismatch",
            ));
        }
        for (n, &d) in num.iter_mut().zip(den) {
            *n = if d > 0.0 { *n / d } else { 0.0 };
            if !n.is_finite() {
                return Err(range("avg_finalize"));
            }
        }
        Ok(())
    }

    /// Staged/nonresident DeviceF32 lane fold (`EngineTrainStep::_fold_accum_weight`).
    ///
    /// Max → f32 max; Sum/Avg → sequential f32 add. Avg folds **planar** num/den
    /// and must call [`Self::finalize_avg_f32`] once after the batch. This is **not** a
    /// source-bound aggregator: model/step/ordered frame IDs belong on the owner
    /// publication contract. Requires a validated [`ScoreArithmetic::DeviceF32`]
    /// frame and finite destinations; on `Err` leaves `dest_num`/`dest_den`
    /// unchanged. Scratch allocation is bounded by `max_host_bytes`.
    pub fn accumulate_device_f32_frame(
        dest_num: &mut [f32],
        dest_den: &mut [f32],
        frame: &RasterScoreOutput,
        cancel: &CancelToken,
        max_host_bytes: u64,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        if frame.arithmetic != ScoreArithmetic::DeviceF32 {
            return Err(error(
                ErrorCode::InvalidArgument,
                "arithmetic",
                "production fold requires DeviceF32 frames; ReferenceF64 is diagnostic only",
            ));
        }
        frame.validate_cancellable(dest_num.len(), cancel)?;
        require_finite_dest(dest_num, "accum_dest_num", cancel)?;
        match frame.mode {
            DensifyAccumMode::None => {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "mode",
                    "cannot fold None mode",
                ));
            }
            DensifyAccumMode::Avg => {
                if dest_den.len() != dest_num.len() {
                    return Err(error(
                        ErrorCode::InvalidArgument,
                        "avg_lanes",
                        "avg DeviceF32 fold requires planar num/den destinations",
                    ));
                }
                require_finite_nonneg_dest(dest_den, "accum_dest_den", cancel)?;
            }
            DensifyAccumMode::Max | DensifyAccumMode::Sum => {}
        }
        let scratch_bytes =
            device_f32_fold_scratch_bytes(dest_num.len(), frame.mode == DensifyAccumMode::Avg)?;
        if scratch_bytes > max_host_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "DeviceF32 fold scratch exceeds admitted host budget",
            ));
        }
        let mut next_num = Vec::new();
        next_num.try_reserve_exact(dest_num.len()).map_err(|_| {
            error(
                ErrorCode::AllocationFailed,
                "accum_buffer",
                "DeviceF32 fold scratch reserve failed",
            )
        })?;
        if next_num.capacity() != dest_num.len() {
            return Err(error(
                ErrorCode::AllocationFailed,
                "accum_buffer",
                "DeviceF32 fold scratch capacity exceeds admitted bound",
            ));
        }
        for chunk in dest_num.chunks(256) {
            cancel.check()?;
            next_num.extend_from_slice(chunk);
        }
        let mut next_den = Vec::new();
        if frame.mode == DensifyAccumMode::Avg {
            next_den.try_reserve_exact(dest_den.len()).map_err(|_| {
                error(
                    ErrorCode::AllocationFailed,
                    "accum_buffer",
                    "DeviceF32 fold den scratch reserve failed",
                )
            })?;
            if next_den.capacity() != dest_den.len() {
                return Err(error(
                    ErrorCode::AllocationFailed,
                    "accum_buffer",
                    "DeviceF32 fold den scratch capacity exceeds admitted bound",
                ));
            }
            for chunk in dest_den.chunks(256) {
                cancel.check()?;
                next_den.extend_from_slice(chunk);
            }
        }
        match frame.mode {
            DensifyAccumMode::Max => {
                for (i, (d, s)) in next_num.iter_mut().zip(&frame.scores).enumerate() {
                    if i.is_multiple_of(256) {
                        cancel.check()?;
                    }
                    let v = exact_device_f32(s.accum_weight)?;
                    *d = d.max(v);
                }
            }
            DensifyAccumMode::Sum => {
                for (i, (d, s)) in next_num.iter_mut().zip(&frame.scores).enumerate() {
                    if i.is_multiple_of(256) {
                        cancel.check()?;
                    }
                    let v = exact_device_f32(s.accum_weight)?;
                    *d += v;
                    if !d.is_finite() {
                        return Err(range("accum_term"));
                    }
                }
            }
            DensifyAccumMode::Avg => {
                for i in 0..next_num.len() {
                    if i.is_multiple_of(256) {
                        cancel.check()?;
                    }
                    let num = exact_device_f32(frame.avg_num[i])?;
                    let den = exact_device_f32(frame.avg_den[i])?;
                    next_num[i] += num;
                    next_den[i] += den;
                    if !next_num[i].is_finite() || !next_den[i].is_finite() {
                        return Err(range("accum_term"));
                    }
                }
            }
            DensifyAccumMode::None => unreachable!("rejected above"),
        }
        cancel.check()?;
        // Exclusive, infallible commit: cancellation is observed before copying
        // either lane so callers never receive a partially committed pair.
        dest_num.copy_from_slice(&next_num);
        if frame.mode == DensifyAccumMode::Avg {
            dest_den.copy_from_slice(&next_den);
        }
        Ok(())
    }

    /// Finalize planar Avg lanes in f32 (`den > 0 ? num/den : 0`).
    /// Rejects negative denominators. On `Err`, leaves `num` unchanged.
    /// Scratch allocation is bounded by `max_host_bytes`.
    pub fn finalize_avg_f32(
        num: &mut [f32],
        den: &[f32],
        cancel: &CancelToken,
        max_host_bytes: u64,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        if num.len() != den.len() {
            return Err(error(
                ErrorCode::InvalidArgument,
                "avg_finalize",
                "num/den length mismatch",
            ));
        }
        let scratch_bytes = (num.len() as u64)
            .checked_mul(size_of::<f32>() as u64)
            .ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "avg_finalize",
                    "DeviceF32 finalize scratch size overflow",
                )
            })?;
        if scratch_bytes > max_host_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "DeviceF32 finalize scratch exceeds admitted host budget",
            ));
        }
        let mut next = Vec::new();
        next.try_reserve_exact(num.len()).map_err(|_| {
            error(
                ErrorCode::AllocationFailed,
                "avg_finalize",
                "DeviceF32 finalize scratch reserve failed",
            )
        })?;
        if next.capacity() != num.len() {
            return Err(error(
                ErrorCode::AllocationFailed,
                "avg_finalize",
                "DeviceF32 finalize scratch capacity exceeds admitted bound",
            ));
        }
        for (i, (&n, &d)) in num.iter().zip(den).enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            if !n.is_finite() || !d.is_finite() {
                return Err(range("avg_finalize"));
            }
            if d < 0.0 {
                return Err(error(
                    ErrorCode::ValueOutOfRange,
                    "avg_finalize",
                    "avg denominator must be nonnegative",
                ));
            }
            let q = if d > 0.0 { n / d } else { 0.0 };
            if !q.is_finite() {
                return Err(range("avg_finalize"));
            }
            next.push(q);
        }
        cancel.check()?;
        // Infallible commit after the last cancellation boundary.
        num.copy_from_slice(&next);
        Ok(())
    }
}

fn require_finite_dest(dest: &[f32], field: &str, cancel: &CancelToken) -> Result<(), DomainError> {
    for chunk in dest.chunks(256) {
        cancel.check()?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                field,
                "DeviceF32 fold destination must be finite",
            ));
        }
    }
    Ok(())
}

fn require_finite_nonneg_dest(
    dest: &[f32],
    field: &str,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    require_finite_dest(dest, field, cancel)?;
    for chunk in dest.chunks(256) {
        cancel.check()?;
        if chunk.iter().any(|v| *v < 0.0) {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                field,
                "DeviceF32 Avg destination denominator must be nonnegative",
            ));
        }
    }
    Ok(())
}

fn device_f32_fold_scratch_bytes(len: usize, with_den: bool) -> Result<u64, DomainError> {
    let lanes = if with_den { 2u64 } else { 1u64 };
    (len as u64)
        .checked_mul(lanes)
        .and_then(|v| v.checked_mul(size_of::<f32>() as u64))
        .ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "accum_buffer",
                "DeviceF32 fold scratch size overflow",
            )
        })
}

/// DeviceF32 lanes are f32 values promoted to f64. Reject forged non-f32 payloads.
fn exact_device_f32(v: f64) -> Result<f32, DomainError> {
    let f = v as f32;
    if !f.is_finite() || f64::from(f) != v {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "device_f32",
            "DeviceF32 fold requires exact f32-representable lane values",
        ));
    }
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ColorSpace, CompositeOptions, CpuTrainingForward, ForwardStatePolicy, RenderPrimitive,
        RenderRequest, RenderThresholds, TrainingForwardOptions,
    };
    use spirula_core::{
        CameraPose, GaussianSplat, OpenCvDistortion, PinholeCamera, Quat, SplatSet, try_vec3,
    };

    fn request_two_overlap() -> RenderRequest {
        let camera = PinholeCamera::try_new(
            8,
            6,
            20.0,
            20.0,
            4.0,
            3.0,
            OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
            CameraPose::identity(),
        )
        .unwrap();
        let a = GaussianSplat::try_new(
            try_vec3(-0.05, 0.0, -1.0).unwrap(),
            Quat::identity(),
            try_vec3(-1.9, -1.9, -1.9).unwrap(),
            2.2,
            try_vec3(0.2, 0.1, 0.0).unwrap(),
        )
        .unwrap();
        let b = GaussianSplat::try_new(
            try_vec3(0.05, 0.0, -1.2).unwrap(),
            Quat::identity(),
            try_vec3(-1.9, -1.9, -1.9).unwrap(),
            1.8,
            try_vec3(0.0, 0.2, 0.1).unwrap(),
        )
        .unwrap();
        RenderRequest::try_new(
            camera,
            SplatSet::try_from_splats(vec![a, b]).unwrap(),
            RenderPrimitive::Gaussian3d,
            ColorSpace::LinearRgb,
            0,
            RenderThresholds {
                alpha_cutoff: 1e-4,
                early_out_transmittance: 1e-4,
            },
        )
        .unwrap()
    }

    fn forward(req: &RenderRequest) -> TrainingForwardState {
        CpuTrainingForward::run(
            req,
            TrainingForwardOptions {
                state_policy: ForwardStatePolicy::Save,
                composite: CompositeOptions::default(),
                max_state_host_bytes: 64 << 20,
            },
        )
        .unwrap()
    }

    #[test]
    fn ones_map_avg_normalizes_covered_sources() {
        let req = request_two_overlap();
        let state = forward(&req);
        let map = vec![1.0_f32; (state.width * state.height) as usize];
        let out = CpuRasterScore::run(
            &state,
            &map,
            DensifyAccumMode::Avg,
            ScoreMapIdentity::DiagnosticProcessed {
                label: "ones".into(),
            },
            RasterScoreOptions::default(),
            &CancelToken::new(),
        )
        .unwrap();
        for s in &out.scores {
            if s.contributing_pixels > 0 {
                assert!(
                    (s.accum_weight - 1.0).abs() < 1e-9,
                    "avg ones → 1, got {}",
                    s.accum_weight
                );
            }
        }
    }

    #[test]
    fn constant_map_is_linear_in_ones_peak() {
        let req = request_two_overlap();
        let state = forward(&req);
        let n = (state.width * state.height) as usize;
        let ones = CpuRasterScore::run(
            &state,
            &vec![1.0; n],
            DensifyAccumMode::Sum,
            ScoreMapIdentity::PublishedRaw,
            RasterScoreOptions::default(),
            &CancelToken::new(),
        )
        .unwrap();
        let c = 0.7_f32;
        let scaled = CpuRasterScore::run(
            &state,
            &vec![c; n],
            DensifyAccumMode::Sum,
            ScoreMapIdentity::PublishedRaw,
            RasterScoreOptions::default(),
            &CancelToken::new(),
        )
        .unwrap();
        for (a, b) in ones.scores.iter().zip(&scaled.scores) {
            let want = a.accum_weight * f64::from(c);
            assert!(
                (b.accum_weight - want).abs() <= 1e-9 * want.max(1.0),
                "linearity broke: {} vs {want}",
                b.accum_weight
            );
        }
    }

    #[test]
    fn mismatched_map_and_none_mode_reject() {
        let req = request_two_overlap();
        let state = forward(&req);
        let err = CpuRasterScore::run(
            &state,
            &[1.0],
            DensifyAccumMode::Sum,
            ScoreMapIdentity::PublishedRaw,
            RasterScoreOptions::default(),
            &CancelToken::new(),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidArgument);
        let err = CpuRasterScore::run(
            &state,
            &vec![1.0; (state.width * state.height) as usize],
            DensifyAccumMode::None,
            ScoreMapIdentity::PublishedRaw,
            RasterScoreOptions::default(),
            &CancelToken::new(),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidArgument);
    }

    fn forged_device_frame(
        version: u32,
        mode: DensifyAccumMode,
        accum: f64,
        avg_num: Vec<f64>,
        avg_den: Vec<f64>,
    ) -> RasterScoreOutput {
        RasterScoreOutput {
            contract_version: version,
            mode,
            identity: ScoreMapIdentity::PublishedRaw,
            arithmetic: ScoreArithmetic::DeviceF32,
            width: 1,
            height: 1,
            scores: vec![SourceRasterScore {
                source_index: 0,
                accum_weight: accum,
                max_weight: 0.5,
                contributing_pixels: 1,
            }],
            avg_num,
            avg_den,
            processed_pixels: 1,
            processed_layers: 1,
            cutoff_skipped_layers: 0,
            early_out_pixels: 0,
            retained_host_bytes: 64,
            host_peak_bound_bytes: 128,
        }
    }

    #[test]
    fn device_f32_fold_rejects_forged_frames_without_mutating() {
        let cancel = CancelToken::new();
        let mut num = [2.0_f32];
        let mut den = [1.0_f32];
        // Negative Avg denominator (validate rejects; dest unchanged).
        let neg = forged_device_frame(
            RASTER_SCORE_CONTRACT_VERSION,
            DensifyAccumMode::Avg,
            0.0,
            vec![2.0],
            vec![-1.0],
        );
        let budget = 64;
        assert_eq!(
            CpuRasterScore::accumulate_device_f32_frame(&mut num, &mut den, &neg, &cancel, budget)
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange
        );
        assert_eq!(num, [2.0]);
        assert_eq!(den, [1.0]);
        // Wrong contract version.
        let bad_ver = forged_device_frame(0, DensifyAccumMode::Sum, 1.0, vec![], vec![]);
        assert_eq!(
            CpuRasterScore::accumulate_device_f32_frame(
                &mut num, &mut den, &bad_ver, &cancel, budget
            )
            .unwrap_err()
            .code(),
            ErrorCode::UnsupportedVersion
        );
        assert_eq!(num, [2.0]);
        // Non-f32-representable payload under DeviceF32 tag.
        let non_f32 = forged_device_frame(
            RASTER_SCORE_CONTRACT_VERSION,
            DensifyAccumMode::Sum,
            f64::from_bits(0x3ff0_0000_0000_0001),
            vec![],
            vec![],
        );
        assert_ne!(
            f64::from(non_f32.scores[0].accum_weight as f32),
            non_f32.scores[0].accum_weight
        );
        assert_eq!(
            CpuRasterScore::accumulate_device_f32_frame(
                &mut num, &mut den, &non_f32, &cancel, budget
            )
            .unwrap_err()
            .code(),
            ErrorCode::ValueOutOfRange
        );
        assert_eq!(num, [2.0]);
        // Nonfinite destinations must not be hidden by Max.
        let ok_frame = forged_device_frame(
            RASTER_SCORE_CONTRACT_VERSION,
            DensifyAccumMode::Max,
            2.0,
            vec![],
            vec![],
        );
        for bits in [
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
        ] {
            let mut bad = [f32::from_bits(bits)];
            let mut unused = [];
            assert_eq!(
                CpuRasterScore::accumulate_device_f32_frame(
                    &mut bad,
                    &mut unused,
                    &ok_frame,
                    &cancel,
                    budget
                )
                .unwrap_err()
                .code(),
                ErrorCode::ValueOutOfRange
            );
            assert_eq!(bad[0].to_bits(), bits);
        }
        assert_eq!(
            CpuRasterScore::accumulate_device_f32_frame(&mut num, &mut den, &ok_frame, &cancel, 0)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
        assert_eq!(num, [2.0]);
        // Finalize: negative den rejected; overflow leaves caller unchanged.
        let before = [2.0_f32, f32::MAX];
        let mut overflow = before;
        assert_eq!(
            CpuRasterScore::finalize_avg_f32(&mut overflow, &[-1.0, 1.0], &cancel, budget)
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange
        );
        assert_eq!(overflow, before);
        assert_eq!(
            CpuRasterScore::finalize_avg_f32(&mut overflow, &[1.0, 0.5], &cancel, budget)
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange
        );
        assert_eq!(overflow, before);
        let cancel_now = CancelToken::new();
        cancel_now.request(spirula_core::CancelReason::User);
        assert_eq!(
            CpuRasterScore::finalize_avg_f32(&mut overflow, &[1.0, 1.0], &cancel_now, budget)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );
        assert_eq!(overflow, before);
    }

    #[test]
    fn device_f32_avg_planar_fold_not_average_of_averages() {
        let cancel = CancelToken::new();
        // Zero-denominator / unequal coverage: planar num/den ≠ mean of finals.
        let covered = forged_device_frame(
            RASTER_SCORE_CONTRACT_VERSION,
            DensifyAccumMode::Avg,
            1.0,
            vec![1.0],
            vec![1.0],
        );
        let culled = forged_device_frame(
            RASTER_SCORE_CONTRACT_VERSION,
            DensifyAccumMode::Avg,
            0.0,
            vec![0.0],
            vec![0.0],
        );
        let mut num = [0.0_f32];
        let mut den = [0.0_f32];
        let budget = 64;
        CpuRasterScore::accumulate_device_f32_frame(&mut num, &mut den, &covered, &cancel, budget)
            .unwrap();
        CpuRasterScore::accumulate_device_f32_frame(&mut num, &mut den, &culled, &cancel, budget)
            .unwrap();
        let mut planar = num;
        CpuRasterScore::finalize_avg_f32(&mut planar, &den, &cancel, budget).unwrap();
        let avg_of_avgs = 0.5; // (1/1 + 0/0→0) / 2
        assert!((planar[0] - 1.0).abs() <= 2e-5);
        assert!((planar[0] - avg_of_avgs).abs() > 1e-3);
    }

    #[test]
    fn device_f32_validation_observes_cancellation_for_large_source_arrays() {
        let source_count = 1024;
        let scores = (0..source_count)
            .map(|i| SourceRasterScore {
                source_index: i as u32,
                accum_weight: 1.0,
                max_weight: 0.5,
                contributing_pixels: 1,
            })
            .collect();
        let frame = RasterScoreOutput {
            contract_version: RASTER_SCORE_CONTRACT_VERSION,
            mode: DensifyAccumMode::Sum,
            identity: ScoreMapIdentity::PublishedRaw,
            arithmetic: ScoreArithmetic::DeviceF32,
            width: 1,
            height: 1,
            scores,
            avg_num: vec![],
            avg_den: vec![],
            processed_pixels: 1,
            processed_layers: source_count as u64,
            cutoff_skipped_layers: 0,
            early_out_pixels: 0,
            retained_host_bytes: 64,
            host_peak_bound_bytes: 128,
        };
        let cancel = CancelToken::new();
        let mut dest = vec![0.0; source_count];
        CpuRasterScore::accumulate_device_f32_frame(
            &mut dest,
            &mut [],
            &frame,
            &cancel,
            (source_count * 4) as u64,
        )
        .unwrap();
        assert!(dest.iter().all(|v| *v == 1.0));

        cancel.request(spirula_core::CancelReason::User);
        let before = dest.clone();
        assert_eq!(
            frame
                .validate_cancellable(source_count, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );
        assert_eq!(
            CpuRasterScore::accumulate_device_f32_frame(
                &mut dest,
                &mut [],
                &frame,
                &cancel,
                (source_count * 4) as u64,
            )
            .unwrap_err()
            .code(),
            ErrorCode::Canceled
        );
        assert_eq!(dest, before);
    }

    #[test]
    fn empty_identity_label_rejects() {
        assert!(
            ScoreMapIdentity::DiagnosticProcessed {
                label: String::new()
            }
            .validate()
            .is_err()
        );
    }
}
