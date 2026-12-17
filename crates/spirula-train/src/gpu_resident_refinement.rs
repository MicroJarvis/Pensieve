use crate::gpu_weighted_sample::encode_device_draw;
use crate::native_owner_refinement::{
    HardSizeClip, RefinementDraws, refinement_score_config, reserve_rows, zero_rows,
};
use crate::native_update::get_f32;
use crate::{
    NativeFp32UpdateConfig, NativeRefinementReport, NativeRefinementScoreState,
    NativeWeightedSampleGpuBounds, RefinementDeadCriterion, RefinementScoreConfig,
    RefinementScoreMode,
};
use spirula_core::{CancelToken, DomainError, ErrorCode, TrainConfig};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel,
    SpecConstants,
};
use spirula_render::{EncodedRasterScore, RasterScoreOutput};
use std::time::Duration;

const SHADER: &str = include_str!("../shaders/native-refinement.wgsl");
const WAIT: Duration = Duration::from_secs(30);
pub(crate) const ROW_BYTES: u64 = 24;
pub(crate) const PAIR_BYTES: u64 = 12;
const DEAD_BLOCK: u32 = 256;
const UNIFORM_BYTES: u64 = 64;
pub(crate) const RESET_BYTES: u64 = 2 * UNIFORM_BYTES + 4;
// The last migrate uses an already uploaded uniform, then reset is batched
// with resize and split. Both commands retire at the rebind wait.
pub(crate) const PENDING_SPLIT_BYTES: u64 = UNIFORM_BYTES + RESET_BYTES;
type Binding<'a> = (&'a BufferHandle, u64);

// Only a successful accumulation for this exact model can certify survival.
#[derive(Clone, Copy)]
struct SurvivalBounds {
    scale_lr: f32,
    opacity_lr: f32,
    hardness: f32,
    min_opacity: f32,
    dead_after: u32,
}

#[derive(Clone)]
pub(crate) struct ResidentScore {
    handle: BufferHandle,
    capacity: u32,
    count: u32,
    step: i32,
    survival: Option<SurvivalBounds>,
    max_weight_bound: Option<f32>,
    opacity_range: Option<LogitRange>,
    scale_floor: Option<ScaleFloor>,
    fixed_live: Option<FixedLive>,
    zero_scores: bool,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct OpacityBounds {
    pub before: f32,
    pub updated: f32,
    before_motion: Option<AdamMotion>,
    after: Option<LogitRange>,
    scale_floor: Option<ScaleFloor>,
    fixed_live: Option<FixedLive>,
    device_raster: Option<f32>,
    zero_scores: bool,
}

fn weight_decay(step: i32, base_step: Option<i32>, half_life: f32) -> f32 {
    2.0_f32.powf(-((step - base_step.unwrap_or(step)) as f32) / half_life)
}

// The sum kernel in raster-score.wgsl records alpha * T with alpha <= 0.999 and T <= 1.
const DEVICE_RASTER_BOUND: f32 = 0.999;

fn round_up_f32(value: f64) -> f32 {
    let nearest = value as f32;
    if f64::from(nearest) < value {
        nearest.next_up()
    } else {
        nearest
    }
}

fn floor_f32(value: f64) -> f32 {
    -round_up_f32(-value)
}

// WGSL 15.7.4.1. For sigma in [0,1], exp(-sigma) has ULP <= eps/2
// (including 1). exp(-s) + (3+2s)*eps/2 decreases, so the largest
// representable result is 1+eps. Up to 88 even exp(-1)*(1+179 eps)
// is below 1; further out the subnormal absolute error is < 1e-6.
// T <= 1 cannot increase an already representable alpha.
fn device_raster_bound(before: f32) -> f32 {
    let raw = f64::from(before) * (1.0 + f64::from(f32::EPSILON));
    round_up_f32(raw).min(DEVICE_RASTER_BOUND)
}

// The degree-15 Taylor polynomial lies below exp on both sides of zero.
// For |z| < 0.35 the sum of absolute terms is below 1.42. Horner uses
// 45 rounded operations, so 64 binary64 eps cover its absolute error.
fn exp_lower_bound(x: f64) -> f64 {
    let z = x / 256.0;
    let mut sum = 1.0;
    for i in (1..=15).rev() {
        sum = 1.0 + sum * z / f64::from(i);
    }
    let mut lower = (sum - 64.0 * f64::EPSILON).next_down();
    for _ in 0..8 {
        lower = (lower * lower).next_down();
    }
    lower
}

// The largest denominator must stay within the guaranteed division range.
// At the last safe negative logit exp(-x) is >203 ULP below 2^126;
// after 178 ULP for exp and one for addition the reciprocal still has
// >9 ULP of normal headroom including 2.5 ULP for division.
const MIN_NORMAL_LOGIT: f32 = -87.33653;

#[derive(Clone, Copy, Debug)]
struct LogitRange {
    low: f32,
    high: f32,
    motion: Option<AdamMotion>,
}

#[derive(Clone, Copy, Debug)]
struct AdamMotion {
    age: u32,
    ratio: f64,
}

impl AdamMotion {
    // The cold row already contains the actual input moments and candidate
    // age, including on reentry. A subnormal second moment may flush to zero.
    fn from_row(row: &[u8], dimension: usize, field: usize) -> Option<Self> {
        let age = word(row, 4 * (4 * dimension + 1));
        let first = get_f32(row, 4 * (2 * dimension + field));
        let second = get_f32(row, 4 * (3 * dimension + field));
        if age == 0 || !first.is_finite() || !second.is_finite() || second < 0.0 {
            return None;
        }
        let root = if second.is_normal() {
            f64::from(second).sqrt()
        } else {
            0.0
        };
        let ratio = 1.001 * f64::from(first.abs()) / (root + 1e-15);
        Some(Self { age, ratio })
    }

    fn combine(self, other: Self) -> Option<Self> {
        (self.age == other.age).then_some(Self {
            age: self.age,
            ratio: self.ratio.max(other.ratio),
        })
    }

    fn advance(self, rate: f32) -> Option<(f64, Self)> {
        self.advance_from(rate, self.age)
    }

    fn advance_from(self, rate: f32, youngest: u32) -> Option<(f64, Self)> {
        // Bound |m|/(sqrt(v)+eps) within one Q1 family. Cauchy on
        // (sqrt(B2*v), sqrt(1-B2)*g) gives the coefficient of sqrt(v').
        // The two coefficients B1/sqrt(B2) and (1-B1)/sqrt(1-B2)
        // are < 0.90046 and < 3.16231 for the shader's FP32 betas.
        // Round each out by > 0.4% for normal arithmetic. The same old
        // coefficient covers B1*eps. Q1 reconstructs both from one root.
        if !(1..=256).contains(&self.age)
            || !(1..=self.age).contains(&youngest)
            || !(0.0..=128.0).contains(&self.ratio)
            || !rate.is_finite()
        {
            return None;
        }
        let old = 0.905 * self.ratio;
        let norm = (old * old + 3.18 * 3.18).sqrt();
        let age = f64::from(self.age);
        // On ages 1..=256, pow(B1,t) uses exp2(t*log2(B1)). Even at
        // log2 error 2^-21 and (3+2|z|) ULP exp2 error, the reciprocal
        // including division is below 1.001/(1-.9^t). See the age sweep.
        // When a split restarts some rows, the first correction is
        // largest at the youngest age and the second at the oldest.
        let inverse_bias = 1.001 / (1.0 - 0.9_f64.powi(youngest as i32));
        // A flushed v term costs at most sqrt(2^-126)/eps < 0.00011
        // of the denominator. Cover both terms and the rounded sum.
        let corrected = old.max(norm * (0.0011 * age).sqrt()) + 0.003 * norm;
        let delta = 1.01 * inverse_bias * f64::from(rate.abs()) * corrected;
        Some((
            delta,
            Self {
                age: self.age + 1,
                ratio: 1.01 * norm + 1e-8,
            },
        ))
    }

    fn requantize(&mut self) {
        // Rebinding packs and decodes the same family a second time,
        // without a new optimizer step or a second screen clip.
        self.ratio = 1.01 * self.ratio + 1e-8;
    }
}

impl LogitRange {
    fn scan(
        logits: &[f32],
        packed: Option<(&[u8], usize)>,
        cancel: &CancelToken,
    ) -> Result<Option<Self>, DomainError> {
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        let mut motion: Option<AdamMotion> = None;
        for (index, &value) in logits.iter().enumerate() {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            if !value.is_finite() {
                return Ok(None);
            }
            low = low.min(value);
            high = high.max(value);
            if let Some((bytes, dimension)) = packed {
                let stride = 4 * (4 * dimension + 4);
                let row = &bytes[index * stride..][..stride];
                let current = AdamMotion::from_row(row, dimension, 10);
                motion = if index == 0 {
                    current
                } else {
                    motion.zip(current).and_then(|(old, row)| old.combine(row))
                };
            }
        }
        Ok((low <= high).then_some(Self { low, high, motion }))
    }

    fn sigmoid_bound(self) -> f32 {
        if self.low < MIN_NORMAL_LOGIT || self.high > 87.33652 {
            return 1.0;
        }
        let peak = if self.high.is_subnormal() {
            0.0
        } else {
            f64::from(self.high)
        };
        // For y = exp(-x), y - (3+2|ln y|)*ULP(y) increases within
        // each binade. At successive powers of two the minima also
        // increase. Check both the first interval and the next jump,
        // without assuming that the device intrinsic is monotone.
        let lower = exp_lower_bound(-peak);
        let base = floor_f32(lower);
        let spacing = f64::from(base.next_up() - base);
        let boundary = spacing * f64::from(1_u32 << f32::MANTISSA_DIGITS);
        let exponent = ((base.to_bits() >> 23) as i32 - 126).abs();
        let at_peak = lower - (3.0 + 2.0 * peak.abs()).next_up() * spacing;
        let log_bound = f64::from(exponent) * std::f64::consts::LN_2.next_up();
        let jump_error = (3.0 + 2.0 * log_bound.next_up()).next_up();
        let at_jump = boundary - jump_error * 2.0 * spacing;
        let exp_min = round_up_f32(at_peak.min(at_jump).next_down());
        // exp is FP32, addition is correctly rounded (either direction).
        // The quotient and its ULP increase as the denominator decreases.
        let denominator = floor_f32(1.0 + f64::from(exp_min));
        let quotient = (1.0 / f64::from(denominator)).next_up();
        let floor = floor_f32(quotient);
        let ulp = f64::from(floor.next_up() - floor);
        floor_f32((quotient + 2.5 * ulp).next_up()).min(1.0)
    }

    fn sigmoid_floor(self) -> f32 {
        if self.low < MIN_NORMAL_LOGIT || self.high > 87.33652 {
            return 0.0;
        }
        // exp(x)/(1+exp(x)) increases with x. The device instead divides
        // by 1+exp(-x). In this normal domain exp may increase by <178
        // ULP, addition by one and division may lose 2.5. Allow 192 eps
        // including host rounding and a possibly flushed subnormal logit.
        let exp = exp_lower_bound(f64::from(self.low));
        floor_f32((exp / (1.0 + exp)) * (1.0 - 192.0 * f64::from(f32::EPSILON)))
    }

    fn advance(self, rate: f32) -> Option<Self> {
        let next = self.motion.and_then(|state| state.advance(rate));
        if rate == 0.0 {
            return Some(Self {
                motion: next.map(|(_, state)| state),
                ..self
            });
        }
        let (delta, motion) = next?;
        Some(Self {
            motion: Some(motion),
            ..self.expand(delta)
        })
    }

    fn expand(self, delta: f64) -> Self {
        // Enclose both directions of the rounded addition, even if the
        // displacement is smaller than a host f64 ULP.
        // Flushing a subnormal numerator costs at most MIN_POSITIVE / EPS.
        let margin = delta.max(1e-21);
        Self {
            low: floor_f32((f64::from(self.low) - margin).next_down()),
            high: round_up_f32((f64::from(self.high) + margin).next_up()),
            ..self
        }
    }
}

// Lower bound on min_row(max_axis(log_scale)). All three axes share
// a Q1 family, so the moment bound must cover every axis, not just the
// current maximum. The optimizer may change which axis is largest.
#[derive(Clone, Copy)]
struct ScaleFloor {
    low: f32,
    motion: AdamMotion,
}

impl ScaleFloor {
    fn scan(
        packed: &[u8],
        dimension: usize,
        cancel: &CancelToken,
    ) -> Result<Option<Self>, DomainError> {
        let mut low = f32::INFINITY;
        let mut motion: Option<AdamMotion> = None;
        for (index, row) in packed.chunks_exact(4 * (4 * dimension + 4)).enumerate() {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            let mut largest = f32::NEG_INFINITY;
            for axis in 7..10 {
                let value = get_f32(row, 4 * axis);
                if !value.is_finite() {
                    return Ok(None);
                }
                largest = largest.max(value);
                let Some(current) = AdamMotion::from_row(row, dimension, axis) else {
                    return Ok(None);
                };
                motion = match motion {
                    None => Some(current),
                    Some(previous) => previous.combine(current),
                };
                if motion.is_none() {
                    return Ok(None);
                }
            }
            low = low.min(largest);
        }
        Ok(motion.map(|motion| Self { low, motion }))
    }

    fn advance(self, rate: f32, clip: Option<HardSizeClip>) -> Option<Self> {
        let (delta, motion) = self.motion.advance(rate)?;
        let mut low = floor_f32((f64::from(self.low) - delta.max(1e-21)).next_down());
        if let Some(clip) = clip {
            if clip.world_log_limit.is_nan()
                || clip.world_log_limit <= -40.0
                || !clip.hardness.is_finite()
            {
                return None;
            }
            // The shader clamps the factor before log. Its error (including
            // log near one) is covered by 1e-5 absolute or relative.
            let shrink = f64::from(clip.hardness.max(1.0)).ln();
            // min_i(max_axis(min(scale - shrink, world))) commutes
            // with the common world ceiling. Clip only on the update.
            low = floor_f32(f64::from(low) - shrink - 1e-5 * shrink.max(1.0))
                .min(clip.world_log_limit);
        }
        Some(Self { low, motion })
    }
}

// Reset destinations and surviving donors have different ages. Keep their
// interval separate so the youngest bias correction only applies to them.
#[derive(Clone, Copy)]
struct SplitRows {
    logits: LogitRange,
    count: usize,
    youngest: u32,
}

// At a fixed cutoff every row outside the exception count must still
// fail the same opacity or weight test on each use of the bound.
#[derive(Clone, Copy)]
struct FixedLive {
    threshold: f32,
    rows: usize,
    remaining: LogitRange,
    by_weight: bool,
    covered: Option<SplitRows>,
}

impl FixedLive {
    fn scan(logits: &[f32], threshold: f32, cancel: &CancelToken) -> Result<Self, DomainError> {
        Self::scan_except(logits, threshold, |_| false, cancel)
    }

    fn scan_except(
        logits: &[f32],
        threshold: f32,
        extra: impl Fn(usize) -> bool,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        // Certify a whole prefix with the same outward sigmoid bound used
        // for the table. No assumption about monotonic device intrinsics.
        let mut left = MIN_NORMAL_LOGIT;
        let mut right = 87.33652;
        let mut certified = f32::NEG_INFINITY;
        for _ in 0..32 {
            let high = (left + right) * 0.5;
            let prefix = LogitRange {
                low: MIN_NORMAL_LOGIT,
                high,
                motion: None,
            };
            if prefix.sigmoid_bound() <= threshold {
                certified = high;
                left = high;
            } else {
                right = high;
            }
        }
        let mut rows = 0;
        let mut remaining = LogitRange {
            low: f32::INFINITY,
            high: f32::NEG_INFINITY,
            motion: None,
        };
        for (index, &value) in logits.iter().enumerate() {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            if (MIN_NORMAL_LOGIT..=certified).contains(&value) && !extra(index) {
                remaining.low = remaining.low.min(value);
                remaining.high = remaining.high.max(value);
            } else {
                rows += 1;
            }
        }
        Ok(Self {
            threshold,
            rows,
            remaining,
            by_weight: false,
            covered: None,
        })
    }

    fn advance(mut self, rate: f32, projection_cutoff: Option<f32>) -> Option<Self> {
        if self.remaining.low > self.remaining.high {
            return None;
        }
        // Seed and prior maxima are already bounded by the cutoff.
        // Valid history never runs backwards, so decay <= 1. The raster
        // uses the BEFORE model, while opacity uses the updated model.
        if self.by_weight
            && let Some(cutoff) = projection_cutoff
        {
            let before = self.remaining.sigmoid_bound();
            if before >= cutoff && device_raster_bound(before) > self.threshold {
                return None;
            }
        }
        if let Some(mut split) = self.covered {
            if rate != 0.0 {
                let (delta, _) = self.remaining.motion?.advance_from(rate, split.youngest)?;
                split.logits = split.logits.expand(delta);
            }
            if split.logits.sigmoid_bound() <= self.threshold {
                split.youngest = split.youngest.saturating_add(1);
                self.covered = Some(split);
            } else {
                // Both sides may have become eligible since the last split.
                self.rows = self.rows.saturating_add(split.count);
                self.covered = None;
            }
        }
        self.remaining = self.remaining.advance(rate)?;
        (self.by_weight || self.remaining.sigmoid_bound() <= self.threshold).then_some(self)
    }

    fn split(&mut self, amount: usize, relocate: bool, count: usize) {
        // A relocation donor is already counted under the current test.
        // Append has no mask and may change both entries of every pair.
        let newly_possible = if relocate { amount } else { 2 * amount };
        self.rows = count.min(self.rows.saturating_add(newly_possible));
    }

    fn apply_pairs(&mut self, amount: usize, relocate: bool, count: usize, logits: LogitRange) {
        // The already validated compact pass gives the actual FP32 logits
        // written to BOTH rows, including any k interpolation and rounding.
        // Only relocation consumes distinct, known-live donors. An append
        // can choose a previously excluded donor. Migrated weights are
        // rescaled separately and cannot be inferred from these logits.
        if !self.by_weight && logits.sigmoid_bound() <= self.threshold {
            if relocate {
                self.rows -= amount;
            }
            // Unchanged rows retain their original ages. The shared Q1
            // ratio still covers the donors and zero-moment destinations.
            let split = self.covered.get_or_insert(SplitRows {
                logits,
                count: 0,
                youngest: 1,
            });
            split.logits.low = split.logits.low.min(logits.low);
            split.logits.high = split.logits.high.max(logits.high);
            split.count = count.min(split.count.saturating_add(2 * amount));
            split.youngest = 1;
        } else {
            self.split(amount, relocate, count);
        }
    }
}

// A save can put the next draw on the upload step itself. In that case the
// CPU already owns these lanes, but the packing pass comes after admission.
fn preview_peak(
    weights: impl Iterator<Item = f32>,
    cancel: &CancelToken,
) -> Result<f32, DomainError> {
    let mut peak = 0.0_f32;
    for (row, weight) in weights.enumerate() {
        if row.is_multiple_of(256) {
            cancel.check()?;
        }
        if !weight.is_finite() {
            return Ok(f32::INFINITY);
        }
        peak = peak.max(weight);
    }
    Ok(peak)
}

// Accumulate takes the maximum with the decayed history, even after reset.
fn next_weight_bound(prior: Option<f32>, decay: f32, raster_bound: f32) -> Option<f32> {
    prior.map(|weight| (weight * decay).max(raster_bound))
}

impl OpacityBounds {
    pub(crate) fn excludes_death(self, score: RefinementScoreConfig) -> bool {
        matches!(score.dead_criterion, RefinementDeadCriterion::Opacity)
            && score.dead_after_steps == 0
            && self
                .after
                .is_some_and(|range| range.sigmoid_floor() > score.min_opacity)
            && self.scale_floor.is_some_and(|scale| scale.low > -40.0)
    }

    pub(crate) fn live_limit(self, count: usize) -> usize {
        self.fixed_live.map_or(count, |bound| bound.rows.min(count))
    }

    pub(crate) fn donor_limit(self, count: usize) -> usize {
        if self.zero_scores {
            0
        } else {
            self.live_limit(count)
        }
    }

    pub(crate) fn device_raster(self) -> Option<f32> {
        self.device_raster
    }
}

impl ResidentScore {
    #[cfg(test)]
    fn initial_weight_bound(logits: &[f32], cancel: &CancelToken) -> Result<f32, DomainError> {
        Ok(LogitRange::scan(logits, None, cancel)?.map_or(1.0, LogitRange::sigmoid_bound))
    }

    pub(crate) fn opacity_bounds(
        previous: Option<&Self>,
        cold_logits: Option<&[f32]>,
        packed: Option<(&[u8], usize)>,
        opacity_lr: f32,
        cancel: &CancelToken,
    ) -> Result<OpacityBounds, DomainError> {
        let range = match cold_logits {
            Some(logits) => LogitRange::scan(logits, packed, cancel)?,
            None => previous.and_then(|state| state.opacity_range),
        };
        let after = range.and_then(|range| range.advance(opacity_lr));
        Ok(OpacityBounds {
            before: range.map_or(1.0, LogitRange::sigmoid_bound),
            updated: after.map_or(1.0, LogitRange::sigmoid_bound),
            before_motion: range.and_then(|range| range.motion),
            after,
            ..Default::default()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn refinement_bounds(
        previous: Option<&Self>,
        cold_logits: Option<&[f32]>,
        packed: (&[u8], usize),
        update: NativeFp32UpdateConfig,
        clip: Option<HardSizeClip>,
        score: RefinementScoreConfig,
        projection_cutoff: Option<f32>,
        raster: Option<&RasterScoreOutput>,
        host: Option<&NativeRefinementScoreState>,
        cancel: &CancelToken,
    ) -> Result<OpacityBounds, DomainError> {
        let mut bounds = Self::opacity_bounds(
            previous,
            cold_logits,
            Some(packed),
            update.lr_opacities,
            cancel,
        )?;
        if matches!(score.dead_criterion, RefinementDeadCriterion::Opacity)
            && score.dead_after_steps == 0
        {
            let scales = if cold_logits.is_some() {
                ScaleFloor::scan(packed.0, packed.1, cancel)?
            } else {
                previous.and_then(|state| state.scale_floor)
            };
            bounds.scale_floor = scales.and_then(|scale| scale.advance(update.lr_scales, clip));
        }
        let by_weight = score.dead_criterion == RefinementDeadCriterion::MaxWeight;
        let threshold = score.min_opacity;
        let live = match (cold_logits, previous) {
            (Some(logits), None) if !by_weight => Some(FixedLive::scan(logits, threshold, cancel)?),
            (Some(logits), None) if projection_cutoff.is_some() || raster.is_some() => {
                // Cold upload and reentry can supply independent FP32
                // maxima. Count their union with the logit exceptions.
                let extra = |i: usize| {
                    host.is_some_and(|h| {
                        h.max_weights()
                            .get(i)
                            .is_none_or(|&w| !w.is_finite() || w > threshold)
                    }) || raster.is_some_and(|r| {
                        r.scores.get(i).is_none_or(|s| {
                            !s.max_weight.is_finite() || s.max_weight as f32 > threshold
                        })
                    })
                };
                Some(FixedLive::scan_except(logits, threshold, extra, cancel)?)
            }
            (None, Some(state)) => state.fixed_live.filter(|bound| {
                bound.threshold == threshold
                    && bound.by_weight == by_weight
                    && (!by_weight || projection_cutoff.is_some())
            }),
            _ => None,
        };
        bounds.fixed_live = live.and_then(|mut bound| {
            if cold_logits.is_some() {
                bound.by_weight = by_weight;
                bound.remaining.motion = bounds.before_motion;
            }
            bound.advance(update.lr_opacities, projection_cutoff)
        });
        // Only a device projection of these exact rows has this cutoff.
        // The independent max-weight seed/history still enters accumulate.
        let no_contribution = if let Some(cutoff) = projection_cutoff {
            let hidden = bounds.before < cutoff;
            bounds.device_raster = Some(if hidden {
                0.0
            } else {
                device_raster_bound(bounds.before)
            });
            hidden
        } else if let Some(raster) = raster {
            // Cold steps can upload scores independently of projection.
            // Inspect the actual FP32 accumulation lane, not max_weight.
            preview_peak(
                raster.scores.iter().map(|s| (s.accum_weight as f32).abs()),
                cancel,
            )? == 0.0
        } else {
            false
        };
        if no_contribution {
            bounds.zero_scores = match (previous, host) {
                (Some(state), _) => state.zero_scores,
                (None, Some(history)) => {
                    preview_peak(history.accum().iter().map(|row| row[0].abs()), cancel)? == 0.0
                }
                (None, None) => cold_logits.is_some(),
            };
        }
        Ok(bounds)
    }

    pub(crate) fn invalidate_survival(&mut self) {
        self.survival = None;
        // The device forecast predates re-quantization. Only independent
        // family bounds can cross a noise-only rebind. Splits cleared both.
        if let Some(motion) = self
            .opacity_range
            .as_mut()
            .and_then(|range| range.motion.as_mut())
        {
            motion.requantize();
        }
        if let Some(scale) = &mut self.scale_floor {
            scale.motion.requantize();
        }
        if let Some(motion) = self
            .fixed_live
            .as_mut()
            .and_then(|live| live.remaining.motion.as_mut())
        {
            // After a split, unaffected rows keep their ages. New slots
            // enter the Q1 family with zero moments. The bound on the
            // family's next ratio is independent of the bias correction.
            motion.requantize();
        }
    }

    /// Matches accumulate after the current Q1 unpack. Every axis is clipped
    /// to the world limit. Opacity is bounded independently of score history.
    pub(crate) fn all_rows_dead(
        score: RefinementScoreConfig,
        clip: Option<HardSizeClip>,
        updated_opacity: f32,
    ) -> bool {
        clip.is_some_and(|c| c.world_log_limit <= -40.0)
            || (updated_opacity <= score.min_opacity
                && matches!(
                    score.dead_criterion,
                    RefinementDeadCriterion::Opacity | RefinementDeadCriterion::Either
                ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn all_weights_dead(
        previous: Option<&Self>,
        host: Option<&NativeRefinementScoreState>,
        initial_weight_bound: f32,
        raster: Option<&RasterScoreOutput>,
        device_raster: Option<f32>,
        step: i32,
        score: RefinementScoreConfig,
        cancel: &CancelToken,
    ) -> Result<bool, DomainError> {
        if matches!(score.dead_criterion, RefinementDeadCriterion::Opacity) {
            return Ok(false);
        }
        let (prior, base_step) = match (previous, host) {
            (Some(state), _) => (state.max_weight_bound, Some(state.step)),
            (None, Some(history)) => (
                Some(preview_peak(history.max_weights().iter().copied(), cancel)?),
                Some(history.base_step()),
            ),
            (None, None) => (Some(initial_weight_bound), None),
        };
        let decay = weight_decay(step, base_step, score.max_weight_half_life);
        let raster_bound = if let Some(bound) = device_raster {
            bound
        } else if let Some(raster) = raster {
            preview_peak(raster.scores.iter().map(|s| s.max_weight as f32), cancel)?
        } else {
            return Ok(false);
        };
        Ok(next_weight_bound(prior, decay, raster_bound)
            .is_some_and(|bound| bound <= score.min_opacity))
    }

    pub(crate) fn excludes_death(
        &self,
        score: RefinementScoreConfig,
        update: NativeFp32UpdateConfig,
        clip: Option<HardSizeClip>,
    ) -> bool {
        let Some(bounds) = self.survival else {
            return false;
        };
        matches!(score.dead_criterion, RefinementDeadCriterion::Opacity)
            && score.min_opacity <= bounds.min_opacity
            && score.dead_after_steps == bounds.dead_after
            && update.lr_scales.abs() <= bounds.scale_lr
            && update.lr_opacities.abs() <= bounds.opacity_lr
            && clip.is_none_or(|c| c.hardness <= bounds.hardness && c.world_log_limit > -40.0)
    }

    /// Include earlier pairs while a later draw uses radix scratch. At most
    /// one draw is active and its source count cannot exceed the planned rows.
    pub(crate) fn growth_scratch_bytes(
        rows: u32,
        may_draw_relocation: bool,
        pairs: u64,
    ) -> Result<u64, DomainError> {
        let prefix = u64::from(rows.div_ceil(DEAD_BLOCK) + 1) * 4;
        // All-dead still dispatches the masked draw and reads its status.
        if !may_draw_relocation && pairs == 0 {
            return Ok(2 * prefix + RESET_BYTES);
        }
        let bounds = NativeWeightedSampleGpuBounds::for_shape(rows, 1)?;
        Ok(
            (2 * prefix + RESET_BYTES)
                .max(prefix + 2 * UNIFORM_BYTES + draw_scratch(bounds, pairs)),
        )
    }

    pub(crate) fn retained_bytes(&self) -> u64 {
        allocation_bytes(self.capacity)
    }

    pub(crate) fn materialization_host_bytes(&self) -> u64 {
        u64::from(self.count) * (ROW_BYTES + 16) + 128
    }

    pub(crate) fn read(
        &self,
        ctx: &mut GpuContext,
        max_gpu_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<NativeRefinementScoreState, DomainError> {
        let bytes = readback(
            ctx,
            &self.handle,
            0,
            u64::from(self.count) * ROW_BYTES,
            max_gpu_bytes,
            cancel,
        )?;
        NativeRefinementScoreState::from_resident_rows(&bytes, self.step, cancel)
    }

    #[cfg(test)]
    pub(crate) fn test_weight_bound(&self) -> Option<f32> {
        self.max_weight_bound
    }

    #[cfg(test)]
    pub(crate) fn test_snapshot(&self, ctx: &mut GpuContext) -> (u64, u32, i32, Vec<u8>) {
        let bytes = readback(
            ctx,
            &self.handle,
            0,
            self.retained_bytes(),
            u64::MAX,
            &CancelToken::new(),
        )
        .unwrap();
        (self.handle.id(), self.count, self.step, bytes)
    }

    fn status_offset(&self) -> u64 {
        u64::from(self.capacity) * ROW_BYTES
    }

    pub(crate) fn append_status(
        &self,
        ctx: &mut GpuContext,
        publication: &BufferHandle,
        offset: u64,
    ) -> Result<(), DomainError> {
        ctx.copy_buffer(&self.handle, self.status_offset(), publication, offset, 4)
    }

    pub(crate) fn read_status(
        &self,
        ctx: &mut GpuContext,
    ) -> Result<spirula_gpu::ReadbackTicket, DomainError> {
        ctx.readback_buffer(&self.handle, self.status_offset(), 4)
    }

    pub(crate) fn finish_reset(
        &self,
        ctx: &mut GpuContext,
        max_gpu_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        Self::check_status(&readback(
            ctx,
            &self.handle,
            self.status_offset(),
            4,
            max_gpu_bytes,
            cancel,
        )?)
        .map(|_| ())
    }

    fn check_status(bytes: &[u8]) -> Result<bool, DomainError> {
        match bytes {
            [0, 0, 0, 0] => Ok(true),
            [4, 0, 0, 0] => Ok(false),
            _ => Err(invalid("invalid device refinement score accumulation")),
        }
    }

    pub(crate) fn validate_status(&mut self, bytes: &[u8]) -> Result<(), DomainError> {
        if !Self::check_status(bytes)? {
            self.survival = None;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        ctx: &mut GpuContext,
        previous: Option<&Self>,
        spare: Option<&BufferHandle>,
        host: Option<&NativeRefinementScoreState>,
        opacity: OpacityBounds,
        raster: Option<&RasterScoreOutput>,
        encoded: Option<&EncodedRasterScore>,
        before: Binding<'_>,
        updated: Binding<'_>,
        cold: bool,
        dimension: usize,
        count: usize,
        capacity: usize,
        step: i32,
        config: &TrainConfig,
        steps_per_epoch: usize,
        max_gpu_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let count = count as u32;
        let capacity = capacity as u32;
        let host = host.filter(|_| previous.is_none());
        let base_step = previous
            .map(|state| state.step)
            .or_else(|| host.map(NativeRefinementScoreState::base_step));
        if previous.is_some_and(|state| state.count != count)
            || host.is_some_and(|state| state.accum().len() != count as usize)
            || base_step.is_some_and(|base| base > step)
            || count == 0
            || count > capacity
        {
            return Err(invalid(
                "resident refinement score identity or shape changed",
            ));
        }
        let score_bytes = u64::from(count) * 8;
        let state_bytes = u64::from(count) * ROW_BYTES;
        let staging = if host.is_some() {
            2 * state_bytes
        } else {
            4 * u64::from(previous.is_none())
        };
        let required = allocation_bytes(capacity) * u64::from(spare.is_none())
            + staging
            + 2 * score_bytes * u64::from(encoded.is_none())
            + 132;
        admit(ctx, required, max_gpu_bytes)?;
        let handle = if let Some(handle) = spare {
            handle.clone()
        } else {
            buffer(
                ctx,
                "refinement-score-candidate",
                allocation_bytes(capacity),
                BufferUsage::STORAGE_COPY,
            )?
        };
        ctx.upload_buffer(&handle, u64::from(capacity) * ROW_BYTES, &[0; 4])?;
        let uploaded;
        let prior_bound;
        let prior = if let Some(previous) = previous {
            prior_bound = previous.max_weight_bound;
            previous.binding()
        } else if let Some(host) = host {
            let mut data = reserve_rows(state_bytes as usize)?;
            let mut maximum = 0.0_f32;
            for (row, (&[weight, observations], (&oversize, &max_weight))) in host
                .accum()
                .iter()
                .zip(host.oversize().iter().zip(host.max_weights()))
                .enumerate()
            {
                if row.is_multiple_of(256) {
                    cancel.check()?;
                }
                maximum = maximum.max(max_weight);
                data.extend_from_slice(
                    [weight, observations, oversize, max_weight, 0.0, 0.0]
                        .map(f32::to_le_bytes)
                        .as_flattened(),
                );
            }
            prior_bound = Some(maximum);
            uploaded = buffer(
                ctx,
                "refinement-score-prior",
                state_bytes,
                BufferUsage::STORAGE_COPY,
            )?;
            ctx.upload_buffer(&uploaded, 0, &data)?;
            (&uploaded, state_bytes)
        } else {
            prior_bound = Some(opacity.before);
            uploaded = buffer(ctx, "refinement-score-empty", 4, BufferUsage::STORAGE_COPY)?;
            (&uploaded, 4)
        };
        let packed;
        let (raster, raster_bound) = if let Some(encoded) = encoded {
            (
                encoded.resident_sum_binding(ctx, count as usize)?,
                opacity.device_raster.unwrap_or(DEVICE_RASTER_BOUND),
            )
        } else {
            let raster =
                raster.ok_or_else(|| invalid("resident refinement requires raster scores"))?;
            raster.validate_cancellable(count as usize, cancel)?;
            let mut data = reserve_rows(score_bytes as usize)?;
            let mut peak = 0.0_f32;
            for (row, score) in raster.scores.iter().enumerate() {
                if row.is_multiple_of(256) {
                    cancel.check()?;
                }
                // Carry the exact FP32 values consumed by accumulate across upload and reentry.
                let max_weight = score.max_weight as f32;
                peak = peak.max(max_weight);
                data.extend_from_slice(&(score.accum_weight as f32).to_le_bytes());
                data.extend_from_slice(&max_weight.to_le_bytes());
            }
            packed = buffer(
                ctx,
                "refinement-raster-input",
                score_bytes,
                BufferUsage::STORAGE_COPY,
            )?;
            ctx.upload_buffer(&packed, 0, &data)?;
            ((&packed, score_bytes), peak)
        };
        let score_config = refinement_score_config(config, steps_per_epoch);
        crate::native_refinement_score::validate_config(score_config)?;
        let decay = weight_decay(step, base_step, score_config.max_weight_half_life);
        // Inspect the committed Q1 geometry and moments only ahead of a possible
        // refinement. The next step checks its actual rates and clipping limits.
        let forecast = config.refine_every > 0
            && step.saturating_add(1) % config.refine_every == 0
            && matches!(
                score_config.dead_criterion,
                RefinementDeadCriterion::Opacity
            );
        let bounds = SurvivalBounds {
            scale_lr: config
                .scales_lr
                .abs()
                .max(config.scales_lr_final.unwrap_or_default().abs()),
            opacity_lr: config.opacities_lr.abs(),
            hardness: config.max_screen_size_clip_hardness.max(1.0),
            min_opacity: score_config.min_opacity,
            dead_after: score_config.dead_after_steps,
        };
        let flags = u32::from(base_step.is_some())
            | (u32::from(cold) << 1)
            | (u32::from(encoded.is_some()) << 2)
            | (u32::from(forecast) << 5)
            | (match score_config.dead_criterion {
                RefinementDeadCriterion::Opacity => 8,
                RefinementDeadCriterion::MaxWeight => 16,
                RefinementDeadCriterion::Either => 24,
            });
        let mode = match score_config.mode {
            RefinementScoreMode::Mean => 0,
            RefinementScoreMode::Max => 1,
            RefinementScoreMode::Geom => 2,
        };
        let uniform = params(
            ctx,
            &[
                count,
                capacity,
                flags,
                score_config.dead_after_steps,
                decay.to_bits(),
                score_config.min_opacity.to_bits(),
                score_config.max_screen_size.to_bits(),
                score_config.score_power.to_bits(),
                0,
                mode,
                0,
                0,
                dimension as u32,
                bounds.scale_lr.to_bits(),
                bounds.opacity_lr.to_bits(),
                bounds.hardness.to_bits(),
            ],
        )?;
        let candidate = Self {
            handle,
            capacity,
            count,
            step,
            survival: forecast.then_some(bounds),
            max_weight_bound: next_weight_bound(prior_bound, decay, raster_bound),
            opacity_range: opacity.after,
            scale_floor: opacity.scale_floor,
            fixed_live: opacity.fixed_live,
            zero_scores: opacity.zero_scores,
        };
        dispatch(
            ctx,
            "accumulate",
            &uniform,
            prior,
            candidate.binding(),
            &[updated, before, raster],
            count,
        )?;
        Ok(candidate)
    }

    pub(crate) fn grow(
        &mut self,
        ctx: &mut GpuContext,
        config: &TrainConfig,
        draws: &RefinementDraws,
        max_gpu_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<(NativeRefinementReport, Vec<ResidentSplit>), DomainError> {
        let mut passes = reserve_rows(3)?;
        let blocks = self.count.div_ceil(DEAD_BLOCK);
        let prefix_bytes = u64::from(blocks + 1) * 4;
        admit(ctx, 2 * prefix_bytes + RESET_BYTES, max_gpu_bytes)?;
        let counts = buffer(
            ctx,
            "refinement-dead-counts",
            u64::from(blocks) * 4,
            BufferUsage::STORAGE_COPY,
        )?;
        let prefix = buffer(
            ctx,
            "refinement-dead-prefix",
            prefix_bytes,
            BufferUsage::STORAGE_COPY,
        )?;
        let uniform = params(ctx, &[self.count, self.capacity])?;
        dispatch(
            ctx,
            "count_dead",
            &uniform,
            self.binding(),
            (&counts, u64::from(blocks) * 4),
            &[],
            blocks,
        )?;
        dispatch(
            ctx,
            "prefix_dead",
            &uniform,
            (&counts, u64::from(blocks) * 4),
            (&prefix, prefix_bytes),
            &[],
            1,
        )?;
        let dead = word(
            &readback(ctx, &prefix, prefix_bytes - 4, 4, max_gpu_bytes, cancel)?,
            0,
        ) as usize;
        if dead > self.count as usize {
            return Err(invalid("invalid dead source count"));
        }
        if self
            .fixed_live
            .is_some_and(|bound| self.count as usize - dead > bound.rows)
        {
            return Err(invalid("refinement live count exceeds the preflight bound"));
        }
        drop(counts);
        let seed = (self.step as u32).wrapping_mul(2);
        let wanted = draws.split_limit.min(dead) as u32;
        let relocated = if wanted > 0 {
            let split = self.draw(
                ctx,
                wanted,
                seed,
                draws.opacity_k,
                DrawKind::Relocate {
                    prefix: (&prefix, prefix_bytes),
                    live: self.count - dead as u32,
                },
                max_gpu_bytes,
                cancel,
            )?;
            let relocated = split.as_ref().map_or(0, |pass| pass.pairs.len());
            passes.extend(split);
            relocated
        } else {
            0
        };
        drop(prefix);
        let added = draws.added(relocated);
        for (amount, blend, seed) in draws.append_draws(config, added, seed.wrapping_add(1)) {
            if amount > 0 {
                let split = self.draw(
                    ctx,
                    amount as u32,
                    seed,
                    draws.opacity_k,
                    DrawKind::Append(blend),
                    max_gpu_bytes,
                    cancel,
                )?;
                passes.extend(split);
            }
        }
        admit(ctx, RESET_BYTES, max_gpu_bytes)?;
        let reset = buffer(ctx, "refinement-reset", 4, BufferUsage::STORAGE_COPY)?;
        let uniform = params(ctx, &[self.count, self.capacity])?;
        dispatch(
            ctx,
            "reset",
            &uniform,
            (&reset, 4),
            self.binding(),
            &[],
            self.count,
        )?;
        self.zero_scores = true;
        Ok((
            NativeRefinementReport {
                added,
                relocated,
                dead,
            },
            passes,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        ctx: &mut GpuContext,
        requested: u32,
        seed: u32,
        factor: f32,
        kind: DrawKind<'_>,
        max_gpu_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Option<ResidentSplit>, DomainError> {
        let bounds = NativeWeightedSampleGpuBounds::for_shape(self.count, requested)?;
        // The request determines the draw. Only live rows can donate to a
        // relocation, whereas append samples without the dead-row mask.
        let (mode, blend, donor_limit) = match kind {
            DrawKind::Relocate { live, .. } => (0, 0.0, live),
            DrawKind::Append(None) => (1, 0.0, self.count),
            DrawKind::Append(Some(blend)) => (2, blend, self.count),
        };
        let relocate = matches!(kind, DrawKind::Relocate { .. });
        let pair_bytes = u64::from(requested.min(donor_limit)) * PAIR_BYTES;
        admit(ctx, draw_scratch(bounds, pair_bytes), max_gpu_bytes)?;
        let mut words = [
            self.count,
            self.capacity,
            0,
            0,
            0,
            0,
            0,
            0,
            requested,
            mode,
            factor.to_bits(),
            blend.to_bits(),
        ];
        let uniform = params(ctx, &words)?;
        let weights = buffer(
            ctx,
            "refinement-weights",
            bounds.input_bytes,
            BufferUsage::STORAGE_COPY,
        )?;
        dispatch(
            ctx,
            "weights",
            &uniform,
            self.binding(),
            (&weights, bounds.input_bytes),
            &[],
            self.count,
        )?;
        let order = encode_device_draw(ctx, &weights, self.count, seed, relocate, cancel)?;
        ctx.record_stage_work_count(
            match mode {
                0 => "relocation_seed",
                1 => "append_seed",
                _ => "oversize_seed",
            },
            seed,
        );
        let status = buffer(ctx, "refinement-draw-status", 8, BufferUsage::STORAGE_COPY)?;
        dispatch(
            ctx,
            "draw_status",
            &uniform,
            (&order, bounds.state_bytes),
            (&status, 8),
            &[],
            self.count,
        )?;
        let status_bytes = readback(ctx, &status, 0, 8, max_gpu_bytes, cancel)?;
        if word(&status_bytes, 0) != 0 || word(&status_bytes, 4) > donor_limit {
            return Err(invalid("invalid resident weighted sample key"));
        }
        let amount = if relocate {
            requested.min(word(&status_bytes, 4))
        } else {
            requested
        };
        if amount == 0 {
            return Ok(None);
        }
        let pair_bytes = u64::from(amount) * PAIR_BYTES;
        words[8] = amount;
        let uniform = params(ctx, &words)?;
        let handle = buffer(
            ctx,
            "refinement-pairs",
            pair_bytes,
            BufferUsage::STORAGE_COPY,
        )?;
        match kind {
            DrawKind::Relocate { prefix, .. } => dispatch(
                ctx,
                "pair_relocate",
                &uniform,
                (&order, bounds.state_bytes),
                (&handle, pair_bytes),
                &[self.binding(), prefix],
                self.count.div_ceil(DEAD_BLOCK),
            )?,
            DrawKind::Append(_) => dispatch(
                ctx,
                "pair_growth",
                &uniform,
                (&order, bounds.state_bytes),
                (&handle, pair_bytes),
                &[self.binding()],
                amount,
            )?,
        }
        let bytes = readback(ctx, &handle, 0, pair_bytes, max_gpu_bytes, cancel)?;
        let next_count = self.count + if relocate { 0 } else { amount };
        let mut seen = zero_rows(next_count as usize, false)?;
        let mut pairs: Vec<[u32; 2]> = reserve_rows(amount as usize)?;
        let mut logits = LogitRange {
            low: f32::INFINITY,
            high: f32::NEG_INFINITY,
            motion: None,
        };
        for (index, pair) in bytes.as_chunks::<12>().0.iter().enumerate() {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            let src = word(pair, 0);
            let dst = word(pair, 4);
            let logit = get_f32(pair, 8);
            let invalid_target = if relocate {
                dst >= self.count || pairs.last().is_some_and(|&[_, preceding]| preceding >= dst)
            } else {
                dst != self.count + index as u32
            };
            if src >= self.count
                || invalid_target
                || src == dst
                || seen[src as usize]
                || seen[dst as usize]
                || !logit.is_finite()
            {
                return Err(invalid("invalid or overlapping device refinement pairs"));
            }
            seen[src as usize] = true;
            seen[dst as usize] = true;
            logits.low = logits.low.min(logit);
            logits.high = logits.high.max(logit);
            pairs.push([src, dst]);
        }
        dispatch(
            ctx,
            "migrate",
            &uniform,
            (&handle, pair_bytes),
            self.binding(),
            &[],
            amount,
        )?;
        // Migrate rescales both entries by an opacity ratio. Reset alone
        // preserves weight, so invalidate only on a real split.
        self.max_weight_bound = None;
        self.opacity_range = None;
        self.scale_floor = None;
        if let Some(live) = &mut self.fixed_live {
            live.apply_pairs(amount as usize, relocate, next_count as usize, logits);
        }
        self.count = next_count;
        Ok(Some(ResidentSplit { handle, pairs }))
    }

    pub(crate) fn into_buffer(self) -> BufferHandle {
        self.handle
    }

    fn binding(&self) -> Binding<'_> {
        (&self.handle, self.retained_bytes())
    }
}

pub(crate) struct ResidentSplit {
    pub(crate) handle: BufferHandle,
    pub(crate) pairs: Vec<[u32; 2]>,
}

impl ResidentSplit {
    pub(crate) fn bytes(&self) -> u64 {
        self.pairs.len() as u64 * PAIR_BYTES
    }
}

enum DrawKind<'a> {
    Relocate { prefix: Binding<'a>, live: u32 },
    Append(Option<f32>),
}

pub(crate) fn allocation_bytes(capacity: u32) -> u64 {
    u64::from(capacity) * ROW_BYTES + 4
}

fn draw_scratch(bounds: NativeWeightedSampleGpuBounds, pair_bytes: u64) -> u64 {
    bounds.input_bytes + 2 * bounds.state_bytes + 9 * 32 + 3 * 128 + 16 + 2 * pair_bytes
}

fn admit(ctx: &GpuContext, bytes: u64, limit: u64) -> Result<(), DomainError> {
    let accounting = ctx.resource_accounting();
    if accounting.active_bytes().saturating_add(bytes)
        > limit.min(accounting.budget_limit.unwrap_or(u64::MAX))
    {
        return Err(crate::native_resident_window::refinement_budget_error(
            "resident refinement scratch exceeds device budget",
        ));
    }
    Ok(())
}

fn readback(
    ctx: &mut GpuContext,
    handle: &BufferHandle,
    offset: u64,
    bytes: u64,
    max_gpu_bytes: u64,
    cancel: &CancelToken,
) -> Result<Vec<u8>, DomainError> {
    cancel.check()?;
    admit(ctx, bytes, max_gpu_bytes)?;
    let ticket = ctx.readback_buffer(handle, offset, bytes)?;
    let submission = ctx.submit()?;
    ctx.wait(submission, Some(WAIT))?;
    let bytes = ctx.map_readback(&ticket)?;
    cancel.check()?;
    Ok(bytes)
}

fn buffer(
    ctx: &mut GpuContext,
    name: &str,
    size: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_buffer(BufferDesc {
        label: ResourceLabel::parse(&format!("spirula:train:buffer:{name}"))?,
        size,
        usage,
    })
}

fn params(ctx: &mut GpuContext, words: &[u32]) -> Result<BufferHandle, DomainError> {
    let mut packed = [0u32; 16];
    packed[..words.len()].copy_from_slice(words);
    let handle = ctx.create_training_buffer(BufferDesc {
        label: ResourceLabel::parse("spirula:train:buffer:refinement-uniform")?,
        size: UNIFORM_BYTES,
        usage: BufferUsage::UNIFORM_UPLOAD,
    })?;
    ctx.upload_buffer(&handle, 0, packed.map(u32::to_le_bytes).as_flattened())?;
    Ok(handle)
}

fn dispatch(
    ctx: &mut GpuContext,
    entry: &str,
    params: &BufferHandle,
    input: Binding<'_>,
    output: Binding<'_>,
    operands: &[Binding<'_>],
    invocations: u32,
) -> Result<(), DomainError> {
    let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
        label: ResourceLabel::parse("spirula:train:pipeline:resident-refinement")?,
        source: SHADER.to_owned(),
        entry_point: entry.to_owned(),
        spec: SpecConstants::empty(),
        bind_layout_version: 1,
    })?;
    ctx.dispatch_native_refinement(&pipeline, params, input, output, operands, invocations)
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("complete refinement word"),
    )
}

fn invalid(message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::IntegrityMismatch, message).expect("refinement error")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        NativeTrainingScheduleInput, RefinementScoreInput, resolve_native_training_schedule,
    };

    #[test]
    fn c15_window_encloses_tight_opacity_and_raster_thresholds() {
        let b1 = f64::from(0.9_f32);
        let b2 = f64::from(0.999_f32);
        assert!(1.004 * b1 / b2.sqrt() < 0.905);
        assert!(1.004 * (1.0 - b1) / (1.0 - b2).sqrt() < 3.18);
        let rate = 0.025_f32;
        for lr in [rate.next_down(), rate, rate.next_up()] {
            let mut range = LogitRange {
                low: -5.9588695,
                high: 4.896843,
                motion: Some(AdamMotion { age: 1, ratio: 0.0 }),
            };
            let mut weight = range.sigmoid_bound();
            for step in 1..=5 {
                weight = next_weight_bound(
                    Some(weight),
                    weight_decay(step, Some(step - 1), 20_000.0),
                    device_raster_bound(range.sigmoid_bound()),
                )
                .unwrap();
                range = range.advance(lr).unwrap();
            }
            assert!(range.sigmoid_bound() < 0.99826_f32.next_down());
            assert!(weight < 0.997605_f32.next_down());
        }
    }

    #[test]
    fn c15_window_survives_finite_world_and_positive_cutoff_after_noise() {
        let motion = AdamMotion { age: 1, ratio: 0.0 };
        let mut score = refinement_score_config(&TrainConfig::default(), 1);
        score.dead_criterion = RefinementDeadCriterion::Opacity;
        score.dead_after_steps = 0;
        for (world_log_limit, threshold) in
            [(f32::INFINITY, 1e-8), (-0.661523, 0.0), (-0.661523, 0.0001)]
        {
            let clip = HardSizeClip {
                screen_limit: 0.1,
                hardness: 1.5,
                world_log_limit,
            };
            let mut floor = ScaleFloor {
                low: -35.717,
                motion,
            };
            let mut range = LogitRange {
                low: -5.959,
                high: 4.897,
                motion: Some(motion),
            };
            for step in 1..=6 {
                floor = floor.advance(0.0201, Some(clip)).unwrap();
                range = range.advance(0.0251).unwrap();
                if step >= 3 {
                    let bounds = OpacityBounds {
                        after: Some(range),
                        scale_floor: Some(floor),
                        ..Default::default()
                    };
                    score.min_opacity = threshold;
                    assert!(bounds.excludes_death(score));
                    assert!(!bounds.excludes_death(RefinementScoreConfig {
                        dead_after_steps: 1,
                        ..score
                    }));
                    assert!(!bounds.excludes_death(RefinementScoreConfig {
                        min_opacity: 0.1,
                        ..score
                    }));
                    floor.motion.requantize();
                    range.motion.as_mut().unwrap().requantize();
                }
            }
        }
    }

    #[test]
    fn c15_window_sparse_opacity_and_weight_keep_exception_count() {
        let cancel = CancelToken::new();
        let config = TrainConfig::default();
        let mut update = resolve_native_training_schedule(
            NativeTrainingScheduleInput {
                config: &config,
                train_frame_scale: 1.0,
                splat_linear: false,
                logical_step: 0,
                stored_sh_degree: 0,
                run_iterations: config.num_iterations,
            },
            &cancel,
        )
        .unwrap()
        .step
        .update;
        let mut score = refinement_score_config(&config, 1);
        score.min_opacity = 0.999;
        const DIM: usize = 14;
        const STRIDE: usize = 4 * (4 * DIM + 4);
        let logits = [-6.0_f32, 10.0, 4.896843, 0.0];
        let mut data = [0u8; STRIDE * 4];
        for (row, logit) in data.as_chunks_mut::<STRIDE>().0.iter_mut().zip(logits) {
            row[40..44].copy_from_slice(&logit.to_le_bytes());
            row[STRIDE - 12..STRIDE - 8].copy_from_slice(&1_u32.to_le_bytes());
        }
        let mut preview = |criterion, rate, packed: &[u8], history| {
            update.lr_opacities = rate;
            score.dead_criterion = criterion;
            ResidentScore::refinement_bounds(
                None,
                Some(&logits),
                (packed, DIM),
                update,
                None,
                score,
                Some(1.0 / 255.0),
                None,
                history,
                &cancel,
            )
            .unwrap()
            .live_limit(4)
        };
        use RefinementDeadCriterion::{Either, MaxWeight, Opacity};
        for (criterion, rate) in [(Opacity, 0.001), (MaxWeight, 0.0), (Either, 0.001)] {
            assert_eq!(preview(criterion, rate, &data, None), 1);
        }
        let mut history = [0u8; 4 * ROW_BYTES as usize];
        history[12..16].copy_from_slice(&1.0001_f32.to_le_bytes());
        let host = NativeRefinementScoreState::from_resident_rows(&history, 1, &cancel).unwrap();
        assert_eq!(preview(MaxWeight, 0.0, &data, Some(&host)), 2);
        let first = 4 * (2 * DIM + 10);
        let second = first + 4 * DIM;
        data[first..first + 4].copy_from_slice(&0.5_f32.to_le_bytes());
        assert_eq!(preview(Opacity, 0.001, &data, None), 4);
        data[second..second + 4].copy_from_slice(&1_f32.to_le_bytes());
        assert_eq!(preview(Opacity, 0.001, &data, None), 1);
        data[STRIDE - 12..STRIDE - 8].copy_from_slice(&2_u32.to_le_bytes());
        assert_eq!(preview(Opacity, 0.001, &data, None), 4);
        assert_eq!(preview(Opacity, 0.0, &data, None), 1);
    }

    #[test]
    fn c15_split_window_keeps_known_moments_across_rate_changes() {
        let cancel = CancelToken::new();
        let split = LogitRange {
            low: -0.01,
            high: 0.21,
            motion: None,
        };
        for initial in [0.0, 0.001, 0.025] {
            let mut live =
                FixedLive::scan(&[-5.95887, 4.896843, 10.0, 10.0], 0.999, &cancel).unwrap();
            live.remaining.motion = Some(AdamMotion { age: 1, ratio: 0.0 });
            for _ in 0..3 {
                live = live.advance(initial, None).unwrap();
            }
            live.apply_pairs(1, true, 4, split);
            assert_eq!(live.rows, 1);
            live.remaining.motion.as_mut().unwrap().requantize();
            for rate in [0.0, 0.001, 0.025] {
                let next = live.advance(rate, None).unwrap();
                assert_eq!(next.advance(rate, None).unwrap().rows, 1);
            }
            assert!(live.advance(1.0, None).is_none());
        }
        let mut near = FixedLive::scan(&[10.0, -6.0], 0.999, &cancel).unwrap();
        near.remaining.motion = Some(AdamMotion { age: 4, ratio: 5.0 });
        near.apply_pairs(1, true, 2, LogitRange { high: 6.8, ..split });
        assert_eq!(near.rows, 0);
        assert_eq!(near.advance(0.025, None).unwrap().rows, 2);
    }

    #[test]
    fn c15_window_real_relocation_removes_donors_below_cutoff() {
        let mut ctx = match GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) if std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none() => {
                eprintln!("GPU unavailable: {error:?}");
                return;
            }
            Err(error) => panic!("GPU unavailable: {error:?}"),
        };
        let cancel = CancelToken::new();
        let config = TrainConfig {
            min_opacity: 0.75,
            dead_criterion: "opacity".into(),
            max_split_fraction: 1.0,
            cap_max: 4,
            ..Default::default()
        };
        let schedule = resolve_native_training_schedule(
            NativeTrainingScheduleInput {
                config: &config,
                train_frame_scale: 1.0,
                splat_linear: false,
                logical_step: 2,
                stored_sh_degree: 0,
                run_iterations: config.num_iterations,
            },
            &cancel,
        )
        .unwrap();
        let logits = [10.0_f32, 10.0, -5.0, -5.0];
        for (factor, expected) in [(0.5, 1), (0.9, 3)] {
            let mut draws = RefinementDraws::new(&config, schedule, 4, 4);
            draws.opacity_k = factor;
            let handle = buffer(
                &mut ctx,
                "refinement-test-scores",
                allocation_bytes(4),
                BufferUsage::STORAGE_COPY,
            )
            .unwrap();
            let mut data = [0_u8; 4 * ROW_BYTES as usize + 4];
            for (i, row) in data
                .as_chunks_mut::<{ ROW_BYTES as usize }>()
                .0
                .iter_mut()
                .enumerate()
            {
                row[..4].copy_from_slice(&f32::from(u8::from(i == 0)).to_le_bytes());
                row[16..20].copy_from_slice(&logits[i].to_le_bytes());
                row[20..24].copy_from_slice(&u32::from(i >= 2).to_le_bytes());
            }
            ctx.upload_buffer(&handle, 0, &data).unwrap();
            let mut state = ResidentScore {
                handle,
                capacity: 4,
                count: 4,
                step: 2,
                survival: None,
                max_weight_bound: None,
                opacity_range: None,
                scale_floor: None,
                zero_scores: false,
                fixed_live: Some(FixedLive::scan(&logits, config.min_opacity, &cancel).unwrap()),
            };
            let (report, _passes) = state
                .grow(&mut ctx, &config, &draws, u64::MAX, &cancel)
                .unwrap();
            state.finish_reset(&mut ctx, u64::MAX, &cancel).unwrap();
            assert_eq!(report.relocated, 1);
            let mut live = state.fixed_live.unwrap();
            assert_eq!(live.rows, expected);
            assert!(live.advance(0.001, None).is_none());
            // No death mask in append. A low pair cannot remove a
            // counted donor, while a high pair can add two exceptions.
            let low = LogitRange {
                low: -5.0,
                high: 0.0,
                motion: None,
            };
            live.apply_pairs(1, false, 5, low);
            assert_eq!(live.rows, expected);
            live.apply_pairs(1, false, 6, LogitRange { high: 10.0, ..low });
            assert_eq!(live.rows, expected + 2);
        }
    }

    #[test]
    fn c15_cold_weight_bound_covers_logits_and_preserves_high_donors() {
        let cancel = CancelToken::new();
        let bound = |values: &[f32]| ResidentScore::initial_weight_bound(values, &cancel).unwrap();
        for i in -1280..=1280 {
            let x = i as f32 / 16.0;
            let actual = 1.0 / (1.0 + (-x).exp());
            assert!(actual <= bound(&[x]), "logit {x}");
        }
        let mut logits = [-2.0; 257];
        logits[256] = 4.896843;
        assert!(bound(&logits) < DEVICE_RASTER_BOUND);
        logits[256] = 10.0;
        assert!(bound(&logits) > DEVICE_RASTER_BOUND);
        assert_eq!(bound(&[100.0]), 1.0);
        assert_eq!(bound(&[f32::NAN]), 1.0);
        cancel.request(spirula_core::CancelReason::User);
        assert!(ResidentScore::initial_weight_bound(&logits, &cancel).is_err());
    }

    #[test]
    fn c15_low_logits_preserve_the_normal_peak() {
        let cancel = CancelToken::new();
        let peak = 4.896843;
        let expected = ResidentScore::initial_weight_bound(&[peak], &cancel).unwrap();
        assert!(expected < 0.993);
        for low in [
            (-80_f32).next_up(),
            -80.0,
            (-80_f32).next_down(),
            -81.0,
            -87.0,
        ] {
            for logits in [[low, peak], [peak, low]] {
                assert_eq!(
                    ResidentScore::initial_weight_bound(&logits, &cancel).unwrap(),
                    expected
                );
            }
        }
    }

    #[test]
    fn c15_opacity_proof_requires_current_logits_and_zero_effective_rate() {
        let cancel = CancelToken::new();
        let limit = 87.33652_f32;
        let bound = |values: &[f32]| ResidentScore::initial_weight_bound(values, &cancel).unwrap();
        assert_eq!(bound(&[-limit, 4.0]), bound(&[4.0]));
        for unknown in [
            MIN_NORMAL_LOGIT.next_down(),
            -100.0,
            limit.next_up(),
            100.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            assert_eq!(bound(&[unknown, 4.0]), 1.0);
        }
        let mut score = refinement_score_config(&TrainConfig::default(), 1);
        score.min_opacity = DEVICE_RASTER_BOUND.next_down();
        for (logits, lr, proof) in [
            (Some(&[4.896843][..]), 0.0, true),
            (Some(&[4.896843][..]), f32::MIN_POSITIVE, false),
            (Some(&[10.0][..]), 0.0, false),
            (None, 0.0, false),
        ] {
            let opacity = ResidentScore::opacity_bounds(None, logits, None, lr, &cancel).unwrap();
            for criterion in [
                RefinementDeadCriterion::Opacity,
                RefinementDeadCriterion::Either,
            ] {
                score.dead_criterion = criterion;
                assert_eq!(
                    ResidentScore::all_rows_dead(score, None, opacity.updated),
                    proof
                );
            }
            score.dead_criterion = RefinementDeadCriterion::MaxWeight;
            assert!(!ResidentScore::all_rows_dead(score, None, opacity.updated));
            assert_eq!(
                device_raster_bound(opacity.updated) <= score.min_opacity,
                proof
            );
        }
    }

    #[test]
    fn c15_equal_weight_cutoff_does_not_round_up_twice() {
        let cancel = CancelToken::new();
        assert_eq!(weight_decay(1, Some(0), 100_000_000.0), 1.0);
        for bits in 0x40dc_ffee..=0x40dd_002d {
            let logit = f32::from_bits(bits);
            let bound = ResidentScore::initial_weight_bound(&[logit], &cancel).unwrap();
            assert!(1.0 / (1.0 + (-logit).exp()) <= bound);
            assert!(bound <= DEVICE_RASTER_BOUND, "{bits:#x}: {bound}");
        }
    }

    #[test]
    fn c15_normal_reciprocal_tail_keeps_the_mixed_table_peak() {
        let cancel = CancelToken::new();
        let peak = 4.896843;
        let bound = |values: &[f32]| ResidentScore::initial_weight_bound(values, &cancel).unwrap();
        for bits in 0xc2ae_ac4b..=0xc2ae_ac4e {
            let low = f32::from_bits(bits);
            assert_eq!(bound(&[low, peak]), bound(&[peak]), "{bits:#x}");
            assert!(bound(&[low]) >= 1.0 / (1.0 + (-low).exp()));
        }
        assert_eq!(bound(&[f32::from_bits(0xc2ae_ac4f), peak]), 1.0);
    }

    #[test]
    fn c15_exp_rounding_preserves_the_weight_endpoint() {
        let cancel = CancelToken::new();
        for bits in 0x40dc_ffee..=0x40dd_00a8 {
            let peak = f32::from_bits(bits);
            let bound = ResidentScore::initial_weight_bound(&[-5.9588695, peak], &cancel).unwrap();
            assert!(bound >= 1.0 / (1.0 + (-peak).exp()));
            assert!(bound <= DEVICE_RASTER_BOUND, "{bits:#x} {bound}");
        }
    }

    #[test]
    fn c15_raster_attenuation_respects_the_before_opacity() {
        let before = 0.99258584;
        let bound = device_raster_bound(before);
        assert!((before..=0.99259).contains(&bound));
        assert_eq!(device_raster_bound(1.0), DEVICE_RASTER_BOUND);
    }

    #[test]
    fn c15_fixed_opacity_death_uses_the_active_range() {
        let cancel = CancelToken::new();
        let mut score = refinement_score_config(&TrainConfig::default(), 1);
        score.min_opacity = 0.99258584_f32.next_down();
        let logits = [-5.9588695, 4.896843];
        let bound = ResidentScore::initial_weight_bound(&logits, &cancel).unwrap();
        for criterion in [
            RefinementDeadCriterion::Opacity,
            RefinementDeadCriterion::Either,
        ] {
            score.dead_criterion = criterion;
            assert!(ResidentScore::all_rows_dead(score, None, bound));
        }
    }

    #[test]
    fn c15_opacity_motion_requires_matching_packed_moments_and_ages() {
        const DIM: usize = 14;
        const STRIDE: usize = 4 * (4 * DIM + 4);
        const AGE: usize = 4 * (4 * DIM + 1);
        const FIRST: usize = 4 * (2 * DIM + 10);
        let cancel = CancelToken::new();
        let logits = [-5.9588695, 4.896843];
        let mut rows = [0u8; STRIDE * 2];
        for (row, value) in rows.as_chunks_mut::<STRIDE>().0.iter_mut().zip(logits) {
            row[AGE..AGE + 4].copy_from_slice(&1_u32.to_le_bytes());
            row[40..44].copy_from_slice(&f32::to_le_bytes(value));
        }
        let scan = |rows: &[u8]| {
            LogitRange::scan(&logits, Some((rows, DIM)), &cancel)
                .unwrap()
                .unwrap()
        };
        for rate in [1e-30, 0.001, 0.025] {
            let mut range = scan(&rows);
            for age in 1..=6 {
                assert_eq!(range.motion.unwrap().age, age);
                let next = range.advance(rate).unwrap();
                assert!(next.low <= range.low && next.high >= range.high);
                if age <= 5 {
                    assert!(next.sigmoid_bound() < DEVICE_RASTER_BOUND);
                }
                range = next;
            }
        }
        rows[FIRST..FIRST + 4].copy_from_slice(&1_f32.to_le_bytes());
        assert!(scan(&rows).advance(0.001).is_none());
        rows[STRIDE + AGE..STRIDE + AGE + 4].copy_from_slice(&2_u32.to_le_bytes());
        let mixed = scan(&rows);
        assert!(mixed.motion.is_none());
        assert!(mixed.advance(0.001).is_none());
        assert_eq!(
            mixed.advance(0.0).unwrap().sigmoid_bound(),
            mixed.sigmoid_bound()
        );
    }

    #[test]
    fn c15_finite_window_bounds_both_sides_of_the_adam_update() {
        let rate = 0.025_f32;
        for lr in [rate.next_down(), rate, rate.next_up()] {
            let mut range = LogitRange {
                low: -5.9588695,
                high: 4.896843,
                motion: Some(AdamMotion { age: 1, ratio: 0.0 }),
            };
            for _ in 1..=5 {
                let raster = device_raster_bound(range.sigmoid_bound());
                range = range.advance(lr).unwrap();
                assert!(range.sigmoid_bound() < 0.9984_f32.next_down());
                assert!(raster < 0.99775_f32.next_down());
            }
        }
    }

    #[test]
    fn c15_bias_encloses_device_pow_across_supported_ages() {
        let eps = f64::from(f32::EPSILON);
        for age in 1..=256 {
            let t = f64::from(age);
            for (beta, sign) in [(0.9_f32, 1.0), (0.999, -1.0)] {
                let log = f64::from(beta).log2();
                let error = 2.0_f64.powi(-21);
                let z = t * (log + sign * error) * (1.0 - sign * eps);
                let ulps = 3.0 + 2.0 * t * (log.abs() + error) * (1.0 + eps);
                let bias = (1.0 - z.exp2() * (1.0 + sign * ulps * eps)) * (1.0 - sign * eps);
                if beta == 0.9 {
                    assert!((1.0 + 2.5 * eps) / bias < 1.001 / (1.0 - 0.9_f64.powi(age)));
                } else {
                    assert!(bias < 0.0011 * t);
                }
            }
        }
        for (age, ratio) in [(0, 0.0), (257, 0.0), (1, f64::NAN), (1, 129.0)] {
            assert!(AdamMotion { age, ratio }.advance(0.025).is_none());
        }
    }

    #[test]
    fn c15_fixed_live_counts_protect_both_entries_after_a_split() {
        let cancel = CancelToken::new();
        for n in [0, 1, 3, 257] {
            let mut values = [4.896843; 257];
            values[..n].fill(10.0);
            let mut live = FixedLive::scan(&values, 0.999, &cancel).unwrap();
            assert_eq!(live.rows, n);
            let pairs = n.min(257 - n);
            live.split(pairs, true, 257);
            assert_eq!(live.rows, n + pairs);
            live.split(2, false, 259);
            assert_eq!(live.rows, (n + pairs + 4).min(259));
        }
        let unknown = [f32::NAN, f32::NEG_INFINITY, -100.0, 100.0];
        assert_eq!(FixedLive::scan(&unknown, 0.999, &cancel).unwrap().rows, 4);
    }

    #[test]
    fn c15_scale_floor_tracks_the_maximum_axis_and_requantization() {
        const DIM: usize = 14;
        const STRIDE: usize = 4 * (4 * DIM + 4);
        let cancel = CancelToken::new();
        let mut data = [0u8; STRIDE * 2];
        for (i, row) in data.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
            let age = 4 * (4 * DIM + 1);
            row[age..age + 4].copy_from_slice(&1_u32.to_le_bytes());
            for axis in 7..10 {
                let value = if axis == 7 + i { -35.717_f32 } else { -42.0 };
                row[4 * axis..4 * axis + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        let scan = |rows: &[u8]| ScaleFloor::scan(rows, DIM, &cancel).unwrap();
        let mut floor = scan(&data).unwrap();
        let clip = HardSizeClip {
            screen_limit: 0.01,
            hardness: 1.5,
            world_log_limit: f32::INFINITY,
        };
        assert_eq!(floor.low, -35.717);
        for step in 1..=6 {
            floor = floor.advance(0.0201, Some(clip)).unwrap();
            assert!(floor.low > -40.0);
            let before = floor.motion.ratio;
            floor.motion.requantize();
            assert!(floor.motion.ratio > before);
            assert_eq!(floor.motion.age, step + 1);
        }
        assert!(floor.advance(0.0201, Some(clip)).unwrap().low <= -40.0);
        assert!(
            floor
                .advance(
                    0.0,
                    Some(HardSizeClip {
                        world_log_limit: -41.0,
                        ..clip
                    })
                )
                .is_none()
        );
        let first = 4 * (2 * DIM + 9);
        data[first..first + 4].copy_from_slice(&1_f32.to_le_bytes());
        assert!(scan(&data).unwrap().advance(0.02, None).is_none());
        let age = STRIDE + 4 * (4 * DIM + 1);
        data[age..age + 4].copy_from_slice(&2_u32.to_le_bytes());
        assert!(scan(&data).is_none());
    }

    #[test]
    fn c15_weight_bound_tracks_source_decay_and_unknown_history() {
        let fresh = Some(1.0);
        let initial = weight_decay(0, None, 800.0);
        assert_eq!(
            next_weight_bound(fresh, initial, DEVICE_RASTER_BOUND),
            fresh
        );
        let uploaded = next_weight_bound(fresh, initial, 1.0001);
        assert_eq!(uploaded, Some(1.0001));
        for prior in [1.0_f32.next_up(), 1.0001] {
            assert_eq!(
                next_weight_bound(Some(prior), 1.0, DEVICE_RASTER_BOUND),
                Some(prior)
            );
            assert_eq!(next_weight_bound(fresh, initial, prior), Some(prior));
        }
        let decay = weight_decay(1, Some(0), 800.0);
        assert!(next_weight_bound(uploaded, decay, DEVICE_RASTER_BOUND).unwrap() < 1.0);
        assert_eq!(next_weight_bound(None, decay, DEVICE_RASTER_BOUND), None);
        assert_eq!(
            next_weight_bound(fresh, 0.5, DEVICE_RASTER_BOUND),
            Some(0.999)
        );
        assert_eq!(next_weight_bound(Some(0.5), decay, 0.75), Some(0.75));
    }

    #[test]
    fn c15_reentry_previews_both_uploaded_weight_sources() {
        use spirula_render::{
            DensifyAccumMode, RASTER_SCORE_CONTRACT_VERSION, ScoreArithmetic, ScoreMapIdentity,
            SourceRasterScore,
        };
        let cancel = CancelToken::new();
        let config = TrainConfig::default();
        let mut score = refinement_score_config(&config, 1);
        score.dead_criterion = RefinementDeadCriterion::MaxWeight;
        score.min_opacity = 1.0;
        score.max_weight_half_life = 20_000.0;
        let mut raster = RasterScoreOutput {
            contract_version: RASTER_SCORE_CONTRACT_VERSION,
            mode: DensifyAccumMode::Sum,
            identity: ScoreMapIdentity::PublishedRaw,
            arithmetic: ScoreArithmetic::DeviceF32,
            width: 1,
            height: 1,
            scores: vec![SourceRasterScore {
                source_index: 0,
                accum_weight: 1.0,
                max_weight: 1.0,
                contributing_pixels: 1,
            }],
            avg_num: vec![],
            avg_den: vec![],
            processed_pixels: 1,
            processed_layers: 1,
            cutoff_skipped_layers: 0,
            early_out_pixels: 0,
            retained_host_bytes: 1024,
            host_peak_bound_bytes: 2048,
        };
        let update = resolve_native_training_schedule(
            NativeTrainingScheduleInput {
                config: &config,
                train_frame_scale: 1.0,
                splat_linear: false,
                logical_step: 0,
                stored_sh_degree: 0,
                run_iterations: config.num_iterations,
            },
            &cancel,
        )
        .unwrap()
        .step
        .update;
        let packed = [0u8; 4 * (4 * 14 + 4)];
        let proof = |cutoff, raster: Option<&RasterScoreOutput>, history| {
            ResidentScore::refinement_bounds(
                None,
                Some(&[-6.0]),
                (&packed, 14),
                update,
                None,
                score,
                cutoff,
                raster,
                history,
                &cancel,
            )
            .unwrap()
        };
        let before = ResidentScore::initial_weight_bound(&[-6.0], &cancel).unwrap();
        for cutoff in [before.next_down(), before, before.next_up(), 1.0 / 255.0] {
            let preview = proof(Some(cutoff), None, None);
            assert_eq!(preview.zero_scores, cutoff > before);
            assert_eq!(preview.device_raster == Some(0.0), cutoff > before);
        }
        assert!(!proof(None, None, None).zero_scores);
        assert!(!proof(None, Some(&raster), None).zero_scores);
        raster.scores[0].accum_weight = 0.0;
        assert!(proof(None, Some(&raster), None).zero_scores);
        let row = [1.0_f32, 1., 0., 1.0001, 0., 0.].map(f32::to_le_bytes);
        let prior =
            NativeRefinementScoreState::from_resident_rows(row.as_flattened(), 1, &cancel).unwrap();
        assert!(!proof(Some(1.0 / 255.0), None, Some(&prior)).zero_scores);
        raster.scores[0].accum_weight = 1.0;
        for (prior, current, no_donor) in [
            (1.0, 1.0, true),
            (1.0, f64::from(1.0_f32.next_up()), false),
            (1.0001, 0.5, false),
            (1.0_f32.next_up(), 0.5, true),
        ] {
            let row = [0., 0., 0., prior, 0., 0.].map(f32::to_le_bytes);
            let host =
                NativeRefinementScoreState::from_resident_rows(row.as_flattened(), 1, &cancel)
                    .unwrap();
            raster.scores[0].max_weight = current;
            raster.validate(1).unwrap();
            assert_eq!(
                ResidentScore::all_weights_dead(
                    None,
                    Some(&host),
                    0.0,
                    Some(&raster),
                    None,
                    2,
                    score,
                    &cancel,
                )
                .unwrap(),
                no_donor
            );
        }
        score.min_opacity = DEVICE_RASTER_BOUND;
        raster.scores[0].max_weight = 0.91;
        for (logit, no_donor) in [(4.896843, true), (10.0, false)] {
            let initial = ResidentScore::initial_weight_bound(&[logit], &cancel).unwrap();
            assert_eq!(
                ResidentScore::all_weights_dead(
                    None,
                    None,
                    initial,
                    Some(&raster),
                    None,
                    2,
                    score,
                    &cancel,
                )
                .unwrap(),
                no_donor
            );
        }
    }

    #[test]
    fn c15_all_dead_proof_and_zero_pair_scratch_are_distinct() {
        let mut score = refinement_score_config(&TrainConfig::default(), 1);
        score.min_opacity = 1.0;
        for criterion in [
            RefinementDeadCriterion::Opacity,
            RefinementDeadCriterion::Either,
        ] {
            score.dead_criterion = criterion;
            assert!(ResidentScore::all_rows_dead(score, None, 1.0));
            assert!(!ResidentScore::all_rows_dead(
                RefinementScoreConfig {
                    min_opacity: 1.0_f32.next_down(),
                    ..score
                },
                None,
                1.0
            ));
        }
        score.dead_criterion = RefinementDeadCriterion::MaxWeight;
        assert!(!ResidentScore::all_rows_dead(score, None, 1.0));
        score.min_opacity = 0.0;
        let clip = HardSizeClip {
            screen_limit: f32::INFINITY,
            hardness: 1.0,
            world_log_limit: -40.0,
        };
        assert!(ResidentScore::all_rows_dead(score, Some(clip), 1.0));
        assert!(!ResidentScore::all_rows_dead(
            score,
            Some(HardSizeClip {
                world_log_limit: (-40.0_f32).next_up(),
                ..clip
            }),
            1.0
        ));

        let rows = 1_000_000;
        let prefix = 4 * (3907 + 1);
        assert_eq!(
            ResidentScore::growth_scratch_bytes(rows, false, 0).unwrap(),
            2 * prefix + RESET_BYTES
        );
        let draw = NativeWeightedSampleGpuBounds::for_shape(rows, 100_000).unwrap();
        assert_eq!(
            ResidentScore::growth_scratch_bytes(rows, true, 0).unwrap(),
            prefix + 2 * UNIFORM_BYTES + draw_scratch(draw, 0)
        );
    }

    #[test]
    fn fixed_refinement_inputs_match_all_three_cpu_draws() {
        let mut ctx = match GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) if std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none() => {
                eprintln!("GPU unavailable: {error:?}");
                return;
            }
            Err(error) => panic!("GPU unavailable: {error:?}"),
        };
        let cancel = CancelToken::new();
        let config = TrainConfig {
            num_iterations: 12,
            refine_every: 2,
            refine_start_iter: 0,
            refine_stop_iter: 8,
            cap_max: 600,
            growth_factor: 1.1,
            max_split_fraction: 0.3,
            densify_oversize_split_fraction: 0.5,
            densify_oversize_score_blend: 0.5,
            densify_score_power: 1.0,
            dead_criterion: "either".into(),
            min_opacity: 0.1,
            max_screen_size: 0.25,
            ..Default::default()
        };
        let count = 520;
        let mut schedule = resolve_native_training_schedule(
            NativeTrainingScheduleInput {
                config: &config,
                train_frame_scale: 1.0,
                splat_linear: false,
                logical_step: 2,
                stored_sh_degree: 0,
                run_iterations: 12,
            },
            &cancel,
        )
        .unwrap();
        schedule.growth_cap = 600;
        let inputs: Vec<_> = (0..count)
            .map(|row| RefinementScoreInput {
                radius: if row % 3 == 0 { 0.5 } else { 0.125 },
                score: if row % 17 == 0 {
                    0.0
                } else {
                    (row % 37 + 1) as f32 / 37.0
                },
                score2: None,
                blend_weight: 0.0,
                opacity_logit: if row % 13 == 0 { -6.0 } else { 0.25 },
                max_weight: if row % 13 == 0 { 0.01 } else { 0.6 },
                visits: 0,
            })
            .collect();
        let score_config = refinement_score_config(&config, 1);
        let mut cpu = NativeRefinementScoreState::new(&inputs, 2, &cancel).unwrap();
        cpu.accumulate(2, &inputs, score_config, false, &cancel)
            .unwrap();
        let mut opacities: Vec<_> = inputs.iter().map(|input| input.opacity_logit).collect();
        let mut expected_pairs = Vec::new();
        let expected = crate::native_owner_refinement::refine_population(
            &mut cpu,
            &inputs,
            score_config,
            &config,
            schedule,
            600,
            |row| row == 256,
            |state, donors, destinations, factor| {
                let pairs: Vec<_> = donors
                    .iter()
                    .zip(destinations)
                    .map(|(&a, &b)| [a, b])
                    .collect();
                if !pairs.is_empty() {
                    expected_pairs.push(pairs);
                }
                for (&donor, &destination) in donors.iter().zip(destinations) {
                    let src = donor as usize;
                    let dst = destination as usize;
                    let old = opacities[src];
                    let new = crate::native_owner_refinement::split_opacity(old, factor);
                    state.migrate_split(src, dst, old, new)?;
                    opacities[src] = new;
                    if dst == opacities.len() {
                        opacities.push(new);
                    } else {
                        opacities[dst] = new;
                    }
                }
                Ok(())
            },
            u64::MAX,
            &cancel,
        )
        .unwrap();
        let mut rows = vec![0u32; 48 * count];
        let mut raster_rows = vec![0u32; 8 * (count + 1)];
        for (row, input) in inputs.iter().enumerate() {
            rows[48 * row + 10] = input.opacity_logit.to_bits();
            rows[48 * row + 44] = input.radius.to_bits();
            if row == 256 {
                rows[48 * row + 7..48 * row + 10].fill((-42.0f32).to_bits());
            }
            raster_rows[8 * row] = input.score.to_bits();
            raster_rows[8 * row + 2] = input.max_weight.to_bits();
        }
        let bytes = rows.len() as u64 * 4;
        let raster_bytes = raster_rows.len() as u64 * 4;
        let before = buffer(
            &mut ctx,
            "refinement-test-before",
            bytes,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let candidate = buffer(
            &mut ctx,
            "refinement-test-candidate",
            bytes,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let raster = buffer(
            &mut ctx,
            "refinement-test-raster",
            raster_bytes,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let prior = buffer(
            &mut ctx,
            "refinement-test-prior",
            4,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let handle = buffer(
            &mut ctx,
            "refinement-test-scores",
            allocation_bytes(600),
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let pack = |values: &[u32]| {
            values
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let packed = pack(&rows);
        ctx.upload_buffer(&before, 0, &packed).unwrap();
        ctx.upload_buffer(&candidate, 0, &packed).unwrap();
        ctx.upload_buffer(&raster, 0, &pack(&raster_rows)).unwrap();
        let mut gpu = ResidentScore {
            handle,
            capacity: 600,
            count: count as u32,
            step: 2,
            survival: None,
            max_weight_bound: None,
            opacity_range: None,
            scale_floor: None,
            fixed_live: None,
            zero_scores: false,
        };
        let uniform = params(
            &mut ctx,
            &[
                count as u32,
                600,
                4 | 8 | 16,
                0,
                1.0f32.to_bits(),
                config.min_opacity.to_bits(),
                config.max_screen_size.to_bits(),
                1.0f32.to_bits(),
            ],
        )
        .unwrap();
        dispatch(
            &mut ctx,
            "accumulate",
            &uniform,
            (&prior, 4),
            gpu.binding(),
            &[
                (&candidate, bytes),
                (&before, bytes),
                (&raster, raster_bytes),
            ],
            count as u32,
        )
        .unwrap();
        gpu.finish_reset(&mut ctx, u64::MAX, &cancel).unwrap();
        let draws =
            RefinementDraws::new(&config, schedule, gpu.count as usize, gpu.capacity as usize);
        let (report, passes) = gpu
            .grow(&mut ctx, &config, &draws, u64::MAX, &cancel)
            .unwrap();
        assert_eq!(report, expected);
        assert_eq!(passes.len(), 3);
        for (pass, expected) in passes.iter().zip(expected_pairs) {
            assert_eq!(pass.pairs, expected);
        }
        gpu.finish_reset(&mut ctx, u64::MAX, &cancel).unwrap();
        gpu.read(&mut ctx, u64::MAX, &cancel)
            .unwrap()
            .test_compare(&cpu);
    }
}
