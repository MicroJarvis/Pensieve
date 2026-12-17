use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_render::RasterScoreOutput;

use crate::{
    NativeFp32StepLifecycle, NativeRefinementScoreState, NativeTrainingSchedule,
    NativeWeightedSampleBudget, ReferenceSplatModel, RefinementDeadCriterion,
    RefinementScoreConfig, RefinementScoreInput, RelocationPlanBudget, RelocationPlanInput,
    native_weighted_sample_cpu, plan_relocation,
};

fn err(code: ErrorCode, field: &str, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("native refinement error")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

pub(crate) fn reserve_rows<T>(len: usize) -> Result<Vec<T>, DomainError> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(len).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "refinement_bytes",
            "could not reserve refinement rows",
        )
    })?;
    if size_of::<T>() != 0 && rows.capacity() != len {
        return Err(err(
            ErrorCode::AllocationFailed,
            "refinement_bytes",
            "row capacity exceeds bound",
        ));
    }
    Ok(rows)
}

pub(crate) fn zero_rows<T: Copy>(len: usize, value: T) -> Result<Vec<T>, DomainError> {
    let mut rows = reserve_rows(len)?;
    rows.resize(len, value);
    Ok(rows)
}

pub(crate) fn copy_rows<T: Copy>(
    source: &[T],
    cancel: &CancelToken,
) -> Result<Vec<T>, DomainError> {
    let mut rows = reserve_rows(source.len())?;
    for chunk in source.chunks(16_384) {
        cancel.check()?;
        rows.extend_from_slice(chunk);
    }
    Ok(rows)
}

pub(crate) fn active(config: &TrainConfig) -> bool {
    config.refine_every > 0
        || config.noise_lr != 0.0
        || config.noise_lr_final != 0.0
        || hard_size_clip_enabled(config)
}

fn hard_size_clip_enabled(config: &TrainConfig) -> bool {
    config.max_screen_size_clip_hardness > 1.0 || config.max_world_size.is_finite()
}

pub(crate) fn admit(config: &TrainConfig) -> Result<(), DomainError> {
    if !(config.noise_lr.is_finite()
        && config.noise_lr_final.is_finite()
        && ((config.noise_lr > 0.0 && config.noise_lr_final > 0.0)
            || (config.noise_lr == 0.0 && config.noise_lr_final == 0.0)))
        || (config.noise_lr > 0.0 && !config.use_revised_densification)
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "noise_lr",
            "refinement supports two positive revised noise rates or two zero rates",
        ));
    }
    if config.max_world_size != f32::INFINITY
        && !(config.quantization_level == 1
            && config.max_world_size.is_finite()
            && config.max_world_size > 0.0)
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "max_world_size",
            "configured refinement requires max_world_size=+Infinity or a positive finite Q1 limit",
        ));
    }
    if !config.max_screen_size_clip_hardness.is_finite()
        || ((config.refine_every > 0
            || config.noise_lr != 0.0
            || config.max_screen_size_clip_hardness > 1.0)
            && (!config.max_screen_size.is_finite() || config.max_screen_size <= 0.0))
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "max_screen_size_clip_hardness",
            "configured refinement requires a positive finite screen limit and finite hardness",
        ));
    }
    if active(config) {
        crate::admit_level1_quant_training(config)?;
    }
    if config.refine_every <= 0 {
        return Ok(());
    }
    if !config.use_revised_densification
        || !config.use_long_axis_split
        || !config.preallocate_splat_tensors
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "refine_every",
            "growth requires revised long-axis split and preallocated splat tensors",
        ));
    }
    if config.densify_learned_score
        || config.densify_score_blend_world_grad != 0.0
        || config.densify_score_clip_quantile != 1.0
        || config.densify_final_score_power != 1.0
        || config.split_weight_by_renders
        || config.densify_accum_mode != "sum"
        || !matches!(config.densify_score_mode.as_str(), "mean" | "max" | "geom")
        || !crate::resolve_raw_score_map(config)?.enabled
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "densify_score",
            "configured refinement requires a supported loss map with sum raster and mean/max/geom step reduction",
        ));
    }
    if !config.densify_loss_map_clip_quantile.is_finite() {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "densify_loss_map_clip_quantile",
            "loss-map clip quantile must be finite",
        ));
    }
    let [initial, final_value, warmup] = config.long_axis_split_opacity_k;
    if !config.growth_factor.is_finite()
        || !(1.0..=2.0).contains(&config.growth_factor)
        || !(0.0..=1.0).contains(&config.max_split_fraction)
        || !(0.0..=1.0).contains(&config.densify_oversize_split_fraction)
        || !config.densify_oversize_score_blend.is_finite()
        || config.densify_oversize_score_blend < 0.0
        || !config.densify_loss_map_power.is_finite()
        || config.densify_loss_map_power <= 0.0
        || !config.densify_score_power.is_finite()
        || config.densify_score_power < 0.0
        || !config.dead_after_epochs.is_finite()
        || config.dead_after_epochs < 0.0
        || !(0.0..=1.0).contains(&config.min_opacity)
        || !matches!(
            config.dead_criterion.as_str(),
            "opacity" | "max_weight" | "either"
        )
        || !(initial > 0.0 && initial < 1.0 && final_value > 0.0 && final_value < 1.0)
        || !(0.0..i32::MAX as f32).contains(&warmup)
    {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "densify",
            "invalid growth, score, or long-axis split settings",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct HardSizeClip {
    pub(crate) screen_limit: f32,
    pub(crate) hardness: f32,
    pub(crate) world_log_limit: f32,
}

impl HardSizeClip {
    pub(crate) fn at_step(config: &TrainConfig, step: i32, train_frame_scale: f32) -> Option<Self> {
        if !hard_size_clip_enabled(config)
            || (config.max_screen_size_penalty > 0.0
                && config.refine_every > 0
                && step % config.refine_every != 0)
        {
            return None;
        }
        Some(Self {
            screen_limit: if config.max_screen_size_clip_hardness > 1.0 {
                config.max_screen_size
            } else {
                f32::INFINITY
            },
            hardness: config.max_screen_size_clip_hardness,
            world_log_limit: (config.max_world_size * train_frame_scale).ln(),
        })
    }

    fn apply(self, scale: &mut Vector3<f32>, radius: f32) {
        let factor = (radius / self.screen_limit).min(self.hardness);
        if factor > 1.0 {
            *scale = scale.add_scalar(-factor.ln());
        }
        if self.world_log_limit.is_finite() {
            *scale = scale.map(|axis| axis.min(self.world_log_limit));
        }
    }
}

pub(crate) fn condition_map(
    map: &[f32],
    clip_quantile: f32,
    normalize_median: bool,
    power: f32,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    cancel.check()?;
    let mut conditioned = reserve_rows(map.len())?;
    let do_clip = clip_quantile > 0.0 && clip_quantile < 1.0;
    let (clip, inverse_median) = if do_clip || normalize_median {
        let mut maximum_bits = 0;
        for chunk in map.chunks(4096) {
            cancel.check()?;
            for &value in chunk {
                let bits = value.to_bits();
                if bits < f32::INFINITY.to_bits() {
                    maximum_bits = maximum_bits.max(bits);
                }
            }
        }
        let (threshold, inverse_median) = if maximum_bits == 0 {
            (1.0, 1.0)
        } else {
            for chunk in map.chunks(4096) {
                cancel.check()?;
                conditioned.extend(
                    chunk
                        .iter()
                        .copied()
                        .filter(|value| (1..maximum_bits).contains(&value.to_bits())),
                );
            }
            if conditioned.is_empty() {
                let maximum = flush_score_subnormal(f32::from_bits(maximum_bits));
                (
                    flush_score_subnormal(maximum * 0.5),
                    flush_score_subnormal(2.0 / maximum),
                )
            } else {
                let threshold = if do_clip {
                    lower_quantile(&mut conditioned, clip_quantile)
                } else {
                    1.0
                };
                cancel.check()?;
                let inverse_median = if normalize_median {
                    flush_score_subnormal(
                        1.0 / flush_score_subnormal(lower_quantile(&mut conditioned, 0.5)),
                    )
                } else {
                    1.0
                };
                conditioned.clear();
                (threshold, inverse_median)
            }
        };
        (
            do_clip.then_some(threshold),
            normalize_median.then_some(inverse_median),
        )
    } else {
        (None, None)
    };
    for chunk in map.chunks(4096) {
        cancel.check()?;
        conditioned.extend(chunk.iter().map(|&value| {
            let value = if let Some(clip) = clip
                && (value.is_nan() || flush_score_subnormal(value) > flush_score_subnormal(clip))
            {
                clip
            } else {
                value
            };
            let value = match inverse_median {
                Some(inverse) => flush_score_subnormal(flush_score_subnormal(value) * inverse),
                None => value,
            };
            if power == 1.0 {
                value
            } else {
                flush_score_subnormal(value.max(0.0)).powf(power)
            }
        }));
    }
    Ok(conditioned)
}

fn flush_score_subnormal(value: f32) -> f32 {
    if value.is_subnormal() {
        0.0_f32.copysign(value)
    } else {
        value
    }
}

fn lower_quantile(population: &mut [f32], quantile: f32) -> f32 {
    let last = population.len() - 1;
    let rank = ((quantile * last as f32) as usize).min(last);
    let (_, value, _) = population.select_nth_unstable_by(rank, f32::total_cmp);
    *value
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeRefinementReport {
    pub added: usize,
    pub relocated: usize,
    pub dead: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_frame(
    state: &mut Option<NativeRefinementScoreState>,
    config: &TrainConfig,
    step: i32,
    steps_per_epoch: usize,
    radii: &[f32],
    raster: Option<&RasterScoreOutput>,
    count: usize,
    metadata: impl Fn(usize) -> (f32, f32, u32),
    cancel: &CancelToken,
) -> Result<(Vec<RefinementScoreInput>, RefinementScoreConfig), DomainError> {
    let raster = raster.ok_or_else(|| {
        err(
            ErrorCode::InvalidState,
            "densify_score",
            "missing conditioned raster score",
        )
    })?;
    raster.validate_cancellable(count, cancel)?;
    let score_config = refinement_score_config(config, steps_per_epoch);
    let mut inputs = reserve_rows(count)?;
    for (index, score) in raster.scores.iter().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        let (before, after, visits) = metadata(index);
        inputs.push(RefinementScoreInput {
            radius: radii[index],
            score: score.accum_weight as f32,
            score2: None,
            blend_weight: 0.0,
            opacity_logit: if state.is_none() { before } else { after },
            max_weight: score.max_weight as f32,
            visits,
        });
    }
    if state.is_none() {
        *state = Some(NativeRefinementScoreState::new(&inputs, step, cancel)?);
        for (index, input) in inputs.iter_mut().enumerate() {
            input.opacity_logit = metadata(index).1;
        }
    }
    state
        .as_mut()
        .expect("score state initialized")
        .accumulate(step, &inputs, score_config, false, cancel)?;
    Ok((inputs, score_config))
}

pub(crate) fn refinement_score_config(
    config: &TrainConfig,
    steps_per_epoch: usize,
) -> RefinementScoreConfig {
    RefinementScoreConfig {
        mode: match config.densify_score_mode.as_str() {
            "max" => crate::RefinementScoreMode::Max,
            "geom" => crate::RefinementScoreMode::Geom,
            _ => crate::RefinementScoreMode::Mean,
        },
        score_power: config.densify_score_power,
        max_screen_size: config.max_screen_size,
        max_weight_half_life: config.max_batch_per_epoch.max(1) as f32,
        min_opacity: config.min_opacity,
        dead_after_steps: if config.dead_after_epochs > 0.0 {
            (f64::from(config.dead_after_epochs) * steps_per_epoch as f64)
                .round()
                .clamp(1.0, 65535.0) as u32
        } else {
            0
        },
        dead_criterion: match config.dead_criterion.as_str() {
            "opacity" => RefinementDeadCriterion::Opacity,
            "max_weight" => RefinementDeadCriterion::MaxWeight,
            _ => RefinementDeadCriterion::Either,
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_candidate(
    model: &mut ReferenceSplatModel,
    lifecycle: &mut NativeFp32StepLifecycle,
    state: &mut Option<NativeRefinementScoreState>,
    config: &TrainConfig,
    schedule: NativeTrainingSchedule,
    hard_clip: Option<HardSizeClip>,
    steps_per_epoch: usize,
    initial_opacity: impl Fn(usize) -> f32,
    radii: &[f32],
    raster: Option<&RasterScoreOutput>,
    scratch_bytes: u64,
    cancel: &CancelToken,
) -> Result<NativeRefinementReport, DomainError> {
    let step = schedule.step.logical_step;
    let count = model.layout().count();
    let track_score = config.refine_every > 0 && schedule.refinement.ongoing;
    if let Some(clip) = hard_clip {
        let (_, scales, _, _) = model.refinement_geometry();
        for (index, scale) in scales[..count].iter_mut().enumerate() {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            clip.apply(scale, radii[index]);
        }
    }
    let report = if track_score {
        let opacity = model.tensors().opacities_logit;
        let (inputs, score_config) = accumulate_frame(
            state,
            config,
            step,
            steps_per_epoch,
            radii,
            raster,
            count,
            |index| {
                (
                    initial_opacity(index),
                    opacity[index],
                    lifecycle.optimizer().visits()[index],
                )
            },
            cancel,
        )?;
        let state = state.as_mut().expect("score state initialized");
        if schedule.refinement.grows {
            let scale_dead = copy_scale_dead(model, cancel)?;
            refine_population(
                state,
                &inputs,
                score_config,
                config,
                schedule,
                model.layout().capacity(),
                |index| scale_dead[index],
                |state, donors, destinations, opacity_k| {
                    apply_pairs(
                        model,
                        lifecycle,
                        state,
                        donors,
                        destinations,
                        opacity_k,
                        cancel,
                    )
                },
                scratch_bytes,
                cancel,
            )?
        } else {
            NativeRefinementReport::default()
        }
    } else {
        *state = None;
        NativeRefinementReport::default()
    };
    if schedule.noise.enabled {
        let (means, scales, quats, opacities) = model.refinement_geometry();
        for (index, mean) in means[..count].iter_mut().enumerate() {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            if radii[index] > 0.0 {
                *mean = noise_mean(
                    *mean,
                    scales[index],
                    quats[index],
                    opacities[index],
                    schedule.noise.amplitude,
                );
                if !mean.iter().all(|value| value.is_finite()) {
                    return Err(err(
                        ErrorCode::ValueOutOfRange,
                        "noise_lr",
                        "refined mean became nonfinite",
                    ));
                }
            }
        }
    }
    lifecycle
        .optimizer_mut()
        .bind_refined_model(model, cancel)?;
    Ok(report)
}

fn copy_scale_dead(
    model: &ReferenceSplatModel,
    cancel: &CancelToken,
) -> Result<Vec<bool>, DomainError> {
    let count = model.layout().count();
    let mut dead = reserve_rows(count)?;
    for (index, scale) in model.tensors().scales_log[..count].iter().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        dead.push(scale.max() <= -40.0);
    }
    Ok(dead)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_population(
    state: &mut NativeRefinementScoreState,
    inputs: &[RefinementScoreInput],
    score_config: RefinementScoreConfig,
    config: &TrainConfig,
    schedule: NativeTrainingSchedule,
    capacity: usize,
    scale_is_dead: impl Fn(usize) -> bool,
    mut apply: impl FnMut(
        &mut NativeRefinementScoreState,
        &[u32],
        &[u32],
        f32,
    ) -> Result<(), DomainError>,
    scratch_bytes: u64,
    cancel: &CancelToken,
) -> Result<NativeRefinementReport, DomainError> {
    let step = schedule.step.logical_step;
    let count = inputs.len();
    let draws = state.draw_state(inputs, score_config, false, cancel)?;
    let mut relocation_inputs = reserve_rows(count)?;
    for index in 0..count {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        relocation_inputs.push(RelocationPlanInput {
            score: draws.sample_scores[index],
            dead: draws.dead[index] || scale_is_dead(index),
            oversize: draws.oversize[index],
        });
    }
    let count_u32 = count as u32;
    let growth = RefinementDraws::new(config, schedule, count, capacity);
    let seed = (step as u32).wrapping_mul(2);
    let relocation = plan_relocation(
        &relocation_inputs,
        count_u32,
        growth.cap as u32,
        seed,
        growth.split_limit as u32,
        config.max_split_fraction,
        RelocationPlanBudget {
            max_sources: count_u32,
            max_host_bytes: scratch_bytes,
        },
        cancel,
    )?;
    apply(
        state,
        &relocation.donors,
        &relocation.destinations,
        growth.opacity_k,
    )?;
    let added = growth.added(relocation.donors.len());
    for (draw_count, blend, seed) in growth.append_draws(config, added, seed.wrapping_add(1)) {
        if draw_count == 0 {
            continue;
        }
        let count = state.accum().len();
        let donors = draw_growth_rows(state, draw_count, blend, seed, scratch_bytes, cancel)?;
        let mut destinations = reserve_rows(draw_count)?;
        destinations.extend((count..count + draw_count).map(|index| index as u32));
        apply(state, &donors, &destinations, growth.opacity_k)?;
    }
    state.reset_draw_accumulators();
    Ok(NativeRefinementReport {
        added,
        relocated: relocation.donors.len(),
        dead: relocation.num_dead as usize,
    })
}

pub(crate) struct RefinementDraws {
    pub cap: usize,
    pub split_limit: usize,
    pub opacity_k: f32,
    wanted: usize,
    shared_limit: bool,
}

impl RefinementDraws {
    pub fn new(
        config: &TrainConfig,
        schedule: NativeTrainingSchedule,
        count: usize,
        capacity: usize,
    ) -> Self {
        let cap = capacity.min(schedule.growth_cap as usize).max(count);
        let shared_limit = config.max_split_fraction < 1.0;
        let split_limit = if shared_limit {
            ((config.max_split_fraction * count as f32) as usize).max(1)
        } else {
            count
        };
        let [initial, final_value, warmup] = config.long_axis_split_opacity_k;
        let warmup = warmup as i32;
        let opacity_k = if warmup > 0 {
            let step = schedule.step.logical_step as f32;
            initial + (step / warmup as f32).clamp(0.0, 1.0) * (final_value - initial)
        } else {
            final_value
        };
        Self {
            cap,
            split_limit,
            opacity_k,
            wanted: ((config.growth_factor * count as f32) as usize)
                .min(cap)
                .saturating_sub(count),
            shared_limit,
        }
    }

    pub fn added(&self, relocated: usize) -> usize {
        if self.shared_limit {
            self.wanted.min(self.split_limit - relocated)
        } else {
            self.wanted
        }
    }

    /// Each relocation uses a distinct dead destination and live donor.
    /// P + added(P) is nondecreasing for both shared and independent quotas.
    /// This bounds retained pairs, not the number of requested samples.
    pub fn pair_limit(&self, rows: usize) -> usize {
        let relocated = self.split_limit.min(rows / 2);
        relocated + self.added(relocated)
    }

    /// The relocation draw reserves min(requested, live) entries even
    /// if no live row scores positively. Later draws retain earlier pairs.
    pub(crate) fn pair_bounds(&self, rows: usize, live: usize, donors: usize) -> (usize, usize) {
        let draw = self.split_limit.min(rows / 2).min(live);
        let relocated = draw.min(donors);
        let retained = self.pair_limit(rows).min(relocated + self.added(relocated));
        (draw.max(retained), retained)
    }

    pub fn append_draws(
        &self,
        config: &TrainConfig,
        added: usize,
        seed: u32,
    ) -> [(usize, Option<f32>, u32); 2] {
        let oversize = (config.densify_oversize_split_fraction * added as f32).round() as usize;
        [
            (
                oversize,
                Some(config.densify_oversize_score_blend),
                seed.wrapping_add(0x5bf03635),
            ),
            (added - oversize, None, seed),
        ]
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_growth_rows(
    state: &NativeRefinementScoreState,
    added: usize,
    oversize_blend: Option<f32>,
    seed: u32,
    scratch_bytes: u64,
    cancel: &CancelToken,
) -> Result<Vec<u32>, DomainError> {
    let count = state.accum().len();
    let mut weights = reserve_rows(count)?;
    for (index, score) in state.accum().iter().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        let weight = if let Some(blend) = oversize_blend {
            (state.oversize()[index] + 1e-3) * score[0].powf(blend)
        } else {
            score[0]
        };
        weights.push([weight, 0.0]);
    }
    let draw = native_weighted_sample_cpu(
        &weights,
        None,
        added as u32,
        seed,
        NativeWeightedSampleBudget {
            max_sources: count as u32,
            max_host_bytes: scratch_bytes,
        },
        cancel,
    )?;
    Ok(draw.selected)
}

fn apply_pairs(
    model: &mut ReferenceSplatModel,
    lifecycle: &mut NativeFp32StepLifecycle,
    state: &mut NativeRefinementScoreState,
    donors: &[u32],
    destinations: &[u32],
    opacity_k: f32,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    if donors.is_empty() {
        return Ok(());
    }
    let mut old_opacity = reserve_rows(donors.len())?;
    for &donor in donors {
        old_opacity.push(model.tensors().opacities_logit[donor as usize]);
    }
    model.apply_long_axis_split_rows(donors, destinations, opacity_k, cancel)?;
    lifecycle.optimizer_mut().migrate_relocation_state(
        model.layout().count(),
        donors,
        destinations,
        cancel,
    )?;
    let end = destinations.last().map_or(0, |&index| index as usize + 1);
    state.reserve_growth(end)?;
    for ((&source, &destination), old) in donors.iter().zip(destinations).zip(old_opacity) {
        let source = source as usize;
        state.migrate_split(
            source,
            destination as usize,
            old,
            model.tensors().opacities_logit[source],
        )?;
    }
    if end > model.layout().count() {
        model.finish_growth(end);
    }
    Ok(())
}

pub(crate) fn split_opacity(opacity: f32, factor: f32) -> f32 {
    factor.ln()
        - if opacity < -80.0 {
            -opacity
        } else {
            (1.0 + (-opacity).exp() - factor).ln()
        }
}

pub(crate) fn noise_mean(
    mean: Vector3<f32>,
    log_scale: Vector3<f32>,
    quat: [f32; 4],
    opacity: f32,
    amplitude: f32,
) -> Vector3<f32> {
    let opacity = 1.0 / (1.0 + (-opacity).exp());
    let extent = (2.0 * (255.0 * opacity).max(1.0).ln()).sqrt();
    let strength = (0.05 * amplitude * extent * (1.0 - opacity).powf(150.0)).min(1.0);
    if strength == 0.0 {
        return mean;
    }
    let fract = |value: f32| value - value.floor();
    let mut lanes = [
        fract(mean.dot(&mean) * 0.1031),
        fract(mean.dot(&log_scale) * 0.1030),
        fract(log_scale.dot(&log_scale) * 0.0973),
        fract(quat.iter().map(|value| value * opacity).sum::<f32>() * 0.1099),
    ];
    let offset = (lanes[0] * (lanes[3] + 33.33))
        + (lanes[1] * (lanes[2] + 33.33))
        + (lanes[2] * (lanes[0] + 33.33))
        + (lanes[3] * (lanes[1] + 33.33));
    lanes.iter_mut().for_each(|lane| *lane += offset);
    let [first, second, third, fourth] = lanes;
    let radial = |value: f32| (-2.0 * (1.0 - fract(value)).ln()).sqrt();
    let angle = |value| std::f32::consts::TAU * fract(value);
    let (sine, cosine) = angle((second + third) * fourth).sin_cos();
    let normal = Vector3::new(
        radial((first + second) * third) * cosine,
        radial((first + second) * third) * sine,
        radial((first + third) * second) * angle((third + fourth) * first).cos(),
    );
    let rotation =
        UnitQuaternion::new_normalize(Quaternion::new(quat[0], quat[1], quat[2], quat[3]));
    mean + rotation.transform_vector(
        &rotation
            .inverse_transform_vector(&(strength * normal))
            .component_mul(&log_scale.map(f32::exp)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c15_retained_pairs_cover_every_distinct_donor_and_append_count() {
        for rows in 1..=17 {
            for split_limit in 1..=rows {
                for wanted in 0..=rows {
                    for shared_limit in [false, true] {
                        let draws = RefinementDraws {
                            cap: rows + wanted,
                            split_limit,
                            opacity_k: 1.0,
                            wanted,
                            shared_limit,
                        };
                        let mut peak = 0;
                        for dead in 0..=rows {
                            let requested = dead.min(split_limit);
                            for donors in 0..=rows - dead {
                                let pairs = requested.min(donors);
                                let appended = if shared_limit {
                                    wanted.min(split_limit - pairs)
                                } else {
                                    wanted
                                };
                                peak = peak.max(pairs + appended);
                            }
                        }
                        assert_eq!(draws.pair_limit(rows), peak);
                    }
                }
            }
        }
    }

    #[test]
    fn c15_draw_and_retained_bounds_cover_partial_and_empty_scores() {
        for rows in 1..=13 {
            for split_limit in 1..=rows {
                for shared_limit in [false, true] {
                    for wanted in [0, 1, rows / 2, rows] {
                        let draws = RefinementDraws {
                            cap: rows + wanted,
                            split_limit,
                            opacity_k: 0.5,
                            wanted,
                            shared_limit,
                        };
                        for live in 0..=rows {
                            for donors in 0..=live {
                                let (control, retained) = draws.pair_bounds(rows, live, donors);
                                let mut peak = 0;
                                let mut scratch = 0;
                                for available in 0..=live {
                                    let requested = (rows - available).min(split_limit);
                                    scratch = scratch.max(requested.min(available));
                                    for valid in 0..=donors.min(available) {
                                        let pairs = requested.min(valid);
                                        let append = if shared_limit {
                                            wanted.min(split_limit - pairs)
                                        } else {
                                            wanted
                                        };
                                        peak = peak.max(pairs + append);
                                    }
                                }
                                assert_eq!((control, retained), (scratch.max(peak), peak));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn q1_hard_size_clip_uses_reference_cadence_and_axis_order() {
        let mut config = TrainConfig::default();
        assert_eq!(config.max_screen_size, 0.3);
        assert_eq!(config.max_screen_size_clip_hardness, 1.5);
        assert_eq!(config.max_world_size, f32::INFINITY);
        assert!(HardSizeClip::at_step(&config, 0, 2.0).is_some());
        assert!(HardSizeClip::at_step(&config, config.refine_every - 1, 2.0).is_none());
        assert!(HardSizeClip::at_step(&config, config.refine_every, 2.0).is_some());

        config.max_world_size = 0.25;
        config.max_screen_size_penalty = 0.0;
        let clip = HardSizeClip::at_step(&config, 1, 2.0).unwrap();
        let scene_bound = 0.5_f32.ln();
        let capped_screen_shrink = 1.5_f32.ln();
        let mut oversized = Vector3::new(0.125, -0.5, -1.0);
        clip.apply(&mut oversized, 0.9);
        assert_eq!(
            oversized,
            Vector3::new(
                scene_bound,
                -0.5 - capped_screen_shrink,
                -1.0 - capped_screen_shrink,
            )
        );
        let mut culled = Vector3::new(0.125, -0.5, -1.0);
        clip.apply(&mut culled, 0.0);
        assert_eq!(culled, Vector3::new(scene_bound, scene_bound, -1.0));

        config.refine_every = 0;
        config.max_screen_size_penalty = 1.0;
        config.max_screen_size_clip_hardness = 1.0;
        assert!(HardSizeClip::at_step(&config, 2, 2.0).is_some());
        config.max_world_size = f32::INFINITY;
        assert!(HardSizeClip::at_step(&config, 2, 2.0).is_none());
    }

    #[test]
    fn configured_refinement_noise_is_repeatable_and_opacity_gated() {
        let mean = Vector3::new(1.0, -2.0, 0.5);
        let scale = Vector3::new(-2.0, -3.0, -4.0);
        let quat = [1.0, 0.0, 0.0, 0.0];
        let moved = noise_mean(mean, scale, quat, -5.0, 160.0);
        assert_ne!(moved, mean);
        assert_eq!(moved, noise_mean(mean, scale, quat, -5.0, 160.0));
        assert_eq!(noise_mean(mean, scale, quat, -8.0, 160.0), mean);
        assert_eq!(noise_mean(mean, scale, quat, -5.0, 0.0), mean);
    }

    #[test]
    fn configured_refinement_conditions_pixel_values_before_reduction() {
        let cancel = CancelToken::new();
        assert_eq!(
            condition_map(&[-0.25, 0.25, 1.0], 1.0, false, 2.0, &cancel).unwrap(),
            [0.0, 0.0625, 1.0]
        );
    }

    #[test]
    fn configured_refinement_clips_lower_rank_excluding_every_maximum() {
        let cancel = CancelToken::new();
        let map = [-0.125, -0.0, 0.125, 0.25, 0.5, 0.75, 0.75];
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        for quantile in [-0.5, 0.0, 1.0, 1.5] {
            let output = condition_map(&map, quantile, false, 1.0, &cancel).unwrap();
            assert_eq!(bits(&output), bits(&map));
        }
        let clipped = condition_map(&map, 0.5, false, 1.0, &cancel).unwrap();
        assert_eq!(
            bits(&clipped),
            bits(&[-0.125, -0.0, 0.125, 0.25, 0.25, 0.25, 0.25])
        );
        assert_eq!(
            condition_map(&map, 0.5, false, 2.0, &cancel).unwrap(),
            [0.0, 0.0, 0.015625, 0.0625, 0.0625, 0.0625, 0.0625]
        );
    }

    #[test]
    fn configured_refinement_clip_and_median_use_original_population() {
        let cancel = CancelToken::new();
        let map = [-0.125, 0.0, 0.125, 0.25, 0.5, 0.75, 0.75];
        assert_eq!(
            condition_map(&map, 1.0, true, 1.0, &cancel).unwrap(),
            [-0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 3.0]
        );
        assert_eq!(
            condition_map(&map, 0.25, true, 2.0, &cancel).unwrap(),
            [0.0, 0.0, 0.25, 0.25, 0.25, 0.25, 0.25]
        );
        assert_eq!(
            condition_map(&[-0.5, 4.0, 4.0], 1.0, true, 1.0, &cancel).unwrap(),
            [-0.25, 2.0, 2.0]
        );
        assert_eq!(
            condition_map(&[-0.5, 0.0], 1.0, true, 1.0, &cancel).unwrap(),
            [-0.5, 0.0]
        );
    }

    #[test]
    fn configured_refinement_clipping_handles_empty_populations_and_cancel() {
        let cancel = CancelToken::new();
        let extreme = [f32::INFINITY, f32::NAN, -0.5, 0.0];
        assert_eq!(
            condition_map(&extreme, 0.5, false, 1.0, &cancel).unwrap(),
            [1.0, 1.0, -0.5, 0.0]
        );
        assert_eq!(
            condition_map(&[-0.5, 2.0, 2.0], 0.5, false, 1.0, &cancel).unwrap(),
            [-0.5, 1.0, 1.0]
        );
        cancel.request(spirula_core::CancelReason::User);
        assert_eq!(
            condition_map(&extreme, 0.5, false, 1.0, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );
    }

    #[test]
    fn configured_refinement_subnormal_map_matches_captured_boundary() {
        let cancel = CancelToken::new();
        for bits in [1, 2, 0x007f_ffff] {
            let map = [f32::from_bits(bits)];
            let clipped = condition_map(&map, 0.5, false, 1.0, &cancel).unwrap();
            assert_eq!(clipped[0].to_bits(), bits);

            let normalized = condition_map(&map, 0.5, true, 1.0, &cancel).unwrap();
            assert!(normalized[0].is_nan());

            let powered = condition_map(&map, 0.5, true, 2.0, &cancel).unwrap();
            assert_eq!(powered[0].to_bits(), 0);
        }
    }

    #[test]
    fn configured_refinement_subnormal_keys_stay_in_quantile_population() {
        let cancel = CancelToken::new();
        let map = [f32::from_bits(1), f32::from_bits(2), f32::MIN_POSITIVE];
        let clipped = condition_map(&map, 0.5, false, 1.0, &cancel).unwrap();
        let bits: Vec<_> = clipped.into_iter().map(f32::to_bits).collect();
        assert_eq!(bits, [1, 2, 1]);

        let powered = condition_map(&map, 1.0, false, 0.5, &cancel).unwrap();
        assert_eq!(powered, [0.0, 0.0, f32::MIN_POSITIVE.sqrt()]);
    }

    #[test]
    fn score_split_rejects_noncontiguous_destination_without_mutation() {
        let cancel = CancelToken::new();
        let inputs = [RefinementScoreInput {
            radius: 1.0,
            score: 2.0,
            score2: None,
            blend_weight: 0.0,
            opacity_logit: 0.0,
            max_weight: 0.5,
            visits: 0,
        }];
        let mut state = NativeRefinementScoreState::new(&inputs, 0, &cancel).unwrap();
        let before = state.clone();
        assert!(state.migrate_split(0, 2, 0.0, 0.0).is_err());
        assert_eq!(state, before);
        assert!(state.migrate_split(0, 0, 0.0, 0.0).is_err());
        assert_eq!(state, before);
        assert!(state.migrate_split(0, 1, f32::NAN, 0.0).is_err());
        assert_eq!(state, before);
    }

    #[test]
    fn score_split_tail_reserves_and_publishes_all_lanes_together() {
        let cancel = CancelToken::new();
        let inputs = [RefinementScoreInput {
            radius: 1.0,
            score: 2.0,
            score2: None,
            blend_weight: 0.0,
            opacity_logit: 0.0,
            max_weight: 0.5,
            visits: 0,
        }];
        let mut state = NativeRefinementScoreState::new(&inputs, 0, &cancel).unwrap();
        let source = state.accum()[0];
        let source_weight = state.max_weights()[0];
        state.migrate_split(0, 1, 0.0, 0.0).unwrap();
        assert_eq!(state.accum(), &[source, source]);
        assert_eq!(state.oversize(), &[0.0, 0.0]);
        assert_eq!(state.max_weights().len(), 2);
        assert_eq!(state.max_weights()[0], source_weight);
        assert_eq!(state.max_weights()[1], source_weight);
    }

    #[test]
    #[ignore = "open: fixed Metal reference differs from CPU powf at absolute 2e-5"]
    fn configured_refinement_power_holdout_strict_abs_2e5() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tools/score-conditioning-accuracy/fixtures/holdout-2560.json"
        ))
        .unwrap();
        let cancel = CancelToken::new();
        let mut checked = 0;
        let mut misses = 0;
        let mut default_power_misses = 0;
        let mut max_error = 0.0_f64;
        for point in fixture["points"].as_array().unwrap() {
            if point["mode"] != "power" {
                continue;
            }
            let float_from_bits = |field: &str| {
                f32::from_bits(u32::try_from(point[field].as_u64().unwrap()).unwrap())
            };
            let power = float_from_bits("power_bits");
            if power <= 0.0 {
                continue;
            }
            let input = float_from_bits("x_bits");
            let reference_input = float_from_bits("native_in_bits");
            assert_eq!(input.to_bits(), reference_input.to_bits());
            let expected = float_from_bits("native_bits");
            let actual = condition_map(&[input], 1.0, false, power, &cancel).unwrap()[0];
            assert!(expected.is_finite() && actual.is_finite());
            let error = (f64::from(expected) - f64::from(actual)).abs();
            max_error = max_error.max(error);
            checked += 1;
            if error > 2e-5 {
                misses += 1;
                default_power_misses += usize::from(power == 2.0);
            }
        }
        assert_eq!(checked, 1536);
        assert_eq!(
            misses, 0,
            "strict abs 2e-5: {misses}/{checked} misses ({default_power_misses} at power=2), max error {max_error:e}"
        );
    }
}
