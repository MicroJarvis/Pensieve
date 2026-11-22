//! Compositional native training schedule: [`NativeStepSchedule`] plus densify
//! boundary predicates, MCMC noise amplitude, and default growth cap. Target/dead
//! growth scoring remains FT5.

use crate::{
    NativeFp32StepLifecycle, NativeFp32UpdateConfig, NativeStepSchedule, NativeStepScheduleInput,
    ReferenceSplatModel, resolve_admitted_native_fp32_update,
    resolve_admitted_native_fp32_update_with_lifecycle, resolve_admitted_native_split_batch_update,
    resolve_native_step_schedule,
};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};

fn field_err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("native training schedule")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

/// Inputs shared with [`NativeStepScheduleInput`] plus the committed run length
/// used for densify stop boundaries and MCMC noise (not the LR horizon).
#[derive(Clone, Copy, Debug)]
pub struct NativeTrainingScheduleInput<'a> {
    pub config: &'a TrainConfig,
    pub train_frame_scale: f32,
    pub splat_linear: bool,
    pub logical_step: i32,
    pub stored_sh_degree: i32,
    pub run_iterations: i32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeRefinementSchedule {
    pub stop_exclusive: i32,
    pub ongoing: bool,
    pub grows: bool,
    pub track_max_weight: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeMcmcNoiseSchedule {
    pub enabled: bool,
    pub amplitude: f32,
    pub scaled_initial: f32,
    pub scaled_final: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct NativeTrainingSchedule {
    pub step: NativeStepSchedule,
    pub refinement: NativeRefinementSchedule,
    pub noise: NativeMcmcNoiseSchedule,
    pub growth_cap: i64,
    pub geometry_supervision_active: bool,
    /// True only when both progressive resolution and splat budget are enabled.
    pub progressive_budget_active: bool,
}

/// C++ `densify_grows_at` / densify_ongoing stop boundary with checked subtraction.
pub fn densify_refine_stop_exclusive(
    config: &TrainConfig,
    run_iterations: i32,
) -> Result<i32, DomainError> {
    if run_iterations <= 0 || run_iterations == i32::MAX {
        return Err(field_err(
            ErrorCode::ValueOutOfRange,
            "run_iterations",
            "run iterations must be positive and below i32::MAX",
        ));
    }
    let tail = run_iterations
        .checked_sub(config.refine_stop_num_iter)
        .ok_or_else(|| {
            field_err(
                ErrorCode::ValueOutOfRange,
                "refine_stop_num_iter",
                "refinement stop subtraction overflows i32",
            )
        })?;
    Ok(config.refine_stop_iter.max(tail))
}

/// C++ `EngineConfig.h::densify_grows_at`.
pub fn densify_grows_at(
    config: &TrainConfig,
    step: i32,
    run_iterations: i32,
) -> Result<bool, DomainError> {
    let stop = densify_refine_stop_exclusive(config, run_iterations)?;
    Ok(config.refine_every > 0
        && step > config.refine_start_iter
        && step % config.refine_every == 0
        && step < stop)
}

/// C++ `EngineDensify.cpp` densify_ongoing predicate (stop boundary only).
pub fn densify_ongoing_at(
    config: &TrainConfig,
    step: i32,
    run_iterations: i32,
) -> Result<bool, DomainError> {
    let stop = densify_refine_stop_exclusive(config, run_iterations)?;
    Ok(step < stop)
}

fn noise_scale(config: &TrainConfig, train_frame_scale: f32) -> Result<f32, DomainError> {
    if !train_frame_scale.is_finite() || train_frame_scale <= 0.0 {
        return Err(field_err(
            ErrorCode::ValueOutOfRange,
            "train_frame_scale",
            "train_frame_scale must be finite and positive",
        ));
    }
    Ok(if config.use_revised_densification {
        1.0
    } else {
        train_frame_scale
    })
}

/// MCMC noise enablement and amplitude; uses `run_iterations`, not LR horizon.
pub fn resolve_mcmc_noise_schedule(
    config: &TrainConfig,
    train_frame_scale: f32,
    logical_step: i32,
    run_iterations: i32,
) -> Result<NativeMcmcNoiseSchedule, DomainError> {
    if logical_step < 0 || logical_step == i32::MAX {
        return Err(field_err(
            ErrorCode::ValueOutOfRange,
            "logical_step",
            "logical step must be in [0, i32::MAX)",
        ));
    }
    if run_iterations <= 0 || run_iterations == i32::MAX {
        return Err(field_err(
            ErrorCode::ValueOutOfRange,
            "run_iterations",
            "run iterations must be positive and below i32::MAX",
        ));
    }
    if !config.noise_lr.is_finite() || !config.noise_lr_final.is_finite() {
        return Err(field_err(
            ErrorCode::ValueOutOfRange,
            "noise_lr",
            "noise rates must be finite",
        ));
    }
    let scale = noise_scale(config, train_frame_scale)?;
    let scaled_initial = config.noise_lr * scale;
    let scaled_final = config.noise_lr_final * scale;
    if !scaled_initial.is_finite() || !scaled_final.is_finite() {
        return Err(field_err(
            ErrorCode::ValueOutOfRange,
            "noise_lr",
            "scaled noise rates must be finite",
        ));
    }
    let enabled = scaled_initial > 0.0 && scaled_final > 0.0;
    let amplitude = if enabled {
        let progress = (logical_step as f32 + 0.5) / run_iterations.max(1) as f32;
        let ratio = scaled_final / scaled_initial;
        let value = scaled_initial * ratio.powf(progress);
        if !value.is_finite() {
            return Err(field_err(
                ErrorCode::ValueOutOfRange,
                "noise_amplitude",
                "noise amplitude must be finite",
            ));
        }
        value
    } else {
        0.0
    };
    Ok(NativeMcmcNoiseSchedule {
        enabled,
        amplitude,
        scaled_initial,
        scaled_final,
    })
}

/// Progressive splat budget is active only when resolution staging is enabled.
pub fn progressive_splat_budget_active(config: &TrainConfig) -> bool {
    config.progressive_resolution && config.progressive_splat_budget
}

/// Growth ceiling for the supported default profile (inactive progressive budget).
pub fn resolve_default_growth_cap(config: &TrainConfig) -> Result<i64, DomainError> {
    if config.cap_max <= 0 {
        return Err(field_err(
            ErrorCode::ValueOutOfRange,
            "cap_max",
            "cap_max must be positive",
        ));
    }
    Ok(i64::from(config.cap_max))
}

/// Owner/formal admission for progressive options (C++ TrainerCore setup).
pub fn admit_native_progressive_splat_budget(config: &TrainConfig) -> Result<(), DomainError> {
    if config.progressive_resolution
        && (config.quantization_level != 0
            || crate::appearance_enabled(config)
            || crate::depth_supervision_enabled(config)
            || crate::normal_supervision_enabled(config))
    {
        return Err(field_err(
            ErrorCode::UnimplementedOption,
            "progressive_resolution",
            "progressive resolution requires RGB FP32 without appearance or geometry",
        ));
    }
    Ok(())
}

pub(crate) fn resolve_native_resolution_stages(
    mut stages: Vec<(i64, u32)>,
    steps_per_epoch: i64,
) -> Result<Vec<(i64, u32)>, DomainError> {
    for (step, _) in &mut stages {
        *step = rounded_epoch_step(*step, steps_per_epoch)?;
    }
    stages.dedup_by(|later, earlier| {
        if earlier.0 == later.0 {
            earlier.1 = later.1;
            true
        } else {
            false
        }
    });
    stages.dedup_by_key(|(_, divisor)| *divisor);
    Ok(stages)
}

fn rounded_epoch_step(step: i64, steps_per_epoch: i64) -> Result<i64, DomainError> {
    let epoch_length = steps_per_epoch.max(1);
    step.checked_add(epoch_length / 2)
        .and_then(|rounded| (rounded / epoch_length).checked_mul(epoch_length))
        .ok_or_else(|| {
            field_err(
                ErrorCode::ValueOutOfRange,
                "progressive_resolution_schedule",
                "rounded epoch boundary exceeds i64",
            )
        })
}

pub(crate) fn resolve_native_growth_caps(
    config: &TrainConfig,
    steps: &[(i64, u32)],
    seeded: usize,
    steps_per_epoch: i64,
) -> Result<Vec<(i64, i64)>, DomainError> {
    let mut caps = Vec::new();
    if !progressive_splat_budget_active(config) {
        return Ok(caps);
    }
    let text = config
        .progressive_splat_budget_schedule
        .trim_matches([' ', '\t']);
    let cap = resolve_default_growth_cap(config)?;
    let explicit_steps = text.contains(':');
    let capacity = if explicit_steps {
        crate::reference_admission::schedule_tokens(text).count() + 1
    } else {
        steps.len()
    };
    caps.try_reserve_exact(capacity).map_err(|_| {
        field_err(
            ErrorCode::AllocationFailed,
            "progressive_splat_budget",
            "progressive growth budget allocation failed",
        )
    })?;
    if explicit_steps {
        for item in crate::reference_admission::schedule_tokens(text) {
            let (step, value) = item
                .split_once(':')
                .ok_or_else(|| growth_budget_error("expected a step:splats pair"))?;
            let step = step
                .parse::<i64>()
                .ok()
                .filter(|step| *step >= 0)
                .ok_or_else(|| growth_budget_error("step must be a nonnegative integer"))?;
            caps.push((step, growth_budget_value(value, cap, false)?));
        }
        caps.sort_unstable();
        for pair in caps.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(growth_budget_error("growth budget step repeats"));
            }
        }
        let &(first_step, first_cap) = caps
            .first()
            .ok_or_else(|| growth_budget_error("growth budget is empty"))?;
        if first_step != 0 {
            caps.insert(0, (0, first_cap));
        }
        for (step, _) in &mut caps {
            *step = (*step).min(i64::from(i32::MAX));
        }
    } else {
        let mut overrides = text.split(',');
        let seed = seeded as f64;
        let cap_ratio = cap as f64 / seed.max(1.0);
        for (index, &(step, _)) in steps.iter().enumerate() {
            let value = overrides.next().unwrap_or("").trim_matches([' ', '\t']);
            let limit = if !value.is_empty() {
                growth_budget_value(value, cap, true)?
            } else if seed > 0.0 && cap_ratio > 1.0 && index + 1 < steps.len() {
                let fraction = (index + 1) as f64 / steps.len() as f64;
                ((seed * cap_ratio.powf(fraction)).round() as i64).clamp(1, cap)
            } else {
                cap
            };
            caps.push((rounded_epoch_step(step, steps_per_epoch)?, limit));
        }
        if !text.is_empty() && overrides.next().is_some() {
            return Err(growth_budget_error(
                "more growth budgets than resolution stages",
            ));
        }
    }
    if caps.windows(2).any(|pair| pair[0].1 > pair[1].1) {
        return Err(growth_budget_error("growth budget may not shrink"));
    }
    Ok(caps)
}

fn growth_budget_error(message: &str) -> DomainError {
    field_err(
        ErrorCode::ValueOutOfRange,
        "progressive_splat_budget_schedule",
        message,
    )
}

fn growth_budget_value(token: &str, cap: i64, fraction: bool) -> Result<i64, DomainError> {
    let (number, percent) = token
        .strip_suffix('%')
        .map_or((token, false), |number| (number, true));
    let value = number
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite() && *value > 0.0 && (!percent || *value <= 100.0))
        .ok_or_else(|| growth_budget_error("invalid growth budget value"))?;
    let splats = if percent {
        (value / 100.0) * cap as f64
    } else if fraction && value <= 1.0 {
        value * cap as f64
    } else {
        value
    };
    if splats >= i64::MAX as f64 {
        return Err(growth_budget_error("growth budget exceeds i64"));
    }
    Ok((splats.round() as i64).clamp(1, cap))
}

fn enrich_training_schedule(
    config: &TrainConfig,
    train_frame_scale: f32,
    step: NativeStepSchedule,
    run_iterations: i32,
    resolved_growth_cap: Option<i64>,
) -> Result<NativeTrainingSchedule, DomainError> {
    let stop = densify_refine_stop_exclusive(config, run_iterations)?;
    let grows = densify_grows_at(config, step.logical_step, run_iterations)?;
    let ongoing = densify_ongoing_at(config, step.logical_step, run_iterations)?;
    let non_opacity_dead = match config.dead_criterion.as_str() {
        "opacity" => false,
        "max_weight" | "either" => true,
        _ => {
            return Err(field_err(
                ErrorCode::ValueOutOfRange,
                "dead_criterion",
                "unknown dead criterion",
            ));
        }
    };
    let noise =
        resolve_mcmc_noise_schedule(config, train_frame_scale, step.logical_step, run_iterations)?;
    let progressive_budget_active = progressive_splat_budget_active(config);
    let growth_cap = if progressive_budget_active {
        resolved_growth_cap.ok_or_else(|| {
            field_err(
                ErrorCode::UnimplementedOption,
                "progressive_splat_budget",
                "active progressive splat budget requires the owner's initialized model and stages",
            )
        })?
    } else {
        resolve_default_growth_cap(config)?
    };
    Ok(NativeTrainingSchedule {
        step,
        refinement: NativeRefinementSchedule {
            stop_exclusive: stop,
            ongoing,
            grows,
            track_max_weight: config.use_revised_densification
                && non_opacity_dead
                && config.refine_every > 0
                && ongoing,
        },
        noise,
        growth_cap,
        geometry_supervision_active: step.logical_step > config.supervision_warmup,
        progressive_budget_active,
    })
}

pub fn resolve_native_training_schedule(
    input: NativeTrainingScheduleInput<'_>,
    cancel: &CancelToken,
) -> Result<NativeTrainingSchedule, DomainError> {
    cancel.check()?;
    if input.run_iterations != input.config.num_iterations {
        return Err(field_err(
            ErrorCode::IntegrityMismatch,
            "num_iterations",
            "training schedule run length differs from effective config",
        ));
    }
    let step = resolve_native_step_schedule(
        NativeStepScheduleInput {
            config: input.config,
            train_frame_scale: input.train_frame_scale,
            splat_linear: input.splat_linear,
            logical_step: input.logical_step,
            stored_sh_degree: input.stored_sh_degree,
        },
        cancel,
    )?;
    enrich_training_schedule(
        input.config,
        input.train_frame_scale,
        step,
        input.run_iterations,
        None,
    )
}

pub(crate) fn enrich_model_training_schedule(
    config: &TrainConfig,
    model: &ReferenceSplatModel,
    train_frame_scale: f32,
    step: NativeStepSchedule,
    resolved_growth_cap: Option<i64>,
) -> Result<NativeTrainingSchedule, DomainError> {
    let mut schedule = enrich_training_schedule(
        config,
        train_frame_scale,
        step,
        config.num_iterations,
        resolved_growth_cap,
    )?;
    let allocated = i64::try_from(model.layout().capacity()).map_err(|_| {
        field_err(
            ErrorCode::ValueOutOfRange,
            "capacity",
            "model capacity exceeds native growth domain",
        )
    })?;
    schedule.growth_cap = schedule.growth_cap.min(allocated);
    Ok(schedule)
}

pub fn resolve_admitted_native_training_update(
    config: &TrainConfig,
    model: &ReferenceSplatModel,
    train_frame_scale: f32,
    logical_step: i32,
    cancel: &CancelToken,
) -> Result<(NativeTrainingSchedule, NativeFp32UpdateConfig), DomainError> {
    let (step, update) = resolve_admitted_native_fp32_update(
        config,
        model,
        train_frame_scale,
        logical_step,
        cancel,
    )?;
    let training = enrich_model_training_schedule(config, model, train_frame_scale, step, None)?;
    cancel.check()?;
    Ok((training, update))
}

pub fn resolve_admitted_native_training_update_with_lifecycle(
    config: &TrainConfig,
    model: &ReferenceSplatModel,
    train_frame_scale: f32,
    lifecycle: &NativeFp32StepLifecycle,
    cancel: &CancelToken,
) -> Result<(NativeTrainingSchedule, NativeFp32UpdateConfig), DomainError> {
    let (step, update) = resolve_admitted_native_fp32_update_with_lifecycle(
        config,
        model,
        train_frame_scale,
        lifecycle,
        cancel,
    )?;
    let training = enrich_model_training_schedule(config, model, train_frame_scale, step, None)?;
    cancel.check()?;
    Ok((training, update))
}

pub fn resolve_admitted_native_split_batch_training_update(
    config: &TrainConfig,
    model: &ReferenceSplatModel,
    train_frame_scale: f32,
    lifecycle: &NativeFp32StepLifecycle,
    batch_count: usize,
    cancel: &CancelToken,
) -> Result<(NativeTrainingSchedule, NativeFp32UpdateConfig), DomainError> {
    let (step, update) = resolve_admitted_native_split_batch_update(
        config,
        model,
        train_frame_scale,
        lifecycle,
        batch_count,
        cancel,
    )?;
    let training = enrich_model_training_schedule(config, model, train_frame_scale, step, None)?;
    cancel.check()?;
    Ok((training, update))
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::ColorBasis;

    fn base_config() -> TrainConfig {
        TrainConfig {
            num_iterations: 10_000,
            max_steps: Some(30_000),
            sh_degree: 3,
            sh_degree_warmup_every: 1000,
            refine_every: 100,
            refine_start_iter: 500,
            refine_stop_iter: 14_000,
            refine_stop_num_iter: 2500,
            noise_lr: 160.0,
            noise_lr_final: 1.6,
            cap_max: 1_000_000,
            progressive_resolution: false,
            progressive_splat_budget: true,
            progressive_splat_budget_schedule: "not-valid-budget-syntax".into(),
            ..TrainConfig::default()
        }
    }

    #[test]
    fn refine_start_is_strictly_greater() {
        let cfg = TrainConfig {
            refine_every: 1,
            ..base_config()
        };
        let run = cfg.num_iterations;
        assert!(!densify_grows_at(&cfg, cfg.refine_start_iter, run).unwrap());
        assert!(densify_grows_at(&cfg, cfg.refine_start_iter + 1, run).unwrap());
    }

    #[test]
    fn refine_cadence_and_both_stop_sources() {
        let mut cfg = base_config();
        cfg.refine_every = 100;
        cfg.refine_start_iter = 0;
        let run = 20_000;
        cfg.num_iterations = run;
        for step in 0..run {
            let grows = densify_grows_at(&cfg, step, run).unwrap();
            let expect = step > 0 && step % 100 == 0 && step < 17_500;
            assert_eq!(grows, expect, "step {step}");
        }
        cfg.refine_stop_iter = 5_000;
        cfg.refine_stop_num_iter = 15_000;
        assert_eq!(densify_refine_stop_exclusive(&cfg, run).unwrap(), 5_000);
        cfg.refine_stop_num_iter = 1_000;
        cfg.refine_stop_iter = 25_000;
        assert_eq!(densify_refine_stop_exclusive(&cfg, run).unwrap(), 25_000);
    }

    #[test]
    fn tail_larger_than_run_and_negative_tail_preserve_checked_cpp_math() {
        let mut cfg = base_config();
        cfg.refine_stop_num_iter = i32::MAX;
        assert_eq!(
            densify_refine_stop_exclusive(&cfg, 100).unwrap(),
            cfg.refine_stop_iter
        );
        cfg.refine_stop_num_iter = i32::MIN;
        assert!(densify_refine_stop_exclusive(&cfg, 100).is_err());
        cfg.refine_stop_num_iter = -1;
        cfg.refine_stop_iter = 0;
        assert_eq!(densify_refine_stop_exclusive(&cfg, 100).unwrap(), 101);
    }

    #[test]
    fn lr_horizon_differs_from_run_length_in_step_schedule() {
        let cfg = base_config();
        let cancel = CancelToken::new();
        let input = NativeTrainingScheduleInput {
            config: &cfg,
            train_frame_scale: 1.0,
            splat_linear: false,
            logical_step: 0,
            stored_sh_degree: ColorBasis::MAX_SH_DEGREE as i32,
            run_iterations: cfg.num_iterations,
        };
        let resolved = resolve_native_training_schedule(input, &cancel).unwrap();
        assert_eq!(resolved.step.lr_horizon, 30_000);
        assert_eq!(resolved.step.lr_horizon, cfg.max_steps.unwrap());
        assert_ne!(resolved.step.lr_horizon, cfg.num_iterations);
    }

    #[test]
    fn sh_warmup_zero_and_step_boundaries() {
        let mut cfg = base_config();
        cfg.sh_degree_warmup_every = 0;
        cfg.sh_degree = 2;
        let cancel = CancelToken::new();
        let input = NativeTrainingScheduleInput {
            config: &cfg,
            train_frame_scale: 1.0,
            splat_linear: false,
            logical_step: 0,
            stored_sh_degree: 2,
            run_iterations: cfg.num_iterations,
        };
        let at_zero = resolve_native_training_schedule(input, &cancel).unwrap();
        assert_eq!(at_zero.step.active_sh_uncapped, 0);
        assert_eq!(at_zero.step.active_sh, 0);
        let input = NativeTrainingScheduleInput {
            logical_step: 1,
            ..input
        };
        let at_one = resolve_native_training_schedule(input, &cancel).unwrap();
        assert_eq!(at_one.step.active_sh_uncapped, 1);
        assert_eq!(at_one.step.active_sh, 1);
    }

    #[test]
    fn noise_at_step_zero_before_refinement_and_after_stop() {
        let mut cfg = base_config();
        cfg.refine_every = 0;
        cfg.noise_lr = 10.0;
        cfg.noise_lr_final = 1.0;
        let frame = 2.0;
        let run = 100;
        let at_zero = resolve_mcmc_noise_schedule(&cfg, frame, 0, run).unwrap();
        assert!(at_zero.enabled);
        assert!(at_zero.amplitude > 0.0);
        let after = resolve_mcmc_noise_schedule(&cfg, frame, run, run).unwrap();
        assert!(after.enabled);
        assert!(after.amplitude < at_zero.amplitude);
        let stop = densify_refine_stop_exclusive(&cfg, run).unwrap();
        let noise_past = resolve_mcmc_noise_schedule(&cfg, frame, stop + 100, run).unwrap();
        assert!(noise_past.enabled);
    }

    #[test]
    fn noise_zero_when_either_rate_zero() {
        let mut cfg = base_config();
        for (initial, final_lr) in [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0)] {
            cfg.noise_lr = initial;
            cfg.noise_lr_final = final_lr;
            let noise = resolve_mcmc_noise_schedule(&cfg, 1.0, 0, 100).unwrap();
            assert!(!noise.enabled);
            assert_eq!(noise.amplitude, 0.0);
        }
    }

    #[test]
    fn noise_revised_uses_unit_scale_nonrevised_uses_frame_scale() {
        let mut cfg = base_config();
        cfg.noise_lr = 4.0;
        cfg.noise_lr_final = 2.0;
        cfg.use_revised_densification = true;
        let revised = resolve_mcmc_noise_schedule(&cfg, 0.5, 0, 100).unwrap();
        cfg.use_revised_densification = false;
        let classic = resolve_mcmc_noise_schedule(&cfg, 0.5, 0, 100).unwrap();
        assert_eq!(revised.scaled_initial, 4.0);
        assert_eq!(classic.scaled_initial, 2.0);
    }

    #[test]
    fn default_inactive_progressive_budget_uses_full_cap() {
        let cfg = base_config();
        admit_native_progressive_splat_budget(&cfg).unwrap();
        assert_eq!(
            resolve_default_growth_cap(&cfg).unwrap(),
            i64::from(cfg.cap_max)
        );
        let cancel = CancelToken::new();
        let input = NativeTrainingScheduleInput {
            config: &cfg,
            train_frame_scale: 1.0,
            splat_linear: false,
            logical_step: 0,
            stored_sh_degree: 0,
            run_iterations: cfg.num_iterations,
        };
        let schedule = resolve_native_training_schedule(input, &cancel).unwrap();
        assert!(!schedule.progressive_budget_active);
        assert_eq!(schedule.growth_cap, i64::from(cfg.cap_max));
    }

    #[test]
    fn progressive_resolution_schedule_snaps_merges_and_rejects_overflow() {
        let mut config = TrainConfig {
            progressive_resolution: true,
            progressive_resolution_start: 4,
            progressive_resolution_full_at: 0.3,
            num_iterations: 30_000,
            ..Default::default()
        };
        let resolve = |config: &TrainConfig, per_epoch| {
            let steps = crate::reference_admission::resolve_reference_resolution_steps(config)?;
            resolve_native_resolution_stages(steps, per_epoch)
        };
        assert_eq!(
            resolve(&config, 1_000).unwrap(),
            [(0, 4), (3_000, 2), (9_000, 1)]
        );
        assert_eq!(resolve(&config, 10_000).unwrap(), [(0, 2), (10_000, 1)]);
        config.progressive_resolution_schedule = "3000:2, 9000:1, 4500:2".into();
        assert_eq!(resolve(&config, 1_000).unwrap(), [(0, 2), (9_000, 1)]);
        config.progressive_resolution_schedule = format!("{}:1", i64::MAX);
        assert_eq!(
            resolve(&config, 2).unwrap_err().code(),
            ErrorCode::ValueOutOfRange
        );
    }

    #[test]
    fn progressive_resolution_budget_uses_pre_merge_stages() {
        let config = TrainConfig {
            progressive_resolution: true,
            progressive_splat_budget: true,
            cap_max: 8_000_000,
            ..Default::default()
        };
        let steps = [(0, 4), (3_000, 2), (9_000, 1)];
        assert_eq!(
            resolve_native_growth_caps(&config, &steps, 1_000_000, 1_000).unwrap(),
            [(0, 2_000_000), (3_000, 4_000_000), (9_000, 8_000_000)]
        );
        assert_eq!(
            resolve_native_growth_caps(&config, &steps, 1_000_000, 10_000).unwrap(),
            [(0, 2_000_000), (0, 4_000_000), (10_000, 8_000_000)]
        );
    }

    #[test]
    fn progressive_resolution_budget_parses_stage_and_step_controls() {
        let mut config = TrainConfig {
            progressive_resolution: true,
            progressive_splat_budget: true,
            progressive_splat_budget_schedule: "500000, 0.5, 100%".into(),
            cap_max: 8_000_000,
            ..Default::default()
        };
        let steps = [(0, 4), (3_000, 2), (9_000, 1)];
        assert_eq!(
            resolve_native_growth_caps(&config, &steps, 1_000_000, 2_000).unwrap(),
            [(0, 500_000), (4_000, 4_000_000), (10_000, 8_000_000)]
        );
        config.progressive_splat_budget_schedule = " , 3000000".into();
        assert_eq!(
            resolve_native_growth_caps(&config, &steps, 1_000_000, 1_000).unwrap(),
            [(0, 2_000_000), (3_000, 3_000_000), (9_000, 8_000_000)]
        );
        config.progressive_splat_budget_schedule = "3000:25%, 9000:1000000 6000:600000".into();
        config.cap_max = 1_000_000;
        assert_eq!(
            resolve_native_growth_caps(&config, &steps, 12_000, 2_000).unwrap(),
            [
                (0, 250_000),
                (3_000, 250_000),
                (6_000, 600_000),
                (9_000, 1_000_000)
            ]
        );
        for bad in [
            "0:50%, 100:20%",
            "0:150%",
            "0:inf",
            "5:10, 5:20",
            "4,3",
            "1,2,3,4",
        ] {
            config.progressive_splat_budget_schedule = bad.into();
            assert_eq!(
                resolve_native_growth_caps(&config, &steps, 1, 1)
                    .unwrap_err()
                    .context_value(ContextKey::Field),
                Some("progressive_splat_budget_schedule"),
                "{bad}",
            );
        }
    }

    #[test]
    fn active_progressive_resolution_rejected() {
        let mut cfg = base_config();
        cfg.progressive_resolution = true;
        assert!(admit_native_progressive_splat_budget(&cfg).is_err());
    }

    #[test]
    fn cancellation_surfaces_from_resolver() {
        let cfg = base_config();
        let cancel = CancelToken::new();
        cancel.request(spirula_core::CancelReason::User);
        let input = NativeTrainingScheduleInput {
            config: &cfg,
            train_frame_scale: 1.0,
            splat_linear: false,
            logical_step: 0,
            stored_sh_degree: 0,
            run_iterations: cfg.num_iterations,
        };
        assert!(resolve_native_training_schedule(input, &cancel).is_err());
    }

    #[test]
    fn weight_tracking_starts_before_refinement_and_stops_at_boundary() {
        let config = base_config();
        let cancel = CancelToken::new();
        let input = NativeTrainingScheduleInput {
            config: &config,
            train_frame_scale: 1.0,
            splat_linear: false,
            logical_step: 0,
            stored_sh_degree: 3,
            run_iterations: config.num_iterations,
        };
        let first = resolve_native_training_schedule(input, &cancel).unwrap();
        assert!(!first.refinement.grows);
        assert!(first.refinement.track_max_weight);
        let stopped = resolve_native_training_schedule(
            NativeTrainingScheduleInput {
                logical_step: first.refinement.stop_exclusive,
                ..input
            },
            &cancel,
        )
        .unwrap();
        assert!(!stopped.refinement.track_max_weight);
        for config in [
            TrainConfig {
                dead_criterion: "opacity".into(),
                ..base_config()
            },
            TrainConfig {
                use_revised_densification: false,
                ..base_config()
            },
            TrainConfig {
                refine_every: 0,
                ..base_config()
            },
        ] {
            let schedule = resolve_native_training_schedule(
                NativeTrainingScheduleInput {
                    config: &config,
                    ..input
                },
                &cancel,
            )
            .unwrap();
            assert!(!schedule.refinement.track_max_weight);
        }
    }

    #[test]
    fn noise_domain_and_effective_run_length_are_checked() {
        let cancel = CancelToken::new();
        let config = base_config();
        let error = resolve_native_training_schedule(
            NativeTrainingScheduleInput {
                config: &config,
                train_frame_scale: 1.0,
                splat_linear: false,
                logical_step: 0,
                stored_sh_degree: 3,
                run_iterations: config.num_iterations + 1,
            },
            &cancel,
        )
        .unwrap_err();
        assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
        for initial in [f32::NAN, f32::INFINITY, f32::MAX] {
            let config = TrainConfig {
                use_revised_densification: false,
                noise_lr: initial,
                ..base_config()
            };
            assert!(resolve_mcmc_noise_schedule(&config, 2.0, 0, 100).is_err());
        }
        assert!(resolve_mcmc_noise_schedule(&config, 1.0, -1, 100).is_err());
        assert!(resolve_mcmc_noise_schedule(&config, 1.0, 0, 0).is_err());
    }
}
