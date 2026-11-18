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
    if config.progressive_resolution {
        return Err(field_err(
            ErrorCode::UnimplementedOption,
            "progressive_resolution",
            "active progressive resolution is unsupported before model/loader allocation",
        ));
    }
    Ok(())
}

fn enrich_training_schedule(
    config: &TrainConfig,
    train_frame_scale: f32,
    step: NativeStepSchedule,
    run_iterations: i32,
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
        return Err(field_err(
            ErrorCode::UnimplementedOption,
            "progressive_splat_budget",
            "active progressive splat budget requires resolution staging (unsupported)",
        ));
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
    )
}

fn enrich_model_training_schedule(
    config: &TrainConfig,
    model: &ReferenceSplatModel,
    train_frame_scale: f32,
    step: NativeStepSchedule,
) -> Result<NativeTrainingSchedule, DomainError> {
    let mut schedule =
        enrich_training_schedule(config, train_frame_scale, step, config.num_iterations)?;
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
    let training = enrich_model_training_schedule(config, model, train_frame_scale, step)?;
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
    let training = enrich_model_training_schedule(config, model, train_frame_scale, step)?;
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
    let training = enrich_model_training_schedule(config, model, train_frame_scale, step)?;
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
