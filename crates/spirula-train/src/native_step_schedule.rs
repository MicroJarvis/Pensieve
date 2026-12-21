//! Restricted optimizer schedule: TrainConfig rates/regs + frame scale +
//! logical step → native FP32 update settings and active SH. Not full
//! TrainConfig admission, sampler, progressive resolution, or worker lifecycle.
use crate::{NativeFp32UpdateConfig, ReferenceSplatModel};
use spirula_core::{CancelToken, ColorBasis, ContextKey, DomainError, ErrorCode, TrainConfig};

fn error(message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, message)
        .expect("schedule error")
        .with_context(ContextKey::Field, "native_step_schedule")
        .expect("field")
}

/// Inputs that `build_step_config` reads for the optim slice, plus model color
/// identity and stored SH capacity for active-SH capping.
#[derive(Clone, Copy, Debug)]
pub struct NativeStepScheduleInput<'a> {
    pub config: &'a TrainConfig,
    /// Finite positive `RunState::train_frame_scale`.
    pub train_frame_scale: f32,
    /// Working-color linearity (`RunState::splat_linear` / model identity).
    pub splat_linear: bool,
    /// Zero-based logical optimizer step (engine uses `step + 1` for scalar Adam).
    pub logical_step: i32,
    /// Stored SH degree capacity; active SH is `min(stored, uncapped)`.
    pub stored_sh_degree: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct NativeStepSchedule {
    pub logical_step: i32,
    pub lr_horizon: i32,
    pub active_sh: i32,
    pub active_sh_uncapped: i32,
    /// Exact `build_step_config` optim flags that block this restricted runtime.
    pub quantization_level: i32,
    pub use_fused_proj_bwd_optim: bool,
    pub use_per_splat_bias_correction: bool,
    pub split_batch: bool,
    pub update: NativeFp32UpdateConfig,
}

/// Source `scheduled_lr` (TrainerCore.cpp).
pub fn scheduled_lr(
    step: i32,
    max_steps: i32,
    lr: f32,
    lr_final: Option<f32>,
    warmup: Option<i32>,
) -> f32 {
    let mut s = lr;
    if let Some(final_lr) = lr_final
        && lr != 0.0
        && final_lr != 0.0
    {
        let t = (step as f32 / max_steps.max(1) as f32).min(1.0);
        s = lr * (final_lr / lr).powf(t);
    }
    if let Some(w) = warmup {
        let ramp = (step as f32 / w.max(1) as f32).min(1.0);
        s = s.min(lr * ramp);
    }
    s
}

fn reg_decay(reg_t: f32, power: f32) -> f32 {
    let p = power.max(0.0);
    (p + 1.0) * (1.0 - reg_t).powf(p)
}

fn validate_domain(input: NativeStepScheduleInput<'_>) -> Result<(), DomainError> {
    let c = input.config;
    if !input.train_frame_scale.is_finite() || input.train_frame_scale <= 0.0 {
        return Err(error("train_frame_scale must be finite and positive"));
    }
    if input.logical_step < 0 || input.logical_step == i32::MAX {
        return Err(error("logical step must be in [0, i32::MAX)"));
    }
    if c.num_iterations <= 0 || c.num_iterations == i32::MAX {
        return Err(error("num_iterations must be a positive i32 below MAX"));
    }
    if let Some(ms) = c.max_steps
        && (ms <= 0 || ms == i32::MAX)
    {
        return Err(error("max_steps must be a positive i32 below MAX when set"));
    }
    if !(0..=ColorBasis::MAX_SH_DEGREE as i32).contains(&input.stored_sh_degree)
        || c.sh_degree_warmup_every < 0
    {
        return Err(error("stored SH must be in [0,4] and warmup non-negative"));
    }
    let rates = [
        c.means_lr,
        c.scales_lr,
        c.quats_lr,
        c.opacities_lr,
        c.features_dc_lr,
        c.features_sh_lr,
        c.features_sb_lr,
        c.opacity_reg,
        c.scale_reg,
        c.opacity_reg_decay_power,
        c.scale_reg_decay_power,
        c.erank_reg,
        c.erank_reg_s3,
        c.scale_regularization_weight,
        c.max_gauss_ratio,
        c.dc_reg,
        c.sh_reg,
        c.quat_norm_reg,
        c.max_screen_size,
        c.max_screen_size_penalty,
    ];
    if rates.iter().any(|v| !v.is_finite())
        || c.means_lr_final.is_some_and(|v| !v.is_finite())
        || c.scales_lr_final.is_some_and(|v| !v.is_finite())
    {
        return Err(error("optimizer schedule rates/regs must be finite"));
    }
    Ok(())
}

/// Pure schedule matching archived `build_step_config` optim + active SH math.
/// Does not admit unsupported runtime modes; see [`resolve_admitted_native_fp32_update`].
pub fn resolve_native_step_schedule(
    input: NativeStepScheduleInput<'_>,
    cancel: &CancelToken,
) -> Result<NativeStepSchedule, DomainError> {
    cancel.check()?;
    validate_domain(input)?;
    let c = input.config;
    let step = input.logical_step;
    let alpha = input.train_frame_scale;
    let lr_horizon = c.max_steps.unwrap_or(c.num_iterations);
    let mut means_lr = scheduled_lr(step, lr_horizon, c.means_lr, c.means_lr_final, None);
    if !c.use_scale_agnostic_mean {
        means_lr *= alpha;
    }
    let lr_quats = scheduled_lr(step, lr_horizon, c.quats_lr, None, None);
    let lr_scales = scheduled_lr(step, lr_horizon, c.scales_lr, c.scales_lr_final, None);
    let lr_opacities = scheduled_lr(step, lr_horizon, c.opacities_lr, None, None);
    let lr_dc = scheduled_lr(step, lr_horizon, c.features_dc_lr, None, None);
    let lr_sh = scheduled_lr(step, lr_horizon, c.features_sh_lr, None, None);
    let lr_sb = scheduled_lr(step, lr_horizon, c.features_sb_lr, None, None);
    let reg_t = (step as f32 / c.num_iterations.max(1) as f32).min(1.0);
    let mcmc_opacity_reg = c.opacity_reg * reg_decay(reg_t, c.opacity_reg_decay_power);
    let mcmc_scale_reg = c.scale_reg * reg_decay(reg_t, c.scale_reg_decay_power) / alpha;
    let eps_tr = 1e-6 * 0.01f32.powf(step as f32 / lr_horizon.max(1) as f32);
    let active_sh_uncapped = step / c.sh_degree_warmup_every.max(1);
    let active_sh = active_sh_uncapped.min(input.stored_sh_degree);
    let update = NativeFp32UpdateConfig {
        // EngineOptim scalar path uses logical_step + 1.
        scalar_step: step + 1,
        scale_agnostic: c.use_scale_agnostic_mean,
        color_trust: input.splat_linear,
        linear: input.splat_linear,
        per_splat_steps: c.use_per_splat_bias_correction,
        plain_color_extent: crate::NativePlainColorExtent::AllocatedRows,
        zero_grad: false,
        reg_rendered_only: c.reg_rendered_only,
        lr_means: means_lr,
        lr_quats,
        lr_scales,
        lr_opacities,
        lr_dc,
        lr_sh,
        lr_sb,
        grad_scale: 1.0,
        eps_tr,
        max_gauss_ratio: c.max_gauss_ratio,
        scale_reg: c.scale_regularization_weight,
        mcmc_opacity_reg,
        mcmc_scale_reg,
        erank_reg: c.erank_reg,
        erank_s3: c.erank_reg_s3,
        quat_norm_reg: c.quat_norm_reg,
        dc_reg: c.dc_reg,
        sh_reg: c.sh_reg,
        max_screen_size: c.max_screen_size,
        screen_penalty: c.max_screen_size_penalty,
    };
    if !update.lr_means.is_finite()
        || !update.lr_scales.is_finite()
        || !update.eps_tr.is_finite()
        || !update.mcmc_opacity_reg.is_finite()
        || !update.mcmc_scale_reg.is_finite()
    {
        return Err(error("schedule produced nonfinite optim values"));
    }
    Ok(NativeStepSchedule {
        logical_step: step,
        lr_horizon,
        active_sh,
        active_sh_uncapped,
        quantization_level: c.quantization_level,
        use_fused_proj_bwd_optim: c.use_fused_proj_bwd_optim,
        use_per_splat_bias_correction: c.use_per_splat_bias_correction,
        split_batch: c.split_batch,
        update,
    })
}

/// Admit the resolved schedule into the restricted scalar FP32 kernel path.
/// Rejects unsupported quantized variants / split-batch. Requested fused is
/// accepted for the level-1 resident FPBO path.
/// Default level-1 fused storage admits `quantization_level=1` with fused.
/// Per-splat birth requires the transactional
/// [`crate::NativeFp32StepLifecycle`] owner (see
/// [`resolve_admitted_native_fp32_update_with_lifecycle`]).
fn admit_native_fp32_update(
    schedule: NativeStepSchedule,
) -> Result<NativeFp32UpdateConfig, DomainError> {
    admit_common(schedule, false, false)
}

fn admit_common(
    schedule: NativeStepSchedule,
    allow_per_splat: bool,
    allow_split: bool,
) -> Result<NativeFp32UpdateConfig, DomainError> {
    match schedule.quantization_level {
        0 => {}
        1 if schedule.use_fused_proj_bwd_optim => {
            // Narrow q1 B1 default-fused layout: packed SH16 / Adam codecs with
            // resident fused projection VJP plus Adam. Unsupported non-fused q1
            // stays rejected.
        }
        1 => {
            return Err(error(
                "native step schedule admits quantization_level=1 only with use_fused_proj_bwd_optim=true (default fused layout)",
            ));
        }
        _ => {
            return Err(error(
                "native step schedule rejects quantization_level outside 0/1",
            ));
        }
    }
    // Requested fused is retained on the schedule for truthful effective config
    // and reporting. This gate does not rewrite or reject it.
    if schedule.split_batch && !allow_split {
        return Err(error(
            "native step schedule rejects split_batch grad_scale in this slice",
        ));
    }
    let want_per_splat = schedule.use_per_splat_bias_correction || schedule.update.per_splat_steps;
    if want_per_splat && !allow_per_splat {
        return Err(error(
            "native step schedule rejects per-splat without lifecycle owner",
        ));
    }
    if !want_per_splat && allow_per_splat {
        return Err(error(
            "lifecycle owner requires TrainConfig use_per_splat_bias_correction",
        ));
    }
    schedule.update.validate()?;
    Ok(NativeFp32UpdateConfig {
        per_splat_steps: allow_per_splat,
        plain_color_extent: crate::NativePlainColorExtent::AllocatedRows,
        ..schedule.update
    })
}

/// Resolve then admit for the restricted scalar GPU/CPU update consumer.
pub fn resolve_admitted_native_fp32_update(
    config: &TrainConfig,
    model: &ReferenceSplatModel,
    train_frame_scale: f32,
    logical_step: i32,
    cancel: &CancelToken,
) -> Result<(NativeStepSchedule, NativeFp32UpdateConfig), DomainError> {
    cancel.check()?;
    if config.primitive != "3dgs" {
        return Err(error("native FP32 schedule admits only primitive=3dgs"));
    }
    let layout = model.layout();
    let schedule = resolve_native_step_schedule(
        NativeStepScheduleInput {
            config,
            train_frame_scale,
            splat_linear: layout.color_space().linear,
            logical_step,
            stored_sh_degree: layout.basis().sh_degree() as i32,
        },
        cancel,
    )?;
    let update = admit_native_fp32_update(schedule)?;
    cancel.check()?;
    Ok((schedule, update))
}

/// Admit per-splat schedule against a real [`crate::NativeFp32StepLifecycle`].
/// Kernel-ready diagnostic ages alone cannot prove production birth lifecycle.
pub fn resolve_admitted_native_fp32_update_with_lifecycle(
    config: &TrainConfig,
    model: &ReferenceSplatModel,
    train_frame_scale: f32,
    lifecycle: &crate::NativeFp32StepLifecycle,
    cancel: &CancelToken,
) -> Result<(NativeStepSchedule, NativeFp32UpdateConfig), DomainError> {
    resolve_lifecycle(config, model, train_frame_scale, lifecycle, None, cancel)
}

/// Admit one final split-batch update with actual consumed view count (including
/// shuffled short tails). Scaling applies to data gradients before regularizers.
pub fn resolve_admitted_native_split_batch_update(
    config: &TrainConfig,
    model: &ReferenceSplatModel,
    train_frame_scale: f32,
    lifecycle: &crate::NativeFp32StepLifecycle,
    batch_count: usize,
    cancel: &CancelToken,
) -> Result<(NativeStepSchedule, NativeFp32UpdateConfig), DomainError> {
    if !config.split_batch || batch_count == 0 || batch_count > i32::MAX as usize {
        return Err(error(
            "split-batch schedule needs split_batch=true and positive native count",
        ));
    }
    resolve_lifecycle(
        config,
        model,
        train_frame_scale,
        lifecycle,
        Some(batch_count),
        cancel,
    )
}

fn resolve_lifecycle(
    config: &TrainConfig,
    model: &ReferenceSplatModel,
    train_frame_scale: f32,
    lifecycle: &crate::NativeFp32StepLifecycle,
    batch_count: Option<usize>,
    cancel: &CancelToken,
) -> Result<(NativeStepSchedule, NativeFp32UpdateConfig), DomainError> {
    cancel.check()?;
    if config.primitive != "3dgs" {
        return Err(error("native FP32 schedule admits only primitive=3dgs"));
    }
    if lifecycle.optimizer().steps().len() != model.layout().capacity() {
        return Err(error("lifecycle capacity differs from model"));
    }
    let layout = model.layout();
    let schedule = resolve_native_step_schedule(
        NativeStepScheduleInput {
            config,
            train_frame_scale,
            splat_linear: layout.color_space().linear,
            logical_step: lifecycle.logical_step(),
            stored_sh_degree: layout.basis().sh_degree() as i32,
        },
        cancel,
    )?;
    if schedule.logical_step != lifecycle.logical_step() {
        return Err(error("schedule logical step differs from lifecycle owner"));
    }
    let mut update = admit_common(schedule, true, batch_count.is_some())?;
    if let Some(count) = batch_count {
        update.grad_scale = 1.0 / count as f32;
    }
    cancel.check()?;
    Ok((schedule, update))
}
