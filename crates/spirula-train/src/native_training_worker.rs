//! Bounded native owner training loop owned by `spirula-train`.
//!
//! Holds [`NativeModelOwnerStep`], a step cap, and uses the owner's trace
//! commit cursor as the only committed-step counter. Does not spawn threads or
//! a scheduler. The configured application route uses this worker.

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_gpu::GpuContext;
use spirula_io::{BoundedLoaderConfig, PreparedDataset};

use crate::native_resident_window::{
    ResidentState, is_device_only_render_fallback, is_refinement_budget_error,
};
use crate::{
    NativeDeviceBias, NativeModelOwnerBudgets, NativeModelOwnerStep, NativeModelOwnerStepResult,
    ResidentFallbackReason, TrainPlan, admit_plan_digest_verify,
    native_owner_plan_config_payload_bytes,
};

/// Versioned worker contract (not a TrainPlan schema).
pub const NATIVE_TRAINING_WORKER_CONTRACT: &str = "native-training-worker-v1";

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("native training worker error")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeTrainingWorkerBackend {
    Gpu,
    Cpu,
}

pub struct NativeTrainingWorker {
    owner: NativeModelOwnerStep,
    max_steps: u64,
    resident: Option<ResidentState>,
    resident_enabled: bool,
    device_only_enabled: bool,
    resident_fallback_reason: Option<ResidentFallbackReason>,
}

impl NativeTrainingWorker {
    #[cfg(test)]
    pub(crate) fn with_test_resident(
        owner: NativeModelOwnerStep,
        resident: Option<ResidentState>,
    ) -> Self {
        Self {
            owner,
            max_steps: 12,
            resident,
            resident_enabled: true,
            device_only_enabled: false,
            resident_fallback_reason: None,
        }
    }

    pub fn contract(&self) -> &'static str {
        NATIVE_TRAINING_WORKER_CONTRACT
    }

    pub fn max_steps(&self) -> u64 {
        self.max_steps
    }

    pub fn committed_steps(&self) -> u64 {
        self.owner.committed_trace_steps()
    }

    pub fn run_complete(&self) -> bool {
        self.committed_steps() >= self.max_steps
    }

    /// Layout and logical step track committed steps. When residency is enabled,
    /// call `materialize_gpu_optimizer` before reading host parameters, moments,
    /// per-splat visit counters or optimizer scores. This includes the PPISP
    /// and grid parameters and their AdaGrad accumulators.
    pub fn owner(&self) -> &NativeModelOwnerStep {
        &self.owner
    }

    pub fn enable_gpu_optimizer_residency(&mut self) {
        self.resident_enabled = true;
    }

    /// Why the latest GPU step bypassed residency, when residency was enabled.
    pub fn resident_fallback_reason(&self) -> Option<ResidentFallbackReason> {
        self.resident_fallback_reason
    }

    /// Defer GPU visit counters and optimizer scores until materialization on
    /// eligible resident windows. The next window adopts this setting.
    #[doc(hidden)]
    pub fn enable_deferred_optimizer_publication(&mut self) {
        self.owner.enable_deferred_optimizer_publication();
    }

    /// Allow committed Q1 windows to release dense host parameters and moments.
    /// Materialize the optimizer before borrowing the model or moment tensors.
    pub fn enable_device_only_optimizer_residency(&mut self) {
        self.enable_gpu_optimizer_residency();
        self.enable_deferred_optimizer_publication();
        self.device_only_enabled = true;
        self.owner.enable_batched_device_steps();
    }

    /// Use device-only scores on eligible resident steps when the caller
    /// does not consume host score diagnostics.
    pub fn enable_device_only_scores(&mut self) {
        self.owner.enable_device_only_scores();
    }

    pub fn retained_optimizer_device_bytes(&self) -> u64 {
        self.resident
            .as_ref()
            .map_or(0, ResidentState::retained_gpu_bytes)
    }

    /// Accounted RGB8 slots retained after a settled worker step.
    #[doc(hidden)]
    pub fn retained_target_device_bytes(&self) -> u64 {
        self.owner.retained_target_device_bytes()
    }

    pub fn materialize_gpu_optimizer(
        &mut self,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        ctx.trim_training_buffers();
        self.owner
            .materialize_resident_gpu(&mut self.resident, ctx, cancel)
    }

    pub fn enable_configured_refinement(&mut self) -> Result<(), DomainError> {
        self.owner.enable_configured_refinement()
    }

    pub fn try_new(
        plan: TrainPlan,
        config: TrainConfig,
        prepared: PreparedDataset,
        loader: BoundedLoaderConfig,
        budgets: NativeModelOwnerBudgets,
        max_steps: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        if max_steps == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "max_steps",
                "max_steps must be positive",
            ));
        }
        if max_steps > plan.resolved.iterations {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "max_steps",
                "max_steps exceeds admitted plan iterations",
            ));
        }
        // Keep the owner constructor safe when called outside the application
        // bridge. The bridge still preflights earlier so failures there emit no
        // Started event, while this boundary prevents direct callers from
        // allocating a model against an unadmitted plan or budget.
        preflight_native_training_worker(&plan, &prepared, &config, &budgets, max_steps, cancel)?;
        let mut owner =
            NativeModelOwnerStep::try_new(plan, config, prepared, loader, budgets, cancel)?;
        owner.enable_target_cache();
        Ok(Self {
            owner,
            max_steps,
            resident: None,
            resident_enabled: false,
            device_only_enabled: false,
            resident_fallback_reason: None,
        })
    }

    pub fn execute_step(
        &mut self,
        backend: NativeTrainingWorkerBackend,
        mut ctx: Option<&mut GpuContext>,
        device_bias: Option<&NativeDeviceBias>,
        cancel: &CancelToken,
    ) -> Result<NativeModelOwnerStepResult, DomainError> {
        if self.run_complete() {
            return Err(err(
                ErrorCode::InvalidState,
                "max_steps",
                "native training worker run already reached max_steps",
            ));
        }
        cancel.check()?;
        self.resident_fallback_reason = None;
        let result = match backend {
            NativeTrainingWorkerBackend::Gpu => {
                let gpu = ctx.as_mut().ok_or_else(|| {
                    err(
                        ErrorCode::InvalidState,
                        "gpu",
                        "GPU backend requires an open GpuContext",
                    )
                })?;
                let device = gpu
                    .device_handle()
                    .inspect_err(|_| self.owner.clear_target_cache())?;
                self.owner.discard_target_cache_on_other_device(gpu);
                if let Some(resident) = &self.resident {
                    resident.check_device(device)?;
                }
                if gpu.resource_accounting().active_bytes()
                    != self.retained_optimizer_device_bytes() + self.retained_target_device_bytes()
                {
                    return Err(err(
                        ErrorCode::InvalidState,
                        "device_bytes",
                        "GPU context must be settled before a worker step",
                    ));
                }
                let started = gpu.stage_timing_active().then(std::time::Instant::now);
                let result = if self.resident_enabled
                    && self
                        .owner
                        .can_execute_resident_gpu(gpu, self.resident.is_none(), cancel)?
                {
                    match self.owner.execute_resident_gpu_reusing_buffers(
                        &mut self.resident,
                        gpu,
                        cancel,
                    ) {
                        // Only workers retaining a host mirror opted into the
                        // staged retry. A device-only owner must keep its old
                        // generation on a failed admission.
                        Err(error)
                            if !self.device_only_enabled && is_refinement_budget_error(&error) =>
                        {
                            self.resident_fallback_reason =
                                Some(ResidentFallbackReason::RequiresStagedRefinement);
                            self.materialize_gpu_optimizer(gpu, cancel)?;
                            self.owner.execute_gpu(gpu, cancel)?
                        }
                        Err(error) if is_device_only_render_fallback(&error) => {
                            gpu.record_stage_work_count("device_render_rejected", 1);
                            self.materialize_gpu_optimizer(gpu, cancel)?;
                            self.owner.execute_gpu(gpu, cancel)?
                        }
                        result => result?,
                    }
                } else {
                    if self.resident_enabled {
                        self.resident_fallback_reason =
                            self.owner.resident_fallback_reason(cancel)?;
                    }
                    self.materialize_gpu_optimizer(gpu, cancel)?;
                    self.owner.execute_gpu(gpu, cancel)?
                };
                if let Some(started) = started {
                    gpu.record_host_stage_timing("training_worker_step_host", started);
                }
                result
            }
            NativeTrainingWorkerBackend::Cpu => {
                if self.resident.is_some() {
                    let gpu = ctx.ok_or_else(|| err(ErrorCode::InvalidState, "gpu", "materialize the resident optimizer on its device before switching to CPU"))?;
                    self.materialize_gpu_optimizer(gpu, cancel)?;
                }
                self.owner.clear_target_cache();
                self.owner.execute_cpu(device_bias, cancel)?
            }
        };
        if self.device_only_enabled
            && self
                .resident
                .as_ref()
                .is_some_and(ResidentState::can_discard_host_mirror)
        {
            self.owner.discard_resident_host_mirror();
        }
        debug_assert_eq!(
            result.committed_trace_steps,
            self.owner.committed_trace_steps(),
            "step result and owner trace must agree on committed count"
        );
        Ok(result)
    }
}

pub fn preflight_native_training_worker(
    plan: &TrainPlan,
    prepared: &PreparedDataset,
    config: &TrainConfig,
    budgets: &NativeModelOwnerBudgets,
    max_steps: u64,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    if max_steps == 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "max_steps",
            "max_steps must be positive",
        ));
    }
    if max_steps > plan.resolved.iterations {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "max_steps",
            "max_steps exceeds admitted plan iterations",
        ));
    }
    let prepared_meta = prepared.retained_owned_payload_bytes(cancel)?;
    let after_input = budgets
        .max_host_bytes
        .checked_sub(prepared_meta)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "prepared_input_bytes",
                format!(
                    "prepared input {prepared_meta} exceeds host budget {}",
                    budgets.max_host_bytes
                ),
            )
        })?;
    let plan_config =
        native_owner_plan_config_payload_bytes(plan, config, &prepared.identity().digest, cancel)?;
    let digest_budget = after_input.checked_sub(plan_config).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "plan_config_bytes",
            format!(
                "plan/config/digest payload {plan_config} exceeds host remainder {after_input} \
                 after prepared input {prepared_meta}"
            ),
        )
    })?;
    admit_plan_digest_verify(plan, digest_budget, cancel)?;
    if plan.dataset.dataset_id != prepared.identity().digest {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "dataset_id",
            "prepared content differs from the training plan",
        ));
    }
    if config.primitive != plan.resolved.primitive {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "primitive",
            "TrainConfig primitive differs from resolved plan",
        ));
    }
    if budgets.max_host_bytes < 128 || budgets.max_gpu_bytes == 0 {
        return Err(err(
            ErrorCode::AllocationFailed,
            "budgets",
            "host/device budgets too small for native training worker",
        ));
    }
    Ok(())
}
