//! Bounded native owner training loop owned by `spirula-train`.
//!
//! Holds [`NativeModelOwnerStep`], a step cap, and uses the owner's trace
//! commit cursor as the only committed-step counter. Does not spawn threads or
//! a scheduler. The configured application route uses this worker.

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_gpu::GpuContext;
use spirula_io::{BoundedLoaderConfig, PreparedDataset};

use crate::{
    NativeDeviceBias, NativeModelOwnerBudgets, NativeModelOwnerStep, NativeModelOwnerStepResult,
    TrainPlan, admit_plan_digest_verify, native_owner_plan_config_payload_bytes,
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
}

impl NativeTrainingWorker {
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

    pub fn owner(&self) -> &NativeModelOwnerStep {
        &self.owner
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
        let owner = NativeModelOwnerStep::try_new(plan, config, prepared, loader, budgets, cancel)?;
        Ok(Self { owner, max_steps })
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
        let result = match backend {
            NativeTrainingWorkerBackend::Gpu => {
                let gpu = ctx.as_mut().ok_or_else(|| {
                    err(
                        ErrorCode::InvalidState,
                        "gpu",
                        "GPU backend requires an open GpuContext",
                    )
                })?;
                if gpu.resource_accounting().current_bytes != 0 {
                    return Err(err(
                        ErrorCode::InvalidState,
                        "device_bytes",
                        "GPU context must be settled before a worker step",
                    ));
                }
                self.owner.execute_gpu(gpu, cancel)?
            }
            NativeTrainingWorkerBackend::Cpu => self.owner.execute_cpu(device_bias, cancel)?,
        };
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
