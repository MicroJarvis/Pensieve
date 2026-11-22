//! Restricted pre-step per-splat Adam age owner. Distinct from kernel-ready
//! [`crate::NativeFp32Optimizer::new`] (active ages already 1). Ages all
//! capacity rows once per accepted update; densify growth/reset remains S13.
use crate::native_update::error;
use crate::{
    Level1QuantStorage, NativeDeviceBias, NativeFp32Optimizer, NativeFp32UpdateConfig,
    NativeUpdateBounds, NativeUpdateBudget, ReferenceSplatModel, capture_native_device_bias,
};
use spirula_core::{CancelToken, DomainError};
use spirula_gpu::GpuContext;
use spirula_render::NativeModelGradients;

/// Snapshot equality for failure/retry proofs (ages + logical step + moments).
/// Test-only helper: production update paths must not allocate this.
#[derive(Debug, PartialEq)]
pub struct NativeFp32LifecycleFingerprint {
    pub logical_step: i32,
    pub steps: Vec<i32>,
    pub first: Vec<f32>,
    pub second: Vec<f32>,
    pub visits: Vec<u32>,
    pub scores: Vec<f32>,
}

/// Committed logical step plus full-capacity ages. Scalar schedule admission
/// must not use this owner; per-splat admission must.
#[derive(Debug)]
pub struct NativeFp32StepLifecycle {
    optimizer: NativeFp32Optimizer,
    logical_step: i32,
}
impl NativeFp32StepLifecycle {
    /// Fresh engine-like seed: ages 0 across capacity, committed logical_step 0.
    pub fn fresh(
        model: &ReferenceSplatModel,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let value = Self {
            optimizer: NativeFp32Optimizer::new_lifecycle_counters(model, max_host_bytes, cancel)?,
            logical_step: 0,
        };
        if value.retained_host_bytes()? > max_host_bytes {
            return Err(error("lifecycle owner exceeds host budget"));
        }
        Ok(value)
    }
    /// Import nonnegative ages (active zeros allowed) and a committed logical
    /// step. Does not silently treat diagnostic kernel-ready ages as lifecycle.
    #[allow(clippy::too_many_arguments)]
    pub fn from_imported(
        model: &ReferenceSplatModel,
        first: Vec<f32>,
        second: Vec<f32>,
        steps: Vec<i32>,
        visits: Vec<u32>,
        scores: Vec<f32>,
        logical_step: i32,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        if logical_step < 0 {
            return Err(error("lifecycle logical_step must be nonnegative"));
        }
        let value = Self {
            optimizer: NativeFp32Optimizer::from_lifecycle_parts(
                model,
                first,
                second,
                steps,
                visits,
                scores,
                max_host_bytes,
                cancel,
            )?,
            logical_step,
        };
        if value.retained_host_bytes()? > max_host_bytes {
            return Err(error("lifecycle owner exceeds host budget"));
        }
        Ok(value)
    }
    pub fn logical_step(&self) -> i32 {
        self.logical_step
    }
    pub fn optimizer(&self) -> &NativeFp32Optimizer {
        &self.optimizer
    }

    pub(crate) fn optimizer_mut(&mut self) -> &mut NativeFp32Optimizer {
        &mut self.optimizer
    }

    pub(crate) fn publish_resident_step(&mut self, next: i32) {
        debug_assert_eq!(self.logical_step.checked_add(1), Some(next));
        self.logical_step = next;
    }

    pub(crate) fn stage_refinement(&self, cancel: &CancelToken) -> Result<Self, DomainError> {
        Ok(Self {
            optimizer: self.optimizer.stage_refinement(cancel)?,
            logical_step: self.logical_step,
        })
    }
    pub fn steps(&self) -> &[i32] {
        self.optimizer.steps()
    }
    /// Retained optimizer state plus one full-capacity candidate-age staging.
    pub fn retained_host_bytes(&self) -> Result<u64, DomainError> {
        let staging =
            NativeFp32Optimizer::candidate_ages_staging_bytes(self.optimizer.steps().len())?;
        self.optimizer
            .retained_host_bytes()
            .checked_add(64)
            .and_then(|v| v.checked_add(staging))
            .ok_or_else(|| error("lifecycle retained host bytes overflow"))
    }
    /// Snapshot equality for failure/retry proofs (ages + logical step).
    /// Call from tests only; not used on the production update path.
    pub fn owner_fingerprint(&self) -> NativeFp32LifecycleFingerprint {
        NativeFp32LifecycleFingerprint {
            logical_step: self.logical_step,
            steps: self.optimizer.steps().to_vec(),
            first: self.optimizer.first().to_vec(),
            second: self.optimizer.second().to_vec(),
            visits: self.optimizer.visits().to_vec(),
            scores: self.optimizer.scores().to_vec(),
        }
    }
    /// Next committed logical step, or refuse before any dispatch/publish.
    pub(crate) fn next_logical_step(&self) -> Result<i32, DomainError> {
        self.logical_step
            .checked_add(1)
            .ok_or_else(|| error("committed logical step overflow"))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn update_cpu(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
        bias: Option<&NativeDeviceBias>,
    ) -> Result<NativeUpdateBounds, DomainError> {
        self.update_cpu_inner(model, grad, radii, config, budget, cancel, bias, None)
    }

    /// CPU lifecycle update that publishes level-1 packed quant with the model.
    #[allow(clippy::too_many_arguments)]
    pub fn update_cpu_level1(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
        bias: Option<&NativeDeviceBias>,
        quant: &mut Level1QuantStorage,
    ) -> Result<NativeUpdateBounds, DomainError> {
        self.update_cpu_inner(
            model,
            grad,
            radii,
            config,
            budget,
            cancel,
            bias,
            Some(quant),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_cpu_inner(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        mut config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
        bias: Option<&NativeDeviceBias>,
        quant: Option<&mut Level1QuantStorage>,
    ) -> Result<NativeUpdateBounds, DomainError> {
        if !config.per_splat_steps {
            return Err(error("lifecycle owner requires per_splat_steps"));
        }
        // Preflight before ages/pack/dispatch so overflow cannot follow a publish.
        let next_logical = self.next_logical_step()?;
        // Trust/uniform field still needs a positive scalar; geometry uses ages.
        if config.scalar_step != next_logical {
            return Err(error(
                "lifecycle scalar_step must equal committed logical_step+1",
            ));
        }
        let ages = self.optimizer.candidate_pre_step_ages(cancel)?;
        config.per_splat_steps = true;
        let bounds = if let Some(storage) = quant {
            self.optimizer.update_cpu_with_pre_step_ages_level1(
                model,
                grad,
                radii,
                config,
                budget,
                cancel,
                bias,
                &ages,
                ages.capacity(),
                storage,
            )?
        } else {
            self.optimizer.update_cpu_with_pre_step_ages(
                model,
                grad,
                radii,
                config,
                budget,
                cancel,
                bias,
                &ages,
                ages.capacity(),
            )?
        };
        self.logical_step = next_logical;
        Ok(bounds)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_gpu(
        &mut self,
        ctx: &mut GpuContext,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<NativeUpdateBounds, DomainError> {
        self.update_gpu_inner(ctx, model, grad, radii, config, budget, cancel, None)
    }

    /// GPU lifecycle update that publishes level-1 packed quant with the model.
    #[allow(clippy::too_many_arguments)]
    pub fn update_gpu_level1(
        &mut self,
        ctx: &mut GpuContext,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
        quant: &mut Level1QuantStorage,
    ) -> Result<NativeUpdateBounds, DomainError> {
        self.update_gpu_inner(ctx, model, grad, radii, config, budget, cancel, Some(quant))
    }

    #[allow(clippy::too_many_arguments)]
    fn update_gpu_inner(
        &mut self,
        ctx: &mut GpuContext,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
        quant: Option<&mut Level1QuantStorage>,
    ) -> Result<NativeUpdateBounds, DomainError> {
        if !config.per_splat_steps {
            return Err(error("lifecycle owner requires per_splat_steps"));
        }
        let next_logical = self.next_logical_step()?;
        if config.scalar_step != next_logical {
            return Err(error(
                "lifecycle scalar_step must equal committed logical_step+1",
            ));
        }
        let bounds = if let Some(storage) = quant {
            self.optimizer.update_gpu_pre_step_level1(
                ctx, model, grad, radii, config, budget, cancel, storage,
            )?
        } else {
            self.optimizer
                .update_gpu_pre_step(ctx, model, grad, radii, config, budget, cancel)?
        };
        self.logical_step = next_logical;
        Ok(bounds)
    }

    pub(crate) fn rebind_optimizer_identity(
        &mut self,
        model: &ReferenceSplatModel,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.optimizer.rebind_identity(model, cancel)
    }
    /// Device pow snapshot for the active-count prefix of the next ages.
    pub fn capture_device_bias_for_next(
        &self,
        ctx: &mut GpuContext,
        active_count: usize,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<NativeDeviceBias, DomainError> {
        let ages = self.optimizer.candidate_pre_step_ages(cancel)?;
        if active_count > ages.len() {
            return Err(error("active count exceeds capacity ages"));
        }
        capture_native_device_bias(ctx, &ages[..active_count], budget, cancel)
    }
}
