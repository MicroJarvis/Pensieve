//! Bounded staged GPU update. All publication remains in the native owner.
use crate::native_update::{WGSL, error};
use crate::{
    Level1QuantStorage, Level1StorageBounds, NativeFp32Optimizer, NativeFp32UpdateConfig,
    NativeUpdateBounds, NativeUpdateBudget, ReferenceSplatModel,
};
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel, SpecConstants,
};
use spirula_render::NativeModelGradients;
use std::time::Duration;

/// Immutable arithmetic snapshot, not model/moment output or a fitted table.
/// Only a real device dispatch constructs it. Host replay may outlive that
/// device: the handle records provenance, not a borrowed live GPU resource.
#[derive(Debug)]
pub struct NativeDeviceBias {
    device: spirula_gpu::DeviceHandle,
    steps: Vec<i32>,
    factors: Vec<[f32; 2]>,
    retained_host_bytes: u64,
}
impl NativeDeviceBias {
    pub fn device(&self) -> spirula_gpu::DeviceHandle {
        self.device
    }
    pub fn steps(&self) -> &[i32] {
        &self.steps
    }
    pub fn factors(&self) -> &[[f32; 2]] {
        &self.factors
    }
    pub fn retained_host_bytes(&self) -> u64 {
        self.retained_host_bytes
    }
    pub(crate) fn for_row(&self, row: usize) -> [f32; 2] {
        self.factors[row]
    }
    pub(crate) fn validate_steps(
        &self,
        expected: &[i32],
        scalar_step: i32,
        per_splat: bool,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        if self.steps.len() != expected.len() || self.factors.len() != expected.len() {
            return Err(error("device bias source count differs from native model"));
        }
        for (i, step) in self.steps.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            if *step != if per_splat { expected[i] } else { scalar_step } {
                return Err(error("device bias step differs from requested update"));
            }
        }
        Ok(())
    }
}

/// Evaluate device pow for an explicit source-ordered positive step list.
/// CPU diagnostic callers count the retained snapshot in their update budget.
/// No production model update depends on this extra dispatch/readback.
pub fn capture_native_device_bias(
    ctx: &mut GpuContext,
    steps: &[i32],
    budget: NativeUpdateBudget,
    cancel: &CancelToken,
) -> Result<NativeDeviceBias, DomainError> {
    cancel.check()?;
    let n = u32::try_from(steps.len()).map_err(|_| error("bias count exceeds u32"))?;
    if n == 0 || n > u32::MAX / 8 {
        return Err(error("invalid native bias count/addressing"));
    }
    let input_bytes = u64::from(n) * 4;
    let output_bytes = u64::from(n) * 8;
    let retained_bound = u64::from(n) * 12 + 512;
    let host_peak =
        2 * input_bytes + 2 * output_bytes + retained_bound + 16384 + 2 * WGSL.len() as u64;
    let gpu_peak = 2 * input_bytes + 2 * output_bytes + 4096;
    if host_peak > budget.max_host_bytes {
        return Err(error("native device bias exceeds host budget"));
    }
    for (i, step) in steps.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        if *step <= 0 {
            return Err(error("native bias steps must be positive"));
        }
    }
    ctx.poll_host_lost();
    let device = ctx.device_handle()?;
    if !ctx.backend_is_host() {
        return Err(error("native bias capture requires real GPU execution"));
    }
    let pending = ctx.pending_resource_counts();
    if pending.commands != 0
        || pending.buffers != 0
        || pending.textures != 0
        || pending.stagings != 0
    {
        return Err(error(
            "native bias capture requires empty unsubmitted queue",
        ));
    }
    let account = ctx.resource_accounting();
    if account
        .current_bytes
        .checked_add(gpu_peak)
        .is_none_or(|b| b > budget.max_gpu_bytes || account.budget_limit.is_some_and(|v| b > v))
    {
        return Err(error("native device bias exceeds GPU budget"));
    }
    let limits = ctx.report().expect("live report").device_limits;
    if output_bytes > limits.max_storage_buffer_binding_size
        || output_bytes > limits.max_buffer_size
        || n.div_ceil(64) > limits.max_compute_workgroups_per_dimension
    {
        return Err(error("native bias exceeds device launch/buffer limits"));
    }
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(input_bytes as usize)
        .map_err(|_| error("bias pack allocation failed"))?;
    for (i, step) in steps.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        packed.extend_from_slice(&step.to_le_bytes());
    }
    let result = (|| {
        let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: WGSL.to_owned(),
            entry_point: "native_bias".to_owned(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: label("pipeline", "native-bias"),
        })?;
        let params = ctx.create_buffer(BufferDesc {
            label: label("buffer", "native-bias-params"),
            size: 128,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        let mut bytes = [0u8; 128];
        bytes[..4].copy_from_slice(&n.to_le_bytes());
        ctx.upload_buffer(&params, 0, &bytes)?;
        let input = ctx.create_buffer(BufferDesc {
            label: label("buffer", "native-bias-input"),
            size: input_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        ctx.upload_buffer(&input, 0, &packed)?;
        // Upload owns the bytes on device; drop host pack instead of shrink_to_fit.
        drop(std::mem::take(&mut packed));
        let output = ctx.create_buffer(BufferDesc {
            label: label("buffer", "native-bias-output"),
            size: output_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        cancel.check()?;
        ctx.dispatch_native_update(
            &pipeline,
            &params,
            &input,
            &output,
            input_bytes,
            output_bytes,
            n,
        )?;
        let ticket = ctx.readback_buffer(&output, 0, output_bytes)?;
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        let bytes = ctx.map_readback(&ticket)?;
        cancel.check()?;
        if bytes.len() != output_bytes as usize {
            return Err(error("native bias readback length mismatch"));
        }
        let mut owned_steps = Vec::new();
        let mut factors = Vec::new();
        owned_steps
            .try_reserve_exact(n as usize)
            .map_err(|_| error("bias step allocation failed"))?;
        factors
            .try_reserve_exact(n as usize)
            .map_err(|_| error("bias factor allocation failed"))?;
        for (i, row) in bytes.as_chunks::<8>().0.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let pair = std::array::from_fn(|j| {
                f32::from_le_bytes(row[4 * j..4 * j + 4].try_into().expect("four bytes"))
            });
            if pair.iter().any(|v| !v.is_finite() || *v <= 0.0 || *v > 1.0) {
                return Err(error(
                    "native bias output is not finite positive correction",
                ));
            }
            owned_steps.push(steps[i]);
            factors.push(pair);
        }
        let retained_host_bytes =
            (owned_steps.capacity() * 4 + factors.capacity() * 8) as u64 + 512;
        if retained_host_bytes > retained_bound {
            return Err(error("bias retained capacity exceeds bound"));
        }
        cancel.check()?;
        Ok(NativeDeviceBias {
            device,
            steps: owned_steps,
            factors,
            retained_host_bytes,
        })
    })();
    if result.is_err() {
        ctx.abandon_unsubmitted_pending();
    }
    result
}

impl NativeFp32Optimizer {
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
        let bounds = self.preflight(model, grad, radii, config, budget, cancel)?;
        ctx.poll_host_lost();
        ctx.device_handle()?;
        if !ctx.backend_is_host() {
            return Err(DomainError::try_new(
                ErrorCode::UnimplementedOption,
                "native optimizer requires real GPU execution",
            )
            .expect("message"));
        }
        let pending = ctx.pending_resource_counts();
        if pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0
        {
            return Err(error("native optimizer requires empty unsubmitted queue"));
        }
        let account = ctx.resource_accounting();
        if account
            .current_bytes
            .checked_add(bounds.gpu_peak_bytes)
            .is_none_or(|v| {
                v > budget.max_gpu_bytes || account.budget_limit.is_some_and(|limit| v > limit)
            })
        {
            return Err(DomainError::try_new(
                ErrorCode::AllocationFailed,
                "native optimizer GPU peak exceeds budget",
            )
            .expect("message"));
        }
        let cap = u32::try_from(model.layout().capacity())
            .map_err(|_| error("native capacity exceeds u32"))?;
        let limits = ctx.report().expect("live report").device_limits;
        if bounds.packed_bytes > limits.max_storage_buffer_binding_size
            || bounds.packed_bytes > limits.max_buffer_size
            || cap.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return Err(error("native optimizer launch exceeds device limits"));
        }
        let mut packed = self.pack(model, grad, radii, cancel)?;
        let result = (|| {
            let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
                source: WGSL.to_owned(),
                entry_point: "native_update".to_owned(),
                spec: SpecConstants::empty(),
                bind_layout_version: 1,
                label: label("pipeline", "native-update"),
            })?;
            let params = ctx.create_buffer(BufferDesc {
                label: label("buffer", "native-update-params"),
                size: 128,
                usage: BufferUsage::UNIFORM_UPLOAD,
            })?;
            let mut bytes = [0_u8; 128];
            let flags = u32::from(config.scale_agnostic)
                | u32::from(config.color_trust) << 1
                | u32::from(config.linear) << 2
                | u32::from(config.per_splat_steps) << 3
                | u32::from(config.zero_grad) << 4
                | u32::from(config.reg_rendered_only) << 5
                | u32::from(
                    config.plain_color_extent == crate::NativePlainColorExtent::AllocatedRows,
                ) << 6;
            for (i, v) in [
                model.layout().count() as u32,
                cap,
                14 + model.layout().basis().row_floats() as u32,
                3 * model.layout().basis().sh_cells() as u32,
                flags,
                config.scalar_step as u32,
                0,
                0,
            ]
            .iter()
            .enumerate()
            {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            for (i, v) in config.values().iter().enumerate() {
                bytes[32 + 4 * i..36 + 4 * i].copy_from_slice(&v.to_le_bytes());
            }
            ctx.upload_buffer(&params, 0, &bytes)?;
            let input = ctx.create_buffer(BufferDesc {
                label: label("buffer", "native-update-input"),
                size: bounds.packed_bytes,
                usage: BufferUsage::STORAGE_COPY,
            })?;
            ctx.upload_buffer(&input, 0, &packed)?;
            // Upload owns the bytes on device; drop host pack instead of shrink_to_fit.
            drop(std::mem::take(&mut packed));
            let output = ctx.create_buffer(BufferDesc {
                label: label("buffer", "native-update-output"),
                size: bounds.packed_bytes,
                usage: BufferUsage::STORAGE_COPY,
            })?;
            cancel.check()?;
            ctx.dispatch_native_update(
                &pipeline,
                &params,
                &input,
                &output,
                bounds.packed_bytes,
                bounds.packed_bytes,
                cap,
            )?;
            let ticket = ctx.readback_buffer(&output, 0, bounds.packed_bytes)?;
            cancel.check()?;
            let submission = ctx.submit()?;
            ctx.wait(submission, Some(Duration::from_secs(30)))?;
            let bytes = ctx.map_readback(&ticket)?;
            self.commit(model, grad, &bytes, radii, config, cancel)?;
            Ok(bounds)
        })();
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }

    /// GPU update using staged full-capacity `age+1` candidates. Live ages are
    /// unchanged until the same final commit that publishes model/moments.
    #[allow(clippy::too_many_arguments)]
    pub fn update_gpu_pre_step(
        &mut self,
        ctx: &mut GpuContext,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<NativeUpdateBounds, DomainError> {
        self.update_gpu_pre_step_inner(ctx, model, grad, radii, config, budget, cancel, None)
    }

    /// GPU pre-step that publishes level-1 packed quant with the native commit.
    #[allow(clippy::too_many_arguments)]
    pub fn update_gpu_pre_step_level1(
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
        self.update_gpu_pre_step_inner(ctx, model, grad, radii, config, budget, cancel, Some(quant))
    }

    #[allow(clippy::too_many_arguments)]
    fn update_gpu_pre_step_inner(
        &mut self,
        ctx: &mut GpuContext,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        mut config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
        mut quant: Option<&mut Level1QuantStorage>,
    ) -> Result<NativeUpdateBounds, DomainError> {
        let ages = self.candidate_pre_step_ages(cancel)?;
        #[cfg(feature = "staged-observation")]
        let observe = spirula_render::staged_observation::enabled();
        #[cfg(not(feature = "staged-observation"))]
        let observe = false;
        let extra = if observe {
            if quant.is_none() {
                return Err(error("staged observation requires active-only rows"));
            }
            model.layout().count() as u64 * 4
        } else {
            0
        };
        let mut budget = budget;
        budget.max_host_bytes = budget
            .max_host_bytes
            .checked_sub(extra * 2)
            .ok_or_else(|| error("staged observation exceeds host budget"))?;
        config.per_splat_steps = true;
        let mut bounds = self.preflight_pre_step(
            model,
            grad,
            radii,
            config,
            budget,
            &ages,
            ages.capacity(),
            cancel,
        )?;
        if let Some(storage) = quant.as_ref() {
            let q_peak = Level1StorageBounds::for_layout(storage.layout())?
                .post_update_candidate_peak_bytes()?;
            // Candidate staging is incremental; model/optimizer/adjoints are
            // already live and were excluded from the preflight remainder check.
            if q_peak > budget.max_host_bytes {
                return Err(error(&format!(
                    "level-1 quant candidate exceeds update host budget \
                     (candidate={q_peak} budget={})",
                    budget.max_host_bytes
                )));
            }
            bounds.host_peak_bytes = bounds
                .host_peak_bytes
                .checked_add(q_peak)
                .ok_or_else(|| error("level-1 quant candidate host peak overflow"))?;
        }
        bounds.host_peak_bytes = bounds
            .host_peak_bytes
            .checked_add(extra * 2)
            .ok_or_else(|| error("staged observation host overflow"))?;
        bounds.gpu_peak_bytes = bounds
            .gpu_peak_bytes
            .checked_add(extra * 2)
            .ok_or_else(|| error("staged observation GPU overflow"))?;
        ctx.poll_host_lost();
        ctx.device_handle()?;
        if !ctx.backend_is_host() {
            return Err(DomainError::try_new(
                ErrorCode::UnimplementedOption,
                "native optimizer requires real GPU execution",
            )
            .expect("message"));
        }
        let pending = ctx.pending_resource_counts();
        if pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0
        {
            return Err(error("native optimizer requires empty unsubmitted queue"));
        }
        let account = ctx.resource_accounting();
        if account
            .current_bytes
            .checked_add(bounds.gpu_peak_bytes)
            .is_none_or(|v| {
                v > budget.max_gpu_bytes || account.budget_limit.is_some_and(|limit| v > limit)
            })
        {
            return Err(DomainError::try_new(
                ErrorCode::AllocationFailed,
                "native optimizer GPU peak exceeds budget",
            )
            .expect("message"));
        }
        let layout = model.layout();
        let cap =
            u32::try_from(layout.capacity()).map_err(|_| error("native capacity exceeds u32"))?;
        if let Some(storage) = quant.as_ref()
            && storage.layout() != crate::Level1StorageLayout::for_model_layout(layout)?
        {
            return Err(error("level-1 storage and optimizer model layouts differ"));
        }
        let active_only = quant.is_some();
        let rows = if active_only {
            layout.count()
        } else {
            layout.capacity()
        };
        let dispatch_rows = rows as u32;
        let packed_bytes = bounds.packed_bytes / u64::from(cap) * u64::from(dispatch_rows);
        let output_bytes = packed_bytes
            .checked_add(extra)
            .ok_or_else(|| error("staged observation size overflow"))?;
        let limits = ctx.report().expect("live report").device_limits;
        if output_bytes > limits.max_storage_buffer_binding_size
            || output_bytes > limits.max_buffer_size
            || dispatch_rows.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return Err(error("native optimizer launch exceeds device limits"));
        }
        let mut packed = self.pack_rows(model, grad, radii, &ages, rows, cancel)?;
        let result = (|| {
            let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
                source: WGSL.to_owned(),
                entry_point: "native_update".to_owned(),
                spec: SpecConstants::empty(),
                bind_layout_version: 1,
                label: label("pipeline", "native-update"),
            })?;
            let params = ctx.create_buffer(BufferDesc {
                label: label("buffer", "native-update-params"),
                size: 128,
                usage: BufferUsage::UNIFORM_UPLOAD,
            })?;
            let mut bytes = [0_u8; 128];
            let flags = (u32::from(observe) << 16)
                | u32::from(config.scale_agnostic)
                | u32::from(config.color_trust) << 1
                | u32::from(config.linear) << 2
                | u32::from(config.per_splat_steps) << 3
                | u32::from(config.zero_grad) << 4
                | u32::from(config.reg_rendered_only) << 5
                | u32::from(
                    config.plain_color_extent == crate::NativePlainColorExtent::AllocatedRows,
                ) << 6;
            for (i, v) in [
                model.layout().count() as u32,
                cap,
                14 + model.layout().basis().row_floats() as u32,
                3 * model.layout().basis().sh_cells() as u32,
                flags,
                config.scalar_step as u32,
                u32::from(active_only),
                0,
            ]
            .iter()
            .enumerate()
            {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            for (i, v) in config.values().iter().enumerate() {
                bytes[32 + 4 * i..36 + 4 * i].copy_from_slice(&v.to_le_bytes());
            }
            ctx.upload_buffer(&params, 0, &bytes)?;
            let input = ctx.create_buffer(BufferDesc {
                label: label("buffer", "native-update-input"),
                size: packed_bytes,
                usage: BufferUsage::STORAGE_COPY,
            })?;
            #[cfg(feature = "staged-observation")]
            spirula_render::staged_observation::emit(
                spirula_render::staged_observation::Sample::Update {
                    params: &bytes,
                    input: &packed,
                },
            )?;
            ctx.upload_buffer(&input, 0, &packed)?;
            // Upload owns the bytes on device; drop host pack instead of shrink_to_fit.
            drop(std::mem::take(&mut packed));
            let output = ctx.create_buffer(BufferDesc {
                label: label("buffer", "native-update-output"),
                size: output_bytes,
                usage: BufferUsage::STORAGE_COPY,
            })?;
            cancel.check()?;
            ctx.dispatch_native_update(
                &pipeline,
                &params,
                &input,
                &output,
                packed_bytes,
                output_bytes,
                dispatch_rows,
            )?;
            let ticket = ctx.readback_buffer(&output, 0, output_bytes)?;
            cancel.check()?;
            let submission = ctx.submit()?;
            ctx.wait(submission, Some(Duration::from_secs(30)))?;
            let mut bytes = ctx.map_readback(&ticket)?;
            #[cfg(feature = "staged-observation")]
            if observe {
                if bytes.len() as u64 != output_bytes {
                    return Err(error("incomplete staged observation readback"));
                }
                spirula_render::staged_observation::emit(
                    spirula_render::staged_observation::Sample::Rendered(
                        &bytes[packed_bytes as usize..],
                    ),
                )?;
                bytes.truncate(packed_bytes as usize);
            }
            if let Some(storage) = quant.as_mut() {
                self.commit_with_steps_level1_quant(
                    model,
                    grad,
                    bytes.as_mut_slice(),
                    radii,
                    config,
                    &ages,
                    true,
                    false,
                    active_only,
                    storage,
                    cancel,
                )?;
            } else {
                self.commit_with_steps(model, grad, &bytes, radii, config, &ages, true, cancel)?;
            }
            Ok(bounds)
        })();
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }
}
fn label(kind: &str, name: &str) -> ResourceLabel {
    ResourceLabel::parse(&format!("spirula:train:{kind}:{name}")).expect("label")
}
