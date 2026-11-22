//! S09.1/S09.2: GPU-resident optimizer state across repeated update steps.
//!
//! Owns model parameters, gradients, Adam moments, and per-splat counters in
//! validated [`BufferHandle`]s (ping-pong). A warm update can consume dense
//! GPU-produced gradients directly. Explicit snapshot/publish is the only
//! full readback path.
//!
//! This slice does **not** switch the default [`crate::TrainingWorker`], does
//! not claim device-resident forward/VJP (still host-tensor render), and does
//! not touch conditioning/appearance/quantization/UI.
use crate::native_update::{WGSL, error};
use crate::{
    NativeFp32Optimizer, NativeFp32UpdateConfig, NativePlainColorExtent, NativeUpdateBounds,
    NativeUpdateBudget, ReferenceSplatModel,
};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, ContextGeneration, ContextId,
    DeviceHandle, GpuContext, ResourceLabel, SpecConstants,
};
use spirula_render::{NativeModelGradients, NativeModelIdentity};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Contract label for this opt-in resident loop (not a TrainPlan schema).
pub const NATIVE_RESIDENT_LOOP_CONTRACT: &str = "native-resident-loop-v1";

static NEXT_MODEL_GENERATION: AtomicU64 = AtomicU64::new(1);

const GRADIENT_PATCH_WGSL: &str = r"// spirula-shader: native-update version: 1
struct Params { words: array<vec4<u32>, 8> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gradients: array<u32>;
@group(0) @binding(2) var<storage, read_write> state: array<u32>;
override RESIDENT_GRADIENT_PATCH: u32;

@compute @workgroup_size(64)
fn native_update(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let row = invocation.x;
    let count = params.words[0].x;
    let capacity = params.words[0].y;
    let width = params.words[0].z;
    if row >= capacity || RESIDENT_GRADIENT_PATCH != 1u { return; }
    let gradient_start = row * (4u * width + 4u) + width;
    for (var column = 0u; column < width; column++) {
        var value = 0u;
        if row < count { value = gradients[row * width + column]; }
        state[gradient_start + column] = value;
    }
}
";

fn label(kind: &str, name: &str) -> ResourceLabel {
    ResourceLabel::parse(&format!("spirula:train:{kind}:{name}")).expect("label")
}

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("resident")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

fn model_identity(
    model: &ReferenceSplatModel,
    cancel: &CancelToken,
) -> Result<NativeModelIdentity, DomainError> {
    NativeModelIdentity::for_model(
        model.tensors(),
        model.layout().count(),
        model.layout().basis(),
        model.layout().color_space(),
        cancel,
    )
}

/// Immutable host snapshot for restore after a non-continuable GPU fault.
#[derive(Clone, Debug)]
pub struct NativeResidentSnapshot {
    device: DeviceHandle,
    identity: NativeModelIdentity,
    packed: Vec<u8>,
    radii: Vec<f32>,
    packed_bytes: u64,
}

impl NativeResidentSnapshot {
    pub fn device(&self) -> DeviceHandle {
        self.device
    }
    pub fn packed_bytes(&self) -> u64 {
        self.packed_bytes
    }
    pub fn retained_host_bytes(&self) -> u64 {
        (self.packed.capacity() + self.radii.capacity() * 4) as u64
    }
}

/// Transfer / sync evidence for cold vs warm resident steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeResidentTransferStats {
    pub uploads: u64,
    pub upload_bytes: u64,
    pub readbacks: u64,
    pub readback_bytes: u64,
    pub submits: u64,
    pub waits: u64,
    /// Full pack uploads (bind / restore), not gradient patches.
    pub full_state_uploads: u64,
    /// Gradient-lane patch uploads between resident updates.
    pub gradient_uploads: u64,
}

/// Result of one resident GPU update (no automatic host publication).
#[derive(Clone, Copy, Debug)]
pub struct NativeResidentStepReport {
    pub bounds: NativeUpdateBounds,
    pub continuable: bool,
    pub wrote_device_state: bool,
    pub wall_ms: f64,
    pub stats: NativeResidentTransferStats,
}

/// GPU-owned packed optimizer state. Drop releases both ping-pong buffers.
pub struct NativeResidentLoop {
    device: DeviceHandle,
    context_id: ContextId,
    generation: ContextGeneration,
    identity: NativeModelIdentity,
    model_generation: u64,
    capacity: usize,
    count: usize,
    row_floats: usize,
    sh_color_floats: usize,
    allocated_color_extent_valid: bool,
    bounds: NativeUpdateBounds,
    packed_bytes: u64,
    /// Ping-pong slots; `current` indexes the buffer holding the latest GPU state.
    slots: [BufferHandle; 2],
    current: usize,
    radii: Vec<f32>,
    continuable: bool,
    /// True after a successful dispatch has mutated device state this generation.
    device_state_dirty: bool,
    stats: NativeResidentTransferStats,
    cold_bind_ms: Option<f64>,
}

impl NativeResidentLoop {
    pub fn contract() -> &'static str {
        NATIVE_RESIDENT_LOOP_CONTRACT
    }

    pub fn device(&self) -> DeviceHandle {
        self.device
    }

    pub fn continuable(&self) -> bool {
        self.continuable
    }

    pub fn device_state_dirty(&self) -> bool {
        self.device_state_dirty
    }

    pub fn transfer_stats(&self) -> NativeResidentTransferStats {
        self.stats
    }

    pub fn cold_bind_ms(&self) -> Option<f64> {
        self.cold_bind_ms
    }

    pub fn packed_bytes(&self) -> u64 {
        self.packed_bytes
    }

    /// Capture before producing gradients from the current device model.
    /// Updates, restores and publication invalidate previously captured values.
    pub fn device_model_generation(&self) -> u64 {
        self.model_generation
    }

    /// GPU budget for two state slots, one full-size staging buffer and overhead.
    pub fn resident_gpu_peak_bytes(model: &ReferenceSplatModel) -> Result<u64, DomainError> {
        let b = NativeUpdateBounds::for_model(model)?;
        b.packed_bytes
            .checked_mul(3)
            .and_then(|v| v.checked_add(128 + 4096))
            .ok_or_else(|| error("resident GPU peak overflow"))
    }

    fn ensure_device(&self, ctx: &mut GpuContext) -> Result<(), DomainError> {
        ctx.poll_host_lost();
        let live = ctx.device_handle()?;
        if live.context_id() != self.context_id || live.generation() != self.generation {
            return Err(err(
                ErrorCode::DeviceLost,
                "device",
                "resident loop device handle is stale or cross-context",
            ));
        }
        if !self.continuable {
            return Err(err(
                ErrorCode::InvalidState,
                "continuable",
                "resident loop is non-continuable; restore from snapshot before retry",
            ));
        }
        Ok(())
    }

    fn mark_noncontinuable(&mut self) {
        self.continuable = false;
    }

    /// Bind host model/optimizer/gradients into two resident ping-pong buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bind(
        ctx: &mut GpuContext,
        optimizer: &NativeFp32Optimizer,
        model: &ReferenceSplatModel,
        grad: &NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        let bounds = optimizer.preflight(model, grad, radii, config, budget, cancel)?;
        let gpu_peak = Self::resident_gpu_peak_bytes(model)?;
        if bounds.host_peak_bytes > budget.max_host_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "budget",
                "resident bind exceeds host budget",
            ));
        }
        ctx.poll_host_lost();
        let device = ctx.device_handle()?;
        if !ctx.backend_is_host() {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "backend",
                "resident loop requires real GPU execution",
            ));
        }
        let pending = ctx.pending_resource_counts();
        if pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0
        {
            return Err(err(
                ErrorCode::InvalidState,
                "queue",
                "resident bind requires empty unsubmitted queue",
            ));
        }
        let account = ctx.resource_accounting();
        if account.current_bytes.checked_add(gpu_peak).is_none_or(|v| {
            v > budget.max_gpu_bytes || account.budget_limit.is_some_and(|limit| v > limit)
        }) {
            return Err(err(
                ErrorCode::AllocationFailed,
                "budget",
                "resident bind exceeds GPU budget",
            ));
        }
        let limits = ctx.report().expect("live report").device_limits;
        let cap = u32::try_from(model.layout().capacity())
            .map_err(|_| error("resident capacity exceeds u32"))?;
        if bounds.packed_bytes > limits.max_storage_buffer_binding_size
            || bounds.packed_bytes > limits.max_buffer_size
            || cap.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return Err(error("resident bind exceeds device launch/buffer limits"));
        }
        let packed = optimizer.pack(model, grad, radii, cancel)?;
        let packed_bytes = bounds.packed_bytes;
        if packed.len() as u64 != packed_bytes {
            return Err(error("resident pack length mismatch"));
        }
        let t0 = Instant::now();
        let result = (|| {
            let a = ctx.create_buffer(BufferDesc {
                label: label("buffer", "resident-state-a"),
                size: packed_bytes,
                usage: BufferUsage::STORAGE_COPY,
            })?;
            let b = ctx.create_buffer(BufferDesc {
                label: label("buffer", "resident-state-b"),
                size: packed_bytes,
                usage: BufferUsage::STORAGE_COPY,
            })?;
            ctx.upload_buffer(&a, 0, &packed)?;
            let submission = ctx.submit()?;
            ctx.wait(submission, Some(Duration::from_secs(30)))?;
            Ok((a, b))
        })();
        let (slot_a, slot_b) = match result {
            Ok(v) => v,
            Err(e) => {
                ctx.abandon_unsubmitted_pending();
                return Err(e);
            }
        };
        let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
        let identity = model_identity(model, cancel)?;
        Ok(Self {
            device,
            context_id: device.context_id(),
            generation: device.generation(),
            identity,
            model_generation: NEXT_MODEL_GENERATION.fetch_add(1, Ordering::Relaxed),
            capacity: model.layout().capacity(),
            count: model.layout().count(),
            row_floats: 14 + model.layout().basis().row_floats(),
            sh_color_floats: 3 * model.layout().basis().sh_cells(),
            allocated_color_extent_valid: NativeFp32UpdateConfig {
                color_trust: false,
                plain_color_extent: NativePlainColorExtent::AllocatedRows,
                ..config
            }
            .validate_color_extent(model)
            .is_ok(),
            bounds,
            packed_bytes,
            slots: [slot_a, slot_b],
            current: 0,
            radii: radii.to_vec(),
            continuable: true,
            device_state_dirty: false,
            stats: NativeResidentTransferStats {
                uploads: 1,
                upload_bytes: packed_bytes,
                readbacks: 0,
                readback_bytes: 0,
                submits: 1,
                waits: 1,
                full_state_uploads: 1,
                gradient_uploads: 0,
            },
            cold_bind_ms: Some(cold_ms),
        })
    }

    /// Patch only gradient lanes into the current resident buffer. Moments stay on GPU.
    pub fn write_gradients(
        &mut self,
        ctx: &mut GpuContext,
        optimizer: &NativeFp32Optimizer,
        model: &ReferenceSplatModel,
        grad: &NativeModelGradients,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.ensure_device(ctx)?;
        cancel.check()?;
        if model_identity(model, cancel)? != self.identity {
            return Err(err(
                ErrorCode::InvalidState,
                "identity",
                "resident gradient write model identity mismatch",
            ));
        }
        if grad.model_identity() != self.identity {
            return Err(err(
                ErrorCode::InvalidState,
                "grad",
                "resident gradient belongs to another model snapshot",
            ));
        }
        // Rebuild pack for gradient bytes only; moments/params stay on device.
        let packed = optimizer.pack(model, grad, &self.radii, cancel)?;
        let d = self.row_floats;
        let words = 4 * d + 4;
        let current = self.slots[self.current].clone();
        for i in 0..self.capacity {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let base = i * words * 4;
            let grad_off = base + d * 4;
            let row = &packed[grad_off..grad_off + d * 4];
            let offset = (i * words * 4 + d * 4) as u64;
            ctx.upload_buffer(&current, offset, row)?;
            self.stats.uploads += 1;
            self.stats.upload_bytes += row.len() as u64;
        }
        self.stats.gradient_uploads += 1;
        Ok(())
    }

    /// Dispatch `native-update` from the current slot into the alternate slot and swap.
    /// On success the new GPU state is authoritative; host model is unchanged until publish.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        ctx: &mut GpuContext,
        optimizer: &NativeFp32Optimizer,
        model: &ReferenceSplatModel,
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<NativeResidentStepReport, DomainError> {
        self.ensure_device(ctx)?;
        cancel.check()?;
        config.validate()?;
        config.validate_color_extent(model)?;
        if model_identity(model, cancel)? != self.identity {
            return Err(err(
                ErrorCode::InvalidState,
                "identity",
                "resident update model identity mismatch",
            ));
        }
        let bounds = NativeUpdateBounds::for_model(model)?;
        if bounds.packed_bytes != self.packed_bytes {
            return Err(error("resident packed_bytes drift"));
        }
        let _ = optimizer; // bind/write already established identity
        self.update_packed(ctx, None, bounds, config, budget, cancel)
    }

    /// Update with GPU-produced, finite FP32 data gradients in active-row order.
    /// Each row contains mean XYZ, quaternion WXYZ, log-scale XYZ, opacity
    /// logit, DC RGB, then the model's SH/SB row. The dense data starts at byte
    /// zero of a storage buffer. Inactive gradient lanes are cleared on device.
    /// The producer must submit its writes on this context before calling and
    /// pass the generation it captured for the model used to compute them.
    pub fn update_from_device_gradients(
        &mut self,
        ctx: &mut GpuContext,
        model_generation: u64,
        gradients: &BufferHandle,
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<NativeResidentStepReport, DomainError> {
        self.ensure_device(ctx)?;
        cancel.check()?;
        if model_generation != self.model_generation {
            return Err(err(
                ErrorCode::InvalidState,
                "generation",
                "resident gradients belong to a different model generation",
            ));
        }
        if gradients.context_id() != self.context_id || gradients.generation() != self.generation {
            return Err(err(
                ErrorCode::DeviceLost,
                "gradients",
                "resident gradient buffer is stale or cross-context",
            ));
        }
        if self.slots.iter().any(|slot| slot.id() == gradients.id()) {
            return Err(error("resident gradient buffer aliases optimizer state"));
        }
        let pending = ctx.pending_resource_counts();
        if pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0
        {
            return Err(err(
                ErrorCode::InvalidState,
                "queue",
                "resident device gradient update requires empty unsubmitted queue",
            ));
        }
        config.validate()?;
        if !config.color_trust
            && config.plain_color_extent == NativePlainColorExtent::AllocatedRows
            && !self.allocated_color_extent_valid
        {
            return Err(error(
                "plain color allocated extent does not contain whole SB lobes",
            ));
        }
        self.update_packed(ctx, Some(gradients), self.bounds, config, budget, cancel)
    }

    fn update_packed(
        &mut self,
        ctx: &mut GpuContext,
        device_gradients: Option<&BufferHandle>,
        bounds: NativeUpdateBounds,
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<NativeResidentStepReport, DomainError> {
        let account = ctx.resource_accounting();
        let step_peak = if device_gradients.is_some() {
            128 + 2048
        } else {
            self.packed_bytes.saturating_add(128 + 2048)
        };
        if account
            .current_bytes
            .checked_add(step_peak)
            .is_none_or(|v| {
                v > budget.max_gpu_bytes || account.budget_limit.is_some_and(|limit| v > limit)
            })
        {
            return Err(err(
                ErrorCode::AllocationFailed,
                "budget",
                "resident update exceeds GPU budget",
            ));
        }
        let t0 = Instant::now();
        let input = self.slots[self.current].clone();
        let output_idx = 1 - self.current;
        let output = self.slots[output_idx].clone();
        let mut wrote = false;
        let result = (|| {
            cancel.check()?;
            let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
                source: WGSL.to_owned(),
                entry_point: "native_update".to_owned(),
                spec: SpecConstants::empty(),
                bind_layout_version: 1,
                label: label("pipeline", "native-update-resident"),
            })?;
            let params = ctx.create_buffer(BufferDesc {
                label: label("buffer", "resident-update-params"),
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
                | u32::from(config.plain_color_extent == NativePlainColorExtent::AllocatedRows)
                    << 6;
            let cap = self.capacity as u32;
            for (i, v) in [
                self.count as u32,
                cap,
                self.row_floats as u32,
                self.sh_color_floats as u32,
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
            self.stats.uploads += 1;
            self.stats.upload_bytes += 128;
            cancel.check()?;
            if let Some(gradients) = device_gradients {
                let patch = ctx.obtain_compute_pipeline(ComputePipelineDesc {
                    source: GRADIENT_PATCH_WGSL.to_owned(),
                    entry_point: "native_update".to_owned(),
                    spec: SpecConstants::single("RESIDENT_GRADIENT_PATCH", 1),
                    bind_layout_version: 1,
                    label: label("pipeline", "native-update-resident-gradient-patch"),
                })?;
                ctx.dispatch_native_update(
                    &patch,
                    &params,
                    gradients,
                    &input,
                    (self.count * self.row_floats * 4) as u64,
                    self.packed_bytes,
                    cap,
                )?;
            }
            cancel.check()?;
            ctx.dispatch_native_update(
                &pipeline,
                &params,
                &input,
                &output,
                self.packed_bytes,
                self.packed_bytes,
                cap,
            )?;
            wrote = true;
            let submission = ctx.submit()?;
            self.stats.submits += 1;
            ctx.wait(submission, Some(Duration::from_secs(30)))?;
            self.stats.waits += 1;
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.current = output_idx;
                self.model_generation = NEXT_MODEL_GENERATION.fetch_add(1, Ordering::Relaxed);
                self.device_state_dirty = true;
                Ok(NativeResidentStepReport {
                    bounds,
                    continuable: true,
                    wrote_device_state: wrote,
                    wall_ms: t0.elapsed().as_secs_f64() * 1e3,
                    stats: self.stats,
                })
            }
            Err(e) => {
                ctx.abandon_unsubmitted_pending();
                if wrote {
                    // Ping-pong GPU write may have completed; cursor rollback is
                    // not enough — require full snapshot restore.
                    self.mark_noncontinuable();
                }
                Err(e)
            }
        }
    }

    /// Capture a host snapshot of the current GPU state for restore.
    pub fn snapshot(
        &mut self,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<NativeResidentSnapshot, DomainError> {
        self.ensure_device(ctx)?;
        cancel.check()?;
        let current = self.slots[self.current].clone();
        let ticket = ctx.readback_buffer(&current, 0, self.packed_bytes)?;
        let submission = ctx.submit()?;
        self.stats.submits += 1;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        self.stats.waits += 1;
        let packed = ctx.map_readback(&ticket)?;
        self.stats.readbacks += 1;
        self.stats.readback_bytes += packed.len() as u64;
        Ok(NativeResidentSnapshot {
            device: self.device,
            identity: self.identity,
            packed,
            radii: self.radii.clone(),
            packed_bytes: self.packed_bytes,
        })
    }

    /// Restore the initial current slot from a snapshot after a non-continuable fault.
    pub fn restore(
        &mut self,
        ctx: &mut GpuContext,
        snap: &NativeResidentSnapshot,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        ctx.poll_host_lost();
        let live = ctx.device_handle()?;
        if live.context_id() != self.context_id || live.generation() != self.generation {
            return Err(err(
                ErrorCode::DeviceLost,
                "device",
                "cannot restore resident loop on a different device generation",
            ));
        }
        if snap.device != self.device
            || snap.identity != self.identity
            || snap.packed_bytes != self.packed_bytes
            || snap.packed.len() as u64 != self.packed_bytes
        {
            return Err(err(
                ErrorCode::InvalidState,
                "snapshot",
                "resident snapshot identity/layout mismatch",
            ));
        }
        cancel.check()?;
        let result = (|| {
            ctx.upload_buffer(&self.slots[0], 0, &snap.packed)?;
            self.stats.uploads += 1;
            self.stats.upload_bytes += self.packed_bytes;
            self.stats.full_state_uploads += 1;
            let submission = ctx.submit()?;
            self.stats.submits += 1;
            ctx.wait(submission, Some(Duration::from_secs(30)))?;
            self.stats.waits += 1;
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.current = 0;
                self.model_generation = NEXT_MODEL_GENERATION.fetch_add(1, Ordering::Relaxed);
                self.radii = snap.radii.clone();
                self.continuable = true;
                self.device_state_dirty = false;
                Ok(())
            }
            Err(e) => {
                ctx.abandon_unsubmitted_pending();
                self.mark_noncontinuable();
                Err(e)
            }
        }
    }

    /// Explicit end-of-run (or verification) publication onto host model/optimizer.
    pub fn publish_to_host(
        &mut self,
        ctx: &mut GpuContext,
        optimizer: &mut NativeFp32Optimizer,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        config: NativeFp32UpdateConfig,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.ensure_device(ctx)?;
        cancel.check()?;
        let snap = self.snapshot(ctx, cancel)?;
        optimizer.commit_resident(model, grad, &snap.packed, &snap.radii, config, cancel)?;
        self.model_generation = NEXT_MODEL_GENERATION.fetch_add(1, Ordering::Relaxed);
        self.device_state_dirty = false;
        Ok(())
    }
}

/// One resident GPU update followed by host publication, for 1-step numerical gates.
#[allow(clippy::too_many_arguments)]
pub fn resident_update_publish(
    ctx: &mut GpuContext,
    optimizer: &mut NativeFp32Optimizer,
    model: &mut ReferenceSplatModel,
    grad: &mut NativeModelGradients,
    radii: &[f32],
    config: NativeFp32UpdateConfig,
    budget: NativeUpdateBudget,
    cancel: &CancelToken,
) -> Result<(NativeResidentStepReport, NativeResidentTransferStats), DomainError> {
    let mut loop_ =
        NativeResidentLoop::bind(ctx, optimizer, model, grad, radii, config, budget, cancel)?;
    let report = loop_.update(ctx, optimizer, model, config, budget, cancel)?;
    loop_.publish_to_host(ctx, optimizer, model, grad, config, cancel)?;
    let stats = loop_.transfer_stats();
    Ok((report, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contract_label_stable() {
        assert_eq!(NativeResidentLoop::contract(), "native-resident-loop-v1");
    }
}
