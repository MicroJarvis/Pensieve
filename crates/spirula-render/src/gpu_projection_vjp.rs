//! Real GPU parameter VJP; no CPU gradient fill or implicit device fallback.
use crate::compositing::pack_f32;
use crate::{
    PARAMETER_VJP_CONTRACT_VERSION, ParameterGradient, ParameterVjpOutput, ProjectionVjpOptions,
    RasterVjpOutput, RenderRequest,
};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, mat3_row_major};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel,
    SpecConstants,
};
use std::time::{Duration, Instant};

const WGSL: &str = include_str!("../shaders/projection-vjp.wgsl");

fn error(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("GPU parameter VJP error")
        .with_context(ContextKey::Field, field)
        .expect("GPU parameter VJP field")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuProjectionVjpOptions {
    pub projection: ProjectionVjpOptions,
    pub max_gpu_bytes: u64,
}

impl Default for GpuProjectionVjpOptions {
    fn default() -> Self {
        Self {
            projection: ProjectionVjpOptions::default(),
            max_gpu_bytes: 256 << 20,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProjectionVjpMetrics {
    pub adapter: String,
    pub accounted_peak_bound_bytes: u64,
    pub host_peak_bound_bytes: u64,
    pub dispatch_count: u32,
    pub encode_ns: u128,
    pub sync_ns: u128,
}

pub struct GpuProjectionVjp;

impl GpuProjectionVjp {
    pub fn run(
        ctx: &mut GpuContext,
        request: &RenderRequest,
        raster: &RasterVjpOutput,
        options: GpuProjectionVjpOptions,
    ) -> Result<(ParameterVjpOutput, ProjectionVjpMetrics), DomainError> {
        Self::run_cancellable(ctx, request, raster, options, &CancelToken::new())
    }

    pub fn run_cancellable(
        ctx: &mut GpuContext,
        request: &RenderRequest,
        raster: &RasterVjpOutput,
        options: GpuProjectionVjpOptions,
        cancel: &CancelToken,
    ) -> Result<(ParameterVjpOutput, ProjectionVjpMetrics), DomainError> {
        let (retained, _) =
            crate::projection_vjp::preflight(request, raster, options.projection, cancel)?;
        ctx.poll_host_lost();
        ctx.device_handle()?;
        if !ctx.backend_is_host() {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "gpu_context",
                "parameter VJP requires real GPU",
            ));
        }
        let pending = ctx.pending_resource_counts();
        if pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "pending_queue",
                "parameter VJP requires an empty unsubmitted queue",
            ));
        }
        let n = u32::try_from(request.scene.len()).map_err(|_| {
            error(
                ErrorCode::ValueOutOfRange,
                "sources",
                "source count exceeds u32",
            )
        })?;
        let (input_bytes, output_bytes, host_peak, gpu_peak) = gpu_projection_byte_bounds(n)?;
        if host_peak > options.projection.max_host_bytes {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "GPU parameter VJP host peak exceeds budget",
            ));
        }
        let current = ctx.resource_accounting();
        if gpu_peak > options.max_gpu_bytes
            || current
                .current_bytes
                .checked_add(gpu_peak)
                .is_none_or(|v| current.budget_limit.is_some_and(|b| v > b))
        {
            return Err(error(
                ErrorCode::AllocationFailed,
                "gpu_bytes",
                "GPU parameter VJP exceeds operation/context budget",
            ));
        }
        let report = ctx.report().expect("live report");
        let limits = report.device_limits;
        if input_bytes > limits.max_storage_buffer_binding_size
            || output_bytes > limits.max_storage_buffer_binding_size
            || n.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return Err(error(
                ErrorCode::NoAdapter,
                "gpu_limits",
                "GPU parameter VJP storage/dispatch exceeds device limits",
            ));
        }
        let adapter = format!("{:?}/{}", report.backend, report.adapter.identity.name);
        let input_data = pack(request, raster, input_bytes as usize, cancel)?;
        cancel.check()?;
        let result = execute(
            ctx,
            &input_data,
            n,
            output_bytes,
            retained,
            host_peak,
            gpu_peak,
            adapter,
            cancel,
        );
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }
}

pub(crate) fn gpu_projection_byte_bounds(n: u32) -> Result<(u64, u64, u64, u64), DomainError> {
    let retained = u64::from(n) * std::mem::size_of::<ParameterGradient>() as u64 + 256;
    let input_bytes = 128u64
        .checked_mul(u64::from(n))
        .and_then(|v| v.checked_add(128))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "input size overflow",
            )
        })?;
    let output_bytes = 64 * u64::from(n);
    let gpu_peak = input_bytes
        .checked_mul(2)
        .and_then(|v| v.checked_add(2 * output_bytes + 4096))
        .ok_or_else(|| error(ErrorCode::ValueOutOfRange, "gpu_bytes", "GPU peak overflow"))?;
    let host_peak = input_bytes
        .checked_mul(2)
        .and_then(|v| v.checked_add(output_bytes))
        .and_then(|v| v.checked_add(retained + 4096 + 2 * WGSL.len() as u64))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "host peak overflow",
            )
        })?;
    Ok((input_bytes, output_bytes, host_peak, gpu_peak))
}

fn pack(
    request: &RenderRequest,
    raster: &RasterVjpOutput,
    bytes: usize,
    cancel: &CancelToken,
) -> Result<Vec<u8>, DomainError> {
    let mut data = Vec::with_capacity(bytes);
    let mut header = [0u32; 32];
    header[0] = request.camera.width();
    header[1] = request.camera.height();
    header[2] = request.scene.len() as u32;
    header[3] = 0; // Reserved; all projection paths include normalization VJP.
    for (i, value) in request.camera.intrinsics().into_iter().enumerate() {
        header[4 + i] = pack_f32(value)?;
    }
    for (i, value) in mat3_row_major(&request.camera.pose().rotation().transpose())
        .into_iter()
        .enumerate()
    {
        header[8 + i] = pack_f32(value)?;
    }
    for (i, value) in request
        .camera
        .pose()
        .translation()
        .iter()
        .copied()
        .enumerate()
    {
        header[20 + i] = pack_f32(value)?;
    }
    for word in header {
        data.extend_from_slice(&word.to_le_bytes());
    }
    for (index, (splat, g)) in request
        .scene
        .splats()
        .iter()
        .zip(&raster.gradients)
        .enumerate()
    {
        cancel.check()?;
        // Scale activation and quaternion must be representable before any GPU
        // allocations. Overflow inside the kernel remains a typed status error.
        for scale in splat.scales().iter() {
            pack_f32(*scale)?;
        }
        let rotation = splat.rotation();
        if !rotation.coords.iter().all(|v| v.is_finite())
            || (!request.native_storage() && (rotation.norm_squared() - 1.0).abs() > 1e-9)
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "rotation",
                "GPU VJP requires a finite unit quaternion",
            ));
        }
        let mut words = [0u32; 32];
        for i in 0..3 {
            words[i] = pack_f32(splat.mean()[i])?;
            words[8 + i] = pack_f32(splat.scale_log()[i])?;
            words[12 + i] = pack_f32(splat.dc()[i])?;
            words[16 + i] = pack_f32(g.color[i])?;
            words[22 + i] = pack_f32(g.covariance[i])?;
        }
        for (i, value) in request.quaternion(index).into_iter().enumerate() {
            words[4 + i] = pack_f32(value)?;
        }
        words[11] = pack_f32(splat.opacity_logit())?;
        words[19] = pack_f32(g.opacity)?;
        words[20] = pack_f32(g.pixel[0])?;
        words[21] = pack_f32(g.pixel[1])?;
        words[25] = pack_f32(g.ray_depth)?;
        for word in words {
            data.extend_from_slice(&word.to_le_bytes());
        }
    }
    debug_assert_eq!(data.len(), bytes);
    Ok(data)
}

fn buffer(
    ctx: &mut GpuContext,
    name: &str,
    size: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_buffer(BufferDesc {
        label: ResourceLabel::parse(&format!("spirula:render:buffer:{name}")).expect("VJP label"),
        size,
        usage,
    })
}

#[allow(clippy::too_many_arguments)]
fn execute(
    ctx: &mut GpuContext,
    input_data: &[u8],
    n: u32,
    output_bytes: u64,
    retained: u64,
    host_peak: u64,
    gpu_peak: u64,
    adapter: String,
    cancel: &CancelToken,
) -> Result<(ParameterVjpOutput, ProjectionVjpMetrics), DomainError> {
    let start = Instant::now();
    let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
        source: WGSL.to_owned(),
        entry_point: "parameter_vjp".to_owned(),
        spec: SpecConstants::empty(),
        bind_layout_version: 1,
        label: ResourceLabel::parse("spirula:render:pipeline:projection-vjp").expect("VJP label"),
    })?;
    let params = buffer(ctx, "parameter-vjp-params", 16, BufferUsage::UNIFORM_UPLOAD)?;
    let mut params_data = [0u8; 16];
    params_data[..4].copy_from_slice(&n.to_le_bytes());
    ctx.upload_buffer(&params, 0, &params_data)?;
    let input = buffer(
        ctx,
        "parameter-vjp-input",
        input_data.len() as u64,
        BufferUsage::STORAGE_COPY,
    )?;
    ctx.upload_buffer(&input, 0, input_data)?;
    let output = buffer(
        ctx,
        "parameter-vjp-output",
        output_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    cancel.check()?;
    ctx.dispatch_projection_vjp(
        &pipeline,
        &params,
        &input,
        &output,
        input_data.len() as u64,
        output_bytes,
        n,
    )?;
    let ticket = ctx.readback_buffer(&output, 0, output_bytes)?;
    let encode_ns = start.elapsed().as_nanos();
    let sync = Instant::now();
    let submission = ctx.submit()?;
    ctx.wait(submission, Some(Duration::from_secs(30)))?;
    let bytes = ctx.map_readback(&ticket)?;
    let sync_ns = sync.elapsed().as_nanos();
    cancel.check()?;
    let mut gradients = Vec::with_capacity(n as usize);
    if bytes.len() != output_bytes as usize {
        return Err(error(
            ErrorCode::InvalidArgument,
            "readback",
            "parameter VJP byte length mismatch",
        ));
    }
    for (index, record) in bytes.as_chunks::<64>().0.iter().enumerate() {
        cancel.check()?;
        let mut values = [0.0_f64; 16];
        for (slot, chunk) in record.as_chunks::<4>().0.iter().enumerate() {
            let word = u32::from_le_bytes(*chunk);
            if slot == 15 && word != 0 {
                return Err(error(
                    ErrorCode::ValueOutOfRange,
                    "gpu_parameter_vjp",
                    "shader reported invalid parameter gradient",
                ));
            }
            values[slot] = f64::from(f32::from_bits(word));
        }
        gradients.push(ParameterGradient {
            source_index: index as u32,
            mean: [values[0], values[1], values[2]],
            rotation_wxyz: [values[4], values[5], values[6], values[7]],
            scale_log: [values[8], values[9], values[10]],
            opacity_logit: values[11],
            dc: [values[12], values[13], values[14]],
        });
    }
    let output = ParameterVjpOutput {
        contract_version: PARAMETER_VJP_CONTRACT_VERSION,
        gradients,
        retained_host_bytes: retained,
        host_peak_bound_bytes: host_peak,
    };
    output.validate(n as usize)?;
    Ok((
        output,
        ProjectionVjpMetrics {
            adapter,
            accounted_peak_bound_bytes: gpu_peak,
            host_peak_bound_bytes: host_peak,
            dispatch_count: 1,
            encode_ns,
            sync_ns,
        },
    ))
}
