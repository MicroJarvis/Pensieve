//! P4-F10 GPU raster VJP with portable u32 compare/exchange accumulation.
use crate::compositing::{collect_scene_sh0_colors, pack_f32};
use crate::{
    GpuProjectionVjp, GpuProjectionVjpOptions, ParameterVjpOutput, PixelGradient,
    ProjectionVjpOptions, RASTER_VJP_CONTRACT_VERSION, RasterVjpOutput, RenderRequest,
    SourceGradient, TrainingForwardState,
};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel,
    SpecConstants,
};
use std::mem::size_of;
use std::time::{Duration, Instant};

const WGSL: &str = include_str!("../shaders/raster-vjp.wgsl");
pub const GPU_GRADIENT_STRATEGY: &str = "u32-cas-f32-v1";

fn error(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("GPU raster VJP error")
        .with_context(ContextKey::Field, field)
        .expect("GPU raster VJP field")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuRasterVjpOptions {
    pub max_host_bytes: u64,
    pub max_gpu_bytes: u64,
    /// Upper bound for the forward candidate visits; backward visits at most
    /// the same number again. Includes pixels removed by early-out/cutoff.
    pub max_candidate_visits: u64,
}

impl Default for GpuRasterVjpOptions {
    fn default() -> Self {
        Self {
            max_host_bytes: 512 << 20,
            max_gpu_bytes: 512 << 20,
            max_candidate_visits: 100_000_000,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefinementStat {
    pub source_index: u32,
    /// Sum of absolute per-pixel screen gradients (before cancellation across pixels).
    pub screen_gradient_abs: [f64; 2],
    pub contributing_pixels: u32,
    pub max_visibility: f64,
}

#[derive(Clone, Debug)]
pub struct GpuRasterVjpOutput {
    pub raster: RasterVjpOutput,
    pub refinement: Vec<RefinementStat>,
}

impl GpuRasterVjpOutput {
    pub fn retained_host_bytes(&self) -> u64 {
        self.raster.retained_host_bytes
            + (self.refinement.capacity() * size_of::<RefinementStat>()) as u64
            + 256
    }

    pub fn validate(&self, full_splat_count: usize) -> Result<(), DomainError> {
        self.raster.validate(full_splat_count)?;
        if self.refinement.len() != full_splat_count
            || self.raster.host_peak_bound_bytes < self.retained_host_bytes()
            || self.raster.early_out_pixels > self.raster.processed_pixels
            || self.refinement.iter().try_fold(0u64, |total, stat| {
                total.checked_add(u64::from(stat.contributing_pixels))
            }) != Some(self.raster.processed_layers)
            || self.refinement.iter().enumerate().any(|(i, s)| {
                s.source_index as usize != i
                    || u64::from(s.contributing_pixels) > self.raster.processed_pixels
                    || s.screen_gradient_abs
                        .iter()
                        .any(|v| !v.is_finite() || *v < 0.0)
                    || !s.max_visibility.is_finite()
                    || !(0.0..=1.0001).contains(&s.max_visibility)
                    || (s.contributing_pixels == 0
                        && (s.max_visibility != 0.0 || s.screen_gradient_abs != [0.0; 2]))
            })
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "refinement",
                "invalid full-source refinement statistics",
            ));
        }
        for (stat, gradient) in self.refinement.iter().zip(&self.raster.gradients) {
            if stat.contributing_pixels == 0
                && gradient
                    .color
                    .iter()
                    .chain(&gradient.pixel)
                    .chain(&gradient.covariance)
                    .copied()
                    .chain([gradient.opacity, gradient.ray_depth])
                    .any(|v| v != 0.0)
            {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "gradient",
                    "source without pixel contributions must have zero gradient",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct RasterVjpMetrics {
    pub adapter: String,
    pub strategy: &'static str,
    pub host_peak_bound_bytes: u64,
    pub accounted_peak_bound_bytes: u64,
    pub candidate_visit_bound: u64,
    pub max_cas_retries: u32,
    pub dispatch_count: u32,
    pub encode_ns: u128,
    pub sync_ns: u128,
}

pub(crate) struct RasterByteBounds {
    pub input: u64,
    pub output: u64,
    pub retained: u64,
    pub host_peak: u64,
    pub gpu_peak: u64,
}

pub(crate) fn raster_byte_bounds(
    n: u64,
    pairs: u64,
    tiles: u64,
    m: u64,
) -> Result<RasterByteBounds, DomainError> {
    let input_bytes = n
        .checked_mul(64)
        .and_then(|v| v.checked_add(pairs.checked_mul(16)?))
        .and_then(|v| v.checked_add(tiles.checked_mul(8)?))
        .and_then(|v| v.checked_add(m.checked_mul(32)?))
        .and_then(|v| v.checked_add(64))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "raster input size overflow",
            )
        })?;
    let output_bytes = n
        .checked_add(1)
        .and_then(|v| v.checked_mul(64))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "gpu_bytes",
                "raster output overflow",
            )
        })?;
    let retained = n
        .checked_mul((size_of::<SourceGradient>() + size_of::<RefinementStat>()) as u64)
        .and_then(|v| v.checked_add(512))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "raster retained overflow",
            )
        })?;
    let host_peak = input_bytes
        .checked_mul(2)
        .and_then(|v| v.checked_add(output_bytes))
        .and_then(|v| v.checked_add(retained))
        .and_then(|v| v.checked_add(pairs))
        .and_then(|v| v.checked_add(n.checked_mul(24)?))
        .and_then(|v| v.checked_add(4096 + 2 * WGSL.len() as u64))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "raster host peak overflow",
            )
        })?;
    let gpu_peak = input_bytes
        .checked_mul(2)
        .and_then(|v| v.checked_add(2 * output_bytes + 4096))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "gpu_bytes",
                "raster GPU peak overflow",
            )
        })?;
    Ok(RasterByteBounds {
        input: input_bytes,
        output: output_bytes,
        retained,
        host_peak,
        gpu_peak,
    })
}

pub struct GpuRasterVjp;

impl GpuRasterVjp {
    pub fn run(
        ctx: &mut GpuContext,
        request: &RenderRequest,
        state: &TrainingForwardState,
        pixel_gradients: &[PixelGradient],
        options: GpuRasterVjpOptions,
    ) -> Result<(GpuRasterVjpOutput, RasterVjpMetrics), DomainError> {
        Self::run_cancellable(
            ctx,
            request,
            state,
            pixel_gradients,
            options,
            &CancelToken::new(),
        )
    }

    pub fn run_cancellable(
        ctx: &mut GpuContext,
        request: &RenderRequest,
        state: &TrainingForwardState,
        pixel_gradients: &[PixelGradient],
        options: GpuRasterVjpOptions,
        cancel: &CancelToken,
    ) -> Result<(GpuRasterVjpOutput, RasterVjpMetrics), DomainError> {
        cancel.check()?;
        request.validate()?;
        let (Some(bins), Some(sorted)) = (&state.bins, &state.sorted) else {
            return Err(error(
                ErrorCode::InvalidArgument,
                "state",
                "GPU raster VJP requires saved intermediates",
            ));
        };
        let n = request.scene.len() as u64;
        let m = u64::from(request.camera.width()) * u64::from(request.camera.height());
        let pairs = sorted.pairs.len() as u64;
        let tiles = sorted.tile_ranges.len() as u64;
        let visits = pairs
            .checked_mul(u64::from(sorted.tile_size))
            .and_then(|v| v.checked_mul(u64::from(sorted.tile_size)))
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "candidate_visits",
                    "candidate visit overflow",
                )
            })?;
        if visits > options.max_candidate_visits
            || visits > u64::from(u32::MAX)
            || m > u64::from(u32::MAX)
            || pixel_gradients.len() as u64 != m
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "candidate_visits",
                "GPU raster dimensions, pixel gradients or visit budget exceeded",
            ));
        }
        let bounds = raster_byte_bounds(n, pairs, tiles, m)?;
        let RasterByteBounds {
            input: input_bytes,
            output: output_bytes,
            retained: _,
            host_peak,
            gpu_peak,
        } = bounds;
        if host_peak > options.max_host_bytes {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "raster VJP host budget exceeded",
            ));
        }
        // Validation allocates only the bounded saved sort's pair bitmap.
        state.validate_for_request(request)?;
        for gradient in pixel_gradients {
            gradient.validate()?;
        }
        ctx.poll_host_lost();
        ctx.device_handle()?;
        if !ctx.backend_is_host() {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "gpu_context",
                "raster VJP requires real GPU",
            ));
        }
        let pending = ctx.pending_resource_counts();
        if pending.commands != 0
            || pending.buffers != 0
            || pending.stagings != 0
            || pending.textures != 0
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "pending_queue",
                "raster VJP requires empty unsubmitted queue",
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
                "raster VJP operation/context budget exceeded",
            ));
        }
        let report = ctx.report().expect("live context");
        let limits = report.device_limits;
        if input_bytes > limits.max_storage_buffer_binding_size
            || output_bytes > limits.max_storage_buffer_binding_size
            || m.div_ceil(64) > u64::from(limits.max_compute_workgroups_per_dimension)
            || (n + 1).div_ceil(64) > u64::from(limits.max_compute_workgroups_per_dimension)
        {
            return Err(error(
                ErrorCode::NoAdapter,
                "gpu_limits",
                "raster VJP storage/dispatch exceeds device limits",
            ));
        }
        let adapter = format!("{:?}/{}", report.backend, report.adapter.identity.name);
        let colors = collect_scene_sh0_colors(request)?;
        let mut words = crate::gpu_compositing::pack_input(
            bins,
            sorted,
            &colors,
            state.image.alpha_cutoff,
            state.image.early_out_transmittance,
            state.image.background.rgb(),
        )?;
        let pixel_offset = u32::try_from(words.len()).map_err(|_| {
            error(
                ErrorCode::ValueOutOfRange,
                "input",
                "raster pixel offset exceeds u32",
            )
        })?;
        // Reserve exact final capacity to keep the 2*input host bound valid.
        words.reserve_exact(pixel_gradients.len() * 8);
        words[12] = pixel_offset;
        for gradient in pixel_gradients {
            cancel.check()?;
            words.extend([
                pack_f32(gradient.rgb[0])?,
                pack_f32(gradient.rgb[1])?,
                pack_f32(gradient.rgb[2])?,
                pack_f32(gradient.alpha)?,
                pack_f32(gradient.expected_depth)?,
                0,
                0,
                0,
            ]);
        }
        let mut data = Vec::with_capacity(input_bytes as usize);
        for word in words {
            data.extend_from_slice(&word.to_le_bytes());
        }
        drop(colors);
        debug_assert_eq!(data.len() as u64, input_bytes);
        let metrics = RasterVjpMetrics {
            adapter,
            strategy: GPU_GRADIENT_STRATEGY,
            host_peak_bound_bytes: host_peak,
            accounted_peak_bound_bytes: gpu_peak,
            candidate_visit_bound: visits,
            max_cas_retries: 0,
            dispatch_count: 2,
            encode_ns: 0,
            sync_ns: 0,
        };
        let result = execute(
            ctx,
            request.scene.len() as u32,
            m as u32,
            pairs as u32,
            &data,
            output_bytes,
            metrics,
            cancel,
        );
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result.and_then(|(mut output, metrics)| {
            output.raster.width = request.camera.width();
            output.raster.height = request.camera.height();
            output.validate(request.scene.len())?;
            cancel.check()?;
            Ok((output, metrics))
        })
    }
}

fn buffer(
    ctx: &mut GpuContext,
    name: &str,
    bytes: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_buffer(BufferDesc {
        label: ResourceLabel::parse(&format!("spirula:render:buffer:{name}"))
            .expect("raster VJP label"),
        size: bytes,
        usage,
    })
}

#[allow(clippy::too_many_arguments)]
fn execute(
    ctx: &mut GpuContext,
    n: u32,
    m: u32,
    pairs: u32,
    data: &[u8],
    output_bytes: u64,
    mut metrics: RasterVjpMetrics,
    cancel: &CancelToken,
) -> Result<(GpuRasterVjpOutput, RasterVjpMetrics), DomainError> {
    let start = Instant::now();
    cancel.check()?;
    let mut pipelines = Vec::with_capacity(2);
    for entry in ["clear", "raster_vjp"] {
        pipelines.push(
            ctx.obtain_compute_pipeline(ComputePipelineDesc {
                source: WGSL.to_owned(),
                entry_point: entry.to_owned(),
                spec: SpecConstants::empty(),
                bind_layout_version: 1,
                label: ResourceLabel::parse(&format!(
                    "spirula:render:pipeline:raster-vjp-{}",
                    entry.replace('_', "-")
                ))
                .expect("raster VJP label"),
            })?,
        );
    }
    let params = buffer(ctx, "raster-vjp-params", 16, BufferUsage::UNIFORM_UPLOAD)?;
    let mut params_data = [0u8; 16];
    for (slot, value) in [m, n, pairs, 0].into_iter().enumerate() {
        params_data[slot * 4..slot * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    ctx.upload_buffer(&params, 0, &params_data)?;
    let input = buffer(
        ctx,
        "raster-vjp-input",
        data.len() as u64,
        BufferUsage::STORAGE_COPY,
    )?;
    ctx.upload_buffer(&input, 0, data)?;
    let output = buffer(
        ctx,
        "raster-vjp-output",
        output_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    ctx.dispatch_raster_vjp(
        &pipelines[0],
        &params,
        &input,
        &output,
        data.len() as u64,
        output_bytes,
        n + 1,
    )?;
    cancel.check()?;
    ctx.dispatch_raster_vjp(
        &pipelines[1],
        &params,
        &input,
        &output,
        data.len() as u64,
        output_bytes,
        m,
    )?;
    let ticket = ctx.readback_buffer(&output, 0, output_bytes)?;
    metrics.encode_ns = start.elapsed().as_nanos();
    let sync = Instant::now();
    let submission = ctx.submit()?;
    ctx.wait(submission, Some(Duration::from_secs(30)))?;
    let bytes = ctx.map_readback(&ticket)?;
    metrics.sync_ns = sync.elapsed().as_nanos();
    cancel.check()?;
    let result = decode(&bytes, n, m, metrics.host_peak_bound_bytes, cancel)?;
    let counters = &bytes[n as usize * 64..];
    metrics.max_cas_retries = u32::from_le_bytes(counters[16..20].try_into().expect("word"));
    Ok((result, metrics))
}

fn decode(
    bytes: &[u8],
    n: u32,
    m: u32,
    peak: u64,
    cancel: &CancelToken,
) -> Result<GpuRasterVjpOutput, DomainError> {
    cancel.check()?;
    if bytes.len() != (n as usize + 1) * 64 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "readback",
            "raster readback length mismatch",
        ));
    }
    let records = bytes.as_chunks::<64>().0;
    let decode_words = |record: &[u8; 64]| {
        let mut words = [0u32; 16];
        for (index, bytes) in record.as_chunks::<4>().0.iter().enumerate() {
            words[index] = u32::from_le_bytes(*bytes);
        }
        words
    };
    let global = decode_words(&records[n as usize]);
    if global[15] != 0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "gpu_raster_vjp",
            "shader reported non-finite gradient",
        ));
    }
    let mut gradients = Vec::with_capacity(n as usize);
    let mut refinement = Vec::with_capacity(n as usize);
    for (source, record) in records[..n as usize].iter().enumerate() {
        if source % 256 == 0 {
            cancel.check()?;
        }
        let words = decode_words(record);
        let values = words.map(|v| f64::from(f32::from_bits(v)));
        gradients.push(SourceGradient {
            source_index: source as u32,
            color: [values[0], values[1], values[2]],
            opacity: values[3],
            pixel: [values[4], values[5]],
            covariance: [values[6], values[7], values[8]],
            ray_depth: values[9],
        });
        if words[12] > m
            || values[10..12].iter().any(|v| !v.is_finite() || *v < 0.0)
            || !values[13].is_finite()
            || !(0.0..=1.0001).contains(&values[13])
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "refinement",
                "invalid GPU refinement statistics",
            ));
        }
        refinement.push(RefinementStat {
            source_index: source as u32,
            screen_gradient_abs: [values[10], values[11]],
            contributing_pixels: words[12],
            max_visibility: values[13],
        });
    }
    let raster = RasterVjpOutput {
        contract_version: RASTER_VJP_CONTRACT_VERSION,
        width: 0,
        height: 0,
        gradients,
        processed_pixels: u64::from(global[3]),
        processed_layers: u64::from(global[0]),
        cutoff_skipped_layers: u64::from(global[1]),
        early_out_pixels: u64::from(global[2]),
        retained_host_bytes: u64::from(n) * size_of::<SourceGradient>() as u64 + 256,
        host_peak_bound_bytes: peak,
    };
    cancel.check()?;
    Ok(GpuRasterVjpOutput { raster, refinement })
}

#[derive(Clone, Debug)]
pub struct GpuBackwardOutput {
    pub raster: GpuRasterVjpOutput,
    pub parameters: ParameterVjpOutput,
    pub raster_metrics: RasterVjpMetrics,
    pub parameter_metrics: crate::ProjectionVjpMetrics,
    pub host_peak_bound_bytes: u64,
    pub gpu_peak_bound_bytes: u64,
}

pub struct GpuBackward;
impl GpuBackward {
    pub fn run(
        ctx: &mut GpuContext,
        request: &RenderRequest,
        state: &TrainingForwardState,
        pixel_gradients: &[PixelGradient],
        options: GpuRasterVjpOptions,
        cancel: &CancelToken,
    ) -> Result<GpuBackwardOutput, DomainError> {
        cancel.check()?;
        request.validate()?;
        let n = u32::try_from(request.scene.len()).map_err(|_| {
            error(
                ErrorCode::ValueOutOfRange,
                "sources",
                "full source count exceeds u32",
            )
        })?;
        let (_, _, parameter_host, parameter_gpu) =
            crate::gpu_projection_vjp::gpu_projection_byte_bounds(n)?;
        let retained =
            u64::from(n) * (size_of::<SourceGradient>() + size_of::<RefinementStat>()) as u64 + 512;
        if retained + parameter_host > options.max_host_bytes {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "combined backward host budget exceeded before raster dispatch",
            ));
        }
        let current = ctx.resource_accounting();
        if parameter_gpu > options.max_gpu_bytes
            || current
                .current_bytes
                .checked_add(parameter_gpu)
                .is_none_or(|v| current.budget_limit.is_some_and(|b| v > b))
        {
            return Err(error(
                ErrorCode::AllocationFailed,
                "gpu_bytes",
                "combined backward parameter stage exceeds operation/context budget",
            ));
        }
        let (raster, raster_metrics) =
            GpuRasterVjp::run_cancellable(ctx, request, state, pixel_gradients, options, cancel)?;
        let retained = raster.retained_host_bytes();
        let (parameters, metrics) = GpuProjectionVjp::run_cancellable(
            ctx,
            request,
            &raster.raster,
            GpuProjectionVjpOptions {
                projection: ProjectionVjpOptions {
                    max_host_bytes: options.max_host_bytes.saturating_sub(retained),
                },
                max_gpu_bytes: options.max_gpu_bytes,
            },
            cancel,
        )?;
        Ok(GpuBackwardOutput {
            host_peak_bound_bytes: raster_metrics
                .host_peak_bound_bytes
                .max(retained + metrics.host_peak_bound_bytes),
            gpu_peak_bound_bytes: raster_metrics
                .accounted_peak_bound_bytes
                .max(metrics.accounted_peak_bound_bytes),
            raster,
            parameters,
            raster_metrics,
            parameter_metrics: metrics,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source() -> SourceGradient {
        SourceGradient {
            source_index: 0,
            color: [0.0; 3],
            opacity: 0.0,
            pixel: [0.0; 2],
            covariance: [0.0; 3],
            ray_depth: 0.0,
        }
    }

    fn valid_output() -> GpuRasterVjpOutput {
        GpuRasterVjpOutput {
            raster: RasterVjpOutput {
                contract_version: RASTER_VJP_CONTRACT_VERSION,
                width: 1,
                height: 1,
                gradients: vec![source()],
                processed_pixels: 1,
                processed_layers: 1,
                cutoff_skipped_layers: 0,
                early_out_pixels: 0,
                retained_host_bytes: size_of::<SourceGradient>() as u64 + 256,
                host_peak_bound_bytes: 4096,
            },
            refinement: vec![RefinementStat {
                source_index: 0,
                screen_gradient_abs: [0.0; 2],
                contributing_pixels: 1,
                max_visibility: 0.5,
            }],
        }
    }

    #[test]
    fn refinement_rejects_inconsistent_global_layer_count() {
        let mut output = valid_output();
        output.validate(1).unwrap();
        output.raster.processed_layers = 0;
        assert_eq!(
            output.validate(1).unwrap_err().code(),
            ErrorCode::InvalidArgument
        );
    }

    #[test]
    fn empty_source_requires_zero_gradient_and_early_out_count_cannot_exceed_pixels() {
        let mut output = valid_output();
        output.raster.early_out_pixels = 2;
        assert_eq!(
            output.validate(1).unwrap_err().code(),
            ErrorCode::InvalidArgument
        );
        output.raster.early_out_pixels = 0;
        output.raster.processed_layers = 0;
        output.refinement[0].contributing_pixels = 0;
        output.refinement[0].max_visibility = 0.0;
        output.raster.gradients[0].color[0] = 1.0;
        assert_eq!(
            output.validate(1).unwrap_err().code(),
            ErrorCode::InvalidArgument
        );
    }

    #[test]
    fn canceled_readback_does_not_allocate_or_publish_decoded_gradients() {
        let cancel = CancelToken::new();
        cancel.request(spirula_core::CancelReason::User);
        assert_eq!(
            decode(&[], u32::MAX, 1, 4096, &cancel).unwrap_err().code(),
            ErrorCode::Canceled
        );
        let bytes = [0u8; 128];
        assert_eq!(
            decode(&bytes, 1, 1, 4096, &CancelToken::new())
                .unwrap()
                .raster
                .gradients
                .len(),
            1
        );
    }
}
