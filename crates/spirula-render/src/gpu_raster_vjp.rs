//! P4-F10 GPU raster VJP with portable u32 compare/exchange accumulation.
use crate::compositing::{collect_scene_sh0_colors, pack_f32};
use crate::forward::SavedForward;
use crate::gpu_compositing::{RasterInput, RetainedRasterInput};
use crate::gpu_tiles::CompactRasterLayout;
use crate::scene::RenderInput;
use crate::{
    DensifyAccumMode, GpuProjectionVjp, GpuProjectionVjpOptions, ParameterVjpOutput, PixelGradient,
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

#[cfg(test)]
mod option1_verify;
const WGSL: &str = include_str!("../shaders/raster-vjp.wgsl");
const FULL_SLOTS: &str = r"
const COMPACT_GRADIENTS: bool = false;
fn gradient_slot(source: u32) -> u32 { return source; }
";
const COMPACT_SLOTS: &str = r"
const COMPACT_GRADIENTS: bool = true;
@group(0) @binding(4) var<storage, read> slots: array<u32>;
fn gradient_slot(source: u32) -> u32 {
    let rank = slots[source];
    if rank == 0xffffffffu { return rank; }
    return rank + slots[p.sources + source / 64u];
}
";
const TILE_SCRATCH_BYTES: u32 = 2_464;

fn tile_mode(subgroup: bool, scratch: u32, ballot: bool, shuffle: bool) -> u32 {
    if !subgroup || scratch < TILE_SCRATCH_BYTES {
        return 0;
    }
    u32::from(ballot) | (u32::from(shuffle && scratch >= TILE_SCRATCH_BYTES + 64 * 8) << 1)
}
const RASTER_ROW_BYTES: u64 = 64;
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
        .and_then(|v| v.checked_mul(RASTER_ROW_BYTES))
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
        .and_then(|v| v.checked_add(output_bytes.checked_mul(2)?))
        .and_then(|v| v.checked_add(4096))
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

fn check_gpu_budget(
    gpu_peak: u64,
    retained_bytes: u64,
    incremental_gpu_peak: u64,
    max_gpu_bytes: u64,
    current: &spirula_gpu::ResourceAccountingSnapshot,
) -> Result<(), DomainError> {
    if gpu_peak > max_gpu_bytes
        || retained_bytes + incremental_gpu_peak > max_gpu_bytes
        || current
            .active_bytes()
            .checked_add(incremental_gpu_peak)
            .is_none_or(|v| current.budget_limit.is_some_and(|b| v > b))
    {
        return Err(error(
            ErrorCode::AllocationFailed,
            "gpu_bytes",
            "raster VJP operation/context budget exceeded",
        ));
    }
    Ok(())
}

pub struct GpuRasterVjp;

/// Raster rows in saved request order, optionally restricted to visible sources.
/// Each 64-byte row starts with ten f32 adjoints, followed by refinement statistics and padding.
/// One final 64-byte row holds the global counters and shader status.
pub(crate) struct DeviceRasterGradients<'a> {
    request: RenderInput<'a>,
    output: BufferHandle,
    bytes: u64,
    compact: Option<CompactRasterLayout>,
}

impl<'a> DeviceRasterGradients<'a> {
    pub(crate) fn request(&self) -> RenderInput<'a> {
        self.request
    }

    pub(crate) fn binding(&self, ctx: &GpuContext) -> Result<(&BufferHandle, u64), DomainError> {
        if self.output.context_id() != ctx.id() || self.output.generation() != ctx.generation() {
            return Err(error(
                ErrorCode::InvalidArgument,
                "raster_gradients",
                "device raster gradients require their original context and generation",
            ));
        }
        Ok((&self.output, self.bytes))
    }

    pub(crate) fn slots(&self) -> Option<(&BufferHandle, u64)> {
        self.compact.as_ref().map(CompactRasterLayout::binding)
    }
}

/// The device plane has eight f32 words per pixel: RGB, alpha, expected
/// depth, the raw score map (when enabled), and two padding words in raster order.
pub enum RasterPixelGradients<'a> {
    Host(&'a [PixelGradient]),
    Device {
        buffer: &'a BufferHandle,
        extent: (u32, u32),
    },
}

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
        Self::run_saved(
            ctx,
            RenderInput::Host(request),
            SavedForward::Full(state),
            None,
            RasterPixelGradients::Host(pixel_gradients),
            options,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_saved(
        ctx: &mut GpuContext,
        request: RenderInput<'_>,
        state: SavedForward<'_>,
        retained_input: Option<&RetainedRasterInput>,
        pixel_gradients: RasterPixelGradients<'_>,
        options: GpuRasterVjpOptions,
        cancel: &CancelToken,
    ) -> Result<(GpuRasterVjpOutput, RasterVjpMetrics), DomainError> {
        let (readback, metrics) = Self::run_saved_readback(
            ctx,
            request,
            state,
            retained_input,
            pixel_gradients,
            options,
            false,
            DensifyAccumMode::None,
            false,
            false,
            cancel,
        )?;
        let (width, height) = request.extent();
        let mut output = decode(
            &readback.bytes,
            request.count() as u32,
            width * height,
            metrics.host_peak_bound_bytes,
            cancel,
        )?;
        output.raster.width = width;
        output.raster.height = height;
        output.validate(request.count())?;
        cancel.check()?;
        Ok((output, metrics))
    }

    pub(crate) fn supports_saved_device(
        ctx: &GpuContext,
        state: SavedForward<'_>,
        input: &RetainedRasterInput,
    ) -> bool {
        let Some((_, _, size)) = state.raster_shape() else {
            return false;
        };
        let Some(report) = ctx.report() else {
            return false;
        };
        let limits = report.device_limits;
        let groups = crate::gpu_compositing::raster_tile_groups(state.extent());
        limits.max_storage_buffers_per_shader_stage >= 4
            && matches!(size, 8 | 16)
            && groups > 0
            && groups <= limits.max_compute_workgroups_per_dimension
            && limits.max_compute_workgroup_storage_size >= TILE_SCRATCH_BYTES
            && input
                .backward_input(state.extent())
                .is_ok_and(|state| state.is_some())
    }

    pub(crate) fn device_rows_bytes(source_count: usize) -> u64 {
        (source_count as u64 + 1) * RASTER_ROW_BYTES
    }

    pub(crate) fn saved_score_fits(
        ctx: &GpuContext,
        state: SavedForward<'_>,
        input: &RetainedRasterInput,
        source_count: usize,
        mode: DensifyAccumMode,
        options: GpuRasterVjpOptions,
    ) -> bool {
        if mode == DensifyAccumMode::None || !Self::supports_saved_device(ctx, state, input) {
            return false;
        }
        let (pairs, tiles, _) = state.raster_shape().expect("saved tile state");
        let (width, height) = state.extent();
        let pixels = u64::from(width) * u64::from(height);
        let sources = source_count as u64;
        let Ok(bounds) = raster_byte_bounds(sources, pairs, tiles, pixels) else {
            return false;
        };
        let score_bytes = score_readback_bytes(sources, mode);
        let unstaged = bounds.output - RASTER_ROW_BYTES;
        let extra_peak = 2 * score_bytes;
        let incremental = pixels * 32 + bounds.output + RASTER_ROW_BYTES + 4096 + extra_peak;
        let account = ctx.resource_accounting();
        let limits = ctx.report().expect("saved device").device_limits;
        bounds.host_peak - unstaged - bounds.retained + score_bytes <= options.max_host_bytes
            && bounds.gpu_peak - unstaged + extra_peak <= options.max_gpu_bytes
            && input.allocation_bytes() + incremental <= options.max_gpu_bytes
            && account.active_bytes().saturating_add(incremental)
                <= account.budget_limit.unwrap_or(u64::MAX)
            && bounds.output + score_bytes <= limits.max_storage_buffer_binding_size
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_saved_device<'a>(
        ctx: &mut GpuContext,
        request: RenderInput<'a>,
        state: SavedForward<'_>,
        retained_input: &RetainedRasterInput,
        pixel_gradients: RasterPixelGradients<'_>,
        options: GpuRasterVjpOptions,
        raw_score: Option<(DensifyAccumMode, Option<&mut [f32]>)>,
        defer_validation: bool,
        cancel: &CancelToken,
    ) -> Result<
        (
            DeviceRasterGradients<'a>,
            RasterVjpMetrics,
            Option<DeferredRasterValidation>,
        ),
        DomainError,
    > {
        let score_mode = raw_score
            .as_ref()
            .map_or(DensifyAccumMode::None, |(mode, _)| *mode);
        let read_scores = raw_score
            .as_ref()
            .is_some_and(|(_, scores)| scores.is_some());
        if let Some((_, scores)) = &raw_score
            && (score_mode == DensifyAccumMode::None
                || scores
                    .as_ref()
                    .is_some_and(|scores| scores.len() != request.count())
                || (scores.is_none() && !defer_validation))
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "raw_scores",
                "saved score output must cover the active source rows",
            ));
        }
        let (readback, metrics) = Self::run_saved_readback(
            ctx,
            request,
            state,
            Some(retained_input),
            pixel_gradients,
            options,
            true,
            score_mode,
            read_scores,
            defer_validation,
            cancel,
        )?;
        if !defer_validation && let Some((mode, Some(scores))) = raw_score {
            decode_raw_scores(
                &readback.bytes[RASTER_ROW_BYTES as usize..],
                mode,
                scores,
                cancel,
            )?;
        }
        let (output, validation) = readback.into_device(request, metrics.candidate_visit_bound)?;
        Ok((output, metrics, validation))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_saved_readback(
        ctx: &mut GpuContext,
        request: RenderInput<'_>,
        state: SavedForward<'_>,
        retained_input: Option<&RetainedRasterInput>,
        pixel_gradients: RasterPixelGradients<'_>,
        options: GpuRasterVjpOptions,
        footer_only: bool,
        score_mode: DensifyAccumMode,
        read_scores: bool,
        defer_validation: bool,
        cancel: &CancelToken,
    ) -> Result<(RasterReadback, RasterVjpMetrics), DomainError> {
        cancel.check()?;
        request.validate()?;
        let Some((pairs, tiles, tile_size)) = state.raster_shape() else {
            return Err(error(
                ErrorCode::InvalidArgument,
                "state",
                "GPU raster VJP requires saved intermediates",
            ));
        };
        let n = u64::from(u32::try_from(request.count()).map_err(|_| {
            error(
                ErrorCode::ValueOutOfRange,
                "sources",
                "source count exceeds u32",
            )
        })?);
        let extent = request.extent();
        let m = u64::from(extent.0) * u64::from(extent.1);
        let pixels_match = match &pixel_gradients {
            RasterPixelGradients::Host(pixels) => pixels.len() as u64 == m,
            RasterPixelGradients::Device {
                buffer,
                extent: shape,
            } => {
                *shape == extent
                    && retained_input.is_some()
                    && buffer.context_id() == ctx.id()
                    && buffer.generation() == ctx.generation()
            }
        };
        let visits = pairs
            .checked_mul(u64::from(tile_size).pow(2))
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
            || !pixels_match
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
            output: full_output_bytes,
            retained,
            host_peak,
            gpu_peak,
        } = bounds;
        let compact = retained_input
            .filter(|_| footer_only)
            .and_then(|input| input.compact_raster.as_ref());
        let gradient_rows = compact.map_or(n, |layout| u64::from(layout.visible));
        let clear_rows = (gradient_rows + 1).max(if score_mode == DensifyAccumMode::None {
            0
        } else {
            n
        });
        let output_bytes = (gradient_rows + 1) * RASTER_ROW_BYTES;
        let unstaged = if footer_only {
            output_bytes - RASTER_ROW_BYTES
        } else {
            0
        };
        let score_bytes = score_readback_bytes(n, score_mode);
        let saved_bytes = full_output_bytes - output_bytes;
        let host_peak = host_peak - saved_bytes - unstaged - if footer_only { retained } else { 0 }
            + score_bytes;
        let gpu_peak = gpu_peak - 2 * saved_bytes - unstaged + 2 * score_bytes;
        if host_peak > options.max_host_bytes {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "raster VJP host budget exceeded",
            ));
        }
        // Validation allocates only the bounded saved sort's pair bitmap.
        state.validate_for_request(request)?;
        if let RasterPixelGradients::Host(pixels) = &pixel_gradients {
            for gradient in *pixels {
                gradient.validate()?;
            }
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
        let chained_device_loss =
            defer_validation && matches!(&pixel_gradients, RasterPixelGradients::Device { .. });
        if !chained_device_loss
            && (pending.commands != 0
                || pending.buffers != 0
                || pending.stagings != 0
                || pending.textures != 0)
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "pending_queue",
                "raster VJP requires empty unsubmitted queue",
            ));
        }
        let current = ctx.resource_accounting();
        let tail_bytes = m * 32;
        let incremental_gpu_peak = retained_input.map_or(gpu_peak, |_| {
            tail_bytes + 2 * output_bytes - unstaged + 4096 + 2 * score_bytes
        });
        let retained_bytes = retained_input.map_or(0, RetainedRasterInput::allocation_bytes);
        check_gpu_budget(
            gpu_peak,
            retained_bytes,
            incremental_gpu_peak,
            options.max_gpu_bytes,
            &current,
        )?;
        let report = ctx.report().expect("live context");
        let limits = report.device_limits;
        if input_bytes > limits.max_storage_buffer_binding_size
            || output_bytes + score_bytes > limits.max_storage_buffer_binding_size
            || input_bytes / 4 > u64::from(u32::MAX)
            || (output_bytes + score_bytes) / 4 > u64::from(u32::MAX)
            || m.div_ceil(64) > u64::from(limits.max_compute_workgroups_per_dimension)
            || clear_rows.div_ceil(64) > u64::from(limits.max_compute_workgroups_per_dimension)
        {
            return Err(error(
                ErrorCode::NoAdapter,
                "gpu_limits",
                "raster VJP storage/dispatch exceeds device limits",
            ));
        }
        let adapter = format!("{:?}/{}", report.backend, report.adapter.identity.name);
        let backward = retained_input
            .map(|input| input.backward_input(extent))
            .transpose()?
            .flatten();
        let groups = crate::gpu_compositing::raster_tile_groups(extent);
        let tile_groups = (backward.is_some()
            && matches!(tile_size, 8 | 16)
            && groups <= limits.max_compute_workgroups_per_dimension
            && limits.max_compute_workgroup_storage_size >= TILE_SCRATCH_BYTES)
            .then_some(groups);
        if footer_only {
            if !retained_input.is_some_and(|input| input.is_on(ctx)) {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "raster_input",
                    "saved tile backward requires its original context and generation",
                ));
            }
            if tile_groups.is_none_or(|groups| groups == 0) {
                return Err(error(
                    ErrorCode::UnimplementedOption,
                    "saved_tile_backward",
                    "device output requires saved 8x8 tile backward",
                ));
            }
        }
        let mut words = if retained_input.is_some() {
            Vec::new()
        } else {
            let (bins, sorted) = state.raster().ok_or_else(|| {
                error(
                    ErrorCode::InvalidArgument,
                    "state",
                    "device raster VJP requires its original GPU context",
                )
            })?;
            let colors = collect_scene_sh0_colors(request.host()?)?;
            let mut words = crate::gpu_compositing::pack_input(
                bins,
                sorted,
                &colors,
                state.image().alpha_cutoff,
                state.image().early_out_transmittance,
                state.image().background.rgb(),
            )?;
            words[12] = u32::try_from(words.len()).map_err(|_| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "input",
                    "raster pixel offset exceeds u32",
                )
            })?;
            words
        };
        // Reserve exact final capacity to keep the 2*input host bound valid.
        let mut data = Vec::new();
        let input = match pixel_gradients {
            RasterPixelGradients::Host(pixels) => {
                words.reserve_exact(pixels.len() * 8);
                for gradient in pixels {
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
                data.reserve_exact(words.len() * 4);
                for word in words {
                    data.extend_from_slice(&word.to_le_bytes());
                }
                retained_input.map_or(RasterInput::Packed(&data), |input| RasterInput::Retained {
                    input,
                    tail: &data,
                    track_max_weight: None,
                })
            }
            RasterPixelGradients::Device { buffer, .. } => RasterInput::DeviceTail {
                input: retained_input.expect("validated retained input"),
                tail: buffer,
                tail_bytes,
                score_flags: None,
            },
        };
        let metrics = RasterVjpMetrics {
            adapter,
            strategy: GPU_GRADIENT_STRATEGY,
            host_peak_bound_bytes: host_peak,
            accounted_peak_bound_bytes: retained_bytes + incremental_gpu_peak,
            candidate_visit_bound: visits,
            max_cas_retries: 0,
            dispatch_count: 2,
            encode_ns: 0,
            sync_ns: 0,
        };
        let result = execute(
            ctx,
            n as u32,
            m as u32,
            pairs as u32,
            input,
            backward,
            tile_groups,
            compact,
            output_bytes,
            unstaged,
            score_mode,
            metrics,
            defer_validation,
            read_scores,
            cancel,
        );
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }
}

fn buffer(
    ctx: &mut GpuContext,
    name: &str,
    bytes: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_training_buffer(BufferDesc {
        label: ResourceLabel::parse(&format!("spirula:render:buffer:{name}"))
            .expect("raster VJP label"),
        size: bytes,
        usage,
    })
}

struct RasterReadback {
    output: BufferHandle,
    output_bytes: u64,
    bytes: Vec<u8>,
    counters: Option<[u32; 16]>,
    score_mode: DensifyAccumMode,
    compact: Option<CompactRasterLayout>,
}

pub struct DeferredRasterValidation {
    output: BufferHandle,
    offset: u64,
    pixels: u64,
    visit_bound: u64,
    score_mode: DensifyAccumMode,
    sources: u64,
}

impl DeferredRasterValidation {
    pub const BYTES: u64 = RASTER_ROW_BYTES;

    pub fn bytes(&self) -> u64 {
        Self::BYTES + score_readback_bytes(self.sources, self.score_mode)
    }

    pub fn append_to_publication(
        &self,
        ctx: &mut GpuContext,
        publication: &BufferHandle,
        offset: u64,
    ) -> Result<(), DomainError> {
        ctx.copy_buffer(&self.output, self.offset, publication, offset, self.bytes())
    }

    pub fn validate(
        &self,
        bytes: &[u8],
        scores: Option<&mut [f32]>,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.validate_inner(None, bytes, scores, cancel)
    }

    /// Also report the saved tile workload to the active step capture.
    pub fn validate_with_timing(
        &self,
        ctx: &mut GpuContext,
        bytes: &[u8],
        scores: Option<&mut [f32]>,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.validate_inner(Some(ctx), bytes, scores, cancel)
    }

    fn validate_inner(
        &self,
        ctx: Option<&mut GpuContext>,
        bytes: &[u8],
        scores: Option<&mut [f32]>,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let (footer, score_bytes) =
            bytes
                .split_at_checked(Self::BYTES as usize)
                .ok_or_else(|| {
                    error(
                        ErrorCode::InvalidArgument,
                        "readback",
                        "missing deferred raster footer",
                    )
                })?;
        let counters = raster_counters(footer, Self::BYTES)?;
        validate_device_counters(&counters, self.pixels, self.visit_bound)?;
        // Deferred device gradients require the saved tile backward path.
        if let Some(ctx) = ctx {
            record_raster_work(ctx, &counters, true);
        }
        match (self.score_mode, scores) {
            (DensifyAccumMode::None, None) if score_bytes.is_empty() => Ok(()),
            (mode, Some(scores))
                if mode != DensifyAccumMode::None && scores.len() as u64 == self.sources =>
            {
                decode_raw_scores(score_bytes, mode, scores, cancel)
            }
            _ => Err(error(
                ErrorCode::InvalidArgument,
                "raw_scores",
                "deferred score output range differs",
            )),
        }
    }
}

fn validate_device_counters(
    counters: &[u32; 16],
    pixels: u64,
    visit_bound: u64,
) -> Result<(), DomainError> {
    if u64::from(counters[3]) != pixels
        || counters[2] > counters[3]
        || u64::from(counters[0]) + u64::from(counters[1]) > visit_bound
    {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "gpu_raster_vjp",
            "saved tile output disagrees with raster bounds",
        ));
    }
    Ok(())
}

impl RasterReadback {
    fn into_device<'a>(
        self,
        request: RenderInput<'a>,
        visit_bound: u64,
    ) -> Result<(DeviceRasterGradients<'a>, Option<DeferredRasterValidation>), DomainError> {
        let (width, height) = request.extent();
        let pixels = u64::from(width) * u64::from(height);
        let rows = self
            .compact
            .as_ref()
            .map_or(request.count() as u64, |layout| u64::from(layout.visible));
        if self.output_bytes != (rows + 1) * RASTER_ROW_BYTES {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "gpu_raster_vjp",
                "saved tile output disagrees with raster bounds",
            ));
        }
        let validation = if let Some(counters) = self.counters {
            validate_device_counters(&counters, pixels, visit_bound)?;
            None
        } else {
            Some(DeferredRasterValidation {
                output: self.output.clone(),
                offset: self.output_bytes - RASTER_ROW_BYTES,
                pixels,
                visit_bound,
                score_mode: self.score_mode,
                sources: request.count() as u64,
            })
        };
        Ok((
            DeviceRasterGradients {
                request,
                output: self.output,
                bytes: self.output_bytes,
                compact: self.compact,
            },
            validation,
        ))
    }
}

fn score_readback_bytes(sources: u64, mode: DensifyAccumMode) -> u64 {
    if mode == DensifyAccumMode::None {
        0
    } else {
        sources * mode.lanes() as u64 * 4
    }
}

fn decode_raw_scores(
    bytes: &[u8],
    mode: DensifyAccumMode,
    scores: &mut [f32],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let sources = scores.len();
    if bytes.len() as u64 != score_readback_bytes(sources as u64, mode) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "raw_scores",
            "saved score readback length mismatch",
        ));
    }
    let words = bytes.as_chunks::<4>().0;
    for (index, score) in scores.iter_mut().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        let num = f32::from_le_bytes(words[index]);
        let mut value = num;
        if mode == DensifyAccumMode::Avg {
            let den = f32::from_le_bytes(words[sources + index]);
            if !den.is_finite() || den < 0.0 {
                return Err(error(
                    ErrorCode::ValueOutOfRange,
                    "raw_scores",
                    "invalid saved score denominator",
                ));
            }
            value = if den == 0.0 { 0.0 } else { num / den };
        }
        if !num.is_finite() || !value.is_finite() {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "raw_scores",
                "non-finite saved score",
            ));
        }
        *score = value;
    }
    cancel.check()
}

#[allow(clippy::too_many_arguments)]
fn execute(
    ctx: &mut GpuContext,
    n: u32,
    m: u32,
    pairs: u32,
    input: RasterInput<'_>,
    backward: Option<(&BufferHandle, u64)>,
    tile_groups: Option<u32>,
    compact: Option<&CompactRasterLayout>,
    output_bytes: u64,
    readback_offset: u64,
    score_mode: DensifyAccumMode,
    mut metrics: RasterVjpMetrics,
    defer_validation: bool,
    read_scores: bool,
    cancel: &CancelToken,
) -> Result<(RasterReadback, RasterVjpMetrics), DomainError> {
    let start = Instant::now();
    cancel.check()?;
    let mut pipelines = Vec::with_capacity(2);
    let backward_entry = match (backward, tile_groups) {
        (Some(_), Some(_)) => "raster_vjp_tile",
        (Some(_), None) => "raster_vjp_saved",
        (None, _) => "raster_vjp",
    };
    for entry in ["clear", backward_entry] {
        let subgroup_mode = if entry == "raster_vjp_tile"
            && let Some(report) = ctx.report()
        {
            let ballot =
                std::env::var_os("SPIRULA_RASTER_VJP_SUBGROUP").is_some_and(|value| value == "1");
            let shuffle =
                std::env::var_os("SPIRULA_RASTER_VJP_SHUFFLE").is_some_and(|value| value == "1");
            tile_mode(
                report.enabled_features.subgroup,
                report.device_limits.max_compute_workgroup_storage_size,
                ballot,
                shuffle,
            )
        } else {
            0
        };
        let slots = if compact.is_some() {
            COMPACT_SLOTS
        } else {
            FULL_SLOTS
        };
        let (source, spec) = if subgroup_mode != 0 {
            let (shared, _) = WGSL
                .split_once("\nfn compact_tile_candidates(")
                .expect("portable raster VJP tile entry");
            let tile_state_slots = if subgroup_mode & 2 != 0 { 128 } else { 64 };
            (
                format!(
                    "{shared}{slots}\nvar<workgroup> tile_pixel: array<vec2<f32>, {tile_state_slots}>;\n{}",
                    include_str!("../shaders/raster-vjp-subgroup.inc.wgsl")
                ),
                SpecConstants::single("TILE_SUBGROUP_MODE", subgroup_mode),
            )
        } else {
            (format!("{WGSL}{slots}"), SpecConstants::empty())
        };
        let label_suffix = match subgroup_mode {
            1 => "-subgroup",
            2 => "-shuffle",
            3 => "-subgroup-shuffle",
            _ => "",
        };
        pipelines.push(
            ctx.obtain_compute_pipeline(ComputePipelineDesc {
                source,
                entry_point: entry.to_owned(),
                spec,
                bind_layout_version: if compact.is_some() && entry == "raster_vjp_tile" {
                    2
                } else {
                    1
                },
                label: ResourceLabel::parse(&format!(
                    "spirula:render:pipeline:raster-vjp-{}{label_suffix}",
                    entry.replace('_', "-")
                ))
                .expect("raster VJP label"),
            })?,
        );
    }
    let params = buffer(ctx, "raster-vjp-params", 16, BufferUsage::UNIFORM_UPLOAD)?;
    let mut params_data = [0u8; 16];
    let timing = ctx.stage_timing_active();
    // Host-only tracing must not enable the diagnostic shader counters.
    let flags = u32::from(
        timing
            && ctx
                .report()
                .is_some_and(|r| r.enabled_features.timestamp_query),
    ) | ((score_mode as u32) << 1);
    let count = compact.map_or(m, |layout| layout.visible);
    for (slot, value) in [count, n, pairs, flags].into_iter().enumerate() {
        params_data[slot * 4..slot * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    ctx.upload_buffer(&params, 0, &params_data)?;
    let (input, input_bytes) = input.upload(ctx, "raster-vjp-input")?;
    let allocation_bytes = output_bytes + score_readback_bytes(u64::from(n), score_mode);
    let output = buffer(
        ctx,
        "raster-vjp-output",
        allocation_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    let gradient_rows = compact.map_or(n, |layout| layout.visible);
    let clear_rows = (gradient_rows + 1).max(if score_mode == DensifyAccumMode::None {
        0
    } else {
        n
    });
    ctx.dispatch_raster_vjp(
        &pipelines[0],
        &params,
        &input,
        &output,
        input_bytes,
        allocation_bytes,
        clear_rows,
    )?;
    cancel.check()?;
    if let Some(layout) = compact {
        ctx.dispatch_compact_raster(
            &pipelines[1],
            &params,
            (&input, input_bytes),
            (&output, allocation_bytes),
            backward.expect("compact raster requires tile state"),
            layout.binding(),
            tile_groups.expect("compact raster requires tile groups"),
        )?;
    } else if let Some(state) = backward {
        ctx.dispatch_resident_render(
            &pipelines[1],
            &params,
            (&input, input_bytes),
            (&output, allocation_bytes),
            state,
            tile_groups.unwrap_or(m),
        )?;
    } else {
        ctx.dispatch_raster_vjp(
            &pipelines[1],
            &params,
            &input,
            &output,
            input_bytes,
            output_bytes,
            m,
        )?;
    }
    if defer_validation {
        metrics.encode_ns = start.elapsed().as_nanos();
        return Ok((
            RasterReadback {
                output,
                output_bytes,
                bytes: Vec::new(),
                counters: None,
                score_mode: if read_scores {
                    score_mode
                } else {
                    DensifyAccumMode::None
                },
                compact: compact.cloned(),
            },
            metrics,
        ));
    }
    let readback_started = timing.then(Instant::now);
    let ticket =
        ctx.readback_buffer(&output, readback_offset, allocation_bytes - readback_offset)?;
    if let Some(start) = readback_started {
        ctx.record_host_stage_timing("raster_backward_copy_encode", start);
    }
    metrics.encode_ns = start.elapsed().as_nanos();
    let sync = Instant::now();
    let submission = ctx.submit()?;
    if timing {
        ctx.record_host_stage_timing("raster_backward_submit", sync);
    }
    let wait_started = timing.then(Instant::now);
    ctx.wait(submission, Some(Duration::from_secs(30)))?;
    if let Some(start) = wait_started {
        ctx.record_host_stage_timing("raster_backward_wait", start);
    }
    let map_started = timing.then(Instant::now);
    let bytes = ctx.map_readback(&ticket)?;
    if let Some(start) = map_started {
        ctx.record_host_stage_timing("raster_backward_map", start);
    }
    metrics.sync_ns = sync.elapsed().as_nanos();
    cancel.check()?;
    let raster_bytes = output_bytes - readback_offset;
    if bytes.len() as u64 != allocation_bytes - readback_offset {
        return Err(error(
            ErrorCode::InvalidArgument,
            "readback",
            "raster VJP readback length mismatch",
        ));
    }
    let counters = raster_counters(&bytes[..raster_bytes as usize], raster_bytes)?;
    metrics.max_cas_retries = counters[4];
    record_raster_work(ctx, &counters, tile_groups.is_some());
    Ok((
        RasterReadback {
            output,
            output_bytes,
            bytes,
            counters: Some(counters),
            score_mode,
            compact: compact.cloned(),
        },
        metrics,
    ))
}

fn record_raster_work(ctx: &mut GpuContext, counters: &[u32; 16], tiled: bool) {
    if ctx.stage_timing_active() {
        ctx.record_stage_work_count("raster_backward_contributing_layers", counters[0]);
        let rows = if tiled { counters[5] } else { counters[0] };
        ctx.record_stage_work_count("raster_backward_source_writebacks", rows);
        if tiled {
            ctx.record_stage_work_count("raster_backward_tile_candidates", counters[6]);
            ctx.record_stage_work_count("raster_backward_tile_survivors", counters[7]);
        }
    }
}

fn raster_counters(bytes: &[u8], expected: u64) -> Result<[u32; 16], DomainError> {
    if bytes.len() as u64 != expected || expected < RASTER_ROW_BYTES {
        return Err(error(
            ErrorCode::InvalidArgument,
            "readback",
            "raster readback length mismatch",
        ));
    }
    let footer = &bytes[bytes.len() - RASTER_ROW_BYTES as usize..];
    let mut counters = [0; 16];
    for (counter, word) in counters.iter_mut().zip(footer.as_chunks::<4>().0) {
        *counter = u32::from_le_bytes(*word);
    }
    if counters[15] != 0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "gpu_raster_vjp",
            "shader reported non-finite gradient",
        ));
    }
    Ok(counters)
}

fn decode(
    bytes: &[u8],
    n: u32,
    m: u32,
    peak: u64,
    cancel: &CancelToken,
) -> Result<GpuRasterVjpOutput, DomainError> {
    cancel.check()?;
    let global = raster_counters(bytes, (u64::from(n) + 1) * RASTER_ROW_BYTES)?;
    let records = bytes.as_chunks::<64>().0;
    let decode_words = |record: &[u8; 64]| {
        let mut words = [0u32; 16];
        for (index, bytes) in record.as_chunks::<4>().0.iter().enumerate() {
            words[index] = u32::from_le_bytes(*bytes);
        }
        words
    };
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
                .active_bytes()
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

    #[test]
    fn tile_mode_falls_back_at_subgroup_and_shared_memory_limits() {
        let full = TILE_SCRATCH_BYTES + 512;
        assert_eq!(tile_mode(false, full, true, true), 0);
        assert_eq!(tile_mode(true, TILE_SCRATCH_BYTES - 1, true, true), 0);
        assert_eq!(tile_mode(true, full - 1, false, true), 0);
        assert_eq!(tile_mode(true, full - 1, true, true), 1);
        assert_eq!(tile_mode(true, full, false, true), 2);
        assert_eq!(tile_mode(true, full, true, true), 3);
    }

    #[test]
    fn saved_raster_matches_replay_with_cutoff_early_out_and_partial_group() {
        let mut ctx = match GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let (width, height, tiles) = (17, 9, 6);
        let contributing_sources = 40u32;
        let sources = 2 * contributing_sources + 1;
        let pairs = 3 * sources;
        let pixels = width * height;
        let prefix = 16 + 16 * sources + 4 * pairs + 2 * tiles;
        let mut words = vec![
            width,
            height,
            8,
            3,
            0.1_f32.to_bits(),
            0.001_f32.to_bits(),
            sources,
            pairs,
            1,
            0,
            0,
            0,
            prefix,
            0,
            1,
            0,
        ];
        for source in 0..sources {
            let early_out = source + 1 == sources;
            let visible = source.is_multiple_of(2);
            let mut record = [0; 16];
            record[0] = (if visible { 8.5_f32 } else { 1000.0 }).to_bits();
            record[1] = 3.5_f32.to_bits();
            record[3] = 2.0_f32.to_bits();
            record[6] = (if visible { 1000.0_f32 } else { 1.0 }).to_bits();
            record[7] = 0.1_f32.to_bits();
            record[8] = record[6];
            record[9] = (if early_out { 0.99_f32 } else { 0.12 }).to_bits();
            record[10] = (0.4_f32 + source as f32 / 512.0).to_bits();
            record[11] = 0.3_f32.to_bits();
            record[12] = 0.2_f32.to_bits();
            words.extend(record);
        }
        for tile in 0..3 {
            for source in 0..sources {
                words.extend([tile, 1, source, source]);
            }
        }
        words.extend([0, sources, sources, sources, 2 * sources, sources]);
        words.extend([pairs, 0, pairs, 0, pairs, 0]);
        let pixel_score = |pixel: u32| (pixel as f32 % 11.0 - 5.0) / 7.0;
        for pixel in 0..pixels {
            words.extend([
                0.2_f32.to_bits(),
                0.1_f32.to_bits(),
                0.3_f32.to_bits(),
                0.4_f32.to_bits(),
                0.3_f32.to_bits(),
                pixel_score(pixel).to_bits(),
                0,
                0,
            ]);
        }
        let packed: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let input = buffer(
            &mut ctx,
            "vjp-test-input",
            u64::from(prefix) * 4,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        ctx.upload_buffer(&input, 0, &packed[..prefix as usize * 4])
            .unwrap();
        let params = buffer(&mut ctx, "vjp-test-params", 16, BufferUsage::UNIFORM_UPLOAD).unwrap();
        let params_data: Vec<_> = [pixels, sources, pairs, tiles]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        ctx.upload_buffer(&params, 0, &params_data).unwrap();
        let state_bytes = u64::from(pixels) * 16;
        let state = buffer(
            &mut ctx,
            "vjp-test-state",
            state_bytes,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let image_bytes = u64::from(pixels) * 32;
        let image = buffer(
            &mut ctx,
            "vjp-test-image",
            image_bytes,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let pipe = ctx
            .obtain_compute_pipeline(ComputePipelineDesc {
                source: crate::gpu_compositing::WGSL.into(),
                entry_point: "composite_saved".into(),
                spec: SpecConstants::empty(),
                bind_layout_version: 1,
                label: ResourceLabel::parse("spirula:render:pipeline:vjp-test").unwrap(),
            })
            .unwrap();
        ctx.dispatch_resident_render(
            &pipe,
            &params,
            (&input, u64::from(prefix) * 4),
            (&image, image_bytes),
            (&state, state_bytes),
            pixels,
        )
        .unwrap();
        let submitted = ctx.submit().unwrap();
        ctx.wait(submitted, None).unwrap();

        let output_bytes = u64::from(sources + 1) * RASTER_ROW_BYTES;
        let visit_bound = u64::from(pairs) * 64;
        let run = |ctx: &mut GpuContext,
                   saved,
                   tile_groups,
                   footer_only,
                   score_mode,
                   compact: Option<&CompactRasterLayout>| {
            let output_bytes = compact.map_or(output_bytes, |layout| {
                u64::from(layout.visible + 1) * RASTER_ROW_BYTES
            });
            let readback_offset = if footer_only {
                output_bytes - RASTER_ROW_BYTES
            } else {
                0
            };
            execute(
                ctx,
                sources,
                pixels,
                pairs,
                RasterInput::Packed(&packed),
                saved,
                tile_groups,
                compact,
                output_bytes,
                readback_offset,
                score_mode,
                RasterVjpMetrics {
                    adapter: String::new(),
                    strategy: GPU_GRADIENT_STRATEGY,
                    host_peak_bound_bytes: 1 << 20,
                    accounted_peak_bound_bytes: 1 << 20,
                    candidate_visit_bound: visit_bound,
                    max_cas_retries: 0,
                    dispatch_count: 2,
                    encode_ns: 0,
                    sync_ns: 0,
                },
                false,
                true,
                &cancel,
            )
            .unwrap()
            .0
        };
        let decode_rows = |readback: RasterReadback| {
            decode(&readback.bytes, sources, pixels, 1 << 20, &cancel).unwrap()
        };
        let replay = decode_rows(run(
            &mut ctx,
            None,
            None,
            false,
            DensifyAccumMode::None,
            None,
        ));
        let saved = decode_rows(run(
            &mut ctx,
            Some((&state, state_bytes)),
            None,
            false,
            DensifyAccumMode::None,
            None,
        ));
        let uncaptured = run(
            &mut ctx,
            Some((&state, state_bytes)),
            Some(tiles),
            false,
            DensifyAccumMode::None,
            None,
        );
        ctx.start_stage_timing().unwrap();
        let tile = run(
            &mut ctx,
            Some((&state, state_bytes)),
            Some(tiles),
            false,
            DensifyAccumMode::None,
            None,
        );
        let ordinary_counters = uncaptured.counters.unwrap();
        let diagnostic_counters = tile.counters.unwrap();
        assert_eq!(ordinary_counters[..4], diagnostic_counters[..4]);
        assert_eq!(ordinary_counters[5..8], [0, 0, 0]);
        let uncaptured = decode_rows(uncaptured);
        let timing = ctx.finish_stage_timing().unwrap();
        let deferred = DeferredRasterValidation {
            output: tile.output.clone(),
            offset: tile.output_bytes - RASTER_ROW_BYTES,
            pixels: u64::from(pixels),
            visit_bound,
            score_mode: DensifyAccumMode::None,
            sources: u64::from(sources),
        };
        let footer = &tile.bytes[deferred.offset as usize..];
        deferred.validate(footer, None, &cancel).unwrap();
        assert_eq!(
            deferred
                .validate(&footer[..60], None, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidArgument
        );
        ctx.start_stage_timing().unwrap();
        deferred
            .validate_with_timing(&mut ctx, footer, None, &cancel)
            .unwrap();
        let published = ctx.finish_stage_timing().unwrap();
        for name in [
            "raster_backward_contributing_layers",
            "raster_backward_source_writebacks",
            "raster_backward_tile_candidates",
            "raster_backward_tile_survivors",
        ] {
            assert_eq!(published.work_counts[name], timing.work_counts[name]);
        }
        let tile = decode_rows(tile);
        let visible_pixels = width * 8;
        for result in [&replay.raster, &saved.raster, &tile.raster] {
            assert_eq!(result.processed_pixels, u64::from(pixels));
            assert_eq!(
                result.processed_layers,
                u64::from(visible_pixels * contributing_sources)
            );
            assert_eq!(
                result.cutoff_skipped_layers,
                u64::from(visible_pixels * contributing_sources)
            );
            assert_eq!(result.early_out_pixels, u64::from(visible_pixels));
        }
        assert_eq!(
            timing.work_counts["raster_backward_source_writebacks"],
            u64::from(3 * contributing_sources)
        );
        assert_eq!(
            timing.work_counts["raster_backward_tile_candidates"],
            u64::from(3 * (sources - 2))
        );
        assert_eq!(
            timing.work_counts["raster_backward_tile_survivors"],
            u64::from(3 * contributing_sources)
        );
        let check = |actual: f64, expected: f64| {
            assert!(
                (actual - expected).abs() < 1e-6 + 3e-5 * expected.abs(),
                "{actual} != {expected}"
            );
        };
        for result in [&saved, &uncaptured, &tile] {
            assert_eq!(result.refinement[0].contributing_pixels, visible_pixels);
            for (actual, expected) in result.raster.gradients.iter().zip(&replay.raster.gradients) {
                for (actual, expected) in actual
                    .color
                    .iter()
                    .chain(&actual.pixel)
                    .chain(&actual.covariance)
                    .zip(
                        expected
                            .color
                            .iter()
                            .chain(&expected.pixel)
                            .chain(&expected.covariance),
                    )
                {
                    check(*actual, *expected);
                }
                check(actual.opacity, expected.opacity);
                check(actual.ray_depth, expected.ray_depth);
            }
            for (actual, expected) in result.refinement.iter().zip(&replay.refinement) {
                assert_eq!(actual.contributing_pixels, expected.contributing_pixels);
                check(actual.max_visibility, expected.max_visibility);
                check(
                    actual.screen_gradient_abs[0],
                    expected.screen_gradient_abs[0],
                );
                check(
                    actual.screen_gradient_abs[1],
                    expected.screen_gradient_abs[1],
                );
            }
        }
        if ctx
            .report()
            .unwrap()
            .device_limits
            .max_storage_buffers_per_shader_stage
            >= 4
        {
            let readback = run(
                &mut ctx,
                Some((&state, state_bytes)),
                Some(tiles),
                true,
                DensifyAccumMode::None,
                None,
            );
            assert_eq!(readback.bytes.len(), RASTER_ROW_BYTES as usize);
            let baseline_counts = readback.counters.unwrap();
            let slots = buffer(
                &mut ctx,
                "vjp-test-visible-slots",
                CompactRasterLayout::bytes_for(sources),
                BufferUsage::STORAGE_COPY,
            )
            .unwrap();
            let map: Vec<_> = (0..sources)
                .map(|source| {
                    if source.is_multiple_of(2) {
                        (source % 64) / 2
                    } else {
                        u32::MAX
                    }
                })
                .chain([0, 32])
                .flat_map(u32::to_le_bytes)
                .collect();
            ctx.upload_buffer(&slots, 0, &map).unwrap();
            let compact = CompactRasterLayout::new(slots, sources, contributing_sources + 1);
            let compact_readback = run(
                &mut ctx,
                Some((&state, state_bytes)),
                Some(tiles),
                true,
                DensifyAccumMode::None,
                Some(&compact),
            );
            assert_device_projection_matches_host(
                &mut ctx,
                readback,
                compact_readback,
                width,
                height,
                sources,
                visit_bound,
            );
            for mode in [
                DensifyAccumMode::Max,
                DensifyAccumMode::Sum,
                DensifyAccumMode::Avg,
            ] {
                let scored = run(
                    &mut ctx,
                    Some((&state, state_bytes)),
                    Some(tiles),
                    true,
                    mode,
                    None,
                );
                let compact_scored = run(
                    &mut ctx,
                    Some((&state, state_bytes)),
                    Some(tiles),
                    false,
                    mode,
                    Some(&compact),
                );
                assert_eq!(scored.counters.unwrap()[..4], baseline_counts[..4]);
                assert_eq!(compact_scored.counters.unwrap()[..4], baseline_counts[..4]);
                let compact_raster = decode(
                    &compact_scored.bytes[..compact_scored.output_bytes as usize],
                    compact.visible,
                    pixels,
                    1 << 20,
                    &cancel,
                )
                .unwrap();
                for (actual, expected) in compact_raster
                    .raster
                    .gradients
                    .iter()
                    .zip(tile.raster.gradients.iter().step_by(2))
                {
                    check(actual.opacity, expected.opacity);
                    check(actual.color[0], expected.color[0]);
                    check(actual.ray_depth, expected.ray_depth);
                }
                let mut scores = vec![f32::NAN; sources as usize];
                decode_raw_scores(
                    &scored.bytes[RASTER_ROW_BYTES as usize..],
                    mode,
                    &mut scores,
                    &cancel,
                )
                .unwrap();
                let mut compact_scores = vec![f32::NAN; sources as usize];
                decode_raw_scores(
                    &compact_scored.bytes[compact_scored.output_bytes as usize..],
                    mode,
                    &mut compact_scores,
                    &cancel,
                )
                .unwrap();
                for (actual, expected) in compact_scores.into_iter().zip(&scores) {
                    check(f64::from(actual), f64::from(*expected));
                }
                for (source, actual) in scores.into_iter().enumerate() {
                    if !source.is_multiple_of(2) || source + 1 == sources as usize {
                        assert_eq!(actual.to_bits(), 0);
                        continue;
                    }
                    let mut numerator = 0.0_f64;
                    let mut denominator = 0.0_f64;
                    let det = 1000.0_f64.powi(2) - 0.1_f64.powi(2);
                    for pixel in 0..visible_pixels {
                        let dx = 8.0 - f64::from(pixel % width);
                        let dy = 3.0 - f64::from(pixel / width);
                        let power = (500.0 * (dx * dx + dy * dy) - 0.1 * dx * dy) / det;
                        let alpha = 0.12 * (-power).exp();
                        let visibility = alpha * (1.0 - alpha).powi((source / 2) as i32);
                        let contribution = visibility * f64::from(pixel_score(pixel));
                        if mode == DensifyAccumMode::Max {
                            numerator = numerator.max(contribution);
                        } else {
                            numerator += contribution;
                        }
                        denominator += visibility;
                    }
                    let expected = if mode == DensifyAccumMode::Avg {
                        numerator / denominator
                    } else {
                        numerator
                    };
                    check(f64::from(actual), expected);
                }
            }
        }
    }

    fn assert_device_projection_matches_host(
        ctx: &mut GpuContext,
        readback: RasterReadback,
        compact_readback: RasterReadback,
        width: u32,
        height: u32,
        sources: u32,
        visit_bound: u64,
    ) {
        use spirula_core::{
            CameraPose, ColorBasis, GaussianSplat, OpenCvDistortion, PinholeCamera, SplatSet,
            try_quat_wxyz, try_vec3,
        };

        let cancel = CancelToken::new();
        let camera = PinholeCamera::try_new(
            width,
            height,
            15.0,
            12.0,
            8.5,
            4.5,
            OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
            CameraPose::identity(),
        )
        .unwrap();
        let splat = GaussianSplat::try_new(
            try_vec3(0.1, 0.2, -2.0).unwrap(),
            try_quat_wxyz(0.8, 0.0, 0.0, 0.6).unwrap(),
            try_vec3(-0.1, -0.2, -0.3).unwrap(),
            0.2,
            try_vec3(0.4, 0.3, 0.2).unwrap(),
        )
        .unwrap();
        let request = RenderRequest::try_new(
            camera,
            SplatSet::try_from_splats(vec![splat; sources as usize]).unwrap(),
            crate::RenderPrimitive::Gaussian3d,
            crate::ColorSpace::LinearRgb,
            0,
            crate::RenderThresholds::default(),
        )
        .unwrap();
        let (device, validation) = readback
            .into_device(RenderInput::Host(&request), visit_bound)
            .unwrap();
        assert!(validation.is_none());
        let compact_device = (ctx
            .report()
            .unwrap()
            .device_limits
            .max_storage_buffers_per_shader_stage
            >= 5)
            .then(|| {
                let (device, validation) = compact_readback
                    .into_device(RenderInput::Host(&request), visit_bound)
                    .unwrap();
                assert!(validation.is_none());
                device
            });
        assert!(std::ptr::eq(device.request().host().unwrap(), &request));
        let other = GpuContext::open_synthetic(
            &spirula_gpu::CapabilityRequest::diagnose_default(),
            ctx.report().unwrap().adapter.clone(),
            false,
        )
        .unwrap();
        assert_eq!(
            device.binding(&other).err().unwrap().code(),
            ErrorCode::InvalidArgument,
        );
        let basis = ColorBasis::try_new(1, 0).unwrap();
        let stride = 4 * (14 + basis.row_floats()) + 4;
        let mut model_row = vec![0.0f32; stride];
        model_row[..14].copy_from_slice(&[
            0.1, 0.2, -2.0, 0.8, 0.0, 0.0, 0.6, -0.1, -0.2, -0.3, 0.2, 0.4, 0.3, 0.2,
        ]);
        model_row[14..23].fill(0.125);
        let model_data: Vec<_> = model_row
            .repeat(sources as usize)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let model = buffer(
            ctx,
            "vjp-test-model",
            model_data.len() as u64,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        ctx.upload_buffer(&model, 0, &model_data).unwrap();
        let (buffer, bytes) = device.binding(ctx).unwrap();
        let ticket = ctx.readback_buffer(buffer, 0, bytes).unwrap();
        let submission = ctx.submit().unwrap();
        ctx.wait(submission, None).unwrap();
        let packed = ctx.map_readback(&ticket).unwrap();
        let mut host = decode(&packed, sources, width * height, 1 << 20, &cancel)
            .unwrap()
            .raster;
        host.width = width;
        host.height = height;
        let identity =
            crate::NativeModelIdentity::for_device_step(ctx.device_handle().unwrap(), &model, 0);
        let rows =
            crate::DeviceModelRows::adam_slot(&model, sources as usize, basis, identity).unwrap();
        let options = GpuProjectionVjpOptions::default();
        assert!(matches!(
            GpuProjectionVjp::encode_device_raster(
                ctx,
                &device,
                rows,
                GpuProjectionVjpOptions {
                    max_gpu_bytes: bytes - 1,
                    ..options
                },
                &cancel,
            ),
            Err(error) if error.code() == ErrorCode::AllocationFailed
        ));
        let (expected, _) = GpuProjectionVjp::run_with_device_rows(
            ctx,
            RenderInput::Host(&request),
            &host,
            options,
            Some(rows),
            &cancel,
        )
        .unwrap();
        let output =
            GpuProjectionVjp::encode_device_raster(ctx, &device, rows, options, &cancel).unwrap();
        let compact_ticket = compact_device.as_ref().map(|device| {
            let output =
                GpuProjectionVjp::encode_device_raster(ctx, device, rows, options, &cancel)
                    .unwrap();
            ctx.readback_buffer(&output, 0, u64::from(sources) * 64)
                .unwrap()
        });
        let ticket = ctx
            .readback_buffer(&output, 0, u64::from(sources) * 64)
            .unwrap();
        let submission = ctx.submit().unwrap();
        ctx.wait(submission, None).unwrap();
        let actual = ctx.map_readback(&ticket).unwrap();
        if let Some(ticket) = compact_ticket {
            let compact_actual = ctx.map_readback(&ticket).unwrap();
            for (compact, original) in compact_actual
                .as_chunks::<4>()
                .0
                .iter()
                .zip(actual.as_chunks::<4>().0)
            {
                let compact = f32::from_le_bytes(*compact);
                let original = f32::from_le_bytes(*original);
                assert!((compact - original).abs() <= 1e-6 + 1e-5 * original.abs());
            }
        }
        let records = actual.as_chunks::<64>().0;
        assert_eq!(records.len(), expected.gradients.len());
        assert!(records.iter().any(|row| row[44..48] != [0; 4]));
        for (record, expected) in records.iter().zip(&expected.gradients) {
            let words = record.as_chunks::<4>().0;
            assert_eq!(words[15], [0; 4]);
            for (actual, expected) in words
                .iter()
                .map(|word| f64::from(f32::from_le_bytes(*word)))
                .zip(
                    expected
                        .mean
                        .into_iter()
                        .chain([0.0])
                        .chain(expected.rotation_wxyz)
                        .chain(expected.scale_log)
                        .chain([expected.opacity_logit])
                        .chain(expected.dc),
                )
            {
                assert!((actual - expected).abs() <= 1e-6 + 1e-5 * expected.abs());
            }
        }

        use crate::gpu_tiles::ProjectionRows;
        use crate::gpu_view_color::ResidentColorAdjoints;
        let active = basis.activate_sh(1);
        let radii = (0..sources)
            .map(|row| (row % 3 != 0).then_some(0.125))
            .collect::<Vec<_>>();
        let range = 1..sources as usize;
        let color = |ctx: &mut GpuContext, raster| {
            crate::GpuViewColor::encode_resident_chunk(
                ctx,
                rows,
                active,
                nalgebra::Vector3::zeros(),
                ProjectionRows::Device(&radii),
                raster,
                range.clone(),
                crate::ViewColorOptions::default(),
                &cancel,
            )
            .unwrap()
        };
        let expected = color(ctx, ResidentColorAdjoints::Host(&host));
        let actual = color(ctx, ResidentColorAdjoints::Device(&device));
        let expected_ticket = ctx
            .readback_buffer(expected.output(), 0, expected.output_bytes())
            .unwrap();
        let actual_ticket = ctx
            .readback_buffer(actual.output(), 0, actual.output_bytes())
            .unwrap();
        let submission = ctx.submit().unwrap();
        ctx.wait(submission, None).unwrap();
        let expected = ctx.map_readback(&expected_ticket).unwrap();
        let actual = ctx.map_readback(&actual_ticket).unwrap();
        assert_eq!(actual, expected);
        let row_stride = (9 + basis.row_floats()) * 4;
        assert!(actual.chunks_exact(row_stride).any(|row| {
            row[36..]
                .as_chunks::<4>()
                .0
                .iter()
                .any(|word| f32::from_le_bytes(*word) != 0.0)
        }));
        assert!(
            actual[(2 * row_stride)..(3 * row_stride)]
                .iter()
                .all(|byte| *byte == 0)
        );

        let Some(compact_device) = compact_device else {
            return;
        };
        let radii_bytes = u64::from(sources) * 4;
        let radii = super::buffer(
            ctx,
            "vjp-test-radii",
            radii_bytes,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let data: Vec<_> = (0..sources)
            .flat_map(|source| {
                if source.is_multiple_of(2) {
                    0.125f32.to_bits()
                } else {
                    u32::MAX
                }
                .to_le_bytes()
            })
            .collect();
        ctx.upload_buffer(&radii, 0, &data).unwrap();
        let projected_color = |ctx: &mut GpuContext, device| {
            crate::GpuViewColor::encode_resident_chunk(
                ctx,
                rows,
                active,
                nalgebra::Vector3::zeros(),
                ProjectionRows::Resident(&radii, sources as usize),
                ResidentColorAdjoints::Device(device),
                range.clone(),
                crate::ViewColorOptions::default(),
                &cancel,
            )
            .unwrap()
        };
        let full_colors = projected_color(ctx, &device);
        let compact_colors = projected_color(ctx, &compact_device);
        let full_ticket = ctx
            .readback_buffer(full_colors.output(), 0, full_colors.output_bytes())
            .unwrap();
        let compact_ticket = ctx
            .readback_buffer(compact_colors.output(), 0, compact_colors.output_bytes())
            .unwrap();
        let submission = ctx.submit().unwrap();
        ctx.wait(submission, None).unwrap();
        let full = ctx.map_readback(&full_ticket).unwrap();
        let compact = ctx.map_readback(&compact_ticket).unwrap();
        for (compact, original) in compact
            .as_chunks::<4>()
            .0
            .iter()
            .zip(full.as_chunks::<4>().0)
        {
            let compact = f32::from_le_bytes(*compact);
            let original = f32::from_le_bytes(*original);
            assert!((compact - original).abs() <= 1e-6 + 1e-5 * original.abs());
        }
    }

    #[test]
    fn raster_footer_rejects_short_readback_and_shader_error() {
        let mut bytes = [0; RASTER_ROW_BYTES as usize];
        assert_eq!(
            raster_counters(&bytes[..60], RASTER_ROW_BYTES)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidArgument,
        );
        bytes[12..16].copy_from_slice(&153u32.to_le_bytes());
        assert_eq!(raster_counters(&bytes, RASTER_ROW_BYTES).unwrap()[3], 153);
        bytes[60] = 1;
        assert_eq!(
            raster_counters(&bytes, RASTER_ROW_BYTES)
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange,
        );
    }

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

    #[test]
    fn decoded_raster_opacity_rows_match_gpu_readback_words_in_source_order() {
        let opacity_words = [0x3f80_0001u32, 0xbf80_0001, 0];
        let mut records = [[0u8; 64]; 4];
        for (record, opacity) in records[..3].iter_mut().zip(opacity_words) {
            record[12..16].copy_from_slice(&opacity.to_le_bytes());
            record[48..52].copy_from_slice(&u32::from(opacity != 0).to_le_bytes());
        }
        records[3][..4].copy_from_slice(&2u32.to_le_bytes());
        records[3][12..16].copy_from_slice(&1u32.to_le_bytes());
        let mut output = decode(records.as_flattened(), 3, 1, 4096, &CancelToken::new()).unwrap();
        output.raster.width = 1;
        output.raster.height = 1;
        output.validate(3).unwrap();
        for (index, (row, bits)) in output
            .raster
            .gradients
            .iter()
            .zip(opacity_words)
            .enumerate()
        {
            assert_eq!(row.source_index as usize, index);
            assert_eq!(
                row.opacity.to_bits(),
                f64::from(f32::from_bits(bits)).to_bits()
            );
        }
    }
}
