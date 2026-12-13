//! GPU WGSL pixel-score → per-source densify accum_weight.
use crate::compositing::{collect_scene_sh0_colors, pack_f32};
use crate::forward::SavedForward;
use crate::gpu_compositing::{RasterInput, RetainedRasterInput};
use crate::raster_score::{
    DensifyAccumMode, RASTER_SCORE_CONTRACT_VERSION, RasterScoreOptions, RasterScoreOutput,
    ScoreArithmetic, ScoreMapIdentity, SourceRasterScore, tile_order_visit_bound,
};
use crate::scene::RenderInput;
use crate::{RenderRequest, TrainingForwardState};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel,
    SpecConstants,
};
use std::mem::size_of;
use std::time::{Duration, Instant};

const WGSL: &str = include_str!("../shaders/raster-score.wgsl");

fn error(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("GPU raster score error")
        .with_context(ContextKey::Field, field)
        .expect("GPU raster score field")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuRasterScoreOptions {
    pub cpu: RasterScoreOptions,
    pub max_gpu_bytes: u64,
}

impl Default for GpuRasterScoreOptions {
    fn default() -> Self {
        Self {
            cpu: RasterScoreOptions::default(),
            max_gpu_bytes: 256 << 20,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RasterScoreMetrics {
    pub adapter: String,
    pub host_peak_bound_bytes: u64,
    pub accounted_peak_bound_bytes: u64,
    pub dispatch_count: u32,
    pub encode_ns: u128,
    pub sync_ns: u128,
}

pub struct GpuRasterScore;

pub struct EncodedRasterScore {
    output: BufferHandle,
    count: u32,
    mode: DensifyAccumMode,
    identity: ScoreMapIdentity,
    extent: (u32, u32),
    peak: u64,
    retained: u64,
}

impl EncodedRasterScore {
    pub fn bytes(&self) -> u64 {
        (u64::from(self.count) + 1) * 32
    }

    pub fn decode_host_bytes(&self) -> u64 {
        self.retained
    }

    /// Borrow the source-indexed sum records for resident refinement.
    pub fn resident_sum_binding(
        &self,
        ctx: &GpuContext,
        count: usize,
    ) -> Result<(&BufferHandle, u64), DomainError> {
        if self.mode != DensifyAccumMode::Sum
            || self.count as usize != count
            || self.output.context_id() != ctx.id()
            || self.output.generation() != ctx.generation()
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "raster_score",
                "resident sum score does not match the device and source count",
            ));
        }
        Ok((&self.output, self.bytes()))
    }

    pub fn append(
        &self,
        ctx: &mut GpuContext,
        publication: &BufferHandle,
        offset: u64,
    ) -> Result<(), DomainError> {
        ctx.copy_buffer(&self.output, 0, publication, offset, self.bytes())
    }

    pub fn decode(
        self,
        bytes: &[u8],
        cancel: &CancelToken,
    ) -> Result<RasterScoreOutput, DomainError> {
        let output = decode(
            bytes,
            self.count,
            self.mode,
            self.identity,
            self.extent.0,
            self.extent.1,
            self.peak,
            self.retained,
            cancel,
        )?;
        output.validate(self.count as usize)?;
        cancel.check()?;
        Ok(output)
    }
}

pub(crate) enum RasterScoreInput<'a> {
    Host(&'a [f32]),
    DeviceAdjoints {
        buffer: &'a BufferHandle,
        square: bool,
    },
}

impl GpuRasterScore {
    #[allow(clippy::too_many_arguments)]
    pub fn run_cancellable(
        ctx: &mut GpuContext,
        request: &RenderRequest,
        state: &TrainingForwardState,
        score_map: &[f32],
        mode: DensifyAccumMode,
        identity: ScoreMapIdentity,
        options: GpuRasterScoreOptions,
        cancel: &CancelToken,
    ) -> Result<(RasterScoreOutput, RasterScoreMetrics), DomainError> {
        Self::run_saved(
            ctx,
            RenderInput::Host(request),
            SavedForward::Full(state),
            None,
            RasterScoreInput::Host(score_map),
            mode,
            identity,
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
        score_map: RasterScoreInput<'_>,
        mode: DensifyAccumMode,
        identity: ScoreMapIdentity,
        options: GpuRasterScoreOptions,
        cancel: &CancelToken,
    ) -> Result<(RasterScoreOutput, RasterScoreMetrics), DomainError> {
        let pending = ctx.pending_resource_counts();
        let result = (|| {
            let (score, mut metrics) = Self::encode_saved(
                ctx,
                request,
                state,
                retained_input,
                score_map,
                mode,
                identity,
                options,
                false,
                cancel,
            )?;
            let ticket = ctx.readback_buffer(&score.output, 0, score.bytes())?;
            let sync = Instant::now();
            let submission = ctx.submit()?;
            ctx.wait(submission, Some(Duration::from_secs(30)))?;
            let bytes = ctx.map_readback(&ticket)?;
            metrics.sync_ns = sync.elapsed().as_nanos();
            Ok((score.decode(&bytes, cancel)?, metrics))
        })();
        if result.is_err()
            && pending.commands == 0
            && pending.buffers == 0
            && pending.stagings == 0
            && pending.textures == 0
        {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_saved(
        ctx: &mut GpuContext,
        request: RenderInput<'_>,
        state: SavedForward<'_>,
        retained_input: Option<&RetainedRasterInput>,
        score_map: RasterScoreInput<'_>,
        mode: DensifyAccumMode,
        identity: ScoreMapIdentity,
        options: GpuRasterScoreOptions,
        append_to_step: bool,
        cancel: &CancelToken,
    ) -> Result<(EncodedRasterScore, RasterScoreMetrics), DomainError> {
        cancel.check()?;
        identity.validate()?;
        request.validate()?;
        if mode == DensifyAccumMode::None {
            return Err(error(
                ErrorCode::InvalidArgument,
                "densify_accum_mode",
                "GPU raster score requires Max/Sum/Avg",
            ));
        }
        let Some((pairs, tiles, tile_size)) = state.raster_shape() else {
            return Err(error(
                ErrorCode::InvalidArgument,
                "state",
                "GPU raster score requires saved intermediates",
            ));
        };
        state.validate_for_request(request)?;
        let n = request.count() as u64;
        let (width, height) = request.extent();
        let m = u64::from(width) * u64::from(height);
        let device_scores = matches!(score_map, RasterScoreInput::DeviceAdjoints { .. });
        match &score_map {
            RasterScoreInput::Host(map) => {
                if map.len() as u64 != m {
                    return Err(error(
                        ErrorCode::InvalidArgument,
                        "score_map",
                        "score map length must equal width*height",
                    ));
                }
                if map.iter().any(|v| !v.is_finite()) {
                    return Err(error(
                        ErrorCode::ValueOutOfRange,
                        "score_map",
                        "score map must be finite",
                    ));
                }
            }
            RasterScoreInput::DeviceAdjoints { .. } if retained_input.is_none() => {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "score_map",
                    "device scores require retained raster input",
                ));
            }
            RasterScoreInput::DeviceAdjoints { .. } => {}
        }
        let visits = match state.raster() {
            Some((_, sorted)) => tile_order_visit_bound(sorted)?,
            None => pairs
                .checked_mul(u64::from(tile_size).pow(2))
                .ok_or_else(|| {
                    error(
                        ErrorCode::ValueOutOfRange,
                        "tile_area_visits",
                        "tile area visit overflow",
                    )
                })?,
        };
        if visits > options.cpu.max_tile_area_visits || m > u64::from(u32::MAX) {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "tile_area_visits",
                "GPU raster score tile-area visit/dimension budget exceeded",
            ));
        }
        let edge = u64::from(tile_size.min(8));
        let groups = if mode == DensifyAccumMode::Max {
            m.div_ceil(64)
        } else {
            let (width, height) = state.extent();
            u64::from(width)
                .div_ceil(edge)
                .checked_mul(u64::from(height).div_ceil(edge))
                .ok_or_else(|| {
                    error(
                        ErrorCode::ValueOutOfRange,
                        "dispatch",
                        "score group overflow",
                    )
                })?
        };
        let invocations = if mode == DensifyAccumMode::Max {
            Some(m)
        } else {
            groups.checked_mul(64)
        }
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "dispatch",
                "score dispatch exceeds u32",
            )
        })?;
        let tail_bytes = m * if device_scores { 32 } else { 4 };
        let input_bytes = 64_u64
            .checked_add(64 * n)
            .and_then(|v| v.checked_add(16 * pairs))
            .and_then(|v| v.checked_add(8 * tiles))
            .and_then(|v| v.checked_add(tail_bytes))
            .ok_or_else(|| error(ErrorCode::ValueOutOfRange, "input", "score pack overflow"))?;
        if input_bytes / 4 > u64::from(u32::MAX) {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "input",
                "score addressing exceeds u32",
            ));
        }
        let output_bytes = (n + 1) * 32;
        // Retained includes score Vec + Avg planar lanes + decode scratch copy.
        let avg_lanes = if mode == DensifyAccumMode::Avg {
            2u64
        } else {
            0
        };
        let retained = n
            .checked_mul(size_of::<SourceRasterScore>() as u64)
            .and_then(|v| v.checked_add(n.checked_mul(avg_lanes.checked_mul(8)?)?))
            .and_then(|v| v.checked_add(output_bytes)) // decode scratch
            .and_then(|v| v.checked_add(512))
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "host_bytes",
                    "raster score retained overflow",
                )
            })?;
        let host_input_bytes = if device_scores { 0 } else { input_bytes };
        let host_peak = host_input_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(output_bytes))
            .and_then(|v| v.checked_add(24 * n)) // borrowed scene -> temporary packed colors
            .and_then(|v| v.checked_add(retained))
            .and_then(|v| v.checked_add(2 * WGSL.len() as u64 + 4096))
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "host_bytes",
                    "raster score host peak overflow",
                )
            })?;
        let gpu_peak = input_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(2 * output_bytes + 4096))
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "gpu_bytes",
                    "raster score GPU peak overflow",
                )
            })?;
        if host_peak > options.cpu.max_host_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "raster score host budget exceeded",
            ));
        }
        ctx.poll_host_lost();
        ctx.device_handle()?;
        if !ctx.backend_is_host() {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "gpu_context",
                "raster score requires real GPU",
            ));
        }
        let pending = ctx.pending_resource_counts();
        if !append_to_step
            && (pending.commands != 0
                || pending.buffers != 0
                || pending.stagings != 0
                || pending.textures != 0)
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "pending_queue",
                "raster score requires empty unsubmitted queue",
            ));
        }
        let current = ctx.resource_accounting();
        let incremental_gpu_peak = retained_input.map_or(gpu_peak, |_| {
            tail_bytes * u64::from(!device_scores) + 4 + 2 * output_bytes + 4096
        });
        let retained_bytes = retained_input.map_or(0, RetainedRasterInput::allocation_bytes);
        if (!device_scores && gpu_peak > options.max_gpu_bytes)
            || retained_bytes + incremental_gpu_peak > options.max_gpu_bytes
            || current
                .active_bytes()
                .checked_add(incremental_gpu_peak)
                .is_none_or(|v| {
                    v > current.budget_limit.unwrap_or(u64::MAX)
                        || (device_scores && v > options.max_gpu_bytes)
                })
        {
            return Err(error(
                ErrorCode::AllocationFailed,
                "gpu_bytes",
                "raster score operation/context budget exceeded",
            ));
        }
        let report = ctx.report().expect("live context");
        let limits = report.device_limits;
        if limits.max_compute_workgroup_storage_size < 768
            || input_bytes > limits.max_storage_buffer_binding_size
            || output_bytes > limits.max_storage_buffer_binding_size
            || groups > u64::from(limits.max_compute_workgroups_per_dimension)
            || (n + 1).div_ceil(64) > u64::from(limits.max_compute_workgroups_per_dimension)
        {
            return Err(error(
                ErrorCode::NoAdapter,
                "gpu_limits",
                "raster score storage/dispatch exceeds device limits",
            ));
        }
        let adapter = format!("{:?}/{}", report.backend, report.adapter.identity.name);
        let mut words = if retained_input.is_some() {
            Vec::new()
        } else {
            let (bins, sorted) = state.raster().ok_or_else(|| {
                error(
                    ErrorCode::InvalidArgument,
                    "state",
                    "device raster score requires its original GPU context",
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
                    "raster score map offset exceeds u32",
                )
            })?;
            words[13] = u32::from(options.cpu.track_max_weight);
            words
        };
        let mut data = Vec::new();
        let input = match score_map {
            RasterScoreInput::Host(map) => {
                words.try_reserve_exact(map.len()).map_err(|_| {
                    error(
                        ErrorCode::AllocationFailed,
                        "input",
                        "score map packing reserve failed",
                    )
                })?;
                for &value in map {
                    cancel.check()?;
                    words.push(pack_f32(f64::from(value))?);
                }
                data.try_reserve_exact(words.len() * 4).map_err(|_| {
                    error(
                        ErrorCode::AllocationFailed,
                        "input",
                        "score byte packing reserve failed",
                    )
                })?;
                for word in words {
                    data.extend_from_slice(&word.to_le_bytes());
                }
                retained_input.map_or(RasterInput::Packed(&data), |input| RasterInput::Retained {
                    input,
                    tail: &data,
                    track_max_weight: Some(options.cpu.track_max_weight),
                })
            }
            RasterScoreInput::DeviceAdjoints { buffer, square } => RasterInput::DeviceTail {
                input: retained_input.expect("validated retained input"),
                tail: buffer,
                tail_bytes,
                score_flags: Some(
                    u32::from(options.cpu.track_max_weight) | 2 | (u32::from(square) << 2),
                ),
            },
        };
        let metrics = RasterScoreMetrics {
            adapter,
            host_peak_bound_bytes: host_peak,
            accounted_peak_bound_bytes: retained_bytes + incremental_gpu_peak,
            dispatch_count: 2,
            encode_ns: 0,
            sync_ns: 0,
        };
        let start = Instant::now();
        let output = encode(
            ctx,
            n as u32,
            m as u32,
            pairs as u32,
            invocations,
            mode as u32,
            input,
            output_bytes,
            cancel,
        )?;
        let metrics = RasterScoreMetrics {
            encode_ns: start.elapsed().as_nanos(),
            ..metrics
        };
        let _ = tiles;
        cancel.check()?;
        Ok((
            EncodedRasterScore {
                output,
                count: n as u32,
                mode,
                identity,
                extent: (width, height),
                peak: host_peak,
                retained,
            },
            metrics,
        ))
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
            .expect("raster score label"),
        size: bytes,
        usage,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode(
    ctx: &mut GpuContext,
    n: u32,
    m: u32,
    pairs: u32,
    invocations: u32,
    mode: u32,
    input: RasterInput<'_>,
    output_bytes: u64,
    cancel: &CancelToken,
) -> Result<BufferHandle, DomainError> {
    cancel.check()?;
    let mut pipelines = Vec::with_capacity(2);
    for entry in ["clear", "raster_score"] {
        pipelines.push(
            ctx.obtain_compute_pipeline(ComputePipelineDesc {
                source: WGSL.to_owned(),
                entry_point: entry.to_owned(),
                spec: SpecConstants::empty(),
                bind_layout_version: 1,
                label: ResourceLabel::parse(&format!(
                    "spirula:render:pipeline:raster-score-{}",
                    entry.replace('_', "-")
                ))
                .expect("raster score label"),
            })?,
        );
    }
    let params = buffer(ctx, "raster-score-params", 16, BufferUsage::UNIFORM_UPLOAD)?;
    let mut params_data = [0u8; 16];
    for (slot, value) in [m, n, pairs, mode].into_iter().enumerate() {
        params_data[slot * 4..slot * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    ctx.upload_buffer(&params, 0, &params_data)?;
    let (input, input_bytes) = input.upload(ctx, "raster-score-input")?;
    let output = buffer(
        ctx,
        "raster-score-output",
        output_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    ctx.dispatch_raster_score(
        &pipelines[0],
        &params,
        &input,
        &output,
        input_bytes,
        output_bytes,
        n + 1,
    )?;
    cancel.check()?;
    ctx.dispatch_raster_score(
        &pipelines[1],
        &params,
        &input,
        &output,
        input_bytes,
        output_bytes,
        invocations,
    )?;
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn decode(
    bytes: &[u8],
    n: u32,
    mode: DensifyAccumMode,
    identity: ScoreMapIdentity,
    width: u32,
    height: u32,
    peak: u64,
    retained: u64,
    cancel: &CancelToken,
) -> Result<RasterScoreOutput, DomainError> {
    cancel.check()?;
    if bytes.len() != (n as usize + 1) * 32 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "readback",
            "raster score readback length mismatch",
        ));
    }
    let records = bytes.as_chunks::<32>().0;
    let decode_words = |record: &[u8; 32]| {
        let mut words = [0u32; 8];
        for (index, bytes) in record.as_chunks::<4>().0.iter().enumerate() {
            words[index] = u32::from_le_bytes(*bytes);
        }
        words
    };
    let global = decode_words(&records[n as usize]);
    if global[7] != 0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "gpu_raster_score",
            "shader reported non-finite score accumulation",
        ));
    }
    let n_usize = n as usize;
    let mut scores = Vec::new();
    scores.try_reserve_exact(n_usize).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "scores",
            "GPU score decode reserve failed",
        )
    })?;
    let mut avg_num = Vec::new();
    let mut avg_den = Vec::new();
    if mode == DensifyAccumMode::Avg {
        avg_num.try_reserve_exact(n_usize).map_err(|_| {
            error(
                ErrorCode::AllocationFailed,
                "avg_num",
                "GPU avg_num decode reserve failed",
            )
        })?;
        avg_den.try_reserve_exact(n_usize).map_err(|_| {
            error(
                ErrorCode::AllocationFailed,
                "avg_den",
                "GPU avg_den decode reserve failed",
            )
        })?;
    }
    for (source, record) in records[..n_usize].iter().enumerate() {
        if source % 256 == 0 {
            cancel.check()?;
        }
        let words = decode_words(record);
        let num = f64::from(f32::from_bits(words[0]));
        let den = f64::from(f32::from_bits(words[1]));
        let max_w = f64::from(f32::from_bits(words[2]));
        let contrib = words[3];
        if !num.is_finite()
            || !den.is_finite()
            || !max_w.is_finite()
            || max_w < 0.0
            || max_w > 1.0001
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "refinement",
                "invalid GPU raster score record",
            ));
        }
        let accum = match mode {
            DensifyAccumMode::Avg => {
                avg_num.push(num);
                avg_den.push(den);
                if den > 0.0 {
                    f64::from(num as f32 / den as f32)
                } else {
                    0.0
                }
            }
            _ => num,
        };
        scores.push(SourceRasterScore {
            source_index: source as u32,
            accum_weight: accum,
            max_weight: max_w,
            contributing_pixels: contrib,
        });
    }
    cancel.check()?;
    let capacity_retained = (scores.capacity() * size_of::<SourceRasterScore>()
        + (avg_num.capacity() + avg_den.capacity()) * size_of::<f64>()
        + 512) as u64;
    let out = RasterScoreOutput {
        contract_version: RASTER_SCORE_CONTRACT_VERSION,
        mode,
        identity,
        arithmetic: ScoreArithmetic::DeviceF32,
        width,
        height,
        scores,
        avg_num,
        avg_den,
        processed_pixels: u64::from(global[3]),
        processed_layers: u64::from(global[0]),
        cutoff_skipped_layers: u64::from(global[1]),
        early_out_pixels: u64::from(global[2]),
        retained_host_bytes: retained.max(capacity_retained),
        host_peak_bound_bytes: peak.max(retained.max(capacity_retained)),
    };
    out.validate(n_usize)?;
    Ok(out)
}
