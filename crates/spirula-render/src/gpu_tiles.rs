//! Synchronous, headless P4-F03 GPU execution through opaque resource handles.
use crate::scene::{RenderInput, ResidentRenderFrame};
use crate::tiles::{RECORD_WORDS, error, finish, validate_input};
use crate::{
    DeviceModelRows, PackedSplatData, ProjectedTileSplat, RenderRequest, TileBins,
    TileBuildOptions, TilePair, TrainingTileMask,
};
use spirula_core::{CancelToken, DomainError, ErrorCode, mat3_row_major, quat_wxyz, vec3_array};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, ComputePipelineHandle, GpuContext,
    ResourceLabel, SpecConstants,
};
use std::time::{Duration, Instant};
const SOURCE: &str = concat!(
    include_str!("../shaders/projection-tiles.wgsl"),
    include_str!("../shaders/ellipse-binning.inc.wgsl")
);
const TILE_SCAN_BLOCK_SIZE: u32 = 1024;
const PROJECTION_SUMMARY_BYTES: u64 = 20;
const COMPACT_SUMMARY_BYTES: u64 = 24;

fn projection_partial_bytes(count: u32) -> u64 {
    u64::from(count.div_ceil(64)) * PROJECTION_SUMMARY_BYTES
}

pub(crate) fn tile_gpu_peaks(n: u32, pairs: u64) -> Result<(u64, u64), DomainError> {
    let steps = if n <= 1 {
        0
    } else {
        32 - (n - 1).leading_zeros()
    };
    let records = u64::from(n) * (RECORD_WORDS * 4) as u64;
    let first = records * 5 + 256 + 32 * u64::from(steps + 1);
    let second = pairs
        .checked_mul(16)
        .and_then(|bytes| bytes.checked_add(records + 32))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "gpu_bytes",
                "tile emission bound overflow",
            )
        })?;
    Ok((first, second))
}

#[derive(Clone, Debug)]
pub struct TileBuildMetrics {
    pub intersection_peak: u64,
    pub scan_scratch_bytes: u64,
    /// Upper bound for this call's GPU buffers + staging; not physical VRAM.
    pub accounted_peak_bound_bytes: u64,
    pub projection_scan_encode_ns: u128,
    pub count_sync_ns: u128,
    pub emission_sync_ns: u128,
    pub dispatch_count: u32,
    pub adapter: String,
}
pub struct GpuTileBuilder;

pub(crate) struct DeviceTiles {
    pub projection: ResidentProjection,
    pub compact_raster: Option<CompactRasterLayout>,
    pub source_count: u32,
    pub records: BufferHandle,
    pub intersections: BufferHandle,
    pub pair_count: u32,
    pub bin_size: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub raster_tests: u64,
}

#[derive(Clone)]
pub(crate) struct CompactRasterLayout {
    slots: BufferHandle,
    sources: u32,
    pub visible: u32,
}

impl CompactRasterLayout {
    pub(crate) fn new(slots: BufferHandle, sources: u32, visible: u32) -> Self {
        Self {
            slots,
            sources,
            visible,
        }
    }

    pub(crate) fn bytes_for(sources: u32) -> u64 {
        (u64::from(sources) + u64::from(sources.div_ceil(64))) * 4
    }

    pub(crate) fn binding(&self) -> (&BufferHandle, u64) {
        (&self.slots, Self::bytes_for(self.sources))
    }
}

pub(crate) enum ResidentProjection {
    Host(Vec<Option<f32>>),
    Gpu(BufferHandle, usize),
}

impl std::fmt::Debug for ResidentProjection {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Host(rows) => fmt.debug_tuple("Host").field(rows).finish(),
            Self::Gpu(_, count) => fmt.debug_tuple("Gpu").field(count).finish(),
        }
    }
}

impl ResidentProjection {
    pub(crate) fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Host(_) => 0,
            Self::Gpu(_, count) => *count as u64 * 4,
        }
    }

    pub(crate) fn rows(&self) -> ProjectionRows<'_> {
        match self {
            Self::Host(rows) => ProjectionRows::Device(rows),
            Self::Gpu(buffer, count) => ProjectionRows::Resident(buffer, *count),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ProjectionRows<'a> {
    Host(&'a [Option<ProjectedTileSplat>]),
    Device(&'a [Option<f32>]),
    Resident(&'a BufferHandle, usize),
}

impl ProjectionRows<'_> {
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Host(rows) => rows.len(),
            Self::Device(rows) => rows.len(),
            Self::Resident(_, count) => count,
        }
    }

    pub(crate) fn radius(self, index: usize) -> Option<f32> {
        match self {
            Self::Host(rows) => rows.get(index)?.map(|row| row.normalized_radius as f32),
            Self::Device(rows) => *rows.get(index)?,
            Self::Resident(..) => unreachable!("resident radii require a GPU consumer"),
        }
    }
}

enum TileOutput {
    Host(Box<TileBins>, TileBuildMetrics),
    Device(DeviceTiles),
}

impl GpuTileBuilder {
    pub fn build_empty(
        context: &mut GpuContext,
        width: u32,
        height: u32,
        options: TileBuildOptions,
    ) -> Result<(TileBins, TileBuildMetrics), DomainError> {
        let bins = TileBins::empty(width, height, options)?;
        context.poll_host_lost();
        context.device_handle()?;
        if !context.backend_is_host() {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "gpu_context",
                "projection tiles need a real GPU",
            ));
        }
        let report = context
            .report()
            .ok_or_else(|| error(ErrorCode::DeviceLost, "context", "missing device"))?;
        Ok((
            bins,
            TileBuildMetrics {
                intersection_peak: 0,
                scan_scratch_bytes: 0,
                accounted_peak_bound_bytes: 0,
                projection_scan_encode_ns: 0,
                count_sync_ns: 0,
                emission_sync_ns: 0,
                dispatch_count: 0,
                adapter: format!("{:?}/{}", report.backend, report.adapter.identity.name),
            },
        ))
    }
    pub fn build(
        context: &mut GpuContext,
        request: &RenderRequest,
        options: TileBuildOptions,
    ) -> Result<(TileBins, TileBuildMetrics), DomainError> {
        Self::build_cancellable(context, request, options, &CancelToken::new())
    }
    /// The call exclusively owns the pending queue until completion. Existing
    /// in-flight work is allowed; unrelated unsubmitted work is rejected intact.
    pub fn build_cancellable(
        context: &mut GpuContext,
        request: &RenderRequest,
        options: TileBuildOptions,
        cancel: &CancelToken,
    ) -> Result<(TileBins, TileBuildMetrics), DomainError> {
        Self::build_with_training_tile_mask(context, request, options, None, cancel)
    }

    pub fn build_with_training_tile_mask(
        context: &mut GpuContext,
        request: &RenderRequest,
        options: TileBuildOptions,
        mask: Option<TrainingTileMask>,
        cancel: &CancelToken,
    ) -> Result<(TileBins, TileBuildMetrics), DomainError> {
        Self::build_training(context, request, options, mask, None, cancel)
    }

    pub(crate) fn build_training(
        context: &mut GpuContext,
        request: &RenderRequest,
        options: TileBuildOptions,
        mask: Option<TrainingTileMask>,
        device_rows: Option<DeviceModelRows<'_>>,
        cancel: &CancelToken,
    ) -> Result<(TileBins, TileBuildMetrics), DomainError> {
        match Self::build_impl(
            context,
            RenderInput::Host(request),
            options,
            mask,
            device_rows,
            cancel,
        )? {
            TileOutput::Host(bins, metrics) => Ok((*bins, metrics)),
            TileOutput::Device(_) => unreachable!("host tiles requested"),
        }
    }

    pub(crate) fn build_device(
        context: &mut GpuContext,
        request: &ResidentRenderFrame,
        options: TileBuildOptions,
        rows: DeviceModelRows<'_>,
        cancel: &CancelToken,
    ) -> Result<DeviceTiles, DomainError> {
        match Self::build_impl(
            context,
            RenderInput::Resident(request),
            options,
            None,
            Some(rows),
            cancel,
        )? {
            TileOutput::Device(tiles) => Ok(tiles),
            TileOutput::Host(..) => unreachable!("device tiles requested"),
        }
    }

    fn build_impl(
        context: &mut GpuContext,
        request: RenderInput<'_>,
        options: TileBuildOptions,
        mask: Option<TrainingTileMask>,
        device_rows: Option<DeviceModelRows<'_>>,
        cancel: &CancelToken,
    ) -> Result<TileOutput, DomainError> {
        validate_input(request)?;
        let (width, height) = request.extent();
        let options = if let Some(mask) = &mask {
            mask.validate_grid(width, height, options.tile_size)?;
            options.debit_mask_host(2 * mask.host_bytes())?
        } else {
            options
        };
        let grid = options.dimensions(width, height, request.count())?;
        cancelled(cancel)?;
        let pending = context.pending_resource_counts();
        if pending.commands != 0
            || pending.stagings != 0
            || pending.buffers != 0
            || pending.textures != 0
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "pending_queue",
                "projection tiles require an empty unsubmitted queue",
            ));
        }
        context.poll_host_lost();
        context.device_handle()?;
        if !context.backend_is_host() {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "gpu_context",
                "projection tiles need a real GPU",
            ));
        }
        let result = execute(context, request, options, grid, mask, device_rows, cancel);
        // Admission above and exclusive &mut guarantee that this removes only
        // this operation's unsubmitted commands. Accepted work stays context-owned.
        if result.is_err() {
            context.abandon_unsubmitted_pending();
        }
        result
    }
}
fn cancelled(token: &CancelToken) -> Result<(), DomainError> {
    if token.is_cancelled() {
        Err(error(
            ErrorCode::Canceled,
            "projection_tiles",
            "tile build cancelled",
        ))
    } else {
        Ok(())
    }
}
fn label(name: &str) -> ResourceLabel {
    ResourceLabel::parse(&format!("spirula:render:buffer:{name}")).expect("static tile label")
}
fn buffer(
    ctx: &mut GpuContext,
    name: &str,
    bytes: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_buffer(BufferDesc {
        label: label(name),
        size: bytes,
        usage,
    })
}
fn pipeline(ctx: &mut GpuContext, entry: &str) -> Result<ComputePipelineHandle, DomainError> {
    ctx.obtain_compute_pipeline(ComputePipelineDesc {
        source: SOURCE.to_owned(),
        entry_point: entry.to_owned(),
        spec: SpecConstants::empty(),
        bind_layout_version: 2,
        label: ResourceLabel::parse(&format!(
            "spirula:render:pipeline:tiles-{}",
            entry.replace('_', "-")
        ))
        .expect("pipeline label"),
    })
}
fn params(
    ctx: &mut GpuContext,
    n: u32,
    stride: u32,
    tx: u32,
    masked: bool,
) -> Result<BufferHandle, DomainError> {
    upload_params(ctx, [n, stride, tx, u32::from(masked)])
}

fn upload_params(ctx: &mut GpuContext, words: [u32; 4]) -> Result<BufferHandle, DomainError> {
    let handle = buffer(ctx, "tile-params", 16, BufferUsage::UNIFORM_UPLOAD)?;
    let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    ctx.upload_buffer(&handle, 0, &bytes)?;
    Ok(handle)
}
fn preflight(
    ctx: &GpuContext,
    options: TileBuildOptions,
    additional: u64,
) -> Result<(), DomainError> {
    let snapshot = ctx.resource_accounting();
    if additional > options.max_gpu_bytes
        || snapshot
            .current_bytes
            .checked_add(additional)
            .is_none_or(|v| snapshot.budget_limit.is_some_and(|b| v > b))
    {
        return Err(error(
            ErrorCode::AllocationFailed,
            "gpu_budget",
            "projection-tile peak exceeds explicit/accounted GPU budget",
        ));
    }
    Ok(())
}
fn wait_map(
    ctx: &mut GpuContext,
    ticket: &spirula_gpu::ReadbackTicket,
) -> Result<Vec<u8>, DomainError> {
    let submission = ctx.submit()?;
    // Bounded first wait; accepted resources remain retained by context on a
    // timeout, never released while device work may still reference them.
    ctx.wait(submission, Some(Duration::from_secs(30)))?;
    ctx.map_readback(ticket)
}
fn projection_flags(header: &mut [f64; 32], ellipse: bool, policy: crate::ProjectionPolicy) {
    header[20] = f64::from(u8::from(ellipse));
    // Device rows can accompany a host snapshot, so the entry point cannot
    // select the policy. Both camera headers have the same reserved word.
    header[21] = f64::from(u8::from(policy == crate::ProjectionPolicy::NativeTraining));
}

fn execute(
    ctx: &mut GpuContext,
    request: RenderInput<'_>,
    options: TileBuildOptions,
    (tx, ty): (u32, u32),
    mask: Option<TrainingTileMask>,
    device_rows: Option<DeviceModelRows<'_>>,
    cancel: &CancelToken,
) -> Result<TileOutput, DomainError> {
    let n = request.count() as u32;
    let device_scan = matches!(request, RenderInput::Resident(frame) if frame.device_radii);
    let compact_raster = device_scan
        && matches!(options.tile_size, 8 | 16)
        && std::env::var_os("SPIRULA_COMPACT_RASTER_GRADIENTS").is_some_and(|value| value == "1")
        && ctx
            .report()
            .is_some_and(|report| report.device_limits.max_storage_buffers_per_shader_stage >= 5);
    let steps = if n <= 1 {
        0
    } else {
        32 - (n - 1).leading_zeros()
    };
    let record_bytes = u64::from(n) * (RECORD_WORDS * 4) as u64;
    let mask_bytes = mask
        .as_ref()
        .map_or(0, |mask| mask.words().len() as u64 * 4);
    let input_bytes =
        128 + if device_rows.is_some() {
            0
        } else {
            u64::from(n) * 64
        } + mask_bytes;
    let emit_input_bytes = record_bytes + mask_bytes;
    let first_peak = if device_scan {
        record_bytes
            + 2 * input_bytes
            + u64::from(n) * 4
            + projection_partial_bytes(n)
            + 2 * PROJECTION_SUMMARY_BYTES
            + 3 * 32
            + if compact_raster {
                CompactRasterLayout::bytes_for(n) + 4 * u64::from(n.div_ceil(64)) + 8
            } else {
                0
            }
    } else {
        let (first_peak, _) = tile_gpu_peaks(n, 0)?;
        first_peak + 3 * mask_bytes
            - if device_rows.is_some() {
                u64::from(n) * 128
            } else {
                0
            }
    };
    preflight(ctx, options, first_peak)?;
    let report = ctx
        .report()
        .ok_or_else(|| error(ErrorCode::DeviceLost, "context", "missing device"))?;
    let max_storage = report.device_limits.max_storage_buffer_binding_size;
    if (record_bytes + 128).max(input_bytes).max(emit_input_bytes) > max_storage
        || input_bytes.max(emit_input_bytes) > report.device_limits.max_buffer_size
        || (mask.is_some() && input_bytes.max(emit_input_bytes) / 4 > u64::from(u32::MAX))
        || n.div_ceil(64) > report.device_limits.max_compute_workgroups_per_dimension
    {
        return Err(error(
            ErrorCode::NoAdapter,
            "gpu_limits",
            "projection input or dispatch exceeds enabled limits",
        ));
    }
    let adapter = format!("{:?}/{}", report.backend, report.adapter.identity.name);
    let mut input = Vec::<u8>::with_capacity(input_bytes as usize);
    let mut header = [0f64; 32];
    let camera = request.camera();
    let thresholds = request.thresholds();
    header[..9].copy_from_slice(&mat3_row_major(&camera.pose().rotation().transpose()));
    header[9..12].copy_from_slice(&vec3_array(&camera.pose().translation()));
    header[12..16].copy_from_slice(&camera.intrinsics());
    header[16] = f64::from(camera.width());
    header[17] = f64::from(camera.height());
    header[18] = f64::from(options.tile_size);
    header[19] = thresholds.alpha_cutoff;
    projection_flags(
        &mut header,
        device_scan && matches!(options.tile_size, 8 | 16),
        request.projection_policy(),
    );
    for value in header {
        if value != 0.0 && (value as f32) == 0.0 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "camera",
                "nonzero camera input underflows f32",
            ));
        }
        let value = value as f32;
        if !value.is_finite() {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "camera",
                "camera not representable in f32",
            ));
        }
        input.extend_from_slice(&value.to_le_bytes());
    }
    if (thresholds.alpha_cutoff as f32) <= 0.0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "alpha_cutoff",
            "cutoff underflows f32",
        ));
    }
    if device_rows.is_none() {
        let request = request.host()?;
        for splat in request.scene.splats() {
            for value in vec3_array(&splat.mean())
                .into_iter()
                .chain(vec3_array(&splat.scale_log()))
                .chain(quat_wxyz(&splat.rotation()))
            {
                if value != 0.0 && (value as f32) == 0.0 {
                    return Err(error(
                        ErrorCode::ValueOutOfRange,
                        "splat_value",
                        "nonzero projection input underflows f32",
                    ));
                }
            }
        }
        let mut packed = PackedSplatData::from_scene(&request.scene)?;
        if request.native_storage() {
            for i in 0..request.scene.len() {
                for (j, value) in request.quaternion(i).into_iter().enumerate() {
                    packed.bytes[i * 64 + 16 + j * 4..i * 64 + 20 + j * 4]
                        .copy_from_slice(&(value as f32).to_le_bytes());
                }
            }
        }
        if packed.splat_count != n as usize || packed.bytes.len() != n as usize * 64 {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "splat_bytes",
                "splat count/byte length mismatch",
            ));
        }
        input.extend_from_slice(&packed.bytes);
        drop(packed);
    }
    if let Some(mask) = &mask {
        for word in mask.words() {
            input.extend_from_slice(&word.to_le_bytes());
        }
    }
    let project_pipe = pipeline(
        ctx,
        if device_rows.is_some() {
            "project_resident"
        } else {
            "project"
        },
    )?;
    let source = buffer(
        ctx,
        "tile-input",
        input.len() as u64,
        BufferUsage::STORAGE_COPY,
    )?;
    let (a_bytes, b_bytes) = if steps.is_multiple_of(2) {
        (emit_input_bytes, record_bytes)
    } else {
        (record_bytes, emit_input_bytes)
    };
    let mut a = buffer(ctx, "tile-scan-a", a_bytes, BufferUsage::STORAGE_COPY)?;
    let legacy_scan = if device_scan {
        None
    } else {
        Some((
            pipeline(ctx, "scan")?,
            pipeline(ctx, "emit")?,
            buffer(ctx, "tile-scan-b", b_bytes, BufferUsage::STORAGE_COPY)?,
        ))
    };
    let encode = Instant::now();
    ctx.upload_buffer(&source, 0, &input)?;
    let uniform = params(
        ctx,
        n,
        device_rows.map_or(0, |rows| rows.stride),
        tx,
        mask.is_some(),
    )?;
    if let Some(rows) = device_rows {
        ctx.dispatch_resident_render(
            &project_pipe,
            &uniform,
            (rows.buffer, rows.bytes),
            (&a, record_bytes),
            (&source, input_bytes),
            n,
        )?;
    } else {
        ctx.dispatch_projection_tiles(
            &project_pipe,
            &uniform,
            &source,
            &a,
            input_bytes,
            record_bytes,
            n,
        )?;
    }
    #[cfg(feature = "staged-observation")]
    if crate::staged_observation::enabled() {
        // Capture projection output before the scan reuses the count lane.
        let ticket = ctx.readback_buffer(&a, 0, record_bytes)?;
        let raw = wait_map(ctx, &ticket)?;
        crate::staged_observation::emit(crate::staged_observation::Sample::Screen(&raw))?;
    }
    if let RenderInput::Resident(frame) = request
        && device_scan
    {
        drop(source);
        drop(uniform);
        drop(input);
        return finish_device(ctx, frame, options, a, (tx, ty), compact_raster, cancel);
    }
    let (scan_pipe, emit_pipe, mut b) =
        legacy_scan.expect("materialized projection scan resources");
    let mut uniforms = vec![uniform];
    let mut stride = 1u32;
    while stride < n {
        cancelled(cancel)?;
        let uniform = params(ctx, n, stride, tx, false)?;
        ctx.dispatch_projection_tiles(&scan_pipe, &uniform, &a, &b, record_bytes, record_bytes, n)?;
        uniforms.push(uniform);
        std::mem::swap(&mut a, &mut b);
        stride *= 2;
    }
    let projection_scan_encode_ns = encode.elapsed().as_nanos();
    if let RenderInput::Resident(frame) = request {
        drop(b);
        drop(source);
        drop(uniforms);
        drop(input);
        return finish_device(ctx, frame, options, a, (tx, ty), false, cancel);
    }
    let request = request.host()?;
    let sync = Instant::now();
    let ticket = ctx.readback_buffer(&a, 0, record_bytes)?;
    let raw = wait_map(ctx, &ticket)?;
    let count_sync_ns = sync.elapsed().as_nanos();
    drop(ticket);
    drop(b);
    drop(source);
    drop(uniforms);
    drop(input);
    cancelled(cancel)?;
    let words: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| u32::from_le_bytes(*v))
        .collect();
    drop(raw);
    let mut projected = Vec::with_capacity(n as usize);
    let mut offsets = Vec::with_capacity(n as usize);
    for (i, r) in words.as_chunks::<RECORD_WORDS>().0.iter().enumerate() {
        let f = |k: usize| f64::from(f32::from_bits(r[k]));
        if r[15] > 1 {
            let stage = match r[15] {
                2 => format!("depth={} is nonfinite", f(2)),
                3 => format!(
                    "invalid projected geometry: pixel={:?} depth={} ray_depth={} radius={:?} covariance={:?} opacity={} determinant={}",
                    [f(0), f(1)],
                    f(2),
                    f(3),
                    [f(4), f(5)],
                    [f(6), f(7), f(8)],
                    f(9),
                    f(16),
                ),
                4 => format!(
                    "invalid normalized radius: value={} world_radius={} distance={} opacity={}",
                    f(16),
                    f(4),
                    f(5),
                    f(9),
                ),
                status => format!("unexpected projection record status {status}"),
            };
            if device_rows.is_some() {
                return Err(error(
                    ErrorCode::ValueOutOfRange,
                    "gpu_projection",
                    format!("GPU projection rejected resident source {i}: {stage}"),
                ));
            }
            let splat = &request.scene.splats()[i];
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "gpu_projection",
                format!(
                    "GPU projection rejected source {i}: {stage}; mean={:?} log_scale={:?} quaternion={:?} source_opacity={} intrinsics={:?} camera={:?}",
                    vec3_array(&splat.mean()),
                    vec3_array(&splat.scale_log()),
                    request.quaternion(i),
                    splat.opacity(),
                    request.camera.intrinsics(),
                    request.camera.pose(),
                ),
            ));
        }
        offsets.push(r[14]);
        projected.push(if r[15] == 0 {
            None
        } else {
            Some(ProjectedTileSplat {
                source_index: i,
                pixel: [f(0), f(1)],
                depth: f(2),
                ray_depth: f(3),
                radius_px: [f(4), f(5)],
                normalized_radius: f(16),
                covariance: [f(6), f(7), f(8)],
                opacity: f(9),
                tile_bounds: [r[10], r[11], r[12], r[13]],
            })
        });
    }
    let total = u64::from(*offsets.last().expect("nonempty render scene"));
    drop(words);
    options.pair_preflight(total, n as usize)?;
    let (_, second_peak) = tile_gpu_peaks(n, total)?;
    let second_peak = second_peak + mask_bytes + if total > 0 { mask_bytes } else { 0 };
    if second_peak > options.max_gpu_bytes {
        return Err(error(
            ErrorCode::AllocationFailed,
            "gpu_budget",
            "emission operation peak exceeds explicit GPU budget",
        ));
    }
    preflight(ctx, options, second_peak - emit_input_bytes)?;
    if total * 8 > max_storage {
        return Err(error(
            ErrorCode::NoAdapter,
            "gpu_limits",
            "intersection storage exceeds enabled limits",
        ));
    }
    let mut pairs = Vec::with_capacity(total as usize);
    let emission = Instant::now();
    if total > 0 {
        let out = buffer(ctx, "tile-pairs", total * 8, BufferUsage::STORAGE_COPY)?;
        if let Some(mask) = &mask {
            let data: Vec<_> = mask
                .words()
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            ctx.upload_buffer(&a, record_bytes, &data)?;
        }
        let uniform = params(ctx, n, 0, tx, mask.is_some())?;
        ctx.dispatch_projection_tiles(
            &emit_pipe,
            &uniform,
            &a,
            &out,
            emit_input_bytes,
            total * 8,
            n,
        )?;
        let ticket = ctx.readback_buffer(&out, 0, total * 8)?;
        let bytes = wait_map(ctx, &ticket)?;
        for pair in bytes.as_chunks::<8>().0 {
            pairs.push(TilePair {
                tile_id: u32::from_le_bytes(pair[..4].try_into().expect("tile")) as usize,
                source_index: u32::from_le_bytes(pair[4..].try_into().expect("source")) as usize,
            });
        }
    }
    let emission_sync_ns = emission.elapsed().as_nanos();
    cancelled(cancel)?;
    let bins = finish(
        request.camera.width(),
        request.camera.height(),
        options,
        projected,
        offsets,
        pairs,
        request.thresholds.alpha_cutoff,
        mask,
    )?;
    Ok(TileOutput::Host(
        Box::new(bins),
        TileBuildMetrics {
            intersection_peak: total,
            scan_scratch_bytes: record_bytes * 2 + mask_bytes,
            accounted_peak_bound_bytes: first_peak.max(second_peak),
            projection_scan_encode_ns,
            count_sync_ns,
            emission_sync_ns,
            dispatch_count: 1 + steps + u32::from(total > 0),
            adapter,
        },
    ))
}

fn finish_device(
    ctx: &mut GpuContext,
    request: &ResidentRenderFrame,
    options: TileBuildOptions,
    records: BufferHandle,
    (tiles_x, tiles_y): (u32, u32),
    compact_raster: bool,
    cancel: &CancelToken,
) -> Result<TileOutput, DomainError> {
    let count = request.count as u32;
    let record_bytes = u64::from(count) * (RECORD_WORDS * 4) as u64;
    let (projection, compact_raster, pair_count, raster_tests) = read_projection_metadata(
        ctx,
        request,
        options,
        &records,
        record_bytes,
        compact_raster,
        cancel,
    )?;
    let projection_bytes = projection.gpu_bytes()
        + compact_raster
            .as_ref()
            .map_or(0, |layout| layout.binding().1);
    let pair_bytes = u64::from(pair_count.max(1)) * 8;
    let scan_blocks = count.div_ceil(TILE_SCAN_BLOCK_SIZE);
    let block_bytes = u64::from(scan_blocks) * 4;
    let offset_bytes = u64::from(count) * 4 + block_bytes;
    let scan_bytes = if request.device_radii && pair_count > 0 {
        offset_bytes + block_bytes
    } else {
        0
    };
    let emission_bytes = pair_bytes + scan_bytes + 64;
    preflight(ctx, options, emission_bytes)?;
    if record_bytes + projection_bytes + emission_bytes > options.max_gpu_bytes {
        return Err(error(
            ErrorCode::AllocationFailed,
            "gpu_budget",
            "resident emission exceeds operation budget",
        ));
    }
    let limits = ctx.report().expect("live device").device_limits;
    if pair_bytes
        > limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
    {
        return Err(error(
            ErrorCode::NoAdapter,
            "gpu_limits",
            "resident intersections exceed enabled limits",
        ));
    }
    let intersections = buffer(ctx, "tile-pairs", pair_bytes, BufferUsage::STORAGE_COPY)?;
    if pair_count > 0 && request.device_radii {
        let cutoff = if matches!(options.tile_size, 8 | 16) {
            (request.thresholds.alpha_cutoff as f32).to_bits()
        } else {
            0
        };
        let parameters = upload_params(ctx, [count, scan_blocks, 0, 0])?;
        let offsets = buffer(ctx, "tile-offsets", offset_bytes, BufferUsage::STORAGE_COPY)?;
        let totals = buffer(
            ctx,
            "tile-block-totals",
            block_bytes,
            BufferUsage::STORAGE_COPY,
        )?;
        let local = pipeline(ctx, "scan_tile_counts")?;
        ctx.dispatch_resident_render(
            &local,
            &parameters,
            (&records, record_bytes),
            (&offsets, offset_bytes),
            (&totals, block_bytes),
            scan_blocks * 64,
        )?;
        if scan_blocks > 1 {
            let bases = pipeline(ctx, "scan_tile_blocks")?;
            ctx.dispatch_projection_tiles(
                &bases,
                &parameters,
                &totals,
                &offsets,
                block_bytes,
                offset_bytes,
                64,
            )?;
        }
        let emit = pipeline(ctx, "emit_tile_offsets")?;
        let parameters = upload_params(ctx, [count, options.tile_size, tiles_x, cutoff])?;
        ctx.dispatch_resident_render(
            &emit,
            &parameters,
            (&records, record_bytes),
            (&intersections, pair_bytes),
            (&offsets, offset_bytes),
            count,
        )?;
    } else if pair_count > 0 {
        let emit = pipeline(ctx, "emit")?;
        let parameters = params(ctx, count, 0, tiles_x, false)?;
        ctx.dispatch_projection_tiles(
            &emit,
            &parameters,
            &records,
            &intersections,
            record_bytes,
            pair_bytes,
            count,
        )?;
    }
    Ok(TileOutput::Device(DeviceTiles {
        projection,
        compact_raster,
        source_count: count,
        records,
        intersections,
        pair_count,
        bin_size: options.tile_size,
        tiles_x,
        tiles_y,
        raster_tests,
    }))
}

type ProjectionMetadata = (ResidentProjection, Option<CompactRasterLayout>, u32, u64);

fn read_projection_metadata(
    ctx: &mut GpuContext,
    request: &ResidentRenderFrame,
    options: TileBuildOptions,
    records: &BufferHandle,
    record_bytes: u64,
    compact_raster: bool,
    cancel: &CancelToken,
) -> Result<ProjectionMetadata, DomainError> {
    let count = request.count as u32;
    let metadata_bytes = if compact_raster {
        COMPACT_SUMMARY_BYTES
    } else if request.device_radii {
        PROJECTION_SUMMARY_BYTES
    } else {
        u64::from(count) * 12 + 4
    };
    let groups = count.div_ceil(64);
    let partial_bytes = if compact_raster {
        u64::from(groups) * COMPACT_SUMMARY_BYTES
    } else {
        projection_partial_bytes(count)
    };
    let slots_bytes = CompactRasterLayout::bytes_for(count) * u64::from(compact_raster);
    let radius_bytes = u64::from(count) * 4;
    let reduction_bytes = if request.device_radii {
        partial_bytes + radius_bytes + slots_bytes + 32
    } else {
        0
    };
    preflight(ctx, options, 2 * metadata_bytes + reduction_bytes + 32)?;
    let metadata = buffer(
        ctx,
        "tile-metadata",
        metadata_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    let parameters = upload_params(
        ctx,
        [
            count,
            request.camera.width(),
            request.camera.height(),
            options.tile_size,
        ],
    )?;
    let slots = compact_raster
        .then(|| {
            buffer(
                ctx,
                "tile-visible-slots",
                slots_bytes,
                BufferUsage::STORAGE_COPY,
            )
        })
        .transpose()?;
    let radii = if request.device_radii {
        let partial = buffer(
            ctx,
            "tile-metadata-partials",
            partial_bytes,
            BufferUsage::STORAGE_COPY,
        )?;
        let radii = buffer(
            ctx,
            "tile-device-radii",
            radius_bytes,
            BufferUsage::STORAGE_COPY,
        )?;
        if let Some(slots) = &slots {
            let compact = pipeline(ctx, "projection_compact_metadata")?;
            ctx.dispatch_compact_raster(
                &compact,
                &parameters,
                (records, record_bytes),
                (&partial, partial_bytes),
                (&radii, radius_bytes),
                (slots, slots_bytes),
                count,
            )?;
            let reduce = pipeline(ctx, "projection_reduce_compact_metadata")?;
            let reduce_params = upload_params(ctx, [groups, count, 0, 0])?;
            ctx.dispatch_resident_render(
                &reduce,
                &reduce_params,
                (&partial, partial_bytes),
                (&metadata, metadata_bytes),
                (slots, slots_bytes),
                64,
            )?;
        } else {
            let compact = pipeline(ctx, "projection_device_metadata")?;
            ctx.dispatch_resident_render(
                &compact,
                &parameters,
                (records, record_bytes),
                (&partial, partial_bytes),
                (&radii, radius_bytes),
                count,
            )?;
            let reduce = pipeline(ctx, "projection_reduce_metadata")?;
            let reduce_params = upload_params(ctx, [groups, 0, 0, 0])?;
            ctx.dispatch_projection_tiles(
                &reduce,
                &reduce_params,
                &partial,
                &metadata,
                partial_bytes,
                metadata_bytes,
                64,
            )?;
        }
        Some(radii)
    } else {
        let compact = pipeline(ctx, "projection_metadata")?;
        ctx.dispatch_projection_tiles(
            &compact,
            &parameters,
            records,
            &metadata,
            record_bytes,
            metadata_bytes,
            count,
        )?;
        None
    };
    let timing = ctx.stage_timing_active();
    let copy_started = timing.then(Instant::now);
    let ticket = ctx.readback_buffer(&metadata, 0, metadata_bytes)?;
    if let Some(start) = copy_started {
        ctx.record_host_stage_timing("projection_metadata_copy_encode", start);
    }
    let submit_started = timing.then(Instant::now);
    let submission = ctx.submit()?;
    if let Some(start) = submit_started {
        ctx.record_host_stage_timing("projection_metadata_submit", start);
    }
    let wait_started = timing.then(Instant::now);
    ctx.wait(submission, Some(Duration::from_secs(30)))?;
    if let Some(start) = wait_started {
        ctx.record_host_stage_timing("projection_metadata_wait", start);
    }
    let map_started = timing.then(Instant::now);
    let bytes = ctx.map_readback(&ticket)?;
    if let Some(start) = map_started {
        ctx.record_host_stage_timing("projection_metadata_map", start);
    }
    drop(ticket);
    drop(metadata);
    drop(parameters);
    let decode_started = timing.then(Instant::now);
    let summary = if compact_raster { &bytes[..20] } else { &bytes };
    let (rows, total) = summary.split_at(summary.len() - 4);
    let pair_count = u32::from_le_bytes(total.try_into().expect("pair count word"));
    options.pair_preflight(pair_count.into(), count as usize)?;
    if let Some(radii) = radii {
        let [low, high, bad_row, status] = rows
            .as_chunks::<4>()
            .0
            .try_into()
            .map(|words: [[u8; 4]; 4]| words.map(u32::from_le_bytes))
            .expect("projection summary words");
        if bad_row != u32::MAX {
            return Err(invalid_projection(bad_row as usize, status));
        }
        let compact_raster = slots
            .map(|slots| {
                let visible = u32::from_le_bytes(bytes[20..24].try_into().expect("visible count"));
                if visible > count {
                    return Err(error(
                        ErrorCode::ValueOutOfRange,
                        "projection",
                        "visible count exceeds source count",
                    ));
                }
                ctx.record_stage_work_count("raster_gradient_visible_rows", visible);
                ctx.record_stage_work_count("raster_gradient_source_rows", count);
                Ok(CompactRasterLayout::new(slots, count, visible))
            })
            .transpose()?;
        cancel.check()?;
        if let Some(start) = decode_started {
            ctx.record_host_stage_timing("projection_metadata_decode", start);
        }
        return Ok((
            ResidentProjection::Gpu(radii, count as usize),
            compact_raster,
            pair_count,
            u64::from(low) | (u64::from(high) << 32),
        ));
    }
    let mut radii = Vec::with_capacity(count as usize);
    let mut raster_tests = 0u64;
    for (index, row) in rows.as_chunks::<12>().0.iter().enumerate() {
        if index.is_multiple_of(1024) {
            cancel.check()?;
        }
        let words = row.as_chunks::<4>().0;
        let status = u32::from_le_bytes(words[0]);
        let radius = f32::from_le_bytes(words[1]);
        match status {
            0 => radii.push(None),
            1 if (0.0..=1.0).contains(&radius) => radii.push(Some(radius)),
            _ => return Err(invalid_projection(index, status)),
        }
        raster_tests += u64::from(u32::from_le_bytes(words[2]));
    }
    if let Some(start) = decode_started {
        ctx.record_host_stage_timing("projection_metadata_decode", start);
    }
    Ok((
        ResidentProjection::Host(radii),
        None,
        pair_count,
        raster_tests,
    ))
}

fn invalid_projection(index: usize, status: u32) -> DomainError {
    error(
        ErrorCode::ValueOutOfRange,
        "gpu_projection",
        format!("GPU projection rejected resident source {index} with status {status}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::{CameraPose, OpenCvDistortion, PinholeCamera};

    #[test]
    fn projection_shader_reads_policy_from_both_camera_headers() {
        for ellipse in [false, true] {
            for (policy, reference) in [
                (crate::ProjectionPolicy::Conservative, false),
                (crate::ProjectionPolicy::NativeTraining, true),
            ] {
                let mut header = [0.; 32];
                projection_flags(&mut header, ellipse, policy);
                assert_eq!((header[20] as f32).to_bits() != 0, ellipse);
                assert_eq!((header[21] as f32).to_bits() != 0, reference);
            }
        }
        // Offline ABI check. The host snapshot can also use resident rows.
        assert!(SOURCE.contains("project_row(i, s, s+4u, s+8u, s+12u, src[21u] != 0u)"));
        assert!(SOURCE.contains("project_row(i, s, s+3u, s+7u, s+10u, camera[21u] != 0u)"));
        let gate = SOURCE
            .find("if native_training && !defined {return;}")
            .unwrap();
        assert!(gate < SOURCE.find("let bmin=").unwrap());
        let literal = SOURCE
            .split_once("all(clipped_hi-clipped_lo>vec2<f32>(")
            .unwrap()
            .1
            .split_once(')')
            .unwrap()
            .0;
        let shader_limit: f32 = literal.parse().unwrap();
        let limit = 1e-3_f32;
        for (extent, keep) in [
            (limit.next_down(), false),
            (limit, false),
            (limit.next_up(), true),
        ] {
            assert_eq!(extent > shader_limit, keep);
        }
    }

    #[test]
    fn resident_projection_summary_preserves_wide_visits_and_first_error() {
        let mut ctx = match GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU {error:?}"
                );
                return;
            }
        };
        let options = TileBuildOptions::default();
        let cancel = CancelToken::new();
        let count = 65;
        let record_bytes = (count * RECORD_WORDS * 4) as u64;
        let records = buffer(
            &mut ctx,
            "summary-test",
            record_bytes,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let request = ResidentRenderFrame {
            projection_policy: crate::ProjectionPolicy::NativeTraining,
            device_radii: true,
            camera: PinholeCamera::try_new(
                10_003,
                10_005,
                1.0,
                1.0,
                0.0,
                0.0,
                OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
                CameraPose::identity(),
            )
            .unwrap(),
            count,
            thresholds: crate::RenderThresholds::default(),
            source_digest: [0; 32],
            model_slot: (ctx.id(), ctx.generation(), records.id()),
        };
        let mut rows = vec![[0u32; RECORD_WORDS]; count];
        let tiles_x = 10_003u32.div_ceil(options.tile_size);
        let tiles_y = 10_005u32.div_ceil(options.tile_size);
        for row in &mut rows[1..] {
            row[12] = tiles_x;
            row[13] = tiles_y;
            row[15] = 1;
            row[16] = 0.5f32.to_bits();
        }
        rows[1][16] = 0;
        rows[1][14] = 23;
        rows[64][14] = 100;
        let run = |ctx: &mut GpuContext, rows: &[[u32; RECORD_WORDS]], compact_raster| {
            let bytes: Vec<_> = rows
                .iter()
                .flatten()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            ctx.upload_buffer(&records, 0, &bytes).unwrap();
            read_projection_metadata(
                ctx,
                &request,
                options,
                &records,
                record_bytes,
                compact_raster,
                &cancel,
            )
        };
        let before = ctx.work_counters();
        let (ResidentProjection::Gpu(radii, rows_count), None, pairs, visits) =
            run(&mut ctx, &rows, false).unwrap()
        else {
            panic!("GPU projection radii");
        };
        assert_eq!((rows_count, pairs, visits), (count, 123, 6_405_120_960));
        assert_eq!(ctx.work_counters().since(before).readback_bytes, 20);
        let ticket = ctx.readback_buffer(&radii, 0, count as u64 * 4).unwrap();
        let data = wait_map(&mut ctx, &ticket).unwrap();
        let words = data.as_chunks::<4>().0;
        assert_eq!(u32::from_le_bytes(words[0]), u32::MAX);
        assert_eq!(u32::from_le_bytes(words[1]), 0);
        assert_eq!(f32::from_le_bytes(words[64]), 0.5);

        let before = ctx.work_counters();
        let (_, Some(layout), pairs, visits) = run(&mut ctx, &rows, true).unwrap() else {
            panic!("compact raster layout");
        };
        assert_eq!((layout.visible, pairs, visits), (64, 123, 6_405_120_960));
        assert_eq!(ctx.work_counters().since(before).readback_bytes, 24);
        let (slots, size) = layout.binding();
        let ticket = ctx.readback_buffer(slots, 0, size).unwrap();
        let data = wait_map(&mut ctx, &ticket).unwrap();
        let actual: Vec<_> = data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        let expected: Vec<_> = [u32::MAX]
            .into_iter()
            .chain(0..63)
            .chain([0, 0, 63])
            .collect();
        assert_eq!(actual, expected);

        rows[64][15] = 4;
        rows[7][16] = f32::NAN.to_bits();
        for compact in [false, true] {
            let error = run(&mut ctx, &rows, compact).err().unwrap();
            assert!(error.to_string().contains("source 7 with status 1"));
        }
        rows[64][14] = 0x7fff_ffff;
        for compact in [false, true] {
            let error = run(&mut ctx, &rows, compact).err().unwrap();
            assert!(error.to_string().contains("tile pair count 2147483648"));
        }
    }

    #[test]
    fn resident_tile_scan_preserves_source_order_across_blocks_and_empty_rows() {
        let mut ctx = match GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU {error:?}"
                );
                return;
            }
        };
        let options = TileBuildOptions::default();
        let tile = options.tile_size;
        let camera = PinholeCamera::try_new(
            3 * tile,
            2 * tile,
            1.0,
            1.0,
            0.0,
            0.0,
            OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
            CameraPose::identity(),
        )
        .unwrap();
        let block = TILE_SCAN_BLOCK_SIZE as usize;
        for (count, sources) in [
            (17, &[0, 3, 16][..]),
            (3 * block + 3, &[0, block - 1, block, 3 * block + 2][..]),
            (block + 1, &[][..]),
        ] {
            let bytes = (count * RECORD_WORDS * 4) as u64;
            let records = buffer(&mut ctx, "scan-test", bytes, BufferUsage::STORAGE_COPY).unwrap();
            let request = ResidentRenderFrame {
                projection_policy: crate::ProjectionPolicy::NativeTraining,
                device_radii: true,
                camera,
                count,
                thresholds: crate::RenderThresholds::default(),
                source_digest: [0; 32],
                model_slot: (ctx.id(), ctx.generation(), records.id()),
            };
            let mut rows = vec![[0u32; RECORD_WORDS]; count];
            let mut expected = Vec::new();
            for (index, &source) in sources.iter().enumerate() {
                let width = 1 + (index % 3) as u32;
                rows[source][10..17].copy_from_slice(&[0, 0, width, 2, 2 * width, 1, 0]);
                for tile_id in (0..width).chain(3..3 + width) {
                    expected.extend([tile_id, source as u32]);
                }
            }
            let data: Vec<_> = rows
                .iter()
                .flatten()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            ctx.upload_buffer(&records, 0, &data).unwrap();
            let TileOutput::Device(tiles) = finish_device(
                &mut ctx,
                &request,
                options,
                records,
                (3, 2),
                true,
                &CancelToken::new(),
            )
            .unwrap() else {
                panic!("resident tiles");
            };
            assert_eq!(tiles.pair_count as usize, expected.len() / 2);
            if expected.is_empty() {
                assert_eq!(tiles.compact_raster.as_ref().unwrap().visible, 0);
            }
            assert_eq!(
                tiles.raster_tests,
                u64::from(tiles.pair_count) * u64::from(tile).pow(2)
            );
            if expected.is_empty() {
                assert_eq!(ctx.pending_resource_counts().commands, 0);
            } else {
                let pairs = ctx
                    .readback_buffer(&tiles.intersections, 0, u64::from(tiles.pair_count) * 8)
                    .unwrap();
                let original = ctx.readback_buffer(&tiles.records, 0, bytes).unwrap();
                let actual = wait_map(&mut ctx, &pairs).unwrap();
                assert!(
                    actual
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(u32::from_le_bytes)
                        .eq(expected)
                );
                assert_eq!(ctx.map_readback(&original).unwrap(), data);
            }
        }
    }

    #[test]
    fn resident_ellipse_bins_cover_contributing_pixels_in_source_order() {
        use crate::forward::{DeviceForwardState, SavedForward, TrainingForwardOptions};
        use crate::gpu_raster_vjp::{GpuRasterVjp, RasterPixelGradients};

        let mut ctx = match GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU {error:?}"
                );
                return;
            }
        };
        let width = 55;
        let height = 39;
        let options = TileBuildOptions::default();
        let camera = PinholeCamera::try_new(
            width,
            height,
            20.0,
            20.0,
            32.0,
            24.0,
            OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
            CameraPose::identity(),
        )
        .unwrap();
        let basis = spirula_core::ColorBasis::try_new(0, 0).unwrap();
        let stride = 4 * (14 + basis.row_floats()) + 4;
        let mut model = Vec::new();
        for (position, angle, opacity) in [
            ([0.0, 0.0, -2.0], 0.40f32, 1.5),
            ([2.0, -1.5, -2.0], -0.30f32, 2.0),
            ([-0.8, 0.8, -2.0], -0.20f32, -5.53),
            ([0.0, 0.0, 2.0], 0.0f32, 0.0),
        ] {
            let start = model.len();
            model.extend(position);
            model.extend([
                angle.cos(),
                0.0,
                0.0,
                angle.sin(),
                -0.05,
                -1.8,
                -2.0,
                opacity,
            ]);
            model.resize(start + stride, 0.0);
        }
        let count = model.len() / stride;
        let data: Vec<_> = model.into_iter().flat_map(f32::to_le_bytes).collect();
        let storage = buffer(
            &mut ctx,
            "ellipse-test",
            data.len() as u64,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        ctx.upload_buffer(&storage, 0, &data).unwrap();
        let submission = ctx.submit().unwrap();
        ctx.wait(submission, Some(Duration::from_secs(30))).unwrap();
        let identity =
            crate::NativeModelIdentity::for_device_step(ctx.device_handle().unwrap(), &storage, 0);
        let rows = DeviceModelRows::adam_slot(&storage, count, basis, identity).unwrap();
        let request = std::sync::Arc::new(ResidentRenderFrame {
            projection_policy: crate::ProjectionPolicy::NativeTraining,
            device_radii: true,
            camera,
            count,
            thresholds: crate::RenderThresholds::default(),
            source_digest: [0; 32],
            model_slot: (ctx.id(), ctx.generation(), storage.id()),
        });
        let cancel = CancelToken::new();
        let colors = buffer(
            &mut ctx,
            "ellipse-colors",
            count as u64 * 12,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let color_data: Vec<_> = (0..count * 3)
            .flat_map(|index| (index as f32 / 12.0).to_le_bytes())
            .collect();
        ctx.upload_buffer(&colors, 0, &color_data).unwrap();
        let submitted = ctx.submit().unwrap();
        ctx.wait(submitted, None).unwrap();
        let pixel_gradients = vec![
            crate::PixelGradient {
                rgb: [0.2, -0.3, 0.5],
                alpha: 0.25,
                expected_depth: -0.1,
                ..crate::PixelGradient::ZERO
            };
            (width * height) as usize
        ];
        let mut results = [8, 16]
            .map(|tile| {
                let options = TileBuildOptions {
                    tile_size: tile,
                    ..options
                };
                let bins = GpuTileBuilder::build_device(&mut ctx, &request, options, rows, &cancel)
                    .unwrap();
                let pair_ticket = ctx
                    .readback_buffer(&bins.intersections, 0, u64::from(bins.pair_count) * 8)
                    .unwrap();
                let record_ticket = ctx
                    .readback_buffer(&bins.records, 0, (count * RECORD_WORDS * 4) as u64)
                    .unwrap();
                let pairs = wait_map(&mut ctx, &pair_ticket).unwrap();
                let records = ctx.map_readback(&record_ticket).unwrap();
                let emitted: Vec<_> = pairs
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|pair| {
                        let [tile, source] = pair.as_chunks::<4>().0 else {
                            unreachable!()
                        };
                        (u32::from_le_bytes(*source), u32::from_le_bytes(*tile))
                    })
                    .collect();
                assert!(emitted.windows(2).all(|pair| pair[0] < pair[1]));
                let mut aabb_pairs = 0;
                for (source, row) in records
                    .as_chunks::<{ RECORD_WORDS * 4 }>()
                    .0
                    .iter()
                    .enumerate()
                {
                    let words = row.as_chunks::<4>().0;
                    let number = |index: usize| u32::from_le_bytes(words[index]);
                    let float = |index: usize| f64::from(f32::from_bits(number(index)));
                    let actual = emitted
                        .iter()
                        .filter(|(id, _)| *id == source as u32)
                        .count();
                    assert_eq!(actual, number(14) as usize);
                    if number(15) == 0 {
                        assert_eq!(actual, 0);
                        continue;
                    }
                    assert_eq!(number(15), 1);
                    aabb_pairs += (number(12) - number(10)) * (number(13) - number(11));
                    let det = float(6) * float(8) - float(7) * float(7);
                    for row_index in number(11) * tile..(number(13) * tile).min(height) {
                        for column in number(10) * tile..(number(12) * tile).min(width) {
                            let horizontal = f64::from(column) + 0.5 - float(0);
                            let vertical = f64::from(row_index) + 0.5 - float(1);
                            let power = (0.5
                                * (float(8) * horizontal * horizontal
                                    + float(6) * vertical * vertical)
                                - float(7) * horizontal * vertical)
                                / det;
                            if float(9) * (-power).exp() > request.thresholds.alpha_cutoff {
                                let bin = (row_index / tile) * bins.tiles_x + column / tile;
                                assert!(emitted.binary_search(&(source as u32, bin)).is_ok());
                            }
                        }
                    }
                }
                if tile == 8 {
                    assert!(bins.pair_count < aabb_pairs);
                }
                let forward = TrainingForwardOptions::default();
                let sorted = crate::GpuSortRaster::encode_device(
                    &mut ctx,
                    &bins,
                    forward.composite.sort,
                    &cancel,
                )
                .unwrap();
                let (image, retained) = crate::gpu_compositing::compose_device(
                    &mut ctx,
                    &bins,
                    &sorted,
                    &colors,
                    &request,
                    forward.composite,
                    forward.composite.max_gpu_bytes,
                    forward.composite.max_gpu_bytes,
                    &cancel,
                )
                .unwrap();
                let pairs = bins.pair_count;
                let state = DeviceForwardState::finish(&request, forward, bins, image).unwrap();
                let image = state
                    .device_image
                    .as_ref()
                    .unwrap()
                    .read(&mut ctx, &cancel)
                    .unwrap();
                let saved = SavedForward::Device(&state);
                assert!(GpuRasterVjp::supports_saved_device(&ctx, saved, &retained));
                let (vjp, _) = GpuRasterVjp::run_saved(
                    &mut ctx,
                    RenderInput::Resident(&request),
                    saved,
                    Some(&retained),
                    RasterPixelGradients::Host(&pixel_gradients),
                    Default::default(),
                    &cancel,
                )
                .unwrap();
                (pairs, image, vjp.raster)
            })
            .into_iter();
        let (pairs, image, vjp) = results.next().unwrap();
        let (macro_pairs, macro_image, macro_vjp) = results.next().unwrap();
        assert!(macro_pairs < pairs);
        assert_eq!(macro_image, image);
        assert_eq!(macro_vjp.processed_pixels, u64::from(width * height));
        assert_eq!(macro_vjp.processed_layers, vjp.processed_layers);
        assert_eq!(macro_vjp.cutoff_skipped_layers, vjp.cutoff_skipped_layers);
        for (actual, expected) in macro_vjp.gradients.iter().zip(vjp.gradients) {
            for (actual, expected) in actual
                .color
                .into_iter()
                .chain(actual.pixel)
                .chain(actual.covariance)
                .chain([actual.opacity, actual.ray_depth])
                .zip(
                    expected
                        .color
                        .into_iter()
                        .chain(expected.pixel)
                        .chain(expected.covariance)
                        .chain([expected.opacity, expected.ray_depth]),
                )
            {
                assert!((actual - expected).abs() < 2e-6 + 3e-5 * expected.abs());
            }
        }
    }
}
