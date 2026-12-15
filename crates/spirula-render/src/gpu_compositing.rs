//! Real GPU front-to-back compositing for P4-F05.
//!
//! Chains GpuTileBuilder → GpuSortRaster → WGSL `composite`. Host packs
//! inputs and readbacks; it never fills RGB/T/depth from the CPU oracle.
//! Empty / clear pixels are written by the composite shader for every pixel
//! index — not by host CPU fill or relying on zero-initialized buffers.
use crate::compositing::{
    BackgroundPolicy, COMPOSITE_CONTRACT_VERSION, CompositeImage, CompositeOptions, CompositePixel,
    bins_payload_bytes, collect_scene_sh0_colors, composite_gpu_peak_bytes, composite_pack_bytes,
    host_peak_bound, host_peak_bound_with_bins, pack_f32, preflight_scene_colors_f32,
};
use crate::sort_raster::TileOrder;
use crate::tiles::error;
use crate::{CpuSortRaster, GpuSortRaster, GpuTileBuilder, RenderRequest, SortedRaster, TileBins};
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, ComputePipelineHandle, GpuContext,
    ResourceLabel, SpecConstants,
};
use std::time::{Duration, Instant};

pub(crate) const WGSL: &str = concat!(
    include_str!("../shaders/compositing.wgsl"),
    include_str!("../shaders/ellipse-binning.inc.wgsl")
);
pub(crate) const RASTER_BACKWARD_STATE_BYTES_PER_PIXEL: u64 = 16;
pub(crate) const RASTER_TILE_SIZE: u32 = 8;
pub(crate) const MACRO_BIN_SIZE: u32 = 16;

pub(crate) fn raster_tile_groups((width, height): (u32, u32)) -> u32 {
    width.div_ceil(RASTER_TILE_SIZE) * height.div_ceil(RASTER_TILE_SIZE)
}

pub(crate) struct RetainedRasterInput {
    buffer: BufferHandle,
    prefix_bytes: u64,
    allocation_bytes: u64,
    backward: Option<RasterBackwardState>,
    pub(crate) compact_raster: Option<crate::gpu_tiles::CompactRasterLayout>,
}

struct RasterBackwardState {
    buffer: BufferHandle,
    extent: (u32, u32),
    bytes: u64,
}

impl std::fmt::Debug for RetainedRasterInput {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RetainedRasterInput")
            .field("prefix_bytes", &self.prefix_bytes)
            .field("allocation_bytes", &self.allocation_bytes)
            .finish_non_exhaustive()
    }
}

impl RetainedRasterInput {
    pub(crate) fn allocation_bytes(&self) -> u64 {
        self.allocation_bytes
            + self.backward.as_ref().map_or(0, |state| state.bytes)
            + self
                .compact_raster
                .as_ref()
                .map_or(0, |layout| layout.binding().1)
    }

    pub(crate) fn is_on(&self, ctx: &GpuContext) -> bool {
        self.buffer.context_id() == ctx.id() && self.buffer.generation() == ctx.generation()
    }

    pub(crate) fn backward_input(
        &self,
        extent: (u32, u32),
    ) -> Result<Option<(&BufferHandle, u64)>, DomainError> {
        self.backward
            .as_ref()
            .map(|state| {
                if state.extent != extent {
                    return Err(range("raster_backward_extent"));
                }
                Ok((&state.buffer, state.bytes))
            })
            .transpose()
    }
}

pub(crate) enum RasterInput<'a> {
    Packed(&'a [u8]),
    DeviceTail {
        input: &'a RetainedRasterInput,
        tail: &'a BufferHandle,
        tail_bytes: u64,
        score_flags: Option<u32>,
    },
    Retained {
        input: &'a RetainedRasterInput,
        tail: &'a [u8],
        track_max_weight: Option<bool>,
    },
}

impl RasterInput<'_> {
    pub(crate) fn upload(
        self,
        ctx: &mut GpuContext,
        label: &str,
    ) -> Result<(BufferHandle, u64), DomainError> {
        match self {
            Self::Packed(data) => {
                let bytes = data.len() as u64;
                let buffer = make_buffer(ctx, label, bytes, BufferUsage::STORAGE_COPY)?;
                ctx.upload_buffer(&buffer, 0, data)?;
                Ok((buffer, bytes))
            }
            Self::DeviceTail {
                input,
                tail,
                tail_bytes,
                score_flags,
            } => {
                let bytes = input.prefix_bytes + tail_bytes;
                if bytes > input.allocation_bytes {
                    return Err(range("raster_gradient_tail"));
                }
                if let Some(flags) = score_flags {
                    ctx.upload_buffer(&input.buffer, 13 * 4, &flags.to_le_bytes())?;
                }
                ctx.copy_buffer(tail, 0, &input.buffer, input.prefix_bytes, tail_bytes)?;
                Ok((input.buffer.clone(), bytes))
            }
            Self::Retained {
                input,
                tail,
                track_max_weight,
            } => {
                if let Some(track) = track_max_weight {
                    ctx.upload_buffer(&input.buffer, 13 * 4, &u32::from(track).to_le_bytes())?;
                }
                ctx.upload_buffer(&input.buffer, input.prefix_bytes, tail)?;
                Ok((input.buffer.clone(), input.prefix_bytes + tail.len() as u64))
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompositeMetrics {
    pub pair_count: u64,
    pub pixel_count: u64,
    pub tile_accounted_peak_bytes: u64,
    pub sort_accounted_peak_bytes: u64,
    pub composite_accounted_peak_bytes: u64,
    /// Max of stage accounted GPU peaks (stages release before the next).
    pub accounted_peak_bound_bytes: u64,
    /// Host **stage peak** bound used for preflight (not mere alive finals).
    pub host_peak_bound_bytes: u64,
    pub composite_encode_ns: u128,
    pub composite_sync_ns: u128,
    pub dispatch_count: u32,
    pub adapter: String,
}

pub struct GpuCompositor;

impl GpuCompositor {
    pub fn compose(
        ctx: &mut GpuContext,
        request: &RenderRequest,
        options: CompositeOptions,
    ) -> Result<(CompositeImage, CompositeMetrics), DomainError> {
        Self::compose_cancellable(ctx, request, options, &CancelToken::new())
    }

    /// Empty-bins GPU clear: real `composite` dispatch writes every pixel
    /// (`rgb=bg`, `T=1`, depths 0). Not a host CPU fill.
    pub fn compose_empty(
        ctx: &mut GpuContext,
        width: u32,
        height: u32,
        alpha_cutoff: f64,
        early_out_transmittance: f64,
        options: CompositeOptions,
    ) -> Result<(CompositeImage, CompositeMetrics), DomainError> {
        Self::compose_empty_cancellable(
            ctx,
            width,
            height,
            alpha_cutoff,
            early_out_transmittance,
            options,
            &CancelToken::new(),
        )
    }

    pub fn compose_empty_cancellable(
        ctx: &mut GpuContext,
        width: u32,
        height: u32,
        alpha_cutoff: f64,
        early_out_transmittance: f64,
        options: CompositeOptions,
        cancel: &CancelToken,
    ) -> Result<(CompositeImage, CompositeMetrics), DomainError> {
        let options = options.capped();
        options.background.validate()?;
        options.background.preflight_f32()?;
        validate_cutoff(alpha_cutoff)?;
        validate_early_out(early_out_transmittance)?;
        pack_f32(alpha_cutoff)?;
        pack_f32(early_out_transmittance)?;

        cancel.check()?;
        ctx.poll_host_lost();
        ctx.device_handle()?;
        if !ctx.backend_is_host() {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "gpu_context",
                "compositing requires a real GPU",
            ));
        }
        require_empty_pending(ctx)?;

        let (tiles_x, tiles_y) = options.tile.dimensions(width, height, 0)?;
        let m = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| range("pixels"))?;
        if m > options.max_pixels {
            return Err(range("pixels"));
        }
        let t = u64::from(tiles_x)
            .checked_mul(u64::from(tiles_y))
            .ok_or_else(|| range("tiles"))?;
        let peak = host_peak_bound(0, 0, t, m)?;
        if peak > options.max_host_bytes || options.max_gpu_bytes == 0 {
            return Err(range("budget"));
        }
        // Known F05 GPU peak with N=P=0 before any work.
        preflight_composite_gpu(ctx, 0, 0, t, m, options.max_gpu_bytes)?;

        let result = (|| {
            let (bins, tile_metrics) =
                GpuTileBuilder::build_empty(ctx, width, height, options.tile)?;
            require_empty_pending(ctx)?;
            cancel.check()?;
            // Empty sort is host-side (zero pairs / zero GPU sort dispatches).
            let sorted = CpuSortRaster::build(&bins, alpha_cutoff, options.sort)?;
            dispatch_composite(
                ctx,
                &bins,
                sorted.order(),
                &[],
                alpha_cutoff,
                early_out_transmittance,
                options,
                tile_metrics.accounted_peak_bound_bytes,
                0,
                tile_metrics.dispatch_count,
                peak,
                false,
                cancel,
            )
        })();
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }

    pub fn compose_cancellable(
        ctx: &mut GpuContext,
        request: &RenderRequest,
        options: CompositeOptions,
        cancel: &CancelToken,
    ) -> Result<(CompositeImage, CompositeMetrics), DomainError> {
        Self::compose_saved_cancellable(ctx, request, options, cancel)
            .map(|(image, metrics, _, _)| (image, metrics))
    }

    pub(crate) fn compose_saved_cancellable(
        ctx: &mut GpuContext,
        request: &RenderRequest,
        options: CompositeOptions,
        cancel: &CancelToken,
    ) -> Result<(CompositeImage, CompositeMetrics, TileBins, SortedRaster), DomainError> {
        request.validate()?;
        let options = options.capped();
        options.background.validate()?;
        options.background.preflight_f32()?;
        let cutoff = request.thresholds.alpha_cutoff;
        let early_out = request.thresholds.early_out_transmittance;
        validate_cutoff(cutoff)?;
        validate_early_out(early_out)?;
        // Allocation-free f32 preflight before F03/F04. Color Vec deferred until
        // after sort; entry peak still reserves 24N via during_comp.
        preflight_scene_colors_f32(request)?;
        pack_f32(cutoff)?;
        pack_f32(early_out)?;

        cancel.check()?;
        ctx.poll_host_lost();
        ctx.device_handle()?;
        if !ctx.backend_is_host() {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "gpu_context",
                "compositing requires a real GPU",
            ));
        }
        require_empty_pending(ctx)?;

        let width = request.camera.width();
        let height = request.camera.height();
        let n = request.scene.len();
        let (tiles_x, tiles_y) = options.tile.dimensions(width, height, n)?;
        let m = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| range("pixels"))?;
        if m > options.max_pixels {
            return Err(range("pixels"));
        }
        let t = u64::from(tiles_x)
            .checked_mul(u64::from(tiles_y))
            .ok_or_else(|| range("tiles"))?;
        let n64 = n as u64;
        let p_upper = n64
            .checked_mul(t)
            .ok_or_else(|| range("pairs"))?
            .min(options.max_pairs);
        let peak = host_peak_bound(n64, p_upper, t, m)?;
        if peak > options.max_host_bytes || options.max_gpu_bytes == 0 {
            return Err(range("budget"));
        }
        // P=0 lower-bound F05 GPU peak — reject before F03/F04 when even the
        // empty-pair composite stage cannot fit. Do not use worst-case P here.
        preflight_composite_gpu(ctx, n64, 0, t, m, options.max_gpu_bytes)?;

        let result = execute(ctx, request, options, cutoff, early_out, peak, cancel);
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }
}

fn range(field: &str) -> DomainError {
    error(
        ErrorCode::ValueOutOfRange,
        field,
        "composite range or resource limit exceeded",
    )
}

fn validate_cutoff(cutoff: f64) -> Result<(), DomainError> {
    if !cutoff.is_finite() || cutoff <= 0.0 || cutoff > 1.0 {
        return Err(range("alpha_cutoff"));
    }
    pack_f32(cutoff)?;
    Ok(())
}

fn validate_early_out(early_out: f64) -> Result<(), DomainError> {
    if !early_out.is_finite() || !(0.0..=1.0).contains(&early_out) || early_out == 0.0 {
        return Err(range("early_out"));
    }
    pack_f32(early_out)?;
    Ok(())
}

fn require_empty_pending(ctx: &GpuContext) -> Result<(), DomainError> {
    let pending = ctx.pending_resource_counts();
    if pending.commands != 0
        || pending.stagings != 0
        || pending.buffers != 0
        || pending.textures != 0
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "pending_queue",
            "compositing requires an empty unsubmitted queue",
        ));
    }
    Ok(())
}

/// Known F05 GPU stage peak vs operation/context budget — no packing, no GPU alloc.
fn preflight_composite_gpu(
    ctx: &GpuContext,
    n: u64,
    p: u64,
    t: u64,
    m: u64,
    max_gpu_bytes: u64,
) -> Result<u64, DomainError> {
    let peak = composite_gpu_peak_bytes(n, p, t, m)?;
    if peak > max_gpu_bytes {
        return Err(error(
            ErrorCode::AllocationFailed,
            "gpu_bytes",
            "compositing peak exceeds operation GPU budget",
        ));
    }
    let current = ctx.resource_accounting();
    if current
        .active_bytes()
        .checked_add(peak)
        .is_none_or(|total| current.budget_limit.is_some_and(|cap| total > cap))
    {
        return Err(error(
            ErrorCode::AllocationFailed,
            "gpu_budget",
            "compositing peak exceeds operation/context accounted budget",
        ));
    }
    Ok(peak)
}

fn make_buffer(
    ctx: &mut GpuContext,
    name: &str,
    bytes: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_training_buffer(BufferDesc {
        label: ResourceLabel::parse(&format!("spirula:render:buffer:{name}"))
            .expect("static compositing label"),
        size: bytes,
        usage,
    })
}

fn resident_composite_input(bytes: u64) -> BufferDesc {
    BufferDesc {
        label: ResourceLabel::parse("spirula:render:buffer:composite-input").expect("static label"),
        size: bytes,
        usage: BufferUsage::STORAGE_COPY,
    }
}

pub(crate) fn resident_growth_composite(
    ctx: &GpuContext,
    (width, height): (u32, u32),
    tiles: u64,
    count: u32,
    pairs: u64,
    budget: u64,
) -> Result<BufferDesc, DomainError> {
    let bytes = composite_pack_bytes(u64::from(count), pairs, tiles)?
        + u64::from(width) * u64::from(height) * 32;
    let limits = ctx
        .report()
        .ok_or_else(|| error(ErrorCode::DeviceLost, "context", "missing device"))?
        .device_limits;
    if bytes
        > limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
        || ctx.training_buffer_capacity(bytes, BufferUsage::STORAGE_COPY) > budget
    {
        return Err(error(
            ErrorCode::AllocationFailed,
            "gpu_budget",
            "migration raster capacity exceeds operation budget",
        ));
    }
    Ok(resident_composite_input(bytes))
}

fn pipe(ctx: &mut GpuContext) -> Result<ComputePipelineHandle, DomainError> {
    composite_pipeline(ctx, "composite")
}

fn composite_pipeline(
    ctx: &mut GpuContext,
    entry: &str,
) -> Result<ComputePipelineHandle, DomainError> {
    ctx.obtain_compute_pipeline(ComputePipelineDesc {
        source: WGSL.to_owned(),
        entry_point: entry.to_owned(),
        spec: SpecConstants::empty(),
        bind_layout_version: 1,
        label: ResourceLabel::parse("spirula:render:pipeline:compositing").expect("pipeline label"),
    })
}

pub(crate) fn pack_input(
    bins: &TileBins,
    sorted: TileOrder<'_>,
    colors: &[[f64; 3]],
    cutoff: f64,
    early_out: f64,
    background: [f64; 3],
) -> Result<Vec<u32>, DomainError> {
    let capacity = 16 + 16 * bins.projected.len() + 4 * sorted.pairs.len() + 2 * bins.tile_count();
    let mut words = Vec::with_capacity(capacity);
    write_input_words(
        bins,
        sorted,
        colors,
        cutoff,
        early_out,
        background,
        [0; 4],
        |chunk| words.extend_from_slice(chunk),
    )?;
    Ok(words)
}

#[allow(clippy::too_many_arguments)]
fn pack_composite_input(
    bins: &TileBins,
    sorted: TileOrder<'_>,
    colors: &[[f64; 3]],
    cutoff: f64,
    early_out: f64,
    background: [f64; 3],
    input_bytes: u64,
    controls: [u32; 4],
) -> Result<Vec<u8>, DomainError> {
    let mut data = Vec::with_capacity(input_bytes as usize);
    write_input_words(
        bins,
        sorted,
        colors,
        cutoff,
        early_out,
        background,
        controls,
        |chunk| {
            for word in chunk {
                data.extend_from_slice(&word.to_le_bytes());
            }
        },
    )?;
    debug_assert_eq!(data.len() as u64, input_bytes);
    Ok(data)
}

#[allow(clippy::too_many_arguments)]
fn write_input_words(
    bins: &TileBins,
    sorted: TileOrder<'_>,
    colors: &[[f64; 3]],
    cutoff: f64,
    early_out: f64,
    background: [f64; 3],
    controls: [u32; 4],
    mut write: impl FnMut(&[u32]),
) -> Result<(), DomainError> {
    let n = bins.projected.len() as u32;
    let p = sorted.pairs.len() as u32;
    if colors.len() != bins.projected.len() && !(colors.is_empty() && n == 0) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "colors",
            "color count must match projected source slots",
        ));
    }
    write(&[
        bins.width,
        bins.height,
        bins.tile_size,
        bins.tiles_x,
        pack_f32(cutoff)?,
        pack_f32(early_out)?,
        n,
        p,
        bins.tiles_y,
        pack_f32(background[0])?,
        pack_f32(background[1])?,
        pack_f32(background[2])?,
    ]);
    write(&controls);

    for (idx, item) in bins.projected.iter().enumerate() {
        if let Some(proj) = item {
            let xx = proj.covariance[0] as f32;
            let xy = proj.covariance[1] as f32;
            let yy = proj.covariance[2] as f32;
            let det = xx * yy - xy * xy;
            if !det.is_finite() || det <= 0.0 {
                return Err(range("f32_covariance"));
            }
            let color = colors[idx];
            write(&[
                pack_f32(proj.pixel[0])?,
                pack_f32(proj.pixel[1])?,
                pack_f32(proj.depth)?,
                pack_f32(proj.ray_depth)?,
                pack_f32(proj.radius_px[0])?,
                pack_f32(proj.radius_px[1])?,
                pack_f32(proj.covariance[0])?,
                pack_f32(proj.covariance[1])?,
                pack_f32(proj.covariance[2])?,
                pack_f32(proj.opacity)?,
                pack_f32(color[0])?,
                pack_f32(color[1])?,
                pack_f32(color[2])?,
                0,
                0,
                0,
            ]);
        } else {
            write(&[0; 16]);
        }
    }
    for pair in sorted.pairs {
        write(&[
            pair.tile_id,
            pair.depth_key,
            pair.source_index,
            pair.input_index,
        ]);
    }
    for tr in sorted.tile_ranges {
        write(&[tr.start, tr.count]);
    }
    Ok(())
}

fn wait_map(
    ctx: &mut GpuContext,
    ticket: &spirula_gpu::ReadbackTicket,
) -> Result<Vec<u8>, DomainError> {
    let submission = ctx.submit()?;
    ctx.wait(submission, Some(Duration::from_secs(30)))?;
    ctx.map_readback(ticket)
}

fn decode_image(
    bytes: &[u8],
    (width, height): (u32, u32),
    cutoff: f64,
    early_out: f64,
    background: BackgroundPolicy,
) -> Result<CompositeImage, DomainError> {
    let m = (width * height) as usize;
    if bytes.len() < m * 32 {
        return Err(range("readback"));
    }
    let mut pixels = Vec::with_capacity(m);
    for i in 0..m {
        let base = i * 32;
        let mut words = [0u32; 8];
        let (chunks, _) = bytes[base..base + 32].as_chunks::<4>();
        for (w, chunk) in words.iter_mut().zip(chunks) {
            *w = u32::from_le_bytes(*chunk);
        }
        if words[6] != 0 {
            return Err(range("gpu_status"));
        }
        let rgb = [
            f32::from_bits(words[0]) as f64,
            f32::from_bits(words[1]) as f64,
            f32::from_bits(words[2]) as f64,
        ];
        let t = f32::from_bits(words[3]) as f64;
        let expected = f32::from_bits(words[4]) as f64;
        let median = f32::from_bits(words[5]) as f64;
        let pixel = CompositePixel {
            rgb,
            transmittance: t,
            alpha: 1.0 - t,
            expected_depth: expected,
            median_depth: median,
        };
        pixel.validate_finite()?;
        pixels.push(pixel);
    }
    Ok(CompositeImage {
        contract_version: COMPOSITE_CONTRACT_VERSION,
        width,
        height,
        alpha_cutoff: cutoff,
        effective_alpha_cutoff: cutoff as f32,
        early_out_transmittance: early_out,
        effective_early_out: early_out as f32,
        background,
        pixels,
    })
}

pub struct DeviceCompositeImage {
    pub(crate) buffer: BufferHandle,
    extent: (u32, u32),
    cutoff: f64,
    early_out: f64,
    background: BackgroundPolicy,
}

impl std::fmt::Debug for DeviceCompositeImage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DeviceCompositeImage")
            .field("extent", &self.extent)
            .finish_non_exhaustive()
    }
}

impl DeviceCompositeImage {
    pub fn extent(&self) -> (u32, u32) {
        self.extent
    }

    pub fn buffer(&self) -> &BufferHandle {
        &self.buffer
    }

    pub(crate) fn read(
        &self,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<CompositeImage, DomainError> {
        cancel.check()?;
        let (width, height) = self.extent;
        let ticket =
            ctx.readback_buffer(&self.buffer, 0, u64::from(width) * u64::from(height) * 32)?;
        let bytes = wait_map(ctx, &ticket)?;
        cancel.check()?;
        decode_image(
            &bytes,
            self.extent,
            self.cutoff,
            self.early_out,
            self.background,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compose_device(
    ctx: &mut GpuContext,
    tiles: &crate::gpu_tiles::DeviceTiles,
    sorted: &BufferHandle,
    colors: &BufferHandle,
    request: &crate::scene::ResidentRenderFrame,
    options: CompositeOptions,
    gpu_limit: u64,
    backward_gpu_limit: u64,
    cancel: &CancelToken,
) -> Result<(DeviceCompositeImage, RetainedRasterInput), DomainError> {
    cancel.check()?;
    let width = request.camera.width();
    let height = request.camera.height();
    let sources = tiles.source_count;
    let pairs = tiles.pair_count;
    let tile_count = tiles.tiles_x * tiles.tiles_y;
    let pixels = width.checked_mul(height).ok_or_else(|| range("pixels"))?;
    let macro_bins = request.device_radii && tiles.bin_size == MACRO_BIN_SIZE;
    let composite_groups = if macro_bins {
        raster_tile_groups((width, height))
    } else {
        pixels.div_ceil(64)
    };
    let prefix_bytes = composite_pack_bytes(sources.into(), pairs.into(), tile_count.into())?;
    let output_bytes = u64::from(pixels) * 32;
    let backward_bytes = u64::from(pixels) * RASTER_BACKWARD_STATE_BYTES_PER_PIXEL;
    let allocation_bytes = prefix_bytes + output_bytes;
    let other_bytes =
        ctx.training_buffer_capacity(output_bytes, BufferUsage::STORAGE_COPY) + output_bytes + 512;
    let account = ctx.resource_accounting();
    let limits = ctx.report().expect("live device").device_limits;
    let available_gpu = gpu_limit
        .min(account.budget_limit.unwrap_or(u64::MAX))
        .saturating_sub(account.active_bytes())
        .min(options.max_gpu_bytes);
    let reserved_pairs = ctx.training_work_buffer_capacity(&tiles.intersections)? / 8;
    let reserve = allocation_bytes + 16 * (reserved_pairs - u64::from(pairs));
    let mut input_desc = resident_composite_input(allocation_bytes);
    if ctx.migration_prepared_buffer_capacity(&input_desc) < reserve
        && reserve
            <= limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size)
        && ctx.migration_prepared_buffer_capacity(&resident_composite_input(reserve)) + other_bytes
            <= available_gpu
    {
        input_desc.size = reserve;
    }
    let peak = ctx.migration_prepared_buffer_capacity(&input_desc) + other_bytes;
    if peak > available_gpu {
        return Err(error(
            ErrorCode::AllocationFailed,
            "gpu_budget",
            "resident raster peak exceeds operation/context budget",
        ));
    }
    if allocation_bytes
        > limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
        || allocation_bytes / 4 > u64::from(u32::MAX)
        || composite_groups.max(sources.div_ceil(64)) > limits.max_compute_workgroups_per_dimension
        || !ctx.supports_sort_raster_dispatch(sources.max(pairs).max(tile_count))
    {
        return Err(error(
            ErrorCode::NoAdapter,
            "gpu_limits",
            "resident raster exceeds enabled limits",
        ));
    }
    let cutoff = request.thresholds.alpha_cutoff;
    let early_out = request.thresholds.early_out_transmittance;
    validate_cutoff(cutoff)?;
    validate_early_out(early_out)?;
    let background = options.background.rgb();
    let header = [
        width,
        height,
        tiles.bin_size,
        tiles.tiles_x,
        pack_f32(cutoff)?,
        pack_f32(early_out)?,
        sources,
        pairs,
        tiles.tiles_y,
        pack_f32(background[0])?,
        pack_f32(background[1])?,
        pack_f32(background[2])?,
        (prefix_bytes / 4) as u32,
        0,
        1,
        u32::from(macro_bins),
    ];
    let input = ctx.create_migration_prepared_buffer(input_desc)?;
    let output = make_buffer(
        ctx,
        "composite-output",
        output_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    let vjp = crate::gpu_raster_vjp::raster_byte_bounds(
        sources.into(),
        pairs.into(),
        tile_count.into(),
        pixels.into(),
    )?;
    let backward = (peak.max(vjp.gpu_peak) + backward_bytes <= available_gpu
        && ctx.training_work_buffer_capacity(&input)?
            + output_bytes
            + 2 * vjp.output
            + 4096
            + backward_bytes
            + tiles.projection.gpu_bytes()
            + tiles
                .compact_raster
                .as_ref()
                .map_or(0, |layout| layout.binding().1)
            <= gpu_limit.min(backward_gpu_limit)
        && backward_bytes
            <= limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size))
    .then(|| {
        make_buffer(
            ctx,
            "composite-backward",
            backward_bytes,
            BufferUsage::STORAGE_COPY,
        )
        .map(|buffer| RasterBackwardState {
            buffer,
            extent: (width, height),
            bytes: backward_bytes,
        })
    })
    .transpose()?;
    let params = make_buffer(ctx, "composite-params", 16, BufferUsage::UNIFORM_UPLOAD)?;
    let data: Vec<_> = [pixels, sources, pairs, tile_count]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    ctx.upload_buffer(&params, 0, &data)?;
    let data: Vec<_> = header.into_iter().flat_map(u32::to_le_bytes).collect();
    ctx.upload_buffer(&input, 0, &data)?;
    let pack = composite_pipeline(ctx, "pack_resident")?;
    let sorted_bytes =
        crate::sort_raster::sort_buffer_bounds(0, u64::from(pairs), u64::from(tile_count), 0)?
            .state;
    ctx.dispatch_resident_render(
        &pack,
        &params,
        (sorted, sorted_bytes),
        (&input, prefix_bytes),
        (&tiles.records, u64::from(sources) * 68),
        sources.max(pairs).max(tile_count),
    )?;
    let pack_colors = composite_pipeline(ctx, "pack_resident_colors")?;
    ctx.dispatch_compositing(
        &pack_colors,
        &params,
        colors,
        &input,
        u64::from(sources) * 12,
        prefix_bytes,
        sources,
    )?;
    if let Some(state) = &backward {
        let composite = composite_pipeline(
            ctx,
            if macro_bins {
                "composite_saved_macro"
            } else {
                "composite_saved"
            },
        )?;
        ctx.dispatch_resident_render(
            &composite,
            &params,
            (&input, prefix_bytes),
            (&output, output_bytes),
            (&state.buffer, state.bytes),
            if macro_bins {
                composite_groups
                    .checked_mul(64)
                    .ok_or_else(|| range("pixels"))?
            } else {
                pixels
            },
        )?;
    } else {
        let composite = pipe(ctx)?;
        ctx.dispatch_compositing(
            &composite,
            &params,
            &input,
            &output,
            prefix_bytes,
            output_bytes,
            pixels,
        )?;
    }
    cancel.check()?;
    Ok((
        DeviceCompositeImage {
            buffer: output,
            extent: (width, height),
            cutoff,
            early_out,
            background: options.background,
        },
        RetainedRasterInput {
            buffer: input,
            prefix_bytes,
            allocation_bytes,
            compact_raster: backward.as_ref().and(tiles.compact_raster.clone()),
            backward,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_composite(
    ctx: &mut GpuContext,
    bins: &TileBins,
    sorted: TileOrder<'_>,
    colors: &[[f64; 3]],
    cutoff: f64,
    early_out: f64,
    options: CompositeOptions,
    tile_peak: u64,
    sort_peak: u64,
    prior_dispatches: u32,
    host_peak: u64,
    validate_coverage_tail: bool,
    cancel: &CancelToken,
) -> Result<(CompositeImage, CompositeMetrics), DomainError> {
    let (image, metrics, _) = dispatch_composite_retaining(
        ctx,
        bins,
        sorted,
        colors,
        cutoff,
        early_out,
        options,
        tile_peak,
        sort_peak,
        prior_dispatches,
        host_peak,
        validate_coverage_tail,
        None,
        cancel,
    )?;
    Ok((image, metrics))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_composite_retaining(
    ctx: &mut GpuContext,
    bins: &TileBins,
    sorted: TileOrder<'_>,
    colors: &[[f64; 3]],
    cutoff: f64,
    early_out: f64,
    options: CompositeOptions,
    tile_peak: u64,
    sort_peak: u64,
    prior_dispatches: u32,
    host_peak: u64,
    validate_coverage_tail: bool,
    retain_gpu_limit: Option<u64>,
    cancel: &CancelToken,
) -> Result<
    (
        CompositeImage,
        CompositeMetrics,
        Option<RetainedRasterInput>,
    ),
    DomainError,
> {
    let report = ctx.report().expect("live report");
    let adapter = format!("{:?}/{}", report.backend, report.adapter.identity.name);
    let n = bins.projected.len() as u64;
    let p = sorted.pairs.len() as u64;
    let t = bins.tile_count() as u64;
    let m = u64::from(bins.width) * u64::from(bins.height);

    let mut metrics = CompositeMetrics {
        pair_count: p,
        pixel_count: m,
        tile_accounted_peak_bytes: tile_peak,
        sort_accounted_peak_bytes: sort_peak,
        composite_accounted_peak_bytes: 0,
        accounted_peak_bound_bytes: tile_peak.max(sort_peak),
        host_peak_bound_bytes: host_peak,
        composite_encode_ns: 0,
        composite_sync_ns: 0,
        dispatch_count: prior_dispatches,
        adapter,
    };

    cancel.check()?;
    // Known sizes / budget / device limits before host packing (still before
    // GPU alloc). Avoids building a large pack_input Vec that is already rejected.
    let input_bytes = composite_pack_bytes(n, p, t)?;
    let output_bytes = m.checked_mul(32).ok_or_else(|| range("pixels"))?;
    let composite_peak = preflight_composite_gpu(ctx, n, p, t, m, options.max_gpu_bytes)?;
    let limits = report.device_limits;
    let retained_bytes = retain_gpu_limit.and_then(|limit| {
        let allocation_bytes = input_bytes.checked_add(output_bytes)?;
        let peak = composite_peak.checked_add(output_bytes)?;
        let account = ctx.resource_accounting();
        let total = account.active_bytes().checked_add(peak)?;
        (allocation_bytes <= limits.max_buffer_size
            && allocation_bytes <= limits.max_storage_buffer_binding_size
            && allocation_bytes / 4 <= u64::from(u32::MAX)
            && peak <= options.max_gpu_bytes
            && total <= limit
            && account.budget_limit.is_none_or(|cap| total <= cap))
        .then_some(allocation_bytes)
    });
    let peak = composite_peak + retained_bytes.map_or(0, |_| output_bytes);
    metrics.composite_accounted_peak_bytes = peak;
    metrics.accounted_peak_bound_bytes = metrics.accounted_peak_bound_bytes.max(peak);

    let invocations = m.max(1) as u32;
    if invocations.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        || input_bytes > limits.max_storage_buffer_binding_size
        || output_bytes > limits.max_storage_buffer_binding_size
        || invocations == 0
    {
        return Err(error(
            ErrorCode::NoAdapter,
            "gpu_limits",
            "compositing storage or dispatch exceeds enabled device limits",
        ));
    }

    let tail_word_offset = retained_bytes.map_or(0, |_| (input_bytes / 4) as u32);
    let data = pack_composite_input(
        bins,
        sorted,
        colors,
        cutoff,
        early_out,
        options.background.rgb(),
        input_bytes,
        [tail_word_offset, 0, u32::from(validate_coverage_tail), 0],
    )?;

    let encode_start = Instant::now();
    let pipeline = pipe(ctx)?;
    let params = make_buffer(ctx, "composite-params", 16, BufferUsage::UNIFORM_UPLOAD)?;
    let params_bytes: Vec<u8> = [invocations, n as u32, p as u32, t as u32]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    ctx.upload_buffer(&params, 0, &params_bytes)?;

    let input = make_buffer(
        ctx,
        "composite-input",
        retained_bytes.unwrap_or(input_bytes),
        BufferUsage::STORAGE_COPY,
    )?;
    ctx.upload_buffer(&input, 0, &data)?;

    let output = make_buffer(
        ctx,
        "composite-output",
        output_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    metrics.composite_encode_ns = encode_start.elapsed().as_nanos();

    let sync_start = Instant::now();
    ctx.dispatch_compositing(
        &pipeline,
        &params,
        &input,
        &output,
        input_bytes,
        output_bytes,
        invocations,
    )?;
    metrics.dispatch_count += 1;
    let ticket = ctx.readback_buffer(&output, 0, output_bytes)?;
    let bytes = wait_map(ctx, &ticket)?;
    metrics.composite_sync_ns = sync_start.elapsed().as_nanos();

    drop(ticket);
    drop(output);
    let retained = retained_bytes.map(|allocation_bytes| RetainedRasterInput {
        buffer: input,
        prefix_bytes: input_bytes,
        allocation_bytes,
        backward: None,
        compact_raster: None,
    });
    drop(params);
    drop(data);

    let image = decode_image(
        &bytes,
        (sorted.width, sorted.height),
        cutoff,
        early_out,
        options.background,
    )?;
    Ok((image, metrics, retained))
}

#[allow(clippy::too_many_arguments)]
fn execute(
    ctx: &mut GpuContext,
    request: &RenderRequest,
    mut options: CompositeOptions,
    cutoff: f64,
    early_out: f64,
    entry_peak: u64,
    cancel: &CancelToken,
) -> Result<(CompositeImage, CompositeMetrics, TileBins, SortedRaster), DomainError> {
    let (bins, tile_metrics) =
        GpuTileBuilder::build_cancellable(ctx, request, options.tile, cancel)?;
    require_empty_pending(ctx)?;
    cancel.check()?;

    let n = bins.projected.len() as u64;
    let p = bins.pairs.len() as u64;
    let t = bins.tile_count() as u64;
    let m = u64::from(bins.width) * u64::from(bins.height);
    if p > options.max_pairs {
        return Err(range("pairs"));
    }
    let mid_peak = host_peak_bound_with_bins(&bins, p, t, m)?;
    if mid_peak > options.max_host_bytes {
        return Err(range("host_bytes"));
    }
    // Exact F05 composite peak with realized P — before F04 GPU work.
    preflight_composite_gpu(ctx, n, p, t, m, options.max_gpu_bytes)?;
    // Deduct caller-owned bins capacity; colors still deferred.
    let bins_bytes = bins_payload_bytes(&bins)?;
    options.sort.max_host_bytes = options
        .max_host_bytes
        .saturating_sub(bins_bytes)
        .min(options.sort.max_host_bytes);

    let (sorted, sort_metrics) =
        GpuSortRaster::build_cancellable(ctx, &bins, cutoff, options.sort, cancel)?;
    require_empty_pending(ctx)?;
    cancel.check()?;

    let colors = collect_scene_sh0_colors(request)?;
    // Always dispatch composite — including P=0 — so every pixel is shader-written.
    let (image, metrics) = dispatch_composite(
        ctx,
        &bins,
        sorted.order(),
        &colors,
        cutoff,
        early_out,
        options,
        tile_metrics.accounted_peak_bound_bytes,
        sort_metrics.accounted_peak_bound_bytes,
        tile_metrics.dispatch_count + sort_metrics.dispatch_count,
        entry_peak.max(mid_peak),
        false,
        cancel,
    )?;
    Ok((image, metrics, bins, sorted))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sort_raster::SortedTiles;
    use crate::{ProjectedTileSplat, TILE_CONTRACT_VERSION, TileCoverage, TilePair};
    use crate::{SortedTilePair, TileRange};

    #[test]
    fn composite_input_direct_bytes_match_raster_layout() {
        let mut bins = TileBins::empty(9, 2, CompositeOptions::default().tile).unwrap();
        bins.projected = vec![
            None,
            Some(ProjectedTileSplat {
                source_index: 1,
                pixel: [8.25, 1.25],
                depth: 2.0,
                ray_depth: 3.0,
                radius_px: [4.0, 5.0],
                normalized_radius: 0.0,
                covariance: [1.0, -0.25, 2.0],
                opacity: 0.75,
                tile_bounds: [1, 0, 2, 1],
            }),
        ];
        let sorted = SortedTiles {
            alpha_cutoff: 0.125,
            pairs: vec![SortedTilePair {
                tile_id: 1,
                depth_key: 0x1234_5678,
                source_index: 1,
                input_index: 0,
            }],
            tile_ranges: vec![
                TileRange { start: 0, count: 0 },
                TileRange { start: 0, count: 1 },
            ],
        };
        let colors = [[0.0; 3], [0.25, 0.5, 0.75]];
        let background = [0.0, 0.25, 0.5];
        let input_bytes = composite_pack_bytes(2, 1, 2).unwrap();
        let legacy =
            pack_input(&bins, sorted.order(&bins), &colors, 0.125, 0.25, background).unwrap();
        for controls in [[0; 4], [0, 0, 1, 0], [(input_bytes / 4) as u32, 0, 1, 0]] {
            let data = pack_composite_input(
                &bins,
                sorted.order(&bins),
                &colors,
                0.125,
                0.25,
                background,
                input_bytes,
                controls,
            )
            .unwrap();
            let mut expected = legacy.clone();
            expected[12..16].copy_from_slice(&controls);
            assert_eq!(data.len() as u64, input_bytes);
            assert!(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes)
                    .eq(expected)
            );
            assert_eq!(&data[64..128], &[0; 64]);
            assert_eq!(&data[196..200], &[0x78, 0x56, 0x34, 0x12]);
            assert_eq!(
                &data[208..224],
                &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
            );
        }
        bins.projected[1].as_mut().unwrap().covariance = [1.0, 1.0, 1.0];
        assert_eq!(
            pack_composite_input(
                &bins,
                sorted.order(&bins),
                &colors,
                0.125,
                0.25,
                background,
                input_bytes,
                [0; 4],
            )
            .unwrap_err()
            .code(),
            ErrorCode::ValueOutOfRange
        );
    }

    #[test]
    fn macro_batch_preserves_pixels_backward_state_and_tail_validation() {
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
        let (width, height, sources, pairs, tiles) = (17u32, 17u32, 2u32, 67u32, 4u32);
        let pixels = width * height;
        let mut words = vec![
            width,
            height,
            16,
            2,
            0.1_f32.to_bits(),
            0.001_f32.to_bits(),
            sources,
            pairs,
            2,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
        ];
        let mut record = [0; 16];
        record[0] = 7.5_f32.to_bits();
        record[1] = 7.5_f32.to_bits();
        record[3] = 2.0_f32.to_bits();
        record[6] = 1000.0_f32.to_bits();
        record[8] = 1000.0_f32.to_bits();
        record[9] = 0.8_f32.to_bits();
        record[10] = 0.2_f32.to_bits();
        words.extend(record);
        record[10] = f32::INFINITY.to_bits();
        words.extend(record);
        for index in 0..65 {
            let mask = if index % 2 == 0 { 0b1111 } else { 0b0101 };
            words.extend([mask, 0, 0, 0]);
        }
        words.extend([0b0010, 0, 1, 1]);
        words.extend([0b0001, 0, 0, 0]);
        words.extend([0, 66, 66, 1, 67, 0, 67, 0]);
        let packed = words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let input_bytes = packed.len() as u64;
        let image_bytes = u64::from(pixels) * 32;
        let state_bytes = u64::from(pixels) * 16;
        let input = make_buffer(
            &mut ctx,
            "composite-test-input",
            input_bytes,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let image = make_buffer(
            &mut ctx,
            "composite-test-image",
            image_bytes,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let state = make_buffer(
            &mut ctx,
            "composite-test-state",
            state_bytes,
            BufferUsage::STORAGE_COPY,
        )
        .unwrap();
        let params = make_buffer(
            &mut ctx,
            "composite-test-params",
            16,
            BufferUsage::UNIFORM_UPLOAD,
        )
        .unwrap();
        ctx.upload_buffer(&input, 0, &packed).unwrap();
        let param_words: Vec<_> = [pixels, sources, pairs, tiles]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        ctx.upload_buffer(&params, 0, &param_words).unwrap();

        let run = |ctx: &mut GpuContext, entry, invocations| {
            ctx.upload_buffer(&image, 0, &vec![0xff; image_bytes as usize])
                .unwrap();
            ctx.upload_buffer(&state, 0, &vec![0xff; state_bytes as usize])
                .unwrap();
            let pipe = composite_pipeline(ctx, entry).unwrap();
            ctx.dispatch_resident_render(
                &pipe,
                &params,
                (&input, input_bytes),
                (&image, image_bytes),
                (&state, state_bytes),
                invocations,
            )
            .unwrap();
            let image_read = ctx.readback_buffer(&image, 0, image_bytes).unwrap();
            let state_read = ctx.readback_buffer(&state, 0, state_bytes).unwrap();
            let submission = ctx.submit().unwrap();
            ctx.wait(submission, None).unwrap();
            (
                ctx.map_readback(&image_read).unwrap(),
                ctx.map_readback(&state_read).unwrap(),
            )
        };
        let direct = run(&mut ctx, "composite_saved", pixels);
        let batch = run(
            &mut ctx,
            "composite_saved_macro",
            64 * raster_tile_groups((width, height)),
        );
        assert_eq!(batch, direct);
        let word = |bytes: &[u8], index: usize| {
            u32::from_le_bytes(bytes[4 * index..4 * index + 4].try_into().unwrap())
        };
        assert_eq!(word(&batch.0, 6), 0);
        assert_eq!(word(&batch.0, 8 * 8 + 6), 1);
        assert_eq!(word(&batch.1, 4 * 8 + 2) >> 31, 1);
        assert_eq!(word(&batch.1, 4 * 16 + 2), 67);
        assert_eq!(word(&batch.0, 8 * 288 + 3), 1.0_f32.to_bits());
    }

    #[test]
    fn gpu_training_coverage_checks_numeric_tail_after_early_out() {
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
        let options = CompositeOptions::default();
        let cutoff = 1e-4;
        let make = |source_index, depth, covariance| {
            Some(ProjectedTileSplat {
                source_index,
                pixel: [0.5, 0.5],
                depth,
                ray_depth: depth,
                radius_px: [64.0, 64.0],
                normalized_radius: 0.0,
                covariance,
                opacity: 0.99,
                tile_bounds: [0, 0, 1, 1],
            })
        };
        let bins = TileBins {
            contract_version: TILE_CONTRACT_VERSION,
            projection_alpha_cutoff: cutoff,
            width: 8,
            height: 1,
            tile_size: 8,
            tiles_x: 1,
            tiles_y: 1,
            projected: vec![
                make(0, 1.0, [1000.0, 0.0, 1000.0]),
                make(1, 2.0, [2e-38, 0.0, 1.0]),
            ],
            pairs: (0..2)
                .map(|source_index| TilePair {
                    source_index,
                    tile_id: 0,
                })
                .collect(),
            coverage: (0..2)
                .map(|source_index| TileCoverage {
                    source_index,
                    pair_offset: source_index,
                    pair_count: 1,
                })
                .collect(),
            inclusive_offsets: vec![1, 2],
            training_tile_mask: None,
        };
        let full_error =
            GpuSortRaster::build_cancellable(&mut ctx, &bins, cutoff, options.sort, &cancel)
                .unwrap_err();
        assert_eq!(full_error.code(), ErrorCode::ValueOutOfRange);
        let sorted = GpuSortRaster::build_with_coverage(
            &mut ctx,
            &bins,
            cutoff,
            options.sort,
            false,
            &cancel,
        )
        .unwrap();
        let composite = |ctx: &mut GpuContext, validate_tail| {
            dispatch_composite(
                ctx,
                &bins,
                sorted.tiles.order(&bins),
                &[[0.5; 3]; 2],
                cutoff,
                0.1,
                options,
                0,
                0,
                0,
                0,
                validate_tail,
                &cancel,
            )
        };
        let (accepted_prefix, _) = composite(&mut ctx, false).unwrap();
        assert!(
            accepted_prefix
                .pixels
                .iter()
                .all(|pixel| pixel.transmittance == 1.0)
        );
        assert_eq!(
            composite(&mut ctx, true).unwrap_err().code(),
            full_error.code()
        );
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        assert_eq!(ctx.retained_submission_count(), 0);
    }
}
