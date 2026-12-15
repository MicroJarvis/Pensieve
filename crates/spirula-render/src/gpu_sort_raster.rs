//! Real GPU stable LSD radix sort and conic raster coverage for P4-F04.
//!
//! Radix histogram, two-level prefix scan and stable scatter run on device.
//! The host packs inputs, submits and reads back. The operation metrics record
//! host encode/sync time; stage diagnostics can separately capture GPU timestamps.
use crate::gpu_tiles::DeviceTiles;
use crate::sort_raster::{RasterPlan, SortedTiles, range};
use crate::tiles::error;
use crate::{
    PixelCoverage, SORT_RASTER_VERSION, SortRasterOptions, SortedRaster, SortedTilePair, TileBins,
    TileRange,
};
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, ComputePipelineHandle, GpuContext,
    ResourceLabel, SortRadixDispatch, SpecConstants,
};
use std::time::{Duration, Instant};

const WGSL: &str = include_str!("../shaders/sort-raster.wgsl");
const SUBGROUP_SCATTER_WGSL: &str = include_str!("../shaders/sort-radix-scatter.wgsl");
const PREFIX_BLOCK_SIZE: u32 = 1024;

fn radix_bit_end(tile_count: u32) -> u32 {
    u32::BITS + (u32::BITS - tile_count.saturating_sub(1).leading_zeros())
}

fn supports_subgroup_scatter(ctx: &GpuContext) -> bool {
    let device = ctx.report().expect("live device");
    device.enabled_features.subgroup
        && device.device_limits.max_compute_workgroup_storage_size >= 1280
}

#[derive(Clone, Debug)]
pub struct SortRasterMetrics {
    pub pair_count: u64,
    pub raster_tests: u64,
    pub radix_scratch_bytes: u64,
    pub tile_range_bytes: u64,
    pub raster_output_bytes: u64,
    /// Upper bound for this call's GPU buffers + staging; not physical VRAM.
    pub accounted_peak_bound_bytes: u64,
    pub sort_readback_bytes: u64,
    pub sort_encode_ns: u128,
    pub sort_sync_ns: u128,
    pub raster_sync_ns: u128,
    pub dispatch_count: u32,
    pub adapter: String,
}

pub struct GpuSortRaster;

pub(crate) struct GpuSortedTiles {
    pub tiles: SortedTiles,
    pub coverage: Option<Vec<PixelCoverage>>,
    pub metrics: SortRasterMetrics,
}

impl GpuSortRaster {
    pub fn build(
        ctx: &mut GpuContext,
        bins: &TileBins,
        cutoff: f64,
        options: SortRasterOptions,
    ) -> Result<(SortedRaster, SortRasterMetrics), DomainError> {
        Self::build_cancellable(ctx, bins, cutoff, options, &CancelToken::new())
    }

    /// Exclusive `&mut GpuContext` owns the pending queue for this call.
    /// Unrelated unsubmitted work is rejected unchanged; accepted submissions
    /// stay context-owned across timeout until `wait_retained_submissions`.
    pub fn build_cancellable(
        ctx: &mut GpuContext,
        bins: &TileBins,
        cutoff: f64,
        options: SortRasterOptions,
        cancel: &CancelToken,
    ) -> Result<(SortedRaster, SortRasterMetrics), DomainError> {
        Self::build_with_coverage(ctx, bins, cutoff, options, true, cancel)?.into_full(bins)
    }

    pub(crate) fn build_with_coverage(
        ctx: &mut GpuContext,
        bins: &TileBins,
        cutoff: f64,
        options: SortRasterOptions,
        with_coverage: bool,
        cancel: &CancelToken,
    ) -> Result<GpuSortedTiles, DomainError> {
        let plan = options.plan(bins, cutoff)?;
        cancel.check()?;
        ctx.poll_host_lost();
        ctx.device_handle()?;
        if !ctx.backend_is_host() {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "gpu_context",
                "sort/raster requires a real GPU",
            ));
        }
        let pending = ctx.pending_resource_counts();
        if pending.commands != 0
            || pending.stagings != 0
            || pending.buffers != 0
            || pending.textures != 0
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "pending_queue",
                "sort/raster requires an empty unsubmitted queue",
            ));
        }
        let result = execute(ctx, bins, cutoff, options, plan, with_coverage, cancel);
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }

    pub(crate) fn encode_device(
        ctx: &mut GpuContext,
        tiles: &DeviceTiles,
        options: SortRasterOptions,
        cancel: &CancelToken,
    ) -> Result<BufferHandle, DomainError> {
        Self::encode_device_with_radix_pass(
            ctx,
            tiles,
            options,
            cancel,
            std::env::var_os("SPIRULA_BATCH_RADIX_PASS").is_some_and(|value| value == "1"),
        )
    }

    fn encode_device_with_radix_pass(
        ctx: &mut GpuContext,
        tiles: &DeviceTiles,
        options: SortRasterOptions,
        cancel: &CancelToken,
        batch_radix: bool,
    ) -> Result<BufferHandle, DomainError> {
        let pairs = u64::from(tiles.pair_count);
        let tile_count = u64::from(tiles.tiles_x) * u64::from(tiles.tiles_y);
        let bounds = crate::sort_raster::sort_buffer_bounds(0, pairs, tile_count, 0)?;
        let plan = RasterPlan {
            n: 0,
            p: tiles.pair_count,
            t: u32::try_from(tile_count).map_err(|_| range("tiles"))?,
            m: 0,
            groups: pairs.div_ceil(64) as u32,
            state_bytes: bounds.state,
            input_bytes: 8 * pairs.max(1),
            sort_readback_bytes: 0,
            first_gpu_peak: 0,
            second_gpu_peak: 0,
            raster_tests: 0,
        };
        let limits = ctx.report().expect("live device").device_limits;
        if !ctx.supports_sort_raster_dispatch(plan.p.max(plan.t))
            || plan.state_bytes > limits.max_storage_buffer_binding_size
        {
            return Err(error(
                ErrorCode::NoAdapter,
                "gpu_limits",
                "resident sort exceeds enabled limits",
            ));
        }
        let pair_bytes = ctx.training_work_buffer_capacity(&tiles.intersections)?;
        let retained = pair_bytes
            + ctx.training_work_buffer_capacity(&tiles.records)?
            + tiles.projection.gpu_bytes();
        // Reserve both ping-pong buffers for the same intersection bucket.
        // On a hit, bind and clear only the checked range of each lease.
        let reserve =
            crate::sort_raster::sort_buffer_bounds(0, pair_bytes / 8, tile_count, 0)?.state;
        let [a, b] = ["sort-state-a", "sort-state-b"].map(|name| {
            let mut desc = BufferDesc {
                label: ResourceLabel::parse(&format!("spirula:render:buffer:{name}"))
                    .expect("static sort-raster label"),
                size: plan.state_bytes,
                usage: BufferUsage::STORAGE_COPY,
            };
            if ctx.migration_prepared_buffer_capacity(&desc) < reserve {
                desc.size = reserve;
            }
            desc
        });
        let additional = ctx.migration_prepared_buffer_capacity(&a)
            + ctx.migration_prepared_buffer_capacity(&b)
            + 4096;
        let (a, b) = if reserve
            <= limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
            && budget(ctx, options, retained + additional, additional).is_ok()
        {
            (
                ctx.create_migration_prepared_buffer(a)?,
                ctx.create_migration_prepared_buffer(b)?,
            )
        } else {
            let exact = 2 * ctx
                .training_buffer_capacity(plan.state_bytes, BufferUsage::STORAGE_COPY)
                + 4096;
            budget(ctx, options, retained + exact, exact)?;
            (
                make_buffer(
                    ctx,
                    "sort-state-a",
                    plan.state_bytes,
                    BufferUsage::STORAGE_COPY,
                )?,
                make_buffer(
                    ctx,
                    "sort-state-b",
                    plan.state_bytes,
                    BufferUsage::STORAGE_COPY,
                )?,
            )
        };
        if ctx.stage_timing_active() {
            for (counter, handle) in [
                ("sort_input_capacity_words", &tiles.intersections),
                ("sort_a_capacity_words", &a),
                ("sort_b_capacity_words", &b),
            ] {
                let capacity = ctx.training_work_buffer_capacity(handle)?;
                if let Ok(words) = u32::try_from(capacity / 4) {
                    ctx.record_stage_work_count(counter, words);
                }
            }
        }
        if plan.p > 0 {
            let keys = pipe(ctx, "keys_resident")?;
            let params = uniform(ctx, plan, 0)?;
            ctx.dispatch_resident_render(
                &keys,
                &params,
                (&tiles.intersections, plan.input_bytes),
                (&a, plan.state_bytes),
                (&tiles.records, u64::from(tiles.source_count) * 68),
                plan.p,
            )?;
        }
        let subgroup_scatter = plan.p > 0 && supports_subgroup_scatter(ctx);
        let (sorted, _) = encode_radix(ctx, plan, a, b, subgroup_scatter, batch_radix, cancel)?;
        if subgroup_scatter {
            ctx.record_stage_work_count("sort_subgroup_pairs", plan.p);
        }
        ctx.record_stage_work_count("sort_pairs", plan.p);
        Ok(sorted)
    }
}

impl GpuSortedTiles {
    pub(crate) fn into_full(
        self,
        bins: &TileBins,
    ) -> Result<(SortedRaster, SortRasterMetrics), DomainError> {
        let sorted = SortedRaster {
            contract_version: SORT_RASTER_VERSION,
            width: bins.width,
            height: bins.height,
            tile_size: bins.tile_size,
            alpha_cutoff: self.tiles.alpha_cutoff,
            effective_alpha_cutoff: self.tiles.alpha_cutoff as f32,
            pairs: self.tiles.pairs,
            tile_ranges: self.tiles.tile_ranges,
            pixels: self.coverage.expect("full coverage was requested"),
        };
        sorted.validate_against(bins)?;
        Ok((sorted, self.metrics))
    }
}

fn make_buffer(
    ctx: &mut GpuContext,
    name: &str,
    bytes: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_training_buffer(BufferDesc {
        label: ResourceLabel::parse(&format!("spirula:render:buffer:{name}"))
            .expect("static sort-raster label"),
        size: bytes,
        usage,
    })
}

fn pipe(ctx: &mut GpuContext, entry: &str) -> Result<ComputePipelineHandle, DomainError> {
    ctx.obtain_compute_pipeline(ComputePipelineDesc {
        source: WGSL.to_owned(),
        entry_point: entry.to_owned(),
        spec: SpecConstants::empty(),
        bind_layout_version: 1,
        label: ResourceLabel::parse(&format!(
            "spirula:render:pipeline:sort-{}",
            entry.replace('_', "-")
        ))
        .expect("pipeline label"),
    })
}

fn uniform(
    ctx: &mut GpuContext,
    plan: RasterPlan,
    shift: u32,
) -> Result<BufferHandle, DomainError> {
    let handle = make_buffer(ctx, "sort-params", 16, BufferUsage::UNIFORM_UPLOAD)?;
    let bytes: Vec<u8> = [plan.p, plan.n, shift, plan.t]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    ctx.upload_buffer(&handle, 0, &bytes)?;
    Ok(handle)
}

fn budget(
    ctx: &GpuContext,
    options: SortRasterOptions,
    operation_peak: u64,
    additional: u64,
) -> Result<(), DomainError> {
    let current = ctx.resource_accounting();
    if operation_peak > options.max_gpu_bytes
        || current
            .active_bytes()
            .checked_add(additional)
            .is_none_or(|n| current.budget_limit.is_some_and(|cap| n > cap))
    {
        return Err(error(
            ErrorCode::AllocationFailed,
            "gpu_budget",
            "sort/raster peak exceeds operation/context accounted budget",
        ));
    }
    Ok(())
}

fn f32_bits(v: f64) -> Result<u32, DomainError> {
    let f = v as f32;
    if !v.is_finite() || !f.is_finite() || (v != 0.0 && f == 0.0) {
        return Err(range("f32_projection"));
    }
    Ok(f.to_bits())
}

fn input_words(bins: &TileBins, cutoff: f64, plan: RasterPlan) -> Result<Vec<u32>, DomainError> {
    let mut words = Vec::with_capacity(plan.input_bytes as usize / 4);
    words.extend([
        bins.width,
        bins.height,
        bins.tile_size,
        bins.tiles_x,
        f32_bits(cutoff)?,
        bins.tiles_y,
        plan.n,
        plan.p,
    ]);
    for item in &bins.projected {
        if let Some(p) = item {
            let xx = p.covariance[0] as f32;
            let xy = p.covariance[1] as f32;
            let yy = p.covariance[2] as f32;
            let det = xx * yy - xy * xy;
            if !det.is_finite()
                || det <= 0.0
                || !(yy / det).is_finite()
                || !(xy / det).is_finite()
                || !(xx / det).is_finite()
            {
                return Err(range("f32_covariance"));
            }
            let opacity = p.opacity as f32;
            if !opacity.is_finite() || (p.opacity != 0.0 && opacity == 0.0) || opacity < 0.0 {
                return Err(range("f32_opacity"));
            }
            let values = [
                p.pixel[0],
                p.pixel[1],
                p.depth,
                p.ray_depth,
                p.radius_px[0],
                p.radius_px[1],
                p.covariance[0],
                p.covariance[1],
                p.covariance[2],
                p.opacity,
            ];
            for value in values {
                words.push(f32_bits(value)?);
            }
            words.extend(p.tile_bounds);
            words.extend([0, 1]);
        } else {
            words.extend([0u32; 16]);
        }
    }
    for pair in &bins.pairs {
        words.extend([pair.tile_id as u32, pair.source_index as u32]);
    }
    Ok(words)
}

fn wait_map(
    ctx: &mut GpuContext,
    ticket: &spirula_gpu::ReadbackTicket,
) -> Result<Vec<u8>, DomainError> {
    let submission = ctx.submit()?;
    // Timeout retains accepted resources; caller may wait_retained_submissions.
    ctx.wait(submission, Some(Duration::from_secs(30)))?;
    ctx.map_readback(ticket)
}

fn encode_radix(
    ctx: &mut GpuContext,
    plan: RasterPlan,
    mut a: BufferHandle,
    mut b: BufferHandle,
    subgroup_scatter: bool,
    batch_radix: bool,
    cancel: &CancelToken,
) -> Result<(BufferHandle, u32), DomainError> {
    let work = plan.p.max(plan.n).max(16);
    let mut dispatches = 0;
    if plan.p > 0 {
        let histogram = pipe(ctx, "histogram")?;
        let prefix = pipe(ctx, "prefix")?;
        let blocks = (16 * plan.groups).div_ceil(PREFIX_BLOCK_SIZE);
        let prefix_blocks = (blocks > 1)
            .then(|| pipe(ctx, "prefix_blocks"))
            .transpose()?;
        let scatter = if subgroup_scatter {
            ctx.obtain_compute_pipeline(ComputePipelineDesc {
                source: SUBGROUP_SCATTER_WGSL.to_owned(),
                entry_point: "scatter".to_owned(),
                spec: SpecConstants::empty(),
                bind_layout_version: 1,
                label: ResourceLabel::parse("spirula:render:pipeline:sort-subgroup-scatter")
                    .expect("pipeline label"),
            })?
        } else {
            pipe(ctx, "scatter")?
        };
        let stages = [
            Some((&histogram, false, plan.p)),
            Some((&prefix, true, blocks * 64)),
            prefix_blocks.as_ref().map(|pipeline| (pipeline, false, 1)),
            Some((&scatter, false, work)),
        ];
        let mut round_parameters = Vec::new();
        for shift in (0..radix_bit_end(plan.t)).step_by(4) {
            cancel.check()?;
            let params = uniform(ctx, plan, shift)?;
            if batch_radix {
                round_parameters.push(params);
                continue;
            }
            for (pipeline, reverse, invocations) in stages.into_iter().flatten() {
                let (input, output) = if reverse { (&b, &a) } else { (&a, &b) };
                ctx.dispatch_sort_raster(
                    pipeline,
                    &params,
                    input,
                    output,
                    plan.state_bytes,
                    plan.state_bytes,
                    invocations,
                )?;
                dispatches += 1;
            }
            std::mem::swap(&mut a, &mut b);
        }
        if batch_radix {
            let radix_dispatches: Vec<_> = round_parameters
                .iter()
                .enumerate()
                .flat_map(|(round, params)| {
                    stages
                        .into_iter()
                        .flatten()
                        .map(move |(pipeline, reverse, invocations)| SortRadixDispatch {
                            pipeline,
                            params,
                            reverse: reverse ^ !round.is_multiple_of(2),
                            invocations,
                        })
                })
                .collect();
            cancel.check()?;
            ctx.dispatch_sort_radix_pass([&a, &b], plan.state_bytes, &radix_dispatches)?;
            dispatches = radix_dispatches.len() as u32;
            if !round_parameters.len().is_multiple_of(2) {
                std::mem::swap(&mut a, &mut b);
            }
        }
    }
    cancel.check()?;
    let ranges = pipe(ctx, "ranges_in_place")?;
    let params = uniform(ctx, plan, 0)?;
    ctx.dispatch_sort_raster(&ranges, &params, &b, &a, 4, plan.state_bytes, plan.t)?;
    Ok((a, dispatches + 1))
}

fn execute(
    ctx: &mut GpuContext,
    bins: &TileBins,
    cutoff: f64,
    options: SortRasterOptions,
    plan: RasterPlan,
    with_coverage: bool,
    cancel: &CancelToken,
) -> Result<GpuSortedTiles, DomainError> {
    let device = ctx.report().expect("live report");
    let adapter = format!("{:?}/{}", device.backend, device.adapter.identity.name);
    let mut metrics = SortRasterMetrics {
        pair_count: u64::from(plan.p),
        raster_tests: plan.raster_tests,
        radix_scratch_bytes: 2 * (u64::from(plan.p) * 16 + u64::from(plan.groups) * 64),
        tile_range_bytes: u64::from(plan.t) * 8,
        raster_output_bytes: if with_coverage {
            u64::from(plan.m) * 16
        } else {
            0
        },
        accounted_peak_bound_bytes: 0,
        sort_readback_bytes: plan.sort_readback_bytes,
        sort_encode_ns: 0,
        sort_sync_ns: 0,
        raster_sync_ns: 0,
        dispatch_count: 0,
        adapter,
    };
    if plan.p == 0 {
        return Ok(GpuSortedTiles {
            tiles: SortedTiles {
                alpha_cutoff: cutoff,
                pairs: vec![],
                tile_ranges: vec![TileRange { start: 0, count: 0 }; plan.t as usize],
            },
            coverage: with_coverage.then(|| vec![PixelCoverage::default(); plan.m as usize]),
            metrics,
        });
    }

    let limits = device.device_limits;
    let invocations = plan.p.max(plan.n).max(plan.t).max(16);
    let invocations = if with_coverage {
        invocations.max(plan.m)
    } else {
        invocations
    };
    if !ctx.supports_sort_raster_dispatch(invocations)
        || plan.state_bytes > limits.max_storage_buffer_binding_size
        || plan.input_bytes > limits.max_storage_buffer_binding_size
        || metrics.raster_output_bytes > limits.max_storage_buffer_binding_size
    {
        return Err(error(
            ErrorCode::NoAdapter,
            "gpu_limits",
            "sort/raster storage or dispatch exceeds enabled device limits",
        ));
    }

    metrics.accounted_peak_bound_bytes = if with_coverage {
        plan.first_gpu_peak.max(plan.second_gpu_peak)
    } else {
        plan.first_gpu_peak
    };
    budget(
        ctx,
        options,
        metrics.accounted_peak_bound_bytes,
        metrics.accounted_peak_bound_bytes,
    )?;

    let words = input_words(bins, cutoff, plan)?;
    let data: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let keys = pipe(ctx, "keys")?;
    let raster = with_coverage.then(|| pipe(ctx, "raster")).transpose()?;

    let source = make_buffer(
        ctx,
        "sort-input",
        plan.input_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    let a = make_buffer(
        ctx,
        "sort-state-a",
        plan.state_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    let b = make_buffer(
        ctx,
        "sort-state-b",
        plan.state_bytes,
        BufferUsage::STORAGE_COPY,
    )?;

    let started = Instant::now();
    ctx.upload_buffer(&source, 0, &data)?;
    let key_uniform = uniform(ctx, plan, 0)?;
    let work = plan.p.max(plan.n).max(16);
    ctx.dispatch_sort_raster(
        &keys,
        &key_uniform,
        &source,
        &a,
        plan.input_bytes,
        plan.state_bytes,
        work,
    )?;
    let (a, dispatches) = encode_radix(ctx, plan, a, b, false, false, cancel)?;
    metrics.dispatch_count = 1 + dispatches;
    metrics.sort_encode_ns = started.elapsed().as_nanos();
    let sync = Instant::now();
    let keys_ticket = ctx.readback_buffer(&a, 32, u64::from(plan.p) * 16)?;
    let range_offset = 32 + 16 * u64::from(plan.p) + 64 * u64::from(plan.groups);
    let ranges_ticket = ctx.readback_buffer(&a, range_offset, u64::from(plan.t) * 8)?;
    let key_bytes = wait_map(ctx, &keys_ticket)?;
    let range_bytes = ctx.map_readback(&ranges_ticket)?;
    metrics.sort_sync_ns = sync.elapsed().as_nanos();
    drop(keys_ticket);
    drop(ranges_ticket);
    drop(source);
    drop(data);
    cancel.check()?;

    let pairs = key_bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|row| {
            let w = row.as_chunks::<4>().0;
            SortedTilePair {
                tile_id: u32::from_le_bytes(w[0]),
                depth_key: u32::from_le_bytes(w[1]),
                source_index: u32::from_le_bytes(w[2]),
                input_index: u32::from_le_bytes(w[3]),
            }
        })
        .collect();
    drop(key_bytes);
    let tile_ranges = range_bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|row| {
            let w = row.as_chunks::<4>().0;
            TileRange {
                start: u32::from_le_bytes(w[0]),
                count: u32::from_le_bytes(w[1]),
            }
        })
        .collect();
    drop(range_bytes);

    let tiles = SortedTiles {
        alpha_cutoff: cutoff,
        pairs,
        tile_ranges,
    };
    let Some(raster) = raster else {
        drop(a);
        tiles.order(bins).validate_against(bins)?;
        return Ok(GpuSortedTiles {
            tiles,
            coverage: None,
            metrics,
        });
    };

    let raster_additional = plan.second_gpu_peak.saturating_sub(plan.state_bytes);
    budget(ctx, options, plan.second_gpu_peak, raster_additional)?;

    let started = Instant::now();
    let out = make_buffer(
        ctx,
        "raster-coverage",
        u64::from(plan.m) * 16,
        BufferUsage::STORAGE_COPY,
    )?;
    let params = uniform(ctx, plan, 0)?;
    ctx.dispatch_sort_raster(
        &raster,
        &params,
        &a,
        &out,
        plan.state_bytes,
        u64::from(plan.m) * 16,
        plan.m,
    )?;
    let ticket = ctx.readback_buffer(&out, 0, u64::from(plan.m) * 16)?;
    let bytes = wait_map(ctx, &ticket)?;
    metrics.raster_sync_ns = started.elapsed().as_nanos();
    metrics.dispatch_count += 1;
    cancel.check()?;
    drop(params);
    drop(out);
    drop(a);
    drop(ticket);

    let mut pixels = Vec::with_capacity(plan.m as usize);
    for row in bytes.as_chunks::<16>().0 {
        let w = row.as_chunks::<4>().0;
        if u32::from_le_bytes(w[3]) != 0 {
            return Err(range("gpu_raster_numeric"));
        }
        pixels.push(PixelCoverage {
            count: u32::from_le_bytes(w[0]),
            first_source: u32::from_le_bytes(w[1]),
            max_alpha: f64::from(f32::from_bits(u32::from_le_bytes(w[2]))),
        });
    }
    Ok(GpuSortedTiles {
        tiles,
        coverage: Some(pixels),
        metrics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_tiles::ResidentProjection;
    use spirula_gpu::CapabilityRequest;

    #[test]
    fn radix_keeps_the_highest_possible_tile_digit() {
        for (tiles, rounds) in [(1, 8), (16, 9), (17, 10), (4096, 11), (4097, 12)] {
            assert_eq!((0..radix_bit_end(tiles)).step_by(4).len(), rounds);
        }
        assert_eq!(radix_bit_end(u32::MAX), 64);
    }

    #[test]
    fn resident_radix_matches_stable_keys_and_ranges() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU {error:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let depth_bits = [0x3f00_0000u32, 0x3f00_0013, 0x3f01_0101, 0x4014_0302];
        let records =
            make_buffer(&mut ctx, "test-records", 68 * 4, BufferUsage::STORAGE_COPY).unwrap();
        let mut projection = [0u8; 68 * 4];
        for (source, depth) in depth_bits.iter().enumerate() {
            let offset = source * 68 + 8;
            projection[offset..offset + 4].copy_from_slice(&depth.to_le_bytes());
        }
        ctx.upload_buffer(&records, 0, &projection).unwrap();
        let submitted = ctx.submit().unwrap();
        ctx.wait(submitted, None).unwrap();
        let supports_candidate = supports_subgroup_scatter(&ctx);
        let cases = [(0u32, 19u32), (63, 19), (4129, 4097), (6437, 65537)];
        for ((count, tiles_x), batch_radix) in cases
            .into_iter()
            .flat_map(|case| [(case, false), (case, true)])
        {
            let intersections = make_buffer(
                &mut ctx,
                "test-intersections",
                8 * u64::from(count.max(1)),
                BufferUsage::STORAGE_COPY,
            )
            .unwrap();
            let mut pairs = Vec::with_capacity(count as usize * 8);
            let mut expected = Vec::with_capacity(count as usize);
            for index in 0..count {
                let tile = [tiles_x - 1, 0, 1, tiles_x / 2][(index as usize / 7) % 4];
                let source = ((index / 3) % 4) as usize;
                pairs.extend(tile.to_le_bytes());
                pairs.extend((source as u32).to_le_bytes());
                expected.push([tile, depth_bits[source] ^ 0x8000_0000, source as u32, index]);
            }
            if count > 0 {
                ctx.upload_buffer(&intersections, 0, &pairs).unwrap();
            }
            expected.sort_by_key(|key| (key[0], key[1]));
            let tiles = DeviceTiles {
                projection: ResidentProjection::Host(vec![Some(0.0); 4]),
                compact_raster: None,
                source_count: 4,
                records: records.clone(),
                intersections,
                pair_count: count,
                bin_size: 8,
                tiles_x,
                tiles_y: 1,
                raster_tests: 0,
            };
            let key_bytes = 16 * u64::from(count);
            let replay = |ctx: &mut GpuContext| {
                let sorted = GpuSortRaster::encode_device_with_radix_pass(
                    ctx,
                    &tiles,
                    SortRasterOptions::default(),
                    &cancel,
                    batch_radix,
                )
                .unwrap();
                let ranges = ctx
                    .readback_buffer(
                        &sorted,
                        32 + key_bytes + 64 * u64::from(count.div_ceil(64)),
                        8 * u64::from(tiles_x),
                    )
                    .unwrap();
                let keys =
                    (count > 0).then(|| ctx.readback_buffer(&sorted, 32, key_bytes).unwrap());
                let ranges = wait_map(ctx, &ranges).unwrap();
                let keys = keys.map(|ticket| ctx.map_readback(&ticket).unwrap());
                (ranges, keys)
            };
            let uninstrumented = replay(&mut ctx);
            ctx.start_stage_timing().unwrap();
            let instrumented = replay(&mut ctx);
            let timing = ctx.finish_stage_timing().unwrap();
            assert_eq!(instrumented, uninstrumented);
            let (ranges, keys) = instrumented;
            assert_eq!(timing.work_counts["sort_pairs"], u64::from(count));
            let rounds = if count == 0 {
                0
            } else {
                radix_bit_end(tiles_x).div_ceil(4) as usize
            };
            let calls = |name| timing.stages.get(name).map_or(0, |stage| stage.calls);
            assert_eq!(calls("sort_scatter"), if batch_radix { 0 } else { rounds });
            assert_eq!(
                calls("sort_radix_pass"),
                usize::from(batch_radix && count > 0)
            );
            let per_round = if 16 * count.div_ceil(64) > PREFIX_BLOCK_SIZE {
                4
            } else {
                3
            };
            assert_eq!(
                timing.work_counts.get("sort_radix_dispatches").copied(),
                (batch_radix && count > 0).then_some((rounds * per_round) as u64)
            );
            assert_eq!(
                timing.work_counts.get("sort_subgroup_pairs").copied(),
                (supports_candidate && count > 0).then_some(u64::from(count)),
            );
            if let Some(bytes) = keys {
                for (expected, actual) in expected.iter().zip(bytes.as_chunks::<16>().0) {
                    let actual = actual.as_chunks::<4>().0;
                    assert!(
                        expected
                            .iter()
                            .copied()
                            .eq(actual.iter().copied().map(u32::from_le_bytes)),
                        "count {count}: key {expected:?}, got {actual:?}"
                    );
                }
            }
            let mut offset = 0;
            for tile in 0..tiles_x {
                let start = offset;
                while expected.get(offset).is_some_and(|key| key[0] == tile) {
                    offset += 1;
                }
                let word = tile as usize * 8;
                let actual = ranges[word..word + 8].as_chunks::<4>().0;
                assert_eq!(u32::from_le_bytes(actual[0]), start as u32, "tile {tile}");
                assert_eq!(
                    u32::from_le_bytes(actual[1]),
                    (offset - start) as u32,
                    "tile {tile}"
                );
            }
        }
    }
}
