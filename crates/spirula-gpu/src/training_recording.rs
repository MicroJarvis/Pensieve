use std::time::Duration;

use spirula_core::{CancelToken, DomainError, ErrorCode};

use crate::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, ComputePipelineHandle, GpuContext,
    ResourceLabel, SubmissionHandle,
};

const PROJECTED_ROW_BYTES: u64 = 17 * 4;
const TILE_SCAN_BLOCK_SIZE: u32 = 1024;

pub struct TileEmissionPipelines<'a> {
    pub scan_counts: &'a ComputePipelineHandle,
    pub scan_blocks: &'a ComputePipelineHandle,
    pub emit: &'a ComputePipelineHandle,
}

pub struct TileEmissionLayout {
    pub sources: u32,
    pub checked_pairs: u32,
    pub pair_capacity: u32,
    pub tile_size: u32,
    pub tiles_x: u32,
    pub cutoff: f32,
}

impl TileEmissionLayout {
    pub fn peak_bytes(&self) -> u64 {
        let counts = u64::from(self.sources) * 4;
        let blocks = u64::from(self.sources.div_ceil(TILE_SCAN_BLOCK_SIZE)) * 4;
        let verification = 2 * counts + 32;
        let emission = u64::from(self.pair_capacity) * 8 + counts + 2 * blocks + 64;
        verification.max(emission)
    }
}

pub struct TrainingRecording<'a> {
    ctx: &'a mut GpuContext,
    max_additional_bytes: u64,
    intersections: Option<BufferHandle>,
    failed: bool,
    submitted: bool,
}

pub struct SubmittedTileEmission {
    submission: SubmissionHandle,
    intersections: Option<BufferHandle>,
}

impl GpuContext {
    pub fn begin_training_recording(
        &mut self,
        max_additional_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<TrainingRecording<'_>, DomainError> {
        cancel.check()?;
        self.poll_host_lost();
        self.device_handle()?;
        let pending = self.pending_resource_counts();
        if pending.commands != 0
            || pending.stagings != 0
            || pending.buffers != 0
            || pending.textures != 0
        {
            return Err(error(
                ErrorCode::InvalidState,
                "training recording requires an empty pending queue",
            ));
        }
        if self.retained_submission_count() != 0 {
            return Err(error(
                ErrorCode::InvalidState,
                "training recording requires completed prior submissions",
            ));
        }
        Ok(TrainingRecording {
            ctx: self,
            max_additional_bytes,
            intersections: None,
            failed: false,
            submitted: false,
        })
    }
}

impl TrainingRecording<'_> {
    pub fn record_tile_emission(
        &mut self,
        pipelines: TileEmissionPipelines<'_>,
        records: &BufferHandle,
        layout: TileEmissionLayout,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let result = if self.failed || self.intersections.is_some() {
            Err(error(
                ErrorCode::InvalidState,
                "training recording accepts one tile emission",
            ))
        } else {
            self.encode_tile_emission(pipelines, records, layout, cancel)
                .map(|intersections| self.intersections = Some(intersections))
        };
        if result.is_err() {
            self.failed = true;
            self.ctx.abandon_unsubmitted_pending();
            self.intersections = None;
        }
        result
    }

    fn encode_tile_emission(
        &mut self,
        pipelines: TileEmissionPipelines<'_>,
        records: &BufferHandle,
        layout: TileEmissionLayout,
        cancel: &CancelToken,
    ) -> Result<BufferHandle, DomainError> {
        cancel.check()?;
        if layout.checked_pairs > layout.pair_capacity {
            return Err(error(
                ErrorCode::AllocationFailed,
                "checked tile count exceeds emission capacity",
            ));
        }
        if layout.sources == 0
            || layout.checked_pairs == 0
            || layout.checked_pairs >= 0x8000_0000
            || layout.tiles_x == 0
            || layout.tile_size == 0
            || !(0.0..=1.0).contains(&layout.cutoff)
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "invalid tile emission layout",
            ));
        }
        let ctx = &mut *self.ctx;
        let blocks = layout.sources.div_ceil(TILE_SCAN_BLOCK_SIZE);
        let record_bytes = u64::from(layout.sources) * PROJECTED_ROW_BYTES;
        let block_bytes = u64::from(blocks) * 4;
        let offset_bytes = u64::from(layout.sources) * 4 + block_bytes;
        let pair_bytes = u64::from(layout.pair_capacity) * 8;
        let additional = layout.peak_bytes();
        let accounting = ctx.resource_accounting();
        if additional > self.max_additional_bytes
            || accounting
                .current_bytes
                .checked_add(additional)
                .is_none_or(|peak| peak > accounting.budget_limit.unwrap_or(u64::MAX))
        {
            return Err(error(
                ErrorCode::AllocationFailed,
                "tile emission exceeds recording budget",
            ));
        }
        let limits = ctx
            .report()
            .ok_or_else(|| error(ErrorCode::DeviceLost, "missing device report"))?
            .device_limits;
        if record_bytes.max(pair_bytes).max(offset_bytes)
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
            || blocks > limits.max_compute_workgroups_per_dimension
            || layout.sources.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "tile emission exceeds device limits",
            ));
        }
        {
            let ledger = ctx.resource_ledger.lock().expect("ledger");
            ledger.ensure_live(records.context_id(), records.generation())?;
            if !ledger
                .buffers
                .get(&records.id())
                .is_some_and(|entry| entry.usage.storage && entry.size == record_bytes)
            {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "projected tile records have the wrong storage layout",
                ));
            }
            for (pipeline, entry) in [
                (pipelines.scan_counts, "scan_tile_counts"),
                (pipelines.scan_blocks, "scan_tile_blocks"),
                (pipelines.emit, "emit_tile_offsets"),
            ] {
                ledger.ensure_live(pipeline.context_id(), pipeline.generation())?;
                let key = pipeline.key();
                if key.shader_name != "projection-tiles"
                    || key.shader_version != 4
                    || key.bind_layout_version != 2
                    || key.entry_point != entry
                    || pipeline.source_identity() != pipelines.emit.source_identity()
                    || key.spec != pipelines.emit.key().spec
                {
                    return Err(error(
                        ErrorCode::InvalidArgument,
                        "unexpected tile recording pipeline",
                    ));
                }
            }
        }
        let emit_params = params(
            ctx,
            [
                layout.sources,
                layout.tile_size,
                layout.tiles_x,
                layout.cutoff.to_bits(),
            ],
        )?;
        verify_emission_records(
            ctx,
            pipelines.emit,
            records,
            record_bytes,
            &emit_params,
            &layout,
            cancel,
        )?;
        let intersections = buffer(ctx, "intersections", pair_bytes, BufferUsage::STORAGE_COPY)?;
        let offsets = buffer(ctx, "offsets", offset_bytes, BufferUsage::STORAGE_COPY)?;
        let totals = buffer(ctx, "block-totals", block_bytes, BufferUsage::STORAGE_COPY)?;
        let scan_params = params(ctx, [layout.sources, blocks, 0, 0])?;
        ctx.dispatch_resident_render(
            pipelines.scan_counts,
            &scan_params,
            (records, record_bytes),
            (&offsets, offset_bytes),
            (&totals, block_bytes),
            blocks * 64,
        )?;
        if blocks > 1 {
            ctx.dispatch_projection_tiles(
                pipelines.scan_blocks,
                &scan_params,
                &totals,
                &offsets,
                block_bytes,
                offset_bytes,
                64,
            )?;
        }
        cancel.check()?;
        ctx.dispatch_resident_render(
            pipelines.emit,
            &emit_params,
            (records, record_bytes),
            (&intersections, pair_bytes),
            (&offsets, offset_bytes),
            layout.sources,
        )?;
        Ok(intersections)
    }

    pub fn submit(mut self, cancel: &CancelToken) -> Result<SubmittedTileEmission, DomainError> {
        cancel.check()?;
        let intersections = self.intersections.take().ok_or_else(|| {
            error(
                ErrorCode::InvalidState,
                "training recording has no admitted tile emission",
            )
        })?;
        let submission = self.ctx.submit()?;
        self.submitted = true;
        Ok(SubmittedTileEmission {
            submission,
            intersections: Some(intersections),
        })
    }
}

fn verify_emission_records(
    ctx: &mut GpuContext,
    emit: &ComputePipelineHandle,
    records: &BufferHandle,
    record_bytes: u64,
    emit_params: &BufferHandle,
    layout: &TileEmissionLayout,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let source = emit.tile_emission_source().ok_or_else(|| {
        error(
            ErrorCode::InvalidArgument,
            "missing tile emission shader source",
        )
    })?;
    let verifier = ctx.obtain_compute_pipeline(ComputePipelineDesc {
        source: source.to_owned(),
        entry_point: "validate_tile_emission".into(),
        spec: emit.key().spec.clone(),
        bind_layout_version: emit.key().bind_layout_version,
        label: ResourceLabel::parse("spirula:gpu:pipeline:validate-tile-emission")?,
    })?;
    let count_bytes = u64::from(layout.sources) * 4;
    let counts = buffer(
        ctx,
        "verified-tile-counts",
        count_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    ctx.dispatch_projection_tiles(
        &verifier,
        emit_params,
        records,
        &counts,
        record_bytes,
        count_bytes,
        layout.sources,
    )?;
    let ticket = ctx.readback_buffer(&counts, 0, count_bytes)?;
    cancel.check()?;
    let submission = ctx.submit()?;
    ctx.wait(submission, Some(Duration::from_secs(30)))?;
    cancel.check()?;
    let data = ctx.map_readback(&ticket)?;
    let mut verified_pairs = 0u64;
    for (index, count) in data
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .enumerate()
    {
        if index.is_multiple_of(1024) {
            cancel.check()?;
        }
        if count == u32::MAX {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "projected tile count does not match the emission geometry",
            ));
        }
        verified_pairs += u64::from(count);
        if verified_pairs > u64::from(layout.pair_capacity) {
            return Err(error(
                ErrorCode::AllocationFailed,
                "actual tile count exceeds emission capacity",
            ));
        }
    }
    if verified_pairs != u64::from(layout.checked_pairs) {
        return Err(error(
            ErrorCode::IntegrityMismatch,
            "verified tile count differs from the checked pair count",
        ));
    }
    Ok(())
}

impl Drop for TrainingRecording<'_> {
    fn drop(&mut self) {
        if !self.submitted {
            self.ctx.abandon_unsubmitted_pending();
        }
    }
}

impl SubmittedTileEmission {
    pub fn wait(
        &mut self,
        ctx: &mut GpuContext,
        timeout: Option<Duration>,
    ) -> Result<BufferHandle, DomainError> {
        if self.intersections.is_none() {
            return Err(error(
                ErrorCode::InvalidState,
                "tile intersections were already released to the owner",
            ));
        }
        ctx.wait(self.submission, timeout)?;
        Ok(self.intersections.take().expect("unconsumed intersections"))
    }
}

fn buffer(
    ctx: &mut GpuContext,
    name: &str,
    bytes: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_buffer(BufferDesc {
        label: ResourceLabel::parse(&format!("spirula:gpu:buffer:recorded-{name}"))?,
        size: bytes,
        usage,
    })
}

fn params(ctx: &mut GpuContext, words: [u32; 4]) -> Result<BufferHandle, DomainError> {
    let handle = buffer(ctx, "tile-params", 16, BufferUsage::UNIFORM_UPLOAD)?;
    ctx.upload_buffer(&handle, 0, words.map(u32::to_le_bytes).as_flattened())?;
    Ok(handle)
}

fn error(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message).expect("training recording error")
}
