use std::time::Duration;

use spirula_core::{CancelToken, DomainError, ErrorCode};

use crate::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, ComputePipelineHandle, GpuContext,
    ResourceLabel, SubmissionHandle,
};

const PROJECTED_ROW_BYTES: u64 = 17 * 4;
const TILE_SCAN_BLOCK_SIZE: u32 = 1024;
const PAIRS_PER_BUCKET: u32 = (16 << 20) / 8;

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
    /// Logical peak for callers outside a training reuse scope.
    pub fn peak_bytes(&self) -> u64 {
        self.peak_with(|bytes| bytes)
    }

    /// Accounted peak for the active training reuse scope.
    pub fn accounted_peak_bytes(&self, ctx: &GpuContext) -> u64 {
        self.peak_with(|bytes| ctx.training_buffer_capacity(bytes, BufferUsage::STORAGE_COPY))
    }

    fn peak_with(&self, work: impl Fn(u64) -> u64) -> u64 {
        let counts = u64::from(self.sources) * 4;
        let blocks = u64::from(self.sources.div_ceil(TILE_SCAN_BLOCK_SIZE)) * 4;
        let verification = work(counts) + counts + 32;
        let emission =
            work(u64::from(self.pair_capacity) * 8) + work(counts + blocks) + work(blocks) + 64;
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

    /// Admit an idle queue before recording projection and its consumers.
    /// On success, unsubmitted consumers remain queued for the step owner.
    /// On error, only commands from this recording are discarded. Submitted
    /// resources remain owned by the context until completion or device loss.
    #[doc(hidden)]
    pub fn encode_training_commands<T>(
        &mut self,
        cancel: &CancelToken,
        encode: impl FnOnce(&mut TrainingRecording<'_>) -> Result<T, DomainError>,
    ) -> Result<T, DomainError> {
        let mut recording = self.begin_training_recording(0, cancel)?;
        let result = encode(&mut recording)?;
        cancel.check()?;
        recording.submitted = true;
        Ok(result)
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_verified_tile_emission<T>(
        &mut self,
        pipelines: TileEmissionPipelines<'_>,
        records: (&BufferHandle, u64),
        geometry: [u32; 4],
        metadata: (&BufferHandle, u64),
        max_additional_bytes: u64,
        admit: impl FnOnce(&[u8], u32) -> Result<T, DomainError>,
        cancel: &CancelToken,
    ) -> Result<(T, BufferHandle), DomainError> {
        self.encode_training_commands(cancel, |recording| {
            recording.encode_verified_tile_emission(
                pipelines,
                records,
                geometry,
                metadata,
                max_additional_bytes,
                admit,
                cancel,
            )
        })
    }
}

impl TrainingRecording<'_> {
    #[doc(hidden)]
    pub fn context(&mut self) -> &mut GpuContext {
        self.ctx
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_verified_tile_emission<T>(
        &mut self,
        pipelines: TileEmissionPipelines<'_>,
        records: (&BufferHandle, u64),
        geometry: [u32; 4],
        metadata: (&BufferHandle, u64),
        max_additional_bytes: u64,
        admit: impl FnOnce(&[u8], u32) -> Result<T, DomainError>,
        cancel: &CancelToken,
    ) -> Result<(T, BufferHandle), DomainError> {
        let [sources, tile_size, tiles_x, cutoff] = geometry;
        let (records, record_bytes) = records;
        if sources == 0
            || tile_size == 0
            || tiles_x == 0
            || !(0.0..=1.0).contains(&f32::from_bits(cutoff))
            || !matches!(metadata.1, 20 | 24)
            || record_bytes < u64::from(sources) * PROJECTED_ROW_BYTES
            || !(record_bytes - u64::from(sources) * PROJECTED_ROW_BYTES)
                .is_multiple_of(u64::from(sources) * 4)
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "invalid projected tile geometry",
            ));
        }
        cancel.check()?;
        self.max_additional_bytes = max_additional_bytes;
        let ctx = &mut *self.ctx;
        let count_bytes = u64::from(sources) * 4;
        let packet_bytes = metadata.1 + 8;
        let verification_bytes = ctx
            .training_buffer_capacity(count_bytes, BufferUsage::STORAGE_COPY)
            + 2 * packet_bytes
            + 40;
        admit_peak(
            ctx,
            verification_bytes,
            max_additional_bytes,
            "projected tile verification exceeds recording budget",
        )?;
        let verifier = verification_pipeline(ctx, pipelines.emit, "validate_tile_emission")?;
        let reduce = verification_pipeline(ctx, pipelines.emit, "reduce_tile_verification")?;
        let uniform = params(ctx, geometry)?;
        let counts = buffer(
            ctx,
            "verified-tile-counts",
            count_bytes,
            BufferUsage::STORAGE_COPY,
        )?;
        let status = buffer(
            ctx,
            "tile-verification-status",
            8,
            BufferUsage::STORAGE_COPY,
        )?;
        ctx.dispatch_projection_tiles(
            &verifier,
            &uniform,
            records,
            &counts,
            record_bytes,
            count_bytes,
            sources,
        )?;
        ctx.dispatch_projection_tiles(&reduce, &uniform, &counts, &status, count_bytes, 8, 64)?;
        let packet = buffer(
            ctx,
            "verified-projection",
            packet_bytes,
            BufferUsage::STORAGE_COPY,
        )?;
        ctx.copy_buffer(metadata.0, 0, &packet, 0, metadata.1)?;
        ctx.copy_buffer(&status, 0, &packet, metadata.1, 8)?;
        let ticket = ctx.readback_buffer(&packet, 0, packet_bytes)?;
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        cancel.check()?;
        let data = ctx.map_readback(&ticket)?;
        let (data, status_words) = data.split_at(metadata.1 as usize);
        let word = |offset| {
            u32::from_le_bytes(
                status_words[offset..offset + 4]
                    .try_into()
                    .expect("status word"),
            )
        };
        let bad_source = word(0);
        if bad_source != u32::MAX {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                &format!(
                    "projected tile count does not match emission geometry at source {bad_source}"
                ),
            ));
        }
        let pairs = word(4);
        let admitted = admit(data, pairs)?;
        drop(ticket);
        drop(packet);
        drop(status);
        drop(counts);
        drop(uniform);
        let mut layout = TileEmissionLayout {
            sources,
            checked_pairs: pairs,
            pair_capacity: pairs,
            tile_size,
            tiles_x,
            cutoff: f32::from_bits(cutoff),
        };
        // Keep a bounded intersection bucket across views on large training
        // contexts. The checked count remains the only work and emission length.
        let account = self.ctx.resource_accounting();
        let available = account
            .budget_limit
            .unwrap_or(u64::MAX)
            .saturating_sub(account.active_bytes())
            .min(max_additional_bytes);
        // Restrict slack to large allocations and at most 1/32 of the
        // remaining budget here. Smaller contexts keep exact admission.
        if self.ctx.training_buffer_reuse_enabled()
            && (PAIRS_PER_BUCKET / 8..0x8000_0000).contains(&pairs)
            && available >= 32 * u64::from(PAIRS_PER_BUCKET) * 8
        {
            let reserved = TileEmissionLayout {
                pair_capacity: pairs.next_multiple_of(PAIRS_PER_BUCKET),
                ..layout
            };
            let limits = self.ctx.report().expect("live context").device_limits;
            if u64::from(reserved.pair_capacity) * 8
                <= limits
                    .max_storage_buffer_binding_size
                    .min(limits.max_buffer_size)
                && reserved.accounted_peak_bytes(self.ctx) <= available
            {
                layout = reserved;
            }
        }
        let intersections = if pairs == 0 {
            admit_peak(
                self.ctx,
                8,
                max_additional_bytes,
                "empty tile emission exceeds recording budget",
            )?;
            buffer(self.ctx, "intersections", 8, BufferUsage::STORAGE_COPY)?
        } else {
            self.encode_tile_emission(pipelines, records, layout, Some(record_bytes), cancel)?
        };
        Ok((admitted, intersections))
    }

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
            self.encode_tile_emission(pipelines, records, layout, None, cancel)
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
        verified_record_bytes: Option<u64>,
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
        admit_peak(
            ctx,
            layout.accounted_peak_bytes(ctx),
            self.max_additional_bytes,
            "tile emission exceeds recording budget",
        )?;
        let limits = ctx
            .report()
            .ok_or_else(|| error(ErrorCode::DeviceLost, "missing device report"))?
            .device_limits;
        let emission_input_bytes = verified_record_bytes.unwrap_or(record_bytes);
        if emission_input_bytes.max(pair_bytes).max(offset_bytes)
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
                .is_some_and(|entry| entry.usage.storage && entry.size == emission_input_bytes)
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
        if verified_record_bytes.is_none() {
            verify_emission_records(
                ctx,
                pipelines.emit,
                records,
                record_bytes,
                &emit_params,
                &layout,
                cancel,
            )?;
        }
        let emitted_bytes = if verified_record_bytes.is_some() {
            u64::from(layout.checked_pairs) * 8
        } else {
            pair_bytes
        };
        let intersections = ctx.create_training_buffer_with_reserve(
            BufferDesc {
                label: ResourceLabel::parse("spirula:gpu:buffer:recorded-intersections")?,
                size: emitted_bytes,
                usage: BufferUsage::STORAGE_COPY,
            },
            pair_bytes,
        )?;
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
            (records, emission_input_bytes),
            (&intersections, emitted_bytes),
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

fn admit_peak(
    ctx: &GpuContext,
    additional: u64,
    limit: u64,
    message: &str,
) -> Result<(), DomainError> {
    let accounting = ctx.resource_accounting();
    if additional > limit
        || accounting
            .active_bytes()
            .checked_add(additional)
            .is_none_or(|peak| peak > accounting.budget_limit.unwrap_or(u64::MAX))
    {
        return Err(error(ErrorCode::AllocationFailed, message));
    }
    Ok(())
}

fn verification_pipeline(
    ctx: &mut GpuContext,
    emit: &ComputePipelineHandle,
    entry: &str,
) -> Result<ComputePipelineHandle, DomainError> {
    let source = emit.tile_emission_source().ok_or_else(|| {
        error(
            ErrorCode::InvalidArgument,
            "missing tile emission shader source",
        )
    })?;
    ctx.obtain_compute_pipeline(ComputePipelineDesc {
        source: source.to_owned(),
        entry_point: entry.into(),
        spec: emit.key().spec.clone(),
        bind_layout_version: emit.key().bind_layout_version,
        label: ResourceLabel::parse("spirula:gpu:pipeline:validate-tile-emission")?,
    })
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
    let verifier = verification_pipeline(ctx, emit, "validate_tile_emission")?;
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
    ctx.create_training_buffer(BufferDesc {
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
