use super::*;

/// Each slot stores four status words, then active PPISP and grid parameters,
/// followed by their AdaGrad sums in the same order. The owner swaps the
/// handles only after the combined publication (including growth) succeeds.
#[derive(Clone)]
pub(crate) struct DeviceAppearance {
    current: BufferHandle,
    spare: BufferHandle,
    size: u64,
}

fn planes(app: &NativeDefaultAppearance) -> [usize; 2] {
    [
        app.layout().ppisp_params * usize::from(app.ppisp_enabled()),
        app.layout().grid_cells * usize::from(app.rgb_grid_enabled()),
    ]
}

impl DeviceAppearance {
    pub(crate) fn slot_bytes(app: &NativeDefaultAppearance) -> u64 {
        let [pp, grid] = planes(app);
        STATUS_BYTES + (pp + grid) as u64 * 8
    }

    pub(crate) fn retained_bytes(&self) -> u64 {
        2 * self.size
    }

    pub(super) fn copy_table(
        &self,
        ctx: &mut GpuContext,
        dst: &BufferHandle,
        input: &ForwardInput<'_>,
    ) -> Result<(), DomainError> {
        let [pp, grid] = planes(input.appearance);
        let head = if pp > 0 { 36 } else { 0 };
        if pp > 0 {
            ctx.copy_buffer(
                &self.current,
                STATUS_BYTES + 36 * input.ppisp_slot as u64,
                dst,
                0,
                head,
            )?;
        }
        if grid > 0 {
            let stride = (grid / input.appearance.layout().ncam) as u64 * 4;
            ctx.copy_buffer(
                &self.current,
                STATUS_BYTES + pp as u64 * 4 + input.grid_slot as u64 * stride,
                dst,
                head,
                stride,
            )?;
        }
        Ok(())
    }

    pub(crate) fn snapshot(
        &self,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<Vec<u8>, DomainError> {
        cancel.check()?;
        committed_readback(
            ctx,
            &self.current,
            STATUS_BYTES,
            self.size - STATUS_BYTES,
            cancel,
        )
        .inspect_err(|_| {
            ctx.abandon_unsubmitted_pending();
            let _ = ctx.wait_retained_submissions(Some(Duration::from_secs(30)));
        })
    }

    pub(crate) fn restore(app: &mut NativeDefaultAppearance, data: &[u8]) {
        let [pp, grid] = planes(app);
        let mut words = data.as_chunks::<4>().0.iter();
        for dst in [
            &mut app.ppisp_params[..pp],
            &mut app.grid[..grid],
            &mut app.ppisp_accum[..pp],
            &mut app.grid_accum[..grid],
        ] {
            for (v, bytes) in dst.iter_mut().zip(&mut words) {
                *v = f32::from_le_bytes(*bytes);
            }
        }
    }

    pub(crate) fn bind_scratch(app: &NativeDefaultAppearance) -> u64 {
        let [pp, grid] = planes(app);
        (pp.max(grid) as u64 * 4).min(1 << 20)
    }

    fn bind(
        ctx: &mut GpuContext,
        app: &NativeDefaultAppearance,
        size: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let buffer = |ctx: &mut GpuContext, name| {
            ctx.create_buffer(BufferDesc {
                label: label("buffer", name),
                size,
                usage: BufferUsage::STORAGE_COPY,
            })
        };
        let current = buffer(ctx, "appearance-current")?;
        let spare = buffer(ctx, "appearance-spare")?;
        let [pp, grid] = planes(app);
        let mut offset = STATUS_BYTES;
        // Ordinary buffers are zero-initialized. Skip untouched camera ranges
        // on the first bind, retaining negative zero and every nonzero bit.
        let mut chunk = bytes(Self::bind_scratch(app))?;
        chunk.resize(Self::bind_scratch(app) as usize, 0);
        let mut uploaded = 0;
        for src in [
            &app.ppisp_params[..pp],
            &app.grid[..grid],
            &app.ppisp_accum[..pp],
            &app.grid_accum[..grid],
        ] {
            for row in src.chunks(chunk.len() / 4) {
                cancel.check()?;
                let start = row
                    .iter()
                    .position(|x| x.to_bits() != 0)
                    .unwrap_or(row.len());
                let end = row
                    .iter()
                    .rposition(|x| x.to_bits() != 0)
                    .map_or(start, |i| i + 1);
                let live = &row[start..end];
                for (dst, value) in chunk.as_chunks_mut::<4>().0.iter_mut().zip(live) {
                    dst.copy_from_slice(&value.to_le_bytes());
                }
                if !live.is_empty() {
                    let len = live.len() * 4;
                    ctx.upload_buffer(&current, offset + (start * 4) as u64, &chunk[..len])?;
                    uploaded += len as u32;
                }
                offset += row.len() as u64 * 4;
            }
        }
        debug_assert_eq!(offset, size);
        ctx.record_stage_work_count("appearance_bind_bytes", uploaded);
        Ok(Self {
            current,
            spare,
            size,
        })
    }

    pub(crate) fn append(
        &self,
        ctx: &mut GpuContext,
        dst: &BufferHandle,
        offset: u64,
    ) -> Result<(), DomainError> {
        ctx.copy_buffer(&self.current, 0, dst, offset, STATUS_BYTES)
    }
}

impl PendingAppearance {
    pub(crate) fn bytes(&self) -> u64 {
        STATUS_BYTES
    }
    pub(crate) fn validate(&self, data: &[u8]) -> Result<(), DomainError> {
        validate_status(data)
    }

    pub(crate) fn encode(
        &self,
        ctx: &mut GpuContext,
        app: &NativeDefaultAppearance,
        prior: Option<&DeviceAppearance>,
        cancel: &CancelToken,
    ) -> Result<DeviceAppearance, DomainError> {
        self.encode_with_spec(ctx, app, prior, cancel, SpecConstants::empty())
    }

    pub(super) fn encode_with_spec(
        &self,
        ctx: &mut GpuContext,
        app: &NativeDefaultAppearance,
        prior: Option<&DeviceAppearance>,
        cancel: &CancelToken,
        spec: SpecConstants,
    ) -> Result<DeviceAppearance, DomainError> {
        cancel.check()?;
        let layout = app.layout();
        let [pp, grid] = planes(app);
        let total = pp + grid;
        let size = DeviceAppearance::slot_bytes(app);
        let limits = ctx
            .report()
            .ok_or_else(|| error(ErrorCode::InvalidState, "missing device limits"))?
            .device_limits;
        if size
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
            || size > u64::from(u32::MAX)
            || !ctx.supports_native_appearance_dispatch(total as u32)
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "appearance optimizer exceeds device limits",
            ));
        }
        let accounting = ctx.resource_accounting();
        let extra = if prior.is_none() { 3 * size } else { 0 };
        if accounting
            .active_bytes()
            .saturating_add(extra + PARAM_BYTES * 2)
            > accounting.budget_limit.unwrap_or(u64::MAX)
        {
            return Err(error(
                ErrorCode::AllocationFailed,
                "appearance candidate exceeds device budget",
            ));
        }
        let mut state = match prior {
            Some(state) if state.size == size => state.clone(),
            Some(_) => {
                return Err(error(
                    ErrorCode::IntegrityMismatch,
                    "appearance layout changed",
                ));
            }
            None => DeviceAppearance::bind(ctx, app, size, cancel)?,
        };
        let mut uniforms = [0u8; PARAM_BYTES as usize];
        let words = [
            layout.ncam as u32,
            pp as u32,
            total as u32,
            0,
            layout.grid_w as u32,
            layout.grid_h as u32,
            layout.layers as u32,
            (grid / layout.ncam) as u32,
            self.slot as u32,
            self.grid_slot as u32,
            (pp / layout.ncam) as u32,
            0,
        ];
        uniforms[..48].copy_from_slice(words.map(u32::to_le_bytes).as_flattened());
        uniforms[48..72]
            .copy_from_slice(app.optimizer_weights().map(f32::to_le_bytes).as_flattened());
        // Match the FP32 reference divisions once per step. Cancellation of
        // opposite TV terms is sensitive to a single ulp in the scale.
        let shape = [layout.grid_w, layout.grid_h, layout.layers];
        let s = app.optimizer_weights()[2] / (6.0 * layout.ncam as f32);
        let scales = shape.map(|width| {
            if width > 1 && grid > 0 {
                s / ((grid / layout.ncam / 9 / width) * (width - 1)) as f32
            } else {
                0.0
            }
        });
        uniforms[80..92].copy_from_slice(scales.map(f32::to_le_bytes).as_flattened());
        let params = allocate(
            ctx,
            "appearance-optimizer",
            PARAM_BYTES,
            BufferUsage::UNIFORM_UPLOAD,
        )?;
        ctx.upload_buffer(&params, 0, &uniforms)?;
        ctx.copy_buffer(&self.publication, 0, &state.spare, 0, STATUS_BYTES)?;
        let kernel = ForwardBuffers::pipeline_with_spec(ctx, "appearance_adagrad", spec)?;
        ctx.dispatch_resident_render(
            &kernel,
            &params,
            (&self.publication, self.bytes),
            (&state.spare, size),
            (&state.current, size),
            total as u32,
        )?;
        std::mem::swap(&mut state.current, &mut state.spare);
        Ok(state)
    }
}
