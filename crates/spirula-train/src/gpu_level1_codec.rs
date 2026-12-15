use crate::{Level1StorageBounds, Level1StorageLayout, native_owner_refinement::HardSizeClip};
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, DeviceHandle, GpuContext,
    ReadbackTicket, ResourceLabel, SpecConstants,
};

const SHADER: &str = concat!(
    include_str!("../shaders/native-level1-codec.wgsl"),
    include_str!("../shaders/pack-family.inc")
);
const PACK_FAMILIES: u32 = 7;
const PARAMS_BYTES: u64 = 16;
const STATUS_BYTES: u64 = 4;

fn error(message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, message).expect("level-1 codec error")
}

/// Level-1 device codec for the native update's split resident rows. The packed
/// buffer contains FPBO SH values, FPBO SH Adam, attribute-major non-SH Adam,
/// then each corresponding bounds array in the same order.
#[derive(Clone, Copy, Debug)]
pub struct DeviceLevel1Codec {
    layout: Level1StorageLayout,
    packed_bytes: u64,
    row_bytes: u64,
    pack_groups: u32,
}

impl DeviceLevel1Codec {
    pub fn try_new(layout: Level1StorageLayout) -> Result<Self, DomainError> {
        if layout
            != Level1StorageLayout::try_new(layout.capacity, layout.count, layout.num_sh_buffer)?
        {
            return Err(error("level-1 codec needs a canonical storage layout"));
        }
        let packed_bytes = Level1StorageBounds::for_layout(layout)?.retained_bytes;
        let row_bytes = (layout.count as u64)
            .checked_mul((4 * (14 + layout.cells_per_splat) + 4) as u64 * 4)
            .filter(|size| *size <= u64::from(u32::MAX) && packed_bytes <= u64::from(u32::MAX))
            .ok_or_else(|| error("level-1 codec exceeds resident byte addressing"))?;
        let pack_groups = (layout.splat_blocks as u32) * PACK_FAMILIES;
        Ok(Self {
            layout,
            packed_bytes,
            row_bytes,
            pack_groups,
        })
    }

    pub fn packed_bytes(self) -> u64 {
        self.packed_bytes
    }

    /// Number of bytes used in the split resident row prefix.
    pub fn row_bytes(self) -> u64 {
        self.row_bytes
    }

    pub fn fits_device(self, ctx: &GpuContext) -> bool {
        self.layout.count != 0
            && ctx.supports_native_level1_codec(
                self.row_bytes.max(self.packed_bytes),
                self.pack_groups
                    .max((self.layout.count as u32).div_ceil(64)),
            )
    }

    /// Encode validated finite update rows. Pack overwrites all packed words,
    /// including inactive rows, unused SH half-words and inactive bounds.
    pub fn pack(
        self,
        ctx: &mut GpuContext,
        updated_rows: &BufferHandle,
        packed: &BufferHandle,
    ) -> Result<(), DomainError> {
        self.dispatch(
            ctx,
            "pack",
            (updated_rows, self.row_bytes.max(4)),
            (packed, self.packed_bytes),
            self.pack_groups,
        )
    }

    /// Restore higher SH and all Adam moments into active resident rows.
    pub fn unpack(
        self,
        ctx: &mut GpuContext,
        packed: &BufferHandle,
        updated_rows: &BufferHandle,
    ) -> Result<(), DomainError> {
        if self.layout.count == 0 {
            return Ok(());
        }
        self.dispatch(
            ctx,
            "unpack",
            (packed, self.packed_bytes),
            (updated_rows, self.row_bytes),
            self.layout.count as u32,
        )
    }

    fn dispatch(
        self,
        ctx: &mut GpuContext,
        entry: &str,
        input: (&BufferHandle, u64),
        output: (&BufferHandle, u64),
        work_items: u32,
    ) -> Result<(), DomainError> {
        let params = self.upload_params(ctx, 0.0)?;
        dispatch_bound(ctx, entry, &params, input, output, work_items, None)
    }

    fn upload_params(
        self,
        ctx: &mut GpuContext,
        noise_amplitude: f32,
    ) -> Result<BufferHandle, DomainError> {
        let params = ctx.create_training_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:train:buffer:level1-codec-params")?,
            size: PARAMS_BYTES,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        let words = [
            self.layout.count as u32,
            self.layout.capacity as u32,
            self.layout.cells_per_splat as u32,
            noise_amplitude.to_bits(),
        ];
        ctx.upload_buffer(&params, 0, words.map(u32::to_le_bytes).as_flattened())?;
        Ok(params)
    }
}

fn dispatch_bound(
    ctx: &mut GpuContext,
    entry: &str,
    params: &BufferHandle,
    input: (&BufferHandle, u64),
    output: (&BufferHandle, u64),
    work_items: u32,
    hard_clip: Option<HardSizeClip>,
) -> Result<(), DomainError> {
    let spec = hard_clip.map_or_else(SpecConstants::empty, |clip| SpecConstants {
        values: [
            ("SCREEN_LIMIT_BITS", clip.screen_limit),
            ("SCREEN_HARDNESS_BITS", clip.hardness),
            ("WORLD_LOG_LIMIT_BITS", clip.world_log_limit),
        ]
        .map(|(name, value)| (name.to_owned(), value.to_bits()))
        .into(),
    });
    let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
        source: SHADER.to_owned(),
        entry_point: entry.to_owned(),
        spec,
        bind_layout_version: 1,
        label: ResourceLabel::parse(&format!(
            "spirula:train:pipeline:level1-{}",
            entry.replace('_', "-")
        ))?,
    })?;
    ctx.dispatch_native_level1_codec(&pipeline, params, input, output, work_items)
}

/// Two packed Level-1 slots associated with the caller's split FP32 model slots.
/// Callers provide a separate writable FP32 candidate and keep allocation and
/// validation of the surrounding native update under their own transaction.
pub struct DeviceLevel1State {
    codec: DeviceLevel1Codec,
    device: DeviceHandle,
    packed: [BufferHandle; 2],
    published: Option<(usize, BufferHandle)>,
}

impl DeviceLevel1State {
    #[cfg(test)]
    pub(crate) fn test_replay_slot(&self) -> Self {
        Self {
            codec: self.codec,
            device: self.device,
            packed: self.packed.clone(),
            published: self.published.clone(),
        }
    }

    pub fn new(ctx: &mut GpuContext, codec: DeviceLevel1Codec) -> Result<Self, DomainError> {
        ctx.poll_host_lost();
        let device = ctx.device_handle()?;
        if !codec.fits_device(ctx) {
            return Err(error(
                "resident level-1 codec needs a real GPU and nonempty rows within device limits",
            ));
        }
        let mut allocate = || {
            ctx.create_buffer(BufferDesc {
                label: ResourceLabel::parse("spirula:train:buffer:resident-level1-packed")?,
                size: codec.packed_bytes,
                usage: BufferUsage::STORAGE_COPY,
            })
        };
        Ok(Self {
            codec,
            device,
            packed: [allocate()?, allocate()?],
            published: None,
        })
    }

    pub fn retained_gpu_bytes(&self) -> u64 {
        2 * self.codec.packed_bytes
    }

    /// Uniform, uniform upload staging, validation status and status readback.
    pub const fn candidate_scratch_bytes() -> u64 {
        2 * PARAMS_BYTES + 2 * STATUS_BYTES
    }

    /// Return the published FP32 resident rows and matching packed payload.
    pub fn published(&self) -> Option<(&BufferHandle, &BufferHandle)> {
        self.published
            .as_ref()
            .map(|(slot, rows)| (rows, &self.packed[*slot]))
    }

    /// Queue candidate validation, pack and restore in the caller's submission.
    /// On encoding error, the caller abandons the entire unsubmitted batch.
    pub fn stage(
        &mut self,
        ctx: &mut GpuContext,
        updated_rows: &BufferHandle,
        cancel: &CancelToken,
    ) -> Result<PendingLevel1Candidate<'_>, DomainError> {
        self.stage_candidate(ctx, updated_rows, None, 0.0, cancel)
    }

    pub(crate) fn stage_candidate(
        &mut self,
        ctx: &mut GpuContext,
        updated_rows: &BufferHandle,
        hard_clip: Option<HardSizeClip>,
        noise_amplitude: f32,
        cancel: &CancelToken,
    ) -> Result<PendingLevel1Candidate<'_>, DomainError> {
        self.encode_candidate(ctx, updated_rows, hard_clip, noise_amplitude, cancel)?
            .readback(ctx)
    }

    pub(crate) fn color_destination(&self) -> ((&BufferHandle, u64), u32) {
        let slot = self.published.as_ref().map_or(0, |(slot, _)| 1 - slot);
        (
            (&self.packed[slot], self.codec.packed_bytes),
            self.codec.pack_groups / PACK_FAMILIES,
        )
    }

    pub(crate) fn encode_candidate(
        &mut self,
        ctx: &mut GpuContext,
        updated_rows: &BufferHandle,
        hard_clip: Option<HardSizeClip>,
        noise_amplitude: f32,
        cancel: &CancelToken,
    ) -> Result<EncodedLevel1Candidate<'_>, DomainError> {
        self.encode_update(ctx, updated_rows, hard_clip, noise_amplitude, false, cancel)
    }

    pub(crate) fn encode_update(
        &mut self,
        ctx: &mut GpuContext,
        updated_rows: &BufferHandle,
        hard_clip: Option<HardSizeClip>,
        noise_amplitude: f32,
        color_packed: bool,
        cancel: &CancelToken,
    ) -> Result<EncodedLevel1Candidate<'_>, DomainError> {
        cancel.check()?;
        ctx.poll_host_lost();
        if ctx.device_handle()? != self.device
            || updated_rows.context_id() != self.device.context_id()
            || updated_rows.generation() != self.device.generation()
        {
            return Err(DomainError::try_new(
                ErrorCode::DeviceLost,
                "level-1 candidate belongs to another device generation",
            )
            .expect("message"));
        }
        if self
            .published()
            .is_some_and(|(rows, _)| rows.id() == updated_rows.id())
        {
            return Err(error("level-1 candidate aliases the published FP32 slot"));
        }
        let codec = self.codec;
        let slot = self.published.as_ref().map_or(0, |(slot, _)| 1 - slot);
        let params = codec.upload_params(ctx, noise_amplitude)?;
        let status = ctx.create_training_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:train:buffer:level1-candidate-status")?,
            size: STATUS_BYTES,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let rows = (updated_rows, codec.row_bytes);
        let packed = (&self.packed[slot], codec.packed_bytes);
        let validation = (&status, STATUS_BYTES);
        let count = codec.layout.count as u32;
        dispatch_bound(ctx, "validate", &params, rows, validation, count, hard_clip)?;
        let (entry, groups) = if color_packed {
            ("pack_geometry", codec.pack_groups / PACK_FAMILIES * 4)
        } else {
            ("pack", codec.pack_groups)
        };
        dispatch_bound(ctx, entry, &params, rows, packed, groups, None)?;
        dispatch_bound(ctx, "unpack", &params, packed, rows, count, hard_clip)?;
        if noise_amplitude > 0.0 {
            ctx.record_stage_work_count("q1_noise_rows", count);
        }
        dispatch_bound(ctx, "validate", &params, rows, validation, count, hard_clip)?;
        Ok(EncodedLevel1Candidate {
            candidate: ValidatedLevel1Candidate {
                state: self,
                slot,
                rows: updated_rows.clone(),
            },
            status,
        })
    }

    pub(crate) fn stage_refined(
        &mut self,
        ctx: &mut GpuContext,
        rows: &BufferHandle,
        noise_amplitude: f32,
        cancel: &CancelToken,
        #[cfg(test)] fail_validation: bool,
    ) -> Result<PendingLevel1Candidate<'_>, DomainError> {
        if self.published.is_some() {
            return Err(error("refined level-1 slots already published"));
        }
        let codec = self.codec;
        let candidate = self.encode_candidate(ctx, rows, None, noise_amplitude, cancel)?;
        let params = codec.upload_params(ctx, 0.0)?;
        dispatch_bound(
            ctx,
            "validate_refined",
            &params,
            (rows, codec.row_bytes),
            (&candidate.status, STATUS_BYTES),
            codec.layout.count as u32,
            None,
        )?;
        #[cfg(test)]
        if fail_validation {
            ctx.upload_buffer(&candidate.status, 0, &1_u32.to_le_bytes())?;
        }
        candidate.readback(ctx)
    }
}

pub(crate) struct EncodedLevel1Candidate<'a> {
    candidate: ValidatedLevel1Candidate<'a>,
    status: BufferHandle,
}

impl<'a> EncodedLevel1Candidate<'a> {
    pub(crate) const STATUS_BYTES: u64 = STATUS_BYTES;

    pub(crate) fn append(
        &self,
        ctx: &mut GpuContext,
        publication: &BufferHandle,
        offset: u64,
    ) -> Result<(), DomainError> {
        ctx.copy_buffer(&self.status, 0, publication, offset, STATUS_BYTES)
    }

    pub(crate) fn readback(
        self,
        ctx: &mut GpuContext,
    ) -> Result<PendingLevel1Candidate<'a>, DomainError> {
        let readback = ctx.readback_buffer(&self.status, 0, STATUS_BYTES)?;
        Ok(PendingLevel1Candidate {
            candidate: self.candidate,
            readback,
        })
    }

    pub(crate) fn validate(
        self,
        bytes: &[u8],
        cancel: &CancelToken,
    ) -> Result<ValidatedLevel1Candidate<'a>, DomainError> {
        validate_candidate_status(bytes, cancel)?;
        Ok(self.candidate)
    }
}

#[must_use]
pub struct PendingLevel1Candidate<'a> {
    candidate: ValidatedLevel1Candidate<'a>,
    readback: ReadbackTicket,
}

impl<'a> PendingLevel1Candidate<'a> {
    /// Verify after the caller submits and waits for the batch.
    pub fn verify(
        self,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<ValidatedLevel1Candidate<'a>, DomainError> {
        cancel.check()?;
        let bytes = ctx.map_readback(&self.readback)?;
        validate_candidate_status(&bytes, cancel)?;
        Ok(self.candidate)
    }
}

fn validate_candidate_status(bytes: &[u8], cancel: &CancelToken) -> Result<(), DomainError> {
    let status = u32::from_le_bytes(
        bytes
            .try_into()
            .map_err(|_| error("level-1 validation returned an invalid status size"))?,
    );
    if status != 0 {
        return Err(DomainError::try_new(
            ErrorCode::IntegrityMismatch,
            format!(
                "level-1 candidate contains invalid quantized fields at row {}",
                status - 1
            ),
        )
        .expect("message"));
    }
    cancel.check()
}

#[must_use]
pub struct ValidatedLevel1Candidate<'a> {
    state: &'a mut DeviceLevel1State,
    slot: usize,
    rows: BufferHandle,
}

impl ValidatedLevel1Candidate<'_> {
    /// Commit at the caller's publication boundary after all validation.
    pub fn publish(self) {
        self.state.published = Some((self.slot, self.rows));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::TrainConfig;
    use spirula_gpu::CapabilityRequest;
    use std::time::Duration;

    #[test]
    fn gpu_level1_hard_size_clip_changes_only_candidate_scale_words() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU unavailable: {error:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let config = TrainConfig {
            max_world_size: 0.25,
            ..TrainConfig::default()
        };
        let clip = HardSizeClip::at_step(&config, 0, 2.0);
        let codec =
            DeviceLevel1Codec::try_new(Level1StorageLayout::try_new(4, 3, 1).unwrap()).unwrap();
        let mut state = DeviceLevel1State::new(&mut ctx, codec).unwrap();
        let mut allocate = |name: &str| {
            ctx.create_buffer(BufferDesc {
                label: ResourceLabel::parse(name).unwrap(),
                size: codec.row_bytes() + 4,
                usage: BufferUsage::STORAGE_COPY,
            })
            .unwrap()
        };
        let first = allocate("spirula:train:buffer:clip-test-first");
        let second = allocate("spirula:train:buffer:clip-test-second");
        let scales = [0.125_f32, -0.5, -1.0];
        let radii = [0.9_f32, 0.36, 0.0];
        let mut rows = vec![[0; 4]; codec.row_bytes() as usize / 4 + 1];
        for (row, radius) in radii.into_iter().enumerate() {
            rows[row * 48 + 7..row * 48 + 10].copy_from_slice(&scales.map(f32::to_le_bytes));
            rows[row * 48 + 10] = (-2.0_f32).to_le_bytes();
            rows[row * 48 + 29] = 1e-4_f32.to_le_bytes();
            rows[row * 48 + 40] = 1e-8_f32.to_le_bytes();
            rows[row * 48 + 44] = radius.to_le_bytes();
        }
        *rows.last_mut().unwrap() = 0xacab_abad_u32.to_le_bytes();
        let settle = |ctx: &mut GpuContext| {
            let submission = ctx.submit().unwrap();
            ctx.wait(submission, Some(Duration::from_secs(30))).unwrap();
        };

        ctx.upload_buffer(&first, 0, rows.as_flattened()).unwrap();
        let pending = state.stage(&mut ctx, &first, &cancel).unwrap();
        settle(&mut ctx);
        pending.verify(&mut ctx, &cancel).unwrap().publish();
        let first_packed = state.published().unwrap().1.clone();

        ctx.upload_buffer(&second, 0, rows.as_flattened()).unwrap();
        ctx.upload_buffer(&second, 7 * 4, &f32::INFINITY.to_le_bytes())
            .unwrap();
        let pending = state
            .stage_candidate(&mut ctx, &second, clip, 0.0, &cancel)
            .unwrap();
        settle(&mut ctx);
        assert!(
            matches!(pending.verify(&mut ctx, &cancel), Err(error) if error.code() == ErrorCode::IntegrityMismatch)
        );
        assert_eq!(state.published().unwrap().0.id(), first.id());
        assert_eq!(state.published().unwrap().1.id(), first_packed.id());

        ctx.upload_buffer(&second, 0, rows.as_flattened()).unwrap();
        let pending = state
            .stage_candidate(&mut ctx, &second, clip, 0.0, &cancel)
            .unwrap();
        settle(&mut ctx);
        pending.verify(&mut ctx, &cancel).unwrap().publish();
        assert_eq!(state.published().unwrap().0.id(), second.id());
        let row_bytes = rows.as_flattened().len() as u64;
        let baseline = ctx.readback_buffer(&first, 0, row_bytes).unwrap();
        let clipped = ctx.readback_buffer(&second, 0, row_bytes).unwrap();
        let baseline_packed = ctx
            .readback_buffer(&first_packed, 0, codec.packed_bytes())
            .unwrap();
        let clipped_packed = ctx
            .readback_buffer(state.published().unwrap().1, 0, codec.packed_bytes())
            .unwrap();
        settle(&mut ctx);
        let baseline = ctx.map_readback(&baseline).unwrap();
        let mut clipped = ctx.map_readback(&clipped).unwrap();
        assert_eq!(
            ctx.map_readback(&baseline_packed).unwrap(),
            ctx.map_readback(&clipped_packed).unwrap()
        );
        for (row, radius) in radii.into_iter().enumerate() {
            let shrink = (radius / 0.3).clamp(1.0, 1.5).ln();
            for (axis, scale) in scales.into_iter().enumerate() {
                let offset = (48 * row + 7 + axis) * 4;
                let expected = (scale - shrink).min(0.5_f32.ln());
                let value = f32::from_le_bytes(clipped[offset..offset + 4].try_into().unwrap());
                assert!((value - expected).abs() <= 1e-6, "row {row}, axis {axis}");
                assert_eq!(&baseline[offset..offset + 4], &scale.to_le_bytes());
                clipped[offset..offset + 4].copy_from_slice(&baseline[offset..offset + 4]);
            }
        }
        assert_eq!(baseline, clipped);

        let mean = nalgebra::Vector3::new(0.125, -0.25, 0.75);
        let quat = [0.75_f32, 0.25, -0.125, 0.5];
        let opacity = -5.0_f32;
        let amplitude = 80.0;
        for row in 0..radii.len() {
            let offset = row * 48;
            rows[offset..offset + 3]
                .copy_from_slice(&[mean.x, mean.y, mean.z].map(f32::to_le_bytes));
            rows[offset + 3..offset + 7].copy_from_slice(&quat.map(f32::to_le_bytes));
            rows[offset + 10] = opacity.to_le_bytes();
        }
        ctx.upload_buffer(&first, 0, rows.as_flattened()).unwrap();
        let pending = state
            .stage_candidate(&mut ctx, &first, clip, amplitude, &cancel)
            .unwrap();
        settle(&mut ctx);
        pending.verify(&mut ctx, &cancel).unwrap().publish();
        let noisy = ctx.readback_buffer(&first, 0, row_bytes).unwrap();
        settle(&mut ctx);
        let noisy = ctx.map_readback(&noisy).unwrap();
        for (row, radius) in radii.into_iter().enumerate() {
            let shrink = (radius / 0.3).clamp(1.0, 1.5).ln();
            let scale =
                nalgebra::Vector3::from(scales.map(|value| (value - shrink).min(0.5_f32.ln())));
            let expected = if radius > 0.0 {
                crate::native_owner_refinement::noise_mean(mean, scale, quat, opacity, amplitude)
            } else {
                mean
            };
            for (axis, expected) in expected.iter().enumerate() {
                let offset = (48 * row + axis) * 4;
                let actual = f32::from_le_bytes(noisy[offset..offset + 4].try_into().unwrap());
                assert!(
                    (actual - expected).abs() <= 2e-4,
                    "row {row}, axis {axis}: {actual} vs {expected}"
                );
            }
        }
    }
}
