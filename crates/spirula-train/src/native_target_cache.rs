use crate::native_model_owner_step::NativeRgb8Target;
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_gpu::{BufferDesc, BufferHandle, BufferUsage, GpuContext, ResourceLabel};
use spirula_io::LoadedRgbFrame;
use std::mem::size_of;
use std::sync::LazyLock;

const SLOT_COUNT: usize = 4;
const HEADER_BYTES: u64 = 64;
const CACHE_LIMIT: u64 = 64 * 1024 * 1024;
// Use the host f32 decode for the entire RGB8 domain. Small decode
// differences are amplified near black after gamut conversion.
static SRGB_DECODE: LazyLock<[[u8; 4]; 256]> = LazyLock::new(|| {
    std::array::from_fn(|channel| {
        spirula_core::srgb_to_linear(channel as f32 * (1.0 / 255.0)).to_le_bytes()
    })
});
pub(crate) const SLOT_METADATA_BYTES: u64 = (SLOT_COUNT * size_of::<Slot>()) as u64;

#[derive(Clone, Copy, PartialEq, Eq)]
struct TargetKey {
    frame: usize,
    extent: (u32, u32),
    divisor: u32,
}

struct Slot {
    key: Option<TargetKey>,
    buffer: BufferHandle,
}

// The worker owns this cache for one prepared dataset and color declaration.
// Only one target is issued per resident step. A failed step clears the cache
// after the owner abandons or settles its GPU work.
#[derive(Default)]
pub(crate) struct NativeTargetCache {
    slots: Vec<Slot>,
    slot_bytes: u64,
}

impl NativeTargetCache {
    pub(crate) fn bytes(&self) -> u64 {
        self.slots.len() as u64 * self.slot_bytes
    }

    pub(crate) fn trim_to_budget(&mut self, ctx: &GpuContext, budget: u64) {
        let account = ctx.resource_accounting();
        let limit = budget.min(account.budget_limit.unwrap_or(u64::MAX));
        if self.bytes() > (limit / 16).min(CACHE_LIMIT) || account.active_bytes() >= limit {
            self.clear();
        }
    }

    pub(crate) fn clear(&mut self) {
        self.slots = Vec::new();
        self.slot_bytes = 0;
    }

    pub(crate) fn discard_other_device(&mut self, ctx: &GpuContext) {
        if self.slots.first().is_some_and(|slot| {
            slot.buffer.context_id() != ctx.id() || slot.buffer.generation() != ctx.generation()
        }) {
            self.clear();
        }
    }

    pub(crate) fn packed_bytes(rgb_bytes: usize, color: NativeRgb8Target) -> u64 {
        let decode_bytes = if matches!(color, NativeRgb8Target::Convert { linear: false, .. }) {
            size_of::<[[u8; 4]; 256]>() as u64
        } else {
            0
        };
        HEADER_BYTES + decode_bytes + (rgb_bytes as u64).next_multiple_of(4)
    }

    fn lookup(&self, frame: &LoadedRgbFrame, divisor: u32) -> Option<usize> {
        let key = TargetKey {
            frame: frame.frame_index,
            extent: (frame.width, frame.height),
            divisor,
        };
        self.slots.iter().position(|slot| slot.key == Some(key))
    }

    pub(crate) fn planned_slots(&self, size: u64, ctx: &GpuContext, budget: u64) -> usize {
        let account = ctx.resource_accounting();
        let available = budget
            .min(account.budget_limit.unwrap_or(u64::MAX))
            .saturating_sub(account.active_bytes());
        if self.slots.is_empty()
            && size * SLOT_COUNT as u64
                <= (budget.min(account.budget_limit.unwrap_or(u64::MAX)) / 16).min(CACHE_LIMIT)
            && size * (SLOT_COUNT as u64 + 1) <= available
        {
            SLOT_COUNT
        } else {
            0
        }
    }

    pub(crate) fn additional_peak_bytes(
        &self,
        ctx: &GpuContext,
        frame: &LoadedRgbFrame,
        divisor: u32,
        size: u64,
        slots: usize,
    ) -> u64 {
        if self.lookup(frame, divisor).is_some() {
            0
        } else if slots > 0 {
            size * (slots as u64 + 1)
        } else if size <= self.slot_bytes {
            size
        } else {
            size + ctx.training_buffer_capacity(size, BufferUsage::STORAGE_COPY)
        }
    }

    pub(crate) fn upload(
        &mut self,
        ctx: &mut GpuContext,
        frame: &LoadedRgbFrame,
        divisor: u32,
        color: NativeRgb8Target,
        slots: usize,
        cancel: &CancelToken,
    ) -> Result<(BufferHandle, u64), DomainError> {
        cancel.check()?;
        let key = TargetKey {
            frame: frame.frame_index,
            extent: (frame.width, frame.height),
            divisor,
        };
        let size = Self::packed_bytes(frame.rgb.len(), color);
        if let Some(index) = self.lookup(frame, divisor) {
            let timing = ctx.stage_timing_active().then(std::time::Instant::now);
            self.slots[index..].rotate_left(1);
            let hit = self.slots.last().expect("cache hit");
            if let Some(started) = timing {
                ctx.record_host_stage_timing("target_rgb8_cache_hit", started);
            }
            return Ok((hit.buffer.clone(), size));
        }

        let timing = ctx.stage_timing_active().then(std::time::Instant::now);
        let mut packed = Vec::new();
        packed.try_reserve_exact(size as usize).map_err(|_| {
            DomainError::try_new(ErrorCode::AllocationFailed, "packed target reserve failed")
                .expect("target error")
        })?;
        packed.extend_from_slice(color.device_header().as_flattened());
        if matches!(color, NativeRgb8Target::Convert { linear: false, .. }) {
            packed.extend_from_slice(SRGB_DECODE.as_flattened());
        }
        for chunk in frame.rgb.chunks(64 * 1024) {
            cancel.check()?;
            packed.extend_from_slice(chunk);
        }
        packed.resize(size as usize, 0);

        // Allocate the small set of reusable slots together, once for the
        // current extent. A larger view takes the transient route while the
        // original slots remain useful for later views.
        if slots > 0 {
            let candidates = (0..slots)
                .map(|_| {
                    ctx.create_buffer(Self::descriptor(size))
                        .map(|buffer| Slot { key: None, buffer })
                })
                .collect::<Result<Vec<_>, _>>()?;
            self.slots = candidates;
            self.slot_bytes = size;
        }
        let buffer = if size <= self.slot_bytes {
            self.slots.rotate_left(1);
            let slot = self.slots.last_mut().expect("cache slot");
            ctx.upload_buffer(&slot.buffer, 0, &packed)?;
            if slot.key.is_some() {
                ctx.record_stage_work_count("target_rgb8_evictions", 1);
            }
            slot.key = Some(key);
            slot.buffer.clone()
        } else {
            let buffer = ctx.create_training_buffer(Self::descriptor(size))?;
            ctx.upload_buffer(&buffer, 0, &packed)?;
            buffer
        };
        if let Some(started) = timing {
            ctx.record_host_stage_timing("target_rgb8_upload", started);
        }
        Ok((buffer, size))
    }

    fn descriptor(size: u64) -> BufferDesc {
        BufferDesc {
            label: ResourceLabel::parse("spirula:train:buffer:target-rgb8").expect("target label"),
            size,
            usage: BufferUsage::STORAGE_COPY,
        }
    }
}
