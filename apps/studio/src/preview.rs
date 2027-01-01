//! Shared Studio preview sizing and texture-pool ownership.
//!
//! A pool replacement is a new generation. The old generation remains owned by
//! this manager until every UI lease and GPU completion drops its `Arc`, so a
//! resize can never overwrite an attachment that is still in use.
use pensieve_gpu::{AllocationKind, Gpu};
use pensieve_ui::training::TrainingImage;
use pensieve_viewport::{
    NativeImage,
    live::{self, PreviewPolicy},
};
use std::sync::Arc;

type Image = Arc<TrainingImage>;
pub type Error = Box<dyn std::error::Error + Send + Sync>;

pub(crate) use live::PREVIEW_POOL_SLOTS;

pub fn policy(gpu: &Gpu, requested: [u32; 2], interacting: bool) -> PreviewPolicy {
    let snapshot = gpu.ledger().snapshot();
    live::preview_policy(
        requested,
        snapshot,
        gpu.ledger().budget().bytes(),
        interacting,
    )
}

pub(crate) fn texture_bytes(size: [u32; 2]) -> Option<u64> {
    live::preview_pool_bytes(size, 1)
}

pub struct Pool {
    current: Vec<Image>,
    retired: Vec<Vec<Image>>,
    size: [u32; 2],
}

impl Pool {
    pub fn new(gpu: &Gpu, requested: [u32; 2]) -> Result<Self, Error> {
        let mut candidates = candidate_sizes(requested);
        while let Some(size) = candidates.next() {
            match allocate(gpu, size) {
                Ok(current) => {
                    return Ok(Self {
                        current,
                        retired: Vec::new(),
                        size,
                    });
                }
                Err(error) if candidates.has_next() => {
                    eprintln!("preview pool fallback size={size:?} error={error}");
                }
                Err(error) => return Err(error),
            }
        }
        Err("preview pool has no legal texture size".into())
    }

    pub fn has_free(&self) -> bool {
        self.current.iter().any(|slot| Arc::strong_count(slot) == 1)
    }

    #[allow(dead_code)]
    pub(crate) fn free(&self) -> Option<Image> {
        self.current
            .iter()
            .find(|slot| Arc::strong_count(slot) == 1)
            .cloned()
    }

    pub fn ensure(&mut self, gpu: &Gpu, requested: [u32; 2]) -> Result<[u32; 2], Error> {
        self.collect_retired();
        let mut candidates = candidate_sizes(requested);
        let mut held_old = None;
        while let Some(size) = candidates.next() {
            if size == self.size {
                return Ok(size);
            }
            if held_old.is_none() && is_downgrade(size, self.size) {
                // Release every unheld old slot before reserving the smaller
                // generation. A live UI/GPU reference remains in retired, but
                // three old free slots can never coexist with three new ones.
                held_old = Some(self.release_free_current());
                self.collect_retired();
            }
            match allocate(gpu, size) {
                Ok(next) => {
                    if let Some(old) = held_old.take() {
                        self.retired.push(old);
                        self.current = next;
                    } else {
                        let old = std::mem::replace(&mut self.current, next);
                        self.retired.push(old);
                    }
                    self.size = size;
                    self.collect_retired();
                    return Ok(size);
                }
                Err(error) if candidates.has_next() => {
                    eprintln!("preview pool resize fallback size={size:?} error={error}");
                }
                Err(error) => {
                    if let Some(old) = held_old.take() {
                        self.current = old;
                    }
                    return Err(error);
                }
            }
        }
        if let Some(old) = held_old {
            self.current = old;
        }
        Err("preview pool resize has no legal texture size".into())
    }

    fn release_free_current(&mut self) -> Vec<Image> {
        let current = std::mem::take(&mut self.current);
        let mut held = Vec::with_capacity(current.len());
        for slot in current {
            if Arc::strong_count(&slot) > 1 {
                held.push(slot);
            }
        }
        held
    }

    fn collect_retired(&mut self) {
        self.retired
            .retain(|generation| generation.iter().any(|slot| Arc::strong_count(slot) > 1));
    }

    #[allow(dead_code)]
    pub fn size(&self) -> [u32; 2] {
        self.size
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.collect_retired();
        eprintln!(
            "preview pool drop current={:?} retired_generations={}",
            self.size,
            self.retired.len()
        );
    }
}

fn allocate(gpu: &Gpu, size: [u32; 2]) -> Result<Vec<Image>, Error> {
    if size.contains(&0) {
        return Err("preview pool cannot allocate an empty extent".into());
    }
    let bytes = texture_bytes(size).ok_or("preview texture byte count overflow")?;
    let total = bytes
        .checked_mul(PREVIEW_POOL_SLOTS as u64)
        .ok_or("preview pool byte count overflow")?;
    let mut reservation = gpu.ledger().reserve_kind(AllocationKind::Textures, total)?;
    let mut slots = Vec::with_capacity(PREVIEW_POOL_SLOTS);
    for _ in 0..PREVIEW_POOL_SLOTS {
        let image = NativeImage::new_reserved(gpu, size[0], size[1], reservation.split_off(bytes))?;
        slots.push(Arc::new(TrainingImage::new(image)));
    }
    Ok(slots)
}

fn is_downgrade(next: [u32; 2], current: [u32; 2]) -> bool {
    u64::from(next[0]) * u64::from(next[1]) < u64::from(current[0]) * u64::from(current[1])
}

struct Candidates {
    values: [[u32; 2]; 4],
    next: usize,
}

impl Candidates {
    fn next(&mut self) -> Option<[u32; 2]> {
        let value = self.values.get(self.next).copied();
        self.next += usize::from(value.is_some());
        value
    }

    fn has_next(&self) -> bool {
        self.next < self.values.len()
    }
}

fn candidate_sizes(requested: [u32; 2]) -> Candidates {
    let capped = live::capped_preview_size(requested);
    let half = [(capped[0] / 2).max(1), (capped[1] / 2).max(1)];
    let quarter = [(capped[0] / 4).max(1), (capped[1] / 4).max(1)];
    Candidates {
        values: [capped, half, quarter, [1, 1]],
        next: 0,
    }
}
