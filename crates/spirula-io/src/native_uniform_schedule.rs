//! Pinned Apple libc++ DataManager CPU/uniform/B1 issue schedule.
//!
//! Legacy `SamplerState` keeps its old shuffle/resume semantics. The returned
//! state is only an epoch view for the existing loader/trace; it cannot resume
//! this schedule without the separate persistent MT/group state.
use crate::{ParsedDataset, SamplerState};
use spirula_core::{CameraModel, CancelToken, ContextKey, DomainError, ErrorCode};

fn error(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("sampler error")
        .with_context(ContextKey::Field, "native_uniform_schedule")
        .expect("sampler field")
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Mt64 {
    words: [u64; 312],
    cursor: usize,
    draws: u64,
}
impl Mt64 {
    fn new(seed: u64) -> Self {
        let mut words = [0; 312];
        words[0] = seed;
        for i in 1..312 {
            words[i] = 6364136223846793005u64
                .wrapping_mul(words[i - 1] ^ (words[i - 1] >> 62))
                .wrapping_add(i as u64);
        }
        Self {
            words,
            cursor: 312,
            draws: 0,
        }
    }
    fn next(&mut self) -> Result<u64, DomainError> {
        let draws = self
            .draws
            .checked_add(1)
            .ok_or_else(|| error(ErrorCode::ValueOutOfRange, "RNG draw counter overflow"))?;
        if self.cursor == 312 {
            for i in 0..312 {
                let x = (self.words[i] & 0xffff_ffff_8000_0000)
                    | (self.words[(i + 1) % 312] & 0x7fff_ffff);
                self.words[i] = self.words[(i + 156) % 312]
                    ^ (x >> 1)
                    ^ if x & 1 == 0 { 0 } else { 0xb502_6f5a_a966_19e9 };
            }
            self.cursor = 0;
        }
        let mut x = self.words[self.cursor];
        self.cursor += 1;
        self.draws = draws;
        x ^= (x >> 29) & 0x5555_5555_5555_5555;
        x ^= (x << 17) & 0x71d6_7fff_eda6_0000;
        x ^= (x << 37) & 0xfff7_eee0_0000_0000;
        Ok(x ^ (x >> 43))
    }
    fn shuffle(&mut self, values: &mut [usize], cancel: &CancelToken) -> Result<(), DomainError> {
        let mut attempts = 0usize;
        for i in 0..values.len().saturating_sub(1) {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let range = (values.len() - i) as u64;
            let bits = 64 - (range - 1).leading_zeros();
            let mask = u64::MAX >> (64 - bits);
            let offset = loop {
                if attempts.is_multiple_of(256) {
                    cancel.check()?;
                }
                attempts = attempts.wrapping_add(1);
                let draw = self.next()? & mask;
                if draw < range {
                    break draw as usize;
                }
            };
            values.swap(i, i + offset);
        }
        cancel.check()
    }
}

/// Persistent group order and RNG. No clock-seeded or DISK completion promise.
#[derive(Debug, PartialEq, Eq)]
pub struct NativeUniformSchedule {
    rng: Mt64,
    grouped: Vec<usize>,
    offsets: Vec<usize>,
    seed: u64,
    epoch: u64,
}

fn copy<T: Copy>(values: &[T], cancel: &CancelToken) -> Result<Vec<T>, DomainError> {
    let mut out = reserve(values.len())?;
    for chunk in values.chunks(256) {
        cancel.check()?;
        out.extend_from_slice(chunk);
    }
    cancel.check()?;
    Ok(out)
}
fn reserve<T>(n: usize) -> Result<Vec<T>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| error(ErrorCode::AllocationFailed, "sampler reserve failed"))?;
    if out.capacity() != n {
        return Err(error(
            ErrorCode::AllocationFailed,
            "actual sampler capacity exceeds bound",
        ));
    }
    Ok(out)
}

impl NativeUniformSchedule {
    /// Conservative payload bound includes construction records, speculative
    /// epoch/group copies and the caller's rollback epoch view. Inline RNG and
    /// Vec headers are excluded like the existing owner inline metadata.
    pub fn host_peak_bound(frame_count: usize) -> Result<u64, DomainError> {
        if frame_count == 0 || frame_count > i32::MAX as usize {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "train count outside native i32 range",
            ));
        }
        (frame_count as u64)
            .checked_mul(80)
            .and_then(|n| n.checked_add(64))
            .ok_or_else(|| error(ErrorCode::AllocationFailed, "sampler byte bound overflow"))
    }
    /// Pinhole/no distortion/no fitted-source/no warp; keys reduce to (W,H).
    /// Input train order is preserved within each group before the first shuffle.
    pub fn from_dataset(
        dataset: &ParsedDataset,
        seed: u64,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<(Self, SamplerState), DomainError> {
        cancel.check()?;
        let n = dataset.split.train.len();
        if Self::host_peak_bound(n)? > max_host_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "sampler host budget rejected before allocation",
            ));
        }
        if seed == 0 {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "reference seed zero uses a clock; supply an explicit nonzero sampler seed",
            ));
        }
        let mut records = reserve(n)?;
        for (position, &index) in dataset.split.train.iter().enumerate() {
            if position.is_multiple_of(256) {
                cancel.check()?;
            }
            let f = dataset
                .frames
                .get(index)
                .ok_or_else(|| error(ErrorCode::InvalidArgument, "train index outside frames"))?;
            if f.model != CameraModel::Pinhole
                || f.width == 0
                || f.height == 0
                || f.width > i32::MAX as u32
                || f.height > i32::MAX as u32
                || f.dist_coeffs.iter().any(|x| *x != 0.0)
                || f.redistort.source_model != -1
            {
                return Err(error(
                    ErrorCode::UnimplementedOption,
                    "native uniform issue schedule requires undistorted non-warp pinhole frames",
                ));
            }
            records.push((f.width, f.height, position, index));
        }
        // Explicit position tie-break avoids allocation by stable sort and keeps
        // the source train-index order, rather than sorting frame IDs.
        records.sort_unstable();
        cancel.check()?;
        let mut grouped = reserve(n)?;
        let mut offsets = reserve(n + 1)?;
        let mut previous = None;
        for (i, &(w, h, _, index)) in records.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            if previous != Some((w, h)) {
                offsets.push(grouped.len());
                previous = Some((w, h));
            }
            grouped.push(index);
        }
        offsets.push(n);
        drop(records);
        // Reject duplicate train membership without a hash-map allocation.
        let mut sorted = copy(&grouped, cancel)?;
        sorted.sort_unstable();
        if sorted.windows(2).any(|p| p[0] == p[1]) {
            return Err(error(ErrorCode::InvalidArgument, "duplicate train index"));
        }
        drop(sorted);
        let mut result = Self {
            rng: Mt64::new(seed),
            grouped,
            offsets,
            seed,
            epoch: 0,
        };
        result.shuffle_groups(cancel)?; // constructor IndexGroup::rewind
        let view = result.build_epoch(cancel)?; // schedule builder shuffles again
        Ok((result, view))
    }
    fn shuffle_groups(&mut self, cancel: &CancelToken) -> Result<(), DomainError> {
        for span in self.offsets.windows(2) {
            self.rng
                .shuffle(&mut self.grouped[span[0]..span[1]], cancel)?;
        }
        Ok(())
    }
    fn build_epoch(&mut self, cancel: &CancelToken) -> Result<SamplerState, DomainError> {
        self.shuffle_groups(cancel)?;
        let mut order = copy(&self.grouped, cancel)?;
        self.rng.shuffle(&mut order, cancel)?; // one StepSpec per image at B1
        Ok(SamplerState {
            version: 1,
            seed: self.seed,
            epoch: self.epoch,
            cursor: 0,
            frame_indices: order,
        })
    }
    /// Speculative next epoch; leaves the live RNG/group state untouched on
    /// cancel, allocation failure or a later failed training transaction.
    pub fn prepare_next_epoch(
        &self,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<(Self, SamplerState), DomainError> {
        cancel.check()?;
        if Self::host_peak_bound(self.grouped.len())? > max_host_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "next epoch exceeds sampler budget",
            ));
        }
        let epoch = self
            .epoch
            .checked_add(1)
            .ok_or_else(|| error(ErrorCode::ValueOutOfRange, "sampler epoch overflow"))?;
        let mut next = Self {
            rng: self.rng.clone(),
            grouped: copy(&self.grouped, cancel)?,
            offsets: copy(&self.offsets, cancel)?,
            seed: self.seed,
            epoch,
        };
        let view = next.build_epoch(cancel)?;
        Ok((next, view))
    }
    pub fn clone_epoch_view(
        view: &SamplerState,
        cancel: &CancelToken,
    ) -> Result<SamplerState, DomainError> {
        Ok(SamplerState {
            version: view.version,
            seed: view.seed,
            epoch: view.epoch,
            cursor: view.cursor,
            frame_indices: copy(&view.frame_indices, cancel)?,
        })
    }
    pub fn retained_host_bytes(&self) -> u64 {
        ((self.grouped.capacity() + self.offsets.capacity()) * std::mem::size_of::<usize>()) as u64
    }
    pub fn rng_draws(&self) -> u64 {
        self.rng.draws
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn standardized_engine_matches_native_through_multiple_twists() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-optim/native-uniform-schedule.json"
        ))
        .unwrap();
        let mut rng = Mt64::new(42);
        for value in fixture["capture"]["rng_seed42"].as_array().unwrap() {
            assert_eq!(
                rng.next().unwrap(),
                value.as_str().unwrap().parse::<u64>().unwrap()
            );
        }
    }
}
