//! Pinned Apple libc++ DataManager CPU/uniform issue schedule. B>1 preserves
//! full chunks and first-fit-decreasing heterogeneous remainder step boundaries.
//!
//! Legacy `SamplerState` keeps its old shuffle/resume semantics. The returned
//! state is only an epoch view for the existing loader/trace; it cannot resume
//! this schedule without the separate persistent MT/group state.
use crate::native_remainder_sort::{Remainder, sort_remainders};
use crate::sampler_trace::SamplerTraceBoundary;
use crate::{ParsedDataset, SamplerState};
use spirula_core::{CameraModel, CancelToken, ContextKey, DomainError, ErrorCode};
use std::sync::OnceLock;
use std::time::Instant;

mod deficit;
pub use deficit::{DeficitSamplingConfig, DeficitViewStat, NativeDeficitSchedule};

fn error(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("sampler error")
        .with_context(ContextKey::Field, "native_uniform_schedule")
        .expect("sampler field")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Mt64 {
    words: [u64; 312],
    cursor: usize,
    draws: u64,
}
impl Mt64 {
    pub(crate) fn new(seed: u64) -> Self {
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
    pub(crate) fn next(&mut self) -> Result<u64, DomainError> {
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

/// Persistent group order and RNG. A zero seed follows the C++ DataManager
/// default and resolves to a monotonic clock seed at schedule construction.
#[derive(Debug, PartialEq, Eq)]
pub struct NativeUniformSchedule {
    rng: Mt64,
    grouped: Vec<usize>,
    offsets: Vec<usize>,
    seed: u64,
    epoch: u64,
    batch_size: usize,
    step_ends: Vec<usize>,
}

#[derive(Debug)]
pub struct NativeUniformSamplerSnapshot {
    schedule: NativeUniformSchedule,
    view: SamplerState,
    trace: SamplerTraceBoundary,
}

impl NativeUniformSamplerSnapshot {
    pub fn restore(self) -> (NativeUniformSchedule, SamplerState, SamplerTraceBoundary) {
        (self.schedule, self.view, self.trace)
    }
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
        Self::from_dataset_with_batch(dataset, seed, 1, max_host_bytes, cancel)
    }
    pub fn host_peak_bound_for_batch(
        frame_count: usize,
        batch_size: usize,
    ) -> Result<u64, DomainError> {
        let old = Self::host_peak_bound(frame_count)?;
        if batch_size == 0 || batch_size > i32::MAX as usize {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "invalid native batch size",
            ));
        }
        if batch_size == 1 {
            Ok(old)
        } else {
            old.checked_add((frame_count as u64) * 144 + 192)
                .ok_or_else(|| error(ErrorCode::AllocationFailed, "batch schedule bytes overflow"))
        }
    }
    /// Uniform non-warp batches use the pinned full-chunk / cross-group tail
    /// packing and step shuffle, preserving fragment and image consumption order.
    pub fn from_dataset_with_batch(
        dataset: &ParsedDataset,
        seed: u64,
        batch_size: usize,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<(Self, SamplerState), DomainError> {
        cancel.check()?;
        let n = dataset.split.train.len();
        if Self::host_peak_bound_for_batch(n, batch_size)? > max_host_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "sampler host budget rejected before allocation",
            ));
        }
        let mut result = Self::rewound_groups(dataset, seed, batch_size, cancel)?;
        let view = result.build_epoch(cancel)?; // schedule builder shuffles again
        Ok((result, view))
    }

    fn rewound_groups(
        dataset: &ParsedDataset,
        requested_seed: u64,
        batch_size: usize,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let n = dataset.split.train.len();
        let seed = resolve_seed(requested_seed);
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
            batch_size,
            step_ends: Vec::new(),
        };
        result.shuffle_groups(cancel)?; // constructor IndexGroup::rewind
        Ok(result)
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
        let mut order;
        if self.batch_size == 1 {
            order = copy(&self.grouped, cancel)?;
            self.rng.shuffle(&mut order, cancel)?;
        } else if self.offsets.len() > 2 {
            let (packed, ends) = self.build_heterogeneous_epoch(cancel)?;
            order = packed;
            self.step_ends = ends;
        } else {
            let steps = self.grouped.len().div_ceil(self.batch_size);
            let mut permutation = reserve(steps)?;
            for i in 0..steps {
                if i.is_multiple_of(256) {
                    cancel.check()?;
                }
                permutation.push(i);
            }
            self.rng.shuffle(&mut permutation, cancel)?;
            order = reserve(self.grouped.len())?;
            let mut ends = reserve(steps)?;
            for (i, &chunk) in permutation.iter().enumerate() {
                if i.is_multiple_of(256) {
                    cancel.check()?;
                }
                let begin = chunk * self.batch_size;
                let end = (begin + self.batch_size).min(self.grouped.len());
                order.extend_from_slice(&self.grouped[begin..end]);
                ends.push(order.len());
            }
            self.step_ends = ends;
        }
        Ok(SamplerState {
            version: 1,
            seed: self.seed,
            epoch: self.epoch,
            cursor: 0,
            frame_indices: order,
        })
    }
    fn build_heterogeneous_epoch(
        &mut self,
        cancel: &CancelToken,
    ) -> Result<(Vec<usize>, Vec<usize>), DomainError> {
        // Flat linked fragments avoid one Vec allocation per sub-batch. A piece
        // has >=1 image; every vector has at most N entries and exact capacity.
        #[derive(Clone, Copy)]
        struct Piece {
            begin: usize,
            end: usize,
            next: Option<usize>,
        }
        #[derive(Clone, Copy)]
        struct Step {
            first: usize,
            last: usize,
            fill: usize,
        }
        let n = self.grouped.len();
        let mut pieces: Vec<Piece> = reserve(n)?;
        let mut steps: Vec<Step> = reserve(n)?;
        let mut remainders = reserve(self.offsets.len() - 1)?;
        for span in self.offsets.windows(2) {
            cancel.check()?;
            let mut begin = span[0];
            while span[1] - begin >= self.batch_size {
                cancel.check()?;
                let i = pieces.len();
                pieces.push(Piece {
                    begin,
                    end: begin + self.batch_size,
                    next: None,
                });
                steps.push(Step {
                    first: i,
                    last: i,
                    fill: self.batch_size,
                });
                begin += self.batch_size;
            }
            if begin < span[1] {
                remainders.push(Remainder {
                    begin,
                    end: span[1],
                });
            }
        }
        sort_remainders(&mut remainders, cancel)?;
        let mut bins: Vec<Step> = reserve(remainders.len())?;
        for frag in remainders {
            cancel.check()?;
            let size = frag.len();
            let mut placed = None;
            for (i, bin) in bins.iter().enumerate() {
                if i.is_multiple_of(256) {
                    cancel.check()?;
                }
                if bin.fill + size <= self.batch_size {
                    placed = Some(i);
                    break;
                }
            }
            let i = pieces.len();
            pieces.push(Piece {
                begin: frag.begin,
                end: frag.end,
                next: None,
            });
            if let Some(bi) = placed {
                let bin = &mut bins[bi];
                pieces[bin.last].next = Some(i);
                bin.last = i;
                bin.fill += size;
            } else {
                bins.push(Step {
                    first: i,
                    last: i,
                    fill: size,
                });
            }
        }
        for chunk in bins.chunks(256) {
            cancel.check()?;
            steps.extend_from_slice(chunk);
        }
        drop(bins);
        let mut permutation = reserve(steps.len())?;
        for i in 0..steps.len() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            permutation.push(i);
        }
        self.rng.shuffle(&mut permutation, cancel)?;
        let mut order = reserve(n)?;
        let mut ends = reserve(steps.len())?;
        for &i in &permutation {
            cancel.check()?;
            let mut next = Some(steps[i].first);
            while let Some(i) = next {
                let piece = pieces[i];
                for chunk in self.grouped[piece.begin..piece.end].chunks(256) {
                    cancel.check()?;
                    order.extend_from_slice(chunk);
                }
                next = piece.next;
            }
            ends.push(order.len());
        }
        Ok((order, ends))
    }

    /// Speculative next epoch; leaves the live RNG/group state untouched on
    /// cancel, allocation failure or a later failed training transaction.
    pub fn prepare_next_epoch(
        &self,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<(Self, SamplerState), DomainError> {
        cancel.check()?;
        if self.workspace_bound()? > max_host_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "next epoch exceeds sampler budget",
            ));
        }
        let mut next = self.copy_for_epoch(self.next_epoch_number()?, cancel)?;
        let view = next.build_epoch(cancel)?;
        Ok((next, view))
    }
    fn next_epoch_number(&self) -> Result<u64, DomainError> {
        self.epoch
            .checked_add(1)
            .ok_or_else(|| error(ErrorCode::ValueOutOfRange, "sampler epoch overflow"))
    }
    fn copy_for_epoch(&self, epoch: u64, cancel: &CancelToken) -> Result<Self, DomainError> {
        Ok(Self {
            rng: self.rng.clone(),
            grouped: copy(&self.grouped, cancel)?,
            offsets: copy(&self.offsets, cancel)?,
            seed: self.seed,
            epoch,
            batch_size: self.batch_size,
            step_ends: Vec::new(),
        })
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
    pub fn snapshot_host_bytes(&self) -> u64 {
        self.snapshot_bytes_for_epoch_len(self.grouped.len())
    }
    /// Snapshot charge for a realized epoch, including a cropped deficit epoch.
    pub fn snapshot_host_bytes_for_view(&self, view: &SamplerState) -> u64 {
        self.snapshot_bytes_for_epoch_len(view.frame_indices.len())
    }
    fn snapshot_bytes_for_epoch_len(&self, epoch_len: usize) -> u64 {
        let indices = self.grouped.len() as u64
            + self.offsets.len() as u64
            + self.step_ends.len() as u64
            + epoch_len as u64;
        size_of::<NativeUniformSamplerSnapshot>() as u64 + indices * size_of::<usize>() as u64
    }
    pub fn snapshot(
        &self,
        view: &SamplerState,
        trace: &SamplerTraceBoundary,
        max_snapshot_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<NativeUniformSamplerSnapshot, DomainError> {
        cancel.check()?;
        let epoch_len = view.frame_indices.len();
        let deficit = trace.admit().deficit_sampling;
        let valid_epoch_len = if deficit {
            self.batch_size == 1 && (1..=2 * self.grouped.len()).contains(&epoch_len)
        } else {
            epoch_len == self.grouped.len()
        };
        if view.version != 1
            || view.seed != self.seed
            || view.epoch != self.epoch
            || !valid_epoch_len
            || view.cursor > epoch_len
            || trace.admit().train_batch_size != self.batch_size
        {
            return Err(error(
                ErrorCode::InvalidState,
                "sampler epoch view or trace does not match the schedule",
            ));
        }
        if !deficit && view.cursor < epoch_len {
            self.next_batch_count(view.cursor)?;
        }
        let trace = trace.clone_idle()?;
        if self.snapshot_host_bytes_for_view(view) > max_snapshot_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "sampler snapshot exceeds host budget",
            ));
        }
        Ok(NativeUniformSamplerSnapshot {
            schedule: Self {
                rng: self.rng.clone(),
                grouped: copy(&self.grouped, cancel)?,
                offsets: copy(&self.offsets, cancel)?,
                seed: self.seed,
                epoch: self.epoch,
                batch_size: self.batch_size,
                step_ends: copy(&self.step_ends, cancel)?,
            },
            view: Self::clone_epoch_view(view, cancel)?,
            trace,
        })
    }
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }
    pub fn workspace_bound(&self) -> Result<u64, DomainError> {
        Self::host_peak_bound_for_batch(self.grouped.len(), self.batch_size)
    }
    pub fn next_batch_count(&self, cursor: usize) -> Result<usize, DomainError> {
        if cursor >= self.grouped.len() {
            return Err(error(ErrorCode::InvalidState, "schedule exhausted"));
        }
        if self.batch_size == 1 {
            return Ok(1);
        }
        let next = if cursor == 0 {
            0
        } else {
            self.step_ends.binary_search(&cursor).map_err(|_| {
                error(
                    ErrorCode::InvalidState,
                    "sampler cursor is not a batch boundary",
                )
            })? + 1
        };
        self.step_ends
            .get(next)
            .map(|end| end - cursor)
            .ok_or_else(|| error(ErrorCode::InvalidState, "missing batch endpoint"))
    }
    pub fn retained_host_bytes(&self) -> u64 {
        ((self.grouped.capacity() + self.offsets.capacity() + self.step_ends.capacity())
            * std::mem::size_of::<usize>()) as u64
    }
    /// Offline evidence check against the live production DataManager, not a
    /// checkpoint/resume format. libc++ streams its 312 words rotated to the
    /// next lazy-twist position; a complete twist of that state gives the same
    /// continuation as our eagerly twisted representation.
    pub(crate) fn verify_production_rng(
        &self,
        grouped: &[usize],
        words: &[u64; 312],
        peek: &[u64; 8],
    ) -> Result<(), DomainError> {
        if self.grouped != grouped {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "production group order differs",
            ));
        }
        let mut reference = Mt64 {
            words: *words,
            cursor: 312,
            draws: 0,
        };
        let mut actual = self.rng.clone();
        // Two complete MT state blocks of outputs: compare the entire state
        // continuation, including twist boundaries, without touching live RNG.
        for i in 0..624 {
            let expected = reference.next()?;
            if actual.next()? != expected || peek.get(i).is_some_and(|value| *value != expected) {
                return Err(error(
                    ErrorCode::IntegrityMismatch,
                    "production RNG continuation differs",
                ));
            }
        }
        Ok(())
    }
    pub fn rng_draws(&self) -> u64 {
        self.rng.draws
    }
}

/// Match `DataManager.cpp:1198-1200`, where a zero configuration seed selects
/// a monotonic clock value. `Instant` is the Rust standard-library monotonic
/// clock and avoids turning the default path into a wall-clock or fixed-seed
/// policy. The process-relative origin is immaterial to the reference
/// contract, which only promises a nondeterministic monotonic value.
fn resolve_seed(requested_seed: u64) -> u64 {
    if requested_seed != 0 {
        return requested_seed;
    }
    #[cfg(unix)]
    {
        let mut clock = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `clock` is a valid writable timespec and CLOCK_MONOTONIC is
        // available on every Unix target supported by this workspace.
        #[allow(unsafe_code)]
        let result = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut clock) };
        if result == 0 {
            let seconds = u64::try_from(clock.tv_sec).unwrap_or(u64::MAX / 1_000_000_000);
            let nanos = u64::try_from(clock.tv_nsec).unwrap_or(0);
            return seconds
                .saturating_mul(1_000_000_000)
                .saturating_add(nanos)
                .max(1);
        }
    }
    static PROCESS_MONOTONIC_START: OnceLock<Instant> = OnceLock::new();
    let start = PROCESS_MONOTONIC_START.get_or_init(Instant::now);
    let nanos = Instant::now().saturating_duration_since(*start).as_nanos();
    u64::try_from(nanos).unwrap_or(u64::MAX).max(1)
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
