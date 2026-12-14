//! Bounded host-only training image loader (P3-F08).
//!
//! The loader deliberately stops at decoded RGB8 host bytes. It owns a bounded
//! task queue and decode workers; no application, training, UI, or GPU types
//! cross this module. A frame's expected `width * height * 3` bytes are
//! reserved before enqueue and released after decode, while packed cache bytes
//! are accounted independently. Prepared inputs additionally reserve the encoded
//! payload and read scratch, and decode only verified owned bytes. Decoder
//! internal allocations are outside these payload counters.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::Value;
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};

use crate::colmap::{LoadedFrame, ParsedDataset};
use crate::image_orient::{ExifTransform, orient_pixels_cancelable, oriented_size};
use crate::prepared::{FrameContent, FrameImageTransform, verified_image_bytes};
use crate::{PreparedDataset, decode_rgb8};

const STATE_WAIT: Duration = Duration::from_millis(10);
const SAMPLER_VERSION: u32 = 1;

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("bounded loader error message")
        .with_context(ContextKey::Field, field)
        .expect("bounded loader field")
}

fn canceled(cancel: Option<&CancelToken>) -> Result<(), DomainError> {
    if let Some(cancel) = cancel {
        cancel.check()?;
    }
    Ok(())
}

/// Configuration for [`BoundedDatasetLoader`]. All limits are hard caps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundedLoaderConfig {
    /// Maximum packed RGB8 bytes retained in the cache.
    pub cache_byte_cap: u64,
    /// Maximum payload bytes reserved by queued and currently decoding frames.
    /// Prepared input includes encoded bytes and read scratch as well as RGB8.
    pub in_flight_decode_byte_cap: u64,
    /// Maximum number of decode tasks accepted but not yet picked by a worker.
    pub prefetch_queue_cap: usize,
    /// Number of owned decode workers.
    pub worker_count: usize,
    /// Seed used by the deterministic train sampler.
    pub seed: u64,
}

impl Default for BoundedLoaderConfig {
    fn default() -> Self {
        Self {
            cache_byte_cap: 64 * 1024 * 1024,
            in_flight_decode_byte_cap: 128 * 1024 * 1024,
            prefetch_queue_cap: 2,
            worker_count: 2,
            seed: 0,
        }
    }
}

impl BoundedLoaderConfig {
    fn validate(&self) -> Result<(), DomainError> {
        if self.cache_byte_cap == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "cache_byte_cap",
                "must be greater than zero",
            ));
        }
        if self.in_flight_decode_byte_cap == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "in_flight_decode_byte_cap",
                "must be greater than zero",
            ));
        }
        if self.prefetch_queue_cap == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "prefetch_queue_cap",
                "must be greater than zero",
            ));
        }
        if self.worker_count == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "worker_count",
                "must be greater than zero",
            ));
        }
        Ok(())
    }
}

/// Serializable deterministic sampler state. `frame_indices` is the complete
/// ordered epoch, so a state can be rebuilt without relying on worker queues.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SamplerState {
    pub version: u32,
    pub seed: u64,
    pub epoch: u64,
    pub cursor: usize,
    pub frame_indices: Vec<usize>,
}

impl SamplerState {
    /// Build epoch zero from train indices and deterministically shuffle them.
    pub fn new(seed: u64, train_indices: &[usize]) -> Result<Self, DomainError> {
        if train_indices.is_empty() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "train",
                "train split is empty",
            ));
        }
        let mut state = Self {
            version: SAMPLER_VERSION,
            seed,
            epoch: 0,
            cursor: 0,
            frame_indices: train_indices.to_vec(),
        };
        state.shuffle();
        Ok(state)
    }

    pub fn from_dataset(dataset: &ParsedDataset, seed: u64) -> Result<Self, DomainError> {
        Self::new(seed, &dataset.split.train)
    }

    pub fn remaining(&self) -> usize {
        self.frame_indices.len().saturating_sub(self.cursor)
    }

    pub fn peek(&self) -> Option<usize> {
        self.frame_indices.get(self.cursor).copied()
    }

    /// Advance only after the corresponding frame has been successfully
    /// delivered. Failed decode/cache operations therefore never move cursor.
    pub fn advance(&mut self) -> Option<usize> {
        let index = self.peek()?;
        self.cursor += 1;
        Some(index)
    }

    pub fn next_index(&mut self) -> Option<usize> {
        self.advance()
    }

    /// Start the next epoch and reset its cursor.
    pub fn next_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.cursor = 0;
        self.shuffle();
    }

    /// Set an epoch and derive the same order as any other process with the
    /// same seed and source frame list.
    pub fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
        self.cursor = 0;
        self.shuffle();
    }

    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "version": self.version,
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "frame_indices": self.frame_indices,
        })
    }

    pub fn from_json(value: &Value) -> Result<Self, DomainError> {
        let object = value.as_object().ok_or_else(|| {
            err(
                ErrorCode::MalformedRecord,
                "sampler",
                "sampler state must be an object",
            )
        })?;
        let version = object
            .get("version")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                err(
                    ErrorCode::MalformedRecord,
                    "version",
                    "sampler state version is missing",
                )
            })?;
        if version != u64::from(SAMPLER_VERSION) {
            return Err(err(
                ErrorCode::UnsupportedVersion,
                "version",
                format!("sampler state version {version} is unsupported"),
            ));
        }
        let seed = object.get("seed").and_then(Value::as_u64).ok_or_else(|| {
            err(
                ErrorCode::MalformedRecord,
                "seed",
                "sampler seed is missing",
            )
        })?;
        let epoch = object.get("epoch").and_then(Value::as_u64).ok_or_else(|| {
            err(
                ErrorCode::MalformedRecord,
                "epoch",
                "sampler epoch is missing",
            )
        })?;
        let cursor = object
            .get("cursor")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                err(
                    ErrorCode::MalformedRecord,
                    "cursor",
                    "sampler cursor is missing",
                )
            })?;
        let cursor = usize::try_from(cursor).map_err(|_| {
            err(
                ErrorCode::ValueOutOfRange,
                "cursor",
                "sampler cursor exceeds usize",
            )
        })?;
        let indices = object
            .get("frame_indices")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                err(
                    ErrorCode::MalformedRecord,
                    "frame_indices",
                    "sampler indices are missing",
                )
            })?;
        let mut frame_indices = Vec::with_capacity(indices.len());
        for value in indices {
            let index = value.as_u64().ok_or_else(|| {
                err(
                    ErrorCode::MalformedRecord,
                    "frame_indices",
                    "sampler index is not an integer",
                )
            })?;
            frame_indices.push(usize::try_from(index).map_err(|_| {
                err(
                    ErrorCode::ValueOutOfRange,
                    "frame_indices",
                    "sampler index exceeds usize",
                )
            })?);
        }
        if frame_indices.is_empty() || cursor > frame_indices.len() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "cursor",
                "sampler state has an empty order or cursor beyond its end",
            ));
        }
        Ok(Self {
            version: version as u32,
            seed,
            epoch,
            cursor,
            frame_indices,
        })
    }

    fn shuffle(&mut self) {
        // Canonicalize the source order before each epoch so set_epoch(e) and
        // next_epoch() produce the same order from any reconstructed state.
        self.frame_indices.sort_unstable();
        let mut rng = self.seed ^ self.epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for i in (1..self.frame_indices.len()).rev() {
            rng = splitmix64(rng);
            let j = (rng % (i as u64 + 1)) as usize;
            self.frame_indices.swap(i, j);
        }
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Decoded train image returned by [`BoundedDatasetLoader`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedRgbFrame {
    pub frame_index: usize,
    pub image_id: i32,
    pub width: u32,
    pub height: u32,
    pub path: PathBuf,
    pub rgb: Vec<u8>,
}

impl LoadedRgbFrame {
    pub fn downscale_training_rgb(
        &mut self,
        divisor: u32,
        max_additional_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        if divisor == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "divisor",
                "zero RGB divisor",
            ));
        }
        crate::image_probe::ensure_pixel_budget(self.width, self.height)?;
        let width = (self.width / divisor).max(1);
        let height = (self.height / divisor).max(1);
        if self.rgb.len() as u64 != u64::from(self.width) * u64::from(self.height) * 3 {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "rgb",
                "loaded RGB byte count differs from dimensions",
            ));
        }
        if (width, height) == (self.width, self.height) {
            return Ok(());
        }
        let resized = resize_rgb8_down(
            &self.rgb,
            (self.width, self.height),
            (width, height),
            max_additional_bytes,
            cancel,
        )?;
        self.width = width;
        self.height = height;
        self.rgb = resized;
        Ok(())
    }

    /// Owned RGB buffer charge (`capacity`, not `len`).
    pub fn retained_rgb_bytes(&self) -> u64 {
        self.rgb.capacity() as u64
    }

    /// Owned path buffer capacity (`OsString` backing), not display length.
    pub fn retained_path_bytes(&self) -> u64 {
        self.path.capacity() as u64
    }

    /// Owned RGB + path capacities for post-decode live accounting.
    pub fn retained_owned_payload_bytes(&self) -> u64 {
        self.retained_rgb_bytes()
            .saturating_add(self.retained_path_bytes())
    }
}

fn resize_rgb8_down(
    rgb: &[u8],
    source: (u32, u32),
    target: (u32, u32),
    max_additional_bytes: u64,
    cancel: &CancelToken,
) -> Result<Vec<u8>, DomainError> {
    let needed = target.0 as usize * target.1 as usize * 3;
    if needed as u64 > max_additional_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "rgb_bytes",
            "scaled RGB exceeds additional host budget",
        ));
    }
    let mut resized = Vec::new();
    resized.try_reserve_exact(needed).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "rgb_bytes",
            "scaled RGB reserve failed",
        )
    })?;
    if resized.capacity() as u64 > max_additional_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "rgb_bytes",
            "scaled RGB allocation exceeds additional host budget",
        ));
    }
    resized.resize(needed, 0);
    crate::image_mask::cpu_area_resize_u8::<3>(
        rgb,
        source.0,
        source.1,
        target.0,
        target.1,
        &mut resized,
        Some(cancel),
    )?;
    cancel.check()?;
    Ok(resized)
}

/// Immutable indexed decode. Sharing a cached payload does not allocate/copy its
/// pixels or advance a sampler. Pinned payload remains caller-owned if evicted.
#[derive(Clone, Debug)]
pub struct IndexedRgbFrame {
    frame_index: usize,
    bytes: Arc<Vec<u8>>,
    source_rgb8: bool,
}

impl IndexedRgbFrame {
    pub fn frame_index(&self) -> usize {
        self.frame_index
    }
    pub fn rgb(&self) -> &[u8] {
        &self.bytes
    }
    pub fn retained_rgb_bytes(&self) -> u64 {
        self.bytes.capacity() as u64
    }
    /// Verified prepared source decoded natively as RGB8 (not RGB8 obtained by
    /// discarding alpha or converting grayscale/16-bit/float input).
    pub fn is_native_rgb8(&self) -> bool {
        self.source_rgb8
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoaderMetrics {
    pub cache_bytes: u64,
    pub in_flight_bytes: u64,
    pub queue_count: usize,
    pub decode_worker_count: usize,
    pub cache_entries: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

struct CacheItem {
    bytes: Arc<Vec<u8>>,
    source_rgb8: bool,
}

struct LoaderState {
    cache: BTreeMap<usize, CacheItem>,
    lru: VecDeque<usize>,
    cache_bytes: u64,
    in_flight_bytes: u64,
    queue_count: usize,
    pending: BTreeSet<usize>,
    failures: VecDeque<(usize, DomainError)>,
    reported_failures: BTreeSet<usize>,
    cache_hits: u64,
    cache_misses: u64,
    live_workers: usize,
}

impl LoaderState {
    fn new(worker_count: usize) -> Self {
        Self {
            cache: BTreeMap::new(),
            lru: VecDeque::new(),
            cache_bytes: 0,
            in_flight_bytes: 0,
            queue_count: 0,
            pending: BTreeSet::new(),
            failures: VecDeque::new(),
            reported_failures: BTreeSet::new(),
            cache_hits: 0,
            cache_misses: 0,
            live_workers: worker_count,
        }
    }

    fn touch(&mut self, index: usize) {
        self.lru.retain(|candidate| *candidate != index);
        self.lru.push_back(index);
    }

    /// Inspectable typed container backing: occupied BTree/VecDeque entry
    /// shells. Excludes Arc control blocks, RGB payloads (tracked in
    /// `cache_bytes`), and opaque node storage.
    fn container_metadata_bytes(&self) -> Result<u64, DomainError> {
        let mut total = 0u64;
        total = add_meta(
            total,
            btree_map_typed_bytes::<usize, CacheItem>(self.cache.len())?,
        )?;
        total = add_meta(total, deque_typed_bytes::<usize>(self.lru.capacity())?)?;
        total = add_meta(total, btree_set_typed_bytes::<usize>(self.pending.len())?)?;
        total = add_meta(
            total,
            deque_typed_bytes::<(usize, DomainError)>(self.failures.capacity())?,
        )?;
        total = add_meta(
            total,
            btree_set_typed_bytes::<usize>(self.reported_failures.len())?,
        )?;
        Ok(total)
    }
}

fn add_meta(acc: u64, n: u64) -> Result<u64, DomainError> {
    acc.checked_add(n).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "loader_bytes",
            "loader metadata byte overflow",
        )
    })
}

fn btree_map_typed_bytes<K, V>(entries: usize) -> Result<u64, DomainError> {
    (entries as u64)
        .checked_mul(std::mem::size_of::<(K, V)>() as u64)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "loader_bytes",
                "loader BTreeMap typed entry overflow",
            )
        })
}

fn btree_set_typed_bytes<T>(entries: usize) -> Result<u64, DomainError> {
    (entries as u64)
        .checked_mul(std::mem::size_of::<T>() as u64)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "loader_bytes",
                "loader BTreeSet typed entry overflow",
            )
        })
}

fn deque_typed_bytes<T>(capacity: usize) -> Result<u64, DomainError> {
    let elem = std::mem::size_of::<T>() as u64;
    (capacity as u64).checked_mul(elem).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "loader_bytes",
            "loader VecDeque typed capacity overflow",
        )
    })
}

struct Task {
    index: usize,
    reserved_bytes: u64,
}

struct Inner {
    dataset: Arc<ParsedDataset>,
    images: Option<Arc<Vec<FrameContent>>>,
    config: BoundedLoaderConfig,
    /// Pre-admitted typed metadata bound covering future cache/task growth.
    metadata_bound_bytes: u64,
    state: Mutex<LoaderState>,
    changed: Condvar,
    queue: Mutex<VecDeque<Task>>,
    queue_changed: Condvar,
    stopping: AtomicBool,
    cancel: CancelToken,
}

struct MetadataReservationCaps {
    cache_entries: usize,
    pending_cap: usize,
    queue_cap: usize,
    failure_cap: usize,
}

fn metadata_reservation_caps(
    dataset: &ParsedDataset,
    config: &BoundedLoaderConfig,
) -> Result<MetadataReservationCaps, DomainError> {
    let mut min_rgb = u64::MAX;
    for frame in &dataset.frames {
        min_rgb = min_rgb.min(expected_bytes(frame)?);
    }
    let cache_entries = if min_rgb == 0 || min_rgb == u64::MAX {
        1usize
    } else {
        usize::try_from(config.cache_byte_cap / min_rgb)
            .unwrap_or(usize::MAX)
            .saturating_add(1)
            .max(1)
            .min(dataset.frames.len())
    };
    let pending_cap = config
        .prefetch_queue_cap
        .saturating_add(config.worker_count)
        .max(1);
    let failure_cap = dataset.frames.len().max(1);
    Ok(MetadataReservationCaps {
        cache_entries,
        pending_cap,
        queue_cap: config.prefetch_queue_cap.max(1),
        failure_cap,
    })
}

fn max_train_path_capacity(dataset: &ParsedDataset) -> Result<u64, DomainError> {
    let mut max_path = 0u64;
    for frame in &dataset.frames {
        max_path = max_path.max(frame.path.capacity() as u64);
    }
    Ok(max_path)
}

fn metadata_bound_from_caps(
    caps: &MetadataReservationCaps,
    dataset: &ParsedDataset,
    config: &BoundedLoaderConfig,
) -> Result<u64, DomainError> {
    let mut total = 0u64;
    total = add_meta(
        total,
        btree_map_typed_bytes::<usize, CacheItem>(caps.cache_entries)?,
    )?;
    total = add_meta(total, deque_typed_bytes::<usize>(caps.cache_entries)?)?;
    total = add_meta(total, btree_set_typed_bytes::<usize>(caps.pending_cap)?)?;
    total = add_meta(
        total,
        deque_typed_bytes::<(usize, DomainError)>(caps.failure_cap)?,
    )?;
    total = add_meta(total, btree_set_typed_bytes::<usize>(caps.failure_cap)?)?;
    total = add_meta(total, deque_typed_bytes::<Task>(caps.queue_cap)?)?;
    total = add_meta(total, max_train_path_capacity(dataset)?)?;
    total = add_meta(total, std::mem::size_of::<BoundedDatasetLoader>() as u64)?;
    total = add_meta(total, std::mem::size_of::<Inner>() as u64)?;
    total = add_meta(
        total,
        (config.worker_count as u64)
            .checked_mul(std::mem::size_of::<JoinHandle<()>>() as u64)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "loader_bytes",
                    "loader worker handle overflow",
                )
            })?,
    )?;
    Ok(total)
}

/// Host-only bounded RGB8 decoder and packed-byte cache.
pub struct BoundedDatasetLoader {
    inner: Arc<Inner>,
    workers: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for BoundedDatasetLoader {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BoundedDatasetLoader")
            .field("metrics", &self.metrics())
            .finish()
    }
}

impl BoundedDatasetLoader {
    pub fn new(dataset: ParsedDataset, config: BoundedLoaderConfig) -> Result<Self, DomainError> {
        Self::new_budgeted(dataset, config, u64::MAX)
    }

    /// Same as [`Self::new`] with an explicit host metadata budget checked
    /// before queue/set/cache reservations and worker spawn.
    pub fn new_budgeted(
        dataset: ParsedDataset,
        config: BoundedLoaderConfig,
        metadata_budget_bytes: u64,
    ) -> Result<Self, DomainError> {
        Self::new_inner(Arc::new(dataset), None, config, metadata_budget_bytes)
    }

    /// Decode only bytes matching the prepared content identity. The encoded
    /// payload and RGB8 output are both reserved before scheduling a task.
    pub fn new_prepared(
        dataset: PreparedDataset,
        config: BoundedLoaderConfig,
    ) -> Result<Self, DomainError> {
        Self::new_prepared_budgeted(dataset, config, u64::MAX)
    }

    /// Prepared constructor with host metadata preadmission covering future
    /// cache/lru/pending/failure growth (not a live capacity snapshot).
    pub fn new_prepared_budgeted(
        dataset: PreparedDataset,
        config: BoundedLoaderConfig,
        metadata_budget_bytes: u64,
    ) -> Result<Self, DomainError> {
        let (dataset, images) = dataset.into_parts();
        Self::new_inner(dataset, Some(images), config, metadata_budget_bytes)
    }

    /// Inspectable typed metadata bound for constructor reservations and
    /// predecode admission: guaranteed HashMap/HashSet/VecDeque entry shells
    /// for max cache turnover + task/pending caps + one returned path.
    /// Opaque hash bucket slack and allocator control blocks are excluded.
    pub fn constructor_metadata_bound_bytes(
        dataset: &ParsedDataset,
        config: &BoundedLoaderConfig,
    ) -> Result<u64, DomainError> {
        config.validate()?;
        let caps = metadata_reservation_caps(dataset, config)?;
        metadata_bound_from_caps(&caps, dataset, config)
    }

    fn new_inner(
        dataset: Arc<ParsedDataset>,
        images: Option<Arc<Vec<FrameContent>>>,
        config: BoundedLoaderConfig,
        metadata_budget_bytes: u64,
    ) -> Result<Self, DomainError> {
        config.validate()?;
        if dataset.split.train.is_empty() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "train",
                "train split is empty",
            ));
        }
        for &index in &dataset.split.train {
            let frame = dataset.frames.get(index).ok_or_else(|| {
                err(
                    ErrorCode::MalformedRecord,
                    "train",
                    format!("train index {index} is out of range"),
                )
            })?;
            let bytes = expected_bytes(frame)?;
            if bytes > config.cache_byte_cap {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "cache_byte_cap",
                    format!(
                        "train frame {index} needs {bytes} bytes, over cache cap {}",
                        config.cache_byte_cap
                    ),
                ));
            }
            let bytes = decode_reservation(bytes, images.as_ref().map(|images| &images[index]))?;
            if bytes > config.in_flight_decode_byte_cap {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "in_flight_decode_byte_cap",
                    format!(
                        "train frame {index} needs {bytes} bytes, over in-flight cap {}",
                        config.in_flight_decode_byte_cap
                    ),
                ));
            }
        }
        let caps = metadata_reservation_caps(&dataset, &config)?;
        let metadata_bound = metadata_bound_from_caps(&caps, &dataset, &config)?;
        if metadata_bound > metadata_budget_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "loader_bytes",
                format!(
                    "loader metadata bound {metadata_bound} exceeds host remainder {metadata_budget_bytes}"
                ),
            ));
        }
        let mut queue = VecDeque::new();
        queue.try_reserve_exact(caps.queue_cap).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "loader_bytes",
                "loader task queue reservation failed",
            )
        })?;
        if queue.capacity() != caps.queue_cap {
            return Err(err(
                ErrorCode::AllocationFailed,
                "loader_bytes",
                format!(
                    "loader task queue capacity {} differs from admitted {}",
                    queue.capacity(),
                    caps.queue_cap
                ),
            ));
        }
        let mut state = LoaderState::new(config.worker_count);
        state
            .lru
            .try_reserve_exact(caps.cache_entries)
            .map_err(|_| {
                err(
                    ErrorCode::AllocationFailed,
                    "loader_bytes",
                    "loader lru reservation failed",
                )
            })?;
        state
            .failures
            .try_reserve_exact(caps.failure_cap)
            .map_err(|_| {
                err(
                    ErrorCode::AllocationFailed,
                    "loader_bytes",
                    "loader failure deque reservation failed",
                )
            })?;
        if state.lru.capacity() != caps.cache_entries {
            return Err(err(
                ErrorCode::AllocationFailed,
                "loader_bytes",
                format!(
                    "loader lru capacity {} differs from admitted {}",
                    state.lru.capacity(),
                    caps.cache_entries
                ),
            ));
        }
        if state.failures.capacity() != caps.failure_cap {
            return Err(err(
                ErrorCode::AllocationFailed,
                "loader_bytes",
                format!(
                    "loader failure deque capacity {} differs from admitted {}",
                    state.failures.capacity(),
                    caps.failure_cap
                ),
            ));
        }
        let inner = Arc::new(Inner {
            dataset,
            images,
            config: config.clone(),
            metadata_bound_bytes: metadata_bound,
            state: Mutex::new(state),
            changed: Condvar::new(),
            queue: Mutex::new(queue),
            queue_changed: Condvar::new(),
            stopping: AtomicBool::new(false),
            cancel: CancelToken::new(),
        });
        let mut workers = Vec::new();
        workers
            .try_reserve_exact(config.worker_count)
            .map_err(|_| {
                err(
                    ErrorCode::AllocationFailed,
                    "loader_bytes",
                    "loader worker handle reservation failed",
                )
            })?;
        if workers.capacity() != config.worker_count {
            return Err(err(
                ErrorCode::AllocationFailed,
                "loader_bytes",
                format!(
                    "loader worker capacity {} differs from admitted {}",
                    workers.capacity(),
                    config.worker_count
                ),
            ));
        }
        for _ in 0..config.worker_count {
            let worker_inner = Arc::clone(&inner);
            workers.push(thread::spawn(move || worker_loop(worker_inner)));
        }
        Ok(Self { inner, workers })
    }

    pub fn from_dataset(
        dataset: ParsedDataset,
        config: BoundedLoaderConfig,
    ) -> Result<Self, DomainError> {
        Self::new(dataset, config)
    }

    pub fn dataset(&self) -> &ParsedDataset {
        &self.inner.dataset
    }

    pub fn new_sampler(&self) -> Result<SamplerState, DomainError> {
        SamplerState::from_dataset(&self.inner.dataset, self.inner.config.seed)
    }

    pub fn cancel_token(&self) -> CancelToken {
        self.inner.cancel.clone()
    }

    pub fn metrics(&self) -> LoaderMetrics {
        let state = lock_state(&self.inner.state);
        LoaderMetrics {
            cache_bytes: state.cache_bytes,
            in_flight_bytes: state.in_flight_bytes,
            queue_count: state.queue_count,
            decode_worker_count: state.live_workers,
            cache_entries: state.cache.len(),
            cache_hits: state.cache_hits,
            cache_misses: state.cache_misses,
        }
    }

    /// Conservative simultaneously live cache + decoding + one pinned indexed
    /// payload, plus the constructor-preadmitted metadata bound (future growth).
    /// Worker stacks, allocator/hash control overhead, opaque bucket slack, and
    /// Arc control blocks remain outside this ledger.
    pub fn indexed_payload_bound_bytes(&self) -> Result<u64, DomainError> {
        let rgb = self
            .inner
            .config
            .cache_byte_cap
            .checked_mul(2)
            .and_then(|n| n.checked_add(self.inner.config.in_flight_decode_byte_cap))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "loader_bytes",
                    "indexed loader payload bound overflow",
                )
            })?;
        rgb.checked_add(self.inner.metadata_bound_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "loader_bytes",
                    "indexed loader payload+metadata bound overflow",
                )
            })
    }

    /// Pre-decode metadata bound fixed at construction (covers cache turnover).
    pub fn predecode_metadata_bound_bytes(&self) -> Result<u64, DomainError> {
        Ok(self.inner.metadata_bound_bytes)
    }

    /// Live inspectable container + task-queue typed capacities (guaranteed
    /// entry shells via `capacity()`, not opaque bucket slack).
    pub fn live_container_metadata_bytes(&self) -> Result<u64, DomainError> {
        let queue = lock_queue(&self.inner.queue);
        let state = lock_state(&self.inner.state);
        let mut total = state.container_metadata_bytes()?;
        total = add_meta(total, deque_typed_bytes::<Task>(queue.capacity())?)?;
        Ok(total)
    }

    /// Retained packed cache capacity after exclusive synchronous decode, plus
    /// the constructor metadata bound (reserved containers stay live).
    ///
    /// Requires no queued, pending, or in-flight decode work. Exclusive
    /// schedulers can use synchronous reads or wait for queued prefetch
    /// before calling. This snapshots the loader ledger under its mutex.
    /// It rejects while decode work is outstanding.
    pub fn quiescent_retained_payload_bytes(&self) -> Result<u64, DomainError> {
        let state = lock_state(&self.inner.state);
        if state.queue_count != 0 || state.in_flight_bytes != 0 || !state.pending.is_empty() {
            return Err(err(
                ErrorCode::InvalidState,
                "loader_bytes",
                format!(
                    "loader not quiescent for post-decode accounting (queue={}, in_flight={}, pending={})",
                    state.queue_count,
                    state.in_flight_bytes,
                    state.pending.len()
                ),
            ));
        }
        state
            .cache_bytes
            .checked_add(self.inner.metadata_bound_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "loader_bytes",
                    "quiescent loader cache+metadata overflow",
                )
            })
    }

    /// Drop unpinned packed cache down to `retained_cache_bytes` while the loader
    /// is quiescent. Returns the sum of released RGB capacities. Constructor
    /// metadata and deque backing stay charged; pinned entries are skipped and
    /// never credited.
    pub fn trim_quiescent_cache_to_retained_payload(
        &self,
        retained_cache_bytes: u64,
        cancel: Option<&CancelToken>,
    ) -> Result<u64, DomainError> {
        canceled(cancel)?;
        let mut state = lock_state(&self.inner.state);
        if state.queue_count != 0 || state.in_flight_bytes != 0 || !state.pending.is_empty() {
            return Err(err(
                ErrorCode::InvalidState,
                "loader_bytes",
                format!(
                    "loader not quiescent for cache trim (queue={}, in_flight={}, pending={})",
                    state.queue_count,
                    state.in_flight_bytes,
                    state.pending.len()
                ),
            ));
        }
        if state.cache_bytes <= retained_cache_bytes {
            return Ok(0);
        }
        let mut released = 0u64;
        let mut pinned_skipped = 0u64;
        let scan_budget = state.lru.len();
        for _ in 0..scan_budget {
            canceled(cancel)?;
            if state.cache_bytes <= retained_cache_bytes {
                break;
            }
            let Some(oldest) = state.lru.pop_front() else {
                break;
            };
            let entry = state.cache.get(&oldest).map(|item| {
                (
                    item.bytes.capacity() as u64,
                    Arc::strong_count(&item.bytes) > 1,
                )
            });
            let Some((capacity, pinned)) = entry else {
                continue;
            };
            if pinned {
                state.lru.push_back(oldest);
                pinned_skipped = pinned_skipped.checked_add(capacity).ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "loader_bytes",
                        "pinned cache-byte overflow",
                    )
                })?;
                continue;
            }
            let remaining = state.cache_bytes.checked_sub(capacity).ok_or_else(|| {
                err(
                    ErrorCode::InvalidState,
                    "loader_bytes",
                    "cache trim accounting underflow",
                )
            })?;
            let next_released = released.checked_add(capacity).ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "loader_bytes",
                    "trim released-byte overflow",
                )
            })?;
            drop(state.cache.remove(&oldest));
            state.cache_bytes = remaining;
            released = next_released;
        }
        if state.cache_bytes > retained_cache_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "loader_bytes",
                format!(
                    "quiescent cache trim refused: cache_bytes={} target={retained_cache_bytes} \
                     released={released} pinned_skipped={pinned_skipped}",
                    state.cache_bytes
                ),
            ));
        }
        Ok(released)
    }

    /// Read by dataset index without touching a training sampler. The supplied
    /// limit covers the returned/pinned RGB allocation only; concurrent cache and
    /// decode storage is bounded separately by indexed_payload_bound_bytes().
    pub fn read_indexed(
        &self,
        index: usize,
        max_rgb_bytes: u64,
        cancel: Option<&CancelToken>,
    ) -> Result<IndexedRgbFrame, DomainError> {
        canceled(cancel)?;
        let meta = self.inner.dataset.frames.get(index).ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "frame_index",
                "indexed frame is out of range",
            )
        })?;
        if meta.width == 0 || meta.height == 0 || expected_bytes(meta)? > max_rgb_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "rgb_bytes",
                "indexed RGB frame exceeds return budget",
            ));
        }
        let reservation = decode_reservation(
            expected_bytes(meta)?,
            self.inner.images.as_ref().map(|images| &images[index]),
        )?;
        if reservation > self.inner.config.in_flight_decode_byte_cap {
            return Err(err(
                ErrorCode::AllocationFailed,
                "decode_bytes",
                "single indexed decode exceeds in-flight limit",
            ));
        }
        let out = self.get_shared(index, cancel)?;
        if out.retained_rgb_bytes() > max_rgb_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "rgb_bytes",
                "actual indexed RGB capacity exceeds return budget",
            ));
        }
        canceled(cancel)?;
        Ok(out)
    }

    /// Queue up to `count` upcoming sampler indices. Cursor is unchanged;
    /// successful delivery through [`Self::next`] advances it.
    pub fn prefetch(
        &self,
        sampler: &SamplerState,
        count: usize,
        cancel: Option<&CancelToken>,
    ) -> Result<usize, DomainError> {
        canceled(cancel)?;
        let mut accepted = 0;
        for offset in 0..count {
            canceled(cancel)?;
            let Some(&index) =
                sampler
                    .frame_indices
                    .get(sampler.cursor.checked_add(offset).ok_or_else(|| {
                        err(
                            ErrorCode::ValueOutOfRange,
                            "cursor",
                            "sampler cursor overflow",
                        )
                    })?)
            else {
                break;
            };
            match self.schedule(index, true, cancel) {
                Ok(true) => accepted += 1,
                Ok(false) => {}
                Err(error) => {
                    if accepted > 0 && is_backpressure(&error) {
                        break;
                    }
                    return Err(error);
                }
            }
        }
        Ok(accepted)
    }

    /// Wait until all queued and in-flight decode work is accounted as done.
    pub fn drain_prefetch(&self, cancel: Option<&CancelToken>) -> Result<(), DomainError> {
        loop {
            canceled(cancel)?;
            let mut state = lock_state(&self.inner.state);
            if state.queue_count == 0 && state.in_flight_bytes == 0 {
                while let Some((_, error)) = state.failures.pop_front() {
                    // A loader-wide shutdown intentionally cancels queued and
                    // in-flight work; draining that work is successful once
                    // accounting reaches zero. Preserve real decode errors.
                    if error.code() == ErrorCode::Canceled && self.inner.cancel.is_cancelled() {
                        continue;
                    }
                    return Err(error);
                }
                return Ok(());
            }
            state = wait_state(&self.inner.changed, state);
            drop(state);
        }
    }

    /// Wait for decode reservations to settle without consuming errors.
    /// Prefetched errors are delivered when their index is requested.
    pub fn wait_prefetch_idle(&self, cancel: Option<&CancelToken>) -> Result<(), DomainError> {
        let mut state = lock_state(&self.inner.state);
        loop {
            canceled(cancel)?;
            if state.queue_count == 0 && state.in_flight_bytes == 0 {
                return Ok(());
            }
            state = wait_state_timeout(&self.inner.changed, state);
        }
    }

    /// Rebuild queued work from a sampler state after draining old work.
    pub fn rebuild_prefetch(
        &self,
        sampler: &SamplerState,
        count: usize,
        cancel: Option<&CancelToken>,
    ) -> Result<usize, DomainError> {
        self.drain_prefetch(cancel)?;
        self.prefetch(sampler, count, cancel)
    }

    pub fn next(
        &self,
        sampler: &mut SamplerState,
        cancel: Option<&CancelToken>,
    ) -> Result<LoadedRgbFrame, DomainError> {
        canceled(cancel)?;
        let index = sampler.peek().ok_or_else(|| {
            err(
                ErrorCode::InvalidState,
                "cursor",
                "sampler epoch is exhausted",
            )
        })?;
        let frame = self.get(index, cancel)?;
        sampler.advance();
        Ok(frame)
    }

    pub fn next_batch(
        &self,
        sampler: &mut SamplerState,
        batch_size: usize,
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<LoadedRgbFrame>, DomainError> {
        if batch_size == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "batch_size",
                "must be greater than zero",
            ));
        }
        let mut batch = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            canceled(cancel)?;
            if sampler.peek().is_none() {
                break;
            }
            batch.push(self.next(sampler, cancel)?);
        }
        if batch.is_empty() {
            return Err(err(
                ErrorCode::InvalidState,
                "cursor",
                "sampler epoch is exhausted",
            ));
        }
        Ok(batch)
    }

    /// Retry a failed decode once the source has been repaired.
    pub fn retry_failed(&self, index: usize) -> Result<bool, DomainError> {
        let mut state = lock_state(&self.inner.state);
        let before = state.failures.len();
        state.failures.retain(|(candidate, _)| *candidate != index);
        let reported = state.reported_failures.remove(&index);
        Ok(reported || before != state.failures.len())
    }

    fn schedule(
        &self,
        index: usize,
        speculative: bool,
        cancel: Option<&CancelToken>,
    ) -> Result<bool, DomainError> {
        canceled(cancel)?;
        let frame = self.inner.dataset.frames.get(index).ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "frame_index",
                format!("frame index {index} is out of range"),
            )
        })?;
        let rgb_bytes = expected_bytes(frame)?;
        if rgb_bytes > self.inner.config.cache_byte_cap {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "cache_byte_cap",
                "indexed frame exceeds cache capacity",
            ));
        }
        let bytes = decode_reservation(
            rgb_bytes,
            self.inner.images.as_ref().map(|images| &images[index]),
        )?;
        let mut state = lock_state(&self.inner.state);
        if state.cache.contains_key(&index)
            || state.pending.contains(&index)
            || (speculative && state.failures.iter().any(|(failed, _)| *failed == index))
        {
            return Ok(false);
        }
        if state.queue_count >= self.inner.config.prefetch_queue_cap {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "prefetch_queue_cap",
                "prefetch queue is full",
            ));
        }
        if state.in_flight_bytes.saturating_add(bytes) > self.inner.config.in_flight_decode_byte_cap
        {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "in_flight_decode_byte_cap",
                "in-flight decode byte cap exceeded",
            ));
        }
        let task = Task {
            index,
            reserved_bytes: bytes,
        };
        state.queue_count += 1;
        state.in_flight_bytes += bytes;
        state.pending.insert(index);
        drop(state);
        if self.inner.stopping.load(Ordering::Acquire) {
            self.release_failed_task(&task);
            return Err(err(
                ErrorCode::InvalidState,
                "loader",
                "loader is shutting down",
            ));
        }
        {
            let mut queue = lock_state(&self.inner.queue);
            if queue.len() >= self.inner.config.prefetch_queue_cap {
                drop(queue);
                self.release_failed_task(&task);
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "prefetch_queue_cap",
                    "prefetch queue is full",
                ));
            }
            queue.push_back(task);
        }
        self.inner.queue_changed.notify_one();
        Ok(true)
    }

    fn release_failed_task(&self, task: &Task) {
        let mut state = lock_state(&self.inner.state);
        state.queue_count = state.queue_count.saturating_sub(1);
        state.in_flight_bytes = state.in_flight_bytes.saturating_sub(task.reserved_bytes);
        state.pending.remove(&task.index);
        self.inner.changed.notify_all();
    }

    fn get(
        &self,
        index: usize,
        cancel: Option<&CancelToken>,
    ) -> Result<LoadedRgbFrame, DomainError> {
        let shared = self.get_shared(index, cancel)?;
        let mut rgb = Vec::new();
        rgb.try_reserve_exact(shared.rgb().len()).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "rgb_bytes",
                "owned RGB copy reserve failed",
            )
        })?;
        for chunk in shared.rgb().chunks(64 * 1024) {
            canceled(cancel)?;
            rgb.extend_from_slice(chunk);
        }
        canceled(cancel)?;
        make_frame(&self.inner.dataset.frames[index], index, rgb)
    }

    fn get_shared(
        &self,
        index: usize,
        cancel: Option<&CancelToken>,
    ) -> Result<IndexedRgbFrame, DomainError> {
        if self.inner.dataset.frames.get(index).is_none() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "frame_index",
                format!("frame index {index} is out of range"),
            ));
        }
        loop {
            canceled(cancel)?;
            self.inner.cancel.check()?;
            {
                let mut state = lock_state(&self.inner.state);
                if let Some(item) = state.cache.get(&index) {
                    let bytes = Arc::clone(&item.bytes);
                    let source_rgb8 = item.source_rgb8;
                    state.touch(index);
                    state.cache_hits += 1;
                    return Ok(IndexedRgbFrame {
                        frame_index: index,
                        bytes,
                        source_rgb8,
                    });
                }
                if let Some(position) = state
                    .failures
                    .iter()
                    .position(|(candidate, _)| *candidate == index)
                {
                    let (_, error) = state.failures.remove(position).expect("failure position");
                    state.reported_failures.insert(index);
                    return Err(error);
                }
                state.cache_misses += 1;
                if state.live_workers == 0 && !state.pending.contains(&index) {
                    return Err(err(
                        ErrorCode::Internal,
                        "worker",
                        "all decode workers stopped",
                    ));
                }
            }
            match self.schedule(index, false, cancel) {
                Ok(_) => {}
                Err(error) if is_backpressure(&error) => {}
                Err(error) => return Err(error),
            }
            let state = lock_state(&self.inner.state);
            drop(wait_state_timeout(&self.inner.changed, state));
        }
    }
}

impl Drop for BoundedDatasetLoader {
    fn drop(&mut self) {
        self.inner.stopping.store(true, Ordering::Release);
        self.inner
            .cancel
            .request(spirula_core::CancelReason::Shutdown);
        self.inner.queue_changed.notify_all();
        self.inner.changed.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
        let mut state = lock_state(&self.inner.state);
        state.cache.clear();
        state.lru.clear();
        state.cache_bytes = 0;
        state.in_flight_bytes = 0;
        state.queue_count = 0;
        state.pending.clear();
        self.inner.changed.notify_all();
    }
}

fn worker_loop(inner: Arc<Inner>) {
    loop {
        let task = loop {
            if inner.stopping.load(Ordering::Acquire) || inner.cancel.is_cancelled() {
                break None;
            }
            let mut queue = lock_state(&inner.queue);
            if let Some(task) = queue.pop_front() {
                break Some(task);
            }
            queue = inner
                .queue_changed
                .wait_timeout(queue, STATE_WAIT)
                .map(|(queue, _)| queue)
                .unwrap_or_else(|poisoned| poisoned.into_inner().0);
            drop(queue);
        };
        let Some(task) = task else { break };
        {
            let mut state = lock_state(&inner.state);
            state.queue_count = state.queue_count.saturating_sub(1);
            inner.changed.notify_all();
        }
        if inner.stopping.load(Ordering::Acquire) || inner.cancel.is_cancelled() {
            finish_task(&inner, task, None::<DomainError>);
            continue;
        }
        let frame = match inner.dataset.frames.get(task.index) {
            Some(frame) => frame,
            None => {
                finish_task(
                    &inner,
                    task,
                    Some(err(
                        ErrorCode::ValueOutOfRange,
                        "frame_index",
                        "frame index is out of range",
                    )),
                );
                continue;
            }
        };
        let result = catch_unwind(AssertUnwindSafe(|| {
            if let Some(images) = &inner.images {
                let content = &images[task.index];
                let bytes = verified_image_bytes(&frame.path, content, &inner.cancel)?;
                let hint = frame
                    .path
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(str::to_ascii_lowercase);
                // Check the verified header against the reserved dimensions
                // before the decoder allocates a destination for other sizes.
                let size =
                    crate::image_probe::probe_image_size_bytes_hinted(&bytes, hint.as_deref())?;
                let target = (frame.width, frame.height);
                let valid_size = match content.transform {
                    FrameImageTransform::None => size == target,
                    FrameImageTransform::ExifApply(turns) => {
                        oriented_size(size.0, size.1, turns) == target
                    }
                    FrameImageTransform::FixedResize {
                        source_width,
                        source_height,
                    } => size == (source_width, source_height),
                };
                if !valid_size {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "image",
                        "prepared image header differs from reserved frame dimensions",
                    ));
                }
                inner.cancel.check()?;
                let decoded =
                    crate::image_probe::decode_rgb8_bytes_hinted_source(&bytes, hint.as_deref())?;
                inner.cancel.check()?;
                if !decoded.3 {
                    let (field, message) = match content.transform {
                        FrameImageTransform::ExifApply(_) => (
                            "exif_orientation",
                            "EXIF apply requires a native RGB8 decode",
                        ),
                        FrameImageTransform::FixedResize { .. } => (
                            "image_type",
                            "fixed resolution requires a native RGB8 decode",
                        ),
                        FrameImageTransform::None => return Ok(decoded),
                    };
                    return Err(err(ErrorCode::MalformedRecord, field, message));
                }
                drop(bytes);
                let turns = match content.transform {
                    FrameImageTransform::None | FrameImageTransform::ExifApply(0) => {
                        return Ok(decoded);
                    }
                    FrameImageTransform::FixedResize { .. } if size == target => {
                        return Ok(decoded);
                    }
                    FrameImageTransform::FixedResize { .. } => {
                        let resized = resize_rgb8_down(
                            &decoded.2,
                            size,
                            target,
                            expected_bytes(frame)?,
                            &inner.cancel,
                        )?;
                        return Ok((target.0, target.1, resized, decoded.3));
                    }
                    FrameImageTransform::ExifApply(turns) => turns,
                };
                let (width, height, rgb, source_rgb8) = decoded;
                let mut turned = Vec::new();
                turned.try_reserve_exact(rgb.len()).map_err(|_| {
                    err(
                        ErrorCode::AllocationFailed,
                        "in_flight_decode_byte_cap",
                        "cannot allocate EXIF rotation scratch",
                    )
                })?;
                turned.resize(rgb.len(), 0);
                let (width, height) = orient_pixels_cancelable(
                    &rgb,
                    width,
                    height,
                    3,
                    ExifTransform {
                        turns_cw: turns,
                        mirror: false,
                    },
                    &mut turned,
                    Some(&inner.cancel),
                )?;
                Ok((width, height, turned, source_rgb8))
            } else {
                decode_rgb8(&frame.path).map(|(w, h, rgb)| (w, h, rgb, false))
            }
        }));
        let result = match result {
            Ok(result) => result,
            Err(_) => Err(err(ErrorCode::Internal, "decode", "image decoder panicked")),
        };
        if inner.cancel.is_cancelled() || inner.stopping.load(Ordering::Acquire) {
            finish_task(
                &inner,
                task,
                Some(
                    inner
                        .cancel
                        .check()
                        .err()
                        .unwrap_or_else(|| err(ErrorCode::Canceled, "cancel", "loader stopped")),
                ),
            );
            continue;
        }
        match result {
            Ok((width, height, rgb, source_rgb8)) => {
                let expected = expected_bytes(frame).unwrap_or(0);
                if width != frame.width || height != frame.height || rgb.len() as u64 != expected {
                    finish_task(
                        &inner,
                        task,
                        Some(err(
                            ErrorCode::MalformedRecord,
                            "image",
                            "decoded RGB8 size differs from frame metadata",
                        )),
                    );
                } else {
                    finish_task(&inner, task, Some(Decoded { rgb, source_rgb8 }));
                }
            }
            Err(error) => finish_task(&inner, task, Some(error)),
        }
    }
    let drained = {
        let mut queue = lock_state(&inner.queue);
        queue.drain(..).collect::<Vec<_>>()
    };
    if !drained.is_empty() {
        let mut state = lock_state(&inner.state);
        state.queue_count = state.queue_count.saturating_sub(drained.len());
        inner.changed.notify_all();
    }
    for task in drained {
        finish_task(&inner, task, None::<DomainError>);
    }
    let mut state = lock_state(&inner.state);
    state.live_workers = state.live_workers.saturating_sub(1);
    inner.changed.notify_all();
}

#[derive(Debug)]
struct Decoded {
    rgb: Vec<u8>,
    source_rgb8: bool,
}

fn finish_task(inner: &Arc<Inner>, task: Task, result: Option<impl IntoTaskResult>) {
    let result = result.map(IntoTaskResult::into_result);
    let mut state = lock_state(&inner.state);
    state.in_flight_bytes = state.in_flight_bytes.saturating_sub(task.reserved_bytes);
    state.pending.remove(&task.index);
    match result {
        Some(Ok(decoded)) => {
            let bytes = decoded.rgb.capacity() as u64;
            if bytes <= inner.config.cache_byte_cap {
                while state.cache_bytes.saturating_add(bytes) > inner.config.cache_byte_cap {
                    let Some(oldest) = state.lru.pop_front() else {
                        break;
                    };
                    if let Some(old) = state.cache.remove(&oldest) {
                        state.cache_bytes = state
                            .cache_bytes
                            .saturating_sub(old.bytes.capacity() as u64);
                    }
                }
                let bytes = Arc::new(decoded.rgb);
                state.cache_bytes += bytes.capacity() as u64;
                state.cache.insert(
                    task.index,
                    CacheItem {
                        bytes,
                        source_rgb8: decoded.source_rgb8,
                    },
                );
                state.touch(task.index);
            } else {
                state.failures.push_back((
                    task.index,
                    err(
                        ErrorCode::ValueOutOfRange,
                        "cache_byte_cap",
                        "decoded frame exceeds cache cap",
                    ),
                ));
            }
        }
        Some(Err(error)) => state.failures.push_back((task.index, error)),
        None => {}
    }
    inner.changed.notify_all();
}

trait IntoTaskResult {
    fn into_result(self) -> Result<Decoded, DomainError>;
}

impl IntoTaskResult for Decoded {
    fn into_result(self) -> Result<Decoded, DomainError> {
        Ok(self)
    }
}

impl IntoTaskResult for DomainError {
    fn into_result(self) -> Result<Decoded, DomainError> {
        Err(self)
    }
}

fn is_backpressure(error: &DomainError) -> bool {
    matches!(
        error.context_value(ContextKey::Field),
        Some("prefetch_queue_cap") | Some("in_flight_decode_byte_cap")
    )
}

fn decode_reservation(rgb_bytes: u64, content: Option<&FrameContent>) -> Result<u64, DomainError> {
    let (source_bytes, extra_bytes) = match content.map(|item| item.transform) {
        Some(FrameImageTransform::FixedResize {
            source_width,
            source_height,
        }) => {
            let source_bytes = u64::from(source_width) * u64::from(source_height) * 3;
            (
                source_bytes,
                if source_bytes == rgb_bytes {
                    0
                } else {
                    rgb_bytes
                },
            )
        }
        Some(FrameImageTransform::ExifApply(turns)) if turns != 0 => (rgb_bytes, rgb_bytes),
        _ => (rgb_bytes, 0),
    };
    source_bytes
        .max(if content.is_some() { 64 * 1024 } else { 0 })
        .checked_add(content.map_or(0, |content| content.encoded_len))
        .and_then(|bytes| bytes.checked_add(extra_bytes))
        .ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "in_flight_decode_byte_cap",
                "decode reservation overflow",
            )
        })
}

fn expected_bytes(frame: &LoadedFrame) -> Result<u64, DomainError> {
    u64::from(frame.width)
        .checked_mul(u64::from(frame.height))
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "image_size",
                "RGB8 byte count overflow",
            )
        })
}

fn make_frame(
    frame: &LoadedFrame,
    index: usize,
    rgb: Vec<u8>,
) -> Result<LoadedRgbFrame, DomainError> {
    Ok(LoadedRgbFrame {
        frame_index: index,
        image_id: frame.image_id,
        width: frame.width,
        height: frame.height,
        path: frame.path.clone(),
        rgb,
    })
}

fn lock_state<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn lock_queue(mutex: &Mutex<VecDeque<Task>>) -> MutexGuard<'_, VecDeque<Task>> {
    lock_state(mutex)
}

fn wait_state<'a>(
    condvar: &'a Condvar,
    state: MutexGuard<'a, LoaderState>,
) -> MutexGuard<'a, LoaderState> {
    condvar
        .wait_timeout(state, STATE_WAIT)
        .map(|(state, _)| state)
        .unwrap_or_else(|poisoned| poisoned.into_inner().0)
}

fn wait_state_timeout<'a>(
    condvar: &'a Condvar,
    state: MutexGuard<'a, LoaderState>,
) -> MutexGuard<'a, LoaderState> {
    wait_state(condvar, state)
}

#[cfg(test)]
mod quiescent_unit_tests {
    use super::*;
    use crate::colmap::ColmapLoadConfig;
    use crate::load_colmap_dataset;
    use std::path::PathBuf;

    fn tiny_loader() -> BoundedDatasetLoader {
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let ds = load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap();
        BoundedDatasetLoader::new(
            ds,
            BoundedLoaderConfig {
                worker_count: 1,
                ..Default::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn constructor_metadata_bound_exact_and_minus_one() {
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let ds = load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap();
        let cfg = BoundedLoaderConfig {
            worker_count: 1,
            prefetch_queue_cap: 1,
            ..Default::default()
        };
        let bound = BoundedDatasetLoader::constructor_metadata_bound_bytes(&ds, &cfg).unwrap();
        assert!(bound > 0);
        BoundedDatasetLoader::new_budgeted(ds.clone(), cfg.clone(), bound).unwrap();
        let err = BoundedDatasetLoader::new_budgeted(ds, cfg, bound - 1).unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert_eq!(err.context_value(ContextKey::Field), Some("loader_bytes"));
        assert!(err.message().contains("loader metadata bound"));
    }

    #[test]
    fn quiescent_query_rejects_pending_queue_or_in_flight() {
        let loader = tiny_loader();
        let empty = loader.quiescent_retained_payload_bytes().unwrap();
        assert_eq!(empty, loader.inner.metadata_bound_bytes);
        {
            let mut state = lock_state(&loader.inner.state);
            state.pending.insert(0);
            state.in_flight_bytes = 64;
        }
        let err = loader.quiescent_retained_payload_bytes().unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidState);
        {
            let mut state = lock_state(&loader.inner.state);
            state.pending.clear();
            state.in_flight_bytes = 0;
            state.queue_count = 2;
        }
        assert_eq!(
            loader
                .quiescent_retained_payload_bytes()
                .unwrap_err()
                .code(),
            ErrorCode::InvalidState
        );
        {
            let mut state = lock_state(&loader.inner.state);
            state.queue_count = 0;
        }
        assert_eq!(
            loader.quiescent_retained_payload_bytes().unwrap(),
            loader.inner.metadata_bound_bytes
        );
    }

    fn two_frame_loader() -> (BoundedDatasetLoader, SamplerState) {
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let mut ds = load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap();
        let mut second = ds.frames[0].clone();
        second.image_id = 2;
        ds.frames.push(second);
        ds.split.train = vec![0, 1];
        let frame_bytes = (ds.frames[0].width * ds.frames[0].height * 3) as u64;
        let loader = BoundedDatasetLoader::new(
            ds,
            BoundedLoaderConfig {
                cache_byte_cap: frame_bytes.saturating_mul(2),
                in_flight_decode_byte_cap: frame_bytes.saturating_mul(4),
                prefetch_queue_cap: 2,
                worker_count: 1,
                seed: 0,
            },
        )
        .unwrap();
        let sampler = loader.new_sampler().unwrap();
        (loader, sampler)
    }

    #[test]
    fn prefetch_idle_preserves_error_until_consumption() {
        let (loader, mut sampler) = two_frame_loader();
        let next = sampler.peek().unwrap();
        let failure = err(
            ErrorCode::IntegrityMismatch,
            "frame",
            "prefetched decode failed",
        );
        lock_state(&loader.inner.state)
            .failures
            .push_back((next, failure));
        let cancel = CancelToken::new();
        cancel.request(spirula_core::CancelReason::User);
        assert_eq!(
            loader.wait_prefetch_idle(Some(&cancel)).unwrap_err().code(),
            ErrorCode::Canceled
        );
        loader.wait_prefetch_idle(None).unwrap();
        assert_eq!(loader.prefetch(&sampler, 1, None).unwrap(), 0);
        assert_eq!(
            loader.next(&mut sampler, None).unwrap_err().code(),
            ErrorCode::IntegrityMismatch
        );
        assert_eq!(sampler.peek(), Some(next));
        assert!(loader.retry_failed(next).unwrap());
        assert_eq!(loader.next(&mut sampler, None).unwrap().frame_index, next);
    }

    #[test]
    fn trim_quiescent_cache_releases_exact_unpinned_capacity() {
        let (loader, mut sampler) = two_frame_loader();
        let first = loader.next(&mut sampler, None).unwrap();
        let b0 = loader.metrics().cache_bytes;
        assert!(b0 > 0);
        let _second = loader.next(&mut sampler, None).unwrap();
        let before = loader.metrics().cache_bytes;
        assert!(before > b0);
        let released = loader
            .trim_quiescent_cache_to_retained_payload(b0, None)
            .unwrap();
        assert_eq!(released, before - b0);
        assert_eq!(loader.metrics().cache_bytes, b0);
        assert_eq!(
            first.rgb.len(),
            first.width as usize * first.height as usize * 3
        );
        assert_eq!(sampler.cursor, 2);
    }

    #[test]
    fn trim_quiescent_cache_rejects_busy_and_cancel() {
        let loader = tiny_loader();
        {
            let mut state = lock_state(&loader.inner.state);
            state.queue_count = 1;
        }
        assert_eq!(
            loader
                .trim_quiescent_cache_to_retained_payload(0, None)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidState
        );
        {
            let mut state = lock_state(&loader.inner.state);
            state.queue_count = 0;
        }
        let cancel = CancelToken::new();
        cancel.request(spirula_core::CancelReason::User);
        assert_eq!(
            loader
                .trim_quiescent_cache_to_retained_payload(0, Some(&cancel))
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );
    }

    #[test]
    fn trim_quiescent_cache_never_credits_pinned_entries() {
        let loader = tiny_loader();
        let mut sampler = loader.new_sampler().unwrap();
        let _ = loader.next(&mut sampler, None).unwrap();
        let before = loader.metrics().cache_bytes;
        let pinned = loader.read_indexed(0, before, None).unwrap();
        let pinned_bytes = pinned.retained_rgb_bytes();
        let err = loader
            .trim_quiescent_cache_to_retained_payload(0, None)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert!(err.message().contains("pinned_skipped"));
        assert!(err.message().contains(&pinned_bytes.to_string()));
        assert_eq!(loader.metrics().cache_bytes, before);
        drop(pinned);
        let released = loader
            .trim_quiescent_cache_to_retained_payload(0, None)
            .unwrap();
        assert_eq!(released, before);
        assert_eq!(loader.metrics().cache_bytes, 0);
    }
}
