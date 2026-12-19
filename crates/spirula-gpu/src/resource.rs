//! P2-F03: narrow buffer/texture handles, staging upload/readback, byte budget.
//!
//! Not a general wgpu mirror. Labels, sizes, usages, and ranges are checked in
//! Rust before any wgpu call.

mod raster_ledger;
use crate::diagnostics::raster_window::event as trace;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use spirula_core::{AccountedBytesTracker, ContextKey, DomainError, ErrorCode, UserAction};

use crate::context::{ContextGeneration, ContextId, ContextStatus, GpuContext};

/// wgpu copy row pitch alignment (bytes).
pub const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;

/// wgpu `COPY_BUFFER_ALIGNMENT` for buffer↔buffer copy offset/size and
/// mapped-at-creation staging sizes (bytes).
pub const COPY_BUFFER_ALIGNMENT: u64 = 4;

/// Counter source for scoped GPU resource accounting (not device-wide VRAM).
pub const RESOURCE_ACCOUNT_SOURCE: &str = "accounted_scoped:gpu_context_resources";

/// Read-only snapshot of pre-submit pending queues (immutable copy for tests/diagnose).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingResourceCounts {
    pub commands: usize,
    pub stagings: usize,
    pub buffers: usize,
    pub textures: usize,
    pub current_bytes: u64,
}

/// One encoded GPU command with optional staging ownership.
///
/// Upload/readback commands own a staging id; compute commands do not. Ticket
/// Drop must remove by this ownership link — never by assuming
/// `pending_commands.len() == pending_staging.len()` or shared indices.
pub(crate) struct PendingGpuCommand {
    pub command: wgpu::CommandBuffer,
    pub staging_id: Option<u64>,
}

static NEXT_RESOURCE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SUBMISSION_ID: AtomicU64 = AtomicU64::new(1);

/// Validated `spirula:<domain>:<kind>:<name>` label.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ResourceLabel(String);

impl ResourceLabel {
    pub fn parse(raw: &str) -> Result<Self, DomainError> {
        let parts: Vec<&str> = raw.split(':').collect();
        if parts.len() != 4 || parts[0] != "spirula" {
            return Err(inp(
                "resource label must be spirula:<domain>:<kind>:<name>",
                "label",
            ));
        }
        for (i, p) in parts.iter().enumerate() {
            if p.is_empty()
                || !p
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
            {
                return Err(inp(
                    format!("resource label segment {i} must be lowercase kebab"),
                    "label",
                ));
            }
        }
        Ok(Self(raw.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for ResourceLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Narrow buffer usage (copy + P2-F04 storage/uniform as needed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferUsage {
    pub copy_src: bool,
    pub copy_dst: bool,
    pub storage: bool,
    pub uniform: bool,
}

impl BufferUsage {
    pub const COPY_SRC: Self = Self {
        copy_src: true,
        copy_dst: false,
        storage: false,
        uniform: false,
    };
    pub const COPY_DST: Self = Self {
        copy_src: false,
        copy_dst: true,
        storage: false,
        uniform: false,
    };
    pub const COPY_SRC_DST: Self = Self {
        copy_src: true,
        copy_dst: true,
        storage: false,
        uniform: false,
    };
    /// Storage + copy for compute round-trip buffers.
    pub const STORAGE_COPY: Self = Self {
        copy_src: true,
        copy_dst: true,
        storage: true,
        uniform: false,
    };
    /// Uniform + copy_dst for host upload of params.
    pub const UNIFORM_UPLOAD: Self = Self {
        copy_src: false,
        copy_dst: true,
        storage: false,
        uniform: true,
    };

    fn to_wgpu(self) -> wgpu::BufferUsages {
        let mut u = wgpu::BufferUsages::empty();
        if self.copy_src {
            u |= wgpu::BufferUsages::COPY_SRC;
        }
        if self.copy_dst {
            u |= wgpu::BufferUsages::COPY_DST;
        }
        if self.storage {
            u |= wgpu::BufferUsages::STORAGE;
        }
        if self.uniform {
            u |= wgpu::BufferUsages::UNIFORM;
        }
        u
    }
}

/// Narrow texture usage for this slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureUsage {
    pub copy_src: bool,
    pub copy_dst: bool,
}

impl TextureUsage {
    pub const COPY_SRC_DST: Self = Self {
        copy_src: true,
        copy_dst: true,
    };

    fn to_wgpu(self) -> wgpu::TextureUsages {
        let mut u = wgpu::TextureUsages::empty();
        if self.copy_src {
            u |= wgpu::TextureUsages::COPY_SRC;
        }
        if self.copy_dst {
            u |= wgpu::TextureUsages::COPY_DST;
        }
        u
    }
}

/// Sole measurable 2D format in P2-F03.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureFormat {
    Rgba8Unorm,
}

impl TextureFormat {
    pub const fn bytes_per_pixel(self) -> u32 {
        4
    }
}

#[derive(Debug, Clone)]
pub struct BufferDesc {
    pub label: ResourceLabel,
    pub size: u64,
    pub usage: BufferUsage,
}

#[derive(Debug, Clone)]
pub struct Texture2dDesc {
    pub label: ResourceLabel,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub usage: TextureUsage,
}

/// Opaque buffer handle. `Clone` shares one allocation (no double accounting).
#[derive(Clone)]
pub struct BufferHandle {
    inner: Arc<BufferInner>,
}

struct BufferInner {
    context_id: ContextId,
    generation: ContextGeneration,
    id: u64,
    ledger: Arc<Mutex<ResourceLedger>>,
}

impl BufferHandle {
    pub fn context_id(&self) -> ContextId {
        self.inner.context_id
    }
    pub fn generation(&self) -> ContextGeneration {
        self.inner.generation
    }
    pub fn id(&self) -> u64 {
        self.inner.id
    }
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        if let Ok(mut led) = self.ledger.lock() {
            led.on_buffer_handle_dropped(self.id);
        }
    }
}

/// Opaque texture handle. `Clone` shares one allocation.
#[derive(Clone)]
pub struct TextureHandle {
    inner: Arc<TextureInner>,
}

struct TextureInner {
    context_id: ContextId,
    generation: ContextGeneration,
    id: u64,
    ledger: Arc<Mutex<ResourceLedger>>,
}

impl TextureHandle {
    pub fn context_id(&self) -> ContextId {
        self.inner.context_id
    }
    pub fn generation(&self) -> ContextGeneration {
        self.inner.generation
    }
    pub fn id(&self) -> u64 {
        self.inner.id
    }
}

impl Drop for TextureInner {
    fn drop(&mut self) {
        if let Ok(mut led) = self.ledger.lock() {
            led.on_texture_handle_dropped(self.id);
        }
    }
}

/// Explicit GPU submission token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubmissionHandle {
    context_id: ContextId,
    generation: ContextGeneration,
    id: u64,
}

impl SubmissionHandle {
    pub fn context_id(self) -> ContextId {
        self.context_id
    }
    pub fn generation(self) -> ContextGeneration {
        self.generation
    }
    pub fn id(self) -> u64 {
        self.id
    }
}

/// Ticket for mapping a completed readback staging buffer.
///
/// `Clone` shares ownership (Arc). Drop of the **last** clone abandons staging:
/// frees immediately when GPU-ready or still pending; if submitted but incomplete,
/// marks abandon-on-complete so wait reaps without requiring `map_readback`.
/// Successful `map_readback` consumes the staging; further Drops are no-ops.
/// `map_readback` borrows the ticket so a not-ready / deadline `Err` never
/// destroys the only reclaim path.
#[derive(Clone)]
pub struct ReadbackTicket {
    inner: Arc<ReadbackTicketInner>,
}

struct ReadbackTicketInner {
    context_id: ContextId,
    generation: ContextGeneration,
    staging_id: u64,
    logical_len: u64,
    /// Texture strip: bytes_per_row and height; None = raw buffer.
    texture_pitch: Option<(u32, u32)>,
    ledger: Arc<Mutex<ResourceLedger>>,
    /// Set after a successful map frees staging (or explicit consume).
    consumed: AtomicBool,
}

impl std::fmt::Debug for ReadbackTicket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReadbackTicket")
            .field("context_id", &self.inner.context_id)
            .field("generation", &self.inner.generation)
            .field("staging_id", &self.inner.staging_id)
            .field("logical_len", &self.inner.logical_len)
            .field("texture_pitch", &self.inner.texture_pitch)
            .field("consumed", &self.inner.consumed.load(Ordering::SeqCst))
            .finish()
    }
}

impl ReadbackTicket {
    pub fn context_id(&self) -> ContextId {
        self.inner.context_id
    }
    pub fn generation(&self) -> ContextGeneration {
        self.inner.generation
    }
    pub fn staging_id(&self) -> u64 {
        self.inner.staging_id
    }
}

impl Drop for ReadbackTicketInner {
    fn drop(&mut self) {
        if self.consumed.load(Ordering::SeqCst) {
            return;
        }
        if let Ok(mut led) = self.ledger.lock() {
            led.on_readback_ticket_dropped(self.staging_id);
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResourceAccountingSnapshot {
    pub source: &'static str,
    pub allocated_bytes: u64,
    pub current_bytes: u64,
    pub peak_bytes: u64,
    pub budget_limit: Option<u64>,
    /// Reclaimable training buffers, already included in current and peak bytes.
    pub idle_training_bytes: u64,
}

impl ResourceAccountingSnapshot {
    /// Bytes that cannot be evicted to admit a new allocation.
    pub fn active_bytes(&self) -> u64 {
        self.current_bytes - self.idle_training_bytes
    }
}

/// Saturating totals for resource API work over a single context's lifetime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuWorkCounters {
    /// Logical bytes accepted for staging by upload calls, excluding row padding.
    pub upload_bytes: u64,
    /// Tightly packed host payload bytes returned by successful readback maps.
    pub readback_bytes: u64,
    /// Accepted submissions, including empty submissions and latched scope failures.
    pub submissions: u64,
    /// Explicit submission waits that return success.
    pub waits: u64,
    /// Readback maps that return host payloads successfully.
    pub readback_maps: u64,
}

impl GpuWorkCounters {
    /// Subtract an earlier snapshot component by component, saturating at zero.
    pub fn since(self, earlier: Self) -> Self {
        Self {
            upload_bytes: self.upload_bytes.saturating_sub(earlier.upload_bytes),
            readback_bytes: self.readback_bytes.saturating_sub(earlier.readback_bytes),
            submissions: self.submissions.saturating_sub(earlier.submissions),
            waits: self.waits.saturating_sub(earlier.waits),
            readback_maps: self.readback_maps.saturating_sub(earlier.readback_maps),
        }
    }
}

pub fn rgba8_logical_bytes(width: u32, height: u32) -> Result<u64, DomainError> {
    let w = u64::from(width);
    let h = u64::from(height);
    w.checked_mul(h)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| range_err("texture logical byte size overflow"))
}

pub fn rgba8_bytes_per_row(width: u32) -> Result<u32, DomainError> {
    let raw = u64::from(width)
        .checked_mul(4)
        .ok_or_else(|| range_err("texture row byte size overflow"))?;
    let align = u64::from(COPY_BYTES_PER_ROW_ALIGNMENT);
    let pitched = raw
        .checked_add(align - 1)
        .ok_or_else(|| range_err("texture row pitch overflow"))?
        / align
        * align;
    u32::try_from(pitched).map_err(|_| range_err("texture row pitch exceeds u32"))
}

pub fn rgba8_padded_bytes(width: u32, height: u32) -> Result<u64, DomainError> {
    let bpr = u64::from(rgba8_bytes_per_row(width)?);
    bpr.checked_mul(u64::from(height))
        .ok_or_else(|| range_err("texture padded byte size overflow"))
}

fn inp(msg: impl Into<String>, field: &str) -> DomainError {
    DomainError::try_new(ErrorCode::InvalidArgument, msg)
        .expect("non-empty")
        .with_user_action(UserAction::CorrectInput)
        .with_context(ContextKey::Field, field)
        .expect("field")
}

fn range_err(msg: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, msg)
        .expect("non-empty")
        .with_user_action(UserAction::CorrectInput)
}

pub(crate) fn check_copy_buffer_align(offset: u64, size: u64) -> Result<(), DomainError> {
    if !offset.is_multiple_of(COPY_BUFFER_ALIGNMENT) {
        return Err(range_err(format!(
            "buffer copy offset {offset} is not aligned to COPY_BUFFER_ALIGNMENT ({COPY_BUFFER_ALIGNMENT})"
        )));
    }
    if !size.is_multiple_of(COPY_BUFFER_ALIGNMENT) {
        return Err(range_err(format!(
            "buffer copy size {size} is not aligned to COPY_BUFFER_ALIGNMENT ({COPY_BUFFER_ALIGNMENT})"
        )));
    }
    Ok(())
}

fn gpu_lost(msg: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::DeviceLost, msg)
        .expect("non-empty")
        .with_user_action(UserAction::RecreateDevice)
}

fn submit_err(msg: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::SubmitFailed, msg)
        .expect("non-empty")
        .with_user_action(UserAction::Retry)
}

pub(crate) enum GpuBuffer {
    Wgpu(wgpu::Buffer),
    Synthetic(Vec<u8>),
}

enum GpuTexture {
    Wgpu(wgpu::Texture),
    Synthetic {
        #[allow(dead_code)]
        width: u32,
        #[allow(dead_code)]
        height: u32,
        bytes_per_row: u32,
        data: Vec<u8>,
    },
}

pub(crate) struct BufferEntry {
    #[allow(dead_code)]
    label: ResourceLabel,
    pub(crate) size: u64,
    pub(crate) usage: BufferUsage,
    accounted: u64,
    handle_refs: u32,
    /// Encoded but not yet submitted; GPU may still reference the resource.
    pending_hold: u32,
    inflight: u32,
    destroy_pending: bool,
    reuse_kind: Option<TrainingBufferKind>,
    needs_clear: bool,
    pub(crate) gpu: Option<GpuBuffer>,
}

#[derive(PartialEq, Eq)]
enum TrainingBufferKind {
    Work(BufferUsage),
    PreparedWork(BufferUsage, ResourceLabel),
    Upload,
    Readback,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BufferLease {
    Ordinary,
    Training { reserve: u64 },
    Prepared { max_capacity: u64 },
}

struct IdleTrainingBuffer {
    kind: TrainingBufferKind,
    capacity: u64,
    gpu: GpuBuffer,
}

struct TextureEntry {
    #[allow(dead_code)]
    label: ResourceLabel,
    width: u32,
    height: u32,
    #[allow(dead_code)]
    format: TextureFormat,
    usage: TextureUsage,
    accounted: u64,
    handle_refs: u32,
    /// Encoded but not yet submitted; GPU may still reference the resource.
    pending_hold: u32,
    inflight: u32,
    destroy_pending: bool,
    gpu: Option<GpuTexture>,
}

enum PendingHoldTarget {
    Buffer(u64),
    Texture(u64),
}

struct StagingEntry {
    accounted: u64,
    reusable: bool,
    kind: StagingKind,
    gpu: Option<GpuBuffer>,
    /// Set after wait completes; map consumes.
    mapped_ready: bool,
    /// Last ticket dropped while submission still incomplete; free on wait.
    abandon_when_complete: bool,
    /// Resource that received a pending_hold for this encode (cleared on submit).
    pending_hold_on: Option<PendingHoldTarget>,
}

enum StagingKind {
    Upload,
    Readback {
        #[allow(dead_code)]
        logical_len: u64,
        #[allow(dead_code)]
        texture_pitch: Option<(u32, u32)>,
    },
}

struct SubmissionEntry {
    staging_ids: Vec<u64>,
    buffer_ids: Vec<u64>,
    texture_ids: Vec<u64>,
    wgpu_index: Option<wgpu::SubmissionIndex>,
    completed: bool,
    /// Enriched post-submit scope failure (SP-GPU-003/004). Survives diagnostic
    /// ring eviction; wait reclaims then returns this as the canonical Err.
    /// Stored without local `source` chain ([`DomainError::without_source`]).
    scope_failure: Option<DomainError>,
}

pub(crate) struct ResourceLedger {
    raster_origin: u64,
    pub tracker: AccountedBytesTracker,
    timing: Option<crate::timing::ResourceTiming>,
    pub budget_limit: Option<u64>,
    context_id: ContextId,
    generation: ContextGeneration,
    invalidated: bool,
    pub(crate) buffers: HashMap<u64, BufferEntry>,
    training_reuse_limit: u64,
    idle_training_bytes: u64,
    idle_training: Vec<IdleTrainingBuffer>,
    textures: HashMap<u64, TextureEntry>,
    stagings: HashMap<u64, StagingEntry>,
    submissions: HashMap<u64, SubmissionEntry>,
    /// Pending encoder commands waiting for submit (wgpu path).
    pub(crate) pending_commands: Vec<PendingGpuCommand>,
    pending_staging: Vec<u64>,
    pending_buffers: Vec<u64>,
    pending_textures: Vec<u64>,
    /// Test hook: next [`GpuContext::wait`] returns timeout without completing.
    inject_wait_timeout: bool,
    /// Test hook: next [`GpuContext::map_readback`] returns deadline without freeing.
    inject_map_deadline: bool,
}

impl ResourceLedger {
    pub(crate) fn new(context_id: ContextId, generation: ContextGeneration) -> Self {
        Self {
            raster_origin: 0,
            tracker: AccountedBytesTracker::new(),
            timing: None,
            budget_limit: None,
            context_id,
            generation,
            invalidated: false,
            buffers: HashMap::new(),
            training_reuse_limit: 0,
            idle_training_bytes: 0,
            idle_training: Vec::new(),
            textures: HashMap::new(),
            stagings: HashMap::new(),
            submissions: HashMap::new(),
            pending_commands: Vec::new(),
            pending_staging: Vec::new(),
            pending_buffers: Vec::new(),
            pending_textures: Vec::new(),
            inject_wait_timeout: false,
            inject_map_deadline: false,
        }
    }

    pub(crate) fn snapshot(&self) -> ResourceAccountingSnapshot {
        ResourceAccountingSnapshot {
            source: RESOURCE_ACCOUNT_SOURCE,
            allocated_bytes: self.tracker.allocated_bytes(),
            current_bytes: self.tracker.current_bytes(),
            peak_bytes: self.tracker.peak_bytes(),
            budget_limit: self.budget_limit,
            idle_training_bytes: self.idle_training_bytes,
        }
    }

    pub(crate) fn set_budget_limit(&mut self, limit: Option<u64>) {
        self.budget_limit = limit;
        self.evict_training_until(0);
    }

    fn take_training_buffer(
        &mut self,
        kind: TrainingBufferKind,
        capacity: u64,
    ) -> Option<GpuBuffer> {
        let index = self
            .idle_training
            .iter()
            .rposition(|entry| entry.kind == kind && entry.capacity == capacity)?;
        let entry = self.idle_training.remove(index);
        self.idle_training_bytes -= entry.capacity;
        Some(entry.gpu)
    }

    fn prepared_work_index(&self, kind: &TrainingBufferKind, capacity: u64) -> Option<usize> {
        let available = self
            .budget_limit
            .unwrap_or(u64::MAX)
            .saturating_sub(self.snapshot().active_bytes());
        self.idle_training
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                entry.kind == *kind && (capacity..=available).contains(&entry.capacity)
            })
            .min_by_key(|(_, entry)| entry.capacity)
            .map(|(i, _)| i)
    }

    fn take_prepared_work(
        &mut self,
        kind: &TrainingBufferKind,
        capacity: u64,
        max_capacity: u64,
    ) -> Option<IdleTrainingBuffer> {
        let index = self.prepared_work_index(kind, capacity)?;
        if self.idle_training[index].capacity > max_capacity {
            return None;
        }
        let entry = self.idle_training.remove(index);
        self.idle_training_bytes -= entry.capacity;
        Some(entry)
    }

    fn return_training_buffer(&mut self, kind: TrainingBufferKind, capacity: u64, gpu: GpuBuffer) {
        let limit = self.training_reuse_limit;
        if capacity <= limit {
            self.trim_training_to(limit - capacity);
            self.idle_training.push(IdleTrainingBuffer {
                kind,
                capacity,
                gpu,
            });
            self.idle_training_bytes += capacity;
        } else {
            drop(gpu);
            self.release(capacity);
        }
    }

    fn trim_training_to(&mut self, limit: u64) {
        while self.idle_training_bytes > limit {
            self.evict_training_buffer();
        }
    }

    fn evict_training_until(&mut self, bytes: u64) {
        while !self.idle_training.is_empty() && self.preflight_or_err(bytes).is_err() {
            self.evict_training_buffer();
        }
    }

    fn evict_training_buffer(&mut self) {
        let index = self
            .idle_training
            .iter()
            .position(|entry| !matches!(entry.kind, TrainingBufferKind::PreparedWork(..)))
            .unwrap_or(0);
        let entry = self.idle_training.remove(index);
        self.idle_training_bytes -= entry.capacity;
        drop(entry.gpu);
        self.release(entry.capacity);
    }

    pub(crate) fn invalidate_all(&mut self) {
        self.record_locked(5, 0);
        self.timing = None;
        self.invalidated = true;
        self.training_reuse_limit = 0;
        self.trim_training_to(0);
        self.pending_commands.clear();
        self.pending_staging.clear();
        self.pending_buffers.clear();
        self.pending_textures.clear();
        // Drop GPU objects; roll back remaining accounted bytes.
        for (_, mut b) in self.buffers.drain() {
            b.gpu = None;
            let _ = self.tracker.free(b.accounted);
        }
        for (_, mut t) in self.textures.drain() {
            t.gpu = None;
            let _ = self.tracker.free(t.accounted);
        }
        for (_, mut s) in self.stagings.drain() {
            s.gpu = None;
            let _ = self.tracker.free(s.accounted);
        }
        self.submissions.clear();
        self.record_locked(6, 0);
    }

    pub(crate) fn ensure_live(
        &self,
        ctx_id: ContextId,
        generation: ContextGeneration,
    ) -> Result<(), DomainError> {
        if self.invalidated {
            return Err(gpu_lost("resource ledger invalidated (closed/lost/reopen)"));
        }
        if ctx_id != self.context_id {
            return Err(inp(
                "resource handle belongs to a different context",
                "resource_handle",
            ));
        }
        if generation != self.generation {
            return Err(gpu_lost("resource handle generation is stale"));
        }
        Ok(())
    }

    fn preflight_or_err(&self, bytes: u64) -> Result<(), DomainError> {
        if let Some(limit) = self.budget_limit {
            self.tracker.preflight(bytes, limit)?;
        } else {
            // Still catch u64 overflow via a huge synthetic limit path: allocate path checks.
            let _ = self
                .tracker
                .current_bytes()
                .checked_add(bytes)
                .ok_or_else(|| range_err("accounted current_bytes would overflow u64"))?;
        }
        Ok(())
    }

    fn reserve(&mut self, bytes: u64) -> Result<(), DomainError> {
        self.evict_training_until(bytes);
        self.preflight_or_err(bytes)?;
        self.tracker.allocate(bytes)?;
        if let Some(timing) = &mut self.timing {
            timing.allocate(bytes, self.tracker.current_bytes());
        }
        Ok(())
    }

    fn release(&mut self, bytes: u64) {
        if self.tracker.free(bytes).is_ok()
            && let Some(timing) = &mut self.timing
        {
            timing.release(bytes, self.tracker.current_bytes());
        }
    }

    pub(crate) fn start_resource_timing(&mut self) {
        self.timing = Some(crate::timing::ResourceTiming::new(
            self.tracker.current_bytes(),
        ));
    }

    pub(crate) fn take_resource_timing(&mut self) -> Option<crate::timing::ResourceTiming> {
        self.timing.take()
    }

    fn on_buffer_handle_dropped(&mut self, id: u64) {
        let Some(entry) = self.buffers.get_mut(&id) else {
            return;
        };
        entry.handle_refs = entry.handle_refs.saturating_sub(1);
        if entry.handle_refs == 0 {
            entry.destroy_pending = true;
            if entry.inflight == 0 && entry.pending_hold == 0 {
                self.reclaim_buffer(id);
            }
        }
    }

    fn on_texture_handle_dropped(&mut self, id: u64) {
        let Some(entry) = self.textures.get_mut(&id) else {
            return;
        };
        entry.handle_refs = entry.handle_refs.saturating_sub(1);
        if entry.handle_refs == 0 {
            entry.destroy_pending = true;
            if entry.inflight == 0 && entry.pending_hold == 0 {
                self.reclaim_texture(id);
            }
        }
    }

    fn reclaim_buffer(&mut self, id: u64) {
        if let Some(entry) = self.buffers.remove(&id) {
            if let (Some(kind), Some(gpu)) = (entry.reuse_kind, entry.gpu) {
                self.return_training_buffer(kind, entry.accounted, gpu);
            } else {
                self.release(entry.accounted);
            }
        }
    }

    fn reclaim_texture(&mut self, id: u64) {
        if let Some(mut entry) = self.textures.remove(&id) {
            entry.gpu = None;
            self.release(entry.accounted);
        }
    }

    fn maybe_reclaim_buffer(&mut self, id: u64) {
        if self.buffers.get(&id).is_some_and(|b| {
            b.destroy_pending && b.handle_refs == 0 && b.inflight == 0 && b.pending_hold == 0
        }) {
            self.reclaim_buffer(id);
        }
    }

    fn maybe_reclaim_texture(&mut self, id: u64) {
        if self.textures.get(&id).is_some_and(|t| {
            t.destroy_pending && t.handle_refs == 0 && t.inflight == 0 && t.pending_hold == 0
        }) {
            self.reclaim_texture(id);
        }
    }

    fn free_staging(&mut self, staging_id: u64) {
        if let Some(st) = self.stagings.remove(&staging_id) {
            if st.reusable
                && let Some(gpu @ GpuBuffer::Wgpu(_)) = st.gpu
            {
                let kind = match st.kind {
                    StagingKind::Upload => TrainingBufferKind::Upload,
                    StagingKind::Readback { .. } => TrainingBufferKind::Readback,
                };
                self.return_training_buffer(kind, st.accounted, gpu);
            } else {
                self.release(st.accounted);
            }
        }
    }

    /// Drop one **unsubmitted** pending staging (upload or readback) and its
    /// owning command / pending_hold. No-op if already submitted (not in
    /// `pending_staging`) — never frees in-flight GPU work.
    fn abandon_unsubmitted_staging(&mut self, staging_id: u64) -> bool {
        let Some(idx) = self.pending_staging.iter().position(|&id| id == staging_id) else {
            return false;
        };
        if let Some(cmd_idx) = self
            .pending_commands
            .iter()
            .position(|c| c.staging_id == Some(staging_id))
        {
            self.pending_commands.remove(cmd_idx);
        }
        self.pending_staging.remove(idx);
        let hold = self
            .stagings
            .get(&staging_id)
            .and_then(|s| match &s.pending_hold_on {
                Some(PendingHoldTarget::Buffer(id)) => Some(PendingHoldTarget::Buffer(*id)),
                Some(PendingHoldTarget::Texture(id)) => Some(PendingHoldTarget::Texture(*id)),
                None => None,
            });
        match hold {
            Some(PendingHoldTarget::Buffer(bid)) => {
                if let Some(i) = self.pending_buffers.iter().rposition(|&id| id == bid) {
                    self.pending_buffers.remove(i);
                }
                if let Some(b) = self.buffers.get_mut(&bid) {
                    b.pending_hold = b.pending_hold.saturating_sub(1);
                }
                self.free_staging(staging_id);
                self.maybe_reclaim_buffer(bid);
            }
            Some(PendingHoldTarget::Texture(tid)) => {
                if let Some(i) = self.pending_textures.iter().rposition(|&id| id == tid) {
                    self.pending_textures.remove(i);
                }
                if let Some(t) = self.textures.get_mut(&tid) {
                    t.pending_hold = t.pending_hold.saturating_sub(1);
                }
                self.free_staging(staging_id);
                self.maybe_reclaim_texture(tid);
            }
            None => {
                self.free_staging(staging_id);
            }
        }
        true
    }

    /// Abandon **all** unsubmitted pending encodes: staging + compute commands
    /// with buffer/texture holds. Does not touch submitted/in-flight work.
    fn abandon_all_unsubmitted_pending(&mut self) {
        let staging_ids: Vec<u64> = self.pending_staging.clone();
        for sid in staging_ids {
            let _ = self.abandon_unsubmitted_staging(sid);
        }
        // Compute (and any leftover) commands without staging ownership.
        self.pending_commands.clear();
        while let Some(bid) = self.pending_buffers.pop() {
            if let Some(b) = self.buffers.get_mut(&bid) {
                b.pending_hold = b.pending_hold.saturating_sub(1);
            }
            self.maybe_reclaim_buffer(bid);
        }
        while let Some(tid) = self.pending_textures.pop() {
            if let Some(t) = self.textures.get_mut(&tid) {
                t.pending_hold = t.pending_hold.saturating_sub(1);
            }
            self.maybe_reclaim_texture(tid);
        }
    }

    /// Last `ReadbackTicket` dropped without a successful map.
    fn on_readback_ticket_dropped(&mut self, staging_id: u64) {
        let Some(st) = self.stagings.get(&staging_id) else {
            return;
        };
        if !matches!(st.kind, StagingKind::Readback { .. }) {
            return;
        }
        if st.mapped_ready {
            self.free_staging(staging_id);
            return;
        }
        // Still encoded pending (not submitted): remove owning command + holds.
        if self.abandon_unsubmitted_staging(staging_id) {
            return;
        }
        // Submitted, GPU not finished: wait will reap.
        if let Some(st) = self.stagings.get_mut(&staging_id) {
            st.abandon_when_complete = true;
        }
    }

    fn pending_counts(&self) -> PendingResourceCounts {
        PendingResourceCounts {
            commands: self.pending_commands.len(),
            stagings: self.pending_staging.len(),
            buffers: self.pending_buffers.len(),
            textures: self.pending_textures.len(),
            current_bytes: self.tracker.current_bytes(),
        }
    }

    pub(crate) fn note_pending_buffer(&mut self, id: u64) {
        if let Some(b) = self.buffers.get_mut(&id) {
            b.pending_hold = b.pending_hold.saturating_add(1);
        }
        self.pending_buffers.push(id);
    }

    pub(crate) fn wgpu_buffer(&self, id: &u64) -> Option<wgpu::Buffer> {
        match self.buffers.get(id).and_then(|e| e.gpu.as_ref()) {
            Some(GpuBuffer::Wgpu(b)) => Some(b.clone()),
            _ => None,
        }
    }

    fn note_pending_texture(&mut self, id: u64) {
        if let Some(t) = self.textures.get_mut(&id) {
            t.pending_hold = t.pending_hold.saturating_add(1);
        }
        self.pending_textures.push(id);
    }
}

/// Capture wgpu validation / OOM for one device call; typed error instead of panic.
pub(crate) fn wgpu_scoped<T>(
    device: &wgpu::Device,
    class: crate::diagnostics::ScopeClass,
    inject: Option<crate::diagnostics::ScopeErrorInject>,
    op: impl FnOnce() -> T,
) -> Result<T, DomainError> {
    if let Some(inj) = inject {
        return Err(inj.into_domain_error(class));
    }
    let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = op();
    let validation = pollster::block_on(validation_scope.pop());
    let oom = pollster::block_on(oom_scope.pop());
    if let Some(err) = validation {
        return Err(crate::diagnostics::map_wgpu_scope_error(err, class));
    }
    if let Some(err) = oom {
        return Err(crate::diagnostics::map_wgpu_scope_error(err, class));
    }
    Ok(value)
}

impl GpuContext {
    /// Snapshot cumulative resource API work, including across device reopens.
    pub fn work_counters(&self) -> GpuWorkCounters {
        self.work_counters
    }

    pub(crate) fn ledger_arc(&self) -> Arc<Mutex<ResourceLedger>> {
        Arc::clone(&self.resource_ledger)
    }

    /// Optional scoped resident budget for GPU resources + staging (P1-F08 style).
    pub fn set_resource_budget(&mut self, limit_bytes: Option<u64>) {
        if let Ok(mut led) = self.resource_ledger.lock() {
            led.set_budget_limit(limit_bytes);
        }
    }

    /// Test/diagnose hook: next `wait` returns timeout after releasing the ledger
    /// (unlocked window) without completing or freeing this submission.
    pub fn inject_next_wait_timeout(&mut self) {
        if let Ok(mut led) = self.resource_ledger.lock() {
            led.inject_wait_timeout = true;
        }
    }

    /// Test hook: next `map_readback` issues `map_async` (host) then takes the
    /// deadline cancel path (`unmap` aborts pending map) — not a pre-map Err.
    pub fn inject_next_map_deadline(&mut self) {
        if let Ok(mut led) = self.resource_ledger.lock() {
            led.inject_map_deadline = true;
        }
    }

    pub fn resource_accounting(&self) -> ResourceAccountingSnapshot {
        self.resource_ledger
            .lock()
            .map(|ledger| {
                ledger.record_locked(4, 0);
                ledger.snapshot()
            })
            .unwrap_or(ResourceAccountingSnapshot {
                source: RESOURCE_ACCOUNT_SOURCE,
                allocated_bytes: 0,
                current_bytes: 0,
                peak_bytes: 0,
                budget_limit: None,
                idle_training_bytes: 0,
            })
    }

    /// Immutable copy of pre-submit pending queue lengths and current accounted bytes.
    pub fn pending_resource_counts(&self) -> PendingResourceCounts {
        self.resource_ledger
            .lock()
            .map(|l| l.pending_counts())
            .unwrap_or(PendingResourceCounts {
                commands: 0,
                stagings: 0,
                buffers: 0,
                textures: 0,
                current_bytes: 0,
            })
    }

    /// Abandon all **unsubmitted** pending encodes (upload/readback staging and
    /// compute commands). Releases pending holds and frees staging accounted
    /// bytes. Does **not** free in-flight GPU work — call [`Self::wait`] on any
    /// accepted [`SubmissionHandle`] first (or mark readback abandon-on-complete
    /// via ticket Drop). Safe after submit inject / preflight failures.
    pub fn abandon_unsubmitted_pending(&mut self) {
        if let Ok(mut led) = self.resource_ledger.lock() {
            led.abandon_all_unsubmitted_pending();
            if let Some(capture) = &mut self.stage_timing {
                capture.discard_pending();
            }
        }
    }

    /// Retained submission records (completed waits reap metadata).
    pub fn retained_submission_count(&self) -> usize {
        self.resource_ledger
            .lock()
            .map(|l| l.submissions.len())
            .unwrap_or(0)
    }

    /// Explicit owner recovery after a synchronous client returned while accepted
    /// work remained in flight. Waits ALL retained submissions in this context,
    /// without submitting/abandoning its pending queue. A timeout is a total
    /// deadline for the call; unfinished submissions remain available to retry.
    pub fn wait_retained_submissions(
        &mut self,
        timeout: Option<Duration>,
    ) -> Result<(), DomainError> {
        self.require_live()?;
        let started = std::time::Instant::now();
        let mut ids: Vec<u64> = self
            .resource_ledger
            .lock()
            .expect("ledger")
            .submissions
            .keys()
            .copied()
            .collect();
        ids.sort_unstable();
        let mut first_error = None;
        for id in ids {
            let remaining = timeout.map(|limit| limit.saturating_sub(started.elapsed()));
            let handle = SubmissionHandle {
                context_id: self.id(),
                generation: self.generation(),
                id,
            };
            if let Err(error) = self.wait(handle, remaining) {
                let retained = self
                    .resource_ledger
                    .lock()
                    .expect("ledger")
                    .submissions
                    .contains_key(&id);
                if retained || self.status() != ContextStatus::Live {
                    return Err(error);
                }
                // A latched post-submit failure is reported after reclamation.
                // Reap the other accepted work, then return the original error.
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    pub(crate) fn raster_window_idle(&self) -> bool {
        self.raster_origin(0).is_some()
    }

    // Assign a process-unique lease number on the existing idle check only.
    // Retain it across windows of the same ledger, including invalidation.
    pub(crate) fn raster_origin(&self, lease: u64) -> Option<u64> {
        let mut ledger = self.resource_ledger.lock().ok()?;
        let idle = ledger.context_id == self.id()
            && ledger.generation == self.generation()
            && !ledger.invalidated
            && ledger.submissions.is_empty()
            && ledger.stagings.is_empty()
            && ledger.buffers.is_empty()
            && ledger.textures.is_empty()
            && ledger.pending_commands.is_empty()
            && ledger.pending_buffers.is_empty()
            && ledger.pending_staging.is_empty()
            && ledger.pending_textures.is_empty()
            && ledger.tracker.current_bytes() == 0;
        if !idle {
            return None;
        }
        if ledger.raster_origin == 0 {
            ledger.raster_origin = lease;
        }
        Some(ledger.raster_origin)
    }

    fn device_max_buffer_size(&self) -> u64 {
        self.report()
            .map(|r| r.device_limits.max_buffer_size)
            .unwrap_or(u64::MAX)
    }

    fn ensure_staging_fits_device(&self, size: u64) -> Result<(), DomainError> {
        let max = self.device_max_buffer_size();
        if size > max {
            return Err(range_err(format!(
                "staging buffer size {size} exceeds device max_buffer_size {max}"
            )));
        }
        Ok(())
    }

    /// Enable reusable working buffers for this training step. The context may
    /// retain idle capacity between steps. Failed steps discard idle capacity.
    pub fn with_training_buffer_reuse<T>(
        &mut self,
        idle_limit: u64,
        step: impl FnOnce(&mut Self) -> Result<T, DomainError>,
    ) -> Result<T, DomainError> {
        let previous = {
            let mut led = self.resource_ledger.lock().expect("ledger");
            let previous = led.training_reuse_limit;
            led.training_reuse_limit = idle_limit;
            led.trim_training_to(idle_limit);
            previous
        };
        let result = step(self);
        let mut led = self.resource_ledger.lock().expect("ledger");
        led.training_reuse_limit = previous;
        if result.is_err() {
            led.trim_training_to(0);
        }
        result
    }

    /// Release only idle training buffers, leaving submitted work and tickets intact.
    pub fn trim_training_buffers(&mut self) {
        self.resource_ledger
            .lock()
            .expect("ledger")
            .trim_training_to(0);
    }

    /// Lease a zero-initialized training buffer with an independent handle.
    /// Outside a reuse scope this behaves like [`Self::create_buffer`].
    pub fn create_training_buffer(
        &mut self,
        desc: BufferDesc,
    ) -> Result<BufferHandle, DomainError> {
        self.create_training_buffer_with_reserve(desc, 0)
    }

    pub(crate) fn create_training_buffer_with_reserve(
        &mut self,
        desc: BufferDesc,
        reserve: u64,
    ) -> Result<BufferHandle, DomainError> {
        self.create_buffer_impl(desc, BufferLease::Training { reserve })
    }

    /// Lease current-generation migration capacity for a variable-size render buffer.
    pub fn create_migration_prepared_buffer(
        &mut self,
        desc: BufferDesc,
    ) -> Result<BufferHandle, DomainError> {
        self.create_buffer_impl(
            desc,
            BufferLease::Prepared {
                max_capacity: u64::MAX,
            },
        )
    }

    /// Admission bound for a variable-size lease, including available migration capacity.
    pub fn migration_prepared_buffer_capacity(&self, desc: &BufferDesc) -> u64 {
        let led = self.resource_ledger.lock().expect("ledger");
        let capacity = training_buffer_capacity(
            desc.size,
            desc.usage,
            led.training_reuse_limit,
            self.device_max_buffer_size(),
        );
        if reusable_training_buffer(desc.size, desc.usage, led.training_reuse_limit)
            && let Some(index) = led.prepared_work_index(
                &TrainingBufferKind::PreparedWork(desc.usage, desc.label.clone()),
                capacity,
            )
        {
            return led.idle_training[index].capacity;
        }
        capacity
    }

    /// Upper bound for a training work allocation in the current reuse scope.
    /// Transfer staging uses the exact transfer size.
    pub fn training_buffer_capacity(&self, size: u64, usage: BufferUsage) -> u64 {
        let ledger = self.resource_ledger.lock().expect("ledger");
        training_buffer_capacity(
            size,
            usage,
            ledger.training_reuse_limit,
            self.device_max_buffer_size(),
        )
    }

    /// Physical capacity charged for a live buffer lease.
    pub fn training_work_buffer_capacity(&self, handle: &BufferHandle) -> Result<u64, DomainError> {
        let led = self.resource_ledger.lock().expect("ledger");
        led.ensure_live(handle.context_id(), handle.generation())?;
        led.buffers
            .get(&handle.id())
            .map(|entry| entry.accounted)
            .ok_or_else(|| inp("unknown buffer handle", "buffer"))
    }

    /// Whether training work allocations can be retained in the current scope.
    pub fn training_buffer_reuse_enabled(&self) -> bool {
        self.resource_ledger
            .lock()
            .expect("ledger")
            .training_reuse_limit
            != 0
    }

    /// Forecast active bytes after the pending batch completes. Pending-only
    /// buffers and uploads retire then. Keep earlier in-flight work and all
    /// readback tickets charged. This does not change ownership or the budget.
    pub fn training_bytes_after_pending_wait(&self) -> u64 {
        let ledger = self.resource_ledger.lock().expect("ledger");
        let retiring_buffers: u64 = ledger
            .buffers
            .values()
            .filter(|b| b.destroy_pending && b.inflight == 0 && b.pending_hold != 0)
            .map(|b| b.accounted)
            .sum();
        let uploads: u64 = ledger
            .pending_staging
            .iter()
            .filter_map(|id| ledger.stagings.get(id))
            .filter(|s| matches!(s.kind, StagingKind::Upload))
            .map(|s| s.accounted)
            .sum();
        ledger.snapshot().active_bytes() - retiring_buffers - uploads
    }

    /// Minimum simultaneous rounded leases. A larger idle lease is optional
    /// and may only consume slack left after reserving every other role.
    pub fn training_migration_capacity(
        &self,
        descriptors: &[BufferDesc],
    ) -> Result<u64, DomainError> {
        if !self.training_buffer_reuse_enabled() {
            return Ok(0);
        }
        let capacity = descriptors
            .iter()
            .map(|desc| self.training_buffer_capacity(desc.size, desc.usage))
            .try_fold(0_u64, u64::checked_add);
        let allowed = self
            .resource_ledger
            .lock()
            .expect("ledger")
            .training_reuse_limit;
        capacity.filter(|&bytes| bytes <= allowed).ok_or_else(|| {
            DomainError::try_new(
                ErrorCode::AllocationFailed,
                "migration work capacity exceeds device or reuse budget",
            )
            .expect("static error")
        })
    }

    /// Prewarm simultaneous work allocations during training capacity migration.
    /// Dropping the leases returns their capacity to the same generation's pool.
    pub fn prepare_training_buffers(
        &mut self,
        descriptors: &[BufferDesc],
    ) -> Result<(), DomainError> {
        if !self.training_buffer_reuse_enabled() {
            return Ok(());
        }
        let snapshot = self.resource_accounting();
        let reuse_limit = self
            .resource_ledger
            .lock()
            .expect("ledger")
            .training_reuse_limit;
        let allowed = snapshot
            .budget_limit
            .unwrap_or(u64::MAX)
            .saturating_sub(snapshot.active_bytes())
            .min(reuse_limit);
        let mut slack = allowed
            .checked_sub(self.training_migration_capacity(descriptors)?)
            .ok_or_else(|| {
                DomainError::try_new(
                    ErrorCode::AllocationFailed,
                    "migration work capacity exceeds device or reuse budget",
                )
                .expect("static error")
            })?;
        let mut buffers = Vec::with_capacity(descriptors.len());
        for desc in descriptors {
            let minimum = self.training_buffer_capacity(desc.size, desc.usage);
            let lease = BufferLease::Prepared {
                max_capacity: minimum + slack,
            };
            let buffer = self.create_buffer_impl(desc.clone(), lease)?;
            slack -= self.training_work_buffer_capacity(&buffer)? - minimum;
            buffers.push(buffer);
        }
        Ok(())
    }

    pub fn create_buffer(&mut self, desc: BufferDesc) -> Result<BufferHandle, DomainError> {
        self.create_buffer_impl(desc, BufferLease::Ordinary)
    }

    fn create_buffer_impl(
        &mut self,
        desc: BufferDesc,
        lease: BufferLease,
    ) -> Result<BufferHandle, DomainError> {
        self.require_live()?;
        if desc.size == 0 {
            return Err(range_err("buffer size must be > 0"));
        }
        if !desc.usage.copy_src
            && !desc.usage.copy_dst
            && !desc.usage.storage
            && !desc.usage.uniform
        {
            return Err(inp(
                "buffer usage must include copy_src, copy_dst, storage, and/or uniform",
                "usage",
            ));
        }
        let max = self
            .report()
            .map(|r| r.device_limits.max_buffer_size)
            .unwrap_or(u64::MAX);
        if desc.size > max {
            return Err(range_err(format!(
                "buffer size {} exceeds device max_buffer_size {max}",
                desc.size
            )));
        }

        let scope_inject = self.take_scope_inject();
        let mut led = self.resource_ledger.lock().expect("ledger");
        if let Some(inj) = scope_inject {
            let current = led.tracker.current_bytes();
            let budget = led.budget_limit;
            let (requested, current, budget) = match &inj {
                crate::diagnostics::ScopeErrorInject::OutOfMemory {
                    requested_bytes,
                    current_bytes,
                    budget_bytes,
                } => (
                    requested_bytes.or(Some(desc.size)),
                    current_bytes.or(Some(current)),
                    budget_bytes.or(budget),
                ),
                crate::diagnostics::ScopeErrorInject::Validation => {
                    (Some(desc.size), Some(current), budget)
                }
            };
            drop(led);
            return Err(self.fail_gpu(
                inj.into_domain_error(crate::diagnostics::ScopeClass::Resource),
                crate::diagnostics::GpuOperation::Create,
                Some(&desc.label),
                requested,
                current,
                budget,
            ));
        }
        let reusable = lease != BufferLease::Ordinary
            && reusable_training_buffer(desc.size, desc.usage, led.training_reuse_limit);
        let capacity = if reusable {
            // Keep the logical binding and the clear range at desc.size.
            let requested = match lease {
                BufferLease::Training { reserve }
                    if reserve <= max.min(led.training_reuse_limit) =>
                {
                    desc.size.max(reserve)
                }
                _ => desc.size,
            };
            let rounded =
                training_buffer_capacity(requested, desc.usage, led.training_reuse_limit, max);
            if rounded
                <= led
                    .budget_limit
                    .unwrap_or(u64::MAX)
                    .saturating_sub(led.snapshot().active_bytes())
            {
                rounded
            } else {
                desc.size
            }
        } else {
            desc.size
        };
        let key = TrainingBufferKind::Work(desc.usage);
        let (prepared_key, prepared) =
            if reusable && let BufferLease::Prepared { max_capacity } = lease {
                let key = TrainingBufferKind::PreparedWork(desc.usage, desc.label.clone());
                let prepared = led.take_prepared_work(&key, capacity, max_capacity);
                (Some(key), prepared)
            } else {
                (None, None)
            };
        let (capacity, reused, reuse_kind) = if let Some(entry) = prepared {
            (entry.capacity, Some(entry.gpu), Some(entry.kind))
        } else {
            // Migration buffers keep their own high-water capacity. Taking a
            // generic lease here would consume an idle sort buffer of the
            // same size during growth and force a new allocation next step.
            let reused = (reusable && prepared_key.is_none())
                .then(|| led.take_training_buffer(key, capacity))
                .flatten();
            let kind =
                reusable.then(|| prepared_key.unwrap_or(TrainingBufferKind::Work(desc.usage)));
            (capacity, reused, kind)
        };
        if reused.is_none()
            && let Err(e) = led.reserve(capacity)
        {
            let current = led.tracker.current_bytes();
            let budget = led.budget_limit;
            drop(led);
            return Err(self.fail_gpu(
                e,
                crate::diagnostics::GpuOperation::Create,
                Some(&desc.label),
                Some(capacity),
                Some(current),
                budget,
            ));
        }
        let id = NEXT_RESOURCE_ID.fetch_add(1, Ordering::SeqCst);
        let needs_clear = matches!(reused, Some(GpuBuffer::Wgpu(_)));
        let gpu = match (reused, self.backend_device_queue()) {
            (Some(GpuBuffer::Synthetic(mut data)), _) => {
                data[..desc.size as usize].fill(0);
                GpuBuffer::Synthetic(data)
            }
            (Some(gpu), _) => gpu,
            (None, Some((device, _))) => {
                match wgpu_scoped(
                    &device,
                    crate::diagnostics::ScopeClass::Resource,
                    None,
                    || {
                        device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some(desc.label.as_str()),
                            size: capacity,
                            usage: desc.usage.to_wgpu(),
                            mapped_at_creation: false,
                        })
                    },
                ) {
                    Ok(buf) => GpuBuffer::Wgpu(buf),
                    Err(e) => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(capacity);
                        drop(led);
                        return Err(self.fail_gpu(
                            e,
                            crate::diagnostics::GpuOperation::Create,
                            Some(&desc.label),
                            Some(capacity),
                            Some(current),
                            budget,
                        ));
                    }
                }
            }
            (None, None) => GpuBuffer::Synthetic(vec![0u8; capacity as usize]),
        };
        led.buffers.insert(
            id,
            BufferEntry {
                label: desc.label.clone(),
                size: desc.size,
                usage: desc.usage,
                accounted: capacity,
                handle_refs: 1,
                pending_hold: 0,
                inflight: 0,
                destroy_pending: false,
                reuse_kind,
                needs_clear,
                gpu: Some(gpu),
            },
        );
        drop(led);

        Ok(BufferHandle {
            inner: Arc::new(BufferInner {
                context_id: self.id(),
                generation: self.generation(),
                id,
                ledger: self.ledger_arc(),
            }),
        })
    }

    pub fn create_texture_2d(&mut self, desc: Texture2dDesc) -> Result<TextureHandle, DomainError> {
        self.require_live()?;
        if desc.width == 0 || desc.height == 0 {
            return Err(range_err("texture width/height must be > 0"));
        }
        if !matches!(desc.format, TextureFormat::Rgba8Unorm) {
            return Err(inp(
                "only TextureFormat::Rgba8Unorm is supported in P2-F03",
                "format",
            ));
        }
        if !desc.usage.copy_src || !desc.usage.copy_dst {
            return Err(inp(
                "texture usage must include copy_src and copy_dst for upload/readback",
                "usage",
            ));
        }
        let max_dim = self
            .report()
            .map(|r| r.device_limits.max_texture_dimension_2d)
            .unwrap_or(8192);
        if desc.width > max_dim || desc.height > max_dim {
            return Err(range_err(format!(
                "texture dimension {}x{} exceeds device max_texture_dimension_2d {max_dim}",
                desc.width, desc.height
            )));
        }
        let accounted = rgba8_padded_bytes(desc.width, desc.height)?;
        let bpr = rgba8_bytes_per_row(desc.width)?;
        // Note: max_buffer_size does not limit the texture itself; padded
        // staging is checked on upload/readback before create_buffer.

        let scope_inject = self.take_scope_inject();
        let mut led = self.resource_ledger.lock().expect("ledger");
        if let Some(inj) = scope_inject {
            let current = led.tracker.current_bytes();
            let budget = led.budget_limit;
            drop(led);
            return Err(self.fail_gpu(
                inj.into_domain_error(crate::diagnostics::ScopeClass::Resource),
                crate::diagnostics::GpuOperation::Create,
                Some(&desc.label),
                Some(accounted),
                Some(current),
                budget,
            ));
        }
        if let Err(e) = led.reserve(accounted) {
            let current = led.tracker.current_bytes();
            let budget = led.budget_limit;
            drop(led);
            return Err(self.fail_gpu(
                e,
                crate::diagnostics::GpuOperation::Create,
                Some(&desc.label),
                Some(accounted),
                Some(current),
                budget,
            ));
        }
        let id = NEXT_RESOURCE_ID.fetch_add(1, Ordering::SeqCst);
        let gpu = match self.backend_device_queue() {
            Some((device, _)) => {
                match wgpu_scoped(
                    &device,
                    crate::diagnostics::ScopeClass::Resource,
                    None,
                    || {
                        device.create_texture(&wgpu::TextureDescriptor {
                            label: Some(desc.label.as_str()),
                            size: wgpu::Extent3d {
                                width: desc.width,
                                height: desc.height,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            usage: desc.usage.to_wgpu(),
                            view_formats: &[],
                        })
                    },
                ) {
                    Ok(tex) => GpuTexture::Wgpu(tex),
                    Err(e) => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(accounted);
                        drop(led);
                        return Err(self.fail_gpu(
                            e,
                            crate::diagnostics::GpuOperation::Create,
                            Some(&desc.label),
                            Some(accounted),
                            Some(current),
                            budget,
                        ));
                    }
                }
            }
            None => GpuTexture::Synthetic {
                width: desc.width,
                height: desc.height,
                bytes_per_row: bpr,
                data: vec![0u8; accounted as usize],
            },
        };
        led.textures.insert(
            id,
            TextureEntry {
                label: desc.label.clone(),
                width: desc.width,
                height: desc.height,
                format: desc.format,
                usage: desc.usage,
                accounted,
                handle_refs: 1,
                pending_hold: 0,
                inflight: 0,
                destroy_pending: false,
                gpu: Some(gpu),
            },
        );
        drop(led);

        Ok(TextureHandle {
            inner: Arc::new(TextureInner {
                context_id: self.id(),
                generation: self.generation(),
                id,
                ledger: self.ledger_arc(),
            }),
        })
    }

    /// Stage host→device buffer copy (pending until [`Self::submit`]).
    pub fn upload_buffer(
        &mut self,
        handle: &BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<(), DomainError> {
        let trace_start = self
            .stage_timing
            .as_ref()
            .map(|_| std::time::Instant::now());
        self.require_live()?;
        let size = data.len() as u64;
        check_copy_buffer_align(offset, size)?;
        self.ensure_staging_fits_device(size)?;
        let mut led = self.resource_ledger.lock().expect("ledger");
        led.ensure_live(handle.context_id(), handle.generation())?;
        let entry = led
            .buffers
            .get(&handle.id())
            .ok_or_else(|| inp("unknown buffer handle", "buffer"))?;
        if !entry.usage.copy_dst {
            return Err(inp("buffer missing copy_dst for upload", "usage"));
        }
        let label = entry.label.clone();
        let end = offset
            .checked_add(size)
            .ok_or_else(|| range_err("upload offset+len overflow"))?;
        if end > entry.size {
            return Err(range_err("upload range exceeds buffer size"));
        }
        let reusable = size <= led.training_reuse_limit;
        let reused = if reusable {
            led.take_training_buffer(TrainingBufferKind::Upload, size)
        } else {
            None
        };
        if reused.is_none()
            && let Err(e) = led.reserve(size)
        {
            let current = led.tracker.current_bytes();
            let budget = led.budget_limit;
            drop(led);
            return Err(self.fail_gpu(
                e,
                crate::diagnostics::GpuOperation::Upload,
                Some(&label),
                Some(size),
                Some(current),
                budget,
            ));
        }
        let staging_id = NEXT_RESOURCE_ID.fetch_add(1, Ordering::SeqCst);

        match self.backend_device_queue() {
            Some((device, queue)) => {
                let staging = match reused {
                    Some(GpuBuffer::Wgpu(buffer)) => {
                        map_upload_staging(&device, &buffer).map(|()| buffer)
                    }
                    Some(GpuBuffer::Synthetic(_)) => {
                        unreachable!("upload cache holds device buffers")
                    }
                    None => wgpu_scoped(
                        &device,
                        crate::diagnostics::ScopeClass::Resource,
                        None,
                        || {
                            device.create_buffer(&wgpu::BufferDescriptor {
                                label: Some("spirula:gpu:buffer:upload-staging"),
                                size,
                                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::MAP_WRITE,
                                mapped_at_creation: true,
                            })
                        },
                    ),
                };
                let staging = match staging {
                    Ok(b) => b,
                    Err(e) => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(size);
                        drop(led);
                        return Err(self.fail_gpu(
                            e,
                            crate::diagnostics::GpuOperation::Upload,
                            Some(&label),
                            Some(size),
                            Some(current),
                            budget,
                        ));
                    }
                };
                {
                    let mut view = match staging.slice(..).get_mapped_range_mut() {
                        Ok(v) => v,
                        Err(e) => {
                            let current = led.tracker.current_bytes();
                            let budget = led.budget_limit;
                            led.release(size);
                            drop(led);
                            return Err(self.fail_gpu(
                                submit_err(format!("map upload staging failed: {e}")),
                                crate::diagnostics::GpuOperation::Upload,
                                Some(&label),
                                Some(size),
                                Some(current),
                                budget,
                            ));
                        }
                    };
                    view.copy_from_slice(data);
                }
                staging.unmap();

                let dst = match led.buffers.get(&handle.id()).and_then(|e| e.gpu.as_ref()) {
                    Some(GpuBuffer::Wgpu(b)) => b,
                    _ => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(size);
                        drop(led);
                        return Err(self.fail_gpu(
                            gpu_lost("buffer gpu storage missing"),
                            crate::diagnostics::GpuOperation::Upload,
                            Some(&label),
                            Some(size),
                            Some(current),
                            budget,
                        ));
                    }
                };
                let encoder_label =
                    self.stage_encoder_label("spirula:gpu:encoder:upload-buffer", "upload-buffer");
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some(&encoder_label),
                });
                encoder.copy_buffer_to_buffer(&staging, 0, dst, offset, size);
                led.pending_commands.push(PendingGpuCommand {
                    command: encoder.finish(),
                    staging_id: Some(staging_id),
                });
                // Keep staging alive until submit/wait — store it.
                led.stagings.insert(
                    staging_id,
                    StagingEntry {
                        accounted: size,
                        reusable,
                        kind: StagingKind::Upload,
                        gpu: Some(GpuBuffer::Wgpu(staging)),
                        mapped_ready: false,
                        abandon_when_complete: false,
                        pending_hold_on: Some(PendingHoldTarget::Buffer(handle.id())),
                    },
                );
                let _ = queue; // copies submitted later
            }
            None => {
                // Synthetic: copy into host vec immediately into pending staging mirror.
                let mut staging_data = data.to_vec();
                if let Some(BufferEntry {
                    gpu: Some(GpuBuffer::Synthetic(dst)),
                    ..
                }) = led.buffers.get_mut(&handle.id())
                {
                    let start = offset as usize;
                    let end = start + data.len();
                    dst[start..end].copy_from_slice(&staging_data);
                    staging_data.clear();
                }
                led.stagings.insert(
                    staging_id,
                    StagingEntry {
                        accounted: size,
                        reusable: false,
                        kind: StagingKind::Upload,
                        gpu: Some(GpuBuffer::Synthetic(vec![])),
                        mapped_ready: false,
                        abandon_when_complete: false,
                        pending_hold_on: Some(PendingHoldTarget::Buffer(handle.id())),
                    },
                );
            }
        }
        led.pending_staging.push(staging_id);
        led.note_pending_buffer(handle.id());
        self.work_counters.upload_bytes = self.work_counters.upload_bytes.saturating_add(size);
        if let (Some(start), Some(capture)) = (trace_start, &mut self.stage_timing) {
            capture.record_host_stage("upload_encode_host", start);
        }
        Ok(())
    }

    /// Queue a device-to-device storage buffer copy.
    pub fn copy_buffer(
        &mut self,
        source: &BufferHandle,
        source_offset: u64,
        destination: &BufferHandle,
        destination_offset: u64,
        size: u64,
    ) -> Result<(), DomainError> {
        self.require_live()?;
        check_copy_buffer_align(source_offset, size)?;
        check_copy_buffer_align(destination_offset, size)?;
        if source.id() == destination.id() {
            return Err(inp("buffer copy requires distinct buffers", "buffer"));
        }
        let (device, _) = self
            .backend_device_queue()
            .ok_or_else(|| inp("buffer copy requires a real GPU", "context"))?;
        let mut led = self.resource_ledger.lock().expect("ledger");
        for (handle, offset, read) in [
            (source, source_offset, true),
            (destination, destination_offset, false),
        ] {
            led.ensure_live(handle.context_id(), handle.generation())?;
            let entry = led
                .buffers
                .get(&handle.id())
                .ok_or_else(|| inp("unknown handle for device buffer copy", "buffer"))?;
            if (read && !entry.usage.copy_src) || (!read && !entry.usage.copy_dst) {
                return Err(inp("invalid usage for device buffer copy", "usage"));
            }
            if offset.checked_add(size).is_none_or(|end| end > entry.size) {
                return Err(range_err("device buffer copy exceeds buffer size"));
            }
        }
        let src = led
            .wgpu_buffer(&source.id())
            .ok_or_else(|| gpu_lost("copy source storage missing"))?;
        let dst = led
            .wgpu_buffer(&destination.id())
            .ok_or_else(|| gpu_lost("copy destination storage missing"))?;
        let command = wgpu_scoped(
            &device,
            crate::diagnostics::ScopeClass::Resource,
            None,
            || {
                let encoder_label =
                    self.stage_encoder_label("spirula:gpu:encoder:copy-buffer", "copy-buffer");
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some(&encoder_label),
                });
                encoder.copy_buffer_to_buffer(&src, source_offset, &dst, destination_offset, size);
                encoder.finish()
            },
        )?;
        led.pending_commands.push(PendingGpuCommand {
            command,
            staging_id: None,
        });
        led.note_pending_buffer(source.id());
        led.note_pending_buffer(destination.id());
        Ok(())
    }

    /// Stage packed RGBA8 host pixels → texture (pending until submit).
    /// `pixels` must be logical `width*height*4` tightly packed rows.
    pub fn upload_texture_rgba8(
        &mut self,
        handle: &TextureHandle,
        pixels: &[u8],
    ) -> Result<(), DomainError> {
        let trace_start = self
            .stage_timing
            .as_ref()
            .map(|_| std::time::Instant::now());
        self.require_live()?;
        let mut led = self.resource_ledger.lock().expect("ledger");
        led.ensure_live(handle.context_id(), handle.generation())?;
        let (width, height, usage_ok, label) = {
            let e = led
                .textures
                .get(&handle.id())
                .ok_or_else(|| inp("unknown texture handle", "texture"))?;
            (e.width, e.height, e.usage.copy_dst, e.label.clone())
        };
        if !usage_ok {
            return Err(inp("texture missing copy_dst for upload", "usage"));
        }
        let logical = rgba8_logical_bytes(width, height)?;
        if pixels.len() as u64 != logical {
            return Err(range_err(format!(
                "texture upload expects {logical} tightly packed bytes, got {}",
                pixels.len()
            )));
        }
        let bpr = rgba8_bytes_per_row(width)?;
        let padded = rgba8_padded_bytes(width, height)?;
        self.ensure_staging_fits_device(padded)?;
        if let Err(e) = led.reserve(padded) {
            let current = led.tracker.current_bytes();
            let budget = led.budget_limit;
            drop(led);
            return Err(self.fail_gpu(
                e,
                crate::diagnostics::GpuOperation::Upload,
                Some(&label),
                Some(padded),
                Some(current),
                budget,
            ));
        }
        let staging_id = NEXT_RESOURCE_ID.fetch_add(1, Ordering::SeqCst);

        // Expand tight rows into padded staging layout.
        let mut padded_bytes = vec![0u8; padded as usize];
        let row_logical = (width * 4) as usize;
        let row_pitch = bpr as usize;
        for y in 0..height as usize {
            let src = y * row_logical;
            let dst = y * row_pitch;
            padded_bytes[dst..dst + row_logical].copy_from_slice(&pixels[src..src + row_logical]);
        }

        match self.backend_device_queue() {
            Some((device, _queue)) => {
                let staging = match wgpu_scoped(
                    &device,
                    crate::diagnostics::ScopeClass::Resource,
                    None,
                    || {
                        device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("spirula:gpu:buffer:tex-upload-staging"),
                            size: padded,
                            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::MAP_WRITE,
                            mapped_at_creation: true,
                        })
                    },
                ) {
                    Ok(b) => b,
                    Err(e) => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(padded);
                        drop(led);
                        return Err(self.fail_gpu(
                            e,
                            crate::diagnostics::GpuOperation::Upload,
                            Some(&label),
                            Some(padded),
                            Some(current),
                            budget,
                        ));
                    }
                };
                {
                    let mut view = match staging.slice(..).get_mapped_range_mut() {
                        Ok(v) => v,
                        Err(e) => {
                            let current = led.tracker.current_bytes();
                            let budget = led.budget_limit;
                            led.release(padded);
                            drop(led);
                            return Err(self.fail_gpu(
                                submit_err(format!("map texture upload staging failed: {e}")),
                                crate::diagnostics::GpuOperation::Upload,
                                Some(&label),
                                Some(padded),
                                Some(current),
                                budget,
                            ));
                        }
                    };
                    view.copy_from_slice(&padded_bytes);
                }
                staging.unmap();

                let tex = match led.textures.get(&handle.id()).and_then(|e| e.gpu.as_ref()) {
                    Some(GpuTexture::Wgpu(t)) => t,
                    _ => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(padded);
                        drop(led);
                        return Err(self.fail_gpu(
                            gpu_lost("texture gpu storage missing"),
                            crate::diagnostics::GpuOperation::Upload,
                            Some(&label),
                            Some(padded),
                            Some(current),
                            budget,
                        ));
                    }
                };
                let encoder_label = self
                    .stage_encoder_label("spirula:gpu:encoder:upload-texture", "upload-texture");
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some(&encoder_label),
                });
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(bpr),
                            rows_per_image: Some(height),
                        },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                led.pending_commands.push(PendingGpuCommand {
                    command: encoder.finish(),
                    staging_id: Some(staging_id),
                });
                led.stagings.insert(
                    staging_id,
                    StagingEntry {
                        accounted: padded,
                        reusable: false,
                        kind: StagingKind::Upload,
                        gpu: Some(GpuBuffer::Wgpu(staging)),
                        mapped_ready: false,
                        abandon_when_complete: false,
                        pending_hold_on: Some(PendingHoldTarget::Texture(handle.id())),
                    },
                );
            }
            None => {
                if let Some(TextureEntry {
                    gpu:
                        Some(GpuTexture::Synthetic {
                            data,
                            bytes_per_row,
                            ..
                        }),
                    ..
                }) = led.textures.get_mut(&handle.id())
                {
                    let pitch = *bytes_per_row as usize;
                    for y in 0..height as usize {
                        let src = y * row_logical;
                        let dst = y * pitch;
                        data[dst..dst + row_logical]
                            .copy_from_slice(&pixels[src..src + row_logical]);
                    }
                }
                led.stagings.insert(
                    staging_id,
                    StagingEntry {
                        accounted: padded,
                        reusable: false,
                        kind: StagingKind::Upload,
                        gpu: Some(GpuBuffer::Synthetic(vec![])),
                        mapped_ready: false,
                        abandon_when_complete: false,
                        pending_hold_on: Some(PendingHoldTarget::Texture(handle.id())),
                    },
                );
            }
        }
        led.pending_staging.push(staging_id);
        led.note_pending_texture(handle.id());
        self.work_counters.upload_bytes = self.work_counters.upload_bytes.saturating_add(logical);
        if let (Some(start), Some(capture)) = (trace_start, &mut self.stage_timing) {
            capture.record_host_stage("upload_encode_host", start);
        }
        Ok(())
    }

    /// Encode device→staging readback for a buffer range; map after wait.
    pub fn readback_buffer(
        &mut self,
        handle: &BufferHandle,
        offset: u64,
        size: u64,
    ) -> Result<ReadbackTicket, DomainError> {
        let trace_start = self
            .stage_timing
            .as_ref()
            .map(|_| std::time::Instant::now());
        self.require_live()?;
        check_copy_buffer_align(offset, size)?;
        self.ensure_staging_fits_device(size)?;
        let mut led = self.resource_ledger.lock().expect("ledger");
        led.ensure_live(handle.context_id(), handle.generation())?;
        let entry = led
            .buffers
            .get(&handle.id())
            .ok_or_else(|| inp("unknown buffer handle", "buffer"))?;
        if !entry.usage.copy_src {
            return Err(inp("buffer missing copy_src for readback", "usage"));
        }
        let label = entry.label.clone();
        let end = offset
            .checked_add(size)
            .ok_or_else(|| range_err("readback offset+size overflow"))?;
        if end > entry.size {
            return Err(range_err("readback range exceeds buffer size"));
        }
        let reusable = size <= led.training_reuse_limit;
        let reused = if reusable {
            led.take_training_buffer(TrainingBufferKind::Readback, size)
        } else {
            None
        };
        if reused.is_none()
            && let Err(e) = led.reserve(size)
        {
            let current = led.tracker.current_bytes();
            let budget = led.budget_limit;
            drop(led);
            return Err(self.fail_gpu(
                e,
                crate::diagnostics::GpuOperation::Readback,
                Some(&label),
                Some(size),
                Some(current),
                budget,
            ));
        }
        let staging_id = NEXT_RESOURCE_ID.fetch_add(1, Ordering::SeqCst);

        match self.backend_device_queue() {
            Some((device, _)) => {
                let staging = match reused {
                    Some(GpuBuffer::Wgpu(buffer)) => Ok(buffer),
                    Some(GpuBuffer::Synthetic(_)) => {
                        unreachable!("readback cache holds device buffers")
                    }
                    None => wgpu_scoped(
                        &device,
                        crate::diagnostics::ScopeClass::Resource,
                        None,
                        || {
                            device.create_buffer(&wgpu::BufferDescriptor {
                                label: Some("spirula:gpu:buffer:readback-staging"),
                                size,
                                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                                mapped_at_creation: false,
                            })
                        },
                    ),
                };
                let staging = match staging {
                    Ok(b) => b,
                    Err(e) => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(size);
                        drop(led);
                        return Err(self.fail_gpu(
                            e,
                            crate::diagnostics::GpuOperation::Readback,
                            Some(&label),
                            Some(size),
                            Some(current),
                            budget,
                        ));
                    }
                };
                let src = match led.buffers.get(&handle.id()).and_then(|e| e.gpu.as_ref()) {
                    Some(GpuBuffer::Wgpu(b)) => b,
                    _ => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(size);
                        drop(led);
                        return Err(self.fail_gpu(
                            gpu_lost("buffer gpu storage missing"),
                            crate::diagnostics::GpuOperation::Readback,
                            Some(&label),
                            Some(size),
                            Some(current),
                            budget,
                        ));
                    }
                };
                let encoder_label = self
                    .stage_encoder_label("spirula:gpu:encoder:readback-buffer", "readback-buffer");
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some(&encoder_label),
                });
                encoder.copy_buffer_to_buffer(src, offset, &staging, 0, size);
                led.pending_commands.push(PendingGpuCommand {
                    command: encoder.finish(),
                    staging_id: Some(staging_id),
                });
                led.stagings.insert(
                    staging_id,
                    StagingEntry {
                        accounted: size,
                        reusable,
                        kind: StagingKind::Readback {
                            logical_len: size,
                            texture_pitch: None,
                        },
                        gpu: Some(GpuBuffer::Wgpu(staging)),
                        mapped_ready: false,
                        abandon_when_complete: false,
                        pending_hold_on: Some(PendingHoldTarget::Buffer(handle.id())),
                    },
                );
            }
            None => {
                let data = match led.buffers.get(&handle.id()).and_then(|e| e.gpu.as_ref()) {
                    Some(GpuBuffer::Synthetic(v)) => {
                        v[offset as usize..(offset + size) as usize].to_vec()
                    }
                    _ => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(size);
                        drop(led);
                        return Err(self.fail_gpu(
                            gpu_lost("buffer gpu storage missing"),
                            crate::diagnostics::GpuOperation::Readback,
                            Some(&label),
                            Some(size),
                            Some(current),
                            budget,
                        ));
                    }
                };
                led.stagings.insert(
                    staging_id,
                    StagingEntry {
                        accounted: size,
                        reusable: false,
                        kind: StagingKind::Readback {
                            logical_len: size,
                            texture_pitch: None,
                        },
                        gpu: Some(GpuBuffer::Synthetic(data)),
                        mapped_ready: false,
                        abandon_when_complete: false,
                        pending_hold_on: Some(PendingHoldTarget::Buffer(handle.id())),
                    },
                );
            }
        }
        led.pending_staging.push(staging_id);
        led.note_pending_buffer(handle.id());
        if let (Some(start), Some(capture)) = (trace_start, &mut self.stage_timing) {
            capture.record_host_stage("readback_encode_host", start);
        }
        Ok(ReadbackTicket {
            inner: Arc::new(ReadbackTicketInner {
                context_id: self.id(),
                generation: self.generation(),
                staging_id,
                logical_len: size,
                texture_pitch: None,
                ledger: self.ledger_arc(),
                consumed: AtomicBool::new(false),
            }),
        })
    }

    pub fn readback_texture_rgba8(
        &mut self,
        handle: &TextureHandle,
    ) -> Result<ReadbackTicket, DomainError> {
        let trace_start = self
            .stage_timing
            .as_ref()
            .map(|_| std::time::Instant::now());
        self.require_live()?;
        let mut led = self.resource_ledger.lock().expect("ledger");
        led.ensure_live(handle.context_id(), handle.generation())?;
        let (width, height, usage_ok, label) = {
            let e = led
                .textures
                .get(&handle.id())
                .ok_or_else(|| inp("unknown texture handle", "texture"))?;
            (e.width, e.height, e.usage.copy_src, e.label.clone())
        };
        if !usage_ok {
            return Err(inp("texture missing copy_src for readback", "usage"));
        }
        let bpr = rgba8_bytes_per_row(width)?;
        let padded = rgba8_padded_bytes(width, height)?;
        let logical = rgba8_logical_bytes(width, height)?;
        self.ensure_staging_fits_device(padded)?;
        if let Err(e) = led.reserve(padded) {
            let current = led.tracker.current_bytes();
            let budget = led.budget_limit;
            drop(led);
            return Err(self.fail_gpu(
                e,
                crate::diagnostics::GpuOperation::Readback,
                Some(&label),
                Some(padded),
                Some(current),
                budget,
            ));
        }
        let staging_id = NEXT_RESOURCE_ID.fetch_add(1, Ordering::SeqCst);

        match self.backend_device_queue() {
            Some((device, _)) => {
                let staging = match wgpu_scoped(
                    &device,
                    crate::diagnostics::ScopeClass::Resource,
                    None,
                    || {
                        device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("spirula:gpu:buffer:tex-readback-staging"),
                            size: padded,
                            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                            mapped_at_creation: false,
                        })
                    },
                ) {
                    Ok(b) => b,
                    Err(e) => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(padded);
                        drop(led);
                        return Err(self.fail_gpu(
                            e,
                            crate::diagnostics::GpuOperation::Readback,
                            Some(&label),
                            Some(padded),
                            Some(current),
                            budget,
                        ));
                    }
                };
                let tex = match led.textures.get(&handle.id()).and_then(|e| e.gpu.as_ref()) {
                    Some(GpuTexture::Wgpu(t)) => t,
                    _ => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(padded);
                        drop(led);
                        return Err(self.fail_gpu(
                            gpu_lost("texture gpu storage missing"),
                            crate::diagnostics::GpuOperation::Readback,
                            Some(&label),
                            Some(padded),
                            Some(current),
                            budget,
                        ));
                    }
                };
                let encoder_label = self.stage_encoder_label(
                    "spirula:gpu:encoder:readback-texture",
                    "readback-texture",
                );
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some(&encoder_label),
                });
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(bpr),
                            rows_per_image: Some(height),
                        },
                    },
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                led.pending_commands.push(PendingGpuCommand {
                    command: encoder.finish(),
                    staging_id: Some(staging_id),
                });
                led.stagings.insert(
                    staging_id,
                    StagingEntry {
                        accounted: padded,
                        reusable: false,
                        kind: StagingKind::Readback {
                            logical_len: logical,
                            texture_pitch: Some((bpr, height)),
                        },
                        gpu: Some(GpuBuffer::Wgpu(staging)),
                        mapped_ready: false,
                        abandon_when_complete: false,
                        pending_hold_on: Some(PendingHoldTarget::Texture(handle.id())),
                    },
                );
            }
            None => {
                let data = match led.textures.get(&handle.id()).and_then(|e| e.gpu.as_ref()) {
                    Some(GpuTexture::Synthetic { data, .. }) => data.clone(),
                    _ => {
                        let current = led.tracker.current_bytes();
                        let budget = led.budget_limit;
                        led.release(padded);
                        drop(led);
                        return Err(self.fail_gpu(
                            gpu_lost("texture gpu storage missing"),
                            crate::diagnostics::GpuOperation::Readback,
                            Some(&label),
                            Some(padded),
                            Some(current),
                            budget,
                        ));
                    }
                };
                led.stagings.insert(
                    staging_id,
                    StagingEntry {
                        accounted: padded,
                        reusable: false,
                        kind: StagingKind::Readback {
                            logical_len: logical,
                            texture_pitch: Some((bpr, height)),
                        },
                        gpu: Some(GpuBuffer::Synthetic(data)),
                        mapped_ready: false,
                        abandon_when_complete: false,
                        pending_hold_on: Some(PendingHoldTarget::Texture(handle.id())),
                    },
                );
            }
        }
        led.pending_staging.push(staging_id);
        led.note_pending_texture(handle.id());
        if let (Some(start), Some(capture)) = (trace_start, &mut self.stage_timing) {
            capture.record_host_stage("readback_encode_host", start);
        }
        Ok(ReadbackTicket {
            inner: Arc::new(ReadbackTicketInner {
                context_id: self.id(),
                generation: self.generation(),
                staging_id,
                logical_len: logical,
                texture_pitch: Some((bpr, height)),
                ledger: self.ledger_arc(),
                consumed: AtomicBool::new(false),
            }),
        })
    }

    /// Submit all pending encoded copies. Does not wait.
    pub fn submit(&mut self) -> Result<SubmissionHandle, DomainError> {
        let timing = self.stage_timing_active().then(std::time::Instant::now);
        self.require_live()?;
        // Synthetic probes fail *before* mutating pending→inflight ownership.
        if self.take_submit_inject() {
            return Err(self.fail_gpu(
                submit_err("injected submit failure"),
                crate::diagnostics::GpuOperation::Submit,
                None,
                None,
                None,
                None,
            ));
        }
        if let Some(inj) = self.take_scope_inject() {
            return Err(self.fail_gpu(
                inj.into_domain_error(crate::diagnostics::ScopeClass::Submit),
                crate::diagnostics::GpuOperation::Submit,
                None,
                None,
                None,
                None,
            ));
        }
        let post_inject = self.take_post_submit_scope_inject();
        let post_oom_meta = post_inject
            .as_ref()
            .map(crate::diagnostics::ScopeErrorInject::oom_meta)
            .unwrap_or((None, None, None));

        let mut led = self.resource_ledger.lock().expect("ledger");
        let sub_id = NEXT_SUBMISSION_ID.fetch_add(1, Ordering::SeqCst);
        led.record_locked(0, sub_id);
        let staging_ids = std::mem::take(&mut led.pending_staging);
        let buffer_ids = std::mem::take(&mut led.pending_buffers);
        let texture_ids = std::mem::take(&mut led.pending_textures);
        for sid in &staging_ids {
            if let Some(st) = led.stagings.get_mut(sid) {
                st.pending_hold_on = None;
            }
        }
        let backend = self.backend_device_queue();
        let mut clear = None;
        // Each reference owns a hold. Only the last reference to a recycled
        // lease encodes its clear, ahead of the entire batch. Keep needs_clear
        // set until submission succeeds so a failed scope can be retried.
        for id in &buffer_ids {
            let Some(buffer) = led.buffers.get_mut(id) else {
                continue;
            };
            buffer.pending_hold = buffer.pending_hold.saturating_sub(1);
            buffer.inflight = buffer.inflight.saturating_add(1);
            if buffer.pending_hold == 0
                && buffer.needs_clear
                && let Some((device, _)) = &backend
                && let Some(GpuBuffer::Wgpu(gpu)) = &buffer.gpu
            {
                let encoder = clear.get_or_insert_with(|| {
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("spirula:gpu:encoder:training-buffer-clear"),
                    })
                });
                encoder.clear_buffer(gpu, 0, Some(buffer.size));
                if let Some(capture) = &mut self.stage_timing {
                    capture.record_training_clear(buffer.size);
                }
            }
        }
        for id in &texture_ids {
            if let Some(t) = led.textures.get_mut(id) {
                t.pending_hold = t.pending_hold.saturating_sub(1);
                t.inflight = t.inflight.saturating_add(1);
            }
        }

        let (wgpu_index, scope_err) = match backend {
            Some((device, queue)) => {
                let cmds = std::mem::take(&mut led.pending_commands);
                let buffers = clear
                    .into_iter()
                    .map(wgpu::CommandEncoder::finish)
                    .chain(cmds.into_iter().map(|c| c.command));
                // Host error scopes around submit (runtime-contracts §6.3).
                // queue.submit accepts work before scope pop — keep the index so
                // the returned handle can wait/reap even when scopes report.
                let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let index = queue.submit(buffers);
                let validation = pollster::block_on(validation_scope.pop());
                let oom = pollster::block_on(oom_scope.pop());
                let mut err = validation.or(oom).map(|e| {
                    crate::diagnostics::map_wgpu_scope_error(
                        e,
                        crate::diagnostics::ScopeClass::Submit,
                    )
                });
                if err.is_none() && post_inject.is_none() {
                    for id in &buffer_ids {
                        if let Some(buffer) = led.buffers.get_mut(id) {
                            buffer.needs_clear = false;
                        }
                    }
                }
                if err.is_none()
                    && let Some(inj) = post_inject
                {
                    err = Some(inj.into_domain_error(crate::diagnostics::ScopeClass::Submit));
                }
                (Some(index), err)
            }
            None => {
                led.pending_commands.clear();
                // Synthetic: no host queue; post-submit inject still latches a
                // waitable handle with canonical failure.
                let err = post_inject
                    .map(|inj| inj.into_domain_error(crate::diagnostics::ScopeClass::Submit));
                (None, err)
            }
        };

        let (req, cur, bud) = post_oom_meta;
        let latched_failure = scope_err.map(|err| {
            crate::diagnostics::enrich_gpu_error(
                err,
                crate::diagnostics::GpuOperation::Submit,
                None,
                req,
                cur,
                bud,
            )
        });

        if let (Some(started), Some(capture)) = (timing, &mut self.stage_timing)
            && latched_failure.is_none()
        {
            let readbacks = staging_ids.iter().copied().filter(|id| {
                led.stagings
                    .get(id)
                    .is_some_and(|staging| matches!(staging.kind, StagingKind::Readback { .. }))
            });
            capture.mark_submitted(
                sub_id,
                self.work_counters.upload_bytes,
                led.timing.as_ref(),
                readbacks,
                started,
            );
        }
        if led.raster_member() {
            trace(404, &[sub_id, latched_failure.is_some() as u64]);
        }
        led.submissions.insert(
            sub_id,
            SubmissionEntry {
                staging_ids,
                buffer_ids,
                texture_ids,
                wgpu_index,
                completed: false,
                scope_failure: latched_failure.as_ref().map(DomainError::without_source),
            },
        );
        led.record_locked(1, sub_id);
        drop(led);

        if latched_failure.is_some() && self.stage_timing.take().is_some() {
            self.ledger_arc()
                .lock()
                .expect("ledger")
                .take_resource_timing();
        }
        let handle = SubmissionHandle {
            context_id: self.id(),
            generation: self.generation(),
            id: sub_id,
        };

        if let Some(ref err) = latched_failure {
            // Diagnostic may be ring-evicted; SubmissionEntry keeps the failure.
            self.record_error_diagnostic(
                err,
                crate::diagnostics::GpuOperation::Submit,
                None,
                req,
                cur,
                bud,
            );
        }

        self.work_counters.submissions = self.work_counters.submissions.saturating_add(1);
        Ok(handle)
    }

    /// Wait for a submission. `timeout` `None` waits indefinitely (host).
    ///
    /// On timeout the submission stays incomplete: staging/resources and their
    /// accounted bytes are retained so a later `wait` (or context teardown)
    /// can finish safely. Timeout is not a free/reclaim signal.
    ///
    /// After GPU sync completes the submission is **reaped**. If submit latched
    /// a post-submit scope failure (`SP-GPU-003`/`SP-GPU-004`), wait returns
    /// that canonical Err **after** reclaim (readbacks are not marked
    /// `mapped_ready`). Device loss delivered by this wait's own `device.poll`
    /// is observed before reclaim/Ok and returns `SP-GPU-002` (resources freed
    /// only via Lost teardown).
    pub fn wait(
        &mut self,
        submission: SubmissionHandle,
        timeout: Option<Duration>,
    ) -> Result<(), DomainError> {
        let timing = self
            .stage_timing_active()
            .then(|| (submission.id, Instant::now()));
        crate::diagnostics::raster_window::begin_wait(self, submission, timeout);
        let result = self.wait_submission(submission, timeout);
        crate::diagnostics::raster_window::end_wait(submission, result.is_ok());
        result?;
        self.work_counters.waits = self.work_counters.waits.saturating_add(1);
        if let (Some((id, started)), Some(capture)) = (timing, &mut self.stage_timing) {
            capture.record_wait(id, started);
        }
        Ok(())
    }

    fn wait_submission(
        &mut self,
        submission: SubmissionHandle,
        timeout: Option<Duration>,
    ) -> Result<(), DomainError> {
        self.poll_host_lost();
        if self.status() != ContextStatus::Live {
            return Err(handle_unavailable(self.status()));
        }
        let mut led = self.resource_ledger.lock().expect("ledger");
        led.ensure_live(submission.context_id, submission.generation)?;
        led.record_locked(2, submission.id);
        if led.inject_wait_timeout {
            led.inject_wait_timeout = false;
            // Release the ledger so unrelated handles may Drop during the
            // unlocked window (same as a real poll); this submission is kept
            // (including any latched scope_failure) for a later wait.
            drop(led);
            for _ in 0..64 {
                std::thread::yield_now();
            }
            return Err(self.fail_gpu(
                submit_err(
                    "submission wait timed out (caller deadline; in-flight staging retained)",
                ),
                crate::diagnostics::GpuOperation::Wait,
                None,
                None,
                None,
                None,
            ));
        }
        let entry = led
            .submissions
            .get_mut(&submission.id)
            .ok_or_else(|| inp("unknown submission handle", "submission"))?;
        if entry.completed {
            // Should not linger after reap; treat as unknown if somehow present.
            led.submissions.remove(&submission.id);
            return Ok(());
        }

        if let Some(index) = entry.wgpu_index.clone() {
            let device = match self.backend_device_queue() {
                Some((d, _)) => d,
                None => return Err(gpu_lost("device missing during wait")),
            };
            // Drop ledger lock across poll (lost callback may need the mutex;
            // unrelated BufferHandle/TextureHandle/ReadbackTicket Drop is legal).
            drop(led);
            let poll = device.poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout,
            });
            // Host Destroyed/lost callbacks fire during poll — Lost wins over
            // latched scope failure / Ok.
            self.poll_host_lost();
            if self.status() != ContextStatus::Live {
                return Err(handle_unavailable(self.status()));
            }
            let mut led = self.resource_ledger.lock().expect("ledger");
            match poll {
                Ok(_) => {}
                Err(wgpu::PollError::Timeout) => {
                    drop(led);
                    return Err(self.fail_gpu(
                        submit_err(
                            "submission wait timed out (caller deadline; in-flight staging retained)",
                        ),
                        crate::diagnostics::GpuOperation::Wait,
                        None,
                        None,
                        None,
                        None,
                    ));
                }
                Err(other) => {
                    drop(led);
                    return Err(self.fail_gpu(
                        submit_err(format!("submission wait failed: {other}")),
                        crate::diagnostics::GpuOperation::Wait,
                        None,
                        None,
                        None,
                        None,
                    ));
                }
            }
            led.ensure_live(submission.context_id, submission.generation)?;
            let entry = led
                .submissions
                .get_mut(&submission.id)
                .ok_or_else(|| inp("unknown submission handle", "submission"))?;
            if entry.completed {
                led.submissions.remove(&submission.id);
                return Ok(());
            }

            let staging_ids = std::mem::take(&mut entry.staging_ids);
            let buffer_ids = std::mem::take(&mut entry.buffer_ids);
            let texture_ids = std::mem::take(&mut entry.texture_ids);
            let scope_failure = entry.scope_failure.take();
            led.submissions.remove(&submission.id);
            let failed = scope_failure.is_some();
            self.finish_wait_locked(&mut led, staging_ids, buffer_ids, texture_ids, failed)?;
            led.record_locked(3, submission.id);
            drop(led);
            return match scope_failure {
                Some(err) => Err(err),
                None => Ok(()),
            };
        }

        // Synthetic / no wgpu index: complete immediately.
        let staging_ids = std::mem::take(&mut entry.staging_ids);
        let buffer_ids = std::mem::take(&mut entry.buffer_ids);
        let texture_ids = std::mem::take(&mut entry.texture_ids);
        let scope_failure = entry.scope_failure.take();
        led.submissions.remove(&submission.id);
        let failed = scope_failure.is_some();
        self.finish_wait_locked(&mut led, staging_ids, buffer_ids, texture_ids, failed)?;
        led.record_locked(3, submission.id);
        drop(led);
        match scope_failure {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn finish_wait_locked(
        &self,
        led: &mut ResourceLedger,
        staging_ids: Vec<u64>,
        buffer_ids: Vec<u64>,
        texture_ids: Vec<u64>,
        submission_failed: bool,
    ) -> Result<(), DomainError> {
        for sid in staging_ids {
            if let Some(st) = led.stagings.get_mut(&sid) {
                match st.kind {
                    StagingKind::Upload => {
                        st.reusable &= !submission_failed;
                        led.free_staging(sid);
                    }
                    StagingKind::Readback { .. } => {
                        // Failed submissions must not become successful maps.
                        if submission_failed || st.abandon_when_complete {
                            st.reusable &= !submission_failed;
                            led.free_staging(sid);
                        } else {
                            st.mapped_ready = true;
                        }
                    }
                }
            }
        }
        for id in &buffer_ids {
            if let Some(b) = led.buffers.get_mut(id) {
                b.inflight = b.inflight.saturating_sub(1);
            }
        }
        for id in &texture_ids {
            if let Some(t) = led.textures.get_mut(id) {
                t.inflight = t.inflight.saturating_sub(1);
            }
        }
        let reclaim_b: Vec<u64> = buffer_ids
            .into_iter()
            .filter(|id| {
                led.buffers.get(id).is_some_and(|b| {
                    b.destroy_pending
                        && b.inflight == 0
                        && b.pending_hold == 0
                        && b.handle_refs == 0
                })
            })
            .collect();
        for id in reclaim_b {
            led.reclaim_buffer(id);
        }
        let reclaim_t: Vec<u64> = texture_ids
            .into_iter()
            .filter(|id| {
                led.textures.get(id).is_some_and(|t| {
                    t.destroy_pending
                        && t.inflight == 0
                        && t.pending_hold == 0
                        && t.handle_refs == 0
                })
            })
            .collect();
        for id in reclaim_t {
            led.reclaim_texture(id);
        }
        Ok(())
    }

    /// Map a completed readback ticket into tightly packed host bytes.
    ///
    /// Borrows the ticket: not-ready / deadline `Err` keeps ownership so Drop or
    /// a later map can still reclaim. Requires a prior successful `wait`
    /// (`mapped_ready`). Staging is freed only after a successful map, ticket
    /// abandon (Drop), definitive post-GPU map failure that retires the staging,
    /// or context teardown.
    pub fn map_readback(&mut self, ticket: &ReadbackTicket) -> Result<Vec<u8>, DomainError> {
        let timing = self.stage_timing_active().then(std::time::Instant::now);
        self.require_live()?;
        if ticket.inner.consumed.load(Ordering::SeqCst) {
            return Err(inp(
                "readback ticket already consumed by a successful map",
                "readback",
            ));
        }
        let staging_id = ticket.inner.staging_id;
        let logical_len = ticket.inner.logical_len;
        let texture_pitch = ticket.inner.texture_pitch;
        let mut led = self.resource_ledger.lock().expect("ledger");
        led.ensure_live(ticket.inner.context_id, ticket.inner.generation)?;
        led.record_locked(7, staging_id);
        let ready = led
            .stagings
            .get(&staging_id)
            .map(|s| s.mapped_ready)
            .ok_or_else(|| inp("unknown readback ticket", "readback"))?;
        if !ready {
            return Err(inp(
                "readback staging not ready; wait for submission first (GPU work not confirmed complete)",
                "readback",
            ));
        }
        // Consume inject flag up front; host path still issues map_async then cancels.
        if led.raster_member() {
            trace(405, &[staging_id]);
        }
        let force_deadline = led.inject_map_deadline;
        if force_deadline {
            led.inject_map_deadline = false;
        }

        let st = led
            .stagings
            .get_mut(&staging_id)
            .ok_or_else(|| inp("unknown readback ticket", "readback"))?;
        let padded = match st.gpu.take() {
            Some(GpuBuffer::Wgpu(buf)) => {
                let slice = buf.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                drop(led);
                let device = self
                    .backend_device_queue()
                    .ok_or_else(|| gpu_lost("device missing during map"))?
                    .0;

                let map_result = if force_deadline {
                    Err("map_async timed out".to_string())
                } else {
                    let start = Instant::now();
                    loop {
                        let _ = device.poll(wgpu::PollType::Poll);
                        match rx.try_recv() {
                            Ok(Ok(())) => break Ok(()),
                            Ok(Err(e)) => break Err(format!("map_async failed: {e}")),
                            Err(std::sync::mpsc::TryRecvError::Empty) => {
                                if start.elapsed() > Duration::from_secs(30) {
                                    break Err("map_async timed out".into());
                                }
                                std::thread::yield_now();
                            }
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                                break Err("map_async channel disconnected".into());
                            }
                        }
                    }
                };
                // Poll may have delivered device-lost; observe before choosing map Err/Ok.
                self.poll_host_lost();
                if self.status() != ContextStatus::Live {
                    // Restore staging for teardown/drop reclaim; do not invent map success.
                    let mut led = self.resource_ledger.lock().expect("ledger");
                    if let Some(st) = led.stagings.get_mut(&staging_id) {
                        st.gpu = Some(GpuBuffer::Wgpu(buf));
                    }
                    drop(led);
                    return Err(handle_unavailable(self.status()));
                }
                match map_result {
                    Ok(()) => {
                        let data = match slice.get_mapped_range() {
                            Ok(view) => view.to_vec(),
                            Err(e) => {
                                // Mapped but range failed: unmap to Idle before restore/retry.
                                buf.unmap();
                                let mut led = self.resource_ledger.lock().expect("ledger");
                                if let Some(st) = led.stagings.get_mut(&staging_id) {
                                    st.gpu = Some(GpuBuffer::Wgpu(buf));
                                }
                                drop(led);
                                return Err(self.fail_gpu(
                                    submit_err(format!("get_mapped_range failed: {e}")),
                                    crate::diagnostics::GpuOperation::Map,
                                    None,
                                    None,
                                    None,
                                    None,
                                ));
                            }
                        };
                        buf.unmap();
                        let mut led = self.resource_ledger.lock().expect("ledger");
                        if let Some(st) = led.stagings.get_mut(&staging_id) {
                            st.gpu = Some(GpuBuffer::Wgpu(buf));
                        }
                        led.free_staging(staging_id);
                        ticket.inner.consumed.store(true, Ordering::SeqCst);
                        data
                    }
                    Err(msg) if msg.contains("timed out") => {
                        // Bounded cancel: unmap terminates pending map_async
                        // (Waiting→Idle + MapAborted). Do **not** wait on rx.
                        buf.unmap();
                        let _ = device.poll(wgpu::PollType::Poll);
                        let _ = rx.try_recv(); // MapAborted or empty — never block
                        self.poll_host_lost();
                        if self.status() != ContextStatus::Live {
                            let mut led = self.resource_ledger.lock().expect("ledger");
                            if let Some(st) = led.stagings.get_mut(&staging_id) {
                                st.gpu = Some(GpuBuffer::Wgpu(buf));
                            }
                            drop(led);
                            return Err(handle_unavailable(self.status()));
                        }
                        let mut led = self.resource_ledger.lock().expect("ledger");
                        if let Some(st) = led.stagings.get_mut(&staging_id) {
                            st.gpu = Some(GpuBuffer::Wgpu(buf));
                        }
                        drop(led);
                        return Err(self.fail_gpu(
                            submit_err(format!(
                                "{msg} (staging retained idle for retry; pending map cancelled via unmap)"
                            )),
                            crate::diagnostics::GpuOperation::Map,
                            None,
                            None,
                            None,
                            None,
                        ));
                    }
                    Err(msg) if msg.contains("disconnected") => {
                        let mut led = self.resource_ledger.lock().expect("ledger");
                        if let Some(st) = led.stagings.get_mut(&staging_id) {
                            st.gpu = Some(GpuBuffer::Wgpu(buf));
                        }
                        drop(led);
                        return Err(self.fail_gpu(
                            submit_err(format!(
                                "{msg} (staging retained; GPU copy already complete)"
                            )),
                            crate::diagnostics::GpuOperation::Map,
                            None,
                            None,
                            None,
                            None,
                        ));
                    }
                    Err(msg) => {
                        // Definitive map failure after GPU copy complete: retire staging.
                        let mut led = self.resource_ledger.lock().expect("ledger");
                        if let Some(st) = led.stagings.remove(&staging_id) {
                            led.release(st.accounted);
                        }
                        ticket.inner.consumed.store(true, Ordering::SeqCst);
                        // buf drops without unmap if never mapped — ok for failed map_async
                        drop(buf);
                        drop(led);
                        return Err(self.fail_gpu(
                            submit_err(msg),
                            crate::diagnostics::GpuOperation::Map,
                            None,
                            None,
                            None,
                            None,
                        ));
                    }
                }
            }
            Some(GpuBuffer::Synthetic(data)) => {
                if force_deadline {
                    // No map_async on synthetic; restore and return deadline Err.
                    st.gpu = Some(GpuBuffer::Synthetic(data));
                    drop(led);
                    return Err(self.fail_gpu(
                        submit_err("map_readback deadline (staging retained for retry)"),
                        crate::diagnostics::GpuOperation::Map,
                        None,
                        None,
                        None,
                        None,
                    ));
                }
                let accounted = st.accounted;
                led.stagings.remove(&staging_id);
                led.release(accounted);
                ticket.inner.consumed.store(true, Ordering::SeqCst);
                data
            }
            None => return Err(gpu_lost("readback staging missing")),
        };

        let payload = if let Some((bpr, height)) = texture_pitch {
            let row_logical = (logical_len / u64::from(height)) as usize;
            let mut out = Vec::with_capacity(logical_len as usize);
            let pitch = bpr as usize;
            for y in 0..height as usize {
                let start = y * pitch;
                out.extend_from_slice(&padded[start..start + row_logical]);
            }
            out
        } else {
            padded
        };
        self.work_counters.readback_bytes = self
            .work_counters
            .readback_bytes
            .saturating_add(payload.len() as u64);
        self.work_counters.readback_maps = self.work_counters.readback_maps.saturating_add(1);
        if let (Some(start), Some(capture)) = (timing, &mut self.stage_timing) {
            capture.record_map(staging_id, payload.len() as u64, start);
        }
        Ok(payload)
    }

    fn require_live(&mut self) -> Result<(), DomainError> {
        self.poll_host_lost();
        if self.status() != ContextStatus::Live {
            return Err(handle_unavailable(self.status()));
        }
        Ok(())
    }
}

fn reusable_training_buffer(size: u64, usage: BufferUsage, reuse_limit: u64) -> bool {
    usage.copy_dst && size.is_multiple_of(COPY_BUFFER_ALIGNMENT) && size <= reuse_limit
}

fn training_buffer_capacity(
    size: u64,
    usage: BufferUsage,
    reuse_limit: u64,
    device_limit: u64,
) -> u64 {
    const GRANULARITY: u64 = 4 << 20;
    if size < GRANULARITY || !reusable_training_buffer(size, usage, reuse_limit) {
        return size;
    }
    size.div_ceil(GRANULARITY)
        .checked_mul(GRANULARITY)
        .filter(|&bytes| bytes <= device_limit.min(reuse_limit))
        .unwrap_or(size)
}

fn map_upload_staging(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<(), DomainError> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Write, move |result| {
            let _ = tx.send(result);
        });
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let _ = device.poll(wgpu::PollType::Poll);
        match rx.try_recv() {
            Ok(result) => {
                return result
                    .map_err(|err| submit_err(format!("map upload staging failed: {err}")));
            }
            Err(std::sync::mpsc::TryRecvError::Empty) if Instant::now() < deadline => {
                std::thread::yield_now();
            }
            Err(err) => {
                buffer.unmap();
                return Err(submit_err(format!(
                    "map upload staging did not complete: {err}"
                )));
            }
        }
    }
}

fn handle_unavailable(status: ContextStatus) -> DomainError {
    gpu_lost(match status {
        ContextStatus::Lost => "device lost; resources unavailable",
        ContextStatus::Closed => "context closed; resources unavailable",
        ContextStatus::CreateFailed => "create failed; resources unavailable",
        ContextStatus::Live => "context not live; resources unavailable",
    })
}
