//! Source-backed sampler issue / complete / consume / commit trace.
//!
//! Distinguishes the four orders documented for pinned DataManager DISK vs CPU
//! paths (`docs/phase-5/sampling-order-evidence.md`). Does not switch the
//! default worker; callers opt in. Progressive / deficit / auxiliary schedules
//! that lack fixture coverage are rejected at admission.
use crate::bounded_loader::SamplerState;
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("sampler trace error message")
        .with_context(ContextKey::Field, field)
        .expect("sampler trace field")
}

fn copy_issue_ids(ids: &[usize], cancel: &CancelToken) -> Result<Vec<usize>, DomainError> {
    cancel.check()?;
    let mut out = Vec::new();
    out.try_reserve_exact(ids.len()).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "frame_ids",
            "issued frame IDs reserve failed",
        )
    })?;
    if out.capacity() != ids.len() {
        return Err(err(
            ErrorCode::AllocationFailed,
            "frame_ids",
            "issued ID capacity exceeds bound",
        ));
    }
    for chunk in ids.chunks(256) {
        cancel.check()?;
        out.extend_from_slice(chunk);
    }
    cancel.check()?;
    Ok(out)
}

/// How completion relates to issue order. Reference DISK can complete out of
/// issue order; Rust ordered prefetch is an explicit enhancement, not claimed
/// DISK equivalence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionPolicy {
    /// Completions arrive in issue order (CPU sync materialize).
    IssueOrdered,
    /// Completions may arrive in any order of in-flight issued frames (DISK
    /// ready queue). Consume still follows completion order, not issue order.
    DiskReadyQueue,
}

/// One observed boundary event. Frame IDs are dataset indices.
#[derive(Clone, Debug, PartialEq)]
pub enum SamplerTraceEvent {
    Issued {
        logical_step: u64,
        epoch: u64,
        cursor_before: usize,
        frame_ids: Vec<usize>,
        slot: u32,
        divisor: i32,
    },
    Completed {
        logical_step: u64,
        frame_id: usize,
        completion_seq: u64,
    },
    Consumed {
        logical_step: u64,
        frame_id: usize,
        consume_seq: u64,
    },
    CommittedSuccess {
        logical_step: u64,
        epoch: u64,
        cursor_after: usize,
        frame_ids: Vec<usize>,
    },
    /// Failed or cancelled before commit; committed cursor/step must not move.
    Aborted { logical_step: u64, reason: String },
}

impl SamplerTraceEvent {
    /// Host bytes for this event, charging `Vec`/`String` **capacities** so
    /// spare caller buffers cannot hide under a short `len`.
    pub fn retained_host_bytes(&self) -> u64 {
        const BASE: u64 = 64;
        match self {
            Self::Issued { frame_ids, .. } | Self::CommittedSuccess { frame_ids, .. } => {
                BASE.saturating_add((frame_ids.capacity() as u64).saturating_mul(16))
            }
            Self::Completed { .. } | Self::Consumed { .. } => BASE.saturating_add(24),
            Self::Aborted { reason, .. } => BASE.saturating_add(reason.capacity() as u64),
        }
    }
}

/// Caller-supplied or owned bounded ring. Capacity is event slots, not bytes.
#[derive(Debug)]
pub struct BoundedSamplerTraceSink {
    capacity: usize,
    events: VecDeque<SamplerTraceEvent>,
    dropped: u64,
    /// Ring storage charge with no events (actual reserved deque slots).
    empty_retained_bytes: u64,
    retained_bytes: u64,
    max_retained_bytes: u64,
}

impl BoundedSamplerTraceSink {
    /// Allocation-free host bytes for an empty sink of `slots` ring entries:
    /// reserved element storage plus the constructor bookkeeping floor.
    pub fn empty_storage_bound_bytes(slots: usize) -> Result<u64, DomainError> {
        if slots == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "capacity",
                "sampler trace sink capacity must be positive",
            ));
        }
        const BOOKKEEPING: u64 = 128;
        (slots as u64)
            .checked_mul(std::mem::size_of::<SamplerTraceEvent>() as u64)
            .and_then(|v| v.checked_add(BOOKKEEPING))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "capacity",
                    "sampler trace sink empty storage bound overflow",
                )
            })
    }

    pub fn try_new(capacity: usize, max_retained_bytes: u64) -> Result<Self, DomainError> {
        let empty = Self::empty_storage_bound_bytes(capacity)?;
        if empty > max_retained_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "max_retained_bytes",
                format!(
                    "sampler trace sink empty storage {empty} exceeds host budget {max_retained_bytes}"
                ),
            ));
        }
        let mut events = VecDeque::new();
        events.try_reserve_exact(capacity).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "capacity",
                "sampler trace sink ring reservation failed",
            )
        })?;
        if events.capacity() < capacity {
            return Err(err(
                ErrorCode::AllocationFailed,
                "capacity",
                format!(
                    "sampler trace sink ring capacity {} below requested {capacity}",
                    events.capacity()
                ),
            ));
        }
        let empty_retained_bytes = Self::empty_storage_bound_bytes(events.capacity())?;
        if empty_retained_bytes > max_retained_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "max_retained_bytes",
                format!(
                    "sampler trace sink actual ring storage {empty_retained_bytes} exceeds host budget {max_retained_bytes}"
                ),
            ));
        }
        Ok(Self {
            capacity,
            events,
            dropped: 0,
            empty_retained_bytes,
            retained_bytes: empty_retained_bytes,
            max_retained_bytes,
        })
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn dropped(&self) -> u64 {
        self.dropped
    }
    pub fn retained_host_bytes(&self) -> u64 {
        self.retained_bytes
    }
    pub fn events(&self) -> impl Iterator<Item = &SamplerTraceEvent> {
        self.events.iter()
    }
    pub fn to_vec(&self) -> Vec<SamplerTraceEvent> {
        self.events.iter().cloned().collect()
    }

    /// Start recording a new trace suffix in the existing ring.
    pub fn clear_history(&mut self) {
        self.events.clear();
        self.dropped = 0;
        self.retained_bytes = self.empty_retained_bytes;
    }

    pub fn push(&mut self, event: SamplerTraceEvent) -> Result<(), DomainError> {
        let need = event.retained_host_bytes();
        if self
            .empty_retained_bytes
            .checked_add(need)
            .is_none_or(|v| v > self.max_retained_bytes)
        {
            return Err(err(
                ErrorCode::AllocationFailed,
                "sink",
                format!(
                    "sampler trace event {need} exceeds sink host budget {} with empty ring {}",
                    self.max_retained_bytes, self.empty_retained_bytes
                ),
            ));
        }
        while self.events.len() >= self.capacity
            || self
                .retained_bytes
                .checked_add(need)
                .is_none_or(|v| v > self.max_retained_bytes)
        {
            let Some(old) = self.events.pop_front() else {
                return Err(err(
                    ErrorCode::AllocationFailed,
                    "sink",
                    "sampler trace event exceeds sink host budget",
                ));
            };
            self.retained_bytes = self
                .retained_bytes
                .saturating_sub(old.retained_host_bytes());
            self.dropped = self.dropped.saturating_add(1);
        }
        self.retained_bytes = self
            .retained_bytes
            .checked_add(need)
            .ok_or_else(|| err(ErrorCode::AllocationFailed, "sink", "retained overflow"))?;
        self.events.push_back(event);
        Ok(())
    }

    /// Retract the newest event when it matches `pred`. Used to roll back a
    /// pre-update commit admission if the step fails before publication.
    pub fn retract_back_if(
        &mut self,
        pred: impl FnOnce(&SamplerTraceEvent) -> bool,
    ) -> Result<Option<SamplerTraceEvent>, DomainError> {
        let Some(back) = self.events.back() else {
            return Ok(None);
        };
        if !pred(back) {
            return Ok(None);
        }
        let event = self.events.pop_back().expect("back checked");
        self.retained_bytes = self
            .retained_bytes
            .checked_sub(event.retained_host_bytes())
            .ok_or_else(|| {
                err(
                    ErrorCode::Internal,
                    "sink",
                    "retained bytes underflow on retract",
                )
            })?;
        Ok(Some(event))
    }
}

/// Admission for schedules covered by source fixtures. Progressive stages and
/// deficit sampling stay rejected until they have their own oracle coverage.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerScheduleAdmit {
    pub completion: CompletionPolicy,
    pub train_batch_size: usize,
    pub divisor: i32,
    pub deficit_sampling: bool,
    pub has_resolution_stages: bool,
}

impl SamplerScheduleAdmit {
    pub fn validate(&self) -> Result<(), DomainError> {
        if self.train_batch_size == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "train_batch_size",
                "must be positive",
            ));
        }
        if self.divisor <= 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "divisor",
                "divisor must be a positive integer",
            ));
        }
        if self.deficit_sampling {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "deficit_sampling",
                "deficit sampling awaits source-backed fixture coverage",
            ));
        }
        if self.has_resolution_stages {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "resolution_stages",
                "progressive resolution awaits source-backed fixture coverage",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct InFlight {
    logical_step: u64,
    epoch: u64,
    cursor_before: usize,
    frame_ids: Vec<usize>,
}

/// Commit event admitted to the sink but not yet published to sampler/step.
#[derive(Debug)]
struct PendingCommit {
    next_committed_step: u64,
    logical_step: u64,
    cursor_after: usize,
}

/// Worker-boundary recorder: issue → complete → consume → commit_success.
/// Failed/cancelled steps leave [`SamplerState`] and committed_step unchanged.
#[derive(Debug)]
pub struct SamplerTraceBoundary {
    admit: SamplerScheduleAdmit,
    committed_step: u64,
    next_completion_seq: u64,
    next_consume_seq: u64,
    in_flight: Option<InFlight>,
    completed_waiting: BTreeMap<usize, u64>,
    consumed: BTreeSet<usize>,
    /// Sink-admitted CommittedSuccess waiting for infallible publish.
    pending_commit: Option<PendingCommit>,
}

impl SamplerTraceBoundary {
    pub fn new(admit: SamplerScheduleAdmit) -> Result<Self, DomainError> {
        admit.validate()?;
        Ok(Self::new_boundary(admit))
    }

    pub fn new_cpu_deficit() -> Self {
        Self::new_boundary(SamplerScheduleAdmit {
            completion: CompletionPolicy::IssueOrdered,
            train_batch_size: 1,
            divisor: 1,
            deficit_sampling: true,
            has_resolution_stages: false,
        })
    }

    fn new_boundary(admit: SamplerScheduleAdmit) -> Self {
        Self {
            admit,
            committed_step: 0,
            next_completion_seq: 0,
            next_consume_seq: 0,
            in_flight: None,
            completed_waiting: BTreeMap::new(),
            consumed: BTreeSet::new(),
            pending_commit: None,
        }
    }

    /// Peak typed workspace for one issue/complete/consume cycle at `batch`,
    /// distinct from [`BoundedSamplerTraceSink`] event backing: four simultaneous
    /// ID vectors during issue, retained in-flight IDs, and occupied
    /// completed_waiting / consumed entry shells (BTree/allocator nodes excluded).
    pub fn batch_workspace_bound_bytes(batch: usize) -> Result<u64, DomainError> {
        if batch == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "train_batch_size",
                "trace workspace batch must be positive",
            ));
        }
        let n = batch as u64;
        let id = std::mem::size_of::<usize>() as u64;
        let pair = std::mem::size_of::<(usize, u64)>() as u64;
        let issued_ids = n.checked_mul(id).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "trace_workspace",
                "issued ID vec overflow",
            )
        })?;
        let in_flight_ids = n.checked_mul(id).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "trace_workspace",
                "in-flight ID vec overflow",
            )
        })?;
        let issue_peak = issued_ids
            .checked_add(in_flight_ids)
            .and_then(|v| v.checked_add(std::mem::size_of::<InFlight>() as u64))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "trace_workspace",
                    "issue workspace overflow",
                )
            })?;
        let waiting = n.checked_mul(pair).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "trace_workspace",
                "completed_waiting workspace overflow",
            )
        })?;
        let consumed = n.checked_mul(id).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "trace_workspace",
                "consumed workspace overflow",
            )
        })?;
        let shell = std::mem::size_of::<SamplerTraceBoundary>() as u64;
        let pending_commit = std::mem::size_of::<PendingCommit>() as u64;
        issue_peak
            .checked_add(waiting)
            .and_then(|v| v.checked_add(consumed))
            .and_then(|v| v.checked_add(shell))
            .and_then(|v| v.checked_add(pending_commit))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "trace_workspace",
                    "trace workspace bound overflow",
                )
            })
    }

    pub fn committed_step(&self) -> u64 {
        self.committed_step
    }
    pub fn admit(&self) -> &SamplerScheduleAdmit {
        &self.admit
    }

    /// Require a completed or aborted step transaction and no pending commit.
    pub fn require_idle(&self) -> Result<(), DomainError> {
        if self.in_flight.is_some()
            || self.pending_commit.is_some()
            || !self.completed_waiting.is_empty()
            || !self.consumed.is_empty()
        {
            return Err(err(
                ErrorCode::InvalidState,
                "in_flight",
                "sampler snapshot requires an idle commit boundary",
            ));
        }
        Ok(())
    }

    pub(crate) fn clone_idle(&self) -> Result<Self, DomainError> {
        self.require_idle()?;
        let mut boundary = Self::new_boundary(self.admit.clone());
        boundary.committed_step = self.committed_step;
        boundary.next_completion_seq = self.next_completion_seq;
        boundary.next_consume_seq = self.next_consume_seq;
        Ok(boundary)
    }

    /// Peek the next batch without advancing the live sampler. Records Issued.
    pub fn issue(
        &mut self,
        sampler: &SamplerState,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<Vec<usize>, DomainError> {
        cancel.check()?;
        if sampler.remaining() == 0 {
            return Err(err(
                ErrorCode::InvalidState,
                "cursor",
                "sampler epoch is exhausted",
            ));
        }
        self.issue_count(
            sampler,
            self.admit.train_batch_size.min(sampler.remaining()),
            sink,
            cancel,
        )
    }
    /// Exact scheduled tail length; does not merge a shuffled short step with
    /// the next step. Legacy issue keeps its configured-size behavior.
    pub fn issue_count(
        &mut self,
        sampler: &SamplerState,
        count: usize,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<Vec<usize>, DomainError> {
        self.issue_count_at_divisor(sampler, count, self.admit.divisor, sink, cancel)
    }

    pub fn issue_count_at_divisor(
        &mut self,
        sampler: &SamplerState,
        count: usize,
        divisor: i32,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<Vec<usize>, DomainError> {
        cancel.check()?;
        if divisor <= 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "divisor",
                "invalid issue divisor",
            ));
        }
        if count == 0 || count > self.admit.train_batch_size || count > sampler.remaining() {
            return Err(err(
                ErrorCode::InvalidArgument,
                "batch_count",
                "scheduled batch count outside admitted remaining range",
            ));
        }
        cancel.check()?;
        if self.pending_commit.is_some() {
            return Err(err(
                ErrorCode::InvalidState,
                "commit",
                "pending commit admission must publish or retract before issue",
            ));
        }
        if self.in_flight.is_some() {
            return Err(err(
                ErrorCode::InvalidState,
                "in_flight",
                "previous step still open; commit or abort first",
            ));
        }
        let frame_ids = copy_issue_ids(
            &sampler.frame_indices[sampler.cursor..sampler.cursor + count],
            cancel,
        )?;
        let mut sorted = copy_issue_ids(&frame_ids, cancel)?;
        sorted.sort_unstable();
        cancel.check()?;
        if sorted.windows(2).any(|v| v[0] == v[1]) {
            return Err(err(
                ErrorCode::MalformedRecord,
                "frame_id",
                "duplicate frame in issued batch",
            ));
        }
        drop(sorted);
        if frame_ids.is_empty() {
            return Err(err(
                ErrorCode::InvalidState,
                "cursor",
                "sampler epoch is exhausted",
            ));
        }
        let logical_step = self.committed_step;
        let event_ids = copy_issue_ids(&frame_ids, cancel)?;
        let flight_ids = copy_issue_ids(&frame_ids, cancel)?;
        sink.push(SamplerTraceEvent::Issued {
            logical_step,
            epoch: sampler.epoch,
            cursor_before: sampler.cursor,
            frame_ids: event_ids,
            slot: 0,
            divisor,
        })?;
        self.in_flight = Some(InFlight {
            logical_step,
            epoch: sampler.epoch,
            cursor_before: sampler.cursor,
            frame_ids: flight_ids,
        });
        self.completed_waiting.clear();
        self.consumed.clear();
        Ok(frame_ids)
    }

    pub fn complete(
        &mut self,
        frame_id: usize,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        let flight = self.in_flight.as_ref().ok_or_else(|| {
            err(
                ErrorCode::InvalidState,
                "complete",
                "no issued step to complete",
            )
        })?;
        if !flight.frame_ids.contains(&frame_id) {
            return Err(err(
                ErrorCode::MalformedRecord,
                "frame_id",
                "completed frame was not issued",
            ));
        }
        if self.completed_waiting.contains_key(&frame_id) {
            return Err(err(
                ErrorCode::InvalidState,
                "frame_id",
                "duplicate completion",
            ));
        }
        if self.admit.completion == CompletionPolicy::IssueOrdered {
            let expected = flight
                .frame_ids
                .iter()
                .copied()
                .find(|id| !self.completed_waiting.contains_key(id));
            if expected != Some(frame_id) {
                return Err(err(
                    ErrorCode::IntegrityMismatch,
                    "completion",
                    "issue-ordered policy rejected out-of-order completion",
                ));
            }
        }
        let seq = self.next_completion_seq;
        let next_seq = self.next_completion_seq.checked_add(1).ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "completion_seq",
                "completion sequence overflow",
            )
        })?;
        let logical_step = flight.logical_step;
        // Admit the event before mutating completion sets / sequence.
        sink.push(SamplerTraceEvent::Completed {
            logical_step,
            frame_id,
            completion_seq: seq,
        })?;
        self.next_completion_seq = next_seq;
        self.completed_waiting.insert(frame_id, seq);
        Ok(())
    }

    pub fn consume(
        &mut self,
        frame_id: usize,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        let flight = self.in_flight.as_ref().ok_or_else(|| {
            err(
                ErrorCode::InvalidState,
                "consume",
                "no issued step to consume",
            )
        })?;
        if !self.completed_waiting.contains_key(&frame_id) {
            return Err(err(
                ErrorCode::InvalidState,
                "frame_id",
                "consume before complete",
            ));
        }
        if self.consumed.contains(&frame_id) {
            return Err(err(
                ErrorCode::InvalidState,
                "frame_id",
                "duplicate consume",
            ));
        }
        if self.admit.completion == CompletionPolicy::DiskReadyQueue {
            let next = self
                .completed_waiting
                .iter()
                .filter(|(id, _)| !self.consumed.contains(id))
                .min_by_key(|(_, seq)| *seq)
                .map(|(id, _)| *id);
            if next != Some(frame_id) {
                return Err(err(
                    ErrorCode::IntegrityMismatch,
                    "consume",
                    "disk ready-queue consume must follow completion order",
                ));
            }
        } else if self.admit.completion == CompletionPolicy::IssueOrdered {
            let expected = flight
                .frame_ids
                .iter()
                .copied()
                .find(|id| !self.consumed.contains(id));
            if expected != Some(frame_id) {
                return Err(err(
                    ErrorCode::IntegrityMismatch,
                    "consume",
                    "issue-ordered consume must follow issue order",
                ));
            }
        }
        let seq = self.next_consume_seq;
        let next_seq = self.next_consume_seq.checked_add(1).ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "consume_seq",
                "consume sequence overflow",
            )
        })?;
        let logical_step = flight.logical_step;
        // Admit the event before mutating consume set / sequence.
        sink.push(SamplerTraceEvent::Consumed {
            logical_step,
            frame_id,
            consume_seq: seq,
        })?;
        self.next_consume_seq = next_seq;
        self.consumed.insert(frame_id);
        Ok(())
    }

    /// Fallible sink admission for a successful commit **before** model/lifecycle
    /// publication. Does not advance the sampler. Callers that run a fallible
    /// update after this must [`Self::retract_commit_admit`] on failure, or
    /// [`Self::publish_commit_success`] (infallible) after update success.
    pub fn admit_commit_success(
        &mut self,
        sampler: &SamplerState,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        if self.pending_commit.is_some() {
            return Err(err(
                ErrorCode::InvalidState,
                "commit",
                "commit already admitted; publish or retract first",
            ));
        }
        let flight = self.in_flight.as_ref().ok_or_else(|| {
            err(
                ErrorCode::InvalidState,
                "commit",
                "no issued step to commit",
            )
        })?;
        if sampler.epoch != flight.epoch || sampler.cursor != flight.cursor_before {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "sampler",
                "epoch/cursor mismatch at commit",
            ));
        }
        if self.consumed.len() != flight.frame_ids.len()
            || flight
                .frame_ids
                .iter()
                .any(|id| !self.consumed.contains(id))
        {
            return Err(err(
                ErrorCode::InvalidState,
                "commit",
                "commit requires every issued frame to be consumed",
            ));
        }
        if sampler.peek() != flight.frame_ids.first().copied() {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "cursor",
                "sampler peek diverged from issued frames",
            ));
        }
        let next = self.committed_step.checked_add(1).ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "logical_step",
                "committed logical step overflow",
            )
        })?;
        for (offset, &id) in flight.frame_ids.iter().enumerate() {
            if sampler.frame_indices.get(sampler.cursor + offset).copied() != Some(id) {
                return Err(err(
                    ErrorCode::IntegrityMismatch,
                    "cursor",
                    "sampler advance diverged from issued frames",
                ));
            }
        }
        let cursor_after = sampler.cursor + flight.frame_ids.len();
        let event = SamplerTraceEvent::CommittedSuccess {
            logical_step: flight.logical_step,
            epoch: flight.epoch,
            cursor_after,
            frame_ids: flight.frame_ids.clone(),
        };
        sink.push(event)?;
        self.pending_commit = Some(PendingCommit {
            next_committed_step: next,
            logical_step: flight.logical_step,
            cursor_after,
        });
        Ok(())
    }

    /// Infallible sampler/step publication after a successful update. Requires a
    /// prior [`Self::admit_commit_success`]. No sink I/O and no cancel check.
    pub fn publish_commit_success(&mut self, sampler: &mut SamplerState) -> u64 {
        let pending = self
            .pending_commit
            .take()
            .expect("publish_commit_success requires prior admit_commit_success");
        let flight = self
            .in_flight
            .take()
            .expect("admit leaves in_flight until publish");
        debug_assert_eq!(flight.logical_step, pending.logical_step);
        for &id in &flight.frame_ids {
            let got = sampler.advance();
            debug_assert_eq!(got, Some(id));
            let _ = got;
        }
        debug_assert_eq!(sampler.cursor, pending.cursor_after);
        self.committed_step = pending.next_committed_step;
        self.completed_waiting.clear();
        self.consumed.clear();
        self.committed_step
    }

    /// Roll back a pre-update commit admission when the step fails before
    /// model/lifecycle publication. Retracts the sink event when still present.
    pub fn retract_commit_admit(
        &mut self,
        sink: &mut BoundedSamplerTraceSink,
    ) -> Result<(), DomainError> {
        let Some(pending) = self.pending_commit.take() else {
            return Ok(());
        };
        let logical = pending.logical_step;
        let _ = sink.retract_back_if(|event| {
            matches!(
                event,
                SamplerTraceEvent::CommittedSuccess { logical_step, .. }
                    if *logical_step == logical
            )
        })?;
        // in_flight / consumed sets remain so the caller may abort or retry.
        Ok(())
    }

    /// Admit then publish in one call. Prefer the split API when a fallible
    /// update sits between sink admission and sampler publication.
    pub fn commit_success(
        &mut self,
        sampler: &mut SamplerState,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<u64, DomainError> {
        self.admit_commit_success(sampler, sink, cancel)?;
        Ok(self.publish_commit_success(sampler))
    }

    /// Record an abort. Sink push is admitted before clearing `in_flight` /
    /// completion sets; on sink failure the open step remains open so the
    /// caller may retry abort or continue the step. Pending commit admissions
    /// must be retracted first.
    pub fn abort(
        &mut self,
        reason: impl Into<String>,
        sink: &mut BoundedSamplerTraceSink,
    ) -> Result<(), DomainError> {
        if self.pending_commit.is_some() {
            return Err(err(
                ErrorCode::InvalidState,
                "commit",
                "retract pending commit admission before abort",
            ));
        }
        let logical_step = self
            .in_flight
            .as_ref()
            .map(|f| f.logical_step)
            .unwrap_or(self.committed_step);
        sink.push(SamplerTraceEvent::Aborted {
            logical_step,
            reason: reason.into(),
        })?;
        self.in_flight = None;
        self.completed_waiting.clear();
        self.consumed.clear();
        Ok(())
    }
}

/// Validate a recorded trace. Out-of-order completion under
/// [`CompletionPolicy::IssueOrdered`] is rejected; under DiskReadyQueue it is
/// accepted and must not be treated as issue-order equivalence.
pub fn validate_sampler_trace(
    events: &[SamplerTraceEvent],
    policy: CompletionPolicy,
) -> Result<(), DomainError> {
    let mut committed = 0_u64;
    let mut open: Option<(u64, Vec<usize>)> = None;
    let mut completed: BTreeMap<usize, u64> = BTreeMap::new();
    let mut consumed: BTreeSet<usize> = BTreeSet::new();
    let mut completion_order: Vec<usize> = Vec::new();
    let mut saw_ooo_complete = false;

    for event in events {
        match event {
            SamplerTraceEvent::Issued {
                logical_step,
                frame_ids,
                divisor,
                ..
            } => {
                if open.is_some() {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "issued",
                        "overlapping issued steps",
                    ));
                }
                if *logical_step != committed {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "logical_step",
                        "issued step skips committed cursor",
                    ));
                }
                if *divisor <= 0 {
                    return Err(err(
                        ErrorCode::ValueOutOfRange,
                        "divisor",
                        "non-positive divisor in trace",
                    ));
                }
                if frame_ids.is_empty() {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "frame_ids",
                        "empty issued batch",
                    ));
                }
                let mut seen = BTreeSet::new();
                for &id in frame_ids {
                    if !seen.insert(id) {
                        return Err(err(
                            ErrorCode::MalformedRecord,
                            "frame_id",
                            "duplicate issued frame",
                        ));
                    }
                }
                completion_order.clear();
                completed.clear();
                consumed.clear();
                open = Some((*logical_step, frame_ids.clone()));
            }
            SamplerTraceEvent::Completed {
                logical_step,
                frame_id,
                completion_seq,
            } => {
                let (step, ids) = open.as_ref().ok_or_else(|| {
                    err(
                        ErrorCode::MalformedRecord,
                        "completed",
                        "complete without issue",
                    )
                })?;
                if *logical_step != *step || !ids.contains(frame_id) {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "completed",
                        "complete for wrong step/frame",
                    ));
                }
                if completed.insert(*frame_id, *completion_seq).is_some() {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "completed",
                        "duplicate complete",
                    ));
                }
                let issued_pos = ids.iter().position(|id| id == frame_id).expect("contains");
                if issued_pos != completion_order.len() {
                    saw_ooo_complete = true;
                }
                completion_order.push(*frame_id);
            }
            SamplerTraceEvent::Consumed {
                logical_step,
                frame_id,
                ..
            } => {
                let (step, ids) = open.as_ref().ok_or_else(|| {
                    err(
                        ErrorCode::MalformedRecord,
                        "consumed",
                        "consume without issue",
                    )
                })?;
                if *logical_step != *step || !ids.contains(frame_id) {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "consumed",
                        "consume for wrong step/frame",
                    ));
                }
                if !completed.contains_key(frame_id) {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "consumed",
                        "consume before complete",
                    ));
                }
                if !consumed.insert(*frame_id) {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "consumed",
                        "duplicate consume",
                    ));
                }
            }
            SamplerTraceEvent::CommittedSuccess {
                logical_step,
                frame_ids,
                ..
            } => {
                let (step, ids) = open.take().ok_or_else(|| {
                    err(ErrorCode::MalformedRecord, "commit", "commit without issue")
                })?;
                if *logical_step != step || frame_ids != &ids {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "commit",
                        "commit payload mismatch",
                    ));
                }
                if consumed.len() != ids.len() {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "commit",
                        "commit with incomplete consume set",
                    ));
                }
                committed = committed.checked_add(1).ok_or_else(|| {
                    err(
                        ErrorCode::ValueOutOfRange,
                        "logical_step",
                        "committed overflow in trace",
                    )
                })?;
            }
            SamplerTraceEvent::Aborted { logical_step, .. } => {
                if let Some((step, _)) = open.take()
                    && *logical_step != step
                {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "abort",
                        "abort step mismatch",
                    ));
                }
                completed.clear();
                consumed.clear();
            }
        }
    }
    if open.is_some() {
        return Err(err(
            ErrorCode::MalformedRecord,
            "trace",
            "trace ends with open issued step",
        ));
    }
    if saw_ooo_complete && policy == CompletionPolicy::IssueOrdered {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "completion",
            "out-of-order completion recorded under issue-ordered policy",
        ));
    }
    // DiskReadyQueue may complete in or out of issue order; OOO must not be
    // silently relabeled as issue-order reference equivalence (callers choose
    // CompletionPolicy explicitly).
    Ok(())
}

/// Replay golden events through a fresh boundary.
pub fn replay_sampler_trace(
    initial: &SamplerState,
    events: &[SamplerTraceEvent],
    policy: CompletionPolicy,
    sink_capacity: usize,
    max_retained_bytes: u64,
    cancel: &CancelToken,
) -> Result<(SamplerState, u64), DomainError> {
    validate_sampler_trace(events, policy)?;
    let (batch_size, divisor) = events
        .iter()
        .find_map(|e| match e {
            SamplerTraceEvent::Issued {
                frame_ids, divisor, ..
            } => Some((frame_ids.len().max(1), *divisor)),
            _ => None,
        })
        .unwrap_or((1, 1));
    let admit = SamplerScheduleAdmit {
        completion: policy,
        train_batch_size: batch_size,
        divisor,
        deficit_sampling: false,
        has_resolution_stages: false,
    };
    let mut boundary = SamplerTraceBoundary::new(admit)?;
    let mut sampler = initial.clone();
    let mut sink = BoundedSamplerTraceSink::try_new(sink_capacity, max_retained_bytes)?;
    for event in events {
        cancel.check()?;
        match event {
            SamplerTraceEvent::Issued { frame_ids, .. } => {
                let issued = boundary.issue(&sampler, &mut sink, cancel)?;
                if &issued != frame_ids {
                    return Err(err(
                        ErrorCode::IntegrityMismatch,
                        "replay",
                        "issued frames diverge from golden",
                    ));
                }
            }
            SamplerTraceEvent::Completed { frame_id, .. } => {
                boundary.complete(*frame_id, &mut sink, cancel)?;
            }
            SamplerTraceEvent::Consumed { frame_id, .. } => {
                boundary.consume(*frame_id, &mut sink, cancel)?;
            }
            SamplerTraceEvent::CommittedSuccess { .. } => {
                boundary.commit_success(&mut sampler, &mut sink, cancel)?;
            }
            SamplerTraceEvent::Aborted { reason, .. } => {
                boundary.abort(reason.clone(), &mut sink)?;
            }
        }
    }
    Ok((sampler, boundary.committed_step()))
}

#[cfg(test)]
mod atomicity_tests {
    use super::*;
    use spirula_core::CancelToken;

    fn admit(policy: CompletionPolicy, batch: usize) -> SamplerScheduleAdmit {
        SamplerScheduleAdmit {
            completion: policy,
            train_batch_size: batch,
            divisor: 1,
            deficit_sampling: false,
            has_resolution_stages: false,
        }
    }

    fn roomy_sink() -> BoundedSamplerTraceSink {
        BoundedSamplerTraceSink::try_new(64, 1 << 20).unwrap()
    }

    /// max_retained_bytes == base retained ⇒ any event is oversized.
    fn rejecting_sink() -> BoundedSamplerTraceSink {
        let empty = BoundedSamplerTraceSink::empty_storage_bound_bytes(64).unwrap();
        BoundedSamplerTraceSink::try_new(64, empty).unwrap()
    }

    #[test]
    fn commit_sink_oom_leaves_sampler_and_inflight_unchanged() {
        let cancel = CancelToken::new();
        let mut sampler = SamplerState::new(1, &[10, 20]).unwrap();
        let mut boundary =
            SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 1)).unwrap();
        let mut good = roomy_sink();
        let issued = boundary.issue(&sampler, &mut good, &cancel).unwrap();
        boundary.complete(issued[0], &mut good, &cancel).unwrap();
        boundary.consume(issued[0], &mut good, &cancel).unwrap();
        let cursor = sampler.cursor;
        let step = boundary.committed_step();
        let mut bad = rejecting_sink();
        assert!(
            boundary
                .commit_success(&mut sampler, &mut bad, &cancel)
                .is_err()
        );
        assert_eq!(sampler.cursor, cursor);
        assert_eq!(boundary.committed_step(), step);
        assert!(boundary.in_flight.is_some());
        assert_eq!(boundary.consumed.len(), 1);
        // Retry with an admitting sink publishes exactly once.
        assert_eq!(
            boundary
                .commit_success(&mut sampler, &mut good, &cancel)
                .unwrap(),
            1
        );
        assert_eq!(sampler.cursor, cursor + 1);
        assert!(boundary.in_flight.is_none());
    }

    #[test]
    fn complete_sink_oom_leaves_sets_and_sequence_unchanged() {
        let cancel = CancelToken::new();
        let sampler = SamplerState::new(1, &[3, 4]).unwrap();
        let mut boundary =
            SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 1)).unwrap();
        let mut good = roomy_sink();
        let issued = boundary.issue(&sampler, &mut good, &cancel).unwrap();
        let seq_before = boundary.next_completion_seq;
        let mut bad = rejecting_sink();
        assert!(boundary.complete(issued[0], &mut bad, &cancel).is_err());
        assert!(boundary.completed_waiting.is_empty());
        assert_eq!(boundary.next_completion_seq, seq_before);
        assert!(boundary.in_flight.is_some());
        boundary.complete(issued[0], &mut good, &cancel).unwrap();
        assert_eq!(
            boundary.completed_waiting.get(&issued[0]),
            Some(&seq_before)
        );
        assert_eq!(boundary.next_completion_seq, seq_before + 1);
    }

    #[test]
    fn consume_sink_oom_leaves_sets_and_sequence_unchanged() {
        let cancel = CancelToken::new();
        let sampler = SamplerState::new(1, &[5, 6]).unwrap();
        let mut boundary =
            SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 1)).unwrap();
        let mut good = roomy_sink();
        let issued = boundary.issue(&sampler, &mut good, &cancel).unwrap();
        boundary.complete(issued[0], &mut good, &cancel).unwrap();
        let seq_before = boundary.next_consume_seq;
        let mut bad = rejecting_sink();
        assert!(boundary.consume(issued[0], &mut bad, &cancel).is_err());
        assert!(boundary.consumed.is_empty());
        assert_eq!(boundary.next_consume_seq, seq_before);
        assert!(boundary.completed_waiting.contains_key(&issued[0]));
        boundary.consume(issued[0], &mut good, &cancel).unwrap();
        assert!(boundary.consumed.contains(&issued[0]));
        assert_eq!(boundary.next_consume_seq, seq_before + 1);
    }

    #[test]
    fn abort_sink_oom_keeps_inflight_open() {
        let cancel = CancelToken::new();
        let sampler = SamplerState::new(1, &[7, 8]).unwrap();
        let mut boundary =
            SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 1)).unwrap();
        let mut good = roomy_sink();
        let issued = boundary.issue(&sampler, &mut good, &cancel).unwrap();
        boundary.complete(issued[0], &mut good, &cancel).unwrap();
        let mut bad = rejecting_sink();
        assert!(boundary.abort("oom", &mut bad).is_err());
        assert!(boundary.in_flight.is_some());
        assert_eq!(boundary.completed_waiting.len(), 1);
        // Retry abort with admitting sink clears the open step.
        boundary.abort("oom", &mut good).unwrap();
        assert!(boundary.in_flight.is_none());
        assert!(boundary.completed_waiting.is_empty());
        assert_eq!(boundary.committed_step(), 0);
    }

    #[test]
    fn oversized_event_alone_rejected_by_sink() {
        let mut sink = rejecting_sink();
        let err = sink
            .push(SamplerTraceEvent::Aborted {
                logical_step: 0,
                reason: "x".into(),
            })
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert_eq!(sink.len(), 0);
        assert_eq!(sink.dropped(), 0);
    }

    #[test]
    fn spare_capacity_event_rejected_without_evicting_prior() {
        let mut sink = BoundedSamplerTraceSink::try_new(8, 1 << 20).unwrap();
        sink.push(SamplerTraceEvent::Completed {
            logical_step: 0,
            frame_id: 7,
            completion_seq: 1,
        })
        .unwrap();
        let before_len = sink.len();
        let before_dropped = sink.dropped();
        let before_retained = sink.retained_host_bytes();
        let mut frame_ids = Vec::with_capacity(250_000);
        frame_ids.push(1);
        let err = sink
            .push(SamplerTraceEvent::Issued {
                logical_step: 1,
                epoch: 0,
                cursor_before: 0,
                frame_ids,
                slot: 0,
                divisor: 1,
            })
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert_eq!(sink.len(), before_len);
        assert_eq!(sink.dropped(), before_dropped);
        assert_eq!(sink.retained_host_bytes(), before_retained);
    }

    #[test]
    fn completion_seq_overflow_rejects_without_mutating() {
        let cancel = CancelToken::new();
        let sampler = SamplerState::new(1, &[1, 2]).unwrap();
        let mut boundary =
            SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 1)).unwrap();
        let mut sink = roomy_sink();
        let issued = boundary.issue(&sampler, &mut sink, &cancel).unwrap();
        boundary.next_completion_seq = u64::MAX;
        assert!(boundary.complete(issued[0], &mut sink, &cancel).is_err());
        assert!(boundary.completed_waiting.is_empty());
        assert_eq!(boundary.next_completion_seq, u64::MAX);
        assert!(boundary.in_flight.is_some());
    }

    #[test]
    fn consume_seq_overflow_rejects_without_mutating() {
        let cancel = CancelToken::new();
        let sampler = SamplerState::new(1, &[1, 2]).unwrap();
        let mut boundary =
            SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 1)).unwrap();
        let mut sink = roomy_sink();
        let issued = boundary.issue(&sampler, &mut sink, &cancel).unwrap();
        boundary.complete(issued[0], &mut sink, &cancel).unwrap();
        boundary.next_consume_seq = u64::MAX;
        assert!(boundary.consume(issued[0], &mut sink, &cancel).is_err());
        assert!(boundary.consumed.is_empty());
        assert_eq!(boundary.next_consume_seq, u64::MAX);
        assert!(boundary.completed_waiting.contains_key(&issued[0]));
    }

    #[test]
    fn admit_then_retract_leaves_sampler_unadvanced() {
        let cancel = CancelToken::new();
        let mut sampler = SamplerState::new(1, &[10, 20]).unwrap();
        let mut boundary =
            SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 1)).unwrap();
        let mut sink = roomy_sink();
        let issued = boundary.issue(&sampler, &mut sink, &cancel).unwrap();
        boundary.complete(issued[0], &mut sink, &cancel).unwrap();
        boundary.consume(issued[0], &mut sink, &cancel).unwrap();
        boundary
            .admit_commit_success(&sampler, &mut sink, &cancel)
            .unwrap();
        assert!(matches!(
            sink.to_vec().last(),
            Some(SamplerTraceEvent::CommittedSuccess { .. })
        ));
        boundary.retract_commit_admit(&mut sink).unwrap();
        assert!(!matches!(
            sink.to_vec().last(),
            Some(SamplerTraceEvent::CommittedSuccess { .. })
        ));
        assert_eq!(sampler.cursor, 0);
        assert_eq!(boundary.committed_step(), 0);
        assert!(boundary.in_flight.is_some());
        // Re-admit and publish advances exactly once.
        boundary
            .admit_commit_success(&sampler, &mut sink, &cancel)
            .unwrap();
        assert_eq!(boundary.publish_commit_success(&mut sampler), 1);
        assert_eq!(sampler.cursor, 1);
        assert!(boundary.in_flight.is_none());
    }
}
