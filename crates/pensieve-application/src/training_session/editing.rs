//! An editable run exclusively owns the product queue and its resident worker.
//! Only immutable session access escapes. In particular, external StepOutcome
//! callbacks cannot certify resident rows or bypass the refinement fence.
use super::*;
use crate::{
    offline_eval::{EvaluationModel, parameter_digest},
    scheduling::{Priority, QueueState, ScheduledWork, TrainingScheduler, Work},
};
use pensieve_core::Cancellation;
use pensieve_engine::checkpoint::Snapshot as PhotoSnapshot;
use pensieve_engine::editing::{Optimized, RowError, TrainingRows};
use pensieve_gpu::{AssetPin, Holder, HostPoints};
use pensieve_scene::{
    AssetPoints, EditMasks, PointAttributes, PointError, PointRef, PointSnapshot, PointVersion,
    StablePointId,
};
use sha2::{Digest, Sha256};

pub use super::command::{
    CoalesceResult, Command, CommandHistory, HistoryError, HistoryMove, HistoryOperation,
    HistoryRecord,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditSnapshot {
    pub session_id: u64,
    pub training_step: u32,
    pub revision: ModelRevision,
    pub parameter_digest: String,
    pub optimizer_generation: u64,
    pub statistics_generation: u64,
    pub refinement_generation: u64,
    pub point_version: PointVersion,
    pub last_issued: u64,
    pub id_digest: [u8; 32],
}

/// Results must return the frame supplied at launch, even for a second
/// preview of the same version. Observation frames never carry a lease.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditFrame {
    serial: u64,
    lease: Option<EditLease>,
    camera: Option<u64>,
    pub snapshot: EditSnapshot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditKind {
    Select,
    Delete,
    Reorder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PauseRequest {
    session_id: u64,
    epoch: u64,
    kind: EditKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditLease(PauseRequest);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditPhase {
    Observing,
    PauseRequested,
    Paused,
    Locked,
    Committed,
    Terminal,
}

enum Gate {
    Observing,
    Requested(PauseRequest),
    Paused(PauseRequest, EditSnapshot),
    Locked(EditLease, EditSnapshot),
    Committed(EditLease),
}

#[derive(Debug, Clone, PartialEq)]
pub enum EditError {
    Session(SessionError),
    Busy,
    InFlight,
    NotPaused,
    StaleRequest,
    StaleLease,
    StaleFrame,
    SnapshotChanged,
    AlreadyPrepared,
    NotPrepared,
    InvalidSelection,
    Cancelled,
    Rows(RowError),
    Points(PointError),
    Exhausted,
}

impl std::fmt::Display for EditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "edit rejected: {self:?}")
    }
}

impl std::error::Error for EditError {}

impl From<SessionError> for EditError {
    fn from(value: SessionError) -> Self {
        Self::Session(value)
    }
}

impl From<PointError> for EditError {
    fn from(value: PointError) -> Self {
        Self::Points(value)
    }
}

// Share the ledger-backed table without forking the stable ID namespace.
enum Points {
    Owned(Box<AssetPoints>),
    Published(std::sync::Arc<pensieve_gpu::HostPoints>),
}

impl std::ops::Deref for Points {
    type Target = AssetPoints;
    fn deref(&self) -> &AssetPoints {
        match self {
            Self::Owned(points) => points,
            Self::Published(host) => host.points(),
        }
    }
}

pub struct EditWorker<A, S> {
    points: Points,
    state: TrainingRows<A, S>,
    prepared: Option<Optimized<A, S>>,
}

impl<A: Clone + Default, S: Clone + Default> EvaluationModel for EditWorker<A, S> {
    fn points(&self) -> &AssetPoints {
        &self.points
    }

    fn optimizer_generation(&self) -> u64 {
        self.state.optimizer_generation
    }
}

impl<A: Clone + Default, S: Clone + Default> TrainingWorker for EditWorker<A, S> {
    fn step(&mut self, _: TrainingConfig) -> Result<StepOutcome, TrainingFailure> {
        let failure = TrainingFailure::Message;
        let update = self
            .prepared
            .take()
            .ok_or_else(|| failure("missing optimizer step".into()))?;
        let refinement = update
            .refinement
            .map(|join| join())
            .transpose()
            .map_err(|e| failure(format!("refinement failed: {e:?}")))?;
        let state = self
            .state
            .after_step(update.rows, refinement.as_ref())
            .map_err(|e| failure(format!("invalid training state: {e:?}")))?;
        // No observer can borrow the worker during this commit. Any error
        // terminates the task and drops the unpublished worker as a unit.
        let Points::Owned(points) = &mut self.points else {
            return Err(failure("published asset is immutable".into()));
        };
        points
            .replace_parameters(points.version(), update.parameters)
            .map_err(|e| failure(format!("optimizer parameters: {e:?}")))?;
        if let Some(refinement) = refinement {
            points
                .apply_refinement(&refinement)
                .map_err(|e| failure(format!("refinement source: {e:?}")))?;
        }
        self.state = state;
        Ok(StepOutcome {
            revision: Some(ModelRevision(self.points.version().data)),
            ..StepOutcome::empty()
        })
    }
}

/// The only mutable entry point for this session. A pause request stops
/// admission immediately, but the task and GPU ticket survive through join.
pub struct EditScheduler<T, A, S> {
    queue: TrainingScheduler<T, EditWorker<A, S>>,
    gate: Gate,
    checkpoint_source: Option<std::sync::Weak<HostPoints>>,
    snapshot_pin: Option<AssetPin>,
    epoch: u64,
    frame: u64,
    requested_camera: Option<u64>,
    rendered_camera: Option<u64>,
}

impl<T, A: Clone + Default, S: Clone + Default> EditScheduler<T, A, S> {
    pub fn start(
        config: TrainingConfig,
        points: AssetPoints,
        state: TrainingRows<A, S>,
    ) -> Result<Self, EditError> {
        if points.parameters().len() != state.rows.len() {
            return Err(EditError::Rows(RowError::InvalidSource));
        }
        Self::with_points(config, Points::Owned(Box::new(points)), state)
    }

    fn with_points(
        config: TrainingConfig,
        points: Points,
        state: TrainingRows<A, S>,
    ) -> Result<Self, EditError> {
        let worker = EditWorker {
            points,
            state,
            prepared: None,
        };
        let mut session = TrainingSession::new(config, worker)?;
        session.start()?;
        Ok(Self {
            queue: TrainingScheduler::new(session),
            gate: Gate::Observing,
            checkpoint_source: None,
            snapshot_pin: None,
            epoch: 0,
            frame: 0,
            requested_camera: None,
            rendered_camera: None,
        })
    }

    pub fn session(&self) -> &TrainingSession<EditWorker<A, S>> {
        self.queue.session()
    }

    pub fn state(&self) -> QueueState {
        self.queue.state()
    }

    pub fn phase(&self) -> EditPhase {
        if !self.session().resources_held() {
            return EditPhase::Terminal;
        }
        match self.gate {
            Gate::Observing => EditPhase::Observing,
            Gate::Requested(_) => EditPhase::PauseRequested,
            Gate::Paused(..) => EditPhase::Paused,
            Gate::Locked(..) => EditPhase::Locked,
            Gate::Committed(_) => EditPhase::Committed,
        }
    }

    fn worker(&self) -> Result<&EditWorker<A, S>, EditError> {
        self.session()
            .worker
            .as_ref()
            .ok_or(SessionError::WorkerReleased.into())
    }

    pub fn points(&self) -> Result<&AssetPoints, EditError> {
        Ok(&self.worker()?.points)
    }

    pub fn is_published(&self) -> Result<bool, EditError> {
        Ok(matches!(self.worker()?.points, Points::Published(_)))
    }

    pub fn training_rows(&self) -> Result<&TrainingRows<A, S>, EditError> {
        Ok(&self.worker()?.state)
    }

    pub fn update(&mut self, patch: ConfigPatch) -> Result<(), EditError> {
        Ok(self.queue.session_mut().update(patch)?)
    }

    pub fn request_camera(&mut self, sequence: u64, pose: T) -> Option<u64> {
        let discarded = self.queue.request_camera(sequence, pose);
        if discarded != Some(sequence) {
            self.requested_camera = Some(sequence);
        }
        discarded
    }

    pub fn request_save(&mut self, batch: u64) {
        self.queue.request_save(batch);
    }

    pub fn request_background(&mut self, task: u64) {
        self.queue.request_background(task);
    }

    pub fn request_training(&mut self) -> Result<(), EditError> {
        if self.phase() != EditPhase::Observing
            || matches!(self.worker()?.points, Points::Published(_))
        {
            return Err(EditError::Busy);
        }
        self.queue.request_training();
        Ok(())
    }

    /// Structural work is consumed only by acquire(). Keep queued training
    /// intact across a pause; cameras can still preempt the pending edit.
    pub fn dispatch_boundary(&mut self) -> Option<ScheduledWork<T>> {
        if self.phase() != EditPhase::Observing {
            // A pause request, paused snapshot, and active lease may still
            // repaint the camera. They must never consume queued Train, Edit,
            // Save, or Background work through the ordinary fair scheduler.
            return self.queue.dispatch_camera_only();
        }
        self.queue.dispatch_boundary()
    }

    pub fn complete_preview_or_io(
        &mut self,
        work: &ScheduledWork<T>,
        success: bool,
    ) -> Result<bool, EditError> {
        let accepted = self
            .queue
            .complete_checked(work, success)
            .ok_or(SessionError::StaleTask)?;
        if let Work::Render { sequence, .. } = work.work() {
            if Some(*sequence) != self.requested_camera {
                return Err(EditError::StaleFrame);
            }
            if accepted {
                self.rendered_camera = Some(*sequence);
            }
        }
        Ok(accepted)
    }

    /// Run the optimizer against this task's immutable input. Only its
    /// private output (possibly including a pending refinement) is staged.
    pub fn prepare_step(
        &mut self,
        work: &ScheduledWork<T>,
        optimize: impl FnOnce(
            TaskHandle,
            &AssetPoints,
            &TrainingRows<A, S>,
        ) -> Result<Optimized<A, S>, TrainingFailure>,
    ) -> Result<(), EditError> {
        let task = self.queue.current_task(work)?;
        let worker = self
            .queue
            .session_mut()
            .worker
            .as_mut()
            .ok_or(SessionError::WorkerReleased)?;
        if worker.prepared.is_some() {
            return Err(EditError::AlreadyPrepared);
        }
        match optimize(task, &worker.points, &worker.state) {
            Ok(update) => worker.prepared = Some(update),
            Err(failure) => {
                self.gate = Gate::Observing;
                self.queue.cancel_pending(Priority::Training);
                return self
                    .queue
                    .fail_training(work, failure)
                    .map_err(EditError::Session);
            }
        }
        Ok(())
    }

    pub fn finish_step(&mut self, work: &ScheduledWork<T>) -> Result<StepRecord, EditError> {
        self.queue.current_task(work)?;
        if self.worker()?.prepared.is_none() {
            return Err(EditError::NotPrepared);
        }
        let result = self.queue.run_training_step(work);
        if !self.session().resources_held() {
            self.gate = Gate::Observing;
            self.queue.cancel_pending(Priority::Training);
        }
        Ok(result?)
    }

    fn snapshot(&self) -> Result<EditSnapshot, EditError> {
        let worker = self.worker()?;
        if matches!(worker.points, Points::Published(_))
            && let Gate::Paused(_, snapshot) | Gate::Locked(_, snapshot) = &self.gate
        {
            // The published host is immutable. Avoid hashing it every UI pass.
            return Ok(snapshot.clone());
        }
        let points = &worker.points;
        let version = points.version();
        let revision = ModelRevision(version.data);
        if worker.state.rows.len() != points.parameters().len()
            || (self.session().completed_steps() > 0
                && self.session().worker_revision != Some(revision))
        {
            return Err(EditError::SnapshotChanged);
        }
        let mut hash = Sha256::new();
        for row in 0..points.parameters().len() {
            hash.update(points.point_at(version, row)?.id.0.to_le_bytes());
        }
        Ok(EditSnapshot {
            session_id: self.session().session_id(),
            training_step: self.session().completed_steps(),
            revision,
            parameter_digest: parameter_digest(points.parameters()),
            optimizer_generation: worker.state.optimizer_generation,
            statistics_generation: worker.state.statistics_generation,
            refinement_generation: version.topology,
            point_version: version,
            last_issued: points.last_issued(),
            id_digest: hash.finalize().into(),
        })
    }

    pub fn request_edit(&mut self, kind: EditKind) -> Result<PauseRequest, EditError> {
        if self.phase() != EditPhase::Observing {
            return Err(EditError::Busy);
        }
        if kind != EditKind::Select && matches!(self.worker()?.points, Points::Published(_)) {
            return Err(EditError::InvalidSelection);
        }
        self.epoch = self.epoch.checked_add(1).ok_or(EditError::Exhausted)?;
        let request = PauseRequest {
            session_id: self.session().session_id(),
            epoch: self.epoch,
            kind,
        };
        self.queue.session_mut().edit_pending = true;
        self.gate = Gate::Requested(request);
        Ok(request)
    }

    pub fn confirm_pause(&mut self, request: PauseRequest) -> Result<EditSnapshot, EditError> {
        if !matches!(self.gate, Gate::Requested(r) if r == request) {
            return Err(EditError::StaleRequest);
        }
        if self.session().task_slot_occupied() || self.state().in_flight.is_some() {
            return Err(EditError::InFlight);
        }
        let snapshot = self.snapshot()?;
        self.queue.session_mut().pause()?;
        self.queue.request_edit(request.epoch);
        self.gate = Gate::Paused(request, snapshot.clone());
        Ok(snapshot)
    }

    /// Non-blocking pause handoff for UI callers. An in-flight optimizer or
    /// camera keeps the request in `PauseRequested`, so the caller may cancel
    /// immediately or poll again after the current boundary completes.
    pub fn poll_pause(&mut self, request: PauseRequest) -> Result<Option<EditSnapshot>, EditError> {
        if let Gate::Paused(r, snapshot) = &self.gate
            && *r == request
        {
            return Ok(Some(snapshot.clone()));
        }
        if !matches!(self.gate, Gate::Requested(r) if r == request) {
            return Err(EditError::StaleRequest);
        }
        if self.session().task_slot_occupied() || self.state().in_flight.is_some() {
            return Ok(None);
        }
        self.confirm_pause(request).map(Some)
    }

    pub fn cancel_request(&mut self, request: PauseRequest) -> Result<(), EditError> {
        match self.gate {
            Gate::Requested(r) if r == request => {}
            Gate::Paused(r, _) if r == request => {
                self.queue.cancel_pending(Priority::Edit);
            }
            _ => return Err(EditError::StaleRequest),
        }
        self.end_edit();
        Ok(())
    }

    fn pin(&self, holder: Holder) -> Result<Option<AssetPin>, EditError> {
        let host = match &self.worker()?.points {
            Points::Published(host) => Some(host.clone()),
            Points::Owned(_) => self
                .checkpoint_source
                .as_ref()
                .and_then(std::sync::Weak::upgrade),
        };
        host.map(|host| host.pin(holder).map_err(|_| EditError::SnapshotChanged))
            .transpose()
    }

    /// A bound history outlives the edit gate (including when only redo remains).
    pub fn pin_history(
        &self,
        lease: EditLease,
        frame: &EditFrame,
    ) -> Result<Option<AssetPin>, EditError> {
        self.validate_result(lease, frame)?;
        self.pin(Holder::History)
    }

    pub fn acquire(&mut self, request: PauseRequest) -> Result<EditLease, EditError> {
        let Gate::Paused(current, snapshot) = &self.gate else {
            return Err(
                if matches!(self.gate, Gate::Locked(..) | Gate::Committed(_)) {
                    EditError::Busy
                } else {
                    EditError::NotPaused
                },
            );
        };
        if request != *current {
            return Err(EditError::StaleRequest);
        }
        if self.state().camera || self.state().in_flight.is_some() {
            return Err(EditError::InFlight);
        }
        if self.session().state() != RunState::Paused || self.snapshot()? != *snapshot {
            return Err(EditError::SnapshotChanged);
        }
        let pin = self.pin(Holder::Snapshot)?;
        let ticket = self.queue.dispatch_boundary().ok_or(EditError::InFlight)?;
        let valid = matches!(ticket.work(), Work::Edit { sequence } if *sequence == request.epoch);
        if self.queue.complete_checked(&ticket, valid) != Some(true) {
            return Err(EditError::StaleRequest);
        }
        let lease = EditLease(request);
        self.snapshot_pin = pin;
        self.gate = Gate::Locked(lease, snapshot.clone());
        Ok(lease)
    }

    fn confirmed_camera(&self) -> Result<Option<u64>, EditError> {
        let state = self.state();
        if state.camera || state.in_flight == Some(Priority::Camera) {
            return Err(EditError::InFlight);
        }
        // A failed render frees the ticket but leaves the request unconfirmed.
        if self.requested_camera != self.rendered_camera {
            return Err(EditError::StaleFrame);
        }
        Ok(self.rendered_camera)
    }

    pub fn preview(&mut self) -> Result<EditFrame, EditError> {
        let camera = self.confirmed_camera()?;
        let snapshot = self.snapshot()?;
        let lease = match &self.gate {
            Gate::Locked(lease, locked) => {
                if *locked != snapshot {
                    return Err(EditError::SnapshotChanged);
                }
                Some(*lease)
            }
            _ => None,
        };
        self.frame = self.frame.checked_add(1).ok_or(EditError::Exhausted)?;
        Ok(EditFrame {
            serial: self.frame,
            lease,
            camera,
            snapshot,
        })
    }

    /// Common acceptance gate for both asynchronous selection callbacks and
    /// the eventual write. A rejected result does not consume the lease.
    pub fn validate_result(&self, lease: EditLease, frame: &EditFrame) -> Result<(), EditError> {
        let Gate::Locked(active, snapshot) = &self.gate else {
            return Err(EditError::StaleLease);
        };
        if *active != lease {
            return Err(EditError::StaleLease);
        }
        let camera = self.confirmed_camera()?;
        if frame.serial != self.frame || frame.lease != Some(lease) || frame.camera != camera {
            return Err(EditError::StaleFrame);
        }
        if frame.snapshot != *snapshot || self.snapshot()? != *snapshot {
            return Err(EditError::SnapshotChanged);
        }
        Ok(())
    }

    /// One atomic topology change per lease. Delete takes the IDs to
    /// retire; Reorder takes a complete permutation. No raw row indices.
    pub fn commit(
        &mut self,
        lease: EditLease,
        frame: &EditFrame,
        selection: &[PointRef],
        cancel: &Cancellation,
    ) -> Result<(), EditError> {
        self.validate_result(lease, frame)?;
        if self.state().in_flight.is_some() {
            return Err(EditError::InFlight);
        }
        if cancel.is_cancelled() {
            self.end_edit();
            return Err(EditError::Cancelled);
        }
        let worker = self.worker()?;
        let n = worker.state.rows.len();
        if selection.is_empty() || selection.len() > n {
            return Err(EditError::InvalidSelection);
        }
        let mut selected = vec![false; n];
        let mut keep = Vec::with_capacity(n);
        for &point in selection {
            let i = worker.points.index_of(point)?;
            if std::mem::replace(&mut selected[i], true) {
                return Err(EditError::InvalidSelection);
            }
            if lease.0.kind == EditKind::Reorder {
                keep.push(i);
            }
        }
        match lease.0.kind {
            EditKind::Select => return Err(EditError::InvalidSelection),
            EditKind::Delete => keep.extend((0..n).filter(|&i| !selected[i])),
            EditKind::Reorder if keep.len() != n || keep.iter().copied().eq(0..n) => {
                return Err(EditError::InvalidSelection);
            }
            EditKind::Reorder => {}
        }
        let state = worker.state.gather(&keep).map_err(EditError::Rows)?;
        if cancel.is_cancelled() {
            self.end_edit();
            return Err(EditError::Cancelled);
        }
        let session = self.queue.session_mut();
        let worker = session
            .worker
            .as_mut()
            .ok_or(SessionError::WorkerReleased)?;
        // compact stages all scene tables before swapping them. Only
        // infallible moves follow that publication under this exclusive borrow.
        let Points::Owned(points) = &mut worker.points else {
            return Err(EditError::InvalidSelection);
        };
        points.compact(frame.snapshot.point_version, &keep)?;
        worker.state = state;
        session.worker_revision = Some(ModelRevision(worker.points.version().data));
        self.gate = Gate::Committed(lease);
        Ok(())
    }

    /// Releasing before commit aborts the edit. No writes have escaped.
    pub fn release(&mut self, lease: EditLease) -> Result<(), EditError> {
        match self.gate {
            Gate::Locked(active, _) | Gate::Committed(active) if active == lease => {}
            _ => return Err(EditError::StaleLease),
        }
        self.end_edit();
        Ok(())
    }

    fn end_edit(&mut self) {
        self.snapshot_pin = None;
        let session = self.queue.session_mut();
        session.edit_pending = false;
        if session.completed_steps == session.config.max_steps {
            session.release(RunState::Completed);
            self.queue.cancel_pending(Priority::Training);
        } else if session.state == RunState::Paused {
            session.state = RunState::Running;
        }
        self.gate = Gate::Observing;
    }

    pub fn stop(&mut self) -> Result<(), EditError> {
        if self.session().task_slot_occupied() {
            return Err(EditError::InFlight);
        }
        self.queue.session_mut().stop()?;
        self.snapshot_pin = None;
        self.queue.cancel_pending(Priority::Edit);
        self.queue.cancel_pending(Priority::Training);
        self.gate = Gate::Observing;
        Ok(())
    }
}

impl<T> EditScheduler<T, (), ()> {
    /// Selection-only session on a published asset. Unit rows are zero-sized.
    pub fn published(host: std::sync::Arc<pensieve_gpu::HostPoints>) -> Result<Self, EditError> {
        let state = TrainingRows {
            rows: vec![Default::default(); host.points().parameters().len()],
            optimizer_generation: 0,
            statistics_generation: 0,
        };
        Self::with_points(TrainingConfig::default(), Points::Published(host), state)
    }
}

impl EditFrame {
    pub fn edit_kind(&self) -> Option<EditKind> {
        self.lease.map(|lease| lease.0.kind)
    }

    pub fn rendered_camera(&self) -> Option<u64> {
        self.camera
    }
}

impl EditScheduler<(), (), ()> {
    /// Relinquish the lease but keep the completed checkpoint pinned. A
    /// normal release on the last step would dispose of the session, and
    /// with it the identity that makes the existing history safe to reuse.
    pub(crate) fn unlock_completed(
        &mut self,
        lease: EditLease,
        frame: &EditFrame,
    ) -> Result<PauseRequest, EditError> {
        self.validate_result(lease, frame)?;
        if self.session().completed_steps() != self.session().config().max_steps {
            return Err(EditError::Busy);
        }
        self.epoch = self.epoch.checked_add(1).ok_or(EditError::Exhausted)?;
        let request = PauseRequest {
            epoch: self.epoch,
            ..lease.0
        };
        self.queue.request_edit(request.epoch);
        self.snapshot_pin = None;
        self.gate = Gate::Paused(request, frame.snapshot.clone());
        Ok(request)
    }

    /// A read-only edit projection of a committed fixed-topology GPU run.
    /// The caller pins the actual optimizer and statistics for its lifetime.
    pub(crate) fn checkpoint_view(
        config: TrainingConfig,
        points: AssetPoints,
        step: u32,
        source: Option<std::sync::Weak<HostPoints>>,
    ) -> Result<Self, EditError> {
        let generation = u64::from(step);
        let rows = TrainingRows {
            rows: vec![Default::default(); points.parameters().len()],
            optimizer_generation: generation,
            statistics_generation: generation,
        };
        let mut view = Self::start(config, points, rows)?;
        view.checkpoint_source = source;
        let session = view.queue.session_mut();
        session.completed_steps = step;
        session.worker_revision = Some(ModelRevision(generation));
        Ok(view)
    }

    /// Bind a read-only photo editing view to a fully validated lock snapshot.
    /// The contract verifies point IDs, the issued-ID watermark, optimizer
    /// count and sampler cursor before any editor state is exposed. Resume
    /// still belongs to the owning photo step boundary, which retains the
    /// exact Adam planes and sampling contract.
    pub fn checkpoint_view_from_photo_snapshot(
        config: TrainingConfig,
        snapshot: &PhotoSnapshot,
        source: Option<std::sync::Weak<HostPoints>>,
    ) -> Result<Self, EditError> {
        snapshot
            .manifest
            .contract
            .validate(snapshot)
            .map_err(|_| EditError::SnapshotChanged)?;
        let manifest = &snapshot.manifest;
        let ids = manifest
            .ids
            .iter()
            .copied()
            .map(StablePointId)
            .collect::<Vec<_>>();
        let masks = EditMasks::new(ids.len()).map_err(|_| EditError::SnapshotChanged)?;
        let point_snapshot = PointSnapshot {
            version: PointVersion {
                asset: pensieve_scene::AssetId(manifest.contract.binding.asset),
                topology: manifest.topology,
                data: manifest.data,
            },
            last_issued: manifest.last_issued,
            parents: vec![None; ids.len()],
            attributes: vec![PointAttributes::default(); ids.len()],
            masks,
            parameters: snapshot.model.clone(),
            ids,
        };
        let points =
            AssetPoints::restore(point_snapshot).map_err(|_| EditError::SnapshotChanged)?;
        let version = points.version();
        let restored_ids = (0..snapshot.model.len())
            .map(|row| points.point_at(version, row).map(|point| point.id.0))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| EditError::SnapshotChanged)?;
        if version.topology != manifest.topology
            || version.data != manifest.data
            || points.last_issued() != manifest.last_issued
            || restored_ids != manifest.ids
        {
            return Err(EditError::SnapshotChanged);
        }
        Self::checkpoint_view(config, points, manifest.step, source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_engine::{PackedGaussians, editing::TrainingRow};
    use pensieve_scene::AssetId;

    #[test]
    fn rechecks_resident_generations_before_grant_and_commit() {
        let model = PackedGaussians::from_parts(1, 1, vec![0.; 10], vec![0.; 3], vec![0.]).unwrap();
        let mut run = EditScheduler::<(), u32, u32>::start(
            TrainingConfig::default(),
            AssetPoints::fresh(AssetId(1), model).unwrap(),
            TrainingRows {
                optimizer_generation: 1,
                statistics_generation: 2,
                rows: vec![TrainingRow::default()],
            },
        )
        .unwrap();
        let request = run.request_edit(EditKind::Delete).unwrap();
        let snapshot = run.confirm_pause(request).unwrap();
        run.queue
            .session_mut()
            .worker
            .as_mut()
            .unwrap()
            .state
            .optimizer_generation += 1;
        assert_eq!(run.acquire(request), Err(EditError::SnapshotChanged));
        assert_eq!(run.state().edits, 1);
        run.queue
            .session_mut()
            .worker
            .as_mut()
            .unwrap()
            .state
            .optimizer_generation -= 1;
        let lease = run.acquire(request).unwrap();
        let frame = run.preview().unwrap();
        let point = run
            .points()
            .unwrap()
            .point_at(snapshot.point_version, 0)
            .unwrap();
        run.queue
            .session_mut()
            .worker
            .as_mut()
            .unwrap()
            .state
            .statistics_generation += 1;
        assert_eq!(
            run.commit(lease, &frame, &[point], &Cancellation::default()),
            Err(EditError::SnapshotChanged)
        );
        assert_eq!(run.points().unwrap().version(), snapshot.point_version);
        assert_eq!(run.phase(), EditPhase::Locked);
        run.stop().unwrap();
    }

    #[test]
    fn pause_poll_is_nonblocking_and_cancel_releases_the_pending_gate() {
        let model = PackedGaussians::from_parts(1, 1, vec![0.; 10], vec![0.; 3], vec![0.]).unwrap();
        let mut run = EditScheduler::<(), u32, u32>::start(
            TrainingConfig::default(),
            AssetPoints::fresh(AssetId(2), model).unwrap(),
            TrainingRows {
                optimizer_generation: 0,
                statistics_generation: 0,
                rows: vec![TrainingRow::default()],
            },
        )
        .unwrap();
        run.request_training().unwrap();
        let work = run.dispatch_boundary().unwrap();
        let request = run.request_edit(EditKind::Delete).unwrap();
        assert_eq!(run.poll_pause(request), Ok(None));
        run.cancel_request(request).unwrap();
        assert_eq!(run.phase(), EditPhase::Observing);
        assert!(run.queue.state().in_flight.is_some());
        assert!(run.queue.current_task(&work).is_ok());
    }
}
