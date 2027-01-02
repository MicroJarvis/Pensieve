//! Training Run lifecycle and step-boundary configuration ownership.
//!
//! The session owns the worker and its task slot. A step receives a copied
//! configuration in [`TaskHandle`], so updates accepted while that step is in
//! flight can only become visible at the following boundary.

pub mod command;
pub mod editing;

use pensieve_engine::{Engine, EngineError, LearningRates, ModelRevision, TrainingSample};
use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicU64, Ordering},
};

pub const MAX_RUN_STEPS: u32 = 100_000_000;
pub const MAX_LEARNING_RATE: f64 = 1.0;

// Zero is reserved as the exhausted marker. The maximum session ID can be
// allocated once, after which every later allocation fails without wrapping.
static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainingConfig {
    pub sample: TrainingSample,
    pub max_steps: u32,
    pub rates: LearningRates,
}

impl TrainingConfig {
    pub fn validate(self) -> Result<(), ConfigError> {
        if self.max_steps == 0 || self.max_steps > MAX_RUN_STEPS {
            return Err(ConfigError::OutOfRange("max_steps"));
        }
        for (field, rate) in self.rates.named() {
            validate_rate(field, rate)?;
        }
        Ok(())
    }
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            sample: TrainingSample(0),
            max_steps: 1,
            rates: LearningRates {
                position: 0.0001,
                rotation: 0.001,
                scale: 0.005,
                color_dc: 0.002,
                color_rest: 0.0002,
                opacity: 0.012,
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigError {
    UnknownField(String),
    OutOfRange(&'static str),
    NonFinite(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TunableField {
    PositionRate,
    RotationRate,
    ScaleRate,
    ColorDcRate,
    ColorRestRate,
    OpacityRate,
}

impl TunableField {
    pub const ALL: [Self; 6] = [
        Self::PositionRate,
        Self::RotationRate,
        Self::ScaleRate,
        Self::ColorDcRate,
        Self::ColorRestRate,
        Self::OpacityRate,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PositionRate => "position_rate",
            Self::RotationRate => "rotation_rate",
            Self::ScaleRate => "scale_rate",
            Self::ColorDcRate => "color_dc_rate",
            Self::ColorRestRate => "color_rest_rate",
            Self::OpacityRate => "opacity_rate",
        }
    }

    fn from_str(field: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|candidate| candidate.as_str() == field)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConfigPatch {
    fields: BTreeMap<String, f64>,
}

impl ConfigPatch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a named field. Unknown names are deliberately retained until
    /// `update`, where the whole patch is rejected atomically.
    pub fn set(&mut self, field: impl Into<String>, value: f64) -> &mut Self {
        self.fields.insert(field.into(), value);
        self
    }

    pub fn with(mut self, field: impl Into<String>, value: f64) -> Self {
        self.set(field, value);
        self
    }

    pub fn set_tunable(&mut self, field: TunableField, value: f64) -> &mut Self {
        self.set(field.as_str(), value)
    }

    pub fn with_tunable(mut self, field: TunableField, value: f64) -> Self {
        self.set_tunable(field, value);
        self
    }

    pub fn fields(&self) -> impl Iterator<Item = (&str, f64)> {
        self.fields
            .iter()
            .map(|(field, value)| (field.as_str(), *value))
    }

    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunState {
    Configured,
    Running,
    Paused,
    Stopped,
    Cancelled,
    Failed,
    Completed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunOperation {
    Start,
    Pause,
    Resume,
    Stop,
    Cancel,
    Fail,
    DispatchStep,
    Update,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrainingFailure {
    Engine(EngineError),
    Message(String),
}

impl std::fmt::Display for TrainingFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Engine(error) => write!(f, "training engine failed: {error:?}"),
            Self::Message(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for TrainingFailure {}

#[derive(Clone, Debug, PartialEq)]
pub enum SessionError {
    InvalidTransition {
        operation: RunOperation,
        state: RunState,
    },
    InvalidConfig(ConfigError),
    StepFailed(TrainingFailure),
    StaleTask,
    NoTask,
    WorkerReleased,
    IdentityExhausted,
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidTransition { operation, state } => {
                write!(f, "cannot {operation:?} while run is {state:?}")
            }
            Self::InvalidConfig(error) => write!(f, "invalid training update: {error:?}"),
            Self::StepFailed(error) => write!(f, "{error}"),
            Self::StaleTask => f.write_str("step result belongs to an inactive task"),
            Self::NoTask => f.write_str("no step is in flight"),
            Self::WorkerReleased => f.write_str("training worker has been released"),
            Self::IdentityExhausted => f.write_str("training session identity space exhausted"),
        }
    }
}

impl std::error::Error for SessionError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepOutcome {
    pub revision: Option<ModelRevision>,
    pub loss: Option<f32>,
    pub visible: Option<u32>,
}

impl StepOutcome {
    pub const fn empty() -> Self {
        Self {
            revision: None,
            loss: None,
            visible: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaskHandle {
    session_id: u64,
    generation: u64,
    step: u32,
    config: TrainingConfig,
}

impl TaskHandle {
    pub fn step(self) -> u32 {
        self.step
    }

    pub fn session_id(self) -> u64 {
        self.session_id
    }

    pub fn config(self) -> TrainingConfig {
        self.config
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepRecord {
    pub step: u32,
    pub config: TrainingConfig,
    pub outcome: StepOutcome,
}

pub trait TrainingWorker {
    fn step(&mut self, config: TrainingConfig) -> Result<StepOutcome, TrainingFailure>;
}

/// Adapter for the public engine port. The engine remains synchronous and the
/// session provides the task-slot and stale-result boundary around it.
pub struct EngineWorker {
    engine: Engine,
}

impl EngineWorker {
    pub fn new(engine: Engine) -> Self {
        Self { engine }
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    pub fn into_engine(self) -> Engine {
        self.engine
    }
}

impl TrainingWorker for EngineWorker {
    fn step(&mut self, config: TrainingConfig) -> Result<StepOutcome, TrainingFailure> {
        let revision = self
            .engine
            .train_step_with_config(config.sample, config.rates)
            .map_err(TrainingFailure::Engine)?;
        let metrics = self.engine.latest_step();
        Ok(StepOutcome {
            revision: Some(revision),
            loss: metrics.map(|metrics| metrics.loss),
            visible: metrics.map(|metrics| metrics.visible),
        })
    }
}

pub struct TrainingSession<W> {
    session_id: u64,
    worker: Option<W>,
    config: TrainingConfig,
    pending: Option<TrainingConfig>,
    state: RunState,
    completed_steps: u32,
    // Only a step run on our own worker can attest its resident model.
    worker_revision: Option<ModelRevision>,
    generation: u64,
    in_flight: Option<TaskHandle>,
    invalidated_task: Option<TaskHandle>,
    // A request arriving during the final step must retain that commit
    // until the edit owner releases it or cancels the request.
    edit_pending: bool,
}

impl<W> TrainingSession<W> {
    pub fn new(config: TrainingConfig, worker: W) -> Result<Self, SessionError> {
        config.validate().map_err(SessionError::InvalidConfig)?;
        let session_id = allocate_session_id()?;
        Ok(Self {
            session_id,
            worker: Some(worker),
            config,
            pending: None,
            state: RunState::Configured,
            completed_steps: 0,
            worker_revision: None,
            generation: 0,
            in_flight: None,
            invalidated_task: None,
            edit_pending: false,
        })
    }

    pub fn state(&self) -> RunState {
        self.state
    }

    pub fn session_id(&self) -> u64 {
        self.session_id
    }

    pub fn config(&self) -> TrainingConfig {
        self.config
    }

    pub fn pending_config(&self) -> Option<TrainingConfig> {
        self.pending
    }

    pub fn completed_steps(&self) -> u32 {
        self.completed_steps
    }

    pub(crate) fn committed_worker(&self) -> Option<(&W, ModelRevision)> {
        Some((self.worker.as_ref()?, self.worker_revision?))
    }

    pub fn resources_held(&self) -> bool {
        self.worker.is_some()
    }

    pub fn task_slot_occupied(&self) -> bool {
        self.in_flight.is_some()
    }

    pub(crate) fn task_is_current(&self, task: TaskHandle) -> bool {
        task.session_id == self.session_id
            && task.generation == self.generation
            && self.in_flight == Some(task)
    }

    pub fn start(&mut self) -> Result<(), SessionError> {
        if self.state != RunState::Configured {
            return Err(self.transition(RunOperation::Start));
        }
        if self.worker.is_none() {
            return Err(SessionError::WorkerReleased);
        }
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or(SessionError::IdentityExhausted)?;
        self.state = RunState::Running;
        Ok(())
    }

    /// Enter a configured session at a verified committed checkpoint. The
    /// resource owner must restore its model and optimizer before calling this
    /// method. Keeping the step transition on the session prevents a UI from
    /// presenting a resumed run while its scheduler still starts at step one.
    pub fn resume_at(&mut self, step: u32) -> Result<(), SessionError> {
        if self.state != RunState::Configured {
            return Err(self.transition(RunOperation::Resume));
        }
        if self.worker.is_none() || step == 0 || step > self.config.max_steps {
            return Err(SessionError::InvalidConfig(ConfigError::OutOfRange(
                "checkpoint_step",
            )));
        }
        self.completed_steps = step;
        self.start()
    }

    /// Pausing an already paused run is intentionally idempotent.
    pub fn pause(&mut self) -> Result<(), SessionError> {
        match self.state {
            RunState::Running => {
                self.state = RunState::Paused;
                Ok(())
            }
            RunState::Paused => Ok(()),
            _ => Err(self.transition(RunOperation::Pause)),
        }
    }

    pub fn resume(&mut self) -> Result<(), SessionError> {
        if self.state == RunState::Paused {
            self.state = RunState::Running;
            Ok(())
        } else {
            Err(self.transition(RunOperation::Resume))
        }
    }

    pub fn stop(&mut self) -> Result<(), SessionError> {
        self.terminate(RunOperation::Stop, RunState::Stopped)
    }

    pub fn cancel(&mut self) -> Result<(), SessionError> {
        self.terminate(RunOperation::Cancel, RunState::Cancelled)
    }

    pub fn fail(&mut self, failure: TrainingFailure) -> Result<(), SessionError> {
        match self.state {
            RunState::Configured | RunState::Running | RunState::Paused => {
                self.release(RunState::Failed);
                Err(SessionError::StepFailed(failure))
            }
            _ => Err(self.transition(RunOperation::Fail)),
        }
    }

    pub fn update(&mut self, patch: ConfigPatch) -> Result<(), SessionError> {
        if !matches!(
            self.state,
            RunState::Configured | RunState::Running | RunState::Paused
        ) {
            return Err(self.transition(RunOperation::Update));
        }
        let base = self.pending.unwrap_or(self.config);
        let updated = apply_patch(base, &patch).map_err(SessionError::InvalidConfig)?;
        if self.state == RunState::Configured || self.in_flight.is_none() {
            self.config = updated;
            self.pending = None;
        } else {
            self.pending = Some(updated);
        }
        Ok(())
    }

    pub fn dispatch_step(&mut self) -> Result<TaskHandle, SessionError> {
        if self.state != RunState::Running || self.edit_pending {
            return Err(self.transition(RunOperation::DispatchStep));
        }
        if self.worker.is_none() {
            return Err(SessionError::WorkerReleased);
        }
        if self.in_flight.is_some() {
            return Err(SessionError::InvalidTransition {
                operation: RunOperation::DispatchStep,
                state: self.state,
            });
        }
        let step = self
            .completed_steps
            .checked_add(1)
            .ok_or(SessionError::InvalidConfig(ConfigError::OutOfRange(
                "max_steps",
            )))?;
        if step > self.config.max_steps {
            self.release(RunState::Completed);
            return Err(SessionError::InvalidTransition {
                operation: RunOperation::DispatchStep,
                state: self.state,
            });
        }
        let task = TaskHandle {
            session_id: self.session_id,
            generation: self.generation,
            step,
            config: self.config,
        };
        self.invalidated_task = None;
        self.in_flight = Some(task);
        Ok(task)
    }

    pub fn complete_step(
        &mut self,
        task: TaskHandle,
        result: Result<StepOutcome, TrainingFailure>,
    ) -> Result<StepRecord, SessionError> {
        if self.in_flight.is_none() {
            if self.invalidated_task == Some(task) {
                return Err(SessionError::StaleTask);
            }
            return Err(SessionError::NoTask);
        }
        if !self.task_is_current(task) {
            return Err(SessionError::StaleTask);
        }
        self.in_flight = None;
        let outcome = match result {
            Ok(outcome) => outcome,
            Err(error) => {
                self.release(RunState::Failed);
                return Err(SessionError::StepFailed(error));
            }
        };
        // An external callback advances the session but cannot certify that
        // the session-owned worker now holds this version of the parameters.
        self.worker_revision = None;
        self.completed_steps = task.step;
        if let Some(config) = self.pending.take() {
            self.config = config;
        }
        let record = StepRecord {
            step: task.step,
            config: task.config,
            outcome,
        };
        if task.step == self.config.max_steps && !self.edit_pending {
            self.release(RunState::Completed);
        }
        Ok(record)
    }

    pub fn run_step(&mut self) -> Result<StepRecord, SessionError>
    where
        W: TrainingWorker,
    {
        let task = self.dispatch_step()?;
        self.run_dispatched_step(task)
    }

    /// Execute the task currently owned by the session's slot.
    ///
    /// The caller supplies the handle it received from `dispatch_step`, so a
    /// callback from another session or generation is rejected before the
    /// worker runs and before any session state changes.
    pub fn run_dispatched_step(&mut self, task: TaskHandle) -> Result<StepRecord, SessionError>
    where
        W: TrainingWorker,
    {
        if !self.task_is_current(task) {
            return if self.invalidated_task == Some(task) {
                Err(SessionError::StaleTask)
            } else {
                Err(SessionError::NoTask)
            };
        }
        let result = match self.worker.as_mut() {
            Some(worker) => worker.step(task.config),
            None => return Err(SessionError::WorkerReleased),
        };
        let record = self.complete_step(task, result)?;
        self.worker_revision = record.outcome.revision;
        Ok(record)
    }

    fn terminate(&mut self, operation: RunOperation, state: RunState) -> Result<(), SessionError> {
        match self.state {
            RunState::Running | RunState::Paused => {
                self.release(state);
                Ok(())
            }
            _ => Err(self.transition(operation)),
        }
    }

    fn release(&mut self, state: RunState) {
        self.edit_pending = false;
        self.invalidated_task = self.in_flight.take();
        self.pending = None;
        self.worker.take();
        self.generation = self.generation.saturating_add(1);
        self.state = state;
    }

    fn transition(&self, operation: RunOperation) -> SessionError {
        SessionError::InvalidTransition {
            operation,
            state: self.state,
        }
    }
}

impl TrainingSession<EngineWorker> {
    pub fn from_engine(config: TrainingConfig, engine: Engine) -> Result<Self, SessionError> {
        Self::new(config, EngineWorker::new(engine))
    }
}

fn validate_rate(field: &'static str, value: f64) -> Result<(), ConfigError> {
    if !value.is_finite() {
        return Err(ConfigError::NonFinite(field));
    }
    if !(0.0 < value && value <= MAX_LEARNING_RATE) {
        return Err(ConfigError::OutOfRange(field));
    }
    if !(value as f32).is_finite() || (value as f32) <= 0.0 {
        return Err(ConfigError::OutOfRange(field));
    }
    Ok(())
}

fn allocate_session_id() -> Result<u64, SessionError> {
    NEXT_SESSION_ID
        .try_update(Ordering::AcqRel, Ordering::Acquire, next_session_id)
        .map_err(|_| SessionError::IdentityExhausted)
}

fn next_session_id(current: u64) -> Option<u64> {
    if current == 0 {
        None
    } else if current == u64::MAX {
        Some(0)
    } else {
        Some(current + 1)
    }
}

fn apply_patch(
    mut config: TrainingConfig,
    patch: &ConfigPatch,
) -> Result<TrainingConfig, ConfigError> {
    for (field, value) in patch.fields() {
        let field_kind = TunableField::from_str(field)
            .ok_or_else(|| ConfigError::UnknownField(field.to_owned()))?;
        validate_rate(field_kind.as_str(), value)?;
        match field_kind {
            TunableField::PositionRate => config.rates.position = value,
            TunableField::RotationRate => config.rates.rotation = value,
            TunableField::ScaleRate => config.rates.scale = value,
            TunableField::ColorDcRate => config.rates.color_dc = value,
            TunableField::ColorRestRate => config.rates.color_rest = value,
            TunableField::OpacityRate => config.rates.opacity = value,
        }
    }
    config.validate()?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Default)]
    struct MockWorker {
        seen: Rc<RefCell<Vec<TrainingConfig>>>,
        fail: bool,
    }

    impl TrainingWorker for MockWorker {
        fn step(&mut self, config: TrainingConfig) -> Result<StepOutcome, TrainingFailure> {
            self.seen.borrow_mut().push(config);
            if self.fail {
                Err(TrainingFailure::Message("injected".into()))
            } else {
                Ok(StepOutcome::empty())
            }
        }
    }

    fn config() -> TrainingConfig {
        TrainingConfig {
            sample: TrainingSample(97),
            max_steps: 3,
            ..TrainingConfig::default()
        }
    }

    #[test]
    fn lifecycle_and_duplicate_pause_are_explicit() {
        let mut session = TrainingSession::new(config(), MockWorker::default()).unwrap();
        assert_eq!(session.state(), RunState::Configured);
        assert!(session.resume().is_err());
        session.start().unwrap();
        session.pause().unwrap();
        session.pause().unwrap();
        session.resume().unwrap();
        session.stop().unwrap();
        assert_eq!(session.state(), RunState::Stopped);
        assert!(!session.resources_held());
        assert!(session.resume().is_err());
        assert!(session.cancel().is_err());
    }

    #[test]
    fn resume_at_restores_committed_step_before_dispatch() {
        let mut session = TrainingSession::new(
            TrainingConfig {
                max_steps: 5,
                ..config()
            },
            MockWorker::default(),
        )
        .unwrap();
        session.resume_at(3).unwrap();
        assert_eq!(session.state(), RunState::Running);
        assert_eq!(session.completed_steps(), 3);
        assert_eq!(session.dispatch_step().unwrap().step(), 4);
    }

    #[test]
    fn step_snapshot_and_next_boundary_hot_update() {
        let mut session = TrainingSession::new(config(), MockWorker::default()).unwrap();
        session.start().unwrap();
        let first = session.dispatch_step().unwrap();
        let original = first.config();
        let patch = ConfigPatch::new().with_tunable(TunableField::PositionRate, 0.5);
        session.update(patch).unwrap();
        assert_eq!(session.config(), original);
        assert_ne!(session.pending_config(), None);
        let record = session
            .complete_step(first, Ok(StepOutcome::empty()))
            .unwrap();
        assert_eq!(record.config, original);
        let second = session.dispatch_step().unwrap();
        assert_eq!(second.config().rates.position, 0.5);
        assert_eq!(session.config().rates.position, 0.5);
        assert_eq!(session.pending_config(), None);
    }

    #[test]
    fn invalid_mixed_patch_is_atomic_and_preserves_pending() {
        let mut session = TrainingSession::new(config(), MockWorker::default()).unwrap();
        session.start().unwrap();
        let _task = session.dispatch_step().unwrap();
        session
            .update(ConfigPatch::new().with_tunable(TunableField::ScaleRate, 0.25))
            .unwrap();
        let current = session.config();
        let pending = session.pending_config();
        for bad in [
            ConfigPatch::new().with("unknown", 0.25),
            ConfigPatch::new().with_tunable(TunableField::OpacityRate, 0.0),
            ConfigPatch::new().with_tunable(TunableField::OpacityRate, -1.0),
            ConfigPatch::new().with_tunable(TunableField::OpacityRate, f64::NAN),
            ConfigPatch::new().with_tunable(TunableField::OpacityRate, f64::INFINITY),
            ConfigPatch::new().with_tunable(TunableField::OpacityRate, 2.0),
            ConfigPatch::new()
                .with_tunable(TunableField::PositionRate, 0.5)
                .with("outside", 0.25),
        ] {
            if bad.is_empty() {
                continue;
            }
            assert!(session.update(bad).is_err());
            assert_eq!(session.config(), current);
            assert_eq!(session.pending_config(), pending);
        }
    }

    #[test]
    fn terminal_paths_release_worker_and_reject_late_results() {
        for terminal in [RunState::Stopped, RunState::Cancelled] {
            let mut session = TrainingSession::new(config(), MockWorker::default()).unwrap();
            session.start().unwrap();
            let task = session.dispatch_step().unwrap();
            if terminal == RunState::Stopped {
                session.stop().unwrap();
            } else {
                session.cancel().unwrap();
            }
            assert_eq!(session.state(), terminal);
            assert!(!session.resources_held());
            assert!(!session.task_slot_occupied());
            assert_eq!(
                session.complete_step(task, Ok(StepOutcome::empty())),
                Err(SessionError::StaleTask)
            );
        }

        let mut failed = TrainingSession::new(
            config(),
            MockWorker {
                fail: true,
                ..MockWorker::default()
            },
        )
        .unwrap();
        failed.start().unwrap();
        assert_eq!(
            failed.run_step(),
            Err(SessionError::StepFailed(TrainingFailure::Message(
                "injected".into()
            )))
        );
        assert_eq!(failed.state(), RunState::Failed);
        assert!(!failed.resources_held());
        assert!(failed.resume().is_err());
    }

    #[test]
    fn r1_cross_session_old_callback_must_be_rejected() {
        let mut old = TrainingSession::new(config(), MockWorker::default()).unwrap();
        old.start().unwrap();
        let old_task = old.dispatch_step().unwrap();
        old.stop().unwrap();

        let mut new = TrainingSession::new(config(), MockWorker::default()).unwrap();
        new.start().unwrap();
        let new_task = new.dispatch_step().unwrap();
        assert_ne!(old_task, new_task);
        assert_ne!(old_task.session_id(), new_task.session_id());
        assert_eq!(old_task.step(), new_task.step());
        assert_eq!(old_task.config(), new_task.config());
        assert_eq!(
            new.complete_step(old_task, Ok(StepOutcome::empty())),
            Err(SessionError::StaleTask)
        );
        assert_eq!(new.state(), RunState::Running);
        assert_eq!(new.completed_steps(), 0);
        assert_eq!(new.config(), config());
        assert_eq!(new.pending_config(), None);
        assert!(new.task_slot_occupied());
        assert!(new.resources_held());
        assert_eq!(
            new.complete_step(new_task, Ok(StepOutcome::empty()))
                .unwrap()
                .step,
            1
        );
        assert_eq!(new.state(), RunState::Running);
    }

    #[test]
    fn cross_session_callbacks_are_rejected_after_every_terminal_path() {
        for terminal in [
            RunState::Stopped,
            RunState::Cancelled,
            RunState::Failed,
            RunState::Completed,
        ] {
            let terminal_config = TrainingConfig {
                max_steps: 1,
                ..config()
            };
            let mut old = TrainingSession::new(terminal_config, MockWorker::default()).unwrap();
            old.start().unwrap();
            let old_task = old.dispatch_step().unwrap();
            match terminal {
                RunState::Stopped => old.stop().unwrap(),
                RunState::Cancelled => old.cancel().unwrap(),
                RunState::Failed => assert_eq!(
                    old.complete_step(
                        old_task,
                        Err(TrainingFailure::Message("old failure".into()))
                    ),
                    Err(SessionError::StepFailed(TrainingFailure::Message(
                        "old failure".into()
                    )))
                ),
                RunState::Completed => {
                    assert_eq!(
                        old.complete_step(old_task, Ok(StepOutcome::empty()))
                            .unwrap()
                            .step,
                        1
                    );
                }
                _ => unreachable!(),
            }
            assert_eq!(old.state(), terminal);
            assert!(!old.resources_held());
            assert!(!old.task_slot_occupied());

            let mut new = TrainingSession::new(terminal_config, MockWorker::default()).unwrap();
            new.start().unwrap();
            let new_task = new.dispatch_step().unwrap();
            assert_ne!(old_task.session_id(), new_task.session_id());
            assert_eq!(old_task.step(), new_task.step());
            assert_eq!(old_task.config(), new_task.config());

            let current = new.config();
            let pending = TrainingConfig {
                rates: LearningRates {
                    position: 0.5,
                    ..current.rates
                },
                ..current
            };
            new.update(ConfigPatch::new().with_tunable(TunableField::PositionRate, 0.5))
                .unwrap();
            assert_eq!(new.config(), current);
            assert_eq!(new.pending_config(), Some(pending));

            for result in [
                Ok(StepOutcome::empty()),
                Err(TrainingFailure::Message("late old callback".into())),
            ] {
                assert_eq!(
                    new.complete_step(old_task, result),
                    Err(SessionError::StaleTask)
                );
                assert_eq!(new.state(), RunState::Running);
                assert_eq!(new.completed_steps(), 0);
                assert_eq!(new.config(), current);
                assert_eq!(new.pending_config(), Some(pending));
                assert_eq!(new.in_flight, Some(new_task));
                assert!(new.task_slot_occupied());
                assert!(new.resources_held());
            }

            let record = new
                .complete_step(new_task, Ok(StepOutcome::empty()))
                .unwrap();
            assert_eq!(record.step, 1);
            assert_eq!(record.config, current);
            assert_eq!(new.state(), RunState::Completed);
            assert_eq!(new.completed_steps(), 1);
            assert_eq!(new.config(), pending);
            assert_eq!(new.pending_config(), None);
            assert!(!new.task_slot_occupied());
            assert!(!new.resources_held());
        }
    }

    #[test]
    fn session_identity_allocation_is_monotonic_and_exhausts_without_wrap() {
        assert_eq!(next_session_id(0), None);
        assert_eq!(next_session_id(1), Some(2));
        assert_eq!(next_session_id(u64::MAX - 1), Some(u64::MAX));
        assert_eq!(next_session_id(u64::MAX), Some(0));
        assert_eq!(next_session_id(next_session_id(u64::MAX).unwrap()), None);
    }

    #[test]
    fn concurrent_session_creation_allocates_unique_ids() {
        let mut joins = Vec::new();
        for _ in 0..32 {
            joins.push(std::thread::spawn(|| {
                TrainingSession::new(config(), ()).unwrap().session_id()
            }));
        }
        let mut ids = joins
            .into_iter()
            .map(|join| join.join().unwrap())
            .collect::<Vec<_>>();
        ids.sort_unstable();
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn completion_releases_exactly_at_last_step() {
        let mut session = TrainingSession::new(config(), MockWorker::default()).unwrap();
        session.start().unwrap();
        for step in 1..=3 {
            let record = session.run_step().unwrap();
            assert_eq!(record.step, step);
            if step < 3 {
                assert_eq!(session.state(), RunState::Running);
                assert!(session.resources_held());
            }
        }
        assert_eq!(session.state(), RunState::Completed);
        assert!(!session.resources_held());
        assert!(session.run_step().is_err());
    }
}
