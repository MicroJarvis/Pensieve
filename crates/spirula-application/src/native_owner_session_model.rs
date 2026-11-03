//! Session-facing adapter: host config → `NativeOwnerStart`/`Stop` submit,
//! live subscription + bounded view cache for UI polls.
//!
//! Contract: `native-owner-ui-session-model-v1`. Does **not** call
//! [`crate::NativeOwnerPresentation::start`] — admission stays on the mailbox.

use std::path::PathBuf;

use spirula_core::{ContextKey, DomainError, ErrorCode, OutcomeView};

use crate::command::{Command, CommandPayload, SubmitOutcome};
use crate::event::{CommandResult, Event, EventCursor, EventEnvelope, ReplayOutcome};
use crate::ids::CommandId;
use crate::notify::{SubscribeError, Subscription};
use crate::session::ApplicationService;
use crate::state::SessionState;

/// Versioned UI↔session adapter contract id.
pub const NATIVE_OWNER_UI_SESSION_MODEL_CONTRACT: &str = "native-owner-ui-session-model-v1";

/// Host-owned start parameters. Never passed into Slint properties/callbacks.
#[derive(Clone, Debug)]
pub struct NativeOwnerHostConfig {
    pub dataset_path: PathBuf,
    pub max_steps: u64,
    pub seed: u64,
    pub session_tag: String,
}

/// UI-safe scalars/strings (no paths / GPU / prepared types).
#[derive(Clone, Debug, PartialEq)]
pub struct NativeOwnerSessionView {
    pub contract: String,
    pub run_command_id: Option<u64>,
    pub session_tag: String,
    pub phase: String,
    pub status_text: String,
    pub progress_text: String,
    pub step: u64,
    pub max_steps: u64,
    pub frame_index: u64,
    pub epoch: u64,
    pub cursor: u64,
    pub loss: f64,
    pub splats: u64,
    pub active_sh: i32,
    pub elapsed_ms: u64,
    pub error_text: String,
    pub can_start: bool,
    pub can_stop: bool,
    pub started_seen: bool,
    pub terminal_seen: bool,
    pub progress_after_terminal: bool,
    pub resync_count: u64,
}

impl Default for NativeOwnerSessionView {
    fn default() -> Self {
        Self {
            contract: NATIVE_OWNER_UI_SESSION_MODEL_CONTRACT.to_string(),
            run_command_id: None,
            session_tag: String::new(),
            phase: "Idle".into(),
            status_text: "idle".into(),
            progress_text: "0/0".into(),
            step: 0,
            max_steps: 0,
            frame_index: 0,
            epoch: 0,
            cursor: 0,
            loss: 0.0,
            splats: 0,
            active_sh: 0,
            elapsed_ms: 0,
            error_text: String::new(),
            can_start: true,
            can_stop: false,
            started_seen: false,
            terminal_seen: false,
            progress_after_terminal: false,
            resync_count: 0,
        }
    }
}

/// Bounded session event adapter for opt-in native owner UI.
///
/// Owns a [`Subscription`] and a single view cache — not a second training SM.
pub struct NativeOwnerSessionModel {
    subscription: Subscription,
    cursor: EventCursor,
    config: Option<NativeOwnerHostConfig>,
    view: NativeOwnerSessionView,
    active_start: Option<CommandId>,
    last_seq: u64,
}

impl NativeOwnerSessionModel {
    /// Attach to a live session (subscribe at current snapshot boundary).
    pub fn attach(app: &ApplicationService) -> Result<Self, SubscribeError> {
        let (subscription, snap) = app.subscribe()?;
        Ok(Self {
            subscription,
            cursor: snap.cursor,
            config: None,
            view: NativeOwnerSessionView::default(),
            active_start: None,
            last_seq: snap.seq,
        })
    }

    pub fn view(&self) -> &NativeOwnerSessionView {
        &self.view
    }

    pub fn configured(&self) -> bool {
        self.config.is_some()
    }

    /// Host-only configuration. Rejects empty path/tag and zero steps locally.
    pub fn configure(&mut self, config: NativeOwnerHostConfig) -> Result<(), DomainError> {
        validate_host_config(&config)?;
        self.view.session_tag = config.session_tag.clone();
        self.view.max_steps = config.max_steps;
        self.config = Some(config);
        self.refresh_gates();
        Ok(())
    }

    /// Submit [`CommandPayload::NativeOwnerStart`] — never calls presentation.start.
    pub fn start(&mut self, app: &ApplicationService) -> Result<(), DomainError> {
        let Some(config) = self.config.as_ref() else {
            return Err(model_err(
                ErrorCode::InvalidState,
                "config",
                "configure host config before start",
            ));
        };
        if self.view.can_stop || self.active_start.is_some() {
            return Err(model_err(
                ErrorCode::CommandInFlight,
                "phase",
                "native owner start already in flight",
            ));
        }
        validate_host_config(config)?;
        let payload = CommandPayload::NativeOwnerStart {
            dataset_path: config.dataset_path.to_string_lossy().into_owned(),
            max_steps: config.max_steps,
            seed: config.seed,
            session_tag: config.session_tag.clone(),
        };
        match app.submit(Command::new(payload)) {
            SubmitOutcome::Accepted { id } => {
                self.active_start = Some(id);
                self.view.run_command_id = Some(id.get());
                self.view.started_seen = false;
                self.view.terminal_seen = false;
                self.view.progress_after_terminal = false;
                self.view.error_text.clear();
                self.view.phase = "Starting".into();
                self.view.status_text = "starting…".into();
                self.view.step = 0;
                self.view.max_steps = config.max_steps;
                self.view.session_tag = config.session_tag.clone();
                self.refresh_gates();
                let _ = self.poll(app);
                Ok(())
            }
            SubmitOutcome::Rejected { error } => Err(error),
        }
    }

    /// Submit [`CommandPayload::NativeOwnerStop`] through the mailbox.
    pub fn stop(&mut self, app: &ApplicationService) -> Result<(), DomainError> {
        match app.submit(Command::new(CommandPayload::NativeOwnerStop)) {
            SubmitOutcome::Accepted { .. } => {
                let _ = self.poll(app);
                Ok(())
            }
            SubmitOutcome::Rejected { error } => Err(error),
        }
    }

    /// Drain live events; on seq gaps use [`ApplicationService::replay`] / resync.
    pub fn poll(&mut self, app: &ApplicationService) -> Result<(), DomainError> {
        let mut gap = false;
        while let Some(env) = self.subscription.try_recv() {
            if env.seq > self.last_seq.saturating_add(1) {
                gap = true;
            }
            self.apply_envelope(&env);
            self.last_seq = self.last_seq.max(env.seq);
            self.cursor = EventCursor::new(env.session_id, env.seq);
        }
        if gap {
            self.resync(app)?;
        }
        // Catch terminal if live fanout dropped Completed.
        if let Some(id) = self.active_start
            && !self.view.terminal_seen
        {
            match app.command_result(id) {
                CommandResult::Ready(env) => {
                    self.apply_envelope(&env);
                }
                CommandResult::Pending | CommandResult::Expired | CommandResult::Unknown => {}
            }
        }
        self.refresh_gates();
        Ok(())
    }

    /// Explicit refresh alias for UI timers.
    pub fn refresh(&mut self, app: &ApplicationService) -> Result<(), DomainError> {
        self.poll(app)
    }

    /// Test helper: pretend the live cursor lagged so the next poll sees a gap.
    #[cfg(test)]
    pub fn force_cursor_lag_for_test(&mut self, seq: u64) {
        self.last_seq = seq;
        self.cursor = EventCursor::new(self.cursor.session_id, seq);
    }

    fn resync(&mut self, app: &ApplicationService) -> Result<(), DomainError> {
        self.view.resync_count = self.view.resync_count.saturating_add(1);
        match app.replay(self.cursor) {
            Ok(ReplayOutcome::ControlEvents(events)) => {
                for env in events {
                    self.apply_envelope(&env);
                    self.last_seq = self.last_seq.max(env.seq);
                    self.cursor = EventCursor::new(env.session_id, env.seq);
                }
            }
            Ok(ReplayOutcome::ResyncRequired {
                snapshot,
                retained_terminals,
            }) => {
                self.last_seq = snapshot.seq;
                self.cursor = snapshot.cursor;
                if let Some(id) = snapshot.active_command {
                    self.active_start = Some(id);
                    self.view.run_command_id = Some(id.get());
                    self.view.phase = match snapshot.state {
                        SessionState::Preparing => "Starting",
                        SessionState::Running => "Running",
                        _ => self.view.phase.as_str(),
                    }
                    .into();
                }
                for env in retained_terminals {
                    self.apply_envelope(&env);
                    self.last_seq = self.last_seq.max(env.seq);
                }
            }
            Err(crate::event::CursorError::ForeignSession { error, .. })
            | Err(crate::event::CursorError::Future { error, .. }) => {
                return Err(error);
            }
        }
        Ok(())
    }

    fn apply_envelope(&mut self, env: &EventEnvelope) {
        match &env.event {
            Event::NativeOwnerStarted {
                session_tag,
                max_steps,
                ..
            } => {
                if self.view.terminal_seen {
                    return;
                }
                if self.view.started_seen {
                    return; // one Started
                }
                self.view.started_seen = true;
                self.view.session_tag = session_tag.clone();
                self.view.max_steps = *max_steps;
                self.view.phase = "Running".into();
                self.view.status_text = format!(
                    "running step {}/{} loss={:.6} splats={}",
                    self.view.step, self.view.max_steps, self.view.loss, self.view.splats
                );
                self.rewrite_progress_text();
            }
            Event::NativeOwnerStep {
                step,
                max_steps,
                frame_index,
                epoch,
                cursor,
                loss,
                splats,
                active_sh,
                elapsed_ms,
            } => {
                if self.view.terminal_seen {
                    self.view.progress_after_terminal = true;
                    return;
                }
                self.view.step = *step;
                self.view.max_steps = *max_steps;
                self.view.frame_index = *frame_index;
                self.view.epoch = *epoch;
                self.view.cursor = *cursor;
                self.view.loss = *loss;
                self.view.splats = *splats;
                self.view.active_sh = *active_sh;
                self.view.elapsed_ms = *elapsed_ms;
                if !self.view.started_seen {
                    self.view.started_seen = true;
                    self.view.phase = "Running".into();
                }
                self.view.status_text = format!(
                    "running step {}/{} loss={:.6} splats={}",
                    self.view.step, self.view.max_steps, self.view.loss, self.view.splats
                );
                self.rewrite_progress_text();
            }
            Event::Progress(p) => {
                if self.active_start.is_some() && env.command_id == self.active_start {
                    if self.view.terminal_seen {
                        self.view.progress_after_terminal = true;
                        return;
                    }
                    self.view.step = p.step;
                    if let Some(total) = p.total_steps {
                        self.view.max_steps = total;
                    }
                    self.view.splats = p.splats;
                    self.view.elapsed_ms = p.elapsed_ms;
                    self.rewrite_progress_text();
                }
            }
            Event::Completed { outcome } => {
                let for_start = self.active_start.is_some() && env.command_id == self.active_start;
                if !for_start {
                    return;
                }
                if self.view.terminal_seen {
                    return; // one terminal
                }
                self.view.terminal_seen = true;
                match outcome {
                    OutcomeView::Completed { step } => {
                        self.view.step = *step;
                        self.view.phase = "Finished".into();
                        self.view.status_text = format!(
                            "finished steps={} elapsed_ms={}",
                            self.view.step, self.view.elapsed_ms
                        );
                    }
                    OutcomeView::Canceled { step, .. } => {
                        self.view.step = *step;
                        self.view.phase = "Cancelled".into();
                        self.view.status_text = format!("cancelled after_steps={}", self.view.step);
                    }
                    OutcomeView::Failed { error } => {
                        self.view.phase = "Failed".into();
                        self.view.error_text = error.to_string();
                        self.view.status_text =
                            format!("failed after_steps={} {}", self.view.step, error);
                    }
                }
                self.active_start = None;
                self.rewrite_progress_text();
            }
            // Rejected commands are published without a command id by the
            // session owner. A rejection can therefore belong to another
            // caller; this model already receives its own rejection
            // synchronously from `start()` and must not terminate an active
            // run on an unrelated event.
            Event::CommandRejected { .. } => {}
            _ => {}
        }
    }

    fn rewrite_progress_text(&mut self) {
        self.view.progress_text = format!(
            "{}/{} frame={} epoch={} cursor={} sh={} ms={}",
            self.view.step,
            self.view.max_steps,
            self.view.frame_index,
            self.view.epoch,
            self.view.cursor,
            self.view.active_sh,
            self.view.elapsed_ms
        );
    }

    fn refresh_gates(&mut self) {
        let terminal_or_idle = matches!(
            self.view.phase.as_str(),
            "Idle" | "Finished" | "Cancelled" | "Failed"
        );
        self.view.can_start =
            terminal_or_idle && self.config.is_some() && self.active_start.is_none();
        self.view.can_stop = matches!(self.view.phase.as_str(), "Starting" | "Running")
            || self.active_start.is_some();
    }
}

fn validate_host_config(config: &NativeOwnerHostConfig) -> Result<(), DomainError> {
    if config.dataset_path.as_os_str().is_empty()
        || config.dataset_path.to_string_lossy().trim().is_empty()
    {
        return Err(model_err(
            ErrorCode::InvalidArgument,
            "dataset_path",
            "dataset path must be non-empty",
        ));
    }
    if config.session_tag.trim().is_empty() {
        return Err(model_err(
            ErrorCode::InvalidArgument,
            "session_tag",
            "session tag must be non-empty",
        ));
    }
    if config.max_steps == 0 {
        return Err(model_err(
            ErrorCode::ValueOutOfRange,
            "max_steps",
            "native owner max_steps must be > 0",
        ));
    }
    Ok(())
}

fn model_err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("message")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::SessionLimits;
    use std::time::Duration;

    fn host(steps: u64) -> NativeOwnerHostConfig {
        NativeOwnerHostConfig {
            dataset_path: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/datasets/tiny-colmap"),
            max_steps: steps,
            seed: 3,
            session_tag: "ui-session".into(),
        }
    }

    fn app_for_ui() -> ApplicationService {
        let mut limits = SessionLimits::for_test();
        limits.notification_queue_capacity = 64;
        limits.control_history_capacity = 64;
        ApplicationService::start(limits)
    }

    fn wait_terminal(app: &ApplicationService, model: &mut NativeOwnerSessionModel) {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            model.poll(app).unwrap();
            if model.view().terminal_seen {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("missing terminal {:?}", model.view());
    }

    #[test]
    fn rejects_unconfigured_and_zero_steps() {
        let app = app_for_ui();
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        let err = model.start(&app).expect_err("unconfigured");
        assert_eq!(err.code(), ErrorCode::InvalidState);

        let err = model
            .configure(NativeOwnerHostConfig {
                max_steps: 0,
                ..host(1)
            })
            .expect_err("zero");
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);

        let err = model.stop(&app).expect_err("stop before start");
        assert_eq!(err.code(), ErrorCode::InvalidState);
    }

    #[test]
    fn cpu_mailbox_start_poll_terminal_ordering() {
        let app = app_for_ui();
        app.set_native_owner_cpu_fixture_for_test(2);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(2)).unwrap();
        model.start(&app).unwrap();
        assert!(model.view().can_stop);

        wait_terminal(&app, &mut model);
        assert!(model.view().started_seen);
        assert_eq!(model.view().phase, "Finished");
        assert_eq!(model.view().step, 2);
        assert!(model.view().can_start);
        assert!(!model.view().can_stop);
        assert!(!model.view().progress_after_terminal);

        // Repeated stop after terminal → session InvalidState.
        let err = model.stop(&app).expect_err("stop after terminal");
        assert_eq!(err.code(), ErrorCode::InvalidState);
    }

    #[test]
    fn concurrent_start_rejected() {
        let app = app_for_ui();
        app.set_native_owner_cpu_fixture_for_test(64);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(64)).unwrap();
        model.start(&app).unwrap();
        let err = model.start(&app).expect_err("concurrent");
        assert_eq!(err.code(), ErrorCode::CommandInFlight);
        // Ensure the first run is still active before cooperative stop.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            model.poll(&app).unwrap();
            if model.view().can_stop && !model.view().terminal_seen {
                break;
            }
            if model.view().terminal_seen {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        if !model.view().terminal_seen {
            model.stop(&app).unwrap();
        }
        wait_terminal(&app, &mut model);
        assert!(
            matches!(model.view().phase.as_str(), "Cancelled" | "Finished"),
            "unexpected phase {}",
            model.view().phase
        );
    }

    #[test]
    fn unrelated_rejected_start_does_not_fail_active_model() {
        let app = app_for_ui();
        app.set_native_owner_cpu_fixture_for_test(64);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(64)).unwrap();
        model.start(&app).unwrap();

        let other = CommandPayload::NativeOwnerStart {
            dataset_path: host(1).dataset_path.to_string_lossy().into_owned(),
            max_steps: 1,
            seed: 99,
            session_tag: "other-caller".into(),
        };
        assert!(matches!(
            app.submit(Command::new(other)),
            SubmitOutcome::Rejected { .. }
        ));
        model.poll(&app).unwrap();
        assert!(!model.view().terminal_seen);
        assert!(matches!(
            model.view().phase.as_str(),
            "Starting" | "Running"
        ));

        model.stop(&app).unwrap();
        wait_terminal(&app, &mut model);
    }

    #[test]
    fn gap_triggers_replay_resync_path() {
        let app = app_for_ui();
        app.set_native_owner_cpu_fixture_for_test(1);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(1)).unwrap();
        model.start(&app).unwrap();
        wait_terminal(&app, &mut model);
        let before = model.view().resync_count;
        // Force a synthetic gap so the next live envelope (or replay) resyncs.
        model.force_cursor_lag_for_test(0);
        // ProbeLoad generates more control events to drain.
        let _ = app.submit(Command::new(CommandPayload::ProbeLoad {
            label: "gap".into(),
        }));
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            model.poll(&app).unwrap();
            if model.view().resync_count > before {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            model.view().resync_count > before,
            "expected resync after forced gap"
        );
        // Terminal state preserved (one terminal).
        assert!(model.view().terminal_seen);
        assert_eq!(model.view().phase, "Finished");
    }
}
