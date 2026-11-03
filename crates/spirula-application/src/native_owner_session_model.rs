//! Session-facing adapter: host config → `NativeOwnerStart`/`Stop` submit,
//! live subscription + bounded view cache for UI polls.
//!
//! Contract: `native-owner-ui-session-model-v1`. Does **not** call
//! [`crate::NativeOwnerPresentation::start`] — admission stays on the mailbox.

use std::path::PathBuf;

use spirula_core::{ContextKey, DomainError, ErrorCode, OutcomeView};

use crate::bound::IMAGE_PATH_MAX_BYTES;
use crate::command::{Command, CommandPayload, SubmitOutcome};
use crate::event::{CommandResult, Event, EventCursor, EventEnvelope, ReplayOutcome};
use crate::ids::{CommandId, SessionId};
use crate::limits::SessionLimits;
use crate::notify::{SubscribeError, Subscription};
use crate::session::ApplicationService;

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
    session_id: SessionId,
    limits: SessionLimits,
    cursor: EventCursor,
    config: Option<NativeOwnerHostConfig>,
    view: NativeOwnerSessionView,
    active_start: Option<CommandId>,
    active_run: Option<crate::RunId>,
    last_seq: u64,
    /// Stable control-recovery boundary recorded at the last
    /// [`Self::start`] submit (session seq before that start's events).
    /// `recover_controls_before` replays from here — never from seq 0 — so
    /// prior-run history expiry cannot force ResyncRequired that drops the
    /// still-retained current-run Started.
    run_recover_cursor: EventCursor,
    /// Bound live drain so a stuck publisher cannot grow this adapter unboundedly.
    drain_cap: usize,
}

impl NativeOwnerSessionModel {
    /// Attach to a live session (subscribe at current snapshot boundary).
    pub fn attach(app: &ApplicationService) -> Result<Self, SubscribeError> {
        let (subscription, snap) = app.subscribe()?;
        let limits = app.limits();
        Ok(Self {
            subscription,
            session_id: snap.session_id,
            limits: limits.clone(),
            cursor: snap.cursor,
            config: None,
            view: NativeOwnerSessionView::default(),
            active_start: None,
            active_run: None,
            last_seq: snap.seq,
            run_recover_cursor: snap.cursor,
            drain_cap: limits.notification_queue_capacity.max(8).saturating_mul(4),
        })
    }

    pub fn view(&self) -> &NativeOwnerSessionView {
        &self.view
    }

    pub fn configured(&self) -> bool {
        self.config.is_some()
    }

    /// Host-only configuration. Rejects empty path/tag, zero steps, oversized
    /// fields, and configure-while-run.
    pub fn configure(&mut self, config: NativeOwnerHostConfig) -> Result<(), DomainError> {
        if self.active_start.is_some() && !self.view.terminal_seen {
            return Err(model_err(
                ErrorCode::InvalidState,
                "phase",
                "cannot configure while a native owner run is active",
            ));
        }
        validate_host_config(&config, &self.limits)?;
        // Retain configuration only after size checks succeed.
        self.view.session_tag = config.session_tag.clone();
        self.view.max_steps = config.max_steps;
        self.config = Some(config);
        self.refresh_gates();
        Ok(())
    }

    /// Submit [`CommandPayload::NativeOwnerStart`] — never calls presentation.start.
    pub fn start(&mut self, app: &ApplicationService) -> Result<(), DomainError> {
        if self.session_id != app.session_id() {
            return Err(model_err(
                ErrorCode::InvalidState,
                "session",
                "model attached to a different ApplicationService",
            ));
        }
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
        validate_host_config(config, &self.limits)?;
        let payload = CommandPayload::NativeOwnerStart {
            dataset_path: config.dataset_path.to_string_lossy().into_owned(),
            max_steps: config.max_steps,
            seed: config.seed,
            session_tag: config.session_tag.clone(),
        };
        let tag = config.session_tag.clone();
        let max_steps = config.max_steps;
        // Freeze recovery boundary *before* submit so this run's controls are
        // exactly `seq > run_recover_cursor` even after older ring entries drop.
        let snap = app.snapshot();
        let recover_cursor = EventCursor::new(self.session_id, snap.seq);
        match app.submit(Command::new(payload)) {
            SubmitOutcome::Accepted { id } => {
                self.run_recover_cursor = recover_cursor;
                self.begin_owned_run(id, &tag, max_steps);
                let _ = self.poll(app);
                Ok(())
            }
            SubmitOutcome::Rejected { error } => Err(error),
        }
    }

    /// Submit [`CommandPayload::NativeOwnerStop`] through the mailbox.
    pub fn stop(&mut self, app: &ApplicationService) -> Result<(), DomainError> {
        if self.session_id != app.session_id() {
            return Err(model_err(
                ErrorCode::InvalidState,
                "session",
                "model attached to a different ApplicationService",
            ));
        }
        match app.submit(Command::new(CommandPayload::NativeOwnerStop)) {
            SubmitOutcome::Accepted { .. } => {
                let _ = self.poll(app);
                Ok(())
            }
            SubmitOutcome::Rejected { error } => Err(error),
        }
    }

    /// Drain live events; on seq gaps replay from the **pre-gap** cursor.
    pub fn poll(&mut self, app: &ApplicationService) -> Result<(), DomainError> {
        if self.session_id != app.session_id() {
            return Err(model_err(
                ErrorCode::InvalidState,
                "session",
                "model attached to a different ApplicationService",
            ));
        }

        let mut batch = Vec::new();
        while batch.len() < self.drain_cap {
            let Some(env) = self.subscription.try_recv() else {
                break;
            };
            if env.session_id != self.session_id {
                continue;
            }
            batch.push(env);
        }

        self.consume_batch(app, &batch)?;

        // Catch terminal if live fanout dropped Completed / history still retains it.
        if let Some(id) = self.active_start
            && !self.view.terminal_seen
        {
            match app.command_result(id) {
                CommandResult::Ready(env) => {
                    // Drop-NEW can leave no later live event to expose a gap;
                    // progress-only apply may also have advanced last_seq past
                    // Started. Recover controls strictly before terminal.seq
                    // (ignoring the possibly-too-high watermark), then apply.
                    if !self.view.started_seen {
                        self.recover_controls_before(app, env.seq)?;
                    }
                    self.apply_envelope(&env);
                    if env.seq > self.last_seq {
                        self.last_seq = env.seq;
                        self.cursor = EventCursor::new(env.session_id, env.seq);
                    }
                }
                CommandResult::Expired => {
                    // Terminal cache loss: do not invent Started; mark failed.
                    self.view.terminal_seen = true;
                    self.view.phase = "Failed".into();
                    self.view.error_text = "command terminal expired from result cache".into();
                    self.view.status_text = self.view.error_text.clone();
                    self.active_start = None;
                    self.active_run = None;
                }
                CommandResult::Pending | CommandResult::Unknown => {}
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
        self.cursor = EventCursor::new(self.session_id, seq);
    }

    /// Test helper: feed a synthetic live batch through the same gap consumer.
    #[cfg(test)]
    pub fn consume_batch_for_test(
        &mut self,
        app: &ApplicationService,
        batch: &[EventEnvelope],
    ) -> Result<(), DomainError> {
        self.consume_batch(app, batch)
    }

    fn consume_batch(
        &mut self,
        app: &ApplicationService,
        batch: &[EventEnvelope],
    ) -> Result<(), DomainError> {
        let mut i = 0;
        while i < batch.len() {
            let env = &batch[i];
            if env.seq <= self.last_seq {
                i += 1;
                continue;
            }
            if env.seq > self.last_seq.saturating_add(1) {
                // Recover with the pre-gap cursor. Watermark advances only from
                // replayed controls and live events we actually consume — never
                // from a separate app.snapshot() (replay∥snapshot is racy and
                // would skip unreplayed controls / unapplied owned Steps).
                let recover = self.cursor;
                self.resync_from(app, recover)?;
                while i < batch.len() && batch[i].seq <= self.last_seq {
                    i += 1;
                }
                if i >= batch.len() {
                    break;
                }
                let live = &batch[i];
                if live.seq == self.last_seq.saturating_add(1) {
                    // Contiguous after control replay — normal apply below.
                    continue;
                }
                // Still gapped: progress-only hole or a control we already hold.
                // Recover controls strictly before this live seq first so a
                // prior progress-only watermark cannot hide Started.
                if !self.view.started_seen {
                    self.recover_controls_before(app, live.seq)?;
                }
                self.apply_envelope(live);
                self.last_seq = live.seq;
                self.cursor = EventCursor::new(live.session_id, live.seq);
                i += 1;
                continue;
            }
            self.apply_envelope(env);
            self.last_seq = env.seq;
            self.cursor = EventCursor::new(env.session_id, env.seq);
            i += 1;
        }
        Ok(())
    }

    fn begin_owned_run(&mut self, id: CommandId, session_tag: &str, max_steps: u64) {
        let resync_count = self.view.resync_count;
        let contract = self.view.contract.clone();
        // Reset ALL run-specific fields; retain configuration + gap counters.
        self.view = NativeOwnerSessionView {
            contract,
            run_command_id: Some(id.get()),
            session_tag: session_tag.to_string(),
            phase: "Starting".into(),
            status_text: "starting…".into(),
            progress_text: format!("0/{max_steps}"),
            step: 0,
            max_steps,
            frame_index: 0,
            epoch: 0,
            cursor: 0,
            loss: 0.0,
            splats: 0,
            active_sh: 0,
            elapsed_ms: 0,
            error_text: String::new(),
            can_start: false,
            can_stop: true,
            started_seen: false,
            terminal_seen: false,
            progress_after_terminal: false,
            resync_count,
        };
        self.active_start = Some(id);
        self.active_run = None;
        self.refresh_gates();
    }

    fn resync_from(
        &mut self,
        app: &ApplicationService,
        cursor: EventCursor,
    ) -> Result<(), DomainError> {
        self.view.resync_count = self.view.resync_count.saturating_add(1);
        match app.replay(cursor) {
            Ok(ReplayOutcome::ControlEvents(events)) => {
                for env in events {
                    if env.session_id != self.session_id {
                        continue;
                    }
                    if env.seq <= self.last_seq {
                        continue;
                    }
                    self.apply_envelope(&env);
                    self.last_seq = env.seq;
                    self.cursor = EventCursor::new(env.session_id, env.seq);
                }
            }
            Ok(ReplayOutcome::ResyncRequired {
                snapshot,
                retained_terminals,
            }) => {
                if snapshot.session_id != self.session_id {
                    return Err(model_err(
                        ErrorCode::InvalidState,
                        "session",
                        "resync snapshot belongs to a foreign session",
                    ));
                }
                self.last_seq = snapshot.seq;
                self.cursor = snapshot.cursor;
                // Never adopt arbitrary snapshot.active_command (may be Preview/Probe).
                for env in retained_terminals {
                    if env.session_id != self.session_id {
                        continue;
                    }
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

    /// Apply retained controls with `seq < before_seq` even when `last_seq`
    /// was already advanced by progress-only live events (which would make a
    /// normal `resync_from(self.cursor)` skip Started).
    ///
    /// Replays from [`Self::run_recover_cursor`] (frozen at start submit), not
    /// seq 0 — so prior-run ring expiry does not ResyncRequired-away a still
    /// retained current-run Started.
    fn recover_controls_before(
        &mut self,
        app: &ApplicationService,
        before_seq: u64,
    ) -> Result<(), DomainError> {
        self.view.resync_count = self.view.resync_count.saturating_add(1);
        let recover = self.run_recover_cursor;
        match app.replay(recover) {
            Ok(ReplayOutcome::ControlEvents(events)) => {
                self.apply_controls_before(before_seq, &events);
            }
            Ok(ReplayOutcome::ResyncRequired {
                snapshot,
                retained_terminals,
            }) => {
                if snapshot.session_id != self.session_id {
                    return Err(model_err(
                        ErrorCode::InvalidState,
                        "session",
                        "resync snapshot belongs to a foreign session",
                    ));
                }
                // Recover boundary itself is behind dropped *prior* controls.
                // That is not "current Started expired": pull still-retained
                // ring entries (owns_envelope filters other runs) and advance
                // the recover cursor past the expired zone.
                let retained = app.retained_control_events();
                self.apply_controls_before(before_seq, &retained);
                for env in retained_terminals {
                    if env.session_id != self.session_id || env.seq >= before_seq {
                        continue;
                    }
                    self.apply_envelope(&env);
                    if env.seq > self.last_seq {
                        self.last_seq = env.seq;
                        self.cursor = EventCursor::new(env.session_id, env.seq);
                    }
                }
                if let Some(min_retained) = retained.iter().map(|e| e.seq).min() {
                    let advanced = min_retained.saturating_sub(1);
                    if advanced > self.run_recover_cursor.seq {
                        self.run_recover_cursor = EventCursor::new(self.session_id, advanced);
                    }
                }
            }
            Err(crate::event::CursorError::ForeignSession { error, .. })
            | Err(crate::event::CursorError::Future { error, .. }) => {
                return Err(error);
            }
        }
        Ok(())
    }

    fn apply_controls_before(&mut self, before_seq: u64, events: &[EventEnvelope]) {
        for env in events {
            if env.session_id != self.session_id {
                continue;
            }
            if env.seq >= before_seq {
                continue;
            }
            self.apply_envelope(env);
            if env.seq > self.last_seq {
                self.last_seq = env.seq;
                self.cursor = EventCursor::new(env.session_id, env.seq);
            }
        }
    }

    fn owns_envelope(&self, env: &EventEnvelope) -> bool {
        if env.session_id != self.session_id {
            return false;
        }
        match self.active_start {
            Some(id) => env.command_id == Some(id),
            None => false,
        }
    }

    fn apply_envelope(&mut self, env: &EventEnvelope) {
        match &env.event {
            Event::NativeOwnerStarted {
                session_tag,
                max_steps,
                ..
            } => {
                if !self.owns_envelope(env) {
                    return;
                }
                if self.view.terminal_seen || self.view.started_seen {
                    return;
                }
                if let Some(run) = env.run_id {
                    self.active_run = Some(run);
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
                if !self.owns_envelope(env) {
                    return;
                }
                if let (Some(expected), Some(got)) = (self.active_run, env.run_id)
                    && expected != got
                {
                    return;
                }
                if self.view.terminal_seen {
                    self.view.progress_after_terminal = true;
                    return;
                }
                // Do not fabricate Started from Step — wait for control Started
                // (or accept progress only after Started was observed).
                if !self.view.started_seen {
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
                self.view.status_text = format!(
                    "running step {}/{} loss={:.6} splats={}",
                    self.view.step, self.view.max_steps, self.view.loss, self.view.splats
                );
                self.rewrite_progress_text();
            }
            Event::Progress(p) => {
                if !self.owns_envelope(env) {
                    return;
                }
                if self.view.terminal_seen {
                    self.view.progress_after_terminal = true;
                    return;
                }
                if !self.view.started_seen {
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
            Event::Completed { outcome } => {
                if !self.owns_envelope(env) {
                    return;
                }
                if self.view.terminal_seen {
                    return;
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
                self.active_run = None;
                self.rewrite_progress_text();
            }
            // Rejected commands may lack command_id; own rejection is returned
            // synchronously from start() and must not kill an unrelated active run.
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

fn validate_host_config(
    config: &NativeOwnerHostConfig,
    limits: &SessionLimits,
) -> Result<(), DomainError> {
    let path = config.dataset_path.to_string_lossy();
    if config.dataset_path.as_os_str().is_empty() || path.trim().is_empty() {
        return Err(model_err(
            ErrorCode::InvalidArgument,
            "dataset_path",
            "dataset path must be non-empty",
        ));
    }
    if path.len() > IMAGE_PATH_MAX_BYTES {
        return Err(model_err(
            ErrorCode::ValueOutOfRange,
            "dataset_path",
            format!("dataset path exceeds {IMAGE_PATH_MAX_BYTES} bytes"),
        ));
    }
    if config.session_tag.trim().is_empty() {
        return Err(model_err(
            ErrorCode::InvalidArgument,
            "session_tag",
            "session tag must be non-empty",
        ));
    }
    if config.session_tag.len() > limits.label_max_bytes {
        return Err(model_err(
            ErrorCode::ValueOutOfRange,
            "session_tag",
            format!("session tag exceeds {} bytes", limits.label_max_bytes),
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
    use crate::ids::RunId;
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
    fn configure_during_run_rejected_and_oversized_tag() {
        let app = app_for_ui();
        app.set_native_owner_cpu_fixture_for_test(32);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(32)).unwrap();
        model.start(&app).unwrap();
        let err = model.configure(host(1)).expect_err("configure during run");
        assert_eq!(err.code(), ErrorCode::InvalidState);
        model.stop(&app).unwrap();
        wait_terminal(&app, &mut model);

        let mut big = host(1);
        big.session_tag = "t".repeat(app.limits().label_max_bytes + 8);
        let err = model.configure(big).expect_err("oversized tag");
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn independent_review_foreign_run_does_not_change_owned_view() {
        let app = app_for_ui();
        let mut model = NativeOwnerSessionModel::attach(&app).unwrap();
        model.active_start = Some(CommandId::new(101));
        model.view.run_command_id = Some(101);
        model.view.phase = "Starting".into();
        let before = model.view.clone();
        let snap = app.snapshot();
        model.apply_envelope(&EventEnvelope {
            event_version: 1,
            session_id: snap.session_id,
            run_id: Some(RunId::new(202)),
            seq: 1,
            command_id: Some(CommandId::new(202)),
            monotonic_ms: 0,
            event: Event::NativeOwnerStep {
                step: 99,
                max_steps: 100,
                frame_index: 9,
                epoch: 4,
                cursor: 5,
                loss: 7.0,
                splats: 80,
                active_sh: 3,
                elapsed_ms: 10,
            },
        });
        assert_eq!(
            model.view, before,
            "foreign run progress corrupted owned view"
        );
    }

    fn slow_consumer_recovers_started_with_notification_capacity(capacity: usize) {
        // Notifier drops NEW on full (try_send Full), not oldest. A slow
        // subscriber must still recover NativeOwnerStarted from control history
        // — Finished alone is not acceptance.
        let mut limits = SessionLimits::for_test();
        limits.notification_queue_capacity = capacity;
        limits.control_history_capacity = 64;
        let app = ApplicationService::start(limits);
        app.set_native_owner_cpu_fixture_for_test(4);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(4)).unwrap();
        model.start(&app).unwrap();

        // Truly slow: do not model.poll while the owner publishes into the
        // tiny notification queue (tail events drop as NEW; no later live
        // event exposes a gap). Match the independent harness: one poll after
        // the worker finishes must still recover Started before terminal.
        assert!(
            app.wait_until(Duration::from_secs(10), |s| s.active_command.is_none()),
            "session terminal missing under capacity={capacity}: {:?}",
            app.snapshot()
        );
        model.poll(&app).unwrap();
        assert!(
            model.view().started_seen,
            "capacity-{capacity} slow consumer must recover Started via history; view={:?}",
            model.view()
        );
        assert!(
            model.view().terminal_seen,
            "capacity-{capacity} slow consumer must see terminal; view={:?}",
            model.view()
        );
        assert_eq!(model.view().phase, "Finished");
        assert_eq!(model.view().step, 4);
    }

    #[test]
    fn notification_capacity_1_slow_consumer_recovers_started() {
        slow_consumer_recovers_started_with_notification_capacity(1);
    }

    #[test]
    fn notification_capacity_2_slow_consumer_recovers_started() {
        slow_consumer_recovers_started_with_notification_capacity(2);
    }

    fn repeated_start_slow_consumer_recovers_started(capacity: usize) {
        // Independent restart harness: control_history_capacity=8 so prior-run
        // controls expire, notification capacity tiny so live Started drops.
        // recover_controls_before must use the start-submit cursor — not seq 0
        // — or ResyncRequired from old drops yields only terminals.
        let mut limits = SessionLimits::for_test();
        limits.notification_queue_capacity = capacity;
        limits.control_history_capacity = 8;
        let app = ApplicationService::start(limits);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(2)).unwrap();
        for run in 0..3 {
            app.set_native_owner_cpu_fixture_for_test(2);
            model.start(&app).unwrap();
            assert!(
                app.wait_until(Duration::from_secs(10), |s| s.active_command.is_none()),
                "run {run} capacity={capacity} did not terminate: {:?}",
                app.snapshot()
            );
            model.poll(&app).unwrap();
            assert!(
                model.view().started_seen,
                "run {run} capacity-{capacity} must recover Started; view={:?}",
                model.view()
            );
            assert!(model.view().terminal_seen);
            assert_eq!(model.view().phase, "Finished");
            assert_eq!(model.view().step, 2);
        }
    }

    #[test]
    fn notification_capacity_1_repeated_start_recovers_started() {
        repeated_start_slow_consumer_recovers_started(1);
    }

    #[test]
    fn notification_capacity_2_repeated_start_recovers_started() {
        repeated_start_slow_consumer_recovers_started(2);
    }

    #[test]
    fn pause_and_resume_rejected_while_native_owner_active() {
        let app = app_for_ui();
        app.set_native_owner_cpu_fixture_for_test(32);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(32)).unwrap();
        model.start(&app).unwrap();
        match app.submit(Command::new(CommandPayload::Pause)) {
            SubmitOutcome::Rejected { error } => {
                assert_eq!(error.code(), ErrorCode::UnimplementedOption);
            }
            SubmitOutcome::Accepted { .. } => panic!("pause must not report Paused"),
        }
        match app.submit(Command::new(CommandPayload::Resume)) {
            SubmitOutcome::Rejected { error } => {
                assert_eq!(error.code(), ErrorCode::UnimplementedOption);
            }
            SubmitOutcome::Accepted { .. } => panic!("resume must reject"),
        }
        model.stop(&app).unwrap();
        wait_terminal(&app, &mut model);
    }

    #[test]
    fn sticky_stop_before_worker_start_cancels() {
        // Capacity-1 command queue: admit start then immediately stop before
        // owner_loop drains start_work; sticky cancel must win. Finished must
        // not be accepted — that would mask a lost stop.
        let mut limits = SessionLimits::for_test();
        limits.command_queue_capacity = 1;
        limits.notification_queue_capacity = 64;
        let app = ApplicationService::start(limits);
        // Large step budget so a late cancel cannot lose the race to Finished.
        app.set_native_owner_cpu_fixture_for_test(2_048);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(2_048)).unwrap();
        model.start(&app).unwrap();
        model
            .stop(&app)
            .expect("stop must admit against queued/active start");
        wait_terminal(&app, &mut model);
        assert_eq!(
            model.view().phase,
            "Cancelled",
            "sticky/cooperative stop must Cancel, not Finished; view={:?}",
            model.view()
        );
    }

    #[test]
    fn gap_before_advance_recovers_from_pre_gap_cursor() {
        let app = app_for_ui();
        app.set_native_owner_cpu_fixture_for_test(1);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(1)).unwrap();
        model.start(&app).unwrap();
        wait_terminal(&app, &mut model);
        assert!(model.view().started_seen);
        let before = model.view().resync_count;
        model.force_cursor_lag_for_test(0);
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
        assert!(model.view().resync_count > before);
        assert!(model.view().terminal_seen);
        assert_eq!(model.view().phase, "Finished");
        assert!(
            model.view().started_seen,
            "Started must survive pre-gap replay"
        );
    }

    #[test]
    fn progress_only_gap_skips_replaceable_without_livelock() {
        // Counterexample: after Started, Progress/NativeOwnerStep advance
        // session seq but are absent from control history. A live batch whose
        // next event is a gapped replaceable Step used to call replay (empty /
        // only ≤last_seq controls), leave last_seq and i unchanged, and spin
        // forever. Fix: apply the current replaceable env and advance from
        // replayed controls + consumed live events (no separate snapshot HW).
        let app = app_for_ui();
        app.set_native_owner_cpu_fixture_for_test(8);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(8)).unwrap();
        model.start(&app).unwrap();

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            model.poll(&app).unwrap();
            if model.view().started_seen && model.view().step >= 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            model.view().started_seen && model.view().step >= 1,
            "need Started+progress before gap counterexample: {:?}",
            model.view()
        );
        let cmd = model.active_start.expect("active start");
        let started_seq = match app
            .replay(EventCursor::new(app.session_id(), 0))
            .expect("replay")
        {
            ReplayOutcome::ControlEvents(events) => events
                .iter()
                .find_map(|env| match &env.event {
                    Event::NativeOwnerStarted { .. } if env.command_id == Some(cmd) => {
                        Some(env.seq)
                    }
                    _ => None,
                })
                .expect("Started control seq"),
            other => panic!("expected ControlEvents, got {other:?}"),
        };
        let snap_seq = app.snapshot().seq;
        assert!(
            snap_seq > started_seq.saturating_add(1),
            "counterexample needs progress-only seqs after Started (started={started_seq} snap={snap_seq})"
        );
        match app
            .replay(EventCursor::new(app.session_id(), started_seq))
            .expect("replay from Started")
        {
            ReplayOutcome::ControlEvents(events) => {
                let max_ctrl = events.iter().map(|e| e.seq).max().unwrap_or(started_seq);
                assert!(
                    max_ctrl < snap_seq,
                    "control replay must not cover progress-only high-water; max_ctrl={max_ctrl} snap={snap_seq} events={events:?}"
                );
            }
            other => panic!("expected ControlEvents, got {other:?}"),
        }

        model.force_cursor_lag_for_test(started_seq);
        let batch = [EventEnvelope {
            event_version: 1,
            session_id: app.session_id(),
            run_id: model.active_run,
            seq: snap_seq,
            command_id: Some(cmd),
            monotonic_ms: 0,
            event: Event::NativeOwnerStep {
                step: model.view().step.max(1),
                max_steps: 8,
                frame_index: 0,
                epoch: 0,
                cursor: 0,
                loss: 0.0,
                splats: 0,
                active_sh: 0,
                elapsed_ms: 0,
            },
        }];
        let before = model.view().resync_count;
        // Must return (old code livelocked here).
        model
            .consume_batch_for_test(&app, &batch)
            .expect("consume progress-only gap");
        assert!(model.view().resync_count > before, "gap path must run");
        let mid = model.view().resync_count;
        model
            .consume_batch_for_test(&app, &batch)
            .expect("second consume");
        assert_eq!(
            model.view().resync_count,
            mid,
            "last_seq must have advanced; otherwise the same gap would resync again"
        );

        model.stop(&app).unwrap();
        wait_terminal(&app, &mut model);
    }

    #[test]
    fn restart_after_terminal_requires_drained_presentation() {
        let app = app_for_ui();
        app.set_native_owner_cpu_fixture_for_test(1);
        let mut model = NativeOwnerSessionModel::attach(&app).expect("attach");
        model.configure(host(1)).unwrap();
        model.start(&app).unwrap();
        wait_terminal(&app, &mut model);
        assert_eq!(model.view().phase, "Finished");

        // Immediate restart: forwarder must have joined *and* presentation
        // worker drained (active=false) or start hits "already active".
        app.set_native_owner_cpu_fixture_for_test(1);
        model.configure(host(1)).unwrap();
        model.start(&app).unwrap();
        wait_terminal(&app, &mut model);
        assert_eq!(model.view().phase, "Finished");
        assert_eq!(model.view().step, 1);
    }
}
