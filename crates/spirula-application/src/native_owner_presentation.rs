//! Presentation/session-facing owner for opt-in native owner runs.
//!
//! Maps [`NativeOwnerBridgeEvent`] into a UI-observable snapshot. Does **not**
//! create a second session state machine or replace the historical training
//! worker. Dataset paths stay inside this application service — Slint never
//! sees `PathBuf`, `GpuContext`, or `PreparedDataset`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use spirula_core::{CancelReason, CancelToken, ContextKey, DomainError, ErrorCode};

use crate::native_owner_bridge::{
    NativeOwnerBridgeEvent, NativeOwnerBridgeMode, NativeOwnerBridgeReport,
    NativeOwnerBridgeRequest, NativeOwnerBridgeTerminal, run_native_owner_bridge,
    run_native_owner_bridge_from_dataset,
};

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("native owner presentation error")
        .with_context(ContextKey::Field, field)
        .expect("native owner presentation field")
}

/// Lifecycle phase visible to presentation / Slint probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeOwnerRunPhase {
    Idle,
    Starting,
    Running,
    Finished,
    Cancelled,
    Failed,
}

/// UI-safe progress snapshot (host scalars / strings only).
#[derive(Clone, Debug, PartialEq)]
pub struct NativeOwnerRunSnapshot {
    pub run_id: u64,
    pub session_tag: String,
    pub phase: NativeOwnerRunPhase,
    pub contract: Option<String>,
    pub step: u64,
    pub max_steps: u64,
    pub frame_index: u64,
    pub epoch: u64,
    pub cursor: u64,
    pub loss: f64,
    pub splats: u64,
    pub active_sh: i32,
    pub elapsed_ms: u64,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    /// Count of terminal events applied (must stay ≤ 1 per run).
    pub terminal_count: u64,
    /// True if any StepCommitted arrived after a terminal (bug indicator).
    pub progress_after_terminal: bool,
}

impl Default for NativeOwnerRunSnapshot {
    fn default() -> Self {
        Self {
            run_id: 0,
            session_tag: String::new(),
            phase: NativeOwnerRunPhase::Idle,
            contract: None,
            step: 0,
            max_steps: 0,
            frame_index: 0,
            epoch: 0,
            cursor: 0,
            loss: 0.0,
            splats: 0,
            active_sh: 0,
            elapsed_ms: 0,
            error_code: None,
            error_message: None,
            terminal_count: 0,
            progress_after_terminal: false,
        }
    }
}

/// Application-owned start parameters. Configured by CLI/bin/tests — not Slint.
#[derive(Clone, Debug)]
pub struct NativeOwnerRunConfig {
    pub dataset_path: PathBuf,
    pub max_steps: u64,
    pub seed: u64,
    pub session_tag: String,
}

struct Shared {
    snapshot: Mutex<NativeOwnerRunSnapshot>,
    config: Mutex<Option<NativeOwnerRunConfig>>,
    cancel: Mutex<CancelToken>,
    worker: Mutex<Option<JoinHandle<()>>>,
    next_run: AtomicU64,
    shutting_down: AtomicBool,
    active: AtomicBool,
}

/// Shared presentation bridge: configure → start/stop → poll [`Self::snapshot`].
#[derive(Clone)]
pub struct NativeOwnerPresentation {
    shared: Arc<Shared>,
}

impl NativeOwnerPresentation {
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                snapshot: Mutex::new(NativeOwnerRunSnapshot::default()),
                config: Mutex::new(None),
                cancel: Mutex::new(CancelToken::new()),
                worker: Mutex::new(None),
                next_run: AtomicU64::new(1),
                shutting_down: AtomicBool::new(false),
                active: AtomicBool::new(false),
            }),
        }
    }

    /// Admit dataset path / steps for the next start. Rejects zero steps.
    pub fn configure(&self, config: NativeOwnerRunConfig) -> Result<(), DomainError> {
        if config.max_steps == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "max_steps",
                "max_steps must be positive",
            ));
        }
        if config.dataset_path.as_os_str().is_empty() {
            return Err(err(
                ErrorCode::InvalidArgument,
                "dataset_path",
                "dataset_path must be non-empty",
            ));
        }
        if self.shared.active.load(Ordering::Acquire) {
            return Err(err(
                ErrorCode::InvalidState,
                "phase",
                "cannot configure while a native owner run is active",
            ));
        }
        *self.shared.config.lock().expect("config") = Some(config);
        Ok(())
    }

    pub fn snapshot(&self) -> NativeOwnerRunSnapshot {
        self.shared.snapshot.lock().expect("snapshot").clone()
    }

    /// Cooperative stop. Terminal remains owned by the bridge run.
    pub fn stop(&self) -> Result<(), DomainError> {
        let phase = self.shared.snapshot.lock().expect("snapshot").phase;
        match phase {
            NativeOwnerRunPhase::Starting | NativeOwnerRunPhase::Running => {
                let _ = self
                    .shared
                    .cancel
                    .lock()
                    .expect("cancel")
                    .request(CancelReason::User);
                Ok(())
            }
            NativeOwnerRunPhase::Idle => Err(err(
                ErrorCode::InvalidState,
                "phase",
                "no native owner run to stop",
            )),
            NativeOwnerRunPhase::Finished
            | NativeOwnerRunPhase::Cancelled
            | NativeOwnerRunPhase::Failed => Ok(()),
        }
    }

    /// Map a bridge event into the presentation snapshot.
    pub fn apply_event(&self, run_id: u64, event: &NativeOwnerBridgeEvent) {
        let mut snap = self.shared.snapshot.lock().expect("snapshot");
        if snap.run_id != run_id {
            return;
        }
        apply_event_to_snapshot(&mut snap, event);
    }

    /// Start a GPU run from the configured dataset path (application IO/GPU).
    pub fn start(&self) -> Result<(), DomainError> {
        let config = self
            .shared
            .config
            .lock()
            .expect("config")
            .clone()
            .ok_or_else(|| {
                err(
                    ErrorCode::InvalidState,
                    "config",
                    "configure() before start()",
                )
            })?;
        let path = config.dataset_path.clone();
        let max_steps = config.max_steps;
        let seed = config.seed;
        let tag = config.session_tag.clone();
        self.spawn_run(max_steps, tag, move |cancel, on_event| {
            run_native_owner_bridge_from_dataset(&path, max_steps, seed, cancel, on_event)
        })
    }

    /// CPU/host synthetic run for tests (no GPU).
    pub fn start_cpu(&self, request: NativeOwnerBridgeRequest) -> Result<(), DomainError> {
        let max_steps = request.max_steps;
        self.spawn_run(max_steps, "cpu-test".into(), move |cancel, on_event| {
            run_native_owner_bridge(request, NativeOwnerBridgeMode::Cpu, cancel, on_event)
        })
    }

    fn spawn_run<F>(&self, max_steps: u64, session_tag: String, work: F) -> Result<(), DomainError>
    where
        F: FnOnce(
                &CancelToken,
                &mut dyn FnMut(&NativeOwnerBridgeEvent),
            ) -> Result<NativeOwnerBridgeReport, DomainError>
            + Send
            + 'static,
    {
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err(err(
                ErrorCode::InvalidState,
                "phase",
                "native owner presentation is shutting down",
            ));
        }
        if self
            .shared
            .active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(err(
                ErrorCode::InvalidState,
                "phase",
                "native owner run already active",
            ));
        }

        let run_id = self.shared.next_run.fetch_add(1, Ordering::Relaxed);
        {
            let mut cancel = self.shared.cancel.lock().expect("cancel");
            *cancel = CancelToken::new();
        }
        {
            let mut snap = self.shared.snapshot.lock().expect("snapshot");
            *snap = NativeOwnerRunSnapshot {
                run_id,
                session_tag,
                phase: NativeOwnerRunPhase::Starting,
                max_steps,
                ..NativeOwnerRunSnapshot::default()
            };
        }

        let handle = self.clone();
        let cancel = self.shared.cancel.lock().expect("cancel").clone();
        let worker = thread::Builder::new()
            .name("spirula-native-owner-presentation".into())
            .spawn(move || {
                let mut on_event = |event: &NativeOwnerBridgeEvent| {
                    handle.apply_event(run_id, event);
                };
                match work(&cancel, &mut on_event) {
                    Ok(report) => {
                        if handle.snapshot().terminal_count == 0 {
                            handle.apply_event(run_id, &terminal_as_event(report.terminal));
                        }
                    }
                    Err(error) => {
                        if handle.snapshot().terminal_count == 0 {
                            let after = handle.snapshot().step;
                            let terminal = if error.code() == ErrorCode::Canceled {
                                NativeOwnerBridgeEvent::Cancelled { after_steps: after }
                            } else {
                                NativeOwnerBridgeEvent::Failed {
                                    after_steps: after,
                                    error: error.without_source(),
                                }
                            };
                            handle.apply_event(run_id, &terminal);
                        }
                    }
                }
                handle.shared.active.store(false, Ordering::Release);
            })
            .map_err(|e| {
                self.shared.active.store(false, Ordering::Release);
                err(
                    ErrorCode::Internal,
                    "worker",
                    format!("failed to spawn native owner presentation worker: {e}"),
                )
            })?;

        *self.shared.worker.lock().expect("worker") = Some(worker);
        Ok(())
    }

    /// Wait until the run leaves Starting/Running or `timeout` elapses.
    pub fn wait_until_terminal(&self, timeout: Duration) -> NativeOwnerRunSnapshot {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let snap = self.snapshot();
            let active = self.shared.active.load(Ordering::Acquire);
            if !active
                && matches!(
                    snap.phase,
                    NativeOwnerRunPhase::Finished
                        | NativeOwnerRunPhase::Cancelled
                        | NativeOwnerRunPhase::Failed
                        | NativeOwnerRunPhase::Idle
                )
            {
                return snap;
            }
            if std::time::Instant::now() >= deadline {
                return self.snapshot();
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    pub fn close(&self) {
        self.shared.shutting_down.store(true, Ordering::Release);
        let _ = self
            .shared
            .cancel
            .lock()
            .expect("cancel")
            .request(CancelReason::User);
        if let Some(handle) = self.shared.worker.lock().expect("worker").take() {
            let _ = handle.join();
        }
        self.shared.active.store(false, Ordering::Release);
    }
}

impl Default for NativeOwnerPresentation {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for NativeOwnerPresentation {
    fn drop(&mut self) {
        if Arc::strong_count(&self.shared) == 1 {
            self.close();
        }
    }
}

fn terminal_as_event(terminal: NativeOwnerBridgeTerminal) -> NativeOwnerBridgeEvent {
    match terminal {
        NativeOwnerBridgeTerminal::Finished { steps_committed } => {
            NativeOwnerBridgeEvent::Finished {
                steps_committed,
                elapsed_ms: 0,
            }
        }
        NativeOwnerBridgeTerminal::Cancelled { steps_committed } => {
            NativeOwnerBridgeEvent::Cancelled {
                after_steps: steps_committed,
            }
        }
        NativeOwnerBridgeTerminal::Failed {
            steps_committed,
            error,
        } => NativeOwnerBridgeEvent::Failed {
            after_steps: steps_committed,
            error: error.without_source(),
        },
    }
}

fn apply_event_to_snapshot(snap: &mut NativeOwnerRunSnapshot, event: &NativeOwnerBridgeEvent) {
    if snap.terminal_count > 0 {
        if matches!(event, NativeOwnerBridgeEvent::StepCommitted { .. }) {
            snap.progress_after_terminal = true;
        }
        return;
    }
    match event {
        NativeOwnerBridgeEvent::Started {
            contract,
            max_steps,
            ..
        } => {
            snap.phase = NativeOwnerRunPhase::Running;
            snap.contract = Some((*contract).to_string());
            snap.max_steps = *max_steps;
        }
        NativeOwnerBridgeEvent::StepCommitted {
            step_index,
            frame_index,
            epoch,
            cursor,
            loss,
            splats,
            active_sh,
            elapsed_ms,
        } => {
            snap.phase = NativeOwnerRunPhase::Running;
            snap.step = *step_index;
            snap.frame_index = *frame_index as u64;
            snap.epoch = *epoch;
            snap.cursor = *cursor as u64;
            snap.loss = *loss;
            snap.splats = *splats;
            snap.active_sh = *active_sh;
            snap.elapsed_ms = *elapsed_ms;
        }
        NativeOwnerBridgeEvent::Failed { after_steps, error } => {
            snap.phase = NativeOwnerRunPhase::Failed;
            snap.step = *after_steps;
            snap.error_code = Some(error.code().as_str().to_string());
            snap.error_message = Some(error.message().to_string());
            snap.terminal_count = 1;
        }
        NativeOwnerBridgeEvent::Cancelled { after_steps } => {
            snap.phase = NativeOwnerRunPhase::Cancelled;
            snap.step = *after_steps;
            snap.terminal_count = 1;
        }
        NativeOwnerBridgeEvent::Finished {
            steps_committed,
            elapsed_ms,
        } => {
            snap.phase = NativeOwnerRunPhase::Finished;
            snap.step = *steps_committed;
            snap.elapsed_ms = *elapsed_ms;
            snap.terminal_count = 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_error_before_bridge_start_maps_to_cancelled() {
        let presentation = NativeOwnerPresentation::new();
        presentation
            .spawn_run(1, "cancel-before-start".into(), |cancel, _| {
                cancel.request(CancelReason::User);
                Err(cancel.check().expect_err("cancelled"))
            })
            .expect("spawn");

        let snapshot = presentation.wait_until_terminal(Duration::from_secs(2));
        assert_eq!(snapshot.phase, NativeOwnerRunPhase::Cancelled);
        assert_eq!(snapshot.terminal_count, 1);
        assert!(!snapshot.progress_after_terminal);
    }
}
