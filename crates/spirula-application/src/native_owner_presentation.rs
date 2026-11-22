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
    /// Count of live [`NativeOwnerPresentation`] handles (not the worker's
    /// `Arc<Shared>`). Only the last external release cancels/joins.
    external_handles: AtomicU64,
}

/// Shared presentation bridge: configure → start/stop → poll [`Self::snapshot`].
pub struct NativeOwnerPresentation {
    shared: Arc<Shared>,
}

impl Clone for NativeOwnerPresentation {
    fn clone(&self) -> Self {
        self.shared.external_handles.fetch_add(1, Ordering::AcqRel);
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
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
                external_handles: AtomicU64::new(1),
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

        // Worker holds `Arc<Shared>` only — not `NativeOwnerPresentation` — so the
        // last external handle can Drop→close()/join without being pinned by the
        // worker's strong Presentation clone.
        let shared = Arc::clone(&self.shared);
        let cancel = self.shared.cancel.lock().expect("cancel").clone();
        let worker = thread::Builder::new()
            .name("spirula-native-owner-presentation".into())
            .spawn(move || {
                let apply = |event: &NativeOwnerBridgeEvent| {
                    let mut snap = shared.snapshot.lock().expect("snapshot");
                    if snap.run_id != run_id {
                        return;
                    }
                    apply_event_to_snapshot(&mut snap, event);
                };
                let mut on_event = |event: &NativeOwnerBridgeEvent| {
                    apply(event);
                };
                match work(&cancel, &mut on_event) {
                    Ok(report) => {
                        let terminal_count =
                            shared.snapshot.lock().expect("snapshot").terminal_count;
                        if terminal_count == 0 {
                            apply(&terminal_as_event(report.terminal));
                        }
                    }
                    Err(error) => {
                        let after = shared.snapshot.lock().expect("snapshot").step;
                        let terminal_count =
                            shared.snapshot.lock().expect("snapshot").terminal_count;
                        if terminal_count == 0 {
                            let terminal = if error.code() == ErrorCode::Canceled {
                                NativeOwnerBridgeEvent::Cancelled { after_steps: after }
                            } else {
                                NativeOwnerBridgeEvent::Failed {
                                    after_steps: after,
                                    error: error.without_source(),
                                }
                            };
                            apply(&terminal);
                        }
                    }
                }
                shared.active.store(false, Ordering::Release);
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

    /// Block until the presentation worker has cleared `active` and the join
    /// handle is reaped. Session forwarders call this **before** posting a
    /// session `RunTerminal` so restart cannot race a still-running worker.
    pub fn await_worker_drained(&self) {
        while self.shared.active.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(1));
        }
        if let Some(handle) = self.shared.worker.lock().expect("worker").take() {
            let _ = handle.join();
        }
    }
}

impl Default for NativeOwnerPresentation {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for NativeOwnerPresentation {
    fn drop(&mut self) {
        // Only the last *external* Presentation handle cancels/joins. The
        // worker holds `Arc<Shared>` only and never runs this Drop. Temporary
        // clones (e.g. session forwarder) must not cancel an owned run.
        let prev = self.shared.external_handles.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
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
            frame_indices: _,
            epoch,
            cursor,
            loss,
            splats,
            active_sh,
            elapsed_ms,
            ..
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
        // Current formal mailbox does not request eval; direct diagnostic API
        // consumers receive the typed result. No metric is mislabeled as progress.
        NativeOwnerBridgeEvent::Evaluated { .. }
        | NativeOwnerBridgeEvent::HeldOutEvaluated { .. }
        | NativeOwnerBridgeEvent::ArtifactSaved { .. } => {}
        NativeOwnerBridgeEvent::SetupAdmitted { .. } => {}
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
    use crate::native_owner_bridge::{
        NativeOwnerBridgeEvent, NativeOwnerBridgeMode, NativeOwnerBridgeReport,
        NativeOwnerBridgeTerminal,
    };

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

    #[test]
    fn temporary_clone_drop_does_not_cancel_active_run() {
        let presentation = NativeOwnerPresentation::new();
        let cancel_seen = Arc::new(AtomicBool::new(false));
        let cancel_flag = Arc::clone(&cancel_seen);
        presentation
            .spawn_run(1, "clone-drop".into(), move |cancel, on_event| {
                on_event(&NativeOwnerBridgeEvent::Started {
                    contract: "native-owner-session-bridge-v1",
                    plan_digest: "p".into(),
                    prepared_digest: "d".into(),
                    max_steps: 1,
                    mode: NativeOwnerBridgeMode::Cpu,
                    proj_bwd_optim_requested: "split",
                    proj_bwd_optim_executed: "explicit-split-projection-bwd-optim",
                    proj_bwd_optim_note: "requested fused=false; executed explicit split projection-bwd then optim",
                });
                // Ignoring cancel would let a mistaken Drop still report
                // Finished — poll the token so a false cancel fails the run.
                for _ in 0..20 {
                    if cancel.is_cancelled() {
                        cancel_flag.store(true, Ordering::Release);
                        cancel.check()?;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                assert!(
                    !cancel.is_cancelled(),
                    "temporary Presentation clone Drop must not cancel the worker token"
                );
                on_event(&NativeOwnerBridgeEvent::Finished {
                    steps_committed: 1,
                    elapsed_ms: 100,
                });
                Ok(NativeOwnerBridgeReport {
                    contract: "native-owner-session-bridge-v1",
                    terminal: NativeOwnerBridgeTerminal::Finished { steps_committed: 1 },
                    events: Vec::new(),
                })
            })
            .expect("spawn");

        let probe = presentation.clone();
        assert_eq!(probe.snapshot().phase, presentation.snapshot().phase);
        drop(probe);

        let snap = presentation.wait_until_terminal(Duration::from_secs(2));
        assert!(
            !cancel_seen.load(Ordering::Acquire),
            "worker observed cancel after temporary clone drop"
        );
        assert_eq!(
            snap.phase,
            NativeOwnerRunPhase::Finished,
            "dropping a temporary clone must not cancel the owned run"
        );
        assert_eq!(snap.terminal_count, 1);
    }

    #[test]
    fn await_worker_drained_blocks_until_active_clears_after_terminal() {
        let presentation = NativeOwnerPresentation::new();
        presentation
            .spawn_run(1, "drain-after-terminal".into(), |_cancel, on_event| {
                on_event(&NativeOwnerBridgeEvent::Started {
                    contract: "native-owner-session-bridge-v1",
                    plan_digest: "p".into(),
                    prepared_digest: "d".into(),
                    max_steps: 1,
                    mode: NativeOwnerBridgeMode::Cpu,
                    proj_bwd_optim_requested: "split",
                    proj_bwd_optim_executed: "explicit-split-projection-bwd-optim",
                    proj_bwd_optim_note: "requested fused=false; executed explicit split projection-bwd then optim",
                });
                on_event(&NativeOwnerBridgeEvent::Finished {
                    steps_committed: 1,
                    elapsed_ms: 0,
                });
                // Terminal snapshot is visible while the worker is still alive.
                thread::sleep(Duration::from_millis(100));
                Ok(NativeOwnerBridgeReport {
                    contract: "native-owner-session-bridge-v1",
                    terminal: NativeOwnerBridgeTerminal::Finished { steps_committed: 1 },
                    events: Vec::new(),
                })
            })
            .expect("spawn");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while presentation.snapshot().phase != NativeOwnerRunPhase::Finished {
            assert!(
                std::time::Instant::now() < deadline,
                "timeout waiting for terminal snapshot"
            );
            thread::sleep(Duration::from_millis(2));
        }
        // Counterexample window: Finished is already visible, worker still
        // sleeping. Drain must block through that window before restart.
        let blocked = std::time::Instant::now();
        presentation.await_worker_drained();
        assert!(
            blocked.elapsed() >= Duration::from_millis(40),
            "await_worker_drained must wait past terminal-before-active-clear"
        );
        // Restart is permitted only after drain.
        presentation
            .spawn_run(1, "after-drain".into(), |_cancel, on_event| {
                on_event(&NativeOwnerBridgeEvent::Finished {
                    steps_committed: 0,
                    elapsed_ms: 0,
                });
                Ok(NativeOwnerBridgeReport {
                    contract: "native-owner-session-bridge-v1",
                    terminal: NativeOwnerBridgeTerminal::Finished { steps_committed: 0 },
                    events: Vec::new(),
                })
            })
            .expect("restart after drain");
        let snap = presentation.wait_until_terminal(Duration::from_secs(2));
        assert_eq!(snap.phase, NativeOwnerRunPhase::Finished);
    }
}
