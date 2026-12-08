//! Headless-testable Slint view-model for opt-in native owner progress.
//!
//! Calls [`spirula_application::NativeOwnerPresentation`] only. Never exposes
//! `wgpu`, `GpuContext`, `PreparedDataset`, or filesystem paths to Slint
//! properties — the host/bin configures the presentation service first.

use slint::SharedString;
use spirula_application::{NativeOwnerPresentation, NativeOwnerRunPhase, NativeOwnerRunSnapshot};
use spirula_core::DomainError;

/// UI-facing strings / scalars derived from an application snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeOwnerViewState {
    pub run_id: u64,
    pub session_tag: SharedString,
    pub phase: SharedString,
    pub status_text: SharedString,
    pub progress_text: SharedString,
    pub step: u64,
    pub max_steps: u64,
    pub frame_index: u64,
    pub epoch: u64,
    pub cursor: u64,
    pub loss: f64,
    pub splats: u64,
    pub active_sh: i32,
    pub elapsed_ms: u64,
    pub can_start: bool,
    pub can_stop: bool,
}

impl NativeOwnerViewState {
    pub fn from_snapshot(snap: &NativeOwnerRunSnapshot) -> Self {
        let phase = phase_label(snap.phase);
        let status_text = match snap.phase {
            NativeOwnerRunPhase::Idle => "idle".into(),
            NativeOwnerRunPhase::Starting => "starting…".into(),
            NativeOwnerRunPhase::Running => format!(
                "running step {}/{} loss={:.6} splats={}",
                snap.step, snap.max_steps, snap.loss, snap.splats
            ),
            NativeOwnerRunPhase::Finished => {
                format!(
                    "finished steps={} elapsed_ms={}",
                    snap.step, snap.elapsed_ms
                )
            }
            NativeOwnerRunPhase::Cancelled => format!("cancelled after_steps={}", snap.step),
            NativeOwnerRunPhase::Failed => format!(
                "failed after_steps={} {}",
                snap.step,
                snap.error_message.as_deref().unwrap_or("error")
            ),
        };
        let progress_text = format!(
            "{}/{} frame={} epoch={} cursor={} sh={} ms={}",
            snap.step,
            snap.max_steps,
            snap.frame_index,
            snap.epoch,
            snap.cursor,
            snap.active_sh,
            snap.elapsed_ms
        );
        let can_start = matches!(
            snap.phase,
            NativeOwnerRunPhase::Idle
                | NativeOwnerRunPhase::Finished
                | NativeOwnerRunPhase::Cancelled
                | NativeOwnerRunPhase::Failed
        );
        let can_stop = matches!(
            snap.phase,
            NativeOwnerRunPhase::Starting | NativeOwnerRunPhase::Running
        );
        Self {
            run_id: snap.run_id,
            session_tag: SharedString::from(snap.session_tag.as_str()),
            phase: SharedString::from(phase),
            status_text: SharedString::from(status_text),
            progress_text: SharedString::from(progress_text),
            step: snap.step,
            max_steps: snap.max_steps,
            frame_index: snap.frame_index,
            epoch: snap.epoch,
            cursor: snap.cursor,
            loss: snap.loss,
            splats: snap.splats,
            active_sh: snap.active_sh,
            elapsed_ms: snap.elapsed_ms,
            can_start,
            can_stop,
        }
    }
}

fn phase_label(phase: NativeOwnerRunPhase) -> &'static str {
    match phase {
        NativeOwnerRunPhase::Idle => "Idle",
        NativeOwnerRunPhase::Starting => "Starting",
        NativeOwnerRunPhase::Running => "Running",
        NativeOwnerRunPhase::Finished => "Finished",
        NativeOwnerRunPhase::Cancelled => "Cancelled",
        NativeOwnerRunPhase::Failed => "Failed",
    }
}

/// Probe/view-model API: start/stop/progress against an application presentation.
#[derive(Clone)]
pub struct NativeOwnerViewModel {
    presentation: NativeOwnerPresentation,
}

impl NativeOwnerViewModel {
    pub fn new(presentation: NativeOwnerPresentation) -> Self {
        Self { presentation }
    }

    pub fn presentation(&self) -> &NativeOwnerPresentation {
        &self.presentation
    }

    pub fn view_state(&self) -> NativeOwnerViewState {
        NativeOwnerViewState::from_snapshot(&self.presentation.snapshot())
    }

    /// Slint/start callback — no path arguments.
    pub fn start(&self) -> Result<(), DomainError> {
        self.presentation.start()
    }

    /// Slint/stop callback — cooperative cancel.
    pub fn stop(&self) -> Result<(), DomainError> {
        self.presentation.stop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_application::{NATIVE_OWNER_BRIDGE_CONTRACT, NativeOwnerBridgeEvent};

    #[test]
    fn synthetic_event_roundtrip_updates_view_without_paths() {
        let presentation = NativeOwnerPresentation::new();
        let vm = NativeOwnerViewModel::new(presentation.clone());
        let idle = vm.view_state();
        assert_eq!(idle.phase.as_str(), "Idle");
        assert!(idle.can_start);
        assert!(!idle.can_stop);

        // Mimic a started run id without touching filesystem.
        {
            let mut snap = presentation.snapshot();
            snap.run_id = 7;
            snap.session_tag = "ui-probe".into();
            snap.phase = NativeOwnerRunPhase::Starting;
            snap.max_steps = 2;
            // apply_event requires matching run_id — seed via apply Started after forcing id.
            // Use public apply after manually setting through start path: seed with apply on id 0 no-op.
            let _ = snap;
        }
        // Drive via apply_event with a known run_id by using the presentation's
        // next run through a Failed-less synthetic sequence: configure is path-based,
        // so inject by cloning apply after forging run via start rejection then apply.
        presentation.apply_event(
            0,
            &NativeOwnerBridgeEvent::Started {
                contract: NATIVE_OWNER_BRIDGE_CONTRACT,
                plan_digest: "p".into(),
                prepared_digest: "d".into(),
                max_steps: 2,
                mode: spirula_application::NativeOwnerBridgeMode::Cpu,
                proj_bwd_optim_requested: "split",
                proj_bwd_optim_executed: "explicit-split-projection-bwd-optim",
                proj_bwd_optim_note:
                    "requested fused=false; executed explicit split projection-bwd then optim",
            },
        );
        // run_id 0 with default snapshot run_id 0 works for Idle→… but phase Idle run_id 0.
        let after_started = vm.view_state();
        assert_eq!(after_started.phase.as_str(), "Running");
        assert_eq!(after_started.max_steps, 2);
        assert!(after_started.can_stop);

        presentation.apply_event(
            0,
            &NativeOwnerBridgeEvent::StepCommitted {
                step_index: 1,
                frame_index: 0,
                frame_indices: vec![0],
                epoch: 0,
                cursor: 1,
                loss: 1.25,
                splats: 8,
                active_sh: 1,
                elapsed_ms: 3,
                gpu_work: None,
                resident_fallback_reason: None,
            },
        );
        let mid = vm.view_state();
        assert_eq!(mid.step, 1);
        assert_eq!(mid.splats, 8);
        assert!(mid.status_text.contains("loss="));

        presentation.apply_event(
            0,
            &NativeOwnerBridgeEvent::Finished {
                steps_committed: 2,
                elapsed_ms: 9,
            },
        );
        let done = vm.view_state();
        assert_eq!(done.phase.as_str(), "Finished");
        assert!(done.can_start);
        assert!(!done.can_stop);

        presentation.apply_event(
            0,
            &NativeOwnerBridgeEvent::StepCommitted {
                step_index: 3,
                frame_index: 0,
                frame_indices: vec![0],
                epoch: 1,
                cursor: 0,
                loss: 0.1,
                splats: 8,
                active_sh: 1,
                elapsed_ms: 1,
                gpu_work: None,
                resident_fallback_reason: None,
            },
        );
        assert!(presentation.snapshot().progress_after_terminal);
        assert_eq!(presentation.snapshot().terminal_count, 1);
        assert_eq!(vm.view_state().step, 2); // progress ignored after terminal
    }
}
