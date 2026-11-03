//! Slint-facing wrapper over [`spirula_application::NativeOwnerSessionModel`].
//!
//! Host configures dataset path outside Slint. Start/stop/poll never call
//! `NativeOwnerPresentation::start` — only `ApplicationService::submit`.
//! The older [`crate::NativeOwnerViewModel`] presentation probe remains for
//! compatibility.

use std::path::PathBuf;

use slint::SharedString;
use spirula_application::{
    ApplicationService, NativeOwnerHostConfig, NativeOwnerSessionModel, NativeOwnerSessionView,
    SessionLimits,
};
use spirula_core::DomainError;

use crate::NativeOwnerViewState;

/// Owns an [`ApplicationService`] plus the session mailbox adapter.
pub struct NativeOwnerSessionViewModel {
    app: ApplicationService,
    model: NativeOwnerSessionModel,
}

impl NativeOwnerSessionViewModel {
    pub fn new(limits: SessionLimits) -> Result<Self, spirula_application::SubscribeError> {
        let app = ApplicationService::start(limits);
        let model = NativeOwnerSessionModel::attach(&app)?;
        Ok(Self { app, model })
    }

    pub fn from_service(
        app: ApplicationService,
    ) -> Result<Self, spirula_application::SubscribeError> {
        let model = NativeOwnerSessionModel::attach(&app)?;
        Ok(Self { app, model })
    }

    pub fn application(&self) -> &ApplicationService {
        &self.app
    }

    pub fn model(&self) -> &NativeOwnerSessionModel {
        &self.model
    }

    /// Host-only — not a Slint callback (takes a filesystem path).
    pub fn configure_host(
        &mut self,
        dataset_path: PathBuf,
        max_steps: u64,
        seed: u64,
        session_tag: impl Into<String>,
    ) -> Result<(), DomainError> {
        self.model.configure(NativeOwnerHostConfig {
            dataset_path,
            max_steps,
            seed,
            session_tag: session_tag.into(),
        })
    }

    /// Slint start callback — no path arguments.
    pub fn start(&mut self) -> Result<(), DomainError> {
        self.model.start(&self.app)
    }

    /// Slint stop callback.
    pub fn stop(&mut self) -> Result<(), DomainError> {
        self.model.stop(&self.app)
    }

    /// Drain session events / resync gaps into the view cache.
    pub fn poll(&mut self) -> Result<(), DomainError> {
        self.model.poll(&self.app)
    }

    pub fn refresh(&mut self) -> Result<(), DomainError> {
        self.poll()
    }

    pub fn view_state(&self) -> NativeOwnerViewState {
        session_view_to_ui(self.model.view())
    }
}

fn session_view_to_ui(v: &NativeOwnerSessionView) -> NativeOwnerViewState {
    NativeOwnerViewState {
        run_id: v.run_command_id.unwrap_or(0),
        session_tag: SharedString::from(v.session_tag.as_str()),
        phase: SharedString::from(v.phase.as_str()),
        status_text: SharedString::from(v.status_text.as_str()),
        progress_text: SharedString::from(v.progress_text.as_str()),
        step: v.step,
        max_steps: v.max_steps,
        frame_index: v.frame_index,
        epoch: v.epoch,
        cursor: v.cursor,
        loss: v.loss,
        splats: v.splats,
        active_sh: v.active_sh,
        elapsed_ms: v.elapsed_ms,
        can_start: v.can_start,
        can_stop: v.can_stop,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::ErrorCode;
    use std::time::{Duration, Instant};

    fn limits() -> SessionLimits {
        let mut limits = SessionLimits::for_test();
        limits.notification_queue_capacity = 64;
        limits.control_history_capacity = 64;
        limits
    }

    #[test]
    fn session_view_has_no_path_or_gpu_fields() {
        let state = NativeOwnerViewState {
            run_id: 0,
            session_tag: SharedString::from("t"),
            phase: SharedString::from("Idle"),
            status_text: SharedString::from("idle"),
            progress_text: SharedString::from("0/0"),
            step: 0,
            max_steps: 0,
            frame_index: 0,
            epoch: 0,
            cursor: 0,
            loss: 0.0,
            splats: 0,
            active_sh: 0,
            elapsed_ms: 0,
            can_start: true,
            can_stop: false,
        };
        // Compile-time shape check: only scalars / SharedString.
        let _ = (
            state.run_id,
            state.session_tag,
            state.phase,
            state.status_text,
            state.progress_text,
            state.step,
            state.max_steps,
            state.frame_index,
            state.epoch,
            state.cursor,
            state.loss,
            state.splats,
            state.active_sh,
            state.elapsed_ms,
            state.can_start,
            state.can_stop,
        );
    }

    #[test]
    fn unconfigured_start_and_stop_before_start() {
        let mut vm = NativeOwnerSessionViewModel::new(limits()).expect("vm");
        let err = vm.start().expect_err("unconfigured");
        assert_eq!(err.code(), ErrorCode::InvalidState);
        let err = vm.stop().expect_err("stop before start");
        assert_eq!(err.code(), ErrorCode::InvalidState);
        let err = vm
            .configure_host(PathBuf::new(), 1, 1, "t")
            .expect_err("empty path");
        assert_eq!(err.code(), ErrorCode::InvalidArgument);
    }

    #[test]
    fn cpu_session_mailbox_roundtrip() {
        let app = ApplicationService::start(limits());
        app.set_native_owner_cpu_fixture_for_test(2);
        let mut vm = NativeOwnerSessionViewModel::from_service(app).expect("vm");
        vm.configure_host(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap"),
            2,
            9,
            "ui-session",
        )
        .unwrap();
        assert!(vm.view_state().can_start);
        vm.start().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            vm.poll().unwrap();
            if vm.model().view().terminal_seen {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let state = vm.view_state();
        assert_eq!(state.phase.as_str(), "Finished");
        assert_eq!(state.step, 2);
        assert!(state.can_start);
        assert!(!state.can_stop);
        assert!(!state.progress_text.contains("fixtures"));
        assert!(!state.status_text.contains("tiny-colmap"));
    }

    #[test]
    fn optional_gpu_session_view_when_env_set() {
        if std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").as_deref()
            != Some(std::ffi::OsStr::new("1"))
        {
            eprintln!("skip: SPIRULA_REQUIRE_RENDER_GPU!=1");
            return;
        }
        let mut vm = NativeOwnerSessionViewModel::new(limits()).expect("vm");
        vm.configure_host(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap"),
            1,
            1,
            "gpu-ui",
        )
        .unwrap();
        vm.start().unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            vm.poll().unwrap();
            if vm.model().view().terminal_seen {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            vm.model().view().terminal_seen,
            "GPU run did not terminal: {:?}",
            vm.view_state()
        );
        assert_eq!(vm.view_state().phase.as_str(), "Finished");
    }
}
