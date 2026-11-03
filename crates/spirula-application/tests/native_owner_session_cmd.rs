//! Formal CommandPayload/session adapter for opt-in native owner
//! (`native-owner-session-cmd-v1`).

use std::path::PathBuf;
use std::time::Duration;

use spirula_application::{
    ApplicationService, Command, CommandPayload, CommandResult, Event, EventCursor,
    NATIVE_OWNER_SESSION_CMD_CONTRACT, NativeOwnerBridgeMode, NativeOwnerBridgeRequest,
    SessionLimits, SessionState, SubmitOutcome,
};
use spirula_core::{CancelReason, ErrorCode, OutcomeView, TrainConfig};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeModelOwnerBudgets, TrainPlanRequest,
    resolve_train_plan,
};

fn service() -> ApplicationService {
    ApplicationService::start(SessionLimits::for_test())
}

fn dataset() -> spirula_io::ParsedDataset {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap()
}

fn owner_config(steps: u64) -> TrainConfig {
    let iterations = i32::try_from(steps.max(1)).unwrap_or(i32::MAX);
    TrainConfig {
        num_iterations: iterations,
        max_steps: Some(iterations),
        sh_degree: 1,
        sb_lobes: 0,
        cap_max: 32,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: true,
        quantization_level: 0,
        use_fused_proj_bwd_optim: false,
        use_per_splat_bias_correction: true,
        split_batch: false,
        progressive_resolution: false,
        progressive_splat_budget: false,
        scale_init: Some(0.3),
        ..Default::default()
    }
}

fn cpu_request(steps: u64) -> NativeOwnerBridgeRequest {
    let cancel = spirula_core::CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = owner_config(steps);
    let ds = prepared.dataset();
    let plan = resolve_train_plan(&TrainPlanRequest::new(
        config.clone(),
        DatasetSummary {
            dataset_id: prepared.identity().digest.clone(),
            train_images: ds.split.train.len() as u64,
            eval_images: ds.split.eval.len() as u64,
            validation_images: ds.split.validation.len() as u64,
            point_count: ds.points.num() as u64,
            max_width: ds.frames.iter().map(|f| f.width).max().unwrap(),
            max_height: ds.frames.iter().map(|f| f.height).max().unwrap(),
        },
        Some(GpuCapabilitySnapshot::host_test()),
    ))
    .unwrap();
    NativeOwnerBridgeRequest {
        plan,
        prepared,
        config,
        max_steps: steps,
        budgets: NativeModelOwnerBudgets::default(),
        loader: BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
    }
}

fn accept(app: &ApplicationService, payload: CommandPayload) -> spirula_application::CommandId {
    match app.submit(Command::new(payload)) {
        SubmitOutcome::Accepted { id } => id,
        SubmitOutcome::Rejected { error } => panic!("unexpected reject: {error}"),
    }
}

fn wait_terminal(
    app: &ApplicationService,
    id: spirula_application::CommandId,
) -> spirula_application::EventEnvelope {
    assert!(
        app.wait_until(Duration::from_secs(30), |_| {
            matches!(app.command_result(id), CommandResult::Ready(_))
        }),
        "timeout waiting for terminal {id}: {:?}",
        app.snapshot()
    );
    match app.command_result(id) {
        CommandResult::Ready(env) => env,
        other => panic!("expected Ready, got {other:?}"),
    }
}

fn wait_ready(app: &ApplicationService) {
    assert!(
        app.wait_until(Duration::from_secs(30), |s| {
            s.state == SessionState::Ready && s.active_command.is_none()
        }),
        "timeout waiting for Ready: {:?}",
        app.snapshot()
    );
}

fn start_payload(steps: u64) -> CommandPayload {
    CommandPayload::NativeOwnerStart {
        dataset_path: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/datasets/tiny-colmap")
            .to_string_lossy()
            .into_owned(),
        max_steps: steps,
        seed: 7,
        session_tag: "cmd-v1".into(),
    }
}

fn drain_control_labels(app: &ApplicationService) -> Vec<String> {
    let snap = app.snapshot();
    match app.replay(EventCursor::new(snap.session_id, 0)).unwrap() {
        spirula_application::ReplayOutcome::ControlEvents(events) => events
            .into_iter()
            .filter_map(|env| match env.event {
                Event::NativeOwnerStarted {
                    contract,
                    session_tag,
                    max_steps,
                } => Some(format!("Started({contract},{session_tag},{max_steps})")),
                Event::Completed { outcome } => Some(format!("Completed({outcome:?})")),
                _ => None,
            })
            .collect(),
        other => panic!("unexpected replay {other:?}"),
    }
}

#[test]
fn contract_constant_matches_docs() {
    assert_eq!(
        NATIVE_OWNER_SESSION_CMD_CONTRACT,
        "native-owner-session-cmd-v1"
    );
}

#[test]
fn rejects_zero_steps_empty_path_and_empty_tag() {
    let app = service();
    match app.submit(Command::new(CommandPayload::NativeOwnerStart {
        dataset_path: "/tmp/x".into(),
        max_steps: 0,
        seed: 1,
        session_tag: "t".into(),
    })) {
        SubmitOutcome::Rejected { error } => assert_eq!(error.code(), ErrorCode::ValueOutOfRange),
        SubmitOutcome::Accepted { .. } => panic!("zero steps"),
    }
    match app.submit(Command::new(CommandPayload::NativeOwnerStart {
        dataset_path: String::new(),
        max_steps: 1,
        seed: 1,
        session_tag: "t".into(),
    })) {
        SubmitOutcome::Rejected { error } => assert_eq!(error.code(), ErrorCode::InvalidArgument),
        SubmitOutcome::Accepted { .. } => panic!("empty path"),
    }
    match app.submit(Command::new(CommandPayload::NativeOwnerStart {
        dataset_path: "/tmp/x".into(),
        max_steps: 1,
        seed: 1,
        session_tag: String::new(),
    })) {
        SubmitOutcome::Rejected { error } => assert_eq!(error.code(), ErrorCode::InvalidArgument),
        SubmitOutcome::Accepted { .. } => panic!("empty tag"),
    }
}

#[test]
fn stop_before_start_and_repeated_stop_after_terminal() {
    let app = service();
    match app.submit(Command::new(CommandPayload::NativeOwnerStop)) {
        SubmitOutcome::Rejected { error } => assert_eq!(error.code(), ErrorCode::InvalidState),
        SubmitOutcome::Accepted { .. } => panic!("stop before start"),
    }

    app.set_native_owner_cpu_request_for_test(cpu_request(1));
    let id = accept(&app, start_payload(1));
    let terminal = wait_terminal(&app, id);
    match terminal.event {
        Event::Completed {
            outcome: OutcomeView::Completed { step },
        } => assert_eq!(step, 1),
        other => panic!("unexpected terminal {other:?}"),
    }
    wait_ready(&app);

    match app.submit(Command::new(CommandPayload::NativeOwnerStop)) {
        SubmitOutcome::Rejected { error } => assert_eq!(error.code(), ErrorCode::InvalidState),
        SubmitOutcome::Accepted { .. } => panic!("stop after terminal"),
    }
    match app.submit(Command::new(CommandPayload::NativeOwnerStop)) {
        SubmitOutcome::Rejected { error } => assert_eq!(error.code(), ErrorCode::InvalidState),
        SubmitOutcome::Accepted { .. } => panic!("repeated stop"),
    }
}

#[test]
fn concurrent_start_rejected_while_in_flight() {
    let app = service();
    app.set_native_owner_cpu_request_for_test(cpu_request(64));
    let first = accept(&app, start_payload(64));
    assert!(app.wait_until(Duration::from_secs(5), |s| {
        s.state == SessionState::Running && s.active_command == Some(first)
    }));

    match app.submit(Command::new(start_payload(1))) {
        SubmitOutcome::Rejected { error } => assert_eq!(error.code(), ErrorCode::CommandInFlight),
        SubmitOutcome::Accepted { .. } => panic!("expected in-flight reject"),
    }

    let _ = accept(&app, CommandPayload::NativeOwnerStop);
    let terminal = wait_terminal(&app, first);
    match terminal.event {
        Event::Completed {
            outcome: OutcomeView::Canceled { .. },
        } => {}
        other => panic!("expected canceled, got {other:?}"),
    }
    wait_ready(&app);
}

#[test]
fn mailbox_cpu_run_emits_started_progress_and_one_terminal() {
    let mut limits = SessionLimits::for_test();
    // Live fanout is drop-oldest; raise capacity so Started survives the run.
    limits.notification_queue_capacity = 64;
    limits.control_history_capacity = 64;
    let app = ApplicationService::start(limits);
    let (sub, _) = app.subscribe().expect("subscribe");
    app.set_native_owner_cpu_request_for_test(cpu_request(4));
    let id = accept(&app, start_payload(4));

    // Observe presentation progress while Running.
    assert!(
        app.wait_until(Duration::from_secs(5), |_| {
            app.native_owner_snapshot().step >= 1
        }),
        "expected presentation step progress"
    );

    let terminal = wait_terminal(&app, id);
    match &terminal.event {
        Event::Completed {
            outcome: OutcomeView::Completed { step },
        } => assert_eq!(*step, 4),
        other => panic!("unexpected terminal {other:?}"),
    }
    wait_ready(&app);

    let mut saw_started = false;
    let mut saw_step_or_progress = false;
    let mut terminals = 0_u32;
    while let Some(env) = sub.try_recv() {
        match env.event {
            Event::NativeOwnerStarted {
                contract,
                session_tag,
                max_steps,
            } => {
                assert_eq!(contract, NATIVE_OWNER_SESSION_CMD_CONTRACT);
                assert_eq!(session_tag, "cmd-v1");
                assert_eq!(max_steps, 4);
                saw_started = true;
            }
            Event::NativeOwnerStep {
                step, max_steps, ..
            } => {
                assert!((1..=4).contains(&step));
                assert_eq!(max_steps, 4);
                saw_step_or_progress = true;
            }
            Event::Progress(p) if env.command_id == Some(id) => {
                assert!(p.step >= 1);
                saw_step_or_progress = true;
            }
            Event::Completed { .. } if env.command_id == Some(id) => {
                terminals += 1;
            }
            _ => {}
        }
    }
    assert!(saw_started, "missing NativeOwnerStarted on live fanout");
    assert!(
        saw_step_or_progress,
        "missing NativeOwnerStep/Progress on live fanout"
    );
    assert_eq!(terminals, 1, "exactly one terminal for the run");

    let labels = drain_control_labels(&app);
    assert!(
        labels
            .iter()
            .any(|l| l.starts_with("Started(native-owner-session-cmd-v1")),
        "control history missing Started: {labels:?}"
    );
}

#[test]
fn stop_during_run_maps_to_canceled() {
    let app = service();
    app.set_native_owner_cpu_request_for_test(cpu_request(64));
    let id = accept(&app, start_payload(64));
    assert!(app.wait_until(Duration::from_secs(5), |s| {
        s.state == SessionState::Running && s.active_command == Some(id)
    }));
    let stop = accept(&app, CommandPayload::NativeOwnerStop);
    wait_terminal(&app, stop);
    let terminal = wait_terminal(&app, id);
    match terminal.event {
        Event::Completed {
            outcome: OutcomeView::Canceled { .. },
        } => {}
        other => panic!("expected canceled, got {other:?}"),
    }
    wait_ready(&app);

    // No progress after terminal: presentation + mailbox both terminal-owned.
    let after = app.snapshot().seq;
    assert!(
        !app.wait_until(Duration::from_millis(80), |s| s.seq > after),
        "seq advanced after terminal"
    );
}

#[test]
fn generic_stop_also_cancels_native_owner() {
    let app = service();
    app.set_native_owner_cpu_request_for_test(cpu_request(32));
    let id = accept(&app, start_payload(32));
    assert!(app.wait_until(Duration::from_secs(5), |s| s.active_command == Some(id)));
    let _ = accept(&app, CommandPayload::Stop { save: false });
    let terminal = wait_terminal(&app, id);
    match terminal.event {
        Event::Completed {
            outcome: OutcomeView::Canceled { reason, .. },
        } => assert_eq!(reason, CancelReason::User),
        other => panic!("expected canceled via Stop, got {other:?}"),
    }
    wait_ready(&app);
}

#[test]
fn shutdown_preserves_cancel_reason_on_native_owner() {
    // Independent shutdown harness: first cancel reason on the session token
    // must survive sticky/forwarder terminal mapping (not hard-coded User).
    let app = service();
    app.set_native_owner_cpu_request_for_test(cpu_request(10_000));
    let id = accept(&app, start_payload(10_000));
    assert!(app.wait_until(Duration::from_secs(5), |s| s.active_command == Some(id)));
    match app.submit(Command::new(CommandPayload::Shutdown)) {
        SubmitOutcome::Accepted { .. } => {}
        SubmitOutcome::Rejected { error } => panic!("shutdown rejected: {error}"),
    }
    let terminal = wait_terminal(&app, id);
    match terminal.event {
        Event::Completed {
            outcome: OutcomeView::Canceled { reason, .. },
        } => assert_eq!(
            reason,
            CancelReason::Shutdown,
            "native owner terminal must keep Shutdown reason"
        ),
        other => panic!("expected Shutdown cancel, got {other:?}"),
    }
}

#[test]
fn optional_gpu_session_start_when_env_set() {
    if std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").as_deref() != Some(std::ffi::OsStr::new("1"))
    {
        eprintln!("skip: set SPIRULA_REQUIRE_RENDER_GPU=1 for GPU mailbox path");
        return;
    }
    let _ = NativeOwnerBridgeMode::Gpu;
    let app = service();
    // No CPU override — configure/start opens GPU via presentation.
    let id = accept(&app, start_payload(1));
    let terminal = wait_terminal(&app, id);
    match terminal.event {
        Event::Completed {
            outcome: OutcomeView::Completed { step },
        } => assert_eq!(step, 1),
        Event::Completed {
            outcome: OutcomeView::Failed { error },
        } => panic!("GPU native owner failed: {error}"),
        other => panic!("unexpected {other:?}"),
    }
    wait_ready(&app);
}
