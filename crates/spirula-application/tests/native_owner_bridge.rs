//! Application-owned opt-in native owner session bridge.
//!
//! Does not replace the historical worker path or create a second session SM.

use std::path::PathBuf;
use std::sync::Mutex;

use spirula_application::{
    NATIVE_OWNER_BRIDGE_CONTRACT, NativeOwnerBridgeEvent, NativeOwnerBridgeMode,
    NativeOwnerBridgeReport, NativeOwnerBridgeRequest, NativeOwnerBridgeTerminal,
    preflight_native_owner_bridge, run_native_owner_bridge,
};
use spirula_core::{CancelReason, CancelToken, ErrorCode, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeModelOwnerBudgets, TrainPlanRequest,
    resolve_native_train_batch_size, resolve_train_plan,
};

fn dataset() -> spirula_io::ParsedDataset {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap()
}

fn owner_config() -> TrainConfig {
    TrainConfig {
        num_iterations: 4,
        max_steps: Some(4),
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

fn plan_for(
    prepared: &PreparedDataset,
    config: TrainConfig,
    gpu: GpuCapabilitySnapshot,
) -> spirula_train::TrainPlan {
    let dataset = prepared.dataset();
    let mut request = TrainPlanRequest::new(
        config,
        DatasetSummary {
            dataset_id: prepared.identity().digest.clone(),
            train_images: dataset.split.train.len() as u64,
            eval_images: dataset.split.eval.len() as u64,
            validation_images: dataset.split.validation.len() as u64,
            point_count: dataset.points.num() as u64,
            max_width: dataset.frames.iter().map(|f| f.width).max().unwrap(),
            max_height: dataset.frames.iter().map(|f| f.height).max().unwrap(),
        },
        Some(gpu.clone()),
    );
    if !gpu.is_synthetic_host_test() {
        request = request.with_production_gpu_guard();
    }
    resolve_train_plan(&request).unwrap()
}

fn request_for(
    prepared: &PreparedDataset,
    config: TrainConfig,
    gpu: GpuCapabilitySnapshot,
    max_steps: u64,
    budgets: NativeModelOwnerBudgets,
) -> NativeOwnerBridgeRequest {
    let plan = plan_for(prepared, config.clone(), gpu);
    NativeOwnerBridgeRequest {
        plan,
        prepared: prepared.clone(),
        config,
        max_steps,
        budgets,
        loader: BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
    }
}

fn collect_events(
    request: NativeOwnerBridgeRequest,
    mode: NativeOwnerBridgeMode,
    cancel: &CancelToken,
) -> (spirula_application::NativeOwnerBridgeReport, Vec<String>) {
    let labels = Mutex::new(Vec::new());
    let report = run_native_owner_bridge(request, mode, cancel, |event| {
        labels.lock().unwrap().push(event_label(event));
    })
    .expect("bridge run");
    (report, labels.into_inner().unwrap())
}

fn event_label(event: &NativeOwnerBridgeEvent) -> String {
    match event {
        NativeOwnerBridgeEvent::SetupAdmitted { .. } => "SetupAdmitted".into(),
        NativeOwnerBridgeEvent::Started { .. } => "Started".into(),
        NativeOwnerBridgeEvent::Evaluated { .. } => "Evaluated".into(),
        NativeOwnerBridgeEvent::HeldOutEvaluated { .. } => "HeldOutEvaluated".into(),
        NativeOwnerBridgeEvent::ArtifactSaved { .. } => "ArtifactSaved".into(),
        NativeOwnerBridgeEvent::StepCommitted { step_index, .. } => {
            format!("StepCommitted({step_index})")
        }
        NativeOwnerBridgeEvent::Failed { after_steps, .. } => {
            format!("Failed({after_steps})")
        }
        NativeOwnerBridgeEvent::Cancelled { after_steps } => {
            format!("Cancelled({after_steps})")
        }
        NativeOwnerBridgeEvent::Finished {
            steps_committed, ..
        } => format!("Finished({steps_committed})"),
    }
}

fn assert_single_terminal(events: &[NativeOwnerBridgeEvent]) {
    let terminals: Vec<_> = events.iter().filter(|e| e.is_terminal()).collect();
    assert_eq!(terminals.len(), 1, "exactly one terminal: {events:?}");
    assert!(
        events
            .iter()
            .position(|e| e.is_terminal())
            .is_some_and(|i| i == events.len() - 1),
        "terminal must be last: {events:?}"
    );
}

fn assert_no_progress_after_terminal(events: &[NativeOwnerBridgeEvent]) {
    let terminal_at = events
        .iter()
        .position(|e| e.is_terminal())
        .expect("terminal");
    assert!(
        !events[terminal_at + 1..]
            .iter()
            .any(|e| matches!(e, NativeOwnerBridgeEvent::StepCommitted { .. })),
        "progress after terminal: {events:?}"
    );
}

#[test]
fn effective_config_mismatch_emits_only_started_and_failed_before_training() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let mut request = request_for(
        &prepared,
        owner_config(),
        GpuCapabilitySnapshot::host_test(),
        2,
        NativeModelOwnerBudgets::default(),
    );
    request.config.means_lr *= 2.0;
    let (report, labels) = collect_events(request, NativeOwnerBridgeMode::Cpu, &cancel);
    assert_eq!(labels, ["Started", "Failed(0)"]);
    assert_single_terminal(&report.events);
    assert_no_progress_after_terminal(&report.events);
    match report.terminal {
        NativeOwnerBridgeTerminal::Failed {
            steps_committed,
            error,
        } => {
            assert_eq!(steps_committed, 0);
            assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
            assert_eq!(
                error.context_value(spirula_core::ContextKey::Field),
                Some("plan.config")
            );
        }
        other => panic!("config mismatch must fail before training: {other:?}"),
    }
}

#[test]
fn cpu_lifecycle_emits_started_commits_and_single_finished() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let request = request_for(
        &prepared,
        owner_config(),
        GpuCapabilitySnapshot::host_test(),
        2,
        NativeModelOwnerBudgets::default(),
    );
    assert_eq!(
        preflight_native_owner_bridge(&request, &cancel).ok(),
        Some(())
    );

    let (report, labels) = collect_events(request, NativeOwnerBridgeMode::Cpu, &cancel);
    assert_eq!(report.contract, NATIVE_OWNER_BRIDGE_CONTRACT);
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 2 }
    ));
    assert_eq!(
        labels,
        vec![
            "Started".to_string(),
            "StepCommitted(1)".to_string(),
            "StepCommitted(2)".to_string(),
            "Finished(2)".to_string(),
        ]
    );
    assert_single_terminal(&report.events);
    assert_no_progress_after_terminal(&report.events);

    let mut previous_cursor = None;
    let mut previous_epoch = None;
    for event in &report.events {
        if let NativeOwnerBridgeEvent::StepCommitted {
            step_index,
            frame_index: _,
            frame_indices: _,
            epoch,
            cursor,
            loss,
            splats,
            active_sh,
            elapsed_ms: _,
            gpu_work,
            resident_fallback_reason: _,
        } = event
        {
            assert!(gpu_work.is_none());
            assert!(*loss > 0.0 && loss.is_finite(), "loss={loss}");
            assert!(*splats > 0, "splats");
            assert!(*active_sh >= 0);
            if let (Some(pe), Some(pc)) = (previous_epoch, previous_cursor) {
                assert!(
                    *epoch > pe || (*epoch == pe && *cursor > pc),
                    "sampler must advance: prev=({pe},{pc}) now=({epoch},{cursor})"
                );
            }
            previous_epoch = Some(*epoch);
            previous_cursor = Some(*cursor);
            let _ = step_index;
        }
    }
    let commits: Vec<_> = report
        .events
        .iter()
        .filter_map(|e| match e {
            NativeOwnerBridgeEvent::StepCommitted { step_index, .. } => Some(*step_index),
            _ => None,
        })
        .collect();
    assert_eq!(commits, vec![1, 2]);
}

#[test]
fn cancel_before_start_rejects_without_started_event() {
    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    let prepared = PreparedDataset::prepare(dataset(), &CancelToken::new()).unwrap();
    let request = request_for(
        &prepared,
        owner_config(),
        GpuCapabilitySnapshot::host_test(),
        2,
        NativeModelOwnerBudgets::default(),
    );
    let mut saw = false;
    let err = run_native_owner_bridge(request, NativeOwnerBridgeMode::Cpu, &cancel, |_| {
        saw = true;
    })
    .expect_err("cancel before start");
    assert_eq!(err.code(), ErrorCode::Canceled);
    assert!(!saw, "no events when preflight cancel rejects");
}

#[test]
fn prepared_input_over_budget_rejects_before_started() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let input = prepared.retained_owned_payload_bytes(&cancel).unwrap();
    assert!(input > 0);
    let request = request_for(
        &prepared,
        owner_config(),
        GpuCapabilitySnapshot::host_test(),
        1,
        NativeModelOwnerBudgets {
            max_host_bytes: input - 1,
            max_gpu_bytes: 64 << 20,
        },
    );
    let mut saw_started = false;
    let err = run_native_owner_bridge(request, NativeOwnerBridgeMode::Cpu, &cancel, |event| {
        if matches!(event, NativeOwnerBridgeEvent::Started { .. }) {
            saw_started = true;
        }
    })
    .expect_err("prepared input over host must reject");
    assert!(!saw_started, "must reject before Started");
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    assert_eq!(
        err.context_value(spirula_core::ContextKey::Field),
        Some("prepared_input_bytes")
    );
    assert!(
        err.message().contains("prepared input"),
        "{}",
        err.message()
    );
}

#[test]
fn plan_config_metadata_over_budget_rejects_before_started() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = owner_config();
    let input = prepared.retained_owned_payload_bytes(&cancel).unwrap();
    let mut request = request_for(
        &prepared,
        config,
        GpuCapabilitySnapshot::host_test(),
        1,
        NativeModelOwnerBudgets::default(),
    );
    let before = request.plan.config.capacity();
    request.plan.config.reserve(before.saturating_add(2 << 20));
    let plan_config = spirula_train::native_owner_plan_config_payload_bytes(
        &request.plan,
        &request.config,
        &prepared.identity().digest,
        &cancel,
    )
    .unwrap();
    assert!(plan_config > (1 << 20));
    request.budgets.max_host_bytes = input + 1024;
    request.budgets.max_gpu_bytes = 64 << 20;
    let mut saw_started = false;
    let err = run_native_owner_bridge(request, NativeOwnerBridgeMode::Cpu, &cancel, |event| {
        if matches!(event, NativeOwnerBridgeEvent::Started { .. }) {
            saw_started = true;
        }
    })
    .expect_err("plan/config metadata over host must reject");
    assert!(!saw_started, "must reject before Started");
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    assert_eq!(
        err.context_value(spirula_core::ContextKey::Field),
        Some("plan_config_bytes")
    );
}

#[test]
fn cancel_at_step_boundary_emits_cancelled_once() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let request = request_for(
        &prepared,
        owner_config(),
        GpuCapabilitySnapshot::host_test(),
        3,
        NativeModelOwnerBudgets::default(),
    );
    let labels = Mutex::new(Vec::new());
    let report = run_native_owner_bridge(request, NativeOwnerBridgeMode::Cpu, &cancel, |event| {
        labels.lock().unwrap().push(event_label(event));
        if matches!(
            event,
            NativeOwnerBridgeEvent::StepCommitted { step_index: 1, .. }
        ) {
            cancel.request(CancelReason::User);
        }
    })
    .expect("cancelled bridge");
    let labels = labels.into_inner().unwrap();
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Cancelled { steps_committed: 1 }
    ));
    assert_eq!(
        labels,
        vec![
            "Started".to_string(),
            "StepCommitted(1)".to_string(),
            "Cancelled(1)".to_string(),
        ]
    );
    assert_single_terminal(&report.events);
    assert_no_progress_after_terminal(&report.events);
}

#[test]
fn identity_and_budget_and_max_steps_preflight_reject() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let gpu = GpuCapabilitySnapshot::host_test();

    let mut zero = request_for(
        &prepared,
        owner_config(),
        gpu.clone(),
        0,
        NativeModelOwnerBudgets::default(),
    );
    let err = preflight_native_owner_bridge(&zero, &cancel).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);

    zero.max_steps = zero.plan.resolved.iterations.saturating_add(1);
    let err = preflight_native_owner_bridge(&zero, &cancel).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);

    let mut bad_budget = request_for(
        &prepared,
        owner_config(),
        gpu.clone(),
        1,
        NativeModelOwnerBudgets {
            max_host_bytes: 64,
            max_gpu_bytes: 0,
        },
    );
    let err = preflight_native_owner_bridge(&bad_budget, &cancel).unwrap_err();
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    bad_budget.budgets = NativeModelOwnerBudgets::default();

    let mut mismatch = request_for(
        &prepared,
        owner_config(),
        gpu.clone(),
        1,
        NativeModelOwnerBudgets::default(),
    );
    let mut other = prepared.dataset().clone();
    other.frames[0].c2w[0] += 0.05;
    mismatch.prepared = PreparedDataset::prepare(other, &cancel).unwrap();
    let err = preflight_native_owner_bridge(&mismatch, &cancel).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IntegrityMismatch);

    let mut bad_primitive = owner_config();
    bad_primitive.primitive = "2dgs".into();
    let request = request_for(
        &prepared,
        owner_config(),
        gpu,
        1,
        NativeModelOwnerBudgets::default(),
    );
    // Plan was resolved with 3dgs; swap config after so preflight catches primitive.
    let mut request = request;
    request.config = bad_primitive;
    let err = preflight_native_owner_bridge(&request, &cancel).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IntegrityMismatch);
}

#[test]
fn fused_owner_mode_reports_explicit_split_and_finishes() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut fused = owner_config();
    fused.use_fused_proj_bwd_optim = true;
    let mut request = request_for(
        &prepared,
        fused.clone(),
        gpu.clone(),
        1,
        NativeModelOwnerBudgets::default(),
    );
    request.config.primitive = request.plan.resolved.primitive.clone();
    assert!(request.config.use_fused_proj_bwd_optim);

    let labels = Mutex::new(Vec::new());
    let mut started_requested = None;
    let mut started_executed = None;
    let report = run_native_owner_bridge(request, NativeOwnerBridgeMode::Cpu, &cancel, |event| {
        if let NativeOwnerBridgeEvent::Started {
            proj_bwd_optim_requested,
            proj_bwd_optim_executed,
            ..
        } = event
        {
            started_requested = Some(*proj_bwd_optim_requested);
            started_executed = Some(*proj_bwd_optim_executed);
        }
        labels.lock().unwrap().push(event_label(event))
    })
    .expect("Finished terminal");
    let labels = labels.into_inner().unwrap();
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 1 }
    ));
    assert_eq!(started_requested, Some("fused"));
    assert_eq!(
        started_executed,
        Some("explicit-split-projection-bwd-optim")
    );
    assert!(labels.first().is_some_and(|l| l == "Started"));
    assert!(labels.last().is_some_and(|l| l.starts_with("Finished")));
    assert_single_terminal(&report.events);
    assert!(fused.use_fused_proj_bwd_optim);
}

#[test]
fn unsupported_owner_mode_fails_after_started_without_progress() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut progressive = owner_config();
    progressive.progressive_resolution = true;
    // Plan resolved against the supported config; owner admit rejects active
    // progressive resolution.
    let mut request = request_for(
        &prepared,
        owner_config(),
        gpu,
        1,
        NativeModelOwnerBudgets::default(),
    );
    request.config = progressive;
    request.config.primitive = request.plan.resolved.primitive.clone();

    let labels = Mutex::new(Vec::new());
    let report = run_native_owner_bridge(request, NativeOwnerBridgeMode::Cpu, &cancel, |event| {
        labels.lock().unwrap().push(event_label(event))
    })
    .expect("Failed terminal, not transport Err");
    let labels = labels.into_inner().unwrap();
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Failed {
            steps_committed: 0,
            ..
        }
    ));
    assert_eq!(labels, vec!["Started".to_string(), "Failed(0)".to_string()]);
    assert_single_terminal(&report.events);
    assert_no_progress_after_terminal(&report.events);
    assert!(
        !report
            .events
            .iter()
            .any(|e| matches!(e, NativeOwnerBridgeEvent::StepCommitted { .. }))
    );
}

fn assert_fused_vs_split_parity(
    prepared: &PreparedDataset,
    gpu: GpuCapabilitySnapshot,
    mode: NativeOwnerBridgeMode,
    cancel: &CancelToken,
) {
    use spirula_train::NativeOwnerSetupBounds;

    let mut fused = owner_config();
    fused.use_fused_proj_bwd_optim = true;
    let split = owner_config();
    assert!(!split.use_fused_proj_bwd_optim);

    let fused_bounds = NativeOwnerSetupBounds::for_points(
        prepared.dataset().points.num(),
        &fused,
        prepared.dataset().split.train.len(),
        1,
        spirula_train::NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
    )
    .unwrap();
    let split_bounds = NativeOwnerSetupBounds::for_points(
        prepared.dataset().points.num(),
        &split,
        prepared.dataset().split.train.len(),
        1,
        spirula_train::NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
    )
    .unwrap();
    assert_eq!(
        fused_bounds.simultaneous_retained_bytes,
        split_bounds.simultaneous_retained_bytes
    );
    assert_eq!(
        fused_bounds.optimizer_retained_bytes,
        split_bounds.optimizer_retained_bytes
    );
    assert_eq!(fused_bounds.setup_peak_bytes, split_bounds.setup_peak_bytes);

    let (report_fused, _) = collect_events(
        request_for(
            prepared,
            fused,
            gpu.clone(),
            2,
            NativeModelOwnerBudgets::default(),
        ),
        mode,
        cancel,
    );
    let (report_split, _) = collect_events(
        request_for(prepared, split, gpu, 2, NativeModelOwnerBudgets::default()),
        mode,
        cancel,
    );
    assert!(matches!(
        report_fused.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 2 }
    ));
    assert!(matches!(
        report_split.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 2 }
    ));

    let losses = |report: &NativeOwnerBridgeReport| -> Vec<(u64, f64)> {
        report
            .events
            .iter()
            .filter_map(|e| match e {
                NativeOwnerBridgeEvent::StepCommitted {
                    step_index, loss, ..
                } => Some((*step_index, *loss)),
                _ => None,
            })
            .collect()
    };
    let fused_losses = losses(&report_fused);
    let split_losses = losses(&report_split);
    assert_eq!(fused_losses.len(), 2);
    assert_eq!(
        fused_losses.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
        split_losses.iter().map(|(s, _)| *s).collect::<Vec<_>>()
    );
    for ((_, a), (_, b)) in fused_losses.iter().zip(split_losses.iter()) {
        if mode == NativeOwnerBridgeMode::Cpu {
            assert_eq!(
                a, b,
                "CPU fused vs split must share the same explicit-split path bit-for-bit"
            );
        } else {
            let denom = a.abs().max(b.abs()).max(1e-12);
            let rel = (a - b).abs() / denom;
            assert!(
                rel <= 1e-6 || (a - b).abs() <= 1e-7,
                "fused vs split loss diverge beyond GPU atomic noise: {a} vs {b}"
            );
        }
    }

    match (&report_fused.events[0], &report_split.events[0]) {
        (
            NativeOwnerBridgeEvent::Started {
                proj_bwd_optim_requested: req_f,
                proj_bwd_optim_executed: exec_f,
                ..
            },
            NativeOwnerBridgeEvent::Started {
                proj_bwd_optim_requested: req_s,
                proj_bwd_optim_executed: exec_s,
                ..
            },
        ) => {
            assert_eq!(*req_f, "fused");
            assert_eq!(*req_s, "split");
            assert_eq!(*exec_f, *exec_s);
            assert_eq!(*exec_f, "explicit-split-projection-bwd-optim");
        }
        _ => panic!("first event must be Started"),
    }
}

#[test]
fn cpu_fused_true_matches_false_loss_and_budgets() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    assert_fused_vs_split_parity(
        &prepared,
        GpuCapabilitySnapshot::host_test(),
        NativeOwnerBridgeMode::Cpu,
        &cancel,
    );
}

#[test]
fn real_gpu_fused_true_matches_false_loss_and_budgets() {
    let ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => ctx,
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {error:?}"
            );
            return;
        }
    };
    let report_gpu = ctx.report().expect("capability report");
    let gpu = GpuCapabilitySnapshot::from_device_report(report_gpu);
    drop(ctx);

    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    assert_fused_vs_split_parity(&prepared, gpu, NativeOwnerBridgeMode::Gpu, &cancel);
}

#[test]
fn real_gpu_two_steps_reclaim_resources() {
    let ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => ctx,
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {error:?}"
            );
            return;
        }
    };
    let report_gpu = ctx.report().expect("capability report");
    let gpu = GpuCapabilitySnapshot::from_device_report(report_gpu);
    drop(ctx);

    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let request = request_for(
        &prepared,
        owner_config(),
        gpu,
        2,
        NativeModelOwnerBudgets::default(),
    );
    let (report, labels) = collect_events(request, NativeOwnerBridgeMode::Gpu, &cancel);
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 2 }
    ));
    assert_eq!(
        labels,
        vec![
            "Started".to_string(),
            "StepCommitted(1)".to_string(),
            "StepCommitted(2)".to_string(),
            "Finished(2)".to_string(),
        ]
    );
    assert_single_terminal(&report.events);
    assert_no_progress_after_terminal(&report.events);

    let mut loss_values = Vec::new();
    for event in &report.events {
        if let NativeOwnerBridgeEvent::StepCommitted {
            step_index,
            epoch,
            cursor,
            loss,
            splats,
            active_sh,
            gpu_work,
            ..
        } = event
        {
            assert!(loss.is_finite() && *loss > 0.0);
            assert!(*splats > 0);
            assert!(*active_sh >= 0);
            let work = gpu_work.expect("GPU step work");
            assert!(work.transfers.upload_bytes > 0);
            assert!(work.transfers.readback_bytes > 0);
            assert!(work.transfers.submissions > 0);
            assert!(work.transfers.waits > 0);
            assert!(work.transfers.readback_maps > 0);
            if *step_index == 1 {
                assert!(work.pipeline_misses > 0);
                assert!(work.pipeline_build_ns > 0);
            } else {
                assert!(work.pipeline_hits > 0);
            }
            let json: serde_json::Value = serde_json::from_str(&event.json_line()).unwrap();
            assert_eq!(
                json["gpu_work"]["readback_bytes"],
                work.transfers.readback_bytes
            );
            loss_values.push((*epoch, *cursor, *loss));
        }
    }
    assert_eq!(loss_values.len(), 2);
    assert!(
        loss_values[1].0 > loss_values[0].0
            || (loss_values[1].0 == loss_values[0].0 && loss_values[1].1 > loss_values[0].1),
        "sampler must progress across GPU steps: {loss_values:?}"
    );
}

#[test]
fn cancel_during_gpu_step_leaves_uncommitted_and_terminals_once() {
    let ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => ctx,
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {error:?}"
            );
            return;
        }
    };
    let report_gpu = ctx.report().expect("capability report");
    let gpu = GpuCapabilitySnapshot::from_device_report(report_gpu);
    drop(ctx);

    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let request = request_for(
        &prepared,
        owner_config(),
        gpu,
        2,
        NativeModelOwnerBudgets::default(),
    );
    // Cancel before the first GPU step begins (after Started). Owner must not commit.
    let labels = Mutex::new(Vec::new());
    let report = run_native_owner_bridge(request, NativeOwnerBridgeMode::Gpu, &cancel, |event| {
        labels.lock().unwrap().push(event_label(event));
        if matches!(event, NativeOwnerBridgeEvent::Started { .. }) {
            cancel.request(CancelReason::User);
        }
    })
    .expect("cancelled");
    let labels = labels.into_inner().unwrap();
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Cancelled { steps_committed: 0 }
    ));
    assert_eq!(
        labels,
        vec!["Started".to_string(), "Cancelled(0)".to_string()]
    );
    assert_single_terminal(&report.events);
    assert_no_progress_after_terminal(&report.events);
}

#[test]
fn gpu_split_batch_bridge_emits_every_source_and_one_commit_per_update() {
    let gpu = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap()),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "{e:?}"
            );
            return;
        }
    };
    let token = CancelToken::new();
    let mut ds = dataset();
    let source = ds.frames[0].clone();
    ds.frames = (0..5)
        .map(|i| {
            let mut f = source.clone();
            f.image_id = i;
            f.name = format!("batch{i}.png");
            f
        })
        .collect();
    ds.split.train = (0..5).rev().collect();
    ds.split.eval.clear();
    ds.split.validation.clear();
    let prepared = PreparedDataset::prepare(ds, &token).unwrap();
    let mut config = owner_config();
    config.num_iterations = 6;
    config.max_steps = Some(6);
    config.split_batch = true;
    config.max_batch_per_epoch = 3;
    config.densify_loss_map_mode = "none".into();
    let request = request_for(&prepared, config, gpu, 6, Default::default());
    let (report, _) = collect_events(request, NativeOwnerBridgeMode::Gpu, &token);
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 6 }
    ));
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-batch-schedule.json"
    ))
    .unwrap();
    let case = fixture["capture"]["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["n"] == 5 && c["batch"] == 2)
        .unwrap();
    for (step, event) in report
        .events
        .iter()
        .filter(|e| matches!(e, NativeOwnerBridgeEvent::StepCommitted { .. }))
        .enumerate()
    {
        let line: serde_json::Value = serde_json::from_str(&event.json_line()).unwrap();
        assert_eq!(line["frame_indices"], case["steps"][step]);
        assert_eq!(line["frame_index"], case["steps"][step][0]);
        assert_eq!(line["step_index"], step + 1);
        let work = &line["gpu_work"];
        assert!(work["upload_bytes"].as_u64().is_some_and(|bytes| bytes > 0));
        assert!(
            work["readback_bytes"]
                .as_u64()
                .is_some_and(|bytes| bytes > 0)
        );
        assert!(work["submissions"].as_u64().is_some_and(|count| count > 0));
    }
    assert_single_terminal(&report.events);
    assert_no_progress_after_terminal(&report.events);
}

#[test]
fn heterogeneous_gpu_bridge_publishes_all_original_sources_and_one_terminal() {
    let ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => ctx,
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "{error:?}"
            );
            return;
        }
    };
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    drop(ctx);
    let token = CancelToken::new();
    let files = spirula_io::TempHarness::new().unwrap();
    let mut ds = dataset();
    let source = ds.frames[0].clone();
    ds.frames = (0..2)
        .map(|i| {
            let mut f = source.clone();
            f.image_id = i;
            f.width = 8 + i as u32;
            f.height = 8;
            f.name = format!("heterogeneous-{i}.png");
            f.path = files.child(&f.name).unwrap();
            f.intrins = [12.0, 12.0, f.width as f32 / 2.0, 4.0];
            let rgb = vec![80 + i as u8 * 30; f.width as usize * 8 * 3];
            std::fs::write(
                &f.path,
                spirula_io::encode_preview_png_rgb8(f.width, 8, &rgb, 1 << 20).unwrap(),
            )
            .unwrap();
            f
        })
        .collect();
    ds.split.train = vec![1, 0];
    ds.split.eval.clear();
    ds.split.validation.clear();
    let prepared = PreparedDataset::prepare(ds, &token).unwrap();
    let mut config = owner_config();
    config.split_batch = true;
    config.max_batch_per_epoch = 1;
    config.densify_loss_map_mode = "none".into();
    let request = request_for(&prepared, config, gpu, 3, Default::default());
    let (report, _) = collect_events(request, NativeOwnerBridgeMode::Gpu, &token);
    assert_single_terminal(&report.events);
    assert_no_progress_after_terminal(&report.events);
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-heterogeneous-schedule.json"
    ))
    .unwrap();
    let expected = &fixture["capture"]["cases"][0]["epochs"];
    let committed: Vec<_> = report
        .events
        .iter()
        .filter_map(|event| match event {
            NativeOwnerBridgeEvent::StepCommitted { frame_indices, .. } => Some(frame_indices),
            _ => None,
        })
        .collect();
    assert_eq!(committed.len(), 3);
    for (epoch, ids) in committed.iter().enumerate() {
        let original: Vec<_> = expected[epoch][0]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|s| {
                s.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
            })
            .collect();
        assert_eq!(**ids, original);
    }
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished {
            steps_committed: 3,
            ..
        }
    ));
}

#[test]
fn render_floor_gpu_bridge_keeps_expanded_sources_and_bounded_transcript() {
    let ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => ctx,
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "{error:?}"
            );
            return;
        }
    };
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    drop(ctx);
    let token = CancelToken::new();
    let mut ds = dataset();
    let f = ds.frames[0].clone();
    ds.frames = (0..7)
        .map(|i| {
            let mut f = f.clone();
            f.image_id = i;
            f.name = format!("batch-{i}.png");
            f
        })
        .collect();
    ds.split.train = (0..7).rev().collect();
    ds.split.eval.clear();
    ds.split.validation.clear();
    let prepared = PreparedDataset::prepare(ds, &token).unwrap();
    let mut config = owner_config();
    config.num_iterations = 9;
    config.max_steps = Some(9);
    config.max_batch_per_epoch = 1000;
    config.split_batch = true;
    config.min_renders_per_refine = 20.0;
    config.refine_every = 1;
    config.max_train_batch_size = 3;
    config.densify_loss_map_mode = "none".into();
    let request = request_for(&prepared, config, gpu, 9, Default::default());
    let (report, _) = collect_events(request, NativeOwnerBridgeMode::Gpu, &token);
    assert_single_terminal(&report.events);
    assert_no_progress_after_terminal(&report.events);
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-batch-schedule.json"
    ))
    .unwrap();
    let steps = &fixture["capture"]["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["n"] == 7 && c["batch"] == 3)
        .unwrap()["steps"];
    let ids: Vec<_> = report
        .events
        .iter()
        .filter_map(|e| match e {
            NativeOwnerBridgeEvent::StepCommitted { frame_indices, .. } => Some(frame_indices),
            _ => None,
        })
        .collect();
    assert_eq!(ids.len(), 9);
    for (actual, expected) in ids.iter().zip(steps.as_array().unwrap()) {
        assert_eq!(
            **actual,
            expected
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap() as usize)
                .collect::<Vec<_>>()
        );
    }
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 9 }
    ));
}

#[test]
fn render_floor_transcript_rejects_one_byte_short_for_expanded_source_ids() {
    let token = CancelToken::new();
    let mut ds = dataset();
    let f = ds.frames[0].clone();
    ds.frames = (0..7)
        .map(|i| {
            let mut f = f.clone();
            f.image_id = i;
            f.name = format!("bound-{i}.png");
            f
        })
        .collect();
    ds.split.train = (0..7).rev().collect();
    ds.split.eval.clear();
    ds.split.validation.clear();
    let prepared = PreparedDataset::prepare(ds, &token).unwrap();
    let steps = 512u64;
    let mut config = owner_config();
    config.num_iterations = 512;
    config.max_steps = Some(512);
    config.max_batch_per_epoch = 1000;
    config.split_batch = true;
    config.min_renders_per_refine = 20.0;
    config.refine_every = 1;
    config.max_train_batch_size = 3;
    let mut request = request_for(
        &prepared,
        config.clone(),
        GpuCapabilitySnapshot::host_test(),
        steps,
        Default::default(),
    );
    let input = prepared.retained_owned_payload_bytes(&token).unwrap();
    let plan_config = spirula_train::native_owner_plan_config_payload_bytes(
        &request.plan,
        &config,
        &prepared.identity().digest,
        &token,
    )
    .unwrap();
    let steps_usize = usize::try_from(steps).unwrap();
    let count = steps_usize + 3;
    let digests = request.plan.digest.len() + prepared.identity().digest.len();
    let event_slot = std::mem::size_of::<NativeOwnerBridgeEvent>();
    let index_bytes = std::mem::size_of::<usize>();
    let b3_event_bytes = count * event_slot + steps_usize * 3 * index_bytes + digests;
    let b1_event_bytes = count * event_slot + steps_usize * index_bytes + digests;
    let host = (b3_event_bytes as u64) - 1;
    assert!(
        input + plan_config <= host,
        "live prepared input {input} + plan/config {plan_config} must clear admission under short host {host}"
    );
    assert!(
        (b1_event_bytes as u64) <= host,
        "incorrect B1 transcript {b1_event_bytes} would fit under short host {host}"
    );
    let batch = resolve_native_train_batch_size(
        prepared.dataset(),
        &config,
        host - input - plan_config,
        &token,
    )
    .unwrap()
    .min(prepared.dataset().split.train.len());
    assert_eq!(
        batch, 3,
        "B3 batch preflight must fit host-input-metadata remainder"
    );
    request.budgets.max_host_bytes = host;
    let mut emitted = 0;
    let error = run_native_owner_bridge(request, NativeOwnerBridgeMode::Cpu, &token, |_| {
        emitted += 1
    })
    .unwrap_err();
    assert_eq!(error.code(), ErrorCode::AllocationFailed);
    assert_eq!(
        error.context_value(spirula_core::ContextKey::Field),
        Some("events")
    );
    assert_eq!(emitted, 0);
}
