//! Presentation owner for opt-in native owner runs (UI/session facing).

use std::path::PathBuf;
use std::time::Duration;

use spirula_application::{
    NATIVE_OWNER_BRIDGE_CONTRACT, NativeOwnerBridgeEvent, NativeOwnerBridgeMode,
    NativeOwnerBridgeRequest, NativeOwnerPresentation, NativeOwnerRunConfig, NativeOwnerRunPhase,
};
use spirula_core::{ErrorCode, TrainConfig};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeModelOwnerBudgets, TrainPlanRequest,
    resolve_train_plan,
};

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
    let dataset = prepared.dataset();
    let plan = resolve_train_plan(&TrainPlanRequest::new(
        config.clone(),
        DatasetSummary {
            dataset_id: prepared.identity().digest.clone(),
            train_images: dataset.split.train.len() as u64,
            eval_images: dataset.split.eval.len() as u64,
            validation_images: dataset.split.validation.len() as u64,
            point_count: dataset.points.num() as u64,
            max_width: dataset.frames.iter().map(|f| f.width).max().unwrap(),
            max_height: dataset.frames.iter().map(|f| f.height).max().unwrap(),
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

#[test]
fn configure_rejects_zero_steps_and_empty_path() {
    let p = NativeOwnerPresentation::new();
    let err = p
        .configure(NativeOwnerRunConfig {
            dataset_path: PathBuf::from("/tmp/x"),
            max_steps: 0,
            seed: 1,
            session_tag: "t".into(),
        })
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);

    let err = p
        .configure(NativeOwnerRunConfig {
            dataset_path: PathBuf::new(),
            max_steps: 1,
            seed: 1,
            session_tag: "t".into(),
        })
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::InvalidArgument);

    let err = p.start().unwrap_err();
    assert_eq!(err.code(), ErrorCode::InvalidState);

    let err = p.stop().unwrap_err();
    assert_eq!(err.code(), ErrorCode::InvalidState);
}

#[test]
fn apply_event_transitions_and_blocks_progress_after_terminal() {
    let p = NativeOwnerPresentation::new();
    assert_eq!(p.snapshot().phase, NativeOwnerRunPhase::Idle);

    p.apply_event(
        0,
        &NativeOwnerBridgeEvent::Started {
            contract: NATIVE_OWNER_BRIDGE_CONTRACT,
            plan_digest: "plan".into(),
            prepared_digest: "prep".into(),
            max_steps: 2,
            mode: NativeOwnerBridgeMode::Cpu,
            proj_bwd_optim_requested: "split",
            proj_bwd_optim_executed: "explicit-split-projection-bwd-optim",
            proj_bwd_optim_note:
                "requested fused=false; executed explicit split projection-bwd then optim",
        },
    );
    let s = p.snapshot();
    assert_eq!(s.phase, NativeOwnerRunPhase::Running);
    assert_eq!(s.max_steps, 2);
    assert_eq!(s.terminal_count, 0);

    p.apply_event(
        0,
        &NativeOwnerBridgeEvent::StepCommitted {
            step_index: 1,
            frame_index: 0,
            frame_indices: vec![0],
            epoch: 0,
            cursor: 1,
            loss: 2.5,
            splats: 4,
            active_sh: 1,
            elapsed_ms: 10,
            gpu_work: None,
            resident_fallback_reason: None,
        },
    );
    assert_eq!(p.snapshot().step, 1);
    assert_eq!(p.snapshot().splats, 4);

    p.apply_event(
        0,
        &NativeOwnerBridgeEvent::Finished {
            steps_committed: 2,
            elapsed_ms: 20,
        },
    );
    assert_eq!(p.snapshot().phase, NativeOwnerRunPhase::Finished);
    assert_eq!(p.snapshot().terminal_count, 1);

    p.apply_event(
        0,
        &NativeOwnerBridgeEvent::StepCommitted {
            step_index: 3,
            frame_index: 0,
            frame_indices: vec![0],
            epoch: 1,
            cursor: 0,
            loss: 0.1,
            splats: 4,
            active_sh: 1,
            elapsed_ms: 1,
            gpu_work: None,
            resident_fallback_reason: None,
        },
    );
    let s = p.snapshot();
    assert!(s.progress_after_terminal);
    assert_eq!(s.terminal_count, 1);
    assert_eq!(s.step, 2);
    assert_eq!(s.phase, NativeOwnerRunPhase::Finished);
}

#[test]
fn cpu_start_stop_and_finished_lifecycle() {
    let p = NativeOwnerPresentation::new();
    p.start_cpu(cpu_request(2)).unwrap();
    let snap = p.wait_until_terminal(Duration::from_secs(120));
    assert_eq!(snap.phase, NativeOwnerRunPhase::Finished);
    assert_eq!(snap.step, 2);
    assert_eq!(snap.terminal_count, 1);
    assert!(!snap.progress_after_terminal);
    assert!(snap.contract.is_some());

    // Stop after terminal is idempotent.
    p.stop().unwrap();
}

#[test]
fn stop_during_cpu_run_cancels_once() {
    let p = NativeOwnerPresentation::new();
    // More steps so stop can land while Starting/Running.
    p.start_cpu(cpu_request(8)).unwrap();
    // Brief pause then stop.
    std::thread::sleep(Duration::from_millis(5));
    let _ = p.stop();
    let snap = p.wait_until_terminal(Duration::from_secs(120));
    assert!(
        matches!(
            snap.phase,
            NativeOwnerRunPhase::Cancelled | NativeOwnerRunPhase::Finished
        ),
        "phase={:?}",
        snap.phase
    );
    assert_eq!(snap.terminal_count, 1);
    assert!(!snap.progress_after_terminal);
}

#[test]
fn gpu_tiny_colmap_through_presentation_when_available() {
    let dataset =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    let p = NativeOwnerPresentation::new();
    p.configure(NativeOwnerRunConfig {
        dataset_path: dataset,
        max_steps: 2,
        seed: 42,
        session_tag: "gpu-ui".into(),
    })
    .unwrap();
    match p.start() {
        Ok(()) => {
            let snap = p.wait_until_terminal(Duration::from_secs(180));
            assert_eq!(snap.phase, NativeOwnerRunPhase::Finished, "{snap:?}");
            assert_eq!(snap.step, 2);
            assert_eq!(snap.terminal_count, 1);
            assert!(!snap.progress_after_terminal);
            assert_eq!(snap.session_tag, "gpu-ui");
        }
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {error:?}"
            );
        }
    }
}
