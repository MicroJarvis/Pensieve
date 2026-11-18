//! Bounded native training worker stepping (train-owned loop semantics).

use spirula_core::{CancelReason, CancelToken, ErrorCode, TrainConfig};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeModelOwnerBudgets, NativeTrainingWorker,
    NativeTrainingWorkerBackend, TrainPlanRequest, preflight_native_training_worker,
    resolve_train_plan,
};
use std::path::PathBuf;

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

fn plan_for(prepared: &PreparedDataset, config: TrainConfig) -> spirula_train::TrainPlan {
    let dataset = prepared.dataset();
    let request = TrainPlanRequest::new(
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
        Some(GpuCapabilitySnapshot::host_test()),
    );
    resolve_train_plan(&request).unwrap()
}

fn worker_for(
    prepared: PreparedDataset,
    max_steps: u64,
    cancel: &CancelToken,
) -> NativeTrainingWorker {
    let config = owner_config();
    let plan = plan_for(&prepared, config.clone());
    preflight_native_training_worker(
        &plan,
        &prepared,
        &config,
        &NativeModelOwnerBudgets::default(),
        max_steps,
        cancel,
    )
    .unwrap();
    NativeTrainingWorker::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets::default(),
        max_steps,
        cancel,
    )
    .unwrap()
}

#[test]
fn cpu_two_steps_match_owner_committed_cursor() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let mut worker = worker_for(prepared, 2, &cancel);
    assert_eq!(worker.committed_steps(), 0);
    let first = worker
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap();
    assert_eq!(worker.committed_steps(), 1);
    assert_eq!(first.committed_trace_steps, 1);
    let second = worker
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap();
    assert_eq!(worker.committed_steps(), 2);
    assert_eq!(second.committed_trace_steps, 2);
    assert!(worker.run_complete());
    let error = worker
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap_err();
    assert_eq!(error.code(), ErrorCode::InvalidState);
    assert_eq!(worker.committed_steps(), 2);
}

#[test]
fn cancel_before_step_leaves_committed_zero() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let mut worker = worker_for(prepared, 2, &cancel);
    cancel.request(CancelReason::User);
    let err = worker
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::Canceled);
    assert_eq!(worker.committed_steps(), 0);
}

#[test]
fn fused_config_fails_construction_without_commits() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let mut config = owner_config();
    config.use_fused_proj_bwd_optim = true;
    let plan = plan_for(&prepared, owner_config());
    config.primitive = plan.resolved.primitive.clone();
    match NativeTrainingWorker::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig::default(),
        NativeModelOwnerBudgets::default(),
        1,
        &cancel,
    ) {
        Ok(_) => panic!("fused owner config must fail construction"),
        Err(error) => assert_ne!(error.code(), ErrorCode::Canceled),
    }
}
