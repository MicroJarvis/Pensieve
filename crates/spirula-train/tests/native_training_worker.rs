//! Bounded native training worker stepping (train-owned loop semantics).

use spirula_core::{CancelReason, CancelToken, ErrorCode, TrainConfig};
use spirula_io::{
    BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, TempHarness, load_colmap_dataset,
};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeModelOwnerBudgets, NativeTrainingWorker,
    NativeTrainingWorkerBackend, TrainPlanRequest, preflight_native_training_worker,
    resolve_train_plan,
};
use std::fs;
use std::path::PathBuf;

fn dataset() -> spirula_io::ParsedDataset {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap()
}

fn geometry_fixture_depth() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/images/ft4_geometry_depth_64x48.png")
}

fn geometry_fixture_normal() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/images/ft4_geometry_normal_64x48.png")
}

fn prepared_tiny_with_aux(with_depth: bool, with_normal: bool) -> (PreparedDataset, TempHarness) {
    let tiny =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    let temp = TempHarness::new().unwrap();
    let root = temp.path();
    fs::create_dir_all(root.join("images")).unwrap();
    for name in ["cameras.txt", "images.txt", "points3D.txt"] {
        fs::copy(tiny.join(name), root.join(name)).unwrap();
    }
    fs::copy(tiny.join("images/tiny.png"), root.join("images/tiny.png")).unwrap();
    if with_depth {
        fs::create_dir_all(root.join("depths")).unwrap();
        fs::copy(geometry_fixture_depth(), root.join("depths/tiny.png")).unwrap();
    }
    if with_normal {
        fs::create_dir_all(root.join("normals")).unwrap();
        fs::copy(geometry_fixture_normal(), root.join("normals/tiny.png")).unwrap();
    }
    let parsed = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
    let prepared = PreparedDataset::prepare(parsed, &CancelToken::new()).unwrap();
    (prepared, temp)
}

fn geometry_owner_config() -> TrainConfig {
    let mut config = owner_config();
    config.use_ppisp = true;
    config.use_bilateral_grid = true;
    config.use_bilateral_grid_for_geometry = true;
    config.use_adagrad_bilagrid_optim = true;
    config.bilagrid_shape_geometry = [8, 8, 4];
    config.bilagrid_tv_loss_weight_geometry = 10.0;
    config.num_loss_scales = 0;
    config.warp_to_pinhole = false;
    config.warp_spherical_to_pinhole = false;
    config.image_color_gamut = "Rec.709".into();
    config.image_color_is_linear = Some(false);
    config.splat_color_gamut = "Rec.709".into();
    config.splat_color_is_linear = Some(false);
    config.exif_orientation = "none".into();
    config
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
        use_ppisp: false,
        use_bilateral_grid: false,
        use_bilateral_grid_for_geometry: false,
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
fn try_new_rejects_unadmitted_budget_before_owner_allocation() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = owner_config();
    let plan = plan_for(&prepared, config.clone());
    let budgets = NativeModelOwnerBudgets {
        max_host_bytes: 127,
        ..Default::default()
    };
    let result = NativeTrainingWorker::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        budgets,
        1,
        &cancel,
    );
    let error = match result {
        Ok(_) => panic!("unadmitted budget must reject before owner allocation"),
        Err(error) => error,
    };
    assert_eq!(error.code(), ErrorCode::AllocationFailed);
    assert!(error.message().contains("prepared input"));
}

#[test]
fn fused_config_constructs_without_rewriting_effective_flag() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let mut config = owner_config();
    config.use_fused_proj_bwd_optim = true;
    let plan = plan_for(&prepared, config.clone());
    config.primitive = plan.resolved.primitive.clone();
    let worker = NativeTrainingWorker::try_new(
        plan,
        config.clone(),
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets::default(),
        1,
        &cancel,
    )
    .expect("FT6 admits fused=true");
    assert!(config.use_fused_proj_bwd_optim);
    assert_eq!(worker.committed_steps(), 0);
}

#[test]
fn default_rgb_appearance_cpu_step_commits() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let mut config = owner_config();
    config.use_ppisp = true;
    config.use_bilateral_grid = true;
    config.depth_supervision_weight = 0.0;
    config.normal_supervision_weight = 0.0;
    let plan = plan_for(&prepared, config.clone());
    preflight_native_training_worker(
        &plan,
        &prepared,
        &config,
        &NativeModelOwnerBudgets::default(),
        1,
        &cancel,
    )
    .unwrap();
    let mut worker = NativeTrainingWorker::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets::default(),
        1,
        &cancel,
    )
    .unwrap();
    worker
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap();
    assert_eq!(worker.committed_steps(), 1);
    assert!(worker.owner().appearance().is_some());
}

#[test]
fn depth_geometry_grid_cpu_step_commits_and_updates() {
    let cancel = CancelToken::new();
    let (prepared, _tmp) = prepared_tiny_with_aux(true, false);
    let mut config = geometry_owner_config();
    config.load_depths = true;
    config.load_normals = true;
    config.depth_supervision_weight = 0.1;
    config.normal_supervision_weight = 0.0;
    config.bilagrid_adagrad_depth_lr = 0.04;
    config.input_depth_is_ray_depth = Some(false);
    let plan = plan_for(&prepared, config.clone());
    preflight_native_training_worker(
        &plan,
        &prepared,
        &config,
        &NativeModelOwnerBudgets::default(),
        4,
        &cancel,
    )
    .unwrap();
    let mut worker = NativeTrainingWorker::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets::default(),
        4,
        &cancel,
    )
    .unwrap();
    assert!(worker.owner().depth_geometry().is_some());
    assert!(worker.owner().depth_geometry().unwrap().grid_enabled());
    worker
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap();
    assert_eq!(worker.committed_steps(), 1);
    {
        let depth = worker.owner().depth_geometry().unwrap();
        // C++ first step: supervision_warmup keeps weight 0 → grid/accum stay zero;
        // scalar still latches inverse-median of ray-converted GT.
        assert!(depth.grid().iter().all(|&v| v == 0.0));
        assert!(depth.grid_accum().iter().all(|&v| v == 0.0));
        let expected_scalar = f32::from_bits(0x3b987ca2);
        assert!(
            depth
                .scalars()
                .iter()
                .any(|s| (*s - expected_scalar).abs() < 1e-6),
            "depth scalars should latch C++ inverse-median; got {:?}",
            depth.scalars()
        );
    }
    for _ in 0..3 {
        worker
            .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
            .unwrap();
    }
    assert_eq!(worker.committed_steps(), 4);
    let depth = worker.owner().depth_geometry().unwrap();
    assert_eq!(depth.grid().len(), 512);
    assert_eq!(depth.grid().len(), depth.grid_accum().len());
    assert!(depth.grid().iter().all(|v| v.is_finite()));
}

#[test]
fn normal_geometry_grid_on_and_off_cpu_steps() {
    let cancel = CancelToken::new();
    for grid_on in [true, false] {
        let (prepared, _tmp) = prepared_tiny_with_aux(false, true);
        let mut config = geometry_owner_config();
        config.load_normals = true;
        config.normal_supervision_weight = 0.01;
        config.median_normal_supervision_weight = 0.0;
        config.use_bilateral_grid_for_geometry = grid_on;
        config.bilagrid_adagrad_normal_lr = 0.01;
        let plan = plan_for(&prepared, config.clone());
        preflight_native_training_worker(
            &plan,
            &prepared,
            &config,
            &NativeModelOwnerBudgets::default(),
            4,
            &cancel,
        )
        .unwrap();
        let mut worker = NativeTrainingWorker::try_new(
            plan,
            config,
            prepared,
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            NativeModelOwnerBudgets::default(),
            4,
            &cancel,
        )
        .unwrap();
        assert!(worker.owner().normal_geometry().is_some());
        assert_eq!(
            worker.owner().normal_geometry().unwrap().grid_enabled(),
            grid_on
        );
        for _ in 0..4 {
            worker
                .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
                .unwrap();
        }
        assert_eq!(worker.committed_steps(), 4);
        let normal = worker.owner().normal_geometry().unwrap();
        if grid_on {
            assert_eq!(normal.grid().len(), 768);
            assert_eq!(normal.grid().len(), normal.grid_accum().len());
            assert!(normal.grid().iter().all(|v| v.is_finite()));
        } else {
            assert!(normal.grid().is_empty());
        }
    }
}

#[test]
fn depth_and_normal_geometry_together_cpu_steps() {
    let cancel = CancelToken::new();
    let (prepared, _tmp) = prepared_tiny_with_aux(true, true);
    let mut config = geometry_owner_config();
    config.load_depths = true;
    config.load_normals = true;
    config.depth_supervision_weight = 0.1;
    config.normal_supervision_weight = 0.01;
    config.bilagrid_adagrad_depth_lr = 0.04;
    config.bilagrid_adagrad_normal_lr = 0.01;
    config.input_depth_is_ray_depth = Some(false);
    let plan = plan_for(&prepared, config.clone());
    preflight_native_training_worker(
        &plan,
        &prepared,
        &config,
        &NativeModelOwnerBudgets::default(),
        4,
        &cancel,
    )
    .unwrap();
    let mut worker = NativeTrainingWorker::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets::default(),
        4,
        &cancel,
    )
    .unwrap();
    assert!(worker.owner().depth_geometry().is_some());
    assert!(worker.owner().normal_geometry().is_some());
    for _ in 0..4 {
        worker
            .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
            .unwrap();
    }
    assert_eq!(worker.committed_steps(), 4);
    assert_eq!(worker.owner().depth_geometry().unwrap().grid().len(), 512);
    assert_eq!(worker.owner().normal_geometry().unwrap().grid().len(), 768);
}

#[test]
fn missing_normal_sidecar_stays_inert_with_default_weight() {
    let cancel = CancelToken::new();
    let (prepared, _tmp) = prepared_tiny_with_aux(false, false);
    let mut config = geometry_owner_config();
    config.load_normals = true;
    config.normal_supervision_weight = 0.01;
    let plan = plan_for(&prepared, config.clone());
    let worker = NativeTrainingWorker::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets::default(),
        1,
        &cancel,
    )
    .unwrap();
    assert!(worker.owner().normal_geometry().is_none());
}
