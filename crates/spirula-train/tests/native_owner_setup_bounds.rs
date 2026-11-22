//! Focused setup-admission tests against the real [`NativeModelOwnerStep::try_new`] consumer.
use std::path::PathBuf;

use spirula_core::{CancelReason, CancelToken, ErrorCode, TrainConfig};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
    NativeModelOwnerBudgets, NativeModelOwnerStep, NativeOwnerSetupBounds, TrainPlanRequest,
    native_owner_plan_config_payload_bytes, native_owner_plan_integrity_scratch_bytes,
    resolve_train_plan,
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
        // Setup composition tests cover prepared/plan/model peaks without appearance staging.
        use_ppisp: false,
        use_bilateral_grid: false,
        use_bilateral_grid_for_geometry: false,
        depth_supervision_weight: 0.0,
        normal_supervision_weight: 0.0,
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

fn setup_for(
    prepared: &PreparedDataset,
    plan: &spirula_train::TrainPlan,
    config: &TrainConfig,
) -> NativeOwnerSetupBounds {
    let cancel = CancelToken::new();
    let count = prepared.dataset().split.train.len();
    let input = prepared.retained_owned_payload_bytes(&cancel).unwrap();
    let digest = prepared.identity().digest.clone();
    let meta = native_owner_plan_config_payload_bytes(plan, config, &digest, &cancel).unwrap();
    NativeOwnerSetupBounds::for_points(
        prepared.dataset().points.num(),
        config,
        count,
        1,
        NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
    )
    .unwrap()
    .with_prepared_input(input)
    .unwrap()
    .with_plan_config_bytes(meta)
    .unwrap()
}

fn startup_budget(
    prepared: &PreparedDataset,
    plan: &spirula_train::TrainPlan,
    config: &TrainConfig,
) -> u64 {
    let setup = setup_for(prepared, plan, config);
    setup.setup_peak_bytes.max(
        setup.prepared_input_bytes
            + setup.plan_config_bytes
            + native_owner_plan_integrity_scratch_bytes(plan, &CancelToken::new()).unwrap(),
    )
}

#[test]
fn try_new_admits_exact_startup_peak() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = owner_config();
    let plan = plan_for(&prepared, config.clone());
    let setup = setup_for(&prepared, &plan, &config);
    setup.admit(setup.setup_peak_bytes).unwrap();
    let host = startup_budget(&prepared, &plan, &config);
    let owner = NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets {
            max_host_bytes: host,
            max_gpu_bytes: 64 << 20,
        },
        &cancel,
    )
    .expect("exact setup peak must admit construction");
    assert_eq!(owner.model().layout().capacity(), setup.allocated_capacity);
    assert!(owner.model().retained_host_bytes() <= setup.model_retained_bytes);
    assert_eq!(owner.plan_config_bytes(), setup.plan_config_bytes);
}

#[test]
fn setup_and_integrity_reject_at_their_own_boundaries() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = owner_config();
    let plan = plan_for(&prepared, config.clone());
    let setup = setup_for(&prepared, &plan, &config);
    assert!(setup.prepared_input_bytes > 0);
    assert!(setup.plan_config_bytes > 0);
    let err = setup.admit(setup.setup_peak_bytes - 1).unwrap_err();
    let msg = err.message();
    assert!(msg.contains("prepared_input="), "{msg}");
    assert!(msg.contains("plan_config="), "{msg}");
    assert!(msg.contains("init_peak="), "{msg}");
    assert!(msg.contains("model_retained="), "{msg}");
    assert!(msg.contains("optimizer="), "{msg}");
    assert!(msg.contains("lifecycle_retained="), "{msg}");
    assert!(msg.contains("sampler_peak="), "{msg}");
    assert!(msg.contains("trace_sink="), "{msg}");
    let host = startup_budget(&prepared, &plan, &config);
    assert!(host > setup.setup_peak_bytes);
    let err = match NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets {
            max_host_bytes: host - 1,
            max_gpu_bytes: 64 << 20,
        },
        &cancel,
    ) {
        Ok(_) => panic!("peak-1 must reject before/without completing setup"),
        Err(e) => e,
    };
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    assert_eq!(
        err.context_value(spirula_core::ContextKey::Field),
        Some("plan_transient_bytes")
    );
    assert!(
        err.message().contains("plan integrity scratch"),
        "{}",
        err.message()
    );
}

#[test]
fn retained_prepared_and_plan_config_match_setup_composition() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let input = prepared.retained_owned_payload_bytes(&cancel).unwrap();
    let config = owner_config();
    let plan = plan_for(&prepared, config.clone());
    let setup = setup_for(&prepared, &plan, &config);
    let host = startup_budget(&prepared, &plan, &config);
    assert_eq!(setup.prepared_input_bytes, input);
    assert_eq!(
        setup.setup_peak_bytes,
        input
            + setup.plan_config_bytes
            + setup
                .model_initialization_peak_bytes
                .max(setup.simultaneous_retained_bytes - input - setup.plan_config_bytes)
    );
    let owner = NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets {
            max_host_bytes: host,
            max_gpu_bytes: 64 << 20,
        },
        &cancel,
    )
    .unwrap();
    assert_eq!(owner.prepared_input_bytes(), input);
    assert_eq!(owner.plan_config_bytes(), setup.plan_config_bytes);
}

fn inflate_plan_config_capacity(
    mut plan: spirula_train::TrainPlan,
    extra: usize,
) -> spirula_train::TrainPlan {
    let before = plan.config.capacity();
    plan.config.reserve(before.saturating_add(extra));
    assert!(plan.config.capacity() > before + (extra / 2));
    plan
}

#[test]
fn oversized_plan_config_metadata_rejects_without_mutating_retry() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = owner_config();
    let plain_plan = plan_for(&prepared, config.clone());
    let plain_setup = setup_for(&prepared, &plain_plan, &config);
    let host_without_inflated_meta = startup_budget(&prepared, &plain_plan, &config);
    let extra = 8 << 20;
    let inflated_plan = inflate_plan_config_capacity(plain_plan, extra);
    let inflated_cap = inflated_plan.config.capacity();
    let inflated_setup = setup_for(&prepared, &inflated_plan, &config);
    assert!(inflated_setup.plan_config_bytes > plain_setup.plan_config_bytes + (4 << 20));
    assert_eq!(
        inflated_setup.setup_peak_bytes - inflated_setup.plan_config_bytes,
        plain_setup.setup_peak_bytes - plain_setup.plan_config_bytes
    );
    NativeModelOwnerStep::try_new(
        plan_for(&prepared, config.clone()),
        config.clone(),
        prepared.clone(),
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets {
            max_host_bytes: host_without_inflated_meta,
            max_gpu_bytes: 64 << 20,
        },
        &cancel,
    )
    .expect("budget without inflated metadata must admit a plain plan");
    let err = match NativeModelOwnerStep::try_new(
        inflated_plan,
        config.clone(),
        prepared.clone(),
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets {
            max_host_bytes: host_without_inflated_meta,
            max_gpu_bytes: 64 << 20,
        },
        &cancel,
    ) {
        Ok(_) => panic!("inflated plan/config metadata must reject"),
        Err(e) => e,
    };
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    assert!(
        err.message().contains("plan_config=") || err.message().contains("plan/config"),
        "{}",
        err.message()
    );
    let retry_plan = inflate_plan_config_capacity(plan_for(&prepared, config.clone()), extra);
    let retry_host = startup_budget(&prepared, &retry_plan, &config);
    assert_eq!(retry_plan.config.capacity(), inflated_cap);
    let _owner = NativeModelOwnerStep::try_new(
        retry_plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets {
            max_host_bytes: retry_host,
            max_gpu_bytes: 64 << 20,
        },
        &cancel,
    )
    .expect("retry with exact inflated peak must admit");
}

#[test]
fn try_new_large_cap_rejects_without_huge_allocation() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let mut config = owner_config();
    config.cap_max = 2_000_000;
    config.preallocate_splat_tensors = true;
    let plan = plan_for(&prepared, config.clone());
    let err = match NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets {
            max_host_bytes: 8 << 20,
            max_gpu_bytes: 8 << 20,
        },
        &cancel,
    ) {
        Ok(_) => panic!("huge preallocate must fail at setup admission"),
        Err(e) => e,
    };
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    assert!(err.message().contains("setup peak"), "{}", err.message());
}

#[test]
fn try_new_cancel_before_setup_allocations() {
    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    let prepared = PreparedDataset::prepare(dataset(), &CancelToken::new()).unwrap();
    let config = owner_config();
    let plan = plan_for(&prepared, config.clone());
    let err = match NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets {
            max_host_bytes: 64 << 20,
            max_gpu_bytes: 64 << 20,
        },
        &cancel,
    ) {
        Ok(_) => panic!("canceled token must reject try_new"),
        Err(e) => e,
    };
    assert_eq!(err.code(), ErrorCode::Canceled);
}

#[test]
fn sh_and_source_vs_capacity_change_setup_peak() {
    let prepared = PreparedDataset::prepare(dataset(), &CancelToken::new()).unwrap();
    let mut cfg = owner_config();
    let plan = plan_for(&prepared, cfg.clone());
    let sh1 = setup_for(&prepared, &plan, &cfg);
    cfg.sh_degree = 3;
    let plan3 = plan_for(&prepared, cfg.clone());
    let sh3 = setup_for(&prepared, &plan3, &cfg);
    assert!(sh3.setup_peak_bytes > sh1.setup_peak_bytes);
    assert!(sh3.color_row_floats > sh1.color_row_floats);
    assert_eq!(sh1.source_count, prepared.dataset().points.num());
    assert_eq!(sh1.allocated_capacity, cfg.cap_max as usize);
    assert!(sh1.initialized_count <= sh1.allocated_capacity);
}
