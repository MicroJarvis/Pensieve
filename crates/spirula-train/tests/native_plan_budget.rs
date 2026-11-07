//! Schema-6 native initialization budget consistency (P5-F02 / S01.3 partial).
//!
//! Default SH0/f64 step accounting remains the host_peak owner. Native init
//! peak/retained are signed separately and must match admit_native_production_layout
//! exactly for the same config/prepared dataset. Mutually exclusive paths are
//! not summed.
use std::path::PathBuf;

use spirula_core::{CancelReason, CancelToken, ColorBasis, ErrorCode, TrainConfig};
use spirula_io::{ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeInitPlanFacts, PlanBudget,
    REFERENCE_MODEL_CONTRACT, ReferenceModelLayout, SeedLayout, TRAIN_PLAN_MEMORY_CONTRACT,
    TRAIN_PLAN_SCHEMA_VERSION, TrainPlan, TrainPlanRequest, admit_native_production_layout,
    native_production_initialize, resolve_train_plan,
};

fn dataset() -> spirula_io::ParsedDataset {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap()
}

fn base_config() -> TrainConfig {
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

fn summary_for(prepared: &PreparedDataset, point_count: Option<u64>) -> DatasetSummary {
    let dataset = prepared.dataset();
    DatasetSummary {
        dataset_id: prepared.identity().digest.clone(),
        train_images: dataset.split.train.len() as u64,
        eval_images: dataset.split.eval.len() as u64,
        validation_images: dataset.split.validation.len() as u64,
        point_count: point_count.unwrap_or(dataset.points.num() as u64),
        max_width: dataset.frames.iter().map(|f| f.width).max().unwrap(),
        max_height: dataset.frames.iter().map(|f| f.height).max().unwrap(),
    }
}

fn plan_for(prepared: &PreparedDataset, config: TrainConfig) -> TrainPlan {
    resolve_train_plan(&TrainPlanRequest::new(
        config,
        summary_for(prepared, None),
        Some(GpuCapabilitySnapshot::host_test()),
    ))
    .unwrap()
}

#[test]
fn schema6_signs_native_init_facts_matching_owner_layout() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let source = prepared.dataset().points.num();
    for (sh, sb, preallocate, min_init, cap) in [
        (2, 0, true, 0.0_f32, 32_i32),
        (0, 4, true, 0.0, 32),
        (1, 0, false, 0.0, 32),
        (1, 0, true, 0.5, 32),
        (1, 0, true, 0.0, 2),
    ] {
        let config = TrainConfig {
            sh_degree: sh,
            sb_lobes: sb,
            preallocate_splat_tensors: preallocate,
            min_init_fraction: min_init,
            cap_max: cap,
            ..base_config()
        };
        let plan = plan_for(&prepared, config.clone());
        assert_eq!(plan.schema_version, TRAIN_PLAN_SCHEMA_VERSION);
        assert_eq!(plan.memory_contract(), Some(TRAIN_PLAN_MEMORY_CONTRACT));
        let facts = plan.native_init_facts().expect("schema 6 native_init");
        let layout = ReferenceModelLayout::for_points(source, &config).unwrap();
        assert!(facts.matches_layout(layout));
        let admitted =
            admit_native_production_layout(&plan, &config, &prepared, u64::MAX, &cancel).unwrap();
        assert!(facts.matches_layout(admitted));
        assert_eq!(
            facts.initialization_peak_bytes,
            admitted.initialization_peak_bytes()
        );
        assert_eq!(
            facts.retained_payload_bytes,
            admitted.storage_payload_bytes()
        );
        let memory = plan.memory_breakdown().unwrap();
        assert_eq!(
            memory.native_initialization_peak_bytes,
            facts.initialization_peak_bytes
        );
        assert_eq!(
            memory.native_retained_payload_bytes,
            facts.retained_payload_bytes
        );
        // Default worker host_peak stays the SH0/f64 step peak; not replaced by native.
        assert_ne!(
            memory.host_peak_bytes, 0,
            "legacy step host peak must remain billed"
        );
        assert!(
            memory.host_peak_bytes != memory.native_initialization_peak_bytes
                || memory.model_parameter_bytes
                    == source as u64 * std::mem::size_of::<spirula_train::TrainableSplat>() as u64,
            "host_peak is independent of native peak (equal only by coincidence)"
        );
        let init =
            native_production_initialize(&plan, &config, &prepared, u64::MAX, &cancel).unwrap();
        assert_eq!(init.identity().model_contract(), REFERENCE_MODEL_CONTRACT);
        assert_eq!(
            init.initialization_peak_bytes(),
            facts.initialization_peak_bytes
        );
        assert!(init.retained_host_bytes() >= facts.retained_payload_bytes);
        eprintln!(
            "native plan budget sh={sh} sb={sb} prealloc={preallocate} min_init={min_init} cap={cap} peak={} retained={} host_peak={}",
            facts.initialization_peak_bytes, facts.retained_payload_bytes, memory.host_peak_bytes
        );
    }
}

#[test]
fn equal_coefficient_bases_keep_distinct_plan_identity() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let sh2 = TrainConfig {
        sh_degree: 2,
        sb_lobes: 0,
        ..base_config()
    };
    let sb4 = TrainConfig {
        sh_degree: 0,
        sb_lobes: 4,
        ..base_config()
    };
    assert_eq!(
        ColorBasis::try_new(2, 0).unwrap().row_cells(),
        ColorBasis::try_new(0, 4).unwrap().row_cells()
    );
    let a = plan_for(&prepared, sh2.clone());
    let b = plan_for(&prepared, sb4.clone());
    let fa = a.native_init_facts().unwrap();
    let fb = b.native_init_facts().unwrap();
    assert_eq!(fa.retained_payload_bytes, fb.retained_payload_bytes);
    assert_eq!(fa.initialization_peak_bytes, fb.initialization_peak_bytes);
    assert_ne!(fa.sh_degree, fb.sh_degree);
    assert_ne!(fa.sb_lobes, fb.sb_lobes);
    assert_ne!(a.digest, b.digest);
    let layout_a = admit_native_production_layout(&a, &sh2, &prepared, u64::MAX, &cancel).unwrap();
    let layout_b = admit_native_production_layout(&b, &sb4, &prepared, u64::MAX, &cancel).unwrap();
    assert_ne!(layout_a.basis(), layout_b.basis());
}

#[test]
fn exact_native_budget_boundary_and_insufficient_reject_before_publish() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    // Large but lightweight preallocate cap so native init peak exceeds the
    // tiny-colmap legacy step host_peak unconditionally (cap=32 never reaches it).
    let config = TrainConfig {
        sh_degree: 0,
        sb_lobes: 0,
        cap_max: 45_000,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: true,
        ..base_config()
    };
    let layout = SeedLayout::for_points(prepared.dataset().points.num(), &config).unwrap();
    let facts = NativeInitPlanFacts::for_dataset(&summary_for(&prepared, None), &config).unwrap();
    assert_eq!(
        facts.initialization_peak_bytes,
        layout.host_peak_bound_bytes
    );
    assert_eq!(facts.retained_payload_bytes, layout.retained_payload_bytes);

    let mut request = TrainPlanRequest::new(
        config.clone(),
        summary_for(&prepared, None),
        Some(GpuCapabilitySnapshot::host_test()),
    );
    let baseline = resolve_train_plan(&request).unwrap();
    let step_peak = baseline.memory_breakdown().unwrap().host_peak_bytes;
    let native_peak = facts.initialization_peak_bytes;
    assert!(
        native_peak > step_peak,
        "fixture must keep native_peak ({native_peak}) > step_peak ({step_peak})"
    );

    let device = baseline
        .budget
        .device_bytes
        .max(baseline.required_device_bytes);

    // Plan budget covers only the legacy step: resolve admits; owner refuses
    // even when the caller allowance equals the signed native peak.
    request.budget = PlanBudget {
        host_bytes: step_peak,
        device_bytes: device,
    };
    let step_only = resolve_train_plan(&request).unwrap();
    assert_eq!(
        step_only
            .native_init_facts()
            .unwrap()
            .initialization_peak_bytes,
        native_peak
    );
    let err = admit_native_production_layout(&step_only, &config, &prepared, native_peak, &cancel)
        .expect_err("plan host budget below native peak");
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    assert!(
        err.message().contains("plan host budget") || format!("{err}").contains("plan host budget"),
        "must exercise owner plan-budget gate, got {err}"
    );

    // Plan budget one byte under the signed native peak still resolves (legacy
    // step fits) but owner rejects before publish.
    request.budget.host_bytes = native_peak - 1;
    assert!(native_peak > step_peak);
    let almost = resolve_train_plan(&request).unwrap();
    let err = admit_native_production_layout(&almost, &config, &prepared, native_peak, &cancel)
        .expect_err("plan peak-1");
    assert_eq!(err.code(), ErrorCode::AllocationFailed);

    // Exact plan host budget + exact caller allowance publishes; caller peak-1 refuses.
    request.budget.host_bytes = native_peak;
    let exact = resolve_train_plan(&request).unwrap();
    assert_eq!(
        exact.native_init_facts().unwrap().initialization_peak_bytes,
        native_peak
    );
    let err = admit_native_production_layout(&exact, &config, &prepared, native_peak - 1, &cancel)
        .expect_err("caller peak-1");
    assert_eq!(err.code(), ErrorCode::AllocationFailed);

    let ok =
        native_production_initialize(&exact, &config, &prepared, native_peak, &cancel).unwrap();
    assert_eq!(ok.initialization_peak_bytes(), native_peak);
    assert_eq!(ok.identity().capacity, 45_000);
}

#[test]
fn plan_config_dataset_mismatch_rejects_without_model() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = base_config();
    let plan = plan_for(&prepared, config.clone());

    let mut bad_count = TrainPlanRequest::new(
        config.clone(),
        summary_for(&prepared, Some(999)),
        Some(GpuCapabilitySnapshot::host_test()),
    );
    bad_count.budget = plan.budget.clone();
    // Resolving with wrong point_count still produces a plan; owner must reject.
    let mismatched = resolve_train_plan(&bad_count).unwrap();
    assert_ne!(
        mismatched.native_init_facts().unwrap().source_count,
        prepared.dataset().points.num() as u64
    );
    let err = admit_native_production_layout(&mismatched, &config, &prepared, u64::MAX, &cancel)
        .expect_err("point_count");
    assert_eq!(err.code(), ErrorCode::IntegrityMismatch);

    let mut caller = config.clone();
    caller.sh_degree = 0;
    caller.sb_lobes = 4;
    let err = native_production_initialize(&plan, &caller, &prepared, u64::MAX, &cancel)
        .expect_err("config mismatch");
    assert_eq!(err.code(), ErrorCode::IntegrityMismatch);

    let canceled = CancelToken::new();
    canceled.request(CancelReason::User);
    let err = native_production_initialize(&plan, &config, &prepared, u64::MAX, &canceled)
        .expect_err("cancel");
    assert_eq!(err.code(), ErrorCode::Canceled);

    let retry =
        native_production_initialize(&plan, &config, &prepared, u64::MAX, &CancelToken::new())
            .unwrap();
    assert_eq!(
        retry.initialization_peak_bytes(),
        plan.native_init_facts().unwrap().initialization_peak_bytes
    );
}

#[test]
fn legacy_step_model_bytes_still_use_trainable_splat_not_native_retained() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let source = prepared.dataset().points.num() as u64;
    let config = TrainConfig {
        sh_degree: 2,
        sb_lobes: 2,
        cap_max: 32,
        preallocate_splat_tensors: true,
        ..base_config()
    };
    let plan = plan_for(&prepared, config.clone());
    let memory = plan.memory_breakdown().unwrap();
    let facts = plan.native_init_facts().unwrap();
    assert_eq!(
        memory.model_parameter_bytes,
        source * std::mem::size_of::<spirula_train::TrainableSplat>() as u64
    );
    assert!(
        facts.retained_payload_bytes > memory.model_parameter_bytes || facts.capacity > source,
        "higher-color/preallocate native retained must not replace legacy model_parameter_bytes"
    );
    assert_eq!(
        memory.native_retained_payload_bytes,
        facts.retained_payload_bytes
    );
    assert_ne!(
        memory.native_retained_payload_bytes,
        memory.model_parameter_bytes
    );
}
