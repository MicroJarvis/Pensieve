//! S03 production/native initialization consumer gates.
use std::path::PathBuf;

use spirula_core::{CancelReason, CancelToken, ColorBasis, ErrorCode, TrainConfig};
use spirula_io::{ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NATIVE_PRODUCTION_INIT_CONTRACT,
    NativeModelOwnerBudgets, NativeModelOwnerStep, REFERENCE_MODEL_CONTRACT, SeedLayout,
    TrainPlanRequest, admit_native_production_layout, native_production_initialize,
    resolve_train_plan,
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

fn plan_for(
    prepared: &PreparedDataset,
    config: TrainConfig,
    point_count: Option<u64>,
) -> spirula_train::TrainPlan {
    let dataset = prepared.dataset();
    let request = TrainPlanRequest::new(
        config,
        DatasetSummary {
            dataset_id: prepared.identity().digest.clone(),
            train_images: dataset.split.train.len() as u64,
            eval_images: dataset.split.eval.len() as u64,
            validation_images: dataset.split.validation.len() as u64,
            point_count: point_count.unwrap_or(dataset.points.num() as u64),
            max_width: dataset.frames.iter().map(|f| f.width).max().unwrap(),
            max_height: dataset.frames.iter().map(|f| f.height).max().unwrap(),
        },
        Some(GpuCapabilitySnapshot::host_test()),
    );
    resolve_train_plan(&request).unwrap()
}

fn assert_inactive_zero(model: &spirula_train::ReferenceSplatModel) {
    let layout = model.layout();
    let t = model.tensors();
    let row = layout.basis().row_floats();
    for i in layout.count()..layout.capacity() {
        assert!(
            t.means[i]
                .iter()
                .chain(&t.quats_wxyz[i])
                .all(|v| v.to_bits() == 0)
                && t.scales_log[i].iter().all(|v| v.to_bits() == 0)
                && t.opacities_logit[i].to_bits() == 0
                && t.features_dc[i].iter().all(|v| v.to_bits() == 0)
                && t.features_sh[i * row..(i + 1) * row]
                    .iter()
                    .all(|v| v.to_bits() == 0),
            "inactive row {i} must be positive-zero"
        );
    }
}

#[test]
fn contract_and_equal_k_bases_stay_distinct() {
    assert_eq!(NATIVE_PRODUCTION_INIT_CONTRACT, "native-production-init-v1");
    let sh2 = ColorBasis::try_new(2, 0).unwrap();
    let sb4 = ColorBasis::try_new(0, 4).unwrap();
    assert_eq!(sh2.row_cells(), sb4.row_cells());
    assert_ne!(sh2, sb4);
    let cfg_a = TrainConfig {
        sh_degree: 2,
        sb_lobes: 0,
        cap_max: 8,
        ..base_config()
    };
    let cfg_b = TrainConfig {
        sh_degree: 0,
        sb_lobes: 4,
        cap_max: 8,
        ..base_config()
    };
    let a = SeedLayout::for_points(4, &cfg_a).unwrap();
    let b = SeedLayout::for_points(4, &cfg_b).unwrap();
    assert_eq!(a.color_coefficients, b.color_coefficients);
    assert_ne!(a.color_basis, b.color_basis);
}

#[test]
fn normal_source_below_cap_preallocate_preserves_higher_color_stride() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let source = prepared.dataset().points.num();
    assert!(
        source < 32,
        "tiny-colmap source must be below cap for this case"
    );
    let config = TrainConfig {
        sh_degree: 2,
        sb_lobes: 2,
        cap_max: 32,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: true,
        ..base_config()
    };
    let plan = plan_for(&prepared, config.clone(), None);
    let init = native_production_initialize(&plan, &config, &prepared, u64::MAX, &cancel).unwrap();
    let id = init.identity();
    assert_eq!(id.model_contract(), REFERENCE_MODEL_CONTRACT);
    assert_eq!(id.source_count, source);
    assert_eq!(id.count, source);
    assert_eq!(id.capacity, 32);
    assert_eq!(id.color_basis, ColorBasis::try_new(2, 2).unwrap());
    let model = init.model();
    let row = model.layout().basis().row_floats();
    assert!(row > 0, "higher SH/SB must be addressable");
    assert_eq!(model.tensors().features_sh.len(), 32 * row);
    // Active higher-color may be zero-initialized; stride and inactive zeros matter.
    assert_inactive_zero(model);
    eprintln!(
        "normal init source={source} count={} capacity={} row_floats={row} retained={}",
        id.count,
        id.capacity,
        init.retained_host_bytes()
    );
}

#[test]
fn source_above_cap_truncates_effective_count() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let source = prepared.dataset().points.num();
    assert!(source > 2);
    let config = TrainConfig {
        cap_max: 2,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: true,
        sh_degree: 1,
        sb_lobes: 0,
        ..base_config()
    };
    let plan = plan_for(&prepared, config.clone(), None);
    let layout =
        admit_native_production_layout(&plan, &config, &prepared, u64::MAX, &cancel).unwrap();
    assert_eq!(layout.source_count(), source);
    assert_eq!(layout.count(), 2);
    assert_eq!(layout.capacity(), 2);
    let init = native_production_initialize(&plan, &config, &prepared, u64::MAX, &cancel).unwrap();
    assert_eq!(init.identity().count, 2);
    assert_eq!(init.identity().capacity, 2);
    assert_inactive_zero(init.model());
}

#[test]
fn preallocate_false_capacity_equals_count() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let source = prepared.dataset().points.num();
    let config = TrainConfig {
        cap_max: 32,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: false,
        ..base_config()
    };
    let plan = plan_for(&prepared, config.clone(), None);
    let init = native_production_initialize(&plan, &config, &prepared, u64::MAX, &cancel).unwrap();
    assert_eq!(init.identity().count, source);
    assert_eq!(init.identity().capacity, source);
    assert_eq!(
        init.model().tensors().means.len(),
        source,
        "no inactive capacity when preallocate=false"
    );
}

#[test]
fn min_init_expands_count_when_source_below_floor() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let source = prepared.dataset().points.num();
    let config = TrainConfig {
        cap_max: 32,
        // floor = trunc(0.5*32)=16 > source(4)
        min_init_fraction: 0.5,
        preallocate_splat_tensors: true,
        ..base_config()
    };
    let plan = plan_for(&prepared, config.clone(), None);
    let init = native_production_initialize(&plan, &config, &prepared, u64::MAX, &cancel).unwrap();
    assert_eq!(init.identity().source_count, source);
    assert_eq!(init.identity().count, 16);
    assert_eq!(init.identity().capacity, 32);
    assert_eq!(init.identity().distinct_count, source.min(16));
}

#[test]
fn plan_point_count_mismatch_rejects_before_publish() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = base_config();
    let bad_plan = plan_for(&prepared, config.clone(), Some(999));
    let err = admit_native_production_layout(&bad_plan, &config, &prepared, u64::MAX, &cancel)
        .expect_err("point_count mismatch");
    assert_eq!(err.code(), ErrorCode::IntegrityMismatch);
    assert!(err.message().contains("point_count") || format!("{err}").contains("point_count"));
}

#[test]
fn equal_k_basis_config_mismatch_rejects() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let plan_cfg = TrainConfig {
        sh_degree: 2,
        sb_lobes: 0,
        ..base_config()
    };
    let plan = plan_for(&prepared, plan_cfg.clone(), None);
    let mut caller = plan_cfg;
    caller.sh_degree = 0;
    caller.sb_lobes = 4;
    assert_eq!(
        ColorBasis::try_new(2, 0).unwrap().row_cells(),
        ColorBasis::try_new(0, 4).unwrap().row_cells()
    );
    let err = native_production_initialize(&plan, &caller, &prepared, u64::MAX, &cancel)
        .expect_err("SH/SB identity mismatch");
    assert_eq!(err.code(), ErrorCode::IntegrityMismatch);
}

#[test]
fn cancel_and_budget_fail_leave_no_model_then_retry() {
    let prepared = PreparedDataset::prepare(dataset(), &CancelToken::new()).unwrap();
    let config = base_config();
    let plan = plan_for(&prepared, config.clone(), None);
    let layout = SeedLayout::for_points(prepared.dataset().points.num(), &config).unwrap();

    let canceled = CancelToken::new();
    canceled.request(CancelReason::User);
    let err = native_production_initialize(&plan, &config, &prepared, u64::MAX, &canceled)
        .expect_err("canceled");
    assert_eq!(err.code(), ErrorCode::Canceled);

    let err = admit_native_production_layout(&plan, &config, &prepared, 1, &CancelToken::new())
        .expect_err("budget");
    assert_eq!(err.code(), ErrorCode::AllocationFailed);

    let err = admit_native_production_layout(
        &plan,
        &config,
        &prepared,
        layout.host_peak_bound_bytes.saturating_sub(1).max(1),
        &CancelToken::new(),
    )
    .expect_err("exact peak-1");
    assert_eq!(err.code(), ErrorCode::AllocationFailed);

    let ok = native_production_initialize(
        &plan,
        &config,
        &prepared,
        layout.host_peak_bound_bytes,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(ok.identity().capacity, 32);
    assert_eq!(ok.initialization_peak_bytes(), layout.host_peak_bound_bytes);
}

#[test]
fn owner_step_consumes_production_init_layout_facts() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = base_config();
    let plan = plan_for(&prepared, config.clone(), None);
    let expected =
        admit_native_production_layout(&plan, &config, &prepared, 64 << 20, &cancel).unwrap();
    let owner = NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        spirula_io::BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets {
            max_host_bytes: 64 << 20,
            max_gpu_bytes: 64 << 20,
        },
        &cancel,
    )
    .unwrap();
    let layout = owner.model().layout();
    assert_eq!(layout.source_count(), expected.source_count());
    assert_eq!(layout.count(), expected.count());
    assert_eq!(layout.capacity(), expected.capacity());
    assert_eq!(layout.basis(), expected.basis());
    assert_eq!(
        owner.model().tensors().features_sh.len(),
        layout.capacity() * layout.basis().row_floats()
    );
    assert_inactive_zero(owner.model());
}
