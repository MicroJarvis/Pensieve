//! FT2: native model owner consumes production init tensors matching C++ oracle.
use std::path::PathBuf;

use nalgebra::Vector3;
use spirula_core::{CancelToken, ContextKey, ErrorCode, TrainConfig};
use spirula_io::colmap::{ColmapPoint3D, ColmapPoints3D};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeModelOwnerBudgets, NativeModelOwnerStep,
    TrainPlanRequest, resolve_train_plan,
};

fn tiny_colmap_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap")
}

fn seed_points(case: &serde_json::Value) -> ColmapPoints3D {
    let xyz = case["xyz"].as_array().unwrap();
    let rgb = case["rgb"].as_array().unwrap();
    ColmapPoints3D {
        points: (0..xyz.len() / 3)
            .map(|index| ColmapPoint3D {
                point3d_id: index as u64,
                xyz: std::array::from_fn(|axis| xyz[3 * index + axis].as_f64().unwrap()),
                rgb: std::array::from_fn(|channel| {
                    rgb[3 * index + channel].as_u64().unwrap() as u8
                }),
                error: 0.0,
                track: vec![],
            })
            .collect(),
    }
}

fn owner_config(case: &serde_json::Value) -> TrainConfig {
    let init = &case["config"];
    TrainConfig {
        num_iterations: 4,
        max_steps: Some(4),
        quantization_level: 0,
        use_fused_proj_bwd_optim: false,
        use_per_splat_bias_correction: true,
        split_batch: false,
        progressive_resolution: false,
        progressive_splat_budget: true,
        cap_max: init["cap_max"].as_i64().unwrap() as i32,
        min_init_fraction: init["min_init_fraction"].as_f64().unwrap() as f32,
        preallocate_splat_tensors: init["preallocate_splat_tensors"].as_bool().unwrap(),
        sh_degree: init["sh_degree"].as_i64().unwrap() as i32,
        sb_lobes: init["sb_lobes"].as_i64().unwrap() as i32,
        scale_init: init["scale_init"].as_f64().map(|value| value as f32),
        opacity_init: init["opacity_init"].as_f64().map(|value| value as f32),
        ..Default::default()
    }
}

fn prepared_with_seed_case(
    case: &serde_json::Value,
    cancel: &CancelToken,
) -> Result<PreparedDataset, spirula_core::DomainError> {
    let mut parsed = load_colmap_dataset(&tiny_colmap_root(), &ColmapLoadConfig::default(), None)?;
    parsed.points = seed_points(case);
    PreparedDataset::prepare(parsed, cancel)
}

fn plan_for(
    prepared: &PreparedDataset,
    config: TrainConfig,
) -> Result<spirula_train::TrainPlan, spirula_core::DomainError> {
    let dataset = prepared.dataset();
    let request = TrainPlanRequest::new(
        config,
        DatasetSummary {
            dataset_id: prepared.identity().digest.clone(),
            train_images: dataset.split.train.len() as u64,
            eval_images: dataset.split.eval.len() as u64,
            validation_images: dataset.split.validation.len() as u64,
            point_count: dataset.points.num() as u64,
            max_width: dataset
                .frames
                .iter()
                .map(|frame| frame.width)
                .max()
                .unwrap(),
            max_height: dataset
                .frames
                .iter()
                .map(|frame| frame.height)
                .max()
                .unwrap(),
        },
        Some(GpuCapabilitySnapshot::host_test()),
    );
    resolve_train_plan(&request)
}

fn flatten_vec3(values: &[Vector3<f32>]) -> Vec<f32> {
    values
        .iter()
        .flat_map(|vector| vector.iter().copied())
        .collect()
}

#[test]
fn owner_initial_tensors_match_cpp_seed_oracle_and_rejects_empty_cloud() {
    let bundle = spirula_io::oracle_manifest::OracleBundle::open(
        &spirula_io::fixtures::default_fixture_root().join("oracle/seed-config-step-v1"),
        spirula_io::oracle_manifest::OracleBudget::default(),
    )
    .unwrap();
    let cancel = CancelToken::new();
    let budgets = NativeModelOwnerBudgets {
        max_host_bytes: 64 << 20,
        max_gpu_bytes: 64 << 20,
    };
    let loader = BoundedLoaderConfig {
        seed: 17,
        ..Default::default()
    };
    let mut max_error = 0.0_f32;
    let mut matched = 0;
    let mut unsupported_sh4 = 0;
    let mut empty_rejected = 0;
    for seed in bundle.seeds() {
        let case = bundle.seed_input(seed).unwrap();
        let name = case["name"].as_str().unwrap();
        let config = owner_config(&case);
        let prepared = prepared_with_seed_case(&case, &cancel).unwrap_or_else(|error| {
            panic!("{name} prepare failed: {error}");
        });
        let result = plan_for(&prepared, config.clone());
        if matches!(name, "degree-four" | "mixed-sh4-eight-lobes-preallocated") {
            let error = result.expect_err("SH4 must remain rejected by TrainPlan");
            assert_eq!(error.code(), ErrorCode::ValueOutOfRange, "{name}");
            assert_eq!(
                error.context_value(ContextKey::Field),
                Some("sh_degree"),
                "{name}"
            );
            unsupported_sh4 += 1;
            continue;
        }
        let plan = result.unwrap_or_else(|error| panic!("{name} plan failed: {error}"));
        if case.get("error").is_some() {
            let error = NativeModelOwnerStep::try_new(
                plan,
                config,
                prepared,
                loader.clone(),
                budgets,
                &cancel,
            )
            .err()
            .unwrap_or_else(|| panic!("{name} must reject"));
            assert_eq!(error.code(), ErrorCode::InvalidArgument, "{name}");
            assert_eq!(
                error.context_value(ContextKey::Field),
                Some("points"),
                "{name}"
            );
            empty_rejected += 1;
            continue;
        }
        let owner =
            NativeModelOwnerStep::try_new(plan, config, prepared, loader.clone(), budgets, &cancel)
                .unwrap_or_else(|error| panic!("{name} owner construction failed: {error}"));
        let layout = owner.model().layout();
        assert_eq!(
            owner
                .peek_next_training_schedule(&cancel)
                .unwrap()
                .growth_cap,
            layout.capacity() as i64,
            "{name} growth cannot exceed actual allocation"
        );
        assert_eq!(
            layout.count() as u64,
            case["num"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            layout.capacity() as u64,
            case["cap"].as_u64().unwrap(),
            "{name}"
        );
        let tensors = owner.model().tensors();
        matched += 1;
        let row_floats = layout.basis().row_floats();
        let flatten_quats = |values: &[[f32; 4]]| {
            values
                .iter()
                .flat_map(|quat| quat.iter().copied())
                .collect::<Vec<_>>()
        };
        for (field, actual) in [
            ("means", flatten_vec3(tensors.means)),
            ("quats_wxyz", flatten_quats(tensors.quats_wxyz)),
            ("scales_log", flatten_vec3(tensors.scales_log)),
            ("opacities_logit", tensors.opacities_logit.to_vec()),
            ("features_dc", flatten_vec3(tensors.features_dc)),
            ("features_sh", tensors.features_sh.to_vec()),
        ] {
            let expected = bundle.read_tensor_f32(seed, field).unwrap();
            assert_eq!(actual.len(), expected.len(), "{name} {field}");
            let mut group_error = 0.0_f32;
            for (index, (left, right)) in actual.iter().zip(expected).enumerate() {
                let abs_error = (left - right).abs();
                group_error = group_error.max(abs_error);
                max_error = max_error.max(abs_error);
                assert!(
                    abs_error <= 2e-6,
                    "{name} {field}[{index}] {left} != {right} abs={abs_error}"
                );
                let active = match field {
                    "quats_wxyz" => layout.count() * 4,
                    "opacities_logit" => layout.count(),
                    "features_sh" => layout.count() * row_floats,
                    _ => layout.count() * 3,
                };
                if index >= active {
                    assert_eq!(left.to_bits(), 0, "{name} {field} padding");
                }
            }
            eprintln!(
                "owner {name} {field}: {} floats, maxabs={group_error}",
                actual.len()
            );
        }
        for index in layout.count()..layout.capacity() {
            assert!(
                tensors.means[index]
                    .iter()
                    .chain(&tensors.quats_wxyz[index])
                    .all(|value| value.to_bits() == 0)
                    && tensors.scales_log[index]
                        .iter()
                        .all(|value| value.to_bits() == 0)
                    && tensors.opacities_logit[index].to_bits() == 0
                    && tensors.features_dc[index]
                        .iter()
                        .all(|value| value.to_bits() == 0)
                    && tensors.features_sh[index * row_floats..(index + 1) * row_floats]
                        .iter()
                        .all(|value| value.to_bits() == 0),
                "{name} inactive row {index} must be positive-zero"
            );
        }
    }
    assert_eq!((matched, unsupported_sh4, empty_rejected), (17, 2, 1));
    let empty = serde_json::json!({
        "name": "empty-cloud",
        "xyz": [],
        "rgb": [],
        "config": { "cap_max": 16, "min_init_fraction": 0.0, "preallocate_splat_tensors": true, "sh_degree": 0, "sb_lobes": 0 }
    });
    let prepared = prepared_with_seed_case(&empty, &cancel).unwrap();
    let config = owner_config(&empty);
    let plan = plan_for(&prepared, config.clone()).unwrap();
    let error = NativeModelOwnerStep::try_new(plan, config, prepared, loader, budgets, &cancel)
        .err()
        .expect("empty cloud must reject");
    assert_eq!(error.code(), ErrorCode::InvalidArgument);
    assert_eq!(error.context_value(ContextKey::Field), Some("points"));
    eprintln!("ft2 owner oracle max absolute error={max_error}");
}
