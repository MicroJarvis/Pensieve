//! S01.1 / S01.2 focused admission tests (CPU + optional live GPU).

use std::collections::BTreeSet;

use spirula_core::{CancelReason, CancelToken, ErrorCode, LoadedTrainConfig, TrainConfig};
use spirula_gpu::{AdapterLimits, BackendKind, CapabilityRequest, FeatureBits, GpuContext};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, PlanBudget, TrainPlanRequest, expand_train_config,
    resolve_train_plan,
};

fn tiny_dataset() -> DatasetSummary {
    DatasetSummary {
        dataset_id: "s01-tiny".into(),
        train_images: 1,
        eval_images: 0,
        validation_images: 0,
        point_count: 4,
        max_width: 32,
        max_height: 18,
    }
}

#[test]
fn all_named_qualities_match_complete_typed_reference_defaults() {
    use spirula_io::oracle_manifest::{OracleBudget, OracleBundle, reference_config_bytes};
    let bundle = OracleBundle::open(
        &spirula_io::fixtures::default_fixture_root().join("oracle/seed-config-step-v1"),
        OracleBudget::default(),
    )
    .unwrap();
    for name in ["default", "low", "medium", "high", "ultra"] {
        let mut input = TrainConfig::default();
        let mut explicit = BTreeSet::new();
        if name != "default" {
            input.quality = name.into();
            explicit.insert("quality".into());
        }
        let actual = expand_train_config(input, "3dgs", &explicit).unwrap();
        let reference = reference_config_bytes(bundle.quality(name).unwrap()).unwrap();
        let expected = LoadedTrainConfig::parse(std::str::from_utf8(&reference).unwrap()).unwrap();
        assert!(
            actual.same_values(&expected.config),
            "all 251 fields: {name}"
        );
    }
}

#[test]
fn quality_expansion_matches_s00_table_and_changes_digest() {
    let mut digests = BTreeSet::new();
    for (quality, cap, iters) in [
        ("low", 200_000_u64, 15_000_u64),
        ("medium", 1_000_000, 30_000),
        ("high", 3_000_000, 50_000),
        ("ultra", 10_000_000, 80_000),
    ] {
        let mut explicit = BTreeSet::new();
        explicit.insert("quality".into());
        let config = TrainConfig {
            quality: quality.into(),
            ..TrainConfig::default()
        };
        let mut request = TrainPlanRequest::new(
            config,
            tiny_dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        );
        request.explicit_fields = explicit;
        request.materialize_strategy = true;
        let plan = resolve_train_plan(&request).unwrap();
        assert_eq!(plan.resolved.max_splats, cap, "{quality}");
        assert_eq!(plan.resolved.iterations, iters, "{quality}");
        assert!(
            digests.insert(plan.digest.clone()),
            "quality {quality} must change strategy digest"
        );
        let quality_binding = plan
            .field_consumers
            .iter()
            .find(|b| b.field == "quality")
            .expect("quality consumer");
        assert_eq!(quality_binding.consumer, "strategy.quality_macro");
        assert_eq!(quality_binding.resolved.as_deref(), Some(quality));
    }
}

#[test]
fn num_iterations_and_max_steps_are_independent() {
    let config = TrainConfig {
        num_iterations: 100,
        max_steps: Some(30_000),
        ..TrainConfig::default()
    };
    let plan = resolve_train_plan(&TrainPlanRequest::new(
        config,
        tiny_dataset(),
        Some(GpuCapabilitySnapshot::host_test()),
    ))
    .unwrap();
    assert_eq!(plan.resolved.iterations, 100);
    assert_eq!(plan.resolved.max_steps, 30_000);
    let stop = plan
        .field_consumers
        .iter()
        .find(|b| b.field == "num_iterations")
        .unwrap();
    let lr = plan
        .field_consumers
        .iter()
        .find(|b| b.field == "max_steps")
        .unwrap();
    assert_eq!(stop.consumer, "worker.stop_iterations");
    assert_eq!(lr.consumer, "step.scheduled_adam_options");
    assert_ne!(stop.resolved, lr.resolved);
}

#[test]
fn production_guard_rejects_host_test_and_missing_gpu() {
    let err = resolve_train_plan(
        &TrainPlanRequest::new(
            TrainConfig::default(),
            tiny_dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .with_production_gpu_guard(),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::NoAdapter);

    let err = resolve_train_plan(&TrainPlanRequest::new(
        TrainConfig::default(),
        tiny_dataset(),
        None,
    ))
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::NoAdapter);
}

#[test]
fn insufficient_device_limit_and_budget_fail_stably() {
    let tiny_gpu = GpuCapabilitySnapshot {
        adapter_name: "tiny-adapter".into(),
        backend: BackendKind::Metal,
        features: FeatureBits::default(),
        limits: AdapterLimits {
            max_buffer_size: 64,
            max_storage_buffers_per_shader_stage: 8,
            max_compute_workgroup_storage_size: 16_384,
        },
    };
    let err = resolve_train_plan(&TrainPlanRequest::new(
        TrainConfig::default(),
        tiny_dataset(),
        Some(tiny_gpu),
    ))
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::NoAdapter);

    let mut request = TrainPlanRequest::new(
        TrainConfig::default(),
        tiny_dataset(),
        Some(GpuCapabilitySnapshot::host_test()),
    );
    request.budget = PlanBudget {
        host_bytes: 1,
        device_bytes: 1 << 30,
    };
    let err = resolve_train_plan(&request).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(
        err.context_value(spirula_core::ContextKey::Field),
        Some("host_bytes")
    );
}

#[test]
fn simultaneous_memory_peak_accepts_exact_boundary_and_rejects_one_byte_less() {
    let baseline = resolve_train_plan(&TrainPlanRequest::new(
        TrainConfig::default(),
        tiny_dataset(),
        Some(GpuCapabilitySnapshot::host_test()),
    ))
    .unwrap();
    let memory = baseline.memory_breakdown().unwrap();
    assert!(memory.host_peak_bytes > memory.model_parameter_bytes);
    assert!(memory.device_peak_bytes > memory.model_parameter_bytes);

    let mut exact = TrainPlanRequest::new(
        TrainConfig::default(),
        tiny_dataset(),
        Some(GpuCapabilitySnapshot::host_test()),
    );
    exact.budget = PlanBudget {
        host_bytes: memory.host_peak_bytes,
        device_bytes: memory.device_peak_bytes,
    };
    let accepted = resolve_train_plan(&exact).unwrap();
    assert_eq!(accepted.memory_breakdown().unwrap(), memory);

    let mut host_too_small = exact.clone();
    host_too_small.budget.host_bytes -= 1;
    let err = resolve_train_plan(&host_too_small).unwrap_err();
    assert_eq!(
        err.context_value(spirula_core::ContextKey::Field),
        Some("host_bytes")
    );

    let mut device_too_small = exact;
    device_too_small.budget.device_bytes -= 1;
    let err = resolve_train_plan(&device_too_small).unwrap_err();
    assert_eq!(
        err.context_value(spirula_core::ContextKey::Field),
        Some("device_bytes")
    );
}

#[test]
fn unsupported_preset_and_primitive_are_rejected() {
    let err =
        expand_train_config(TrainConfig::default(), "not-a-preset", &BTreeSet::new()).unwrap_err();
    assert_eq!(err.code(), ErrorCode::UnimplementedOption);

    let mut request = TrainPlanRequest::new(
        TrainConfig {
            primitive: "2dgs".into(),
            ..TrainConfig::default()
        },
        tiny_dataset(),
        Some(GpuCapabilitySnapshot::host_test()),
    );
    request.materialize_strategy = true;
    let err = resolve_train_plan(&request).unwrap_err();
    assert_eq!(err.code(), ErrorCode::UnimplementedOption);
}

#[test]
fn loaded_quality_only_document_expands_like_s00() {
    let loaded = LoadedTrainConfig::parse(r#"{"quality":"low","preset":"3dgs"}"#).unwrap();
    let request = TrainPlanRequest::from_loaded_config(
        &loaded,
        tiny_dataset(),
        Some(GpuCapabilitySnapshot::host_test()),
    );
    // from_loaded_config refuses host_test; allow for this CPU fixture.
    let mut request = request;
    request.allow_synthetic_gpu = true;
    let plan = resolve_train_plan(&request).unwrap();
    assert_eq!(plan.resolved.iterations, 15_000);
    assert_eq!(plan.resolved.max_splats, 200_000);
    assert!(!plan.unknown_fields.iter().any(|f| f.name == "preset"));
}

#[test]
fn explicit_fields_survive_preset_and_macro_expansion() {
    let loaded = LoadedTrainConfig::parse(
        r#"{"preset":"centered-object","quality":"low","cap_max":1234,
            "background_mode":"random","apply_loss_for_mask":false,
            "depth_distortion_reg":0.125}"#,
    )
    .unwrap();
    let effective = expand_train_config(
        loaded.config.clone(),
        "centered-object",
        &loaded.explicit_field_names(),
    )
    .unwrap();
    assert_eq!(effective.cap_max, 1234);
    assert_eq!(effective.background_mode, "random");
    assert_eq!(effective.apply_loss_for_mask, Some(false));
    assert_eq!(effective.depth_distortion_reg, 0.125);
    assert_eq!(effective.num_iterations, 15_000);
    assert_eq!(effective.center_method, "focus");
}

#[test]
fn every_explicit_catalog_field_survives_each_preset() {
    let input = TrainConfig::default();
    let explicit = spirula_core::TRAIN_CONFIG_FIELDS
        .iter()
        .map(|field| field.name.to_owned())
        .collect();
    for preset in [
        "3dgs",
        "360-camera",
        "in-the-wild",
        "centered-object",
        "hdr",
        "synthetic",
        "meshing",
        "academic-baseline",
    ] {
        let effective = expand_train_config(input.clone(), preset, &explicit).unwrap();
        assert_eq!(
            effective.to_current_json().unwrap(),
            input.to_current_json().unwrap(),
            "preset {preset}"
        );
    }
}

#[test]
fn expansion_matches_pinned_native_config_oracle() {
    let golden: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/config/strategy-expansion.json"
    ))
    .unwrap();
    assert_eq!(
        golden["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    let cases = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 16);
    for case in cases {
        let preset = case["preset"].as_str().unwrap();
        let input = LoadedTrainConfig::parse(case["input_json"].as_str().unwrap()).unwrap();
        let expected = LoadedTrainConfig::parse(case["effective_json"].as_str().unwrap()).unwrap();
        assert_eq!(expected.explicit_field_names().len(), 251);
        let effective =
            expand_train_config(input.config.clone(), preset, &input.explicit_field_names())
                .unwrap();
        assert_eq!(
            effective.to_current_json().unwrap(),
            expected.config.to_current_json().unwrap(),
            "preset {preset}, input {}",
            case["input_json"]
        );
    }
}

#[test]
fn hidden_academic_preset_retains_infinity_but_requires_reference_guard_repair() {
    let loaded = LoadedTrainConfig::parse(r#"{"preset":"academic-baseline"}"#).unwrap();
    let mut request = TrainPlanRequest::from_loaded_config(
        &loaded,
        tiny_dataset(),
        Some(GpuCapabilitySnapshot::host_test()),
    );
    request.allow_synthetic_gpu = true;
    let expanded = expand_train_config(
        request.config.clone(),
        &request.preset,
        &request.explicit_fields,
    )
    .unwrap();
    assert_eq!(expanded.max_screen_size, f32::INFINITY);
    let error = resolve_train_plan(&request).unwrap_err();
    assert_eq!(error.code(), ErrorCode::UnimplementedOption);
    assert_eq!(
        error.context_value(spirula_core::ContextKey::Field),
        Some("dead_criterion")
    );
    request.config.dead_criterion = "opacity".into();
    request.explicit_fields.insert("dead_criterion".into());
    let plan = resolve_train_plan(&request).unwrap();
    let effective = LoadedTrainConfig::parse(&plan.config).unwrap().config;
    assert_eq!(effective.max_screen_size, f32::INFINITY);
    assert_eq!(effective.quantization_level, 0);
    assert_eq!(effective.max_steps, Some(30_000));
    assert!(!effective.use_scale_agnostic_mean);
    assert!(!effective.use_per_splat_bias_correction);
    assert_eq!(plan.resolved.max_steps, 30_000);
    let restored = spirula_train::TrainPlan::from_json(&plan.to_json().unwrap()).unwrap();
    assert_eq!(restored.digest, plan.digest);

    for invalid in [f32::NEG_INFINITY, f32::NAN] {
        request.config.max_screen_size = invalid;
        request.explicit_fields.insert("max_screen_size".into());
        assert_eq!(
            resolve_train_plan(&request).unwrap_err().code(),
            ErrorCode::ValueOutOfRange
        );
    }
}

#[test]
fn non_string_preset_is_rejected_instead_of_defaulting() {
    let loaded = LoadedTrainConfig::parse(r#"{"preset":42}"#).unwrap();
    let request = TrainPlanRequest::from_loaded_config(
        &loaded,
        tiny_dataset(),
        Some(GpuCapabilitySnapshot::host_test()),
    );
    let mut request = request;
    request.allow_synthetic_gpu = true;
    let err = resolve_train_plan(&request).unwrap_err();
    assert_eq!(err.code(), ErrorCode::UnimplementedOption);
    assert_eq!(
        err.context_value(spirula_core::ContextKey::Field),
        Some("preset")
    );
}

#[test]
fn cancel_before_live_gpu_admission_is_stable() {
    let cancel = CancelToken::new();
    assert!(cancel.request(CancelReason::User));
    // Planning itself is CPU-only; cancel is enforced by application admit /
    // production open paths. Here we only assert the token reports canceled.
    assert!(cancel.check().is_err());
    assert_eq!(cancel.check().unwrap_err().code(), ErrorCode::Canceled);
}

#[test]
fn live_gpu_capability_admission_and_resource_release() {
    let cancel = CancelToken::new();
    let context = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => ctx,
        Err(err) => {
            if std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_some() {
                panic!("required GPU unavailable: {err:?}");
            }
            eprintln!("skip live GPU S01 admission: {err:?}");
            return;
        }
    };
    cancel.check().unwrap();
    let report = context.report().expect("device report");
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    assert!(!gpu.is_synthetic_host_test());
    assert_ne!(gpu.adapter_name, "host-test");
    let before = context.resource_accounting();
    let plan = resolve_train_plan(
        &TrainPlanRequest::new(
            TrainConfig {
                num_iterations: 2,
                max_steps: Some(30_000),
                ..TrainConfig::default()
            },
            tiny_dataset(),
            Some(gpu.clone()),
        )
        .with_production_gpu_guard(),
    )
    .unwrap();
    assert_eq!(plan.resolved.iterations, 2);
    assert_eq!(plan.resolved.max_steps, 30_000);
    assert_eq!(plan.gpu.adapter_name, gpu.adapter_name);
    let after = context.resource_accounting();
    // Planning allocates no tracked GPU buffers.
    assert_eq!(before.current_bytes, after.current_bytes);
    drop(context);
}
