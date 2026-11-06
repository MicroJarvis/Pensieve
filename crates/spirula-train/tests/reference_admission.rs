//! Execution guards are deliberately separate from historical plan decoding.
use serde_json::Value;
use sha2::{Digest, Sha256};
use spirula_core::{CancelToken, ContextKey, ErrorCode, LoadedTrainConfig, TrainConfig};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    DatasetSummary, NativeModelOwnerBudgets, NativeModelOwnerStep, TrainPlan, TrainPlanRequest,
    TrainingWorker, TrainingWorkerOptions, resolve_train_plan,
};
use std::path::Path;

fn old_plan_with_options(change: impl FnOnce(&mut TrainConfig)) -> TrainPlan {
    let mut value: Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-plan/strategy-initial-v1/default.plan.json"
    ))
    .unwrap();
    let mut config = LoadedTrainConfig::parse(value["config"].as_str().unwrap())
        .unwrap()
        .config;
    change(&mut config);
    value["config"] = Value::String(config.to_current_json().unwrap());
    let mut payload = value.as_object().unwrap().clone();
    payload.remove("digest");
    value["digest"] = Value::String(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&payload).unwrap())
    ));
    let plan = TrainPlan::from_json(&serde_json::to_string(&value).unwrap()).unwrap();
    assert_eq!(plan.schema_version, 1);
    assert_eq!(plan.digest, value["digest"]);
    assert_eq!(
        serde_json::from_str::<Value>(&plan.to_json().unwrap()).unwrap(),
        value
    );
    plan
}
fn dataset() -> spirula_io::ParsedDataset {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    load_colmap_dataset(&path, &ColmapLoadConfig::default(), None).unwrap()
}
fn request(config: TrainConfig) -> TrainPlanRequest {
    TrainPlanRequest::new(
        config,
        DatasetSummary {
            dataset_id: "reference-admission".into(),
            train_images: 1,
            eval_images: 0,
            validation_images: 0,
            point_count: 4,
            max_width: 8,
            max_height: 8,
        },
        None,
    )
}

#[test]
fn unsupported_guards_run_before_gpu_or_memory_admission() {
    for (field, config) in [
        (
            "use_bvh",
            TrainConfig {
                use_bvh: true,
                ..Default::default()
            },
        ),
        (
            "use_camera_optimizer",
            TrainConfig {
                use_camera_optimizer: true,
                ..Default::default()
            },
        ),
        (
            "deblur_training_images",
            TrainConfig {
                deblur_training_images: true,
                ..Default::default()
            },
        ),
        (
            "optimizer_offload",
            TrainConfig {
                optimizer_offload: "sh".into(),
                ..Default::default()
            },
        ),
        (
            "cache_images",
            TrainConfig {
                cache_images: "gpu".into(),
                ..Default::default()
            },
        ),
        (
            "dead_criterion",
            TrainConfig {
                use_revised_densification: false,
                ..Default::default()
            },
        ),
        (
            "densify_learned_score",
            TrainConfig {
                densify_learned_score: true,
                densify_score_power: 0.0,
                ..Default::default()
            },
        ),
    ] {
        let mut request = request(config);
        request.budget.host_bytes = 1;
        let error = resolve_train_plan(&request).unwrap_err();
        assert_eq!(error.code(), ErrorCode::UnimplementedOption, "{field}");
        assert_eq!(error.context_value(ContextKey::Field), Some(field));
    }
    let error = resolve_train_plan(&request(TrainConfig::default())).unwrap_err();
    assert_eq!(
        error.code(),
        ErrorCode::NoAdapter,
        "valid controls reach GPU admission"
    );
}

#[test]
fn historical_plan_remains_readable_but_both_execution_owners_refuse_it() {
    let plan = old_plan_with_options(|c| c.use_bvh = true);
    let error =
        match TrainingWorker::new(1, plan.clone(), dataset(), TrainingWorkerOptions::default()) {
            Err(error) => error,
            Ok(_) => panic!("default worker accepted unsupported historical plan"),
        };
    assert_eq!(error.context_value(ContextKey::Field), Some("use_bvh"));
    assert_eq!(error.code(), ErrorCode::UnimplementedOption);
    let prepared = PreparedDataset::prepare(dataset(), &CancelToken::new()).unwrap();
    let config = LoadedTrainConfig::parse(&plan.config).unwrap().config;
    // Historical plan has a different dataset ID. Guard must still run before
    // native model/sampler allocation; all metadata remains readable as-is.
    let error = match NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig::default(),
        NativeModelOwnerBudgets::default(),
        &CancelToken::new(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("native owner accepted unsupported historical plan"),
    };
    assert_eq!(error.code(), ErrorCode::UnimplementedOption);
    assert_eq!(error.context_value(ContextKey::Field), Some("use_bvh"));
}

#[test]
fn malformed_resolution_is_refused_before_allocation_but_archived_payload_is_preserved() {
    for (field, config) in [
        (
            "progressive_resolution_start",
            TrainConfig {
                progressive_resolution: true,
                progressive_resolution_start: 3,
                ..Default::default()
            },
        ),
        (
            "progressive_resolution_full_at",
            TrainConfig {
                progressive_resolution: true,
                progressive_resolution_full_at: 0.0,
                ..Default::default()
            },
        ),
        (
            "progressive_resolution_schedule",
            TrainConfig {
                progressive_resolution: true,
                progressive_resolution_schedule: "0:2,0:1".into(),
                ..Default::default()
            },
        ),
    ] {
        let mut request = request(config.clone());
        request.budget.host_bytes = 1;
        let error = resolve_train_plan(&request).unwrap_err();
        assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(error.context_value(ContextKey::Field), Some(field));
        let plan = old_plan_with_options(|c| {
            c.progressive_resolution = true;
            c.progressive_resolution_start = config.progressive_resolution_start;
            c.progressive_resolution_full_at = config.progressive_resolution_full_at;
            c.progressive_resolution_schedule = config.progressive_resolution_schedule.clone();
        });
        let error =
            match TrainingWorker::new(1, plan.clone(), dataset(), TrainingWorkerOptions::default())
            {
                Err(e) => e,
                Ok(_) => panic!("worker accepted malformed resolution"),
            };
        assert_eq!(error.context_value(ContextKey::Field), Some(field));
        let prepared = PreparedDataset::prepare(dataset(), &CancelToken::new()).unwrap();
        let config = LoadedTrainConfig::parse(&plan.config).unwrap().config;
        let error = match NativeModelOwnerStep::try_new(
            plan,
            config,
            prepared,
            BoundedLoaderConfig::default(),
            NativeModelOwnerBudgets::default(),
            &CancelToken::new(),
        ) {
            Err(e) => e,
            Ok(_) => panic!("native owner accepted malformed resolution"),
        };
        assert_eq!(error.context_value(ContextKey::Field), Some(field));
    }
}

#[test]
fn disabled_and_explicit_schedule_controls_still_reach_device_admission() {
    for config in [
        TrainConfig {
            progressive_resolution_start: 3,
            progressive_resolution_full_at: 0.0,
            progressive_resolution_schedule: "bad".into(),
            ..Default::default()
        },
        TrainConfig {
            progressive_resolution: true,
            progressive_resolution_start: 3,
            progressive_resolution_full_at: 0.0,
            progressive_resolution_schedule: "0:2,10:1".into(),
            ..Default::default()
        },
        TrainConfig {
            progressive_resolution: true,
            ..Default::default()
        },
    ] {
        assert_eq!(
            resolve_train_plan(&request(config)).unwrap_err().code(),
            ErrorCode::NoAdapter
        );
    }
}
