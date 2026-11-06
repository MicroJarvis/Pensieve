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

fn old_plan_with_unsupported_bvh() -> TrainPlan {
    let mut value: Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-plan/strategy-initial-v1/default.plan.json"
    ))
    .unwrap();
    let mut config = LoadedTrainConfig::parse(value["config"].as_str().unwrap())
        .unwrap()
        .config;
    config.use_bvh = true;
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
    let plan = old_plan_with_unsupported_bvh();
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
