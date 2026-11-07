use std::path::Path;

use spirula_core::{CancelToken, ErrorCode};
use spirula_train::{GpuCapabilitySnapshot, TrainPlan, TrainingCheckpoint};

const LEGACY: &str = include_str!("../../../fixtures/train-plan/legacy-v1/default.plan.json");
const LEGACY_HORIZONS: &str =
    include_str!("../../../fixtures/train-plan/legacy-v1/separate-horizons.plan.json");
const STRATEGY: &str = include_str!("../../../fixtures/train-plan/strategy-v1/default.plan.json");
const STRATEGY_HORIZONS: &str =
    include_str!("../../../fixtures/train-plan/strategy-v1/separate-horizons.plan.json");
const STRATEGY_INITIAL: &str =
    include_str!("../../../fixtures/train-plan/strategy-initial-v1/default.plan.json");
const STRATEGY_INITIAL_HORIZONS: &str =
    include_str!("../../../fixtures/train-plan/strategy-initial-v1/separate-horizons.plan.json");
const STRATEGY_V2: &str =
    include_str!("../../../fixtures/train-plan/strategy-v2/default.plan.json");
const STRATEGY_V2_HORIZONS: &str =
    include_str!("../../../fixtures/train-plan/strategy-v2/separate-horizons.plan.json");
const STEP_V3: &str = include_str!("../../../fixtures/train-plan/step-v3/default.plan.json");
const STEP_V3_HORIZONS: &str =
    include_str!("../../../fixtures/train-plan/step-v3/separate-horizons.plan.json");

const CONFIGURED_V4: &str =
    include_str!("../../../fixtures/train-plan/configured-v4/default.plan.json");
const CONFIGURED_V4_HORIZONS: &str =
    include_str!("../../../fixtures/train-plan/configured-v4/separate-horizons.plan.json");
const GPU_LOSS_V5: &str =
    include_str!("../../../fixtures/train-plan/gpu-loss-v5/default.plan.json");
const GPU_LOSS_V5_HORIZONS: &str =
    include_str!("../../../fixtures/train-plan/gpu-loss-v5/separate-horizons.plan.json");

#[test]
fn actual_archived_writers_remain_readable_without_digest_or_payload_changes() {
    for (text, iterations) in [
        (LEGACY, 100),
        (LEGACY_HORIZONS, 3),
        (STRATEGY, 100),
        (STRATEGY_HORIZONS, 100),
        (STRATEGY_INITIAL, 100),
        (STRATEGY_INITIAL_HORIZONS, 100),
        (STRATEGY_V2, 100),
        (STRATEGY_V2_HORIZONS, 100),
        (STEP_V3, 100),
        (STEP_V3_HORIZONS, 100),
        (CONFIGURED_V4, 100),
        (CONFIGURED_V4_HORIZONS, 100),
        (GPU_LOSS_V5, 100),
        (GPU_LOSS_V5_HORIZONS, 100),
    ] {
        let original: serde_json::Value = serde_json::from_str(text).unwrap();
        let plan = TrainPlan::from_json(text).unwrap();
        assert_eq!(
            plan.schema_version,
            original["schema_version"].as_u64().unwrap()
        );
        assert_eq!(plan.resolved.iterations, iterations);
        assert_eq!(plan.digest, original["digest"].as_str().unwrap());
        plan.verify_digest().unwrap();
        assert_eq!(plan.to_json().unwrap(), text);
    }
}

#[test]
fn archived_schema5_gpu_loss_writer_preserves_bytes_budget_and_checkpoint() {
    let original: serde_json::Value = serde_json::from_str(GPU_LOSS_V5).unwrap();
    assert_eq!(original["schema_version"], 5);
    assert_eq!(
        original["memory_contract"],
        "existing-sh0-gpu-loss-snapshot-v3"
    );
    assert!(original.get("native_init").is_none());
    let plan = TrainPlan::from_json(GPU_LOSS_V5).unwrap();
    assert_eq!(plan.schema_version, 5);
    assert!(plan.is_legacy());
    assert_eq!(plan.native_init_facts(), None);
    assert_eq!(
        plan.memory_contract(),
        Some("existing-sh0-gpu-loss-snapshot-v3")
    );
    assert_eq!(plan.to_json().unwrap(), GPU_LOSS_V5);
    let memory = plan.memory_breakdown().unwrap();
    assert_eq!(memory.native_initialization_peak_bytes, 0);
    assert_eq!(memory.native_retained_payload_bytes, 0);
    assert!(memory.host_peak_bytes > 0);
    assert!(memory.host_peak_bytes <= plan.budget.host_bytes);
    assert_eq!(memory.device_peak_bytes, plan.required_device_bytes);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/train-plan/gpu-loss-v5");
    let checkpoint = TrainingCheckpoint::load(
        &dir.join("default.checkpoint.json"),
        &plan,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(checkpoint.plan_digest, plan.digest);
    assert_eq!(checkpoint.adam.step, 1);
    assert_eq!(checkpoint.sampler.cursor, 1);
    let temp = spirula_io::TempHarness::new().unwrap();
    let path = temp.path().join("checkpoint.json");
    checkpoint.save(&path, &plan, &CancelToken::new()).unwrap();
    assert_eq!(
        TrainingCheckpoint::load(&path, &plan, &CancelToken::new()).unwrap(),
        checkpoint
    );
    // Re-admission creates schema 6 identity and must not rebind the old checkpoint.
    let current = spirula_train::resolve_train_plan(&spirula_train::TrainPlanRequest::new(
        spirula_core::LoadedTrainConfig::parse(&plan.config)
            .unwrap()
            .config,
        plan.dataset.clone(),
        Some(GpuCapabilitySnapshot::host_test()),
    ))
    .unwrap();
    assert_eq!(
        current.schema_version,
        spirula_train::TRAIN_PLAN_SCHEMA_VERSION
    );
    assert!(current.native_init_facts().is_some());
    assert_ne!(current.digest, plan.digest);
    assert_eq!(
        TrainingCheckpoint::load(
            &dir.join("default.checkpoint.json"),
            &current,
            &CancelToken::new(),
        )
        .unwrap_err()
        .code(),
        ErrorCode::IntegrityMismatch
    );
}

#[test]
fn old_checkpoint_moments_and_sampler_remain_bound_to_original_plan() {
    for family in [
        "legacy-v1",
        "strategy-initial-v1",
        "strategy-v1",
        "strategy-v2",
        "step-v3",
        "configured-v4",
        "gpu-loss-v5",
    ] {
        for name in ["default", "separate-horizons"] {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/train-plan")
                .join(family);
            let plan = TrainPlan::from_json(
                &std::fs::read_to_string(dir.join(format!("{name}.plan.json"))).unwrap(),
            )
            .unwrap();
            let checkpoint = TrainingCheckpoint::load(
                &dir.join(format!("{name}.checkpoint.json")),
                &plan,
                &CancelToken::new(),
            )
            .unwrap();
            assert_eq!(checkpoint.plan_digest, plan.digest);
            assert_eq!(checkpoint.adam.step, 1);
            assert_eq!(checkpoint.parameters.len(), 2);
            assert_eq!(checkpoint.sampler.cursor, 1);
            let temp = spirula_io::TempHarness::new().unwrap();
            let path = temp.path().join("checkpoint.json");
            checkpoint.save(&path, &plan, &CancelToken::new()).unwrap();
            let restored = TrainingCheckpoint::load(&path, &plan, &CancelToken::new()).unwrap();
            assert_eq!(restored, checkpoint);
        }
    }
}

#[test]
fn malformed_strategy_layout_cannot_fall_back_to_legacy_defaults() {
    for text in [LEGACY, STRATEGY, STRATEGY_V2, STEP_V3, CONFIGURED_V4] {
        for mutation in ["schema", "ledger", "max_steps", "required_bytes", "stop"] {
            let mut value: serde_json::Value = serde_json::from_str(text).unwrap();
            match mutation {
                "schema" => value["schema_version"] = 99.into(),
                "ledger" => value["field_consumers"] = serde_json::Value::Null,
                "max_steps" => value["resolved"]["max_steps"] = serde_json::Value::Null,
                "required_bytes" => value["required_device_bytes"] = 1.into(),
                "stop" => value["resolved"]["iterations"] = 1.into(),
                _ => unreachable!(),
            }
            assert!(
                TrainPlan::from_json(&value.to_string()).is_err(),
                "{mutation}"
            );
        }
    }
}

#[test]
fn public_mutation_of_historical_format_cannot_be_hidden_by_resigning() {
    let mut plan = TrainPlan::from_json(LEGACY_HORIZONS).unwrap();
    plan.resolved.max_steps += 1;
    assert_eq!(
        plan.compute_digest().unwrap_err().code(),
        ErrorCode::IntegrityMismatch
    );
    let mut plan = TrainPlan::from_json(STRATEGY).unwrap();
    plan.schema_version = 2;
    assert_eq!(
        plan.compute_digest().unwrap_err().code(),
        ErrorCode::IntegrityMismatch
    );
}

#[test]
fn legacy_aggregate_estimate_is_not_exposed_as_a_current_breakdown() {
    let plan = TrainPlan::from_json(LEGACY).unwrap();
    assert_eq!(
        plan.memory_breakdown().unwrap_err().code(),
        ErrorCode::UnsupportedVersion
    );
    assert!(
        TrainPlan::from_json(STRATEGY)
            .unwrap()
            .memory_breakdown()
            .is_ok()
    );
}

#[test]
fn explicit_readmission_requires_real_capabilities_and_does_not_relabel_checkpoint() {
    let plan = TrainPlan::from_json(LEGACY_HORIZONS).unwrap();
    let original = plan.to_json().unwrap();
    assert_eq!(
        plan.re_admit(GpuCapabilitySnapshot::host_test())
            .unwrap_err()
            .code(),
        ErrorCode::NoAdapter
    );
    assert_eq!(plan.to_json().unwrap(), original);
}

#[test]
fn live_readmission_is_explicit_and_keeps_old_checkpoint_identity() {
    use spirula_gpu::{CapabilityRequest, GpuContext};
    let context = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(context) => context,
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "GPU required: {error:?}"
            );
            return;
        }
    };
    for (text, historical) in [
        (LEGACY_HORIZONS, true),
        (STRATEGY_INITIAL_HORIZONS, true),
        (STRATEGY_HORIZONS, true),
        (STRATEGY_V2_HORIZONS, true),
        (STEP_V3_HORIZONS, true),
        (CONFIGURED_V4_HORIZONS, true),
        (GPU_LOSS_V5_HORIZONS, true),
    ] {
        let old = TrainPlan::from_json(text).unwrap();
        assert_eq!(old.is_legacy(), historical);
        let current = old
            .re_admit(GpuCapabilitySnapshot::from_device_report(
                context.report().unwrap(),
            ))
            .unwrap();
        assert!(!current.is_legacy());
        assert_eq!(
            current.schema_version,
            spirula_train::TRAIN_PLAN_SCHEMA_VERSION
        );
        assert_eq!(current.resolved.iterations, 100);
        assert_eq!(current.resolved.max_steps, 3);
        assert_ne!(old.digest, current.digest);
        assert_eq!(old.to_json().unwrap(), text);
        assert_eq!(
            TrainPlan::from_json(&current.to_json().unwrap()).unwrap(),
            current
        );
        if text == GPU_LOSS_V5_HORIZONS {
            assert!(current.native_init_facts().is_some());
        }
    }
    let old = TrainPlan::from_json(LEGACY_HORIZONS).unwrap();
    let current = old
        .re_admit(GpuCapabilitySnapshot::from_device_report(
            context.report().unwrap(),
        ))
        .unwrap();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/train-plan/legacy-v1/separate-horizons.checkpoint.json");
    assert_eq!(
        TrainingCheckpoint::load(&path, &current, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::IntegrityMismatch
    );
    assert!(TrainingCheckpoint::load(&path, &old, &CancelToken::new()).is_ok());
    assert_eq!(context.resource_accounting().current_bytes, 0);
}

#[test]
fn historical_worker_resume_preserves_stop_horizon_and_restored_adam() {
    use spirula_io::{ColmapLoadConfig, load_colmap_dataset};
    use spirula_train::{
        AdamOptions, CpuTrainingStep, LossOptions, TrainingWorker, TrainingWorkerOptions,
    };
    for (family, expected_total) in [
        ("legacy-v1", 3),
        ("strategy-initial-v1", 100),
        ("strategy-v1", 100),
        ("strategy-v2", 100),
        ("step-v3", 100),
        ("configured-v4", 100),
        ("gpu-loss-v5", 100),
    ] {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let dir = root.join("train-plan").join(family);
        let plan = TrainPlan::from_json(
            &std::fs::read_to_string(dir.join("separate-horizons.plan.json")).unwrap(),
        )
        .unwrap();
        let checkpoint = TrainingCheckpoint::load(
            &dir.join("separate-horizons.checkpoint.json"),
            &plan,
            &CancelToken::new(),
        )
        .unwrap();
        let mut dataset = load_colmap_dataset(
            &root.join("datasets/tiny-colmap"),
            &ColmapLoadConfig::default(),
            None,
        )
        .unwrap();
        dataset.points.points.truncate(2);
        dataset.split.eval.clear();
        dataset.split.validation.clear();
        let mut worker = TrainingWorker::new(1, plan, dataset, TrainingWorkerOptions::default())
            .unwrap()
            .resume_from_state(checkpoint.sampler, checkpoint.adam.step)
            .unwrap();
        let mut step = CpuTrainingStep {
            parameters: checkpoint.parameters,
            adam: checkpoint.adam,
            loss: LossOptions::default(),
            adam_options: AdamOptions::default(),
            thresholds: Default::default(),
        };
        assert_eq!(step.adam.step, 1);
        assert_eq!(worker.plan().resolved.iterations, expected_total);
        assert_eq!(worker.plan().resolved.max_steps, 3);
        let event = worker
            .advance(&mut step, &CancelToken::new())
            .unwrap()
            .unwrap();
        assert_eq!(event.snapshot.step, 2);
        assert_eq!(step.adam.step, 2);
        assert_eq!(worker.sampler().cursor, 1);
    }
}

#[test]
fn archived_schema3_exact_host_budget_preserves_original_admission() {
    assert_eq!(
        TrainPlan::from_json(STEP_V3)
            .unwrap()
            .memory_breakdown()
            .unwrap()
            .host_peak_bytes,
        600_998
    );
    let text = include_str!("../../../fixtures/train-plan/step-v3/exact-host.plan.json");
    let plan = TrainPlan::from_json(text).unwrap();
    assert_eq!(plan.schema_version, 3);
    assert_eq!(plan.budget.host_bytes, 600_998);
    assert_eq!(plan.memory_breakdown().unwrap().host_peak_bytes, 600_998);
    assert_eq!(plan.memory_breakdown().unwrap().snapshot_bytes, 0);
    assert_eq!(plan.to_json().unwrap(), text);
    assert!(plan.is_legacy());
    let request = spirula_train::TrainPlanRequest::new(
        spirula_core::LoadedTrainConfig::parse(&plan.config)
            .unwrap()
            .config,
        plan.dataset.clone(),
        Some(GpuCapabilitySnapshot::host_test()),
    );
    let current = spirula_train::resolve_train_plan(&request).unwrap();
    assert_eq!(
        current.schema_version,
        spirula_train::TRAIN_PLAN_SCHEMA_VERSION
    );
    assert!(current.memory_breakdown().unwrap().host_peak_bytes > plan.budget.host_bytes);
    assert!(current.memory_breakdown().unwrap().snapshot_bytes > 0);
    assert_ne!(current.digest, plan.digest);
    assert_ne!(current.memory_contract(), plan.memory_contract());
    let mut request = request;
    request.budget.host_bytes = plan.budget.host_bytes;
    assert_eq!(
        spirula_train::resolve_train_plan(&request)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
}

#[test]
fn schema4_keeps_host_loss_budget_and_new_gpu_plans_require_loss_scratch() {
    let old = TrainPlan::from_json(CONFIGURED_V4).unwrap();
    assert_eq!(old.schema_version, 4);
    assert!(old.is_legacy());
    assert_eq!(old.to_json().unwrap(), CONFIGURED_V4);
    let mut request = spirula_train::TrainPlanRequest::new(
        spirula_core::LoadedTrainConfig::parse(&old.config)
            .unwrap()
            .config,
        old.dataset.clone(),
        Some(GpuCapabilitySnapshot::host_test()),
    );
    let current = spirula_train::resolve_train_plan(&request).unwrap();
    assert_eq!(
        current.memory_breakdown().unwrap().host_peak_bytes,
        old.memory_breakdown().unwrap().host_peak_bytes
    );
    assert!(current.required_device_bytes > old.required_device_bytes);
    assert!(
        current.memory_breakdown().unwrap().max_buffer_bytes
            > old.memory_breakdown().unwrap().max_buffer_bytes
    );
    assert_ne!(current.digest, old.digest);
    for (field, previous_role, consumer) in [
        ("max_steps", "planned", "step.scheduled_adam_options"),
        ("means_lr", "retained_compat", "step.scheduled_adam_options"),
        ("l1_weight", "retained_compat", "step.configured_image_loss"),
        (
            "num_loss_scales",
            "retained_compat",
            "step.configured_image_loss",
        ),
    ] {
        assert_eq!(
            old.field_consumers
                .iter()
                .find(|entry| entry.field == field)
                .unwrap()
                .role,
            previous_role
        );
        let binding = current
            .field_consumers
            .iter()
            .find(|entry| entry.field == field)
            .unwrap();
        assert_eq!(binding.role, "executable");
        assert_eq!(binding.consumer, consumer);
    }
    request.budget.device_bytes = old.required_device_bytes;
    let error = spirula_train::resolve_train_plan(&request).unwrap_err();
    assert_eq!(
        error.context_value(spirula_core::ContextKey::Field),
        Some("device_bytes")
    );
}
