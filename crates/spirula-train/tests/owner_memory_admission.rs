use spirula_core::{ContextKey, ErrorCode, TrainConfig};
use spirula_render::{TrainingForwardOptions, TrainingRenderBounds};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, PlanBudget, TrainPlan, TrainPlanRequest, TrainableSplat,
    resolve_train_plan,
};

fn request() -> TrainPlanRequest {
    TrainPlanRequest::new(
        TrainConfig {
            sh_degree: 0,
            cap_max: 100,
            ..Default::default()
        },
        DatasetSummary {
            dataset_id: "65-overlap".into(),
            train_images: 1,
            eval_images: 0,
            validation_images: 0,
            point_count: 65,
            max_width: 1,
            max_height: 1,
        },
        Some(GpuCapabilitySnapshot::host_test()),
    )
}

#[test]
fn model_and_pair_memory_use_actual_host_layout_and_render_owner_counts() {
    let plan = resolve_train_plan(&request()).unwrap();
    let memory = plan.memory_breakdown().unwrap();
    let render =
        TrainingRenderBounds::for_shape(1, 1, 65, TrainingForwardOptions::default()).unwrap();
    assert_eq!(
        memory.model_parameter_bytes,
        65 * std::mem::size_of::<TrainableSplat>() as u64
    );
    assert_eq!(
        memory.snapshot_bytes,
        memory.model_parameter_bytes + memory.adam_bytes
    );
    assert!(memory.host_peak_bytes >= memory.snapshot_bytes);
    assert!(
        memory.sort_pair_bytes
            >= render.pair_bound * std::mem::size_of::<spirula_render::TilePair>() as u64
    );
    let rgb = spirula_train::NativeRgbLossBounds::for_shape(1, 1).unwrap();
    let ssim = spirula_train::NativeSsimBounds::for_shape_with_blur(1, 1, true).unwrap();
    assert_eq!(
        memory.device_peak_bytes,
        render
            .forward_gpu_peak_bytes
            .max(render.backward_gpu_peak_bytes)
            .max(rgb.gpu_peak_bytes)
            .max(ssim.gpu_peak_bytes)
    );
}

#[test]
fn total_device_budget_is_not_used_as_a_single_buffer_limit() {
    let mut request = request();
    let render =
        TrainingRenderBounds::for_shape(1, 1, 65, TrainingForwardOptions::default()).unwrap();
    request.gpu.as_mut().unwrap().limits.max_buffer_size = render.max_buffer_bytes;
    request.budget.device_bytes = resolve_train_plan(&request).unwrap().required_device_bytes;
    assert!(request.budget.device_bytes > render.max_buffer_bytes);
    let plan = resolve_train_plan(&request).unwrap();
    assert_eq!(plan.gpu.max_buffer_size, render.max_buffer_bytes);
    assert!(TrainPlan::from_json(&plan.to_json().unwrap()).is_ok());
    request.gpu.as_mut().unwrap().limits.max_buffer_size -= 1;
    assert_eq!(
        resolve_train_plan(&request).unwrap_err().code(),
        ErrorCode::NoAdapter
    );
}

#[test]
fn all_buffers_fit_while_stage_total_exceeds_adapter_single_buffer_limit() {
    let mut request = request();
    request.dataset.max_width = 17;
    request.dataset.max_height = 9;
    let render =
        TrainingRenderBounds::for_shape(17, 9, 65, TrainingForwardOptions::default()).unwrap();
    let ssim = spirula_train::NativeSsimBounds::for_shape_with_blur(17, 9, true).unwrap();
    let max_buffer = render.max_buffer_bytes.max(ssim.gpu_scratch_bytes);
    request.gpu.as_mut().unwrap().limits.max_buffer_size = max_buffer;
    let plan = resolve_train_plan(&request).unwrap();
    assert!(plan.required_device_bytes > plan.gpu.max_buffer_size);
    assert_eq!(
        plan.memory_breakdown().unwrap().max_buffer_bytes,
        max_buffer
    );
    assert_eq!(
        TrainPlan::from_json(&plan.to_json().unwrap()).unwrap(),
        plan
    );
}

#[test]
fn host_and_device_admission_enforce_exact_owner_boundary() {
    let mut request = request();
    let plan = resolve_train_plan(&request).unwrap();
    let memory = plan.memory_breakdown().unwrap();
    request.budget = PlanBudget {
        host_bytes: memory.host_peak_bytes,
        device_bytes: memory.device_peak_bytes,
    };
    assert!(resolve_train_plan(&request).is_ok());
    for field in ["host_bytes", "device_bytes"] {
        let mut insufficient = request.clone();
        if field == "host_bytes" {
            insufficient.budget.host_bytes -= 1;
        } else {
            insufficient.budget.device_bytes -= 1;
        }
        let error = resolve_train_plan(&insufficient).unwrap_err();
        assert_eq!(error.context_value(ContextKey::Field), Some(field));
    }
}

#[test]
fn source_points_are_not_silently_truncated_to_cap_max_in_resource_math() {
    let mut request = request();
    request.config.cap_max = 2;
    let plan = resolve_train_plan(&request).unwrap();
    assert_eq!(
        plan.memory_breakdown().unwrap().model_parameter_bytes,
        65 * std::mem::size_of::<TrainableSplat>() as u64
    );
}

#[test]
fn payload_scope_is_versioned_and_cannot_be_omitted_or_relabelled() {
    let plan = resolve_train_plan(&request()).unwrap();
    assert_eq!(plan.schema_version, 6);
    assert_eq!(
        plan.memory_contract(),
        Some(spirula_train::TRAIN_PLAN_MEMORY_CONTRACT)
    );
    assert!(plan.native_init_facts().is_some());
    for tag in [
        None,
        Some("full-training-memory"),
        Some("existing-sh0-step-payload-v0"),
        Some("existing-sh0-step-payload-v1"),
        Some("existing-sh0-configured-loss-snapshot-v2"),
        Some("existing-sh0-gpu-loss-snapshot-v3"),
    ] {
        let mut payload: serde_json::Value =
            serde_json::from_str(&plan.to_json().unwrap()).unwrap();
        match tag {
            Some(value) => payload["memory_contract"] = value.into(),
            None => {
                payload.as_object_mut().unwrap().remove("memory_contract");
            }
        }
        let error = TrainPlan::from_json(&payload.to_string()).unwrap_err();
        assert_eq!(
            error.context_value(ContextKey::Field),
            Some("memory_contract")
        );
        assert_eq!(error.code(), ErrorCode::UnsupportedVersion);
    }
}

#[test]
fn exact_admitted_device_budget_runs_real_training_step_and_releases_resources() {
    use spirula_core::{CancelToken, GaussianSplat, Quat, Vec3};
    use spirula_gpu::{CapabilityRequest, GpuContext};
    use spirula_io::{ColmapLoadConfig, LoadedRgbFrame, load_colmap_dataset};
    use spirula_train::{AdamOptions, GpuTrainingStep, LossOptions, StepSchedule, TrainingStep};
    let mut context = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(context) => context,
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "GPU required: {error:?}"
            );
            return;
        }
    };
    let mut request = request();
    request.dataset.max_width = 17;
    request.dataset.max_height = 9;
    request.gpu = Some(GpuCapabilitySnapshot::from_device_report(
        context.report().unwrap(),
    ));
    let initial = resolve_train_plan(&request).unwrap();
    let memory = initial.memory_breakdown().unwrap();
    request.budget = PlanBudget {
        host_bytes: memory.host_peak_bytes,
        device_bytes: memory.device_peak_bytes,
    };
    let plan = resolve_train_plan(&request.with_production_gpu_guard()).unwrap();
    context.set_resource_budget(Some(memory.device_peak_bytes));
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/datasets/tiny-colmap");
    let mut dataset = load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap();
    let meta = &mut dataset.frames[0];
    meta.width = 17;
    meta.height = 9;
    meta.intrins = [16.0, 16.0, 8.5, 4.5];
    // The test supplies its own coincident model; poses use the render contract.
    meta.c2w = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let frame = LoadedRgbFrame {
        frame_index: 0,
        image_id: meta.image_id,
        width: 17,
        height: 9,
        path: meta.path.clone(),
        rgb: vec![128; 17 * 9 * 3],
    };
    let splat = GaussianSplat::try_new(
        Vec3::new(0.0, 0.0, -2.0),
        Quat::identity(),
        Vec3::zeros(),
        -3.0,
        Vec3::repeat(0.1),
    )
    .unwrap();
    let mut step = GpuTrainingStep::new(
        context,
        vec![splat; 65],
        LossOptions::default(),
        AdamOptions::default(),
    )
    .unwrap();
    let before = step.parameters.clone();
    let result = step
        .execute(
            &plan,
            &dataset,
            &[frame],
            StepSchedule {
                step: 0,
                total_steps: 1,
                lr_max_steps: 1,
                epoch: 0,
                evaluate_after: false,
                kernel_host_byte_budget: memory.host_peak_bytes,
            },
            &CancelToken::new(),
        )
        .unwrap();
    assert_eq!(step.adam.step, 1);
    assert!(result.loss.is_finite());
    assert_ne!(step.parameters, before);
    let accounting = step.context.resource_accounting();
    assert!(accounting.peak_bytes <= memory.device_peak_bytes);
    assert_eq!(accounting.current_bytes, 0);
    eprintln!(
        "owner budget host={} device={} max_buffer={} actual_gpu_peak={}",
        memory.host_peak_bytes,
        memory.device_peak_bytes,
        memory.max_buffer_bytes,
        accounting.peak_bytes
    );
}
