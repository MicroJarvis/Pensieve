use std::path::PathBuf;

use spirula_core::{CancelToken, ContextKey, ErrorCode, GaussianSplat, Quat, TrainConfig, Vec3};
use spirula_gpu::{BufferDesc, BufferUsage, CapabilityRequest, GpuContext, ResourceLabel};
use spirula_io::{ColmapLoadConfig, LoadedRgbFrame, ParsedDataset, load_colmap_dataset};
use spirula_train::{
    AdamOptions, DatasetSummary, GpuCapabilitySnapshot, GpuTrainingStep, LossOptions, StepSchedule,
    TrainPlan, TrainPlanRequest, TrainingStep, resolve_train_plan,
};

fn setup() -> Option<(GpuTrainingStep, TrainPlan, ParsedDataset, LoadedRgbFrame)> {
    setup_with_config(TrainConfig {
        sh_degree: 0,
        ..TrainConfig::default()
    })
}

fn setup_with_config(
    config: TrainConfig,
) -> Option<(GpuTrainingStep, TrainPlan, ParsedDataset, LoadedRgbFrame)> {
    let context = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(context) => context,
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {error:?}"
            );
            return None;
        }
    };
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    let mut dataset = load_colmap_dataset(&path, &ColmapLoadConfig::default(), None).unwrap();
    // Use the renderer's camera convention explicitly rather than relying on
    // the COLMAP boundary's axis conversion for this synthetic test model.
    dataset.frames[0].c2w = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let meta = &dataset.frames[0];
    let frame = LoadedRgbFrame {
        frame_index: 0,
        image_id: meta.image_id,
        width: meta.width,
        height: meta.height,
        path: meta.path.clone(),
        rgb: vec![128; meta.width as usize * meta.height as usize * 3],
    };
    let mut request = TrainPlanRequest::new(
        config,
        DatasetSummary {
            dataset_id: "budget-regression".into(),
            train_images: dataset.split.train.len() as u64,
            eval_images: dataset.split.eval.len() as u64,
            validation_images: dataset.split.validation.len() as u64,
            point_count: dataset.points.num() as u64,
            max_width: meta.width,
            max_height: meta.height,
        },
        Some(GpuCapabilitySnapshot::from_device_report(
            context.report().unwrap(),
        )),
    );
    request.budget.device_bytes = resolve_train_plan(&request).unwrap().required_device_bytes;
    let plan = resolve_train_plan(&request).unwrap();
    let xyz = dataset.points.points[0].xyz;
    let splat = GaussianSplat::try_new(
        // This fixture camera is at the origin; keep the test model in view
        // so budget/retry tests exercise real raster and parameter gradients.
        Vec3::new(xyz[0], xyz[1], -2.0),
        Quat::identity(),
        Vec3::repeat(-1.0),
        -1.0,
        Vec3::zeros(),
    )
    .unwrap();
    let step = GpuTrainingStep::new(
        context,
        vec![splat, splat],
        LossOptions::default(),
        AdamOptions::default(),
    )
    .unwrap();
    Some((step, plan, dataset, frame))
}

fn schedule(host_bytes: u64) -> StepSchedule {
    StepSchedule {
        step: 0,
        total_steps: 1,
        lr_max_steps: 1,
        epoch: 0,
        evaluate_after: false,
        kernel_host_byte_budget: host_bytes,
    }
}

#[test]
fn exhausted_kernel_host_budget_rejects_before_gpu_work_and_can_retry() {
    let Some((mut step, plan, dataset, frame)) = setup() else {
        return;
    };
    let parameters = step.parameters.clone();
    let adam = step.adam.clone();
    let before = step.context.resource_accounting();
    let error = step
        .execute(
            &plan,
            &dataset,
            std::slice::from_ref(&frame),
            schedule(1),
            &CancelToken::new(),
        )
        .unwrap_err();
    assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(error.context_value(ContextKey::Field), Some("host_bytes"));
    assert_eq!(step.parameters, parameters);
    assert_eq!(step.adam, adam);
    assert_eq!(
        step.context.resource_accounting().peak_bytes,
        before.peak_bytes
    );
    step.execute(
        &plan,
        &dataset,
        &[frame],
        schedule(plan.budget.host_bytes),
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(step.adam.step, 1);
    assert_eq!(step.context.resource_accounting().current_bytes, 0);
}

#[test]
fn total_device_budget_includes_existing_live_buffers() {
    let Some((mut step, plan, dataset, frame)) = setup() else {
        return;
    };
    let live = step
        .context
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:train:buffer:budget-test").unwrap(),
            size: plan.budget.device_bytes - 4,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let parameters = step.parameters.clone();
    let adam = step.adam.clone();
    let before = step.context.resource_accounting();
    assert!(
        step.execute(
            &plan,
            &dataset,
            std::slice::from_ref(&frame),
            schedule(plan.budget.host_bytes),
            &CancelToken::new()
        )
        .is_err()
    );
    assert_eq!(step.parameters, parameters);
    assert_eq!(step.adam, adam);
    assert_eq!(
        step.context.resource_accounting().peak_bytes,
        before.peak_bytes
    );
    drop(live);
    step.execute(
        &plan,
        &dataset,
        &[frame],
        schedule(plan.budget.host_bytes),
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(step.adam.step, 1);
    assert_eq!(step.context.resource_accounting().current_bytes, 0);
}

#[test]
fn spare_parameter_capacity_is_charged_before_work() {
    let Some((mut step, plan, dataset, frame)) = setup() else {
        return;
    };
    step.parameters.reserve_exact(100_000);
    let actual_parameter_bytes =
        (step.parameters.capacity() * std::mem::size_of::<spirula_train::TrainableSplat>()) as u64;
    let parameters = step.parameters.clone();
    let adam = step.adam.clone();
    let before = step.context.resource_accounting();
    let error = step
        .execute(
            &plan,
            &dataset,
            &[frame],
            schedule(actual_parameter_bytes - 1),
            &CancelToken::new(),
        )
        .unwrap_err();
    assert_eq!(error.context_value(ContextKey::Field), Some("host_bytes"));
    assert_eq!(step.parameters, parameters);
    assert_eq!(step.adam, adam);
    assert_eq!(
        step.context.resource_accounting().peak_bytes,
        before.peak_bytes
    );
}

#[test]
fn cancellation_and_invalid_rgb_reject_without_model_commit_or_gpu_allocation() {
    let Some((mut step, plan, dataset, mut frame)) = setup() else {
        return;
    };
    let parameters = step.parameters.clone();
    let adam = step.adam.clone();
    let before = step.context.resource_accounting();
    let cancel = CancelToken::new();
    cancel.request(spirula_core::CancelReason::User);
    let error = step
        .execute(
            &plan,
            &dataset,
            std::slice::from_ref(&frame),
            schedule(1),
            &cancel,
        )
        .unwrap_err();
    assert_eq!(error.code(), ErrorCode::Canceled);
    frame.rgb.pop();
    let error = step
        .execute(
            &plan,
            &dataset,
            &[frame],
            schedule(plan.budget.host_bytes),
            &CancelToken::new(),
        )
        .unwrap_err();
    assert_eq!(error.code(), ErrorCode::InvalidArgument);
    assert_eq!(step.parameters, parameters);
    assert_eq!(step.adam, adam);
    assert_eq!(
        step.context.resource_accounting().peak_bytes,
        before.peak_bytes
    );
}

#[test]
fn loss_budget_includes_live_forward_and_staging_and_failure_can_retry() {
    let Some((mut step, plan, dataset, frame)) = setup() else {
        return;
    };
    let weights = spirula_train::resolve_native_default_loss_weights(
        &spirula_core::LoadedTrainConfig::parse(&plan.config)
            .unwrap()
            .config,
    )
    .unwrap();
    assert!(weights.ssim_lambda > 0.0);
    let rgb = spirula_train::NativeRgbLossBounds::for_shape(frame.width, frame.height).unwrap();
    let ssim = spirula_train::NativeSsimBounds::for_shape_with_blur(
        frame.width,
        frame.height,
        weights.blur_tolerance > 0.0,
    )
    .unwrap();
    // The graph fits this budget on its own. It cannot also cover the model,
    // request, saved GPU forward output, f64 target and f32 conversion buffers.
    let pixels = u64::from(frame.width) * u64::from(frame.height);
    let ssim_peak = ssim
        .host_peak_bytes_with_external_gradients(pixels)
        .unwrap();
    let graph_only = rgb.host_peak_bytes.max(rgb.retained_host_bytes + ssim_peak);
    let parameters = step.parameters.clone();
    let adam = step.adam.clone();
    let error = step
        .execute(
            &plan,
            &dataset,
            std::slice::from_ref(&frame),
            schedule(graph_only),
            &CancelToken::new(),
        )
        .unwrap_err();
    assert_eq!(error.context_value(ContextKey::Field), Some("host_bytes"));
    assert_eq!(step.parameters, parameters);
    assert_eq!(step.adam, adam);
    let account = step.context.resource_accounting();
    assert!(
        account.peak_bytes > 0,
        "failure must exercise loss after GPU forward"
    );
    assert_eq!(account.current_bytes, 0);
    step.execute(
        &plan,
        &dataset,
        &[frame],
        schedule(plan.budget.host_bytes),
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(step.adam.step, 1);
    assert_eq!(step.context.resource_accounting().current_bytes, 0);
}

#[test]
fn configured_l1_and_l2_change_two_step_gpu_trajectory_and_moments() {
    let config = TrainConfig {
        sh_degree: 0,
        l1_weight: 1.0,
        l2_weight: 0.0,
        l1_weight_y: 0.0,
        l2_weight_y: 0.0,
        l2_weight_u: 0.0,
        l2_weight_v: 0.0,
        ssim_lambda: 0.0,
        ..Default::default()
    };
    let Some((mut l1, l1_plan, dataset, frame)) = setup_with_config(config.clone()) else {
        return;
    };
    let (mut l2, l2_plan, _, _) = setup_with_config(TrainConfig {
        l1_weight: 0.0,
        l2_weight: 1.0,
        ..config
    })
    .unwrap();
    let initial = l1.parameters.clone();
    let mut losses = [Vec::new(), Vec::new()];
    for index in 0..2 {
        for (kind, (step, plan)) in [(&mut l1, &l1_plan), (&mut l2, &l2_plan)]
            .into_iter()
            .enumerate()
        {
            let result = step
                .execute(
                    plan,
                    &dataset,
                    std::slice::from_ref(&frame),
                    StepSchedule {
                        step: index,
                        total_steps: 2,
                        ..schedule(plan.budget.host_bytes)
                    },
                    &CancelToken::new(),
                )
                .unwrap();
            losses[kind].push(result.loss);
            assert_eq!(step.adam.step, index + 1);
            assert_eq!(step.context.resource_accounting().current_bytes, 0);
        }
    }
    assert_ne!(losses[0], losses[1]);
    assert_ne!(l1.parameters, initial);
    assert_ne!(l2.parameters, initial);
    assert_ne!(l1.parameters, l2.parameters);
    assert_ne!(l1.adam, l2.adam);
}
