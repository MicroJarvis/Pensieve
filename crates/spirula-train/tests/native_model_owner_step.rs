use std::path::PathBuf;

use spirula_core::{CancelReason, CancelToken, ErrorCode, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    BoundedSamplerTraceSink, DatasetSummary, GpuCapabilitySnapshot,
    NATIVE_MODEL_OWNER_STEP_CONTRACT, NativeModelOwnerBudgets, NativeModelOwnerStep,
    TrainPlanRequest, resolve_train_plan,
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
        ..Default::default()
    }
}

fn plan_for(
    prepared: &PreparedDataset,
    config: TrainConfig,
    gpu: GpuCapabilitySnapshot,
) -> spirula_train::TrainPlan {
    let dataset = prepared.dataset();
    let mut request = TrainPlanRequest::new(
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
        Some(gpu.clone()),
    );
    if !gpu.is_synthetic_host_test() {
        request = request.with_production_gpu_guard();
    }
    resolve_train_plan(&request).unwrap()
}

fn open_gpu() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => Some(ctx),
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {error:?}"
            );
            None
        }
    }
}

fn make_owner(
    gpu: &GpuCapabilitySnapshot,
    budgets: NativeModelOwnerBudgets,
) -> NativeModelOwnerStep {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = owner_config();
    let plan = plan_for(&prepared, config.clone(), gpu.clone());
    NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        budgets,
        &cancel,
    )
    .unwrap()
}

fn gate(actual: &[f32], reference: &[f32], label: &str) {
    assert_eq!(actual.len(), reference.len(), "{label} len");
    let mut worst = 0.0_f32;
    for (i, (a, r)) in actual.iter().zip(reference).enumerate() {
        let tol = 2e-5 + 3e-5 * r.abs();
        let err = (a - r).abs();
        worst = worst.max(err);
        assert!(
            err <= tol,
            "{label}[{i}] actual={a} ref={r} err={err} tol={tol}"
        );
    }
    eprintln!("{label}: worst abs err {worst}");
}

#[test]
fn prepared_colmap_owner_constructs_and_rejects_unsupported_modes() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut bad = owner_config();
    bad.primitive = "2dgs".into();
    let plan = plan_for(&prepared, owner_config(), gpu.clone());
    let err = NativeModelOwnerStep::try_new(
        plan,
        bad,
        prepared.clone(),
        Default::default(),
        Default::default(),
        &cancel,
    )
    .err()
    .expect("primitive rejection");
    assert_eq!(err.code(), ErrorCode::UnimplementedOption);

    let mut fused = owner_config();
    fused.use_fused_proj_bwd_optim = true;
    let plan = plan_for(&prepared, owner_config(), gpu.clone());
    assert!(
        NativeModelOwnerStep::try_new(
            plan,
            fused,
            prepared.clone(),
            Default::default(),
            Default::default(),
            &cancel
        )
        .is_err()
    );

    let mut progressive = owner_config();
    progressive.progressive_resolution = true;
    let plan = plan_for(&prepared, owner_config(), gpu.clone());
    assert!(
        NativeModelOwnerStep::try_new(
            plan,
            progressive,
            prepared.clone(),
            Default::default(),
            Default::default(),
            &cancel
        )
        .is_err()
    );

    let plan = plan_for(&prepared, owner_config(), gpu);
    let mut other = prepared.dataset().clone();
    other.frames[0].c2w[0] += 0.05;
    let changed = PreparedDataset::prepare(other, &cancel).unwrap();
    let err = NativeModelOwnerStep::try_new(
        plan,
        owner_config(),
        changed,
        Default::default(),
        Default::default(),
        &cancel,
    )
    .err()
    .expect("identity mismatch");
    assert_eq!(err.code(), ErrorCode::IntegrityMismatch);
}

#[test]
fn host_budget_rejection_at_construction() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let plan = plan_for(
        &prepared,
        owner_config(),
        GpuCapabilitySnapshot::host_test(),
    );
    let err = NativeModelOwnerStep::try_new(
        plan,
        owner_config(),
        prepared,
        Default::default(),
        NativeModelOwnerBudgets {
            max_host_bytes: 1024,
            max_gpu_bytes: 1 << 20,
        },
        &cancel,
    )
    .err()
    .expect("tiny host budget");
    assert!(matches!(
        err.code(),
        ErrorCode::AllocationFailed | ErrorCode::ValueOutOfRange
    ));
}

#[test]
fn one_real_gpu_step_and_cpu_bias_reference() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut gpu_owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    let mut cpu_owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    assert_eq!(gpu_owner.contract(), NATIVE_MODEL_OWNER_STEP_CONTRACT);
    assert_eq!(gpu_owner.lifecycle().logical_step(), 0);
    assert_eq!(gpu_owner.sampler().cursor, 0);

    let bias = cpu_owner
        .capture_next_device_bias(&mut ctx, &cancel)
        .unwrap();
    let cpu = cpu_owner.execute_cpu(Some(&bias), &cancel).unwrap();
    let gpu_step = gpu_owner.execute_gpu(&mut ctx, &cancel).unwrap();

    assert_eq!(gpu_step.committed_trace_steps, 1);
    assert_eq!(gpu_step.lifecycle_logical_step, 1);
    assert_eq!(gpu_step.sampler_cursor, 1);
    assert_eq!(cpu.sampler_cursor, 1);
    assert_eq!(cpu.lifecycle_logical_step, 1);
    assert_eq!(gpu_step.frame_index, cpu.frame_index);
    assert!(gpu_step.loss_value.is_finite());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    let layout = gpu_owner.model().layout();
    let n = layout.count() * (14 + layout.basis().row_floats());
    let flatten = |means: &[nalgebra::Vector3<f32>]| -> Vec<f32> {
        means[..layout.count()]
            .iter()
            .flat_map(|v| [v.x, v.y, v.z])
            .collect()
    };
    gate(
        &flatten(gpu_owner.model().tensors().means),
        &flatten(cpu_owner.model().tensors().means),
        "means",
    );
    gate(
        &gpu_owner.lifecycle().optimizer().first()[..n],
        &cpu_owner.lifecycle().optimizer().first()[..n],
        "m1",
    );
    gate(
        &gpu_owner.lifecycle().optimizer().second()[..n],
        &cpu_owner.lifecycle().optimizer().second()[..n],
        "m2",
    );
    assert_eq!(gpu_owner.lifecycle().steps(), cpu_owner.lifecycle().steps());
    eprintln!(
        "owner GPU↔CPU(device-bias) one step: frame={} loss_gpu={:.6} loss_cpu={:.6}",
        gpu_step.frame_index, gpu_step.loss_value, cpu.loss_value
    );
}

#[test]
fn two_gpu_steps_progress_ages_and_sampler_once_each() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    let before = owner.lifecycle().steps().to_vec();
    let first = owner.execute_gpu(&mut ctx, &cancel).unwrap();
    let mid = owner.lifecycle().steps().to_vec();
    let second = owner.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(first.committed_trace_steps, 1);
    assert_eq!(second.committed_trace_steps, 2);
    assert_eq!(owner.lifecycle().logical_step(), 2);
    assert_eq!(owner.committed_trace_steps(), 2);
    for (a, b) in before.iter().zip(&mid) {
        assert_eq!(*b, a + 1);
    }
    for (a, b) in mid.iter().zip(owner.lifecycle().steps()) {
        assert_eq!(*b, a + 1);
    }
    // tiny-colmap has one train frame; the second step must wrap the epoch.
    assert!(
        second.sampler_epoch > first.sampler_epoch
            || (second.sampler_epoch == first.sampler_epoch
                && second.sampler_cursor > first.sampler_cursor),
        "expected sampler progress across steps: first=({},{}); second=({},{})",
        first.sampler_epoch,
        first.sampler_cursor,
        second.sampler_epoch,
        second.sampler_cursor
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn cancel_before_submit_leaves_owners_unchanged() {
    let Some(mut ctx) = open_gpu() else { return };
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    let cursor = owner.sampler().cursor;
    let life = owner.lifecycle().owner_fingerprint();
    let stop = CancelToken::new();
    stop.request(CancelReason::User);
    assert!(owner.execute_gpu(&mut ctx, &stop).is_err());
    assert_eq!(owner.sampler().cursor, cursor);
    assert_eq!(owner.lifecycle().owner_fingerprint(), life);
    assert_eq!(owner.committed_trace_steps(), 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn injected_oom_submit_timeout_settle_retry_once() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    let before = owner.lifecycle().owner_fingerprint();
    let cursor = owner.sampler().cursor;

    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(4096),
        current_bytes: Some(0),
        budget_bytes: Some(4095),
    });
    assert!(owner.execute_gpu(&mut ctx, &cancel).is_err());
    assert_eq!(owner.lifecycle().owner_fingerprint(), before);
    assert_eq!(owner.sampler().cursor, cursor);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    ctx.inject_next_submit_error();
    assert!(owner.execute_gpu(&mut ctx, &cancel).is_err());
    assert_eq!(owner.lifecycle().owner_fingerprint(), before);
    assert_eq!(owner.sampler().cursor, cursor);

    ctx.inject_next_wait_timeout();
    assert!(owner.execute_gpu(&mut ctx, &cancel).is_err());
    assert_eq!(owner.lifecycle().owner_fingerprint(), before);
    assert_eq!(owner.sampler().cursor, cursor);
    assert!(ctx.retained_submission_count() > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    let ok = owner.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(ok.committed_trace_steps, 1);
    assert_eq!(ok.lifecycle_logical_step, 1);
    assert_eq!(owner.sampler().cursor, cursor + 1);
    for age in owner.lifecycle().steps() {
        assert_eq!(*age, 1);
    }
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn device_budget_rejection_on_step() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut owner = make_owner(
        &gpu,
        NativeModelOwnerBudgets {
            max_host_bytes: 512 << 20,
            max_gpu_bytes: 1,
        },
    );
    let before = owner.lifecycle().owner_fingerprint();
    assert!(owner.execute_gpu(&mut ctx, &cancel).is_err());
    assert_eq!(owner.lifecycle().owner_fingerprint(), before);
    assert_eq!(owner.sampler().cursor, 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn injected_commit_admit_sink_failure_does_not_start_update() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    let before = owner.lifecycle().owner_fingerprint();
    let cursor = owner.sampler().cursor;
    let epoch = owner.sampler().epoch;
    // Rejecting sink: base retained already equals max, so any event is oversized.
    let rejecting = BoundedSamplerTraceSink::try_new(64, 128).unwrap();
    owner.inject_next_commit_admit_sink(rejecting);
    let err = owner
        .execute_gpu(&mut ctx, &cancel)
        .expect_err("commit admit sink OOM");
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    assert_eq!(owner.lifecycle().owner_fingerprint(), before);
    assert_eq!(owner.sampler().cursor, cursor);
    assert_eq!(owner.sampler().epoch, epoch);
    assert_eq!(owner.committed_trace_steps(), 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    // Retry with a healthy admit sink publishes exactly once.
    let ok = owner.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(ok.committed_trace_steps, 1);
    assert_eq!(ok.lifecycle_logical_step, 1);
    assert_eq!(owner.lifecycle().owner_fingerprint().logical_step, 1);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}
