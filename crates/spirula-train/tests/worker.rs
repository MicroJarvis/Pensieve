use std::path::PathBuf;
use std::sync::mpsc::sync_channel;

use spirula_core::{CancelReason, CancelToken, DomainError, ErrorCode, TrainConfig};
use spirula_io::{
    BoundedLoaderConfig, ColmapLoadConfig, LoadedRgbFrame, ParsedDataset, SamplerState,
    TempHarness, load_colmap_dataset,
};
use spirula_train::{
    AdamOptions, CpuTrainingStep, DatasetSummary, GpuCapabilitySnapshot, GpuTrainingStep,
    LossOptions, StepSchedule, TrainPlan, TrainingCheckpoint, TrainingStep, TrainingStepResult,
    TrainingWorker, TrainingWorkerOptions, resolve_train_plan_from_config,
};

fn dataset() -> ParsedDataset {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    let mut ds = load_colmap_dataset(&path, &ColmapLoadConfig::default(), None).unwrap();
    let first = ds.frames[0].clone();
    for id in 2..=3 {
        let mut frame = first.clone();
        frame.image_id = id;
        ds.frames.push(frame);
    }
    ds.split.train = vec![0, 1, 2];
    ds
}

#[test]
fn cpu_step_chains_forward_loss_vjp_and_adam_update() {
    use spirula_core::{GaussianSplat, Vec3, try_quat_wxyz};
    let ds = dataset();
    let point = ds.points.points[0].xyz;
    let mut worker = TrainingWorker::new(21, plan(&ds, 1), ds, options()).unwrap();
    let initial = GaussianSplat::try_new(
        Vec3::new(point[0], point[1], point[2]),
        try_quat_wxyz(1.0, 0.0, 0.0, 0.0).unwrap(),
        Vec3::new(-1.0, -1.0, -1.0),
        -1.0,
        Vec3::new(0.0, 0.0, 0.0),
    )
    .unwrap();
    let mut step = CpuTrainingStep::new(
        vec![initial],
        LossOptions::default(),
        AdamOptions {
            means_lr: 0.01,
            ..AdamOptions::default()
        },
    )
    .unwrap();
    let before = step.parameters.clone();
    let (tx, _rx) = sync_channel(1);
    let report = worker.run(&mut step, &CancelToken::new(), &tx).unwrap();
    assert_eq!(report.final_progress.snapshot.step, 1);
    assert_eq!(step.adam.step, 1);
    assert!(report.final_progress.snapshot.metrics[0].value.is_finite());
    let _ = before;
}

#[test]
fn gpu_step_chains_forward_backward_and_host_adam() {
    use spirula_core::{GaussianSplat, Vec3, try_quat_wxyz};
    use spirula_gpu::{CapabilityRequest, GpuContext};
    let context = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(context) => context,
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {error:?}"
            );
            return;
        }
    };
    let ds = dataset();
    let point = ds.points.points[0].xyz;
    let mut worker = TrainingWorker::new(22, plan(&ds, 1), ds, options()).unwrap();
    let initial = GaussianSplat::try_new(
        Vec3::new(point[0], point[1], point[2]),
        try_quat_wxyz(1.0, 0.0, 0.0, 0.0).unwrap(),
        Vec3::new(-1.0, -1.0, -1.0),
        -1.0,
        Vec3::new(0.0, 0.0, 0.0),
    )
    .unwrap();
    let mut step = GpuTrainingStep::new(
        context,
        vec![initial],
        LossOptions::default(),
        AdamOptions {
            means_lr: 0.01,
            ..AdamOptions::default()
        },
    )
    .unwrap();
    let (tx, _rx) = sync_channel(1);
    let report = worker.run(&mut step, &CancelToken::new(), &tx).unwrap();
    assert_eq!(report.final_progress.snapshot.step, 1);
    assert_eq!(step.adam.step, 1);
    assert_eq!(step.context.resource_accounting().current_bytes, 0);
}

#[test]
fn parsed_dataset_runs_real_gpu_training_slice() {
    use spirula_train::run_gpu_dataset;
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    let dataset = load_colmap_dataset(&path, &ColmapLoadConfig::default(), None).unwrap();
    let result = run_gpu_dataset(dataset, TrainConfig::default(), 1, 1, &CancelToken::new());
    match result {
        Ok(result) => {
            assert_eq!(result.progress.snapshot.step, 1);
            assert_eq!(result.parameters.len(), 4);
            let dataset = load_colmap_dataset(&path, &ColmapLoadConfig::default(), None).unwrap();
            let mut context =
                spirula_gpu::GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default())
                    .unwrap();
            let image = spirula_train::render_gpu_parameters(
                &mut context,
                &result.parameters,
                &dataset,
                0,
                &CancelToken::new(),
            )
            .unwrap();
            assert_eq!(image.pixels.len(), (image.width * image.height) as usize);
            assert_eq!(context.resource_accounting().current_bytes, 0);
        }
        Err(error) => assert!(
            std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
            "required GPU training failed: {error:?}"
        ),
    }
}

fn plan(ds: &ParsedDataset, steps: i32) -> TrainPlan {
    resolve_train_plan_from_config(
        TrainConfig {
            num_iterations: steps,
            // Keep LR horizon distinct from the short worker stop count.
            max_steps: Some(30_000),
            max_train_batch_size: 2,
            eval_interval: 2,
            sh_degree: 0,
            cap_max: 1000,
            ..TrainConfig::default()
        },
        DatasetSummary {
            dataset_id: "worker-tiny-three-images".into(),
            train_images: ds.split.train.len() as u64,
            eval_images: ds.split.eval.len() as u64,
            validation_images: ds.split.validation.len() as u64,
            point_count: ds.points.num() as u64,
            max_width: ds.frames.iter().map(|f| f.width).max().unwrap(),
            max_height: ds.frames.iter().map(|f| f.height).max().unwrap(),
        },
        Some(GpuCapabilitySnapshot::host_test()),
    )
    .unwrap()
}

fn options() -> TrainingWorkerOptions {
    TrainingWorkerOptions {
        batch_size: 2,
        loader: BoundedLoaderConfig {
            cache_byte_cap: 1 << 20,
            in_flight_decode_byte_cap: 1 << 20,
            worker_count: 1,
            seed: 42,
            ..BoundedLoaderConfig::default()
        },
    }
}

#[derive(Default)]
struct FakeStep {
    calls: Vec<(StepSchedule, Vec<usize>)>,
    fail: bool,
    cancel_before_commit: bool,
    cancel_after_commit: bool,
    invalid_result: bool,
}
impl TrainingStep for FakeStep {
    fn execute(
        &mut self,
        _: &TrainPlan,
        _: &ParsedDataset,
        frames: &[LoadedRgbFrame],
        schedule: StepSchedule,
        cancel: &CancelToken,
    ) -> Result<TrainingStepResult, DomainError> {
        assert!(schedule.kernel_host_byte_budget > 0);
        assert_eq!(schedule.lr_max_steps, 30_000);
        assert!(schedule.total_steps < schedule.lr_max_steps);
        assert!(
            frames
                .iter()
                .all(|f| f.rgb.len() == f.width as usize * f.height as usize * 3)
        );
        if self.fail {
            return Err(DomainError::try_new(
                ErrorCode::SubmitFailed,
                "test step failed before commit",
            )
            .unwrap());
        }
        if self.cancel_before_commit {
            cancel.request(CancelReason::User);
        }
        cancel.check()?;
        self.calls
            .push((schedule, frames.iter().map(|f| f.frame_index).collect()));
        if self.cancel_after_commit {
            cancel.request(CancelReason::User);
        }
        Ok(TrainingStepResult {
            loss: if self.invalid_result {
                f64::NAN
            } else {
                1.0 / (schedule.step + 1) as f64
            },
            splats: 4,
        })
    }
}

#[test]
fn bounded_batches_roll_epochs_and_report_committed_schedule() {
    let ds = dataset();
    let mut worker = TrainingWorker::new(17, plan(&ds, 4), ds, options()).unwrap();
    let mut fake = FakeStep::default();
    let (tx, rx) = sync_channel(1);
    let report = worker.run(&mut fake, &CancelToken::new(), &tx).unwrap();
    assert_eq!(
        fake.calls
            .iter()
            .map(|(s, f)| (s.step, s.epoch, f.len(), s.evaluate_after))
            .collect::<Vec<_>>(),
        vec![
            (0, 0, 2, false),
            (1, 0, 1, true),
            (2, 1, 2, false),
            (3, 1, 1, true)
        ]
    );
    for epoch in 0..2 {
        let mut indices: Vec<_> = fake
            .calls
            .iter()
            .filter(|(s, _)| s.epoch == epoch)
            .flat_map(|(_, v)| v)
            .copied()
            .collect();
        indices.sort_unstable();
        assert_eq!(indices, vec![0, 1, 2]);
    }
    assert_eq!(report.final_progress.snapshot.step, 4);
    assert_eq!(report.final_progress.run_tag, 17);
    assert_eq!(report.dropped_progress, 3);
    assert_eq!(rx.try_recv().unwrap().snapshot.step, 1);
    assert_eq!(worker.sampler().epoch, 1);
    assert_eq!(worker.sampler().cursor, 3);
    assert!(
        worker
            .advance(&mut fake, &CancelToken::new())
            .unwrap()
            .is_none()
    );
    assert_eq!(fake.calls.len(), 4);
    assert!(worker.loader_metrics().cache_bytes <= 1 << 20);
}

#[test]
fn execution_failure_and_cancellation_preserve_sampling_then_retry() {
    let ds = dataset();
    let mut worker = TrainingWorker::new(3, plan(&ds, 2), ds, options()).unwrap();
    let initial = worker.sampler().clone();
    let mut fake = FakeStep {
        fail: true,
        ..Default::default()
    };
    assert_eq!(
        worker
            .advance(&mut fake, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::SubmitFailed
    );
    assert_eq!(worker.sampler(), &initial);
    assert_eq!(worker.completed_steps(), 0);
    fake.fail = false;
    fake.cancel_before_commit = true;
    assert_eq!(
        worker
            .advance(&mut fake, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    assert_eq!(worker.sampler(), &initial);
    fake.cancel_before_commit = false;
    let progress = worker
        .advance(&mut fake, &CancelToken::new())
        .unwrap()
        .unwrap();
    assert_eq!(fake.calls[0].1, initial.frame_indices[..2]);
    assert_eq!(progress.snapshot.step, 1);
}

#[test]
fn resume_restores_sampler_and_step_boundary_before_next_update() {
    let ds = dataset();
    let mut worker = TrainingWorker::new(31, plan(&ds, 4), ds.clone(), options()).unwrap();
    let mut fake = FakeStep::default();
    worker.advance(&mut fake, &CancelToken::new()).unwrap();
    let sampler = worker.sampler().clone();
    let restored = TrainingWorker::new(32, plan(&ds, 4), ds, options())
        .unwrap()
        .resume_from_state(sampler.clone(), 1)
        .unwrap();
    assert_eq!(restored.completed_steps(), 1);
    assert_eq!(restored.sampler(), &sampler);
    assert_eq!(restored.latest().snapshot.step, 1);
    let mut wrong_order = sampler.clone();
    wrong_order.frame_indices.swap(0, 1);
    let error = TrainingWorker::new(34, plan(&dataset(), 4), dataset(), options())
        .unwrap()
        .resume_from_state(wrong_order, 1)
        .err()
        .unwrap();
    assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
    assert_eq!(
        error.context_value(spirula_core::ContextKey::Field),
        Some("sampler")
    );
    let mut restored = restored;
    restored.advance(&mut fake, &CancelToken::new()).unwrap();
    assert_eq!(restored.completed_steps(), 2);
    assert!(
        TrainingWorker::new(33, plan(&dataset(), 4), dataset(), options())
            .unwrap()
            .resume_from_state(SamplerState::new(9, &[0, 99]).unwrap(), 1)
            .is_err()
    );
}

#[test]
fn checkpoint_n_plus_m_resume_matches_uninterrupted_cpu_worker() {
    use spirula_core::{GaussianSplat, Vec3, try_quat_wxyz};

    let ds = dataset();
    let train_plan = plan(&ds, 4);
    let point = ds.points.points[0].xyz;
    let initial = GaussianSplat::try_new(
        Vec3::new(point[0], point[1], point[2]),
        try_quat_wxyz(1.0, 0.0, 0.0, 0.0).unwrap(),
        Vec3::new(-1.0, -1.0, -1.0),
        -1.0,
        Vec3::new(0.0, 0.0, 0.0),
    )
    .unwrap();

    let mut uninterrupted_worker =
        TrainingWorker::new(41, train_plan.clone(), ds.clone(), options()).unwrap();
    let mut uninterrupted_step = CpuTrainingStep::new(
        vec![initial],
        LossOptions::default(),
        AdamOptions {
            means_lr: 0.01,
            ..AdamOptions::default()
        },
    )
    .unwrap();
    for _ in 0..4 {
        uninterrupted_worker
            .advance(&mut uninterrupted_step, &CancelToken::new())
            .unwrap();
    }

    let mut partial_worker =
        TrainingWorker::new(42, train_plan.clone(), ds.clone(), options()).unwrap();
    let mut partial_step = CpuTrainingStep::new(
        vec![initial],
        LossOptions::default(),
        AdamOptions {
            means_lr: 0.01,
            ..AdamOptions::default()
        },
    )
    .unwrap();
    for _ in 0..2 {
        partial_worker
            .advance(&mut partial_step, &CancelToken::new())
            .unwrap();
    }

    let harness = TempHarness::new().unwrap();
    let path = harness.path().join("n-plus-m.checkpoint.json");
    TrainingCheckpoint::new(
        &train_plan,
        partial_worker.sampler().clone(),
        partial_step.parameters.clone(),
        partial_step.adam.clone(),
    )
    .unwrap()
    .save(&path, &train_plan, &CancelToken::new())
    .unwrap();

    let checkpoint = TrainingCheckpoint::load(&path, &train_plan, &CancelToken::new()).unwrap();
    let mut resumed_worker = TrainingWorker::new(43, train_plan, ds, options())
        .unwrap()
        .resume_from_state(checkpoint.sampler.clone(), checkpoint.adam.step)
        .unwrap();
    let mut resumed_step = CpuTrainingStep {
        parameters: checkpoint.parameters,
        adam: checkpoint.adam,
        loss: LossOptions::default(),
        adam_options: AdamOptions {
            means_lr: 0.01,
            ..AdamOptions::default()
        },
        thresholds: Default::default(),
    };
    for _ in 0..2 {
        resumed_worker
            .advance(&mut resumed_step, &CancelToken::new())
            .unwrap();
    }

    assert_eq!(resumed_step.parameters, uninterrupted_step.parameters);
    assert_eq!(resumed_step.adam, uninterrupted_step.adam);
    assert_eq!(resumed_worker.sampler(), uninterrupted_worker.sampler());
    assert_eq!(resumed_worker.completed_steps(), 4);
}

#[test]
fn cancellation_after_commit_counts_step_and_never_waits_for_progress() {
    let ds = dataset();
    let mut worker = TrainingWorker::new(4, plan(&ds, 5), ds, options()).unwrap();
    let mut fake = FakeStep {
        cancel_after_commit: true,
        ..Default::default()
    };
    let (tx, _slow_consumer) = sync_channel(0);
    assert_eq!(
        worker
            .run(&mut fake, &CancelToken::new(), &tx)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    assert_eq!(worker.completed_steps(), 1);
    assert_eq!(worker.sampler().cursor, 2);
    assert_eq!(worker.latest().snapshot.step, 1);
    assert_eq!(fake.calls.len(), 1);
}

#[test]
fn invalid_commit_acknowledgement_stops_worker_without_repeating_update() {
    let ds = dataset();
    let mut worker = TrainingWorker::new(4, plan(&ds, 3), ds, options()).unwrap();
    let mut fake = FakeStep {
        invalid_result: true,
        ..Default::default()
    };
    assert_eq!(
        worker
            .advance(&mut fake, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    assert_eq!(worker.completed_steps(), 1);
    assert_eq!(worker.sampler().cursor, 2);
    assert_eq!(
        worker
            .advance(&mut fake, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::InvalidState
    );
    assert_eq!(fake.calls.len(), 1);
}

#[test]
fn final_committed_step_wins_over_late_cancel() {
    let ds = dataset();
    let mut worker = TrainingWorker::new(4, plan(&ds, 1), ds, options()).unwrap();
    let mut fake = FakeStep {
        cancel_after_commit: true,
        ..Default::default()
    };
    let (tx, _rx) = sync_channel(0);
    let report = worker.run(&mut fake, &CancelToken::new(), &tx).unwrap();
    assert_eq!(report.final_progress.snapshot.step, 1);
    assert_eq!(fake.calls.len(), 1);
}

#[test]
fn disconnected_consumers_and_distinct_run_progress_preserve_worker_identity() {
    let ds = dataset();
    let mut old = TrainingWorker::new(10, plan(&ds, 1), ds.clone(), options()).unwrap();
    let mut next = TrainingWorker::new(11, plan(&ds, 2), ds, options()).unwrap();
    let (tx, rx) = sync_channel(1);
    old.run(&mut FakeStep::default(), &CancelToken::new(), &tx)
        .unwrap();
    let late = rx.recv().unwrap();
    assert_ne!(late.run_tag, next.latest().run_tag);
    assert_eq!(next.completed_steps(), 0);
    drop(rx);
    let report = next
        .run(&mut FakeStep::default(), &CancelToken::new(), &tx)
        .unwrap();
    assert_eq!(report.dropped_progress, 2);
    assert_eq!(report.final_progress.snapshot.step, 2);
}

#[test]
fn invalid_plan_dataset_split_and_aggregate_budget_fail_before_execution() {
    let ds = dataset();
    let mut bad = plan(&ds, 2);
    bad.resolved.iterations += 1;
    assert!(TrainingWorker::new(1, bad, ds.clone(), options()).is_err());
    let mut changed = ds.clone();
    changed.frames[0].width += 1;
    assert!(TrainingWorker::new(1, plan(&ds, 2), changed, options()).is_err());
    let mut duplicate = ds.clone();
    duplicate.split.train[1] = duplicate.split.train[0];
    assert!(TrainingWorker::new(1, plan(&duplicate, 2), duplicate, options()).is_err());
    let mut oversized = options();
    oversized.batch_size = 3;
    assert!(TrainingWorker::new(1, plan(&ds, 2), ds.clone(), oversized).is_err());
    let mut oversized = options();
    oversized.loader.cache_byte_cap = u64::MAX;
    assert!(TrainingWorker::new(1, plan(&ds, 2), ds, oversized).is_err());
}

#[test]
fn eval_mode_all_keeps_reference_train_eval_overlap() {
    let mut ds = dataset();
    ds.split.eval = ds.split.train.clone();
    assert!(TrainingWorker::new(1, plan(&ds, 1), ds, options()).is_ok());
}

#[test]
fn partial_batch_decode_failure_keeps_entire_committed_cursor() {
    let mut ds = dataset();
    let harness = spirula_io::TempHarness::new().unwrap();
    // Arrange one good decode followed by a malformed image in sampler order.
    let order = spirula_io::SamplerState::from_dataset(&ds, 42)
        .unwrap()
        .frame_indices;
    let malformed = harness.path().join("broken.png");
    std::fs::write(&malformed, b"not an image").unwrap();
    ds.frames[order[1]].path = malformed.clone();
    let original = ds.frames[order[0]].path.clone();
    let mut worker = TrainingWorker::new(1, plan(&ds, 1), ds, options()).unwrap();
    let initial = worker.sampler().clone();
    let mut fake = FakeStep::default();
    assert!(worker.advance(&mut fake, &CancelToken::new()).is_err());
    assert_eq!(worker.sampler(), &initial);
    assert_eq!(worker.completed_steps(), 0);
    assert!(fake.calls.is_empty());
    std::fs::copy(original, malformed).unwrap();
    assert!(worker.retry_failed_frame(order[1]).unwrap());
    worker
        .advance(&mut fake, &CancelToken::new())
        .unwrap()
        .unwrap();
    assert_eq!(fake.calls[0].1, order[..2]);
}

#[test]
fn actual_gpu_forward_step_consumes_loaded_image_batches() {
    use spirula_core::{
        CameraPose, GaussianSplat, Mat3, OpenCvDistortion, PinholeCamera, Quat, SplatSet, Vec3,
    };
    use spirula_gpu::{CapabilityRequest, GpuContext};
    use spirula_render::{
        ColorSpace, GpuTrainingForward, RenderPrimitive, RenderRequest, RenderThresholds,
        TrainingForwardOptions,
    };
    struct ForwardDiagnostic {
        ctx: GpuContext,
        frames: usize,
    }
    impl TrainingStep for ForwardDiagnostic {
        fn execute(
            &mut self,
            _: &TrainPlan,
            ds: &ParsedDataset,
            batch: &[LoadedRgbFrame],
            _: StepSchedule,
            cancel: &CancelToken,
        ) -> Result<TrainingStepResult, DomainError> {
            let mut loss = 0.0;
            for frame in batch {
                cancel.check()?;
                let meta = &ds.frames[frame.frame_index];
                let c = meta.c2w;
                let rotation =
                    Mat3::from_row_slice(&[c[0], c[1], c[2], c[4], c[5], c[6], c[8], c[9], c[10]]);
                let translation = Vec3::new(c[3], c[7], c[11]);
                let camera = PinholeCamera::try_new(
                    frame.width,
                    frame.height,
                    f64::from(meta.intrins[0]),
                    f64::from(meta.intrins[1]),
                    f64::from(meta.intrins[2]),
                    f64::from(meta.intrins[3]),
                    OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0)?,
                    CameraPose::try_new(rotation, translation)?,
                )?;
                let splat = GaussianSplat::try_new(
                    rotation * Vec3::new(0.0, 0.0, -2.0) + translation,
                    Quat::identity(),
                    Vec3::new(-1.0, -1.0, -1.0),
                    0.0,
                    Vec3::new(0.0, 0.0, 0.0),
                )?;
                let req = RenderRequest::try_new(
                    camera,
                    SplatSet::try_from_splats(vec![splat])?,
                    RenderPrimitive::Gaussian3d,
                    ColorSpace::LinearRgb,
                    0,
                    RenderThresholds::default(),
                )?;
                let (state, _) = GpuTrainingForward::run_cancellable(
                    &mut self.ctx,
                    &req,
                    TrainingForwardOptions::default(),
                    cancel,
                )?;
                for (pixel, target) in state.image.pixels.iter().zip(frame.rgb.as_chunks::<3>().0) {
                    loss += pixel
                        .rgb
                        .iter()
                        .zip(target)
                        .map(|(v, t)| (v - f64::from(*t) / 255.0).powi(2))
                        .sum::<f64>();
                }
                self.frames += 1;
            }
            Ok(TrainingStepResult { loss, splats: 1 })
        }
    }
    let ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => ctx,
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {e:?}"
            );
            eprintln!("GPU forward diagnostic skipped: {e:?}");
            return;
        }
    };
    let ds = dataset();
    let mut worker = TrainingWorker::new(5, plan(&ds, 2), ds, options()).unwrap();
    let mut kernel = ForwardDiagnostic { ctx, frames: 0 };
    let (tx, _rx) = sync_channel(1);
    let report = worker.run(&mut kernel, &CancelToken::new(), &tx).unwrap();
    assert_eq!(kernel.frames, 3);
    assert_eq!(report.final_progress.snapshot.step, 2);
    assert!(report.final_progress.snapshot.metrics[0].value.is_finite());
    assert_eq!(kernel.ctx.resource_accounting().current_bytes, 0);
    eprintln!(
        "training_worker_gpu_forward frames={} completed_steps={} elapsed_ms={} worker_payload_peak_bound={} gpu_accounted_peak={}",
        kernel.frames,
        report.final_progress.snapshot.step,
        report.final_progress.snapshot.elapsed_ms,
        worker.host_payload_peak_bound_bytes(),
        kernel.ctx.resource_accounting().peak_bytes
    );
}
