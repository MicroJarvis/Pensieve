use std::path::PathBuf;

use spirula_core::{CancelToken, ErrorCode, GaussianSplat, Quat, TrainConfig, Vec3};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{
    ColmapLoadConfig, ParsedDataset, PreparedDataset, TempHarness, load_colmap_dataset,
};
use spirula_train::{
    AdamOptions, DatasetSummary, GpuCapabilitySnapshot, GpuTrainingStep, LossOptions, TrainPlan,
    TrainPlanRequest, TrainingCheckpoint, TrainingWorker, TrainingWorkerOptions,
    resolve_train_plan, run_gpu_dataset, run_gpu_dataset_from_checkpoint,
};

fn dataset() -> ParsedDataset {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap()
}

fn relocate(dataset: &ParsedDataset, temp: &TempHarness) -> ParsedDataset {
    let mut moved = dataset.clone();
    moved.dataset_dir = temp.path().to_owned();
    for (index, frame) in moved.frames.iter_mut().enumerate() {
        let path = temp.path().join(format!("{index}.png"));
        std::fs::copy(&frame.path, &path).unwrap();
        frame.path = path;
    }
    moved
}

fn config() -> TrainConfig {
    TrainConfig {
        num_iterations: 2,
        max_steps: Some(2),
        sh_degree: 0,
        ..Default::default()
    }
}

fn plan(prepared: &PreparedDataset, gpu: GpuCapabilitySnapshot) -> TrainPlan {
    let dataset = prepared.dataset();
    resolve_train_plan(&TrainPlanRequest::new(
        config(),
        DatasetSummary {
            dataset_id: prepared.identity().digest.clone(),
            train_images: dataset.split.train.len() as u64,
            eval_images: dataset.split.eval.len() as u64,
            validation_images: dataset.split.validation.len() as u64,
            point_count: dataset.points.num() as u64,
            max_width: dataset.frames.iter().map(|f| f.width).max().unwrap(),
            max_height: dataset.frames.iter().map(|f| f.height).max().unwrap(),
        },
        Some(gpu),
    ))
    .unwrap()
}

#[test]
fn prepared_worker_rejects_same_shape_different_scene_identity() {
    let prepared = PreparedDataset::prepare(dataset(), &CancelToken::new()).unwrap();
    let plan = plan(&prepared, GpuCapabilitySnapshot::host_test());
    let mut changed = prepared.dataset().clone();
    changed.frames[0].c2w[0] += 0.01;
    let changed = PreparedDataset::prepare(changed, &CancelToken::new()).unwrap();
    let error = TrainingWorker::new_prepared(1, plan, changed, Default::default())
        .err()
        .unwrap();
    assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
}

#[test]
fn worker_accounts_retained_image_identity_records() {
    let prepared = PreparedDataset::prepare(dataset(), &CancelToken::new()).unwrap();
    let plan = plan(&prepared, GpuCapabilitySnapshot::host_test());
    let legacy = TrainingWorker::new(
        1,
        plan.clone(),
        prepared.dataset().clone(),
        Default::default(),
    )
    .unwrap();
    let identity_bytes = prepared.image_identity_bytes();
    let verified = TrainingWorker::new_prepared(2, plan, prepared, Default::default()).unwrap();
    assert_eq!(
        verified.host_payload_peak_bound_bytes(),
        legacy.host_payload_peak_bound_bytes() + identity_bytes
    );
}

#[test]
fn production_gpu_resume_binds_content_and_accepts_real_relocation() {
    let cancel = CancelToken::new();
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
    let dataset = dataset();
    let baseline = run_gpu_dataset(dataset.clone(), config(), 2, 1, &cancel).unwrap();
    let prepared = PreparedDataset::prepare(dataset.clone(), &cancel).unwrap();
    assert_eq!(baseline.plan.dataset.dataset_id, prepared.identity().digest);
    let plan = plan(
        &prepared,
        GpuCapabilitySnapshot::from_device_report(context.report().unwrap()),
    );
    assert_eq!(plan.digest, baseline.plan.digest);
    let splats = dataset
        .points
        .points
        .iter()
        .map(|point| {
            GaussianSplat::try_new(
                Vec3::from(point.xyz),
                Quat::identity(),
                Vec3::new(-1.0, -1.2, -1.4),
                -1.0,
                Vec3::from(
                    point
                        .rgb
                        .map(|v| (f64::from(v) / 255.0 - 0.5) / spirula_core::SH_C0),
                ),
            )
            .unwrap()
        })
        .collect();
    let mut step = GpuTrainingStep::new(
        context,
        splats,
        LossOptions::default(),
        AdamOptions::default(),
    )
    .unwrap();
    let mut worker =
        TrainingWorker::new_prepared(1, plan.clone(), prepared, TrainingWorkerOptions::default())
            .unwrap();
    worker.advance(&mut step, &cancel).unwrap().unwrap();
    assert_eq!(step.adam.step, 1);
    let temp = TempHarness::new().unwrap();
    let checkpoint = temp.path().join("partial.json");
    TrainingCheckpoint::new(
        &plan,
        worker.sampler().clone(),
        step.parameters.clone(),
        step.adam.clone(),
    )
    .unwrap()
    .save(&checkpoint, &plan, &cancel)
    .unwrap();
    worker.advance(&mut step, &cancel).unwrap().unwrap();
    let moved_dir = TempHarness::new().unwrap();
    let moved = relocate(&dataset, &moved_dir);
    let resumed =
        run_gpu_dataset_from_checkpoint(moved.clone(), config(), 2, 1, &checkpoint, &cancel)
            .unwrap();
    assert_eq!(resumed.adam.step, 2);
    assert_eq!(resumed.plan.digest, baseline.plan.digest);
    assert_eq!(resumed.sampler, baseline.sampler);
    assert_eq!(resumed.parameters.len(), baseline.parameters.len());
    let mut max_error = 0.0_f64;
    for (a, b) in resumed.parameters.iter().zip(&step.parameters) {
        let fields = |p: &spirula_train::TrainableSplat| {
            p.mean
                .into_iter()
                .chain(p.rotation_wxyz)
                .chain(p.scale_log)
                .chain([p.opacity_logit])
                .chain(p.dc)
        };
        for (a, b) in fields(a).zip(fields(b)) {
            max_error = max_error.max((a - b).abs());
            if (a - b).abs() > 1e-5 {
                eprintln!("resume={a} direct={b} err={}", (a - b).abs());
            }
        }
    }
    assert!(max_error <= 1e-5, "resume max parameter error {max_error}");
    eprintln!(
        "content-bound GPU resume: step=2, sources={}, max_error={max_error}",
        resumed.parameters.len()
    );
    assert_eq!(step.context.resource_accounting().current_bytes, 0);

    let mut changed_pose = moved.clone();
    changed_pose.frames[0].c2w[0] += 0.001;
    assert_eq!(
        run_gpu_dataset_from_checkpoint(changed_pose, config(), 2, 1, &checkpoint, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::IntegrityMismatch
    );
    let path = &moved.frames[0].path;
    let mut bytes = std::fs::read(path).unwrap();
    bytes[0] ^= 1;
    std::fs::write(path, &bytes).unwrap();
    assert_eq!(
        run_gpu_dataset_from_checkpoint(moved, config(), 2, 1, &checkpoint, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::IntegrityMismatch
    );
}
