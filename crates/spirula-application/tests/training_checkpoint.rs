use spirula_application::{
    produce_training_frame_from_checkpoint, produce_training_frame_with_checkpoint,
    train_capability_from_context,
};
use spirula_core::CancelToken;
use spirula_core::TrainConfig;
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{DatasetSummary, TrainPlanRequest, TrainingCheckpoint, resolve_train_plan};
use std::path::PathBuf;

#[test]
fn training_preview_can_publish_checkpoint_atomically() {
    let dataset =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    let dir = spirula_io::TempHarness::new().unwrap();
    let checkpoint = dir.path().join("latest.json");
    match produce_training_frame_with_checkpoint(
        &dataset,
        1,
        1,
        Some(&checkpoint),
        &CancelToken::new(),
    ) {
        Ok(frame) => {
            assert_eq!(frame.frame_id, 1);
            assert!(checkpoint.exists());
            assert!(std::fs::metadata(&checkpoint).unwrap().len() > 0);
            let loaded = load_colmap_dataset(&dataset, &ColmapLoadConfig::default(), None).unwrap();
            let summary = DatasetSummary {
                dataset_id: PreparedDataset::prepare(loaded.clone(), &CancelToken::new())
                    .unwrap()
                    .identity()
                    .digest
                    .clone(),
                train_images: loaded.split.train.len() as u64,
                eval_images: loaded.split.eval.len() as u64,
                validation_images: loaded.split.validation.len() as u64,
                point_count: loaded.points.num() as u64,
                max_width: loaded.frames.iter().map(|f| f.width).max().unwrap(),
                max_height: loaded.frames.iter().map(|f| f.height).max().unwrap(),
            };
            let context = GpuContext::open(&CapabilityRequest::diagnose_default()).unwrap();
            let gpu = train_capability_from_context(&context).unwrap();
            let plan = resolve_train_plan(
                &TrainPlanRequest::new(
                    TrainConfig {
                        num_iterations: 1,
                        max_steps: Some(1),
                        ..TrainConfig::default()
                    },
                    summary,
                    Some(gpu),
                )
                .with_production_gpu_guard(),
            )
            .unwrap();
            let restored =
                TrainingCheckpoint::load(&checkpoint, &plan, &CancelToken::new()).unwrap();
            assert_eq!(restored.parameters.len(), loaded.points.num());
            let resumed = produce_training_frame_from_checkpoint(
                &dataset,
                1,
                1,
                &checkpoint,
                &CancelToken::new(),
            )
            .unwrap();
            assert_eq!(resumed.frame_id, 1);
        }
        Err(error) => assert!(
            std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
            "required GPU checkpoint failed: {error:?}"
        ),
    }
}
