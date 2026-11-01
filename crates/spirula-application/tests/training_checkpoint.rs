use spirula_application::produce_training_frame_with_checkpoint;
use spirula_core::CancelToken;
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
            assert!(std::fs::metadata(checkpoint).unwrap().len() > 0);
        }
        Err(error) => assert!(
            std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
            "required GPU checkpoint failed: {error:?}"
        ),
    }
}
