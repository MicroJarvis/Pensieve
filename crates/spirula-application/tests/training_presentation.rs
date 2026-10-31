use spirula_application::produce_training_frame_once;
use spirula_core::CancelToken;
use std::path::PathBuf;

#[test]
fn tiny_dataset_training_produces_ui_host_frame() {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    match produce_training_frame_once(&path, 2, 1, &CancelToken::new()) {
        Ok(frame) => {
            assert_eq!(frame.frame_id, 2);
            assert!(frame.width > 0 && frame.height > 0);
            assert_eq!(frame.rgba8.len(), (frame.width * frame.height * 4) as usize);
            assert!(frame.copies.sync_points.contains(&"training-step"));
        }
        Err(error) => assert!(
            std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
            "required GPU training presentation failed: {error:?}"
        ),
    }
}
