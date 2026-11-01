//! Training PNG encode/publish ownership lives in application (CLI has no io edge).
use std::fs;

use spirula_application::publish_training_frame_png;
use spirula_core::{
    CancelReason, CancelToken, ErrorCode, FrameCopyReport, PresentationPathKind, PresentedFrame,
};
use spirula_io::{TempHarness, encode_preview_png_rgb8};

fn frame(width: u32, height: u32, rgba8: Vec<u8>) -> PresentedFrame {
    PresentedFrame {
        frame_id: 7,
        size_generation: 0,
        width,
        height,
        rgba8,
        path: PresentationPathKind::ReadbackToHost,
        copies: FrameCopyReport::default(),
        device_label: "test".into(),
    }
}

fn assert_untouched(output: &std::path::Path, previous: Option<&[u8]>) {
    match previous {
        Some(old) => assert_eq!(fs::read(output).unwrap(), old),
        None => assert!(!output.exists()),
    }
}

#[test]
fn publish_training_frame_png_matches_legacy_rgb_strip_bytes() {
    let harness = TempHarness::new().unwrap();
    let output = harness.path().join("trained.png");
    let rgba8 = vec![10, 20, 30, 255, 40, 50, 60, 128];
    // Legacy CLI path: keep first three channels per RGBA pixel (alpha ignored).
    let expected_rgb = [10u8, 20, 30, 40, 50, 60];
    let expected_png = encode_preview_png_rgb8(2, 1, &expected_rgb, 512 << 20).unwrap();

    let summary =
        publish_training_frame_png(&frame(2, 1, rgba8), &output, &CancelToken::new()).unwrap();

    assert_eq!(summary.step, 7);
    assert_eq!((summary.width, summary.height), (2, 1));
    assert_eq!(summary.output_path, output);
    assert_eq!(summary.png_bytes, expected_png.len() as u64);
    assert_eq!(fs::read(&output).unwrap(), expected_png);
    assert_eq!(&expected_png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn truncated_or_extra_byte_rejects_without_touching_destination() {
    let harness = TempHarness::new().unwrap();
    let output = harness.path().join("trained.png");
    let old = encode_preview_png_rgb8(1, 1, &[1, 2, 3], 1 << 20).unwrap();
    fs::write(&output, &old).unwrap();

    let truncated = publish_training_frame_png(
        &frame(2, 1, vec![1, 2, 3, 255]), // need 8 RGBA bytes
        &output,
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_eq!(truncated.code(), ErrorCode::InvalidArgument);
    assert_untouched(&output, Some(&old));

    let extra = publish_training_frame_png(
        &frame(1, 1, vec![4, 5, 6, 255, 7]), // one trailing byte
        &output,
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_eq!(extra.code(), ErrorCode::InvalidArgument);
    assert_untouched(&output, Some(&old));
}

#[test]
fn oversized_extent_rejects_and_keeps_destination() {
    let harness = TempHarness::new().unwrap();
    let output = harness.path().join("trained.png");
    let old = encode_preview_png_rgb8(1, 1, &[9, 8, 7], 1 << 20).unwrap();
    fs::write(&output, &old).unwrap();

    // 65536² * 3 exceeds the encoded PNG / RGB staging byte cap.
    let err = publish_training_frame_png(
        &frame(65_536, 65_536, Vec::new()),
        &output,
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert_untouched(&output, Some(&old));

    let overflow = publish_training_frame_png(
        &frame(u32::MAX, u32::MAX, Vec::new()),
        &output,
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_eq!(overflow.code(), ErrorCode::ValueOutOfRange);
    assert_untouched(&output, Some(&old));

    let zero = publish_training_frame_png(&frame(0, 1, Vec::new()), &output, &CancelToken::new())
        .unwrap_err();
    assert_eq!(zero.code(), ErrorCode::ValueOutOfRange);
    assert_untouched(&output, Some(&old));
}

#[test]
fn cancel_before_publish_leaves_existing_output_untouched() {
    let harness = TempHarness::new().unwrap();
    let output = harness.path().join("trained.png");
    let old = encode_preview_png_rgb8(1, 1, &[1, 2, 3], 1 << 20).unwrap();
    fs::write(&output, &old).unwrap();

    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    let err = publish_training_frame_png(
        // Cancel must win before trusting a huge claimed extent.
        &frame(65_536, 65_536, Vec::new()),
        &output,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::Canceled);
    assert_untouched(&output, Some(&old));
    assert!(
        !harness
            .path()
            .read_dir()
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().contains(".spirula-tmp.")),
        "cancel must not leave a published temp sibling"
    );
}

#[test]
fn invalid_frame_does_not_create_partial_output() {
    let harness = TempHarness::new().unwrap();
    let output = harness.path().join("missing.png");
    let err = publish_training_frame_png(
        &frame(2, 1, vec![1, 2, 3, 255]),
        &output,
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_ne!(err.code(), ErrorCode::Canceled);
    assert_untouched(&output, None);
}

#[test]
fn tiny_dataset_training_png_publishes_via_application_facade() {
    use std::path::PathBuf;

    use spirula_application::produce_training_png_with_checkpoint;

    let dataset =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    let harness = TempHarness::new().unwrap();
    let output = harness.path().join("trained.png");
    match produce_training_png_with_checkpoint(&dataset, 1, 1, &output, None, &CancelToken::new()) {
        Ok(summary) => {
            assert_eq!(summary.step, 1);
            assert!(summary.width > 0 && summary.height > 0);
            assert!(summary.png_bytes > 0);
            let png = fs::read(&output).unwrap();
            assert_eq!(png.len() as u64, summary.png_bytes);
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
            assert_eq!((png[24], png[25]), (8, 2));
        }
        Err(error) => assert!(
            std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
            "required GPU training PNG failed: {error:?}"
        ),
    }
}
