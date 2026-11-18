//! Private-seam tests for [`super::prepare_native_owner_dataset`].

use std::path::PathBuf;

use spirula_core::{CancelReason, CancelToken, ErrorCode};
use spirula_io::TempHarness;

use super::{NativeOwnerDatasetOptions, prepare_native_owner_dataset};

fn tiny() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap")
}

fn multi_frame_dataset(n: usize) -> TempHarness {
    let h = TempHarness::new().unwrap();
    let root = h.path();
    std::fs::create_dir_all(root.join("images")).unwrap();
    std::fs::write(
        root.join("cameras.txt"),
        "1 PINHOLE 128 100 200.0 180.0 64.0 50.0\n",
    )
    .unwrap();
    let mut images = String::from("# images\n");
    let src = tiny().join("images/tiny.png");
    for i in 0..n {
        let name = format!("{i:06}.png");
        std::fs::copy(&src, root.join("images").join(&name)).unwrap();
        images.push_str(&format!(
            "{id} 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 {name}\n\n",
            id = i + 1
        ));
    }
    std::fs::write(root.join("images.txt"), images).unwrap();
    h
}

#[test]
fn options_reject_incompatible_eval_families() {
    let bad = NativeOwnerDatasetOptions {
        eval_index: Some(1),
        eval_mode: Some("interval".into()),
        eval_interval: Some(8),
    };
    assert_eq!(
        bad.validate().unwrap_err().code(),
        ErrorCode::InvalidArgument
    );
}

#[test]
fn prepare_applies_interval_before_identity_and_excludes_heldout() {
    let h = multi_frame_dataset(16);
    let options = NativeOwnerDatasetOptions {
        eval_mode: Some("interval".into()),
        eval_interval: Some(8),
        ..Default::default()
    };
    let cancel = CancelToken::new();
    let (prepared, eval_index) = prepare_native_owner_dataset(h.path(), &options, &cancel).unwrap();
    assert!(eval_index.is_none());
    let dataset = prepared.dataset();
    assert_eq!(dataset.split.eval.len(), 2);
    let held: Vec<&str> = dataset
        .split
        .eval
        .iter()
        .map(|&i| dataset.frames[i].name.as_str())
        .collect();
    assert_eq!(held, ["000000.png", "000008.png"]);
    assert_eq!(dataset.split.train.len(), 14);
    for &i in &dataset.split.train {
        assert!(!dataset.split.eval.contains(&i));
    }
    assert_eq!(
        (dataset.frames[0].width, dataset.frames[0].height),
        (64, 48)
    );
    assert!((dataset.frames[0].intrins[0] - 100.0).abs() < 1e-4);
    assert!((dataset.frames[0].intrins[1] - 86.4).abs() < 1e-4);

    let (again, _) = prepare_native_owner_dataset(h.path(), &options, &cancel).unwrap();
    assert_eq!(prepared.identity().digest, again.identity().digest);

    let (default_prep, _) =
        prepare_native_owner_dataset(h.path(), &NativeOwnerDatasetOptions::default(), &cancel)
            .unwrap();
    assert_ne!(
        prepared.identity().digest,
        default_prep.identity().digest,
        "same contents with different eval options must change prepared digest"
    );
}

#[test]
fn prepare_rejects_cancel_before_gpu() {
    let cancel = CancelToken::new();
    let _ = cancel.request(CancelReason::User);
    let err = prepare_native_owner_dataset(&tiny(), &NativeOwnerDatasetOptions::default(), &cancel)
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::Canceled);
}

#[test]
fn prepare_rejects_invalid_interval_without_mode() {
    let options = NativeOwnerDatasetOptions {
        eval_interval: Some(8),
        ..Default::default()
    };
    let err = prepare_native_owner_dataset(&tiny(), &options, &CancelToken::new()).unwrap_err();
    assert_eq!(err.code(), ErrorCode::InvalidArgument);
}
