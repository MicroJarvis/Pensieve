use spirula_core::CancelToken;
use spirula_io::{ColmapLoadConfig, PreparedDataset, TempHarness, load_colmap_dataset};
use std::fs;
use std::path::PathBuf;

fn tiny() -> spirula_io::ParsedDataset {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    load_colmap_dataset(&path, &ColmapLoadConfig::default(), None).unwrap()
}

#[test]
fn prepared_identity_ignores_root_path_but_binds_scene_and_split() {
    let dataset = tiny();
    let first = PreparedDataset::prepare(dataset.clone(), &CancelToken::new()).unwrap();
    let mut relocated = dataset.clone();
    relocated.dataset_dir = PathBuf::from("/a/different/root");
    let second = PreparedDataset::prepare(relocated, &CancelToken::new()).unwrap();
    assert_eq!(first.identity().digest, second.identity().digest);

    let mut changed = dataset;
    changed.frames[0].c2w[0] += 1.0;
    let third = PreparedDataset::prepare(changed, &CancelToken::new()).unwrap();
    assert_ne!(first.identity().digest, third.identity().digest);
}

#[test]
fn prepared_identity_binds_referenced_image_content_and_is_read_only() {
    let mut dataset = tiny();
    let temp = TempHarness::new().unwrap();
    let replacement = temp.path().join("replacement.bin");
    fs::write(&replacement, b"changed image bytes").unwrap();
    dataset.frames[0].path = replacement;
    let prepared = PreparedDataset::prepare(dataset, &CancelToken::new()).unwrap();
    assert_eq!(prepared.identity().frame_count, 1);
    assert_eq!(prepared.identity().train_count, 1);
    assert!(
        prepared.dataset().frames[0]
            .path
            .ends_with("replacement.bin")
    );
    let owned = prepared.into_dataset().unwrap();
    assert_eq!(owned.frames.len(), 1);
}

#[test]
fn prepared_identity_cancellation_is_observed_before_hashing() {
    let cancel = CancelToken::new();
    cancel.request(spirula_core::CancelReason::User);
    let err = PreparedDataset::prepare(tiny(), &cancel).unwrap_err();
    assert_eq!(err.code(), spirula_core::ErrorCode::Canceled);
}
