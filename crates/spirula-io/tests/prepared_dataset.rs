use spirula_core::{CancelReason, CancelToken, ErrorCode};
use spirula_io::{
    BoundedDatasetLoader, BoundedLoaderConfig, ColmapLoadConfig, ParsedDataset, PreparedDataset,
    TempHarness, load_colmap_dataset,
};
use std::fs;
use std::path::PathBuf;

fn tiny() -> ParsedDataset {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    load_colmap_dataset(&path, &ColmapLoadConfig::default(), None).unwrap()
}

fn relocated(dataset: &ParsedDataset, temp: &TempHarness) -> ParsedDataset {
    let mut copy = dataset.clone();
    copy.dataset_dir = temp.path().to_owned();
    for (index, frame) in copy.frames.iter_mut().enumerate() {
        let dest = temp.path().join(format!("{index}.png"));
        fs::copy(&frame.path, &dest).unwrap();
        frame.path = dest;
    }
    copy
}

fn prepare(dataset: ParsedDataset) -> PreparedDataset {
    PreparedDataset::prepare(dataset, &CancelToken::new()).unwrap()
}

#[test]
fn actual_image_relocation_preserves_identity_and_decodes() {
    let original = tiny();
    let first = prepare(original.clone());
    let temp = TempHarness::new().unwrap();
    let copy = relocated(&original, &temp);
    assert_ne!(original.frames[0].path, copy.frames[0].path);
    let second = prepare(copy);
    assert_eq!(first.identity(), second.identity());
    let loader = BoundedDatasetLoader::new_prepared(second, Default::default()).unwrap();
    let frame = loader
        .next(&mut loader.new_sampler().unwrap(), None)
        .unwrap();
    assert_eq!(
        frame.rgb,
        spirula_io::decode_rgb8(&original.frames[0].path).unwrap().2
    );
}

#[test]
fn identity_binds_camera_pose_split_transform_points_and_image_content() {
    let original = tiny();
    let first = prepare(original.clone());
    let mut mutations = Vec::new();
    let mut copy = original.clone();
    copy.frames[0].c2w[0] += 1.0;
    mutations.push(copy);
    let mut copy = original.clone();
    copy.cameras.values_mut().next().unwrap().params[0] += 1.0;
    mutations.push(copy);
    let mut copy = original.clone();
    copy.split.eval.push(0); // train/eval overlap is supported by eval_mode=all.
    mutations.push(copy);
    let mut copy = original.clone();
    copy.train_to_normalized[0] += 0.1;
    mutations.push(copy);
    let mut copy = original.clone();
    copy.points.points[0].xyz[0] += 0.1;
    mutations.push(copy);
    let temp = TempHarness::new().unwrap();
    let copy = relocated(&original, &temp);
    let mut bytes = fs::read(&copy.frames[0].path).unwrap();
    bytes[0] ^= 1;
    fs::write(&copy.frames[0].path, &bytes).unwrap();
    mutations.push(copy);
    for changed in mutations {
        assert_ne!(first.identity().digest, prepare(changed).identity().digest);
    }
    assert_eq!(first.identity().frame_count, 1);
    assert_eq!(first.identity().train_count, 1);
}

#[test]
fn changed_same_length_bytes_fail_before_decode_and_retry_requires_original_content() {
    let temp = TempHarness::new().unwrap();
    let dataset = relocated(&tiny(), &temp);
    let path = dataset.frames[0].path.clone();
    let original = fs::read(&path).unwrap();
    let prepared = prepare(dataset);
    let mut changed = original.clone();
    changed[0] ^= 1; // invalid PNG magic, still the same length.
    fs::write(&path, &changed).unwrap();
    let loader = BoundedDatasetLoader::new_prepared(prepared, Default::default()).unwrap();
    let mut sampler = loader.new_sampler().unwrap();
    assert_eq!(
        loader.next(&mut sampler, None).unwrap_err().code(),
        ErrorCode::IntegrityMismatch
    );
    assert_eq!(sampler.cursor, 0);
    assert_eq!(loader.metrics().in_flight_bytes, 0);
    assert_eq!(loader.metrics().cache_bytes, 0);
    fs::write(&path, &original).unwrap();
    assert!(loader.retry_failed(0).unwrap());
    loader.next(&mut sampler, None).unwrap();
    assert_eq!(sampler.cursor, 1);
    assert_eq!(loader.metrics().in_flight_bytes, 0);
}

#[test]
fn changed_length_is_rejected_and_cached_original_remains_consistent() {
    let temp = TempHarness::new().unwrap();
    let dataset = relocated(&tiny(), &temp);
    let path = dataset.frames[0].path.clone();
    let prepared = prepare(dataset);
    let loader = BoundedDatasetLoader::new_prepared(prepared.clone(), Default::default()).unwrap();
    let first = loader
        .next(&mut loader.new_sampler().unwrap(), None)
        .unwrap();
    fs::write(&path, b"replaced").unwrap();
    let cached = loader
        .next(&mut loader.new_sampler().unwrap(), None)
        .unwrap();
    assert_eq!(cached.rgb, first.rgb);
    let fresh = BoundedDatasetLoader::new_prepared(prepared, Default::default()).unwrap();
    assert_eq!(
        fresh
            .next(&mut fresh.new_sampler().unwrap(), None)
            .unwrap_err()
            .code(),
        ErrorCode::IntegrityMismatch
    );
    assert_eq!(fresh.metrics().in_flight_bytes, 0);
}

#[test]
fn prepared_decode_admits_encoded_bytes_and_read_scratch_before_threads() {
    let prepared = prepare(tiny());
    let frame = &prepared.dataset().frames[0];
    let rgb = u64::from(frame.width) * u64::from(frame.height) * 3;
    let encoded = fs::metadata(&frame.path).unwrap().len();
    let required = encoded + rgb.max(64 * 1024);
    let config = BoundedLoaderConfig {
        in_flight_decode_byte_cap: required - 1,
        ..Default::default()
    };
    assert_eq!(
        BoundedDatasetLoader::new_prepared(prepared.clone(), config)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    let loader = BoundedDatasetLoader::new_prepared(
        prepared,
        BoundedLoaderConfig {
            in_flight_decode_byte_cap: required,
            ..Default::default()
        },
    )
    .unwrap();
    loader
        .next(&mut loader.new_sampler().unwrap(), None)
        .unwrap();
    assert_eq!(loader.metrics().in_flight_bytes, 0);
}

#[test]
fn regular_file_and_encoded_cap_are_checked_without_reading_oversized_payload() {
    let temp = TempHarness::new().unwrap();
    let mut dataset = tiny();
    let path = temp.path().join("oversize.png");
    fs::File::create(&path)
        .unwrap()
        .set_len(64 * 1024 * 1024 + 1)
        .unwrap();
    dataset.frames[0].path = path;
    assert_eq!(
        PreparedDataset::prepare(dataset.clone(), &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    dataset.frames[0].path = temp.path().to_owned();
    assert_eq!(
        PreparedDataset::prepare(dataset, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
}

#[test]
fn cancellation_does_not_advance_prepared_sampler_and_shared_readers_are_immutable() {
    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    assert_eq!(
        PreparedDataset::prepare(tiny(), &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    let prepared = prepare(tiny());
    let shared = prepared.clone();
    assert!(prepared.into_dataset().is_err());
    let loader = BoundedDatasetLoader::new_prepared(shared, Default::default()).unwrap();
    let mut sampler = loader.new_sampler().unwrap();
    assert_eq!(
        loader.next(&mut sampler, Some(&cancel)).unwrap_err().code(),
        ErrorCode::Canceled
    );
    assert_eq!(sampler.cursor, 0);
    loader.next(&mut sampler, None).unwrap();
    assert_eq!(sampler.cursor, 1);
}

#[test]
fn tga_extension_hint_is_preserved_for_verified_byte_decode() {
    let temp = TempHarness::new().unwrap();
    let mut dataset = tiny();
    let frame = &mut dataset.frames[0];
    let path = temp.path().join("frame.TGA");
    let rgb = vec![123u8; frame.width as usize * frame.height as usize * 3];
    image::save_buffer_with_format(
        &path,
        &rgb,
        frame.width,
        frame.height,
        image::ColorType::Rgb8,
        image::ImageFormat::Tga,
    )
    .unwrap();
    frame.path = path;
    let loader = BoundedDatasetLoader::new_prepared(prepare(dataset), Default::default()).unwrap();
    assert_eq!(
        loader
            .next(&mut loader.new_sampler().unwrap(), None)
            .unwrap()
            .rgb,
        rgb
    );
}

#[test]
fn malformed_split_fails_preparation() {
    let mut dataset = tiny();
    dataset.split.train.push(usize::MAX);
    assert_eq!(
        PreparedDataset::prepare(dataset, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
}

#[test]
fn nonfinite_metadata_and_invalid_dimensions_are_rejected() {
    let mut dataset = tiny();
    dataset.frames[0].c2w[0] = f64::NAN;
    assert_eq!(
        PreparedDataset::prepare(dataset, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    let mut dataset = tiny();
    dataset.frames[0].width = 0;
    assert_eq!(
        PreparedDataset::prepare(dataset, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
}

#[test]
fn verified_header_must_match_reserved_dimensions_before_decode() {
    let temp = TempHarness::new().unwrap();
    let mut dataset = relocated(&tiny(), &temp);
    // Retain a parseable PNG header with no decodable pixel body. A mismatch
    // must be reported from header preflight rather than the pixel decoder.
    let frame = &mut dataset.frames[0];
    let mut bytes = fs::read(&frame.path).unwrap();
    bytes.truncate(33);
    fs::write(&frame.path, &bytes).unwrap();
    frame.width += 1;
    let loader = BoundedDatasetLoader::new_prepared(prepare(dataset), Default::default()).unwrap();
    let mut sampler = loader.new_sampler().unwrap();
    assert_eq!(
        loader.next(&mut sampler, None).unwrap_err().code(),
        ErrorCode::MalformedRecord
    );
    assert_eq!(sampler.cursor, 0);
    assert_eq!(loader.metrics().in_flight_bytes, 0);
    assert_eq!(loader.metrics().cache_bytes, 0);
}
