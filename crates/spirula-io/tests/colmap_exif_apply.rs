use spirula_core::{CancelToken, ContextKey, ErrorCode};
use spirula_io::{
    BoundedDatasetLoader, BoundedLoaderConfig, ColmapLoadConfig, PREPARE_HASH_SCRATCH_BYTES,
    PreparedDataset, TempHarness, decode_rgb8, load_colmap_dataset,
};

fn make_input(camera_width: u32, camera_height: u32) -> (TempHarness, Vec<u8>) {
    let temp = TempHarness::new().unwrap();
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 100)
        .encode(
            &[
                255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 255, 0, 255, 0, 255, 255,
            ],
            3,
            2,
            image::ExtendedColorType::Rgb8,
        )
        .unwrap();
    bytes.splice(
        2..2,
        [
            0xff, 0xe1, 0, 34, b'E', b'x', b'i', b'f', 0, 0, b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0,
            0x12, 1, 3, 0, 1, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0,
        ],
    );
    for name in ["images/a.jpg", "images/b.JPG"] {
        std::fs::write(temp.prepare_file(name).unwrap(), &bytes).unwrap();
    }
    std::fs::write(
        temp.prepare_file("cameras.txt").unwrap(),
        format!("3 PINHOLE {camera_width} {camera_height} 20 30 0.75 1.25\n"),
    )
    .unwrap();
    std::fs::write(
        temp.prepare_file("images.txt").unwrap(),
        "5 1 0 0 0 0 0 0 3 a.jpg\n\n7 1 0 0 0 1 0 0 3 b.JPG\n\n",
    )
    .unwrap();
    std::fs::write(temp.prepare_file("points3D.txt").unwrap(), "").unwrap();
    (temp, bytes)
}

fn load(temp: &TempHarness, cancel: &CancelToken) -> PreparedDataset {
    let config = ColmapLoadConfig {
        fit_to_image: false,
        split: "all".into(),
        eval_mode: "interval".into(),
        eval_interval: 2,
        ..Default::default()
    };
    let parsed = load_colmap_dataset(temp.path(), &config, Some(cancel)).unwrap();
    PreparedDataset::prepare(parsed, cancel).unwrap()
}

#[test]
fn colmap_exif_apply_rotates_train_and_eval_with_bound_identity_and_budget() {
    let (temp, mut jpeg) = make_input(2, 3);
    let cancel = CancelToken::new();
    let prepared = load(&temp, &cancel);
    let original_identity = prepared.identity().clone();
    let proof_allowance = jpeg.len() as u64 + PREPARE_HASH_SCRATCH_BYTES;
    let failure = load(&temp, &cancel)
        .with_colmap_exif_apply(&cancel, proof_allowance - 1)
        .unwrap_err();
    assert_eq!(
        failure.context_value(ContextKey::Field),
        Some("input_metadata_bytes")
    );
    let prepared = prepared
        .with_colmap_exif_apply(&cancel, proof_allowance)
        .unwrap();
    assert_ne!(prepared.identity(), &original_identity);
    assert_eq!(
        prepared.identity(),
        load(&temp, &cancel)
            .with_colmap_exif_apply(&cancel, proof_allowance)
            .unwrap()
            .identity()
    );
    let dataset = prepared.dataset();
    assert_eq!(dataset.split.train, [1]);
    assert_eq!(dataset.split.eval, [0]);
    for frame in &dataset.frames {
        assert_eq!((frame.width, frame.height), (2, 3));
        assert_eq!(frame.camera_id, 3);
        assert_eq!(frame.intrins, [20.0, 30.0, 0.75, 1.25]);
    }
    let plain = load(&temp, &cancel);
    for (frame, before) in dataset.frames.iter().zip(&plain.dataset().frames) {
        assert_eq!(frame.c2w, before.c2w);
        assert_eq!(frame.image_id, before.image_id);
    }
    let (stored_width, stored_height, raw) = decode_rgb8(&dataset.frames[0].path).unwrap();
    assert_eq!((stored_width, stored_height), (3, 2));
    let expected: Vec<_> = [3, 0, 4, 1, 5, 2]
        .into_iter()
        .flat_map(|pixel| raw[pixel * 3..(pixel + 1) * 3].iter().copied())
        .collect();
    assert_ne!(raw, expected);

    let decode_allowance = proof_allowance + raw.len() as u64;
    let mut limits = BoundedLoaderConfig {
        in_flight_decode_byte_cap: decode_allowance - 1,
        worker_count: 1,
        ..Default::default()
    };
    let failure = BoundedDatasetLoader::new_prepared(prepared.clone(), limits.clone())
        .err()
        .unwrap();
    assert_eq!(
        failure.context_value(ContextKey::Field),
        Some("in_flight_decode_byte_cap")
    );
    limits.in_flight_decode_byte_cap = decode_allowance;
    let loader = BoundedDatasetLoader::new_prepared(prepared.clone(), limits.clone()).unwrap();
    let mut sampler = loader.new_sampler().unwrap();
    let actual = loader.next(&mut sampler, Some(&cancel)).unwrap();
    assert_eq!(
        (
            actual.frame_index,
            actual.image_id,
            actual.width,
            actual.height
        ),
        (1, 7, 2, 3)
    );
    assert_eq!(actual.rgb, expected);
    let eval = loader
        .read_indexed(0, raw.len() as u64, Some(&cancel))
        .unwrap();
    assert!(eval.is_native_rgb8());
    assert_eq!(eval.rgb(), expected);
    drop(loader);

    jpeg[30] = 8;
    std::fs::write(&dataset.frames[0].path, &jpeg).unwrap();
    let loader = BoundedDatasetLoader::new_prepared(prepared, limits).unwrap();
    assert_eq!(
        loader
            .read_indexed(0, raw.len() as u64, Some(&cancel))
            .unwrap_err()
            .code(),
        ErrorCode::IntegrityMismatch
    );
}

#[test]
fn colmap_exif_apply_rejects_raw_camera_size_and_ambiguous_ifd() {
    let (temp, _) = make_input(3, 2);
    let cancel = CancelToken::new();
    let failure = load(&temp, &cancel)
        .with_colmap_exif_apply(&cancel, 1 << 20)
        .unwrap_err();
    assert_eq!(failure.code(), ErrorCode::UnimplementedOption);
    assert_eq!(
        failure.context_value(ContextKey::Field),
        Some("exif_orientation")
    );

    let (temp, mut jpeg) = make_input(2, 3);
    jpeg[22..24].copy_from_slice(&[0x69, 0x87]);
    std::fs::write(temp.child("images/a.jpg").unwrap(), jpeg).unwrap();
    let failure = load(&temp, &cancel)
        .with_colmap_exif_apply(&cancel, 1 << 20)
        .unwrap_err();
    assert_eq!(failure.code(), ErrorCode::UnimplementedOption);
    assert_eq!(
        failure.context_value(ContextKey::Field),
        Some("exif_orientation")
    );
}
