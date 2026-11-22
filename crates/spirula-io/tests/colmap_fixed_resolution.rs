use spirula_core::{CancelToken, ContextKey, ErrorCode};
use spirula_io::{
    BoundedDatasetLoader, BoundedLoaderConfig, ColmapLoadConfig, PREPARE_HASH_SCRATCH_BYTES,
    PreparedDataset, TempHarness, load_colmap_dataset,
};

fn input(width: u32, height: u32, format: image::ImageFormat) -> (TempHarness, Vec<u8>) {
    let temp = TempHarness::new().unwrap();
    let mut rgb = image::RgbImage::new(width, height);
    for (column, row, pixel) in rgb.enumerate_pixels_mut() {
        *pixel = image::Rgb([(10 * column) as u8, (10 * row) as u8, 11]);
    }
    let mut encoded = std::io::Cursor::new(Vec::new());
    rgb.write_to(&mut encoded, format).unwrap();
    let encoded = encoded.into_inner();
    let ext = format.extensions_str()[0];
    for name in ["a", "b"] {
        let path = temp.prepare_file(format!("images/{name}.{ext}")).unwrap();
        std::fs::write(path, &encoded).unwrap();
    }
    std::fs::write(
        temp.prepare_file("cameras.txt").unwrap(),
        format!("3 PINHOLE {width} {height} 25 27 2.5 1.5\n"),
    )
    .unwrap();
    std::fs::write(
        temp.prepare_file("images.txt").unwrap(),
        format!("5 1 0 0 0 0 0 0 3 a.{ext}\n\n7 1 0 0 0 1 0 0 3 b.{ext}\n\n"),
    )
    .unwrap();
    std::fs::write(temp.prepare_file("points3D.txt").unwrap(), "").unwrap();
    (temp, encoded)
}

fn prepare(temp: &TempHarness, cancel: &CancelToken) -> PreparedDataset {
    let config = ColmapLoadConfig {
        split: "all".into(),
        eval_mode: "interval".into(),
        eval_interval: 2,
        ..Default::default()
    };
    let dataset = load_colmap_dataset(temp.path(), &config, Some(cancel)).unwrap();
    PreparedDataset::prepare(dataset, cancel).unwrap()
}

#[test]
fn fixed_resolution_uses_actual_axis_ratios_and_area_pixels_on_both_splits() {
    let (temp, png) = input(5, 3, image::ImageFormat::Png);
    let cancel = CancelToken::new();
    let allowance = png.len() as u64 + PREPARE_HASH_SCRATCH_BYTES;
    let original = prepare(&temp, &cancel);
    for (divisor, rounding, expected) in [
        (2.0, "floor", (2, 1)),
        (2.0, "round", (3, 2)),
        (2.5, "ceil", (2, 2)),
        (1.5, "floor", (3, 2)),
        (8.0, "floor", (1, 1)),
    ] {
        let resized = prepare(&temp, &cancel)
            .with_colmap_fixed_resolution(divisor, rounding, &cancel, allowance)
            .unwrap();
        assert_ne!(resized.identity(), original.identity());
        for (after, before) in resized
            .dataset()
            .frames
            .iter()
            .zip(&original.dataset().frames)
        {
            assert_eq!((after.width, after.height), expected);
            assert_eq!(after.image_id, before.image_id);
            assert_eq!(after.c2w, before.c2w);
        }
    }
    let resized = prepare(&temp, &cancel)
        .with_colmap_fixed_resolution(2.0, "floor", &cancel, allowance)
        .unwrap();
    assert_eq!(resized.dataset().split.train, [1]);
    assert_eq!(resized.dataset().split.eval, [0]);
    for frame in &resized.dataset().frames {
        assert_eq!(frame.intrins, [10.0, 9.0, 1.0, 0.5]);
    }
    let loader =
        BoundedDatasetLoader::new_prepared(resized, BoundedLoaderConfig::default()).unwrap();
    let mut sampler = loader.new_sampler().unwrap();
    let train = loader.next(&mut sampler, Some(&cancel)).unwrap();
    assert_eq!((train.image_id, train.width, train.height), (7, 2, 1));
    let expected = [8, 10, 11, 32, 10, 11];
    assert_eq!(train.rgb, expected);
    let eval = loader.read_indexed(0, 6, Some(&cancel)).unwrap();
    assert_eq!(eval.rgb(), expected);
    assert!(eval.is_native_rgb8());
}

#[test]
fn fixed_resolution_budgets_full_source_and_rejects_replaced_input() {
    let (temp, mut png) = input(301, 255, image::ImageFormat::Png);
    let cancel = CancelToken::new();
    let allowance = png.len() as u64 + PREPARE_HASH_SCRATCH_BYTES;
    let failure = prepare(&temp, &cancel)
        .with_colmap_fixed_resolution(2.5, "floor", &cancel, allowance - 1)
        .unwrap_err();
    assert_eq!(
        failure.context_value(ContextKey::Field),
        Some("input_metadata_bytes")
    );
    let resized = prepare(&temp, &cancel)
        .with_colmap_fixed_resolution(2.5, "floor", &cancel, allowance)
        .unwrap();
    let target_bytes = 120 * 102 * 3;
    let decode_bytes = png.len() as u64 + 301 * 255 * 3 + target_bytes;
    let mut limits = BoundedLoaderConfig {
        cache_byte_cap: target_bytes,
        in_flight_decode_byte_cap: decode_bytes - 1,
        worker_count: 1,
        ..Default::default()
    };
    let failure = BoundedDatasetLoader::new_prepared(resized.clone(), limits.clone())
        .err()
        .unwrap();
    assert_eq!(
        failure.context_value(ContextKey::Field),
        Some("in_flight_decode_byte_cap")
    );
    limits.in_flight_decode_byte_cap = decode_bytes;
    let loader = BoundedDatasetLoader::new_prepared(resized, limits).unwrap();
    let mut sampler = loader.new_sampler().unwrap();
    assert_eq!(
        loader.next(&mut sampler, Some(&cancel)).unwrap().rgb.len() as u64,
        target_bytes
    );
    *png.last_mut().unwrap() ^= 1;
    std::fs::write(temp.child("images/a.png").unwrap(), png).unwrap();
    let failure = loader
        .read_indexed(0, target_bytes, Some(&cancel))
        .unwrap_err();
    assert_eq!(failure.code(), ErrorCode::IntegrityMismatch);
}

#[test]
fn fixed_resolution_reuses_jpeg_decode_and_excludes_exif_transform() {
    let (temp, encoded) = input(5, 3, image::ImageFormat::Jpeg);
    let cancel = CancelToken::new();
    let allowance = encoded.len() as u64 + PREPARE_HASH_SCRATCH_BYTES;
    let prepared = prepare(&temp, &cancel);
    let (_, _, raw) = spirula_io::decode_rgb8(&prepared.dataset().frames[0].path).unwrap();
    let resized = prepared
        .with_colmap_fixed_resolution(2.0, "floor", &cancel, allowance)
        .unwrap();
    assert_eq!(
        resized
            .clone()
            .with_colmap_exif_apply(&cancel, allowance)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidState
    );
    let mut expected = Vec::new();
    for weights in [[2, 2, 1, 0, 0], [0, 0, 1, 2, 2]] {
        for channel in 0..3 {
            let mut sum = 0;
            for (index, pixel) in raw.as_chunks::<3>().0.iter().enumerate() {
                sum += i32::from(pixel[channel]) * weights[index % 5];
            }
            expected.push(((sum + 7) / 15) as u8);
        }
    }
    let loader =
        BoundedDatasetLoader::new_prepared(resized, BoundedLoaderConfig::default()).unwrap();
    let rgb = loader.read_indexed(0, 6, Some(&cancel)).unwrap();
    assert_eq!(rgb.rgb(), expected);
    assert!(rgb.is_native_rgb8());
}
