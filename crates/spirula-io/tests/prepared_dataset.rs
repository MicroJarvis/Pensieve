use spirula_core::{
    CancelReason, CancelToken, ColorBasis, ErrorCode, ReferenceModelTensors, TrainConfig,
};
use spirula_io::{
    BoundedDatasetLoader, BoundedLoaderConfig, ColmapLoadConfig, NativeSplatPly, ParsedDataset,
    PreparedDataset, TempHarness, admit_active_normal_sidecars, bind_geometry_sidecar_contents,
    load_colmap_dataset, write_native_splat_ply,
};
use std::fs;
use std::path::{Path, PathBuf};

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

fn write_init_ply(path: &Path, position: f32) {
    write_native_splat_ply(
        path,
        ReferenceModelTensors {
            means: &[[position, 2.0, 3.0].into(), [4.0, 5.0, 6.0].into()],
            quats_wxyz: &[[2.0, 1.0, 0.0, 0.0]; 2],
            scales_log: &[[-1.0, -2.0, -3.0].into(); 2],
            opacities_logit: &[-3.0, 0.5],
            features_dc: &[[0.1, 0.2, 0.3].into(); 2],
            features_sh: &[0.25; 18],
        },
        2,
        ColorBasis::try_new(1, 0).unwrap(),
        &CancelToken::new(),
    )
    .unwrap();
}

#[test]
fn init_ply_file_and_directory_bind_same_bytes_and_own_snapshot() {
    let temp = TempHarness::new().unwrap();
    let path = temp.path().join("splat.ply");
    let copy = temp.path().join("copy.ply");
    write_init_ply(&path, 1.0);
    fs::copy(&path, &copy).unwrap();
    let original_len = fs::metadata(&path).unwrap().len();
    let cancel = CancelToken::new();
    let plain = prepare(tiny());
    assert_eq!(
        plain.identity().digest,
        "810e7bb9846258b130ff43e85edaa52c782eb6084265c62d957717753e53077f",
    );
    let mut by_file = plain.clone();
    let mut by_directory = plain.clone();
    by_file.bind_init_ply(&copy, 2, u64::MAX, &cancel).unwrap();
    by_directory
        .bind_init_ply(temp.path(), 2, u64::MAX, &cancel)
        .unwrap();
    assert_eq!(by_file.identity(), by_directory.identity());
    assert_ne!(plain.identity(), by_directory.identity());
    assert!(plain.init_ply().is_none());
    assert_eq!(by_directory.dataset().points, plain.dataset().points);

    let model = by_directory.init_ply().unwrap();
    assert_eq!(model.basis, ColorBasis::try_new(1, 0).unwrap());
    assert_eq!(model.means, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    assert_eq!(model.quats_wxyz, [[2.0, 1.0, 0.0, 0.0]; 2]);
    assert_eq!(model.scales_log, [[-1.0, -2.0, -3.0]; 2]);
    assert_eq!(model.opacities_logit, [-3.0, 0.5]);
    assert_eq!(model.features_dc, [[0.1, 0.2, 0.3]; 2]);
    assert_eq!(model.features_sh, [0.25; 18]);
    let ledger = by_directory.retained_owned_payload_bytes(&cancel).unwrap();
    assert_eq!(
        ledger - plain.retained_owned_payload_bytes(&cancel).unwrap(),
        (size_of::<NativeSplatPly>() + 2 * (14 + 9) * size_of::<f32>()) as u64,
    );
    let shared = by_directory.clone();
    assert!(std::ptr::eq(shared.init_ply().unwrap(), model));
    assert_eq!(
        shared.retained_owned_payload_bytes(&cancel).unwrap(),
        ledger
    );

    write_init_ply(&path, 7.0);
    assert_eq!(fs::metadata(&path).unwrap().len(), original_len);
    let mut changed = plain;
    changed.bind_init_ply(&path, 2, u64::MAX, &cancel).unwrap();
    assert_ne!(changed.identity().digest, by_directory.identity().digest);
    assert_eq!(changed.init_ply().unwrap().means[0][0], 7.0);
    assert_eq!(model.means[0][0], 1.0);
}

#[test]
fn init_ply_budget_row_cap_and_cancellation_fail_before_binding() {
    let temp = TempHarness::new().unwrap();
    let path = temp.path().join("splat.ply");
    write_init_ply(&path, 1.0);
    let cancel = CancelToken::new();
    let mut prepared = prepare(tiny());
    let original_identity = prepared.identity().clone();
    let mut too_small = prepared.retained_owned_payload_bytes(&cancel).unwrap();
    let mut fits = too_small + 8192;
    prepared
        .clone()
        .bind_init_ply(&path, 2, fits, &cancel)
        .unwrap();
    while fits - too_small > 1 {
        let budget = too_small + (fits - too_small) / 2;
        if prepared
            .clone()
            .bind_init_ply(&path, 2, budget, &cancel)
            .is_ok()
        {
            fits = budget;
        } else {
            too_small = budget;
        }
    }
    let error = prepared
        .bind_init_ply(&path, 2, fits - 1, &cancel)
        .unwrap_err();
    assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(
        error.context_value(spirula_core::ContextKey::Field),
        Some("native_ply_model")
    );
    assert_eq!(
        prepared
            .bind_init_ply(&path, 1, fits, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange,
    );
    let canceled = CancelToken::new();
    canceled.request(CancelReason::User);
    assert_eq!(
        prepared
            .bind_init_ply(&path, 2, fits, &canceled)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled,
    );
    assert_eq!(prepared.identity(), &original_identity);
    assert!(prepared.init_ply().is_none());
    prepared.bind_init_ply(&path, 2, fits, &cancel).unwrap();
    assert_eq!(
        prepared
            .bind_init_ply(&path, 2, fits, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidState,
    );
}

#[test]
fn init_ply_run_directory_uses_lexical_order_and_direct_file_precedence() {
    let temp = TempHarness::new().unwrap();
    let root = temp.path();
    for (checkpoint, position) in [
        ("step-9", 9.0),
        ("step-10.ckpt", 10.0),
        ("archive.ckpt.keep", 2.0),
        ("zz-unrelated", 100.0),
    ] {
        let path = root.join(checkpoint);
        fs::create_dir(&path).unwrap();
        write_init_ply(&path.join("splat.ply"), position);
    }
    fs::create_dir(root.join("step-z-empty")).unwrap();
    fs::create_dir_all(root.join("zz-splat-dir.ckpt/splat.ply")).unwrap();
    fs::write(root.join("zzz.ckpt"), b"checkpoint must be a directory").unwrap();
    let plain = prepare(tiny());
    let cancel = CancelToken::new();
    let bind = |path: &Path| {
        let mut prepared = plain.clone();
        prepared.bind_init_ply(path, 2, u64::MAX, &cancel).unwrap();
        prepared
    };
    let run = bind(root);
    let direct_checkpoint = bind(&root.join("step-9"));
    assert_eq!(run.init_ply().unwrap().means[0][0], 9.0);
    assert_eq!(run.identity(), direct_checkpoint.identity());

    let later = root.join("zz.ckpt.backup");
    fs::create_dir(&later).unwrap();
    write_init_ply(&later.join("splat.ply"), 11.0);
    assert_eq!(bind(root).init_ply().unwrap().means[0][0], 11.0);
    write_init_ply(&root.join("splat.ply"), 1.0);
    assert_eq!(bind(root).init_ply().unwrap().means[0][0], 1.0);
}

#[test]
fn init_ply_run_directory_rejects_missing_candidates_and_non_ply_filename() {
    let temp = TempHarness::new().unwrap();
    let other = temp.path().join("splat.data");
    write_init_ply(&other, 1.0);
    fs::create_dir(temp.path().join("step-empty")).unwrap();
    fs::create_dir_all(temp.path().join("nested.ckpt/splat.ply")).unwrap();
    let cancel = CancelToken::new();
    let mut prepared = prepare(tiny());
    assert_eq!(
        prepared
            .bind_init_ply(temp.path(), 2, u64::MAX, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::NotFound,
    );
    assert_eq!(
        prepared
            .bind_init_ply(&other, 2, u64::MAX, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::UnsupportedFormat,
    );
    assert!(prepared.init_ply().is_none());
}

#[test]
fn init_ply_run_directory_rejects_malformed_selected_file() {
    let temp = TempHarness::new().unwrap();
    let earlier = temp.path().join("step-1");
    let later = temp.path().join("step-2");
    fs::create_dir(&earlier).unwrap();
    fs::create_dir(&later).unwrap();
    write_init_ply(&earlier.join("splat.ply"), 1.0);
    fs::write(later.join("splat.ply"), b"broken\n").unwrap();

    let mut prepared = prepare(tiny());
    let identity = prepared.identity().clone();
    let error = prepared
        .bind_init_ply(temp.path(), 2, u64::MAX, &CancelToken::new())
        .unwrap_err();
    assert_eq!(error.code(), ErrorCode::MalformedRecord);
    assert_eq!(prepared.identity(), &identity);
    assert!(prepared.init_ply().is_none());
}

#[test]
fn init_ply_run_discovery_budget_is_independent_of_entry_count() {
    let temp = TempHarness::new().unwrap();
    let winner = temp.path().join("step-z");
    fs::create_dir(&winner).unwrap();
    let source = winner.join("splat.ply");
    write_init_ply(&source, 1.0);
    let plain = prepare(tiny());
    let cancel = CancelToken::new();
    let live = plain.retained_owned_payload_bytes(&cancel).unwrap();
    let bind = |budget| {
        let mut prepared = plain.clone();
        prepared.bind_init_ply(temp.path(), 2, budget, &cancel)?;
        Ok::<_, spirula_core::DomainError>(prepared)
    };
    let mut lower = live;
    let mut upper = live + 64 * 1024;
    assert!(bind(upper).is_ok());
    while upper - lower > 1 {
        let budget = lower + (upper - lower) / 2;
        if bind(budget).is_ok() {
            upper = budget;
        } else {
            lower = budget;
        }
    }
    let first = bind(upper).unwrap();
    let error = bind(upper - 1).unwrap_err();
    assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
    for step in 0..64 {
        let checkpoint = temp.path().join(format!("step-{step:03}"));
        fs::create_dir(&checkpoint).unwrap();
        fs::copy(&source, checkpoint.join("splat.ply")).unwrap();
    }
    assert_eq!(bind(upper).unwrap().identity(), first.identity());
    assert_eq!(
        bind(upper - 1).unwrap_err().code(),
        ErrorCode::ValueOutOfRange
    );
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
fn active_normal_identity_detects_same_size_valid_png_replacement_and_survives_relocation() {
    let source = tiny();
    let frame = &source.frames[0];
    let normal_png = |channel| {
        let mut encoded = Vec::new();
        let mut encoder = png::Encoder::new(&mut encoded, frame.width, frame.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_compression(png::Compression::NoCompression);
        let mut writer = encoder.write_header().unwrap();
        let pixels = [128, 128, channel].repeat((frame.width * frame.height) as usize);
        writer.write_image_data(&pixels).unwrap();
        writer.finish().unwrap();
        encoded
    };
    let original = normal_png(255);
    let replacement = normal_png(0);
    assert_ne!(original, replacement);
    assert_eq!(original.len(), replacement.len());

    let first_root = TempHarness::new().unwrap();
    let second_root = TempHarness::new().unwrap();
    let first = relocated(&source, &first_root);
    let second = relocated(&source, &second_root);
    let write_normal = |temp: &TempHarness, bytes: &[u8]| {
        let normals = temp.path().join("normals");
        fs::create_dir_all(&normals).unwrap();
        fs::write(normals.join("0.png"), bytes).unwrap();
    };
    write_normal(&first_root, &original);
    write_normal(&second_root, &original);
    let config = TrainConfig {
        load_normals: true,
        normal_supervision_weight: 0.1,
        depth_supervision_weight: 0.0,
        ..TrainConfig::default()
    };
    let cancel = CancelToken::new();
    let bind = |dataset| {
        let mut prepared = prepare(dataset);
        prepared
            .bind_geometry_supervision(&config, &cancel)
            .unwrap();
        prepared
    };
    let bound = bind(first.clone());
    assert_eq!(bound.identity(), bind(second).identity());
    assert_ne!(bound.identity(), prepare(first.clone()).identity());

    let mut sidecars = admit_active_normal_sidecars(&first, &config, &cancel).unwrap();
    let original_digest = bind_geometry_sidecar_contents(&mut sidecars, &cancel).unwrap();
    bound
        .validate_geometry_supervision(None, Some(original_digest))
        .unwrap();
    let sidecar = &sidecars[&0];
    assert_eq!(sidecar.read_verified(&cancel).unwrap(), original);
    write_normal(&first_root, &replacement);
    assert_eq!(
        sidecar.read_verified(&cancel).unwrap_err().code(),
        ErrorCode::IntegrityMismatch
    );
    let changed_digest = bind_geometry_sidecar_contents(&mut sidecars, &cancel).unwrap();
    assert_eq!(
        bound
            .validate_geometry_supervision(None, Some(changed_digest))
            .unwrap_err()
            .code(),
        ErrorCode::IntegrityMismatch
    );
    assert_ne!(bound.identity(), bind(first).identity());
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
