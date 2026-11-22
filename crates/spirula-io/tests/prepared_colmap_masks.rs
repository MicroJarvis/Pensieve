use std::io::Cursor;
use std::path::PathBuf;

use spirula_core::{CancelReason, CancelToken, ContextKey, ErrorCode, TrainConfig};
use spirula_io::auxiliary_admit::admit_prepared_auxiliary_inputs;
use spirula_io::{
    ColmapLoadConfig, MaskPartition, MaskRow, PreparedDataset, TempHarness, load_colmap_dataset,
};

const BUDGET: u64 = 1 << 20;

fn fixture() -> TempHarness {
    fixture_with_size(4, 4)
}

fn fixture_with_size(width: u32, height: u32) -> TempHarness {
    let temp = TempHarness::new().unwrap();
    let mut images = String::new();
    let mut bytes = Cursor::new(Vec::new());
    image::RgbImage::new(width, height)
        .write_to(&mut bytes, image::ImageFormat::Png)
        .unwrap();
    for (index, name) in ["a", "b", "c", "d", "e"].into_iter().enumerate() {
        std::fs::write(
            temp.prepare_file(format!("images/{name}.png")).unwrap(),
            bytes.get_ref(),
        )
        .unwrap();
        let id = index + 1;
        images.push_str(&format!("{id} 1 0 0 0 {index} 0 0 3 {name}.png\n\n"));
    }
    std::fs::write(
        temp.prepare_file("cameras.txt").unwrap(),
        format!("3 PINHOLE {width} {height} 9 10 2 2\n"),
    )
    .unwrap();
    std::fs::write(temp.prepare_file("images.txt").unwrap(), images).unwrap();
    std::fs::write(temp.prepare_file("points3D.txt").unwrap(), "").unwrap();
    temp
}

fn prepared(temp: &TempHarness, cancel: &CancelToken) -> PreparedDataset {
    let options = ColmapLoadConfig {
        split: "all".into(),
        ..Default::default()
    };
    let mut dataset = load_colmap_dataset(temp.path(), &options, Some(cancel)).unwrap();
    dataset.split.train = vec![0, 1];
    dataset.split.validation = vec![2];
    dataset.split.eval = vec![3, 4];
    PreparedDataset::prepare(dataset, cancel).unwrap()
}

fn mask(temp: &TempHarness, name: &str, width: u32, height: u32, pixels: Vec<u8>) -> PathBuf {
    let path = temp.prepare_file(format!("masks/{name}")).unwrap();
    image::GrayImage::from_raw(width, height, pixels)
        .unwrap()
        .save_with_format(&path, image::ImageFormat::Png)
        .unwrap();
    path
}

#[test]
fn mask_partitions_candidate_order_flip_and_inclusive_offset() {
    let temp = fixture();
    let cancel = CancelToken::new();
    let config = TrainConfig {
        flip_mask: true,
        mask_boundary_offset: 0.25,
        ..TrainConfig::default()
    };
    let mut source = vec![9; 16];
    source[5] = 0;
    mask(&temp, "c.png.png", 4, 4, source);
    mask(&temp, "c.png", 4, 4, vec![0; 16]);
    let mut prepared = prepared(&temp, &cancel);
    let before = prepared.identity().clone();
    prepared
        .bind_colmap_masks(&config, &cancel, BUDGET)
        .unwrap();
    let masks = prepared.colmap_masks().unwrap();
    admit_prepared_auxiliary_inputs(&prepared, &config, &cancel, BUDGET).unwrap();
    assert_ne!(prepared.identity(), &before);
    assert!(masks.is_active(MaskPartition::Training));
    assert!(!masks.is_active(MaskPartition::HeldOut));
    assert_eq!(
        masks.read(0, MaskPartition::Training, 0, &cancel).unwrap(),
        MaskRow::AllValid
    );
    assert_eq!(
        masks.read(3, MaskPartition::HeldOut, 0, &cancel).unwrap(),
        MaskRow::Disabled
    );
    assert_eq!(
        masks
            .read(2, MaskPartition::Training, BUDGET, &cancel)
            .unwrap(),
        MaskRow::Binary {
            width: 4,
            height: 4,
            pixels: vec![0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        }
    );
    assert_eq!(
        masks
            .read(3, MaskPartition::Training, 0, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
}

#[test]
fn mask_held_out_scalar_fallback_binding_and_tampering() {
    let temp = fixture();
    let cancel = CancelToken::new();
    let path = mask(&temp, "d_mask.png", 1, 1, vec![0]);
    let config = TrainConfig {
        flip_mask: true,
        mask_boundary_offset: -1.0,
        ..TrainConfig::default()
    };
    let original = prepared(&temp, &cancel);
    let mut dataset = original.clone();
    let baseline = original.retained_owned_payload_bytes(&cancel).unwrap();
    dataset.bind_colmap_masks(&config, &cancel, BUDGET).unwrap();
    let retained = dataset.retained_owned_payload_bytes(&cancel).unwrap() - baseline;
    assert!(retained > 0);
    assert_eq!(
        dataset
            .clone()
            .retained_owned_payload_bytes(&cancel)
            .unwrap(),
        baseline + retained
    );
    let masks = dataset.colmap_masks().unwrap();
    let peak = masks.read_peak_bytes(3, MaskPartition::HeldOut).unwrap();
    assert_eq!(
        masks
            .read(3, MaskPartition::HeldOut, peak - 1, &cancel)
            .unwrap_err()
            .context_value(ContextKey::Field),
        Some("mask_host_bytes")
    );
    assert_eq!(
        masks
            .read(3, MaskPartition::HeldOut, peak, &cancel)
            .unwrap(),
        MaskRow::Binary {
            width: 1,
            height: 1,
            pixels: vec![1]
        }
    );
    assert_eq!(masks.read_peak_bytes(4, MaskPartition::HeldOut).unwrap(), 0);
    assert_eq!(
        masks.read(4, MaskPartition::HeldOut, 0, &cancel).unwrap(),
        MaskRow::AllValid
    );
    assert_eq!(
        masks.read(1, MaskPartition::Training, 0, &cancel).unwrap(),
        MaskRow::Disabled
    );

    let mut exact = original.clone();
    let error = exact
        .bind_colmap_masks(&config, &cancel, retained + peak - 1)
        .unwrap_err();
    assert_eq!(
        error.context_value(ContextKey::Field),
        Some("mask_host_bytes")
    );
    assert!(exact.colmap_masks().is_none());
    assert_eq!(exact.identity(), original.identity());
    exact
        .bind_colmap_masks(&config, &cancel, retained + peak)
        .unwrap();
    assert_eq!(exact.identity(), dataset.identity());

    let alternate_dir = temp.prepare_file("other-masks/d_mask.png").unwrap();
    std::fs::copy(&path, alternate_dir).unwrap();
    let mut alternate = original.clone();
    let alternate_config = TrainConfig {
        mask_dir: "other-masks".into(),
        ..config.clone()
    };
    alternate
        .bind_colmap_masks(&alternate_config, &cancel, BUDGET)
        .unwrap();
    assert_ne!(alternate.identity(), dataset.identity());

    let relocated = fixture();
    let mut relocated_input = prepared(&relocated, &cancel);
    std::fs::copy(&path, relocated.prepare_file("masks/d_mask.png").unwrap()).unwrap();
    relocated_input
        .bind_colmap_masks(&config, &cancel, BUDGET)
        .unwrap();
    assert_eq!(relocated_input.identity(), dataset.identity());

    let renamed = path.with_file_name("d.png.png");
    std::fs::rename(&path, &renamed).unwrap();
    let mut selected_differently = original.clone();
    selected_differently
        .bind_colmap_masks(&config, &cancel, BUDGET)
        .unwrap();
    assert_ne!(selected_differently.identity(), dataset.identity());
    std::fs::rename(&renamed, &path).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[32] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    assert_eq!(
        masks
            .read(3, MaskPartition::HeldOut, peak, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::IntegrityMismatch
    );
    cancel.request(CancelReason::User);
    assert!(masks.read(4, MaskPartition::HeldOut, 0, &cancel).is_err());
}

#[test]
fn active_mask_rejects_shape_format_and_unsupported_transforms() {
    let temp = fixture();
    let cancel = CancelToken::new();
    let config = TrainConfig::default();
    let original = prepared(&temp, &cancel);
    let mut absent = original.clone();
    absent.bind_colmap_masks(&config, &cancel, 0).unwrap();
    assert_eq!(absent.identity(), original.identity());
    let mut dataset = original.clone();
    let path = mask(&temp, "a.png", 2, 5, vec![1; 10]);
    let failed = dataset
        .bind_colmap_masks(&config, &cancel, BUDGET)
        .unwrap_err();
    assert_eq!(failed.code(), ErrorCode::UnimplementedOption);
    assert!(failed.message().contains("final RGB size"));
    std::fs::write(&path, b"not PNG").unwrap();
    assert_eq!(
        dataset
            .bind_colmap_masks(&config, &cancel, BUDGET)
            .unwrap_err()
            .code(),
        ErrorCode::MalformedRecord
    );
    std::fs::copy(temp.path().join("images/a.png"), &path).unwrap();
    assert_eq!(
        dataset
            .bind_colmap_masks(&config, &cancel, BUDGET)
            .unwrap_err()
            .code(),
        ErrorCode::UnimplementedOption
    );
    std::fs::remove_file(&path).unwrap();
    mask(&temp, "a.png", 4, 4, vec![1; 16]);
    for config in [
        TrainConfig {
            progressive_resolution: true,
            ..config.clone()
        },
        TrainConfig {
            exif_orientation: "apply".into(),
            ..config.clone()
        },
    ] {
        assert_eq!(
            dataset
                .bind_colmap_masks(&config, &cancel, BUDGET)
                .unwrap_err()
                .code(),
            ErrorCode::UnimplementedOption
        );
    }
    let mut resized = prepared(&temp, &cancel)
        .with_colmap_fixed_resolution(2.0, "floor", &cancel, BUDGET)
        .unwrap();
    assert!(resized.bind_colmap_masks(&config, &cancel, BUDGET).is_err());
    mask(&temp, "a.png", 2, 2, vec![0, 1, 128, 255]);
    resized.bind_colmap_masks(&config, &cancel, BUDGET).unwrap();
    assert_eq!(
        resized
            .colmap_masks()
            .unwrap()
            .read(0, MaskPartition::Training, BUDGET, &cancel)
            .unwrap(),
        MaskRow::Binary {
            width: 2,
            height: 2,
            pixels: vec![0, 1, 1, 1]
        }
    );
}

#[test]
fn undersized_training_mask_uses_anchored_group_shape() {
    let temp = fixture();
    let cancel = CancelToken::new();
    mask(&temp, "a.png", 2, 3, vec![0, 128, 1, 0, 255, 64]);
    let config = TrainConfig {
        flip_mask: true,
        ..TrainConfig::default()
    };
    let mut input = prepared(&temp, &cancel);
    input.bind_colmap_masks(&config, &cancel, BUDGET).unwrap();
    let masks = input.colmap_masks().unwrap();
    assert_eq!(
        masks
            .read(0, MaskPartition::Training, BUDGET, &cancel)
            .unwrap(),
        MaskRow::Binary {
            width: 4,
            height: 4,
            pixels: vec![1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0],
        }
    );
    assert_eq!(
        masks.read(1, MaskPartition::Training, 0, &cancel).unwrap(),
        MaskRow::AllValid
    );

    let mut nonzero_offset = prepared(&temp, &cancel);
    let offset_config = TrainConfig {
        mask_boundary_offset: 0.25,
        ..config.clone()
    };
    assert_eq!(
        nonzero_offset
            .bind_colmap_masks(&offset_config, &cancel, BUDGET)
            .unwrap_err()
            .code(),
        ErrorCode::UnimplementedOption
    );

    mask(&temp, "b.png", 1, 1, vec![4]);
    mask(&temp, "c.png", 4, 4, vec![4; 16]);
    let mut unanchored = prepared(&temp, &cancel);
    let error = unanchored
        .bind_colmap_masks(&config, &cancel, BUDGET)
        .unwrap_err();
    assert_eq!(error.code(), ErrorCode::UnimplementedOption);
    assert!(error.message().contains("training group"));

    mask(&temp, "b.png", 4, 4, vec![4; 16]);
    unanchored
        .bind_colmap_masks(&config, &cancel, BUDGET)
        .unwrap();
    assert_eq!(
        unanchored
            .colmap_masks()
            .unwrap()
            .read(0, MaskPartition::Training, BUDGET, &cancel)
            .unwrap(),
        masks
            .read(0, MaskPartition::Training, BUDGET, &cancel)
            .unwrap()
    );

    mask(&temp, "d.png", 2, 3, vec![4; 6]);
    let mut held_out = prepared(&temp, &cancel);
    let error = held_out
        .bind_colmap_masks(&config, &cancel, BUDGET)
        .unwrap_err();
    assert_eq!(error.code(), ErrorCode::UnimplementedOption);
    assert!(error.message().contains("only in training groups"));
}

#[test]
fn undersized_training_mask_charges_both_live_planes() {
    let temp = fixture_with_size(512, 512);
    let cancel = CancelToken::new();
    mask(&temp, "a.png", 2, 2, vec![0, 7, 0, 9]);
    let mut input = prepared(&temp, &cancel);
    input
        .bind_colmap_masks(&TrainConfig::default(), &cancel, BUDGET)
        .unwrap();
    let masks = input.colmap_masks().unwrap();
    let peak = masks.read_peak_bytes(0, MaskPartition::Training).unwrap();
    assert_eq!(peak, 512 * 512 + 4);
    assert_eq!(
        masks
            .read(0, MaskPartition::Training, peak - 1, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::AllocationFailed
    );
    let MaskRow::Binary {
        width,
        height,
        pixels,
    } = masks
        .read(0, MaskPartition::Training, peak, &cancel)
        .unwrap()
    else {
        panic!("expected a mask plane");
    };
    assert_eq!((width, height, pixels.len()), (512, 512, 512 * 512));
    assert_eq!((pixels[255], pixels[256]), (0, 1));
}
