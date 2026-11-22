use std::fs;
use std::path::Path;

use spirula_core::{CancelReason, CancelToken, ContextKey, ErrorCode, TrainConfig};
use spirula_io::{
    ColmapLoadConfig, TempHarness, load_colmap_dataset, load_colmap_dataset_budgeted, load_dataset,
};

const XYZ: [[f64; 3]; 2] = [
    [1_000_000.25, 2_000_000.5, 3_000_000.75],
    [1_000_001.25, 2_000_001.5, 3_000_001.75],
];
const RGB: [u8; 3] = [10, 20, 30];
const PROPERTIES: &str = "property double x\nproperty double y\nproperty double z\n\
                          property uchar red\nproperty uchar green\nproperty uchar blue\n";

fn colmap_fixture(root: &Path) {
    let recon = root.join("sparse/0");
    fs::create_dir_all(&recon).unwrap();
    fs::write(
        recon.join("cameras.txt"),
        "1 PINHOLE 640 480 500 500 320 240\n",
    )
    .unwrap();
    fs::write(
        recon.join("images.txt"),
        "1 1 0 0 0 0 0 5 1 first.png\n\n2 1 0 0 0 1 0 5 1 second.png\n\n",
    )
    .unwrap();
    fs::write(recon.join("points3D.txt"), "1 1 2 3 255 0 0 0\n").unwrap();
}

fn load_config(seed: &str) -> ColmapLoadConfig {
    let config = TrainConfig {
        data_format: "colmap".into(),
        seed_pointcloud: seed.into(),
        scene_center: "none".into(),
        ..TrainConfig::default()
    };
    let mut cfg = ColmapLoadConfig::try_from_train_config(&config).unwrap();
    cfg.require_image_files = false;
    cfg.fit_to_image = false;
    cfg
}

fn write_seed(path: &Path, binary: bool) {
    let encoding = if binary {
        "binary_little_endian"
    } else {
        "ascii"
    };
    let mut bytes =
        format!("ply\nformat {encoding} 1.0\nelement vertex 2\n{PROPERTIES}end_header\n")
            .into_bytes();
    for [x, y, z] in XYZ {
        if binary {
            for coord in [x, y, z] {
                bytes.extend_from_slice(&coord.to_le_bytes());
            }
            bytes.extend_from_slice(&RGB);
        } else {
            bytes.extend(format!("{x} {y} {z} 10 20 30\n").bytes());
        }
    }
    fs::write(path, bytes).unwrap();
}

/// Source cases from the pinned `src/data/tests/seed_pointcloud_test.cpp`.
#[test]
fn explicit_seed_replaces_sparse_points_before_centering() {
    let dataset = TempHarness::new().unwrap();
    let external = TempHarness::new().unwrap();
    let root = dataset.path();
    colmap_fixture(root);
    for seed in ["", "sparse"] {
        let native = load_dataset(root, &load_config(seed), None).unwrap();
        assert_eq!(native.points.num(), 1);
        assert_eq!(native.points.points[0].xyz, [1.0, 2.0, 3.0]);
    }
    let native = load_dataset(root, &load_config("sparse"), None).unwrap();
    fs::write(root.join("sparse/0/points3D.txt"), "corrupt\n").unwrap();

    let relative = root.join("seed with space.ply");
    let absolute = external.path().join("seed.ply");
    write_seed(&relative, false);
    write_seed(&absolute, true);
    for seed in ["seed with space.ply", absolute.to_str().unwrap()] {
        let mut cfg = load_config(seed);
        let raw = load_colmap_dataset(root, &cfg, None).unwrap();
        assert_eq!(raw.points.num(), 2);
        assert_eq!(raw.summary.num_points, 2);
        assert_eq!(raw.frames[0].c2w, native.frames[0].c2w);
        for (point, expected) in raw.points.points.iter().zip(XYZ) {
            assert_eq!(point.xyz, expected);
            assert_eq!(point.rgb, RGB);
            assert!(point.track.is_empty());
        }

        cfg.scene_center = "point-mean".into();
        let centered = load_dataset(root, &cfg, None).unwrap();
        assert_eq!(centered.center, [1_000_000.75, 2_000_001.0, 3_000_001.25]);
        assert_eq!(centered.points.points[0].xyz, [-0.5; 3]);
        assert_eq!(centered.points.points[1].xyz, [0.5; 3]);
        for (origin, component) in [3, 7, 11].into_iter().enumerate() {
            assert_eq!(
                centered.frames[0].c2w[component],
                raw.frames[0].c2w[component] - centered.center[origin]
            );
        }
    }
    fs::remove_file(root.join("sparse/0/points3D.txt")).unwrap();
    assert_eq!(
        load_dataset(root, &load_config("seed with space.ply"), None)
            .unwrap()
            .points
            .num(),
        2
    );
}

#[test]
fn invalid_seed_never_falls_back_to_sparse_points() {
    let dataset = TempHarness::new().unwrap();
    let root = dataset.path();
    colmap_fixture(root);
    let cfg = load_config("seed.ply");
    let path = root.join("seed.ply");
    assert_eq!(
        load_dataset(root, &cfg, None).unwrap_err().code(),
        ErrorCode::NotFound
    );
    fs::create_dir(&path).unwrap();
    assert_eq!(
        load_dataset(root, &cfg, None).unwrap_err().code(),
        ErrorCode::UnsupportedFormat
    );
    fs::remove_dir(&path).unwrap();
    for (count, body, expected) in [
        (0, "", ErrorCode::MalformedRecord),
        (1, "nan 2 3 10 20 30\n", ErrorCode::ValueOutOfRange),
    ] {
        let ply = format!(
            "ply\nformat ascii 1.0\nelement vertex {count}\n{PROPERTIES}end_header\n{body}"
        );
        fs::write(&path, ply).unwrap();
        assert_eq!(load_dataset(root, &cfg, None).unwrap_err().code(), expected);
    }
    let properties = PROPERTIES.replace("property uchar blue\n", "");
    fs::write(
        &path,
        format!("ply\nformat ascii 1.0\nelement vertex 1\n{properties}end_header\n1 2 3 10 20\n"),
    )
    .unwrap();
    let err = load_dataset(root, &cfg, None).unwrap_err();
    assert_eq!(err.code(), ErrorCode::MalformedRecord);
    assert_eq!(err.context_value(ContextKey::Field), Some("ply_rgb"));
}

#[test]
fn explicit_seed_observes_load_budget_file_cap_and_cancellation() {
    let dataset = TempHarness::new().unwrap();
    let root = dataset.path();
    colmap_fixture(root);
    let cfg = load_config("seed.ply");
    let path = root.join("seed.ply");
    write_seed(&path, true);
    let file = fs::OpenOptions::new().write(true).open(path).unwrap();
    let budget = 64 * 1024;
    file.set_len(budget).unwrap();
    assert!(load_colmap_dataset_budgeted(root, &load_config("sparse"), None, budget).is_ok());
    let err = load_colmap_dataset_budgeted(root, &cfg, None, budget).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(err.context_value(ContextKey::Field), Some("ply_file"));
    file.set_len(spirula_io::colmap::MAX_COLMAP_FILE_BYTES + 1)
        .unwrap();
    let err = load_dataset(root, &cfg, None).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(err.context_value(ContextKey::Field), Some("file_size"));
    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    assert_eq!(
        load_dataset(root, &cfg, Some(&cancel)).unwrap_err().code(),
        ErrorCode::Canceled
    );
}

#[test]
fn unified_loader_rejects_seed_for_non_colmap_input() {
    let dataset = TempHarness::new().unwrap();
    let mut cfg = load_config("seed.ply");
    cfg.format = Some("nerfstudio".into());
    let err = load_dataset(dataset.path(), &cfg, None).unwrap_err();
    assert_eq!(err.code(), ErrorCode::UnimplementedOption);
    assert_eq!(
        err.context_value(ContextKey::Field),
        Some("seed_pointcloud")
    );
}
