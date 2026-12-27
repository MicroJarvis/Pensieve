use image::ImageReader;
use pensieve_core::Cancellation;
use pensieve_engine::PackedGaussians;
use pensieve_io::sog::{self, SogVersion, SogWriteOptions};
use serde_json::Value;
use std::{fs, path::Path, process::Command};
use tempfile::TempDir;

fn write_large_sog(path: &Path, version: SogVersion) {
    let count = 4097;
    let mut transforms = Vec::with_capacity(count * 10);
    let mut sh = Vec::with_capacity(count * 3);
    let mut opacity = Vec::with_capacity(count);
    for index in 0..count {
        transforms.extend_from_slice(&[
            index as f32,
            2.0,
            3.0,
            1.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            -2.0,
            -3.0,
        ]);
        sh.extend_from_slice(&[0.1, 0.2, 0.3]);
        opacity.push(-0.5);
    }
    let model = PackedGaussians::from_parts(count, 1, transforms, sh, opacity).unwrap();
    sog::write(
        path,
        &model,
        SogWriteOptions { version },
        &Cancellation::default(),
    )
    .unwrap();
}

fn cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_pensieve-cli"))
        .args(args)
        .output()
        .unwrap()
}

fn one_json(output: &std::process::Output) -> Value {
    assert!(
        output.status.success(),
        "stderr={} stdout={}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    let stdout = String::from_utf8(output.stdout.clone()).unwrap();
    assert_eq!(stdout.lines().count(), 1, "stdout={stdout:?}");
    serde_json::from_str(stdout.trim()).unwrap()
}

#[test]
fn inspect_and_render_large_sog_matrix() {
    let dir = TempDir::new().unwrap();
    let v2 = dir.path().join("4097-v2.sog");
    let v3 = dir.path().join("4097-v3.sog");
    write_large_sog(&v2, SogVersion::V2);
    write_large_sog(&v3, SogVersion::V3);
    let toy = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/pensieve-io/tests/fixtures/sog/external-toy-cat.sog");
    for (name, input, points, sh_count) in [
        ("v2", &v2, 4097, 1),
        ("v3", &v3, 4097, 1),
        ("toy-cat", &toy, 23261, 16),
    ] {
        let input = input.to_str().unwrap();
        let inspected = one_json(&cli(&["inspect", input]));
        assert_eq!(inspected["points"], points);
        assert_eq!(inspected["metadata"]["data"], 0);
        assert_eq!(inspected["metadata"]["topology"], 0);
        assert_eq!(inspected["metadata"]["asset"], 1);
        assert_eq!(inspected["metadata"]["sh_count"], sh_count);
        let rendered = dir.path().join(format!("{name}-{points}-{sh_count}.png"));
        let rendered = rendered.to_str().unwrap();
        let report = one_json(&cli(&[
            "render", input, "--camera", "0", "0", "0", "--size", "64", "48", "--output", rendered,
        ]));
        assert_eq!(report["points"], points);
        assert_eq!(report["image"]["format"], "png");
        let image = ImageReader::open(rendered).unwrap().decode().unwrap();
        assert_eq!(image.width(), 64);
        assert_eq!(image.height(), 48);
        assert!(image.to_rgb8().pixels().any(|pixel| pixel.0 != [0, 0, 0]));
        assert!(fs::metadata(rendered).unwrap().len() > 100);
    }
}
