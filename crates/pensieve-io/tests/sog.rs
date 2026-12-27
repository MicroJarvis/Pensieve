//! Public API regressions. PENSIEVE_SOG_RUN optionally exports the inputs
//! and results to an independent Pillow reader (tools/recheck_sog.py).
use pensieve_core::Cancellation;
use pensieve_engine::PackedGaussians;
use pensieve_io::sog::{self, SogError, SogVersion, SogWriteOptions};
use std::fs;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sog")
}

fn source(k: usize) -> PackedGaussians {
    let mut transforms = Vec::new();
    let mut sh = Vec::new();
    let mut opacity = Vec::new();
    // Preserve the 257-row review sweep and add a negative largest
    // component in every WXYZ slot, each with nonzero retained components.
    for i in 0..261 {
        let t = (i % 257) as f32 / 256.0;
        let (s, c) = ((i as f32 * 0.37 - 0.8) * 0.5).sin_cos();
        let h = s * std::f32::consts::FRAC_1_SQRT_2;
        let mut q = match i % 3 {
            0 => [c, s, 0.0, 0.0],
            1 => [c, 0.0, s, 0.0],
            _ => [c, h, 0.0, h],
        };
        if i >= 257 {
            q = [0.2, 0.3, -0.1, 0.25];
            q[i - 257] = -0.9;
        }
        transforms.extend([-1000.0 + 2000.0 * t, -0.75 + 1.5 * t, 0.25 + 3.0 * t]);
        transforms.extend(q);
        transforms.extend([-19.5 + 19.0 * t, -2.0 + 3.0 * t, 0.5 - t]);
        for j in 0..3 * k {
            let band = j / 3;
            let channel = (j % 3) as f32;
            sh.push(if band == 0 {
                0.35 + 0.12 * channel + 0.2 * t
            } else {
                -4.5 + 0.37 * band as f32 + 0.11 * channel + 0.8 * t
            });
        }
        opacity.push(-8.0 + 16.0 * t);
    }
    PackedGaussians::from_parts(261, k, transforms, sh, opacity).unwrap()
}

fn angle(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(&i, &j)| f64::from(i) * f64::from(j))
            .sum::<f64>()
    };
    let cosine = dot(a, b).abs() / (dot(a, a) * dot(b, b)).sqrt();
    2.0 * cosine.clamp(0.0, 1.0).acos().to_degrees()
}

fn export_reference(path: &Path, model: &PackedGaussians) {
    let data = serde_json::json!({
        "transforms": model.transforms(), "sh": model.sh(), "logits": model.opacity_logits()
    });
    fs::write(path, serde_json::to_vec(&data).unwrap()).unwrap();
}

#[test]
fn both_versions_match_all_rotations_including_four_negative_largest_components() {
    let temp = tempfile::tempdir().unwrap();
    let dir = std::env::var_os("PENSIEVE_SOG_RUN")
        .map(PathBuf::from)
        .unwrap_or_else(|| temp.path().to_owned());
    for (version, k) in [(SogVersion::V2, 16), (SogVersion::V3, 25)] {
        let model = source(k);
        let options = SogWriteOptions { version };
        let name = format!("v{}", version.number());
        let path = dir.join(format!("{name}.sog"));
        sog::write(&path, &model, options, &Cancellation::default()).unwrap();
        assert_eq!(
            fs::read(&path).unwrap(),
            sog::encode(&model, options).unwrap()
        );
        let got = sog::read(&path).unwrap();
        assert_eq!(
            (got.version, got.count, got.model.sh_count()),
            (version, 261, k)
        );
        for i in 0..model.len() {
            let a = model.point(i).unwrap();
            let b = got.model.point(i).unwrap();
            let error = angle(a.rotation_wxyz, b.rotation_wxyz);
            assert!(error <= 1.2, "{version:?} row {i}: {error} degrees");
        }
        export_reference(&dir.join(format!("{name}.json")), &model);
        let ext = format!("playcanvas-{name}");
        let decoded = sog::read(&fixtures().join(format!("{ext}.sog"))).unwrap();
        assert_eq!(
            (decoded.version, decoded.count, decoded.model.sh_count()),
            (version, 257, 4)
        );
        export_reference(&dir.join(format!("{ext}.json")), &decoded.model);
    }
}

#[test]
fn bare_path_publish_and_recovery() {
    // Isolate the cwd from all other tests and never write in the source tree.
    if std::env::var_os("PENSIEVE_SOG_BARE_CHILD").is_none() {
        let dir = tempfile::tempdir().unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .current_dir(dir.path())
            .env("PENSIEVE_SOG_BARE_CHILD", "1")
            .args(["--exact", "bare_path_publish_and_recovery"])
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        assert_eq!(sog::read(&dir.path().join("bare.sog")).unwrap().count, 261);
        return;
    }
    let path = Path::new("bare.sog");
    let model = source(16);
    let save = || sog::write(path, &model, Default::default(), &Cancellation::default());
    fs::create_dir(path).unwrap();
    assert!(matches!(save(), Err(SogError::Io(_))));
    assert!(path.is_dir());
    assert_eq!(fs::read_dir(".").unwrap().count(), 1);
    fs::remove_dir(path).unwrap();
    save().unwrap();
}

#[test]
fn reject_duplicate_archive_entries_even_if_identical() {
    // Add an identical central-directory record pointing at the same
    // local entry. The high-level zip writer forbids adding duplicate names.
    let mut data = fs::read(fixtures().join("playcanvas-v2.sog")).unwrap();
    let mut end = data.split_off(data.len() - 22);
    let offset = u32::from_le_bytes(end[16..20].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(end[10..12].try_into().unwrap()) + 1;
    let len = 46
        + (28..34)
            .step_by(2)
            .map(|i| usize::from(u16::from_le_bytes([data[offset + i], data[offset + i + 1]])))
            .sum::<usize>();
    data.extend_from_within(offset..offset + len);
    end[8..10].copy_from_slice(&count.to_le_bytes());
    end[10..12].copy_from_slice(&count.to_le_bytes());
    end[12..16].copy_from_slice(&((data.len() - offset) as u32).to_le_bytes());
    data.extend(end);
    assert!(matches!(
        sog::read_bytes(&data),
        Err(SogError::DuplicateFile(_))
    ));
}

#[test]
fn reject_independently_mutated_packages() {
    let Some(dir) = std::env::var_os("PENSIEVE_SOG_RUN") else {
        return;
    };
    let mut seen = 0;
    for entry in fs::read_dir(Path::new(&dir).join("negative")).unwrap() {
        let path = entry.unwrap().path();
        let err = sog::read(&path).expect_err("accepted a malformed SOG package");
        println!(
            "rejected {}: {err}",
            path.file_name().unwrap().to_string_lossy()
        );
        seen += 1;
    }
    assert_eq!(seen, 25);
}
