//! Independent COLMAP fixture bytes. No solver, training backend or real media.
use pensieve_engine::{LearningRates, TrainingSample};
use pensieve_io::colmap::{self, Masks};
use pensieve_project::{
    Evaluation, MediaKind, MediaProblem, Metric, MissingMedia, Project, Run, RunConfig, Sampling,
};
use pensieve_reconstruction::{ImageId, Reconstruction, Scale, ScalePolicy};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

const TABLES: [&str; 3] = ["cameras.bin", "images.bin", "points3D.bin"];
const IDS: [u32; 3] = [13, 7, 42];
const POINT: u64 = u64::MAX - 32;

struct Source {
    dir: PathBuf,
    model: Reconstruction,
    sampling: Sampling,
}

fn source(base: &Path, masked: bool) -> Source {
    let dir = base.join(if masked { "白天" } else { "night" });
    let k = if masked { 1_u32 } else { 2 };
    let (w, h) = (16 * k, 12 * k);
    let scale = if masked {
        Scale::MetersPerUnit(0.12345678912345678)
    } else {
        Scale::Unknown
    };
    fs::create_dir_all(dir.join("images/sub")).unwrap();
    fs::create_dir_all(dir.join("masks/sub")).unwrap();
    let mut cams = 3_u64.to_le_bytes().to_vec();
    let mut images = 3_u64.to_le_bytes().to_vec();
    let mut points = 2_u64.to_le_bytes().to_vec();
    for (i, (code, params)) in [
        (0_i32, vec![15.125, 8., 6.]),
        (1, vec![17., 16.25, 8., 6.]),
        (
            4,
            vec![
                18.75,
                16.,
                8.,
                6.,
                0.01234567891234567,
                -0.01,
                0.002,
                -0.003,
            ],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let camera = 10 + i as u32;
        cams.extend(camera.to_le_bytes());
        cams.extend(code.to_le_bytes());
        cams.extend(u64::from(w).to_le_bytes());
        cams.extend(u64::from(h).to_le_bytes());
        cams.extend(params.into_iter().flat_map(f64::to_le_bytes));
        let name = format!("sub/{i}.png");
        image::RgbImage::from_pixel(w, h, image::Rgb([i as u8, 77, 125]))
            .save(dir.join("images").join(&name))
            .unwrap();
        if masked {
            image::GrayImage::from_pixel(w, h, image::Luma([100 + i as u8]))
                .save(dir.join(format!("masks/{name}.png")))
                .unwrap();
        }
        images.extend(IDS[i].to_le_bytes());
        images.extend(
            [
                2.0,
                0.0625,
                -0.125,
                0.25,
                i as f64,
                -0.0,
                -0.12345678912345678,
            ]
            .into_iter()
            .flat_map(f64::to_le_bytes),
        );
        images.extend(camera.to_le_bytes());
        images.extend(name.bytes());
        images.push(0);
        images.extend(2_u64.to_le_bytes());
        for (x, y, p) in [
            (1.0000000000000002_f64, 2.25_f64, POINT),
            (7.25, 5.5, if i == 1 { u64::MAX } else { 71 }),
        ] {
            images.extend(x.to_le_bytes());
            images.extend(y.to_le_bytes());
            images.extend(p.to_le_bytes());
        }
    }
    for (key, p, track) in [(0_u32, POINT, vec![7_u32, 42, 13]), (1, 71, vec![13, 42])] {
        points.extend(p.to_le_bytes());
        points.extend(
            [0.125, -1.0000000000000002, 2.5 + f64::from(key)]
                .into_iter()
                .flat_map(f64::to_le_bytes),
        );
        points.extend([254, 11, key as u8]);
        points.extend(0.010203040506070809_f64.to_le_bytes());
        points.extend((track.len() as u64).to_le_bytes());
        for id in track {
            points.extend(id.to_le_bytes());
            points.extend(key.to_le_bytes());
        }
    }
    for (file, bytes) in TABLES.into_iter().zip([cams, images, points]) {
        fs::write(dir.join(file), bytes).unwrap();
    }
    let model = colmap::read(
        &dir,
        &dir,
        if masked { Masks::Required } else { Masks::None },
        if masked { "source-A" } else { "source-B" },
        scale,
        ScalePolicy::AllowUnknown,
    )
    .unwrap();
    let [a, b, c] = IDS.map(|n| ImageId(n.into()));
    let sampling = if masked {
        Sampling {
            image_scale: 0.5,
            train: vec![a, b],
            validation: vec![c],
            sample_to_image: vec![b, a],
        }
    } else {
        Sampling {
            image_scale: 0.25,
            train: vec![b, c],
            validation: vec![a],
            sample_to_image: vec![c, b],
        }
    };
    Source {
        dir: dir.canonicalize().unwrap(),
        model,
        sampling,
    }
}

fn save(p: &mut Project, id: &str, s: &Source) {
    p.save_dataset(id, &s.model, &s.dir, s.sampling.clone())
        .unwrap();
}

fn run(id: &str, dataset: &str, parent: Option<&str>, source: &Source) -> Run {
    let offset = f64::from(id.as_bytes()[0]);
    Run {
        config: RunConfig {
            run_id: id.into(),
            dataset_id: dataset.into(),
            scale: source.model.manifest().scale,
            resolution: [8, 6],
            sample_to_image: source.sampling.sample_to_image.clone(),
            sample: TrainingSample(1),
            max_steps: 2000,
            rates: LearningRates {
                position: 0.00012345678912345678,
                rotation: 0.001,
                scale: 0.005,
                color_dc: 0.002,
                color_rest: 0.0002,
                opacity: 0.012,
            },
            branch: format!("branch-{id}"),
            parent_run: parent.map(str::to_owned),
        },
        metrics: [1, 17, 1024]
            .map(|step| Metric {
                step,
                loss: 0.12345678912345678 + f64::from(step),
                psnr: offset / 3.,
                point_count: 5_000_000_000 + u64::from(step),
                learning_rate: 0.0000102030405060708,
                timestamp_ms: 1790000000123 + i64::from(step),
            })
            .to_vec(),
        evaluations: [17, 1000]
            .map(|step| Evaluation {
                step,
                loss: 0.125,
                psnr: offset / 2.1,
                ssim: 0.9898765432123456,
                timestamp_ms: 1790000000321 + i64::from(step),
            })
            .to_vec(),
    }
}

#[derive(Debug, PartialEq)]
struct Entry {
    bytes: Option<Vec<u8>>,
    modified: SystemTime,
    #[cfg(unix)]
    inode: u64,
}

fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Entry> {
    let mut entries = BTreeMap::new();
    for child in fs::read_dir(dir).unwrap() {
        let path = child.unwrap().path();
        let meta = path.symlink_metadata().unwrap();
        if meta.is_dir() {
            entries.extend(snapshot(&path));
        }
        let bytes = meta.is_file().then(|| fs::read(&path).unwrap());
        entries.insert(
            path,
            Entry {
                bytes,
                modified: meta.modified().unwrap(),
                #[cfg(unix)]
                inode: std::os::unix::fs::MetadataExt::ino(&meta),
            },
        );
    }
    entries
}

fn check_cleanup(tmp: tempfile::TempDir) {
    let path = tmp.path().canonicalize().unwrap();
    for file in snapshot(&path).keys() {
        let name = file.file_name().unwrap().to_string_lossy();
        assert!(
            !name.starts_with(".pensieve-stage-") && !name.contains(".db-"),
            "{file:?}"
        );
    }
    #[cfg(target_os = "macos")]
    {
        let output = std::process::Command::new("/usr/sbin/lsof")
            .args(["-nP", "-p", &std::process::id().to_string(), "-Fn"])
            .output()
            .unwrap();
        assert!(output.status.success());
        let files = String::from_utf8_lossy(&output.stdout);
        assert!(files.contains("datasets_runs_io"));
        assert!(
            !files.contains(path.to_str().unwrap()),
            "open fixture descriptor: {files}"
        );
    }
    tmp.close().unwrap();
    assert!(!path.exists());
}

fn verify_dataset(p: &Project, path: &Path, id: &str, s: &Source) -> usize {
    let d = p.dataset(id).unwrap();
    assert_eq!(d.manifest(), s.model.manifest());
    assert_eq!(d.reconstruction().unwrap(), s.model);
    let index = d.index();
    assert_eq!(index.dataset_id, id);
    assert_eq!(index.root, s.dir);
    assert_eq!(index.sampling, s.sampling);
    assert_eq!(index.references.len(), 3);
    for (image, r) in s.model.manifest().images.iter().zip(&index.references) {
        assert_eq!(image.id, r.image_id);
        assert_eq!(image.mask.is_some(), r.mask.is_some());
        for (original, file) in
            std::iter::once((&image.original, &r.image)).chain(image.mask.iter().zip(&r.mask))
        {
            assert_eq!(file.relative, original.path);
            assert_eq!(
                file.sha256[..],
                Sha256::digest(fs::read(s.dir.join(&original.path)).unwrap())[..]
            );
        }
    }
    let dir = path.join("datasets").join(id);
    assert_eq!(snapshot(&dir).len(), 4);
    TABLES
        .iter()
        .map(|name| {
            let bytes = fs::read(s.dir.join(name)).unwrap();
            assert_eq!(fs::read(dir.join(name)).unwrap(), bytes);
            bytes.len()
        })
        .sum()
}

// Query named columns independently of the production SELECT order.
fn verify_sql(path: &Path, run: &Run) {
    let db = path
        .join("training/runs")
        .join(&run.config.run_id)
        .join("metrics.db");
    let conn =
        rusqlite::Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .unwrap();
    for m in &run.metrics {
        let row = conn
            .query_row(
                "SELECT loss,psnr,point_count,learning_rate,timestamp_ms FROM metrics WHERE step=?",
                [m.step],
                |r| {
                    Ok((
                        r.get::<_, f64>(0)?,
                        r.get::<_, f64>(1)?,
                        r.get::<_, u64>(2)?,
                        r.get::<_, f64>(3)?,
                        r.get::<_, i64>(4)?,
                    ))
                },
            )
            .unwrap();
        assert_eq!(
            row,
            (
                m.loss,
                m.psnr,
                m.point_count,
                m.learning_rate,
                m.timestamp_ms
            )
        );
    }
    for e in &run.evaluations {
        let row = conn
            .query_row(
                "SELECT loss,psnr,ssim,timestamp_ms FROM evaluations WHERE step=?",
                [e.step],
                |r| {
                    Ok((
                        r.get::<_, f64>(0)?,
                        r.get::<_, f64>(1)?,
                        r.get::<_, f64>(2)?,
                        r.get::<_, i64>(3)?,
                    ))
                },
            )
            .unwrap();
        assert_eq!(row, (e.loss, e.psnr, e.ssim, e.timestamp_ms));
    }
    conn.close().unwrap();
}

#[test]
fn round_trip_and_incremental_publication() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("scene.pensieve");
    let a = source(tmp.path(), true);
    let mut b = source(tmp.path(), false);
    let mut p = Project::create(&path, "test", "scene").unwrap();
    save(&mut p, "day", &a);
    let before = snapshot(&path.join("datasets/day"));
    save(&mut p, "night", &b);
    b.sampling.image_scale = 0.125;
    save(&mut p, "night", &b);
    assert_eq!(before, snapshot(&path.join("datasets/day")));
    let mut runs = [
        run("A", "day", None, &a),
        run("B", "night", None, &b),
        run("C", "day", Some("A"), &a),
    ];
    for r in &runs {
        p.save_run(r).unwrap();
    }
    drop(p);
    let mut p = Project::open(&path).unwrap();
    assert_eq!(p.dataset_ids().unwrap(), ["day", "night"]);
    assert_eq!(p.run_ids().unwrap(), ["A", "B", "C"]);
    assert!(p.missing_media().unwrap().is_empty());
    let bytes = verify_dataset(&p, &path, "day", &a) + verify_dataset(&p, &path, "night", &b);
    for r in &runs {
        assert_eq!(p.run(&r.config.run_id).unwrap(), *r);
        verify_sql(&path, r);
    }
    let dir = path.join("training/runs/C");
    fs::write(dir.join("checkpoint"), b"extra").unwrap();
    let unrelated = || {
        let mut state = snapshot(&path);
        state.retain(|file, _| !file.starts_with(&dir) && file != dir.parent().unwrap());
        state
    };
    let before = unrelated();
    let child = &mut runs[2];
    child.config.max_steps = 3000;
    child.metrics.push(Metric {
        step: 2500,
        ..child.metrics[0]
    });
    child.evaluations.push(Evaluation {
        step: 2500,
        ..child.evaluations[0]
    });
    p.save_run(child).unwrap();
    drop(p);
    assert_eq!(unrelated(), before);
    assert_eq!(fs::read(dir.join("checkpoint")).unwrap(), b"extra");
    let p = Project::open(&path).unwrap();
    for r in &runs {
        assert_eq!(p.run(&r.config.run_id).unwrap(), *r);
        verify_sql(&path, r);
    }
    println!(
        "datasets=2 tables=6 bytes={bytes} cameras=6 images=6 masks=3 keypoints=12 unmatched=2 points=4 track_entries=10 runs=3 metrics={} evaluations={} untouched_entries={} differences=0",
        runs.iter().map(|r| r.metrics.len()).sum::<usize>(),
        runs.iter().map(|r| r.evaluations.len()).sum::<usize>(),
        before.len()
    );
    drop(p);
    check_cleanup(tmp);
}

#[test]
fn offline_media_reconnect_checks_each_candidate() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("move.pensieve");
    let a = source(tmp.path(), true);
    let b = source(tmp.path(), false);
    let mut p = Project::create(&path, "test", "move").unwrap();
    save(&mut p, "day", &a);
    save(&mut p, "night", &b);
    let r = run("A", "day", None, &a);
    p.save_run(&r).unwrap();
    drop(p);
    let image = a.dir.join("images/sub/0.png");
    let mask = a.dir.join("masks/sub/2.png.png");
    let moved = a.dir.join("moved.png");
    let backup = fs::read(&mask).unwrap();
    fs::rename(&image, &moved).unwrap();
    fs::remove_file(&mask).unwrap();
    let mut p = Project::open(&path).unwrap();
    let expected = [
        MissingMedia {
            dataset_id: "day".into(),
            image_id: ImageId(13),
            kind: MediaKind::Image,
            path: image.clone(),
            problem: MediaProblem::Missing,
        },
        MissingMedia {
            dataset_id: "day".into(),
            image_id: ImageId(42),
            kind: MediaKind::Mask,
            path: mask.clone(),
            problem: MediaProblem::Missing,
        },
    ];
    assert_eq!(p.missing_media().unwrap(), expected);
    let original = p.dataset("day").unwrap();
    assert_eq!(original.manifest(), a.model.manifest());
    assert!(original.reconstruction().is_err());
    verify_dataset(&p, &path, "night", &b);
    assert_eq!(p.run("A").unwrap(), r);
    let before = snapshot(&path);
    fs::copy(a.dir.join("images/sub/1.png"), &image).unwrap();
    fs::write(&mask, &backup).unwrap();
    assert_eq!(p.missing_media().unwrap()[0].problem, MediaProblem::Changed);
    assert!(p.reconnect_dataset("day", &a.dir, BTreeMap::new()).is_err());
    assert_eq!(snapshot(&path), before);
    fs::remove_file(&image).unwrap();
    let new = tmp.path().join("relocated");
    fs::rename(&a.dir, &new).unwrap();
    let remap = BTreeMap::from([
        ((ImageId(13), MediaKind::Image), "moved.png".to_owned()),
        ((ImageId(42), MediaKind::Mask), "changed.png".to_owned()),
    ]);
    let candidate = new.join("changed.png");
    let mut bad = backup.clone();
    bad[20] ^= 1;
    fs::write(&candidate, bad).unwrap();
    assert!(p.reconnect_dataset("day", &new, remap.clone()).is_err());
    assert_eq!(snapshot(&path), before);
    assert_eq!(p.dataset("day").unwrap(), original);
    fs::write(candidate, backup).unwrap();
    p.reconnect_dataset("day", &new, remap).unwrap();
    drop(p);
    let p = Project::open(&path).unwrap();
    assert!(p.missing_media().unwrap().is_empty());
    let mut m = a.model.manifest().clone();
    m.images[0].original.path = "moved.png".into();
    m.images[2].mask.as_mut().unwrap().path = "changed.png".into();
    let d = p.dataset("day").unwrap();
    assert_eq!(d.index().root, new.canonicalize().unwrap());
    assert_eq!(d.reconstruction().unwrap().manifest(), &m);
    for f in TABLES {
        assert_eq!(
            fs::read(new.join(f)).unwrap(),
            fs::read(path.join("datasets/day").join(f)).unwrap()
        );
    }
    assert_eq!(p.run("A").unwrap(), r);
    println!("missing=2 wrong_candidates_rejected=2 remapped=2 remaining=0 differences=0");
    drop(p);
    check_cleanup(tmp);
}

#[test]
fn corrupt_records_are_rejected_without_repair() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("corrupt.pensieve");
    let a = source(tmp.path(), true);
    let mut p = Project::create(&path, "test", "damage").unwrap();
    save(&mut p, "day", &a);
    let r = run("A", "day", None, &a);
    p.save_run(&r).unwrap();
    drop(p);
    for name in TABLES {
        let file = path.join("datasets/day").join(name);
        let bytes = fs::read(&file).unwrap();
        fs::write(&file, &bytes[..bytes.len() - 1]).unwrap();
        let before = snapshot(&path);
        let p = Project::open(&path).unwrap();
        assert!(p.dataset("day").is_err());
        assert!(p.run("A").is_err());
        assert_eq!(snapshot(&path), before);
        drop(p);
        fs::write(file, bytes).unwrap();
    }
    let images = path.join("datasets/day/images.bin");
    let bytes = fs::read(&images).unwrap();
    let pos = bytes
        .windows(8)
        .position(|b| b == POINT.to_le_bytes())
        .unwrap();
    let mut wrong = bytes.clone();
    wrong[pos..pos + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    fs::write(&images, wrong).unwrap();
    assert!(matches!(
        colmap::read_sparse(images.parent().unwrap(), "test", Scale::Unknown),
        Err(colmap::Error::Contract(
            pensieve_reconstruction::Diagnostic {
                code: pensieve_reconstruction::Code::PointLinkMismatch,
                ..
            }
        ))
    ));
    fs::write(&images, bytes).unwrap();
    let dir = path.join("training/runs/A");
    for (name, bad) in [
        ("config.json", b"{".to_vec()),
        (
            "config.json",
            serde_json::to_vec(&RunConfig {
                max_steps: 3000,
                ..r.config.clone()
            })
            .unwrap(),
        ),
        ("metrics.db", vec![0; 500]),
    ] {
        let file = dir.join(name);
        let bytes = fs::read(&file).unwrap();
        fs::write(&file, bad).unwrap();
        let before = snapshot(&path);
        let mut p = Project::open(&path).unwrap();
        assert!(p.run("A").is_err());
        assert!(p.save_run(&r).is_err());
        assert_eq!(snapshot(&path), before);
        verify_dataset(&p, &path, "day", &a);
        drop(p);
        fs::write(file, bytes).unwrap();
    }
    let p = Project::open(&path).unwrap();
    fs::write(dir.join("metrics.db-wal"), b"dirty").unwrap();
    assert!(p.run("A").is_err());
    fs::remove_file(dir.join("metrics.db-wal")).unwrap();
    assert_eq!(p.run("A").unwrap(), r);
    println!("truncated_bins=3 malformed_or_mismatched_config=2 corrupt_db=1 sidecar=1 repairs=0");
    drop(p);
    check_cleanup(tmp);
}

#[test]
fn sqlite_failure_and_post_commit_failure_retry_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("rollback.pensieve");
    let a = source(tmp.path(), true);
    let mut p = Project::create(&path, "test", "retry").unwrap();
    save(&mut p, "day", &a);
    let mut r = run("A", "day", None, &a);
    let before = snapshot(&path);
    let mut invalid = r.clone();
    invalid.metrics.push(invalid.metrics[0].clone());
    assert!(
        p.save_run(&invalid)
            .unwrap_err()
            .to_string()
            .contains("UNIQUE")
    );
    assert_eq!(snapshot(&path), before);
    assert!(p.run_ids().unwrap().is_empty());
    assert!(!path.join("training/runs").exists());
    p.save_run(&r).unwrap();
    let before = snapshot(&path);
    let mut bad = r.clone();
    bad.evaluations.push(bad.evaluations[0].clone());
    assert!(p.save_run(&bad).unwrap_err().to_string().contains("UNIQUE"));
    assert_eq!(snapshot(&path), before);
    bad = r.clone();
    bad.metrics.reverse();
    // Valid SQL, but ordered readback after commit differs. No publication.
    assert!(
        p.save_run(&bad)
            .unwrap_err()
            .to_string()
            .contains("readback")
    );
    assert_eq!(snapshot(&path), before);
    let mut changed = a.sampling.clone();
    changed.image_scale = 0.75;
    assert!(p.save_dataset("day", &a.model, &a.dir, changed).is_err());
    assert_eq!(snapshot(&path), before);
    drop(p);
    let mut p = Project::open(&path).unwrap();
    assert_eq!(p.run("A").unwrap(), r);
    r.metrics[0].loss = 0.123;
    p.save_run(&r).unwrap();
    drop(p);
    assert_eq!(Project::open(&path).unwrap().run("A").unwrap(), r);
    println!(
        "duplicate_series=2 after_commit_rejections=1 dataset_conflict=1 successful_retries=2 dirty_entries=0"
    );
    check_cleanup(tmp);
}

#[test]
fn escapes_and_invalid_lineage_are_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("paths.pensieve");
    let a = source(tmp.path(), true);
    let mut p = Project::create(&path, "test", "paths").unwrap();
    save(&mut p, "day", &a);
    let r = run("A", "day", None, &a);
    p.save_run(&r).unwrap();
    let before = snapshot(&path);
    for bad in ["..", "../day", "a/b", "/tmp/out", "a\\b", "a:b", "."] {
        assert!(p.dataset(bad).is_err());
        assert!(
            p.save_dataset(bad, &a.model, &a.dir, a.sampling.clone())
                .is_err()
        );
        assert!(p.save_run(&run(bad, "day", None, &a)).is_err());
        let rename = BTreeMap::from([((ImageId(13), MediaKind::Image), bad.to_owned())]);
        assert!(p.reconnect_dataset("day", &a.dir, rename).is_err());
    }
    for parent in ["../A", "missing", "B"] {
        assert!(p.save_run(&run("B", "day", Some(parent), &a)).is_err());
    }
    let mut bad = run("B", "day", Some("A"), &a);
    bad.config.sample_to_image.reverse();
    assert!(p.save_run(&bad).is_err());
    bad.config.sample_to_image.reverse();
    bad.config.scale = Scale::Unknown;
    assert!(p.save_run(&bad).is_err());
    assert_eq!(snapshot(&path), before);
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let file = a.dir.join("images/sub/0.png");
        let outside = tmp.path().join("outside.png");
        fs::rename(&file, &outside).unwrap();
        symlink(&outside, &file).unwrap();
        assert!(p.reconnect_dataset("day", &a.dir, BTreeMap::new()).is_err());
        assert_eq!(
            p.missing_media().unwrap()[0].problem,
            MediaProblem::Inaccessible
        );
        let runs = path.join("training/runs");
        let target = tmp.path().join("runs");
        fs::rename(&runs, &target).unwrap();
        symlink(&target, &runs).unwrap();
        let untouched = snapshot(&target);
        assert!(p.run("A").is_err());
        assert!(p.save_run(&r).is_err());
        assert_eq!(snapshot(&target), untouched);
    }
    println!("unsafe_names=7 invalid_parents=3 mapping_or_scale_conflicts=2");
    drop(p);
    check_cleanup(tmp);
}
