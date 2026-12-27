use super::*;
use image::{GrayImage, Luma, Rgb, RgbImage, Rgba, RgbaImage};
use pensieve_brush::BrushLoader;
use pensieve_io::media::Failure;
use pensieve_reconstruction::{
    Calibration, Camera as ModelCamera, CameraId, Frame, Image, Manifest, Raster, Scale,
    ScalePolicy, Source, VERSION, WorldFrame, WorldToCamera,
};
use std::time::{Duration, Instant};
use tempfile::TempDir;

const IDS: [u64; 6] = [41, 8, 93, 17, 62, 3];
const HELD: [ImageId; 2] = [ImageId(62), ImageId(8)];

fn fixture() -> (TempDir, Reconstruction) {
    let root = tempfile::tempdir().unwrap();
    let mut m = Manifest {
        version: VERSION,
        source: Source::External("pensieve-synthetic".into()),
        source_version: "127".into(),
        world_frame: WorldFrame::RightHandedXRightYDownZForward,
        scale: Scale::Unknown,
        cameras: vec![ModelCamera {
            id: CameraId(19),
            calibration: Calibration {
                width: 3,
                height: 2,
                model: "PINHOLE".into(),
                parameters: vec![3., 2., 1.5, 1.],
            },
        }],
        images: vec![],
        frames: vec![],
        points: vec![],
    };
    for id in IDS {
        let raster = |path| Raster {
            path,
            width: 3,
            height: 2,
        };
        let original = raster(format!("{id}.png"));
        let file = root.path().join(&original.path);
        if id == 3 {
            RgbImage::from_pixel(3, 2, Rgb([3, 77, 103]))
                .save(file)
                .unwrap();
        } else {
            RgbaImage::from_pixel(3, 2, Rgba([id as u8, 77, 103, 128]))
                .save(file)
                .unwrap();
        }
        let mask = (id > 20).then(|| {
            let mask = raster(format!("mask-{id}.png"));
            GrayImage::from_fn(3, 2, |x, y| Luma([id as u8 + (x + 3 * y) as u8]))
                .save(root.path().join(&mask.path))
                .unwrap();
            mask
        });
        m.images.push(Image {
            id: ImageId(id),
            original,
            mask,
            keypoints: vec![],
        });
        m.frames.push(Frame {
            image_id: ImageId(id),
            camera_id: CameraId(19),
            world_to_camera: WorldToCamera {
                rotation_wxyz: [1., 0., 0., 0.],
                translation: [-(id as f64), 0., 0.],
            },
        });
    }
    m.frames.reverse();
    let model = Reconstruction::new(m, root.path(), ScalePolicy::AllowUnknown).unwrap();
    (root, model)
}

fn split(root: &TempDir, model: &Reconstruction, ids: &[ImageId]) -> Result<Dataset, LoadError> {
    Dataset::synthetic(model, root.path(), ClipPlanes::new(1., 100.).unwrap(), ids)
}

fn full(queue: &Prefetch, capacity: usize) {
    let start = Instant::now();
    while queue.queued() < capacity {
        assert!(start.elapsed() < Duration::from_secs(3));
        thread::sleep(Duration::from_millis(1));
    }
    // Leave the producer blocked with no consumer progress.
    thread::sleep(Duration::from_millis(5));
    assert_eq!((queue.queued(), queue.occupied()), (capacity, capacity));
}

fn replay(data: &Dataset, cursor: Cursor, capacity: usize, n: usize) -> (Vec<u64>, Cursor) {
    let mut queue = data
        .prefetch(cursor, capacity, Box::new(BrushLoader))
        .unwrap();
    let mut ids = vec![];
    for step in 0..n {
        full(&queue, capacity);
        println!("ready {} {}", queue.queued(), queue.occupied());
        let before = queue.cursor().position;
        assert_eq!(before, cursor.position + step as u64);
        let sample = queue.next().unwrap().unwrap();
        let id = sample.id.0;
        ids.push(id);
        let b = sample.batch;
        assert_eq!(b.camera().pose.center().x, id as f64);
        assert_eq!(b.camera().intrinsics.size().to_array(), [3, 2]);
        assert_eq!((b.masked(), b.has_alpha()), (id > 20, id != 3));
        let expected: Vec<u8> = (0..6)
            .flat_map(|i| match id {
                3 => [3, 77, 103, 255],
                17 => [9, 39, 52, 128],
                41 | 93 => [id as u8, 77, 103, id as u8 + i],
                _ => panic!("unexpected training view {id}"),
            })
            .collect();
        assert_eq!(b.rgba(), expected);
        println!(
            "sample {before} {id} {} {} {:?}",
            b.masked(),
            b.has_alpha(),
            b.rgba()
        );
    }
    full(&queue, capacity);
    println!("full {} {}", queue.queued(), queue.occupied());
    queue.cancel().unwrap();
    assert!(queue.worker.is_none() && queue.next().is_none());
    assert_eq!((queue.queued(), queue.occupied()), (0, 0));
    let saved = queue.cursor();
    assert_eq!(
        saved,
        Cursor {
            position: cursor.position + n as u64,
            ..cursor
        }
    );
    println!(
        "cancel {} {} {}",
        saved.position,
        queue.queued(),
        queue.occupied()
    );
    (ids, saved)
}

#[test]
fn slow_consumer() {
    let (root, model) = fixture();
    let data = split(&root, &model, &HELD).unwrap();
    let train: Vec<_> = data.training_ids().map(|id| id.0).collect();
    let eval: Vec<_> = data.evaluation().iter().map(|v| v.id().0).collect();
    assert_eq!(train, [41, 93, 17, 3]);
    assert_eq!(eval, [8, 62]);
    println!("split {train:?} {eval:?}");
    // Poison held-out files after validation. A training read would fail.
    for id in eval {
        std::fs::write(root.path().join(format!("{id}.png")), []).unwrap();
    }
    let seed = std::env::var("PENSIEVE_127_SEED").map_or(127, |s| s.parse().unwrap());
    let start = Cursor { seed, position: 0 };
    let (first, end) = replay(&data, start, 1, 12);
    assert_eq!((first.clone(), end), replay(&data, start, 3, 12));
    for epoch in first.chunks_exact(train.len()) {
        assert_eq!(BTreeSet::from_iter(epoch), BTreeSet::from_iter(&train));
    }
    let (mut resumed, saved) = replay(&data, start, 2, 5);
    let (rest, stop) = replay(&data, saved, 2, 7);
    resumed.extend(rest);
    assert_eq!(resumed, first);
    assert_eq!(stop, end);
    if seed == 127 {
        assert_ne!(
            first,
            replay(
                &data,
                Cursor {
                    seed: !seed,
                    ..start
                },
                2,
                12
            )
            .0
        );
    }
}

#[test]
fn split_and_limits() {
    let (root, model) = fixture();
    let open = |ids: &[ImageId]| split(&root, &model, ids);
    assert_eq!(
        open(&[HELD[0]; 2]).err(),
        Some(LoadError::DuplicateEvaluation(HELD[0]))
    );
    assert_eq!(
        open(&[ImageId(0)]).err(),
        Some(LoadError::UnknownEvaluation(ImageId(0)))
    );
    assert_eq!(
        open(&IDS.map(ImageId)).err(),
        Some(LoadError::NoTrainingViews)
    );
    let data = open(&[]).unwrap();
    assert!(data.evaluation().is_empty());
    let end = Cursor {
        seed: 0,
        position: u64::MAX - 1,
    };
    for cap in [0, usize::MAX] {
        assert_eq!(
            data.prefetch(end, cap, Box::new(BrushLoader)).err(),
            Some(LoadError::InvalidCapacity)
        );
    }
    let mut last = data.prefetch(end, 2, Box::new(BrushLoader)).unwrap();
    last.next().unwrap().unwrap();
    assert!(last.next().is_none());
    assert_eq!(last.cursor().position, u64::MAX);
    let mut m = model.manifest().clone();
    let rebuild = |m| Reconstruction::new(m, root.path(), ScalePolicy::AllowUnknown).unwrap();
    m.images[1].original = m.images[0].original.clone();
    assert!(matches!(
        split(&root, &rebuild(m.clone()), &HELD),
        Err(LoadError::Views(ViewError::AliasedRaster(_)))
    ));
    m.source = Source::External("unreviewed".into());
    assert_eq!(
        split(&root, &rebuild(m), &HELD).err(),
        Some(LoadError::Views(ViewError::UnsupportedSource))
    );
}

#[test]
fn errors_stop_at_failed_cursor() {
    let (root, model) = fixture();
    let data = split(
        &root,
        &model,
        &IDS[1..].iter().copied().map(ImageId).collect::<Vec<_>>(),
    )
    .unwrap();
    let start = Cursor {
        seed: 0,
        position: 9,
    };
    let mask = root.path().join("mask-41.png");
    let mut queue = data.prefetch(start, 1, Box::new(BrushLoader)).unwrap();
    full(&queue, 1);
    // With no spare permit there cannot be a second decoded sample.
    RgbImage::new(3, 2).save(&mask).unwrap();
    queue.next().unwrap().unwrap();
    let failed = |mut q: Prefetch, position, expected| {
        let Some(Err(LoadError::Batch(ImageId(41), BatchError::Media(e)))) = q.next() else {
            panic!("missing media failure");
        };
        assert_eq!(e.failure, expected);
        assert!(q.next().is_none());
        assert_eq!(q.cursor().position, position);
        assert_eq!(q.occupied(), 0);
        println!(
            "failed {} {} {:?}",
            q.cursor().position,
            q.occupied(),
            e.failure
        );
    };
    failed(queue, 10, Failure::MaskFormat);
    GrayImage::new(2, 2).save(&mask).unwrap();
    failed(
        data.prefetch(start, 2, Box::new(BrushLoader)).unwrap(),
        9,
        Failure::MaskSize {
            expected: [3, 2],
            actual: [2, 2],
        },
    );
    RgbImage::new(1, 1)
        .save(root.path().join("41.png"))
        .unwrap();
    failed(
        data.prefetch(start, 2, Box::new(BrushLoader)).unwrap(),
        9,
        Failure::CameraSize {
            expected: [3, 2],
            actual: [1, 1],
        },
    );
    std::fs::write(root.path().join("41.png"), []).unwrap();
    failed(
        data.prefetch(start, 2, Box::new(BrushLoader)).unwrap(),
        9,
        Failure::UnsupportedFormat,
    );
}

const START: Cursor = Cursor {
    seed: 0,
    position: 0,
};

fn only(root: &TempDir, model: &Reconstruction, id: u64) -> Dataset {
    let held: Vec<_> = IDS.into_iter().filter(|&i| i != id).map(ImageId).collect();
    split(root, model, &held).unwrap()
}

#[test]
fn wide_ids() {
    let (root, model) = fixture();
    let mut manifest = model.manifest().clone();
    let wide = ImageId(4_294_967_304);
    manifest.images[0].id = wide;
    manifest
        .frames
        .iter_mut()
        .find(|f| f.image_id == ImageId(41))
        .unwrap()
        .image_id = wide;
    let model = Reconstruction::new(manifest, root.path(), ScalePolicy::AllowUnknown).unwrap();
    let data = split(&root, &model, &HELD).unwrap();
    let queue = data.prefetch(START, 2, Box::new(BrushLoader)).unwrap();
    let mut ids: Vec<_> = queue.take(4).map(|s| s.unwrap().id.0).collect();
    ids.sort_unstable();
    assert_eq!(ids, [3, 17, 93, wide.0], "R2 wide");
    assert_eq!(data.evaluation()[0].id(), ImageId(8));
    println!("epoch {ids:?} held 8");
}

#[test]
fn camera_mapping() {
    let (root, model) = fixture();
    let mut m = model.manifest().clone();
    let mut second = m.cameras[0].clone();
    second.id = CameraId(23);
    second.calibration.parameters[0] = 4.;
    m.frames
        .iter_mut()
        .find(|f| f.image_id == ImageId(93))
        .unwrap()
        .camera_id = second.id;
    m.cameras.push(second);
    let model = Reconstruction::new(m, root.path(), ScalePolicy::AllowUnknown).unwrap();
    let data = split(&root, &model, &HELD).unwrap();
    let mut queue = data.prefetch(START, 1, Box::new(BrushLoader)).unwrap();
    for _ in 0..4 {
        let sample = queue.next().unwrap().unwrap();
        let camera = sample.batch.camera();
        let fx = camera.intrinsics.focal().x;
        assert_eq!(
            fx,
            if sample.id == ImageId(93) { 4. } else { 3. },
            "R2 camera"
        );
        assert_eq!(camera.pose.center().x, sample.id.0 as f64);
        println!("camera {} {fx}", sample.id.0);
    }
}

#[test]
fn pixel_alignment() {
    let (root, model) = fixture();
    RgbaImage::from_fn(3, 2, |x, y| {
        let i = (x + y * 3) as u8;
        Rgba([7 + 37 * i, 231 - 31 * i, 17 + 9 * i, 128])
    })
    .save(root.path().join("93.png"))
    .unwrap();
    GrayImage::from_fn(3, 2, |x, y| Luma([(x + y * 3) as u8 * 51]))
        .save(root.path().join("mask-93.png"))
        .unwrap();
    let data = only(&root, &model, 93);
    let mut queue = data.prefetch(START, 1, Box::new(BrushLoader)).unwrap();
    let batch = queue.next().unwrap().unwrap().batch;
    assert_eq!(
        batch.rgba(),
        [
            7, 231, 17, 0, 44, 200, 26, 51, 81, 169, 35, 102, 118, 138, 44, 153, 155, 107, 53, 204,
            192, 76, 62, 255,
        ],
        "R2 flip"
    );
    println!("aligned {:?}", batch.rgba());
}

#[test]
fn epoch_resume() {
    let (root, model) = fixture();
    let data = split(&root, &model, &HELD).unwrap();
    let read = |position, count| {
        data.prefetch(Cursor { position, ..START }, 2, Box::new(BrushLoader))
            .unwrap()
            .take(count)
            .map(|s| s.unwrap().id.0)
            .collect::<Vec<_>>()
    };
    let all = read(0, 12);
    for cut in [4, 8] {
        let ids = read(cut, 4);
        assert_eq!(ids, all[cut as usize..cut as usize + 4], "R2 resume");
        println!("resume {cut} {ids:?}");
    }
}

#[test]
fn hard_links() {
    let (root, model) = fixture();
    let held = root.path().join("8.png");
    std::fs::remove_file(&held).unwrap();
    std::fs::hard_link(root.path().join("41.png"), &held).unwrap();
    assert_eq!(
        split(&root, &model, &HELD).err(),
        Some(LoadError::Views(ViewError::AliasedRaster(
            held.canonicalize().unwrap()
        ))),
        "R2 alias"
    );
}

#[test]
fn error_file() {
    let (root, model) = fixture();
    let data = only(&root, &model, 93);
    let base = root.path().canonicalize().unwrap();
    let mask = base.join("mask-93.png");
    std::fs::write(&mask, []).unwrap();
    let mut queue = data.prefetch(START, 2, Box::new(BrushLoader)).unwrap();
    let Some(Err(LoadError::Batch(ImageId(93), BatchError::Media(e)))) = queue.next() else {
        panic!("missing mask failure");
    };
    assert_eq!(e.media_path, base.join("93.png"));
    assert_eq!(e.file.as_ref(), Some(&mask), "R2 wrong-file");
    assert_eq!(e.failure, Failure::UnsupportedFormat);
    assert!(queue.next().is_none());
    assert_eq!(queue.cursor(), START);
    println!("mask error {}", mask.file_name().unwrap().to_str().unwrap());
}

#[test]
fn replace_loader() {
    struct Alternate;
    struct Solid(Camera);
    impl HostBatch<Camera> for Solid {
        fn camera(&self) -> Camera {
            self.0
        }
        fn rgba(&self) -> &[u8] {
            &[255; 24]
        }
        fn masked(&self) -> bool {
            false
        }
        fn has_alpha(&self) -> bool {
            false
        }
    }
    impl BatchLoader<View, Camera, MediaError> for Alternate {
        fn load(
            &mut self,
            view: &View,
        ) -> Result<Box<dyn HostBatch<Camera>>, BatchError<MediaError>> {
            if view.id() == ImageId(41) {
                return Err(BatchError::Camera("alternate".into()));
            }
            Ok(Box::new(Solid(view.camera())))
        }
    }
    let (root, model) = fixture();
    let data = split(&root, &model, &HELD).unwrap();
    let run = |loader: Box<Loader>| data.prefetch(START, 1, loader).unwrap();
    let mut alternate = run(Box::new(Alternate));
    let mut real = run(Box::new(BrushLoader));
    let first = alternate.next().unwrap().unwrap();
    let reference = real.next().unwrap().unwrap();
    assert_eq!(first.id, reference.id);
    assert_eq!(first.batch.camera(), reference.batch.camera());
    assert_eq!(first.batch.rgba(), [255; 24]);
    assert_ne!(first.batch.rgba(), reference.batch.rgba());
    assert_eq!(
        alternate.next().unwrap().err(),
        Some(LoadError::Batch(
            ImageId(41),
            BatchError::Camera("alternate".into())
        ))
    );
    assert!(alternate.next().is_none());
    assert_eq!(alternate.cursor(), real.cursor());
}

#[test]
fn bounded_decodes() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Counted(Arc<AtomicUsize>);
    impl BatchLoader<View, Camera, MediaError> for Counted {
        fn load(
            &mut self,
            view: &View,
        ) -> Result<Box<dyn HostBatch<Camera>>, BatchError<MediaError>> {
            let batch = BrushLoader.load(view)?;
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(batch)
        }
    }
    let (root, model) = fixture();
    let data = only(&root, &model, 41);
    for cap in 1..=3 {
        let count = Arc::new(AtomicUsize::new(0));
        let mut queue = data
            .prefetch(START, cap, Box::new(Counted(count.clone())))
            .unwrap();
        full(&queue, cap);
        let before = count.load(Ordering::SeqCst);
        queue.next().unwrap().unwrap();
        full(&queue, cap);
        queue.cancel().unwrap();
        let after = count.load(Ordering::SeqCst);
        assert_eq!((before, after), (cap, cap + 1), "R2 early-read");
        assert_eq!(
            (queue.queued(), queue.occupied(), queue.cursor().position),
            (0, 0, 1)
        );
        println!("decodes {cap} {before} {after}");
    }
}

// Replace only our own temporary fixtures, after path validation. A
// nonblocking writer can connect exactly when a real reader has opened
// this path. Restore the file before releasing that reader.
#[cfg(target_os = "macos")]
fn fifo(path: &Path) -> impl FnOnce(&dyn Fn() -> bool) -> Option<std::fs::File> + '_ {
    use rustix::fs::{Mode, OFlags, open};
    use std::io::Write;

    let backup = path.with_extension("saved");
    std::fs::rename(path, &backup).unwrap();
    assert!(
        std::process::Command::new("/usr/bin/mkfifo")
            .arg(path)
            .status()
            .unwrap()
            .success()
    );
    move |finished| {
        let start = Instant::now();
        loop {
            match open(path, OFlags::WRONLY | OFlags::NONBLOCK, Mode::empty()) {
                Ok(fd) => {
                    let mut writer = std::fs::File::from(fd);
                    std::fs::rename(&backup, path).unwrap();
                    writer.write_all(&std::fs::read(path).unwrap()).unwrap();
                    return Some(writer);
                }
                Err(rustix::io::Errno::NXIO) if finished() => return None,
                Err(rustix::io::Errno::NXIO) => {
                    assert!(start.elapsed() < Duration::from_secs(5), "reader timeout");
                    thread::sleep(Duration::from_millis(1));
                }
                Err(e) => panic!("FIFO probe: {e}"),
            }
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn in_flight() {
    let (root, model) = fixture();
    let data = only(&root, &model, 41);
    for cap in 1..=3 {
        for file in ["41.png", "mask-41.png"] {
            let path = root.path().join(file);
            let connect = fifo(&path);
            let mut queue = data.prefetch(START, cap, Box::new(BrushLoader)).unwrap();
            // The reader is waiting for EOF. Release it before any assertion
            // that could unwind and join the producer.
            let writer = connect(&|| false).unwrap();
            let counts = (queue.queued(), queue.occupied());
            drop(writer);
            queue.cancel().unwrap();
            assert_eq!(counts, (0, 1), "R2 reserved");
            assert_eq!(
                (queue.queued(), queue.occupied(), queue.cursor()),
                (0, 0, START)
            );
            assert!(queue.next().is_none() && queue.worker.is_none());
            println!(
                "opened {file} {cap} {} {} drained {} {}",
                counts.0,
                counts.1,
                queue.queued(),
                queue.occupied()
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn held_out_unopened() {
    for file in ["62.png", "mask-62.png"] {
        let (root, model) = fixture();
        let data = split(&root, &model, &[ImageId(62)]).unwrap();
        let path = root.path().join(file);
        let connect = fifo(&path);
        let run = thread::spawn(move || {
            let mut queue = data.prefetch(START, 3, Box::new(BrushLoader)).unwrap();
            for _ in 0..10 {
                assert_ne!(queue.next().unwrap().unwrap().id, ImageId(62));
            }
            full(&queue, 3);
            queue.cancel().unwrap();
        });
        let opened = connect(&|| run.is_finished()).is_some();
        run.join().unwrap();
        assert!(!opened, "R2 leak");
        println!("held {file} opened {opened}");
    }
}
