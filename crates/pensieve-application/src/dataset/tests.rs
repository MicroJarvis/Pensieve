use super::*;
use image::{GrayImage, Luma, Rgb, RgbImage, Rgba, RgbaImage};
use pensieve_io::media::Failure;
use pensieve_reconstruction::{
    Calibration, Camera, CameraId, Frame, Image, Manifest, Raster, Scale, ScalePolicy, Source,
    VERSION, WorldFrame, WorldToCamera,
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
        cameras: vec![Camera {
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
    let mut queue = data.prefetch(cursor, capacity).unwrap();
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
            data.prefetch(end, cap).err(),
            Some(LoadError::InvalidCapacity)
        );
    }
    let mut last = data.prefetch(end, 2).unwrap();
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
    let mut queue = data.prefetch(start, 1).unwrap();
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
        data.prefetch(start, 2).unwrap(),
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
        data.prefetch(start, 2).unwrap(),
        9,
        Failure::CameraSize {
            expected: [3, 2],
            actual: [1, 1],
        },
    );
    std::fs::write(root.path().join("41.png"), []).unwrap();
    failed(
        data.prefetch(start, 2).unwrap(),
        9,
        Failure::UnsupportedFormat,
    );
}
