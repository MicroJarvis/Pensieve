use super::*;
use glam::{DQuat, DVec2, DVec3};
use image::{
    ImageEncoder, Luma, Rgb, RgbImage, codecs::jpeg::JpegEncoder, codecs::png::PngEncoder,
};
use pensieve_reconstruction::admission::Reason;
use pensieve_scene::camera::{Camera, ClipPlanes, Distortion, Pose};
use pensieve_viewport::Frustum;
use std::fs;

const W: u32 = 12;
const H: u32 = 8;

fn camera() -> Intrinsics {
    Intrinsics::from_colmap(
        [W, H].into(),
        "OPENCV",
        &[10.3, 8.9, 5.125, 3.375, 0.02, -0.003, 0.005, -0.008],
    )
    .unwrap()
}

fn exif(tag: u8) -> Vec<u8> {
    // Little-endian TIFF, IFD0 has one inline SHORT, tag 0x0112.
    vec![
        73, 73, 42, 0, 8, 0, 0, 0, 1, 0, 18, 1, 3, 0, 1, 0, 0, 0, tag, 0, 0, 0, 0, 0, 0, 0,
    ]
}

fn fixture(root: &Path, tag: u8) -> (PathBuf, PathBuf) {
    let path = root.join(format!("source {tag}.png"));
    let mask = root.join(format!("mask {tag}.png"));
    let raw = RgbImage::from_fn(W, H, |i, j| Rgb([i as u8, j as u8, tag]));
    let mut png = PngEncoder::new(fs::File::create(&path).unwrap());
    png.set_exif_metadata(exif(tag)).unwrap();
    png.write_image(&raw, W, H, image::ExtendedColorType::Rgb8)
        .unwrap();
    GrayImage::from_fn(W, H, |i, j| Luma([(j * W + i) as u8]))
        .save(&mask)
        .unwrap();
    (path, mask)
}

// Independent forward point table and inverse raster table, no library transforms.
fn reference(tag: u8, p: DVec2) -> DVec2 {
    let [x, y] = p.to_array();
    let (w, h) = (W as f64, H as f64);
    match tag {
        1 => [x, y],
        2 => [w - x, y],
        3 => [w - x, h - y],
        4 => [x, h - y],
        5 => [y, x],
        6 => [h - y, x],
        7 => [h - y, w - x],
        8 => [y, w - x],
        _ => unreachable!(),
    }
    .into()
}

fn original(tag: u8, x: u32, y: u32) -> [u32; 2] {
    match tag {
        1 => [x, y],
        2 => [W - 1 - x, y],
        3 => [W - 1 - x, H - 1 - y],
        4 => [x, H - 1 - y],
        5 => [y, x],
        6 => [y, H - 1 - x],
        7 => [W - 1 - y, H - 1 - x],
        8 => [W - 1 - y, x],
        _ => unreachable!(),
    }
}

fn verify(frame: &ProcessedFrame, tag: u8, output: Option<[u32; 2]>) {
    let [a, b] = if tag < 5 { [W, H] } else { [H, W] };
    let [w, h] = output.unwrap_or([a, b]);
    assert_eq!(frame.index.source_size, [W, H]);
    assert_eq!(frame.index.output_size, [w, h]);
    assert_eq!(frame.index.exif_orientation, tag);
    assert_eq!(frame.pixels.dimensions(), (w, h));
    assert_eq!(frame.mask.as_ref().unwrap().dimensions(), (w, h));
    let map = frame.mapping;
    assert_eq!(map.source(), camera());
    assert_eq!(map.processed().size().to_array(), [w, h]);
    assert_eq!(map.source_index([w, 0]), None);
    let scale = DVec2::new(w as f64 / a as f64, h as f64 / b as f64);
    let focal = if tag < 5 { [10.3, 8.9] } else { [8.9, 10.3] };
    assert_eq!(map.processed().focal(), DVec2::from(focal) * scale);
    assert_eq!(
        map.processed().center(),
        reference(tag, camera().center()) * scale
    );

    let clip = ClipPlanes::new(0.1, 100.).unwrap();
    let raw = Frustum(Camera {
        intrinsics: camera(),
        clip,
        pose: Pose::new(DQuat::from_rotation_z(0.37), DVec3::new(0.1, -0.3, 0.75)).unwrap(),
    });
    let result = Frustum(Camera {
        intrinsics: map.processed(),
        clip,
        pose: Pose::new(DQuat::IDENTITY, DVec3::ZERO).unwrap(),
    });
    let mut peak = 0.0_f64;
    let mut check = |world| {
        let hit = raw.project(world).unwrap();
        let expected = reference(tag, hit.pixel) * scale;
        let projected = result.project(map.camera_point(hit.camera)).unwrap().pixel;
        for error in [
            projected.distance(expected),
            map.to_processed(hit.pixel).distance(expected),
            map.to_source(expected).distance(hit.pixel),
        ] {
            assert!(error <= 1e-9, "{tag} {world:?} {error} px");
            peak = peak.max(error);
        }
        projected
    };
    for point in [[0.2, 0.3, 2.], [-0.5, 0.6, 3.], [0.25, -0.1, 1.]] {
        check(point.into());
    }
    for (x, y, pixel) in frame.pixels.enumerate_pixels() {
        let [i, j] = original(tag, (2 * x + 1) * a / (2 * w), (2 * y + 1) * b / (2 * h));
        assert_eq!(pixel.0, [i as u8, j as u8, tag, 255]);
        assert_eq!(frame.mask.as_ref().unwrap()[(x, y)].0, [(j * W + i) as u8]);
        // A ray through the selected original centre must reproject into this
        // exact output cell for each downsampled or unscaled raster.
        let centre = camera().pixel_center([i, j].into()).unwrap();
        let world = raw.unproject(centre, 2.).unwrap();
        assert_eq!(check(world).floor().as_uvec2().to_array(), [x, y]);
    }
    let bytes = serde_json::to_vec(&frame.index).unwrap();
    assert_eq!(
        serde_json::from_slice::<FrameIndex>(&bytes).unwrap(),
        frame.index
    );
    println!(
        "EXIF={tag} {w}x{h} points={} max_px={peak:.4e} pixel_mask_mismatches=0 index={}",
        w * h + 3,
        String::from_utf8(bytes).unwrap()
    );
}

#[test]
fn exif_pixel_mask_and_camera_agree() {
    let root = tempfile::tempdir().unwrap();
    for tag in 1..=8 {
        let (path, mask) = fixture(root.path(), tag);
        let photo = Photo {
            path: &path,
            mask: Some(&mask),
        };
        let mut batch = Batch::default();
        for (i, output) in [
            None,
            Some([5, 3]),
            Some(if tag < 5 { [6, 4] } else { [4, 6] }),
        ]
        .into_iter()
        .enumerate()
        {
            batch.photo(photo, camera(), output).unwrap();
            let frame = &batch.frames()[i];
            assert_eq!(frame.index.processed_index, i);
            assert_eq!(frame.index.media_path, path);
            assert_eq!(frame.index.raster_path, path);
            assert_eq!(frame.index.mask_path.as_ref(), Some(&mask));
            assert_eq!(
                (frame.index.source_frame, frame.index.timestamp_us),
                (None, None)
            );
            verify(frame, tag, output);
        }
    }
}

#[test]
fn sparse_source_numbers_variable_pts_and_mixed_batch() {
    let root = tempfile::tempdir().unwrap();
    let media = root.path().join("sequence A");
    let files: Vec<_> = (1..=8).map(|tag| fixture(root.path(), tag)).collect();
    let numbers = [15, 16, 17, 19, 20, 21, 22, 23];
    let pts = [-310, 200, 201, 890, 900, 1410, 1750, 2000];
    let frames: Vec<_> = files
        .iter()
        .enumerate()
        .map(|(i, (path, mask))| Sample {
            number: numbers[i],
            timestamp_us: pts[i],
            photo: Photo {
                path,
                mask: Some(mask),
            },
        })
        .collect();
    let mut batch = Batch::default();
    batch.photo(frames[0].photo, camera(), None).unwrap();
    for selection in [
        Selection::Frames(&[23, 19, 15, 17, 16, 20, 21, 22]),
        Selection::EveryNth(NonZeroU64::new(2).unwrap()),
        Selection::EveryMicros(NonZeroU64::new(510).unwrap()),
    ] {
        batch
            .video(
                &media,
                VideoDecoder::Sequence(&frames),
                selection,
                camera(),
                Some([5, 3]),
            )
            .unwrap();
    }
    let expected = [7, 3, 0, 2, 1, 4, 5, 6, 0, 2, 3, 5, 7, 0, 1, 3, 5, 7];
    assert_eq!(batch.frames().len(), expected.len() + 1);
    for (k, i) in expected.into_iter().enumerate() {
        let frame = &batch.frames()[k + 1];
        let idx = &frame.index;
        assert_eq!(idx.processed_index, k + 1);
        assert_eq!(idx.media_path, media);
        assert_eq!(idx.raster_path, files[i].0);
        assert_eq!(idx.mask_path.as_ref(), Some(&files[i].1));
        assert_eq!(idx.source_frame, Some(numbers[i]));
        assert_eq!(idx.timestamp_us, Some(pts[i]));
        verify(frame, i as u8 + 1, Some([5, 3]));
    }
}

#[test]
fn jpeg_exif_and_tiff_without_exif() {
    let root = tempfile::tempdir().unwrap();
    let jpeg = root.path().join("test.jpg");
    let mut encoder = JpegEncoder::new(fs::File::create(&jpeg).unwrap());
    encoder.set_exif_metadata(exif(6)).unwrap();
    encoder
        .write_image(&[120; 96], W, H, image::ExtendedColorType::L8)
        .unwrap();
    let tiff = root.path().join("plain.tiff");
    GrayImage::new(W, H).save(&tiff).unwrap();
    let mut batch = Batch::default();
    for path in [&jpeg, &tiff] {
        batch
            .photo(Photo { path, mask: None }, camera(), None)
            .unwrap();
    }
    assert_eq!(batch.frames()[0].pixels.dimensions(), (H, W));
    assert_eq!(batch.frames()[0].index.exif_orientation, 6);
    assert_eq!(batch.frames()[1].pixels.dimensions(), (W, H));
    assert_eq!(batch.frames()[1].index.exif_orientation, 1);
    let mut bytes = fs::read(&jpeg).unwrap();
    bytes.pop();
    fs::write(&jpeg, bytes).unwrap();
    assert_eq!(
        batch
            .photo(
                Photo {
                    path: &jpeg,
                    mask: None
                },
                camera(),
                None
            )
            .unwrap_err()
            .failure,
        Failure::TruncatedRaster
    );
}

#[test]
fn bad_photo_and_selected_video_frame_have_exact_context_and_roll_back() {
    let root = tempfile::tempdir().unwrap();
    let (good, mask) = fixture(root.path(), 6);
    let media = root.path().join("movie with spaces");
    let path = root.path().join("frame 41");
    let wrong = root.path().join("rotated mask.png");
    GrayImage::new(H, W).save(&wrong).unwrap();
    let bytes = fs::read(&good).unwrap();
    let mut corrupt = bytes.clone();
    let at = bytes.windows(4).position(|s| s == b"IDAT").unwrap();
    corrupt[at + 4] ^= 0xff;
    let mut batch = Batch::default();
    let ok = Photo {
        path: &good,
        mask: Some(&mask),
    };
    batch.photo(ok, camera(), None).unwrap();
    for (data, bad_mask, bad_file, failure) in [
        (&corrupt[..], &mask, &path, Failure::CorruptRaster),
        (
            &bytes[..bytes.len() - 1],
            &mask,
            &path,
            Failure::TruncatedRaster,
        ),
        (
            b"GIF89a unsupported",
            &mask,
            &path,
            Failure::UnsupportedFormat,
        ),
        (
            &bytes,
            &wrong,
            &wrong,
            Failure::MaskSize {
                expected: [W, H],
                actual: [H, W],
            },
        ),
    ] {
        fs::write(&path, data).unwrap();
        let bad = Photo {
            path: &path,
            mask: Some(bad_mask),
        };
        let error = batch.photo(bad, camera(), None).unwrap_err();
        println!("{error}");
        assert_eq!(error.media_path, path);
        assert_eq!(error.file.as_ref(), Some(bad_file));
        assert_eq!(error.source_frame, None);
        assert_eq!(error.failure, failure);
        let samples = [
            Sample {
                number: 20,
                timestamp_us: -4,
                photo: ok,
            },
            Sample {
                number: 41,
                timestamp_us: 60,
                photo: bad,
            },
        ];
        let error = batch
            .video(
                &media,
                VideoDecoder::Sequence(&samples),
                Selection::Frames(&[20, 41]),
                camera(),
                Some([4, 6]),
            )
            .unwrap_err();
        println!("{error}");
        assert_eq!(
            error,
            MediaError {
                media_path: media.clone(),
                source_frame: Some(41),
                file: Some(bad_file.clone()),
                failure
            }
        );
        assert_eq!(batch.frames().len(), 1);
    }
}

#[test]
fn timeline_size_and_selection_checks() {
    let root = tempfile::tempdir().unwrap();
    let (path, _) = fixture(root.path(), 2);
    let photo = Photo {
        path: &path,
        mask: None,
    };
    let first = Sample {
        number: 55,
        timestamp_us: 100,
        photo,
    };
    let mut batch = Batch::default();
    for (samples, number, failure) in [
        (vec![first, first], 55, Failure::InvalidTimeline),
        (
            vec![
                first,
                Sample {
                    number: 56,
                    timestamp_us: 99,
                    photo,
                },
            ],
            56,
            Failure::InvalidTimeline,
        ),
        (vec![first], 61, Failure::MissingFrame),
    ] {
        let error = batch
            .video(
                &path,
                VideoDecoder::Sequence(&samples),
                Selection::Frames(&[61]),
                camera(),
                None,
            )
            .unwrap_err();
        assert_eq!(error.source_frame, Some(number));
        assert_eq!(error.failure, failure);
    }
    assert_eq!(
        batch
            .video(
                &path,
                VideoDecoder::Sequence(&[]),
                Selection::EveryNth(NonZeroU64::MIN),
                camera(),
                None
            )
            .unwrap_err()
            .failure,
        Failure::EmptySelection
    );
    let wrong = Intrinsics::new([H, W].into(), DVec2::ONE, DVec2::ZERO, Distortion::None).unwrap();
    assert_eq!(
        batch.photo(photo, wrong, None).unwrap_err().failure,
        Failure::CameraSize {
            expected: [W, H],
            actual: [H, W]
        }
    );
    assert_eq!(
        batch
            .photo(photo, camera(), Some([0, 8]))
            .unwrap_err()
            .failure,
        Failure::Camera(CameraError::Resolution)
    );
    assert_eq!(
        batch
            .photo(photo, camera(), Some([u32::MAX, u32::MAX]))
            .unwrap_err()
            .failure,
        Failure::SizeLimit
    );
    assert!(batch.frames().is_empty());
}

#[test]
fn admission_external_requests_are_denied_without_processes() {
    let root = tempfile::tempdir().unwrap();
    let media = root.path().join("unreadable media");
    let manual = root.path().join("manual decoder");
    let marker = manual.with_extension("invoked");
    fs::write(&manual, b"#!/bin/sh\n: > \"$0.invoked\"\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&manual, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let mut batch = Batch::default();
    for component in [
        Component::Ffmpeg,
        Component::Colmap,
        Component::Glomap,
        Component::LoopMap,
        Component::Image,
    ] {
        for executable in [None, Some(manual.as_path())] {
            let error = batch
                .video(
                    &media,
                    VideoDecoder::External {
                        component,
                        executable,
                    },
                    Selection::Frames(&[83]),
                    camera(),
                    None,
                )
                .unwrap_err();
            println!("{error}");
            assert_eq!(
                error,
                MediaError {
                    media_path: media.clone(),
                    source_frame: Some(83),
                    file: None,
                    failure: Failure::Admission(Denial {
                        component,
                        action: Action::Invoke(executable.map(Path::to_owned)),
                        reason: Reason::NoInvocationGrant
                    })
                }
            );
        }
    }
    assert!(!marker.exists());
    assert!(batch.frames().is_empty());
}
