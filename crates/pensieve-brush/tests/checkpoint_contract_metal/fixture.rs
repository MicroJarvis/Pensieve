use super::*;
use image::{GrayImage, Luma, Rgb, RgbImage};
use pensieve_reconstruction::{
    Calibration, Camera as Sensor, CameraId, Frame, Image, ImageId, Manifest, Raster,
    Reconstruction, Scale, ScalePolicy, Source, VERSION, WorldFrame, WorldToCamera,
};
use pensieve_scene::camera::ClipPlanes;
use tempfile::TempDir;

pub const IDS: [u64; 4] = [41, 93, 17, 3];

pub fn model() -> PackedGaussians {
    let mut t = Vec::new();
    for p in [
        [-0.44, -0.37, 2.],
        [0.38, -0.31, 2.17],
        [-0.32, 0.41, 1.89],
        [0.41, 0.36, 2.09],
    ] {
        t.extend(p);
        t.extend([1., 0., 0., 0., -1.9, -2.25, -2.05]);
    }
    PackedGaussians::from_parts(
        4,
        4,
        t,
        [0.45, -0.2, 0.3, 0., 0., 0., 0., 0., 0., 0., 0., 0.].repeat(4),
        vec![0.5; 4],
    )
    .unwrap()
}

pub struct Fixture {
    _dir: TempDir,
    pub data: Dataset,
    pub views: Vec<View>,
    pub binding: Binding,
}

// Exact #128 synthetic formula. Never open user data or load weights.
pub fn fixture(side: u32) -> Fixture {
    let stride = 32 / side;
    let ratio = 1. / f64::from(stride);
    let dir = tempfile::tempdir().unwrap();
    let mut manifest = Manifest {
        version: VERSION,
        source: Source::External("pensieve-synthetic".into()),
        source_version: "128".into(),
        world_frame: WorldFrame::RightHandedXRightYDownZForward,
        scale: Scale::Unknown,
        cameras: vec![Sensor {
            id: CameraId(7),
            calibration: Calibration {
                width: side,
                height: side,
                model: "PINHOLE".into(),
                parameters: vec![29. * ratio, 31. * ratio, 16. * ratio, 16. * ratio],
            },
        }],
        images: vec![],
        frames: vec![],
        points: vec![],
    };
    for id in IDS.into_iter().chain([62]) {
        let raster = |path| Raster {
            path,
            width: side,
            height: side,
        };
        let original = raster(format!("{id}.png"));
        let mask = raster(format!("m{id}.png"));
        RgbImage::from_fn(side, side, |x, y| {
            let (x, y) = (x * stride, y * stride);
            let [r, g, b] = [id as u8, (2 * x + y) as u8, (y + 9) as u8];
            Rgb([r, g, b])
        })
        .save(dir.path().join(&original.path))
        .unwrap();
        GrayImage::from_fn(side, side, |x, y| {
            Luma([if x * stride + y * stride / 4 >= 19 {
                255
            } else {
                0
            }])
        })
        .save(dir.path().join(&mask.path))
        .unwrap();
        manifest.images.push(Image {
            id: ImageId(id),
            original,
            mask: Some(mask),
            keypoints: vec![],
        });
        manifest.frames.push(Frame {
            image_id: ImageId(id),
            camera_id: CameraId(7),
            world_to_camera: WorldToCamera {
                rotation_wxyz: [1., 0., 0., 0.],
                translation: [id as f64 / 1024., 0., 0.],
            },
        });
    }
    manifest.frames.reverse();
    let model = Reconstruction::new(manifest, dir.path(), ScalePolicy::AllowUnknown).unwrap();
    let data = Dataset::synthetic(
        &model,
        dir.path(),
        ClipPlanes::new(0.1, 10.).unwrap(),
        &[ImageId(62)],
    )
    .unwrap();

    let mut views = pensieve_io::dataset::synthetic_views(
        &model,
        dir.path(),
        ClipPlanes::new(0.1, 10.).unwrap(),
    )
    .unwrap();
    let mut bytes = serde_json::to_vec(model.manifest()).unwrap();
    for view in &views {
        bytes.extend(view.decode().unwrap().into_rgba8().into_raw());
    }
    for v in [0.1f64, 10.] {
        bytes.extend(v.to_le_bytes());
    }
    bytes.extend(62u64.to_le_bytes());
    let hash = super::trace::hashes([bytes.as_slice()]).pop().unwrap();
    let dataset = std::array::from_fn(|i| u8::from_str_radix(&hash[i * 2..i * 2 + 2], 16).unwrap());
    assert_eq!(views.pop().unwrap().id(), ImageId(62));
    assert!(data.training_ids().map(|i| i.0).eq(IDS));
    Fixture {
        _dir: dir,
        data,
        views,
        binding: Binding {
            dataset,
            run: 176,
            asset: 471,
            lineage: None,
        },
    }
}
