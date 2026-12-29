use super::*;
use image::{GrayImage, Luma, Rgb, RgbImage};
use pensieve_reconstruction::{
    Calibration, Camera as Sensor, CameraId, Frame, Image, ImageId, Manifest, Raster,
    Reconstruction, Scale, ScalePolicy, Source, VERSION, WorldFrame, WorldToCamera,
};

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

// The #128 synthetic formula with independent project and media records.
pub fn create(path: &Path, initial: PackedGaussians) {
    let side = 32;
    let stride = 1;
    let ratio = 1.;
    let root = path.parent().unwrap();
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
        .save(root.join(&original.path))
        .unwrap();
        GrayImage::from_fn(side, side, |x, y| {
            Luma([if x * stride + y * stride / 4 >= 19 {
                255
            } else {
                0
            }])
        })
        .save(root.join(&mask.path))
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
    let model = Reconstruction::new(manifest, root, ScalePolicy::AllowUnknown).unwrap();

    let mut p = Project::create(path, "publication", "Checkpoint").unwrap();
    let train = IDS.map(ImageId).to_vec();
    p.save_dataset(
        "images",
        &model,
        root,
        Sampling {
            image_scale: 1.,
            train: train.clone(),
            validation: vec![ImageId(62)],
            sample_to_image: train.clone(),
        },
    )
    .unwrap();
    for (id, parent) in [("10", None), ("20", Some("10"))] {
        p.save_run(&Run {
            config: RunConfig {
                run_id: id.into(),
                dataset_id: "images".into(),
                scale: Scale::Unknown,
                resolution: [32; 2],
                sample_to_image: train.clone(),
                sample: TrainingSample(0),
                max_steps: 8,
                rates: TrainingConfig::default().rates,
                branch: format!("branch-{id}"),
                parent_run: parent.map(str::to_owned),
            },
            metrics: vec![],
            evaluations: vec![],
        })
        .unwrap();
    }
    for asset in [100, 101] {
        let points = AssetPoints::fresh(AssetId(asset), initial.clone()).unwrap();
        p.save_gaussian_asset(&points, Default::default(), 2)
            .unwrap();
    }
}
