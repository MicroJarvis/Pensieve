//! Each negative control runs in a new test process. These hooks change the
//! inputs to the update, the actual candidate state or its public report.
use super::*;
use brush_dataset::scene::SceneBatch;
use brush_render::{AlphaMode, camera::Camera as NativeCamera};
use brush_train::train::SplatTrainer;
use image::{GrayImage, Luma, Rgb, RgbImage};
use pensieve_application::dataset::{Cursor, Dataset, Prefetch};
use pensieve_reconstruction::{
    Calibration, Camera as Sensor, CameraId, Frame, Image, ImageId, Manifest, Raster,
    Reconstruction, Scale, ScalePolicy, Source, VERSION, WorldFrame, WorldToCamera,
};
use pensieve_scene::camera::ClipPlanes;
use serde_json::json;
use synthetic::{IDS, SEED, SIDE, STEPS, Target, pixel};
use tempfile::TempDir;

fn fault(name: &str) -> bool {
    std::env::var("PENSIEVE_128_FAULT").is_ok_and(|value| value == name)
}

pub(super) fn inject_settings(mask: bool, mut rates: LearningRates) -> (bool, LearningRates) {
    if fault("rate") {
        rates.position *= 2.;
    }
    (mask && !fault("mask"), rates)
}

pub(super) fn inject_number(step: u32) -> u32 {
    step + u32::from(fault("step"))
}

fn corrupt<const D: usize>(tensor: &Tensor<D>) -> Tensor<D> {
    let mut values = vec![0f32; tensor.dims().iter().product()];
    *values.last_mut().unwrap() = f32::NAN;
    Tensor::from_data(TensorData::new(values, tensor.dims()), &tensor.device())
}

pub(super) fn inject_parameter(mut model: Splats) -> Splats {
    if fault("parameter") {
        model.raw_opacities = model.raw_opacities.map(|v| corrupt(&v));
    }
    model
}

pub(super) fn inject_moment<const D: usize>(mut m: adam::Moments<D>) -> adam::Moments<D> {
    // The SH variance has just one lane per point.
    if D == 3 && fault("first") {
        m.first = corrupt(&m.first);
    }
    if D == 3 && fault("second") {
        m.second = corrupt(&m.second);
    }
    m
}

pub(super) fn fixture(target: Target) -> (TempDir, Prefetch) {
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
                width: 32,
                height: 32,
                model: "PINHOLE".into(),
                parameters: vec![29., 31., 16., 16.],
            },
        }],
        images: vec![],
        frames: vec![],
        points: vec![],
    };
    for id in IDS.into_iter().chain([62]) {
        let raster = |path| Raster {
            path,
            width: 32,
            height: 32,
        };
        let original = raster(format!("{id}.png"));
        let mask = raster(format!("m{id}.png"));
        RgbImage::from_fn(32, 32, |x, y| {
            let [r, g, b, _] = pixel(id, x as usize, y as usize, target);
            Rgb([r, g, b])
        })
        .save(dir.path().join(&original.path))
        .unwrap();
        GrayImage::from_fn(32, 32, |x, y| {
            Luma([pixel(id, x as usize, y as usize, target)[3]])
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
    let queue = data
        .prefetch(
            Cursor {
                seed: SEED,
                position: 0,
            },
            2,
            Box::new(crate::BrushLoader),
        )
        .unwrap();
    (dir, queue)
}

#[test]
fn input_boundary() {
    let (_dir, mut queue) = fixture(Target::Base);
    let sample = queue.next().unwrap().unwrap();
    assert!(synthetic::unpack(TrainingSample(sample.id.0), sample.batch.as_ref()).is_ok());
    assert!(matches!(
        synthetic::unpack(TrainingSample(62), sample.batch.as_ref()),
        Err(StepError::InvalidBatch)
    ));
    queue.cancel().unwrap();
}

pub(super) fn flat(parameters: &PackedGaussians) -> Vec<f32> {
    [
        parameters.transforms(),
        parameters.sh(),
        parameters.opacity_logits(),
    ]
    .concat()
}

fn max_difference(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(a, b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0., f32::max)
}

fn moments(trainer: &Trainer<'_>) -> (Vec<f32>, Vec<f32>) {
    let state = &trainer.adam;
    let t = state.transform.as_ref().unwrap();
    let c = state.color.as_ref().unwrap();
    let o = state.opacity.as_ref().unwrap();
    let first = StepError::NonFiniteFirstMoment;
    let second = StepError::NonFiniteSecondMoment;
    let m = [
        checked(&t.first, first).unwrap(),
        checked(&c.first, first).unwrap(),
        checked(&o.first, first).unwrap(),
    ]
    .concat();
    let v = [
        checked(&t.second, second).unwrap(),
        checked(&c.second, second).unwrap(),
        checked(&o.second, second).unwrap(),
    ]
    .concat();
    assert_eq!(
        m.len(),
        4 * (11 + 3 * trainer.points().parameters().sh_count())
    );
    assert_eq!(v.len(), 48);
    assert!(m.iter().any(|x| *x != 0.) && v.iter().any(|x| *x > 0.) && v.iter().all(|x| *x >= 0.));
    (m, v)
}

fn advance(trainer: &mut dyn TrainingStep<Camera>, queue: &mut Prefetch) -> StepReport {
    let sample = queue.next().unwrap().unwrap();
    let id = TrainingSample(sample.id.0);
    let report = trainer
        .step(id, sample.batch.as_ref())
        .expect("step rejected");
    assert_eq!(report.sample, id);
    report
}

fn mask_contrast(device: &SyntheticDevice<'_>) {
    let mut assets = (1..).map(AssetId);
    let mut run = |policy, target| {
        let (_dir, mut queue) = fixture(target);
        let mut train = device
            .start(assets.next().unwrap(), Initial::Model, policy)
            .unwrap();
        let report = advance(&mut train, &mut queue);
        queue.cancel().unwrap();
        let (m, v) = moments(&train);
        (report.loss, flat(train.points().parameters()), m, v)
    };
    let base = run(MaskPolicy::Apply, Target::Base);
    let hidden = run(MaskPolicy::Apply, Target::HiddenWhite);
    assert!(
        (base.0 - hidden.0).abs() <= 2e-6,
        "masked RGB leaked into loss"
    );
    assert!(max_difference(&base.1, &hidden.1) <= 2e-5);
    assert!(max_difference(&base.2, &hidden.2) <= 1e-6);
    assert!(max_difference(&base.3, &hidden.3) <= 1e-8);
    let active = run(MaskPolicy::Apply, Target::VisibleWhite);
    let all = run(MaskPolicy::Ignore, Target::Base);
    let revealed = run(MaskPolicy::Ignore, Target::HiddenWhite);
    assert!(active.0 - base.0 > 0.1 && max_difference(&base.1, &active.1) > 1e-4);
    assert!(revealed.0 - all.0 > 0.1 && max_difference(&all.1, &revealed.1) > 1e-4);
    println!(
        "MASK128 {:?}",
        [base.0, hidden.0, active.0, all.0, revealed.0]
    );
}

// Raw native input, built without the adapter, PNG codec, app or its camera conversion.
fn native_batch(id: u64) -> SceneBatch {
    let mut packed = [[0i32; SIDE]; SIDE];
    for (y, row) in packed.iter_mut().enumerate() {
        for (x, p) in row.iter_mut().enumerate() {
            *p = i32::from_le_bytes([
                id as u8,
                (2 * x + y) as u8,
                (9 + y) as u8,
                if x >= 19 - y / 4 { 255 } else { 0 },
            ]);
        }
    }
    SceneBatch {
        img_packed: packed.into(),
        has_alpha: true,
        alpha_mode: AlphaMode::Masked,
        camera: NativeCamera {
            fov_x: 2. * (16_f64 / 29.).atan(),
            fov_y: 2. * (16_f64 / 31.).atan(),
            center_uv: glam::Vec2::splat(0.5),
            position: Vec3::new(-(id as f32) / 1024., 0., 0.),
            rotation: glam::Quat::IDENTITY,
            ..Default::default()
        },
    }
}

fn trajectory(device: &SyntheticDevice<'_>, initial: Initial) {
    let (_dir, mut queue) = fixture(Target::Base);
    let asset = match initial {
        Initial::Sparse => AssetId(6),
        Initial::Model => AssetId(7),
    };
    let mut trainer = device.start(asset, initial, MaskPolicy::Apply).unwrap();
    let config = synthetic::config();
    assert_eq!(config.lpips_loss_weight, 0.);
    let mut native = match initial {
        Initial::Sparse => to_init_splats(
            SplatData {
                means: synthetic::points(),
                // For these four points every neighbor distance exceeds the
                // KNN cap (0.1 x the median side of the bounding box).
                log_scales: Some({
                    let log = (0.1_f32 * (0.41 + 0.37)).ln();
                    [log - 0.125, log, log + 0.125].repeat(4)
                }),
                rotations: None,
                sh_coeffs: None,
                raw_opacities: None,
            },
            SplatRenderMode::Default,
            &device.device.clone().into(),
        ),
        Initial::Model => Splats::from_raw(
            synthetic::points(),
            [1., 0., 0., 0.].repeat(4),
            [-1.9, -2.25, -2.05].repeat(4),
            [0.45, -0.2, 0.3, 0., 0., 0., 0., 0., 0., 0., 0., 0.].repeat(4),
            vec![0.5; 4],
            SplatRenderMode::Default,
            &device.device.clone().into(),
        ),
    }
    .train();
    let initial_values = flat(&snapshot(&native).unwrap());
    assert_eq!(initial_values, flat(trainer.points().parameters()));
    let bounds = block_on(get_splat_bounds(native.clone(), BOUND_PERCENTILE));
    let mut reference = SplatTrainer::new_seeded(&config, &native.device(), bounds, SEED);
    println!(
        "INIT128 {}",
        json!({
            "initial":format!("{initial:?}"), "seed":SEED, "config":config, "parameters":initial_values,
            "extent":bounds.median_size(), "mask":"Apply", "moments":"empty",
        })
    );
    let version = trainer.points().version();
    for step in 1..=STEPS {
        let report = advance(&mut trainer, &mut queue);
        assert_eq!(report.step, step, "step number drift");
        let id = report.sample.0;
        assert_eq!(queue.cursor().position, u64::from(step));
        assert!(IDS.contains(&id));
        let stats;
        (native, stats) = block_on(reference.step(native_batch(id), native));
        let loss: f32 = stats.loss.try_into_scalar().unwrap();
        let loss = if fault("reference") {
            loss + 0.01
        } else {
            loss
        };
        let expected = [
            stats.lr_mean,
            stats.lr_rotation,
            stats.lr_scale,
            stats.lr_coeffs,
            stats.lr_coeffs / f64::from(config.lr_coeffs_sh_scale),
            stats.lr_opac,
        ];
        let r = report.rates;
        let actual = [
            r.position,
            r.rotation,
            r.scale,
            r.color_dc,
            r.color_rest,
            r.opacity,
        ];
        let points = trainer.points();
        let values = flat(points.parameters());
        let reference_values = flat(&snapshot(&native).unwrap());
        let delta = max_difference(&values, &reference_values);
        let (m, v) = moments(&trainer);
        println!(
            "STEP128 {}",
            json!({
                "step":report.step, "reference_step":step, "id":id, "loss":report.loss, "reference_loss":loss,
                "rates":actual, "reference_rates":expected, "max_delta":delta, "visible":report.visible,
                "parameters":values, "reference_parameters":reference_values, "first":m, "second":v,
            })
        );
        for (x, y) in actual.into_iter().zip(expected) {
            assert!((x - y).abs() <= 1e-12, "learning rate drift");
        }
        assert!(
            (report.loss - loss).abs() <= 2e-6 + 1e-5 * loss.abs(),
            "reference loss drift"
        );
        assert!(delta <= 2e-4, "native parameter drift");
        assert!(report.visible > 0 && report.visible == stats.num_visible);
        assert!(max_difference(&values, &initial_values) > 1e-5);
        let current = points.version();
        assert_eq!(current.topology, version.topology);
        assert_eq!(current.data, version.data + u64::from(step));
        for row in 0..4 {
            let point = points.point_at(current, row).unwrap();
            assert_eq!(point.id.0, (1u64 << 32) + row as u64);
            assert_eq!(points.index_of(point), Ok(row));
        }
    }
    let extra = queue.next().unwrap().unwrap();
    assert_eq!(
        trainer.step(TrainingSample(extra.id.0), extra.batch.as_ref()),
        Err(StepError::Finished)
    );
    queue.cancel().unwrap();
}

#[test]
#[ignore = "requires explicit synthetic-128 internal-training admission and isolated Metal process"]
fn reference_and_mask() {
    let source = block_on(pensieve_gpu::Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
    let device = SyntheticDevice::attach(&gpu).unwrap();
    mask_contrast(&device);
    trajectory(&device, Initial::Model);
    trajectory(&device, Initial::Sparse);
}
