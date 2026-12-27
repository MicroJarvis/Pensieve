//! One registered GPU per process, shared by the PLY loader and Brush export.
#![cfg(target_os = "macos")]

use pensieve_application::{
    ConfigPatch, StepOutcome, TrainingConfig, TrainingFailure, TrainingSession, TrainingWorker,
    dataset::Dataset,
    loading::Load,
    offline_eval::{
        BrushHeldOutRenderer, EvaluationConfig, EvaluationError, EvaluationModel, HeldOutRenderer,
        Metric, ModelSnapshot, RenderedFrame, evaluate,
    },
};
use pensieve_brush::{BrushPly, BrushViewer};
use pensieve_core::Cancellation;
use pensieve_engine::{ModelRevision, PackedGaussians};
use pensieve_gpu::{Gpu, Source};
use pensieve_io::dataset::View;
use pensieve_reconstruction::{
    Calibration, Camera, CameraId, Frame, Image, ImageId, Manifest, Raster, Reconstruction, Scale,
    ScalePolicy, VERSION, WorldFrame, WorldToCamera,
};
use pensieve_scene::{AssetId, AssetPoints, camera::ClipPlanes};
use std::{cell::Cell, io::Write, path::Path, time::Duration};

const ASSET: AssetId = AssetId(134);

fn splat(x: f32) -> PackedGaussians {
    PackedGaussians::from_parts(
        1,
        1,
        vec![x, 0., 2., 1., 0., 0., 0., -1., -1., -1.],
        vec![1., 0., -1.],
        vec![0.],
    )
    .unwrap()
}

// Tiny deterministic worker. Commit an opacity update every eight samples,
// append a Gaussian every sixteen, publish a preview revision every 24.
struct Worker {
    points: AssetPoints,
    samples: u64,
    updates: u64,
}

impl TrainingWorker for Worker {
    fn step(&mut self, config: TrainingConfig) -> Result<StepOutcome, TrainingFailure> {
        self.samples += 1;
        if self.samples.is_multiple_of(8) {
            let p = self.points.parameters();
            let opacity = p
                .opacity_logits()
                .iter()
                .map(|v| v + (1. - v) * config.rates.opacity as f32)
                .collect();
            let next = PackedGaussians::from_parts(
                p.len(),
                p.sh_count(),
                p.transforms().to_vec(),
                p.sh().to_vec(),
                opacity,
            )
            .unwrap();
            self.points
                .replace_parameters(self.points.version(), next)
                .unwrap();
            self.updates += 1;
        }
        if self.samples.is_multiple_of(16) {
            self.points
                .append(self.points.version(), &splat(self.samples as f32 / 128.))
                .unwrap();
        }
        Ok(StepOutcome {
            revision: Some(ModelRevision(self.samples / 24)),
            ..StepOutcome::empty()
        })
    }
}

impl EvaluationModel for Worker {
    fn points(&self) -> &AssetPoints {
        &self.points
    }
    fn optimizer_generation(&self) -> u64 {
        self.updates
    }
}

fn publish(root: &Path, viewer: &BrushViewer, gpu: &Gpu, model: &PackedGaussians) {
    let path = root.join("model.ply");
    let mut file = std::fs::File::create(&path).unwrap();
    writeln!(
        file,
        "ply\nformat binary_little_endian 1.0\nelement vertex {}",
        model.len()
    )
    .unwrap();
    for name in "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 f_dc_0 f_dc_1 f_dc_2 opacity"
        .split_whitespace()
    {
        writeln!(file, "property float {name}").unwrap();
    }
    writeln!(file, "end_header").unwrap();
    for i in 0..model.len() {
        let p = model.point(i).unwrap();
        for v in p
            .position
            .iter()
            .chain(p.rotation_wxyz)
            .chain(p.log_scale)
            .chain(p.sh.as_flattened())
            .chain([&p.opacity_logit])
        {
            file.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    drop(file);
    let version = Load::start(viewer.assets(gpu), ASSET, path, BrushPly, Duration::ZERO)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(version.asset, ASSET);
}

fn dataset(root: &Path) -> Dataset {
    let mut manifest = Manifest {
        version: VERSION,
        source: pensieve_reconstruction::Source::External("pensieve-synthetic".into()),
        source_version: "offline-evaluation".into(),
        world_frame: WorldFrame::RightHandedXRightYDownZForward,
        scale: Scale::Unknown,
        cameras: vec![Camera {
            id: CameraId(1),
            calibration: Calibration {
                width: 32,
                height: 32,
                model: "PINHOLE".into(),
                parameters: vec![32., 32., 16., 16.],
            },
        }],
        images: vec![],
        frames: vec![],
        points: vec![],
    };
    for id in [1, 2, 3, 4] {
        let path = format!("{id}.png");
        image::RgbImage::from_pixel(32, 32, image::Rgb([10, 20, 30]))
            .save(root.join(&path))
            .unwrap();
        manifest.images.push(Image {
            id: ImageId(id),
            original: Raster {
                path,
                width: 32,
                height: 32,
            },
            mask: None,
            keypoints: vec![],
        });
        manifest.frames.push(Frame {
            image_id: ImageId(id),
            camera_id: CameraId(1),
            world_to_camera: WorldToCamera {
                rotation_wxyz: [1., 0., 0., 0.],
                // The last valid FP64 pose loses a unit on conversion to
                // FP32. Brush must reject it at the real camera boundary.
                translation: [
                    if id == 4 {
                        16_777_217.
                    } else {
                        id as f64 * 0.2
                    },
                    0.,
                    0.,
                ],
            },
        });
    }
    let reconstruction = Reconstruction::new(manifest, root, ScalePolicy::AllowUnknown).unwrap();
    Dataset::synthetic(
        &reconstruction,
        root,
        ClipPlanes::new(0.1, 100.).unwrap(),
        &[ImageId(2), ImageId(3), ImageId(4)],
    )
    .unwrap()
}

struct Probe<'a> {
    brush: BrushHeldOutRenderer<'a>,
    reads: Cell<usize>,
    rendered: usize,
    cancel: Option<Cancellation>,
}

impl HeldOutRenderer for Probe<'_> {
    type Error = String;

    fn snapshot(&self) -> ModelSnapshot {
        self.brush.snapshot()
    }

    fn checked_snapshot(&self) -> Result<ModelSnapshot, EvaluationError> {
        self.reads.set(self.reads.get() + 1);
        self.brush.checked_snapshot()
    }

    fn render(&mut self, view: &View) -> Result<RenderedFrame, String> {
        self.rendered += 1;
        let frame = self.brush.render(view);
        if view.id() == ImageId(3)
            && let Some(cancel) = &self.cancel
        {
            cancel.cancel();
        }
        frame
    }
}

fn bits(p: &PackedGaussians) -> Vec<u32> {
    p.transforms()
        .iter()
        .chain(p.sh())
        .chain(p.opacity_logits())
        .map(|v| v.to_bits())
        .collect()
}

fn session_at_77(x: f32) -> TrainingSession<Worker> {
    let mut session = TrainingSession::new(
        TrainingConfig {
            max_steps: 100,
            ..Default::default()
        },
        Worker {
            points: AssetPoints::fresh(ASSET, splat(x)).unwrap(),
            samples: 0,
            updates: 0,
        },
    )
    .unwrap();
    session.start().unwrap();
    assert!(session.evaluation_snapshot().is_err());
    for _ in 0..77 {
        session.run_step().unwrap();
    }
    session
}

#[test]
fn shared_metal_session_rejects_stale_declaration_and_preserves_state() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
    let gpu = Gpu::register(handles).unwrap();
    let (viewer, _preview) = BrushViewer::attach(&gpu).unwrap();
    let root = tempfile::tempdir().unwrap();
    let dataset = dataset(root.path());
    assert!(dataset.training_ids().eq([ImageId(1)]));
    let mut session = session_at_77(0.);
    let pending = session.dispatch_step().unwrap();
    session
        .update(ConfigPatch::new().with("opacity_rate", 0.75))
        .unwrap();
    assert_eq!(session.pending_config().unwrap().rates.opacity, 0.75);
    publish(
        root.path(),
        &viewer,
        &gpu,
        session.evaluation_points().unwrap().parameters(),
    );
    let config = EvaluationConfig::new(ModelRevision(3), [Metric::Psnr, Metric::Ssim]);
    let current = session.evaluation_snapshot().unwrap();
    assert_eq!(
        (
            current.revision,
            current.training_step,
            current.optimizer_generation,
            current.refinement_generation
        ),
        (3, 77, 9, 4)
    );
    let state = || {
        let points = session.evaluation_points().unwrap();
        (
            session.session_id(),
            session.completed_steps(),
            session.config(),
            session.pending_config(),
            session.task_slot_occupied(),
            points.version(),
            bits(points.parameters()),
            session.evaluation_snapshot().unwrap(),
        )
    };
    let baseline = state();
    eprintln!("Metal session before={baseline:?}");
    let mut stale = current.clone();
    stale.parameter_digest = "STALE_OR_MISMATCHED_DECLARATION".into();
    let mut wrong_step = current.clone();
    wrong_step.training_step += 1;
    for expected in [stale, wrong_step] {
        let rejected =
            BrushHeldOutRenderer::from_session(&viewer, &gpu, &session, expected.clone());
        assert!(matches!(rejected, Err(EvaluationError::SnapshotChanged)));
        let mut detached = BrushHeldOutRenderer::new(&viewer, &gpu, ASSET, expected.clone());
        assert!(matches!(
            evaluate(
                &config,
                dataset.evaluation(),
                &mut detached,
                &Cancellation::default()
            ),
            Err(EvaluationError::SnapshotChanged)
        ));
        assert_eq!(baseline, state());
        eprintln!("rejected={expected:?} SnapshotChanged");
    }
    for outcome in ["success", "cancel", "failure"] {
        let cancel = Cancellation::default();
        let mut probe = Probe {
            brush: BrushHeldOutRenderer::from_session(&viewer, &gpu, &session, current.clone())
                .unwrap(),
            reads: Cell::new(0),
            rendered: 0,
            cancel: (outcome == "cancel").then(|| cancel.clone()),
        };
        let views = dataset.evaluation();
        let pair = if outcome == "failure" {
            &views[1..]
        } else {
            &views[..2]
        };
        let result = evaluate(&config, pair, &mut probe, &cancel);
        assert_eq!((probe.reads.get(), probe.rendered), (2, 2));
        match outcome {
            "cancel" => assert!(matches!(result, Err(EvaluationError::Cancelled))),
            "failure" => {
                let error = result.unwrap_err();
                eprintln!("Brush error={error:?}");
                assert!(
                    matches!(error, EvaluationError::Render { view: 4, message } if message.contains("ViewPrecisionLoss"))
                );
            }
            _ => {
                let run = result.unwrap();
                assert_eq!(run.snapshot_before, current);
                assert_eq!(run.snapshot_after, current);
                assert_eq!(run.frames.len(), 2);
                assert_ne!(run.frames[0].1, run.frames[1].1);
                assert!(run.frames[0].1.rgb.iter().flatten().any(|v| *v > 0.));
                eprintln!("Brush summary={:?}", run.summary);
            }
        }
        let after = state();
        eprintln!("outcome={outcome} Metal session after={after:?}");
        assert_eq!(baseline, after);
    }

    // Same asset ID and all four counters, but the actual session rows
    // differ from the published Metal model even with a truthful digest.
    let other = session_at_77(0.5);
    let mismatch = other.evaluation_snapshot().unwrap();
    assert_ne!(mismatch.parameter_digest, current.parameter_digest);
    assert!(matches!(
        BrushHeldOutRenderer::from_session(&viewer, &gpu, &other, mismatch),
        Err(EvaluationError::SnapshotChanged)
    ));
    eprintln!("resident/session parameter mismatch rejected");
    // A callback with the same revision is not proof of a worker update.
    session
        .complete_step(
            pending,
            Ok(StepOutcome {
                revision: Some(ModelRevision(3)),
                ..StepOutcome::empty()
            }),
        )
        .unwrap();
    assert!(matches!(
        session.evaluation_snapshot(),
        Err(EvaluationError::SnapshotChanged)
    ));
}
