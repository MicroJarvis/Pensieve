//! One photo-to-model job. Both front ends own the registered GPU and choose
//! what to do with the published version (import into Studio or release).
pub mod benchmark;
mod config;
mod knn_seed;
mod solver;
mod video;
use crate::{
    RunState, StepOutcome, TrainingConfig, TrainingFailure, TrainingSession,
    offline_eval::{
        self, BrushHeldOutRenderer, EvaluationConfig, EvaluationSummary, HeldOutRenderer, Metric,
    },
    scheduling::TrainingScheduler,
};
pub use config::{BatchConfig, JobConfig, TrainingQualityPreset, read_config};
use pensieve_brush::{
    BrushViewer, DEFAULT_PHOTO_SH_DEGREE, DensificationConfig, PhotoTrainer,
    ProgressiveResolutionConfig, SplatFields, sh_coeffs_for_degree,
    sh_degree_interval_for_total_steps,
};
use pensieve_core::Cancellation;
use pensieve_engine::{
    ModelRevision,
    checkpoint::{Binding, Rejection, Snapshot},
    retrain::Schedule,
};
use pensieve_gpu::{Gpu, Source};
use pensieve_io::sog::{self, SogWriteOptions};
use pensieve_scene::{AssetId, PointVersion};
use pensieve_viewport::{
    Navigation,
    live::{self, PreviewPolicy, PreviewQuality, Telemetry},
};
use serde::Serialize;
use sha2::{Digest, Sha256};
pub use solver::{LocalSolver, MAX_PHOTOS, MIN_PHOTOS, Solver, loopmap_preflight, stage_photos};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
pub use video::{
    DEFAULT_MAX_FRAMES, ExtractedFrames, MAX_VIDEO_FRAMES, MIN_VIDEO_FRAMES,
    SUPPORTED_VIDEO_EXTENSIONS, VideoTools, extract_video_frames, extract_video_frames_in,
    extract_video_frames_with_tools, is_video_path, validate_max_frames,
};

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// Build a self-contained real-image fixture for release Metal integration
/// probes. The returned directory owns the PNGs for the lifetime of the views.
/// This helper uses the same validated reconstruction and `View` path as the
/// photo pipeline, so callers exercise decoding, camera projection and Adam
/// updates instead of a synthetic view stub.
#[doc(hidden)]
pub fn metal_photo_fixture(
    side: u32,
) -> Result<
    (
        tempfile::TempDir,
        pensieve_engine::PackedGaussians,
        Vec<pensieve_io::dataset::View>,
        Binding,
    ),
    Error,
> {
    use image::{GrayImage, Luma, Rgb, RgbImage};
    use pensieve_reconstruction::{
        Calibration, Camera as Sensor, CameraId, Frame, Image, ImageId, Manifest, Raster,
        Reconstruction, Scale, ScalePolicy, Source as ReconstructionSource, VERSION, WorldFrame,
        WorldToCamera,
    };
    use pensieve_scene::camera::ClipPlanes;

    if !(8..=128).contains(&side) {
        return Err("photo fixture side out of range".into());
    }
    let dir = tempfile::tempdir()?;
    let mut manifest = Manifest {
        version: VERSION,
        source: ReconstructionSource::External("pensieve-synthetic".into()),
        source_version: "phase2-g6-t11".into(),
        world_frame: WorldFrame::RightHandedXRightYDownZForward,
        scale: Scale::Unknown,
        cameras: vec![Sensor {
            id: CameraId(7),
            calibration: Calibration {
                width: side,
                height: side,
                model: "PINHOLE".into(),
                parameters: vec![29., 31., f64::from(side) / 2., f64::from(side) / 2.],
            },
        }],
        images: vec![],
        frames: vec![],
        points: vec![],
    };
    for id in [41_u64, 93, 17] {
        let original = Raster {
            path: format!("{id}.png"),
            width: side,
            height: side,
        };
        let mask = Raster {
            path: format!("m{id}.png"),
            width: side,
            height: side,
        };
        RgbImage::from_fn(side, side, |x, y| {
            Rgb([id as u8, (2 * x + y) as u8, (x + y + 9) as u8])
        })
        .save(dir.path().join(&original.path))?;
        GrayImage::from_fn(side, side, |x, y| {
            Luma([if x + y > side / 4 { 255 } else { 0 }])
        })
        .save(dir.path().join(&mask.path))?;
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
    let reconstruction = Reconstruction::new(manifest, dir.path(), ScalePolicy::AllowUnknown)
        .map_err(|e| format!("photo fixture reconstruction: {e:?}"))?;
    let views = pensieve_io::dataset::synthetic_views(
        &reconstruction,
        dir.path(),
        ClipPlanes::new(0.1, 10.).map_err(|e| format!("photo fixture clip: {e:?}"))?,
    )
    .map_err(|e| format!("photo fixture views: {e:?}"))?;
    let model = pensieve_engine::PackedGaussians::from_parts(
        4,
        4,
        vec![
            -0.44, -0.37, 2., 1., 0., 0., 0., -1.9, -2.25, -2.05, 0.38, -0.31, 2.17, 1., 0., 0.,
            0., -1.9, -2.25, -2.05, -0.32, 0.41, 1.89, 1., 0., 0., 0., -1.9, -2.25, -2.05, 0.41,
            0.36, 2.09, 1., 0., 0., 0., -1.9, -2.25, -2.05,
        ],
        [0.45, -0.2, 0.3, 0., 0., 0., 0., 0., 0., 0., 0., 0.].repeat(4),
        vec![0.5; 4],
    )
    .map_err(|e| format!("photo fixture model: {e:?}"))?;
    let binding = Binding {
        dataset: Sha256::digest(b"phase2-g6-t11-photo-dataset").into(),
        run: 239,
        asset: 1239,
        lineage: None,
    };
    Ok((dir, model, views, binding))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Config,
    ExtractingFrames,
    Preparing,
    Solving,
    Inspecting,
    Training,
    Paused,
    Evaluating,
    Exporting,
    Finished,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Succeeded,
    Stopped,
    Failed,
    Cancelled,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub status: Status,
    pub stage: Stage,
    pub reason: Option<String>,
    pub step: u32,
    pub loss: Option<f32>,
    pub elapsed_ms: u128,
    pub solver: Option<&'static str>,
    pub inspection: Option<String>,
    pub version: Option<PointVersion>,
    pub points: usize,
    pub evaluation: Option<EvaluationSummary>,
    pub archive: Option<PathBuf>,
    pub export: Option<PathBuf>,
    pub sog_export: Option<PathBuf>,
    pub registration_warning: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InspectionSummary {
    pub views: usize,
    pub registered_views: usize,
    pub registration_rate: f32,
    pub warning: Option<String>,
}

impl Report {
    pub fn failed(reason: String) -> Self {
        Self {
            status: Status::Failed,
            stage: Stage::Config,
            reason: Some(reason),
            step: 0,
            loss: None,
            elapsed_ms: 0,
            solver: None,
            inspection: None,
            version: None,
            points: 0,
            evaluation: None,
            archive: None,
            export: None,
            sog_export: None,
            registration_warning: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Control {
    #[default]
    Run,
    Pause,
    Stop,
}

/// All callbacks run on the job thread. Preview implementations must retain
/// the attachment and telemetry as one lease, including on camera changes.
pub trait Observer {
    fn stage(&mut self, stage: Stage) {
        eprintln!("{stage:?}")
    }
    fn control(&self) -> Control {
        Control::Run
    }
    fn camera(&self) -> Option<Navigation> {
        None
    }
    fn preview(
        &mut self,
        _: &PhotoTrainer,
        _: u64,
        _: Navigation,
        _: Telemetry,
    ) -> Result<(), Error> {
        Ok(())
    }
    /// Preview with the policy selected at this scheduling boundary. Existing
    /// observers keep their synchronous preview hook, while Studio observers
    /// can consume the actual size and quality used by their texture pool.
    fn preview_with_plan(
        &mut self,
        trainer: &PhotoTrainer,
        session: u64,
        camera: Navigation,
        sample: Telemetry,
        _: PreviewPolicy,
    ) -> Result<(), Error> {
        self.preview(trainer, session, camera, sample)
    }
    fn preview_viewport(&self) -> [u32; 2] {
        [1280, 720]
    }
    fn preview_interacting(&self) -> bool {
        false
    }
    fn preview_plan(&self, gpu: &Gpu) -> PreviewPolicy {
        live::preview_policy(
            self.preview_viewport(),
            gpu.ledger().snapshot(),
            gpu.ledger().budget().bytes(),
            self.preview_interacting(),
        )
    }
    fn step(&mut self, sample: Telemetry) {
        if sample.step == 1 || sample.step.is_multiple_of(100) {
            eprintln!("step={} loss={:?}", sample.step, sample.loss)
        }
    }
    fn confirm_inspection(&mut self, _: &InspectionSummary) -> bool {
        false
    }
    /// A paused photo boundary is exposed only after its immutable snapshot
    /// has passed the checkpoint contract and the read-only editor bridge has
    /// accepted the exact model and sampler identity.
    fn photo_snapshot_locked(&mut self, _: TrainingConfig, _: &Snapshot) -> Result<(), Error> {
        Ok(())
    }
    fn photo_snapshot_budget_recovery(&mut self) {}
    fn photo_snapshot_resumed(&mut self) {}
}
impl Observer for () {}

/// Keep the final validation views outside every optimizer update. The last
/// view is deterministic and always remains available for evaluation, while
/// the training slice is independently borrowed by the optimizer loop.
pub fn split_training_validation<T>(views: &[T]) -> Result<(&[T], &[T]), Error> {
    if views.len() < 2 {
        return Err("at least one training view and one validation view are required".into());
    }
    let split = views.len() - 1;
    Ok((&views[..split], &views[split..]))
}

struct QueueObserver;
impl Observer for QueueObserver {
    fn confirm_inspection(&mut self, _: &InspectionSummary) -> bool {
        true
    }
}

fn unavailable_evaluation_archive(
    config: &EvaluationConfig,
    summary: offline_eval::EvaluationSummary,
    snapshot_before: offline_eval::ModelSnapshot,
    snapshot_after: offline_eval::ModelSnapshot,
) -> offline_eval::EvaluationArchive {
    offline_eval::EvaluationArchive {
        schema: offline_eval::EvaluationArchive::SCHEMA,
        command: vec!["pipeline".into()],
        exit_code: 1,
        config: config.clone(),
        summary,
        snapshot_unchanged: snapshot_before == snapshot_after,
        snapshot_before,
        snapshot_after,
        negative_controls: Default::default(),
    }
}

pub struct Pipeline<'a> {
    pub gpu: &'a Gpu,
    pub brush: &'a BrushViewer,
    pub solver: &'a dyn Solver,
}

pub fn headless() -> Result<(Gpu, BrushViewer), Error> {
    headless_with_budget(Default::default())
}

fn headless_with_budget(budget: pensieve_gpu::Budget) -> Result<(Gpu, BrushViewer), Error> {
    budget.validate()?;
    let backends = if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else {
        wgpu::Backends::PRIMARY
    };
    let source = pollster::block_on(Source::request(backends))?;
    let gpu = Gpu::register_with_budget(pollster::block_on(source.open())?, budget)?;
    let (brush, _) = BrushViewer::attach(&gpu)?;
    Ok((gpu, brush))
}

struct Job<'a> {
    config: &'a JobConfig,
    cancel: &'a Cancellation,
    observer: &'a mut dyn Observer,
    report: Report,
}

impl Job<'_> {
    fn stage(&mut self, stage: Stage) {
        self.report.stage = stage;
        self.observer.stage(stage);
    }
    fn check(&self) -> Result<(), Error> {
        if let Some(path) = &self.config.cancel_file
            && path.try_exists()?
        {
            self.cancel.cancel()
        }
        self.cancel.check()?;
        Ok(())
    }
}

fn seed(model: &pensieve_reconstruction::Reconstruction) -> SplatFields {
    seed_with_sh_degree(model, DEFAULT_PHOTO_SH_DEGREE)
}

fn seed_with_sh_degree(
    model: &pensieve_reconstruction::Reconstruction,
    sh_degree: u32,
) -> SplatFields {
    let sh_count = sh_coeffs_for_degree(sh_degree);
    let points = &model.manifest().points;
    let n = points.len();
    let mut positions = Vec::with_capacity(3 * n);
    let mut coords = Vec::with_capacity(n);
    let mut sh = Vec::with_capacity(3 * sh_count * n);
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in points {
        let mut xyz = [0.0_f32; 3];
        for (i, x) in p.xyz.into_iter().enumerate() {
            let x = x as f32;
            lo[i] = lo[i].min(x);
            hi[i] = hi[i].max(x);
            xyz[i] = x;
            positions.push(x);
        }
        coords.push(xyz);
        sh.extend(p.rgb.map(|v| (v as f32 / 255. - 0.5) / 0.2820948));
        sh.resize(sh.len() + 3 * (sh_count - 1), 0.0);
    }
    let extent = (0..3).map(|i| hi[i] - lo[i]).fold(0f32, f32::max);
    let radii = knn_seed::knn_initial_radii(&coords, extent);
    let mut log_scales = Vec::with_capacity(3 * n);
    for radius in radii {
        let ln_r = radius.ln();
        // As in #128, break spherical symmetry without changing volume so
        // the rotation gradient is identifiable from the first update.
        log_scales.extend_from_slice(&[ln_r - 0.125, ln_r, ln_r + 0.125]);
    }
    SplatFields {
        positions,
        rotations_wxyz: [1., 0., 0., 0.].repeat(n),
        log_scales,
        sh,
        opacity_logits: vec![0.; n],
        sh_count,
    }
}

/// Multiplier converting `TrainingConfig::default().rates.position` (`1e-4`) to
/// standard 3DGS (`1.6e-4 * spatial_lr_scale`).
const PHOTO_POSITION_LR_SCALE_FACTOR: f64 = 1.6;

/// End-to-start exponential decay ratio for photo position LR (`20×` decay).
/// Balances fast 1000-step convergence against late-step edge stabilization
/// across both 1000-step Fast and 3000+-step runs.
const PHOTO_POSITION_DECAY_RATIO: f64 = 0.05;

/// Higher-order SH learning rate cap relative to DC (`color_rest <= color_dc / 10`),
/// matching Pensieve's default `0.0002` (`color_dc = 0.002`) and calibrated on real
/// scenes to balance 1,000-step Fast convergence against sparse-view generalization.
const PHOTO_SH_REST_LR_DIVISOR: f64 = 10.0;

/// Standard 3DGS (`getNerfppNorm`) camera-rig spatial scale from world-space
/// training camera centers: `1.1 * max_i ||C_i - mean(C)||`, clamped to `>= 1.0`.
fn spatial_lr_scale_from_centers(centers: &[[f64; 3]]) -> f64 {
    let mut sum = [0.0_f64; 3];
    let mut count = 0usize;
    for c in centers {
        if c.iter().all(|v| v.is_finite()) {
            sum[0] += c[0];
            sum[1] += c[1];
            sum[2] += c[2];
            count += 1;
        }
    }
    if count < 2 {
        return 1.0;
    }
    let inv = 1.0 / count as f64;
    let mean = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
    let mut max_dist_sq = 0.0_f64;
    for c in centers {
        if c.iter().all(|v| v.is_finite()) {
            let dx = c[0] - mean[0];
            let dy = c[1] - mean[1];
            let dz = c[2] - mean[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2.is_finite() && d2 > max_dist_sq {
                max_dist_sq = d2;
            }
        }
    }
    let extent = 1.1 * max_dist_sq.sqrt();
    if extent.is_finite() && extent > 1.0 {
        extent
    } else {
        1.0
    }
}

fn spatial_lr_scale(train_views: &[pensieve_io::dataset::View]) -> f64 {
    let centers: Vec<[f64; 3]> = train_views
        .iter()
        .map(|view| view.camera().pose.center().to_array())
        .collect();
    spatial_lr_scale_from_centers(&centers)
}

fn photo_training_schedule(config: TrainingConfig, spatial_scale: f64) -> Schedule {
    let scale = if spatial_scale.is_finite() && spatial_scale > 1.0 {
        spatial_scale
    } else {
        1.0
    };
    let mut initial = config.rates;
    initial.position = (initial.position * PHOTO_POSITION_LR_SCALE_FACTOR * scale)
        .min(crate::training_session::MAX_LEARNING_RATE);
    initial.color_rest = (initial.color_dc / PHOTO_SH_REST_LR_DIVISOR)
        .max(f64::from(f32::MIN_POSITIVE))
        .min(initial.color_rest);
    Schedule::with_position_decay(initial, config.max_steps, PHOTO_POSITION_DECAY_RATIO)
}

type Queue = TrainingScheduler<Navigation, ()>;
fn train(
    gpu: &Gpu,
    brush: &BrushViewer,
    data: &solver::Dataset,
    train_views: &[pensieve_io::dataset::View],
    config: TrainingConfig,
    asset: AssetId,
    job: &mut Job<'_>,
) -> Result<(Queue, PhotoTrainer), Error> {
    let mut session = TrainingSession::new(config, ())?;
    let id = session.session_id();
    let mut trainer = brush
        .photo_trainer(id, seed(&data.model))?
        .with_densification(DensificationConfig::for_total_steps(config.max_steps))?
        .with_sh_degree_interval(sh_degree_interval_for_total_steps(config.max_steps))
        .with_progressive_resolution(ProgressiveResolutionConfig::for_total_steps(
            config.max_steps,
        ))?
        .with_visible_only_adam(true);
    session.start()?;
    let mut queue = Queue::new(session);
    let schedule = photo_training_schedule(config, spatial_lr_scale(train_views));
    let binding = Binding {
        dataset: Sha256::digest(data.digest.as_bytes()).into(),
        run: id,
        asset: asset.0,
        lineage: None,
    };
    let mut boundary = trainer
        .adaptive_step_boundary(gpu, binding, train_views, schedule)
        .map_err(|error| format!("photo boundary: {error:?}"))?;
    let mut locked_snapshot: Option<Snapshot> = None;
    let started = Instant::now();
    let mut rendered: Option<(Telemetry, Navigation, [u32; 2], PreviewQuality)> = None;
    let mut last = None;
    let mut sequence = 0;
    let mut needs_flush = false;
    job.stage(Stage::Training);
    loop {
        if let Err(error) = job.check() {
            if matches!(
                queue.session().state(),
                RunState::Running | RunState::Paused
            ) {
                queue.session_mut().cancel()?
            }
            return Err(error);
        }
        let completed = queue.session().state() == RunState::Completed;
        if !completed {
            match (job.observer.control(), queue.session().state()) {
                (Control::Stop, RunState::Running | RunState::Paused) => {
                    if needs_flush && queue.session().completed_steps() > 0 {
                        boundary
                            .flush()
                            .map_err(|error| format!("photo stop flush: {error:?}"))?;
                    }
                    queue.session_mut().stop()?;
                    break;
                }
                (Control::Pause, RunState::Running) => {
                    queue.session_mut().pause()?;
                    job.stage(Stage::Paused);
                    match boundary.lock_snapshot() {
                        Ok(snapshot) => {
                            needs_flush = false;
                            job.observer.photo_snapshot_locked(config, &snapshot)?;
                            locked_snapshot = Some(snapshot);
                        }
                        Err(Rejection::Budget) => {
                            locked_snapshot = None;
                            job.observer.photo_snapshot_budget_recovery();
                        }
                        Err(Rejection::NotReady) => {
                            // A pause can arrive before the first committed
                            // optimizer step. Keep the session paused and
                            // resume the original trainer when requested.
                            locked_snapshot = None;
                        }
                        Err(error) => return Err(format!("photo lock snapshot: {error:?}").into()),
                    }
                }
                (Control::Run, RunState::Paused) => {
                    if let Some(snapshot) = locked_snapshot.as_ref() {
                        boundary
                            .verify_snapshot(snapshot)
                            .map_err(|error| format!("photo verify snapshot: {error:?}"))?;
                    }
                    job.observer.photo_snapshot_resumed();
                    queue.session_mut().resume()?;
                    locked_snapshot = None;
                    job.stage(Stage::Training);
                }
                _ => {}
            }
        }
        let paused = queue.session().state() == RunState::Paused;
        if let (Some(sample), Some(camera)) = (last, job.observer.camera()) {
            let plan = job.observer.preview_plan(gpu);
            let changed = rendered != Some((sample, camera, plan.size, plan.quality));
            if changed {
                if needs_flush {
                    boundary
                        .flush()
                        .map_err(|error| format!("photo preview flush: {error:?}"))?;
                    needs_flush = false;
                }
                sequence += 1;
                queue.request_camera(sequence, camera);
                let work = queue.dispatch_boundary().ok_or("missing camera ticket")?;
                let trainer = boundary
                    .preview_trainer()
                    .map_err(|error| format!("photo preview boundary: {error:?}"))?;
                let result = job
                    .observer
                    .preview_with_plan(trainer, id, camera, sample, plan);
                queue.complete(&work, result.is_ok());
                result?;
                let effective = job.observer.preview_plan(gpu);
                rendered = Some((sample, camera, effective.size, effective.quality));
            }
        }
        if completed {
            if needs_flush && queue.session().completed_steps() > 0 {
                boundary
                    .flush()
                    .map_err(|error| format!("photo final flush: {error:?}"))?;
            }
            break;
        }
        if paused {
            std::thread::park_timeout(Duration::from_millis(16));
            continue;
        }
        queue.request_training();
        let work = queue
            .dispatch_boundary()
            .ok_or("missing optimizer ticket")?;
        let task = work.training_task().ok_or("wrong training dispatch")?;
        let view = &train_views[(task.step() as usize - 1) % train_views.len()];
        let read_loss = task.step() == 1
            || task.step() == config.max_steps
            || task.step().is_multiple_of(100)
            || job.observer.camera().is_some()
            || job.observer.control() != Control::Run;
        let result: Result<StepOutcome, TrainingFailure> = (|| {
            let sample = boundary
                .begin_step()
                .map_err(|error| TrainingFailure::Message(format!("{error:?}")))?;
            if sample.0 != view.id().0 {
                return Err(TrainingFailure::Message("photo sampler drift".into()));
            }
            let (report, observed_loss) = boundary
                .finish_step_with_loss_readback(read_loss)
                .map_err(TrainingFailure::Message)?;
            if report.step != task.step() || observed_loss.is_some_and(|l| !l.is_finite()) {
                return Err(TrainingFailure::Message("invalid step telemetry".into()));
            }
            Ok(StepOutcome {
                revision: Some(ModelRevision(report.step.into())),
                loss: observed_loss,
                visible: Some(report.visible),
            })
        })();
        if result.is_ok() {
            needs_flush = true;
        }
        let record = queue.complete_training(&work, task, result)?;
        let sample = Telemetry {
            step: record.step,
            revision: record.outcome.revision.ok_or("missing revision")?.0,
            loss: record.outcome.loss,
            elapsed: started.elapsed(),
        };
        job.report.step = sample.step;
        if sample.loss.is_some() {
            job.report.loss = sample.loss;
        }
        last = Some(sample);
        job.observer.step(sample);
    }
    Ok((queue, trainer))
}

fn check_format(path: &Path) -> Result<(), Error> {
    match path.extension().and_then(|s| s.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("ply") => Ok(()),
        _ => Err("export_path must end in .ply (SOG uses sog_path)".into()),
    }
}

pub fn export_model(
    gpu: &Gpu,
    brush: &BrushViewer,
    version: PointVersion,
    path: &Path,
    cancel: &Cancellation,
) -> Result<(), Error> {
    if !path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("ply"))
    {
        return Err("PLY export path must end in .ply".into());
    }
    export_model_version(gpu, brush, version, path, None, cancel)
}

pub fn export_model_version(
    gpu: &Gpu,
    brush: &BrushViewer,
    version: PointVersion,
    path: &Path,
    sog_version: Option<pensieve_io::sog::SogVersion>,
    cancel: &Cancellation,
) -> Result<(), Error> {
    if sog_version.is_some()
        && !path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("sog"))
    {
        return Err("SOG export path must end in .sog".into());
    }
    let host = gpu
        .asset_store()
        .get(version.asset)
        .ok_or("missing trained asset")?;
    let snapshot = host
        .points()
        .snapshot_at(version)
        .map_err(|e| format!("snapshot lookup failed: {e:?}"))?;
    if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("sog"))
    {
        sog::write_noclobber(
            path,
            &snapshot.parameters,
            SogWriteOptions {
                version: sog_version.unwrap_or(pensieve_io::sog::SogVersion::V3),
            },
            cancel,
        )?;
    } else {
        // Brush's exporter publishes with rename, which can replace a foreign
        // destination. Stage in the destination directory and commit with the
        // same no-clobber publication used by pipeline exports.
        let tmp = prepare_export(
            gpu,
            brush,
            version,
            path,
            SogWriteOptions::default(),
            cancel,
        )?;
        commit_export(tmp, path, cancel)?;
    }
    Ok(())
}

fn prepare_export(
    gpu: &Gpu,
    brush: &BrushViewer,
    version: PointVersion,
    path: &Path,
    sog_options: SogWriteOptions,
    cancel: &Cancellation,
) -> Result<tempfile::TempPath, Error> {
    cancel.check()?;
    if !path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("ply") || s.eq_ignore_ascii_case("sog"))
    {
        return Err("export path must end in .ply or .sog".into());
    }
    let host = gpu
        .asset_store()
        .get(version.asset)
        .ok_or("missing trained asset")?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let suffix = if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("sog"))
    {
        ".sog"
    } else {
        ".ply"
    };
    let tmp = tempfile::Builder::new()
        .suffix(suffix)
        .tempfile_in(parent)?
        .into_temp_path();
    let snapshot = host
        .points()
        .snapshot_at(version)
        .map_err(|e| format!("snapshot lookup failed: {e:?}"))?;
    if suffix == ".sog" {
        sog::write(&tmp, &snapshot.parameters, sog_options, cancel)?;
    } else {
        brush.export_ply(&snapshot, &tmp, Default::default(), cancel)?;
    }
    Ok(tmp)
}

/// Shared final no-replace operation. Callers own cancellation arbitration.
pub(crate) fn publish_export(
    tmp: tempfile::TempPath,
    path: &Path,
) -> Result<(), tempfile::PathPersistError> {
    tmp.persist_noclobber(path)
}

fn commit_export(tmp: tempfile::TempPath, path: &Path, cancel: &Cancellation) -> Result<(), Error> {
    cancel.check()?;
    publish_export(tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

impl Pipeline<'_> {
    /// The caller owns every returned version, including when an export
    /// failed after publication. Import it into a scene or release it.
    pub fn run(
        &self,
        config: &JobConfig,
        asset: AssetId,
        cancel: &Cancellation,
        observer: &mut dyn Observer,
    ) -> Report {
        let start = Instant::now();
        let mut job = Job {
            config,
            cancel,
            observer,
            report: Report::failed(String::new()),
        };
        let mut execute = || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.execute(asset, &mut job)
            }))
            .unwrap_or_else(|_| Err("job panicked".into()))
        };
        // Keep observing cancellation during the long external solver call.
        let result = if let Some(path) = &config.cancel_file {
            std::thread::scope(|scope| {
                let (tx, rx) = std::sync::mpsc::channel::<()>();
                scope.spawn(move || {
                    while rx.recv_timeout(Duration::from_millis(50))
                        == Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                    {
                        if path.exists() {
                            cancel.cancel();
                            break;
                        }
                    }
                });
                let result = execute();
                drop(tx);
                result
            })
        } else {
            execute()
        };
        let mut report = job.report;
        report.elapsed_ms = start.elapsed().as_millis();
        if let Err(e) = result {
            // A failed save does not invalidate the in-memory trained model.
            if (cancel.is_cancelled() || report.stage != Stage::Exporting)
                && let Some(version) = report.version.take()
            {
                let _ = self.gpu.release_asset(version.asset);
            }
            report.status = if cancel.is_cancelled() {
                Status::Cancelled
            } else {
                Status::Failed
            };
            report.reason = Some(e.to_string());
        }
        report
    }

    fn execute(&self, asset: AssetId, job: &mut Job<'_>) -> Result<(), Error> {
        job.check()?;
        let config = job.config.validate()?;
        let max_frames = job.config.max_frames()?;
        job.report.solver = Some(self.solver.name());
        let extracted = if !job.config.photos.is_dir() && video::is_video_path(&job.config.photos) {
            job.stage(Stage::ExtractingFrames);
            Some(video::extract_video_frames(
                &job.config.photos,
                max_frames,
                job.cancel,
            )?)
        } else {
            if !job.config.photos.is_dir() && job.config.photos.is_file() {
                return Err(format!(
                    "{}: expected a photo folder or supported video file (.mp4, .mov, .m4v, .mkv, .webm, .avi)",
                    job.config.photos.display()
                )
                .into());
            }
            None
        };
        let input_dir = extracted
            .as_ref()
            .map(video::ExtractedFrames::dir)
            .unwrap_or(&job.config.photos);
        job.stage(Stage::Preparing);
        let data = solver::prepare(input_dir, self.solver, job.cancel, |s| job.stage(s))?;
        drop(extracted);
        job.report.inspection = Some(data.digest.clone());
        let summary = data.inspection_summary();
        job.report.registration_warning = summary.warning.clone();
        if !job.observer.confirm_inspection(&summary) {
            return Err(
                "inspection confirmation is required before training / 训练前必须明确确认求姿结果"
                    .into(),
            );
        }
        let data = data.confirm()?;
        let (train_views, validation_views) = split_training_validation(&data.views)?;
        let (queue, trainer) = train(self.gpu, self.brush, &data, train_views, config, asset, job)?;
        job.check()?;
        let session = queue.session();
        if session.completed_steps() == 0 {
            job.report.status = Status::Stopped;
            job.report.reason = Some(
                "stopped before the first valid training step / 首个有效训练步之前已停止".into(),
            );
            job.report.stage = Stage::Finished;
            return Ok(());
        }
        let rows = trainer.snapshot(session.completed_steps())?;
        drop(trainer);
        let mut upload =
            self.brush
                .assets(self.gpu)
                .begin(asset, rows.len(), rows.sh_count(), rows.len())?;
        upload.write(&rows, || {})?;
        let version = upload.finish_at(session.completed_steps())?.publish()?;
        job.report.version = Some(version);
        job.report.points = rows.len();
        job.stage(Stage::Evaluating);
        job.check()?;
        let mut renderer =
            BrushHeldOutRenderer::terminal(self.brush, self.gpu, session, version, &rows)?;
        let mut eval =
            EvaluationConfig::new(ModelRevision(version.data), [Metric::Psnr, Metric::Ssim]);
        eval.external
            .insert("job".into(), serde_json::to_value(job.config)?);
        eval.external
            .insert("solver".into(), self.solver.name().into());
        eval.external
            .insert("inspection".into(), data.digest.into());
        let snapshot_before = renderer.snapshot();
        let evaluation_archive =
            match offline_eval::evaluate(&eval, validation_views, &mut renderer, job.cancel) {
                Ok(run) => {
                    job.report.evaluation = Some(run.summary.clone());
                    run.archive(eval.clone(), vec!["pipeline".into()], 0, Default::default())
                }
                Err(error) if matches!(error, offline_eval::EvaluationError::Cancelled) => {
                    return Err(error.to_string().into());
                }
                Err(error) => {
                    let summary = offline_eval::EvaluationSummary::unavailable(
                        u64::from(job.report.step),
                        validation_views,
                        error.to_string(),
                    );
                    job.report.evaluation = Some(summary.clone());
                    let snapshot_after = renderer
                        .checked_snapshot()
                        .unwrap_or_else(|_| snapshot_before.clone());
                    unavailable_evaluation_archive(&eval, summary, snapshot_before, snapshot_after)
                }
            };
        job.check()?;
        job.stage(Stage::Exporting);
        let archive = job.config.output_dir.join("evaluation.json");
        fs::create_dir_all(&job.config.output_dir)?;
        let stage = tempfile::NamedTempFile::new_in(&job.config.output_dir)?.into_temp_path();
        evaluation_archive.write_json(&stage)?;

        job.check()?;
        let outputs = [job.config.ply_destination(), job.config.sog_destination()];
        let sog_options = SogWriteOptions {
            version: job
                .config
                .sog_destination()
                .map(|_| job.config.sog_version())
                .transpose()?
                .unwrap_or(pensieve_io::sog::SogVersion::V3),
        };
        let mut prepared = Vec::new();
        for path in outputs.into_iter().flatten() {
            prepared.push((
                path.to_owned(),
                prepare_export(
                    self.gpu,
                    self.brush,
                    version,
                    &path,
                    sog_options,
                    job.cancel,
                )?,
            ));
        }
        job.check()?;
        // Only the archive and outputs created by this job may be rolled back.
        stage
            .persist_noclobber(&archive)
            .map_err(|e| format!("{}: {e}", archive.display()))?;
        let mut committed = Vec::new();
        for (path, tmp) in prepared {
            if let Err(e) = commit_export(tmp, &path, job.cancel) {
                for committed_path in &committed {
                    let _ = fs::remove_file(committed_path);
                }
                let _ = fs::remove_file(&archive);
                return Err(e);
            }
            committed.push(path);
        }
        job.report.status = if session.state() == RunState::Stopped {
            Status::Stopped
        } else {
            Status::Succeeded
        };
        job.report.reason = None;
        job.report.export = job
            .config
            .ply_destination()
            .or_else(|| job.config.sog_destination());
        job.report.sog_export = job.config.sog_destination();
        job.report.archive = Some(archive);
        job.report.stage = Stage::Finished;
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct QueueEntry {
    pub index: usize,
    pub photos: Option<PathBuf>,
    pub output_dir: Option<PathBuf>,
    #[serde(flatten)]
    pub report: Report,
}
#[derive(Debug, Serialize)]
pub struct QueueReport {
    pub jobs: Vec<QueueEntry>,
    pub succeeded: usize,
    pub failed: usize,
    pub cancelled: usize,
    pub exit_code: u8,
}

pub fn run_queue(batch: BatchConfig<'_>) -> Result<QueueReport, Error> {
    run_queue_with_budget(batch, Default::default())
}

pub fn run_queue_with_budget(
    batch: BatchConfig<'_>,
    budget: pensieve_gpu::Budget,
) -> Result<QueueReport, Error> {
    budget.validate()?;
    if batch.jobs.is_empty() {
        return Err("empty batch".into());
    }
    let mut jobs = Vec::new();
    let mut backend = None;
    for (index, raw) in batch.jobs.into_iter().enumerate() {
        eprintln!("job {index}");
        let mut photos = None;
        let mut output_dir = None;
        let run = || -> Result<Report, Error> {
            let config: JobConfig = serde_json::from_str(raw.get())?;
            config.validate()?;
            photos = Some(config.photos.clone());
            output_dir = Some(config.output_dir.clone());
            let (gpu, brush) = backend
                .get_or_insert_with(|| headless_with_budget(budget).map_err(|e| e.to_string()))
                .as_ref()
                .map_err(Clone::clone)?;
            let pipeline = Pipeline {
                gpu,
                brush,
                solver: &LocalSolver,
            };
            let mut observer = QueueObserver;
            let report = pipeline.run(
                &config,
                AssetId(index as u64 + 1),
                &Cancellation::default(),
                &mut observer,
            );
            if let Some(version) = report.version {
                gpu.release_asset(version.asset)?
            }
            Ok(report)
        };
        let report = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
            .unwrap_or_else(|_| Err("queue entry panicked".into()))
            .unwrap_or_else(|e| Report::failed(e.to_string()));
        eprintln!("job {index} {:?} {:?}", report.status, report.reason);
        jobs.push(QueueEntry {
            index,
            photos,
            output_dir,
            report,
        });
    }
    let count = |status| jobs.iter().filter(|j| j.report.status == status).count();
    let failed = count(Status::Failed);
    let cancelled = count(Status::Cancelled);
    Ok(QueueReport {
        succeeded: jobs.len() - failed - cancelled,
        failed,
        cancelled,
        exit_code: if failed > 0 {
            1
        } else if cancelled > 0 {
            2
        } else {
            0
        },
        jobs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn same_job_config_and_destination_rules_for_both_front_ends() {
        let mut job: JobConfig =
            serde_json::from_value(json!({"photos":"photos","output_dir":"out","steps":1}))
                .unwrap();
        assert_eq!(job.destination(), Path::new("out/model.ply"));
        for (path, expected) in [
            ("nested/scene.PLY", "out/nested/scene.PLY"),
            ("/tmp/cloud.ply", "/tmp/cloud.ply"),
        ] {
            job.export_path = Some(path.into());
            assert_eq!(job.destination(), Path::new(expected));
            job.validate().unwrap();
            let back: JobConfig =
                serde_json::from_slice(&serde_json::to_vec(&job).unwrap()).unwrap();
            assert_eq!(back, job);
        }
        job.export_path = Some("scene.sog".into());
        assert!(job.validate().unwrap_err().to_string().contains("SOG"));
        job.export_path = None;
        job.sog_path = Some("scene.sog".into());
        assert_eq!(job.ply_destination(), None);
        assert_eq!(
            job.sog_destination(),
            Some(Path::new("out/scene.sog").into())
        );
        assert_eq!(job.sog_version().unwrap().number(), 3);
        job.sog_version = Some(2);
        assert_eq!(job.sog_version().unwrap().number(), 2);
        job.export_path = Some("scene.ply".into());
        assert!(job.ply_destination().is_some() && job.sog_destination().is_some());
        job.sog_version = Some(4);
        assert!(job.validate().is_err());
        job.export_path = None;
        job.sog_path = None;
        job.sog_version = None;
        job.steps = 0;
        assert!(job.validate().is_err());
        assert!(
            serde_json::from_value::<JobConfig>(
                json!({"photos":"p","output_dir":"o","steps":1,"command":"untrusted"})
            )
            .is_err()
        );
    }

    #[test]
    fn training_validation_split_keeps_holdout_out_of_optimizer_slice() {
        let views = [10_u8, 20, 30, 40];
        let (training, validation) = split_training_validation(&views).unwrap();
        assert_eq!(training, &[10, 20, 30]);
        assert_eq!(validation, &[40]);
        assert!(split_training_validation::<u8>(&[1]).is_err());
    }

    #[test]
    fn unavailable_evaluation_archive_preserves_step_reason_and_snapshot() {
        let config = EvaluationConfig::new(ModelRevision(7), [Metric::Psnr]);
        let snapshot = offline_eval::ModelSnapshot::for_revision(ModelRevision(7), "digest");
        let archive = unavailable_evaluation_archive(
            &config,
            offline_eval::EvaluationSummary::unavailable(37, &[], "validation render failed"),
            snapshot.clone(),
            snapshot,
        );
        assert_eq!(archive.exit_code, 1);
        assert_eq!(archive.summary.step, 37);
        assert!(archive.snapshot_unchanged);
        assert!(matches!(
            archive.summary.metrics.get("PSNR"),
            Some(offline_eval::MetricResult::Unavailable { reason })
                if reason == "validation render failed"
        ));
    }

    #[test]
    fn bad_entries_stay_in_order_without_starting_a_gpu() {
        let batch =
            BatchConfig::parse(br#"{"jobs":[null,{"photos":"p","output_dir":"o","steps":0},17]}"#)
                .unwrap();
        let report = run_queue(batch).unwrap();
        assert_eq!((report.exit_code, report.failed), (1, 3));
        for (i, entry) in report.jobs.iter().enumerate() {
            assert_eq!(entry.index, i);
            assert!(entry.report.reason.is_some());
            assert!(entry.report.export.is_none() && entry.report.archive.is_none());
        }
    }

    #[test]
    fn changed_photos_cannot_be_delivered_or_reused() {
        struct Edit;
        impl Solver for Edit {
            fn solve(&self, images: &Path, _: &Cancellation) -> Result<Vec<u8>, Error> {
                fs::write(images.join("000.png"), b"changed")?;
                Ok(vec![])
            }
        }
        let photos = tempfile::tempdir().unwrap();
        for name in ["a.png", "b.png", "c.png"] {
            image::RgbImage::new(384, 256)
                .save(photos.path().join(name))
                .unwrap();
        }
        let err = solver::prepare(photos.path(), &Edit, &Cancellation::default(), |_| {})
            .err()
            .unwrap();
        assert_eq!(err.to_string(), "solver modified a photo");
        assert!(image::open(photos.path().join("a.png")).is_ok());
        let mut wizard = crate::handoff::Wizard::new(Duration::from_secs(60));
        assert_eq!(
            wizard.inspect(crate::handoff::Source::PhotoJob, photos.path()),
            Err(crate::handoff::Error::Denied)
        );
    }

    #[test]
    fn cancellation_before_final_commit_drops_staging_and_preserves_destination() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("old.ply");
        fs::write(&target, b"previous").unwrap();
        let tmp = tempfile::NamedTempFile::new_in(root.path())
            .unwrap()
            .into_temp_path();
        let token = Cancellation::default();
        token.cancel();
        assert!(commit_export(tmp, &target, &token).is_err());
        assert_eq!(fs::read(&target).unwrap(), b"previous");
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);
    }

    #[test]
    fn photo_pipeline_densification_schedule_matches_step_budget() {
        let smoke = DensificationConfig::for_total_steps(3);
        smoke.validate().unwrap();
        assert!((smoke.ssim_weight - pensieve_brush::DEFAULT_SSIM_WEIGHT).abs() < 1e-6);
        assert!(!smoke.should_refine(3));

        let medium = DensificationConfig::for_total_steps(80);
        medium.validate().unwrap();
        assert!(medium.should_refine(20));
        assert!(medium.should_refine(40));
        assert!(medium.should_refine(60));
        assert!(!medium.should_refine(80));

        let full = DensificationConfig::for_total_steps(30_000);
        full.validate().unwrap();
        assert!(full.should_refine(100));
        assert!(full.should_refine(15_000));
        assert!(!full.should_refine(15_100));
    }

    #[test]
    fn manual_ply_commit_never_replaces_a_foreign_destination() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("manual.ply");
        fs::write(&target, b"foreign-PLY-sentinel").unwrap();
        let tmp = tempfile::NamedTempFile::new_in(root.path())
            .unwrap()
            .into_temp_path();
        fs::write(&tmp, b"new export").unwrap();
        let token = Cancellation::default();
        assert!(commit_export(tmp, &target, &token).is_err());
        assert_eq!(fs::read(&target).unwrap(), b"foreign-PLY-sentinel");
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);
    }

    #[test]
    fn seed_uses_knn_local_scales_and_preserves_symmetry_break() {
        use pensieve_reconstruction::{
            Calibration, Camera as Sensor, CameraId, Frame, Image, ImageId, Manifest, Observation,
            PointId, Raster, Reconstruction, Scale, ScalePolicy, Source as ReconstructionSource,
            SparsePoint, VERSION, WorldFrame, WorldToCamera,
        };

        let dir = tempfile::tempdir().unwrap();
        let side = 16u32;
        for name in ["0.png", "1.png"] {
            image::RgbImage::new(side, side)
                .save(dir.path().join(name))
                .unwrap();
        }
        let mut points = Vec::new();
        let mut keypoints = Vec::new();
        let mut push_point = |xyz: [f64; 3], rgb: [u8; 3]| {
            let kp_idx = keypoints.len() as u32;
            keypoints.push([8.0, 8.0]);
            points.push(SparsePoint {
                id: PointId(u64::from(kp_idx) + 1),
                xyz,
                rgb,
                error_px: 0.1,
                observations: vec![
                    Observation {
                        image_id: ImageId(1),
                        keypoint_index: kp_idx,
                    },
                    Observation {
                        image_id: ImageId(2),
                        keypoint_index: kp_idx,
                    },
                ],
            });
        };
        // Dense cluster near origin (spacing 0.02)
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..2 {
                    push_point(
                        [ix as f64 * 0.02, iy as f64 * 0.02, 2.0 + iz as f64 * 0.02],
                        [200, 100, 50],
                    );
                }
            }
        }
        let dense_count = 8usize;
        // Sparse cluster shifted along +X (spacing 0.4)
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..2 {
                    push_point(
                        [
                            4.0 + ix as f64 * 0.4,
                            iy as f64 * 0.4,
                            2.0 + iz as f64 * 0.4,
                        ],
                        [50, 150, 220],
                    );
                }
            }
        }
        // Coincident duplicate of the first point must stay finite
        push_point([0.0, 0.0, 2.0], [200, 100, 50]);

        let manifest = Manifest {
            version: VERSION,
            source: ReconstructionSource::External("unit-test".into()),
            source_version: "1".into(),
            world_frame: WorldFrame::RightHandedXRightYDownZForward,
            scale: Scale::Unknown,
            cameras: vec![Sensor {
                id: CameraId(1),
                calibration: Calibration {
                    width: side,
                    height: side,
                    model: "PINHOLE".into(),
                    parameters: vec![20., 20., 8., 8.],
                },
            }],
            images: vec![
                Image {
                    id: ImageId(1),
                    original: Raster {
                        path: "0.png".into(),
                        width: side,
                        height: side,
                    },
                    mask: None,
                    keypoints: keypoints.clone(),
                },
                Image {
                    id: ImageId(2),
                    original: Raster {
                        path: "1.png".into(),
                        width: side,
                        height: side,
                    },
                    mask: None,
                    keypoints,
                },
            ],
            frames: vec![
                Frame {
                    image_id: ImageId(1),
                    camera_id: CameraId(1),
                    world_to_camera: WorldToCamera {
                        rotation_wxyz: [1., 0., 0., 0.],
                        translation: [0., 0., 0.],
                    },
                },
                Frame {
                    image_id: ImageId(2),
                    camera_id: CameraId(1),
                    world_to_camera: WorldToCamera {
                        rotation_wxyz: [1., 0., 0., 0.],
                        translation: [0.1, 0., 0.],
                    },
                },
            ],
            points,
        };
        let reconstruction =
            Reconstruction::new(manifest, dir.path(), ScalePolicy::AllowUnknown).unwrap();
        let fields = seed(&reconstruction);
        let n = reconstruction.manifest().points.len();
        assert_eq!(fields.positions.len(), 3 * n);
        assert_eq!(fields.log_scales.len(), 3 * n);
        assert_eq!(fields.rotations_wxyz.len(), 4 * n);
        assert_eq!(fields.opacity_logits.len(), n);
        let expected_sh_count = sh_coeffs_for_degree(DEFAULT_PHOTO_SH_DEGREE);
        assert_eq!(fields.sh_count, expected_sh_count);
        assert_eq!(fields.sh.len(), 3 * expected_sh_count * n);
        assert!(fields.log_scales.iter().all(|v| v.is_finite()));
        for i in 0..n {
            let point_sh = &fields.sh[i * 3 * expected_sh_count..(i + 1) * 3 * expected_sh_count];
            assert!(
                point_sh[3..].iter().all(|&v| v.to_bits() == 0),
                "expected zero-initialized higher-order SH bands for point {i}"
            );
        }

        for i in 0..n {
            let s0 = fields.log_scales[3 * i];
            let s1 = fields.log_scales[3 * i + 1];
            let s2 = fields.log_scales[3 * i + 2];
            assert!(((s0 - (s1 - 0.125)).abs()) < 1e-6);
            assert!(((s2 - (s1 + 0.125)).abs()) < 1e-6);
        }
        let dense_scale = fields.log_scales[1].exp();
        let sparse_scale = fields.log_scales[3 * dense_count + 1].exp();
        assert!(
            dense_scale * 5.0 < sparse_scale,
            "dense_scale={dense_scale} should be << sparse_scale={sparse_scale}"
        );
    }

    #[test]
    fn spatial_lr_scale_handles_rig_geometry_and_degenerate_inputs() {
        assert_eq!(spatial_lr_scale_from_centers(&[]), 1.0);
        assert_eq!(spatial_lr_scale_from_centers(&[[1.0, 2.0, 3.0]]), 1.0);
        // Tiny rig clamps safely to >= 1.0.
        assert_eq!(
            spatial_lr_scale_from_centers(&[[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]),
            1.0
        );
        // Symmetric camera rig of radius 5.0 -> 1.1 * 5.0 = 5.5.
        let scale = spatial_lr_scale_from_centers(&[
            [-5.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [0.0, -3.0, 0.0],
            [0.0, 3.0, 0.0],
        ]);
        assert!((scale - 5.5).abs() < 1e-12, "scale={scale}");
    }

    #[test]
    fn photo_training_schedule_decays_position_lr_exponentially() {
        let spatial_scale = 5.5;
        for max_steps in [1_u32, 1_000, 3_000, 7_000, 30_000] {
            let config = TrainingConfig {
                max_steps,
                ..Default::default()
            };
            let schedule = photo_training_schedule(config, spatial_scale);
            let expected_init =
                config.rates.position * PHOTO_POSITION_LR_SCALE_FACTOR * spatial_scale;
            assert!((schedule.initial.position - expected_init).abs() <= 1e-15);
            assert_eq!(schedule.steps, max_steps);
            assert!(
                (schedule.position_end - expected_init * PHOTO_POSITION_DECAY_RATIO).abs() <= 1e-15
            );
            assert_eq!(
                schedule.position_rate_at(0).to_bits(),
                schedule.initial.position.to_bits()
            );
            assert_eq!(
                schedule.position_rate_at(max_steps).to_bits(),
                schedule.position_end.to_bits()
            );
            assert_eq!(
                schedule
                    .position_rate_at(max_steps.saturating_add(10))
                    .to_bits(),
                schedule.position_end.to_bits()
            );
            if max_steps > 1 {
                let mid = schedule.position_rate_at(max_steps / 2);
                let geom = (schedule.initial.position * schedule.position_end).sqrt();
                assert!((mid - geom).abs() <= 1e-15 * geom);
                let r0 = schedule.rates(0).unwrap();
                let r_last = schedule.rates(max_steps - 1).unwrap();
                assert!(r_last.position < r0.position);
                assert_eq!(r_last.rotation.to_bits(), config.rates.rotation.to_bits());
                assert_eq!(r_last.scale.to_bits(), config.rates.scale.to_bits());
                assert_eq!(r_last.color_dc.to_bits(), config.rates.color_dc.to_bits());
                let expected_color_rest =
                    (config.rates.color_dc / PHOTO_SH_REST_LR_DIVISOR).min(config.rates.color_rest);
                assert_eq!(r_last.color_rest.to_bits(), expected_color_rest.to_bits());
                assert_eq!(r_last.opacity.to_bits(), config.rates.opacity.to_bits());
            } else {
                assert_eq!(schedule.rates(0), Ok(schedule.initial));
            }
        }
    }

    #[test]
    fn quality_presets_schedule_and_checkpoint_roundtrip_consistency() {
        use pensieve_brush::active_sh_degree_for_step;

        assert_eq!(
            TrainingQualityPreset::ALL.map(TrainingQualityPreset::steps),
            [1_000, 3_000, 7_000]
        );
        let spatial_scale = 3.25;
        for preset in TrainingQualityPreset::ALL {
            let total = preset.steps();
            assert_eq!(TrainingQualityPreset::from_steps(total), Some(preset));
            let job = JobConfig {
                photos: PathBuf::from("/tmp/photos"),
                output_dir: PathBuf::from("/tmp/out"),
                steps: total,
                export_path: Some(PathBuf::from("model.ply")),
                sog_path: None,
                sog_version: None,
                cancel_file: None,
                max_frames: None,
            };
            let roundtrip: JobConfig =
                serde_json::from_slice(&serde_json::to_vec(&job).unwrap()).unwrap();
            assert_eq!(roundtrip, job);
            let cfg = roundtrip.validate().unwrap();
            assert_eq!(cfg.max_steps, total);

            // E3: position LR decay reaches exact final rate and survives
            // binary64 checkpoint round-trip bit-for-bit.
            let schedule = photo_training_schedule(cfg, spatial_scale);
            let resumed = Schedule {
                initial: pensieve_engine::LearningRates {
                    position: f64::from_bits(schedule.initial.position.to_bits()),
                    rotation: f64::from_bits(schedule.initial.rotation.to_bits()),
                    scale: f64::from_bits(schedule.initial.scale.to_bits()),
                    color_dc: f64::from_bits(schedule.initial.color_dc.to_bits()),
                    color_rest: f64::from_bits(schedule.initial.color_rest.to_bits()),
                    opacity: f64::from_bits(schedule.initial.opacity.to_bits()),
                },
                position_end: f64::from_bits(schedule.position_end.to_bits()),
                steps: schedule.steps,
            };
            assert_eq!(
                schedule.position_rate_at(total).to_bits(),
                schedule.position_end.to_bits()
            );
            for probe in [0, 1, total / 4, total / 2, (total * 3) / 4, total - 1] {
                let a = schedule.rates(probe).unwrap();
                let b = resumed.rates(probe).unwrap();
                assert_eq!(a.position.to_bits(), b.position.to_bits());
                assert_eq!(a.color_rest.to_bits(), b.color_rest.to_bits());
            }

            // E5: densify stops cleanly at 75% and opacity resets leave >= 500
            // recovery steps before `total`.
            let densify = DensificationConfig::for_total_steps(total);
            densify.validate().unwrap();
            assert_eq!(densify.refine_stop, (total * 3) / 4);
            let reset_steps: Vec<u32> = (1..=total)
                .filter(|&s| densify.should_reset_opacity(s))
                .collect();
            assert!(!reset_steps.is_empty(), "expected reset for {preset:?}");
            for &rs in &reset_steps {
                assert!(densify.should_refine(rs));
                assert!(
                    total - rs >= 500,
                    "reset at {rs} leaves < 500 recovery steps for total={total}"
                );
            }

            // E6: progressive SH 0->3 reaches full degree 3 well before finish.
            let sh_interval = sh_degree_interval_for_total_steps(total);
            assert_eq!(
                active_sh_degree_for_step(0, sh_interval, DEFAULT_PHOTO_SH_DEGREE),
                0
            );
            assert_eq!(
                active_sh_degree_for_step(total - 1, sh_interval, DEFAULT_PHOTO_SH_DEGREE),
                DEFAULT_PHOTO_SH_DEGREE
            );

            // A2: progressive coarse-to-fine resolution starts at 0.5x, steps up
            // through 0.75x, and completes full SH3 and >= 55% of steps at 1.0x.
            let prog_res = ProgressiveResolutionConfig::for_total_steps(total);
            prog_res.validate().unwrap();
            assert!(prog_res.enabled);
            assert_eq!(prog_res.scale_for_step(0), 0.5);
            assert_eq!(prog_res.scale_for_step(prog_res.coarse_end_step), 0.75);
            assert_eq!(prog_res.scale_for_step(prog_res.medium_end_step), 1.0);
            assert_eq!(prog_res.scale_for_step(total - 1), 1.0);
            assert!(prog_res.medium_end_step <= sh_interval * DEFAULT_PHOTO_SH_DEGREE);
        }
        assert_eq!(TrainingQualityPreset::from_steps(10_000), None);
        assert_eq!(TrainingQualityPreset::from_steps(30_000), None);
    }
}
