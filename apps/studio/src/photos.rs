//! Photo jobs share the application pipeline. The worker owns all GPU work
//! until its final immutable asset is ready for the scene manager.
use super::{AssetId, Handles, Studio, egui, egui_wgpu, preview, shell::TrainingTaskState};
use pensieve_application::{
    TrainingConfig,
    editing::EditScheduler,
    offline_eval::MetricResult,
    pipeline::{
        Control, DEFAULT_MAX_FRAMES, Error, InspectionSummary, JobConfig, LocalSolver, MAX_PHOTOS,
        MAX_VIDEO_FRAMES, MIN_PHOTOS, MIN_VIDEO_FRAMES, Observer, Pipeline, Report, Stage,
        is_video_path, read_config,
    },
};
use pensieve_core::Cancellation;
use pensieve_engine::checkpoint::{Contract, Snapshot};
use pensieve_project::checkpoint::LoadedCheckpoint;
use pensieve_scene::camera::ClipPlanes;
use pensieve_ui::training::{TelemetryCurve, TrainingImage, telemetry_curve};
use pensieve_viewport::{
    Navigation,
    live::{Completed, Latest, PreviewPolicy, PreviewQuality, Telemetry},
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    thread::{self, JoinHandle},
    time::Duration,
};

type Image = Arc<TrainingImage>;
const SIZE: [u32; 2] = [640, 360];

fn stage_label(stage: Stage, language: pensieve_ui::i18n::Language) -> String {
    let key = match stage {
        Stage::Config => "photos.stage.config",
        Stage::ExtractingFrames => "photos.stage.extracting",
        Stage::Preparing => "photos.stage.preparing",
        Stage::Solving => "photos.stage.solving",
        Stage::Inspecting => "photos.stage.inspecting",
        Stage::Training => "photos.stage.training",
        Stage::Paused => "photos.stage.paused",
        Stage::Evaluating => "photos.stage.evaluating",
        Stage::Exporting => "photos.stage.exporting",
        Stage::Finished => "photos.stage.finished",
    };
    pensieve_ui::i18n::text(key, language).unwrap().to_owned()
}

#[cfg(test)]
#[allow(dead_code)]
fn stage_label_english(stage: Stage) -> &'static str {
    match stage {
        Stage::Config => "Config",
        Stage::ExtractingFrames => "Extracting frames",
        Stage::Preparing => "Preparing",
        Stage::Solving => "Solving",
        Stage::Inspecting => "Inspecting",
        Stage::Training => "Training",
        Stage::Paused => "Paused",
        Stage::Evaluating => "Evaluating",
        Stage::Exporting => "Exporting",
        Stage::Finished => "Finished",
    }
}

pub(crate) fn default_video_output_dir(path: &Path) -> PathBuf {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("video");
    parent.join(format!("{stem}_pensieve"))
}

pub(crate) fn clamp_max_frames(value: u32) -> u32 {
    value.clamp(MIN_VIDEO_FRAMES, MAX_VIDEO_FRAMES)
}

pub(crate) fn parse_max_frames_draft(draft: &str, fallback: u32) -> u32 {
    match draft.trim().parse::<i64>() {
        Ok(value) => value.clamp(i64::from(MIN_VIDEO_FRAMES), i64::from(MAX_VIDEO_FRAMES)) as u32,
        Err(_) => clamp_max_frames(fallback),
    }
}

struct Mailbox {
    stage: Stage,
    control: Control,
    camera: Navigation,
    frames: Option<Latest<Image>>,
    curve: TelemetryCurve,
    inspection: Option<InspectionSummary>,
    inspection_confirmed: bool,
    viewport: [u32; 2],
    camera_changed_at: std::time::Instant,
    last_pool_request: Option<[u32; 2]>,
    last_pool_size: Option<[u32; 2]>,
    photo_edit_ready: bool,
    photo_budget_recovery: bool,
    photo_edit: Option<pensieve_application::editing::EditScheduler<(), (), ()>>,
    photo_checkpoint: Option<Snapshot>,
    photo_checkpoint_payload: Option<Vec<u8>>,
    photo_checkpoint_contract: Option<Contract>,
    photo_checkpoint_clip: Option<ClipPlanes>,
}
struct Preview {
    shared: Arc<Mutex<Mailbox>>,
    cancel: Cancellation,
    pool: preview::Pool,
    gpu: Arc<pensieve_gpu::Gpu>,
    owner: Handles,
}
impl Observer for Preview {
    fn stage(&mut self, stage: Stage) {
        self.shared.lock().unwrap().stage = stage
    }
    fn control(&self) -> Control {
        self.shared.lock().unwrap().control
    }
    fn camera(&self) -> Option<Navigation> {
        self.pool
            .has_free()
            .then(|| self.shared.lock().unwrap().camera)
    }
    fn preview_viewport(&self) -> [u32; 2] {
        self.shared.lock().unwrap().viewport
    }
    fn preview_interacting(&self) -> bool {
        self.shared.lock().unwrap().camera_changed_at.elapsed()
            < pensieve_viewport::live::FINE_RENDER_DELAY
    }
    fn preview_plan(&self, gpu: &pensieve_gpu::Gpu) -> PreviewPolicy {
        let mailbox = self.shared.lock().unwrap();
        let mut plan = preview::policy(
            gpu,
            mailbox.viewport,
            mailbox.camera_changed_at.elapsed() < pensieve_viewport::live::FINE_RENDER_DELAY,
        );
        if mailbox.last_pool_request == Some(plan.size)
            && let Some(actual) = mailbox.last_pool_size
            && actual != plan.size
        {
            plan.size = actual;
            plan.quality = PreviewQuality::Interactive;
            plan.downgraded = true;
        }
        plan
    }
    fn preview_with_plan(
        &mut self,
        trainer: &pensieve_brush::PhotoTrainer,
        session: u64,
        camera: Navigation,
        sample: Telemetry,
        plan: PreviewPolicy,
    ) -> Result<(), Error> {
        let actual = self.pool.ensure(&self.gpu, plan.size)?;
        {
            let mut mailbox = self.shared.lock().unwrap();
            mailbox.last_pool_request = Some(plan.size);
            mailbox.last_pool_size = Some(actual);
        }
        let slot = self.pool.free().ok_or("no free preview attachment")?;
        let request = self
            .shared
            .lock()
            .unwrap()
            .frames
            .get_or_insert_with(|| Latest::new(session))
            .begin(session, camera, sample)
            .ok_or("invalid preview version")?;
        let command = trainer.encode(&self.owner, &slot.image, &request)?;
        let hold = slot.clone();
        let index = self.owner.submit_tracked(vec![command], move || drop(hold));
        self.owner.wait(Some(index))?;
        self.shared
            .lock()
            .unwrap()
            .frames
            .as_mut()
            .unwrap()
            .finish(request, Ok(slot));
        Ok(())
    }
    fn step(&mut self, sample: Telemetry) {
        self.shared.lock().unwrap().curve.push(sample);
    }

    fn confirm_inspection(&mut self, summary: &InspectionSummary) -> bool {
        wait_for_inspection_confirmation(&self.shared, &self.cancel, summary)
    }

    fn photo_snapshot_locked(
        &mut self,
        config: TrainingConfig,
        snapshot: &Snapshot,
    ) -> Result<(), Error> {
        // Retain the production read-only checkpoint view at the same
        // boundary that owns the paused photo snapshot. The view owns no live
        // trainer lease, while its immutable point state remains available to
        // the Studio editor until the training boundary is resumed.
        let view = EditScheduler::<(), (), ()>::checkpoint_view_from_photo_snapshot(
            config, snapshot, None,
        )
        .map_err(|error| format!("photo checkpoint edit view: {error}"))?;
        let mut mailbox = self.shared.lock().unwrap();
        mailbox.photo_edit = Some(view);
        mailbox.photo_edit_ready = true;
        mailbox.photo_budget_recovery = false;
        mailbox.photo_checkpoint = Some(snapshot.clone());
        Ok(())
    }

    fn photo_checkpoint_locked(
        &mut self,
        config: TrainingConfig,
        snapshot: &Snapshot,
        payload: &[u8],
        contract: &Contract,
        clip: ClipPlanes,
    ) -> Result<(), Error> {
        self.photo_snapshot_locked(config, snapshot)?;
        let mut mailbox = self.shared.lock().unwrap();
        mailbox.photo_checkpoint_payload = Some(payload.to_vec());
        mailbox.photo_checkpoint_contract = Some(contract.clone());
        mailbox.photo_checkpoint_clip = Some(clip);
        Ok(())
    }

    fn photo_snapshot_budget_recovery(&mut self) {
        let mut mailbox = self.shared.lock().unwrap();
        mailbox.photo_edit = None;
        mailbox.photo_budget_recovery = true;
        mailbox.photo_edit_ready = false;
    }

    fn photo_snapshot_resumed(&mut self) {
        let mut mailbox = self.shared.lock().unwrap();
        mailbox.photo_edit = None;
        mailbox.photo_edit_ready = false;
        mailbox.photo_checkpoint = None;
    }
}

fn wait_for_inspection_confirmation(
    shared: &Arc<Mutex<Mailbox>>,
    cancel: &Cancellation,
    summary: &InspectionSummary,
) -> bool {
    {
        let mut mailbox = shared.lock().unwrap();
        if mailbox.control == Control::Stop {
            return false;
        }
        mailbox.inspection = Some(summary.clone());
        mailbox.inspection_confirmed = false;
    }
    loop {
        let mut mailbox = shared.lock().unwrap();
        if cancel.is_cancelled() || mailbox.control == Control::Stop {
            mailbox.inspection = None;
            return false;
        }
        if mailbox.inspection_confirmed {
            mailbox.inspection = None;
            return true;
        }
        drop(mailbox);
        std::thread::park_timeout(Duration::from_millis(50));
    }
}

struct Worker {
    cancel: Cancellation,
    shared: Arc<Mutex<Mailbox>>,
    gpu: Arc<pensieve_gpu::Gpu>,
    thread: Option<JoinHandle<Report>>,
}

impl Worker {
    fn start(studio: &mut Studio, config: JobConfig) -> Result<Self, Error> {
        // Validate before creating the worker or touching solver/output state.
        // This is the same JobConfig contract used by CLI run and batch.
        config.validate()?;
        let gpu = studio.viewer.share_gpu();
        let worker_gpu = gpu.clone();
        let initial_stage = if !config.photos.is_dir() && is_video_path(&config.photos) {
            Stage::ExtractingFrames
        } else {
            Stage::Preparing
        };
        let shared = Arc::new(Mutex::new(Mailbox {
            stage: initial_stage,
            control: Control::Run,
            camera: Default::default(),
            frames: None,
            curve: TelemetryCurve::default(),
            inspection: None,
            inspection_confirmed: false,
            viewport: SIZE,
            camera_changed_at: std::time::Instant::now(),
            last_pool_request: None,
            last_pool_size: None,
            photo_edit_ready: false,
            photo_budget_recovery: false,
            photo_edit: None,
            photo_checkpoint: None,
            photo_checkpoint_payload: None,
            photo_checkpoint_contract: None,
            photo_checkpoint_clip: None,
        }));
        let cancel = Cancellation::default();
        let mut preview = Preview {
            shared: shared.clone(),
            cancel: cancel.clone(),
            owner: studio.owner.clone(),
            pool: preview::Pool::new(&gpu, preview::policy(&gpu, SIZE, false).size)?,
            gpu: gpu.clone(),
        };
        let brush = studio.brush.clone();
        let asset = AssetId(studio.next);
        studio.next += 1;
        let token = cancel.clone();
        let thread = std::thread::Builder::new()
            .name("photo-training".into())
            .spawn(move || {
                Pipeline {
                    gpu: &gpu,
                    brush: &brush,
                    solver: &LocalSolver,
                }
                .run(&config, asset, &token, &mut preview)
            })?;
        Ok(Self {
            cancel,
            shared,
            gpu: worker_gpu,
            thread: Some(thread),
        })
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            let preserve_valid_step = {
                let mailbox = self.shared.lock().unwrap();
                matches!(mailbox.stage, Stage::Training | Stage::Paused)
                    && mailbox.control == Control::Stop
            };
            if !preserve_valid_step {
                self.cancel.cancel();
            }
            thread.thread().unpark();
            if let Ok(report) = thread.join()
                && let Some(version) = report.version
            {
                let _ = self.gpu.release_asset(version.asset);
            }
        }
    }
}

pub(super) struct Workspace {
    photos: String,
    output: String,
    auto_output: Option<String>,
    steps: u32,
    max_frames: u32,
    max_frames_override: Option<u32>,
    export: String,
    sog_export: String,
    sog_version: u32,
    cancel_file: Option<PathBuf>,
    error: Option<String>,
    worker: Option<Worker>,
    last_status: Option<pensieve_application::pipeline::Status>,
    shown: Option<Completed<Image>>,
    preflight_cache: Option<PhotoScan>,
    hide_requested: bool,
    photo_budget_dialog: bool,
    checkpoint_step: Option<u32>,
    safe_checkpoint_failed: bool,
    pub(super) controls: pensieve_ui::CameraControls,
}

#[derive(Clone, Debug)]
struct PhotoScan {
    path: PathBuf,
    modified: Option<std::time::SystemTime>,
    valid: usize,
    invalid: usize,
    aspect_mismatch: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WorkerPoll {
    Idle,
    Running,
    CompletedKeepOpen,
    CompletedClose,
}

impl Default for Workspace {
    fn default() -> Self {
        Self {
            photos: String::new(),
            output: String::new(),
            auto_output: None,
            steps: 1000,
            max_frames: DEFAULT_MAX_FRAMES,
            max_frames_override: None,
            export: "model.ply".into(),
            sog_export: String::new(),
            sog_version: 3,
            cancel_file: None,
            error: None,
            worker: None,
            last_status: None,
            shown: None,
            preflight_cache: None,
            hide_requested: false,
            photo_budget_dialog: false,
            checkpoint_step: None,
            safe_checkpoint_failed: false,
            controls: Default::default(),
        }
    }
}

impl Workspace {
    pub(super) fn mark_safe_checkpoint_failed(&mut self) {
        self.safe_checkpoint_failed = true;
    }

    pub(super) fn safe_checkpoint_failed(&self) -> bool {
        self.safe_checkpoint_failed
    }

    pub(super) fn safe_checkpoint_parts(&self) -> Option<(Snapshot, LoadedCheckpoint)> {
        let worker = self.worker.as_ref()?;
        let mailbox = worker.shared.lock().unwrap();
        let snapshot = mailbox.photo_checkpoint.clone()?;
        let checkpoint = LoadedCheckpoint {
            contract: mailbox.photo_checkpoint_contract.clone()?,
            clip: mailbox.photo_checkpoint_clip?,
            position: None,
            step: snapshot.manifest.step,
            bytes: mailbox.photo_checkpoint_payload.clone()?,
        };
        Some((snapshot, checkpoint))
    }

    pub(super) fn is_active(&self) -> bool {
        if self.safe_checkpoint_failed {
            return true;
        }
        self.worker.as_ref().is_some_and(|worker| {
            worker
                .thread
                .as_ref()
                .is_some_and(|thread| !thread.is_finished())
        })
    }

    /// Stop at a committed optimizer boundary before the application drops a
    /// live photo worker during close or project switch. The worker retains
    /// the immutable snapshot in its mailbox until this method observes it.
    pub(super) fn stop_for_exit(&mut self) -> Result<(), &'static str> {
        if self.safe_checkpoint_failed {
            return Err("safe photo checkpoint previously failed");
        }
        let Some(worker) = &mut self.worker else {
            return Ok(());
        };
        if worker
            .thread
            .as_ref()
            .is_none_or(|thread| thread.is_finished())
        {
            return Ok(());
        }
        worker.shared.lock().unwrap().control = Control::Stop;
        if let Some(thread) = &worker.thread {
            thread.thread().unpark();
        }
        while worker
            .thread
            .as_ref()
            .is_some_and(|thread| !thread.is_finished())
        {
            thread::park_timeout(Duration::from_millis(1));
        }
        let checkpoint = worker.shared.lock().unwrap().photo_checkpoint.clone();
        self.checkpoint_step = checkpoint.map(|snapshot| snapshot.manifest.step);
        if self.checkpoint_step.is_none() {
            self.safe_checkpoint_failed = true;
            return Err("safe photo checkpoint was not captured");
        }
        Ok(())
    }

    pub(super) fn poll_worker(&mut self, studio: &mut Studio, ctx: &egui::Context) -> WorkerPoll {
        let Some(worker) = &mut self.worker else {
            return WorkerPoll::Idle;
        };
        if !worker.thread.as_ref().is_some_and(|t| t.is_finished()) {
            ctx.request_repaint_after(Duration::from_millis(16));
            return WorkerPoll::Running;
        }
        let joined = worker.thread.take().unwrap().join();
        self.checkpoint_step = worker
            .shared
            .lock()
            .unwrap()
            .photo_checkpoint
            .as_ref()
            .map(|snapshot| snapshot.manifest.step);
        self.worker = None;
        self.shown = None;
        self.photo_budget_dialog = false;
        ctx.request_repaint();
        let Ok(report) = joined else {
            self.last_status = Some(pensieve_application::pipeline::Status::Failed);
            self.error = Some("training worker terminated".into());
            return WorkerPoll::CompletedKeepOpen;
        };
        self.apply_finished_report(report, Some(studio))
    }

    fn apply_finished_report(&mut self, report: Report, studio: Option<&mut Studio>) -> WorkerPoll {
        self.last_status = Some(report.status);
        if let Some(version) = report.version {
            if let Some(studio) = studio {
                let label = if self.is_video_input() {
                    format!("Video · step {}", report.step)
                } else {
                    format!("Photos · step {}", report.step)
                };
                if let Err(e) = studio.viewer.import(version, label) {
                    let _ = studio.viewer.gpu().release_asset(version.asset);
                    studio.error = Some(e.to_string());
                }
                studio.save_as = self
                    .config()
                    .destination()
                    .with_file_name(format!("step-{}.ply", report.step))
                    .display()
                    .to_string();
                studio.save_sog_as = self
                    .config()
                    .output_dir
                    .join(format!("step-{}.sog", report.step))
                    .display()
                    .to_string();
                studio.sog_version = self.sog_version;
                studio.export_status = None;
                studio.result = Some(report);
            }
            return WorkerPoll::CompletedClose;
        }
        self.error = Some(match report.reason.as_deref() {
            Some(reason) if !reason.trim().is_empty() => {
                format!("{:?} during {:?} — {reason}", report.status, report.stage)
            }
            _ => format!("{:?} during {:?}", report.status, report.stage),
        });
        WorkerPoll::CompletedKeepOpen
    }

    pub(super) fn task_state(&self) -> Option<TrainingTaskState> {
        if let Some(worker) = &self.worker {
            let mailbox = worker.shared.lock().unwrap();
            if worker.cancel.is_cancelled() {
                return Some(TrainingTaskState::Cancelled);
            }
            return Some(match mailbox.control {
                Control::Pause => TrainingTaskState::Paused,
                Control::Stop => TrainingTaskState::Stopped,
                Control::Run => TrainingTaskState::Running,
            });
        }
        self.last_status.map(|status| match status {
            pensieve_application::pipeline::Status::Succeeded => TrainingTaskState::Succeeded,
            pensieve_application::pipeline::Status::Stopped => TrainingTaskState::Stopped,
            pensieve_application::pipeline::Status::Cancelled => TrainingTaskState::Cancelled,
            pensieve_application::pipeline::Status::Failed => TrainingTaskState::Failed(
                self.error
                    .clone()
                    .filter(|reason| !reason.trim().is_empty())
                    .unwrap_or_else(|| "photo training failed".into()),
            ),
        })
    }

    fn is_video_input(&self) -> bool {
        let trimmed = self.photos.trim();
        !trimmed.is_empty() && is_video_path(Path::new(trimmed))
    }

    fn apply_max_frames(&mut self, value: u32) {
        self.max_frames = clamp_max_frames(value);
        self.max_frames_override = None;
    }

    fn sync_default_output(&mut self, default_dir: PathBuf) {
        if self.output.is_empty() || self.auto_output.as_deref() == Some(self.output.as_str()) {
            let formatted = default_dir.display().to_string();
            self.output = formatted.clone();
            self.auto_output = Some(formatted);
        }
    }

    fn sync_video_defaults(&mut self, path: &Path) {
        self.sync_default_output(default_video_output_dir(path));
        if self.export.is_empty() && self.sog_export.is_empty() {
            self.export = "model.ply".into();
        }
        self.max_frames = clamp_max_frames(self.max_frames);
    }

    pub(super) fn drop_path(&mut self, path: &Path) {
        self.error = None;
        self.preflight_cache = None;
        if path.is_dir() {
            self.photos = path.display().to_string();
            self.cancel_file = None;
            self.max_frames_override = None;
            self.sync_default_output(path.join("pensieve"));
        } else if is_video_path(path) {
            self.photos = path.display().to_string();
            self.cancel_file = None;
            self.max_frames_override = None;
            self.sync_video_defaults(path);
        } else if path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("json"))
        {
            match read_config(path).and_then(|v| Ok(serde_json::from_slice::<JobConfig>(&v)?)) {
                Ok(job) => {
                    self.photos = job.photos.display().to_string();
                    self.output = job.output_dir.display().to_string();
                    self.auto_output = None;
                    self.steps = job.steps;
                    self.max_frames_override = job.max_frames;
                    self.max_frames =
                        clamp_max_frames(job.max_frames.unwrap_or(DEFAULT_MAX_FRAMES));
                    self.export = job
                        .export_path
                        .map(|p| p.display().to_string())
                        .unwrap_or_default();
                    self.sog_export = job
                        .sog_path
                        .map(|p| p.display().to_string())
                        .unwrap_or_default();
                    self.sog_version = job.sog_version.unwrap_or(3);
                    self.cancel_file = job.cancel_file;
                }
                Err(e) => {
                    self.photos.clear();
                    self.cancel_file = None;
                    self.max_frames_override = None;
                    self.error = Some(e.to_string());
                }
            }
        } else {
            self.error = Some(super::unsupported_drop_message(path));
        }
    }

    fn resolve_output_dir(&self) -> PathBuf {
        self.resolve_output_dir_with_home(std::env::home_dir().as_deref())
    }

    fn resolve_output_dir_with_home(&self, home: Option<&Path>) -> PathBuf {
        let trimmed = self.output.trim();
        let output = Path::new(trimmed);
        if trimmed.is_empty() || output.is_absolute() {
            return output.to_path_buf();
        }
        let input = Path::new(self.photos.trim());
        let base = if input.is_absolute() {
            if input.is_dir() {
                Some(input.to_path_buf())
            } else if is_video_path(input) || input.is_file() {
                input
                    .parent()
                    .filter(|p| p.is_absolute())
                    .map(Path::to_path_buf)
            } else {
                Some(input.to_path_buf())
            }
        } else {
            None
        }
        .or_else(|| home.filter(|h| h.is_absolute()).map(Path::to_path_buf));
        match base {
            Some(base) => base.join(output),
            None => output.to_path_buf(),
        }
    }

    fn config(&self) -> JobConfig {
        let max_frames = if let Some(explicit) = self.max_frames_override {
            Some(explicit)
        } else if self.is_video_input() {
            Some(clamp_max_frames(self.max_frames))
        } else {
            None
        };
        JobConfig {
            photos: self.photos.trim().into(),
            output_dir: self.resolve_output_dir(),
            steps: self.steps,
            export_path: (!self.export.is_empty()).then(|| self.export.clone().into()),
            sog_path: (!self.sog_export.is_empty()).then(|| self.sog_export.clone().into()),
            sog_version: Some(self.sog_version),
            cancel_file: self.cancel_file.clone(),
            max_frames,
        }
    }

    pub(super) fn show(
        &mut self,
        ui: &mut egui::Ui,
        state: &egui_wgpu::RenderState,
        studio: &mut Studio,
    ) -> bool {
        if self.poll_worker(studio, ui.ctx()) == WorkerPoll::CompletedClose {
            return false;
        }
        let Some(worker) = &mut self.worker else {
            for file in ui.input_mut(|i| std::mem::take(&mut i.raw.dropped_files)) {
                self.drop_path(file.path())
            }
            ui.heading("Train from photos / video");
            let language = studio.preferences.language;
            ui.label(pensieve_ui::i18n::text("photos.drop_hint", language).unwrap());
            let mut photos_changed = false;
            ui.horizontal(|ui| {
                ui.label(pensieve_ui::i18n::text("photos.input", language).unwrap());
                photos_changed = ui
                    .add(egui::TextEdit::singleline(&mut self.photos).desired_width(f32::INFINITY))
                    .changed();
            });
            if photos_changed {
                self.preflight_cache = None;
                let trimmed = self.photos.trim().to_owned();
                let path = Path::new(&trimmed);
                if is_video_path(path) {
                    self.sync_video_defaults(path);
                }
            }
            for (label, field) in [
                (
                    pensieve_ui::i18n::text("photos.output_folder", language).unwrap(),
                    &mut self.output,
                ),
                (
                    pensieve_ui::i18n::text("photos.ply_path", language).unwrap(),
                    &mut self.export,
                ),
                (
                    pensieve_ui::i18n::text("photos.sog_path", language).unwrap(),
                    &mut self.sog_export,
                ),
            ] {
                ui.horizontal(|ui| {
                    ui.label(label);
                    ui.add(egui::TextEdit::singleline(field).desired_width(f32::INFINITY));
                });
            }
            if self.is_video_input() || self.max_frames_override.is_some() {
                ui.horizontal(|ui| {
                    ui.label(pensieve_ui::i18n::text("photos.max_frames", language).unwrap());
                    let current = clamp_max_frames(self.max_frames);
                    let mut draft = current;
                    let response = ui
                        .add(
                            egui::DragValue::new(&mut draft)
                                .range(MIN_VIDEO_FRAMES..=MAX_VIDEO_FRAMES)
                                .clamp_existing_to_range(true)
                                .custom_parser(|text| {
                                    Some(f64::from(parse_max_frames_draft(text, current)))
                                })
                                .speed(0.5),
                        )
                        .on_hover_text(
                            pensieve_ui::i18n::text("photos.max_frames_hint", language).unwrap(),
                        );
                    if response.changed() {
                        self.apply_max_frames(draft);
                    }
                });
            }
            ui.horizontal(|ui| {
                ui.label(pensieve_ui::i18n::text("photos.steps", language).unwrap());
                ui.add(egui::DragValue::new(&mut self.steps));
            });
            ui.horizontal(|ui| {
                ui.label(pensieve_ui::i18n::text("photos.steps_presets", language).unwrap());
                for steps in [1_000, 10_000, 30_000] {
                    if ui.button(steps.to_string()).clicked() {
                        self.steps = steps;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("SOG version");
                let supported = (2..=3).contains(&self.sog_version);
                let mut version = egui::DragValue::new(&mut self.sog_version);
                if supported {
                    version = version.range(2..=3);
                }
                ui.add(version);
            });
            ui.label(pensieve_ui::i18n::text("photos.path_hint", language).unwrap());
            if let Some(path) = &self.cancel_file {
                ui.label(format!("Cancel file {}", path.display()));
            }
            let mut close = false;
            ui.horizontal(|ui| {
                let preflight = self.preflight_reason();
                let solve = ui
                    .add_enabled(
                        preflight.is_none(),
                        egui::Button::new(
                            pensieve_ui::i18n::text("photos.solve", language).unwrap(),
                        ),
                    )
                    .on_disabled_hover_text(preflight.as_deref().unwrap_or(""));
                if solve.clicked() {
                    self.error = None;
                    self.controls.reset_view();
                    match Worker::start(studio, self.config()) {
                        Ok(worker) => self.worker = Some(worker),
                        Err(e) => self.error = Some(e.to_string()),
                    }
                    ui.ctx().request_repaint();
                }
                close = ui
                    .button(pensieve_ui::i18n::text("photos.close", language).unwrap())
                    .clicked();
            });
            if let Some(e) = &self.error {
                ui.colored_label(ui.visuals().error_fg_color, e);
            }
            return !close;
        };
        let mut mailbox = worker.shared.lock().unwrap();
        let recovery_closed = self.photo_budget_dialog
            && studio
                .budget_recovery
                .as_ref()
                .is_none_or(|recovery| !recovery.visible);
        if recovery_closed {
            self.photo_budget_dialog = false;
            mailbox.photo_budget_recovery = false;
            if mailbox.control == Control::Pause {
                // DLG-07 Retry and Dismiss both return the original paused
                // session. With no locked snapshot, Pipeline resumes it
                // directly and never retries snapshot admission in a loop.
                mailbox.control = Control::Run;
            }
            if let Some(thread) = &worker.thread {
                thread.thread().unpark();
            }
        }
        let budget_recovery = mailbox.photo_budget_recovery && !self.photo_budget_dialog;
        if budget_recovery {
            self.photo_budget_dialog = true;
            mailbox.photo_budget_recovery = false;
            studio.photo_budget_recovery();
        }
        let mut stop_and_close = false;
        let language = studio.preferences.language;
        if let Some(summary) = &mailbox.inspection {
            ui.separator();
            ui.label(pensieve_ui::i18n::text("photos.inspection_ready", language).unwrap());
            ui.label(format!(
                "{}/{} views · {:.0}%",
                summary.registered_views,
                summary.views,
                summary.registration_rate * 100.
            ));
            if let Some(warning) = &summary.warning {
                ui.colored_label(ui.visuals().warn_fg_color, warning);
            }
            let confirm = ui
                .add_enabled(
                    !worker.cancel.is_cancelled(),
                    egui::Button::new(
                        pensieve_ui::i18n::text("photos.confirm_inspection", language).unwrap(),
                    ),
                )
                .on_disabled_hover_text(
                    pensieve_ui::i18n::text("photos.confirm_disabled", language).unwrap(),
                );
            if confirm.clicked() {
                mailbox.inspection_confirmed = true;
                worker.thread.as_ref().unwrap().thread().unpark();
            }
        }
        if let Some(frame) = mailbox.frames.as_mut().and_then(Latest::take) {
            self.shown = Some(frame);
        }
        ui.horizontal_wrapped(|ui| {
            ui.heading(stage_label(mailbox.stage, language));
            if mailbox.photo_edit_ready {
                ui.label(pensieve_ui::i18n::text("photos.locked_edit_ready", language).unwrap());
            }
            if matches!(mailbox.stage, Stage::Training | Stage::Paused)
                && mailbox.control != Control::Stop
            {
                let paused = mailbox.control == Control::Pause;
                let label = pensieve_ui::i18n::text(
                    if paused {
                        "photos.resume"
                    } else {
                        "photos.pause"
                    },
                    language,
                )
                .unwrap();
                if ui.button(label).clicked() {
                    mailbox.control = if paused { Control::Run } else { Control::Pause }
                }
                if ui
                    .button(pensieve_ui::i18n::text("photos.stop", language).unwrap())
                    .clicked()
                {
                    mailbox.control = Control::Stop;
                }
            }
            let cancel = ui
                .add_enabled(
                    !worker.cancel.is_cancelled(),
                    egui::Button::new(pensieve_ui::i18n::text("photos.cancel", language).unwrap()),
                )
                .on_disabled_hover_text(
                    pensieve_ui::i18n::text("photos.cancel_requested", language).unwrap(),
                );
            if cancel.clicked() {
                worker.cancel.cancel();
                if let Some(thread) = &worker.thread {
                    thread.thread().unpark();
                }
            }
            if worker.cancel.is_cancelled() {
                ui.label(pensieve_ui::i18n::text("photos.cancelling", language).unwrap());
            }
        });
        let locked_edit = mailbox.photo_edit.as_mut().and_then(|view| {
            let frame = view.preview().ok()?;
            let points = view.points().ok()?.parameters().len();
            Some((frame, points))
        });
        if let Some((frame, points)) = locked_edit {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    pensieve_ui::i18n::format(
                        "photos.locked_edit_step",
                        language,
                        &[("step", &frame.snapshot.training_step.to_string())],
                    )
                    .unwrap(),
                );
                ui.label(
                    pensieve_ui::i18n::format(
                        "photos.locked_edit_points",
                        language,
                        &[("count", &points.to_string())],
                    )
                    .unwrap(),
                );
                ui.add_enabled(
                    false,
                    egui::Button::new(
                        pensieve_ui::i18n::text("photos.locked_edit_inspect", language).unwrap(),
                    ),
                )
                .on_disabled_hover_text(
                    pensieve_ui::i18n::text("photos.locked_edit_inspect_disabled", language)
                        .unwrap(),
                );
            });
        }
        ui.horizontal(|ui| {
            if ui
                .button(pensieve_ui::i18n::text("photos.browse", language).unwrap())
                .clicked()
            {
                self.hide_requested = true;
            }
            if ui
                .button(pensieve_ui::i18n::text("photos.stop_close", language).unwrap())
                .clicked()
            {
                mailbox.control = Control::Stop;
                if let Some(thread) = &worker.thread {
                    thread.thread().unpark();
                }
                stop_and_close = true;
            }
        });
        if stop_and_close {
            drop(mailbox);
            return false;
        }
        if let Some(frame) = &self.shown {
            #[cfg(test)]
            {
                studio.sampled_training = Some(frame.request.clone());
            }
            let sample = frame.request.sample();
            ui.horizontal_wrapped(|ui| {
                ui.monospace(format!(
                    "{} {}",
                    pensieve_ui::i18n::text("training.step", language).unwrap(),
                    sample.step
                ));
                if let Some(loss) = sample.loss {
                    ui.monospace(format!(
                        "{} {:.6}",
                        pensieve_ui::i18n::text("training.loss", language).unwrap(),
                        loss
                    ));
                } else {
                    ui.weak(pensieve_ui::i18n::text("training.loss_missing", language).unwrap());
                }
                ui.monospace(format!(
                    "{} {:.2} s",
                    pensieve_ui::i18n::text("training.elapsed", language).unwrap(),
                    sample.elapsed.as_secs_f64()
                ));
            });
            telemetry_curve(ui, &mut mailbox.curve, language);
            let area = ui.available_rect_before_wrap();
            if area.is_positive() {
                let size = egui::vec2(SIZE[0] as f32, SIZE[1] as f32);
                let rect = egui::Rect::from_center_size(
                    area.center(),
                    size * (area.width() / size.x).min(area.height() / size.y),
                );
                let view = self.controls.update(ui.ctx(), rect);
                let viewport = [
                    rect.width().round().max(1.) as u32,
                    rect.height().round().max(1.) as u32,
                ];
                if mailbox.camera != view || mailbox.viewport != viewport {
                    mailbox.camera_changed_at = std::time::Instant::now();
                }
                mailbox.camera = view;
                mailbox.viewport = viewport;
                drop(mailbox);
                let image = frame.image.texture(state);
                ui.painter().image(
                    image,
                    rect,
                    egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
                    egui::Color32::WHITE,
                );
                ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                    rect,
                    super::Completion {
                        owner: studio.owner.clone(),
                        completed: studio.completed.clone(),
                        image,
                        lease: Some(frame.image.clone()),
                    },
                ));
            }
        }
        true
    }

    pub(super) fn take_hide_requested(&mut self) -> bool {
        std::mem::take(&mut self.hide_requested)
    }

    fn preflight_reason(&mut self) -> Option<String> {
        self.preflight_reason_with_home(std::env::home_dir().as_deref())
    }

    fn preflight_reason_with_home(&mut self, home: Option<&Path>) -> Option<String> {
        let path = Path::new(self.photos.trim());
        let bilingual = |key: &str| {
            format!(
                "{} / {}",
                pensieve_ui::i18n::text(key, pensieve_ui::i18n::Language::Zh).unwrap_or(key),
                pensieve_ui::i18n::text(key, pensieve_ui::i18n::Language::En).unwrap_or(key)
            )
        };
        let bilingual_format = |key: &str, values: &[(&str, String)]| {
            let values = values
                .iter()
                .map(|(name, value)| (*name, value.as_str()))
                .collect::<Vec<_>>();
            format!(
                "{} / {}",
                pensieve_ui::i18n::format(key, pensieve_ui::i18n::Language::Zh, &values)
                    .unwrap_or_else(|| key.into()),
                pensieve_ui::i18n::format(key, pensieve_ui::i18n::Language::En, &values)
                    .unwrap_or_else(|| key.into())
            )
        };
        if self.photos.trim().is_empty() {
            return Some(bilingual("photos.reason_missing_input"));
        }
        if self.output.trim().is_empty() {
            return Some(bilingual("photos.reason_output"));
        }
        if !self.resolve_output_dir_with_home(home).is_absolute() {
            return Some(bilingual("photos.reason_output_absolute"));
        }
        if self.steps == 0 {
            return Some(bilingual("photos.reason_steps"));
        }
        if !(2..=3).contains(&self.sog_version) {
            return Some(bilingual("photos.reason_sog_version"));
        }
        if let Some(max_frames) = self.max_frames_override
            && !(MIN_VIDEO_FRAMES..=MAX_VIDEO_FRAMES).contains(&max_frames)
        {
            return Some(bilingual("photos.reason_max_frames"));
        }
        if self.is_video_input()
            && !(MIN_VIDEO_FRAMES..=MAX_VIDEO_FRAMES).contains(&self.max_frames)
        {
            return Some(bilingual("photos.reason_max_frames"));
        }
        if path.is_dir() {
            let modified = fs::metadata(path).ok().and_then(|m| m.modified().ok());
            let scan = if self
                .preflight_cache
                .as_ref()
                .is_some_and(|cached| cached.path == path && cached.modified == modified)
            {
                self.preflight_cache.as_ref().unwrap().clone()
            } else {
                let mut valid = 0;
                let mut invalid = 0;
                let mut expected_grid = None;
                let mut aspect_mismatch = false;
                if let Ok(entries) = fs::read_dir(path) {
                    for entry in entries.flatten() {
                        let file = entry.path();
                        let is_photo = entry.file_type().is_ok_and(|kind| kind.is_file())
                            && file
                                .extension()
                                .and_then(|s| s.to_str())
                                .is_some_and(|ext| {
                                    matches!(
                                        ext.to_ascii_lowercase().as_str(),
                                        "jpeg" | "jpg" | "png" | "tif" | "tiff"
                                    )
                                });
                        if !is_photo {
                            continue;
                        }
                        if fs::metadata(&file).is_ok_and(|m| m.len() > 0)
                            && let Ok((mut img, orientation)) = pensieve_io::media::decode(&file)
                        {
                            img.apply_orientation(orientation);
                            let (w, h) = (img.width(), img.height());
                            let side = |v: u32| {
                                ((v as f64 * 24. / w.max(h) as f64).round() as u32).max(1) * 16
                            };
                            let grid = (side(w), side(h));
                            let expected = *expected_grid.get_or_insert(grid);
                            if expected != grid {
                                aspect_mismatch = true;
                            }
                            valid += 1;
                        } else {
                            invalid += 1;
                        }
                    }
                }
                let scan = PhotoScan {
                    path: path.to_owned(),
                    modified,
                    valid,
                    invalid,
                    aspect_mismatch,
                };
                self.preflight_cache = Some(scan.clone());
                scan
            };
            if scan.invalid > 0 {
                return Some(bilingual_format(
                    "photos.reason_invalid_images",
                    &[("count", scan.invalid.to_string())],
                ));
            }
            if scan.valid < MIN_PHOTOS {
                return Some(bilingual_format(
                    "photos.reason_min_images",
                    &[
                        ("min", MIN_PHOTOS.to_string()),
                        ("count", scan.valid.to_string()),
                    ],
                ));
            }
            if scan.valid > MAX_PHOTOS {
                return Some(bilingual_format(
                    "photos.reason_max_images",
                    &[
                        ("max", MAX_PHOTOS.to_string()),
                        ("count", scan.valid.to_string()),
                    ],
                ));
            }
            if scan.aspect_mismatch {
                return Some(bilingual("photos.reason_aspect_ratio"));
            }
        } else if !is_video_path(path) {
            return Some(bilingual("photos.reason_input"));
        }
        if let Err(reason) = pensieve_application::pipeline::loopmap_preflight() {
            return Some(reason);
        }
        None
    }
}

pub(super) fn summary(ui: &mut egui::Ui, studio: &mut Studio) -> bool {
    let Some(report) = &studio.result else {
        return false;
    };
    let Some(version) = report.version else {
        return false;
    };
    let mut dismiss = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(
            pensieve_ui::i18n::format(
                "export.step",
                studio.preferences.language,
                &[("step", &report.step.to_string())],
            )
            .unwrap(),
        );
        if let Some(summary) = &report.evaluation {
            ui.label(
                pensieve_ui::i18n::format(
                    "evaluation.step",
                    studio.preferences.language,
                    &[("step", &summary.step.to_string())],
                )
                .unwrap(),
            );
            let mut evaluation_failed = false;
            let has_view_metrics = !summary.per_view.is_empty();
            for (name, metric) in &summary.metrics {
                match metric {
                    MetricResult::Available { value } => {
                        ui.monospace(format!("{name} {:.4}", value.as_f64()));
                    }
                    MetricResult::Unavailable { reason } => {
                        evaluation_failed = true;
                        if !has_view_metrics {
                            ui.colored_label(
                                ui.visuals().error_fg_color,
                                pensieve_ui::i18n::format(
                                    "evaluation.metric_missing",
                                    studio.preferences.language,
                                    &[("metric", name), ("reason", reason)],
                                )
                                .unwrap(),
                            );
                        }
                    }
                }
            }
            for view in &summary.per_view {
                let view_step = pensieve_ui::i18n::format(
                    "evaluation.view_step",
                    studio.preferences.language,
                    &[
                        ("view", &view.id.to_string()),
                        ("step", &view.step.to_string()),
                    ],
                )
                .unwrap();
                if let Some(metric) = &view.psnr {
                    match metric {
                        MetricResult::Available { value } => {
                            ui.monospace(format!("{view_step} · PSNR {:.4}", value.as_f64()));
                        }
                        MetricResult::Unavailable { reason } => {
                            evaluation_failed = true;
                            ui.colored_label(
                                ui.visuals().error_fg_color,
                                pensieve_ui::i18n::format(
                                    "evaluation.view_metric_missing",
                                    studio.preferences.language,
                                    &[
                                        ("view_step", &view_step),
                                        ("metric", "PSNR"),
                                        ("reason", reason),
                                    ],
                                )
                                .unwrap(),
                            );
                        }
                    }
                } else {
                    evaluation_failed = true;
                    ui.colored_label(
                        ui.visuals().error_fg_color,
                        pensieve_ui::i18n::format(
                            "evaluation.metric_not_reported",
                            studio.preferences.language,
                            &[("view_step", &view_step), ("metric", "PSNR")],
                        )
                        .unwrap(),
                    );
                }
            }
            if evaluation_failed {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    pensieve_ui::i18n::text("evaluation.failed", studio.preferences.language)
                        .unwrap(),
                );
            }
            for (name, status) in &summary.licenses {
                if !status.available {
                    ui.label(format!("{name} unavailable · unverified weights"))
                        .on_hover_text(&status.reason);
                }
            }
        }
        dismiss = ui.small_button(studio.tr("export.dismiss")).clicked();
    });
    if let Some(path) = &report.export {
        ui.add(
            egui::Label::new(
                pensieve_ui::i18n::format(
                    "export.exported",
                    studio.preferences.language,
                    &[("path", &path.display().to_string())],
                )
                .unwrap(),
            )
            .truncate(),
        )
        .on_hover_text(path.display().to_string());
    }
    if let Some(error) = &report.reason {
        ui.colored_label(ui.visuals().error_fg_color, error);
    }
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                !studio.export_active(),
                egui::Button::new(studio.tr("menu.export_ply")),
            )
            .on_disabled_hover_text(studio.tr("export.busy_hint"))
            .clicked()
        {
            studio.direct_export(version, true, ui.ctx());
        }
        ui.add(egui::TextEdit::singleline(&mut studio.save_as).desired_width(240.));
    });
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                !studio.export_active(),
                egui::Button::new(studio.tr("menu.export_sog")),
            )
            .on_disabled_hover_text(studio.tr("export.busy_hint"))
            .clicked()
        {
            studio.direct_export(version, false, ui.ctx());
        }
        ui.label(studio.tr("export.version"));
        ui.add(egui::DragValue::new(&mut studio.sog_version).range(2..=3));
        ui.add(egui::TextEdit::singleline(&mut studio.save_sog_as).desired_width(240.));
    });
    if let Some(key) = studio.export_status {
        ui.label(studio.tr(key));
    }
    dismiss
}

#[cfg(test)]
mod tests {
    #[test]
    fn video_drop_populates_default_output_ply_and_max_frames() {
        use super::*;
        let mut ws = Workspace::default();
        ws.drop_path(Path::new("/tmp/clips/turntable.MOV"));
        assert_eq!(ws.photos, "/tmp/clips/turntable.MOV");
        assert_eq!(ws.output, "/tmp/clips/turntable_pensieve");
        assert_eq!(ws.export, "model.ply");
        assert_eq!(ws.max_frames, DEFAULT_MAX_FRAMES);
        assert!(ws.error.is_none());

        let cfg = ws.config();
        assert_eq!(cfg.max_frames, Some(DEFAULT_MAX_FRAMES));
        assert!(cfg.validate().is_ok());

        // Dropping another video while output was still auto-filled updates it cleanly.
        ws.drop_path(Path::new("/tmp/clips/orbit.mp4"));
        assert_eq!(ws.output, "/tmp/clips/orbit_pensieve");
        assert!(ws.error.is_none());

        // Dropping an unsupported file reports a clear error without panicking.
        ws.drop_path(Path::new("/tmp/clips/notes.txt"));
        assert!(
            ws.error
                .as_deref()
                .is_some_and(|e| e.contains("notes.txt") && e.contains(".mp4"))
        );
    }

    #[test]
    fn max_frames_draft_clamping_rejects_out_of_range_and_non_numeric_values() {
        use super::*;
        assert_eq!(clamp_max_frames(0), MIN_VIDEO_FRAMES);
        assert_eq!(clamp_max_frames(1), MIN_VIDEO_FRAMES);
        assert_eq!(clamp_max_frames(2), MIN_VIDEO_FRAMES);
        assert_eq!(clamp_max_frames(32), 32);
        assert_eq!(clamp_max_frames(64), 64);
        assert_eq!(clamp_max_frames(999), MAX_VIDEO_FRAMES);

        let mut ws = Workspace::default();
        ws.drop_path(Path::new("/tmp/clips/scene.mp4"));
        ws.apply_max_frames(parse_max_frames_draft("0", ws.max_frames));
        assert_eq!(ws.max_frames, MIN_VIDEO_FRAMES);
        ws.apply_max_frames(parse_max_frames_draft("-42", ws.max_frames));
        assert_eq!(ws.max_frames, MIN_VIDEO_FRAMES);
        ws.apply_max_frames(parse_max_frames_draft("99999", ws.max_frames));
        assert_eq!(ws.max_frames, MAX_VIDEO_FRAMES);
        ws.apply_max_frames(parse_max_frames_draft("not-a-number", ws.max_frames));
        assert_eq!(ws.max_frames, MAX_VIDEO_FRAMES);
        ws.apply_max_frames(parse_max_frames_draft("24", ws.max_frames));
        assert_eq!(ws.max_frames, 24);
        assert_eq!(ws.config().max_frames, Some(24));
        assert!(ws.config().validate().is_ok());
    }

    #[test]
    fn preflight_rejects_fewer_than_three_valid_images_with_bilingual_reason() {
        use super::*;
        let root = tempfile::tempdir().unwrap();
        let valid_png = [
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1,
            8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99, 248, 207,
            192, 240, 31, 0, 5, 0, 1, 255, 137, 153, 61, 29, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66,
            96, 130,
        ];
        for name in ["a.png", "b.png"] {
            std::fs::write(root.path().join(name), valid_png).unwrap();
        }
        let mut ws = Workspace {
            photos: root.path().display().to_string(),
            output: root.path().join("output").display().to_string(),
            ..Default::default()
        };
        let reason = ws.preflight_reason().unwrap();
        assert!(reason.contains("至少需要 3 张有效图片"));
        assert!(reason.contains("At least 3 valid images are required"));
    }

    #[test]
    fn preflight_rejects_empty_and_corrupt_image_files() {
        use super::*;
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("empty.png"), []).unwrap();
        std::fs::write(root.path().join("broken.png"), b"not a png").unwrap();
        let mut ws = Workspace {
            photos: root.path().display().to_string(),
            output: root.path().join("output").display().to_string(),
            ..Default::default()
        };
        let reason = ws.preflight_reason().unwrap();
        assert!(reason.contains("空文件或损坏图片"));
        assert!(reason.contains("empty or corrupt image file"));
    }

    #[test]
    fn preflight_rejects_invalid_loaded_video_limit_before_starting_worker() {
        use super::*;
        let mut ws = Workspace {
            photos: "/tmp/clips/scene.mp4".into(),
            output: "/tmp/clips/scene_pensieve".into(),
            max_frames_override: Some(MAX_VIDEO_FRAMES + 1),
            ..Default::default()
        };
        let reason = ws.preflight_reason().unwrap();
        assert!(reason.contains("视频帧上限必须在 3 到 64 之间"));
        assert!(reason.contains("The video frame limit must be between 3 and 64"));
    }

    #[test]
    fn step_presets_and_export_paths_are_reproducible() {
        use super::*;
        let mut ws = Workspace {
            photos: "/tmp/photos".into(),
            output: "/tmp/job-output".into(),
            ..Default::default()
        };
        for (steps, expected) in [(1_000, 1_000), (10_000, 10_000), (30_000, 30_000)] {
            ws.steps = steps;
            assert_eq!(ws.config().steps, expected);
        }
        ws.export = "nested/model.ply".into();
        ws.sog_export = "nested/model.sog".into();
        let config = ws.config();
        assert_eq!(
            config.destination(),
            std::path::PathBuf::from("/tmp/job-output/nested/model.ply")
        );
        assert_eq!(
            config.sog_destination(),
            Some("/tmp/job-output/nested/model.sog".into())
        );
    }

    #[test]
    fn stage_label_renders_extracting_frames_and_preserves_existing_labels() {
        use super::*;
        assert_eq!(
            stage_label_english(Stage::ExtractingFrames),
            "Extracting frames"
        );
        assert_eq!(stage_label_english(Stage::Paused), "Paused");
        assert_eq!(stage_label_english(Stage::Preparing), "Preparing");
    }

    #[test]
    fn confirm_inspection_with_stop_returns_without_waiting() {
        use super::*;
        let shared = Arc::new(Mutex::new(Mailbox {
            stage: Stage::Inspecting,
            control: Control::Stop,
            camera: Navigation::default(),
            frames: None,
            curve: TelemetryCurve::default(),
            inspection: None,
            inspection_confirmed: false,
            viewport: SIZE,
            camera_changed_at: std::time::Instant::now(),
            last_pool_request: None,
            last_pool_size: None,
            photo_edit_ready: false,
            photo_budget_recovery: false,
            photo_edit: None,
            photo_checkpoint: None,
            photo_checkpoint_payload: None,
            photo_checkpoint_contract: None,
            photo_checkpoint_clip: None,
        }));
        let cancel = Cancellation::default();
        let summary = InspectionSummary {
            views: 3,
            registered_views: 3,
            registration_rate: 1.,
            warning: None,
        };
        let (sender, receiver) = std::sync::mpsc::channel();
        let worker_shared = shared.clone();
        let worker_cancel = cancel.clone();
        std::thread::spawn(move || {
            sender
                .send(wait_for_inspection_confirmation(
                    &worker_shared,
                    &worker_cancel,
                    &summary,
                ))
                .unwrap();
        });
        assert!(!receiver.recv_timeout(Duration::from_millis(100)).unwrap());
        assert!(shared.lock().unwrap().inspection.is_none());
    }

    #[test]
    fn task_state_propagates_detailed_error_and_background_completion() {
        use super::*;
        use pensieve_application::pipeline::Status;

        let mut ws = Workspace {
            last_status: Some(Status::Failed),
            error: Some(
                "Failed during Training — camera conversion error: ViewPrecisionLoss".into(),
            ),
            ..Default::default()
        };
        assert!(matches!(
            ws.task_state(),
            Some(TrainingTaskState::Failed(msg))
                if msg == "Failed during Training — camera conversion error: ViewPrecisionLoss"
        ));

        ws.error = None;
        assert!(matches!(
            ws.task_state(),
            Some(TrainingTaskState::Failed(msg)) if msg == "photo training failed"
        ));

        // Background worker finishing while panel is hidden still updates last_status, error, and task_state.
        let mut bg = Workspace::default();
        let mut report = Report::failed("camera conversion error: ViewPrecisionLoss".into());
        report.stage = Stage::Training;
        assert_eq!(
            bg.apply_finished_report(report, None),
            WorkerPoll::CompletedKeepOpen
        );
        assert_eq!(bg.last_status, Some(Status::Failed));
        assert!(matches!(
            bg.task_state(),
            Some(TrainingTaskState::Failed(msg))
                if msg == "Failed during Training — camera conversion error: ViewPrecisionLoss"
        ));
    }

    #[test]
    fn preflight_rejects_mismatched_upright_aspect_ratio_with_bilingual_reason() {
        use super::*;

        fn solid_png(width: u32, height: u32) -> Vec<u8> {
            // Minimal uncompressed valid RGB PNG (exact dimensions) via pensieve_io or hand-crafted zlib?
            // Use valid 1-chunk stored deflate PNG generator.
            fn crc32(bytes: &[u8]) -> u32 {
                let mut crc = 0xffff_ffff_u32;
                for &b in bytes {
                    crc ^= u32::from(b);
                    for _ in 0..8 {
                        crc = if crc & 1 != 0 {
                            (crc >> 1) ^ 0xedb8_8320
                        } else {
                            crc >> 1
                        };
                    }
                }
                !crc
            }
            fn chunk(kind: &[u8; 4], data: &[u8], out: &mut Vec<u8>) {
                out.extend_from_slice(&(data.len() as u32).to_be_bytes());
                let start = out.len();
                out.extend_from_slice(kind);
                out.extend_from_slice(data);
                let crc = crc32(&out[start..]);
                out.extend_from_slice(&crc.to_be_bytes());
            }
            fn adler32(bytes: &[u8]) -> u32 {
                let (mut a, mut b) = (1u32, 0u32);
                for &byte in bytes {
                    a = (a + u32::from(byte)) % 65521;
                    b = (b + a) % 65521;
                }
                (b << 16) | a
            }
            let mut raw = Vec::with_capacity(height as usize * (1 + width as usize * 3));
            for _ in 0..height {
                raw.push(0);
                raw.resize(raw.len() + width as usize * 3, 128);
            }
            assert!(raw.len() <= u16::MAX as usize);
            let mut zlib = vec![0x78, 0x01, 0x01];
            let len = raw.len() as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(&raw);
            zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

            let mut ihdr = Vec::with_capacity(13);
            ihdr.extend_from_slice(&width.to_be_bytes());
            ihdr.extend_from_slice(&height.to_be_bytes());
            ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

            let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
            chunk(b"IHDR", &ihdr, &mut png);
            chunk(b"IDAT", &zlib, &mut png);
            chunk(b"IEND", &[], &mut png);
            png
        }

        let root = tempfile::tempdir().unwrap();
        let landscape = solid_png(64, 48);
        let portrait = solid_png(48, 64);
        std::fs::write(root.path().join("a.png"), &landscape).unwrap();
        std::fs::write(root.path().join("b.png"), &landscape).unwrap();
        std::fs::write(root.path().join("c.png"), &portrait).unwrap();
        let mut ws = Workspace {
            photos: root.path().display().to_string(),
            output: root.path().join("output").display().to_string(),
            ..Default::default()
        };
        let reason = ws.preflight_reason().unwrap();
        assert!(reason.contains("照片旋转后的宽高比不一致"));
        assert!(reason.contains("inconsistent upright aspect ratios"));

        // Matching orientations clear the aspect-ratio preflight error.
        std::fs::write(root.path().join("c.png"), &landscape).unwrap();
        ws.preflight_cache = None;
        let after = ws.preflight_reason();
        assert!(
            after
                .as_deref()
                .is_none_or(|r| !r.contains("inconsistent upright aspect ratios"))
        );
    }

    #[test]
    fn relative_output_dir_resolves_against_input_or_home_and_rejects_unresolvable() {
        use super::*;

        let ws_dir = Workspace {
            photos: "/tmp/my_photos".into(),
            output: "out_run".into(),
            ..Default::default()
        };
        assert_eq!(
            ws_dir.resolve_output_dir_with_home(None),
            PathBuf::from("/tmp/my_photos/out_run")
        );
        assert_eq!(
            ws_dir.config().output_dir,
            PathBuf::from("/tmp/my_photos/out_run")
        );

        let ws_video = Workspace {
            photos: "/tmp/clips/orbit.mp4".into(),
            output: "out_video".into(),
            ..Default::default()
        };
        assert_eq!(
            ws_video.resolve_output_dir_with_home(None),
            PathBuf::from("/tmp/clips/out_video")
        );

        let mut ws_rel = Workspace {
            photos: "relative/photos".into(),
            output: "out_rel".into(),
            ..Default::default()
        };
        assert_eq!(
            ws_rel.resolve_output_dir_with_home(Some(Path::new("/Users/tester"))),
            PathBuf::from("/Users/tester/out_rel")
        );
        let reason = ws_rel.preflight_reason_with_home(None).unwrap();
        assert!(reason.contains("输出目录必须是绝对路径"));
        assert!(reason.contains("Output folder must resolve to an absolute path"));
    }
}
