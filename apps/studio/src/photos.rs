//! Photo jobs share the application pipeline. The worker owns all GPU work
//! until its final immutable asset is ready for the scene manager.
use super::{AssetId, Handles, Studio, egui, egui_wgpu};
use pensieve_application::{
    offline_eval::MetricResult,
    pipeline::{
        Control, Error, JobConfig, LocalSolver, Observer, Pipeline, Report, Stage, read_config,
    },
};
use pensieve_core::Cancellation;
use pensieve_ui::training::TrainingImage;
use pensieve_viewport::{
    NativeImage, Navigation,
    live::{Completed, Latest, Telemetry},
};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    thread::JoinHandle,
    time::Duration,
};

type Image = Arc<TrainingImage>;
const SIZE: [u32; 2] = [640, 360];

struct Mailbox {
    stage: Stage,
    control: Control,
    camera: Navigation,
    frames: Option<Latest<Image>>,
}
struct Preview {
    shared: Arc<Mutex<Mailbox>>,
    pool: [Image; 3],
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
            .iter()
            .any(|p| Arc::strong_count(p) == 1)
            .then(|| self.shared.lock().unwrap().camera)
    }
    fn preview(
        &mut self,
        trainer: &pensieve_brush::PhotoTrainer,
        session: u64,
        camera: Navigation,
        sample: Telemetry,
    ) -> Result<(), Error> {
        let slot = self
            .pool
            .iter()
            .find(|p| Arc::strong_count(p) == 1)
            .ok_or("no free preview attachment")?
            .clone();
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
    fn step(&mut self, _: Telemetry) {}
}

struct Worker {
    cancel: Cancellation,
    shared: Arc<Mutex<Mailbox>>,
    thread: Option<JoinHandle<Report>>,
}

impl Worker {
    fn start(studio: &mut Studio, config: JobConfig) -> Result<Self, Error> {
        // Validate before creating the worker or touching solver/output state.
        // This is the same JobConfig contract used by CLI run and batch.
        config.validate()?;
        let gpu = studio.viewer.share_gpu();
        let slot =
            || NativeImage::new(&gpu, SIZE[0], SIZE[1]).map(|i| Arc::new(TrainingImage::new(i)));
        let shared = Arc::new(Mutex::new(Mailbox {
            stage: Stage::Preparing,
            control: Control::Run,
            camera: Default::default(),
            frames: None,
        }));
        let mut preview = Preview {
            shared: shared.clone(),
            owner: studio.owner.clone(),
            pool: [slot()?, slot()?, slot()?],
        };
        let brush = studio.brush.clone();
        let asset = AssetId(studio.next);
        studio.next += 1;
        let cancel = Cancellation::default();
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
            thread: Some(thread),
        })
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            self.cancel.cancel();
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

pub(super) struct Workspace {
    photos: String,
    output: String,
    steps: u32,
    export: String,
    sog_export: String,
    sog_version: u32,
    cancel_file: Option<PathBuf>,
    error: Option<String>,
    worker: Option<Worker>,
    shown: Option<Completed<Image>>,
    pub(super) controls: pensieve_ui::CameraControls,
}

impl Default for Workspace {
    fn default() -> Self {
        Self {
            photos: String::new(),
            output: String::new(),
            steps: 1000,
            export: "model.ply".into(),
            sog_export: String::new(),
            sog_version: 3,
            cancel_file: None,
            error: None,
            worker: None,
            shown: None,
            controls: Default::default(),
        }
    }
}

impl Workspace {
    pub(super) fn drop_path(&mut self, path: &Path) {
        self.error = None;
        if path.is_dir() {
            self.photos = path.display().to_string();
            self.cancel_file = None;
            if self.output.is_empty() {
                self.output = path.join("pensieve").display().to_string();
            }
        } else {
            match read_config(path).and_then(|v| Ok(serde_json::from_slice::<JobConfig>(&v)?)) {
                Ok(job) => {
                    self.photos = job.photos.display().to_string();
                    self.output = job.output_dir.display().to_string();
                    self.steps = job.steps;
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
                    self.error = Some(e.to_string());
                }
            }
        }
    }

    fn config(&self) -> JobConfig {
        JobConfig {
            photos: self.photos.clone().into(),
            output_dir: self.output.clone().into(),
            steps: self.steps,
            export_path: (!self.export.is_empty()).then(|| self.export.clone().into()),
            sog_path: (!self.sog_export.is_empty()).then(|| self.sog_export.clone().into()),
            sog_version: Some(self.sog_version),
            cancel_file: self.cancel_file.clone(),
        }
    }

    pub(super) fn show(
        &mut self,
        ui: &mut egui::Ui,
        state: &egui_wgpu::RenderState,
        studio: &mut Studio,
    ) -> bool {
        let Some(worker) = &mut self.worker else {
            for file in ui.input_mut(|i| std::mem::take(&mut i.raw.dropped_files)) {
                self.drop_path(file.path())
            }
            ui.heading("Train from photos");
            ui.label("Drop a photo folder or job.json");
            for (label, field) in [
                ("Photos", &mut self.photos),
                ("Output folder", &mut self.output),
                ("PLY path", &mut self.export),
                ("SOG path", &mut self.sog_export),
            ] {
                ui.horizontal(|ui| {
                    ui.label(label);
                    ui.add(egui::TextEdit::singleline(field).desired_width(f32::INFINITY));
                });
            }
            ui.horizontal(|ui| {
                ui.label("Steps");
                ui.add(egui::DragValue::new(&mut self.steps));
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
            ui.label("Relative export paths use the output folder. Existing files are preserved.");
            if let Some(path) = &self.cancel_file {
                ui.label(format!("Cancel file {}", path.display()));
            }
            let mut close = false;
            ui.horizontal(|ui| {
                if ui.button("Solve and train").clicked() {
                    self.error = None;
                    self.controls.reset_view();
                    match Worker::start(studio, self.config()) {
                        Ok(worker) => self.worker = Some(worker),
                        Err(e) => self.error = Some(e.to_string()),
                    }
                    ui.ctx().request_repaint();
                }
                close = ui.button("Close").clicked();
            });
            if let Some(e) = &self.error {
                ui.colored_label(ui.visuals().error_fg_color, e);
            }
            return !close;
        };
        ui.ctx().request_repaint_after(Duration::from_millis(16));
        if worker.thread.as_ref().unwrap().is_finished() {
            let report = worker
                .thread
                .take()
                .unwrap()
                .join()
                .unwrap_or_else(|_| Report::failed("training worker terminated".into()));
            self.worker = None;
            self.shown = None;
            ui.ctx().request_repaint();
            if let Some(version) = report.version {
                if let Err(e) = studio
                    .viewer
                    .import(version, format!("Photos · step {}", report.step))
                {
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
                return false;
            }
            self.error = Some(format!(
                "{:?} during {:?} — {}",
                report.status,
                report.stage,
                report.reason.unwrap_or_default()
            ));
            return true;
        }
        let mut mailbox = worker.shared.lock().unwrap();
        if let Some(frame) = mailbox.frames.as_mut().and_then(Latest::take) {
            self.shown = Some(frame);
        }
        ui.horizontal_wrapped(|ui| {
            ui.heading(format!("{:?}", mailbox.stage));
            if matches!(mailbox.stage, Stage::Training | Stage::Paused)
                && mailbox.control != Control::Stop
            {
                let paused = mailbox.control == Control::Pause;
                if ui.button(if paused { "Resume" } else { "Pause" }).clicked() {
                    mailbox.control = if paused { Control::Run } else { Control::Pause }
                }
                if ui.button("Stop").clicked() {
                    mailbox.control = Control::Stop;
                }
            }
            if ui.button("Cancel").clicked() {
                worker.cancel.cancel();
            }
            if worker.cancel.is_cancelled() {
                ui.label("Cancelling…");
            }
        });
        if let Some(frame) = &self.shown {
            #[cfg(test)]
            {
                studio.sampled_training = Some(frame.request.clone());
            }
            let sample = frame.request.sample();
            ui.horizontal_wrapped(|ui| {
                ui.monospace(format!("Step {}", sample.step));
                ui.monospace(format!("Loss {:.6}", sample.loss.unwrap()));
                ui.monospace(format!("Elapsed {:.2} s", sample.elapsed.as_secs_f64()));
            });
            let area = ui.available_rect_before_wrap();
            if area.is_positive() {
                let size = egui::vec2(SIZE[0] as f32, SIZE[1] as f32);
                let rect = egui::Rect::from_center_size(
                    area.center(),
                    size * (area.width() / size.x).min(area.height() / size.y),
                );
                mailbox.camera = self.controls.update(ui.ctx(), rect);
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
        ui.label(format!("{:?} · Step {}", report.status, report.step));
        if let Some(summary) = &report.evaluation {
            for (name, metric) in &summary.metrics {
                if let MetricResult::Available { value } = metric {
                    ui.monospace(format!("{name} {:.4}", value.as_f64()));
                }
            }
            for (name, status) in &summary.licenses {
                if !status.available {
                    ui.label(format!("{name} unavailable · unverified weights"))
                        .on_hover_text(&status.reason);
                }
            }
        }
        dismiss = ui.small_button("Dismiss").clicked();
    });
    if let Some(path) = &report.export {
        ui.add(egui::Label::new(format!("Exported {}", path.display())).truncate())
            .on_hover_text(path.display().to_string());
    }
    if let Some(error) = &report.reason {
        ui.colored_label(ui.visuals().error_fg_color, error);
    }
    ui.horizontal_wrapped(|ui| {
        if ui.button("Export PLY").clicked() {
            let path = Path::new(&studio.save_as);
            studio.export_status = Some(
                match pensieve_application::pipeline::export_model(
                    studio.viewer.gpu(),
                    &studio.brush,
                    version,
                    path,
                    &Cancellation::default(),
                ) {
                    Ok(()) => format!("Saved {}", path.display()),
                    Err(e) => format!("Export failed · {e}"),
                },
            );
        }
        ui.add(egui::TextEdit::singleline(&mut studio.save_as).desired_width(240.));
    });
    ui.horizontal_wrapped(|ui| {
        if ui.button("Export SOG").clicked() {
            let path = Path::new(&studio.save_sog_as);
            studio.export_status = Some(
                match pensieve_application::pipeline::export_model_version(
                    studio.viewer.gpu(),
                    &studio.brush,
                    version,
                    path,
                    Some(if studio.sog_version == 2 {
                        pensieve_io::sog::SogVersion::V2
                    } else {
                        pensieve_io::sog::SogVersion::V3
                    }),
                    &Cancellation::default(),
                ) {
                    Ok(()) => format!("Saved {}", path.display()),
                    Err(e) => format!("Export failed · {e}"),
                },
            );
        }
        ui.label("SOG version");
        let supported = (2..=3).contains(&studio.sog_version);
        let mut version = egui::DragValue::new(&mut studio.sog_version);
        if supported {
            version = version.range(2..=3);
        }
        ui.add(version);
        ui.add(egui::TextEdit::singleline(&mut studio.save_sog_as).desired_width(240.));
    });
    if let Some(text) = &studio.export_status {
        ui.add(egui::Label::new(text).truncate())
            .on_hover_text(text);
    }
    dismiss
}
