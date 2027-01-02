//! Studio's asynchronous training attachment. One worker runs GPU operations
//! serially. UI events only touch the mailbox, never wait on a training step.
use super::{BrushViewer, Gpu, Handles, egui, egui_wgpu, preview, shell::TrainingTaskState};
use pensieve_application::{
    RunState, SessionError, StepOutcome, TrainingConfig, TrainingFailure, TrainingSession,
    dataset::{Dataset, context::Inputs},
    scheduling::{Priority, ScheduledWork, TrainingScheduler, Work},
};
use pensieve_brush::BrushLoader;
use pensieve_engine::{ModelRevision, checkpoint::Cursor, retrain::Schedule};
use pensieve_project::Project;
use pensieve_project::checkpoint::LoadedCheckpoint;
use pensieve_scene::PointVersion;
use pensieve_ui::training::{Action, TelemetryCurve, TrainingImage, panel, telemetry_curve};
use pensieve_viewport::{
    Navigation,
    live::{Completed, Latest, PreviewPolicy, PreviewQuality, Request, Telemetry},
};
use std::{
    sync::{Arc, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

type Image = Arc<TrainingImage>;
type Ticket = Arc<ScheduledWork<Navigation>>;
type Error = Box<dyn std::error::Error + Send + Sync>;
const SIZE: [u32; 2] = [640, 360];

struct Run {
    // Asynchronous completion port. The optimizer itself stays thread-local.
    scheduler: TrainingScheduler<Navigation, ()>,
    active: Option<Ticket>,
    frames: Latest<Image>,
    sample: Option<Telemetry>,
    curve: Arc<Mutex<TelemetryCurve>>,
    camera: Navigation,
    rendered: Option<(Navigation, u32, [u32; 2], PreviewQuality)>,
    requested_plan: Option<PreviewPolicy>,
    camera_changed_at: Instant,
    viewport: [u32; 2],
    sequence: u64,
    error: Option<String>,
    closed: bool,
    resumed_checkpoint: Option<LoadedCheckpoint>,
    checkpoint: Option<(pensieve_engine::checkpoint::Snapshot, LoadedCheckpoint)>,
}

impl Run {
    fn start(config: TrainingConfig) -> Result<Self, SessionError> {
        let mut session = TrainingSession::new(config, ())?;
        session.start()?;
        let frames = Latest::new(session.session_id());
        Ok(Self {
            scheduler: TrainingScheduler::new(session),
            active: None,
            frames,
            sample: None,
            curve: Arc::new(Mutex::new(TelemetryCurve::default())),
            camera: Navigation::default(),
            rendered: None,
            requested_plan: None,
            camera_changed_at: Instant::now(),
            viewport: SIZE,
            sequence: 0,
            error: None,
            closed: false,
            resumed_checkpoint: None,
            checkpoint: None,
        })
    }

    fn start_resumed(
        config: TrainingConfig,
        checkpoint: LoadedCheckpoint,
    ) -> Result<Self, SessionError> {
        let mut session = TrainingSession::new(config, ())?;
        session.resume_at(checkpoint.step)?;
        let frames = Latest::new(session.session_id());
        Ok(Self {
            scheduler: TrainingScheduler::new(session),
            active: None,
            frames,
            sample: None,
            curve: Arc::new(Mutex::new(TelemetryCurve::default())),
            camera: Navigation::default(),
            rendered: None,
            requested_plan: None,
            camera_changed_at: Instant::now(),
            viewport: SIZE,
            sequence: 0,
            error: None,
            closed: false,
            resumed_checkpoint: Some(checkpoint),
            checkpoint: None,
        })
    }

    fn state(&self) -> RunState {
        self.scheduler.session().state()
    }

    fn control(&mut self, action: Action) -> Result<(), SessionError> {
        match action {
            Action::Pause => self.scheduler.session_mut().pause()?,
            Action::Resume => self.scheduler.session_mut().resume()?,
            Action::Stop | Action::Cancel => {
                match (
                    self.active.as_ref().filter(|t| t.training_task().is_some()),
                    action,
                ) {
                    (Some(ticket), Action::Stop) => self.scheduler.stop_training(ticket)?,
                    (Some(ticket), _) => self.scheduler.cancel_training(ticket)?,
                    (None, Action::Stop) => self.scheduler.session_mut().stop()?,
                    (None, _) => self.scheduler.session_mut().cancel()?,
                }
                self.active = None;
                self.scheduler.cancel_pending(Priority::Training);
                self.scheduler.cancel_pending(Priority::Camera);
                if action == Action::Cancel {
                    self.frames = Latest::new(self.scheduler.session().session_id());
                    self.sample = None;
                }
            }
            Action::Start | Action::BackToBrowse | Action::StopAndClose => {
                unreachable!("workspace lifecycle")
            }
        }
        Ok(())
    }

    fn set_camera(&mut self, camera: Navigation, viewport: [u32; 2]) {
        if self.camera != camera || self.viewport != viewport {
            self.camera_changed_at = Instant::now();
        }
        self.camera = camera;
        self.viewport = viewport;
    }

    fn interacting(&self) -> bool {
        self.camera_changed_at.elapsed() < pensieve_viewport::live::FINE_RENDER_DELAY
    }

    #[cfg(test)]
    #[allow(dead_code)]
    fn dispatch(&mut self, available: bool) -> Option<Ticket> {
        let plan = PreviewPolicy {
            requested: self.viewport,
            size: self.viewport,
            quality: PreviewQuality::Fine,
            downgraded: false,
        };
        self.dispatch_with_plan(available, plan)
    }

    fn dispatch_with_plan(&mut self, available: bool, plan: PreviewPolicy) -> Option<Ticket> {
        if !self.running() || self.scheduler.state().in_flight.is_some() {
            return None;
        }
        let state = self.state();
        if state == RunState::Running {
            self.scheduler.request_training();
        } else {
            self.scheduler.cancel_pending(Priority::Training);
        }
        if !available || self.sample.is_none() {
            // A camera request without a validated telemetry sample cannot
            // reach Latest::begin. Drop it here so the worker never dispatches
            // a render that would need to unwrap a missing sample.
            self.scheduler.cancel_pending(Priority::Camera);
            self.requested_plan = None;
        } else if let Some(sample) = self.sample {
            let dirty = self.rendered != Some((self.camera, sample.step, plan.size, plan.quality));
            if dirty || self.frames.error().is_some() {
                self.sequence += 1;
                self.scheduler.request_camera(self.sequence, self.camera);
                self.requested_plan = Some(plan);
            }
        }
        let work = Arc::new(self.scheduler.dispatch_boundary()?);
        self.active = Some(work.clone());
        Some(work)
    }

    fn complete_step(
        &mut self,
        ticket: &Ticket,
        result: Result<StepOutcome, TrainingFailure>,
        elapsed: Duration,
    ) {
        let Some(task) = ticket.training_task() else {
            return;
        };
        let result = result.and_then(|outcome| {
            if outcome
                .revision
                .is_some_and(|r| r.0 != u64::from(task.step()))
                || outcome.loss.is_some_and(|v| !v.is_finite())
            {
                Err(TrainingFailure::Message(
                    "Invalid optimizer telemetry".into(),
                ))
            } else {
                Ok(outcome)
            }
        });
        match self.scheduler.complete_training(ticket, task, result) {
            Ok(record) => {
                // A successful step can omit metrics. Never re-render an older
                // revision against parameters that have since advanced.
                self.sample = record.outcome.revision.map(|revision| Telemetry {
                    step: record.step,
                    revision: revision.0,
                    loss: record.outcome.loss,
                    elapsed,
                });
                if let Some(sample) = self.sample {
                    self.curve.lock().unwrap().push(sample);
                }
            }
            Err(SessionError::StepFailed(failure)) => self.error = Some(failure.to_string()),
            Err(_) => return, // cancelled, superseded or foreign completion
        }
        self.active = None;
    }

    fn complete_frame(&mut self, ticket: &Ticket, request: Request, result: Result<Image, String>) {
        let Work::Render { pose, .. } = *ticket.work() else {
            return;
        };
        let Some(ok) = self.scheduler.complete_checked(ticket, result.is_ok()) else {
            return;
        };
        self.active = None;
        if !self.running() {
            return;
        }
        // Scheduler sequence numbers and Latest request IDs are independent
        // domains. The ticket proves scheduler ownership, while Latest::finish
        // proves frame generation and publication order.
        if pose != request.camera() || request.session() != self.scheduler.session().session_id() {
            return;
        }
        let sample = request.sample();
        let plan = self.requested_plan.take().unwrap_or(PreviewPolicy {
            requested: self.viewport,
            size: self.viewport,
            quality: PreviewQuality::Fine,
            downgraded: false,
        });
        #[cfg(test)]
        let frame_id = request.id();
        if self.frames.finish(request, result) && ok {
            self.rendered = Some((pose, sample.step, plan.size, plan.quality));
        }
        #[cfg(test)]
        {
            eprintln!(
                "produced session={} frame={} step={} pending={} success={ok} error={:?}",
                self.scheduler.session().session_id(),
                frame_id,
                sample.step,
                self.frames.pending(),
                self.frames.error()
            );
        }
    }

    fn fail(&mut self, message: String) {
        if !self.running() {
            return;
        }
        let failure = TrainingFailure::Message(message.clone());
        match self.active.take() {
            Some(ticket) if ticket.training_task().is_some() => {
                let _ = self.scheduler.fail_training(&ticket, failure);
            }
            render => {
                if let Some(ticket) = render {
                    self.scheduler.complete(&ticket, false);
                }
                let _ = self.scheduler.session_mut().fail(failure);
            }
        }
        self.scheduler.cancel_pending(Priority::Training);
        self.scheduler.cancel_pending(Priority::Camera);
        self.error = Some(message);
    }

    fn running(&self) -> bool {
        !self.closed
            && matches!(
                self.state(),
                RunState::Running | RunState::Paused | RunState::Completed
            )
    }
}

fn produce(
    shared: &Mutex<Run>,
    brush: BrushViewer,
    owner: Handles,
    gpu: Arc<Gpu>,
    mut pool: preview::Pool,
) -> Result<(), Error> {
    let (session, config) = {
        let run = shared.lock().unwrap();
        let session = run.scheduler.session();
        (session.session_id(), session.config())
    };
    if let Some(sample) = shared
        .lock()
        .unwrap()
        .resumed_checkpoint
        .as_ref()
        .and_then(|checkpoint| checkpoint.position.as_ref())
        .map(|position| Telemetry {
            step: position.training_step,
            revision: position.version.data,
            loss: Some(f32::from_bits(position.loss_bits)),
            elapsed: Duration::ZERO,
        })
    {
        let mut run = shared.lock().unwrap();
        run.sample = Some(sample);
        run.curve.lock().unwrap().push(sample);
    }
    let mut trainer = brush.trainer(session, config.max_steps, config.rates)?;
    let start = Instant::now();
    loop {
        let mut run = shared.lock().unwrap();
        if !run.running() || (run.state() == RunState::Completed && run.sample.is_none()) {
            return Ok(());
        }
        let mut plan = preview::policy(&gpu, run.viewport, run.interacting());
        if run.sample.is_some() {
            let actual = pool.ensure(&gpu, plan.size)?;
            if actual != plan.size {
                plan.size = actual;
                plan.quality = PreviewQuality::Interactive;
                plan.downgraded = true;
            }
        }
        // The pool is the sole source of leases. Never overwrite a displayed,
        // ready or still-submitted attachment, even if the UI stalls.
        let Some(ticket) = run.dispatch_with_plan(pool.has_free(), plan) else {
            drop(run);
            thread::park_timeout(Duration::from_millis(16));
            continue;
        };
        match *ticket.work() {
            Work::Train => {
                let task = ticket.training_task().unwrap();
                drop(run);
                let result = trainer
                    .step(task.config().sample)
                    .map(|m| StepOutcome {
                        revision: Some(m.revision),
                        loss: Some(m.loss),
                        visible: Some(m.visible),
                    })
                    .map_err(|e| TrainingFailure::Message(e.to_string()));
                shared
                    .lock()
                    .unwrap()
                    .complete_step(&ticket, result, start.elapsed());
            }
            Work::Render { pose, .. } => {
                let Some(sample) = run.sample else {
                    run.scheduler.cancel_pending(Priority::Camera);
                    run.scheduler.complete_checked(&ticket, false);
                    run.active = None;
                    continue;
                };
                let Some(request) = run.frames.begin(session, pose, sample) else {
                    run.scheduler.cancel_pending(Priority::Camera);
                    run.scheduler.complete_checked(&ticket, false);
                    run.active = None;
                    continue;
                };
                let Some(slot) = pool.free() else {
                    run.scheduler.cancel_pending(Priority::Camera);
                    run.scheduler.complete_checked(&ticket, false);
                    run.active = None;
                    continue;
                };
                drop(run);
                let result = render(&*trainer, &owner, &request, slot).map_err(|e| e.to_string());
                let mut run = shared.lock().unwrap();
                run.complete_frame(&ticket, request, result);
                if run.state() == RunState::Completed {
                    return Ok(());
                }
            }
            _ => unreachable!("only camera and training requests"),
        }
    }
}

fn produce_resumed_fixed(
    shared: &Mutex<Run>,
    brush: BrushViewer,
    gpu: Arc<Gpu>,
    project: Arc<Project>,
    checkpoint: LoadedCheckpoint,
) -> Result<(), Error> {
    let run = project.run(&checkpoint.contract.binding.run.to_string())?;
    let data = project.dataset(&run.config.dataset_id)?;
    let dataset = Dataset::synthetic(
        &data.reconstruction()?,
        &data.index().root,
        checkpoint.clip,
        &data.index().sampling.validation,
    )?;
    let seed = checkpoint
        .contract
        .seed
        .ok_or("fixed resume missing sampler seed")?;
    let stream = dataset.prefetch(Cursor { seed, position: 0 }, 2, Box::new(BrushLoader))?;
    let asset = project.gaussian_asset(PointVersion {
        asset: pensieve_core::AssetId(checkpoint.contract.binding.asset),
        topology: 0,
        data: 0,
    })?;
    let schedule = Schedule {
        initial: run.config.rates,
        position_end: checkpoint.contract.schedule.position_end,
        steps: run.config.max_steps,
    };
    let mut trainer = brush.fixed_trainer(asset.points.parameters().clone(), schedule)?;
    let split = checkpoint.contract.split_step;
    let mut gate = trainer
        .owned_step_boundary(
            &gpu,
            checkpoint.contract.binding.clone(),
            Box::new(stream),
            split,
        )
        .map_err(|error| format!("resumed checkpoint boundary: {error:?}"))?;
    Inputs::Shuffled(&dataset)
        .restore(&mut gate, &checkpoint.bytes, 5)
        .map_err(|error| format!("resumed checkpoint restore: {error:?}"))?;
    loop {
        let stopped = {
            let run = shared.lock().unwrap();
            !run.running() || (run.state() == RunState::Completed && run.sample.is_none())
        };
        if stopped {
            let state = gate
                .lock_snapshot()
                .map_err(|error| format!("resumed checkpoint lock: {error:?}"))?;
            let bytes = Inputs::Shuffled(&dataset)
                .capture(&gate)
                .map_err(|error| format!("resumed checkpoint capture: {error:?}"))?;
            let loaded = LoadedCheckpoint {
                contract: gate.contract().clone(),
                clip: checkpoint.clip,
                position: None,
                step: state.manifest.step,
                bytes,
            };
            shared.lock().unwrap().checkpoint = Some((state, loaded));
            return Ok(());
        }
        let mut run = shared.lock().unwrap();
        let plan = preview::policy(&gpu, run.viewport, false);
        let Some(ticket) = run.dispatch_with_plan(false, plan) else {
            drop(run);
            thread::park_timeout(Duration::from_millis(16));
            continue;
        };
        match *ticket.work() {
            Work::Train => {
                let task = ticket.training_task().unwrap();
                drop(run);
                let result = (|| {
                    gate.begin_step()?;
                    let report = gate.finish_step()?;
                    gate.flush()?;
                    Ok::<_, pensieve_engine::checkpoint::Rejection>(StepOutcome {
                        revision: Some(ModelRevision(u64::from(report.step))),
                        loss: Some(report.loss),
                        visible: Some(report.visible),
                    })
                })()
                .map_err(|error| {
                    TrainingFailure::Message(format!("resumed checkpoint step: {error:?}"))
                });
                shared
                    .lock()
                    .unwrap()
                    .complete_step(&ticket, result, Duration::ZERO);
                let _ = task;
            }
            Work::Render { .. } => {
                run.scheduler.cancel_pending(Priority::Camera);
                run.scheduler.complete_checked(&ticket, false);
                run.active = None;
            }
            _ => unreachable!("only camera and training requests"),
        }
    }
}

fn render(
    trainer: &dyn pensieve_brush::LiveTrainer,
    owner: &Handles,
    request: &Request,
    slot: Image,
) -> Result<Image, Error> {
    let command = trainer.encode(owner, &slot.image, request)?;
    let guard = slot.clone();
    let index = owner.submit_tracked(vec![command], move || drop(guard));
    owner.wait(Some(index))?;
    Ok(slot)
}

struct Worker {
    shared: Arc<Mutex<Run>>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    fn start(gpu: Arc<Gpu>, brush: &BrushViewer) -> Result<Self, Error> {
        let run = Run::start(TrainingConfig {
            sample: pensieve_brush::SYNTHETIC_SAMPLE,
            max_steps: 30_000,
            ..Default::default()
        })?;
        Self::spawn(gpu, brush, run, None)
    }

    fn start_resumed(
        gpu: Arc<Gpu>,
        brush: &BrushViewer,
        config: TrainingConfig,
        checkpoint: LoadedCheckpoint,
        project: Arc<Project>,
    ) -> Result<Self, Error> {
        Self::spawn(
            gpu,
            brush,
            Run::start_resumed(config, checkpoint)?,
            Some(project),
        )
    }

    fn spawn(
        gpu: Arc<Gpu>,
        brush: &BrushViewer,
        run: Run,
        project: Option<Arc<Project>>,
    ) -> Result<Self, Error> {
        let shared = Arc::new(Mutex::new(run));
        let initial = preview::policy(&gpu, SIZE, false).size;
        let pool = preview::Pool::new(&gpu, initial)?;
        let worker = shared.clone();
        let owner = gpu.handles().clone();
        let brush = brush.clone();
        let worker_gpu = gpu.clone();
        let resumed = project.zip(
            shared
                .lock()
                .unwrap()
                .resumed_checkpoint
                .clone()
                .filter(|checkpoint| checkpoint.contract.seed.is_some()),
        );
        let thread = thread::Builder::new()
            .name("training".into())
            .spawn(move || {
                let result = if let Some((project, checkpoint)) = resumed {
                    produce_resumed_fixed(&worker, brush, worker_gpu, project, checkpoint)
                } else {
                    produce(&worker, brush, owner, worker_gpu, pool)
                };
                if let Err(error) = result {
                    worker.lock().unwrap().fail(error.to_string());
                }
            })?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            {
                let mut run = self.shared.lock().unwrap();
                run.closed = true;
                if matches!(run.state(), RunState::Running | RunState::Paused) {
                    let _ = run.control(Action::Cancel);
                }
            }
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

#[derive(Default)]
pub(super) struct Workspace {
    worker: Option<Worker>,
    shown: Option<Completed<Image>>,
    error: Option<String>,
    hide_requested: bool,
    controls: pensieve_ui::CameraControls,
    safe_checkpoint_failed: bool,
}

impl Workspace {
    pub(super) fn start_resumed(
        &mut self,
        gpu: Arc<Gpu>,
        brush: &BrushViewer,
        config: TrainingConfig,
        checkpoint: LoadedCheckpoint,
        project: Arc<Project>,
    ) -> Result<(), String> {
        self.worker = Some(
            Worker::start_resumed(gpu, brush, config, checkpoint, project)
                .map_err(|error| error.to_string())?,
        );
        self.shown = None;
        self.error = None;
        self.controls.reset_view();
        self.safe_checkpoint_failed = false;
        Ok(())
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

    /// Stop the asynchronous trainer at its next scheduler boundary before
    /// the application drops the workspace during close or project switch.
    pub(super) fn stop_for_exit(&mut self) -> Result<(), &'static str> {
        if self.safe_checkpoint_failed {
            return Err("safe training checkpoint previously failed");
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
        {
            let mut run = worker.shared.lock().unwrap();
            run.control(Action::Stop)
                .map_err(|_| "training stop failed")?;
        }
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
        if worker.shared.lock().unwrap().checkpoint.is_none() {
            self.safe_checkpoint_failed = true;
            return Err("safe training checkpoint was not captured");
        }
        Ok(())
    }

    pub(super) fn mark_safe_checkpoint_failed(&mut self) {
        self.safe_checkpoint_failed = true;
    }

    pub(super) fn safe_checkpoint_failed(&self) -> bool {
        self.safe_checkpoint_failed
    }

    pub(super) fn safe_checkpoint_parts(
        &self,
    ) -> Option<(pensieve_engine::checkpoint::Snapshot, LoadedCheckpoint)> {
        let worker = self.worker.as_ref()?;
        worker.shared.lock().unwrap().checkpoint.clone()
    }

    #[cfg(test)]
    pub(super) fn resumed_checkpoint_step(&self) -> Option<u32> {
        self.worker
            .as_ref()?
            .shared
            .lock()
            .unwrap()
            .resumed_checkpoint
            .as_ref()
            .map(|checkpoint| checkpoint.step)
    }

    pub(super) fn task_state(&self) -> Option<TrainingTaskState> {
        let worker = self.worker.as_ref()?;
        let run = worker.shared.lock().unwrap();
        Some(match run.state() {
            RunState::Paused => TrainingTaskState::Paused,
            RunState::Stopped => TrainingTaskState::Stopped,
            RunState::Cancelled => TrainingTaskState::Cancelled,
            RunState::Failed => TrainingTaskState::Failed(
                run.error
                    .clone()
                    .unwrap_or_else(|| "training failed".into()),
            ),
            RunState::Completed => TrainingTaskState::Succeeded,
            RunState::Configured | RunState::Running => TrainingTaskState::Running,
        })
    }

    #[cfg(test)]
    pub(super) fn shown_request(&self) -> Option<&Arc<Request>> {
        self.shown.as_ref().map(|frame| &frame.request)
    }

    pub(super) fn capture(&mut self, input: &egui::RawInput) {
        self.controls.capture(input);
    }

    pub(super) fn show(
        &mut self,
        ui: &mut egui::Ui,
        state: &egui_wgpu::RenderState,
        gpu: Arc<Gpu>,
        brush: &BrushViewer,
        language: pensieve_ui::i18n::Language,
    ) -> Result<Option<(egui::Rect, egui::TextureId, Image)>, ()> {
        let mut status = RunState::Configured;
        let mut session_id = None;
        let mut pending = false;
        let mut error = self.error.clone();
        let mut curve = None;
        if let Some(worker) = &mut self.worker {
            let mut run = worker.shared.lock().unwrap();
            if worker.thread.as_ref().is_some_and(|t| t.is_finished())
                && worker.thread.take().unwrap().join().is_err()
            {
                run.fail("Training worker terminated unexpectedly".into());
            }
            status = run.state();
            session_id = Some(run.scheduler.session().session_id());
            curve = Some(run.curve.clone());
            if let Some(frame) = run.frames.take() {
                #[cfg(test)]
                eprintln!(
                    "consumed session={} frame={} step={} pending={}",
                    frame.request.session(),
                    frame.request.id(),
                    frame.request.sample().step,
                    run.frames.pending()
                );
                self.shown = Some(frame);
            }
            error = error
                .or_else(|| run.error.clone())
                .or_else(|| run.frames.error().map(str::to_owned));
            let active = matches!(status, RunState::Running | RunState::Paused);
            pending = !active && worker.thread.as_ref().is_some_and(|t| !t.is_finished());
            if active || pending {
                ui.ctx().request_repaint_after(Duration::from_millis(16));
            }
        }
        let blocked = pensieve_brush::capabilities().training.is_err();
        if blocked {
            error = Some(
                pensieve_ui::i18n::text("training.unavailable", language)
                    .unwrap()
                    .to_owned(),
            );
        }
        let sample = self.shown.as_ref().map(|f| f.request.sample());
        if let Some(action) = panel(
            ui,
            status,
            pending || blocked,
            sample,
            error.as_deref(),
            language,
        ) {
            match action {
                Action::BackToBrowse => self.hide_requested = true,
                Action::StopAndClose => {
                    if let Some(worker) = &self.worker {
                        let mut run = worker.shared.lock().unwrap();
                        let _ = run.control(Action::Stop);
                        if let Some(thread) = &worker.thread {
                            thread.thread().unpark();
                        }
                    }
                    return Err(());
                }
                Action::Start => {
                    self.worker = None;
                    self.shown = None;
                    self.error = None;
                    self.controls.reset_view();
                    match Worker::start(gpu, brush) {
                        Ok(worker) => self.worker = Some(worker),
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
                Action::Pause | Action::Resume | Action::Stop | Action::Cancel => {
                    if let Some(worker) = &self.worker {
                        let mut run = worker.shared.lock().unwrap();
                        match run.control(action) {
                            Ok(()) if action == Action::Cancel => self.shown = None,
                            Ok(()) => self.error = None,
                            Err(e) => self.error = Some(e.to_string()),
                        }
                        if let Some(thread) = &worker.thread {
                            thread.thread().unpark();
                        }
                    }
                }
            }
            ui.ctx().request_repaint();
        }
        if let Some(curve) = curve {
            telemetry_curve(ui, &mut curve.lock().unwrap(), language);
        }
        if let Some(id) = session_id {
            ui.label(
                pensieve_ui::i18n::format(
                    "training.session_readonly",
                    language,
                    &[("id", &id.to_string())],
                )
                .unwrap(),
            );
        }
        let area = ui.available_rect_before_wrap();
        if !area.is_positive() {
            return Ok(None);
        }
        let size = egui::vec2(SIZE[0] as f32, SIZE[1] as f32);
        let rect = egui::Rect::from_center_size(
            area.center(),
            size * (area.width() / size.x).min(area.height() / size.y),
        );
        if let Some(worker) = &self.worker {
            let view = self.controls.update(ui.ctx(), rect);
            let mut run = worker.shared.lock().unwrap();
            let viewport = [
                rect.width().round().max(1.) as u32,
                rect.height().round().max(1.) as u32,
            ];
            if view != run.camera || viewport != run.viewport {
                run.set_camera(view, viewport);
                if let Some(thread) = &worker.thread {
                    thread.thread().unpark();
                }
            }
        }
        Ok(self.shown.as_ref().map(|frame| {
            let image = frame.image.texture(state);
            ui.painter().image(
                image,
                rect,
                egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
                egui::Color32::WHITE,
            );
            (rect, image, frame.image.clone())
        }))
    }

    pub(super) fn take_hide_requested(&mut self) -> bool {
        std::mem::take(&mut self.hide_requested)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn foreign_render_error_cannot_release_ticket_or_hide_retry() {
        use super::*;
        let make = || {
            let mut run = Run::start(TrainingConfig {
                max_steps: 3,
                ..Default::default()
            })
            .unwrap();
            let train = run.dispatch(true).unwrap();
            run.complete_step(
                &train,
                Ok(StepOutcome {
                    revision: Some(pensieve_engine::ModelRevision(1)),
                    ..StepOutcome::empty()
                }),
                Duration::ZERO,
            );
            let work = run.dispatch(true).unwrap();
            let request = run
                .frames
                .begin(
                    run.scheduler.session().session_id(),
                    run.camera,
                    run.sample.unwrap(),
                )
                .unwrap();
            (run, work, request)
        };
        let (_, foreign, old) = make();
        let (mut run, current, request) = make();
        run.complete_frame(&foreign, old, Err("stale".into()));
        assert_eq!(run.scheduler.complete_checked(&foreign, false), None);
        assert_eq!(run.scheduler.state().in_flight, Some(Priority::Camera));
        assert!(run.frames.error().is_none());
        run.complete_frame(&current, request, Err("retry".into()));
        assert_eq!(run.frames.error(), Some("retry"));
        assert_eq!(run.scheduler.state().in_flight, None);
        run.control(Action::Pause).unwrap();
        let retry = run.dispatch(true).unwrap();
        assert!(matches!(retry.work(), Work::Render { sequence: 2, .. }));
        let req = run
            .frames
            .begin(
                run.scheduler.session().session_id(),
                run.camera,
                run.sample.unwrap(),
            )
            .unwrap();
        run.control(Action::Cancel).unwrap();
        run.complete_frame(&retry, req, Err("cancelled".into()));
        assert_eq!(run.scheduler.state(), Default::default());
        assert!(run.frames.error().is_none() && run.sample.is_none());
    }

    #[test]
    fn restart_during_first_step_isolates_tickets_late_results_and_release() {
        use super::*;
        use pensieve_engine::ModelRevision;
        for (action, state) in [
            (Action::Cancel, RunState::Cancelled),
            (Action::Stop, RunState::Stopped),
        ] {
            let mut old = Run::start(TrainingConfig {
                max_steps: 5,
                ..Default::default()
            })
            .unwrap();
            let stale = old.dispatch(true).unwrap();
            old.control(action).unwrap();
            assert_eq!(old.state(), state);
            assert!(!old.scheduler.session().resources_held());
            assert_eq!(old.scheduler.state(), Default::default());
            let mut current = Run::start(TrainingConfig {
                max_steps: 5,
                ..Default::default()
            })
            .unwrap();
            let live = current.dispatch(true).unwrap();
            for result in [
                Ok(StepOutcome {
                    revision: Some(ModelRevision(1)),
                    ..StepOutcome::empty()
                }),
                Err(TrainingFailure::Message("stale".into())),
            ] {
                for run in [&mut old, &mut current] {
                    run.complete_step(&stale, result.clone(), Duration::ZERO);
                    assert!(run.error.is_none() && run.sample.is_none());
                }
            }
            assert_eq!(old.state(), state);
            assert!(current.scheduler.session().task_slot_occupied());
            current.control(Action::Pause).unwrap();
            current.control(Action::Pause).unwrap();
            current.complete_step(
                &live,
                Ok(StepOutcome {
                    revision: Some(ModelRevision(1)),
                    ..StepOutcome::empty()
                }),
                Duration::from_secs(1),
            );
            assert_eq!(current.sample.unwrap().loss, None);
            assert_eq!(current.state(), RunState::Paused);
            assert!(current.dispatch(false).is_none());
            current.control(Action::Resume).unwrap();
            let next = current.dispatch(false).unwrap();
            current.complete_step(
                &live,
                Err(TrainingFailure::Message("late".into())),
                Duration::ZERO,
            );
            assert!(current.error.is_none());
            current.complete_step(
                &next,
                Ok(StepOutcome {
                    revision: Some(ModelRevision(2)),
                    ..StepOutcome::empty()
                }),
                Duration::from_secs(2),
            );
            assert_eq!(current.sample.unwrap().step, 2);
        }
    }

    #[test]
    fn empty_step_preserves_control_and_allows_next_model() {
        use super::*;
        let mut run = Run::start(TrainingConfig {
            max_steps: 4,
            ..Default::default()
        })
        .unwrap();
        let first = run.dispatch(true).unwrap();
        run.complete_step(&first, Ok(StepOutcome::empty()), Duration::ZERO);
        assert!(run.sample.is_none());
        run.control(Action::Pause).unwrap();
        assert!(run.dispatch(true).is_none());
        run.control(Action::Resume).unwrap();
        let second = run.dispatch(true).unwrap();
        run.complete_step(
            &second,
            Ok(StepOutcome {
                revision: Some(pensieve_engine::ModelRevision(2)),
                ..StepOutcome::empty()
            }),
            Duration::from_secs(1),
        );
        assert_eq!(run.sample.unwrap().step, 2);
        let work = run.dispatch(true).unwrap();
        assert!(matches!(work.work(), Work::Render { .. }));
        run.fail("worker exited".into());
        assert_eq!(run.state(), RunState::Failed);
        assert_eq!(run.scheduler.state(), Default::default());
        assert!(!run.scheduler.session().resources_held());
    }

    #[test]
    fn invalid_model_and_failure_do_not_publish() {
        use super::*;
        use pensieve_engine::ModelRevision;
        for failure in [
            Err(TrainingFailure::Message("failed".into())),
            Ok(StepOutcome {
                revision: Some(ModelRevision(2)),
                ..StepOutcome::empty()
            }),
            Ok(StepOutcome {
                loss: Some(f32::NAN),
                revision: Some(ModelRevision(1)),
                visible: None,
            }),
        ] {
            let mut run = Run::start(TrainingConfig {
                max_steps: 5,
                ..Default::default()
            })
            .unwrap();
            let work = run.dispatch(true).unwrap();
            run.complete_step(&work, failure, Duration::ZERO);
            assert_eq!(run.state(), RunState::Failed);
            assert!(run.error.is_some());
            assert!(!run.scheduler.session().resources_held());
            assert_eq!(run.scheduler.state(), Default::default());
            assert!(run.sample.is_none());
        }
    }

    #[test]
    fn latest_camera_wins_every_boundary_then_training_recovers() {
        use super::*;
        use pensieve_engine::ModelRevision;
        let mut run = Run::start(TrainingConfig {
            max_steps: 32,
            ..Default::default()
        })
        .unwrap();
        let work = run.dispatch(true).unwrap();
        run.complete_step(
            &work,
            Ok(StepOutcome {
                revision: Some(ModelRevision(1)),
                ..StepOutcome::empty()
            }),
            Duration::ZERO,
        );
        let mut cameras = 0;
        let mut trains = 0;
        let mut last_sequence = 0;
        let session = run.scheduler.session().session_id();
        while cameras < 16 {
            for _ in 0..4 {
                run.camera.orbit(0.01, 0.);
            }
            let work = run.dispatch(true).unwrap();
            match work.work() {
                Work::Render { sequence, pose } => {
                    cameras += 1;
                    assert!(*sequence > last_sequence);
                    last_sequence = *sequence;
                    assert_eq!(*pose, run.camera);
                    assert_eq!(run.scheduler.state().in_flight, Some(Priority::Camera));
                    assert!(run.scheduler.state().training);
                    let request = run
                        .frames
                        .begin(session, *pose, run.sample.unwrap())
                        .expect("validated sample should produce a frame request");
                    run.complete_frame(&work, request, Err("camera probe".into()));
                    assert_eq!(run.scheduler.state().in_flight, None);
                }
                Work::Train => {
                    trains += 1;
                    let step = run.sample.map_or(1, |sample| sample.step + 1);
                    run.complete_step(
                        &work,
                        Ok(StepOutcome {
                            revision: Some(ModelRevision(step.into())),
                            ..StepOutcome::empty()
                        }),
                        Duration::from_secs(step.into()),
                    );
                }
                _ => panic!("unexpected scheduling work"),
            }
            assert!(cameras <= 16);
        }
        assert!(trains > 0, "camera stream starved training");
        println!("camera_frames={cameras} training_steps={trains} fair_window=2");
    }
}
