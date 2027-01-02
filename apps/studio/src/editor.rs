//! The GUI and headless driver share the same ordered command channel. The
//! thread owns all borrowed RunStore objects until the workspace closes.
use eframe::egui;
use pensieve_brush::BrushViewer;
use pensieve_editor::{
    delivery::Error,
    workspace::{Action, Center, Script, with_session},
};
use pensieve_gpu::Gpu;
use pensieve_ui::editing::Panel;
use pensieve_ui::i18n::Language;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    path::Path,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Debug)]
pub struct EditorError {
    message: String,
    stack_limit: bool,
}

impl EditorError {
    fn from_error(error: &(dyn std::error::Error + 'static)) -> Self {
        let mut current = Some(error);
        let mut stack_limit = false;
        while let Some(error) = current {
            if error
                .downcast_ref::<pensieve_scene::modifiers::ModifierError>()
                .is_some_and(|error| {
                    matches!(error, pensieve_scene::modifiers::ModifierError::StackLimit)
                })
            {
                stack_limit = true;
                break;
            }
            current = error.source();
        }
        Self {
            message: error.to_string(),
            stack_limit,
        }
    }
}

impl std::fmt::Display for EditorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EditorError {}

type Response = Result<(Value, Vec<Center>), EditorError>;
struct Connection {
    tx: Option<mpsc::Sender<(Action, u64)>>,
    rx: mpsc::Receiver<Response>,
    worker: Option<thread::JoinHandle<()>>,
}
impl Drop for Connection {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
impl Connection {
    fn start(gpu: Arc<Gpu>, brush: BrushViewer, root: &Path, script: Script) -> Self {
        let root = root.to_owned();
        let (tx, requests) = mpsc::channel();
        let (answers, rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            let result = with_session(&gpu, &brush, &root, &script, |session| {
                for (action, epoch) in requests {
                    let reply = session
                        .execute(action, Some(epoch))
                        .and_then(|value| Ok((value, session.preview()?)))
                        .map_err(|e| EditorError::from_error(e.as_ref()));
                    if answers.send(reply).is_err() {
                        break;
                    }
                }
                Ok(())
            });
            if let Err(e) = result {
                let _ = answers.send(Err(EditorError::from_error(e.as_ref())));
            }
        });
        Self {
            tx: Some(tx),
            rx,
            worker: Some(worker),
        }
    }
    fn submit(&self, action: Action, epoch: u64) -> Response {
        self.tx
            .as_ref()
            .ok_or_else(|| EditorError {
                message: "editor worker stopped".to_owned(),
                stack_limit: false,
            })?
            .send((action, epoch))
            .map_err(|_| EditorError {
                message: "editor worker stopped".to_owned(),
                stack_limit: false,
            })?;
        self.rx.recv().map_err(|_| EditorError {
            message: "editor worker stopped".to_owned(),
            stack_limit: false,
        })?
    }
    fn send(&self, action: Action, epoch: u64) -> Result<(), String> {
        self.tx
            .as_ref()
            .ok_or_else(|| "editor worker stopped".to_owned())?
            .send((action, epoch))
            .map_err(|_| "editor worker stopped".to_owned())
    }
    fn try_response(&self) -> Result<Option<Response>, String> {
        match self.rx.try_recv() {
            Ok(reply) => Ok(Some(reply)),
            Err(mpsc::TryRecvError::Empty) => Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => Err("editor worker stopped".into()),
        }
    }

    fn stopped(&self) -> bool {
        self.worker
            .as_ref()
            .is_none_or(|worker| worker.is_finished())
    }
}

pub struct Desktop {
    connection: Connection,
    pub panel: Panel,
    state: Value,
    centers: Vec<Center>,
    message: String,
    failed: bool,
    commands: Vec<Action>,
    pending_since: Option<Instant>,
    replay_queue: VecDeque<Action>,
    language: Language,
}
impl Desktop {
    fn apply_response(&mut self, state: Value, centers: Vec<Center>) {
        let current_epoch = self.state["epoch"].as_u64().unwrap_or_default();
        let response_epoch = state["epoch"].as_u64().unwrap_or_default();
        if response_epoch < current_epoch {
            return;
        }
        self.state = state;
        self.centers = centers;
        self.failed = false;
        self.message = if let Some(record) = self.state.pointer("/branch/record") {
            pensieve_ui::i18n::format(
                "editor.branch_started",
                self.language,
                &[
                    ("run", &record["run"].to_string()),
                    ("source", &self.state["branch"]["source_run"].to_string()),
                    ("step", &self.state["branch"]["step"].to_string()),
                ],
            )
            .unwrap_or_default()
        } else if let Some(meta) = self.state.get("delivery") {
            pensieve_ui::i18n::format(
                "editor.published",
                self.language,
                &[("format", &meta["format"].to_string())],
            )
            .unwrap_or_default()
        } else {
            String::new()
        };
    }

    /// Start the Studio editor without asking the interaction thread to wait
    /// for the first GPU-backed state. The initial state arrives through the
    /// same poll path as every later command.
    pub fn start(
        gpu: Arc<Gpu>,
        brush: BrushViewer,
        root: &Path,
        bytes: &[u8],
    ) -> Result<Self, Error> {
        let script = Script::parse(bytes)?;
        let panel = Panel::new(script.view.size);
        let commands = script.commands.clone();
        let connection = Connection::start(gpu, brush, root, script);
        connection.send(Action::State, 0).map_err(Error::from)?;
        Ok(Self {
            panel,
            connection,
            state: json!({}),
            centers: Vec::new(),
            message: String::new(),
            failed: false,
            commands,
            pending_since: Some(Instant::now()),
            replay_queue: VecDeque::new(),
            language: Language::En,
        })
    }

    /// Synchronous facade retained for headless replay and existing fixtures.
    /// Studio uses `start` so native interaction never waits for worker state.
    pub fn open_sync(
        gpu: Arc<Gpu>,
        brush: BrushViewer,
        root: &Path,
        bytes: &[u8],
    ) -> Result<Self, Error> {
        let script = Script::parse(bytes)?;
        let panel = Panel::new(script.view.size);
        let commands = script.commands.clone();
        let connection = Connection::start(gpu, brush, root, script);
        let (state, centers) = connection.submit(Action::State, 0)?;
        Ok(Self {
            panel,
            connection,
            state,
            centers,
            message: String::new(),
            failed: false,
            commands,
            pending_since: None,
            replay_queue: VecDeque::new(),
            language: Language::En,
        })
    }
    pub fn state(&self) -> &Value {
        &self.state
    }
    pub fn failed(&self) -> bool {
        self.failed
    }

    pub fn waiting_gpu(&self) -> bool {
        self.pending_since
            .is_some_and(|started| started.elapsed() >= Duration::from_millis(100))
    }
    fn state_ready(&self) -> bool {
        self.state.is_object()
            && self.state.get("epoch").and_then(Value::as_u64).is_some()
            && self.state.get("nodes").and_then(Value::as_array).is_some()
            && self
                .state
                .get("selected")
                .and_then(Value::as_array)
                .is_some()
    }
    pub fn set_language(&mut self, language: Language) {
        self.language = language;
        self.panel.set_language(language);
    }
    fn display_error(&self, error: &EditorError) -> String {
        if error.stack_limit {
            pensieve_ui::i18n::text("edit.modifier_limit_error", self.language)
                .unwrap()
                .to_owned()
        } else {
            error.to_string()
        }
    }
    pub fn submit(&mut self, action: Action) -> Result<(), String> {
        let epoch = self.state["epoch"].as_u64().unwrap_or_default();
        match self.connection.submit(action, epoch) {
            Ok((state, centers)) => {
                self.apply_response(state, centers);
                Ok(())
            }
            Err(e) => {
                self.message = self.display_error(&e);
                self.failed = self.connection.stopped();
                Err(e.to_string())
            }
        }
    }
    fn begin(&mut self, action: Action) -> Result<(), String> {
        if self.pending_since.is_some() {
            return Ok(());
        }
        let epoch = self.state["epoch"].as_u64().unwrap_or_default();
        self.connection.send(action, epoch)?;
        self.pending_since = Some(Instant::now());
        self.message.clear();
        Ok(())
    }
    fn poll(&mut self) -> Result<bool, String> {
        let Some(_) = self.pending_since else {
            return Ok(false);
        };
        let Some(reply) = self.connection.try_response()? else {
            return Ok(true);
        };
        self.pending_since = None;
        match reply {
            Ok((state, centers)) => {
                self.apply_response(state, centers);
                Ok(false)
            }
            Err(error) => {
                self.message = self.display_error(&error);
                self.failed = self.connection.stopped();
                Err(error.to_string())
            }
        }
    }
    /// Synchronous facade retained for headless egui and replay fixtures.
    pub fn show(&mut self, ui: &mut egui::Ui) {
        if !self.state_ready() {
            let key = if self.failed {
                "editor.failed"
            } else {
                "editor.not_ready"
            };
            let message = if self.failed {
                pensieve_ui::i18n::format(key, self.language, &[("error", self.message.as_str())])
                    .unwrap()
            } else {
                pensieve_ui::i18n::text(key, self.language)
                    .unwrap()
                    .to_owned()
            };
            ui.heading(message);
            return;
        }
        if !self.commands.is_empty()
            && ui
                .button(pensieve_ui::i18n::text("editor.replay", self.language).unwrap())
                .clicked()
        {
            for action in self.commands.clone() {
                if self.submit(action).is_err() {
                    break;
                }
            }
        }
        if !self.message.is_empty() {
            ui.label(&self.message);
        }
        if let Some(action) = self.panel.show(ui, &self.state, &self.centers) {
            let _ = self.submit(action);
            ui.ctx().request_repaint();
        }
    }

    /// Native Studio path. Commands are sent to the session worker and
    /// responses are polled on later frames, which keeps Metal interaction
    /// responsive while a GPU edit or checkpoint replay is in flight.
    pub fn show_nonblocking(&mut self, ui: &mut egui::Ui) {
        let busy = self.poll().unwrap_or_else(|_error| {
            self.replay_queue.clear();
            self.failed = self.connection.stopped();
            false
        });
        if busy {
            let elapsed = self
                .pending_since
                .map(|start| start.elapsed())
                .unwrap_or_default();
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(if elapsed >= Duration::from_millis(100) {
                    pensieve_ui::i18n::text("editor.waiting_gpu", self.language).unwrap()
                } else {
                    pensieve_ui::i18n::text("editor.working", self.language).unwrap()
                });
                ui.weak(pensieve_ui::i18n::text("editor.worker", self.language).unwrap());
            });
            ui.ctx().request_repaint_after(Duration::from_millis(16));
        }
        if !self.state_ready() {
            let key = if self.failed {
                "editor.failed"
            } else {
                "editor.not_ready"
            };
            let message = if self.failed {
                pensieve_ui::i18n::format(key, self.language, &[("error", self.message.as_str())])
                    .unwrap()
            } else {
                pensieve_ui::i18n::text(key, self.language)
                    .unwrap()
                    .to_owned()
            };
            ui.heading(message);
            if !self.failed {
                ui.label(pensieve_ui::i18n::text("editor.worker", self.language).unwrap());
                ui.ctx().request_repaint_after(Duration::from_millis(16));
            }
            return;
        }
        if !busy
            && self.pending_since.is_none()
            && !self.commands.is_empty()
            && ui
                .button(pensieve_ui::i18n::text("editor.replay", self.language).unwrap())
                .clicked()
        {
            self.replay_queue = self.commands.iter().cloned().collect();
        }
        if !busy
            && self.pending_since.is_none()
            && let Some(action) = self.replay_queue.pop_front()
        {
            if let Err(error) = self.begin(action) {
                self.replay_queue.clear();
                self.message = error;
                self.failed = self.connection.stopped();
            }
            ui.ctx().request_repaint();
        }
        if !self.message.is_empty() {
            ui.label(&self.message);
        }
        let action = ui
            .add_enabled_ui(!busy && self.pending_since.is_none(), |ui| {
                self.panel.show(ui, &self.state, &self.centers)
            })
            .inner;
        if let Some(action) = action {
            if let Err(error) = self.begin(action) {
                self.message = error;
                self.failed = self.connection.stopped();
            }
            ui.ctx().request_repaint();
        }
    }
}

pub fn replay(
    gpu: Arc<Gpu>,
    brush: BrushViewer,
    root: &Path,
    bytes: &[u8],
) -> Result<Value, Error> {
    let mut desktop = Desktop::open_sync(gpu, brush, root, bytes)?;
    let mut report =
        json!({"schema":1,"command":"edit","initial":desktop.state(),"status":"ok","exit_code":0});
    let mut steps = Vec::new();
    for (index, action) in std::mem::take(&mut desktop.commands)
        .into_iter()
        .enumerate()
    {
        if let Err(message) = desktop.submit(action) {
            report["index"] = json!(index);
            report["message"] = json!(message);
            report["status"] = json!("error");
            report["exit_code"] = json!(1);
            break;
        }
        steps.push(desktop.state.clone());
    }
    desktop.submit(Action::State)?;
    report["steps"] = Value::Array(steps);
    report["final"] = desktop.state;
    Ok(report)
}

#[derive(Default)]
pub struct Workspace {
    root: String,
    script: String,
    form: pensieve_ui::editing::CheckpointForm,
    error: String,
    desktop: Option<Desktop>,
    checkpoint: Option<(std::path::PathBuf, Vec<u8>)>,
    language: Language,
}
impl Workspace {
    pub fn from_checkpoint(root: std::path::PathBuf, script: Script) -> Result<Self, Error> {
        Ok(Self {
            checkpoint: Some((root, serde_json::to_vec(&script)?)),
            ..Default::default()
        })
    }

    pub fn waiting_gpu(&self) -> bool {
        self.desktop.as_ref().is_some_and(Desktop::waiting_gpu)
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        gpu: Arc<Gpu>,
        brush: &BrushViewer,
        language: Language,
    ) -> bool {
        self.language = language;
        if self.desktop.is_none()
            && let Some((root, bytes)) = self.checkpoint.take()
        {
            match Desktop::start(gpu.clone(), brush.clone(), &root, &bytes) {
                Ok(desktop) => self.desktop = Some(desktop),
                Err(error) => self.error = error.to_string(),
            }
        }
        if let Some(desktop) = &mut self.desktop {
            desktop.set_language(language);
        }
        if ui
            .button(pensieve_ui::i18n::text("editor.back_viewer", language).unwrap())
            .clicked()
        {
            return false;
        }
        if let Some(desktop) = &mut self.desktop {
            desktop.show_nonblocking(ui);
            if desktop.failed()
                && ui
                    .button(pensieve_ui::i18n::text("editor.reopen", language).unwrap())
                    .clicked()
            {
                self.desktop = None;
            }
        } else {
            ui.heading(pensieve_ui::i18n::text("editor.title", language).unwrap());
            ui.label(pensieve_ui::i18n::text("editor.project_dir", language).unwrap());
            ui.text_edit_singleline(&mut self.root);
            ui.label(pensieve_ui::i18n::text("editor.script_hint", language).unwrap());
            ui.text_edit_singleline(&mut self.script);
            if self.script.is_empty() {
                self.form.show(ui, language);
            }
            if ui
                .button(pensieve_ui::i18n::text("editor.open_checkpoint", language).unwrap())
                .clicked()
            {
                let open = || {
                    Desktop::start(
                        gpu,
                        brush.clone(),
                        Path::new(&self.root),
                        &if self.script.is_empty() {
                            serde_json::to_vec(&self.form.script())?
                        } else {
                            std::fs::read(&self.script)?
                        },
                    )
                };
                match open() {
                    Ok(d) => self.desktop = Some(d),
                    Err(e) => self.error = e.to_string(),
                }
            }
            ui.label(&self.error);
        }
        true
    }
}
