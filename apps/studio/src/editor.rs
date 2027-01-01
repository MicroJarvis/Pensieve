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
use serde_json::{Value, json};
use std::{
    path::Path,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

type Response = Result<(Value, Vec<Center>), String>;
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
                        .map_err(|e| e.to_string());
                    if answers.send(reply).is_err() {
                        break;
                    }
                }
                Ok(())
            });
            if let Err(e) = result {
                let _ = answers.send(Err(e.to_string()));
            }
        });
        Self {
            tx: Some(tx),
            rx,
            worker: Some(worker),
        }
    }
    fn submit(&self, action: Action, epoch: u64) -> Response {
        let _ = self.tx.as_ref().unwrap().send((action, epoch));
        // Synchronous callers such as CLI replay are allowed to wait for the
        // ordered answer. The native interaction path uses send/try_response
        // below and never enters this loop.
        loop {
            match self.rx.try_recv() {
                Ok(reply) => return reply,
                Err(mpsc::TryRecvError::Empty) => thread::yield_now(),
                Err(mpsc::TryRecvError::Disconnected) => return Err("editor worker stopped".into()),
            }
        }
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
}

pub struct Desktop {
    connection: Connection,
    pub panel: Panel,
    state: Value,
    centers: Vec<Center>,
    message: String,
    commands: Vec<Action>,
    pending_since: Option<Instant>,
    replay_queue: Vec<Action>,
}
impl Desktop {
    pub fn open(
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
            commands,
            pending_since: None,
            replay_queue: Vec::new(),
        })
    }
    pub fn state(&self) -> &Value {
        &self.state
    }
    pub fn submit(&mut self, action: Action) -> Result<(), String> {
        let epoch = self.state["epoch"].as_u64().unwrap();
        match self.connection.submit(action, epoch) {
            Ok((state, centers)) => {
                self.state = state;
                self.centers = centers;
                self.message = if let Some(record) = self.state.pointer("/branch/record") {
                    format!(
                        "Started Run {} with {} points. Source sealed.",
                        record["run"], record["points"]
                    )
                } else if let Some(meta) = self.state.get("delivery") {
                    format!("Published {}", meta["format"])
                } else {
                    String::new()
                };
                Ok(())
            }
            Err(e) => {
                self.message = e.clone();
                Err(e)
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
                self.state = state;
                self.centers = centers;
                self.message = if let Some(record) = self.state.pointer("/branch/record") {
                    format!(
                        "Started Run {} with {} points. Source sealed.",
                        record["run"], record["points"]
                    )
                } else if let Some(meta) = self.state.get("delivery") {
                    format!("Published {}", meta["format"])
                } else {
                    String::new()
                };
                Ok(false)
            }
            Err(error) => {
                self.message = error.clone();
                Err(error)
            }
        }
    }
    /// Synchronous facade retained for headless egui and replay fixtures.
    /// Studio itself uses `show_nonblocking`, so native interaction never
    /// waits for the worker response.
    pub fn show(&mut self, ui: &mut egui::Ui) {
        if !self.commands.is_empty() && ui.button("Replay script").clicked() {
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
        let busy = self.poll().unwrap_or_else(|error| {
            self.message = error;
            false
        });
        if busy {
            let elapsed = self
                .pending_since
                .map(|start| start.elapsed())
                .unwrap_or_default();
            ui.heading(if elapsed >= Duration::from_millis(100) {
                "Waiting for GPU…"
            } else {
                "Working…"
            });
            ui.label("The Metal edit command is running on the worker thread.");
            ui.ctx().request_repaint_after(Duration::from_millis(16));
            return;
        }
        if !self.commands.is_empty() && ui.button("Replay script").clicked() {
            self.replay_queue = self.commands.clone();
        }
        if self.pending_since.is_none()
            && let Some(action) = self.replay_queue.first().cloned()
        {
            self.replay_queue.remove(0);
            if self.begin(action).is_err() {
                self.replay_queue.clear();
            }
            ui.ctx().request_repaint();
            return;
        }
        if !self.message.is_empty() {
            ui.label(&self.message);
        }
        if let Some(action) = self.panel.show(ui, &self.state, &self.centers) {
            let _ = self.begin(action);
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
    let mut desktop = Desktop::open(gpu, brush, root, bytes)?;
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
}
impl Workspace {
    pub fn show(&mut self, ui: &mut egui::Ui, gpu: Arc<Gpu>, brush: &BrushViewer) -> bool {
        if ui.button("Back to viewer").clicked() {
            return false;
        }
        if let Some(desktop) = &mut self.desktop {
            desktop.show_nonblocking(ui);
        } else {
            ui.heading("Edit a saved training checkpoint");
            ui.label("Project training directory");
            ui.text_edit_singleline(&mut self.root);
            ui.label("Optional JSON script with Run, step, instance and camera");
            ui.text_edit_singleline(&mut self.script);
            if self.script.is_empty() {
                self.form.show(ui);
            }
            if ui.button("Open checkpoint").clicked() {
                let open = || {
                    Desktop::open(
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
