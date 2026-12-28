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
        self.rx.recv().map_err(|_| "editor worker stopped")?
    }
}

pub struct Desktop {
    connection: Connection,
    pub panel: Panel,
    state: Value,
    centers: Vec<Center>,
    message: String,
    commands: Vec<Action>,
}
impl Desktop {
    pub fn open(
        gpu: Arc<Gpu>,
        brush: BrushViewer,
        root: &Path,
        bytes: &[u8],
    ) -> Result<Self, Error> {
        let script: Script = serde_json::from_slice(bytes)?;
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
            desktop.show(ui);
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
