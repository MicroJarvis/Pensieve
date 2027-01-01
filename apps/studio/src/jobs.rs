//! Bind Studio's single import producer to the shared task drawer.
use super::{Studio, egui};
use egui::Ui;
use pensieve_application::{
    loading::{Load, LoadError},
    viewer::NodeKind,
};
use pensieve_io::ply::{DecodeError, PlyError, Problem as PlyProblem};
use pensieve_ui::{
    chrome::Chrome,
    drawer::Drawer,
    jobs::{Action, Diagnostic, Id, Jobs, Kind, Panel, Problem, State, Target},
};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

#[derive(Default)]
pub(super) struct Tasks {
    queue: Jobs,
    panel: Panel,
    import: Option<Id>,
    welcome: bool,
    located: Option<Id>,
}

impl Tasks {
    pub(super) fn covered(&self) -> bool {
        self.panel.covered()
    }

    pub(super) fn dismiss_diagnostic(&mut self) {
        self.panel.dismiss_diagnostic();
    }

    pub(super) fn floating_rect(&self) -> Option<egui::Rect> {
        self.panel.floating_rect()
    }

    pub(super) fn badge(&mut self, ui: &mut Ui, chrome: &mut Chrome, loaded: bool) {
        if self.panel.badge(ui, &self.queue) {
            if loaded {
                if !chrome.layout.tray.open || chrome.layout.tray.tab != Drawer::Tasks {
                    chrome.toggle_drawer(Drawer::Tasks);
                }
            } else {
                // DRAW-01 keeps the empty scene's drawer collapsed.
                self.welcome = true;
            }
        }
    }

    pub(super) fn dialog(&mut self, ui: &Ui) {
        self.panel.dialog(ui.ctx(), &self.queue);
    }

    pub(super) fn floating(
        &mut self,
        ctx: &egui::Context,
        load: Option<&Load>,
        language: &mut pensieve_ui::i18n::Language,
    ) {
        let Some(action) = self
            .panel
            .floating(ctx, &self.queue, Instant::now(), language)
        else {
            return;
        };
        if let Action::Cancel(id) = action
            && self.import == Some(id)
        {
            self.queue.cancel(id, || load.is_some_and(Load::cancel));
        }
    }

    fn fail(&mut self, id: Id, error: Diagnostic) {
        if self.queue.finish(id, State::Failed(error), Instant::now()) {
            self.panel.inspect(id);
        }
    }

    pub(super) fn begin_export(&mut self) -> Id {
        self.queue.enqueue(Kind::Export, Instant::now())
    }

    pub(super) fn exported(
        &mut self,
        id: Id,
        path: &str,
        saved: Result<(), impl ToString>,
    ) -> String {
        match saved {
            Ok(()) => {
                self.queue.finish(
                    id,
                    State::Succeeded(Target::File(path.into())),
                    Instant::now(),
                );
                "Export complete".into()
            }
            Err(error) => {
                self.fail(
                    id,
                    runtime("export", error.to_string(), Some(Path::new(path))),
                );
                "Export failed. See Tasks for details.".into()
            }
        }
    }

    fn poll(
        &mut self,
        load: &Load,
        path: Option<&Path>,
        busy: bool,
        publication: impl FnOnce(pensieve_core::AssetId) -> Result<(), String>,
    ) {
        let Some(id) = self.import else { return };
        let mut p = load.progress();
        // imports() owns scene insertion. A completion between that snapshot
        // and this one must wait for the next frame before reporting success.
        if busy {
            self.queue.update(id, p);
            return;
        }
        let Some(result) = p.result.take() else {
            return;
        };
        self.import = None;
        let budget_failure = matches!(result, Err(LoadError::Budget { .. }));
        let state = match result {
            Ok(v) => match publication(v.asset) {
                Ok(()) => State::Succeeded(Target::Asset(v.asset)),
                Err(reason) => State::Failed(runtime("scene", reason, path)),
            },
            Err(LoadError::Cancelled) => State::Cancelled,
            Err(error) => State::Failed(diagnose(&error, path)),
        };
        // Budget failures are owned by DLG-07. Keeping the jobs diagnostic
        // closed lets the recovery action retry through the normal pending
        // import queue without a competing DLG-08 modal.
        if matches!(state, State::Failed(_)) && !budget_failure {
            self.panel.inspect(id);
        }
        self.queue.finish(id, state, Instant::now());
    }
}

impl Studio {
    pub(crate) fn floating_rect(&self) -> Option<egui::Rect> {
        self.shell.jobs.floating_rect()
    }

    pub(super) fn job_frame(&mut self, ui: &mut Ui) {
        self.input.as_mut().unwrap().load_focused = false;
        let (busy, report) = self.imports(ui);
        self.shell.busy = busy;
        if let Some(load) = &self.load {
            self.shell
                .jobs
                .poll(load, self.path.as_deref(), busy, |asset| {
                    self.viewer
                        .versions()
                        .contains_key(&asset)
                        .then_some(())
                        .ok_or_else(|| {
                            report
                                .map(|(_, status)| status.text().to_owned())
                                .unwrap_or_default()
                        })
                });
        }
        if let Some(reason) = self.error.take() {
            let id = self.shell.jobs.queue.enqueue(Kind::Runtime, Instant::now());
            self.shell.jobs.fail(id, runtime("studio", reason, None));
        }
        if busy {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(16));
        } else if !self.shell.jobs.covered()
            && let Some(path) = self.pending.pop_front()
        {
            let started = Instant::now();
            // open_path advances the asset sequence only when it starts a new Load.
            let before = self.next;
            self.open_path(ui, path.clone());
            if let Some(reason) = self.error.take() {
                let id = self.shell.jobs.queue.enqueue(Kind::Import, started);
                self.shell.jobs.fail(
                    id,
                    Diagnostic::new(
                        Problem::Import,
                        json!({"source":"open","path":path.to_string_lossy(),"reason":reason}),
                    ),
                );
            } else if self.next != before
                && let Some(load) = &self.load
            {
                let tasks = &mut self.shell.jobs;
                let id = tasks.queue.enqueue(Kind::Import, started);
                tasks.import = Some(id);
                // Even an instant result still needs imports() to publish it.
                tasks.queue.update(id, load.progress());
                self.shell.busy = true;
            }
        }
        self.shell
            .jobs
            .floating(ui.ctx(), self.load.as_ref(), &mut self.preferences.language);
    }

    pub(super) fn job_cards(&mut self, ui: &mut Ui) {
        let tasks = &mut self.shell.jobs;
        match tasks.panel.show_with_language(
            ui,
            &mut tasks.queue,
            Instant::now(),
            self.preferences.language,
        ) {
            Some(Action::Cancel(id)) if tasks.import == Some(id) => {
                tasks
                    .queue
                    .cancel(id, || self.load.as_ref().is_some_and(Load::cancel));
            }
            Some(Action::Locate(id)) => {
                if let Some(State::Succeeded(Target::Asset(asset))) =
                    tasks.queue.get(id).map(|j| j.state())
                {
                    let node = self
                        .viewer
                        .rows()
                        .into_iter()
                        .find(|r| r.node.kind == NodeKind::Instance(*asset))
                        .map(|r| r.id);
                    if let Some(node) = node {
                        if let Err(e) = self.viewer.select(node) {
                            self.error = Some(e.to_string());
                        }
                    } else {
                        self.error = Some("This asset is no longer in the scene.".into());
                    }
                } else {
                    tasks.located = Some(id);
                }
            }
            _ => {}
        }
        self.input.as_mut().unwrap().load_focused =
            tasks.import.is_some() && tasks.panel.cancel_focus() == tasks.import;
        if let Some(State::Succeeded(Target::File(path))) = tasks
            .located
            .and_then(|id| tasks.queue.get(id))
            .map(|j| j.state())
        {
            ui.monospace(path.display().to_string());
            if ui.small_button("Copy path").clicked() {
                ui.ctx().copy_text(path.display().to_string());
            }
        }
    }

    pub(super) fn welcome_jobs(&mut self, ui: &mut Ui) {
        if self.shell.jobs.welcome || self.shell.busy {
            self.job_cards(ui);
        }
    }
}

fn runtime(source: &str, reason: String, path: Option<&Path>) -> Diagnostic {
    let mut fields = json!({"source":source,"reason":reason});
    if let Some(path) = path {
        fields["path"] = json!(path.to_string_lossy());
    }
    Diagnostic::new(Problem::Runtime, fields)
}

fn diagnose(error: &LoadError, path: Option<&Path>) -> Diagnostic {
    let (problem, mut fields) = match error {
        LoadError::Ply(error) => (Problem::Ply, ply_fields(error)),
        LoadError::Sog(reason) => (Problem::Sog, json!({"source":"SOG","reason":reason})),
        LoadError::Read(reason) => (Problem::Import, json!({"source":"read","reason":reason})),
        LoadError::Upload(reason) => (Problem::Import, json!({"source":"upload","reason":reason})),
        LoadError::Worker(reason) => return runtime("worker", reason.clone(), path),
        LoadError::Budget { resource, detail } => (
            Problem::Import,
            json!({
                "source":"budget", "resource":resource, "requested":detail.requested,
                "available":detail.available, "limit":detail.limit
            }),
        ),
        LoadError::Cancelled => unreachable!("cancellation has its own terminal state"),
    };
    if let Some(path) = path {
        fields["path"] = json!(path.to_string_lossy());
    }
    Diagnostic::new(problem, fields)
}

fn ply_fields(error: &PlyError) -> Value {
    let mut fields = json!({"source":"PLY"});
    match error {
        PlyError::Input {
            field,
            byte,
            line,
            vertex,
            problem,
        } => {
            fields["field"] = json!(field);
            fields["byte"] = json!(byte);
            if let Some(line) = line {
                fields["line"] = json!(line);
            }
            if let Some(vertex) = vertex {
                fields["vertex"] = json!(vertex);
            }
            fields["problem"] = json!(match problem {
                PlyProblem::Header => "Header",
                PlyProblem::UnsupportedEncoding => "UnsupportedEncoding",
                PlyProblem::UnsupportedType => "UnsupportedType",
                PlyProblem::UnsupportedProperty => "UnsupportedProperty",
                PlyProblem::Duplicate => "Duplicate",
                PlyProblem::Missing => "Missing",
                PlyProblem::InvalidNumber => "InvalidNumber",
                PlyProblem::NonFinite => "NonFinite",
                PlyProblem::Truncated => "Truncated",
                PlyProblem::TrailingData => "TrailingData",
                PlyProblem::Decoder(e) => {
                    fields["decoder"] = match e {
                        DecodeError::Reader(reason) => json!({"reader":reason}),
                        DecodeError::Missing(name) => json!({"missing":name}),
                        DecodeError::Shape => json!("Shape"),
                        DecodeError::Layout(_) => json!("Layout"),
                    };
                    "Decoder"
                }
            });
        }
        PlyError::DuplicateAsset(id) => {
            fields["problem"] = json!("DuplicateAsset");
            fields["asset"] = json!(id.0);
        }
        PlyError::UnknownAsset(id) => {
            fields["problem"] = json!("UnknownAsset");
            fields["asset"] = json!(id.0);
        }
        PlyError::Points(_) => {
            fields["problem"] = json!("Points");
        }
    }
    fields
}

#[test]
fn clear_history_preserves_artifact_and_live_job() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("result.ply");
    std::fs::write(&path, b"published bytes").unwrap();
    let mut tasks = Tasks::default();
    let export = tasks.begin_export();
    tasks.exported(export, path.to_str().unwrap(), Ok::<(), String>(()));
    assert_eq!(
        tasks.queue.get(export).unwrap().state(),
        &State::Succeeded(Target::File(path.clone()))
    );
    let live = tasks.queue.enqueue(Kind::Import, Instant::now());
    tasks.queue.clear_completed();
    assert!(tasks.queue.get(export).is_none());
    assert!(tasks.queue.get(live).is_some());
    assert_eq!(std::fs::read(path).unwrap(), b"published bytes");
    assert!(!tasks.queue.cancel(export, || panic!("stale ID")));
    println!("Located result.ply; clear retained active job and exact published bytes");
}

#[test]
fn source_fields_and_negative_missing_values() {
    let fields = |error, path| {
        let detail = diagnose(&error, path).details();
        println!("copied {detail}");
        serde_json::from_str::<Value>(&detail).unwrap()
    };
    let ply = |line, vertex| {
        LoadError::from(PlyError::Input {
            field: "opacity".into(),
            byte: 4097,
            line,
            vertex,
            problem: PlyProblem::Truncated,
        })
    };
    assert_eq!(
        fields(ply(Some(2), Some(0)), Some(Path::new("a.ply"))),
        json!({"source":"PLY","problem":"Truncated","field":"opacity","byte":4097,"line":2,"vertex":0,"path":"a.ply"})
    );
    assert_eq!(
        fields(ply(None, None), None),
        json!({"source":"PLY","problem":"Truncated","field":"opacity","byte":4097})
    );
    assert_eq!(
        fields(
            LoadError::from(PlyError::UnknownAsset(pensieve_core::AssetId(7))),
            None
        ),
        json!({"source":"PLY","problem":"UnknownAsset","asset":7})
    );
    let reason = "坏包\nmetadata: \"xyz\"  ";
    assert_eq!(
        fields(LoadError::Sog(reason.into()), None),
        json!({"source":"SOG","reason":reason})
    );
    assert_eq!(
        fields(LoadError::Read(reason.into()), None),
        json!({"source":"read","reason":reason})
    );
    assert_eq!(
        fields(LoadError::Worker(reason.into()), None),
        json!({"source":"worker","reason":reason})
    );
    assert_eq!(
        fields(
            LoadError::Budget {
                resource: "CPU",
                detail: pensieve_gpu::OverBudget {
                    requested: 9,
                    available: 3,
                    limit: 8
                }
            },
            None
        ),
        json!({"source":"budget","resource":"CPU","requested":9,"available":3,"limit":8})
    );
}

#[test]
fn negative_debug_leak_modal_consumption_and_real_drawer() {
    #[path = "jobs/headless.rs"]
    mod headless;
    headless::dialog();
    headless::drawer();
}

#[test]
fn producer_token_is_shared_and_cancelled_only_once() {
    let mut queue = Jobs::default();
    let now = Instant::now();
    let id = queue.enqueue(Kind::Import, now);
    let token = pensieve_core::Cancellation::default();
    let consumer = token.clone();
    let mut calls = 0;
    for _ in 0..32 {
        queue.cancel(id, || {
            calls += 1;
            token.cancel();
            true
        });
    }
    assert_eq!(calls, 1);
    assert!(consumer.is_cancelled());
    assert_eq!(queue.get(id).unwrap().state(), &State::Cancelling);
    assert!(queue.finish(id, State::Cancelled, now));
    assert!(!queue.cancel(id, || panic!("late delivery")));
    println!("32 events, Cancellation::cancel called once, consumer observed cancellation");
}
