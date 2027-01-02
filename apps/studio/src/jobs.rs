//! Bind the import and export producers to the shared task drawer.
use super::{Studio, egui};
use egui::Ui;
use pensieve_application::{
    export::{Export, Failure, Stage},
    loading::{Load, LoadError},
    viewer::{NodeKind, PointVersion},
};
use pensieve_io::ply::{DecodeError, PlyError, Problem as PlyProblem};
use pensieve_ui::{
    chrome::Chrome,
    drawer::Drawer,
    export::{Draft, Format},
    i18n::{self, Language},
    jobs::{Action, Diagnostic, Id, Jobs, Kind, Panel, Problem, State, Target},
    theme,
};
use serde_json::{Value, json};
use std::{
    path::Path,
    time::{Duration, Instant},
};

#[derive(Default)]
pub(super) struct Tasks {
    queue: Jobs,
    exports: Exports,
    panel: Panel,
    import: Option<Id>,
    photos_training: Option<Id>,
    workspace_training: Option<Id>,
    welcome: bool,
}

#[derive(Clone, Debug)]
pub(crate) enum TrainingTaskState {
    Running,
    Paused,
    Stopped,
    Succeeded,
    Cancelled,
    Failed(String),
}

#[derive(Clone, Copy)]
pub(crate) enum TrainingSlot {
    Photos,
    Workspace,
}

impl Tasks {
    pub(super) fn covered(&self) -> bool {
        self.exports.details.is_some() || self.panel.covered()
    }

    pub(super) fn dismiss_diagnostic(&mut self) {
        self.panel.dismiss_diagnostic();
    }

    pub(super) fn sync_training(&mut self, slot: TrainingSlot, state: Option<TrainingTaskState>) {
        let task = match slot {
            TrainingSlot::Photos => &mut self.photos_training,
            TrainingSlot::Workspace => &mut self.workspace_training,
        };
        let Some(state) = state else {
            return;
        };
        let needs_new_task = matches!(
            state,
            TrainingTaskState::Running | TrainingTaskState::Paused
        ) && task
            .and_then(|id| self.queue.get(id))
            .is_none_or(|job| job.state().terminal());
        let id = if needs_new_task {
            let id = self.queue.enqueue(Kind::Training, Instant::now());
            *task = Some(id);
            id
        } else {
            *task.get_or_insert_with(|| self.queue.enqueue(Kind::Training, Instant::now()))
        };
        match state {
            TrainingTaskState::Running => {
                self.queue.set_running(id);
            }
            TrainingTaskState::Paused => {
                self.queue.set_running(id);
                self.queue.pause(id);
            }
            TrainingTaskState::Stopped => {
                self.queue.finish(id, State::Stopped, Instant::now());
            }
            TrainingTaskState::Succeeded => {
                self.queue.finish(
                    id,
                    State::Succeeded(Target::File("training".into())),
                    Instant::now(),
                );
            }
            TrainingTaskState::Cancelled => {
                self.queue.finish(id, State::Cancelled, Instant::now());
            }
            TrainingTaskState::Failed(reason) => {
                self.queue.finish(
                    id,
                    State::Failed(runtime("training", reason, None)),
                    Instant::now(),
                );
            }
        }
    }

    pub(super) fn floating_rect(&self) -> Option<egui::Rect> {
        self.panel.floating_rect()
    }

    pub(super) fn badge(&mut self, ui: &mut Ui, chrome: &mut Chrome, loaded: bool) {
        let (active, failed) = self.queue.counts();
        let (export_active, export_failed) = self.exports.queue.counts();
        if self
            .panel
            .badge_counts(ui, active + export_active, failed + export_failed)
        {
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

    fn dialog(&mut self, ui: &Ui) {
        self.panel.dialog(ui.ctx(), &self.queue);
    }

    pub(super) fn dialog_with_language(&mut self, ui: &Ui, language: Language) {
        if self.exports.details.is_some() {
            self.exports.dialog(ui.ctx(), language);
        } else {
            self.dialog(ui);
        }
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

/// DRAW-09's import panel assumes read/upload stages and a delayed card.
/// Keep the same Jobs state machine and Diagnostic contract, with dedicated
/// export rows so even quick files are immediately locatable in the drawer.
#[derive(Default)]
struct Exports {
    queue: Jobs,
    rows: Vec<ExportRow>,
    active: Option<Export>,
    details: Option<Id>,
    located: Option<Id>,
    toast: Option<Instant>,
    focus: bool,
}

struct ExportRow {
    id: Id,
    version: PointVersion,
    draft: Draft,
    reason: Option<&'static str>,
}

impl Exports {
    fn cancel(&mut self) {
        if let (Some(task), Some(row)) = (&self.active, self.rows.last()) {
            self.queue.cancel(row.id, || task.cancel());
        }
    }

    fn finish(&mut self, result: Result<(), Failure>) {
        self.active = None;
        let row = self.rows.last_mut().unwrap();
        let state = match result {
            Ok(()) => {
                self.toast = Some(Instant::now() + Duration::from_secs(4));
                State::Succeeded(Target::File(row.draft.path.clone().into()))
            }
            Err(Failure::Cancelled) => State::Cancelled,
            Err(failure) => {
                let (key, detail) = match failure {
                    Failure::Exists => ("export.exists", None),
                    Failure::Empty => ("export.empty_output", None),
                    Failure::TargetChanged => ("export.target_changed", None),
                    Failure::TargetSymlink => ("export.target_symlink", None),
                    Failure::TargetAppeared => ("export.target_appeared", None),
                    Failure::AtomicUnsupported => ("export.atomic_unsupported", None),
                    Failure::Source => ("export.unavailable", None),
                    Failure::V2Sh4 => ("export.v2_sh4", None),
                    Failure::Extension => ("export.bad_extension", None),
                    Failure::Encode(e) => ("export.encode_error", Some(e)),
                    Failure::Io(e) => ("export.write_error", Some(e)),
                    Failure::Worker => ("export.failed", None),
                    Failure::ConflictingOptions => ("export.conflicting_options", None),
                    Failure::Cancelled => unreachable!(),
                };
                row.reason = Some(key);
                self.details = Some(row.id);
                let format = match row.draft.format {
                    Format::Ply => "binary PLY",
                    Format::SogV2 => "SOG v2",
                    Format::SogV3 => "SOG v3",
                };
                let mut fields = json!({
                    "source": "export",
                    "version": row.version,
                    "format": format,
                    "path": row.draft.path,
                    "reason": key
                });
                if let Some(detail) = detail {
                    fields["detail"] = json!(detail);
                }
                State::Failed(Diagnostic::new(Problem::Runtime, fields))
            }
        };
        self.queue.finish(row.id, state, Instant::now());
    }

    fn dialog(&mut self, ctx: &egui::Context, language: Language) {
        let Some(id) = self.details else { return };
        let Some(State::Failed(failure)) = self.queue.get(id).map(|job| job.state()) else {
            self.details = None;
            return;
        };
        let tr = |key| i18n::text(key, language).unwrap();
        let key = self
            .rows
            .iter()
            .find(|row| row.id == id)
            .unwrap()
            .reason
            .unwrap();
        let response = egui::Modal::new(egui::Id::new("export.failure")).show(ctx, |ui| {
            ui.set_max_width(480.);
            ui.heading(tr("export.failed"));
            ui.label(tr(key));
            egui::ScrollArea::vertical()
                .max_height(170.)
                .show(ui, |ui| {
                    ui.monospace(failure.details());
                });
            ui.horizontal(|ui| {
                if ui.button(tr("export.copy_details")).clicked() {
                    ctx.copy_text(failure.details());
                }
                if ui.button(tr("action.close")).clicked() {
                    ui.close();
                }
            });
        });
        if response.should_close() {
            self.details = None;
        }
    }

    fn cards(&mut self, ui: &mut Ui, language: Language) {
        let tr = |key| i18n::text(key, language).unwrap();
        let mut cancel = false;
        let mut completed = false;
        for row in self.rows.iter().rev() {
            let state = self.queue.get(row.id).unwrap().state();
            completed |= state.terminal();
            let card = egui::Frame::group(ui.style())
                .fill(theme::ELEVATED)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(tr("export.title"));
                        match state {
                            State::Succeeded(_) => {
                                ui.colored_label(theme::SUCCESS, tr("state.completed"));
                                if ui.small_button(tr("export.locate")).clicked() {
                                    self.located = Some(row.id);
                                }
                            }
                            State::Failed(_) => {
                                ui.colored_label(theme::DANGER, tr(row.reason.unwrap()));
                                if ui.small_button(tr("export.details")).clicked() {
                                    self.details = Some(row.id);
                                }
                            }
                            State::Cancelled => {
                                ui.weak(tr("state.canceled"));
                            }
                            State::Stopped => {
                                ui.weak(tr("state.stopped"));
                            }
                            State::Paused => {
                                ui.label(tr("state.paused"));
                            }
                            State::Queued | State::Running | State::Cancelling => {
                                let p = self.active.as_ref().unwrap().progress();
                                let key = match p.stage {
                                    Stage::Encoding => "export.encoding",
                                    Stage::Writing => "export.writing",
                                    Stage::Publishing => "export.publishing",
                                    Stage::Cancelling => "loading.cancelling",
                                };
                                ui.label(tr(key));
                                ui.add(
                                    egui::ProgressBar::new(f32::from(p.percent) / 100.)
                                        .desired_width(140.)
                                        .show_percentage(),
                                );
                                let enabled = matches!(p.stage, Stage::Encoding | Stage::Writing)
                                    && p.result.is_none();
                                let mut response =
                                    ui.add_enabled(enabled, egui::Button::new(tr("export.cancel")));
                                if !enabled {
                                    response =
                                        response.on_disabled_hover_text(tr("export.busy_hint"));
                                }
                                cancel = response.clicked();
                            }
                        }
                        ui.add(egui::Label::new(&row.draft.path).truncate())
                            .on_hover_text(&row.draft.path);
                    });
                    if self.located == Some(row.id) {
                        ui.horizontal_wrapped(|ui| {
                            if ui.button(tr("project.copy_path")).clicked() {
                                ui.ctx().copy_text(row.draft.path.clone());
                            }
                            ui.monospace(&row.draft.path);
                        });
                    }
                });
            if self.focus {
                card.response.scroll_to_me(Some(egui::Align::Min));
                self.focus = false;
            }
        }
        if cancel {
            self.cancel();
        }
        if completed && ui.small_button(tr("export.clear")).clicked() {
            self.queue.clear_completed();
            self.rows.retain(|row| self.queue.get(row.id).is_some());
            self.located = None;
            self.toast = None;
        }
    }
}

impl Studio {
    pub(crate) fn export_active(&self) -> bool {
        self.shell.jobs.exports.active.is_some()
    }

    pub(crate) fn cancel_export(&mut self) {
        self.shell.jobs.exports.cancel();
    }

    pub(crate) fn enqueue_export(
        &mut self,
        version: PointVersion,
        draft: Draft,
        task: Result<Export, Failure>,
    ) {
        let exports = &mut self.shell.jobs.exports;
        let id = exports.queue.enqueue(Kind::Export, Instant::now());
        exports.rows.push(ExportRow {
            id,
            version,
            draft,
            reason: None,
        });
        exports.toast = None;
        exports.focus = true;
        self.export_status = None;
        match task {
            Ok(task) => exports.active = Some(task),
            Err(e) => exports.finish(Err(e)),
        }
    }

    pub(crate) fn poll_export(&mut self, ctx: &egui::Context) {
        let exports = &mut self.shell.jobs.exports;
        let language = self.preferences.language;
        if let Some(task) = &exports.active {
            if let Some(result) = task.progress().result {
                self.export_status = Some(match result {
                    Ok(()) => "menu.export_complete",
                    Err(Failure::Cancelled) => "state.canceled",
                    _ => "menu.export_error",
                });
                exports.finish(result);
                ctx.request_repaint();
            } else {
                ctx.request_repaint_after(Duration::from_millis(16));
            }
        }
        if exports.toast.is_some_and(|until| Instant::now() < until) {
            let path = &exports.rows.last().unwrap().draft.path;
            egui::Area::new(egui::Id::new("studio.export.toast"))
                .anchor(egui::Align2::CENTER_TOP, egui::vec2(0., 48.))
                .order(egui::Order::Foreground)
                .interactable(false)
                .show(ctx, |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.set_max_width(400.);
                        ui.colored_label(
                            theme::SUCCESS,
                            i18n::text("menu.export_complete", language).unwrap(),
                        );
                        ui.add(egui::Label::new(path).truncate());
                    });
                });
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    pub(super) fn export_button(&mut self, ui: &mut Ui) -> bool {
        let exports = &mut self.shell.jobs.exports;
        let Some(task) = &exports.active else {
            return false;
        };
        let p = task.progress();
        let label = i18n::format(
            "export.busy",
            self.preferences.language,
            &[("percent", &p.percent.to_string())],
        )
        .unwrap();
        if ui.button(label).clicked() {
            let chrome = &mut self.shell.chrome;
            if !chrome.layout.tray.open || chrome.layout.tray.tab != Drawer::Tasks {
                chrome.toggle_drawer(Drawer::Tasks);
            }
            exports.focus = true;
            self.shell.jobs.welcome = !self.populated();
        }
        true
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
        tasks.exports.cards(ui, self.preferences.language);
        let language = self.preferences.language;
        let history_only = !tasks.exports.rows.is_empty() && tasks.queue.counts() == (0, 0);
        let mut imports = |ui: &mut Ui| {
            tasks
                .panel
                .show_with_language(ui, &mut tasks.queue, Instant::now(), language)
        };
        let action = if history_only {
            ui.collapsing(
                i18n::text("export.import_history", language).unwrap(),
                &mut imports,
            )
            .body_returned
            .flatten()
        } else {
            imports(ui)
        };
        match action {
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
                }
            }
            _ => {}
        }
        self.input.as_mut().unwrap().load_focused =
            tasks.import.is_some() && tasks.panel.cancel_focus() == tasks.import;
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
    let export = tasks.queue.enqueue(Kind::Export, Instant::now());
    tasks.queue.finish(
        export,
        State::Succeeded(Target::File(path.clone())),
        Instant::now(),
    );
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

#[test]
fn training_task_restarts_with_a_new_shared_job_after_terminal_state() {
    let mut tasks = Tasks::default();
    tasks.sync_training(TrainingSlot::Photos, Some(TrainingTaskState::Running));
    let first = tasks.photos_training.unwrap();
    assert_eq!(tasks.queue.get(first).unwrap().state(), &State::Running);

    tasks.sync_training(TrainingSlot::Photos, Some(TrainingTaskState::Stopped));
    assert_eq!(tasks.queue.get(first).unwrap().state(), &State::Stopped);

    tasks.sync_training(TrainingSlot::Photos, Some(TrainingTaskState::Running));
    let second = tasks.photos_training.unwrap();
    assert_ne!(first, second);
    assert_eq!(tasks.queue.get(second).unwrap().state(), &State::Running);
}
