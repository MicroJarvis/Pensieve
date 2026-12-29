//! Project startup is read-only until the user chooses a verified generation.
use egui::Ui;
use pensieve_application::save_generation::{
    Coordinator, ProjectEditor, Recovery, RecoveryBackend, Report, Source,
};
use std::{path::Path, time::Duration};

enum Choice {
    Inspect,
    Cancel,
    Open(i64),
}

fn recovery_panel<B: RecoveryBackend>(ui: &mut Ui, inspection: &Recovery<B>) -> Option<Choice> {
    let report = inspection.report();
    let mut action = None;
    ui.heading("Project recovery");
    if report.read_only() {
        ui.colored_label(
            ui.visuals().error_fg_color,
            "No verified generation. Read only.",
        );
    } else if !report.current_healthy() {
        ui.label("Current version unavailable. Recovering replaces the project pointer.");
    } else if report
        .candidates
        .iter()
        .any(|c| c.current && c.source == Some(Source::Auto))
    {
        ui.label("An autosave is available. Choose which version to open.");
    }
    if report.current_healthy() && report.candidates.iter().any(|c| !c.current && c.healthy) {
        ui.label("Recover previous makes that version current. Open current leaves both versions in place.");
    }
    for message in &report.diagnostics {
        if !report
            .candidates
            .iter()
            .any(|c| c.diagnostic.as_ref() == Some(message))
        {
            ui.label(message);
        }
    }
    for candidate in &report.candidates {
        ui.separator();
        let source = match candidate.source {
            Some(Source::Auto) => "Autosave",
            Some(Source::Close) => "Saved on close",
            Some(Source::Manual) => "Manual · stable",
            None => "Legacy",
        };
        let time = candidate
            .unix_ms
            .map_or_else(|| "Time unknown".into(), timestamp);
        let position = if candidate.current {
            "Current"
        } else {
            "Previous"
        };
        ui.strong(format!(
            "{position} #{} · {source} · {time}",
            candidate.generation
        ));
        if let Some(name) = &candidate.name {
            ui.label(name);
        }
        if let Some(message) = &candidate.diagnostic {
            ui.colored_label(ui.visuals().error_fg_color, message);
        }
        if candidate.healthy {
            ui.label("Verified");
            let label = if candidate.current {
                "Open current"
            } else {
                "Recover previous"
            };
            if ui.button(label).clicked() {
                action = Some(Choice::Open(candidate.generation));
            }
        } else {
            ui.colored_label(ui.visuals().error_fg_color, "Damaged");
        }
    }
    ui.horizontal(|ui| {
        if ui.button("Inspect read-only").clicked() {
            action = Some(Choice::Inspect);
        }
        if ui.button("Cancel").clicked() {
            action = Some(Choice::Cancel);
        }
    });
    action
}

const PERIOD: f64 = 30.0;

// Gregorian UTC, without a platform timezone or a dependency on a date library.
fn timestamp(ms: u64) -> String {
    let seconds = ms / 1000;
    let days = seconds / 86400;
    let mut year = 1970 + 400 * (days / 146097);
    let mut day = days % 146097;
    let leap = |y: u64| y.is_multiple_of(4) && (!y.is_multiple_of(100) || y.is_multiple_of(400));
    loop {
        let length = if leap(year) { 366 } else { 365 };
        if day < length {
            break;
        }
        day -= length;
        year += 1;
    }
    let february = if leap(year) { 29 } else { 28 };
    let mut month = 1;
    for length in [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
        if day < length {
            break;
        }
        day -= length;
        month += 1;
    }
    format!(
        "{year:04}-{month:02}-{:02} {:02}:{:02}:{:02}.{:03} UTC",
        day + 1,
        seconds / 3600 % 24,
        seconds / 60 % 60,
        seconds % 60,
        ms % 1000
    )
}

enum State<B: RecoveryBackend> {
    Browse,
    Choose(Recovery<B>),
    Inspect(Recovery<B>),
    Edit(Box<Coordinator<B::Session>>),
}

/// The Studio project mode is independent of loose asset preview and training.
pub struct Desktop<B: RecoveryBackend> {
    state: State<B>,
    path: String,
    name: String,
    next_save: f64,
    error: Option<String>,
}

impl<B: RecoveryBackend> Default for Desktop<B> {
    fn default() -> Self {
        Self {
            state: State::Browse,
            path: String::new(),
            name: String::new(),
            next_save: 0.,
            error: None,
        }
    }
}

impl<B: RecoveryBackend> Desktop<B> {
    pub fn startup(path: &Path) -> Self {
        let mut panel = Self {
            path: path.display().to_string(),
            ..Self::default()
        };
        panel.check(path);
        panel
    }

    fn check(&mut self, path: &Path) {
        match Recovery::check(path) {
            Ok(view) => {
                self.state = State::Choose(view);
                self.error = None;
            }
            Err(e) => self.error = Some(e),
        }
    }

    pub fn report(&self) -> Option<&Report> {
        match &self.state {
            State::Choose(view) | State::Inspect(view) => Some(view.report()),
            _ => None,
        }
    }

    /// Returns false only after a safe close or a read-only cancellation.
    pub fn show(&mut self, ui: &mut Ui) -> bool {
        let now = ui.input(|i| i.time);
        let closing = ui.input(|i| i.viewport().close_requested());
        let action = match &mut self.state {
            State::Browse => {
                ui.heading("Open project");
                ui.label("Path to .pensieve directory");
                ui.text_edit_singleline(&mut self.path);
                if ui.button("Check project").clicked() {
                    let path = self.path.clone();
                    self.check(Path::new(&path));
                }
                if ui.button("Cancel").clicked() {
                    return false;
                }
                None
            }
            State::Choose(view) => recovery_panel(ui, view),
            State::Inspect(view) => {
                ui.heading("Read-only diagnostics");
                if ui.button("Back").clicked() {
                    let State::Inspect(view) = std::mem::replace(&mut self.state, State::Browse)
                    else {
                        unreachable!()
                    };
                    self.state = State::Choose(view);
                } else {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.monospace(serde_json::to_string_pretty(view.report()).unwrap());
                    });
                }
                None
            }
            State::Edit(save) => {
                ui.heading("Project");
                ui.label(&self.path);
                ui.label(save.session().scene_summary());
                if ui.text_edit_singleline(&mut self.name).changed() {
                    self.error = save
                        .session_mut()
                        .rename(&self.name)
                        .err()
                        .map(|e| e.to_string());
                }
                let invalid = self.name != save.session().name();
                ui.horizontal(|ui| {
                    for (label, redo) in [("Undo", false), ("Redo", true)] {
                        if ui.button(label).clicked() {
                            self.error = save.session_mut().history_step(redo).err();
                        }
                    }
                });
                let manual = ui
                    .add_enabled(!invalid, egui::Button::new("Save"))
                    .clicked()
                    || (!invalid
                        && ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::S)));
                let close = ui.button("Close project").clicked() || closing;
                if manual || (!close && !invalid && now >= self.next_save) {
                    self.next_save = now + PERIOD;
                    let source = if manual { Source::Manual } else { Source::Auto };
                    self.error = save.request(source).err().map(|e| e.to_string());
                }
                if close {
                    if invalid {
                        self.error = Some("Enter a valid project name before closing.".into());
                    } else if !manual || self.error.is_none() {
                        match save.close() {
                            Ok(()) => return false,
                            Err(e) => self.error = Some(e.to_string()),
                        }
                    }
                    ui.ctx()
                        .send_viewport_cmd(egui::ViewportCommand::CancelClose);
                }
                if let Err(e) = save.poll() {
                    self.error = Some(e.to_string());
                }
                if let Some(id) = save.generation_in_flight() {
                    ui.label(format!("Saving #{id}"));
                    if ui.button("Cancel save").clicked() {
                        save.cancel();
                    }
                    ui.ctx().request_repaint_after(Duration::from_millis(16));
                } else {
                    ui.label(if save.is_dirty() || invalid {
                        "Unsaved changes"
                    } else {
                        "Saved"
                    });
                    if !invalid {
                        ui.ctx().request_repaint_after(Duration::from_secs_f64(
                            (self.next_save - now).max(0.0),
                        ));
                    }
                }
                ui.weak("Autosave every 30 seconds. Closing saves a recovery point. Save creates a stable version.");
                None
            }
        };
        match action {
            Some(Choice::Cancel) => return false,
            Some(Choice::Inspect) => {
                if let State::Choose(view) = std::mem::replace(&mut self.state, State::Browse) {
                    self.state = State::Inspect(view);
                }
            }
            Some(Choice::Open(id)) => {
                if let State::Choose(view) = &self.state {
                    match view.recover(id).and_then(B::into_editor) {
                        Ok(save) => {
                            self.name = save.session().name().to_owned();
                            self.state = State::Edit(Box::new(save));
                            self.next_save = now + PERIOD;
                            self.error = None;
                        }
                        Err(e) => self.error = Some(e),
                    }
                }
            }
            None => {}
        }
        if let Some(e) = &self.error {
            ui.colored_label(ui.visuals().error_fg_color, e);
        }
        true
    }
}
