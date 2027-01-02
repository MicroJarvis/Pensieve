//! Project startup is read-only until the user chooses a verified generation.
use egui::Ui;
use pensieve_application::save_generation::{
    Coordinator, ProjectEditor, Recovery, RecoveryBackend, Report, Source,
};
use std::{path::Path, time::Duration};

fn text(key: &str, language: crate::i18n::Language) -> &'static str {
    crate::i18n::text(key, language).expect("project UI i18n key")
}

fn formatted(key: &str, language: crate::i18n::Language, values: &[(&str, &str)]) -> String {
    crate::i18n::format(key, language, values).expect("project UI i18n key")
}

enum Choice {
    Inspect,
    Cancel,
    Open(i64),
}

fn recovery_panel<B: RecoveryBackend>(
    ui: &mut Ui,
    inspection: &Recovery<B>,
    language: crate::i18n::Language,
) -> Option<Choice> {
    let report = inspection.report();
    let mut action = None;
    ui.heading(text("project.recovery_title", language));
    if report.read_only() {
        ui.colored_label(
            ui.visuals().error_fg_color,
            text("project.recovery_read_only", language),
        );
    } else if !report.current_healthy() {
        ui.label(text("project.recovery_current_missing", language));
    } else if report
        .candidates
        .iter()
        .any(|c| c.current && c.source == Some(Source::Auto))
    {
        ui.label(text("project.recovery_autosave", language));
    }
    if report.current_healthy() && report.candidates.iter().any(|c| !c.current && c.healthy) {
        ui.label(text("project.recovery_previous_hint", language));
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
            Some(Source::Auto) => text("project.recovery_autosave_label", language),
            Some(Source::Close) => text("project.recovery_close_label", language),
            Some(Source::Manual) => text("project.recovery_manual_label", language),
            None => text("project.recovery_legacy_label", language),
        };
        let time = candidate.unix_ms.map_or_else(
            || text("project.recovery_time_unknown", language).into(),
            timestamp,
        );
        let position = if candidate.current {
            text("project.recovery_current_label", language)
        } else {
            text("project.recovery_previous_label", language)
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
            ui.label(text("project.recovery_verified", language));
            let label = if candidate.current {
                text("project.recovery_open_current", language)
            } else {
                text("project.recovery_previous", language)
            };
            if ui.button(label).clicked() {
                action = Some(Choice::Open(candidate.generation));
            }
        } else {
            ui.colored_label(
                ui.visuals().error_fg_color,
                text("project.recovery_damaged", language),
            );
        }
    }
    ui.horizontal(|ui| {
        if ui
            .button(text("project.recovery_inspect", language))
            .clicked()
        {
            action = Some(Choice::Inspect);
        }
        if ui.button(text("exit.cancel", language)).clicked() {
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
    language: crate::i18n::Language,
}

impl<B: RecoveryBackend> Default for Desktop<B> {
    fn default() -> Self {
        Self {
            state: State::Browse,
            path: String::new(),
            name: String::new(),
            next_save: 0.,
            error: None,
            language: Default::default(),
        }
    }
}

impl<B: RecoveryBackend> Desktop<B> {
    pub fn set_language(&mut self, language: crate::i18n::Language) {
        self.language = language;
    }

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
        self.show_with_language(ui, crate::i18n::Language::En)
    }

    pub fn show_with_language(&mut self, ui: &mut Ui, language: crate::i18n::Language) -> bool {
        self.set_language(language);
        let now = ui.input(|i| i.time);
        let closing = ui.input(|i| i.viewport().close_requested());
        let action = match &mut self.state {
            State::Browse => {
                ui.heading(text("project.open_title", self.language));
                ui.label(text("project.path_hint", self.language));
                ui.text_edit_singleline(&mut self.path);
                if ui.button(text("project.check", self.language)).clicked() {
                    let path = self.path.clone();
                    self.check(Path::new(&path));
                }
                if ui.button(text("exit.cancel", self.language)).clicked() {
                    return false;
                }
                None
            }
            State::Choose(view) => recovery_panel(ui, view, self.language),
            State::Inspect(view) => {
                ui.heading(text("project.read_only_diagnostics", self.language));
                if ui.button(text("project.back", self.language)).clicked() {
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
                ui.heading(text("project.editor_title", self.language));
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
                    for (key, redo) in [("project.undo", false), ("project.redo", true)] {
                        let label = text(key, self.language);
                        if ui.button(label).clicked() {
                            self.error = save.session_mut().history_step(redo).err();
                        }
                    }
                });
                let manual_button = ui
                    .add_enabled(
                        !invalid,
                        egui::Button::new(text("project.save", self.language)),
                    )
                    .on_disabled_hover_text(text("project.invalid_name", self.language));
                let manual = manual_button.clicked()
                    || (!invalid
                        && ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::S)));
                let close = ui.button(text("project.close", self.language)).clicked() || closing;
                if manual || (!close && !invalid && now >= self.next_save) {
                    self.next_save = now + PERIOD;
                    let source = if manual { Source::Manual } else { Source::Auto };
                    self.error = save.request(source).err().map(|e| e.to_string());
                }
                if close {
                    if invalid {
                        self.error = Some(text("project.invalid_name", self.language).into());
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
                    ui.label(formatted(
                        "project.saving_generation",
                        self.language,
                        &[("id", &id.to_string())],
                    ));
                    if ui
                        .button(text("project.cancel_save", self.language))
                        .clicked()
                    {
                        save.cancel();
                    }
                    ui.ctx().request_repaint_after(Duration::from_millis(16));
                } else {
                    ui.label(if save.is_dirty() || invalid {
                        text("project.dirty", self.language)
                    } else {
                        text("project.saved", self.language)
                    });
                    if !invalid {
                        ui.ctx().request_repaint_after(Duration::from_secs_f64(
                            (self.next_save - now).max(0.0),
                        ));
                    }
                }
                ui.weak(text("project.autosave_hint", self.language));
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
