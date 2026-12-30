use super::{Id, Job, Jobs, Kind, Level, State};
use crate::{icons::Icon, theme};
use egui::{Button, Context, Key, Modifiers, RichText, ScrollArea, Ui};
use pensieve_application::loading::{Progress, Stage};
use std::time::Instant;

#[derive(Default)]
pub struct Panel {
    diagnostic: Option<Id>,
    show_log: bool,
    level: Option<Level>,
    keyword: String,
    show_quick: bool,
    cancel_focus: Option<Id>,
}

pub enum Action {
    Cancel(Id),
    Locate(Id),
}

impl Panel {
    pub fn inspect(&mut self, id: Id) {
        self.diagnostic = Some(id);
    }

    pub fn covered(&self) -> bool {
        self.diagnostic.is_some()
    }

    /// The caller owns the actual shell drawer, including focus restoration.
    pub fn badge(&mut self, ui: &mut Ui, jobs: &Jobs) -> bool {
        let (active, failed) = jobs.counts();
        let mut clicked = false;
        if active > 0 {
            clicked |= ui
                .small_button(RichText::new(format!("{active} active")).color(theme::SUCCESS))
                .clicked();
        }
        if failed > 0
            && ui
                .small_button(RichText::new(format!("{failed} failed")).color(theme::DANGER))
                .clicked()
        {
            self.show_log = true;
            clicked = true;
        }
        clicked
    }

    pub fn cancel_focus(&self) -> Option<Id> {
        self.cancel_focus
    }

    pub fn show(&mut self, ui: &mut Ui, jobs: &mut Jobs, now: Instant) -> Option<Action> {
        self.cancel_focus = None;
        let mut action = None;
        ui.horizontal_wrapped(|ui| {
            ui.heading("Tasks");
            ui.toggle_value(&mut self.show_log, "Diagnostics");
            if jobs.records.iter().any(|j| j.state.terminal()) {
                if ui.small_button("Clear completed").clicked() {
                    jobs.clear_completed();
                }
                if jobs
                    .records
                    .iter()
                    .any(|j| j.state.terminal() && !j.visible(now))
                {
                    ui.checkbox(&mut self.show_quick, "Quick history");
                }
            }
        });
        if self.show_log {
            self.log(ui, jobs);
        }
        if jobs.records.is_empty() {
            ui.weak("No tasks");
        }
        for job in jobs.records.iter().rev() {
            if !job.visible(now) && !(self.show_quick && job.state.terminal()) {
                continue;
            }
            ui.push_id(job.id.0, |ui| {
                egui::Frame::group(ui.style())
                    .fill(theme::ELEVATED)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let (icon, title) = match job.kind {
                                Kind::Import => (Icon::Import, "Import"),
                                Kind::Export => (Icon::Export, "Export"),
                                Kind::Runtime => (Icon::Tasks, "Operation"),
                            };
                            let (rect, _) = ui.allocate_exact_size(
                                egui::Vec2::splat(theme::ICON_SIZE),
                                egui::Sense::hover(),
                            );
                            icon.paint(
                                ui.painter(),
                                rect.center(),
                                theme::ICON_SIZE,
                                theme::PRIMARY,
                            );
                            ui.strong(format!("{title} #{}", job.id.0));
                            match &job.state {
                                State::Succeeded(_) => {
                                    ui.colored_label(theme::SUCCESS, "✓ Succeeded");
                                    if ui.small_button("Locate result").clicked() {
                                        action = Some(Action::Locate(job.id));
                                    }
                                }
                                State::Failed(error) => {
                                    ui.colored_label(theme::DANGER, error.summary());
                                    if ui.small_button("View reason").clicked() {
                                        self.inspect(job.id);
                                    }
                                }
                                State::Cancelled => {
                                    ui.weak("Cancelled");
                                }
                                State::Cancelling => {
                                    ui.add_enabled(false, Button::new("Cancelling safely…"));
                                }
                                State::Running | State::Queued => {
                                    ui.label(if job.state == State::Queued {
                                        "Queued"
                                    } else {
                                        "Running"
                                    });
                                    let cancel =
                                        ui.add_enabled(job.cancellable(), Button::new("Cancel"));
                                    if cancel.has_focus() && job.cancellable() {
                                        self.cancel_focus = Some(job.id);
                                    }
                                    if cancel.clicked() {
                                        action = Some(Action::Cancel(job.id));
                                    }
                                }
                            }
                        });
                        if let Some(p) = job.progress().filter(|_| !job.state.terminal()) {
                            progress(ui, p);
                        }
                    });
            });
        }
        action
    }

    /// Draw only the delayed, still-running import card. The Area owns a
    /// foreground interaction region, so clicks inside the card never reach
    /// the viewport and drawing it does not change shell coverage.
    pub fn floating(&mut self, ctx: &Context, jobs: &Jobs, now: Instant) -> Option<Action> {
        let id = jobs
            .records
            .iter()
            .rev()
            .find(|job| !job.state.terminal() && job.visible(now))
            .map(|job| job.id)?;
        let mut action = None;
        egui::Area::new(egui::Id::new("jobs-floating-card"))
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-16., -16.))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_min_width(300.);
                    ui.allocate_rect(ui.max_rect(), egui::Sense::click());
                    ui.horizontal(|ui| {
                        ui.strong("Import");
                        if let Some(job) = jobs.get(id) {
                            match job.state() {
                                State::Cancelling => {
                                    ui.weak("Cancelling safely…");
                                }
                                _ => {
                                    ui.label("Running");
                                    let cancel =
                                        ui.add_enabled(job.cancellable(), Button::new("Cancel"));
                                    if cancel.clicked() {
                                        action = Some(Action::Cancel(id));
                                    }
                                }
                            }
                            if let Some(p) = job.progress() {
                                progress(ui, p);
                            }
                        }
                    });
                });
            });
        action
    }

    fn log(&mut self, ui: &mut Ui, jobs: &Jobs) {
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.level, None, "All");
            for (level, name) in [
                (Level::Info, "Info"),
                (Level::Warning, "Warning"),
                (Level::Error, "Error"),
            ] {
                ui.selectable_value(&mut self.level, Some(level), name);
            }
            ui.add(
                egui::TextEdit::singleline(&mut self.keyword)
                    .hint_text("Filter details")
                    .desired_width(140.),
            );
        });
        let lines: Vec<_> = jobs
            .log
            .filter(self.level, &self.keyword)
            .map(|(_, text)| text)
            .collect();
        if ui.small_button("Copy filtered log").clicked() {
            ui.ctx().copy_text(lines.join("\n"));
        }
        ScrollArea::vertical()
            .id_salt("job-log")
            .max_height(110.)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for text in lines {
                    ui.monospace(text);
                }
            });
    }

    /// DLG-08 is the only layer consuming its dismissal. The dispatcher
    /// has already suppressed repeats, IME confirmation and captured gestures.
    pub fn dialog(&mut self, ctx: &Context, jobs: &Jobs) {
        let Some(id) = self.diagnostic else { return };
        let Some(State::Failed(error)) = jobs.get(id).map(Job::state) else {
            self.diagnostic = None;
            return;
        };
        let response = egui::Modal::new(egui::Id::new(("job-error", id.0))).show(ctx, |ui| {
            ui.set_max_width(440.);
            ui.heading("Task failed");
            ui.label(error.summary());
            ui.collapsing("Technical details", |ui| {
                ScrollArea::vertical().max_height(180.).show(ui, |ui| {
                    ui.monospace(error.details());
                });
            });
            ui.horizontal(|ui| {
                if ui.button("Copy details").clicked() {
                    ctx.copy_text(error.details());
                }
                if ui.button("Close").clicked() {
                    ui.close();
                }
            });
        });
        if response.should_close()
            || (response.is_top_modal
                && !response.any_popup_open
                && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter)))
        {
            self.diagnostic = None;
        }
    }
}

fn progress(ui: &mut Ui, p: &Progress) {
    let (stage, done, total) = match p.stage {
        Stage::Reading => ("Reading", p.bytes, p.file_bytes),
        Stage::Converting => ("Converting", p.converted as u64, p.points as u64),
        Stage::Uploading => ("Uploading", p.uploaded as u64, p.points as u64),
        Stage::Indexing => ("Indexing", p.indexed as u64, p.points as u64),
        Stage::Finalizing => ("Finalizing", 0, 0),
        Stage::Finished => return,
    };
    ui.monospace(format!(
        "{stage} · {} / {} bytes · {} / {} points · {} uploaded · {} GPU bytes reserved",
        p.bytes, p.file_bytes, p.converted, p.points, p.uploaded, p.gpu_reserved
    ));
    if total > 0 {
        let fraction = done as f32 / total as f32;
        ui.add(
            egui::ProgressBar::new(fraction).text(
                RichText::new(format!("{:.0}% · {done}/{total}", fraction * 100.)).monospace(),
            ),
        );
    }
}
