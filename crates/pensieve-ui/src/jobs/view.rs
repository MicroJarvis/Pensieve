use super::{Id, Job, Jobs, Kind, Level, State};
use crate::{i18n, icons::Icon, theme};
use egui::{Button, Context, Key, Modifiers, Rect, RichText, ScrollArea, Ui};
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
    floating_rect: Option<Rect>,
    floating_cancel_rect: Option<Rect>,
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

    pub fn dismiss_diagnostic(&mut self) {
        self.diagnostic = None;
    }

    /// The caller owns the actual shell drawer, including focus restoration.
    pub fn badge(&mut self, ui: &mut Ui, jobs: &Jobs) -> bool {
        let (active, failed) = jobs.counts();
        self.badge_counts(ui, active, failed)
    }

    /// Render one badge from multiple producer queues while keeping the
    /// failed-record log behavior owned by the shared panel.
    pub fn badge_counts(&mut self, ui: &mut Ui, active: usize, failed: usize) -> bool {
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
        self.show_with_language(ui, jobs, now, i18n::Language::En)
    }

    pub fn show_with_language(
        &mut self,
        ui: &mut Ui,
        jobs: &mut Jobs,
        now: Instant,
        language: i18n::Language,
    ) -> Option<Action> {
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
                                Kind::Import => (
                                    Icon::Import,
                                    i18n::text("state.loading", language).unwrap_or("Loading…"),
                                ),
                                Kind::Export => (Icon::Export, "Export"),
                                Kind::Training => (
                                    Icon::Train,
                                    i18n::text("training.title", language).unwrap_or("Training"),
                                ),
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
                                    ui.colored_label(
                                        theme::SUCCESS,
                                        format!(
                                            "✓ {}",
                                            i18n::text("state.completed", language)
                                                .unwrap_or("Completed")
                                        ),
                                    );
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
                                    ui.weak(
                                        i18n::text("state.canceled", language)
                                            .unwrap_or("Canceled"),
                                    );
                                }
                                State::Stopped => {
                                    ui.weak(
                                        i18n::text("state.stopped", language).unwrap_or("Stopped"),
                                    );
                                }
                                State::Paused => {
                                    ui.label(
                                        i18n::text("state.paused", language).unwrap_or("Paused"),
                                    );
                                    let cancel = ui.add_enabled(
                                        job.cancellable(),
                                        Button::new(
                                            i18n::text("loading.cancel", language)
                                                .unwrap_or("Cancel"),
                                        ),
                                    );
                                    if cancel.clicked() {
                                        self.cancel_focus = Some(job.id);
                                        action = Some(Action::Cancel(job.id));
                                    }
                                }
                                State::Cancelling => {
                                    ui.add_enabled(
                                        false,
                                        Button::new(
                                            i18n::text("loading.cancelling", language)
                                                .unwrap_or("Cancelling safely…"),
                                        ),
                                    );
                                }
                                State::Running | State::Queued => {
                                    ui.label(if job.state == State::Queued {
                                        "Queued"
                                    } else {
                                        i18n::text("state.running", language).unwrap_or("Running")
                                    });
                                    let cancel = ui.add_enabled(
                                        job.cancellable(),
                                        Button::new(
                                            i18n::text("loading.cancel", language)
                                                .unwrap_or("Cancel"),
                                        ),
                                    );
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
                            progress(ui, p, language);
                        }
                    });
            });
        }
        action
    }

    /// Draw only the delayed, still-running import card. The Area owns a
    /// foreground interaction region, so clicks inside the card never reach
    /// the viewport and drawing it does not change shell coverage.
    pub fn floating(
        &mut self,
        ctx: &Context,
        jobs: &Jobs,
        now: Instant,
        language: &mut i18n::Language,
    ) -> Option<Action> {
        self.floating_rect = None;
        self.floating_cancel_rect = None;
        let id = jobs
            .records
            .iter()
            .rev()
            .find(|job| !job.state.terminal() && job.visible(now))
            .map(|job| job.id)?;
        let mut action = None;
        let area = egui::Area::new(egui::Id::new("jobs-floating-card"))
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-16., -48.))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_width(328.);
                    ui.set_max_width(328.);
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.strong(i18n::text("state.loading", *language).unwrap_or("Loading…"));
                            if ui
                                .small_button(
                                    match *language {
                                        i18n::Language::En => {
                                            i18n::text("action.language_zh", *language)
                                        }
                                        i18n::Language::Zh => {
                                            i18n::text("action.language_en", *language)
                                        }
                                    }
                                    .unwrap_or("English"),
                                )
                                .clicked()
                            {
                                *language = match *language {
                                    i18n::Language::En => i18n::Language::Zh,
                                    i18n::Language::Zh => i18n::Language::En,
                                };
                            }
                            let mut cancel_clicked = false;
                            if let Some(job) = jobs.get(id) {
                                match job.state() {
                                    State::Cancelling => {
                                        ui.weak(
                                            i18n::text("loading.cancelling", *language)
                                                .unwrap_or("Cancelling safely…"),
                                        );
                                    }
                                    _ => {
                                        ui.label(
                                            i18n::text("state.running", *language)
                                                .unwrap_or("Running"),
                                        );
                                        let cancel = ui.add_enabled(
                                            job.cancellable(),
                                            Button::new(
                                                i18n::text("loading.cancel", *language)
                                                    .unwrap_or("Cancel"),
                                            ),
                                        );
                                        self.floating_cancel_rect = Some(cancel.rect);
                                        if cancel.clicked() {
                                            cancel_clicked = true;
                                        }
                                    }
                                }
                            }
                            if cancel_clicked {
                                action = Some(Action::Cancel(id));
                            }
                        });
                        if let Some(job) = jobs.get(id)
                            && let Some(p) = job.progress()
                        {
                            progress(ui, p, *language);
                        }
                    });
                });
            });
        self.floating_rect = Some(area.response.rect);
        action
    }

    pub fn floating_rect(&self) -> Option<Rect> {
        self.floating_rect
    }

    pub fn floating_cancel_rect(&self) -> Option<Rect> {
        self.floating_cancel_rect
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

fn progress(ui: &mut Ui, p: &Progress, language: i18n::Language) {
    let (stage, done, total) = match p.stage {
        Stage::Reading => (
            i18n::text("loading.reading", language).unwrap_or("Reading"),
            p.bytes,
            p.file_bytes,
        ),
        Stage::Converting => (
            i18n::text("loading.converting", language).unwrap_or("Converting"),
            p.converted as u64,
            p.points as u64,
        ),
        Stage::Uploading => (
            i18n::text("loading.uploading", language).unwrap_or("Uploading"),
            p.uploaded as u64,
            p.points as u64,
        ),
        Stage::Indexing => (
            i18n::text("loading.indexing", language).unwrap_or("Indexing"),
            p.indexed as u64,
            p.points as u64,
        ),
        Stage::Finalizing => ("Finalizing", 0, 0),
        Stage::Finished => return,
    };
    ui.add(
        egui::Label::new(
            RichText::new(format!(
                "{stage} · {} / {} bytes · {} / {} points · {} uploaded · {} GPU bytes reserved",
                p.bytes, p.file_bytes, p.converted, p.points, p.uploaded, p.gpu_reserved
            ))
            .monospace(),
        )
        .wrap(),
    );
    if total > 0 {
        let fraction = done as f32 / total as f32;
        ui.add_sized(
            [ui.available_width(), 18.],
            egui::ProgressBar::new(fraction).text(
                RichText::new(format!("{:.0}% · {done}/{total}", fraction * 100.)).monospace(),
            ),
        );
    }
}
