//! Shared leave-workbench guard state machine and modal.
use crate::i18n::{self, Language};
use egui::{Button, Id, Key, Modal};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExitIntent {
    CloseWindow,
    NewProject,
    OpenProject,
    Welcome,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PendingExit {
    pub intent: ExitIntent,
    pub dirty: bool,
    pub active_task: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GuardDecision {
    Allow,
    Blocked(PendingExit),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExitAction {
    Save,
    Discard,
    Cancel,
}

#[derive(Default, Debug)]
pub struct ExitGuard {
    pending: Option<PendingExit>,
    error: Option<&'static str>,
}

impl ExitGuard {
    pub fn pending(&self) -> Option<PendingExit> {
        self.pending
    }

    pub fn error(&self) -> Option<&'static str> {
        self.error
    }

    pub fn set_error(&mut self, key: &'static str) {
        self.error = Some(key);
    }

    pub fn clear_error(&mut self) {
        self.error = None;
    }

    pub fn request(&mut self, intent: ExitIntent, dirty: bool, active_task: bool) -> GuardDecision {
        if !dirty && !active_task {
            return GuardDecision::Allow;
        }
        let pending = PendingExit {
            intent,
            dirty,
            active_task,
        };
        self.pending = Some(pending);
        self.error = None;
        GuardDecision::Blocked(pending)
    }

    pub fn clear(&mut self) {
        self.pending = None;
        self.error = None;
    }

    pub fn take(&mut self) -> Option<PendingExit> {
        self.pending.take()
    }

    /// Draw the stable foreground modal. The caller performs the selected action.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        language: Language,
        save: SaveAvailability,
    ) -> Option<ExitAction> {
        let pending = self.pending?;
        let mut action = None;
        let response = Modal::new(Id::new("pensieve.exit_guard")).show(ctx, |ui| {
            ui.set_max_width(500.);
            ui.heading(i18n::text("exit.title", language).unwrap());
            if pending.active_task {
                ui.label(i18n::text("exit.active_task", language).unwrap());
            }
            if pending.dirty {
                ui.label(i18n::text("exit.unsaved", language).unwrap());
            }
            if let Some(error) = self.error {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    i18n::text(error, language).unwrap(),
                );
            }
            ui.horizontal(|ui| {
                let save_button = ui.add_enabled(
                    save.enabled,
                    Button::new(i18n::text("exit.save_leave", language).unwrap()),
                );
                if !save.enabled {
                    save_button.on_disabled_hover_text(i18n::text(save.reason, language).unwrap());
                } else if save_button.clicked() {
                    action = Some(ExitAction::Save);
                }
                if ui
                    .button(i18n::text("exit.discard_leave", language).unwrap())
                    .clicked()
                {
                    action = Some(ExitAction::Discard);
                }
                if ui
                    .button(i18n::text("exit.cancel", language).unwrap())
                    .clicked()
                {
                    action = Some(ExitAction::Cancel);
                }
            });
        });
        if response.should_close() {
            Some(ExitAction::Cancel)
        } else {
            action
        }
    }

    pub fn consume_escape(ctx: &egui::Context) -> bool {
        ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Escape))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SaveAvailability {
    pub enabled: bool,
    pub reason: &'static str,
}

impl SaveAvailability {
    pub const fn enabled() -> Self {
        Self {
            enabled: true,
            reason: "exit.save_unavailable",
        }
    }

    pub const fn disabled(reason: &'static str) -> Self {
        Self {
            enabled: false,
            reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_requests_pass_through_and_blocked_requests_remain_pending() {
        let mut guard = ExitGuard::default();
        assert_eq!(
            guard.request(ExitIntent::CloseWindow, false, false),
            GuardDecision::Allow
        );
        assert_eq!(
            guard.request(ExitIntent::Welcome, true, false),
            GuardDecision::Blocked(PendingExit {
                intent: ExitIntent::Welcome,
                dirty: true,
                active_task: false,
            })
        );
        assert_eq!(guard.pending().unwrap().intent, ExitIntent::Welcome);
        guard.clear();
        assert!(guard.pending().is_none());
    }

    #[test]
    fn active_task_blocks_even_when_clean() {
        let mut guard = ExitGuard::default();
        let decision = guard.request(ExitIntent::NewProject, false, true);
        assert!(matches!(
            decision,
            GuardDecision::Blocked(PendingExit {
                active_task: true,
                dirty: false,
                ..
            })
        ));
    }

    #[test]
    fn catalog_has_complete_exit_copy() {
        crate::i18n::validate_catalog().unwrap();
        for key in [
            "exit.title",
            "exit.save_leave",
            "exit.discard_leave",
            "exit.cancel",
            "exit.save_failed",
        ] {
            assert!(crate::i18n::text(key, Language::En).is_some());
            assert!(crate::i18n::text(key, Language::Zh).is_some());
        }
    }
}
