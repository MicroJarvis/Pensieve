//! The displayed metrics always belong to the image being painted.
use crate::{Registration, register_viewport};
use egui::{TextureId, Ui};
use pensieve_application::RunState;
use pensieve_viewport::{NativeImage, live::Telemetry};
use std::sync::OnceLock;

/// One native registration per pool entry. Release it before the attachment.
pub struct TrainingImage {
    registration: OnceLock<Registration>,
    pub image: NativeImage,
}

impl TrainingImage {
    pub fn new(image: NativeImage) -> Self {
        Self {
            registration: OnceLock::new(),
            image,
        }
    }

    pub fn texture(&self, state: &egui_wgpu::RenderState) -> TextureId {
        let binding = self.registration.get_or_init(|| {
            assert_eq!(self.image.device(), &state.device);
            Registration {
                renderer: state.renderer.clone(),
                id: register_viewport(&mut state.renderer.write(), &self.image),
            }
        });
        assert!(std::sync::Arc::ptr_eq(&binding.renderer, &state.renderer));
        binding.id
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Start,
    Pause,
    Resume,
    Stop,
    Cancel,
    Close,
    BackToBrowse,
    StopAndClose,
}

fn label(key: &str, language: crate::i18n::Language) -> String {
    crate::i18n::text(key, language).unwrap_or(key).to_owned()
}

pub fn panel(
    ui: &mut Ui,
    state: RunState,
    pending: bool,
    sample: Option<Telemetry>,
    error: Option<&str>,
    language: crate::i18n::Language,
) -> Option<Action> {
    ui.painter()
        .rect_filled(ui.max_rect(), 0., ui.visuals().panel_fill);
    let mut action = None;
    ui.horizontal_wrapped(|ui| {
        ui.heading(label("training.title", language));
        ui.label(format!("{state:?}"));
        let controls: &[(&str, Action)] = match state {
            RunState::Running => &[
                ("training.pause", Action::Pause),
                ("training.stop", Action::Stop),
                ("training.cancel", Action::Cancel),
            ],
            RunState::Paused => &[
                ("training.resume", Action::Resume),
                ("training.stop", Action::Stop),
                ("training.cancel", Action::Cancel),
            ],
            _ => &[("training.start", Action::Start)],
        };
        for &(key, command) in controls {
            let response = ui.add_enabled(!pending, egui::Button::new(label(key, language)));
            let response =
                if pending {
                    response.on_disabled_hover_text(error.unwrap_or_else(|| {
                        crate::i18n::text("training.pending", language).unwrap()
                    }))
                } else {
                    response
                };
            if response.clicked() {
                action = Some(command);
            }
        }
        if ui.button(label("training.browse", language)).clicked() {
            action = Some(Action::BackToBrowse);
        }
        if matches!(state, RunState::Running | RunState::Paused)
            && ui.button(label("training.stop_close", language)).clicked()
        {
            action = Some(Action::StopAndClose);
        }
        if !matches!(state, RunState::Running | RunState::Paused)
            && ui.button(label("training.close", language)).clicked()
        {
            action = Some(Action::Close);
        }
    });
    ui.label(label("training.preview_hint", language));
    ui.horizontal_wrapped(|ui| {
        let step = sample
            .map(|v| v.step.to_string())
            .unwrap_or_else(|| "—".into());
        let loss = sample
            .and_then(|v| v.loss)
            .filter(|v| v.is_finite())
            .map(|v| format!("{v:.6}"))
            .unwrap_or_else(|| "—".into());
        let time = sample
            .map(|v| format!("{:.2} s", v.elapsed.as_secs_f64()))
            .unwrap_or_else(|| "—".into());
        ui.monospace(format!("{} {step}", label("training.step", language)));
        ui.monospace(format!("{} {loss}", label("training.loss", language)));
        ui.monospace(format!("{} {time}", label("training.elapsed", language)));
    });
    if let Some(message) = error {
        ui.colored_label(ui.visuals().error_fg_color, message);
    }
    action
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, RawInput, Shape};
    #[test]
    fn controls_follow_state_and_empty_loss_is_not_zero() {
        for (state, label, expected) in [
            (RunState::Configured, "Start", Action::Start),
            (RunState::Running, "Pause", Action::Pause),
            (RunState::Paused, "Resume", Action::Resume),
            (RunState::Paused, "Stop", Action::Stop),
            (RunState::Running, "Cancel", Action::Cancel),
            (RunState::Failed, "Start", Action::Start),
        ] {
            let ctx = Context::default();
            let draw = |events, pending| {
                let mut clicked = None;
                let mut output = ctx.run_ui(
                    RawInput {
                        events,
                        ..Default::default()
                    },
                    |ui| {
                        clicked = panel(ui, state, pending, None, None, crate::i18n::Language::En);
                    },
                );
                output.textures_delta.clear();
                (clicked, output)
            };
            let (_, output) = draw(vec![], false);
            let find = |label: &str| {
                output
                    .shapes
                    .iter()
                    .find_map(|s| match &s.shape {
                        Shape::Text(t) if t.galley.text() == label => {
                            Some(t.visual_bounding_rect().center())
                        }
                        _ => None,
                    })
                    .unwrap()
            };
            find("Loss —");
            let pos = find(label);
            let button = |pressed| Event::PointerButton {
                pos,
                pressed,
                button: egui::PointerButton::Primary,
                modifiers: Default::default(),
            };
            let click = || vec![Event::PointerMoved(pos), button(true), button(false)];
            assert_eq!(draw(click(), true).0, None);
            draw(vec![], false);
            assert_eq!(draw(click(), false).0, Some(expected));
        }
    }
}
