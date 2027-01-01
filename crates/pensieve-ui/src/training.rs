//! The displayed metrics always belong to the image being painted.
use crate::{Registration, register_viewport};
use egui::{Color32, Sense, TextureId, Ui, vec2};
use pensieve_application::RunState;
use pensieve_viewport::{NativeImage, live::Telemetry};
use std::{sync::OnceLock, time::Duration};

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

/// One exact training sample retained for lookup and hover inspection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TelemetryPoint {
    pub step: u32,
    pub loss: Option<f32>,
    pub elapsed: Duration,
}

impl From<Telemetry> for TelemetryPoint {
    fn from(sample: Telemetry) -> Self {
        Self {
            step: sample.step,
            loss: sample.loss,
            elapsed: sample.elapsed,
        }
    }
}

/// A min/max bucket used by the renderer. Raw samples remain available in the
/// curve, while the paint path only receives a bounded number of buckets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TelemetryEnvelope {
    pub first_step: u32,
    pub last_step: u32,
    pub min_loss: Option<f32>,
    pub max_loss: Option<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct TelemetryCurve {
    raw: Vec<TelemetryPoint>,
    cached_width: usize,
    cached: Vec<TelemetryEnvelope>,
}

impl TelemetryCurve {
    pub fn push(&mut self, sample: Telemetry) {
        let point: TelemetryPoint = sample.into();
        match self.raw.binary_search_by_key(&point.step, |p| p.step) {
            Ok(index) => self.raw[index] = point,
            Err(index) => self.raw.insert(index, point),
        }
        self.cached_width = 0;
        self.cached.clear();
    }

    pub fn len(&self) -> usize {
        self.raw.len()
    }

    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// Return the exact raw sample for a step, including a missing loss.
    pub fn raw_step(&self, step: u32) -> Option<TelemetryPoint> {
        self.raw
            .binary_search_by_key(&step, |point| point.step)
            .ok()
            .map(|index| self.raw[index])
    }

    /// Map an x coordinate in a plot of `width` logical pixels to an exact
    /// raw sample. The caller can use the returned step for hover readback.
    pub fn hover(&self, x: f32, width: f32) -> Option<TelemetryPoint> {
        let first = self.raw.first()?;
        let last = self.raw.last()?;
        let ratio = (x / width.max(1.)).clamp(0., 1.);
        let step =
            first.step as f64 + (last.step.saturating_sub(first.step) as f64 * f64::from(ratio));
        let target = step.round() as u32;
        self.raw_step(target).or_else(|| {
            let index = self
                .raw
                .binary_search_by_key(&target, |point| point.step)
                .unwrap_or_else(|index| index.min(self.raw.len().saturating_sub(1)));
            self.raw.get(index).copied()
        })
    }

    /// Build or reuse a min/max envelope no wider than the requested plot.
    /// This is the only representation consumed by the paint path.
    pub fn envelope(&mut self, width: usize) -> &[TelemetryEnvelope] {
        let width = width.max(1);
        if self.cached_width == width && !self.cached.is_empty() {
            return &self.cached;
        }
        self.cached_width = width;
        self.cached.clear();
        if self.raw.is_empty() {
            return &self.cached;
        }
        let count = self.raw.len();
        let buckets = width.min(count);
        for bucket in 0..buckets {
            let start = bucket * count / buckets;
            let end = ((bucket + 1) * count / buckets).max(start + 1).min(count);
            let rows = &self.raw[start..end];
            let mut min_loss = None;
            let mut max_loss = None;
            for point in rows {
                if let Some(loss) = point.loss.filter(|loss| loss.is_finite()) {
                    min_loss = Some(min_loss.map_or(loss, |value: f32| value.min(loss)));
                    max_loss = Some(max_loss.map_or(loss, |value: f32| value.max(loss)));
                }
            }
            self.cached.push(TelemetryEnvelope {
                first_step: rows[0].step,
                last_step: rows[rows.len() - 1].step,
                min_loss,
                max_loss,
            });
        }
        &self.cached
    }
}

/// Draw only the bounded envelope and use the raw vector for hover lookup.
/// The renderer never submits one segment per training step.
pub fn telemetry_curve(ui: &mut Ui, curve: &mut TelemetryCurve, language: crate::i18n::Language) {
    let width = ui.available_width().max(1.);
    let (rect, response) = ui.allocate_exact_size(vec2(width, 120.), Sense::hover());
    ui.painter().rect_filled(rect, 4., Color32::from_gray(24));
    let envelope = curve.envelope(width as usize).to_owned();
    let values: Vec<f32> = envelope
        .iter()
        .flat_map(|bucket| [bucket.min_loss, bucket.max_loss])
        .flatten()
        .collect();
    let Some((min, max)) = values
        .iter()
        .copied()
        .fold(None::<(f32, f32)>, |range, value| {
            Some(match range {
                Some((low, high)) => (low.min(value), high.max(value)),
                None => (value, value),
            })
        })
    else {
        ui.label(crate::i18n::text("training.no_metrics", language).unwrap());
        return;
    };
    let scale_y = |value: f32| {
        let ratio = if max > min {
            (value - min) / (max - min)
        } else {
            0.5
        };
        egui::lerp(rect.bottom() - 8.0..=rect.top() + 8.0, ratio)
    };
    let scale_x = |index: usize| {
        rect.left() + (index as f32 / envelope.len().saturating_sub(1).max(1) as f32) * rect.width()
    };
    let mut previous = None;
    for (index, bucket) in envelope.iter().enumerate() {
        let Some(low) = bucket.min_loss else { continue };
        let Some(high) = bucket.max_loss else {
            continue;
        };
        let x = scale_x(index);
        let y = [scale_y(low), scale_y(high)];
        ui.painter().line_segment(
            [egui::pos2(x, y[0]), egui::pos2(x, y[1])],
            (1.0, Color32::LIGHT_BLUE),
        );
        if let Some(previous) = previous {
            ui.painter().line_segment(
                [previous, egui::pos2(x, scale_y((low + high) * 0.5))],
                (1.0, Color32::LIGHT_GREEN),
            );
        }
        previous = Some(egui::pos2(x, scale_y((low + high) * 0.5)));
    }
    if let Some(position) = response.hover_pos()
        && let Some(sample) = curve.hover(position.x - rect.left(), rect.width())
    {
        let loss = sample
            .loss
            .filter(|loss| loss.is_finite())
            .map(|loss| format!("{loss:.6}"))
            .unwrap_or_else(|| "—".into());
        ui.label(format!(
            "{} {} · {} {}",
            crate::i18n::text("training.step", language).unwrap(),
            sample.step,
            crate::i18n::text("training.loss", language).unwrap(),
            loss
        ));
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

    #[test]
    fn thirty_thousand_steps_use_a_bounded_envelope_and_exact_hover_lookup() {
        let mut curve = TelemetryCurve::default();
        for step in 1..=30_000 {
            curve.push(Telemetry {
                step,
                revision: u64::from(step),
                loss: Some(1. / step as f32),
                elapsed: Duration::from_millis(u64::from(step)),
            });
        }
        assert_eq!(curve.len(), 30_000);
        let start = std::time::Instant::now();
        let envelope = curve.envelope(640);
        let elapsed = start.elapsed();
        assert!(envelope.len() <= 640);
        assert!(
            elapsed < Duration::from_millis(1),
            "envelope took {elapsed:?}"
        );
        assert_eq!(curve.raw_step(29_999).unwrap().step, 29_999);
        assert_eq!(curve.hover(640., 640.).unwrap().step, 30_000);
    }

    #[test]
    fn missing_loss_is_retained_for_exact_query() {
        let mut curve = TelemetryCurve::default();
        curve.push(Telemetry {
            step: 4,
            revision: 4,
            loss: None,
            elapsed: Duration::ZERO,
        });
        assert_eq!(curve.raw_step(4).unwrap().loss, None);
    }
}
