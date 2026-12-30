use egui::{Context, Event, Key, MouseWheelUnit, PointerButton, Pos2, Rect, TouchPhase};
use pensieve_viewport::Navigation;

/// Transient input belongs to the viewport, not to the loaded model.
#[derive(Default)]
pub struct CameraControls {
    view: Navigation,
    held: [bool; 4],
    drag: Option<(PointerButton, Pos2)>,
    scale: Option<f32>,
    pointer: Option<Pos2>,
    events: Vec<Event>,
    unfocused: bool,
    touchpad_scroll: bool,
}

impl CameraControls {
    /// Call from eframe's raw_input_hook, before egui rewrites Key::repeat
    /// from its keys_down set. Only retain navigation events for this frame.
    pub fn capture(&mut self, input: &egui::RawInput) {
        self.events.clear();
        self.events.extend(
            input
                .events
                .iter()
                .filter(|e| {
                    matches!(
                        e,
                        Event::WindowFocused(_)
                            | Event::Key { .. }
                            | Event::PointerButton { .. }
                            | Event::PointerMoved(_)
                            | Event::PointerGone
                            | Event::Zoom(_)
                            | Event::MouseWheel { .. }
                    )
                })
                .cloned(),
        );
    }

    /// Discard the previous asset's state, keeping this frame's input.
    pub fn reset_view(&mut self) {
        self.cancel();
        self.view.reset();
    }

    pub fn cancel(&mut self) {
        self.pointer = None;
        self.stop_motion();
    }

    fn stop_motion(&mut self) {
        self.held.fill(false);
        self.drag = None;
        self.touchpad_scroll = false;
    }

    /// Selection owns primary drags. Keep pan, zoom and keyboard navigation.
    pub fn update_selecting(&mut self, ctx: &Context, rect: Rect) -> Navigation {
        if matches!(self.drag, Some((PointerButton::Primary, _))) {
            self.drag = None;
        }
        self.events.retain(|e| {
            !matches!(
                e,
                Event::PointerButton {
                    button: PointerButton::Primary,
                    ..
                }
            )
        });
        self.update(ctx, rect)
    }

    pub fn update(&mut self, ctx: &Context, rect: Rect) -> Navigation {
        if ctx.current_pass_index() != 0 {
            return self.view;
        }
        let scale = ctx.pixels_per_point();
        if self.scale.replace(scale) != Some(scale) {
            // Absolute pointer positions can be rebased by a monitor switch.
            self.drag = None;
            self.pointer = None;
        }
        let editing = ctx.egui_wants_keyboard_input();
        let moving = ctx.input(|input| {
            if editing || !input.focused || !rect.is_positive() {
                self.unfocused = !input.focused;
                self.cancel();
                return false;
            }
            self.apply(input, rect)
        });
        self.events.clear();
        if self
            .drag
            .is_some_and(|(button, _)| button == PointerButton::Primary)
        {
            ctx.output_mut(|output| output.cursor_icon = egui::CursorIcon::Grabbing);
        }
        if moving {
            ctx.request_repaint();
        }
        self.view
    }

    fn apply(&mut self, input: &egui::InputState, rect: Rect) -> bool {
        // RawInput.focused is the final state. An explicit gain can occur
        // partway through a batch. Ignore input in the unfocused interval.
        if !self.events.contains(&Event::WindowFocused(true)) {
            self.unfocused = false;
        }
        for i in 0..self.events.len() {
            match self.events[i] {
                Event::WindowFocused(focused) => {
                    self.unfocused = !focused;
                    if !focused {
                        self.cancel();
                    }
                }
                _ if self.unfocused => continue,
                Event::PointerGone => self.cancel(),
                Event::Key {
                    key: Key::Escape,
                    pressed: true,
                    ..
                } => self.stop_motion(),
                Event::Key {
                    key,
                    pressed,
                    repeat,
                    modifiers,
                    ..
                } => {
                    if let Some(i) = [Key::W, Key::A, Key::S, Key::D]
                        .iter()
                        .position(|&k| k == key)
                    {
                        if !pressed || !repeat {
                            self.held[i] = pressed && !modifiers.command && !modifiers.alt;
                        }
                    } else if pressed && !repeat && !modifiers.command && !modifiers.alt {
                        match key {
                            Key::F => {
                                self.stop_motion();
                                self.view.focus();
                            }
                            Key::Home => {
                                self.stop_motion();
                                self.view.reset();
                            }
                            _ => {}
                        }
                    }
                }
                Event::PointerButton {
                    pos,
                    button,
                    pressed,
                    ..
                } => {
                    self.pointer = Some(pos);
                    if pressed && !rect.contains(pos) {
                        self.cancel();
                    } else if pressed
                        && matches!(
                            button,
                            PointerButton::Primary
                                | PointerButton::Secondary
                                | PointerButton::Middle
                        )
                    {
                        self.drag = Some((button, pos));
                    } else if self.drag.is_some_and(|(b, _)| b == button) {
                        self.drag = None;
                    }
                }
                Event::PointerMoved(pos) => {
                    self.pointer = Some(pos);
                    if !rect.contains(pos) && self.drag.is_some() {
                        self.cancel();
                    }
                    if let Some((button, previous)) = &mut self.drag {
                        let d = pos - *previous;
                        *previous = pos;
                        // egui positions and the rectangle are both logical points.
                        let unit = f64::from(rect.width().min(rect.height()));
                        let (x, y) = (f64::from(d.x) / unit, f64::from(d.y) / unit);
                        if *button == PointerButton::Primary {
                            self.view
                                .orbit(x * std::f64::consts::PI, -y * std::f64::consts::PI);
                        } else {
                            self.view.pan(x, y);
                        }
                    }
                }
                Event::MouseWheel {
                    unit, delta, phase, ..
                } if self.pointer.is_some_and(|p| rect.contains(p)) => {
                    let short = rect.width().min(rect.height());
                    let points = match unit {
                        MouseWheelUnit::Point => 1.,
                        MouseWheelUnit::Line => 40.,
                        MouseWheelUnit::Page => rect.height(),
                    };
                    match phase {
                        TouchPhase::Start => self.touchpad_scroll = true,
                        TouchPhase::End | TouchPhase::Cancel => {
                            if self.touchpad_scroll && short.is_finite() && short > 0. {
                                self.view.pan(
                                    f64::from(delta.x * points) / f64::from(short),
                                    f64::from(delta.y * points) / f64::from(short),
                                );
                            }
                            self.touchpad_scroll = false;
                            continue;
                        }
                        TouchPhase::Move => {}
                    }
                    if self.touchpad_scroll || delta.x != 0. {
                        if short.is_finite() && short > 0. {
                            self.view.pan(
                                f64::from(delta.x * points) / f64::from(short),
                                f64::from(delta.y * points) / f64::from(short),
                            );
                        }
                        continue;
                    }
                    self.view.zoom(f64::from(delta.y * points) / 240.);
                }
                Event::Zoom(factor) if self.pointer.is_some_and(|p| rect.contains(p)) => {
                    self.view.zoom(f64::from(factor).log2());
                }
                _ => {}
            }
        }
        if self
            .drag
            .is_some_and(|(button, _)| !input.pointer.button_down(button))
        {
            self.drag = None;
        }
        let [w, a, s, d] = self.held.map(u8::from).map(f64::from);
        self.view
            .fly(d - a, w - s, f64::from(input.unstable_dt.clamp(0., 0.1)));
        w != s || a != d
    }
}

#[cfg(test)]
#[path = "navigation_tests.rs"]
mod tests;
