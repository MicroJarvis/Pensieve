use egui::{Context, Event, Key, MouseWheelUnit, PointerButton, Pos2, Rect};
use pensieve_viewport::Navigation;

/// Transient input belongs to the viewport, not to the loaded model.
#[derive(Default)]
pub struct CameraControls {
    view: Navigation,
    held: [bool; 4],
    drag: Option<(PointerButton, Pos2)>,
    scale: Option<f32>,
}

impl CameraControls {
    pub fn cancel(&mut self) {
        self.held.fill(false);
        self.drag = None;
    }

    pub fn update(&mut self, ctx: &Context, rect: Rect) -> Navigation {
        if ctx.current_pass_index() != 0 {
            return self.view;
        }
        let scale = ctx.pixels_per_point();
        if self.scale.replace(scale) != Some(scale) {
            // Absolute pointer positions can be rebased by a monitor switch.
            self.drag = None;
        }
        let editing = ctx.egui_wants_keyboard_input();
        let moving = ctx.input(|input| {
            if editing
                || !input.focused
                || !rect.is_positive()
                || input.events.iter().any(|event| {
                    matches!(
                        event,
                        Event::WindowFocused(false)
                            | Event::PointerGone
                            | Event::Key {
                                key: Key::Escape,
                                pressed: true,
                                ..
                            }
                    )
                })
            {
                self.cancel();
                return false;
            }
            self.apply(input, rect)
        });
        if moving {
            ctx.request_repaint();
        }
        self.view
    }

    fn apply(&mut self, input: &egui::InputState, rect: Rect) -> bool {
        let mut pointer = input.pointer.hover_pos();
        for event in &input.events {
            match *event {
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
                                self.cancel();
                                self.view.focus();
                            }
                            Key::Home => {
                                self.cancel();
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
                    pointer = Some(pos);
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
                    pointer = Some(pos);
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
                Event::MouseWheel { unit, delta, .. }
                    if pointer.is_some_and(|p| rect.contains(p)) =>
                {
                    let points = match unit {
                        MouseWheelUnit::Point => 1.,
                        MouseWheelUnit::Line => 40.,
                        MouseWheelUnit::Page => rect.height(),
                    };
                    self.view.zoom(f64::from(delta.y * points) / 240.);
                }
                Event::Zoom(factor) if pointer.is_some_and(|p| rect.contains(p)) => {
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
