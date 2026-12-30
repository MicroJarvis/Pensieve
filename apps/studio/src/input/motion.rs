use eframe::egui::{MouseWheelUnit, PointerButton, Pos2, Rect, TouchPhase, Vec2};
use pensieve_ui::commands::Command;
use pensieve_viewport::Navigation;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capture {
    Drag,
    Stroke,
    Gizmo,
    Orbit,
    Pan(PointerButton),
}

impl Capture {
    pub(super) fn button(self) -> PointerButton {
        match self {
            Self::Pan(button) => button,
            _ => PointerButton::Primary,
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct Motion {
    pub view: Navigation,
    pub pointer: Option<Pos2>,
    pub keys: Vec<Command>,
    pub shift: bool,
    pub temporary: bool,
    pub explicit: bool,
    pub touchpad_scroll: bool,
    stops: f64,
}

impl Motion {
    pub fn active(&self) -> bool {
        self.temporary || self.explicit
    }

    pub fn stop(&mut self) {
        self.temporary = false;
        self.shift = false;
        self.keys.clear();
        self.touchpad_scroll = false;
    }

    pub fn exit(&mut self) {
        self.stop();
        self.explicit = false;
    }

    pub fn speed(&self) -> f64 {
        self.stops.exp2() * if self.shift { 3. } else { 1. }
    }

    /// Local right, up and forward in eye distances / second.
    pub fn velocity(&self) -> [f64; 3] {
        use Command::*;
        let held = |key| f64::from(self.keys.contains(&key));
        let dir = [
            held(Right) - held(Left),
            held(Up) - held(Down),
            held(Forward) - held(Back),
        ];
        let length = dir.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.);
        dir.map(|v| v * self.speed() / length)
    }

    pub fn advance(&mut self, dt: f32) -> bool {
        let [right, up, forward] = self.velocity();
        let seconds = f64::from(dt.clamp(0., 0.1));
        // Navigation::fly normalizes its horizontal input. Preserve the
        // magnitude of that component when also translating vertically.
        self.view
            .fly(right, forward, right.hypot(forward) * seconds);
        if up != 0. {
            self.view.pan(0., up * seconds);
        }
        [right, up, forward] != [0.; 3]
    }

    pub fn moved(&mut self, p: Pos2, rect: Rect, capture: Option<Capture>) {
        let Some(old) = self.pointer.replace(p) else {
            return;
        };
        if !rect.is_positive() {
            return;
        }
        let delta = (p - old) / rect.width().min(rect.height());
        let (x, y) = (f64::from(delta.x), f64::from(delta.y));
        let pi = std::f64::consts::PI;
        match capture {
            Some(Capture::Orbit) => self.view.orbit(x * pi, -y * pi),
            Some(Capture::Pan(_)) => self.view.pan(x, y),
            None if self.active() && rect.contains(old) && rect.contains(p) && old != p => {
                // Rotate around the eye and leave the pivot one distance ahead.
                self.view.fly(0., -1., 1.);
                self.view.orbit(x * pi, -y * pi);
                self.view.fly(0., 1., 1.);
            }
            _ => {}
        }
    }

    pub fn pan_touchpad(&mut self, delta: Vec2, rect: Rect) {
        let unit = f64::from(rect.width().min(rect.height()));
        if unit.is_finite() && unit > 0. {
            self.view
                .pan(f64::from(delta.x) / unit, f64::from(delta.y) / unit);
        }
    }

    pub fn wheel(&mut self, unit: MouseWheelUnit, delta: Vec2, phase: TouchPhase, rect: Rect) {
        let points = match unit {
            MouseWheelUnit::Point => 1.,
            MouseWheelUnit::Line => 40.,
            MouseWheelUnit::Page => rect.height(),
        };
        match phase {
            TouchPhase::Start => self.touchpad_scroll = true,
            TouchPhase::End | TouchPhase::Cancel => {
                if self.touchpad_scroll && !self.active() {
                    self.pan_touchpad(delta * points, rect);
                }
                self.touchpad_scroll = false;
                return;
            }
            TouchPhase::Move => {}
        }
        // Trackpad scrolling carries a phase and commonly has a horizontal
        // component. Keep the legacy Point/Move vertical wheel contract while
        // allowing two-finger pan batches to move the camera in screen space.
        if !self.active() && (self.touchpad_scroll || delta.x != 0.) {
            self.pan_touchpad(delta * points, rect);
            return;
        }
        let stops = f64::from(delta.y * points) / 240.;
        if stops.is_finite() {
            if self.active() {
                self.stops = (self.stops + stops).clamp(-6., 6.);
            } else {
                self.view.zoom(stops);
            }
        }
    }
}
