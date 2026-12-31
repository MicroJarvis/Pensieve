//! Viewport HUD controls. The HUD owns its hit rectangles so Studio can remove
//! those events from camera navigation before egui sees the same raw batch.

use crate::i18n::{self, Language};
use egui::{Color32, Event, Key, Painter, PointerButton, Pos2, Rect, Stroke, Vec2};
use pensieve_viewport::{Navigation, ProjectionMode};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AxisPreset {
    #[default]
    PositiveX,
    NegativeX,
    PositiveY,
    NegativeY,
    PositiveZ,
    NegativeZ,
    Front,
    Top,
    Right,
    Isometric,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    Focus,
    Reset,
    Preset(AxisPreset),
    Orbit { yaw: f64, pitch: f64 },
    Fly(bool),
    Projection(ProjectionMode),
}

#[derive(Default)]
pub struct Hud {
    axis_rect: Option<Rect>,
    focus_rect: Option<Rect>,
    inspect_rect: Option<Rect>,
    mode_rect: Option<Rect>,
    projection_rect: Option<Rect>,
    ortho_disabled: bool,
    axis_points: [(Pos2, AxisPreset, f32); 6],
    pointer: Option<Pos2>,
    dragging: bool,
    drag_last: Option<Pos2>,
    pending: Vec<Action>,
    last_focus_click: Option<f64>,
    focus_enabled: bool,
}

impl Hud {
    pub fn clear(&mut self) {
        self.axis_rect = None;
        self.focus_rect = None;
        self.inspect_rect = None;
        self.mode_rect = None;
        self.projection_rect = None;
        self.dragging = false;
        self.drag_last = None;
        self.pending.clear();
        self.pointer = None;
        self.ortho_disabled = false;
        self.focus_enabled = false;
    }

    pub fn rects(&self) -> [Option<Rect>; 5] {
        [
            self.axis_rect,
            self.focus_rect,
            self.inspect_rect,
            self.mode_rect,
            self.projection_rect,
        ]
    }

    pub fn captures(&self, pos: Pos2) -> bool {
        self.dragging
            || self
                .rects()
                .into_iter()
                .flatten()
                .any(|rect| rect.contains(pos))
    }

    pub fn capture(&mut self, events: &[Event], now: f64) {
        for event in events {
            match *event {
                Event::PointerMoved(pos) => {
                    self.pointer = Some(pos);
                    if self.dragging
                        && let Some(previous) = self.drag_last.replace(pos)
                    {
                        let d = pos - previous;
                        let unit = self
                            .axis_rect
                            .map(|r| r.width().min(r.height()))
                            .unwrap_or(64.)
                            .max(1.);
                        self.pending.push(Action::Orbit {
                            yaw: f64::from(d.x) / f64::from(unit) * std::f64::consts::PI,
                            pitch: -f64::from(d.y) / f64::from(unit) * std::f64::consts::PI,
                        });
                    }
                }
                Event::PointerGone => {
                    self.pointer = None;
                    self.dragging = false;
                    self.drag_last = None;
                }
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    ..
                } => {
                    self.pointer = Some(pos);
                    if pressed {
                        if self.focus_enabled && self.focus_rect.is_some_and(|r| r.contains(pos)) {
                            if self
                                .last_focus_click
                                .is_some_and(|previous| now.is_finite() && now - previous < 0.35)
                            {
                                self.pending.push(Action::Reset);
                                self.last_focus_click = None;
                            } else {
                                self.pending.push(Action::Focus);
                                self.last_focus_click = Some(now);
                            }
                        } else if self.inspect_rect.is_some_and(|r| r.contains(pos)) {
                            self.pending.push(Action::Preset(self.inspect_preset(pos)));
                        } else if self.mode_rect.is_some_and(|r| r.contains(pos)) {
                            let rect = self.mode_rect.unwrap();
                            self.pending.push(Action::Fly(pos.x >= rect.center().x));
                        } else if self.projection_rect.is_some_and(|r| r.contains(pos)) {
                            let rect = self.projection_rect.unwrap();
                            if pos.x < rect.center().x {
                                self.pending
                                    .push(Action::Projection(ProjectionMode::Perspective));
                            } else if !self.ortho_disabled {
                                self.pending
                                    .push(Action::Projection(ProjectionMode::Orthographic));
                            }
                        } else if self.axis_rect.is_some_and(|r| r.contains(pos)) {
                            if let Some((_, preset, _)) = self
                                .axis_points
                                .iter()
                                .filter(|(point, _, _)| point.distance(pos) <= 13.0)
                                .max_by(|(_, _, a), (_, _, b)| a.total_cmp(b))
                            {
                                self.pending.push(Action::Preset(*preset));
                            } else {
                                self.dragging = true;
                                self.drag_last = Some(pos);
                            }
                        }
                    } else {
                        self.dragging = false;
                        self.drag_last = None;
                    }
                }
                _ => {}
            }
        }
    }

    pub fn capture_keys(&mut self, events: &[Event]) {
        for event in events {
            if let Event::Key {
                key: Key::F,
                pressed: true,
                repeat: false,
                modifiers,
                ..
            } = event
                && !modifiers.command
                && !modifiers.alt
            {
                self.pending.push(Action::Focus);
            }
            if let Event::Key {
                key: Key::Home,
                pressed: true,
                repeat: false,
                modifiers,
                ..
            } = event
                && !modifiers.command
                && !modifiers.alt
            {
                self.pending.push(Action::Reset);
            }
        }
    }

    pub fn take_actions(&mut self) -> Vec<Action> {
        std::mem::take(&mut self.pending)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        painter: &Painter,
        viewport: Rect,
        navigation: Navigation,
        scene_present: bool,
        inspect: bool,
        clean: bool,
        language: Language,
    ) {
        self.show_with_focus(
            painter,
            viewport,
            navigation,
            scene_present,
            scene_present,
            None,
            inspect,
            clean,
            language,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show_with_focus(
        &mut self,
        painter: &Painter,
        viewport: Rect,
        navigation: Navigation,
        scene_present: bool,
        focus_enabled: bool,
        avoid: Option<Rect>,
        inspect: bool,
        clean: bool,
        language: Language,
    ) {
        self.show_with_projection(
            painter,
            viewport,
            navigation,
            scene_present,
            focus_enabled,
            avoid,
            inspect,
            clean,
            language,
            false,
            ProjectionMode::Perspective,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show_with_projection(
        &mut self,
        painter: &Painter,
        viewport: Rect,
        navigation: Navigation,
        scene_present: bool,
        focus_enabled: bool,
        avoid: Option<Rect>,
        inspect: bool,
        clean: bool,
        language: Language,
        fly: bool,
        projection: ProjectionMode,
        animate: bool,
    ) {
        if !scene_present || !viewport.is_positive() {
            self.clear();
            return;
        }
        self.focus_enabled = focus_enabled;

        let axis = Rect::from_min_size(
            Pos2::new(viewport.right() - 12. - 64., viewport.top() + 12.),
            Vec2::splat(64.),
        );
        self.axis_rect = Some(axis);
        self.axis_points = navigation
            .axis_endpoints()
            .into_iter()
            .zip([
                AxisPreset::PositiveX,
                AxisPreset::NegativeX,
                AxisPreset::PositiveY,
                AxisPreset::NegativeY,
                AxisPreset::PositiveZ,
                AxisPreset::NegativeZ,
            ])
            .map(|([x, y, z], preset)| {
                let point = axis.center() + Vec2::new(x, -y) * 24.;
                (point, preset, z)
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_default();
        let hovered_axis = self.pointer.and_then(|pointer| {
            self.axis_points
                .iter()
                .filter(|(point, _, _)| point.distance(pointer) <= 13.)
                .max_by(|(_, _, a), (_, _, b)| a.total_cmp(b))
                .map(|(_, preset, _)| *preset)
        });
        let hover = self.pointer.is_some_and(|p| axis.contains(p));
        painter.circle_filled(
            axis.center(),
            31.,
            Color32::from_rgba_unmultiplied(22, 28, 40, 220),
        );
        painter.circle_stroke(
            axis.center(),
            31.,
            Stroke::new(1.0, Color32::from_rgb(105, 118, 140)),
        );
        let mut points = self.axis_points;
        points.sort_by(|(_, _, a), (_, _, b)| a.total_cmp(b));
        for (point, preset, depth) in points {
            let [r, g, b] = match preset {
                AxisPreset::PositiveX | AxisPreset::NegativeX => [210, 65, 65],
                AxisPreset::PositiveY | AxisPreset::NegativeY => [75, 190, 105],
                AxisPreset::PositiveZ | AxisPreset::NegativeZ => [80, 135, 230],
                _ => [160, 170, 185],
            };
            let near = depth >= 0.;
            let hovered = hovered_axis == Some(preset);
            let radius = if hovered { 7.5 } else { 6.5 };
            let alpha = if near { 245 } else { 105 };
            if hovered {
                painter.circle_stroke(point, radius + 4., Stroke::new(2., Color32::WHITE));
            }
            painter.circle_filled(
                point,
                radius,
                Color32::from_rgba_unmultiplied(r, g, b, alpha),
            );
            let label_key = match preset {
                AxisPreset::PositiveX | AxisPreset::NegativeX => "hud.axis_x",
                AxisPreset::PositiveY | AxisPreset::NegativeY => "hud.axis_y",
                AxisPreset::PositiveZ | AxisPreset::NegativeZ => "hud.axis_z",
                _ => "hud.axis_x",
            };
            painter.text(
                point + Vec2::new(0., 12.),
                egui::Align2::CENTER_TOP,
                i18n::text(label_key, language).unwrap_or(label_key),
                egui::TextStyle::Small.resolve(&egui::Style::default()),
                Color32::from_rgba_unmultiplied(220, 230, 245, alpha),
            );
        }
        if hover {
            painter.circle_stroke(
                axis.center(),
                33.,
                Stroke::new(1., Color32::from_rgba_unmultiplied(220, 230, 255, 130)),
            );
        }

        if inspect && !clean {
            let labels = [
                ("hud.front", AxisPreset::Front),
                ("hud.top", AxisPreset::Top),
                ("hud.right", AxisPreset::Right),
                ("hud.isometric", AxisPreset::Isometric),
            ];
            let width = (labels.len() as f32 * 64. + 16.).min(viewport.width() - 16.);
            let left = (viewport.center().x - width * 0.5)
                .min(axis.left() - width - 8.)
                .max(viewport.left() + 8.);
            let top = if left + width <= axis.left() - 8. {
                viewport.top() + 12.
            } else {
                (axis.bottom() + 8.).min(viewport.bottom() - 36.)
            };
            let bar = Rect::from_min_size(Pos2::new(left, top), Vec2::new(width, 28.));
            self.inspect_rect = Some(bar);
            painter.rect_filled(bar, 8., Color32::from_rgba_unmultiplied(22, 28, 40, 230));
            let item_width = (bar.width() - 16.) / labels.len() as f32;
            for (index, (key, _)) in labels.into_iter().enumerate() {
                let item = Rect::from_min_size(
                    Pos2::new(bar.left() + 8. + item_width * index as f32, bar.top()),
                    Vec2::new(item_width, bar.height()),
                );
                let color = if self.pointer.is_some_and(|p| item.contains(p)) {
                    Color32::WHITE
                } else {
                    Color32::from_rgb(175, 185, 202)
                };
                painter.text(
                    item.center(),
                    egui::Align2::CENTER_CENTER,
                    i18n::text(key, language).unwrap_or(key),
                    egui::TextStyle::Small.resolve(&egui::Style::default()),
                    color,
                );
            }
        } else {
            self.inspect_rect = None;
        }

        let focus_width = 136.;
        let mut focus = Rect::from_min_size(
            Pos2::new(
                viewport.right() - 12. - focus_width,
                viewport.bottom() - 12. - 30.,
            ),
            Vec2::new(focus_width, 30.),
        );
        if let Some(avoid) = avoid.filter(|rect| rect.is_positive())
            && focus.intersects(avoid)
        {
            let max_left = (viewport.right() - 8. - focus.width()).max(viewport.left() + 8.);
            let candidate = Rect::from_min_size(
                Pos2::new(
                    (avoid.left() - 8. - focus.width()).clamp(viewport.left() + 8., max_left),
                    focus.top(),
                ),
                focus.size(),
            );
            focus = if !candidate.intersects(avoid) {
                candidate
            } else {
                let max_top = (viewport.bottom() - 8. - focus.height()).max(viewport.top() + 8.);
                Rect::from_min_size(
                    Pos2::new(
                        focus.left().clamp(viewport.left() + 8., max_left),
                        (avoid.top() - 8. - focus.height()).clamp(viewport.top() + 8., max_top),
                    ),
                    focus.size(),
                )
            };
        }
        self.focus_rect = Some(focus);
        let focus_alpha = if focus_enabled { 235 } else { 120 };
        painter.rect_filled(
            focus,
            7.,
            Color32::from_rgba_unmultiplied(22, 28, 40, focus_alpha),
        );
        painter.rect_stroke(
            focus,
            7.,
            Stroke::new(1., Color32::from_rgb(80, 94, 115)),
            egui::StrokeKind::Inside,
        );
        painter.text(
            focus.center(),
            egui::Align2::CENTER_CENTER,
            format!(
                "{} · {}",
                i18n::text("hud.focus", language).unwrap_or("Focus  F"),
                i18n::text("hud.reset", language).unwrap_or("Reset  Home")
            ),
            egui::TextStyle::Small.resolve(&egui::Style::default()),
            Color32::from_rgba_unmultiplied(255, 255, 255, focus_alpha),
        );
        self.mode_rect = None;
        self.projection_rect = None;
        self.ortho_disabled = animate;
        let fits = |rect: Rect| {
            viewport.shrink(6.).contains_rect(rect)
                && [Some(axis), Some(focus), self.inspect_rect, avoid]
                    .into_iter()
                    .flatten()
                    .all(|other| !rect.intersects(other))
        };
        let top = self
            .inspect_rect
            .map_or(axis.bottom(), |bar| bar.bottom().max(axis.bottom()))
            + 12.;
        let size = Vec2::new(112., 24.);
        let mode = Rect::from_min_size(Pos2::new(axis.right() - size.x, top), size);
        let lens = mode.translate(Vec2::new(0., 28.));
        let font = egui::TextStyle::Small.resolve(&painter.ctx().global_style());
        let background = Color32::from_rgba_unmultiplied(22, 28, 40, 230);
        if fits(mode.union(lens)) {
            self.mode_rect = Some(mode);
            self.projection_rect = Some(lens);
            for (rect, labels, right_active, disabled) in [
                (mode, ["hud.orbit", "hud.fly"], fly, false),
                (
                    lens,
                    ["hud.persp", "hud.ortho"],
                    !animate && projection == ProjectionMode::Orthographic,
                    animate,
                ),
            ] {
                painter.rect_filled(rect, 12., background);
                for (index, key) in labels.into_iter().enumerate() {
                    let right = index == 1;
                    let half = Rect::from_min_size(
                        rect.min + Vec2::new(index as f32 * 56., 0.),
                        Vec2::new(56., 24.),
                    );
                    let color = if right == right_active {
                        painter.rect_filled(half.shrink(2.), 10., Color32::from_rgb(49, 88, 146));
                        Color32::WHITE
                    } else if right && disabled {
                        let id = egui::Id::new("hud.disabled_ortho");
                        let ui = egui::Ui::new(
                            painter.ctx().clone(),
                            id,
                            egui::UiBuilder::new()
                                .layer_id(painter.layer_id())
                                .max_rect(half)
                                .disabled(),
                        );
                        ui.interact(half, id.with("hint"), egui::Sense::hover())
                            .on_disabled_hover_text(
                                i18n::text("hud.ortho_disabled", language).unwrap(),
                            );
                        Color32::from_rgb(110, 120, 137)
                    } else {
                        Color32::from_rgb(189, 202, 221)
                    };
                    painter.text(
                        half.center(),
                        egui::Align2::CENTER_CENTER,
                        i18n::text(key, language).unwrap(),
                        font.clone(),
                        color,
                    );
                }
            }
        }
        if !animate && projection == ProjectionMode::Orthographic {
            let badge = Rect::from_min_size(
                viewport.left_bottom() + Vec2::new(12., -36.),
                Vec2::new(56., 24.),
            );
            if fits(badge) && !self.projection_rect.is_some_and(|r| r.intersects(badge)) {
                painter.rect_filled(badge, 8., background);
                painter.text(
                    badge.center(),
                    egui::Align2::CENTER_CENTER,
                    i18n::text("hud.ortho", language).unwrap(),
                    font,
                    Color32::WHITE,
                );
            }
        }
    }

    fn inspect_preset(&self, pos: Pos2) -> AxisPreset {
        let rect = self.inspect_rect.unwrap_or(Rect::NOTHING);
        let index =
            (((pos.x - rect.left() - 8.) / ((rect.width() - 16.) / 4.)).floor() as usize).min(3);
        [
            AxisPreset::Front,
            AxisPreset::Top,
            AxisPreset::Right,
            AxisPreset::Isometric,
        ][index]
    }
}

impl AxisPreset {
    pub fn target(self, current: Navigation) -> Navigation {
        let target = self.with_angles(current);
        if matches!(
            self,
            Self::PositiveX
                | Self::NegativeX
                | Self::PositiveY
                | Self::NegativeY
                | Self::PositiveZ
                | Self::NegativeZ
        ) && current
            .axis_endpoints()
            .into_iter()
            .zip(target.axis_endpoints())
            .map(|(left, right)| {
                left.into_iter()
                    .zip(right)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f32>()
            })
            .sum::<f32>()
            < 1e-4
        {
            self.opposite().with_angles(current)
        } else {
            target
        }
    }

    fn opposite(self) -> Self {
        match self {
            Self::PositiveX => Self::NegativeX,
            Self::NegativeX => Self::PositiveX,
            Self::PositiveY => Self::NegativeY,
            Self::NegativeY => Self::PositiveY,
            Self::PositiveZ => Self::NegativeZ,
            Self::NegativeZ => Self::PositiveZ,
            other => other,
        }
    }

    fn with_angles(self, mut target: Navigation) -> Navigation {
        match self {
            Self::PositiveX => target.set_angles(-std::f64::consts::FRAC_PI_2, 0.),
            Self::NegativeX => target.set_angles(std::f64::consts::FRAC_PI_2, 0.),
            Self::PositiveY => target.set_angles(0., std::f64::consts::FRAC_PI_2),
            Self::NegativeY => target.set_angles(0., -std::f64::consts::FRAC_PI_2),
            Self::PositiveZ => target.set_angles(std::f64::consts::PI, 0.),
            Self::NegativeZ => target.set_angles(0., 0.),
            Self::Front => target.set_angles(0., 0.),
            Self::Top => target.set_angles(0., std::f64::consts::FRAC_PI_2),
            Self::Right => target.set_angles(-std::f64::consts::FRAC_PI_2, 0.),
            Self::Isometric => {
                target.set_angles(std::f64::consts::FRAC_PI_4, -std::f64::consts::FRAC_PI_6)
            }
        }
        target
    }
}
