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

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum Backdrop {
    #[default]
    Charcoal,
    Dark,
    Gray,
    Checker,
}

impl Backdrop {
    pub const ALL: [Self; 4] = [Self::Charcoal, Self::Dark, Self::Gray, Self::Checker];

    pub fn id(self) -> &'static str {
        match self {
            Self::Charcoal => "charcoal",
            Self::Dark => "dark",
            Self::Gray => "gray",
            Self::Checker => "checker",
        }
    }

    /// Draw underneath the premultiplied, transparent native viewport.
    pub fn paint(self, painter: &Painter, rect: Rect, cell: f32) {
        let color = match self {
            Self::Charcoal => Color32::from_rgb(18, 19, 21),
            Self::Dark => Color32::from_rgb(9, 9, 11),
            Self::Gray => Color32::from_rgb(42, 45, 52),
            Self::Checker => Color32::from_gray(72),
        };
        painter.rect_filled(rect, 0., color);
        if self == Self::Checker {
            let mut mesh = egui::Mesh::default();
            let cell = cell.max(1.);
            for y in 0..(rect.height() / cell).ceil() as usize {
                for x in ((y % 2)..(rect.width() / cell).ceil() as usize).step_by(2) {
                    let tile = Rect::from_min_size(
                        rect.min + Vec2::new(x as f32, y as f32) * cell,
                        Vec2::splat(cell),
                    );
                    mesh.add_colored_rect(tile.intersect(rect), Color32::from_gray(104));
                }
            }
            painter.add(mesh);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Overlays {
    pub grid: bool,
    pub axes: bool,
    pub centers: bool,
    /// Center marker alpha in percent. Zero is reserved for hiding markers
    /// through `centers`, visible values are clamped to 20%-100% by the GPU.
    pub centers_alpha: u8,
    pub backdrop: Backdrop,
}

impl Default for Overlays {
    fn default() -> Self {
        Self {
            grid: false,
            axes: false,
            centers: false,
            centers_alpha: 100,
            backdrop: Backdrop::default(),
        }
    }
}

impl Overlays {
    pub fn centers_opacity(self) -> f32 {
        if self.centers_alpha == 0 {
            0.
        } else {
            f32::from(self.centers_alpha.clamp(20, 100)) / 100.
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameHudState {
    pub fps: Option<f64>,
    pub frame_ms: Option<f64>,
    pub points: u64,
    pub sh_degree: Option<u32>,
    pub selected: u64,
}
impl FrameHudState {
    pub fn health_color(self) -> Color32 {
        match self.fps {
            None => crate::theme::MUTED,
            Some(fps) if !fps.is_finite() || fps < 12.0 => crate::theme::DANGER,
            Some(fps) if fps < 24.0 => crate::theme::WARNING,
            Some(_) => crate::theme::SUCCESS,
        }
    }
    pub fn line(self, compact: bool) -> String {
        let fps = self.fps.map_or(String::from("--"), |v| format!("{v:.0}"));
        let mut out = format!(
            "● {fps} FPS · {} pts · 选 {} 点",
            self.points, self.selected
        );
        if !compact {
            let ms = self
                .frame_ms
                .map_or(String::from("--"), |v| format!("{v:.1}"));
            let sh = self
                .sh_degree
                .map_or(String::from("SH mixed"), |v| format!("SH{v}"));
            out = format!(
                "● {fps} FPS · {ms} ms · {} pts · {sh} · 选 {} 点",
                self.points, self.selected
            );
        }
        out
    }
}

#[derive(Default)]
pub struct Hud {
    pub overlays: Overlays,
    trigger: Option<Rect>,
    card: Option<Rect>,
    badge: Option<Rect>,
    inspect_label: Option<Rect>,
    buttons: Vec<PointerButton>,
    axis_rect: Option<Rect>,
    focus_rect: Option<Rect>,
    inspect_rect: Option<Rect>,
    mode_rect: Option<Rect>,
    projection_rect: Option<Rect>,
    telemetry_rect: Option<Rect>,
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
    fn ortho_badge_candidates(viewport: Rect, telemetry: Option<Rect>) -> [Rect; 3] {
        let badge = Rect::from_min_size(
            viewport.left_bottom() + Vec2::new(12., -36.),
            Vec2::new(56., 24.),
        );
        [
            badge,
            telemetry
                .map(|rect| badge.translate(Vec2::new(rect.right() + 8. - badge.left(), 0.)))
                .unwrap_or(badge),
            telemetry
                .map(|rect| badge.translate(Vec2::new(0., rect.top() - 8. - badge.bottom())))
                .unwrap_or(badge),
        ]
    }

    pub fn show_telemetry(&mut self, painter: &Painter, viewport: Rect, state: FrameHudState) {
        self.telemetry_rect = None;
        if !viewport.is_positive() {
            return;
        }
        let compact = viewport.width() < 960.;
        let text = state.line(compact);
        let rect = Rect::from_min_size(
            viewport.left_bottom() + Vec2::new(12., -32.),
            Vec2::new(
                (text.len() as f32 * 7.2 + 18.)
                    .min(viewport.width() - 24.)
                    .max(120.),
                22.,
            ),
        );
        self.telemetry_rect = Some(rect);
        painter.rect_filled(rect, 7., Color32::from_rgba_unmultiplied(22, 28, 40, 220));
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            text,
            egui::FontId::monospace(11.5),
            state.health_color(),
        );
    }

    pub fn clear(&mut self) {
        *self = Self {
            overlays: self.overlays,
            ..Default::default()
        };
    }

    pub fn rects(&self) -> [Option<Rect>; 10] {
        [
            self.axis_rect,
            self.focus_rect,
            self.inspect_rect,
            self.mode_rect,
            self.projection_rect,
            self.trigger,
            self.card,
            self.badge,
            self.inspect_label,
            self.telemetry_rect,
        ]
    }

    pub fn open(&self) -> bool {
        self.card.is_some()
    }

    pub fn toggle_overlays(&mut self) {
        self.card = if self.card.is_some() {
            None
        } else {
            self.trigger.map(|rect| {
                Rect::from_min_size(
                    rect.right_bottom() + Vec2::new(-224., 6.),
                    Vec2::new(224., 158.),
                )
            })
        };
    }

    fn options(card: Rect) -> [Rect; 7] {
        let at = |x, y, w, h| Rect::from_min_size(card.min + Vec2::new(x, y), Vec2::new(w, h));
        [
            at(8., 6., 208., 25.),
            at(8., 32., 208., 25.),
            at(8., 58., 208., 25.),
            at(8., 102., 49., 43.),
            at(61., 102., 49., 43.),
            at(114., 102., 49., 43.),
            at(167., 102., 49., 43.),
        ]
    }

    /// Process edges in their original order. An outside press owns its
    /// matching release even after dismissal, including across frames.
    pub fn overlay_event(&mut self, event: &Event) -> bool {
        match *event {
            Event::PointerGone | Event::WindowFocused(false) => {
                self.buttons.clear();
                self.card = None;
                false
            }
            Event::PointerButton {
                pos,
                button,
                pressed,
                ..
            } => {
                let trigger = self.trigger.filter(|r| r.contains(pos));
                if !pressed {
                    let owned = self.buttons.contains(&button);
                    self.buttons.retain(|b| *b != button);
                    return owned || self.open();
                }
                if !self.buttons.is_empty() {
                    self.buttons.push(button);
                    return true;
                }
                if let Some(rect) = trigger {
                    if button == PointerButton::Primary {
                        self.card = (!self.open()).then(|| {
                            Rect::from_min_size(
                                rect.right_bottom() + Vec2::new(-224., 6.),
                                Vec2::new(224., 158.),
                            )
                        });
                    }
                } else if let Some(card) = self.card {
                    if !card.contains(pos) {
                        self.card = None;
                    } else if button == PointerButton::Primary
                        && let Some(i) = Self::options(card).iter().position(|r| r.contains(pos))
                    {
                        match i {
                            0 => self.overlays.grid = !self.overlays.grid,
                            1 => self.overlays.axes = !self.overlays.axes,
                            2 => self.overlays.centers = !self.overlays.centers,
                            _ => self.overlays.backdrop = Backdrop::ALL[i - 3],
                        }
                    }
                } else {
                    return false;
                }
                self.buttons.push(button);
                true
            }
            Event::Key {
                key: Key::Escape,
                pressed: true,
                ..
            } if self.open() => {
                self.card = None;
                true
            }
            Event::PointerMoved(pos) => {
                self.pointer = Some(pos);
                self.open() || !self.buttons.is_empty()
            }
            Event::MouseMoved(_)
            | Event::MouseWheel { .. }
            | Event::Zoom(_)
            | Event::Rotate(_)
            | Event::Touch { .. } => self.open() || !self.buttons.is_empty(),
            _ => false,
        }
    }

    fn paint_overlays(&mut self, painter: &Painter, trigger: Rect, language: Language) {
        let tr = |key| i18n::text(key, language).unwrap();
        let font = egui::TextStyle::Small.resolve(&painter.ctx().global_style());
        let blue = Color32::from_rgb(59, 130, 246);
        let panel = Color32::from_rgba_unmultiplied(29, 32, 38, 242);
        let white = Color32::from_rgb(229, 233, 241);
        let muted = Color32::from_rgb(172, 182, 199);
        let line = Color32::from_rgb(72, 80, 96);
        self.trigger = Some(trigger);
        painter.rect_filled(trigger, 7., if self.open() { blue } else { panel });
        // The bundled Latin font lacks U+25BE. Preserve the accessible
        // label and draw its disclosure triangle even without that glyph.
        let label = tr("hud.overlays");
        let mut job = egui::text::LayoutJob::default();
        job.append(
            label.trim_end_matches('▾'),
            0.,
            egui::TextFormat::simple(font.clone(), Color32::WHITE),
        );
        job.append(
            "▾",
            0.,
            egui::TextFormat::simple(font.clone(), Color32::TRANSPARENT),
        );
        let galley = painter.layout_job(job);
        let origin = trigger.center() - galley.size() * 0.5;
        let tip = trigger.center() + Vec2::new(galley.size().x * 0.5 - 3., 2.);
        painter.galley(origin, galley, Color32::WHITE);
        painter.add(egui::Shape::convex_polygon(
            vec![tip, tip + Vec2::new(-3.5, -4.), tip + Vec2::new(3.5, -4.)],
            Color32::WHITE,
            Stroke::NONE,
        ));
        let Some(card) = &mut self.card else {
            return;
        };
        *card = Rect::from_min_size(trigger.right_bottom() + Vec2::new(-224., 6.), card.size());
        painter.rect_filled(*card, 9., panel);
        painter.rect_stroke(*card, 9., (1., line), egui::StrokeKind::Inside);
        let options = Self::options(*card);
        for (i, (key, on)) in [
            ("hud.grid", self.overlays.grid),
            ("menu.axes", self.overlays.axes),
            ("overlay.centers", self.overlays.centers),
        ]
        .into_iter()
        .enumerate()
        {
            let r = options[i];
            if self.pointer.is_some_and(|p| r.contains(p)) {
                painter.rect_filled(r, 5., Color32::from_white_alpha(16));
            }
            painter.text(
                r.left_center() + Vec2::new(6., 0.),
                egui::Align2::LEFT_CENTER,
                tr(key),
                font.clone(),
                white,
            );
            if i == 0 {
                painter.text(
                    r.right_center() - Vec2::new(44., 0.),
                    egui::Align2::RIGHT_CENTER,
                    "G",
                    font.clone(),
                    muted,
                );
            }
            let center = r.right_center() - Vec2::new(19., 0.);
            painter.rect_filled(
                Rect::from_center_size(center, Vec2::new(28., 16.)),
                8.,
                if on { blue } else { line },
            );
            painter.circle_filled(
                center + Vec2::new(if on { 6. } else { -6. }, 0.),
                6.,
                Color32::WHITE,
            );
        }
        painter.hline(
            card.left() + 12. ..=card.right() - 12.,
            card.top() + 85.,
            (1., line),
        );
        painter.text(
            card.min + Vec2::new(14., 96.),
            egui::Align2::LEFT_CENTER,
            tr("hud.backdrop"),
            font.clone(),
            muted,
        );
        for ((value, key), rect) in Backdrop::ALL
            .into_iter()
            .zip(["hud.charcoal", "hud.dark", "hud.gray", "hud.checker"])
            .zip(&options[3..])
        {
            let mut swatch = rect.shrink(4.);
            swatch.set_height(17.);
            value.paint(painter, swatch, 5.);
            let stroke = if value == self.overlays.backdrop {
                (2., blue)
            } else {
                (1., line)
            };
            painter.rect_stroke(*rect, 5., stroke, egui::StrokeKind::Inside);
            painter.text(
                rect.center_bottom() - Vec2::new(0., 11.),
                egui::Align2::CENTER_CENTER,
                tr(key),
                egui::FontId::proportional(10.),
                white,
            );
        }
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
        playing: bool,
    ) {
        if !scene_present || !viewport.is_positive() {
            self.clear();
            return;
        }
        self.focus_enabled = focus_enabled;
        self.badge = None;
        self.inspect_label = None;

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
                let point = axis.center() + Vec2::new(x, -y) * 20.;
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
                painter.circle_stroke(point, radius + 3., Stroke::new(2., Color32::WHITE));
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
            // Keep labels inside the projected dots so that text never
            // extends into a neighboring capsule or over a different axis.
            let label = i18n::text(label_key, language)
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap();
            painter.text(
                point,
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(10.),
                Color32::from_white_alpha(alpha),
            );
        }
        if hover {
            painter.circle_stroke(
                axis.center(),
                31.5,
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
            let top = viewport.top() + if fly { 76. } else { 12. };
            let label =
                Rect::from_min_size(Pos2::new(viewport.left() + 12., top), Vec2::new(96., 28.));
            self.inspect_label = Some(label);
            let bg = Color32::from_rgba_unmultiplied(39, 42, 48, 235);
            painter.rect_filled(label, 8., bg);
            painter.text(
                label.center(),
                egui::Align2::CENTER_CENTER,
                i18n::text("hud.inspect_view", language).unwrap(),
                egui::TextStyle::Small.resolve(&painter.ctx().global_style()),
                Color32::WHITE,
            );
            let width = (viewport.width() - 340.).clamp(144., 272.);
            let mut bar = Rect::from_center_size(
                Pos2::new(viewport.center().x, top + 14.),
                Vec2::new(width, 28.),
            );
            if bar.left() < label.right() + 8. || bar.right() > viewport.right() - 124. {
                bar = Rect::from_min_size(
                    Pos2::new(viewport.left() + 12., label.bottom() + 8.),
                    bar.size(),
                );
            }
            self.inspect_rect = Some(bar);
            painter.rect_filled(bar, 12., bg);
            painter.rect_stroke(
                bar,
                12.,
                (1., Color32::from_rgb(46, 50, 58)),
                egui::StrokeKind::Inside,
            );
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
                    if width < 252. && language == Language::En {
                        ["F", "T", "R", "Iso"][index]
                    } else {
                        i18n::text(key, language).unwrap()
                    },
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
        self.ortho_disabled = playing;
        let fits = |rect: Rect| {
            viewport.shrink(6.).contains_rect(rect)
                && [
                    Some(axis),
                    Some(focus),
                    self.inspect_rect,
                    self.telemetry_rect,
                    avoid,
                ]
                .into_iter()
                .flatten()
                .all(|other| !rect.intersects(other))
        };
        let top = axis.bottom() + 8.;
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
                    !playing && projection == ProjectionMode::Orthographic,
                    playing,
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
        if !playing && projection == ProjectionMode::Orthographic {
            let badge = Self::ortho_badge_candidates(viewport, self.telemetry_rect)
                .into_iter()
                .find(|candidate| fits(*candidate));
            if let Some(badge) = badge {
                self.badge = Some(badge);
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
        let trigger = lens.translate(Vec2::new(0., 30.));
        if self.projection_rect.is_some() && viewport.contains_rect(trigger) {
            self.paint_overlays(painter, trigger, language);
        } else {
            self.trigger = None;
            self.card = None;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_gesture_keeps_all_button_releases_and_clears_on_empty() {
        let mut hud = Hud::default();
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(924., 832.));
        let ctx = egui::Context::default();
        let draw = |hud: &mut Hud, scene| {
            let mut output = ctx.run_ui(Default::default(), |ui| {
                hud.show(
                    ui.painter(),
                    viewport,
                    Navigation::default(),
                    scene,
                    true,
                    false,
                    Language::En,
                )
            });
            output.textures_delta.clear();
        };
        draw(&mut hud, true);
        let trigger = hud.trigger.unwrap().center();
        let edge = |pos, button, pressed| Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: Default::default(),
        };
        use PointerButton::{Primary, Secondary};
        assert!(hud.overlay_event(&edge(trigger, Secondary, true)));
        assert!(hud.overlay_event(&edge(trigger, Secondary, false)));
        assert!(!hud.open());
        for pressed in [true, false] {
            assert!(hud.overlay_event(&edge(trigger, Primary, pressed)));
        }
        let card = hud.card.unwrap();
        assert!(hud.overlay_event(&edge(viewport.center(), Secondary, true)));
        assert!(!hud.open());
        assert!(hud.overlay_event(&edge(viewport.center(), Primary, true)));
        assert!(hud.overlay_event(&edge(trigger, Secondary, false)));
        assert!(hud.overlay_event(&Event::PointerMoved(viewport.center())));
        assert!(hud.overlay_event(&edge(viewport.center(), Primary, false)));
        assert!(!hud.overlay_event(&edge(card.center(), Primary, true)));
        assert!(hud.overlay_event(&edge(trigger, Primary, true)));
        draw(&mut hud, false);
        assert!(hud.rects().iter().all(Option::is_none));
        assert!(!hud.overlay_event(&edge(trigger, Primary, true)));
        assert!(!hud.captures(card.center()));
    }

    #[test]
    fn overlays_toggle_centers_with_bilingual_catalog_key() {
        let mut hud = Hud::default();
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(924., 832.));
        let ctx = egui::Context::default();
        let _ = ctx.run_ui(Default::default(), |ui| {
            hud.show(
                ui.painter(),
                viewport,
                Navigation::default(),
                true,
                true,
                false,
                Language::Zh,
            )
        });
        let trigger = hud.trigger.unwrap().center();
        let edge = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        hud.overlay_event(&edge(trigger, true));
        hud.overlay_event(&edge(trigger, false));
        let row = hud.card.unwrap().min + Vec2::new(20., 70.);
        hud.overlay_event(&edge(row, true));
        hud.overlay_event(&edge(row, false));
        assert!(hud.overlays.centers);
        assert_eq!(
            i18n::text("overlay.centers", Language::Zh),
            Some("点中心模式")
        );
    }

    #[test]
    fn center_opacity_preserves_explicit_hidden_zero() {
        assert_eq!(
            Overlays {
                centers_alpha: 0,
                ..Default::default()
            }
            .centers_opacity(),
            0.
        );
        assert_eq!(
            Overlays {
                centers_alpha: 10,
                ..Default::default()
            }
            .centers_opacity(),
            0.2
        );
        assert_eq!(
            Overlays {
                centers_alpha: 100,
                ..Default::default()
            }
            .centers_opacity(),
            1.
        );
    }
}

#[cfg(test)]
mod frame_hud_tests {
    use super::*;
    #[test]
    fn frame_hud_exact_thresholds_and_mixed_label() {
        assert_eq!(
            FrameHudState {
                fps: Some(12.),
                ..Default::default()
            }
            .health_color(),
            crate::theme::WARNING
        );
        assert_eq!(
            FrameHudState {
                fps: Some(24.),
                ..Default::default()
            }
            .health_color(),
            crate::theme::SUCCESS
        );
        assert!(
            FrameHudState {
                sh_degree: None,
                ..Default::default()
            }
            .line(false)
            .contains("SH mixed")
        );
    }
}
