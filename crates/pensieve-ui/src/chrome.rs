//! Fixed Studio regions. Sizes are logical points, including panel edges.
use crate::{
    drawer::{Drawer, Tray},
    icons::Icon,
    theme,
};
use egui::{Align2, Frame, Id, Panel, Rect, Response, Sense, Ui, UiBuilder, vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Layout {
    pub collapsed: [bool; 2],
    pub widths: [Option<f32>; 2],
    pub overlay: Option<Side>,
    pub tray: Tray,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Chrome {
    pub layout: Layout,
    saved: Option<Layout>,
}

impl Chrome {
    pub fn focused(&self) -> bool {
        self.saved.is_some()
    }

    pub fn focus(&mut self) {
        if let Some(saved) = self.saved.take() {
            self.layout = saved;
        } else {
            self.saved = Some(self.layout);
            self.layout.collapsed = [true; 2];
            self.layout.overlay = None;
            self.layout.tray.open = false;
        }
    }

    pub fn toggle_drawer(&mut self, tab: Drawer) {
        if self.focused() {
            self.focus();
            self.layout.tray.open = false;
        }
        self.layout.tray.toggle(tab);
    }

    pub fn toggle_side(&mut self, side: Side, narrow: bool) {
        if self.focused() {
            self.focus();
        }
        let layout = &mut self.layout;
        if narrow {
            layout.overlay = (layout.overlay != Some(side)).then_some(side);
        } else {
            let hidden = &mut layout.collapsed[side as usize];
            *hidden = !*hidden;
        }
    }

    /// Return the visible fraction of the docks. The snapshot stays immutable
    /// throughout the transition, even if the window changes size.
    pub fn reveal(&self, ui: &Ui) -> (Layout, f32) {
        let fraction =
            ui.ctx()
                .animate_bool_with_time(Id::new("studio.docks"), !self.focused(), 0.15);
        (self.saved.unwrap_or(self.layout), fraction)
    }
}

pub fn bar(ui: &mut Ui, top: bool, body: impl FnOnce(&mut Ui)) -> Rect {
    let (panel, height) = if top {
        (Panel::top("studio.top"), theme::TOP_BAR_HEIGHT)
    } else {
        (Panel::bottom("studio.status"), theme::DRAWER_BAR_HEIGHT)
    };
    panel
        .exact_size(height.min(ui.available_height().max(0.)))
        .resizable(false)
        .frame(Frame::NONE.fill(theme::BASE))
        .show_separator_line(false)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 4.;
            ui.horizontal_centered(|ui| {
                ui.add_space(4.);
                body(ui);
            });
        })
        .response
        .rect
}

/// The owned preference is authoritative. Panel memory is a previous frame's
/// output, possibly from another breakpoint, zoom, or an animation.
fn adjustable(
    ui: &mut Ui,
    side: Option<Side>,
    preference: &mut Option<f32>,
    default: f32,
    range: std::ops::RangeInclusive<f32>,
    fraction: f32,
    body: impl FnOnce(&mut Ui),
) -> Rect {
    let id = Id::new(("studio.dock", side.map(|s| s as usize)));
    let (panel, axis) = match side {
        Some(Side::Left) => (Panel::left(id), 0),
        Some(Side::Right) => (Panel::right(id), 0),
        None => (Panel::bottom(id), 1),
    };
    let requested = preference
        .filter(|w| w.is_finite())
        .unwrap_or(default)
        .clamp(*range.start(), *range.end());
    ui.data_mut(|d| d.remove::<egui::containers::panel::PanelState>(id));
    let scale = ui.ctx().pixels_per_point();
    let size = (requested * fraction * scale).round() / scale;
    let limits = if fraction < 1. { size..=size } else { range };
    let rect = panel
        .default_size(size)
        .size_range(limits)
        .resizable(fraction == 1.)
        .frame(Frame::NONE.fill(theme::PANEL))
        .show(ui, |ui| {
            let outer = ui.available_rect_before_wrap();
            ui.set_min_size(outer.size());
            if outer.width() >= 60. && outer.height() >= 32. {
                let mut inner = ui.new_child(UiBuilder::new().max_rect(outer.shrink(7.)));
                inner.set_clip_rect(inner.clip_rect().intersect(outer));
                body(&mut inner);
            }
        })
        .response
        .rect;
    if fraction == 1. {
        let edge = match side {
            Some(Side::Left) => rect.right(),
            Some(Side::Right) => rect.left(),
            None => rect.top(),
        };
        let reset = ui.input(|i| {
            i.pointer
                .button_double_clicked(egui::PointerButton::Primary)
                && i.pointer
                    .interact_pos()
                    .is_some_and(|p| rect.expand(4.).contains(p) && (p[axis] - edge).abs() <= 4.)
        });
        if reset {
            *preference = None;
            ui.ctx().request_repaint();
        } else if (rect.size()[axis] - size).abs() > 0.01
            && ui
                .ctx()
                .read_response(id.with("__resize"))
                .is_some_and(|r| r.dragged() || r.drag_stopped())
        {
            *preference = Some(rect.size()[axis]);
        }
    }
    rect
}

pub fn dock(
    ui: &mut Ui,
    side: Side,
    width: f32,
    preference: &mut Option<f32>,
    fraction: f32,
    body: impl FnOnce(&mut Ui),
) -> Rect {
    let wide = width >= 1440.;
    let (default, range) = match side {
        Side::Left => (240., 180.0..=(340.0_f32.min(width * 0.32)).floor()),
        Side::Right => (if wide { 276. } else { 252. }, 240.0..=400.),
    };
    adjustable(ui, Some(side), preference, default, range, fraction, body)
}

pub fn drawer(
    ui: &mut Ui,
    screen: Rect,
    preference: &mut Option<f32>,
    fraction: f32,
    body: impl FnOnce(&mut Ui),
) -> Rect {
    let default = if screen.width() >= 1440. {
        200.
    } else if screen.width() >= 960. {
        152.
    } else {
        150.
    };
    adjustable(
        ui,
        None,
        preference,
        default,
        Tray::limits(screen.height()),
        fraction,
        body,
    )
}

/// Narrow windows reserve no sidebar width. Paint after the central pass
/// and expose the actual occlusion rectangle for hit testing.
pub fn overlay(ui: &mut Ui, central: Rect, side: Side, body: impl FnOnce(&mut Ui)) -> Rect {
    let mut rect = central;
    match side {
        Side::Left => rect.max.x = rect.left() + 240.0_f32.min(rect.width()),
        Side::Right => rect.min.x = rect.right() - 260.0_f32.min(rect.width()),
    }
    ui.painter().rect_filled(rect, 0., theme::FLOATING);
    let mut child = ui.new_child(
        UiBuilder::new()
            .id_salt("studio.overlay")
            .max_rect(rect.shrink(7.)),
    );
    child.set_clip_rect(rect);
    body(&mut child);
    rect
}

pub fn tool(
    ui: &mut Ui,
    icon: Icon,
    label: &str,
    compact: bool,
    selected: bool,
    hint: &str,
    disabled_hint: &str,
) -> Response {
    let font = egui::TextStyle::Button.resolve(ui.style());
    let text = ui
        .painter()
        .layout_no_wrap(label.into(), font, theme::PRIMARY);
    let width = if compact { 28. } else { text.size().x + 36. };
    let (_, rect) = ui.allocate_space(vec2(width, theme::CONTROL_HEIGHT));
    let response = ui.interact(rect, Id::new(("studio.tool", label)), Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Button, ui.is_enabled(), selected, label)
    });
    let color = if !ui.is_enabled() {
        theme::MUTED
    } else if selected {
        theme::MODE_TEXT
    } else {
        theme::PRIMARY
    };
    if selected || response.hovered() || response.has_focus() {
        let fill = if selected {
            theme::MODE_FILL
        } else {
            theme::ELEVATED
        };
        let border = if response.has_focus() {
            theme::FOCUS
        } else {
            theme::MODE_BORDER
        };
        ui.painter().rect(
            rect,
            theme::CONTROL_RADIUS,
            fill,
            (1., border),
            egui::StrokeKind::Inside,
        );
    }
    icon.paint(
        ui.painter(),
        rect.left_center() + vec2(14., 0.),
        theme::ICON_SIZE,
        color,
    );
    if !compact {
        ui.painter().text(
            rect.left_center() + vec2(28., 0.),
            Align2::LEFT_CENTER,
            label,
            egui::TextStyle::Button.resolve(ui.style()),
            color,
        );
    }
    response
        .on_hover_text(hint)
        .on_disabled_hover_text(disabled_hint)
}

pub fn brand(ui: &mut Ui, compact: bool) -> Response {
    let response = ui.allocate_response(vec2(if compact { 30. } else { 92. }, 30.), Sense::click());
    let rect = response.rect;
    if response.hovered() || response.has_focus() {
        ui.painter().rect_filled(
            rect,
            theme::CONTROL_RADIUS,
            egui::Color32::from_rgb(39, 42, 48),
        );
    }
    Icon::Aperture.paint(
        ui.painter(),
        rect.left_center() + vec2(15., 0.),
        18.,
        theme::PRIMARY,
    );
    if !compact {
        ui.painter().text(
            rect.left_center() + vec2(28., 0.),
            Align2::LEFT_CENTER,
            "Pensieve",
            egui::TextStyle::Button.resolve(ui.style()),
            theme::PRIMARY,
        );
    }
    response.on_hover_text("Pensieve")
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProjectStatus {
    Saved,
    Dirty,
    Saving,
    Failed,
    ReadOnly,
}

impl ProjectStatus {
    pub fn label(self, lang: crate::i18n::Language) -> &'static str {
        crate::i18n::text(
            match self {
                Self::Saved => "project.saved",
                Self::Dirty => "project.dirty",
                Self::Saving => "project.saving",
                Self::Failed => "project.failed",
                Self::ReadOnly => "project.readonly",
            },
            lang,
        )
        .unwrap()
    }
    pub fn color(self) -> egui::Color32 {
        use egui::Color32;
        match self {
            Self::Saved => Color32::from_rgb(34, 197, 94),
            Self::Dirty => Color32::from_rgb(245, 158, 11),
            Self::Saving | Self::ReadOnly => Color32::from_rgb(59, 130, 246),
            Self::Failed => Color32::from_rgb(239, 68, 68),
        }
    }
}

pub fn project_capsule(
    ui: &mut Ui,
    name: &str,
    status: ProjectStatus,
    lang: crate::i18n::Language,
    width: f32,
) -> Response {
    let response = ui.allocate_response(vec2(width, 32.), Sense::click());
    let r = response.rect;
    let paint = ui.painter().with_clip_rect(r);
    paint.rect_filled(
        r,
        6.,
        if response.hovered() {
            theme::ELEVATED
        } else {
            theme::PANEL
        },
    );
    let origin = r.left_center() + vec2(11., 0.);
    paint.circle_filled(origin, 4., status.color());
    let mut x = origin.x + 10.;
    if status == ProjectStatus::ReadOnly {
        Icon::Lock.paint(&paint, origin + vec2(17., 0.), 14., status.color());
        x += 17.;
    }
    let start = egui::pos2(x, r.top() + 8.);
    let mut job = egui::text::LayoutJob::simple_singleline(
        name.into(),
        egui::TextStyle::Button.resolve(ui.style()),
        theme::PRIMARY,
    );
    job.wrap = egui::text::TextWrapping::truncate_at_width((r.right() - x - 5.).max(1.));
    let galley = ui.fonts_mut(|fonts| fonts.layout_job(job));
    paint.galley(
        start - vec2(0., galley.size().y / 2.),
        galley,
        theme::PRIMARY,
    );
    paint.text(
        egui::pos2(x, r.bottom() - 8.),
        Align2::LEFT_CENTER,
        status.label(lang),
        egui::FontId::proportional(11.),
        status.color(),
    );
    response
}

/// Localized Studio presentation. The diagnostic canvas and the desktop both
/// emit the same intents, keeping the native picker outside the UI crate.
pub fn welcome(
    ui: &mut Ui,
    language: crate::i18n::Language,
    preview: Option<&str>,
) -> Option<crate::WelcomeAction> {
    welcome_with_recent(ui, language, preview, &[])
}

pub fn welcome_with_recent(
    ui: &mut Ui,
    language: crate::i18n::Language,
    preview: Option<&str>,
    recent: &[(std::path::PathBuf, bool)],
) -> Option<crate::WelcomeAction> {
    use crate::{WelcomeAction, WelcomeCard};
    use egui::{Button, RichText};
    let tr = |key| crate::i18n::text(key, language).unwrap();
    let mut action = None;
    ui.vertical_centered(|ui| {
        ui.add_space(42.);
        ui.label(RichText::new("PENSIEVE").size(28.).strong());
        ui.weak(tr("welcome.darkroom"));
        ui.add_space(24.);
        let w = (ui.available_width() - 56.).clamp(120., 660.);
        Frame::new()
            .fill(theme::PANEL)
            .inner_margin(20.)
            .corner_radius(12.)
            .stroke((
                1.5,
                if preview.is_some() {
                    theme::ACCENT
                } else {
                    theme::MUTED
                },
            ))
            .show(ui, |ui| {
                ui.set_width(w);
                ui.heading(tr("welcome.drop"));
                ui.label(preview.unwrap_or_else(|| tr("welcome.formats")));
                ui.add_space(12.);
                if ui.button(tr("welcome.open")).clicked() {
                    action = Some(WelcomeAction::OpenFile);
                }
            });
        ui.add_space(28.);
        if !recent.is_empty() {
            ui.vertical_centered(|ui| {
                ui.heading(crate::i18n::text("project.recent", language).unwrap());
                for (path, valid) in recent {
                    ui.horizontal(|ui| {
                        let label = if *valid {
                            path.to_string_lossy().to_string()
                        } else {
                            format!(
                                "{} · {}",
                                path.to_string_lossy(),
                                crate::i18n::text("project.recent_missing", language).unwrap()
                            )
                        };
                        if ui.button(label).clicked() {
                            action = Some(if *valid {
                                crate::WelcomeAction::Recent(path.clone())
                            } else {
                                crate::WelcomeAction::Relocate(path.clone())
                            });
                        }
                        if ui
                            .small_button("×")
                            .on_hover_text(
                                crate::i18n::text("project.recent_remove", language).unwrap(),
                            )
                            .clicked()
                        {
                            action = Some(crate::WelcomeAction::RemoveRecent(path.clone()));
                        }
                    });
                }
            });
            ui.add_space(20.);
        }
        ui.weak(tr("welcome.begin"));
        ui.add_space(10.);
        ui.allocate_ui_with_layout(
            vec2(w, 126.),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                for (card, key) in [
                    (WelcomeCard::Model, "welcome.model"),
                    (WelcomeCard::Media, "welcome.media"),
                    (WelcomeCard::Project, "welcome.project"),
                ] {
                    if ui
                        .add_sized(
                            vec2((w - 2. * ui.spacing().item_spacing.x) / 3., 126.),
                            Button::new(tr(key)).wrap(),
                        )
                        .clicked()
                    {
                        action = Some(WelcomeAction::Card(card));
                    }
                }
            },
        );
        if ui.small_button(tr("welcome.video")).clicked() {
            action = Some(WelcomeAction::MediaVideo);
        }
    });
    action
}
