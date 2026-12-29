//! Optical darkroom. Dimensions are egui points unless explicitly in pixels.
use egui::{
    Color32, Context, CornerRadius, FontId, Painter, Rect, Stroke, StrokeKind, TextStyle, Vec2,
    vec2,
};

pub const CANVAS: Color32 = Color32::from_rgb(18, 19, 21);
pub const BASE: Color32 = Color32::from_rgb(24, 25, 28);
pub const PANEL: Color32 = Color32::from_rgb(31, 33, 37);
pub const ELEVATED: Color32 = Color32::from_rgb(39, 42, 48);
pub const FLOATING: Color32 = Color32::from_rgba_unmultiplied_const(39, 42, 48, 235);
pub const INPUT: Color32 = Color32::from_rgb(21, 22, 25);
pub const BORDER: Color32 = Color32::from_rgb(46, 50, 58);
pub const FOCUS: Color32 = Color32::from_rgb(76, 141, 255);
pub const PRIMARY: Color32 = Color32::from_rgb(230, 232, 236);
pub const SECONDARY: Color32 = Color32::from_rgb(156, 163, 175);
pub const MUTED: Color32 = Color32::from_rgb(99, 106, 117);
pub const ACCENT: Color32 = Color32::from_rgb(59, 130, 246);
/// Viewport selection and Solo. UI text selection uses translucent blue.
pub const GOLD: Color32 = Color32::from_rgb(245, 183, 49);
/// TOP-03 mode segments have a lighter label and their own 24% fill.
pub const MODE_TEXT: Color32 = Color32::from_rgb(147, 197, 253);
pub const MODE_FILL: Color32 = Color32::from_rgba_unmultiplied_const(59, 130, 246, 61);
pub const MODE_BORDER: Color32 = Color32::from_rgba_unmultiplied_const(59, 130, 246, 128);
pub const GUIDE: Color32 = Color32::from_rgb(56, 189, 248);
pub const AXES: [Color32; 3] = [
    Color32::from_rgb(224, 82, 82),
    Color32::from_rgb(74, 222, 128),
    Color32::from_rgb(92, 164, 255),
];
pub const SUCCESS: Color32 = Color32::from_rgb(34, 197, 94);
pub const WARNING: Color32 = Color32::from_rgb(245, 158, 11);
pub const DANGER: Color32 = Color32::from_rgb(239, 68, 68);

pub const CONTROL_RADIUS: CornerRadius = CornerRadius::same(4);
pub const CARD_RADIUS: CornerRadius = CornerRadius::same(6);
pub const POPUP_RADIUS: CornerRadius = CornerRadius::same(8);
pub const BUTTON_PADDING: Vec2 = vec2(8., 4.);
pub const TOOL_PADDING: Vec2 = vec2(6., 3.);
pub const ITEM_SPACING: Vec2 = vec2(8., 6.);
pub const FORM_GAP: f32 = 4.;
pub const SECTION_GAP: f32 = 12.;
pub const PANEL_MARGIN: i8 = 10;
pub const ICON_SIZE: f32 = 16.;
pub const INLINE_ICON_SIZE: f32 = 14.;
pub const CONTROL_HEIGHT: f32 = ICON_SIZE + 2. * BUTTON_PADDING.y;
pub const TOP_BAR_HEIGHT: f32 = 40.;
pub const DRAWER_BAR_HEIGHT: f32 = 28.;
pub const MENU_WIDTH: f32 = 220.;
pub const DISPLAY_SIZE: f32 = 20.;
pub const NUMERIC_SIZE: f32 = 11.5;

/// Opt in once before laying out the workbench. Preserve installed fonts,
/// custom text styles, input behavior and the user's zoom factor.
pub fn apply_darkroom_theme(ctx: &Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.global_style_mut(|style| {
        style.interaction.tooltip_delay = 0.35;
        style.drag_value_text_style = TextStyle::Monospace;
        style.text_styles.extend([
            (TextStyle::Heading, FontId::proportional(13.)),
            (TextStyle::Body, FontId::proportional(12.)),
            (TextStyle::Button, FontId::proportional(12.)),
            (TextStyle::Monospace, FontId::monospace(NUMERIC_SIZE)),
            (TextStyle::Small, FontId::proportional(10.5)),
        ]);
        let spacing = &mut style.spacing;
        spacing.window_margin = egui::Margin::same(PANEL_MARGIN);
        spacing.item_spacing = ITEM_SPACING;
        spacing.button_padding = BUTTON_PADDING;
        spacing.interact_size.y = CONTROL_HEIGHT;
        spacing.icon_width = ICON_SIZE;

        let thin = Stroke::new(1., BORDER);
        let focus = Stroke::new(2., FOCUS);
        let v = &mut style.visuals;
        v.dark_mode = true;
        v.panel_fill = PANEL;
        v.window_fill = ELEVATED;
        v.window_stroke = thin;
        v.window_corner_radius = POPUP_RADIUS;
        v.menu_corner_radius = POPUP_RADIUS;
        v.faint_bg_color = BASE;
        v.extreme_bg_color = INPUT;
        v.text_edit_bg_color = Some(INPUT);
        v.code_bg_color = INPUT;
        v.override_text_color = None;
        v.weak_text_color = Some(MUTED);
        v.warn_fg_color = WARNING;
        v.error_fg_color = DANGER;
        v.hyperlink_color = ACCENT;
        v.selection.bg_fill =
            Color32::from_rgba_unmultiplied(ACCENT.r(), ACCENT.g(), ACCENT.b(), 71);
        v.selection.stroke = focus;
        let w = &mut v.widgets;
        w.noninteractive.bg_fill = PANEL;
        w.noninteractive.bg_stroke = thin;
        w.noninteractive.fg_stroke.color = SECONDARY;
        w.noninteractive.corner_radius = CARD_RADIUS;
        for widget in [&mut w.inactive, &mut w.hovered, &mut w.active, &mut w.open] {
            widget.corner_radius = CONTROL_RADIUS;
            widget.bg_fill = ELEVATED;
            widget.weak_bg_fill = ELEVATED;
            widget.bg_stroke = Stroke::new(1., FOCUS);
            widget.fg_stroke.color = PRIMARY;
            widget.expansion = 0.;
        }
        w.inactive.bg_stroke = thin;
        w.inactive.fg_stroke.color = SECONDARY;
        w.inactive.weak_bg_fill = PANEL;
        // egui uses active visuals for keyboard focus as well as presses.
        w.active.bg_stroke = focus;
    });
}

/// Fixed precision for live measurements. Keep missing values distinct from zero.
pub fn format_number(value: Option<f64>, decimals: u8) -> String {
    match value {
        Some(x) if x.is_finite() => format!("{x:.precision$}", precision = decimals as usize),
        _ => "--".into(),
    }
}

/// Anchor the right edge of a numeric column, including preformatted timecodes.
pub fn paint_number(painter: &Painter, cell: Rect, text: &str, color: Color32) -> Rect {
    painter.text(
        cell.right_center(),
        egui::Align2::RIGHT_CENTER,
        text,
        FontId::monospace(NUMERIC_SIZE),
        color,
    )
}

/// TOP-08. Fractions are normalized ledger readings, never percentages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramLevel {
    Missing,
    Healthy,
    Warning,
    Danger,
}

impl VramLevel {
    pub fn from_fraction(fraction: Option<f64>) -> Self {
        match fraction {
            Some(x) if (0.0..=1.0).contains(&x) => Self::classify(x < 0.75, x > 0.90),
            _ => Self::Missing,
        }
    }

    /// Compare before rounding for display, even above f64's exact integer range.
    pub fn from_bytes(used: Option<u64>, budget: u64) -> Self {
        let Some(used) = used.filter(|&n| budget != 0 && n <= budget) else {
            return Self::Missing;
        };
        let scaled = u128::from(used) * 100;
        let budget = u128::from(budget);
        Self::classify(scaled < 75 * budget, scaled > 90 * budget)
    }

    fn classify(below_warning: bool, above_warning: bool) -> Self {
        if below_warning {
            Self::Healthy
        } else if above_warning {
            Self::Danger
        } else {
            Self::Warning
        }
    }

    pub fn color(self) -> Color32 {
        match self {
            Self::Missing => MUTED,
            Self::Healthy => SUCCESS,
            Self::Warning => WARNING,
            Self::Danger => DANGER,
        }
    }
}

/// Paint the two-physical-pixel meter and high-water outline. The caller
/// owns sampling, label, interaction and the capsule background.
pub fn paint_vram_meter(
    painter: &Painter,
    capsule: Rect,
    used: Option<u64>,
    budget: u64,
) -> VramLevel {
    let level = VramLevel::from_bytes(used, budget);
    let px = 1. / painter.pixels_per_point();
    if !capsule.is_finite()
        || capsule.width() <= 2. * f32::from(POPUP_RADIUS.sw)
        || capsule.height() < 2. * px
    {
        return level;
    }
    let mut track = capsule.shrink2(vec2(POPUP_RADIUS.sw as f32, 0.));
    track.min.y = track.bottom() - 2. * px;
    if level == VramLevel::Missing {
        painter.rect_filled(track, 0, MUTED);
    } else {
        painter.rect_filled(track, 0, BORDER);
        if let Some(n) = used.filter(|&n| n > 0) {
            track.set_width(track.width() * (n as f32 / budget as f32));
            painter.rect_filled(track, 0, level.color());
        }
        if level == VramLevel::Danger {
            painter.rect_stroke(
                capsule,
                POPUP_RADIUS,
                Stroke::new(px, DANGER),
                StrokeKind::Inside,
            );
        }
    }
    level
}
