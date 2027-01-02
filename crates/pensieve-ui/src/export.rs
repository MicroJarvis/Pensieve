//! A transient export draft. The host supplies codec capabilities and path
//! checks. No editor commands, snapshots or publication handles live here.
use crate::{
    i18n::{self, Language},
    theme,
};
use egui::{Align2, Button, Color32, Frame, Id, RichText, Stroke, TextEdit, TextStyle, Ui, vec2};
use std::path::Path;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Format {
    #[default]
    SogV3,
    SogV2,
    Ply,
}
impl Format {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Ply => "ply",
            Self::SogV2 | Self::SogV3 => "sog",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scope {
    #[default]
    Scene,
    Current,
    Selected,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Stats {
    pub points: usize,
    /// Maximum coefficients per channel across instances in this scope.
    pub sh_count: usize,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Sources {
    pub scene: Stats,
    pub current: Stats,
    pub selected: Stats,
    pub modes: Option<ModeSources>,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ModeSources {
    pub scene: ModeStats,
    pub current: ModeStats,
    pub selected: ModeStats,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ModeStats {
    pub preserve: Stats,
    pub compact: Stats,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputMode {
    PreserveMask,
    #[default]
    CompactLogicalDeleted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Draft {
    pub format: Format,
    pub scope: Scope,
    pub units: String,
    pub axis: String,
    pub path: String,
    pub output_mode: OutputMode,
}
impl Default for Draft {
    fn default() -> Self {
        Self {
            format: Format::default(),
            scope: Scope::default(),
            units: "1".into(),
            axis: "+Y".into(),
            path: String::new(),
            output_mode: OutputMode::default(),
        }
    }
}

#[derive(Debug, Default)]
pub struct Preflight {
    pub bytes: u64,
    pub errors: Vec<&'static str>,
}

impl Draft {
    pub fn output(&self, sources: Sources) -> Stats {
        if let Some(modes) = sources.modes {
            let stats = match self.scope {
                Scope::Scene => modes.scene,
                Scope::Current => modes.current,
                Scope::Selected => modes.selected,
            };
            return match self.output_mode {
                OutputMode::PreserveMask => stats.preserve,
                OutputMode::CompactLogicalDeleted => stats.compact,
            };
        }
        match self.scope {
            Scope::Scene => sources.scene,
            Scope::Current => sources.current,
            Scope::Selected => sources.selected,
        }
    }

    /// Only change the recommendation on a format switch. An arbitrary
    /// user-supplied suffix must stay visible for correction.
    pub fn select_format(&mut self, format: Format) {
        let path = Path::new(&self.path);
        if self.format.extension() != format.extension()
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(self.format.extension()))
        {
            self.path = path
                .with_extension(format.extension())
                .display()
                .to_string();
        }
        self.format = format;
    }

    pub fn preflight(&self, sources: Sources) -> Preflight {
        let mut check = Preflight::default();
        if self.output(sources).points == 0 {
            check.errors.push(match self.scope {
                Scope::Selected => "export.no_selection",
                Scope::Current => "export.no_current",
                Scope::Scene => "export.zero",
            });
        }
        if self.format == Format::Ply {
            if !matches!(self.axis.as_str(), "+Y" | "-Y" | "+Z") {
                check.errors.push("export.bad_axis");
            }
            if !self
                .units
                .trim()
                .parse::<f32>()
                .is_ok_and(|n| n.is_finite() && n > 0.)
            {
                check.errors.push("export.bad_units");
            }
        }
        if self.path.trim().is_empty() {
            check.errors.push("export.empty_path");
        } else if !Path::new(&self.path)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(self.format.extension()))
        {
            check.errors.push("export.bad_extension");
        }
        check
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Browse,
    Confirm,
    Cancel,
}

fn size(bytes: u64) -> String {
    match bytes {
        0 => "0 MB".to_owned(),
        1..100 => "< 0.1 KB".to_owned(),
        100..100_000 => format!("{:.1} KB", bytes as f64 / 1e3),
        100_000..1_000_000_000 => format!("{:.1} MB", bytes as f64 / 1e6),
        _ => format!("{:.1} GB", bytes as f64 / 1e9),
    }
}

pub fn wizard(
    ui: &mut Ui,
    language: Language,
    draft: &mut Draft,
    sources: Sources,
    inspect: impl FnOnce(&Draft, Sources) -> Preflight,
) -> Option<Action> {
    let tr = |key: &str| i18n::text(key, language).unwrap();
    let mut action = None;
    ui.set_width((ui.ctx().content_rect().width() - 48.).clamp(320., 720.));
    ui.horizontal(|ui| {
        ui.heading(tr("export.wizard"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(tr("action.close")).clicked() {
                action = Some(Action::Cancel);
            }
        });
    });
    ui.separator();
    let mut errors = Vec::new();
    egui::ScrollArea::vertical()
        .max_height((ui.ctx().content_rect().height() - 212.).clamp(90., 345.))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.columns(2, |columns| {
                let left = &mut columns[0];
                left.strong(tr("export.format"));
                for (format, title, subtitle) in [
                    (Format::SogV3, "SOG v3", "export.v3_hint"),
                    (Format::SogV2, "SOG v2", "export.v2_hint"),
                    (Format::Ply, tr("export.ply"), "export.ply_hint"),
                ] {
                    let selected = draft.format == format;
                    let label = format!("{title}   .{}\n{}", format.extension(), tr(subtitle));
                    let card = Button::new(RichText::new(label).color(if selected {
                        theme::CANVAS
                    } else {
                        theme::PRIMARY
                    }))
                    .wrap()
                    .fill(if selected {
                        Color32::from_rgb(219, 234, 254)
                    } else {
                        theme::PANEL
                    })
                    .stroke(if selected {
                        Stroke::new(2., theme::ACCENT)
                    } else {
                        Stroke::new(1., theme::BORDER)
                    })
                    .corner_radius(theme::CARD_RADIUS);
                    if left
                        .add_sized(vec2(left.available_width(), 54.), card)
                        .clicked()
                    {
                        draft.select_format(format);
                    }
                }
                if draft.format == Format::Ply {
                    left.horizontal_wrapped(|ui| {
                        ui.label(tr("export.units"));
                        ui.add(
                            TextEdit::singleline(&mut draft.units)
                                .id(Id::new("export.units"))
                                .desired_width(80.),
                        );
                    });
                    left.horizontal_wrapped(|ui| {
                        ui.label(tr("export.axis"));
                        for axis in ["+Y", "-Y", "+Z"] {
                            ui.selectable_value(&mut draft.axis, axis.into(), axis);
                        }
                    });
                }
                let right = &mut columns[1];
                right.strong(tr("export.scope"));
                right.radio_value(&mut draft.scope, Scope::Scene, tr("export.scene"));
                let current = sources.current.points > 0;
                if right
                    .add_enabled(
                        current,
                        egui::RadioButton::new(draft.scope == Scope::Current, tr("export.current")),
                    )
                    .on_disabled_hover_text(tr("export.no_current"))
                    .clicked()
                {
                    draft.scope = Scope::Current;
                }
                if !current {
                    right.weak(tr("export.no_current"));
                }
                let available = sources.selected.points > 0;
                if right
                    .add_enabled(
                        available,
                        egui::RadioButton::new(
                            draft.scope == Scope::Selected,
                            tr("export.selected"),
                        ),
                    )
                    .on_disabled_hover_text(tr("export.no_selection"))
                    .clicked()
                {
                    draft.scope = Scope::Selected;
                }
                if !available {
                    right.weak(tr("export.no_selection"));
                }
                right.separator();
                right.label(tr("export.output_mode"));
                right.radio_value(
                    &mut draft.output_mode,
                    OutputMode::PreserveMask,
                    tr("export.preserve_mask"),
                );
                right.radio_value(
                    &mut draft.output_mode,
                    OutputMode::CompactLogicalDeleted,
                    tr("export.compact_deleted"),
                );
                right.label(tr("export.path"));
                right.add(
                    TextEdit::singleline(&mut draft.path)
                        .id(Id::new("export.path"))
                        .desired_width(f32::INFINITY),
                );
                if right.button(tr("export.browse")).clicked() {
                    action = Some(Action::Browse);
                }
                right.separator();
                let check = inspect(draft, sources);
                errors = check.errors;
                let estimate = right.strong(
                    i18n::format(
                        "export.estimate",
                        language,
                        &[
                            ("points", &draft.output(sources).points.to_string()),
                            ("size", &size(check.bytes)),
                        ],
                    )
                    .unwrap(),
                );
                let font = TextStyle::Body.resolve(right.style());
                for (index, reason) in errors.iter().enumerate() {
                    right.painter().text(
                        estimate.rect.left_top() - vec2(0., 16. + index as f32 * 14.),
                        Align2::LEFT_TOP,
                        tr(reason),
                        font.clone(),
                        theme::DANGER,
                    );
                }
                right.label(
                    i18n::format(
                        "export.extension",
                        language,
                        &[("ext", draft.format.extension())],
                    )
                    .unwrap(),
                );
            });
        });
    ui.add_space(6.);
    Frame::new()
        .inner_margin(10)
        .corner_radius(theme::CARD_RADIUS)
        .fill(Color32::from_rgb(66, 48, 26))
        .stroke(Stroke::new(1., Color32::from_rgb(139, 96, 40)))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.colored_label(
                Color32::from_rgb(253, 211, 138),
                tr("export.contract_notice"),
            );
        });
    ui.weak(tr("export.snapshot"));
    ui.horizontal(|ui| {
        let confirm = ui.add_enabled(
            errors.is_empty(),
            Button::new(tr(if errors.is_empty() {
                "export.publish"
            } else {
                "export.start"
            }))
            .fill(theme::ACCENT),
        );
        let confirm = confirm.on_disabled_hover_text(
            errors
                .iter()
                .map(|key| tr(key))
                .collect::<Vec<_>>()
                .join("\n"),
        );
        let confirm_hovered = ui
            .ctx()
            .input(|input| input.pointer.hover_pos())
            .is_some_and(|position| confirm.rect.contains(position));
        if confirm
            .on_hover_text(
                errors
                    .iter()
                    .map(|key| tr(key))
                    .collect::<Vec<_>>()
                    .join("\n"),
            )
            .clicked()
        {
            action = Some(Action::Confirm);
        }
        if confirm_hovered {
            for reason in &errors {
                ui.colored_label(theme::DANGER, tr(reason));
            }
        }
        if ui.button(tr("export.cancel")).clicked() {
            action = Some(Action::Cancel);
        }
    });
    action
}
