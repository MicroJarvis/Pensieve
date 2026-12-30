//! Small, dependency-free numeric controls used by the Studio transform tools.
//!
//! The important distinction in this module is between a preview and a
//! publication.  A preview only changes the value held by the control.  The
//! caller decides when the value is committed to its document and history.

use egui::{Color32, DragValue, Id, Key, Modifiers, Response, Stroke, StrokeKind, Ui};
use std::hash::Hash;
use std::ops::RangeInclusive;

pub const MIN_ABS_SCALE: f64 = 0.001;
pub const INVALID_HIGHLIGHT_SECONDS: f64 = 0.300;

/// An edit that can be sampled many times and published at most once.
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewTransaction<T> {
    original: T,
    value: T,
    active: bool,
    previews: u64,
    commits: u64,
}

impl<T: Clone + PartialEq> PreviewTransaction<T> {
    pub fn begin(value: T) -> Self {
        Self {
            original: value.clone(),
            value,
            active: true,
            previews: 0,
            commits: 0,
        }
    }

    /// Replace the disposable value. Returns whether the value changed.
    pub fn preview(&mut self, value: T) -> bool {
        if !self.active {
            return false;
        }
        let changed = self.value != value;
        self.value = value;
        self.previews = self.previews.saturating_add(1);
        changed
    }

    /// Publish once if the final value differs from the starting value.
    pub fn commit(&mut self) -> Option<T> {
        if !self.active {
            return None;
        }
        self.active = false;
        if self.value == self.original {
            return None;
        }
        self.commits = 1;
        Some(self.value.clone())
    }

    /// Restore the exact starting value. Cancellation never publishes.
    pub fn cancel(&mut self) -> T {
        self.active = false;
        self.value = self.original.clone();
        self.value.clone()
    }

    pub fn original(&self) -> &T {
        &self.original
    }

    pub fn value(&self) -> &T {
        &self.value
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn is_changed(&self) -> bool {
        self.value != self.original
    }

    pub fn preview_count(&self) -> u64 {
        self.previews
    }

    pub fn commit_count(&self) -> u64 {
        self.commits
    }
}

/// A named axis with the stable colors used by the transform UI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    pub const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }

    pub const fn color(self) -> Color32 {
        match self {
            Self::X => Color32::from_rgb(224, 82, 82),
            Self::Y => Color32::from_rgb(74, 222, 128),
            Self::Z => Color32::from_rgb(92, 164, 255),
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::X => Self::Y,
            Self::Y => Self::Z,
            Self::Z => Self::X,
        }
    }

    pub const fn previous(self) -> Self {
        match self {
            Self::X => Self::Z,
            Self::Y => Self::X,
            Self::Z => Self::Y,
        }
    }
}

/// Parse only finite decimal values. Unicode minus is accepted for text entry.
pub fn parse_finite(value: &str) -> Option<f64> {
    value
        .trim()
        .replace('−', "-")
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
}

/// Parse a three-value clipboard payload. Commas, semicolons and whitespace
/// are accepted so a copied tuple can cross common application boundaries.
pub fn parse_triple(value: &str) -> Option<[f64; 3]> {
    let mut numbers = value
        .split(|character: char| character.is_ascii_whitespace() || matches!(character, ',' | ';'))
        .filter(|part| !part.is_empty())
        .map(parse_finite);
    let values = [numbers.next()??, numbers.next()??, numbers.next()??];
    if numbers.next().is_some() {
        None
    } else {
        Some(values)
    }
}

/// Deterministic lifetime for the invalid-entry affordance.
pub fn invalid_highlight_active(now: f64, invalid_since: f64) -> bool {
    now.is_finite()
        && invalid_since.is_finite()
        && now >= invalid_since
        && now - invalid_since < INVALID_HIGHLIGHT_SECONDS
}

/// Keep zoom scale away from the singular range while preserving its sign.
pub fn safe_scale(scale: f64) -> f64 {
    if !scale.is_finite() {
        return 1.0;
    }
    if scale.abs() >= MIN_ABS_SCALE {
        scale
    } else if scale.is_sign_negative() {
        -MIN_ABS_SCALE
    } else {
        MIN_ABS_SCALE
    }
}

/// Apply a scrub delta. Shift gives a tenth-speed fine adjustment and the
/// platform command modifier snaps to the requested increment.
pub fn scrub_value(value: f64, delta: f64, shift: bool, command: bool, snap: f64) -> f64 {
    let speed = if shift { 0.1 } else { 1.0 };
    let mut result = value + delta * speed;
    if command && snap.is_finite() && snap > 0.0 {
        result = (result / snap).round() * snap;
    }
    result
}

#[derive(Clone, Debug, PartialEq)]
pub struct NumericOptions {
    pub range: RangeInclusive<f64>,
    pub speed: f64,
    pub snap: f64,
    pub read_only: bool,
    pub mixed: [bool; 3],
}

impl Default for NumericOptions {
    fn default() -> Self {
        Self {
            range: -1_000_000.0..=1_000_000.0,
            speed: 0.01,
            snap: 0.1,
            read_only: false,
            mixed: [false; 3],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NumericResponse {
    pub changed: bool,
    pub committed: bool,
    pub canceled: bool,
    pub axis: Option<Axis>,
    pub menu_reset: bool,
    pub menu_copy: bool,
    pub menu_paste: bool,
}

fn invalid_until(ui: &Ui, id: Id) -> Option<f64> {
    ui.ctx().data(|data| data.get_temp::<f64>(id))
}

fn set_invalid(ui: &Ui, id: Id, until: Option<f64>) {
    ui.ctx().data_mut(|data| {
        if let Some(until) = until {
            data.insert_temp(id, until);
        } else {
            data.remove::<f64>(id);
        }
    });
}

fn field(
    ui: &mut Ui,
    id: Id,
    axis: Axis,
    value: &mut f64,
    options: &NumericOptions,
) -> (Response, bool) {
    let before = *value;
    let mixed = options.mixed[axis.index()];
    let modifiers = ui.input(|input| input.modifiers);
    let mut draft = before;
    let parser = |text: &str| parse_finite(text).filter(|value| options.range.contains(value));
    let mut drag = DragValue::new(&mut draft)
        .speed(options.speed * if modifiers.shift { 0.1 } else { 1.0 })
        .range(options.range.clone())
        .custom_parser(parser)
        .update_while_editing(false)
        .fixed_decimals(3);
    if mixed {
        drag = drag.custom_formatter(|_, _| "—".to_owned());
    }
    let response = ui
        .push_id(id, |ui| {
            ui.add_enabled_ui(!options.read_only, |ui| ui.add(drag))
        })
        .inner
        .inner;
    let now = ui.input(|input| input.time);
    let mut invalid = false;
    if response.has_focus() {
        let text_invalid = ui.input(|input| {
            input.events.iter().any(|event| {
                matches!(event, egui::Event::Text(text) if !text.chars().all(|ch| ch.is_ascii_digit() || matches!(ch, '.' | '-' | '+' | 'e' | 'E' | '−')))
            })
        });
        if text_invalid {
            set_invalid(ui, id, Some(now + INVALID_HIGHLIGHT_SECONDS));
        }
    }
    if let Some(until) = invalid_until(ui, id) {
        invalid = invalid_highlight_active(now, until - INVALID_HIGHLIGHT_SECONDS);
        if !invalid {
            set_invalid(ui, id, None);
        }
    }
    if invalid {
        ui.painter().rect_stroke(
            response.rect,
            3.0,
            Stroke::new(1.5, ui.visuals().error_fg_color),
            StrokeKind::Inside,
        );
    }
    let dragging = response.dragged();
    let changed = response.changed() && draft.is_finite() && options.range.contains(&draft);
    if changed {
        if dragging && modifiers.command && options.snap.is_finite() && options.snap > 0.0 {
            draft = (draft / options.snap).round() * options.snap;
        }
        *value = draft;
        set_invalid(ui, id, None);
    } else if response.has_focus()
        && ui.input(|input| input.key_pressed(Key::Enter))
        && let Some(until) = invalid_until(ui, id)
        && now < until
    {
        *value = before;
    }
    (response, changed)
}

/// Draw a three-column XYZ control with reset, copy and paste actions.
pub fn xyz(
    ui: &mut Ui,
    id_source: impl Hash + std::fmt::Debug,
    values: &mut [f64; 3],
    defaults: [f64; 3],
    options: NumericOptions,
) -> NumericResponse {
    let mut output = NumericResponse::default();
    let id = ui.make_persistent_id(id_source);
    let paste = ui.input(|input| {
        input.events.iter().find_map(|event| match event {
            egui::Event::Paste(text) => parse_triple(text),
            _ => None,
        })
    });
    if !options.read_only
        && let Some(paste) = paste
    {
        for (value, parsed) in values.iter_mut().zip(paste) {
            *value = parsed;
        }
        output.changed = true;
        output.menu_paste = true;
    }
    ui.horizontal(|ui| {
        for axis in Axis::ALL {
            let field_id = id.with(axis);
            ui.colored_label(axis.color(), axis.label());
            let (response, changed) =
                field(ui, field_id, axis, &mut values[axis.index()], &options);
            output.changed |= changed;
            output.axis = output.axis.or(changed.then_some(axis));
            let tab = response.has_focus() && ui.input(|input| input.key_pressed(Key::Tab));
            if tab {
                let next = if ui.input(|input| input.modifiers.shift) {
                    axis.previous()
                } else {
                    axis.next()
                };
                ui.memory_mut(|memory| memory.request_focus(id.with(next)));
            }
        }
    });
    ui.menu_button("⋯", |ui| {
        if ui
            .add_enabled(!options.read_only, egui::Button::new("Reset"))
            .clicked()
        {
            *values = defaults;
            output.changed = true;
            output.menu_reset = true;
            ui.close();
        }
        if ui.button("Copy").clicked() {
            ui.ctx().copy_text(format!(
                "{:.6} {:.6} {:.6}",
                values[0], values[1], values[2]
            ));
            output.menu_copy = true;
            ui.close();
        }
        if ui
            .add_enabled(!options.read_only, egui::Button::new("Paste"))
            .clicked()
        {
            output.menu_paste = true;
            ui.close();
        }
    });
    output
}

/// Alias with a descriptive name for callers that prefer an explicit widget.
pub fn xyz_control(
    ui: &mut Ui,
    id_source: impl Hash + std::fmt::Debug,
    values: &mut [f64; 3],
    defaults: [f64; 3],
    options: NumericOptions,
) -> NumericResponse {
    xyz(ui, id_source, values, defaults, options)
}

/// Consume the Escape key for an active control. This prevents the same key
/// press from reaching navigation or another modal in the same frame.
pub fn consume_escape(ui: &Ui) -> bool {
    ui.input_mut(|input| input.consume_key(Modifiers::NONE, Key::Escape))
}
