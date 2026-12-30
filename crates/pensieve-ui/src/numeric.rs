//! Small, dependency-free numeric controls used by the Studio transform tools.
//!
//! The important distinction in this module is between a preview and a
//! publication.  A preview only changes the value held by the control.  The
//! caller decides when the value is committed to its document and history.

use egui::{
    Align, Color32, CursorIcon, DragValue, Id, Key, Layout, Modifiers, Rect, Response, Sense,
    Stroke, StrokeKind, Ui, Vec2, ViewportCommand, pos2,
};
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
        if !self.active {
            return self.value.clone();
        }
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
    /// Apply the multiplicative-scale guard to user values and presets.
    /// Translation and rotation controls leave zero untouched by default.
    pub scale_guard: bool,
    pub read_only: bool,
    pub mixed: [bool; 3],
}

impl Default for NumericOptions {
    fn default() -> Self {
        Self {
            range: -1_000_000.0..=1_000_000.0,
            speed: 0.01,
            snap: 0.1,
            scale_guard: false,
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
    pub control_id: Option<Id>,
    pub control_ids: [Option<Id>; 3],
    pub control_rects: [Option<Rect>; 3],
    pub column_rects: [Option<Rect>; 3],
    pub axis_strip_rects: [Option<Rect>; 3],
}

#[derive(Clone, Copy, Debug, Default)]
struct FieldState {
    original: f64,
    unsnapped: f64,
    active: bool,
}

#[derive(Clone, Debug)]
struct XyzState {
    original: [f64; 3],
    active: bool,
    control_ids: [Option<Id>; 3],
}

impl XyzState {
    fn new(values: [f64; 3]) -> Self {
        Self {
            original: values,
            active: false,
            control_ids: [None, None, None],
        }
    }
}

fn invalid_since(ui: &Ui, id: Id) -> Option<f64> {
    ui.ctx().data(|data| data.get_temp::<f64>(id))
}

fn set_invalid(ui: &Ui, id: Id, since: Option<f64>) {
    ui.ctx().data_mut(|data| {
        if let Some(since) = since {
            data.insert_temp(id, since);
        } else {
            data.remove::<f64>(id);
        }
    });
}

fn field_state(ui: &Ui, id: Id) -> Option<FieldState> {
    ui.ctx().data(|data| data.get_temp::<FieldState>(id))
}

fn set_field_state(ui: &Ui, id: Id, state: Option<FieldState>) {
    ui.ctx().data_mut(|data| {
        if let Some(state) = state {
            data.insert_temp(id, state);
        } else {
            data.remove::<FieldState>(id);
        }
    });
}

fn xyz_state(ui: &Ui, id: Id) -> Option<XyzState> {
    ui.ctx()
        .data(|data| data.get_temp::<XyzState>(id.with("xyz_state")))
}

fn set_xyz_state(ui: &Ui, id: Id, state: XyzState) {
    ui.ctx()
        .data_mut(|data| data.insert_temp(id.with("xyz_state"), state));
}

fn clear_xyz_state(ui: &Ui, id: Id) {
    ui.ctx()
        .data_mut(|data| data.remove::<XyzState>(id.with("xyz_state")));
}

fn clamp_value(value: f64, options: &NumericOptions) -> f64 {
    let value = if options.scale_guard {
        safe_scale(value)
    } else {
        value
    };
    value.clamp(*options.range.start(), *options.range.end())
}

fn menu_text(key: &str) -> String {
    let en = crate::i18n::text(key, crate::i18n::Language::En).unwrap_or(key);
    let zh = crate::i18n::text(key, crate::i18n::Language::Zh).unwrap_or(key);
    format!("{en} / {zh}")
}

#[derive(Default)]
struct FieldResult {
    response: Option<Response>,
    changed: bool,
    committed: bool,
    started: bool,
}

fn field(
    ui: &mut Ui,
    axis: Axis,
    value: &mut f64,
    options: &NumericOptions,
    budget_width: f32,
) -> FieldResult {
    let before = *value;
    let budget_width = budget_width.max(0.0);
    let mut draft = before;
    let parser = |text: &str| parse_finite(text).filter(|value| options.range.contains(value));
    let mut drag = DragValue::new(&mut draft)
        .speed(options.speed)
        .range(options.range.clone())
        .custom_parser(parser)
        .update_while_editing(false)
        .fixed_decimals(3);
    if options.mixed[axis.index()] {
        drag = drag.custom_formatter(|_, _| "—".to_owned());
    } else {
        drag = drag.custom_formatter(|value, _| {
            // Keep the formatter inside a narrow third-column budget. A
            // fixed-decimal ten-character value such as 123456.789 is wider
            // than a 300 px, three-column control, so use compact notation
            // before it can force the DragValue to overflow its column.
            if value.abs() >= 1_000_000.0 || (budget_width < 80.0 && value.abs() >= 100_000.0) {
                format!("{value:.2e}")
            } else {
                format!("{value:.3}")
            }
        });
    }
    let response = ui
        .add_enabled_ui(!options.read_only, |ui| {
            ui.set_width(budget_width);
            ui.add_sized(Vec2::new(budget_width, ui.spacing().interact_size.y), drag)
        })
        .inner
        .on_hover_cursor(CursorIcon::ResizeHorizontal);
    let id = response.id;
    let now = ui.input(|input| input.time);
    let mut state = field_state(ui, id).unwrap_or_default();
    let pointer_start = response.is_pointer_button_down_on() && !state.active;
    let started = response.drag_started() || response.gained_focus() || pointer_start;
    if started {
        state = FieldState {
            original: before,
            unsnapped: before,
            active: true,
        };
        set_field_state(ui, id, Some(state));
    }

    let mut invalid = false;
    if let Some(since) = invalid_since(ui, id) {
        invalid = invalid_highlight_active(now, since);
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

    let modifiers = ui.input(|input| input.modifiers);
    if response.is_pointer_button_down_on() && state.active {
        let delta = ui.input(|input| input.pointer.delta().x - input.pointer.delta().y);
        let speed = if modifiers.shift_only() {
            options.speed / 10.0
        } else {
            options.speed
        };
        state.unsnapped += f64::from(delta) * speed;
        if modifiers.command && options.snap.is_finite() && options.snap > 0.0 {
            draft = (state.unsnapped / options.snap).round() * options.snap;
        } else {
            draft = state.unsnapped;
        }
        set_field_state(ui, id, Some(state));
    }
    let draft_changed = draft != before && draft.is_finite() && options.range.contains(&draft);
    let draft = if draft_changed {
        clamp_value(draft, options)
    } else {
        draft
    };
    let mut changed = draft != before && draft.is_finite() && options.range.contains(&draft);
    if changed {
        *value = draft;
        set_invalid(ui, id, None);
    }

    let text = ui.ctx().data(|data| data.get_temp::<String>(id));
    let enter = ui.input(|input| input.key_pressed(Key::Enter));
    let text_commit = response.lost_focus() || (response.has_focus() && enter);
    let drag_commit = response.drag_stopped();
    let mut committed = false;
    if text_commit {
        let parsed = text
            .as_deref()
            .and_then(|text| parse_finite(text).filter(|value| options.range.contains(value)));
        if text.is_some() && parsed.is_none() {
            let original = if state.active { state.original } else { before };
            *value = original;
            set_invalid(ui, id, Some(now));
            set_field_state(ui, id, None);
            ui.painter().rect_stroke(
                response.rect,
                3.0,
                Stroke::new(1.5, ui.visuals().error_fg_color),
                StrokeKind::Inside,
            );
            return FieldResult {
                response: Some(response),
                changed: false,
                committed: false,
                started,
            };
        }
        if let Some(parsed) = parsed {
            *value = clamp_value(parsed, options);
            changed = *value != before;
        }
        let substantive = state.active && *value != state.original;
        committed = substantive;
        set_field_state(ui, id, None);
    } else if drag_commit {
        let substantive = state.active && *value != state.original;
        committed = substantive;
        set_field_state(ui, id, None);
    }
    if invalid {
        ui.painter().rect_stroke(
            response.rect,
            3.0,
            Stroke::new(1.5, ui.visuals().error_fg_color),
            StrokeKind::Inside,
        );
    }
    FieldResult {
        response: Some(response),
        changed,
        committed,
        started,
    }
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
    let mut state = xyz_state(ui, id).unwrap_or_else(|| XyzState::new(*values));
    let focused = ui.memory(|memory| memory.focused());
    let focused_axis = state
        .control_ids
        .iter()
        .position(|control_id| control_id.is_some() && *control_id == focused)
        .map(|index| Axis::ALL[index]);
    if !options.read_only {
        let paste = ui.input(|input| {
            input.events.iter().find_map(|event| match event {
                egui::Event::Paste(text) if focused_axis.is_some() => Some(text.clone()),
                _ => None,
            })
        });
        if let Some(text) = paste {
            let triple_intent = text.contains(',')
                || text.contains(';')
                || text.split_ascii_whitespace().count() != 1;
            if triple_intent {
                let paste_id = state.control_ids[focused_axis.unwrap().index()];
                ui.input_mut(|input| {
                    input.events.retain(|event| !matches!(event, egui::Event::Paste(candidate) if candidate == &text));
                });
                if let Some(parsed) = parse_triple(&text) {
                    let original = *values;
                    for (value, parsed) in values.iter_mut().zip(parsed) {
                        *value = clamp_value(parsed, &options);
                    }
                    output.menu_paste = true;
                    output.changed = *values != original;
                    output.axis = output.changed.then_some(focused_axis.unwrap());
                    if output.changed {
                        state.original = original;
                        state.active = false;
                        output.committed = true;
                    }
                } else if let Some(paste_id) = paste_id {
                    set_invalid(ui, paste_id, Some(ui.input(|input| input.time)));
                }
            }
        }
    }

    let xyz_before = *values;
    ui.columns(3, |columns| {
        for axis in Axis::ALL {
            let index = axis.index();
            let column = &mut columns[index];
            let column_rect = column.available_rect_before_wrap();
            let inner = column.allocate_ui_with_layout(
                Vec2::new(column_rect.width(), column.spacing().interact_size.y),
                Layout::left_to_right(Align::Center),
                |column| {
                    let (_, strip_rect) =
                        column.allocate_space(Vec2::new(5.0, column.spacing().interact_size.y));
                    column.add_sized(
                        Vec2::new(14.0, column.spacing().interact_size.y),
                        egui::Label::new(axis.label()),
                    );
                    let result = column
                        .push_id(id.with(axis), |column| {
                            let spacing = column.spacing().item_spacing.x;
                            let field_width =
                                (column_rect.width() - 5.0 - 14.0 - 2.0 * spacing).max(0.0);
                            field(column, axis, &mut values[index], &options, field_width)
                        })
                        .inner;
                    (result, strip_rect)
                },
            );
            let (result, strip_rect) = inner.inner;
            let Some(response) = result.response else {
                return;
            };
            output.control_ids[index] = Some(response.id);
            output.control_rects[index] = Some(response.rect);
            output.column_rects[index] = Some(column_rect);
            output.control_id = output.control_id.or(Some(response.id));
            output.changed |= result.changed;
            output.axis = output.axis.or(result.changed.then_some(axis));
            output.committed |= result.committed;
            if result.started && !state.active {
                state.original = xyz_before;
                state.active = true;
            }

            let strip = Rect::from_min_max(
                pos2(strip_rect.left() + 1.0, response.rect.top()),
                pos2(strip_rect.left() + 4.0, response.rect.bottom()),
            );
            output.axis_strip_rects[index] = Some(strip);
            column.painter().rect_filled(strip, 0.0, axis.color());
            if response.has_focus() {
                column.painter().rect_stroke(
                    response.rect,
                    3.0,
                    Stroke::new(1.0, Color32::from_rgb(76, 141, 255)),
                    StrokeKind::Inside,
                );
            }

            let xyz_snapshot = *values;
            let menu_response = if options.read_only {
                // Disabled egui widgets do not participate in pointer
                // interaction. Keep the real DragValue response for geometry
                // and focus, and add a separate hit target for its menu.
                column.interact(
                    response.rect,
                    response.id.with("readonly_menu"),
                    Sense::click(),
                )
            } else {
                response.clone()
            };
            menu_response.context_menu(|menu| {
                let reset = menu.add_enabled(
                    !options.read_only,
                    egui::Button::new(menu_text("numeric.reset_default")),
                );
                if reset.clicked() {
                    let previous = values[index];
                    values[index] = clamp_value(defaults[index], &options);
                    output.menu_reset = true;
                    output.changed |= values[index] != previous;
                    output.axis = output.axis.or((values[index] != previous).then_some(axis));
                    output.committed |= values[index] != previous;
                    menu.close();
                }
                let copy_current = menu.button(menu_text("numeric.copy_current"));
                if copy_current.clicked() {
                    menu.ctx().copy_text(format!("{:.3}", values[index]));
                    output.menu_copy = true;
                    menu.close();
                }
                if menu.button(menu_text("numeric.copy_xyz")).clicked() {
                    menu.ctx().copy_text(format!(
                        "{:.3} {:.3} {:.3}",
                        xyz_snapshot[0], xyz_snapshot[1], xyz_snapshot[2]
                    ));
                    output.menu_copy = true;
                    menu.close();
                }
                if menu
                    .add_enabled(
                        !options.read_only,
                        egui::Button::new(menu_text("numeric.paste_triple")),
                    )
                    .clicked()
                {
                    menu.ctx().send_viewport_cmd(ViewportCommand::RequestPaste);
                    output.menu_paste = true;
                    menu.close();
                }
            });

            let tab =
                Some(response.id) == focused && column.input(|input| input.key_pressed(Key::Tab));
            if tab {
                let shift = column.input(|input| input.modifiers.shift);
                let consumed = column.input_mut(|input| {
                    input.consume_key(
                        if shift {
                            Modifiers::SHIFT
                        } else {
                            Modifiers::NONE
                        },
                        Key::Tab,
                    )
                });
                if consumed {
                    let next = if shift { axis.previous() } else { axis.next() };
                    column.memory_mut(|memory| {
                        memory.request_focus(
                            output.control_ids[next.index()]
                                .or(state.control_ids[next.index()])
                                .unwrap_or(response.id),
                        )
                    });
                }
            }
        }
    });

    state.control_ids = output.control_ids;
    let cancel = state.active
        && (ui.input_mut(|input| input.consume_key(Modifiers::NONE, Key::Escape))
            || ui.input(|input| input.pointer.secondary_pressed()));
    if cancel {
        *values = state.original;
        output.changed = false;
        output.committed = false;
        output.canceled = true;
        for control_id in state.control_ids.into_iter().flatten() {
            set_field_state(ui, control_id, None);
        }
        clear_xyz_state(ui, id);
    } else if output.committed {
        clear_xyz_state(ui, id);
    } else {
        set_xyz_state(ui, id, state);
    }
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
