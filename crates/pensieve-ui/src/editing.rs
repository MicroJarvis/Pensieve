//! Checkpoint controls. Each widget edits a bounded draft. Project state is
//! published by the command channel, never by egui during text entry.
use crate::i18n::{self, Language};
use egui::{Color32, DragValue, Ui};
use pensieve_editor::{
    ColorCorrection, CropKeep, CropVolume, Modifier, ModifierNode, OpacityAdjustment, OutlierQuery,
    Transform,
    delivery::Format,
    workspace::{Action, Center, Mode, Scope, SelectionOp, Tool},
};
use serde_json::Value;
use std::ops::RangeInclusive;

fn finite(text: &str) -> Option<f64> {
    text.trim()
        .replace('−', "-")
        .parse::<f32>()
        .ok()
        .filter(|x| x.is_finite())
        .map(f64::from)
}
fn prefix(label: &str) -> String {
    if label.is_empty() {
        return String::new();
    }
    if label.ends_with(' ') {
        label.to_owned()
    } else {
        format!("{label} ")
    }
}
fn number(ui: &mut Ui, label: &str, value: &mut f32, range: RangeInclusive<f32>) {
    let mut draft = *value;
    if ui
        .add(
            DragValue::new(&mut draft)
                .speed(0.01)
                .prefix(prefix(label))
                .range(range.clone())
                .custom_parser(finite)
                .update_while_editing(false),
        )
        .changed()
        && draft.is_finite()
        && range.contains(&draft)
    {
        *value = draft;
    }
}
fn triple(ui: &mut Ui, label: &str, values: &mut [f32; 3], min: f32, max: f32) {
    ui.horizontal_wrapped(|ui| {
        ui.label(label);
        for v in values {
            number(ui, "", v, min..=max);
        }
    });
}
fn integer(ui: &mut Ui, label: &str, value: &mut u64, min: u64) {
    let mut draft = *value;
    let range = min..=u64::from(u32::MAX);
    if ui
        .add(
            DragValue::new(&mut draft)
                .prefix(prefix(label))
                .range(range.clone())
                .custom_parser(|s| s.trim().parse::<u32>().ok().map(f64::from))
                .update_while_editing(false),
        )
        .changed()
        && range.contains(&draft)
    {
        *value = draft;
    }
}
const TOOLS: [&str; 9] = [
    "edit.tool_click",
    "edit.tool_rectangle",
    "edit.tool_lasso",
    "edit.tool_brush",
    "edit.tool_sphere",
    "edit.tool_box",
    "edit.tool_color",
    "edit.tool_opacity",
    "edit.tool_outlier",
];
const NODES: [&str; 7] = [
    "edit.modifier_transform",
    "edit.modifier_crop",
    "edit.modifier_hide",
    "edit.modifier_delete",
    "edit.modifier_noise",
    "edit.modifier_color",
    "edit.modifier_opacity",
];
fn choices(ui: &mut Ui, labels: &[&str], language: Language, index: &mut usize) {
    ui.horizontal_wrapped(|ui| {
        for (i, key) in labels.iter().enumerate() {
            ui.selectable_value(index, i, i18n::text(key, language).unwrap_or(key));
        }
    });
}

/// Open a checkpoint without requiring a script. Scripts additionally allow
/// a fully calibrated pose, asymmetric focal lengths and custom clip planes.
pub struct CheckpointForm {
    run: u64,
    step: u64,
    instance: u64,
    focal: f32,
    translation: [f32; 3],
}
impl Default for CheckpointForm {
    fn default() -> Self {
        Self {
            run: 1,
            step: 1,
            instance: 1,
            focal: 480.,
            translation: [0.; 3],
        }
    }
}
impl CheckpointForm {
    pub fn show(&mut self, ui: &mut Ui, language: Language) {
        integer(
            ui,
            i18n::text("edit.form_run", language).unwrap(),
            &mut self.run,
            1,
        );
        integer(
            ui,
            i18n::text("edit.form_saved_step", language).unwrap(),
            &mut self.step,
            1,
        );
        integer(
            ui,
            i18n::text("edit.form_instance", language).unwrap(),
            &mut self.instance,
            1,
        );
        number(
            ui,
            i18n::text("edit.form_focal", language).unwrap(),
            &mut self.focal,
            1.0..=1e6,
        );
        triple(
            ui,
            i18n::text("edit.form_translation", language).unwrap(),
            &mut self.translation,
            -1e6,
            1e6,
        );
    }
    pub fn script(&self) -> pensieve_editor::workspace::Script {
        let f = f64::from(self.focal);
        pensieve_editor::workspace::Script {
            run: self.run,
            step: self.step as u32,
            instance: self.instance,
            view: pensieve_editor::workspace::View {
                size: [640, 480],
                pinhole: [f, f, 320., 240.],
                rotation_wxyz: [1., 0., 0., 0.],
                translation: self.translation.map(f64::from),
                clip: [0.001, 1e6],
            },
            commands: vec![],
        }
    }
}

pub struct Panel {
    size: [u32; 2],
    tool: usize,
    mode: Mode,
    op: SelectionOp,
    path: Vec<[f32; 2]>,
    center: [f32; 3],
    corner: [f32; 3],
    radius: f32,
    brush: f32,
    rgb: [f32; 3],
    threshold: f32,
    opacity: [f32; 2],
    neighbors: u64,
    node: usize,
    id: u64,
    index: u64,
    scope: Scope,
    transform: Transform,
    crop: CropVolume,
    color: ColorCorrection,
    adjust: OpacityAdjustment,
    version: u64,
    name: String,
    asset: u64,
    run: u64,
    steps: u64,
    format: usize,
    language: Language,
}
impl Panel {
    pub fn new(size: [u32; 2]) -> Self {
        Self {
            size,
            tool: 0,
            mode: Mode::VisibleFrontmost,
            op: SelectionOp::Replace,
            path: Vec::new(),
            center: [0.; 3],
            corner: [1.; 3],
            radius: 1.,
            brush: 8.,
            rgb: [0.5; 3],
            threshold: 0.2,
            opacity: [0., 1.],
            neighbors: 1,
            node: 0,
            id: 1,
            index: 0,
            scope: Scope::Selected,
            transform: Transform::default(),
            crop: CropVolume::boxed(Transform::default(), [1.; 3], CropKeep::KeepInside).unwrap(),
            color: Default::default(),
            adjust: Default::default(),
            version: 0,
            name: "baked".into(),
            asset: 2,
            run: 2,
            steps: 100,
            format: 0,
            language: Language::En,
        }
    }
    pub fn set_language(&mut self, language: Language) {
        self.language = language;
    }
    fn parameters(&mut self, ui: &mut Ui, action: &mut Option<Action>) {
        choices(ui, &TOOLS, self.language, &mut self.tool);
        if self.tool < 4 {
            ui.horizontal_wrapped(|ui| {
                for m in [
                    Mode::VisibleFrontmost,
                    Mode::DepthFiltered,
                    Mode::AllProjected,
                ] {
                    let key = match m {
                        Mode::VisibleFrontmost => "edit.mode_visible_frontmost",
                        Mode::DepthFiltered => "edit.mode_depth_filtered",
                        Mode::AllProjected => "edit.mode_all_projected",
                    };
                    ui.selectable_value(&mut self.mode, m, i18n::text(key, self.language).unwrap());
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            for op in [
                SelectionOp::Replace,
                SelectionOp::Add,
                SelectionOp::Subtract,
                SelectionOp::Intersect,
                SelectionOp::Toggle,
            ] {
                let key = match op {
                    SelectionOp::Replace => "edit.op_replace",
                    SelectionOp::Add => "edit.op_add",
                    SelectionOp::Subtract => "edit.op_subtract",
                    SelectionOp::Intersect => "edit.op_intersect",
                    SelectionOp::Toggle => "edit.op_toggle",
                };
                ui.selectable_value(&mut self.op, op, i18n::text(key, self.language).unwrap());
            }
        });
        ui.push_id(self.tool, |ui| match self.tool {
            3 => number(
                ui,
                i18n::text("edit.brush_px", self.language).unwrap(),
                &mut self.brush,
                0.1..=512.,
            ),
            4 | 5 => {
                triple(
                    ui,
                    i18n::text("edit.xyz", self.language).unwrap(),
                    &mut self.center,
                    -1e6,
                    1e6,
                );
                if self.tool == 4 {
                    number(
                        ui,
                        i18n::text("edit.radius", self.language).unwrap(),
                        &mut self.radius,
                        0.0001..=1e6,
                    );
                } else {
                    triple(
                        ui,
                        i18n::text("edit.other_corner", self.language).unwrap(),
                        &mut self.corner,
                        -1e6,
                        1e6,
                    );
                }
            }
            6 => {
                triple(
                    ui,
                    i18n::text("edit.linear_rgb", self.language).unwrap(),
                    &mut self.rgb,
                    0.,
                    1.,
                );
                number(
                    ui,
                    i18n::text("edit.distance", self.language).unwrap(),
                    &mut self.threshold,
                    0.0..=1.73205,
                );
            }
            7 => {
                let [mut low, mut high] = self.opacity;
                number(
                    ui,
                    i18n::text("edit.min_opacity", self.language).unwrap(),
                    &mut low,
                    0.0..=1.,
                );
                number(
                    ui,
                    i18n::text("edit.max_opacity", self.language).unwrap(),
                    &mut high,
                    0.0..=1.,
                );
                if low <= high {
                    self.opacity = [low, high];
                }
            }
            8 => self.noise(ui),
            _ => {}
        });
        if self.tool >= 4
            && ui
                .button(i18n::text("edit.apply_selection", self.language).unwrap())
                .clicked()
        {
            let tool = match self.tool {
                4 => Tool::Sphere {
                    center: self.center,
                    radius: self.radius,
                },
                5 => Tool::Box {
                    a: self.center,
                    b: self.corner,
                },
                6 => Tool::Color {
                    rgb: self.rgb,
                    threshold: self.threshold,
                },
                7 => Tool::Opacity {
                    min: self.opacity[0],
                    max: self.opacity[1],
                },
                _ => Tool::Outlier(self.query()),
            };
            *action = Some(Action::Select { tool, op: self.op });
        }
    }
    fn query(&self) -> OutlierQuery {
        OutlierQuery::new(self.radius, self.neighbors as f32)
    }
    fn noise(&mut self, ui: &mut Ui) {
        number(
            ui,
            i18n::text("edit.neighborhood", self.language).unwrap(),
            &mut self.radius,
            0.0001..=1e6,
        );
        integer(
            ui,
            i18n::text("edit.neighbors", self.language).unwrap(),
            &mut self.neighbors,
            0,
        );
        self.neighbors = self.neighbors.min(1 << 24);
    }
    fn stack(&mut self, ui: &mut Ui, state: &Value, action: &mut Option<Action>) {
        ui.heading(i18n::text("edit.modifiers", self.language).unwrap());
        for node in state["nodes"].as_array().unwrap() {
            let id = node["id"].as_u64().unwrap();
            let mut enabled = node["enabled"] == true;
            ui.horizontal_wrapped(|ui| {
                if ui.checkbox(&mut enabled, format!("#{id}")).changed() {
                    *action = Some(Action::Enable { id, enabled });
                }
                let kind = node["modifier"]
                    .as_str()
                    .or_else(|| {
                        node["modifier"]
                            .as_object()?
                            .keys()
                            .next()
                            .map(String::as_str)
                    })
                    .unwrap_or(i18n::text("edit.modifier_unknown", self.language).unwrap());
                if ui
                    .selectable_label(
                        id == self.id,
                        i18n::text(
                            match kind {
                                "Transform" => "edit.modifier_transform",
                                "Crop" => "edit.modifier_crop",
                                "Hide" => "edit.modifier_hide",
                                "LogicalDelete" => "edit.modifier_delete",
                                "NoiseRemoval" => "edit.modifier_noise",
                                "ColorCorrection" => "edit.modifier_color",
                                "OpacityAdjustment" => "edit.modifier_opacity",
                                _ => "edit.modifier_unknown",
                            },
                            self.language,
                        )
                        .unwrap(),
                    )
                    .on_hover_text(node.to_string())
                    .clicked()
                {
                    self.id = id;
                    if let Ok(node) = serde_json::from_value::<ModifierNode>(node.clone()) {
                        self.load(node.modifier);
                    }
                }
                if ui
                    .button(i18n::text("edit.modifier_remove", self.language).unwrap())
                    .clicked()
                {
                    *action = Some(Action::Remove { id });
                }
            });
        }
        let mut enabled = state["enabled"] == true;
        if ui
            .checkbox(
                &mut enabled,
                i18n::text("edit.modifier_stack_enabled", self.language).unwrap(),
            )
            .changed()
        {
            *action = Some(Action::Stack { enabled });
        }
        if ui
            .button(i18n::text("edit.modifier_sort", self.language).unwrap())
            .clicked()
        {
            *action = Some(Action::SortDefault);
        }
        integer(
            ui,
            i18n::text("edit.modifier_node_id", self.language).unwrap(),
            &mut self.id,
            1,
        );
        integer(
            ui,
            i18n::text("edit.modifier_index", self.language).unwrap(),
            &mut self.index,
            0,
        );
        let id = self.id;
        if ui
            .button(i18n::text("edit.modifier_move", self.language).unwrap())
            .clicked()
        {
            *action = Some(Action::Reorder {
                id,
                index: self.index as usize,
            });
        }
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(
                &mut self.scope,
                Scope::All,
                i18n::text("edit.modifier_scope_all", self.language).unwrap(),
            );
            ui.selectable_value(
                &mut self.scope,
                Scope::Selected,
                i18n::text("edit.modifier_scope_selected", self.language).unwrap(),
            );
            if ui
                .button(i18n::text("edit.modifier_set_scope", self.language).unwrap())
                .clicked()
            {
                *action = Some(Action::Scope {
                    id,
                    scope: self.scope.clone(),
                });
            }
        });
        choices(ui, &NODES, self.language, &mut self.node);
        let value = ui
            .push_id(("modifier", self.node), |ui| match self.node {
                0 => {
                    triple(
                        ui,
                        i18n::text("edit.modifier_translation", self.language).unwrap(),
                        &mut self.transform.translation,
                        -1e6,
                        1e6,
                    );
                    triple(
                        ui,
                        i18n::text("edit.modifier_scale", self.language).unwrap(),
                        &mut self.transform.scale,
                        1e-6,
                        1e6,
                    );
                    Modifier::Transform(self.transform)
                }
                1 => {
                    triple(
                        ui,
                        i18n::text("edit.modifier_center", self.language).unwrap(),
                        &mut self.crop.transform.translation,
                        -1e6,
                        1e6,
                    );
                    match &mut self.crop.shape {
                        pensieve_editor::CropShape::Box { half_extents } => triple(
                            ui,
                            i18n::text("edit.modifier_half_extents", self.language).unwrap(),
                            half_extents,
                            1e-6,
                            1e6,
                        ),
                        pensieve_editor::CropShape::Sphere { radius } => number(
                            ui,
                            i18n::text("edit.modifier_radius", self.language).unwrap(),
                            radius,
                            1e-6..=1e6,
                        ),
                    }
                    ui.horizontal(|ui| {
                        if ui
                            .button(i18n::text("edit.modifier_box", self.language).unwrap())
                            .clicked()
                        {
                            self.crop.shape = pensieve_editor::CropShape::Box {
                                half_extents: [1.; 3],
                            };
                        }
                        if ui
                            .button(i18n::text("edit.modifier_sphere", self.language).unwrap())
                            .clicked()
                        {
                            self.crop.shape = pensieve_editor::CropShape::Sphere { radius: 1. };
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.selectable_value(
                            &mut self.crop.keep,
                            CropKeep::KeepInside,
                            i18n::text("edit.modifier_inside", self.language).unwrap(),
                        );
                        ui.selectable_value(
                            &mut self.crop.keep,
                            CropKeep::KeepOutside,
                            i18n::text("edit.modifier_outside", self.language).unwrap(),
                        );
                    });
                    Modifier::Crop(self.crop)
                }
                2 => Modifier::Hide,
                3 => Modifier::LogicalDelete,
                4 => {
                    self.noise(ui);
                    Modifier::NoiseRemoval(self.query())
                }
                5 => {
                    triple(
                        ui,
                        i18n::text("edit.modifier_gain", self.language).unwrap(),
                        &mut self.color.gain,
                        0.,
                        8.,
                    );
                    number(
                        ui,
                        i18n::text("edit.modifier_bias", self.language).unwrap(),
                        &mut self.color.bias,
                        -1.0..=1.,
                    );
                    number(
                        ui,
                        i18n::text("edit.modifier_saturation", self.language).unwrap(),
                        &mut self.color.saturation,
                        0.0..=8.,
                    );
                    number(
                        ui,
                        i18n::text("edit.modifier_contrast", self.language).unwrap(),
                        &mut self.color.contrast,
                        0.0..=8.,
                    );
                    Modifier::ColorCorrection(self.color)
                }
                _ => {
                    number(
                        ui,
                        i18n::text("edit.modifier_scale", self.language).unwrap(),
                        &mut self.adjust.scale,
                        0.0..=8.,
                    );
                    number(
                        ui,
                        i18n::text("edit.modifier_offset", self.language).unwrap(),
                        &mut self.adjust.offset,
                        -1.0..=1.,
                    );
                    Modifier::OpacityAdjustment(self.adjust)
                }
            })
            .inner;
        ui.horizontal(|ui| {
            let at_limit = state["nodes"]
                .as_array()
                .is_some_and(|nodes| nodes.len() >= pensieve_editor::MAX_MODIFIER_NODES);
            let mut add = ui.add_enabled(
                !at_limit,
                egui::Button::new(i18n::text("edit.modifier_add", self.language).unwrap()),
            );
            if at_limit {
                add = add.on_disabled_hover_text(
                    i18n::text("edit.modifier_limit_hint", self.language).unwrap(),
                );
                ui.label(i18n::text("edit.modifier_limit", self.language).unwrap());
            }
            if add.clicked() {
                *action = Some(Action::Add {
                    id,
                    value: value.clone(),
                    scope: self.scope.clone(),
                });
            }
            if ui
                .button(i18n::text("edit.modifier_update", self.language).unwrap())
                .clicked()
            {
                *action = Some(Action::Update { id, value });
            }
        });
    }
    fn load(&mut self, value: Modifier) {
        self.node = match value {
            Modifier::Transform(t) => {
                self.transform = t;
                0
            }
            Modifier::Crop(c) => {
                self.crop = c;
                1
            }
            Modifier::Hide => 2,
            Modifier::LogicalDelete => 3,
            Modifier::NoiseRemoval(q) => {
                self.radius = q.radius;
                self.neighbors = q.min_neighbors as u64;
                4
            }
            Modifier::ColorCorrection(c) => {
                self.color = c;
                5
            }
            Modifier::OpacityAdjustment(o) => {
                self.adjust = o;
                6
            }
            _ => 0,
        };
    }

    fn cancel_modifier_preview(&mut self, state: &Value) {
        let restored = state["nodes"]
            .as_array()
            .and_then(|nodes| {
                nodes
                    .iter()
                    .find(|node| node["id"].as_u64() == Some(self.id))
            })
            .and_then(|node| serde_json::from_value::<ModifierNode>(node.clone()).ok())
            .map(|node| self.load(node.modifier));
        if restored.is_none() {
            self.transform = Transform::default();
            self.crop = CropVolume::boxed(Transform::default(), [1.; 3], CropKeep::KeepInside)
                .expect("default crop volume");
            self.color = Default::default();
            self.adjust = Default::default();
        }
    }
    fn delivery(&mut self, ui: &mut Ui, action: &mut Option<Action>) {
        ui.heading(i18n::text("edit.delivery", self.language).unwrap());
        integer(
            ui,
            i18n::text("edit.modifier_new_asset", self.language).unwrap(),
            &mut self.asset,
            1,
        );
        choices(
            ui,
            &[
                "edit.modifier_bake",
                "edit.modifier_ply",
                "edit.modifier_sog2",
                "edit.modifier_sog3",
            ],
            self.language,
            &mut self.format,
        );
        ui.label(i18n::text("edit.modifier_new_folder", self.language).unwrap());
        ui.text_edit_singleline(&mut self.name);
        if ui
            .button(i18n::text("edit.modifier_publish", self.language).unwrap())
            .clicked()
        {
            let format = [
                Format::Bake {
                    asset: self.asset,
                    mode: pensieve_editor::delivery::BakeMode::CompactLogicalDeleted,
                },
                Format::Ply,
                Format::SogV2,
                Format::SogV3,
            ][self.format];
            *action = Some(Action::Deliver {
                format,
                name: self.name.clone(),
            });
        }
        integer(
            ui,
            i18n::text("edit.modifier_new_run", self.language).unwrap(),
            &mut self.run,
            1,
        );
        integer(
            ui,
            i18n::text("edit.modifier_steps", self.language).unwrap(),
            &mut self.steps,
            1,
        );
        if ui
            .button(i18n::text("edit.modifier_retrain", self.language).unwrap())
            .clicked()
        {
            *action = Some(Action::Retrain {
                run: self.run,
                asset: self.asset,
                steps: self.steps as u32,
            });
        }
    }
    fn viewport(
        &mut self,
        ui: &mut Ui,
        centers: &[Center],
        locked: bool,
        action: &mut Option<Action>,
    ) {
        let [w, h] = self.size.map(|n| n as f32);
        let scale = (ui.available_width() / w).min(ui.available_height() / h);
        if !scale.is_finite() || scale <= 0. {
            self.path.clear();
            return;
        }
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(w, h) * scale, egui::Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0., Color32::from_rgb(18, 24, 32));
        let to_screen = |p: [f32; 2]| rect.min + egui::Vec2::from(p) * scale;
        let local = |pos: egui::Pos2| {
            let v = (pos - rect.min) / scale;
            [v.x, v.y]
        };
        for center in centers {
            let [r, g, b, a] = center.rgba;
            let color = if center.selected {
                Color32::from_rgba_unmultiplied(255, 179, 46, a.max(51))
            } else {
                Color32::from_rgba_unmultiplied(r, g, b, a.max(51))
            };
            painter.circle_filled(
                to_screen(center.pixel),
                if center.selected { 2.5 } else { 2. },
                color,
            );
            if center.selected {
                painter.circle_stroke(
                    to_screen(center.pixel),
                    3.5,
                    egui::Stroke::new(1., Color32::from_rgb(255, 179, 46)),
                );
            }
        }
        if !locked
            || self.tool >= 4
            || ui.input(|i| {
                !i.focused || i.key_pressed(egui::Key::Escape) || i.pointer.secondary_down()
            })
        {
            self.path.clear();
            return;
        }
        let mode = self.mode;
        if self.tool == 0 {
            if response.clicked()
                && let Some(pos) = response.interact_pointer_pos()
            {
                *action = Some(Action::Select {
                    tool: Tool::Click {
                        pixel: local(pos),
                        mode,
                    },
                    op: self.op,
                });
            }
            return;
        }
        if response.drag_started()
            && let Some(start) = ui.input(|i| i.pointer.press_origin())
        {
            self.path = vec![local(start)];
        }
        if response.dragged() || response.drag_stopped() {
            if let Some(pos) = response.interact_pointer_pos()
                && !self.path.is_empty()
                && self.path.last() != Some(&local(pos))
            {
                self.path.push(local(pos));
            }
            if self.path.len() >= 2 {
                let start = self.path[0];
                let end = *self.path.last().unwrap();
                let stroke = egui::Stroke::new(1.5, Color32::GOLD);
                if self.tool == 1 {
                    painter.rect_stroke(
                        egui::Rect::from_two_pos(to_screen(start), to_screen(end)),
                        0.,
                        stroke,
                        egui::StrokeKind::Inside,
                    );
                } else {
                    for pair in self.path.windows(2) {
                        painter.line_segment([to_screen(pair[0]), to_screen(pair[1])], stroke);
                    }
                }
                if response.drag_stopped() {
                    let path = std::mem::take(&mut self.path);
                    let tool = match self.tool {
                        1 => Tool::Rectangle {
                            first: start,
                            second: end,
                            mode,
                        },
                        2 => Tool::Lasso { path, mode },
                        _ => Tool::Brush {
                            path,
                            radius: self.brush,
                            mode,
                        },
                    };
                    *action = Some(Action::Select { tool, op: self.op });
                }
            }
        } else {
            self.path.clear();
        }
    }
    pub fn show(&mut self, ui: &mut Ui, state: &Value, centers: &[Center]) -> Option<Action> {
        if state.get("nodes").and_then(Value::as_array).is_none()
            || state.get("selected").and_then(Value::as_array).is_none()
            || state.get("epoch").and_then(Value::as_u64).is_none()
        {
            ui.label(i18n::text("editor.not_ready", self.language).unwrap());
            return None;
        }
        if ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
            self.cancel_modifier_preview(state);
            self.path.clear();
            return None;
        }
        let mut action = None;
        let locked = state["phase"] == "Locked";
        let paused = state["phase"] == "Paused";
        let status = if state["completed"] == true {
            i18n::text("edit.completed", self.language).unwrap()
        } else {
            state["training"]
                .as_str()
                .unwrap_or_else(|| i18n::text("edit.unavailable", self.language).unwrap())
        };
        ui.horizontal_wrapped(|ui| {
            ui.strong(
                i18n::format(
                    "edit.run_step",
                    self.language,
                    &[
                        ("run", &state["run"].to_string()),
                        ("step", &state["step"].to_string()),
                        ("status", status),
                    ],
                )
                .unwrap(),
            );
            if locked {
                ui.label(
                    i18n::format(
                        "edit.locked_snapshot",
                        self.language,
                        &[
                            ("epoch", &state["epoch"].to_string()),
                            (
                                "snapshot",
                                &state["snapshot"]["parameters"].as_str().unwrap()[..12],
                            ),
                        ],
                    )
                    .unwrap(),
                );
            } else if paused {
                ui.label(i18n::text("edit.readonly_lock", self.language).unwrap());
                if ui
                    .button(i18n::text("edit.lock_snapshot", self.language).unwrap())
                    .clicked()
                {
                    action = Some(Action::Lock);
                }
            } else {
                ui.label(i18n::text("edit.readonly_pause", self.language).unwrap());
                if ui
                    .button(i18n::text("edit.pause", self.language).unwrap())
                    .clicked()
                {
                    action = Some(Action::Pause);
                }
            }
            if (locked || paused && state["completed"] != true)
                && ui
                    .button(i18n::text("edit.return", self.language).unwrap())
                    .clicked()
            {
                action = Some(Action::Return);
            }
        });
        ui.label(
            i18n::format(
                "edit.instance_summary",
                self.language,
                &[
                    ("instance", &state["instance"].to_string()),
                    (
                        "selected",
                        &state["selected"].as_array().unwrap().len().to_string(),
                    ),
                    ("version", &state["version"].to_string()),
                ],
            )
            .unwrap(),
        );
        if let Some(history) = state.get("history") {
            ui.collapsing(
                i18n::format(
                    "edit.history_title",
                    self.language,
                    &[
                        ("cursor", &history["cursor"].to_string()),
                        ("bytes", &history["bytes"].to_string()),
                        ("undo", &history["branch"]["undo"].to_string()),
                        ("redo", &history["branch"]["redo"].to_string()),
                    ],
                )
                .unwrap(),
                |ui| {
                    ui.label(
                        i18n::format(
                            "edit.history_left",
                            self.language,
                            &[
                                ("undo", &history["branch"]["undo"].to_string()),
                                ("current", &history["current"].to_string()),
                                ("generation", &history["generation"].to_string()),
                            ],
                        )
                        .unwrap(),
                    );
                    let initial_selected = history["current"].as_u64() == Some(0);
                    let initial = ui.add_enabled(
                        locked,
                        egui::Button::selectable(
                            initial_selected,
                            i18n::text("edit.history_initial", self.language).unwrap(),
                        ),
                    );
                    if initial.clicked() {
                        self.version = 0;
                        action = Some(Action::Seek { version: 0 });
                    }
                    if !locked {
                        initial.on_disabled_hover_text(
                            i18n::text("edit.history_read_only", self.language).unwrap(),
                        );
                    }
                    if let Some(records) = history["records"].as_array() {
                        for record in records {
                            let version = record["version"].as_u64().unwrap_or_default();
                            let label = record["label"].as_str().unwrap_or("");
                            let selected = history["current"].as_u64() == Some(version);
                            let label = i18n::format(
                                "edit.history_command",
                                self.language,
                                &[
                                    ("version", &version.to_string()),
                                    ("label", label),
                                    ("bytes", &record["payload_bytes"].to_string()),
                                ],
                            )
                            .unwrap();
                            let response =
                                ui.add_enabled(locked, egui::Button::selectable(selected, label));
                            if response.clicked() {
                                self.version = version;
                                action = Some(Action::Seek { version });
                            }
                            if !locked {
                                response.on_disabled_hover_text(
                                    i18n::text("edit.history_read_only", self.language).unwrap(),
                                );
                            }
                        }
                    }
                },
            );
        }
        let before = (self.tool, self.op, self.mode);
        let narrow = ui.available_width() < 500.;
        let layout = if narrow {
            egui::Layout::top_down(egui::Align::Min)
        } else {
            egui::Layout::left_to_right(egui::Align::Min)
        };
        ui.with_layout(layout, |ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(
                    310.,
                    if narrow {
                        ui.available_height() * 0.55
                    } else {
                        ui.available_height()
                    },
                ),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.set_width(290.);
                        ui.push_id((state["epoch"].as_u64(), locked), |ui| {
                            let controls = ui.add_enabled_ui(locked, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .button(i18n::text("edit.undo", self.language).unwrap())
                                        .clicked()
                                    {
                                        action = Some(Action::Undo);
                                    }
                                    if ui
                                        .button(i18n::text("edit.redo", self.language).unwrap())
                                        .clicked()
                                    {
                                        action = Some(Action::Redo);
                                    }
                                    integer(
                                        ui,
                                        &format!(
                                            "{} ",
                                            i18n::text("edit.version", self.language).unwrap()
                                        ),
                                        &mut self.version,
                                        0,
                                    );
                                    if ui
                                        .button(i18n::text("edit.seek", self.language).unwrap())
                                        .clicked()
                                    {
                                        action = Some(Action::Seek {
                                            version: self.version,
                                        });
                                    }
                                });
                                self.parameters(ui, &mut action);
                                self.stack(ui, state, &mut action);
                                self.delivery(ui, &mut action);
                            });
                            if !locked {
                                controls.response.on_disabled_hover_text(
                                    i18n::text("edit.edit_guard", self.language).unwrap(),
                                );
                            }
                        });
                    });
                },
            );
            if before != (self.tool, self.op, self.mode) || action.is_some() {
                self.path.clear();
            }
            self.viewport(ui, centers, locked && action.is_none(), &mut action);
        });
        action
    }
}
