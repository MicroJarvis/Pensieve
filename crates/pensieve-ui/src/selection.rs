//! Controls for a locked edit viewport. The displayed count is derived from
//! the published set so a rejected edit cannot leave an optimistic UI count.
use crate::i18n::{self, Language};
use pensieve_application::picking::{EditPicks, LockedInstance};
use pensieve_editor::{
    outlier::OutlierQuery,
    selection::{Operation, PickingMode, SelectionSet},
};
use pensieve_gpu::Gpu;
use pensieve_viewport::picking::PickQuery;

mod click;
pub use click::{ClickAction, ClickRecord, ClickViewport};

type Failure = Box<dyn std::error::Error + Send + Sync>;

#[derive(Clone, Copy, PartialEq)]
pub struct SelectionPanel {
    pub tool: SelectionTool,
    pub mode: PickingMode,
    pub last_depth_mode: PickingMode,
    operation: Operation,
    radius: f32,
    color: [f32; 3],
    color_threshold: f32,
    opacity: [f32; 2],
    opacity_generation: u64,
    outlier_radius: f32,
    outlier_neighbors: u32,
    language: Language,
    apply_special: bool,
    eyedropper: bool,
    sample_error: Option<ColorSampleError>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorSampleError {
    Transparent,
    NonFinite,
}

impl std::fmt::Display for ColorSampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Transparent => f.write_str("transparent background"),
            Self::NonFinite => f.write_str("non-finite color sample"),
        }
    }
}

impl std::error::Error for ColorSampleError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionTool {
    Click,
    Rectangle,
    Lasso,
    Brush,
    Sphere,
    Box,
    Color,
    Opacity,
    Outlier,
}

impl SelectionTool {
    fn is_world(self) -> bool {
        matches!(self, Self::Sphere | Self::Box)
    }

    pub fn is_screen(self) -> bool {
        matches!(
            self,
            Self::Click | Self::Rectangle | Self::Lasso | Self::Brush
        )
    }

    pub fn is_special(self) -> bool {
        matches!(self, Self::Color | Self::Opacity | Self::Outlier)
    }
}

impl Default for SelectionPanel {
    fn default() -> Self {
        Self {
            tool: SelectionTool::Click,
            mode: PickingMode::VisibleOnly,
            last_depth_mode: PickingMode::VisibleOnly,
            operation: Operation::Replace,
            radius: 8.,
            color: [0.5; 3],
            color_threshold: 0.2,
            opacity: [0., 1.],
            opacity_generation: 0,
            outlier_radius: 1.,
            outlier_neighbors: 1,
            language: Language::En,
            apply_special: false,
            eyedropper: false,
            sample_error: None,
        }
    }
}

impl SelectionPanel {
    pub fn tool(&self) -> SelectionTool {
        self.tool
    }

    pub fn set_tool(&mut self, tool: SelectionTool) {
        if self.tool != tool {
            self.tool = tool;
        }
    }

    pub fn set_language(&mut self, language: Language) {
        self.language = language;
    }

    pub fn adjust_radius(&mut self, delta: f32) {
        if delta.is_finite() {
            self.radius = (self.radius + delta).clamp(8., 200.);
        }
    }

    pub fn radius(&self) -> f32 {
        self.radius
    }

    pub fn toggle_depth_mode(&mut self) {
        if self.mode == PickingMode::Through {
            self.mode = self.last_depth_mode;
        } else {
            self.last_depth_mode = self.mode;
            self.mode = PickingMode::Through;
        }
    }

    pub fn set_depth_mode(&mut self, mode: PickingMode) {
        if mode != PickingMode::Through {
            self.last_depth_mode = mode;
        }
        self.mode = mode;
    }

    pub fn mode(&self) -> PickingMode {
        self.mode
    }

    pub fn take_special_apply(&mut self) -> bool {
        std::mem::take(&mut self.apply_special)
    }

    pub fn eyedropper(&self) -> bool {
        self.eyedropper
    }

    pub fn toggle_eyedropper(&mut self) {
        self.eyedropper = !self.eyedropper;
        self.sample_error = None;
    }

    pub fn take_sample_error(&mut self) -> Option<ColorSampleError> {
        self.sample_error.take()
    }

    /// Convert an RGBA8 sample from the Studio framebuffer into the linear
    /// color space used by the color-selection query. Transparent pixels are
    /// rejected before they can alter a query or selection history.
    pub fn set_color_from_rgba(&mut self, rgba: [u8; 4]) -> Result<[f32; 3], ColorSampleError> {
        if rgba[3] == 0 {
            self.sample_error = Some(ColorSampleError::Transparent);
            return Err(ColorSampleError::Transparent);
        }
        let linear = std::array::from_fn(|channel| {
            let value = rgba[channel];
            let srgb = f32::from(value) / 255.0;
            if srgb <= 0.04045 {
                srgb / 12.92
            } else {
                ((srgb + 0.055) / 1.055).powf(2.4)
            }
        });
        if !linear.iter().all(|value| value.is_finite()) {
            self.sample_error = Some(ColorSampleError::NonFinite);
            return Err(ColorSampleError::NonFinite);
        }
        self.color = linear;
        self.eyedropper = false;
        self.sample_error = None;
        Ok(linear)
    }

    pub fn color_query(
        &self,
        camera_pos: [f32; 3],
        sh: pensieve_gpu::color_select::ShEvaluation,
    ) -> pensieve_gpu::color_select::ColorSelectQuery {
        pensieve_gpu::color_select::ColorSelectQuery::new(
            self.color,
            self.color_threshold,
            pensieve_gpu::color_select::ColorSpace::LinearRgb,
            sh,
            camera_pos,
        )
    }

    pub fn opacity_query(&self) -> pensieve_gpu::opacity_select::OpacitySelectQuery {
        pensieve_gpu::opacity_select::OpacitySelectQuery::new(self.opacity[0], self.opacity[1])
    }

    pub fn opacity_generation(&self) -> u64 {
        self.opacity_generation
    }

    pub fn set_opacity_range(&mut self, min: f32, max: f32) {
        let min = min.clamp(0., 1.);
        let max = max.clamp(min, 1.);
        if self.opacity != [min, max] {
            self.opacity = [min, max];
            self.opacity_generation = self.opacity_generation.wrapping_add(1);
        }
    }

    pub fn set_outlier_query(&mut self, radius: f32, neighbors: u32) {
        let radius = radius.max(0.0001);
        if self.outlier_radius != radius || self.outlier_neighbors != neighbors {
            self.outlier_radius = radius;
            self.outlier_neighbors = neighbors;
        }
    }

    pub fn trigger_special_apply(&mut self) {
        self.apply_special = true;
    }

    pub fn outlier_query(&self) -> OutlierQuery {
        OutlierQuery::new(self.outlier_radius, self.outlier_neighbors as f32)
    }

    pub fn operation(&self) -> Operation {
        self.operation
    }

    pub fn operation_with_modifiers(&self, modifiers: egui::Modifiers) -> Operation {
        if modifiers.alt {
            Operation::Subtract
        } else if modifiers.shift {
            Operation::Union
        } else {
            self.operation
        }
    }

    pub fn accept(
        &self,
        gpu: &Gpu,
        selection: &mut SelectionSet,
        sources: &[LockedInstance<'_>],
        query: PickQuery,
        picks: EditPicks,
    ) -> Result<(), Failure> {
        selection.apply_picks(gpu, sources, query, picks, self.mode, self.operation)
    }

    /// The count and Clear button are scoped to the active instance.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        gpu: &Gpu,
        selection: &mut SelectionSet,
        active: &LockedInstance<'_>,
    ) -> Result<(), Failure> {
        let count = selection.selected(active)?.len();
        if self.controls(ui, count) {
            selection.clear(gpu, active)?;
        }
        Ok(())
    }

    fn controls(&mut self, ui: &mut egui::Ui, count: usize) -> bool {
        self.toolbar(ui, count, true)
    }

    fn toolbar(&mut self, ui: &mut egui::Ui, count: usize, _world_tools: bool) -> bool {
        let language = self.language;
        let tr = |key| i18n::text(key, language).unwrap_or(key);
        ui.horizontal_wrapped(|ui| {
            for (tool, key) in [
                (SelectionTool::Click, "selection.tool.click"),
                (SelectionTool::Rectangle, "selection.tool.rectangle"),
                (SelectionTool::Lasso, "selection.tool.lasso"),
                (SelectionTool::Brush, "selection.tool.brush"),
                (SelectionTool::Sphere, "selection.tool.sphere"),
                (SelectionTool::Box, "selection.tool.box"),
                (SelectionTool::Color, "selection.tool.color"),
                (SelectionTool::Opacity, "selection.tool.opacity"),
                (SelectionTool::Outlier, "selection.tool.outlier"),
            ] {
                let response = ui.selectable_value(&mut self.tool, tool, tr(key));
                if response.changed() {
                    self.apply_special = false;
                }
            }
            if self.tool == SelectionTool::Brush {
                ui.label(tr("selection.radius"));
                ui.add(
                    egui::DragValue::new(&mut self.radius)
                        .range(8.0..=200.0)
                        .speed(0.25)
                        .suffix(" pt"),
                );
                self.radius = self.radius.clamp(8., 200.);
            } else if self.tool == SelectionTool::Color {
                for value in &mut self.color {
                    ui.add(egui::DragValue::new(value).range(0.0..=1.0).speed(0.01));
                }
                ui.label(tr("selection.threshold"));
                ui.add(
                    egui::DragValue::new(&mut self.color_threshold)
                        .range(0.0..=1.73205)
                        .speed(0.01),
                );
                if ui.button(tr("selection.eyedropper")).clicked() {
                    self.toggle_eyedropper();
                }
                self.apply_special = ui.button(tr("selection.apply")).clicked();
            } else if self.tool == SelectionTool::Opacity {
                ui.label(tr("selection.opacity_min"));
                let min_changed = ui
                    .add(egui::DragValue::new(&mut self.opacity[0]).range(0.0..=1.0))
                    .changed();
                ui.label(tr("selection.opacity_max"));
                let max_changed = ui
                    .add(egui::DragValue::new(&mut self.opacity[1]).range(0.0..=1.0))
                    .changed();
                self.opacity[0] = self.opacity[0].clamp(0., 1.);
                self.opacity[1] = self.opacity[1].clamp(self.opacity[0], 1.);
                if min_changed || max_changed {
                    self.opacity_generation = self.opacity_generation.wrapping_add(1);
                }
                self.apply_special = ui.button(tr("selection.apply")).clicked();
            } else if self.tool == SelectionTool::Outlier {
                ui.label(tr("selection.outlier_radius"));
                ui.add(
                    egui::DragValue::new(&mut self.outlier_radius)
                        .range(0.0001..=1e6)
                        .speed(0.01),
                );
                ui.label(tr("selection.outlier_neighbors"));
                ui.add(egui::DragValue::new(&mut self.outlier_neighbors).range(0..=1 << 24));
                self.apply_special = ui.button(tr("selection.apply")).clicked();
            }
            if !self.tool.is_world() && !self.tool.is_special() {
                for (mode, label) in [
                    (PickingMode::VisibleOnly, tr("selection.mode.visible")),
                    (PickingMode::Through, tr("selection.mode.through")),
                    (PickingMode::Dominant, tr("selection.mode.dominant")),
                ] {
                    let response = ui.selectable_label(self.mode == mode, label);
                    if response.clicked() {
                        self.set_depth_mode(mode);
                    }
                }
                ui.separator();
            }
            if !self.tool.is_special() {
                for (op, label) in [
                    (Operation::Replace, tr("selection.op.replace")),
                    (
                        Operation::Union,
                        if self.tool == SelectionTool::Brush || self.tool.is_world() {
                            tr("selection.op.add")
                        } else {
                            tr("selection.op.union")
                        },
                    ),
                    (Operation::Intersect, tr("selection.op.intersect")),
                    (Operation::Subtract, tr("selection.op.subtract")),
                    (Operation::Toggle, tr("selection.op.toggle")),
                ] {
                    ui.selectable_value(&mut self.operation, op, label);
                }
            }
            ui.label(
                i18n::format(
                    "selection.selected",
                    language,
                    &[("count", &count.to_string())],
                )
                .unwrap_or_else(|| format!("Selected {count}")),
            );
            let clear = ui
                .add_enabled(count != 0, egui::Button::new(tr("selection.clear")))
                .on_disabled_hover_text(tr("selection.clear_disabled"));
            clear.clicked()
        })
        .inner
    }
}

#[cfg(test)]
mod tests {
    use super::{ColorSampleError, SelectionPanel};

    #[test]
    fn rgba_sample_linearizes_and_rejects_transparency() {
        let mut panel = SelectionPanel::default();
        assert_eq!(
            panel.set_color_from_rgba([128, 64, 255, 255]).unwrap(),
            panel.color
        );
        assert!((panel.color[0] - 0.215_860_5).abs() < 1e-6);
        assert_eq!(
            panel.set_color_from_rgba([0, 0, 0, 0]),
            Err(ColorSampleError::Transparent)
        );
        assert_eq!(
            panel.color,
            [128_u8, 64, 255].map(|value| {
                let value = f32::from(value) / 255.0;
                if value <= 0.04045 {
                    value / 12.92
                } else {
                    ((value + 0.055) / 1.055).powf(2.4_f32)
                }
            })
        );
    }
}

#[test]
fn count_modes_and_clear_follow_the_active_instance() {
    use egui::{Context, Event, RawInput, Shape};
    let ctx = Context::default();
    let mut panel = SelectionPanel::default();
    let mut click = |count, label: &str| {
        let mut draw = |events| {
            let mut clear = false;
            let mut output = ctx.run_ui(
                RawInput {
                    events,
                    ..Default::default()
                },
                |ui| clear = panel.controls(ui, count),
            );
            output.textures_delta.clear();
            (clear, output)
        };
        let (_, output) = draw(vec![]);
        let find = |text: &str| {
            output
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text() == text => {
                        Some(t.visual_bounding_rect().center())
                    }
                    _ => None,
                })
                .unwrap()
        };
        find(&format!("Selected {count}"));
        let pos = find(label);
        let button = |pressed| Event::PointerButton {
            pos,
            pressed,
            button: egui::PointerButton::Primary,
            modifiers: Default::default(),
        };
        draw(vec![Event::PointerMoved(pos), button(true), button(false)]).0
    };
    assert!(!click(0, "Clear"));
    assert!(!click(67, "Through"));
    assert!(!click(67, "Subtract"));
    assert!(click(67, "Clear"));
    assert!(!click(0, "Clear"));
    assert_eq!(panel.mode, PickingMode::Through);
    assert_eq!(panel.operation(), Operation::Subtract);
}

#[test]
fn nine_tools_and_temporary_modifiers_are_bounded() {
    let mut panel = SelectionPanel::default();
    let tools = [
        SelectionTool::Click,
        SelectionTool::Rectangle,
        SelectionTool::Lasso,
        SelectionTool::Brush,
        SelectionTool::Sphere,
        SelectionTool::Box,
        SelectionTool::Color,
        SelectionTool::Opacity,
        SelectionTool::Outlier,
    ];
    for tool in tools {
        panel.set_tool(tool);
        assert_eq!(panel.tool(), tool);
    }
    panel.adjust_radius(-1000.);
    assert_eq!(panel.radius(), 8.);
    panel.adjust_radius(1000.);
    assert_eq!(panel.radius(), 200.);
    assert_eq!(
        panel.operation_with_modifiers(egui::Modifiers {
            shift: true,
            ..Default::default()
        }),
        Operation::Union
    );
    assert_eq!(
        panel.operation_with_modifiers(egui::Modifiers {
            alt: true,
            ..Default::default()
        }),
        Operation::Subtract
    );
    assert_eq!(panel.operation(), Operation::Replace);
    panel.toggle_depth_mode();
    assert_eq!(panel.mode(), PickingMode::Through);
    panel.toggle_depth_mode();
    assert_eq!(panel.mode(), PickingMode::VisibleOnly);
    panel.set_depth_mode(PickingMode::Dominant);
    panel.toggle_depth_mode();
    assert_eq!(panel.mode(), PickingMode::Through);
    panel.toggle_depth_mode();
    assert_eq!(panel.mode(), PickingMode::Dominant);
}
