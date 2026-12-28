//! Controls for a locked edit viewport. The displayed count is derived from
//! the published set so a rejected edit cannot leave an optimistic UI count.
use pensieve_application::picking::{EditPicks, LockedInstance};
use pensieve_editor::selection::{Operation, PickingMode, SelectionSet};
use pensieve_gpu::Gpu;
use pensieve_viewport::picking::PickQuery;

mod click;
pub use click::{ClickAction, ClickRecord, ClickViewport};

type Failure = Box<dyn std::error::Error + Send + Sync>;

#[derive(Clone, Copy, PartialEq)]
pub struct SelectionPanel {
    pub tool: SelectionTool,
    pub mode: PickingMode,
    operation: Operation,
    radius: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionTool {
    Click,
    Rectangle,
    Lasso,
    Brush,
    Sphere,
    Box,
}

impl SelectionTool {
    fn is_world(self) -> bool {
        matches!(self, Self::Sphere | Self::Box)
    }
}

impl Default for SelectionPanel {
    fn default() -> Self {
        Self {
            tool: SelectionTool::Click,
            mode: PickingMode::VisibleOnly,
            operation: Operation::Replace,
            radius: 8.,
        }
    }
}

impl SelectionPanel {
    pub fn operation(&self) -> Operation {
        self.operation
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
        self.toolbar(ui, count, false)
    }

    fn toolbar(&mut self, ui: &mut egui::Ui, count: usize, world_tools: bool) -> bool {
        ui.horizontal_wrapped(|ui| {
            for (tool, label) in [
                (SelectionTool::Click, "Click"),
                (SelectionTool::Rectangle, "Rectangle"),
                (SelectionTool::Lasso, "Lasso"),
                (SelectionTool::Brush, "Brush"),
            ] {
                ui.selectable_value(&mut self.tool, tool, label);
            }
            if world_tools {
                ui.selectable_value(&mut self.tool, SelectionTool::Sphere, "Sphere");
                ui.selectable_value(&mut self.tool, SelectionTool::Box, "Box");
            }
            if self.tool == SelectionTool::Brush {
                ui.label("Radius");
                ui.add(
                    egui::DragValue::new(&mut self.radius)
                        .range(0.1..=512.)
                        .speed(0.25)
                        .suffix(" pt"),
                );
            }
            ui.separator();
            if !self.tool.is_world() {
                for (mode, label) in [
                    (PickingMode::VisibleOnly, "Visible"),
                    (PickingMode::Through, "Through"),
                    (PickingMode::Dominant, "Dominant"),
                ] {
                    ui.selectable_value(&mut self.mode, mode, label);
                }
                ui.separator();
            }
            for op in [
                Operation::Replace,
                Operation::Union,
                Operation::Intersect,
                Operation::Subtract,
                Operation::Toggle,
            ] {
                let label = if (self.tool == SelectionTool::Brush || self.tool.is_world())
                    && op == Operation::Union
                {
                    "Add".to_string()
                } else {
                    format!("{op:?}")
                };
                ui.selectable_value(&mut self.operation, op, label);
            }
            ui.label(format!("Selected {count}"));
            ui.add_enabled(count != 0, egui::Button::new("Clear"))
                .clicked()
        })
        .inner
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
