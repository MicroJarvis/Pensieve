//! Explicit, reviewable project actions for local synthetic training. The
//! panel borrows Studio's device. No child CLI or second device is involved.
pub use eframe::egui;
use pensieve_brush::BrushViewer;
use pensieve_cli::{Action, Error, Observer};
use pensieve_gpu::Gpu;
use serde_json::Value;
use std::path::Path;

#[derive(Default)]
pub struct Panel {
    pub project: String,
    pub action: String,
    pub result: Option<Result<Value, Error>>,
}
impl Panel {
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        gpu: &Gpu,
        viewer: &BrushViewer,
        observe: Observer,
    ) -> bool {
        ui.heading("Project actions");
        ui.label("Project directory (.pensieve)");
        ui.text_edit_singleline(&mut self.project);
        ui.label("Action JSON · local synthetic training");
        ui.add(
            egui::TextEdit::multiline(&mut self.action)
                .code_editor()
                .desired_width(f32::INFINITY),
        );
        match serde_json::from_str::<Action>(&self.action) {
            Ok(action) => {
                if ui.button(action.label()).clicked() {
                    self.result =
                        Some(action.apply(Path::new(&self.project), gpu, viewer, observe));
                }
            }
            Err(e) => {
                ui.label(format!("Enter a project action ({e})"));
            }
        }
        if ui.button("Back").clicked() {
            return false;
        }
        if let Some(result) = &self.result {
            egui::ScrollArea::both().show(ui, |ui| match result {
                Ok(value) => ui.monospace(serde_json::to_string_pretty(value).unwrap_or_default()),
                Err((code, msg)) => {
                    ui.colored_label(ui.visuals().error_fg_color, format!("{code} · {msg}"))
                }
            });
        }
        true
    }
}
