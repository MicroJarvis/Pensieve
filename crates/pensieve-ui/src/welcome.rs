//! Empty-scene welcome canvas. It only emits user intent. File dialogs,
//! project creation, and task submission stay in the application layer.
use egui::{Align, Button, Color32, Frame, Layout, RichText, Stroke, Ui, vec2};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WelcomeCard {
    Model,
    Media,
    MediaVideo,
    Project,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WelcomeAction {
    OpenFile,
    Card(WelcomeCard),
    MediaVideo,
    Recent(std::path::PathBuf),
    RemoveRecent(std::path::PathBuf),
    Relocate(std::path::PathBuf),
}

/// Draw the optical-darkroom empty canvas and return one action at most.
/// Keeping this function free of file-dialog or scene handles makes it safe to
/// use in headless egui tests.
pub fn show(ui: &mut Ui, drop_preview: Option<&str>, drop_hovered: bool) -> Option<WelcomeAction> {
    let mut action = None;
    let available = ui.available_size();
    let min_height = available.y.max(420.);
    Frame::NONE
        .fill(Color32::from_rgb(12, 16, 24))
        .inner_margin(egui::Margin::same(28))
        .show(ui, |ui| {
            ui.set_min_height(min_height);
            ui.with_layout(Layout::top_down(Align::Center), |ui| {
                ui.add_space(20.);
                ui.label(
                    RichText::new("PENSIEVE")
                        .size(28.)
                        .strong()
                        .color(Color32::from_rgb(221, 229, 240)),
                );
                ui.label(
                    RichText::new("光学暗房 · Optical darkroom")
                        .size(15.)
                        .color(Color32::from_rgb(145, 163, 184)),
                );
                ui.add_space(24.);
                let border = if drop_hovered {
                    Color32::from_rgb(59, 130, 246)
                } else {
                    Color32::from_rgb(75, 88, 110)
                };
                let fill = if drop_hovered {
                    Color32::from_rgba_unmultiplied(59, 130, 246, 15)
                } else {
                    Color32::from_rgba_unmultiplied(24, 31, 44, 180)
                };
                Frame::NONE
                    .fill(fill)
                    .stroke(Stroke::new(1.5, border))
                    .corner_radius(egui::CornerRadius::same(12))
                    .inner_margin(egui::Margin::same(22))
                    .show(ui, |ui| {
                        ui.set_min_width(620.0_f32.min(ui.available_width()));
                        ui.vertical_centered(|ui| {
                            ui.label(RichText::new("拖入模型、照片或工程").size(21.).strong());
                            ui.add_space(6.);
                            ui.label(
                                drop_preview
                                    .unwrap_or(".ply / .sog / 照片文件夹 / 视频 / .pensieve"),
                            );
                            ui.add_space(12.);
                            if ui.button("打开文件…").clicked() {
                                action = Some(WelcomeAction::OpenFile);
                            }
                        });
                    });
                ui.add_space(28.);
                ui.label(
                    RichText::new("从一个清晰的入口开始").color(Color32::from_rgb(145, 163, 184)),
                );
                ui.add_space(10.);
                ui.horizontal(|ui| {
                    let cards = [
                        (
                            WelcomeCard::Model,
                            "导入 3DGS 模型",
                            ".ply / .sog",
                            "导入为当前场景新资产",
                        ),
                        (
                            WelcomeCard::Media,
                            "照片 / 视频重建",
                            "照片目录 / 视频",
                            "进入重建与训练配置",
                        ),
                        (
                            WelcomeCard::Project,
                            "恢复 Pensieve 工程",
                            ".pensieve / project.json",
                            "打开工程工作区",
                        ),
                    ];
                    for (card, title, formats, detail) in cards {
                        let response = ui.add_sized(
                            vec2(190., 126.),
                            Button::new(
                                RichText::new(format!("{title}\n{formats}\n{detail}"))
                                    .size(14.)
                                    .color(Color32::from_rgb(216, 225, 238)),
                            ),
                        );
                        if response.clicked() {
                            action = Some(WelcomeAction::Card(card));
                        }
                        if card == WelcomeCard::Media {
                            ui.horizontal(|ui| {
                                if ui.small_button("视频文件").clicked() {
                                    action = Some(WelcomeAction::MediaVideo);
                                }
                            });
                        }
                    }
                });
            });
        });
    action
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, RawInput, Rect, pos2};

    #[test]
    fn welcome_canvas_has_three_cards_and_open_action() {
        let ctx = Context::default();
        let mut output = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_max(pos2(0., 0.), pos2(960., 640.))),
                ..Default::default()
            },
            |ui| {
                assert_eq!(show(ui, None, false), None);
            },
        );
        output.textures_delta.clear();
        let text: String = output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ");
        assert!(text.contains("导入 3DGS 模型"));
        assert!(text.contains("照片 / 视频重建"));
        assert!(text.contains("恢复 Pensieve 工程"));
    }
}
