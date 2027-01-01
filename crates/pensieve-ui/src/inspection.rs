//! Studio's local reconstruction inspection panel.
use egui::{Color32, Pos2, Rect, TextureHandle, Ui, pos2, vec2};
use pensieve_application::handoff::{Frontend, Inspection, Purpose, Source, Wizard};
use pensieve_viewport::inspection::WARNING_PX;
use std::time::Duration;

fn bilingual(key: &str) -> String {
    format!(
        "{} / {}",
        crate::i18n::text(key, crate::i18n::Language::Zh).unwrap_or(key),
        crate::i18n::text(key, crate::i18n::Language::En).unwrap_or(key)
    )
}

pub struct ReconstructionPanel {
    wizard: Wizard,
    source: Source,
    path: String,
    selected: usize,
    photo: Option<TextureHandle>,
    message: String,
}

impl Default for ReconstructionPanel {
    fn default() -> Self {
        Self {
            wizard: Wizard::new(Duration::from_secs(15 * 60)),
            source: Source::default(),
            path: String::new(),
            selected: 0,
            photo: None,
            message: String::new(),
        }
    }
}

impl ReconstructionPanel {
    fn reset(&mut self) {
        self.wizard.reset();
        self.selected = 0;
        self.photo = None;
        self.message.clear();
    }

    /// Return false on cancel so the host can close the panel.
    pub fn show(&mut self, ui: &mut Ui) -> bool {
        // The native root clears to translucent charcoal even in light mode.
        ui.painter()
            .rect_filled(ui.max_rect(), 0., ui.visuals().panel_fill);
        let mut close = false;
        ui.horizontal(|ui| {
            ui.heading("Reconstruction");
            close = ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape));
        });
        if close {
            self.reset();
            return false;
        }
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.label("Project fixtures only · local receiver · training disabled");
            ui.horizontal_wrapped(|ui| {
                let previous = self.source;
                ui.selectable_value(
                    &mut self.source,
                    Source::ReviewedFrontend,
                    "Frontend · reviewed v1",
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::LoopMapFixture,
                    "LoopMap · synthetic",
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::Existing,
                    "Existing · three tables",
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::Tool(Frontend::Glomap),
                    "GLOMAP · blocked",
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::Tool(Frontend::LoopMap),
                    "LoopMap run · blocked",
                );
                if previous != self.source {
                    self.reset();
                }
            });
            ui.label(match self.source {
                Source::PhotoJob | Source::Tool(_) => {
                    "No execution grant. Choose the reviewed fixture or existing tables."
                }
                Source::ReviewedFrontend => "Folder containing fixture.json and original PNGs",
                Source::LoopMapFixture => {
                    "Synthetic samples.json and images · unknown scale allowed"
                }
                Source::Existing => {
                    "Folder containing sparse/0, images and masks · unknown scale allowed"
                }
            });
            if ui.text_edit_singleline(&mut self.path).changed() {
                self.reset();
            }
            if self.wizard.current().is_none() {
                let source_blocked = matches!(self.source, Source::PhotoJob | Source::Tool(_));
                let reason = if source_blocked {
                    bilingual("inspection.reason_solver")
                } else if self.path.trim().is_empty() {
                    bilingual("inspection.reason_path")
                } else {
                    String::new()
                };
                let inspect = ui
                    .add_enabled(
                        !source_blocked && !self.path.trim().is_empty(),
                        egui::Button::new("Inspect"),
                    )
                    .on_disabled_hover_text(reason);
                if inspect.clicked() {
                    self.reset();
                    if let Err(e) = self.wizard.inspect(self.source, self.path.as_ref()) {
                        self.message = format!("Inspection blocked · {e:?}");
                    }
                }
            } else if ui.button("Back to source").clicked() {
                self.reset();
            }
            if let Some(data) = self.wizard.current() {
                let revision = data.revision().clone();
                let m = data.model().manifest();
                ui.separator();
                ui.label(format!(
                    "{:?} {} · v{} · review {} · {:?} · {} sparse points",
                    m.source,
                    m.source_version,
                    m.version,
                    revision.generation(),
                    m.scale,
                    m.points.len()
                ));
                ui.monospace(revision.digest());
                ui.horizontal_wrapped(|ui| {
                    for (index, view) in data.views().iter().enumerate() {
                        let label = format!(
                            "{}Image {}",
                            if view.warning() { "! " } else { "" },
                            view.image
                        );
                        if ui
                            .selectable_value(&mut self.selected, index, label)
                            .changed()
                        {
                            self.photo = None;
                        }
                    }
                });
                draw(ui, data, self.selected, &mut self.photo);
                if data.confirmed() {
                    if ui.button("Send to local receiver").clicked() {
                        let message = &mut self.message;
                        if let Err(e) = self.wizard.deliver(
                            &revision,
                            Some(Purpose::LocalFixture),
                            |id, model| {
                                *message = format!(
                                    "Received review {} · {} · {} images · no training",
                                    id.generation(),
                                    model.manifest().source_version,
                                    model.manifest().images.len()
                                );
                            },
                        ) {
                            *message = format!("Handoff blocked · {e:?}");
                        }
                        self.photo = None;
                    }
                } else if ui.button("Confirm this review").clicked()
                    && let Err(e) = self.wizard.confirm(&revision)
                {
                    self.message = format!("Review expired or changed · {e:?}");
                    self.photo = None;
                }
            }
            if !self.message.is_empty() {
                ui.label(&self.message);
            }
        });
        true
    }
}

fn draw(ui: &mut Ui, data: &Inspection, index: usize, texture: &mut Option<TextureHandle>) {
    let m = data.model().manifest();
    let view = &data.views()[index];
    let original = &m.images[index].original;
    let frame = m
        .frames
        .iter()
        .find(|f| f.image_id.0 == view.image)
        .unwrap();
    let c = &m
        .cameras
        .iter()
        .find(|c| c.id.0 == view.camera)
        .unwrap()
        .calibration;
    ui.label(format!(
        "{} · {} × {} · camera {} · {} {:?}",
        original.path, c.width, c.height, view.camera, c.model, c.parameters
    ));
    ui.label(format!(
        "World to camera · WXYZ {:?} · t {:?}",
        frame.world_to_camera.rotation_wxyz, frame.world_to_camera.translation
    ));
    ui.label(format!(
        "Center {:.3?} · forward {:.3?}",
        view.center, view.axes[2]
    ));
    let texture = texture.get_or_insert_with(|| {
        let rgb =
            egui::ColorImage::from_rgb([c.width as usize, c.height as usize], data.rgb(index));
        ui.ctx()
            .load_texture("raw photo", rgb, egui::TextureOptions::NEAREST)
    });
    let width = ui.available_width().clamp(1., 600.);
    let size = vec2(c.width as f32, c.height as f32);
    let scale = (width / size.x).min(300. / size.y);
    let rect = ui.image((texture.id(), size * scale)).rect;
    let painter = ui.painter().with_clip_rect(rect);
    let pixel = |p: [f64; 2]| rect.min + vec2(p[0] as f32, p[1] as f32) * scale;
    for track in &view.tracks {
        let a = pixel(track.observed);
        let color = if track.warning() {
            Color32::LIGHT_RED
        } else {
            Color32::LIGHT_GREEN
        };
        if let Ok(p) = track.projected {
            let b = pixel(p);
            painter.line_segment([a, b], (2., color));
            painter.circle_filled(b, 3., color);
        }
        painter.circle_stroke(a, 5., (1.5, Color32::WHITE));
    }
    ui.label(format!(
        "Ring = measured · dot = projected · ! = no tracks, failed projection or > {WARNING_PX} px"
    ));
    let warning = if ui.visuals().dark_mode {
        Color32::LIGHT_RED
    } else {
        Color32::from_rgb(155, 32, 32)
    };
    if view.tracks.is_empty() {
        ui.colored_label(warning, "No tracked points");
    }
    for track in &view.tracks {
        let error = match track.projected {
            Ok(_) => format!("{:.4} px", track.residual().unwrap()),
            Err(e) => e.to_string(),
        };
        let label = format!(
            "Point {} · keypoint {} · {error}",
            track.point, track.keypoint
        );
        if track.warning() {
            ui.colored_label(warning, label);
        } else {
            ui.label(label);
        }
    }
    ui.label("World X / Z · cameras and forward axes · sparse points");
    egui::ScrollArea::horizontal().show(ui, |ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(width.max(160.), 130.), egui::Sense::hover());
        overview(ui, rect, data, index);
    });
}

fn overview(ui: &Ui, rect: Rect, data: &Inspection, selected: usize) {
    let points = &data.model().manifest().points;
    let plane = |p: [f64; 3]| pos2(p[0] as f32, -p[2] as f32);
    let mut bounds = Rect::NOTHING;
    for p in points
        .iter()
        .map(|p| p.xyz)
        .chain(data.views().iter().map(|v| v.center))
    {
        bounds.extend_with(plane(p));
    }
    let scale = ((rect.width() - 50.) / bounds.width().max(0.1))
        .min((rect.height() - 50.) / bounds.height().max(0.1))
        .max(0.);
    let pos = |p| -> Pos2 { rect.center() + (plane(p) - bounds.center()) * scale };
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect, 4., Color32::from_gray(22));
    for p in points {
        painter.circle_filled(pos(p.xyz), 3., Color32::WHITE);
    }
    for (i, v) in data.views().iter().enumerate() {
        let color = if v.warning() {
            Color32::LIGHT_RED
        } else {
            Color32::LIGHT_BLUE
        };
        let center = pos(v.center);
        painter.circle_filled(center, 3., color);
        painter.arrow(center, plane(v.axes[2]).to_vec2() * 18., (1.5, color));
        if selected == i {
            painter.circle_stroke(center, 6., (1., Color32::YELLOW));
        }
    }

    // The admitted fixtures have three or four views. Split by X, then order
    // each side by height so leaders from nearby centers do not cross.
    let mut labels: Vec<_> = data.views().iter().map(|v| (pos(v.center), v)).collect();
    labels.sort_by(|a, b| a.0.x.total_cmp(&b.0.x));
    let mid = labels.len() / 2;
    let (left, right) = labels.split_at_mut(mid);
    for (side, group) in [(-1., left), (1., right)] {
        group.sort_by(|a, b| a.0.y.total_cmp(&b.0.y));
        let mut top = rect.top() + 12.;
        let mut bottom = rect.bottom() - 12. - 18. * group.len().saturating_sub(1) as f32;
        for (center, view) in group {
            let color = if view.warning() {
                Color32::LIGHT_RED
            } else {
                Color32::LIGHT_BLUE
            };
            let y = center.y.clamp(top, bottom);
            top = y + 18.;
            bottom += 18.;
            let x = rect.center().x + side * 56.;
            let label = painter.text(
                pos2(x, y),
                egui::Align2::CENTER_CENTER,
                view.image.to_string(),
                egui::FontId::monospace(11.),
                color,
            );
            let end = label.center() - vec2(side * (label.width() / 2. + 2.), 0.);
            painter.line_segment([*center, end], (1., color));
        }
    }
}

#[cfg(test)]
mod tests;
