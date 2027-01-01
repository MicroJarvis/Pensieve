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

fn text(key: &str) -> String {
    crate::i18n::text(key, crate::i18n::Language::En)
        .unwrap_or(key)
        .to_owned()
}

fn formatted(key: &str, values: &[(&str, String)]) -> String {
    let values = values
        .iter()
        .map(|(name, value)| (*name, value.as_str()))
        .collect::<Vec<_>>();
    crate::i18n::format(key, crate::i18n::Language::En, &values).unwrap_or_else(|| key.into())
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
            ui.heading(text("inspection.title"));
            close = ui.button(text("inspection.cancel")).clicked()
                || ui.input(|i| i.key_pressed(egui::Key::Escape));
        });
        if close {
            self.reset();
            return false;
        }
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.label(text("inspection.fixtures"));
            ui.horizontal_wrapped(|ui| {
                let previous = self.source;
                ui.selectable_value(
                    &mut self.source,
                    Source::ReviewedFrontend,
                    text("inspection.source_reviewed"),
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::LoopMapFixture,
                    text("inspection.source_loopmap_fixture"),
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::Existing,
                    text("inspection.source_existing"),
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::Tool(Frontend::Glomap),
                    text("inspection.source_glomap"),
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::Tool(Frontend::LoopMap),
                    text("inspection.source_loopmap_blocked"),
                );
                if previous != self.source {
                    self.reset();
                }
            });
            ui.label(match self.source {
                Source::PhotoJob | Source::Tool(_) => text("inspection.no_execution"),
                Source::ReviewedFrontend => text("inspection.reviewed_path"),
                Source::LoopMapFixture => text("inspection.loopmap_path"),
                Source::Existing => text("inspection.existing_path"),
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
                        egui::Button::new(text("inspection.inspect")),
                    )
                    .on_disabled_hover_text(reason);
                if inspect.clicked() {
                    self.reset();
                    if let Err(e) = self.wizard.inspect(self.source, self.path.as_ref()) {
                        self.message =
                            formatted("inspection.blocked", &[("error", format!("{e:?}"))]);
                    }
                }
            } else if ui.button(text("inspection.back_source")).clicked() {
                self.reset();
            }
            if let Some(data) = self.wizard.current() {
                let revision = data.revision().clone();
                let m = data.model().manifest();
                ui.separator();
                ui.label(formatted(
                    "inspection.summary",
                    &[
                        ("source", format!("{:?}", m.source)),
                        ("version", m.source_version.to_string()),
                        ("model", m.version.to_string()),
                        ("review", revision.generation().to_string()),
                        ("scale", format!("{:?}", m.scale)),
                        ("points", m.points.len().to_string()),
                    ],
                ));
                ui.monospace(revision.digest());
                ui.horizontal_wrapped(|ui| {
                    for (index, view) in data.views().iter().enumerate() {
                        let label = formatted(
                            "inspection.image",
                            &[
                                ("warning", if view.warning() { "! " } else { "" }.to_owned()),
                                ("id", view.image.to_string()),
                            ],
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
                    if ui.button(text("inspection.send_receiver")).clicked() {
                        let message = &mut self.message;
                        if let Err(e) = self.wizard.deliver(
                            &revision,
                            Some(Purpose::LocalFixture),
                            |id, model| {
                                *message = formatted(
                                    "inspection.received",
                                    &[
                                        ("id", id.generation().to_string()),
                                        ("source", model.manifest().source_version.to_string()),
                                        ("images", model.manifest().images.len().to_string()),
                                    ],
                                );
                            },
                        ) {
                            *message = formatted(
                                "inspection.handoff_blocked",
                                &[("error", format!("{e:?}"))],
                            );
                        }
                        self.photo = None;
                    }
                } else if ui.button(text("inspection.confirm_review")).clicked()
                    && let Err(e) = self.wizard.confirm(&revision)
                {
                    self.message = formatted("inspection.expired", &[("error", format!("{e:?}"))]);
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
    ui.label(formatted(
        "inspection.camera_info",
        &[
            ("path", original.path.to_string()),
            ("width", c.width.to_string()),
            ("height", c.height.to_string()),
            ("camera", view.camera.to_string()),
            ("model", format!("{:?}", c.model)),
            ("parameters", format!("{:?}", c.parameters)),
        ],
    ));
    ui.label(formatted(
        "inspection.world_camera",
        &[
            (
                "rotation",
                format!("{:?}", frame.world_to_camera.rotation_wxyz),
            ),
            (
                "translation",
                format!("{:?}", frame.world_to_camera.translation),
            ),
        ],
    ));
    ui.label(formatted(
        "inspection.center",
        &[
            ("center", format!("{:.3?}", view.center)),
            ("forward", format!("{:.3?}", view.axes[2])),
        ],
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
    ui.label(formatted(
        "inspection.legend",
        &[("pixels", WARNING_PX.to_string())],
    ));
    let warning = if ui.visuals().dark_mode {
        Color32::LIGHT_RED
    } else {
        Color32::from_rgb(155, 32, 32)
    };
    if view.tracks.is_empty() {
        ui.colored_label(warning, text("inspection.no_tracks"));
    }
    for track in &view.tracks {
        let error = match track.projected {
            Ok(_) => format!("{:.4} px", track.residual().unwrap()),
            Err(e) => e.to_string(),
        };
        let label = formatted(
            "inspection.point",
            &[
                ("point", track.point.to_string()),
                ("keypoint", track.keypoint.to_string()),
                ("error", error),
            ],
        );
        if track.warning() {
            ui.colored_label(warning, label);
        } else {
            ui.label(label);
        }
    }
    ui.label(text("inspection.axes"));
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
