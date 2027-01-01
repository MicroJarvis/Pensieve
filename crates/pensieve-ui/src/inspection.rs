//! Studio's local reconstruction inspection panel.
use egui::{Color32, Pos2, Rect, TextureHandle, Ui, pos2, vec2};
use pensieve_application::handoff::{Frontend, Inspection, Purpose, Source, Wizard};
use pensieve_brush::{INSPECTION_SAMPLE_LIMIT, sample_indices};
use pensieve_viewport::inspection::{ORIGINAL_PREVIEW_FRACTION, WARNING_PX};
use std::time::Duration;

fn bilingual(key: &str) -> String {
    format!(
        "{} / {}",
        crate::i18n::text(key, crate::i18n::Language::Zh).unwrap_or(key),
        crate::i18n::text(key, crate::i18n::Language::En).unwrap_or(key)
    )
}

fn text(key: &str, language: crate::i18n::Language) -> String {
    crate::i18n::text(key, language).unwrap_or(key).to_owned()
}

fn formatted(key: &str, values: &[(&str, String)], language: crate::i18n::Language) -> String {
    let values = values
        .iter()
        .map(|(name, value)| (*name, value.as_str()))
        .collect::<Vec<_>>();
    crate::i18n::format(key, language, &values).unwrap_or_else(|| key.into())
}

pub struct ReconstructionPanel {
    wizard: Wizard,
    source: Source,
    path: String,
    selected: usize,
    photo: Option<TextureHandle>,
    message: String,
}

pub fn inspection_panel_widths(available_width: f32) -> [f32; 2] {
    let width = available_width.max(1.);
    let overview = width * ORIGINAL_PREVIEW_FRACTION;
    [width - overview, overview]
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
    pub fn set_source(&mut self, source: Source) {
        if self.source != source {
            self.source = source;
            self.reset();
        }
    }

    pub fn set_path(&mut self, path: impl Into<String>) {
        self.path = path.into();
        self.reset();
    }

    fn reset(&mut self) {
        self.wizard.reset();
        self.selected = 0;
        self.photo = None;
        self.message.clear();
    }

    /// Return false on cancel so the host can close the panel.
    pub fn show(&mut self, ui: &mut Ui) -> bool {
        self.show_with_language(ui, crate::i18n::Language::En)
    }

    /// Draw the inspection panel with the Studio preference language.
    pub fn show_with_language(&mut self, ui: &mut Ui, language: crate::i18n::Language) -> bool {
        // The native root clears to translucent charcoal even in light mode.
        ui.painter()
            .rect_filled(ui.max_rect(), 0., ui.visuals().panel_fill);
        let mut close = false;
        ui.horizontal(|ui| {
            ui.heading(text("inspection.title", language));
            close = ui.button(text("inspection.cancel", language)).clicked()
                || ui.input(|i| i.key_pressed(egui::Key::Escape));
        });
        if close {
            self.reset();
            return false;
        }
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.label(text("inspection.fixtures", language));
            ui.horizontal_wrapped(|ui| {
                let previous = self.source;
                ui.selectable_value(
                    &mut self.source,
                    Source::ReviewedFrontend,
                    text("inspection.source_reviewed", language),
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::LoopMapFixture,
                    text("inspection.source_loopmap_fixture", language),
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::Existing,
                    text("inspection.source_existing", language),
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::Tool(Frontend::Glomap),
                    text("inspection.source_glomap", language),
                );
                ui.selectable_value(
                    &mut self.source,
                    Source::Tool(Frontend::LoopMap),
                    text("inspection.source_loopmap_blocked", language),
                );
                if previous != self.source {
                    self.reset();
                }
            });
            ui.label(match self.source {
                Source::PhotoJob | Source::Tool(_) => text("inspection.no_execution", language),
                Source::ReviewedFrontend => text("inspection.reviewed_path", language),
                Source::LoopMapFixture => text("inspection.loopmap_path", language),
                Source::Existing => text("inspection.existing_path", language),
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
                        egui::Button::new(text("inspection.inspect", language)),
                    )
                    .on_disabled_hover_text(reason);
                if inspect.clicked() {
                    self.reset();
                    if let Err(e) = self.wizard.inspect(self.source, self.path.as_ref()) {
                        self.message = formatted(
                            "inspection.blocked",
                            &[("error", format!("{e:?}"))],
                            language,
                        );
                    }
                }
            } else if ui
                .button(text("inspection.back_source", language))
                .clicked()
            {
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
                    language,
                ));
                ui.monospace(revision.digest());
                ui.horizontal_wrapped(|ui| {
                    for index in sample_indices(
                        data.views().len(),
                        Some(self.selected),
                        INSPECTION_SAMPLE_LIMIT,
                    ) {
                        let view = &data.views()[index];
                        let label = formatted(
                            "inspection.image",
                            &[
                                ("warning", if view.warning() { "! " } else { "" }.to_owned()),
                                ("id", view.image.to_string()),
                            ],
                            language,
                        );
                        if ui
                            .selectable_value(&mut self.selected, index, label)
                            .changed()
                        {
                            self.photo = None;
                        }
                    }
                });
                self.selected = self.selected.min(data.views().len().saturating_sub(1));
                draw(ui, data, self.selected, &mut self.photo, language);
                if data.confirmed() {
                    if ui
                        .button(text("inspection.send_receiver", language))
                        .clicked()
                    {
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
                                    language,
                                );
                            },
                        ) {
                            *message = formatted(
                                "inspection.handoff_blocked",
                                &[("error", format!("{e:?}"))],
                                language,
                            );
                        }
                        self.photo = None;
                    }
                } else if ui
                    .button(text("inspection.confirm_review", language))
                    .clicked()
                    && let Err(e) = self.wizard.confirm(&revision)
                {
                    self.message = formatted(
                        "inspection.expired",
                        &[("error", format!("{e:?}"))],
                        language,
                    );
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

fn draw(
    ui: &mut Ui,
    data: &Inspection,
    index: usize,
    texture: &mut Option<TextureHandle>,
    language: crate::i18n::Language,
) {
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
        language,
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
        language,
    ));
    ui.label(formatted(
        "inspection.center",
        &[
            ("center", format!("{:.3?}", view.center)),
            ("forward", format!("{:.3?}", view.axes[2])),
        ],
        language,
    ));
    let [preview_width, overview_width] = inspection_panel_widths(ui.available_width());
    let size = vec2(c.width as f32, c.height as f32);
    let panel_height = ui.available_height().max(180.);
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            vec2(preview_width, panel_height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                if data.original_available(index) {
                    let image = texture.get_or_insert_with(|| {
                        let rgb = egui::ColorImage::from_rgb(
                            [c.width as usize, c.height as usize],
                            data.rgb(index),
                        );
                        ui.ctx()
                            .load_texture("raw photo", rgb, egui::TextureOptions::NEAREST)
                    });
                    let scale = (ui.available_width() / size.x).min(300. / size.y);
                    let rect = ui.image((image.id(), size * scale)).rect;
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
                } else {
                    let warning = if ui.visuals().dark_mode {
                        Color32::LIGHT_RED
                    } else {
                        Color32::from_rgb(155, 32, 32)
                    };
                    ui.colored_label(warning, text("inspection.original_missing", language));
                }
                ui.label(formatted(
                    "inspection.legend",
                    &[("pixels", WARNING_PX.to_string())],
                    language,
                ));
                let warning = if ui.visuals().dark_mode {
                    Color32::LIGHT_RED
                } else {
                    Color32::from_rgb(155, 32, 32)
                };
                if view.tracks.is_empty() {
                    ui.colored_label(warning, text("inspection.no_tracks", language));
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
                        language,
                    );
                    if track.warning() {
                        ui.colored_label(warning, label);
                    } else {
                        ui.label(label);
                    }
                }
            },
        );
        ui.allocate_ui_with_layout(
            vec2(overview_width, panel_height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.label(text("inspection.axes", language));
                egui::ScrollArea::horizontal().show(ui, |ui| {
                    let (rect, _) = ui.allocate_exact_size(
                        vec2(ui.available_width().max(160.), 130.),
                        egui::Sense::hover(),
                    );
                    overview(ui, rect, data, index);
                });
            },
        );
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
    for point_index in sample_indices(points.len(), None, INSPECTION_SAMPLE_LIMIT) {
        let p = &points[point_index];
        painter.circle_filled(pos(p.xyz), 3., Color32::WHITE);
    }
    let selected_views =
        sample_indices(data.views().len(), Some(selected), INSPECTION_SAMPLE_LIMIT);
    let frustum_depth = f64::from(bounds.width().max(bounds.height()).max(1.)) * 0.14;
    for i in selected_views {
        let v = &data.views()[i];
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
        if let Ok(rays) = v.frustum_rays() {
            let corners: Vec<_> = rays
                .into_iter()
                .map(|ray| {
                    [
                        v.center[0] + ray[0] * frustum_depth,
                        v.center[1] + ray[1] * frustum_depth,
                        v.center[2] + ray[2] * frustum_depth,
                    ]
                })
                .map(pos)
                .collect();
            for corner in &corners {
                painter.line_segment([center, *corner], (1., color));
            }
            for edge in corners.windows(2) {
                painter.line_segment([edge[0], edge[1]], (1., color));
            }
            if let (Some(first), Some(last)) = (corners.first(), corners.last()) {
                painter.line_segment([*last, *first], (1., color));
            }
        }
    }

    // The admitted fixtures have three or four views. Split by X, then order
    // each side by height so leaders from nearby centers do not cross.
    let mut labels: Vec<_> =
        sample_indices(data.views().len(), Some(selected), INSPECTION_SAMPLE_LIMIT)
            .into_iter()
            .map(|index| {
                let view = &data.views()[index];
                (pos(view.center), view)
            })
            .collect();
    labels.sort_by(|a, b| a.0.x.total_cmp(&b.0.x));
    let mid = labels.len() / 2;
    let (left, right) = labels.split_at_mut(mid);
    for (side, group) in [(-1., left), (1., right)] {
        group.sort_by(|a, b| a.0.y.total_cmp(&b.0.y));
        let positions = label_positions(
            rect,
            &group.iter().map(|(center, _)| center.y).collect::<Vec<_>>(),
        );
        for ((center, view), y) in group.iter().zip(positions) {
            let color = if view.warning() {
                Color32::LIGHT_RED
            } else {
                Color32::LIGHT_BLUE
            };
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

fn label_positions(rect: Rect, centers: &[f32]) -> Vec<f32> {
    let top = rect.top() + 12.;
    let bottom = (rect.bottom() - 12.).max(top);
    let spacing = if centers.len() > 1 {
        (bottom - top) / (centers.len() - 1) as f32
    } else {
        0.
    };
    centers
        .iter()
        .enumerate()
        .map(|(index, center)| {
            center
                .clamp(top, bottom)
                .max(top + spacing * index as f32)
                .min(bottom)
        })
        .collect()
}

#[cfg(test)]
mod tests;
