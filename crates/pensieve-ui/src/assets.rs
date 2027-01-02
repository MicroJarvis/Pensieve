//! The Assets window edits the same live Project as the scene tree and preview.
use crate::{
    i18n::{self, Language},
    scene::prefixed_highlighted_job,
    search, theme,
};
use egui::{Button, Frame, Label, RichText, Sense, Shape, Stroke, Ui, UiBuilder};
use pensieve_application::{
    delivery::Error,
    viewer::{AssetAction, AssetCard, AssetState, Target, Viewer},
};
use pensieve_brush::BrushViewer;
use pensieve_scene::{
    AssetId, NodeKind, PointVersion, SceneNodeId,
    modifiers::{Modifier, ModifierEvaluator, ModifierId, ModifierNode},
};

#[derive(Default)]
pub struct AssetPanel {
    browsing: Option<PointVersion>,
    pressed: Option<AssetAction>,
    path: String,
    position: String,
    offset: String,
    editing: Option<Target>,
    error: Option<String>,
}

fn xyz(text: &str) -> Result<[f32; 3], Error> {
    let mut words = text.split_whitespace();
    let mut value = [0f32; 3];
    for item in &mut value {
        *item = words.next().ok_or("Enter three coordinates")?.parse()?;
        if !item.is_finite() || item.abs() > 1e6 {
            return Err("Coordinates must be finite and within ±1000000".into());
        }
    }
    if words.next().is_some() {
        return Err("Enter three coordinates".into());
    }
    Ok(value)
}

fn label(v: PointVersion) -> String {
    format!("#{} v{}.{}", v.asset.0, v.topology, v.data)
}

fn lineage_label(sources: &[PointVersion]) -> String {
    sources
        .iter()
        .map(|version| label(*version))
        .collect::<Vec<_>>()
        .join(", ")
}

fn badge(state: AssetState) -> (&'static str, egui::Color32) {
    match state {
        AssetState::InUse => ("asset.in_use", theme::SUCCESS),
        AssetState::Training => ("asset.training", theme::WARNING),
        AssetState::SourceRun => ("asset.run", theme::SECONDARY),
        AssetState::Metadata => ("asset.metadata", theme::SECONDARY),
        AssetState::Available => ("asset.available", theme::SECONDARY),
    }
}

fn metric(ui: &mut Ui, key: &str, language: Language, value: usize) {
    ui.monospace(i18n::format(key, language, &[("count", &value.to_string())]).unwrap());
}

impl AssetPanel {
    pub fn browsing(&self) -> Option<PointVersion> {
        self.browsing
    }

    /// A split press/release must never acquire a different target on release.
    fn action(
        &mut self,
        ui: &mut Ui,
        title: &str,
        disabled: Option<&str>,
        intent: Option<AssetAction>,
    ) -> Option<AssetAction> {
        let response = ui.add_enabled(disabled.is_none(), Button::new(title));
        if let Some(reason) = disabled {
            response.on_disabled_hover_text(reason);
            return None;
        }
        if response.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_pressed()) {
            self.pressed = intent;
        }
        if response.clicked()
            && ui.input(|i| i.pointer.primary_released() && !i.pointer.primary_down())
        {
            return self.pressed.take().or(intent);
        }
        None
    }

    fn summary(
        &mut self,
        ui: &mut Ui,
        card: &AssetCard,
        query: &str,
        language: Language,
        hover: bool,
    ) {
        let (status, color) = badge(card.state);
        let version = card.version;
        let details = label(version);
        let sources = lineage_label(&card.sources);
        let tr = |key| i18n::text(key, language).unwrap();
        let title = prefixed_highlighted_job(
            ui,
            &format!("#{}  ", version.asset.0),
            &card.name,
            query,
            theme::PRIMARY,
        );
        let heading = ui.add(Label::new(title).truncate().sense(Sense::click()));
        if heading.clicked() {
            self.browsing = Some(version);
        }
        heading.on_hover_text(
            i18n::format(
                "asset.scene_refs",
                language,
                &[("count", &card.instances.to_string())],
            )
            .unwrap(),
        );
        if !sources.is_empty() {
            ui.monospace(
                i18n::format("asset.lineage_sources", language, &[("sources", &sources)]).unwrap(),
            );
        }
        ui.horizontal_wrapped(|ui| {
            ui.add(
                Label::new(prefixed_highlighted_job(
                    ui,
                    "",
                    &details,
                    query,
                    theme::SECONDARY,
                ))
                .sense(Sense::hover()),
            );
            Frame::new()
                .inner_margin(egui::Margin::symmetric(5, 1))
                .corner_radius(4)
                .fill(color.gamma_multiply(0.13))
                .show(ui, |ui| {
                    ui.label(RichText::new(tr(status)).small().color(color));
                });
        });
        ui.horizontal_wrapped(|ui| {
            metric(ui, "scene.points", language, card.points);
            metric(ui, "asset.sh", language, card.sh_degree);
        });
        ui.horizontal_wrapped(|ui| {
            ui.monospace(format!("{} B", card.bytes));
            let count = i18n::format(
                "asset.instances",
                language,
                &[("count", &card.instances.to_string())],
            )
            .unwrap();
            ui.label(RichText::new(count).monospace().color(if hover {
                theme::GUIDE
            } else {
                theme::PRIMARY
            }));
        });
    }

    /// Browsing is local to this panel. Only the caller may execute an intent.
    pub fn library(
        &mut self,
        ui: &mut Ui,
        cards: &[AssetCard],
        language: Language,
        query: &str,
        target: Option<Target>,
        blocked: Option<&'static str>,
    ) -> (bool, Option<AssetAction>) {
        let tr = |key| i18n::text(key, language).unwrap();
        if cards.is_empty() && query.trim().is_empty() {
            ui.weak(tr("asset.empty"));
            return (true, None);
        }
        let mut found = false;
        let mut action = None;
        for card in cards {
            let version = card.version;
            let details = label(version);
            let (status, _) = badge(card.state);
            let lineage = lineage_label(&card.sources);
            if !query.trim().is_empty()
                && ![&card.name, &details, &lineage, tr(status)]
                    .into_iter()
                    .any(|s| search::matches(query, s))
                && !card
                    .source
                    .as_ref()
                    .is_some_and(|path| search::matches(query, &path.to_string_lossy()))
            {
                continue;
            }
            found = true;
            let selected = self.browsing == Some(version);
            let metadata = card.state == AssetState::Metadata;
            let unavailable = blocked.or(match card.state {
                AssetState::Metadata => None,
                AssetState::Training => Some("asset.lock"),
                _ => None,
            });
            let instantiate_hint = unavailable.or((metadata).then_some("asset.metadata_hint"));
            let replace_hint = match target {
                None => Some("asset.need_instance"),
                Some(t) if t.expected == version => Some("asset.same"),
                Some(_) if metadata => Some("asset.metadata_hint"),
                Some(_) => unavailable,
            };
            let card_id = (version.asset.0, version.topology, version.data);
            let frame = Frame::new()
                .inner_margin(7)
                .corner_radius(theme::CARD_RADIUS)
                .fill(if selected {
                    theme::MODE_FILL
                } else {
                    theme::ELEVATED
                })
                .stroke(Stroke::new(
                    1.,
                    if selected {
                        theme::FOCUS
                    } else {
                        theme::BORDER
                    },
                ));
            let response = ui.scope_builder(
                UiBuilder::new().id_salt(card_id).sense(Sense::click()),
                |ui| {
                    let hover = ui.rect_contains_pointer(ui.response().rect);
                    frame
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.spacing_mut().item_spacing = egui::vec2(5., 3.);
                            self.summary(ui, card, query, language, hover);
                            if selected {
                                if let Some(path) = &card.source {
                                    ui.add(Label::new(path.to_string_lossy()).truncate());
                                }
                                if !lineage.is_empty() {
                                    ui.monospace(format!("{lineage} → {details}"));
                                }
                            }
                            ui.horizontal_wrapped(|ui| {
                                if let Some(a) = self.action(
                                    ui,
                                    tr("asset.instantiate"),
                                    instantiate_hint.map(tr),
                                    Some(AssetAction::Instantiate(version)),
                                ) {
                                    action = Some(a);
                                }
                                if let Some(a) = self.action(
                                    ui,
                                    tr("asset.replace"),
                                    replace_hint.map(tr),
                                    target.map(|t| AssetAction::Replace(t, version)),
                                ) {
                                    action = Some(a);
                                }
                            });
                            ui.horizontal_wrapped(|ui| {
                                if metadata {
                                    if let Some(a) = self.action(
                                        ui,
                                        tr("asset.reload"),
                                        blocked.map(tr),
                                        Some(AssetAction::Reload(version)),
                                    ) {
                                        action = Some(a);
                                    }
                                } else if let Some(t) = target.filter(|t| t.expected == version)
                                    && let Some(a) = self.action(
                                        ui,
                                        tr("asset.reimport"),
                                        unavailable.map(tr),
                                        Some(AssetAction::Reimport(t)),
                                    )
                                {
                                    action = Some(a);
                                }
                                let lineage = ui.add_enabled(
                                    !card.sources.is_empty(),
                                    Button::new(tr("asset.lineage")),
                                );
                                if !card.sources.is_empty() {
                                    let keyboard_activate = lineage.has_focus()
                                        && ui.input(|input| {
                                            input.key_pressed(egui::Key::Enter)
                                                || input.key_pressed(egui::Key::Space)
                                        });
                                    if lineage.clicked() || keyboard_activate {
                                        self.browsing = Some(version);
                                    }
                                } else {
                                    lineage.on_disabled_hover_text(tr("asset.lineage_hint"));
                                }
                            });
                        })
                        .response
                        .rect
                },
            );
            if metadata {
                let r = response.inner.shrink(1.);
                ui.painter().extend(Shape::dashed_line(
                    &[
                        r.left_top(),
                        r.right_top(),
                        r.right_bottom(),
                        r.left_bottom(),
                        r.left_top(),
                    ],
                    Stroke::new(1., theme::SECONDARY),
                    5.,
                    3.,
                ));
            }
            if response.response.clicked() {
                self.browsing = Some(version);
            }
        }
        if ui.input(|i| !i.pointer.primary_down()) {
            self.pressed = None;
        }
        (found, action)
    }
}

// The developer diagnostics retain the original field-level controls.
impl AssetPanel {
    pub fn show(&mut self, ui: &mut Ui, viewer: &mut Viewer, brush: &BrushViewer, next: &mut u64) {
        match self.controls(ui, viewer, brush, next) {
            Ok(true) => {
                self.error = None;
                ui.ctx().request_repaint();
            }
            Ok(false) => (),
            Err(error) => {
                use pensieve_gpu::AssetError;
                use pensieve_scene::GraphError;
                self.error = Some(match error.downcast_ref::<AssetError>() {
                    Some(AssetError::Graph(GraphError::Cycle { .. })) => {
                        "Cycle rejected. Choose a group outside this subtree.".into()
                    }
                    Some(AssetError::Graph(GraphError::Referenced { .. })) => {
                        "Referenced group. Move or delete its children first.".into()
                    }
                    _ => error.to_string(),
                });
            }
        }
        if let Some(error) = &self.error {
            ui.colored_label(ui.visuals().error_fg_color, error);
        }
    }

    fn controls(
        &mut self,
        ui: &mut Ui,
        viewer: &mut Viewer,
        brush: &BrushViewer,
        next: &mut u64,
    ) -> Result<bool, Error> {
        let Some(selected) = viewer.selected() else {
            ui.label("Drop a PLY or SOG to begin");
            return Ok(false);
        };
        let target = viewer.target(selected).ok();
        let project = viewer.project().ok_or("No scene")?;
        let node = &project.nodes()[&selected];
        let parent = if node.kind == NodeKind::Group {
            selected
        } else {
            node.parent.ok_or("No parent group")?
        };
        if self.editing != target {
            self.editing = target;
            self.offset = "0 0 0".into();
            if target.is_some() {
                let p = project.instance(selected)?.local.matrix().w_axis;
                self.position = format!("{} {} {}", p.x, p.y, p.z);
            }
        }
        ui.strong(format!("Selected node #{} · {}", selected.0, node.name));
        if let Some(t) = target {
            ui.label(format!("Current asset {}", label(t.expected)));
        }
        ui.label(format!("New instances go into group #{}", parent.0));
        let mut action = None;
        for (&id, v) in viewer.versions() {
            let name = &project.assets()[&id].name;
            let instances = project
                .nodes()
                .values()
                .filter(|n| n.kind == NodeKind::Instance(id))
                .count();
            ui.separator();
            ui.label(format!("{} · {}", name, label(v.version)));
            if let Some(source) = v.parent_version {
                ui.label(format!("← {}", label(source)));
            }
            if viewer.resolve(v.version).is_err() {
                ui.weak("Released · metadata only");
                continue;
            }
            let holders = viewer.gpu().asset_holders(id)?;
            let refs = viewer.gpu().asset_status(id)?.references + holders.total();
            ui.label(format!("{instances} instances · {refs} references"));
            ui.horizontal(|ui| {
                if ui.button(format!("Instance #{}", id.0)).clicked() {
                    action = Some((v.version, None))
                }
                if let Some(t) = target
                    && t.expected != v.version
                    && ui.button(format!("Replace with #{}", id.0)).clicked()
                {
                    action = Some((v.version, Some(t)))
                }
            });
        }
        if let Some((version, target)) = action {
            if let Some(t) = target {
                viewer.replace(t, version)?
            } else {
                viewer.instantiate(version, parent)?;
            }
            return Ok(true);
        }
        ui.separator();
        if let Some(t) = target {
            ui.label("Instance position (X Y Z)");
            ui.text_edit_singleline(&mut self.position);
            if ui.button("Set position").clicked() {
                viewer.set_position(t, xyz(&self.position)?)?;
                return Ok(true);
            }
            ui.label("Bake asset offset (X Y Z)");
            ui.text_edit_singleline(&mut self.offset);
            if ui.button("Bake new version").clicked() {
                let offset = xyz(&self.offset)?;
                let host = viewer.resolve(t.expected)?;
                let mut stack = ModifierEvaluator::new(host.points());
                stack.add(ModifierNode::new(
                    ModifierId(1),
                    Modifier::translate(offset)?,
                ))?;
                let following = next.checked_add(1).ok_or("Asset IDs exhausted")?;
                viewer.bake(brush, t, AssetId(*next), stack)?;
                *next = following;
                return Ok(true);
            }
            ui.label("Replacement PLY or SOG path");
            ui.text_edit_singleline(&mut self.path);
            if ui.button("Reimport new version").clicked() {
                let path = self.path.trim();
                if path.is_empty() {
                    return Err("Enter a PLY or SOG path".into());
                }
                let following = next.checked_add(1).ok_or("Asset IDs exhausted")?;
                viewer.reimport(brush, t, AssetId(*next), path.into())?;
                *next = following;
                return Ok(true);
            }
        }
        if ui.button("Add subgroup").clicked() {
            viewer.add_group()?;
            return Ok(true);
        }
        if selected > SceneNodeId(2) {
            let mut new_parent = None;
            for (&id, group) in project.nodes() {
                if group.kind == NodeKind::Group
                    && node.parent != Some(id)
                    && id != selected
                    && ui
                        .button(format!("Move to #{} · {}", id.0, group.name))
                        .clicked()
                {
                    new_parent = Some(id)
                }
            }
            if let Some(id) = new_parent {
                viewer.reparent(selected, id)?;
                return Ok(true);
            }
            if ui
                .button("Delete selected node")
                .on_hover_text("Last unused version will be released")
                .clicked()
            {
                viewer.remove(selected)?;
                return Ok(true);
            }
        }
        Ok(false)
    }
}
