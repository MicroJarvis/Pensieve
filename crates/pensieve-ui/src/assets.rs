//! The Assets window edits the same live Project as the scene tree and preview.
use egui::Ui;
use pensieve_application::{
    delivery::Error,
    viewer::{Target, Viewer},
};
use pensieve_brush::BrushViewer;
use pensieve_scene::{
    AssetId, NodeKind, PointVersion, SceneNodeId,
    modifiers::{Modifier, ModifierEvaluator, ModifierId, ModifierNode},
};

#[derive(Default)]
pub struct AssetPanel {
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
                ui.label(format!("← {}", label(source)))
                    .on_hover_text(format!("{:?}", v.origin));
            }
            if viewer.resolve(v.version).is_err() {
                ui.weak("Released · metadata only");
                continue;
            }
            let holders = viewer.gpu().asset_holders(id)?;
            let refs = viewer.gpu().asset_status(id)?.references + holders.total();
            ui.label(format!("{instances} instances · {refs} references"))
                .on_hover_text(format!("{holders:?}"));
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
