//! The tree edits session state. The inspector only reads the resulting selection.
use egui::{Button, Checkbox, Panel, RichText, ScrollArea, Ui};
use pensieve_application::viewer::SceneNodeId;
use pensieve_application::viewer::{NodeKind, Row, Viewer};
use std::collections::{BTreeMap, BTreeSet};

/// Return matching scene rows plus every ancestor needed to keep the tree readable.
pub fn filtered_scene_ids(
    viewer: &Viewer,
    query: &str,
) -> (BTreeSet<SceneNodeId>, BTreeSet<SceneNodeId>) {
    let rows = viewer.rows();
    if query.trim().is_empty() {
        let all = rows.iter().map(|row| row.id).collect();
        return (all, BTreeSet::new());
    }
    let by_id: BTreeMap<SceneNodeId, Option<SceneNodeId>> =
        rows.iter().map(|row| (row.id, row.node.parent)).collect();
    let mut visible = BTreeSet::new();
    let mut direct = BTreeSet::new();
    for row in rows {
        if crate::search::matches(query, &row.node.name) {
            direct.insert(row.id);
            visible.insert(row.id);
            let mut parent = row.node.parent;
            while let Some(id) = parent {
                visible.insert(id);
                parent = by_id.get(&id).copied().flatten();
            }
        }
    }
    (visible, direct)
}

pub fn scene_panels(
    ui: &mut Ui,
    viewer: &mut Viewer,
    compact_open: &mut bool,
) -> Result<(), String> {
    let width = ui.available_width();
    if width < 720. {
        if !*compact_open {
            return Ok(());
        }
        return Panel::left("compact scene")
            .exact_size((width * 0.56).min(255.))
            .resizable(false)
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ScrollArea::vertical()
                    .show(ui, |ui| {
                        tree(ui, viewer)?;
                        ui.separator();
                        properties(ui, viewer);
                        Ok(())
                    })
                    .inner
            })
            .inner;
    }
    Panel::left("scene")
        .default_size(220.)
        .size_range(160.0..=width * 0.32)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ScrollArea::vertical().show(ui, |ui| tree(ui, viewer)).inner
        })
        .inner?;
    Panel::right("inspector")
        .default_size(220.)
        .size_range(160.0..=width * 0.32)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ScrollArea::vertical().show(ui, |ui| properties(ui, viewer))
        });
    Ok(())
}

fn tree(ui: &mut Ui, viewer: &mut Viewer) -> Result<(), String> {
    ui.heading("Scene");
    if ui
        .button("+ Group")
        .on_hover_text("Add a group here, then drop models into it")
        .clicked()
    {
        viewer.add_group().map_err(|e| e.to_string())?;
    }
    let mut select = None;
    let mut toggle = None;
    for row in viewer.rows() {
        ui.push_id(row.id, |ui| {
            ui.horizontal(|ui| {
                ui.add_space((row.depth as f32 * 12.).min(ui.available_width() * 0.35));
                let mut local = row.visible;
                if ui
                    .add(Checkbox::without_text(&mut local))
                    .on_hover_text("Local visibility")
                    .changed()
                {
                    toggle = Some((row.id, local));
                }
                let selected = viewer.selected() == Some(row.id);
                let title = format!("#{}  {}", row.id.0, row.node.name);
                let text = RichText::new(&title);
                let text = if row.effective { text } else { text.weak() };
                if ui
                    .add(Button::selectable(selected, text).truncate())
                    .on_hover_text(title)
                    .clicked()
                {
                    select = Some(row.id);
                }
            })
        });
    }
    if let Some(id) = select {
        viewer.select(id).map_err(|e| e.to_string())?;
    }
    if let Some((id, visible)) = toggle {
        viewer
            .set_node_visible(id, visible)
            .map_err(|e| e.to_string())?;
    }
    if let Some(id) = viewer.preview() {
        ui.separator();
        ui.label(format!("Preview #{}", id.0));
        ui.weak("Select one model to preview. Dimmed items are hidden.");
    }
    Ok(())
}

fn properties(ui: &mut Ui, viewer: &Viewer) {
    ui.heading("Properties");
    let Some(row) = viewer
        .rows()
        .into_iter()
        .find(|r| Some(r.id) == viewer.selected())
    else {
        return;
    };
    let Row {
        id,
        node,
        visible,
        effective,
        ..
    } = row;
    let kind = match node.kind {
        NodeKind::Group => "Group",
        NodeKind::Instance(_) => "Model",
        NodeKind::Camera => "Camera",
        NodeKind::CropVolume => "Crop volume",
    };
    ui.label(format!("Node #{}", id.0));
    ui.label(format!("Type  {kind}"));
    ui.label(format!("Name  {}", node.name));
    ui.label(format!("Local  {}", visibility(visible)));
    ui.label(format!("Effective  {}", visibility(effective)));
    if let Some(asset) = viewer.selected_asset() {
        ui.separator();
        ui.label(format!("Asset #{}", asset.version.asset.0));
        ui.label(format!("Source  {}", asset.name));
        ui.label(format!("Points  {}", asset.points));
        ui.label(format!("SH coefficients  {}", asset.sh_count));
        ui.label(format!("Parameters  {} B", asset.bytes));
        ui.label(format!(
            "Version  {} / {}",
            asset.version.topology, asset.version.data
        ));
    }
}

fn visibility(value: bool) -> &'static str {
    if value { "Visible" } else { "Hidden" }
}
