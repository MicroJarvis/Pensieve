//! The scene tree emits target and menu actions. The Studio target adapter owns
//! selection state so the Viewer keeps its historical single-selection API.
use egui::text::{LayoutJob, TextFormat};
use egui::{Button, Checkbox, Panel, RichText, ScrollArea, Sense, Ui};
use pensieve_application::viewer::SceneNodeId;
use pensieve_application::viewer::{NodeKind, Row, Viewer};
use std::collections::{BTreeMap, BTreeSet};

use crate::i18n::{self, Language};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MenuAction {
    Focus,
    NewGroup,
    Duplicate,
    Rename,
    MergeSelected,
    ExportSelected,
    Delete,
    ImportModel,
    ExpandAll,
    CollapseAll,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SceneAction {
    Select {
        id: SceneNodeId,
        modifiers: egui::Modifiers,
    },
    Clear,
    Focus(SceneNodeId),
    Menu(MenuAction),
    ToggleVisibility(SceneNodeId, bool),
    ToggleFold(SceneNodeId),
}

/// Centralize the enabled-state contract so the rendered menu and frame-level
/// regression tests share the same policy. Read-only scenes keep navigation
/// and export available while write actions remain visibly disabled.
pub fn menu_enabled(action: MenuAction, read_only: bool, merge_available: bool) -> bool {
    match action {
        MenuAction::Focus | MenuAction::ExportSelected => true,
        MenuAction::MergeSelected => !read_only && merge_available,
        MenuAction::NewGroup
        | MenuAction::Duplicate
        | MenuAction::Rename
        | MenuAction::Delete
        | MenuAction::ImportModel => !read_only,
        MenuAction::ExpandAll | MenuAction::CollapseAll => true,
    }
}

pub fn filtered_scene_ids(
    viewer: &Viewer,
    query: &str,
) -> (BTreeSet<SceneNodeId>, BTreeSet<SceneNodeId>) {
    let rows = viewer.rows();
    if query.trim().is_empty() {
        return (rows.iter().map(|row| row.id).collect(), BTreeSet::new());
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

pub fn prefixed_highlighted_job(
    ui: &Ui,
    prefix: &str,
    name: &str,
    query: &str,
    color: egui::Color32,
) -> LayoutJob {
    let font = egui::TextStyle::Body.resolve(ui.style());
    let normal = TextFormat::simple(font.clone(), color);
    let highlight = TextFormat::simple(font, crate::theme::FOCUS);
    let mut job = LayoutJob::default();
    job.append(prefix, 0., normal.clone());
    let mut cursor = 0;
    for span in crate::search::match_spans(query, name) {
        if cursor < span.start {
            job.append(&name[cursor..span.start], 0., normal.clone());
        }
        cursor = span.end;
        job.append(&name[span], 0., highlight.clone());
    }
    if cursor < name.len() {
        job.append(&name[cursor..], 0., normal);
    }
    job
}

/// The same preorder drives painting and Shift selection. Visibility of the
/// 3D instance is independent of whether the tree displays its row.
pub struct VisibleRow<'a> {
    pub row: Row<'a>,
    folded: Option<bool>,
}

pub fn visible_scene_rows<'a>(
    viewer: &'a Viewer,
    query: &str,
    collapsed: &BTreeSet<SceneNodeId>,
) -> Vec<VisibleRow<'a>> {
    let rows = viewer.rows();
    let parents: BTreeMap<_, _> = rows.iter().map(|row| (row.id, row.node.parent)).collect();
    let groups: BTreeSet<_> = parents.values().flatten().copied().collect();
    let filtering = !query.trim().is_empty();
    let direct = rows
        .iter()
        .filter(|row| filtering && crate::search::matches(query, &row.node.name))
        .map(|row| row.id)
        .collect();
    let expanded = matching_ancestors(&direct, &parents);
    rows.into_iter()
        .filter(|row| {
            (!filtering || direct.contains(&row.id) || expanded.contains(&row.id))
                && !collapsed_by_ancestor(row, &parents, collapsed, &expanded)
        })
        .map(|row| {
            let folded = groups
                .contains(&row.id)
                .then(|| collapsed.contains(&row.id) && !expanded.contains(&row.id));
            VisibleRow { row, folded }
        })
        .collect()
}

pub fn merge_available(viewer: &Viewer, selected: &BTreeSet<SceneNodeId>) -> bool {
    selected
        .iter()
        .filter(|id| viewer.target(**id).is_ok())
        .nth(1)
        .is_some()
}

// A scene menu can extend over the viewport. Keep its actual area for the
// next raw input hook, including when a release follows a drag outside.
fn remember_menu(response: &egui::Response, popup: Option<egui::InnerResponse<()>>) {
    if let Some(popup) = popup {
        let id = egui::Popup::default_response_id(response);
        response.ctx.data_mut(|data| {
            data.insert_temp(egui::Id::new("scene.menu.area"), (id, popup.response.rect))
        });
        if response.secondary_clicked() {
            response
                .ctx
                .request_discard("measure scene menu before painting");
        }
    }
}

pub fn menu_rect(ctx: &egui::Context) -> Option<egui::Rect> {
    let (id, rect) =
        ctx.data(|data| data.get_temp::<(egui::Id, egui::Rect)>(egui::Id::new("scene.menu.area")))?;
    egui::Popup::is_id_open(ctx, id).then_some(rect)
}

pub fn scene_panels(
    ui: &mut Ui,
    viewer: &mut Viewer,
    compact_open: &mut bool,
    selected: &BTreeSet<SceneNodeId>,
    active: Option<SceneNodeId>,
    read_only: bool,
    language: Language,
) -> Result<Vec<SceneAction>, String> {
    scene_panels_with_state(
        ui,
        viewer,
        ScenePanelState {
            compact_open: *compact_open,
            collapsed: &BTreeSet::new(),
            rect: &mut None,
        },
        selected,
        active,
        read_only,
        language,
    )
}

pub struct ScenePanelState<'a> {
    pub compact_open: bool,
    pub collapsed: &'a BTreeSet<SceneNodeId>,
    pub rect: &'a mut Option<egui::Rect>,
}

pub fn scene_panels_with_state(
    ui: &mut Ui,
    viewer: &mut Viewer,
    state: ScenePanelState<'_>,
    selected: &BTreeSet<SceneNodeId>,
    active: Option<SceneNodeId>,
    read_only: bool,
    language: Language,
) -> Result<Vec<SceneAction>, String> {
    let width = ui.available_width();
    if width < 720. {
        if !state.compact_open {
            return Ok(Vec::new());
        }
        return Panel::left("compact scene")
            .exact_size((width * 0.56).min(255.))
            .resizable(false)
            .show(ui, |ui| {
                *state.rect = Some(ui.max_rect());
                ui.set_min_width(ui.available_width());
                ScrollArea::vertical()
                    .show(ui, |ui| {
                        let actions = scene_tree(
                            ui,
                            viewer,
                            selected,
                            read_only,
                            language,
                            "",
                            state.collapsed,
                        )?;
                        ui.separator();
                        scene_properties(ui, viewer, selected, active, language);
                        Ok::<Vec<SceneAction>, String>(actions)
                    })
                    .inner
            })
            .inner;
    }
    let actions = Panel::left("scene")
        .default_size(220.)
        .size_range(160.0..=width * 0.32)
        .show(ui, |ui| {
            *state.rect = Some(ui.max_rect());
            ui.set_min_width(ui.available_width());
            ScrollArea::vertical()
                .show(ui, |ui| {
                    scene_tree(
                        ui,
                        viewer,
                        selected,
                        read_only,
                        language,
                        "",
                        state.collapsed,
                    )
                })
                .inner
        })
        .inner?;
    Panel::right("inspector")
        .default_size(220.)
        .size_range(160.0..=width * 0.32)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ScrollArea::vertical().show(ui, |ui| {
                scene_properties(ui, viewer, selected, active, language)
            })
        });
    Ok(actions)
}

pub fn scene_tree(
    ui: &mut Ui,
    viewer: &mut Viewer,
    selected: &BTreeSet<SceneNodeId>,
    read_only: bool,
    language: Language,
    query: &str,
    collapsed: &BTreeSet<SceneNodeId>,
) -> Result<Vec<SceneAction>, String> {
    let mut actions = Vec::new();
    ui.heading(text("dock.scene", language));
    if ui
        .add_enabled(!read_only, Button::new(text("dock.add_group", language)))
        .on_hover_text(text("dock.add_group_hint", language))
        .clicked()
    {
        actions.push(SceneAction::Menu(MenuAction::NewGroup));
    }
    let mut select = None;
    let mut toggle = None;
    let mut fold = None;
    for VisibleRow { row, folded } in visible_scene_rows(viewer, query, collapsed) {
        ui.push_id(row.id, |ui| {
            ui.horizontal(|ui| {
                ui.add_space((row.depth as f32 * 12.).min(ui.available_width() * 0.35));
                let mut local = row.visible;
                if ui
                    .add_enabled(!read_only, Checkbox::without_text(&mut local))
                    .on_hover_text(text("dock.local_visibility", language))
                    .changed()
                {
                    toggle = Some((row.id, local));
                }
                if let Some(folded) = folded {
                    if ui.small_button(if folded { "▸" } else { "▾" }).clicked() {
                        fold = Some(row.id);
                    }
                } else {
                    ui.add_space(18.);
                }
                let is_selected = selected.contains(&row.id);
                let prefix = format!("#{}  ", row.id.0);
                let color = if is_selected {
                    egui::Color32::from_rgb(230, 232, 236)
                } else if row.effective {
                    crate::theme::PRIMARY
                } else {
                    crate::theme::MUTED
                };
                let response = ui
                    .add_sized(
                        [ui.available_width(), ui.spacing().interact_size.y],
                        Button::new(prefixed_highlighted_job(
                            ui,
                            &prefix,
                            &row.node.name,
                            query,
                            color,
                        ))
                        .fill(if is_selected {
                            egui::Color32::from_rgba_unmultiplied(59, 130, 246, 61)
                        } else {
                            egui::Color32::TRANSPARENT
                        })
                        .truncate(),
                    )
                    .on_hover_text(format!("{prefix}{}", row.node.name));
                if response.clicked() {
                    select = Some((row.id, ui.input(|input| input.modifiers)));
                }
                if response.double_clicked() {
                    actions.push(SceneAction::Focus(row.id));
                }
                if response.secondary_clicked() && !is_selected {
                    actions.push(SceneAction::Select {
                        id: row.id,
                        modifiers: egui::Modifiers::NONE,
                    });
                }
                let popup = response.context_menu(|menu| {
                    node_menu(
                        menu,
                        read_only,
                        is_selected && merge_available(viewer, selected),
                        language,
                        &mut actions,
                    )
                });
                remember_menu(&response, popup);
            });
        });
    }
    if let Some((id, modifiers)) = select {
        actions.push(SceneAction::Select { id, modifiers });
    }
    if let Some((id, visible)) = toggle {
        actions.push(SceneAction::ToggleVisibility(id, visible));
    }
    if let Some(id) = fold {
        actions.push(SceneAction::ToggleFold(id));
    }
    let blank = ui.allocate_response(ui.available_size(), Sense::click());
    if blank.clicked() {
        actions.push(SceneAction::Clear);
    }
    let popup = blank.context_menu(|menu| blank_menu(menu, read_only, language, &mut actions));
    remember_menu(&blank, popup);
    Ok(actions)
}

fn node_menu(
    menu: &mut Ui,
    read_only: bool,
    merge_available: bool,
    language: Language,
    actions: &mut Vec<SceneAction>,
) {
    menu.set_min_width(crate::theme::MENU_WIDTH);
    menu_item(
        menu,
        "scene.menu.focus",
        menu_enabled(MenuAction::Focus, read_only, merge_available),
        language,
        actions,
        MenuAction::Focus,
    );
    menu_item(
        menu,
        "scene.menu.new_group",
        menu_enabled(MenuAction::NewGroup, read_only, merge_available),
        language,
        actions,
        MenuAction::NewGroup,
    );
    menu_item(
        menu,
        "scene.menu.duplicate",
        menu_enabled(MenuAction::Duplicate, read_only, merge_available),
        language,
        actions,
        MenuAction::Duplicate,
    );
    menu_item(
        menu,
        "scene.menu.rename",
        menu_enabled(MenuAction::Rename, read_only, merge_available),
        language,
        actions,
        MenuAction::Rename,
    );
    let merge = menu.add_enabled(
        menu_enabled(MenuAction::MergeSelected, read_only, merge_available),
        Button::new(text("scene.menu.merge_selected", language)),
    );
    let merge = if merge_available {
        merge
    } else {
        merge.on_disabled_hover_text(text("scene.menu.merge_hint", language))
    };
    if merge.clicked() {
        actions.push(SceneAction::Menu(MenuAction::MergeSelected));
        menu.close();
    }
    menu_item(
        menu,
        "scene.menu.export_selected",
        menu_enabled(MenuAction::ExportSelected, read_only, merge_available),
        language,
        actions,
        MenuAction::ExportSelected,
    );
    let delete = menu.add_enabled(
        menu_enabled(MenuAction::Delete, read_only, merge_available),
        Button::new(
            RichText::new(text("scene.menu.delete", language))
                .color(egui::Color32::from_rgb(252, 165, 165)),
        ),
    );
    if delete.clicked() {
        actions.push(SceneAction::Menu(MenuAction::Delete));
        menu.close();
    }
}

fn blank_menu(menu: &mut Ui, read_only: bool, language: Language, actions: &mut Vec<SceneAction>) {
    menu.set_min_width(crate::theme::MENU_WIDTH);
    menu_item(
        menu,
        "scene.menu.new_group",
        menu_enabled(MenuAction::NewGroup, read_only, false),
        language,
        actions,
        MenuAction::NewGroup,
    );
    menu_item(
        menu,
        "scene.menu.import_model",
        menu_enabled(MenuAction::ImportModel, read_only, false),
        language,
        actions,
        MenuAction::ImportModel,
    );
    menu_item(
        menu,
        "scene.menu.expand_all",
        menu_enabled(MenuAction::ExpandAll, read_only, false),
        language,
        actions,
        MenuAction::ExpandAll,
    );
    menu_item(
        menu,
        "scene.menu.collapse_all",
        menu_enabled(MenuAction::CollapseAll, read_only, false),
        language,
        actions,
        MenuAction::CollapseAll,
    );
}

fn menu_item(
    menu: &mut Ui,
    key: &str,
    enabled: bool,
    language: Language,
    actions: &mut Vec<SceneAction>,
    action: MenuAction,
) {
    let response = menu.add_enabled(enabled, Button::new(text(key, language)));
    if response.clicked() {
        actions.push(SceneAction::Menu(action));
        menu.close();
    }
}

pub fn scene_properties(
    ui: &mut Ui,
    viewer: &Viewer,
    selected: &BTreeSet<SceneNodeId>,
    active: Option<SceneNodeId>,
    language: Language,
) {
    ui.heading(text("inspector.title", language));
    if selected.len() > 1 {
        ui.label(
            i18n::format(
                "scene.selected_nodes",
                language,
                &[("count", &selected.len().to_string())],
            )
            .unwrap_or_else(|| format!("{} nodes selected", selected.len())),
        );
        return;
    }
    let Some(id) = active.or_else(|| selected.iter().next().copied()) else {
        ui.label(text("scene.overview", language));
        return;
    };
    let Some(row) = viewer.rows().into_iter().find(|r| r.id == id) else {
        ui.label(text("scene.overview", language));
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
        NodeKind::Group => text("scene.type.group", language),
        NodeKind::Instance(_) => text("scene.type.model", language),
        NodeKind::Camera => text("scene.type.camera", language),
        NodeKind::CropVolume => text("scene.type.crop", language),
    };
    ui.label(i18n::format("scene.node", language, &[("id", &id.0.to_string())]).unwrap());
    ui.label(i18n::format("scene.type", language, &[("kind", kind)]).unwrap());
    ui.label(i18n::format("scene.name", language, &[("name", &node.name)]).unwrap());
    ui.label(
        i18n::format(
            "scene.local",
            language,
            &[("value", visibility(visible, language))],
        )
        .unwrap(),
    );
    ui.label(
        i18n::format(
            "scene.effective",
            language,
            &[("value", visibility(effective, language))],
        )
        .unwrap(),
    );
    if let Some(asset) = viewer.selected_asset() {
        ui.separator();
        ui.label(
            i18n::format(
                "scene.asset",
                language,
                &[("id", &asset.version.asset.0.to_string())],
            )
            .unwrap(),
        );
        ui.label(i18n::format("scene.source", language, &[("name", asset.name)]).unwrap());
        ui.label(
            i18n::format(
                "scene.points",
                language,
                &[("count", &asset.points.to_string())],
            )
            .unwrap(),
        );
        ui.label(
            i18n::format(
                "scene.sh",
                language,
                &[("count", &asset.sh_count.to_string())],
            )
            .unwrap(),
        );
        ui.label(
            i18n::format(
                "scene.parameters",
                language,
                &[("bytes", &asset.bytes.to_string())],
            )
            .unwrap(),
        );
    }
}

fn visibility(value: bool, language: Language) -> &'static str {
    if value {
        text("scene.visible", language)
    } else {
        text("scene.hidden", language)
    }
}
fn text(key: &str, language: Language) -> &'static str {
    i18n::text(key, language).unwrap()
}

fn collapsed_by_ancestor(
    row: &pensieve_application::viewer::Row<'_>,
    parents: &BTreeMap<SceneNodeId, Option<SceneNodeId>>,
    collapsed: &BTreeSet<SceneNodeId>,
    expanded: &BTreeSet<SceneNodeId>,
) -> bool {
    let mut parent = row.node.parent;
    while let Some(id) = parent {
        if collapsed.contains(&id) && !expanded.contains(&id) {
            return true;
        }
        parent = parents.get(&id).copied().flatten();
    }
    false
}

fn matching_ancestors(
    direct: &BTreeSet<SceneNodeId>,
    parents: &BTreeMap<SceneNodeId, Option<SceneNodeId>>,
) -> BTreeSet<SceneNodeId> {
    let mut expanded = BTreeSet::new();
    for id in direct {
        let mut parent = parents.get(id).copied().flatten();
        while let Some(ancestor) = parent {
            expanded.insert(ancestor);
            parent = parents.get(&ancestor).copied().flatten();
        }
    }
    expanded
}
