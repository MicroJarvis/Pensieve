//! The scene tree emits target and menu actions. The Studio target adapter owns
//! selection state so the Viewer keeps its historical single-selection API.
use egui::text::{LayoutJob, TextFormat};
use egui::{Button, Checkbox, Event, Panel, RichText, ScrollArea, Sense, TextEdit, Ui};
use pensieve_application::viewer::SceneNodeId;
use pensieve_application::viewer::{NodeKind, Row, Viewer};
use pensieve_scene::Quat;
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SceneAction {
    Select {
        id: SceneNodeId,
        modifiers: egui::Modifiers,
    },
    Clear,
    Focus(SceneNodeId),
    Menu(MenuAction),
    ToggleVisibility(SceneNodeId, bool),
    ToggleSolo(SceneNodeId),
    ToggleFold(SceneNodeId),
    Reparent {
        id: SceneNodeId,
        parent: SceneNodeId,
        index: usize,
    },
    RenameCommit {
        id: SceneNodeId,
        name: String,
    },
    RenameCancel(SceneNodeId),
}

fn tree_interaction_id() -> egui::Id {
    egui::Id::new("scene.tree.interaction")
}

fn remember_tree_interaction(ui: &Ui) {
    let bounds = ui.clip_rect();
    let interacted = ui.input(|input| {
        input.events.iter().any(|event| match event {
            Event::PointerButton { pos, pressed, .. } => *pressed && bounds.contains(*pos),
            Event::Touch { pos, .. } => bounds.contains(*pos),
            _ => false,
        })
    });
    if interacted {
        ui.ctx()
            .data_mut(|data| data.insert_temp(tree_interaction_id(), true));
    }
}

pub fn take_tree_interaction(ctx: &egui::Context) -> bool {
    ctx.data_mut(|data| data.remove_temp(tree_interaction_id()).unwrap_or(false))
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
        if crate::search::matches(query, row.name) {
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
        .filter(|row| filtering && crate::search::matches(query, row.name))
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

pub fn cancel_drag(ctx: &egui::Context) -> bool {
    ctx.data_mut(|data| {
        let key = egui::Id::new("scene.tree.drag");
        let was_dragging = data.get_temp::<(SceneNodeId, egui::Pos2)>(key).is_some();
        data.remove::<(SceneNodeId, egui::Pos2)>(key);
        was_dragging
    })
}

fn is_descendant(viewer: &Viewer, ancestor: SceneNodeId, candidate: SceneNodeId) -> bool {
    let parents: BTreeMap<_, _> = viewer
        .rows()
        .into_iter()
        .map(|row| (row.id, row.node.parent))
        .collect();
    let mut current = parents.get(&candidate).copied().flatten();
    while let Some(id) = current {
        if id == ancestor {
            return true;
        }
        current = parents.get(&id).copied().flatten();
    }
    false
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
    let mut rename = None;
    scene_panels_with_state(
        ui,
        viewer,
        ScenePanelState {
            compact_open: *compact_open,
            collapsed: &BTreeSet::new(),
            rect: &mut None,
            rename: &mut rename,
            export_active: false,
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
    pub rename: &'a mut Option<(SceneNodeId, String)>,
    pub export_active: bool,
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
                            state.export_active,
                            language,
                            "",
                            state.collapsed,
                            &mut *state.rename,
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
                        state.export_active,
                        language,
                        "",
                        state.collapsed,
                        &mut *state.rename,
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

#[allow(clippy::too_many_arguments)]
pub fn scene_tree(
    ui: &mut Ui,
    viewer: &mut Viewer,
    selected: &BTreeSet<SceneNodeId>,
    read_only: bool,
    export_active: bool,
    language: Language,
    query: &str,
    collapsed: &BTreeSet<SceneNodeId>,
    rename: &mut Option<(SceneNodeId, String)>,
) -> Result<Vec<SceneAction>, String> {
    remember_tree_interaction(ui);
    let mut actions = Vec::new();
    ui.heading(text("dock.scene", language));
    let mut select = None;
    let mut toggle = None;
    let mut solo = None;
    let mut fold = None;
    let mut rename_requested = false;
    let drag_id = egui::Id::new("scene.tree.drag");
    let mut drag = ui
        .ctx()
        .data(|data| data.get_temp::<(SceneNodeId, egui::Pos2)>(drag_id));
    let pointer = ui.input(|input| input.pointer.interact_pos());
    let bounds = ui.available_rect_before_wrap().intersect(ui.clip_rect());
    if read_only
        || rename.is_some()
        || !pointer.is_some_and(|pos| bounds.contains(pos))
        || ui.input(|i| i.key_pressed(egui::Key::Escape))
    {
        drag = None;
        cancel_drag(ui.ctx());
    }
    let moving =
        drag.and_then(|(id, start)| pointer.filter(|p| p.distance(start) > 5.).map(|p| (id, p)));
    if let Some((id, pos)) = moving
        && let Some(row) = viewer.rows().into_iter().find(|r| r.id == id)
    {
        ui.ctx()
            .layer_painter(egui::LayerId::new(egui::Order::Tooltip, drag_id))
            .text(
                pos + egui::vec2(10., 10.),
                egui::Align2::LEFT_TOP,
                format!("{}{}", text("scene.drag_ghost", language), row.name),
                egui::TextStyle::Body.resolve(ui.style()),
                egui::Color32::WHITE,
            );
    }
    for VisibleRow { row, folded } in visible_scene_rows(viewer, query, collapsed) {
        ui.push_id(row.id, |ui| {
            ui.horizontal(|ui| {
                ui.add_space((row.depth as f32 * 12.).min(ui.available_width() * 0.35));
                let mut local = viewer.eye_visible(row.id);
                let eye = ui
                    .add_enabled(!read_only, Checkbox::without_text(&mut local))
                    .on_disabled_hover_text(text("project.readonly_hint", language))
                    .on_hover_text(format!(
                        "{} · {}",
                        text("dock.local_visibility", language),
                        text("dock.solo_visibility", language)
                    ));
                if eye.clicked() {
                    if ui.input(|input| input.modifiers.alt) {
                        solo = Some(row.id);
                    } else if eye.changed() {
                        toggle = Some((row.id, local));
                    }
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
                let renaming = rename.as_ref().is_some_and(|(id, _)| *id == row.id);
                let response = if renaming {
                    let value = &mut rename.as_mut().expect("rename target").1;
                    let response = ui.add_sized(
                        [ui.available_width(), ui.spacing().interact_size.y],
                        TextEdit::singleline(value)
                            .id(egui::Id::new(("scene.rename", row.id.0)))
                            .desired_width(f32::INFINITY),
                    );
                    if !response.has_focus() && !response.lost_focus() {
                        let mut edit_state =
                            TextEdit::load_state(&response.ctx, response.id).unwrap_or_default();
                        edit_state
                            .cursor
                            .set_char_range(Some(egui::text::CCursorRange::two(
                                egui::text::CCursor::default(),
                                egui::text::CCursor::new(value.chars().count()),
                            )));
                        edit_state.store(&response.ctx, response.id);
                        response
                            .ctx
                            .memory_mut(|memory| memory.request_focus(response.id));
                    }
                    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        actions.push(SceneAction::RenameCancel(row.id));
                    } else if response.lost_focus() {
                        actions.push(SceneAction::RenameCommit {
                            id: row.id,
                            name: value.clone(),
                        });
                    }
                    response
                } else {
                    ui.add_sized(
                        [ui.available_width(), ui.spacing().interact_size.y],
                        Button::new(prefixed_highlighted_job(
                            ui, &prefix, row.name, query, color,
                        ))
                        .sense(Sense::click_and_drag())
                        .fill(if is_selected {
                            egui::Color32::from_rgba_unmultiplied(59, 130, 246, 61)
                        } else {
                            egui::Color32::TRANSPARENT
                        })
                        .truncate(),
                    )
                    .on_hover_text(format!("{prefix}{}", row.name))
                };
                let fixed = matches!(
                    row.id,
                    pensieve_application::viewer::SCENE_ROOT
                        | pensieve_application::viewer::IMPORTS_ROOT
                );
                if !read_only
                    && !fixed
                    && rename.is_none()
                    && response.is_pointer_button_down_on()
                    && ui.input(|i| i.pointer.primary_pressed())
                    && let Some(start) = pointer
                {
                    ui.ctx()
                        .data_mut(|data| data.insert_temp(drag_id, (row.id, start)));
                }
                if let Some((dragged, pos)) = moving
                    && response.rect.contains(pos)
                {
                    let group = row.node.kind == NodeKind::Group
                        && (pos.y - response.rect.center().y).abs() < response.rect.height() * 0.32;
                    let parent = if group { Some(row.id) } else { row.node.parent };
                    let invalid = dragged == row.id
                        || parent.is_none_or(|parent| {
                            dragged == parent || is_descendant(viewer, dragged, parent)
                        });
                    let color = if invalid {
                        egui::Color32::from_rgb(239, 68, 68)
                    } else {
                        egui::Color32::from_rgb(59, 130, 246)
                    };
                    let stroke = egui::Stroke::new(2., color);
                    let below = pos.y > response.rect.center().y;
                    if group {
                        ui.painter().rect_stroke(
                            response.rect,
                            3.,
                            stroke,
                            egui::StrokeKind::Inside,
                        );
                    } else {
                        let y = if below {
                            response.rect.bottom()
                        } else {
                            response.rect.top()
                        };
                        ui.painter().line_segment(
                            [
                                egui::pos2(response.rect.left(), y),
                                egui::pos2(response.rect.right(), y),
                            ],
                            stroke,
                        );
                    }
                    if !invalid
                        && let Some(parent) = parent
                        && ui.input(|i| i.pointer.primary_released())
                    {
                        let index = if group {
                            usize::MAX
                        } else {
                            viewer
                                .rows()
                                .into_iter()
                                .filter(|r| r.id != dragged && r.node.parent == Some(parent))
                                .position(|r| r.id == row.id)
                                .unwrap_or_default()
                                + usize::from(below)
                        };
                        actions.push(SceneAction::Reparent {
                            id: dragged,
                            parent,
                            index,
                        });
                    }
                }
                if response.clicked() && !renaming && moving.is_none() {
                    select = Some((row.id, ui.input(|input| input.modifiers)));
                }
                if response.double_clicked() && !read_only && !renaming && !fixed {
                    actions.push(SceneAction::Select {
                        id: row.id,
                        modifiers: egui::Modifiers::NONE,
                    });
                    actions.push(SceneAction::Menu(MenuAction::Rename));
                }
                if is_selected
                    && !renaming
                    && !read_only
                    && !fixed
                    && rename.is_none()
                    && !ui.ctx().egui_wants_keyboard_input()
                    && !rename_requested
                    && ui.input(|input| {
                        input.key_pressed(egui::Key::Enter) || input.key_pressed(egui::Key::F2)
                    })
                {
                    rename_requested = true;
                    actions.push(SceneAction::Menu(MenuAction::Rename));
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
                        export_active,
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
    if let Some(id) = solo {
        actions.push(SceneAction::ToggleSolo(id));
    }
    if let Some(id) = fold {
        actions.push(SceneAction::ToggleFold(id));
    }
    let footer_height = ui.spacing().interact_size.y + 3. * ui.spacing().item_spacing.y + 8.;
    let gap = (ui.clip_rect().bottom() - ui.cursor().top() - footer_height).max(0.);
    let blank = ui.allocate_response(egui::vec2(ui.available_width(), gap), Sense::click());
    if blank.clicked() {
        actions.push(SceneAction::Clear);
    }
    let popup = blank.context_menu(|menu| blank_menu(menu, read_only, language, &mut actions));
    remember_menu(&blank, popup);
    ui.separator();
    ui.horizontal(|ui| {
        if ui
            .add_enabled(!read_only, Button::new(text("scene.add_group", language)))
            .on_disabled_hover_text(text("project.readonly_hint", language))
            .on_hover_text(text("dock.add_group_hint", language))
            .clicked()
        {
            actions.push(SceneAction::Menu(MenuAction::NewGroup));
        }
        if ui
            .add_enabled(!read_only, Button::new(text("scene.import", language)))
            .on_disabled_hover_text(text("project.readonly_hint", language))
            .on_hover_text(text("scene.menu.import_model_hint", language))
            .clicked()
        {
            actions.push(SceneAction::Menu(MenuAction::ImportModel));
        }
    });
    if ui.input(|input| input.pointer.any_released() || input.key_pressed(egui::Key::Escape)) {
        ui.ctx()
            .data_mut(|data| data.remove::<(SceneNodeId, egui::Pos2)>(drag_id));
    }
    Ok(actions)
}

fn node_menu(
    menu: &mut Ui,
    read_only: bool,
    export_active: bool,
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
    let merge = if read_only {
        merge.on_disabled_hover_text(text("project.readonly_hint", language))
    } else if merge_available {
        merge
    } else {
        merge.on_disabled_hover_text(text("scene.menu.merge_hint", language))
    };
    if merge.clicked() {
        actions.push(SceneAction::Menu(MenuAction::MergeSelected));
        menu.close();
    }
    let export = menu
        .add_enabled(
            menu_enabled(MenuAction::ExportSelected, read_only, merge_available) && !export_active,
            Button::new(text("scene.menu.export_selected", language)),
        )
        .on_disabled_hover_text(if export_active {
            text("export.busy_hint", language)
        } else {
            text("project.readonly_hint", language)
        });
    if export.clicked() {
        actions.push(SceneAction::Menu(MenuAction::ExportSelected));
        menu.close();
    }
    menu_item(
        menu,
        "scene.menu.import_model",
        menu_enabled(MenuAction::ImportModel, read_only, merge_available),
        language,
        actions,
        MenuAction::ImportModel,
    );
    let delete = menu
        .add_enabled(
            menu_enabled(MenuAction::Delete, read_only, merge_available),
            Button::new(
                RichText::new(text("scene.menu.delete", language))
                    .color(egui::Color32::from_rgb(252, 165, 165)),
            ),
        )
        .on_disabled_hover_text(text("project.readonly_hint", language));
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
    let response = menu
        .add_enabled(enabled, Button::new(text(key, language)))
        .on_disabled_hover_text(text("project.readonly_hint", language));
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
        name,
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
    ui.label(i18n::format("scene.name", language, &[("name", name)]).unwrap());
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
                "asset.sh",
                language,
                &[(
                    "count",
                    &(asset.sh_count.isqrt().saturating_sub(1)).to_string(),
                )],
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
        let instances = viewer
            .project()
            .map(|project| {
                project
                    .nodes()
                    .values()
                    .filter(|node| node.kind == NodeKind::Instance(asset.version.asset))
                    .count()
            })
            .unwrap_or_default();
        ui.label(
            i18n::format(
                "asset.instances",
                language,
                &[("count", &instances.to_string())],
            )
            .unwrap(),
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransformEdit {
    pub world: bool,
    pub translation: [f32; 3],
    pub rotation_xyzw: [f32; 4],
    pub scale: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
struct TransformDraft {
    translation: [f32; 3],
    rotation_xyzw: [f32; 4],
    scale: [f32; 3],
}

impl Default for TransformDraft {
    fn default() -> Self {
        Self {
            translation: [0.; 3],
            rotation_xyzw: [0., 0., 0., 1.],
            scale: [1.; 3],
        }
    }
}

fn mixed_value(values: impl IntoIterator<Item = f32>) -> Option<f32> {
    let mut values = values.into_iter();
    let first = values.next()?;
    values
        .all(|value| (value - first).abs() <= 1e-4)
        .then_some(first)
}

fn show_current_trs(
    ui: &mut Ui,
    viewer: &Viewer,
    selected: &BTreeSet<SceneNodeId>,
    world: bool,
    language: Language,
) {
    let values = selected.iter().filter_map(|id| {
        let matrix = if world {
            viewer.world_matrix(*id)?
        } else {
            viewer.node_transform(*id)?.matrix()
        };
        let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
        Some((
            translation.to_array(),
            rotation.normalize().to_array(),
            scale.to_array(),
        ))
    });
    let values = values.collect::<Vec<_>>();
    if values.is_empty() {
        return;
    }
    ui.label(text("scene.transform_current", language));
    ui.columns(3, |columns| {
        let position = [
            mixed_value(values.iter().map(|value| value.0[0])),
            mixed_value(values.iter().map(|value| value.0[1])),
            mixed_value(values.iter().map(|value| value.0[2])),
        ];
        let rotation = [
            mixed_value(values.iter().map(|value| value.1[0])),
            mixed_value(values.iter().map(|value| value.1[1])),
            mixed_value(values.iter().map(|value| value.1[2])),
            mixed_value(values.iter().map(|value| value.1[3])),
        ];
        let scale = [
            mixed_value(values.iter().map(|value| value.2[0])),
            mixed_value(values.iter().map(|value| value.2[1])),
            mixed_value(values.iter().map(|value| value.2[2])),
        ];
        for (column, (label, values)) in columns.iter_mut().zip([
            (
                text("scene.transform_position", language),
                position.as_slice(),
            ),
            (
                text("scene.transform_rotation", language),
                rotation.as_slice(),
            ),
            (text("scene.transform_scale", language), scale.as_slice()),
        ]) {
            column.weak(label);
            for (axis, value) in values.iter().copied().enumerate() {
                let value = value
                    .map(|value| format!("{value:.3}"))
                    .unwrap_or_else(|| text("scene.mixed", language).to_owned());
                column.monospace(format!("{} {value}", ["X", "Y", "Z", "W"][axis]));
            }
        }
    });
}

/// Inspector controls publish one relative TRS delta after the user presses
/// Apply. The caller owns document validation and the undo transaction.
pub fn scene_transform_controls(
    ui: &mut Ui,
    viewer: &Viewer,
    selected: &BTreeSet<SceneNodeId>,
    read_only: bool,
    language: Language,
) -> Option<TransformEdit> {
    if selected.is_empty() {
        return None;
    }
    ui.separator();
    ui.heading(text("scene.transform", language));
    let space_id = ui.make_persistent_id("scene.transform.space");
    let mut world = ui
        .ctx()
        .data(|data| data.get_temp::<bool>(space_id).unwrap_or(false));
    ui.horizontal(|ui| {
        if ui
            .add_enabled(
                !read_only,
                egui::Button::selectable(!world, text("scene.local_space", language)),
            )
            .on_disabled_hover_text(text("scene.transform_readonly", language))
            .clicked()
        {
            world = false;
        }
        if ui
            .add_enabled(
                !read_only,
                egui::Button::selectable(world, text("scene.world_space", language)),
            )
            .on_disabled_hover_text(text("scene.transform_readonly", language))
            .clicked()
        {
            world = true;
        }
    });
    ui.ctx().data_mut(|data| data.insert_temp(space_id, world));
    show_current_trs(ui, viewer, selected, world, language);
    let draft_id = ui.make_persistent_id((
        "scene.transform.draft",
        world,
        selected.iter().map(|id| id.0).collect::<Vec<_>>(),
    ));
    let mut draft = ui.ctx().data(|data| {
        data.get_temp::<TransformDraft>(draft_id)
            .unwrap_or_default()
    });
    if ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        ui.ctx()
            .data_mut(|data| data.remove::<TransformDraft>(draft_id));
        return None;
    }
    ui.label(text("scene.transform_delta", language));
    for (index, label) in [(0, "X"), (1, "Y"), (2, "Z")] {
        let value = &mut draft.translation[index];
        ui.horizontal(|ui| {
            ui.label(label);
            ui.add_enabled(!read_only, egui::DragValue::new(value).speed(0.05))
                .on_disabled_hover_text(text("scene.transform_readonly", language));
        });
    }
    ui.label(text("scene.rotation_quaternion", language));
    for (index, label) in [(0, "X"), (1, "Y"), (2, "Z"), (3, "W")] {
        let value = &mut draft.rotation_xyzw[index];
        ui.horizontal(|ui| {
            ui.label(label);
            ui.add_enabled(!read_only, egui::DragValue::new(value).speed(0.01))
                .on_disabled_hover_text(text("scene.transform_readonly", language));
        });
    }
    ui.label(text("scene.scale_delta", language));
    for (index, label) in [(0, "X"), (1, "Y"), (2, "Z")] {
        let value = &mut draft.scale[index];
        ui.horizontal(|ui| {
            ui.label(label);
            ui.add_enabled(
                !read_only,
                egui::DragValue::new(value)
                    .speed(0.01)
                    .range(0.001..=1_000_000.0),
            )
            .on_disabled_hover_text(text("scene.transform_readonly", language));
        });
    }
    ui.ctx().data_mut(|data| data.insert_temp(draft_id, draft));
    let mut response = ui.add_enabled(
        !read_only,
        egui::Button::new(text("scene.apply_transform", language)),
    );
    if read_only {
        response = response.on_disabled_hover_text(text("scene.transform_readonly", language));
    }
    let rotation = Quat::from_array(draft.rotation_xyzw);
    let rotation = if rotation.is_finite() && rotation.length_squared() > f32::EPSILON {
        rotation.normalize()
    } else {
        Quat::IDENTITY
    };
    response.clicked().then_some(TransformEdit {
        world,
        translation: draft.translation,
        rotation_xyzw: rotation.to_array(),
        scale: draft.scale,
    })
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
