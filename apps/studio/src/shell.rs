//! The scoped desktop and the diagnostic inspector share one Studio and
//! draw_view. A mode change never reopens an asset or rebuilds a Viewer.
use super::{Studio, egui, egui_wgpu, photos, training};
use super::{export, telemetry::TelemetryReadout};
use egui::{
    Align2, Button, Event, Key, Label, Rect, Response, ScrollArea, Sense, TextEdit, Ui, vec2,
};
use pensieve_application::export::{DestinationIdentity, Failure};
use pensieve_editor::{ModifierAdjustment, ModifierNode};
use pensieve_gpu::Budget;
use pensieve_scene::{
    Mask,
    modifiers::{CropKeep, CropShape, Modifier, ModifierId, ModifierScope},
};
use pensieve_studio::input::Action;
use pensieve_ui::export::{self as wizard, Scope};
use pensieve_ui::{
    chrome::{self, Chrome, Side, tool},
    commands::{COMMANDS, Command, Disabled, Mode},
    drawer::Drawer,
    icons::Icon,
    scene::prefixed_highlighted_job,
    theme,
};
use std::{
    collections::BTreeSet,
    time::{Duration, Instant},
};

#[path = "jobs.rs"]
mod jobs;
pub(super) use jobs::{TrainingSlot, TrainingTaskState};

#[cfg(all(test, target_os = "macos"))]
#[path = "shell/tests.rs"]
#[allow(dead_code)]
pub(crate) mod tests;

use pensieve_ui::{
    chrome::ProjectStatus,
    i18n::{self, Language},
};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Item {
    New,
    Open,
    Recent,
    Save,
    SaveAs,
    Info,
    Welcome,
    Import,
    Media,
    Export,
    LegacyExport,
    Language(Language),
    Scale(u8),
    Reset,
    Preferences,
    Project,
    Actions,
    Photos,
    Inspect,
    Training,
    Edit,
    Script,
    Diagnostics,
}

type Entry = (Item, &'static str);

fn modifier_number(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    disabled: bool,
    disabled_hint: &str,
) -> Response {
    ui.label(label);
    let response = ui
        .add_enabled(
            !disabled,
            egui::DragValue::new(value).speed(0.01).range(range),
        )
        .on_hover_text(label);
    if disabled {
        response.clone().on_disabled_hover_text(disabled_hint);
    }
    response
}
const PROJECT: &[Entry] = &[
    (Item::New, "project.new"),
    (Item::Open, "project.open"),
    (Item::Recent, "project.recent"),
    (Item::Save, "project.save"),
    (Item::SaveAs, "project.save_as"),
    (Item::Info, "project.properties"),
    (Item::Welcome, "project.welcome"),
];
const IMPORT: &[Entry] = &[
    (Item::Import, "scene.menu.import_model"),
    (Item::Media, "menu.media"),
    (Item::Export, "export.title"),
];
const LANGUAGES: &[Entry] = &[
    (Item::Language(Language::Zh), "ZH"),
    (Item::Language(Language::En), "EN"),
];
const SCALES: &[Entry] = &[
    (Item::Scale(90), "90%"),
    (Item::Scale(100), "100%"),
    (Item::Scale(115), "115%"),
    (Item::Scale(125), "125%"),
];
const SETTINGS: &[Entry] = &[(Item::Reset, "menu.reset")];
const PREFERENCES: &[Entry] = &[(Item::Preferences, "menu.preferences")];
const DEVELOPER: &[Entry] = &[
    (Item::Project, "menu.project"),
    (Item::Actions, "menu.actions"),
    (Item::Photos, "menu.photos"),
    (Item::Inspect, "menu.inspect"),
    (Item::Training, "menu.training"),
    (Item::Edit, "dock.edit_run"),
    (Item::Script, "menu.script"),
    (Item::LegacyExport, "menu.legacy_export"),
    (Item::Diagnostics, "menu.diagnostics"),
];
impl Shell {
    pub(super) fn is_edit_mode(&self) -> bool {
        self.mode == Mode::Edit
    }

    #[allow(dead_code)]
    pub(super) fn set_mode(&mut self, mode: Mode) {
        self.mode = mode;
    }

    pub(super) fn playing(&self) -> bool {
        self.playing
    }

    pub(super) fn clear_open_after_discard(&mut self) {
        self.open_after_discard = None;
    }

    pub(super) fn popup_rect(&self, ctx: &egui::Context) -> Option<Rect> {
        self.popup
            .filter(|(id, _)| egui::Popup::is_id_open(ctx, *id))
            .map(|(_, r)| r)
    }

    pub(super) fn dismiss_jobs_diagnostic(&mut self) {
        self.jobs.dismiss_diagnostic();
    }
}

const MODES: [(Mode, Icon, &str, &str); 5] = [
    (Mode::Inspect, Icon::Eye, "Inspect", "mode.inspect"),
    (Mode::Clean, Icon::Clean, "Clean", "mode.clean"),
    (Mode::Edit, Icon::Edit, "Edit", "mode.edit"),
    (Mode::Train, Icon::Train, "Train", "mode.train"),
    (Mode::Animate, Icon::Animate, "Replay", "mode.animate"),
];

#[derive(Default, Clone, Copy, PartialEq, Debug)]
enum Page {
    #[default]
    Scene,
    Assets,
    History,
}

#[derive(Default, Clone, Copy, PartialEq, Debug)]
enum Dialog {
    #[default]
    None,
    Import,
    Export,
    LegacyExport,
    Commands,
    Preferences,
    Open,
    SaveAs,
    ConfirmDeleteAll,
    Bake,
}

#[derive(Default)]
pub(super) struct Shell {
    pub(super) diagnostic: bool,
    pub(super) chrome: Chrome,
    popup: Option<(egui::Id, Rect)>,
    highlight: Option<Item>,
    open_after_discard: Option<PathBuf>,
    pub(super) warning: Option<&'static str>,
    mode: Mode,
    playing: bool,
    playhead: f64,
    page: Page,
    filter: String,
    pending_filter: String,
    filter_since: Option<f64>,
    pub(super) collapsed_groups: BTreeSet<pensieve_application::viewer::SceneNodeId>,
    dialog: Dialog,
    queued: Option<&'static str>,
    path: String,
    pub(super) busy: bool,
    jobs: jobs::Tasks,
    pub(super) center: Option<Rect>,
    overlay: Option<Rect>,
    pub(super) scene_rect: Option<Rect>,
    pub(super) popup_buttons: Vec<egui::PointerButton>,
    pub(super) vram: pensieve_ui::budget::CapsuleState,
    pub(super) budget_request: Option<Budget>,
    pub(super) budget_recovery_seen: bool,
    pub(super) vram_released_bytes: Option<u64>,
    pub(super) rename: Option<(pensieve_application::viewer::SceneNodeId, String)>,
    pending_delete_all: Option<pensieve_ui::commands::PointSet>,
    bake_mode: pensieve_ui::export::OutputMode,
}

impl Shell {
    pub(super) fn scene_order(
        &self,
        viewer: &pensieve_application::viewer::Viewer,
        diagnostic: bool,
    ) -> Vec<pensieve_application::viewer::SceneNodeId> {
        pensieve_ui::scene::visible_scene_rows(
            viewer,
            if diagnostic { "" } else { &self.filter },
            &self.collapsed_groups,
        )
        .into_iter()
        .map(|entry| entry.row.id)
        .collect()
    }

    pub(super) fn toggle_fold(&mut self, id: pensieve_application::viewer::SceneNodeId) {
        if !self.collapsed_groups.insert(id) {
            self.collapsed_groups.remove(&id);
        }
    }

    pub(super) fn expand_all(&mut self) {
        self.collapsed_groups.clear();
    }

    pub(super) fn collapse_all(&mut self, viewer: &pensieve_application::viewer::Viewer) {
        self.collapsed_groups = viewer
            .rows()
            .into_iter()
            .filter(|row| matches!(row.node.kind, pensieve_application::viewer::NodeKind::Group))
            .map(|row| row.id)
            .collect();
    }

    pub(super) fn open_import(&mut self) {
        self.dialog = Dialog::Import;
        self.path.clear();
    }

    pub(super) fn reveal_group(
        &mut self,
        parent: Option<pensieve_application::viewer::SceneNodeId>,
    ) {
        self.clear_filter();
        if let Some(parent) = parent {
            self.collapsed_groups.remove(&parent);
        }
    }

    pub(super) fn begin_rename(
        &mut self,
        id: pensieve_application::viewer::SceneNodeId,
        name: String,
    ) {
        self.rename = Some((id, name));
    }

    pub(super) fn cancel_rename(&mut self) {
        self.rename = None;
    }

    pub(super) fn clear_filter(&mut self) {
        self.filter.clear();
        self.pending_filter.clear();
        self.filter_since = None;
    }

    pub(super) fn search_nonempty(&self) -> bool {
        !self.filter.is_empty() || !self.pending_filter.is_empty()
    }

    fn submit_filter_if_ready(&mut self, ctx: &egui::Context) {
        let Some(since) = self.filter_since else {
            return;
        };
        let now = ctx.input(|input| input.time);
        if now - since >= 0.05 {
            self.filter.clone_from(&self.pending_filter);
            self.filter_since = None;
        } else {
            ctx.request_repaint_after(Duration::from_secs_f64((0.05 - (now - since)).max(0.001)));
        }
    }

    pub(super) fn filter_changed(&mut self, ctx: &egui::Context) {
        self.filter_since = Some(ctx.input(|input| input.time));
        ctx.request_repaint_after(Duration::from_millis(50));
    }

    pub(super) fn covered(&self) -> bool {
        self.jobs.covered() || self.dialog != Dialog::None || self.chrome.layout.overlay.is_some()
    }

    pub(super) fn dialog_active(&self) -> bool {
        self.dialog != Dialog::None
    }
    pub(super) fn has_active_task(&self) -> bool {
        self.busy
    }
}

impl Studio {
    fn checkout_document_history(&mut self, branch: usize, cursor: usize) -> Result<(), String> {
        if self.scene_read_only() {
            return Err(self.tr("dock.history_read_only").to_owned());
        }
        let (old_branch, old_cursor) = self
            .editor_document
            .as_ref()
            .map(|document| {
                let history = document.document.history();
                (history.branch, history.cursor)
            })
            .ok_or("Studio document is unavailable")?;
        let old_evaluated = self.evaluated_instances.clone();
        let result = self
            .editor_document
            .as_mut()
            .ok_or("Studio document is unavailable")?
            .document
            .checkout(branch, cursor)
            .map_err(str::to_owned);
        result?;
        self.restore_document_selections();
        self.evaluated_instances.clear();
        let nodes = self
            .viewer
            .rows()
            .into_iter()
            .filter_map(|row| {
                (row.effective
                    && matches!(
                        row.node.kind,
                        pensieve_application::viewer::NodeKind::Instance(_)
                    ))
                .then_some(row.id)
            })
            .collect::<Vec<_>>();
        if let Err(error) = self.refresh_evaluated_instances(nodes) {
            if let Some(document) = &mut self.editor_document {
                let _ = document.document.checkout(old_branch, old_cursor);
                document.refresh_history_bytes();
            }
            self.evaluated_instances = old_evaluated;
            self.restore_document_selections();
            return Err(error);
        }
        self.restore_document_selections();
        if let Some(document) = &mut self.editor_document {
            document.refresh_history_bytes();
        }
        self.reset_history_timeline();
        Ok(())
    }

    fn edit_selected_point_ids(
        &self,
        node: pensieve_application::viewer::SceneNodeId,
    ) -> BTreeSet<pensieve_scene::StablePointId> {
        self.selections
            .get(&node)
            .map(|selection| selection.selected_ids(node))
            .or_else(|| {
                self.editor_document
                    .as_ref()?
                    .document
                    .live()
                    .editor(node.0)
                    .ok()
                    .map(|state| state.selected.clone())
            })
            .unwrap_or_default()
    }

    fn apply_point_modifier_in_edit(&mut self, modifier: Modifier) {
        if self.scene_read_only() {
            self.notice = Some(self.tr("scene.edit_read_only").into());
            return;
        }
        let Some(node) = self.targets.active().or(self.viewer.preview()) else {
            self.notice = Some(self.tr("scene.select_instance_before_edit").into());
            return;
        };
        if self.viewer.target(node).is_err() {
            self.notice = Some(self.tr("scene.select_instance_before_edit").into());
            return;
        }
        if self.editor_document.is_none() {
            match super::StudioDocument::from_viewer(self) {
                Ok(document) => self.editor_document = Some(document),
                Err(error) => {
                    self.error = Some(error);
                    return;
                }
            }
        }
        let selected = self.edit_selected_point_ids(node);
        if selected.is_empty() {
            let key = match modifier {
                Modifier::Hide => "scene.select_points_before_hide",
                Modifier::LogicalDelete => "scene.select_points_before_delete",
                _ => "scene.select_points_before_stack_add",
            };
            self.notice = Some(self.tr(key).into());
            return;
        }
        let result = {
            let Some(document) = self.editor_document.as_mut() else {
                return;
            };
            let Ok(target) = document.document.target(node.0) else {
                self.notice = Some(self.tr("scene.selected_instance_unavailable").into());
                return;
            };
            let max_id = document
                .document
                .live()
                .editor(node.0)
                .ok()
                .and_then(|state| state.modifiers.nodes().iter().map(|node| node.id.0).max());
            let Some(next_id) = max_id.map_or(Some(1), |id| id.checked_add(1)) else {
                self.error = Some(self.tr("scene.modifier_id_exhausted").into());
                return;
            };
            let mut node = ModifierNode::new(ModifierId(next_id), modifier);
            node.scope = ModifierScope::ids(selected.clone());
            document.document.modify_and_select(
                ModifierAdjustment::Add {
                    target,
                    node,
                    merge_key: None,
                },
                selected.clone(),
                BTreeSet::new(),
            )
        };
        if let Err(error) = result {
            self.error = Some(error.to_string());
            return;
        }
        if self.shell.mode == Mode::Clean {
            if let Some(selection) = self.selections.get_mut(&node)
                && selection
                    .clear_selection_for_edit(self.viewer.gpu(), node)
                    .is_err()
            {
                selection.request_clear_selection_for_edit();
            }
        } else {
            self.selections.remove(&node);
        }
        if let Some(document) = &mut self.editor_document {
            document.refresh_history_bytes();
        }
        self.note_history_operation(super::HistoryKind::Editor);
        if let Err(error) = self.refresh_evaluated_instances([node]) {
            self.error = Some(error);
        }
    }

    fn hide_selected_points_in_edit(&mut self) {
        self.apply_point_modifier_in_edit(Modifier::Hide);
    }

    fn logical_delete_selected_points_in_edit(&mut self) {
        self.apply_point_modifier_in_edit(Modifier::LogicalDelete);
    }

    pub(super) fn restore_visibility_modifier_in_edit(
        &mut self,
        node: pensieve_application::viewer::SceneNodeId,
        modifier: ModifierId,
    ) {
        if self.scene_read_only() {
            self.notice = Some(self.tr("scene.edit_read_only").into());
            return;
        }
        let Some(document) = self.editor_document.as_mut() else {
            self.notice = Some(self.tr("scene.selected_instance_unavailable").into());
            return;
        };
        let Ok(target) = document.document.target(node.0) else {
            self.notice = Some(self.tr("scene.selected_instance_unavailable").into());
            return;
        };
        let is_visibility_modifier = document
            .document
            .live()
            .editor(node.0)
            .ok()
            .and_then(|state| {
                state
                    .modifiers
                    .nodes()
                    .iter()
                    .find(|entry| entry.id == modifier)
            })
            .is_some_and(|entry| {
                matches!(entry.modifier, Modifier::Hide | Modifier::LogicalDelete)
            });
        if !is_visibility_modifier {
            return;
        }
        if let Err(error) = document.document.modify(ModifierAdjustment::Remove {
            target,
            modifier,
            merge_key: None,
        }) {
            self.error = Some(error.to_string());
            return;
        }
        document.refresh_history_bytes();
        self.note_history_operation(super::HistoryKind::Editor);
        if let Err(error) = self.refresh_evaluated_instances([node]) {
            self.error = Some(error);
        }
    }

    pub(super) fn commit_modifier_adjustment(
        &mut self,
        node: pensieve_application::viewer::SceneNodeId,
        adjustment: ModifierAdjustment,
    ) {
        if self.scene_read_only() {
            self.notice = Some(self.tr("scene.edit_read_only").into());
            return;
        }
        if self.editor_document.is_none() {
            match super::StudioDocument::from_viewer(self) {
                Ok(document) => self.editor_document = Some(document),
                Err(error) => {
                    self.error = Some(error);
                    return;
                }
            }
        }
        let result = self
            .editor_document
            .as_mut()
            .ok_or("Studio document is unavailable")
            .and_then(|document| {
                document.document.modify(adjustment)?;
                document.refresh_history_bytes();
                Ok(())
            });
        if let Err(error) = result {
            self.error = Some(error.to_string());
            return;
        }
        self.note_history_operation(super::HistoryKind::Editor);
        if let Err(error) = self.refresh_evaluated_instances([node]) {
            self.error = Some(error);
        }
    }

    fn preview_modifier_value(
        &mut self,
        node: pensieve_application::viewer::SceneNodeId,
        modifier: ModifierId,
        value: Modifier,
    ) {
        if self.scene_read_only() {
            return;
        }
        let (sequence, generation, started) = self.next_preview_stamp();
        let Some(document) = self.editor_document.as_ref() else {
            return;
        };
        let Ok(version) = document.document.instance_version(node.0) else {
            return;
        };
        let Ok(points) = document.document.points(version) else {
            return;
        };
        let Ok(mut evaluator) = document
            .document
            .live()
            .editor(node.0)
            .map(|state| state.modifiers.clone())
        else {
            return;
        };
        if evaluator.set_modifier(modifier, value.clone()).is_err() {
            return;
        }
        match evaluator.evaluate(points) {
            Ok(scene) => {
                if sequence != self.preview_sequence || generation != self.preview_generation {
                    self.preview_feedback.stale_rejected =
                        self.preview_feedback.stale_rejected.saturating_add(1);
                    return;
                }
                self.evaluated_instances
                    .insert(node, std::sync::Arc::new(scene));
                self.modifier_preview = Some(super::ModifierPreview {
                    node,
                    modifier,
                    value,
                    sequence,
                    generation,
                });
                self.preview_feedback.record(started);
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    pub(super) fn cancel_modifier_preview(&mut self) {
        let Some(preview) = self.modifier_preview.take() else {
            return;
        };
        if preview.sequence == self.preview_sequence
            && preview.generation == self.preview_generation
        {
            self.invalidate_preview_stamp();
        }
        if let Err(error) = self.refresh_evaluated_instances([preview.node]) {
            self.error = Some(error);
        }
        self.brush.clear_preview_cache();
    }

    fn commit_modifier_preview(&mut self) {
        let Some(preview) = self.modifier_preview.take() else {
            return;
        };
        if preview.sequence == self.preview_sequence
            && preview.generation == self.preview_generation
        {
            self.invalidate_preview_stamp();
        }
        self.commit_modifier_adjustment(
            preview.node,
            ModifierAdjustment::Update {
                target: match self
                    .editor_document
                    .as_ref()
                    .and_then(|document| document.document.target(preview.node.0).ok())
                {
                    Some(target) => target,
                    None => return,
                },
                modifier: preview.modifier,
                value: preview.value,
                merge_key: None,
            },
        );
        self.brush.clear_preview_cache();
    }

    fn modifier_stack_inspector(&mut self, ui: &mut Ui) {
        let Some(node) = self.targets.active().or(self.viewer.preview()) else {
            ui.label(self.tr("scene.select_instance_before_edit"));
            return;
        };
        if self.editor_document.is_none() {
            match super::StudioDocument::from_viewer(self) {
                Ok(document) => self.editor_document = Some(document),
                Err(error) => {
                    self.error = Some(error);
                    return;
                }
            }
        }
        let Some((target, enabled, nodes)) = self.editor_document.as_ref().and_then(|document| {
            let target = document.document.target(node.0).ok()?;
            let state = document.document.live().editor(node.0).ok()?;
            Some((
                target,
                state.modifiers.stack_enabled(),
                state.modifiers.nodes().to_vec(),
            ))
        }) else {
            ui.label(self.tr("scene.selected_instance_unavailable"));
            return;
        };
        let language = self.preferences.language;
        let point_selection_available = self
            .selections
            .get(&node)
            .map(|selection| !selection.selected_ids(node).is_empty())
            .or_else(|| {
                self.editor_document
                    .as_ref()
                    .and_then(|document| document.document.live().editor(node.0).ok())
                    .map(|state| !state.selected.is_empty())
            })
            .unwrap_or(false);
        let mut pending = None;
        let mut restore_requested = None;
        let mut bake_requested = false;
        ui.horizontal_wrapped(|ui| {
            ui.heading(i18n::text("edit.modifiers", language).unwrap());
            if nodes
                .iter()
                .any(|node| matches!(node.modifier, Modifier::Crop(_)))
            {
                let crop_wireframe = ui.add_enabled(
                    !self.scene_read_only(),
                    egui::Checkbox::new(
                        &mut self.crop_wireframe,
                        i18n::text("edit.crop_wireframe", language).unwrap(),
                    ),
                );
                if !crop_wireframe.enabled() {
                    crop_wireframe.on_disabled_hover_text(self.tr("scene.edit_read_only"));
                }
            }
            let read_only = self.scene_read_only();
            let local = ui.add_enabled(
                !read_only,
                Button::selectable(
                    self.gizmo_space == pensieve_viewport::gizmo::GizmoSpace::Local,
                    i18n::text("scene.local_space", language).unwrap(),
                ),
            );
            let world = ui.add_enabled(
                !read_only,
                Button::selectable(
                    self.gizmo_space == pensieve_viewport::gizmo::GizmoSpace::World,
                    i18n::text("scene.world_space", language).unwrap(),
                ),
            );
            if !local.enabled() {
                local
                    .clone()
                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                world
                    .clone()
                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
            }
            if local.clicked() {
                self.gizmo_space = pensieve_viewport::gizmo::GizmoSpace::Local;
            }
            if world.clicked() {
                self.gizmo_space = pensieve_viewport::gizmo::GizmoSpace::World;
            }
        });
        let mut stack_enabled = enabled;
        let response = ui.add_enabled(
            !self.scene_read_only(),
            egui::Checkbox::new(
                &mut stack_enabled,
                i18n::text("edit.modifier_stack_enabled", language).unwrap(),
            ),
        );
        if response.changed() {
            pending = Some(ModifierAdjustment::SetStackEnabled {
                target,
                enabled: stack_enabled,
                merge_key: None,
            });
        }
        if !response.enabled() {
            response.on_disabled_hover_text(self.tr("scene.edit_read_only"));
        }
        for (index, node_state) in nodes.iter().enumerate() {
            let card = ui.group(|ui| {
                ui.horizontal_wrapped(|ui| {
                    let mut node_enabled = node_state.enabled;
                    let checkbox = ui.add_enabled(
                        !self.scene_read_only(),
                        egui::Checkbox::new(&mut node_enabled, format!("#{}", node_state.id.0)),
                    );
                    if checkbox.changed() {
                        pending = Some(ModifierAdjustment::SetEnabled {
                            target,
                            modifier: node_state.id,
                            enabled: node_enabled,
                            merge_key: None,
                        });
                    }
                    if !checkbox.enabled() {
                        checkbox.on_disabled_hover_text(self.tr("scene.edit_read_only"));
                    }
                    let key = match node_state.modifier {
                        Modifier::Transform(_) => "edit.modifier_transform",
                        Modifier::Crop(_) => "edit.modifier_crop",
                        Modifier::Hide => "edit.modifier_hide",
                        Modifier::LogicalDelete => "edit.modifier_delete",
                        Modifier::NoiseRemoval(_) => "edit.modifier_noise",
                        Modifier::ColorCorrection(_) => "edit.modifier_color",
                        Modifier::OpacityAdjustment(_) => "edit.modifier_opacity",
                        _ => "edit.modifier_unknown",
                    };
                    ui.label(i18n::text(key, language).unwrap());
                    if matches!(
                        node_state.modifier,
                        Modifier::Hide | Modifier::LogicalDelete
                    ) {
                        let restore = ui.add_enabled(
                            !self.scene_read_only(),
                            egui::Button::new(
                                i18n::text("edit.modifier_restore_visibility", language).unwrap(),
                            ),
                        );
                        if !restore.enabled() {
                            restore
                                .clone()
                                .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                        }
                        if restore.clicked() {
                            restore_requested = Some(node_state.id);
                        }
                    }
                    let remove = ui.add_enabled(
                        !self.scene_read_only(),
                        egui::Button::new(i18n::text("edit.modifier_remove", language).unwrap()),
                    );
                    if remove.clicked() {
                        pending = Some(ModifierAdjustment::Remove {
                            target,
                            modifier: node_state.id,
                            merge_key: None,
                        });
                    }
                    if !remove.enabled() {
                        remove.on_disabled_hover_text(self.tr("scene.edit_read_only"));
                    }
                    if index > 0 {
                        let up = ui.add_enabled(
                            !self.scene_read_only(),
                            egui::Button::new(i18n::text("edit.modifier_up", language).unwrap()),
                        );
                        if !up.enabled() {
                            up.clone()
                                .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                        }
                        if up.clicked() {
                            pending = Some(ModifierAdjustment::Reorder {
                                target,
                                modifier: node_state.id,
                                index: index - 1,
                                merge_key: None,
                            });
                        }
                    }
                    if index + 1 < nodes.len() {
                        let down = ui.add_enabled(
                            !self.scene_read_only(),
                            egui::Button::new(i18n::text("edit.modifier_down", language).unwrap()),
                        );
                        if !down.enabled() {
                            down.clone()
                                .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                        }
                        if down.clicked() {
                            pending = Some(ModifierAdjustment::Reorder {
                                target,
                                modifier: node_state.id,
                                index: index + 1,
                                merge_key: None,
                            });
                        }
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    let all = ui.add_enabled(
                        !self.scene_read_only(),
                        Button::selectable(
                            node_state.scope == ModifierScope::All,
                            i18n::text("edit.modifier_scope_all", language).unwrap(),
                        ),
                    );
                    let selected = ui.add_enabled(
                        !self.scene_read_only(),
                        Button::selectable(
                            node_state.scope != ModifierScope::All,
                            i18n::text("edit.modifier_scope_selected", language).unwrap(),
                        ),
                    );
                    if !all.enabled() {
                        all.clone()
                            .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                        selected
                            .clone()
                            .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                    }
                    if all.clicked() {
                        pending = Some(ModifierAdjustment::SetScope {
                            target,
                            modifier: node_state.id,
                            scope: ModifierScope::All,
                            merge_key: None,
                        });
                    }
                    if selected.clicked() {
                        let ids = self
                            .selections
                            .get(&node)
                            .map(|selection| selection.selected_ids(node))
                            .or_else(|| {
                                self.editor_document
                                    .as_ref()
                                    .and_then(|document| {
                                        document.document.live().editor(node.0).ok()
                                    })
                                    .map(|state| state.selected.clone())
                            })
                            .unwrap_or_default();
                        let scope = ModifierScope::Ids(ids);
                        pending = Some(ModifierAdjustment::SetScope {
                            target,
                            modifier: node_state.id,
                            scope,
                            merge_key: None,
                        });
                    }
                });
                let mut value = self
                    .modifier_preview
                    .as_ref()
                    .filter(|preview| {
                        preview.node == node
                            && preview.modifier == node_state.id
                            && std::mem::discriminant(&preview.value)
                                == std::mem::discriminant(&node_state.modifier)
                    })
                    .map(|preview| preview.value.clone())
                    .unwrap_or_else(|| node_state.modifier.clone());
                let mut changed = false;
                let mut release = false;
                let disabled = self.scene_read_only();
                match &mut value {
                    Modifier::Transform(transform) => {
                        ui.label(i18n::text("edit.modifier_translation", language).unwrap());
                        for component in &mut transform.translation {
                            let response = ui.add_enabled(
                                !disabled,
                                egui::DragValue::new(component)
                                    .speed(0.01)
                                    .range(-1_000_000.0..=1_000_000.0),
                            );
                            changed |= response.changed();
                            release |= response.drag_stopped() || response.lost_focus();
                            if !response.enabled() {
                                response
                                    .clone()
                                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                            }
                        }
                        ui.label(i18n::text("edit.modifier_rotation", language).unwrap());
                        for component in &mut transform.rotation_xyzw {
                            let response = ui.add_enabled(
                                !disabled,
                                egui::DragValue::new(component)
                                    .speed(0.01)
                                    .range(-1.0..=1.0),
                            );
                            changed |= response.changed();
                            release |= response.drag_stopped() || response.lost_focus();
                            if !response.enabled() {
                                response
                                    .clone()
                                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                            }
                        }
                        ui.label(i18n::text("edit.modifier_scale", language).unwrap());
                        for component in &mut transform.scale {
                            let response = ui.add_enabled(
                                !disabled,
                                egui::DragValue::new(component)
                                    .speed(0.01)
                                    .range(1.0e-6..=1_000_000.0),
                            );
                            changed |= response.changed();
                            release |= response.drag_stopped() || response.lost_focus();
                            if !response.enabled() {
                                response
                                    .clone()
                                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                            }
                        }
                    }
                    Modifier::Crop(volume) => {
                        ui.label(i18n::text("edit.modifier_center", language).unwrap());
                        for component in &mut volume.transform.translation {
                            let response = ui.add_enabled(
                                !disabled,
                                egui::DragValue::new(component)
                                    .speed(0.01)
                                    .range(-1_000_000.0..=1_000_000.0),
                            );
                            changed |= response.changed();
                            release |= response.drag_stopped() || response.lost_focus();
                            if !response.enabled() {
                                response
                                    .clone()
                                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                            }
                        }
                        ui.horizontal_wrapped(|ui| {
                            let box_label = i18n::text("edit.modifier_box", language).unwrap();
                            let sphere_label =
                                i18n::text("edit.modifier_sphere", language).unwrap();
                            let box_button = ui.add_enabled(
                                !disabled,
                                Button::selectable(
                                    matches!(volume.shape, CropShape::Box { .. }),
                                    box_label,
                                ),
                            );
                            let sphere_button = ui.add_enabled(
                                !disabled,
                                Button::selectable(
                                    matches!(volume.shape, CropShape::Sphere { .. }),
                                    sphere_label,
                                ),
                            );
                            if disabled {
                                box_button
                                    .clone()
                                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                                sphere_button
                                    .clone()
                                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                            }
                            if box_button.clicked() {
                                volume.shape = CropShape::Box {
                                    half_extents: [1.; 3],
                                };
                                changed = true;
                                release = true;
                            }
                            if sphere_button.clicked() {
                                volume.shape = CropShape::Sphere { radius: 1. };
                                changed = true;
                                release = true;
                            }
                        });
                        match &mut volume.shape {
                            CropShape::Box { half_extents } => {
                                ui.label(
                                    i18n::text("edit.modifier_half_extents", language).unwrap(),
                                );
                                for component in half_extents {
                                    let response = ui.add_enabled(
                                        !disabled,
                                        egui::DragValue::new(component)
                                            .speed(0.01)
                                            .range(1.0e-6..=1_000_000.0),
                                    );
                                    changed |= response.changed();
                                    release |= response.drag_stopped() || response.lost_focus();
                                    if !response.enabled() {
                                        response.clone().on_disabled_hover_text(
                                            self.tr("scene.edit_read_only"),
                                        );
                                    }
                                }
                            }
                            CropShape::Sphere { radius } => {
                                let response = ui.add_enabled(
                                    !disabled,
                                    egui::DragValue::new(radius)
                                        .speed(0.01)
                                        .range(1.0e-6..=1_000_000.0),
                                );
                                changed |= response.changed();
                                release |= response.drag_stopped() || response.lost_focus();
                                if !response.enabled() {
                                    response
                                        .clone()
                                        .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                                }
                            }
                        }
                        ui.horizontal_wrapped(|ui| {
                            let inside = ui.add_enabled(
                                !disabled,
                                Button::selectable(
                                    volume.keep == CropKeep::KeepInside,
                                    i18n::text("edit.modifier_inside", language).unwrap(),
                                ),
                            );
                            let outside = ui.add_enabled(
                                !disabled,
                                Button::selectable(
                                    volume.keep == CropKeep::KeepOutside,
                                    i18n::text("edit.modifier_outside", language).unwrap(),
                                ),
                            );
                            if disabled {
                                inside
                                    .clone()
                                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                                outside
                                    .clone()
                                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                            }
                            if inside.clicked() {
                                if volume.keep != CropKeep::KeepInside {
                                    volume.keep = volume.keep.complement();
                                }
                                changed = true;
                                release = true;
                            }
                            if outside.clicked() {
                                if volume.keep != CropKeep::KeepOutside {
                                    volume.keep = volume.keep.complement();
                                }
                                changed = true;
                                release = true;
                            }
                        });
                    }
                    Modifier::NoiseRemoval(query) => {
                        ui.label(i18n::text("edit.modifier_radius", language).unwrap());
                        let response = ui.add_enabled(
                            !disabled,
                            egui::DragValue::new(&mut query.radius)
                                .speed(0.01)
                                .range(1.0e-6..=1_000_000.0),
                        );
                        changed |= response.changed();
                        release |= response.drag_stopped() || response.lost_focus();
                        if !response.enabled() {
                            response
                                .clone()
                                .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                        }
                        ui.label(i18n::text("edit.modifier_k", language).unwrap());
                        let response = ui.add_enabled(
                            !disabled,
                            egui::DragValue::new(&mut query.min_neighbors)
                                .speed(1.0)
                                .range(0.0..=u32::MAX as f32),
                        );
                        changed |= response.changed();
                        release |= response.drag_stopped() || response.lost_focus();
                        if !response.enabled() {
                            response
                                .clone()
                                .on_disabled_hover_text(self.tr("scene.edit_read_only"));
                        }
                    }
                    Modifier::ColorCorrection(color) => {
                        let mut ev = color.ev_proxy();
                        let ev_response = modifier_number(
                            ui,
                            i18n::text("edit.modifier_ev", language).unwrap(),
                            &mut ev,
                            pensieve_scene::modifiers::ColorCorrection::EV_MIN
                                ..=pensieve_scene::modifiers::ColorCorrection::EV_MAX,
                            disabled,
                            self.tr("scene.edit_read_only"),
                        );
                        let mut temperature = color.temperature_proxy();
                        let temperature_response = modifier_number(
                            ui,
                            i18n::text("edit.modifier_temperature", language).unwrap(),
                            &mut temperature,
                            -1.0..=1.0,
                            disabled,
                            self.tr("scene.edit_read_only"),
                        );
                        let proxy_changed = ev_response.changed() || temperature_response.changed();
                        let mut proxy_accepted = false;
                        if proxy_changed
                            && !disabled
                            && let Ok(updated) = (*color).with_ev_temperature(ev, temperature)
                        {
                            *color = updated;
                            proxy_accepted = true;
                        }
                        changed |= proxy_accepted;
                        release |= ev_response.drag_stopped()
                            || ev_response.lost_focus()
                            || temperature_response.drag_stopped()
                            || temperature_response.lost_focus();
                        for (key, component, range) in [
                            ("edit.modifier_bias", &mut color.bias, -1.0..=1.0),
                            ("edit.modifier_saturation", &mut color.saturation, 0.0..=8.0),
                            ("edit.modifier_contrast", &mut color.contrast, 0.0..=8.0),
                        ] {
                            let response = modifier_number(
                                ui,
                                i18n::text(key, language).unwrap(),
                                component,
                                range,
                                disabled,
                                self.tr("scene.edit_read_only"),
                            );
                            changed |= response.changed();
                            release |= response.drag_stopped() || response.lost_focus();
                        }
                    }
                    Modifier::OpacityAdjustment(opacity) => {
                        for (key, component, range) in [
                            ("edit.modifier_opacity_scale", &mut opacity.scale, 0.0..=8.0),
                            ("edit.modifier_offset", &mut opacity.offset, -1.0..=1.0),
                        ] {
                            let response = modifier_number(
                                ui,
                                i18n::text(key, language).unwrap(),
                                component,
                                range,
                                disabled,
                                self.tr("scene.edit_read_only"),
                            );
                            changed |= response.changed();
                            release |= response.drag_stopped() || response.lost_focus();
                        }
                    }
                    Modifier::Hide
                    | Modifier::LogicalDelete
                    | Modifier::Translate { .. }
                    | Modifier::Scale { .. } => {}
                }
                if changed && !disabled {
                    if let Modifier::Transform(transform) = &mut value {
                        let norm = transform
                            .rotation_xyzw
                            .iter()
                            .map(|component| f64::from(*component) * f64::from(*component))
                            .sum::<f64>()
                            .sqrt();
                        if norm.is_finite() && norm > f64::EPSILON {
                            for component in &mut transform.rotation_xyzw {
                                *component = (f64::from(*component) / norm) as f32;
                            }
                        }
                    }
                    self.preview_modifier_value(node, node_state.id, value);
                    ui.ctx().request_repaint();
                }
                if release {
                    self.commit_modifier_preview();
                }
            });
            let drag = card.response.interact(Sense::drag());
            if drag.drag_stopped() && !self.scene_read_only() {
                if let Some(pointer) = ui.ctx().pointer_latest_pos() {
                    let target_index = if pointer.y < card.response.rect.center().y {
                        index.saturating_sub(1)
                    } else {
                        (index + 1).min(nodes.len().saturating_sub(1))
                    };
                    pending = Some(ModifierAdjustment::Reorder {
                        target,
                        modifier: node_state.id,
                        index: target_index,
                        merge_key: None,
                    });
                }
            } else if drag.dragged() {
                ui.ctx().request_repaint();
            }
        }
        if nodes.len() >= pensieve_editor::MAX_MODIFIER_NODES {
            ui.label(i18n::text("edit.modifier_limit", language).unwrap());
        }
        ui.horizontal_wrapped(|ui| {
            let bake = ui.add_enabled(
                !self.scene_read_only(),
                egui::Button::new(i18n::text("edit.modifier_bake", language).unwrap()),
            );
            if !bake.enabled() {
                bake.clone()
                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
            }
            if bake.clicked() {
                bake_requested = true;
            }
            for (key, modifier) in [
                (
                    "edit.modifier_transform",
                    Modifier::Transform(Default::default()),
                ),
                (
                    "edit.modifier_crop",
                    Modifier::Crop(
                        pensieve_scene::modifiers::CropVolume::boxed(
                            Default::default(),
                            [1.; 3],
                            pensieve_scene::modifiers::CropKeep::KeepInside,
                        )
                        .expect("default crop volume"),
                    ),
                ),
                ("edit.modifier_hide", Modifier::Hide),
                ("edit.modifier_delete", Modifier::LogicalDelete),
                (
                    "edit.modifier_noise",
                    Modifier::NoiseRemoval(pensieve_editor::OutlierQuery::new(1., 1.)),
                ),
                (
                    "edit.modifier_color",
                    Modifier::ColorCorrection(Default::default()),
                ),
                (
                    "edit.modifier_opacity",
                    Modifier::OpacityAdjustment(Default::default()),
                ),
            ] {
                let requires_point_selection =
                    matches!(&modifier, Modifier::Hide | Modifier::LogicalDelete);
                let add = ui.add_enabled(
                    !self.scene_read_only()
                        && (!requires_point_selection || point_selection_available)
                        && nodes.len() < pensieve_editor::MAX_MODIFIER_NODES,
                    egui::Button::new(i18n::text(key, language).unwrap()),
                );
                let add = if nodes.len() >= pensieve_editor::MAX_MODIFIER_NODES {
                    add.on_disabled_hover_text(
                        i18n::text("edit.modifier_limit_hint", language).unwrap(),
                    )
                } else if requires_point_selection && !point_selection_available {
                    add.on_disabled_hover_text(
                        i18n::text("scene.select_points_before_stack_add", language).unwrap(),
                    )
                } else if !add.enabled() {
                    add.on_disabled_hover_text(self.tr("scene.edit_read_only"))
                } else {
                    add
                };
                if add.clicked() {
                    let id = nodes
                        .iter()
                        .map(|node| node.id.0)
                        .max()
                        .and_then(|id| id.checked_add(1))
                        .unwrap_or(1);
                    let selected = self
                        .selections
                        .get(&node)
                        .map(|selection| selection.selected_ids(node))
                        .or_else(|| {
                            self.editor_document
                                .as_ref()?
                                .document
                                .live()
                                .editor(node.0)
                                .ok()
                                .map(|state| state.selected.clone())
                        })
                        .unwrap_or_default();
                    let mut modifier_node = ModifierNode::new(ModifierId(id), modifier);
                    modifier_node.scope = if requires_point_selection {
                        ModifierScope::ids(selected)
                    } else {
                        ModifierScope::All
                    };
                    pending = Some(ModifierAdjustment::Add {
                        target,
                        node: modifier_node,
                        merge_key: None,
                    });
                }
            }
            let sort = ui.add_enabled(
                !self.scene_read_only(),
                egui::Button::new(i18n::text("edit.modifier_sort", language).unwrap()),
            );
            if !sort.enabled() {
                sort.clone()
                    .on_disabled_hover_text(self.tr("scene.edit_read_only"));
            }
            if sort.clicked() {
                pending = Some(ModifierAdjustment::SortDefault {
                    target,
                    merge_key: None,
                });
            }
        });
        if let Some(modifier) = restore_requested {
            self.restore_visibility_modifier_in_edit(node, modifier);
            ui.ctx().request_repaint();
        }
        if let Some(adjustment) = pending {
            self.commit_modifier_adjustment(node, adjustment);
            ui.ctx().request_repaint();
        }
        if bake_requested {
            self.shell.dialog = Dialog::Bake;
            ui.ctx().request_repaint();
        }
    }

    fn quick_color_button(&mut self, ui: &mut Ui) {
        let Some(node) = self.targets.active().or(self.viewer.preview()) else {
            return;
        };
        if self.editor_document.is_none()
            && let Ok(document) = super::StudioDocument::from_viewer(self)
        {
            self.editor_document = Some(document);
        }
        let Some((target, count)) = self.editor_document.as_ref().and_then(|document| {
            let target = document.document.target(node.0).ok()?;
            let count = document
                .document
                .live()
                .editor(node.0)
                .ok()?
                .modifiers
                .nodes()
                .len();
            Some((target, count))
        }) else {
            return;
        };
        let read_only = self.scene_read_only();
        let quick_color = ui.add_enabled(
            !read_only && count < pensieve_editor::MAX_MODIFIER_NODES,
            egui::Button::new(i18n::text("edit.quick_color", self.preferences.language).unwrap()),
        );
        if count >= pensieve_editor::MAX_MODIFIER_NODES {
            quick_color.clone().on_disabled_hover_text(
                i18n::text("edit.modifier_limit_hint", self.preferences.language).unwrap(),
            );
        } else if !quick_color.enabled() {
            quick_color
                .clone()
                .on_disabled_hover_text(self.tr("scene.edit_read_only"));
        }
        if quick_color.clicked() {
            let id = self
                .editor_document
                .as_ref()
                .and_then(|document| document.document.live().editor(node.0).ok())
                .and_then(|state| {
                    state
                        .modifiers
                        .nodes()
                        .iter()
                        .map(|entry| entry.id.0)
                        .max()
                        .and_then(|id| id.checked_add(1))
                })
                .unwrap_or(1);
            self.commit_modifier_adjustment(
                node,
                ModifierAdjustment::Add {
                    target,
                    node: ModifierNode::new(
                        ModifierId(id),
                        Modifier::ColorCorrection(Default::default()),
                    ),
                    merge_key: None,
                },
            );
            ui.ctx().request_repaint();
        }
    }

    fn document_history_edge(&self, undo: bool) -> Option<usize> {
        let history = &self.editor_document.as_ref()?.document.history();
        if undo {
            let edge = history.cursor.checked_sub(1)?;
            (history.entries.get(edge)?.parent < history.cursor).then_some(edge)
        } else {
            let tip = *history.tips.get(history.branch)?;
            history
                .path(tip)
                .into_iter()
                .find(|edge| history.entries[*edge - 1].parent == history.cursor)
                .map(|edge| edge - 1)
        }
    }

    pub(super) fn open_export(&mut self, scope: Scope) {
        if self.export_active() || !self.export_available() || self.shell.dialog != Dialog::None {
            return;
        }
        self.shell.chrome.layout.overlay = None;
        self.shell.dialog = Dialog::Export;
        let mut session = export::Session::default();
        session.draft.scope = scope;
        self.export = Some(session);
        self.controls.cancel();
        if let Some(dispatch) = &mut self.input {
            dispatch.suspend();
        }
        self.hud.clear();
    }

    pub(super) fn scene_name_at(
        ui: &egui::Ui,
        id: pensieve_application::viewer::SceneNodeId,
        pos: egui::Pos2,
    ) -> bool {
        // Use the actual layout, including indentation, zoom and search highlighting.
        let prefix = format!("#{}  ", id.0);
        let layer = ui.layer_id();
        ui.ctx().graphics(|layers| {
            layers.get(layer).is_some_and(|paint| {
                paint.all_entries().any(|entry| {
                    let egui::Shape::Text(text) = &entry.shape else {
                        return false;
                    };
                    if !text.galley.text().starts_with(&prefix) || !entry.clip_rect.contains(pos) {
                        return false;
                    }
                    let start = text
                        .galley
                        .pos_from_cursor(egui::text::CCursor::new(prefix.len()));
                    text.visual_bounding_rect().contains(pos) && pos.x >= text.pos.x + start.left()
                })
            })
        })
    }

    pub(super) fn populated(&self) -> bool {
        self.viewer.project().is_some_and(|p| p.nodes().len() > 2)
    }

    // The dispatcher owns keyboard scope, repeats, IME and pointer capture.
    // Don't let a panel edge grab or dismiss click start an orbit underneath.
    pub(super) fn guard_docks(&mut self, ctx: &egui::Context, input: &mut egui::RawInput) {
        self.shell.vram.consume_dismissals(&mut input.events);
        if self.shell.diagnostic || self.shell.jobs.covered() || self.input.is_none() {
            return;
        }
        if let Some(rect) = self.shell.center {
            let overlay = self.shell.overlay;
            let mut dismiss = false;
            for event in &input.events {
                if let Event::PointerButton {
                    pos, pressed: true, ..
                } = event
                {
                    if rect.contains(*pos) && !rect.shrink(5.).contains(*pos) {
                        self.input.as_mut().unwrap().suspend();
                    }
                    if rect.contains(*pos) && overlay.is_some_and(|r| !r.contains(*pos)) {
                        dismiss = true;
                    }
                }
            }
            if dismiss {
                self.shell.chrome.layout.overlay = None;
                input
                    .events
                    .retain(|e| !matches!(e, Event::PointerButton { .. }));
            }
        }
        if !ctx.text_edit_focused()
            && !egui::Popup::is_any_open(ctx)
            && self.shell.chrome.layout.overlay.is_some()
            && let Some(i) = input.events.iter().position(|e| {
                matches!(
                    e,
                    Event::Key {
                        key: Key::Escape,
                        pressed: true,
                        ..
                    }
                )
            })
        {
            input.events.remove(i);
            self.shell.chrome.layout.overlay = None;
        }
    }

    pub(super) fn sync_shell(&mut self) {
        let read_only = self.scene_read_only();
        self.scene_bridge.set_read_only(read_only);
        let merge_undo = self.merge_history.can_undo();
        let merge_redo = self.merge_history.can_redo();
        let document_undo = self
            .editor_document
            .as_ref()
            .is_some_and(|document| document.document.can_undo());
        let document_redo = self
            .editor_document
            .as_ref()
            .is_some_and(|document| document.document.can_redo());
        let selection_undo = self.shell.mode == Mode::Clean
            && self
                .selections
                .values()
                .any(|selection| selection.can_undo());
        let selection_redo = self.shell.mode == Mode::Clean
            && self
                .selections
                .values()
                .any(|selection| selection.can_redo());
        let media_undo = !self.media_undo.is_empty();
        let media_redo = !self.media_redo.is_empty();
        let (history_undo, history_redo) = if self.history_timeline.is_empty() {
            (
                self.scene_bridge.undo_len()
                    + usize::from(merge_undo)
                    + usize::from(document_undo)
                    + usize::from(selection_undo)
                    + usize::from(media_undo),
                self.scene_bridge.redo_len()
                    + usize::from(merge_redo)
                    + usize::from(document_redo)
                    + usize::from(selection_redo)
                    + usize::from(media_redo),
            )
        } else {
            (
                self.history_timeline.undo_len(),
                self.history_timeline.redo_len(),
            )
        };
        let can_undo = !read_only && history_undo > 0;
        let can_redo = !read_only && history_redo > 0;
        let can_undo = can_undo
            || (!read_only
                && (self.scene_bridge.undo_len() > 0
                    || merge_undo
                    || document_undo
                    || selection_undo
                    || media_undo));
        let can_redo = can_redo
            || (!read_only
                && (self.scene_bridge.redo_len() > 0
                    || merge_redo
                    || document_redo
                    || selection_redo
                    || media_redo));
        let point_selection = self
            .active
            .or_else(|| self.viewer.preview())
            .and_then(|node| {
                let selection = self.selections.get(&node)?;
                let selected = selection.selected_ids(node);
                let target = self.viewer.target(node).ok()?;
                let host = self.viewer.resolve(target.expected).ok()?;
                let total = host.points();
                let evaluated = self.evaluated_instances.get(&node);
                let total = (0..total.parameters().len())
                    .filter(|&row| {
                        total.masks().get(Mask::Visibility, row) == Ok(true)
                            && evaluated.is_none_or(|scene| scene.is_visible(row))
                    })
                    .count();
                Some((
                    selected.len(),
                    pensieve_ui::commands::PointSet {
                        version: target.expected,
                        total,
                    },
                ))
            });
        let d = self.input.as_mut().unwrap();
        d.context.mode = self.shell.mode;
        d.context.selected_points = point_selection.map_or(0, |(selected, _)| selected);
        d.context.point_set = point_selection.map(|(_, set)| set);
        d.context.isolated = self
            .active
            .or_else(|| self.viewer.preview())
            .and_then(|node| self.selections.get(&node))
            .is_some_and(|selection| selection.isolated());
        d.selecting = self.selecting;
        d.context.brush = self.selection_tool == pensieve_ui::selection::SelectionTool::Brush;
        d.context.selection_escape_passthrough = self
            .active
            .or_else(|| self.viewer.preview())
            .and_then(|node| self.selections.get(&node))
            .is_some_and(|selection| selection.escapes_to_viewport());
        d.zen = self.shell.chrome.focused();
        let tray = self.shell.chrome.layout.tray;
        d.context.timeline = tray.open && tray.tab == Drawer::Timeline;
        d.context.can_undo = can_undo;
        d.context.can_redo = can_redo;
    }

    pub(super) fn dispatch_shell(&mut self) {
        if self.shell.diagnostic {
            return;
        }
        let populated = self.populated();
        let mut commands = Vec::new();
        let mut delete_confirmation = None;
        let mut delete_read_only = false;
        let mut clear_search = false;
        let mut clear_selection = false;
        {
            let d = self.input.as_mut().unwrap();
            for delivery in &mut d.deliveries {
                match &delivery.action {
                    Some(Action::ClearSearch) => clear_search = true,
                    Some(Action::ClearSelection) => clear_selection = true,
                    Some(Action::Disabled(Command::Delete, Disabled::ReadOnly)) => {
                        delete_read_only = true;
                    }
                    Some(Action::Command(intent)) => {
                        if !populated && intent.command == Command::Train {
                            // Phase 1 welcome screen is stricter than TOP-06.
                            delivery.action =
                                Some(Action::Disabled(Command::Train, Disabled::EmptyScene));
                        } else if intent.command == Command::Delete
                            && let Some(frozen) = intent.confirm_all
                        {
                            delete_confirmation = Some(frozen);
                        } else {
                            commands.push(intent.command);
                        }
                    }
                    _ => {}
                }
            }
        }
        if delete_read_only {
            self.notice = Some(self.tr("scene.edit_read_only").into());
        }
        if let Some(frozen) = delete_confirmation {
            self.begin_delete_all_confirmation(frozen);
        }
        for c in commands {
            self.execute_shell(c);
        }
        if clear_search {
            self.shell.clear_filter();
        }
        if clear_selection
            && self.shell.mode == Mode::Clean
            && let Some(node) = self.targets.active().or(self.viewer.preview())
            && let Some(selection) = self.selections.get_mut(&node)
            && let Err(error) = selection.clear_selection(self.viewer.gpu(), node)
        {
            self.error = Some(error.to_string());
        }
        self.sync_shell();
    }

    pub(super) fn restore_document_selections(&mut self) {
        let Some(document) = &self.editor_document else {
            return;
        };
        let ids = self
            .selections
            .keys()
            .filter_map(|node| {
                document.document.live().editor(node.0).ok().map(|state| {
                    let document_version = document.document.instance_version(node.0).ok();
                    let selection_version = self
                        .selections
                        .get(node)
                        .and_then(|selection| selection.source_version());
                    (
                        *node,
                        state.selected.clone(),
                        document_version == selection_version,
                    )
                })
            })
            .collect::<Vec<_>>();
        for (node, ids, current) in ids {
            let Some(selection) = self.selections.get_mut(&node) else {
                continue;
            };
            if !current {
                selection.suspend();
                self.pending_selection_restore.remove(&node);
                continue;
            }
            match selection.restore_ids_if_ready(self.viewer.gpu(), node, &ids) {
                Ok(true) => {
                    self.pending_selection_restore.remove(&node);
                }
                Ok(false) => {
                    self.pending_selection_restore.insert(node);
                }
                Err(error) => {
                    self.pending_selection_restore.remove(&node);
                    self.error = Some(error.to_string());
                }
            }
        }
    }

    // Buttons and the palette invoke the same registry and availability
    // checks as the raw hook. Never accept an empty-scene Train shortcut.
    fn invoke_shell(&mut self, id: &str) {
        self.sync_shell();
        let document = self.has_document();
        let d = self.input.as_mut().unwrap();
        d.sync_scene(&self.viewer, self.selecting, self.shell.busy);
        d.context.project = document;
        d.context.busy |= self.document.saving.is_some();
        if let Some(Action::Command(intent)) = d.invoke(id) {
            if intent.command == Command::Delete
                && let Some(frozen) = intent.confirm_all
            {
                self.begin_delete_all_confirmation(frozen);
            } else {
                self.execute_shell(intent.command);
            }
        }
        self.sync_shell();
    }

    pub(super) fn close_dialog(&mut self) {
        self.shell.dialog = Dialog::None;
        self.shell.pending_delete_all = None;
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_execute_command(&mut self, command: Command) {
        self.execute_shell(command);
        self.sync_shell();
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_active_node(&self) -> Option<pensieve_application::viewer::SceneNodeId> {
        self.targets.active().or(self.viewer.preview())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_selection_snapshot(
        &self,
    ) -> Option<(
        pensieve_application::viewer::SceneNodeId,
        BTreeSet<pensieve_scene::StablePointId>,
        bool,
        bool,
        bool,
    )> {
        let node = self.phase2_active_node()?;
        let selection = self.selections.get(&node)?;
        Some((
            node,
            selection.selected_ids(node),
            selection.isolated(),
            selection.can_undo(),
            selection.can_redo(),
        ))
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_set_opacity_range(&mut self, min: f32, max: f32) {
        if let Some(node) = self.phase2_active_node()
            && let Some(selection) = self.selections.get_mut(&node)
        {
            selection.set_opacity_range(min, max);
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_set_outlier_query(&mut self, radius: f32, neighbors: u32) {
        if let Some(node) = self.phase2_active_node()
            && let Some(selection) = self.selections.get_mut(&node)
        {
            selection.set_outlier_query(radius, neighbors);
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_trigger_special_apply(&mut self) {
        if let Some(node) = self.phase2_active_node()
            && let Some(selection) = self.selections.get_mut(&node)
        {
            selection.trigger_special_apply();
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_apply_opacity(&mut self) {
        if let Some(node) = self.phase2_active_node()
            && let Some(selection) = self.selections.get_mut(&node)
            && let Err(error) = selection.apply_opacity(self.viewer.gpu(), &self.brush, node)
        {
            self.error = Some(error.to_string());
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_preview_ids(&self) -> Option<BTreeSet<pensieve_scene::StablePointId>> {
        let node = self.phase2_active_node()?;
        Some(self.selections.get(&node)?.preview_ids().clone())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_last_record(&self) -> Option<pensieve_ui::selection::ClickRecord> {
        let node = self.phase2_active_node()?;
        self.selections.get(&node)?.last_record().cloned()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_warning(&self) -> Option<&'static str> {
        self.shell.warning
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_restore_selection(
        &mut self,
        ids: BTreeSet<pensieve_scene::StablePointId>,
    ) {
        if let Some(node) = self.phase2_active_node()
            && let Some(selection) = self.selections.get_mut(&node)
            && let Err(error) = selection.restore_ids(self.viewer.gpu(), node, &ids)
        {
            self.error = Some(error.to_string());
        }
    }

    pub(super) fn begin_delete_all_confirmation(
        &mut self,
        frozen: pensieve_ui::commands::PointSet,
    ) {
        self.shell.pending_delete_all = Some(frozen);
        self.shell.dialog = Dialog::ConfirmDeleteAll;
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_begin_stale_delete_confirmation(&mut self) {
        let Some(mut frozen) = self
            .input
            .as_ref()
            .and_then(|input| input.context.point_set)
        else {
            return;
        };
        frozen.total = frozen.total.saturating_add(1);
        self.begin_delete_all_confirmation(frozen);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn phase2_reject_stale_delete_confirmation(&mut self) {
        self.phase2_begin_stale_delete_confirmation();
        self.finish_delete_all_confirmation(true);
    }

    fn finish_delete_all_confirmation(&mut self, confirmed: bool) {
        let Some(frozen) = self.shell.pending_delete_all.take() else {
            self.close_dialog();
            return;
        };
        self.close_dialog();
        if !confirmed {
            return;
        }
        if let Some(dispatch) = &mut self.input {
            dispatch.sync_scene(&self.viewer, self.selecting, self.shell.busy);
        }
        self.sync_shell();
        let valid = self.input.as_ref().and_then(|dispatch| {
            let descriptor = COMMANDS
                .iter()
                .find(|descriptor| descriptor.command == Command::Delete)?;
            descriptor
                .confirm_delete_all(frozen, &dispatch.context)
                .ok()
                .filter(|_| {
                    dispatch.context.selected_points == frozen.total
                        && !dispatch.context.read_only
                        && !dispatch.context.busy
                })
        });
        if valid.is_some() {
            self.execute_shell(Command::Delete);
        } else {
            self.shell.warning = Some("selection.confirm_stale");
        }
    }

    pub(super) fn execute_shell(&mut self, command: Command) {
        use Command::*;
        match command {
            Translate => self.gizmo_tool = super::GizmoTool::Translate,
            Rotate => self.gizmo_tool = super::GizmoTool::Rotate,
            Scale => self.gizmo_tool = super::GizmoTool::Scale,
            _ => {}
        }
        if matches!(command, Edit | Translate | Rotate | Scale) && self.scene_read_only() {
            self.shell.warning = Some("scene.edit_read_only");
            return;
        }
        if matches!(command, Save | SaveAs) {
            if self
                .disabled(if command == Save {
                    Item::Save
                } else {
                    Item::SaveAs
                })
                .is_some()
            {
                return;
            }
            if command == SaveAs || self.document.mounted.is_none() {
                self.shell.dialog = Dialog::SaveAs;
                self.shell.path.clear();
            } else {
                self.begin_save(None, false, super::SaveSource::Manual);
            }
            return;
        }
        if command == Visibility {
            if self.shell.rename.is_some() || self.shell.covered() {
                return;
            }
            let Some(id) = self.targets.active().or(self.viewer.preview()) else {
                return;
            };
            let visible = !self.viewer.eye_visible(id);
            if let Err(error) = self.viewer.set_view_visibility(id, visible) {
                self.error = Some(error.to_string());
            }
            self.sync_shell();
            return;
        }
        if matches!(command, Undo | Redo) {
            self.replace_confirmation = None;
            let forced_history = self.history_kind(command == Undo);
            if forced_history == Some(super::HistoryKind::Media)
                && self.media_history_step(command == Undo)
            {
                self.complete_history_step(command == Undo, super::HistoryKind::Media);
                return;
            }
            if forced_history.is_none() && self.media_history_step(command == Undo) {
                return;
            }
            if forced_history == Some(super::HistoryKind::Media) {
                return;
            }
            if self.scene_read_only() {
                return;
            }
            if forced_history.is_none()
                && self.shell.mode == Mode::Clean
                && let Some(node) = self.targets.active().or(self.viewer.preview())
            {
                let changed = if let Some(selection) = self.selections.get_mut(&node) {
                    if command == Undo {
                        selection.undo_selection(self.viewer.gpu(), node)
                    } else {
                        selection.redo_selection(self.viewer.gpu(), node)
                    }
                } else {
                    Ok(false)
                };
                match changed {
                    Ok(true) => return,
                    Ok(false) => {}
                    Err(error) => {
                        self.error = Some(error.to_string());
                        return;
                    }
                }
            }
            // The editor document is the most recent authoritative stream for
            // point selections and modifiers. Asset graph transactions are the
            // fallback after editor and temporary selection history are empty.
            let asset_edit = self.scene_bridge.asset_history(command == Undo);
            let history_edge = self.document_history_edge(command == Undo);
            let merge_edit = history_edge.is_some_and(|index| {
                matches!(
                    self.editor_document
                        .as_ref()
                        .and_then(|document| document.document.history().entries.get(index))
                        .map(|entry| &entry.change),
                    Some(pensieve_editor::document::Change::Merge(_))
                )
            });
            let replace_edit = history_edge.is_some_and(|index| {
                matches!(
                    self.editor_document
                        .as_ref()
                        .and_then(|document| document.document.history().entries.get(index))
                        .map(|entry| &entry.change),
                    Some(pensieve_editor::document::Change::Scene(change))
                        if matches!(
                            change.operation,
                            pensieve_editor::document::SceneOperation::Replace
                        )
                )
            });
            if forced_history != Some(super::HistoryKind::Scene) && merge_edit {
                let result = if command == Undo {
                    self.merge_history.undo(&mut self.viewer)
                } else {
                    self.merge_history.redo(&mut self.viewer)
                };
                match result {
                    Ok(true) => {
                        let changed = if let Some(document) = &mut self.editor_document {
                            if command == Undo {
                                document.document.undo().map_err(|error| error.to_string())
                            } else {
                                document.document.redo().map_err(|error| error.to_string())
                            }
                        } else {
                            Ok(false)
                        };
                        if let Err(error) = changed {
                            self.error = Some(error);
                            return;
                        }
                        if let Some(document) = &mut self.editor_document {
                            document.refresh_history_bytes();
                        }
                        self.evaluated_instances.clear();
                        self.targets = Default::default();
                        self.targets.adopt_viewer_selection(&self.viewer);
                        self.clear_stale_point_selections();
                        self.restore_document_selections();
                        if let Some(kind) = forced_history {
                            self.complete_history_step(command == Undo, kind);
                        }
                    }
                    Ok(false) => {}
                    Err(error) => self.error = Some(error.to_string()),
                }
                return;
            }
            if forced_history != Some(super::HistoryKind::Editor) && replace_edit {
                let result = if command == Undo {
                    self.scene_bridge.undo(&mut self.viewer)
                } else {
                    self.scene_bridge.redo(&mut self.viewer)
                };
                match result {
                    Ok(true) => {
                        let changed = if let Some(document) = &mut self.editor_document {
                            if command == Undo {
                                document.document.undo().map_err(|error| error.to_string())
                            } else {
                                document.document.redo().map_err(|error| error.to_string())
                            }
                        } else {
                            Ok(false)
                        };
                        if let Err(error) = changed {
                            self.error = Some(error);
                            return;
                        }
                        if let Some(document) = &mut self.editor_document {
                            document.refresh_history_bytes();
                        }
                        self.clear_asset_feedback();
                        self.targets = Default::default();
                        self.targets.adopt_viewer_selection(&self.viewer);
                        self.clear_stale_point_selections();
                        let nodes = self
                            .viewer
                            .rows()
                            .into_iter()
                            .filter_map(|row| {
                                (row.effective
                                    && matches!(
                                        row.node.kind,
                                        pensieve_application::viewer::NodeKind::Instance(_)
                                    ))
                                .then_some(row.id)
                            })
                            .collect::<Vec<_>>();
                        if let Err(error) = self.refresh_evaluated_instances(nodes) {
                            self.error = Some(error);
                        }
                        self.restore_document_selections();
                        if let Some(kind) = forced_history {
                            self.complete_history_step(command == Undo, kind);
                        }
                    }
                    Ok(false) => {}
                    Err(error) if asset_edit => {
                        self.shell.warning = Some(Self::asset_error_key(&error))
                    }
                    Err(error) => self.scene_error(error),
                }
                return;
            }
            let changed = if forced_history != Some(super::HistoryKind::Scene)
                && let Some(document) = &mut self.editor_document
            {
                if command == Undo {
                    document.document.undo().map_err(|error| error.to_string())
                } else {
                    document.document.redo().map_err(|error| error.to_string())
                }
            } else {
                Ok(false)
            };
            match changed {
                Ok(true) => {
                    if let Some(document) = &mut self.editor_document {
                        document.refresh_history_bytes();
                    }
                    let nodes = self
                        .viewer
                        .rows()
                        .into_iter()
                        .filter_map(|row| {
                            (row.effective
                                && matches!(
                                    row.node.kind,
                                    pensieve_application::viewer::NodeKind::Instance(_)
                                ))
                            .then_some(row.id)
                        })
                        .collect::<Vec<_>>();
                    let _ = self.refresh_evaluated_instances(nodes);
                    self.restore_document_selections();
                    if let Some(kind) = forced_history {
                        self.complete_history_step(command == Undo, kind);
                    }
                    return;
                }
                Ok(false) => {}
                Err(error) => {
                    self.error = Some(error);
                    return;
                }
            }
            if forced_history == Some(super::HistoryKind::Editor) {
                return;
            }
            let result = if command == Undo {
                self.scene_bridge.undo(&mut self.viewer)
            } else {
                self.scene_bridge.redo(&mut self.viewer)
            };
            match result {
                Ok(true) => {
                    self.clear_asset_feedback();
                    self.targets = Default::default();
                    self.targets.adopt_viewer_selection(&self.viewer);
                    self.clear_stale_point_selections();
                    let nodes = self
                        .viewer
                        .rows()
                        .into_iter()
                        .filter_map(|row| {
                            (row.effective
                                && matches!(
                                    row.node.kind,
                                    pensieve_application::viewer::NodeKind::Instance(_)
                                ))
                            .then_some(row.id)
                        })
                        .collect::<Vec<_>>();
                    if let Err(error) = self.refresh_evaluated_instances(nodes) {
                        self.error = Some(error);
                    }
                    self.restore_document_selections();
                    if let Some(kind) = forced_history {
                        self.complete_history_step(command == Undo, kind);
                    }
                }
                Ok(false) => {}
                Err(error) if asset_edit => {
                    self.shell.warning = Some(Self::asset_error_key(&error))
                }
                Err(error) => self.scene_error(error),
            }
            return;
        }
        if command == Rename {
            let Some(id) = self.targets.selected().iter().next().copied() else {
                return;
            };
            if self.scene_read_only()
                || matches!(
                    id,
                    pensieve_application::viewer::SCENE_ROOT
                        | pensieve_application::viewer::IMPORTS_ROOT
                )
            {
                return;
            }
            let name = self
                .viewer
                .rows()
                .into_iter()
                .find(|row| row.id == id)
                .map(|row| row.name.to_owned())
                .unwrap_or_default();
            self.shell.begin_rename(id, name);
            return;
        }
        if command == Invert {
            if self.shell.mode == Mode::Clean
                && let Some(node) = self.targets.active().or(self.viewer.preview())
                && let Some(selection) = self.selections.get_mut(&node)
                && let Err(error) = selection.invert_selection(self.viewer.gpu(), node)
            {
                self.error = Some(error.to_string());
            }
            self.sync_shell();
            return;
        }
        if command == Isolate {
            if let Some(node) = self.targets.active().or(self.viewer.preview())
                && let Some(selection) = self.selections.get_mut(&node)
            {
                selection.toggle_isolate();
            }
            self.sync_shell();
            return;
        }
        if command == Hide {
            self.apply_point_modifier_in_edit(Modifier::Hide);
            self.sync_shell();
            return;
        }
        if command == Delete {
            if self.shell.mode == Mode::Edit {
                if self.scene_read_only() {
                    self.notice = Some(self.tr("scene.edit_read_only").into());
                    self.sync_shell();
                    return;
                }
                let selected = self
                    .targets
                    .active()
                    .or(self.viewer.preview())
                    .and_then(|node| {
                        self.selections
                            .get(&node)
                            .map(|selection| selection.selected_ids(node))
                            .or_else(|| {
                                self.editor_document
                                    .as_ref()?
                                    .document
                                    .live()
                                    .editor(node.0)
                                    .ok()
                                    .map(|state| state.selected.clone())
                            })
                    })
                    .unwrap_or_default();
                if selected.is_empty() {
                    self.notice = Some(self.tr("scene.select_points_before_delete").into());
                    self.sync_shell();
                    return;
                }
                self.apply_point_modifier_in_edit(Modifier::LogicalDelete);
                self.sync_shell();
                return;
            }
            if self
                .targets
                .active()
                .or(self.viewer.preview())
                .and_then(|node| self.selections.get(&node).map(|s| s.selected_ids(node)))
                .is_some_and(|ids| !ids.is_empty())
            {
                self.apply_point_modifier_in_edit(Modifier::LogicalDelete);
                self.sync_shell();
                return;
            }
            if self.scene_read_only() {
                return;
            }
            let ids = self.targets.selected().iter().copied().collect::<Vec<_>>();
            if let Err(error) = self.scene_bridge.delete_many(&mut self.viewer, ids) {
                self.scene_error(error);
            } else if self.viewer.selected().is_some() {
                self.note_history_operation(super::HistoryKind::Scene);
                self.targets.adopt_viewer_selection(&self.viewer);
            } else {
                self.note_history_operation(super::HistoryKind::Scene);
                self.targets = Default::default();
            }
            self.sync_shell();
            return;
        }
        if !self.populated() {
            if command == Inspect {
                self.work_panel = None;
            }
            return;
        }
        if let Some(tool) = match command {
            Pick => Some(pensieve_ui::selection::SelectionTool::Click),
            Rectangle => Some(pensieve_ui::selection::SelectionTool::Rectangle),
            Lasso => Some(pensieve_ui::selection::SelectionTool::Lasso),
            Brush => Some(pensieve_ui::selection::SelectionTool::Brush),
            Sphere => Some(pensieve_ui::selection::SelectionTool::Sphere),
            Box => Some(pensieve_ui::selection::SelectionTool::Box),
            Color => Some(pensieve_ui::selection::SelectionTool::Color),
            Opacity => Some(pensieve_ui::selection::SelectionTool::Opacity),
            Outlier => Some(pensieve_ui::selection::SelectionTool::Outlier),
            _ => None,
        } {
            self.selection_tool = tool;
            if let Some(node) = self.active.or_else(|| self.viewer.preview())
                && let Some(selection) = self.selections.get_mut(&node)
            {
                selection.set_tool(tool);
            }
        }
        if command == Xray {
            if let Some(node) = self.active.or_else(|| self.viewer.preview()) {
                if !self.selections.contains_key(&node)
                    && let Some(asset) = self.viewer.request([1, 1]).and_then(|r| r.asset())
                    && let Some(host) = self.assets.get(asset)
                    && let Ok(mut selection) = pensieve_ui::selection::ClickViewport::new(host)
                {
                    selection.set_tool(self.selection_tool);
                    selection.set_locked(self.shell.mode == Mode::Inspect);
                    self.selections.insert(node, selection);
                }
                if let Some(selection) = self.selections.get_mut(&node) {
                    selection.toggle_depth_mode();
                }
            }
            return;
        }
        let next = match command {
            Inspect => Mode::Inspect,
            Clean | Pick | Rectangle | Lasso | Brush | Sphere | Box | Color | Opacity | Outlier => {
                Mode::Clean
            }
            Edit | Translate | Rotate | Scale => Mode::Edit,
            Train => Mode::Train,
            Animate => Mode::Animate,
            _ => {
                match command {
                    Zen => self.shell.chrome.focus(),
                    Timeline => self.shell.chrome.toggle_drawer(Drawer::Timeline),
                    Histogram => self.shell.chrome.toggle_drawer(Drawer::Histogram),
                    Export => self.open_export(Scope::Scene),
                    Palette => self.shell.dialog = Dialog::Commands,
                    Play if self.shell.mode == Mode::Animate => {
                        self.shell.playing = !self.shell.playing
                    }
                    Grid => self.update_overlays(pensieve_ui::hud::Overlays {
                        grid: !self.preferences.overlays.grid,
                        ..self.preferences.overlays
                    }),
                    Centers => self.update_overlays(pensieve_ui::hud::Overlays {
                        centers: !self.preferences.overlays.centers,
                        ..self.preferences.overlays
                    }),
                    Overlays => self.hud.toggle_overlays(),
                    _ => {}
                }
                return;
            }
        };
        // A mode switch only hides the center work panel. Its worker state is
        // retained so training can continue while the shell returns to the
        // normal browse/view surface.
        if self.work_panel.is_some() && next != Mode::Train {
            self.work_panel = None;
        }
        if next == Mode::Train && !Self::synthetic_training_available() {
            self.open_work_panel(super::WorkPanel::Photos);
        }
        if next == self.shell.mode {
            return;
        }
        if self.shell.mode == Mode::Edit && next != Mode::Edit {
            self.editor = None;
            self.modifier_preview = None;
            self.viewport_drag = None;
            self.viewport.suspend();
        }
        self.suspend_selection();
        self.input.as_mut().unwrap().suspend();
        self.shell.playing = false;
        self.selecting = next == Mode::Clean;
        self.shell.mode = next;
        if !self.shell.chrome.focused() {
            let tray = &mut self.shell.chrome.layout.tray;
            match next {
                Mode::Train => {
                    tray.tab = Drawer::Tasks;
                    tray.open = true;
                }
                Mode::Animate => {
                    tray.tab = Drawer::Timeline;
                    tray.open = true;
                }
                _ => tray.open = false,
            }
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn execute_shell_for_test(&mut self, command: Command) {
        self.execute_shell(command);
        self.sync_shell();
    }

    pub(super) fn tr(&self, key: &str) -> &'static str {
        i18n::text(key, self.preferences.language).unwrap()
    }

    fn disabled(&self, item: Item) -> Option<&'static str> {
        use Item::*;
        let empty = !self.has_document();
        let saving = self.document.saving.is_some();
        match item {
            Recent if self.preferences.recent_projects.is_empty() => Some("project.recent_hint"),
            Save if empty => Some("project.missing_save"),
            SaveAs if empty => Some("project.missing_copy"),
            Info if empty => Some("project.missing_info"),
            Save | Import if self.scene_read_only() => Some("project.readonly_hint"),
            Import if self.document.mounted.as_ref().is_some_and(|m| m.external) => {
                Some("project.loaded")
            }
            Export if self.export_active() => Some("export.busy_hint"),
            Export if !self.export_available() => Some("export.load_first"),
            LegacyExport if self.viewer.preview().is_none() && self.result.is_none() => {
                Some("state.empty_scene")
            }
            Info | Scale(_) | Language(_) | Preferences | Reset => None,
            _ if saving => Some("project.busy"),
            _ if self.shell.busy || !self.pending.is_empty() => Some("project.import_busy"),
            _ => None,
        }
    }

    fn clear_document_state(&mut self, close_viewer: bool) -> bool {
        if close_viewer && self.viewer.close_scene().is_err() {
            self.shell.warning = Some("error.generic");
            return false;
        }
        self.asset_panel = Default::default();
        self.clear_asset_feedback();
        self.reimport_picker = None;
        self.queued_reimport = None;
        self.loading_reimport = None;
        self.scene_bridge = super::scene_bridge::SceneBridge::new(&self.viewer);
        self.merge_history = pensieve_application::viewer::MergeHistory::new(&self.viewer);
        self.targets = Default::default();
        self.overwrite = None;
        self.selections.clear();
        self.pending_selection_restore.clear();
        self.editor = None;
        self.modifier_preview = None;
        self.viewport_drag = None;
        self.editor_document = None;
        self.editor_escape = false;
        self.evaluated_instances.clear();
        self.media_undo.clear();
        self.media_redo.clear();
        if let Some(request) = self.media_request.take() {
            let _ = self.dialogs.cancel(&request);
        }
        self.history_timeline.clear();
        self.media_prompt = None;
        self.media_picker = false;
        self.recovery_prompt = None;
        self.busy_prompt = None;
        self.project_picker = None;
        self.dialog_active = false;
        self.load = None;
        self.path = None;
        self.toast = None;
        self.result = None;
        self.document = Default::default();
        self.read_only_override = false;
        self.last_dispatched_read_only = false;
        self.shell.clear_filter();
        self.shell.collapsed_groups.clear();
        self.shell.page = Page::Scene;
        if let Some(d) = &mut self.input {
            d.context.read_only = false;
            d.reset_view();
        }
        if self.input.is_some() {
            self.sync_shell();
        }
        true
    }

    pub(super) fn clear_document(&mut self) -> bool {
        self.clear_document_state(true)
    }

    pub(super) fn open_document(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.shell.open_after_discard = Some(path);
        if self.request_exit(pensieve_ui::exit::ExitIntent::OpenProject, ctx)
            && self.exit_guard.pending().is_none()
        {
            let next = self.shell.open_after_discard.take().expect("open path");
            self.mount_document(next);
        }
    }

    pub(super) fn mount_document(&mut self, path: PathBuf) {
        let requested_path = std::path::absolute(path).unwrap_or_else(|_| PathBuf::from("."));
        // Lock contention is the first-class opening decision. Inspecting
        // recovery candidates before trying the writer would otherwise hide
        // DLG-10 behind DLG-09 while another Studio still owns the project.
        match pensieve_project::Project::open(&requested_path) {
            Err(pensieve_project::ProjectError::Busy) => {
                self.busy_prompt = Some(super::BusyPrompt {
                    path: requested_path,
                });
                return;
            }
            Ok(project) => drop(project),
            Err(_) => {}
        }
        if self.recovery_bypass.take().as_ref() != Some(&requested_path) {
            match pensieve_project::Project::startup(&requested_path) {
                Ok(pensieve_project::save_generation::Startup::ReadOnly(_)) => {
                    self.recovery_prompt = Some(super::RecoveryPrompt {
                        path: requested_path,
                        candidates: Vec::new(),
                        read_only: true,
                    });
                    return;
                }
                Ok(pensieve_project::save_generation::Startup::Fallback(_)) => {
                    let candidates = pensieve_application::save_generation::Recovery::<
                        pensieve_project::Project,
                    >::check(&requested_path)
                    .map(|recovery| {
                        recovery
                            .report()
                            .candidates
                            .iter()
                            .filter(|candidate| candidate.healthy)
                            .cloned()
                            .collect()
                    })
                    .unwrap_or_default();
                    self.recovery_prompt = Some(super::RecoveryPrompt {
                        path: requested_path,
                        candidates,
                        read_only: false,
                    });
                    return;
                }
                Ok(pensieve_project::save_generation::Startup::Ready { .. }) => {
                    if let Ok(recovery) = pensieve_application::save_generation::Recovery::<
                        pensieve_project::Project,
                    >::check(&requested_path)
                    {
                        let current_is_recovery =
                            recovery.report().candidates.iter().any(|candidate| {
                                candidate.current
                                    && candidate.healthy
                                    && candidate.source.is_some_and(|source| {
                                        matches!(
                                            source,
                                            super::SaveSource::Auto | super::SaveSource::Close
                                        )
                                    })
                            });
                        let candidates = recovery
                            .report()
                            .candidates
                            .iter()
                            .filter(|candidate| candidate.healthy)
                            .cloned()
                            .collect::<Vec<_>>();
                        if current_is_recovery && !candidates.is_empty() {
                            self.recovery_prompt = Some(super::RecoveryPrompt {
                                path: requested_path,
                                candidates,
                                read_only: false,
                            });
                            return;
                        }
                    }
                }
                Err(_) => {}
            }
        }
        self.mount_loaded(requested_path);
    }

    fn mount_loaded(&mut self, requested_path: PathBuf) {
        let result = super::Mounted::open(requested_path.clone());
        match result {
            Ok(mounted) => self.finish_mount(mounted),
            Err(pensieve_project::ProjectError::Busy) => {
                self.busy_prompt = Some(super::BusyPrompt {
                    path: requested_path,
                });
            }
            Err(pensieve_project::ProjectError::UnsupportedVersion(1)) => {
                self.recent_relocation = None;
                self.migration_candidate = Some(requested_path);
                self.notice = Some(self.tr("project.migration_required").into());
            }
            Err(_) => {
                self.recent_relocation = None;
                self.shell.warning = Some("project.open_failed");
            }
        }
    }

    pub(super) fn finish_mount(&mut self, mounted: super::Mounted) {
        let workspace = mounted.workspace.is_some();
        let restored = if workspace {
            self.mount_workspace(&mounted)
        } else {
            Ok(None)
        };
        match restored {
            Ok(editor_document) => {
                let cleared = if workspace {
                    self.clear_document_state(false)
                } else {
                    self.clear_document()
                };
                if cleared {
                    let recent_path = mounted.path.clone();
                    let relocation = self.recent_relocation.clone();
                    let missing = mounted
                        .lease
                        .as_ref()
                        .and_then(|lease| lease.missing_media().ok())
                        .map_or(0, |items| items.len());
                    self.document.mounted = Some(mounted);
                    self.editor_document = editor_document;
                    self.reset_history_timeline();
                    let nodes = self
                        .viewer
                        .rows()
                        .into_iter()
                        .filter(|row| {
                            row.effective
                                && matches!(
                                    row.node.kind,
                                    pensieve_application::viewer::NodeKind::Instance(_)
                                )
                        })
                        .map(|row| row.id)
                        .collect::<Vec<_>>();
                    if let Err(error) = self.refresh_evaluated_instances(nodes) {
                        self.recent_relocation = None;
                        self.notice = Some(error);
                        return;
                    }
                    let scene = self.viewer_scene();
                    self.document.saved = Some(scene.clone());
                    self.document.autosave_scene = Some(scene);
                    self.document.autosave_last = Some(Instant::now());
                    if missing > 0 && !self.document.mounted.as_ref().is_some_and(|m| m.reader) {
                        self.media_prompt = Some(super::MediaPrompt { missing });
                    }
                    self.targets.adopt_viewer_selection(&self.viewer);
                    let opened_at = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs();
                    if let Some(old) = relocation {
                        self.preferences
                            .relocate_recent(&old, &recent_path, opened_at);
                        self.recent_relocation = None;
                    } else {
                        self.preferences.record_recent(&recent_path, opened_at);
                    }
                    if let Some(preferences) = &self.preference_file {
                        let _ = self.preferences.save(preferences);
                    }
                } else {
                    self.recent_relocation = None;
                }
            }
            Err(error) => {
                self.recent_relocation = None;
                self.notice = Some(error.to_string());
            }
        }
    }

    fn migrate_legacy_copy(&mut self) {
        let Some(source) = self.migration_candidate.take() else {
            return;
        };
        let stem = source
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or("project");
        let destination = source.with_file_name(format!("{stem}-migrated.pensieve"));
        if destination.exists() {
            self.notice = Some(self.tr("project.migration_exists").into());
            self.migration_candidate = Some(source);
            return;
        }
        let migrated = pensieve_project::Project::restore(&source, &destination)
            .and_then(|mut project| project.migrate().map(|_| ()));
        if migrated.is_err() {
            self.notice = Some(self.tr("project.open_failed").into());
            return;
        }
        self.mount_document(destination);
    }

    pub(super) fn leave(&mut self, item: Item) {
        if item == Item::Open {
            if let Some(path) = self.shell.open_after_discard.take() {
                self.mount_document(path);
            } else {
                self.shell.path.clear();
                self.shell.dialog = Dialog::Open;
            }
        } else if self.clear_document() {
            self.document.untitled = item == Item::New;
        }
    }

    fn activate_top(&mut self, item: Item, ctx: &egui::Context) {
        use Item::*;
        if self.disabled(item).is_some() {
            return;
        }
        match item {
            New | Welcome | Open => {
                self.shell.open_after_discard = None;
                self.recent_relocation = None;
                let intent = match item {
                    New => pensieve_ui::exit::ExitIntent::NewProject,
                    Welcome => pensieve_ui::exit::ExitIntent::Welcome,
                    Open => pensieve_ui::exit::ExitIntent::OpenProject,
                    _ => unreachable!(),
                };
                if self.request_exit(intent, ctx) && self.exit_guard.pending().is_none() {
                    self.leave(item);
                }
            }
            Recent => {
                if let Some(path) = self
                    .preferences
                    .recent_projects
                    .first()
                    .map(|entry| entry.path.clone())
                {
                    if path.exists() {
                        self.open_document(path, ctx);
                    } else {
                        self.shell.warning = Some("project.recent_missing");
                    }
                }
            }
            Save | SaveAs => self.execute_shell(if item == Save {
                Command::Save
            } else {
                Command::SaveAs
            }),
            Info => egui::Popup::open_id(ctx, egui::Id::new("studio.project.info")),
            Import => self.shell.open_import(),
            Export => self.open_export(Scope::Scene),
            LegacyExport => self.shell.dialog = Dialog::LegacyExport,
            Media | Photos => self.open_work_panel(super::WorkPanel::Photos),
            Project => self.project = Some(Default::default()),
            Actions => self.actions = Some(Default::default()),
            Inspect => self.open_work_panel(super::WorkPanel::Inspection),
            Training => self.open_work_panel(super::WorkPanel::Training),
            Edit | Script => self.open_editor(),
            Diagnostics => self.shell.diagnostic = true,
            Language(lang) => self.set_language(ctx, lang),
            Scale(n) => {
                self.preferences.interface_scale = f32::from(n) / 100.;
                ctx.set_zoom_factor(self.preferences.interface_scale);
            }
            Reset => {
                if self.shell.chrome.focused() {
                    self.shell.chrome.focus();
                }
                self.shell.chrome.layout.widths = [None; 2];
                self.shell.chrome.layout.tray.height = None;
            }
            Preferences => self.shell.dialog = Dialog::Preferences,
        }
        ctx.request_repaint();
    }

    fn menu_button(&mut self, ui: &mut Ui, (item, key): Entry, chosen: &mut Option<Item>) {
        let reason = self.disabled(item);
        let (label, current) = match item {
            Item::Language(lang) => (key, lang == self.preferences.language),
            Item::Scale(scale) => (
                key,
                self.preferences.interface_scale == f32::from(scale) / 100.,
            ),
            _ => (self.tr(key), false),
        };
        let shortcut = match item {
            Item::Save => "⌘S",
            Item::SaveAs => "⇧⌘S",
            Item::Open => ".pensieve",
            Item::Export => {
                if cfg!(target_os = "macos") {
                    "⌘E"
                } else {
                    "Ctrl+E"
                }
            }
            _ => "",
        };
        let selected = Some(item) == self.shell.highlight && reason.is_none();
        let mut button = Button::selectable(selected || current, label);
        if selected {
            button = button.fill(theme::MODE_FILL);
        }
        if !shortcut.is_empty() {
            button = button.shortcut_text(shortcut);
        }
        let response = ui.add_enabled(reason.is_none(), button);
        if selected {
            response.scroll_to_me(None);
        }
        if let Some(key) = reason {
            response.on_disabled_hover_text(self.tr(key));
        } else if response.clicked() {
            *chosen = Some(item);
        }
    }

    fn settings(&mut self, ui: &mut Ui, chosen: &mut Option<Item>) {
        for (key, entries) in [("menu.language", LANGUAGES), ("menu.zoom", SCALES)] {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.;
                ui.spacing_mut().button_padding.x = 3.;
                ui.label(self.tr(key));
                for &entry in entries {
                    self.menu_button(ui, entry, chosen);
                }
            });
        }
        for &entry in SETTINGS {
            self.menu_button(ui, entry, chosen);
        }
    }

    fn menu_entry_visible(item: Item) -> bool {
        item != Item::Training || Self::synthetic_training_available()
    }

    fn menu(&mut self, ui: &mut Ui) -> Option<Item> {
        ui.set_width(theme::MENU_WIDTH - 14.);
        ui.spacing_mut().item_spacing.y = 1.;
        ui.spacing_mut().interact_size.y = 18.;
        let enabled: Vec<_> = [
            PROJECT,
            IMPORT,
            LANGUAGES,
            SCALES,
            SETTINGS,
            PREFERENCES,
            DEVELOPER,
        ]
        .into_iter()
        .flatten()
        .filter_map(|&(item, _)| {
            (Self::menu_entry_visible(item) && self.disabled(item).is_none()).then_some(item)
        })
        .collect();
        let mut chosen = None;
        if ui.input(|i| {
            i.pointer.delta() != egui::Vec2::ZERO || i.smooth_scroll_delta != egui::Vec2::ZERO
        }) {
            self.shell.highlight = None;
        }
        for key in [Key::ArrowDown, Key::ArrowUp, Key::Enter] {
            if !ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, key)) {
                continue;
            }
            let pos = enabled
                .iter()
                .position(|i| Some(*i) == self.shell.highlight);
            let n = enabled.len();
            if key == Key::Enter {
                chosen = pos.map(|i| enabled[i]);
            } else {
                let index = if key == Key::ArrowDown {
                    pos.map_or(0, |i| (i + 1) % n)
                } else {
                    pos.unwrap_or(0).checked_sub(1).unwrap_or(n - 1)
                };
                self.shell.highlight = Some(enabled[index]);
            }
        }
        let height = (ui.ctx().content_rect().height() - 60.).max(60.);
        ui.set_max_height(height);
        ScrollArea::vertical().max_height(height).show(ui, |ui| {
            ui.with_layout(egui::Layout::top_down_justified(egui::Align::Min), |ui| {
                for (group, entries) in [
                    ("menu.files", PROJECT),
                    ("menu.import", IMPORT),
                    ("menu.view", PREFERENCES),
                    ("menu.developer", DEVELOPER),
                ] {
                    if group != "menu.files" {
                        ui.separator();
                    }
                    ui.weak(self.tr(group));
                    if group == "menu.view" {
                        self.settings(ui, &mut chosen);
                    }
                    for &entry in entries {
                        if Self::menu_entry_visible(entry.0) {
                            self.menu_button(ui, entry, &mut chosen);
                        }
                    }
                }
            });
        });
        chosen
    }

    fn brand_menu(&mut self, ui: &mut Ui, width: f32) {
        self.shell.popup = None;
        let logo = chrome::brand(ui, width < 650.);
        if logo.clicked() {
            self.shell.highlight = None;
        }
        let popup = egui::Popup::menu(&logo)
            .id(egui::Id::new("studio.main.menu"))
            .width(theme::MENU_WIDTH)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        if let Some(shown) = popup.show(|ui| self.menu(ui)) {
            self.shell.popup = Some((egui::Id::new("studio.main.menu"), shown.response.rect));
            if let Some(item) = shown.inner {
                egui::Popup::close_all(ui.ctx());
                self.activate_top(item, ui.ctx());
            }
        }
        if !self.has_document() {
            return;
        }
        let path = self.project_path().map(|path| {
            path.to_str()
                .map(str::to_owned)
                .unwrap_or_else(|| pensieve_studio::preferences::escaped_path(path))
        });
        let name = self
            .document
            .mounted
            .as_ref()
            .map(|m| m.metadata.name.clone())
            .or_else(|| {
                self.document
                    .source
                    .as_ref()?
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
            })
            .or_else(|| self.viewer.selected_asset().map(|a| a.name.to_owned()))
            .unwrap_or_else(|| self.tr("project.untitled").to_owned());
        let status = self.project_status();
        if status == ProjectStatus::Saving {
            self.document.announced = true;
        }
        let description = path.as_deref().unwrap_or_else(|| self.tr("project.local"));
        let capsule = chrome::project_capsule(
            ui,
            &name,
            status,
            self.preferences.language,
            if width < 740. {
                114.
            } else if width < 1100. {
                154.
            } else {
                206.
            },
        )
        .on_hover_text(description);
        let id = egui::Id::new("studio.project.info");
        let popup = egui::Popup::from_toggle_button_response(&capsule)
            .id(id)
            .width(300.);
        if let Some(shown) = popup.show(|ui| {
            ui.set_width(280.);
            ui.strong(&name);
            ui.colored_label(status.color(), status.label(self.preferences.language));
            if let Some(m) = &self.document.mounted {
                ui.label(
                    i18n::format(
                        "project.generation",
                        self.preferences.language,
                        &[("revision", &m.metadata.revision.to_string())],
                    )
                    .unwrap(),
                );
            }
            ui.add(Label::new(description).wrap());
            if let Some(path) = &path
                && ui.button(self.tr("project.copy_path")).clicked()
            {
                ui.ctx().copy_text(path.clone());
                ui.close();
            }
            if let Some(reason) = self.document.failure {
                ui.colored_label(ProjectStatus::Failed.color(), self.tr(reason));
            }
            if let Some(progress) = self.document.save_progress {
                let key = match progress.phase {
                    super::SavePhase::Staging => "project.save_staging",
                    super::SavePhase::Committing => "project.save_committing",
                    super::SavePhase::Published => "project.save_published",
                };
                let label =
                    if progress.phase == super::SavePhase::Staging && progress.total_units == 0 {
                        self.tr("project.save_staging_indeterminate").to_owned()
                    } else {
                        i18n::format(
                            key,
                            self.preferences.language,
                            &[
                                ("completed", &progress.completed_units.to_string()),
                                ("total", &progress.total_units.to_string()),
                            ],
                        )
                        .unwrap()
                    };
                ui.label(label);
            }
            if self.document.saving.is_some() && ui.button(self.tr("project.cancel_save")).clicked()
            {
                self.cancel_save();
            }
            if self.scene_read_only() {
                ui.label(self.tr("project.readonly_hint"));
            }
            for item in [Item::Save, Item::SaveAs] {
                let disabled = self.disabled(item);
                let response = ui
                    .add_enabled(
                        disabled.is_none(),
                        Button::new(self.tr(if item == Item::Save {
                            "project.save"
                        } else {
                            "project.save_as"
                        })),
                    )
                    .on_disabled_hover_text(disabled.map(|key| self.tr(key)).unwrap_or_default());
                if response.clicked() {
                    self.activate_top(item, ui.ctx());
                    ui.close();
                }
            }
        }) {
            self.shell.popup = Some((id, shown.response.rect));
        }
    }

    fn top(&mut self, ui: &mut Ui, width: f32, telemetry: TelemetryReadout) {
        let compact = width < 960.;
        let loaded = self.populated();
        self.brand_menu(ui, width);
        if loaded || self.has_document() || !self.viewer.versions().is_empty() {
            self.side_toggle(ui, Side::Left, compact);
        } else if ui.button(self.tr("dock.assets")).clicked() {
            self.shell.page = Page::Assets;
            self.shell.chrome.toggle_side(Side::Left, true);
        }
        ui.add_enabled_ui(loaded, |ui| {
            for (i, (mode, icon, label, id)) in MODES.iter().enumerate() {
                let label = if self.preferences.language == Language::En {
                    *label
                } else {
                    self.tr(id)
                };
                let hidden = *mode == Mode::Edit && self.viewer.visible() != Some(true);
                let locked = *mode == Mode::Edit && self.scene_read_only();
                let enabled = !hidden && !locked;
                let response = ui.add_enabled_ui(enabled, |ui| {
                    if tool(
                        ui,
                        *icon,
                        label,
                        compact || (self.has_document() && width < 1100.),
                        self.shell.mode == *mode,
                        &format!("{label} ({})", i + 1),
                        self.tr("menu.load_first"),
                    )
                    .clicked()
                    {
                        self.invoke_shell(id);
                    }
                });
                if !enabled {
                    response.response.on_disabled_hover_text(self.tr(if locked {
                        "scene.edit_read_only"
                    } else {
                        "menu.load_first"
                    }));
                }
            }
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let enabled = self.export_available();
            if !self.export_button(ui) {
                ui.scope(|ui| {
                    let widgets = &mut ui.visuals_mut().widgets;
                    widgets.inactive.weak_bg_fill =
                        if enabled { theme::ACCENT } else { theme::MUTED };
                    widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(37, 99, 235);
                    let button = Button::new(
                        egui::RichText::new(self.tr("export.title")).color(egui::Color32::WHITE),
                    );
                    if ui
                        .add_enabled(enabled, button)
                        .on_disabled_hover_text(self.tr("export.load_first"))
                        .clicked()
                    {
                        self.open_export(Scope::Scene);
                    }
                });
            }
            ui.add_enabled_ui(loaded, |ui| self.side_toggle(ui, Side::Right, compact));
            ui.add_space(4.);
            self.shell
                .vram
                .set_reclaimable_bytes(self.viewer.gpu().reclaimable_bytes());
            self.shell
                .vram
                .show_with_language(ui, telemetry, compact, self.preferences.language);
            if self.shell.vram.take_reclaim_request() {
                let gpu_before = self.viewer.gpu().ledger().snapshot();
                let host_before = self.viewer.gpu().asset_store().cpu_ledger().snapshot();
                let released = self.viewer.gpu().collect_reclaimable();
                let gpu_after = self.viewer.gpu().ledger().snapshot();
                let host_after = self.viewer.gpu().asset_store().cpu_ledger().snapshot();
                self.shell.vram_released_bytes = Some(
                    gpu_before
                        .active
                        .saturating_add(gpu_before.reserved)
                        .saturating_sub(gpu_after.active.saturating_add(gpu_after.reserved))
                        .saturating_add(
                            host_before
                                .active
                                .saturating_add(host_before.reserved)
                                .saturating_sub(
                                    host_after.active.saturating_add(host_after.reserved),
                                ),
                        ),
                );
                self.telemetry.invalidate();
                self.shell.warning = Some(if released > 0 {
                    "top.vram_reclaimed"
                } else {
                    "top.vram_reclaim_none"
                });
                ui.ctx().request_repaint();
            }
            if let Some(request) = self.shell.vram.take_budget_request() {
                self.shell.budget_request = Some(request);
                ui.ctx().request_repaint();
            }
            if self.path.is_some()
                && !self.scene_read_only()
                && !self.shell.busy
                && width >= 1100.
                && ui.button(self.tr("menu.reopen")).clicked()
            {
                self.pending.push_back(self.path.clone().unwrap());
            }
        });
    }

    fn side_toggle(&mut self, ui: &mut Ui, side: Side, compact: bool) {
        let layout = &self.shell.chrome.layout;
        let active = if compact {
            layout.overlay == Some(side)
        } else {
            !layout.collapsed[side as usize]
        };
        let (icon, text) = if side == Side::Left {
            (Icon::LeftPanel, self.tr("menu.navigation"))
        } else {
            (Icon::RightPanel, self.tr("inspector.title"))
        };
        if tool(
            ui,
            icon,
            text,
            true,
            active,
            text,
            self.tr("menu.load_first"),
        )
        .clicked()
        {
            self.shell.chrome.toggle_side(side, compact);
        }
    }

    fn bottom(&mut self, ui: &mut Ui, width: f32) {
        let tray = self.shell.chrome.layout.tray;
        let loaded = self.populated();
        ui.add_enabled_ui(loaded, |ui| {
            for (tab, icon, _) in Drawer::TABS {
                let name = self.tr(match tab {
                    Drawer::Tasks => "menu.tasks",
                    Drawer::Timeline => "drawer.timeline",
                    Drawer::Histogram => "menu.histogram",
                });
                if tool(
                    ui,
                    icon,
                    name,
                    width < 740.,
                    tray.open && tray.tab == tab,
                    name,
                    self.tr("menu.load_first"),
                )
                .clicked()
                {
                    self.shell.chrome.toggle_drawer(tab);
                }
            }
            if tool(
                ui,
                if tray.open { Icon::Down } else { Icon::Up },
                "Toggle",
                true,
                false,
                self.tr("menu.toggle"),
                self.tr("menu.load_first"),
            )
            .clicked()
            {
                self.shell.chrome.toggle_drawer(tray.tab);
            }
        });
        self.shell.jobs.badge(ui, &mut self.shell.chrome, loaded);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_space(4.);
            ui.add_enabled_ui(loaded, |ui| {
                if tool(
                    ui,
                    Icon::Zen,
                    self.tr("menu.focus"),
                    width < 740.,
                    self.shell.chrome.focused(),
                    &format!("{} (Tab)", self.tr("menu.focus")),
                    self.tr("menu.load_first"),
                )
                .clicked()
                {
                    self.invoke_shell("view.zen");
                }
                if tool(
                    ui,
                    Icon::Command,
                    self.tr("menu.commands"),
                    true,
                    false,
                    self.tr("menu.commands"),
                    self.tr("menu.load_first"),
                )
                .clicked()
                {
                    self.shell.dialog = Dialog::Commands;
                }
            });
        });
    }

    fn sidebar(&mut self, ui: &mut Ui, side: Side) {
        if side == Side::Right {
            if self.shell.mode == Mode::Edit {
                self.quick_color_button(ui);
            }
            ScrollArea::vertical().id_salt("properties").show(ui, |ui| {
                pensieve_ui::scene::scene_properties(
                    ui,
                    &self.viewer,
                    self.targets.selected(),
                    self.targets.active(),
                    self.preferences.language,
                );
                ui.separator();
                ui.heading(self.tr(MODES.iter().find(|m| m.0 == self.shell.mode).unwrap().3));
                ui.separator();
                if let Some(id) = self.viewer.preview() {
                    let mut visible = self.viewer.eye_visible(id);
                    if ui
                        .add_enabled(
                            true,
                            egui::Checkbox::new(&mut visible, self.tr("scene.visible")),
                        )
                        .changed()
                        && let Err(error) = self.viewer.set_view_visibility(id, visible)
                    {
                        self.scene_error(super::scene_bridge::SceneBridgeError::Gpu(
                            error.to_string(),
                        ));
                    }
                }
                if self.viewer.all_effectively_hidden()
                    && ui.button(self.tr("scene.restore_all_visibility")).clicked()
                {
                    self.viewer.restore_all_view_visibility();
                }
                if let Some(edit) = pensieve_ui::scene::scene_transform_controls(
                    ui,
                    &self.viewer,
                    self.targets.selected(),
                    self.scene_read_only(),
                    self.preferences.language,
                ) {
                    let ids = if self.targets.selected().is_empty() {
                        self.targets.active().into_iter().collect::<Vec<_>>()
                    } else {
                        self.targets.selected().iter().copied().collect::<Vec<_>>()
                    };
                    let delta = pensieve_scene::modifiers::Transform {
                        translation: edit.translation,
                        rotation_xyzw: edit.rotation_xyzw,
                        scale: edit.scale,
                    };
                    if let Err(error) = self.scene_bridge.transform_many(
                        &mut self.viewer,
                        ids,
                        if edit.world {
                            super::scene_bridge::TransformSpace::World
                        } else {
                            super::scene_bridge::TransformSpace::Local
                        },
                        delta,
                    ) {
                        self.scene_error(error);
                    } else {
                        self.note_history_operation(super::HistoryKind::Scene);
                    }
                }
                if let Some(asset) = self.viewer.selected_asset() {
                    ui.strong(asset.name);
                    if !asset.sources.is_empty() {
                        let sources = asset
                            .sources
                            .iter()
                            .map(|version| {
                                format!(
                                    "#{} v{}.{}",
                                    version.asset.0, version.topology, version.data
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(", ");
                        ui.monospace(
                            i18n::format(
                                "asset.lineage_sources",
                                self.preferences.language,
                                &[("sources", &sources)],
                            )
                            .unwrap(),
                        );
                    }
                    for (key, arg, value) in [
                        ("scene.points", "count", asset.points.to_string()),
                        (
                            "asset.sh",
                            "count",
                            (asset.sh_count.isqrt() - 1).to_string(),
                        ),
                        (
                            "asset.instances",
                            "count",
                            self.viewer
                                .project()
                                .unwrap()
                                .nodes()
                                .values()
                                .filter(|node| {
                                    node.kind == super::NodeKind::Instance(asset.version.asset)
                                })
                                .count()
                                .to_string(),
                        ),
                        ("scene.parameters", "bytes", asset.bytes.to_string()),
                    ] {
                        ui.monospace(
                            i18n::format(key, self.preferences.language, &[(arg, &value)]).unwrap(),
                        );
                    }
                }
                if self.shell.page == Page::Assets
                    && self.viewer.selected_asset().is_none()
                    && let Some(version) = self.asset_panel.browsing()
                    && let Some(asset) = self
                        .viewer
                        .asset_cards()
                        .into_iter()
                        .find(|asset| asset.version == version)
                {
                    ui.strong(asset.name);
                    if !asset.sources.is_empty() {
                        let sources = asset
                            .sources
                            .iter()
                            .map(|version| {
                                format!(
                                    "#{} v{}.{}",
                                    version.asset.0, version.topology, version.data
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(", ");
                        ui.monospace(
                            i18n::format(
                                "asset.lineage_sources",
                                self.preferences.language,
                                &[("sources", &sources)],
                            )
                            .unwrap(),
                        );
                    }
                    for (key, arg, value) in [
                        ("scene.points", "count", asset.points.to_string()),
                        ("asset.sh", "count", asset.sh_degree.to_string()),
                        ("asset.instances", "count", asset.instances.to_string()),
                        ("scene.parameters", "bytes", asset.bytes.to_string()),
                    ] {
                        ui.monospace(
                            i18n::format(key, self.preferences.language, &[(arg, &value)]).unwrap(),
                        );
                    }
                }
                ui.separator();
                match self.shell.mode {
                    Mode::Inspect => {
                        ui.label(self.tr("menu.nav_help"));
                    }
                    Mode::Clean => {
                        if let Some(node) = self.viewer.preview()
                            && self
                                .viewer
                                .request([1, 1])
                                .and_then(|r| r.asset())
                                .is_some()
                            && let Some(tool) = self.selections.get_mut(&node)
                        {
                            tool.set_language(self.preferences.language);
                            tool.controls(ui, node);
                        }
                    }
                    Mode::Edit => {
                        let selected_count = self
                            .targets
                            .active()
                            .or(self.viewer.preview())
                            .and_then(|node| {
                                self.selections
                                    .get(&node)
                                    .map(|selection| selection.selected_ids(node).len())
                                    .or_else(|| {
                                        self.editor_document
                                            .as_ref()?
                                            .document
                                            .live()
                                            .editor(node.0)
                                            .ok()
                                            .map(|state| state.selected.len())
                                    })
                            })
                            .unwrap_or_default();
                        let hide_enabled = selected_count > 0 && !self.scene_read_only();
                        ui.horizontal(|ui| {
                            let hide = ui.add_enabled(
                                hide_enabled,
                                egui::Button::new(self.tr("scene.hide_selected_points")),
                            );
                            let hide_reason = if self.scene_read_only() {
                                self.tr("scene.edit_read_only")
                            } else if selected_count == 0 {
                                self.tr("scene.select_points_before_hide")
                            } else {
                                ""
                            };
                            let delete_reason = if self.scene_read_only() {
                                self.tr("scene.edit_read_only")
                            } else if selected_count == 0 {
                                self.tr("scene.select_points_before_delete")
                            } else {
                                ""
                            };
                            if !hide.enabled() && !hide_reason.is_empty() {
                                hide.clone().on_disabled_hover_text(hide_reason);
                            }
                            if hide.clicked() {
                                self.hide_selected_points_in_edit();
                                ui.ctx().request_repaint();
                            }
                            let delete = ui.add_enabled(
                                hide_enabled,
                                egui::Button::new(self.tr("edit.modifier_delete")),
                            );
                            if !delete.enabled() && !delete_reason.is_empty() {
                                delete.clone().on_disabled_hover_text(delete_reason);
                            }
                            if delete.clicked() {
                                self.logical_delete_selected_points_in_edit();
                                ui.ctx().request_repaint();
                            }
                        });
                        self.modifier_stack_inspector(ui);
                        ui.separator();
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(
                                    !self.scene_read_only(),
                                    egui::Button::new(self.tr("dock.edit_run")),
                                )
                                .on_disabled_hover_text(self.tr("scene.edit_read_only"))
                                .clicked()
                            {
                                self.open_editor();
                            }
                            if ui
                                .add_enabled(
                                    !self.scene_read_only(),
                                    egui::Button::new(self.tr("modifier.retrain")),
                                )
                                .on_disabled_hover_text(self.tr("scene.edit_read_only"))
                                .clicked()
                            {
                                self.open_retrain_editor();
                            }
                        });
                    }
                    Mode::Train => {
                        let response = ui.add_enabled_ui(!self.shell.busy, |ui| {
                            if ui.button(self.tr("menu.photos")).clicked() {
                                self.open_work_panel(super::WorkPanel::Photos);
                            }
                            if Self::synthetic_training_available()
                                && ui.button(self.tr("menu.training")).clicked()
                            {
                                self.open_work_panel(super::WorkPanel::Training);
                            }
                        });
                        if self.shell.busy {
                            response
                                .response
                                .on_disabled_hover_text(self.tr("menu.busy"));
                        }
                    }
                    Mode::Animate => {
                        if ui.button(self.tr("drawer.timeline")).clicked() {
                            self.shell.chrome.toggle_drawer(Drawer::Timeline);
                        }
                    }
                }
            });
            return;
        }
        self.shell.scene_rect = Some(ui.max_rect());
        let language = self.preferences.language;
        self.shell.submit_filter_if_ready(ui.ctx());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.;
            let tab_width = (ui.available_width() / 3.).max(1.);
            let tabs = [
                (Page::Scene, "dock.scene"),
                (Page::Assets, "dock.assets"),
                (Page::History, "dock.history"),
            ];
            for (page, key) in tabs {
                let label = pensieve_ui::i18n::text(key, language).unwrap_or(key);
                let (id, rect) = ui.allocate_space(vec2(tab_width, 30.));
                let response = ui.interact(rect, id, Sense::click());
                if response.clicked() {
                    self.shell.page = page;
                }
                let active = self.shell.page == page;
                ui.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    label,
                    egui::TextStyle::Button.resolve(ui.style()),
                    if active {
                        theme::PRIMARY
                    } else if response.hovered() {
                        egui::Color32::from_rgb(190, 196, 207)
                    } else {
                        theme::SECONDARY
                    },
                );
                if active {
                    ui.painter().rect_filled(
                        Rect::from_min_max(
                            egui::pos2(rect.left(), rect.bottom() - 2.),
                            egui::pos2(rect.right(), rect.bottom()),
                        ),
                        0.,
                        theme::ACCENT,
                    );
                }
            }
        });
        ui.separator();
        ui.horizontal(|ui| {
            let clear_width =
                if self.shell.pending_filter.is_empty() && self.shell.filter.is_empty() {
                    0.
                } else {
                    28.
                };
            let edit_width = (ui.available_width() - clear_width - 4.).max(40.);
            let response = ui.add_sized(
                vec2(edit_width, theme::CONTROL_HEIGHT),
                TextEdit::singleline(&mut self.shell.pending_filter)
                    .id(egui::Id::new("studio.filter"))
                    .hint_text(
                        pensieve_ui::i18n::text("dock.search_placeholder", language).unwrap(),
                    ),
            );
            if response.changed() {
                self.shell.filter_changed(ui.ctx());
            }
            if response.has_focus() {
                ui.painter().rect_stroke(
                    response.rect,
                    theme::CONTROL_RADIUS,
                    egui::Stroke::new(2., theme::FOCUS),
                    egui::StrokeKind::Inside,
                );
            }
            if clear_width > 0.
                && ui
                    .add_sized(
                        vec2(clear_width, theme::CONTROL_HEIGHT),
                        Button::new("×").sense(Sense::click()),
                    )
                    .on_hover_text(pensieve_ui::i18n::text("dock.clear_search", language).unwrap())
                    .clicked()
            {
                self.shell.clear_filter();
                ui.ctx().request_repaint();
            }
        });
        let visible_filter = self.shell.filter.clone();
        ScrollArea::vertical()
            .id_salt(self.shell.page as u8)
            .show(ui, |ui| match self.shell.page {
                Page::Scene => {
                    let read_only = self.scene_read_only();
                    if !visible_filter.trim().is_empty()
                        && !self
                            .viewer
                            .rows()
                            .iter()
                            .any(|row| pensieve_ui::search::matches(&visible_filter, row.name))
                    {
                        self.search_empty(ui, language, &visible_filter);
                        return;
                    }
                    // A suspended inline editor must not reclaim keyboard
                    // focus from the wizard or commit on the next blur.
                    let export_active = self.export_active();
                    let mut inactive = None;
                    let rename = if self.export.is_some() || self.overwrite.is_some() {
                        &mut inactive
                    } else {
                        &mut self.shell.rename
                    };
                    match pensieve_ui::scene::scene_tree(
                        ui,
                        &mut self.viewer,
                        self.targets.selected(),
                        read_only,
                        export_active,
                        language,
                        &visible_filter,
                        &self.shell.collapsed_groups,
                        rename,
                    ) {
                        Ok(actions) => self.apply_scene_actions(ui, actions),
                        Err(error) => self.error = Some(error),
                    }
                }
                Page::Assets => {
                    let blocked = self.asset_blocked();
                    let target = self.asset_target();
                    let session = self.viewer.asset_cards();
                    let cards = if let Some(mounted) =
                        self.document.mounted.as_mut().filter(|m| m.external)
                    {
                        if mounted.catalog.is_none()
                            && let Some(source) = &mounted.lease
                        {
                            mounted.catalog = Some(super::Mounted::disk_cards(source));
                        }
                        match &mounted.catalog {
                            Some(Ok(cards)) => cards,
                            Some(Err(_)) => {
                                ui.weak(self.tr("asset.catalog_failed"));
                                return;
                            }
                            None => {
                                ui.spinner();
                                return;
                            }
                        }
                    } else {
                        &session
                    };
                    let (found, action) = self.asset_panel.library(
                        ui,
                        cards,
                        language,
                        &visible_filter,
                        target,
                        blocked,
                    );
                    if !found {
                        self.search_empty(ui, language, &visible_filter);
                    }
                    if let Some(action) = action {
                        self.asset_action(action, ui.ctx());
                    }
                }
                Page::History => {
                    let mut found = false;
                    if self
                        .editor
                        .as_ref()
                        .is_some_and(pensieve_studio::editor::Workspace::waiting_gpu)
                    {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(self.tr("editor.waiting_gpu"));
                        });
                    }
                    let (mut cursor, branch, mut length, bytes, mut undo, mut redo) = self
                        .editor_document
                        .as_ref()
                        .map(|document| {
                            let history = document.document.history();
                            let tip = history
                                .tips
                                .get(history.branch)
                                .copied()
                                .unwrap_or(history.cursor);
                            let path = history.path(tip);
                            let cursor_position = if history.cursor == 0 {
                                0
                            } else {
                                path.iter()
                                    .position(|&version| version == history.cursor)
                                    .map_or(0, |position| position + 1)
                            };
                            (
                                history.cursor,
                                history.branch,
                                path.len() + 1,
                                document.history_bytes(),
                                cursor_position,
                                path.len().saturating_sub(cursor_position),
                            )
                        })
                        .unwrap_or_else(|| {
                            (
                                self.scene_bridge.cursor(),
                                0,
                                self.scene_bridge.cursor() + self.scene_bridge.redo_len(),
                                self.scene_bridge.history_bytes(),
                                self.scene_bridge.cursor(),
                                self.scene_bridge.redo_len(),
                            )
                        });
                    if !self.history_timeline.is_empty() {
                        undo = self.history_timeline.undo_len();
                        redo = self.history_timeline.redo_len();
                        cursor = undo;
                        length = undo + redo;
                    }
                    ui.horizontal(|ui| {
                        ui.strong(
                            i18n::format(
                                "dock.history_summary",
                                language,
                                &[
                                    ("undo", &undo.to_string()),
                                    ("cursor", &cursor.to_string()),
                                    ("branch", &branch.to_string()),
                                    ("bytes", &bytes.to_string()),
                                    ("records", &length.to_string()),
                                    ("redo", &redo.to_string()),
                                ],
                            )
                            .unwrap(),
                        );
                    });
                    ui.horizontal(|ui| {
                        let undo_button = ui.add_enabled(
                            !self.scene_read_only() && undo > 0,
                            Button::new(self.tr("edit.undo")),
                        );
                        if undo_button.clicked() {
                            self.execute_shell(Command::Undo);
                        }
                        if !undo_button.enabled() {
                            undo_button
                                .on_disabled_hover_text(self.tr("dock.history_undo_disabled"));
                        }
                        let redo_button = ui.add_enabled(
                            !self.scene_read_only() && redo > 0,
                            Button::new(self.tr("edit.redo")),
                        );
                        if redo_button.clicked() {
                            self.execute_shell(Command::Redo);
                        }
                        if !redo_button.enabled() {
                            redo_button
                                .on_disabled_hover_text(self.tr("dock.history_redo_disabled"));
                        }
                    });
                    if let Some(history_snapshot) = self
                        .editor_document
                        .as_ref()
                        .map(|document| document.document.history().clone())
                    {
                        let cached_entry_bytes = self
                            .editor_document
                            .as_ref()
                            .map(|document| document.history_entry_bytes.clone())
                            .unwrap_or_default();
                        let branch_count = history_snapshot.tips.len();
                        if branch_count > 1 {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(self.tr("dock.history_branch"));
                                for candidate in 0..branch_count {
                                    let selected = branch == candidate;
                                    let response = ui.add_enabled(
                                        !self.scene_read_only(),
                                        Button::selectable(
                                            selected,
                                            i18n::format(
                                                "dock.history_branch_value",
                                                language,
                                                &[("branch", &candidate.to_string())],
                                            )
                                            .unwrap(),
                                        ),
                                    );
                                    if response.clicked() && !self.scene_read_only() {
                                        let tip = history_snapshot
                                            .tips
                                            .get(candidate)
                                            .copied()
                                            .unwrap_or_default();
                                        if let Err(error) =
                                            self.checkout_document_history(candidate, tip)
                                        {
                                            self.error = Some(error);
                                        }
                                    }
                                    if self.scene_read_only() {
                                        response.on_disabled_hover_text(
                                            self.tr("dock.history_read_only"),
                                        );
                                    }
                                }
                            });
                        }
                        let tip = history_snapshot
                            .tips
                            .get(branch)
                            .copied()
                            .unwrap_or_default();
                        let path = history_snapshot.path(tip);
                        let mut records = vec![(0, 0)];
                        records.extend(path.iter().copied().map(|version| {
                            (
                                version,
                                cached_entry_bytes
                                    .get(&version)
                                    .copied()
                                    .unwrap_or_default(),
                            )
                        }));
                        ui.label(self.tr("dock.document_history"));
                        for (version, payload_bytes) in records {
                            let selected = cursor == version;
                            let label = if version == 0 {
                                self.tr("edit.history_initial").to_owned()
                            } else {
                                i18n::format(
                                    "dock.history_record",
                                    language,
                                    &[
                                        ("version", &version.to_string()),
                                        ("bytes", &payload_bytes.to_string()),
                                    ],
                                )
                                .unwrap()
                            };
                            let response = ui.add_enabled(
                                !self.scene_read_only(),
                                Button::selectable(selected, label),
                            );
                            if response.clicked()
                                && !self.scene_read_only()
                                && let Err(error) = self.checkout_document_history(branch, version)
                            {
                                self.error = Some(error);
                            }
                            if self.scene_read_only() {
                                response.on_disabled_hover_text(self.tr("dock.history_read_only"));
                            }
                        }
                    }
                    if self.scene_read_only() {
                        ui.label(self.tr("dock.history_read_only"));
                    }
                    if let Some(report) = self.project.as_ref().and_then(|project| project.report())
                    {
                        for candidate in &report.candidates {
                            let name = candidate.name.as_deref().unwrap_or_else(|| {
                                pensieve_ui::i18n::text("dock.history", language).unwrap()
                            });
                            if visible_filter.trim().is_empty()
                                || pensieve_ui::search::matches(&visible_filter, name)
                            {
                                found = true;
                                let prefix = format!("#{}  ", candidate.generation);
                                ui.add(Label::new(prefixed_highlighted_job(
                                    ui,
                                    &prefix,
                                    name,
                                    &visible_filter,
                                    theme::PRIMARY,
                                )));
                            }
                        }
                    }
                    if !found {
                        if visible_filter.trim().is_empty() {
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    pensieve_ui::i18n::text("dock.history_empty", language)
                                        .unwrap(),
                                );
                            });
                        } else {
                            self.search_empty(ui, language, &visible_filter);
                            return;
                        }
                    }
                    if ui
                        .button(pensieve_ui::i18n::text("dock.project_history", language).unwrap())
                        .clicked()
                    {
                        self.project = Some(Default::default());
                    }
                    if ui
                        .button(pensieve_ui::i18n::text("dock.edit_run", language).unwrap())
                        .clicked()
                    {
                        self.open_editor();
                    }
                }
            });
    }

    fn search_empty(&mut self, ui: &mut Ui, language: pensieve_ui::i18n::Language, query: &str) {
        let text =
            pensieve_ui::i18n::format("dock.search_empty", language, &[("query", query)]).unwrap();
        ui.add_space(24.);
        ui.vertical_centered(|ui| {
            ui.add(Label::new(text));
            if ui
                .button(pensieve_ui::i18n::text("dock.clear_search", language).unwrap())
                .clicked()
            {
                self.shell.clear_filter();
                ui.ctx().request_repaint();
            }
        });
    }

    fn tray(&mut self, ui: &mut Ui, tab: Drawer) {
        ScrollArea::vertical().show(ui, |ui| match tab {
            Drawer::Tasks => {
                self.job_cards(ui);
                if photos::summary(ui, self) {
                    self.result = None;
                }
            }
            Drawer::Timeline => {
                ui.heading(self.tr("drawer.timeline"));
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            self.shell.mode == Mode::Animate,
                            Button::new(self.tr(if self.shell.playing {
                                "menu.pause"
                            } else {
                                "menu.play"
                            })),
                        )
                        .on_disabled_hover_text(self.tr("menu.load_first"))
                        .clicked()
                    {
                        self.invoke_shell("timeline.play");
                    }
                    ui.monospace(
                        i18n::format(
                            "menu.frame",
                            self.preferences.language,
                            &[("frame", &(self.shell.playhead as u64).to_string())],
                        )
                        .unwrap(),
                    );
                });
            }
            Drawer::Histogram => {
                ui.heading(self.tr("menu.histogram"));
                if let Some(asset) = self.viewer.selected_asset() {
                    ui.monospace(
                        i18n::format(
                            "scene.points",
                            self.preferences.language,
                            &[("count", &asset.points.to_string())],
                        )
                        .unwrap(),
                    );
                }
                ui.weak(self.tr("menu.no_distribution"));
            }
        });
    }

    pub(super) fn export_modal(&mut self, ctx: &egui::Context) {
        pensieve_ui::scene::cancel_drag(ctx);
        let scope = self.export_scope();
        let language = self.preferences.language;
        let session = self.export.as_mut().expect("open export session");
        let response = egui::Modal::new(egui::Id::new("studio.export")).show(ctx, |ui| {
            if session.picking {
                ui.disable();
            }
            if let Some(key) = session.warning {
                ui.colored_label(theme::WARNING, i18n::text(key, language).unwrap());
            }
            wizard::wizard(
                ui,
                language,
                &mut session.draft,
                scope.sources,
                export::inspect,
            )
        });
        if response.inner == Some(wizard::Action::Browse) {
            session.browse = true;
        }
        if response.should_close()
            || matches!(
                response.inner,
                Some(wizard::Action::Confirm | wizard::Action::Cancel)
            )
        {
            let draft = self.export.take().unwrap().draft;
            self.close_dialog();
            if response.inner == Some(wizard::Action::Confirm) {
                match self.capture_export(&scope, &draft) {
                    Ok((version, source)) => {
                        match DestinationIdentity::capture(std::path::Path::new(&draft.path)) {
                            Ok(DestinationIdentity::Missing) => {
                                self.start_export_source(version, draft, source, None, ctx)
                            }
                            Ok(identity) => {
                                self.overwrite = Some(super::PendingExport {
                                    version,
                                    draft,
                                    source,
                                    identity,
                                });
                                ctx.request_repaint();
                            }
                            Err(error) => {
                                self.notice = Some(match error {
                                    Failure::TargetSymlink => {
                                        self.tr("export.target_symlink").into()
                                    }
                                    _ => self.tr("export.unavailable").into(),
                                });
                            }
                        }
                    }
                    Err(error) => {
                        self.notice = Some(match error {
                            Failure::Empty => self.tr("export.empty_output").into(),
                            Failure::TargetSymlink => self.tr("export.target_symlink").into(),
                            _ => self.tr("export.unavailable").into(),
                        });
                    }
                }
            }
            ctx.memory_mut(|memory| {
                if let Some(id) = memory.focused() {
                    memory.surrender_focus(id);
                }
            });
            // Rebuild the uncovered viewport in this frame so that egui's
            // previous modal layer cannot swallow the next navigation press.
            ctx.request_discard("export wizard closed");
        }
    }

    pub(super) fn overwrite_modal(&mut self, ctx: &egui::Context) {
        let language = self.preferences.language;
        let Some(pending) = self.overwrite.as_ref() else {
            return;
        };
        let mut action = None;
        let response = egui::Modal::new(egui::Id::new("studio.export.overwrite")).show(ctx, |ui| {
            ui.set_max_width(520.);
            ui.heading(self.tr("export.overwrite_title"));
            ui.label(self.tr("export.exists"));
            ui.label(
                pensieve_ui::i18n::format(
                    "export.overwrite_detail",
                    language,
                    &[("identity", &pending.identity.summary())],
                )
                .unwrap(),
            );
            ui.label(&pending.draft.path);
            ui.horizontal(|ui| {
                if ui.button(self.tr("export.copy_details")).clicked() {
                    let details = serde_json::json!({
                        "source": "export",
                        "version": pending.version,
                        "format": match pending.draft.format {
                            wizard::Format::Ply => "binary PLY",
                            wizard::Format::SogV2 => "SOG v2",
                            wizard::Format::SogV3 => "SOG v3",
                        },
                        "path": pending.draft.path,
                        "reason": "export.exists",
                    });
                    ctx.copy_text(details.to_string());
                }
            });
            ui.horizontal(|ui| {
                if ui.button(self.tr("export.overwrite_confirm")).clicked() {
                    action = Some(true);
                    ui.close();
                }
                if ui.button(self.tr("export.overwrite_cancel")).clicked() {
                    action = Some(false);
                    ui.close();
                }
                if ui.button(self.tr("action.close")).clicked() {
                    action = Some(false);
                    ui.close();
                }
            });
        });
        if response.should_close() {
            if action == Some(true) {
                if let Some(pending) = self.overwrite.take() {
                    self.start_export_source(
                        pending.version,
                        pending.draft,
                        pending.source,
                        Some(pending.identity),
                        ctx,
                    );
                }
            } else {
                self.overwrite = None;
            }
            ctx.memory_mut(|memory| {
                if let Some(id) = memory.focused() {
                    memory.surrender_focus(id);
                }
            });
            // The overwrite confirmation is a separate modal layer from the
            // export wizard. Discard its old layer before the next frame so
            // navigation can receive input immediately after the decision.
            ctx.request_discard("export overwrite closed");
        }
    }

    fn dialogs(&mut self, ui: &Ui, frame: &eframe::Frame) {
        if self.migration_candidate.is_some() {
            let response =
                egui::Modal::new(egui::Id::new("studio.project.migration")).show(ui.ctx(), |ui| {
                    ui.set_max_width(460.);
                    ui.heading(self.tr("project.migration_required"));
                    ui.label(self.tr("project.migration_destination"));
                    ui.horizontal(|ui| {
                        if ui.button(self.tr("project.migration_copy")).clicked() {
                            self.migrate_legacy_copy();
                            ui.close();
                        }
                        if ui.button(self.tr("exit.cancel")).clicked() {
                            self.migration_candidate = None;
                            ui.close();
                        }
                    });
                });
            if response.should_close() {
                self.migration_candidate = None;
            }
            return;
        }
        if let Some(destination) = self.save_as_confirmation.clone() {
            let response =
                egui::Modal::new(egui::Id::new("studio.project.overwrite")).show(ui.ctx(), |ui| {
                    ui.set_max_width(460.);
                    ui.heading(self.tr("project.overwrite_title"));
                    ui.label(self.tr("project.overwrite_body"));
                    ui.label(destination.to_string_lossy());
                    ui.horizontal(|ui| {
                        if ui.button(self.tr("project.overwrite_confirm")).clicked() {
                            self.save_as_confirmation = None;
                            let same = self
                                .project_path()
                                .is_some_and(|current| current == destination.as_path());
                            if same {
                                self.begin_save(None, false, super::SaveSource::Manual);
                            } else {
                                self.begin_save(
                                    Some(destination.clone()),
                                    false,
                                    super::SaveSource::Manual,
                                );
                            }
                            ui.close();
                        }
                        if ui.button(self.tr("exit.cancel")).clicked() {
                            self.save_as_confirmation = None;
                            ui.close();
                        }
                    });
                });
            if response.should_close() {
                self.save_as_confirmation = None;
            }
            return;
        }
        if ui.input(|input| input.key_pressed(Key::Escape)) {
            let dismissed = if self.overwrite.take().is_some() {
                true
            } else if self.export.take().is_some() || self.shell.dialog != Dialog::None {
                self.close_dialog();
                true
            } else {
                false
            };
            if dismissed {
                ui.ctx().memory_mut(|memory| {
                    if let Some(id) = memory.focused() {
                        memory.surrender_focus(id);
                    }
                });
                ui.ctx().request_discard("studio modal dismissed");
                return;
            }
        }
        if self.overwrite.is_some() {
            self.overwrite_modal(ui.ctx());
            return;
        }
        let dialog = self.shell.dialog;
        if dialog == Dialog::None {
            return;
        }
        if dialog == Dialog::Export {
            self.export_modal(ui.ctx());
            return;
        }
        let response = egui::Modal::new(egui::Id::new("studio.dialog")).show(ui.ctx(), |ui| {
            ui.set_max_width(460.);
            match dialog {
                Dialog::Open | Dialog::SaveAs => {
                    let open = dialog == Dialog::Open;
                    ui.heading(self.tr(if open {
                        "project.open"
                    } else {
                        "project.save_as"
                    }));
                    ui.label(self.tr(if open {
                        "project.path"
                    } else {
                        "project.destination"
                    }));
                    ui.add(
                        TextEdit::singleline(&mut self.shell.path)
                            .id(egui::Id::new("studio.project.path"))
                            .desired_width(380.),
                    );
                    if ui.button(self.tr("project.browse")).clicked() {
                        self.begin_project_picker(open, frame, ui.ctx());
                        ui.close();
                    }
                    let action = ui
                        .add_enabled(
                            !self.shell.path.trim().is_empty(),
                            Button::new(self.tr(if open { "menu.open" } else { "project.save" })),
                        )
                        .on_disabled_hover_text(self.tr("project.path_required"));
                    if action.clicked() {
                        let path = PathBuf::from(self.shell.path.trim());
                        if open {
                            self.mount_document(path);
                        } else if let Ok(path) = std::path::absolute(path) {
                            if path.exists() {
                                self.save_as_confirmation = Some(path);
                            } else {
                                self.begin_save(Some(path), false, super::SaveSource::Manual);
                            }
                        } else {
                            self.document.failure = Some("project.save_failed");
                        }
                        ui.close();
                    }
                }
                Dialog::ConfirmDeleteAll => {
                    ui.heading(self.tr("selection.delete_all_title"));
                    ui.label(self.tr("selection.delete_all_message"));
                    ui.horizontal(|ui| {
                        if ui.button(self.tr("selection.delete_all_confirm")).clicked() {
                            self.finish_delete_all_confirmation(true);
                            ui.close();
                        }
                        if ui.button(self.tr("selection.delete_all_cancel")).clicked() {
                            self.finish_delete_all_confirmation(false);
                            ui.close();
                        }
                    });
                }
                Dialog::Bake => {
                    ui.heading(self.tr("edit.modifier_bake"));
                    ui.label(self.tr("export.output_mode"));
                    let preserve = self.tr("export.preserve_mask");
                    let compact = self.tr("export.compact_deleted");
                    ui.radio_value(
                        &mut self.shell.bake_mode,
                        pensieve_ui::export::OutputMode::PreserveMask,
                        preserve,
                    );
                    ui.radio_value(
                        &mut self.shell.bake_mode,
                        pensieve_ui::export::OutputMode::CompactLogicalDeleted,
                        compact,
                    );
                    ui.horizontal(|ui| {
                        if ui.button(self.tr("edit.modifier_bake")).clicked() {
                            let mode = self.shell.bake_mode;
                            self.close_dialog();
                            if let Err(error) = self.bake_active_modifier_stack_with_mode(mode) {
                                self.error = Some(error);
                            }
                            ui.ctx().request_repaint();
                        }
                    });
                }
                Dialog::Preferences => {
                    ui.heading(self.tr("menu.preferences"));
                    let mut chosen = None;
                    self.settings(ui, &mut chosen);
                    if let Some(item) = chosen {
                        self.activate_top(item, ui.ctx());
                    }
                }

                Dialog::Import => {
                    ui.heading(self.tr("scene.menu.import_model"));
                    ui.label(self.tr("menu.model_path"));
                    ui.text_edit_singleline(&mut self.shell.path);
                    ui.horizontal(|ui| {
                        if ui.button(self.tr("welcome.open")).clicked() {
                            use pensieve_studio::dialogs::Native;
                            let mut port = Native {
                                frame,
                                context: ui.ctx(),
                                filter: Some((self.tr("picker.model"), &["ply", "sog"][..])),
                            };
                            self.dialog_active = true;
                            self.dialog_card = Some(pensieve_ui::WelcomeCard::Model);
                            self.close_dialog();
                            if self.dialogs.pick_file(&mut port).is_none() {
                                self.dialog_active = false;
                                self.dialog_card = None;
                                self.shell.dialog = Dialog::Import;
                            }
                        }
                        if ui.button(self.tr("menu.open")).clicked() {
                            let path = PathBuf::from(self.shell.path.trim());
                            match super::classify_drop(&path) {
                                super::DropTarget::Ply | super::DropTarget::Sog => {
                                    self.pending.push_back(path);
                                    self.shell.path.clear();
                                    ui.close();
                                }
                                super::DropTarget::TrainingWorkspace => {
                                    self.notice = Some(self.tr("picker.media_pending").into());
                                }
                                super::DropTarget::Project => {
                                    self.notice = Some(self.tr("picker.model_error").into());
                                }
                                super::DropTarget::Unsupported => {
                                    self.notice = Some(self.tr("picker.model_error").into());
                                }
                            }
                        }
                        if ui.button(self.tr("exit.cancel")).clicked() {
                            self.shell.path.clear();
                            ui.close();
                        }
                    });
                }
                Dialog::LegacyExport => {
                    ui.heading(self.tr("menu.legacy_export"));
                    if self.result.is_some() {
                        if photos::summary(ui, self) {
                            self.result = None;
                            ui.close();
                        }
                    } else if let Some(version) = self
                        .viewer
                        .preview()
                        .and_then(|id| self.viewer.target(id).ok())
                        .map(|t| t.expected)
                    {
                        ui.label(self.tr("menu.ply_path"));
                        ui.text_edit_singleline(&mut self.save_as);
                        ui.label(self.tr("menu.sog_path"));
                        ui.text_edit_singleline(&mut self.save_sog_as);
                        let ready = !self.export_active();
                        let ply = ui
                            .add_enabled(ready, Button::new(self.tr("menu.export_ply")))
                            .on_disabled_hover_text(self.tr("export.busy_hint"))
                            .clicked();
                        if ui
                            .add_enabled(ready, Button::new(self.tr("menu.export_sog")))
                            .on_disabled_hover_text(self.tr("export.busy_hint"))
                            .clicked()
                            || ply
                        {
                            self.direct_export(version, ply, ui.ctx());
                        }
                        if let Some(key) = self.export_status {
                            ui.label(self.tr(key));
                        }
                    }
                }
                Dialog::Commands => {
                    ui.heading(self.tr("menu.commands"));
                    for (_, _, _, id) in MODES {
                        if ui.button(self.tr(id)).clicked() {
                            self.shell.queued = Some(id);
                            ui.close();
                        }
                    }
                }
                Dialog::Export | Dialog::None => {}
            }
            if ui.button(self.tr("action.close")).clicked() {
                ui.close();
            }
        });
        if response.should_close() && self.shell.dialog == dialog {
            self.close_dialog();
            ui.ctx().memory_mut(|memory| {
                if let Some(id) = memory.focused() {
                    memory.surrender_focus(id);
                }
            });
            ui.ctx().request_discard("studio dialog closed");
        }
    }

    pub(super) fn workspace(
        &mut self,
        ui: &mut Ui,
        current: &egui_wgpu::RenderState,
        frame: &eframe::Frame,
    ) {
        if ui.input(|input| input.key_pressed(Key::Escape)) {
            if self.overwrite.take().is_some() {
                ui.ctx().request_discard("studio overwrite dismissed");
            } else if self.export.take().is_some() {
                self.close_dialog();
                ui.ctx().request_discard("studio export dismissed");
            } else if self.shell.dialog != Dialog::None {
                self.close_dialog();
                ui.ctx().request_discard("studio dialog dismissed");
            }
        }
        let initial = self.preferences.clone();
        self.shell.scene_rect = None;
        let screen = ui.available_rect_before_wrap();
        let width = screen.width();
        let narrow = width < 960.;
        self.retain_live_selections();
        self.job_frame(ui);
        let mut close_photos = false;
        if let Some(mut workspace) = self.photos.take() {
            close_photos =
                workspace.poll_worker(self, ui.ctx()) == photos::WorkerPoll::CompletedClose;
            self.photos = Some(workspace);
        }
        let photos_task = self.photos.as_ref().and_then(photos::Workspace::task_state);
        let training_task = self
            .training
            .as_ref()
            .and_then(training::Workspace::task_state);
        self.shell
            .jobs
            .sync_training(TrainingSlot::Photos, photos_task);
        self.shell
            .jobs
            .sync_training(TrainingSlot::Workspace, training_task);
        if close_photos {
            self.photos = None;
            if self.work_panel == Some(super::WorkPanel::Photos) {
                self.work_panel = None;
            }
        }
        if self.preferences.language != initial.language {
            self.set_language(ui.ctx(), self.preferences.language);
        }
        let loaded = self.populated();
        let docked = self.has_document() || !self.viewer.versions().is_empty();
        if !docked {
            let overlay = self.shell.chrome.layout.overlay;
            self.shell.chrome = Chrome::default();
            self.shell.chrome.layout.overlay = overlay;
            self.shell.chrome.layout.widths = [
                self.preferences.left_panel_width,
                self.preferences.right_panel_width,
            ];
            self.shell.mode = Mode::Inspect;
            self.shell.playing = false;
            self.selecting = false;
        }
        if !narrow && docked {
            self.shell.chrome.layout.overlay = None;
        }
        if !ui.memory(|m| m.top_modal_layer().is_some())
            && let Some(id) = self.shell.queued.take()
        {
            self.invoke_shell(id);
        }
        self.apply_budget_request(ui.ctx());
        let telemetry = self.telemetry.sample();
        chrome::bar(ui, true, |ui| self.top(ui, width, telemetry));
        chrome::bar(ui, false, |ui| self.bottom(ui, width));
        let (layout, fraction) = self.shell.chrome.reveal(ui);
        if docked && !narrow && fraction > 0. {
            for side in [Side::Left, Side::Right] {
                let index = side as usize;
                if layout.collapsed[index] || (!loaded && side == Side::Right) {
                    continue;
                }
                let mut preference = layout.widths[index];
                chrome::dock(ui, side, width, &mut preference, fraction, |ui| {
                    self.sidebar(ui, side)
                });
                self.shell.chrome.layout.widths[index] = preference;
            }
        }
        if loaded && layout.tray.open && fraction > 0. && ui.available_height() > 40. {
            let mut height = layout.tray.height;
            chrome::drawer(ui, screen, &mut height, fraction, |ui| {
                self.tray(ui, layout.tray.tab)
            });
            self.shell.chrome.layout.tray.height = height;
        }
        if self.shell.playing && ui.ctx().current_pass_index() == 0 {
            self.shell.playhead += f64::from(ui.input(|i| i.stable_dt)) * 30.;
            ui.ctx().request_repaint();
        }
        let center = ui.available_rect_before_wrap();
        self.shell.center = Some(center);
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(theme::CANVAS))
            .show(ui, |ui| {
                if self.active_work_panel() {
                    self.show_work_panel(ui, current);
                } else {
                    if !loaded {
                        self.welcome_jobs(ui);
                    }
                    self.draw_view(ui, current, false);
                }
            });
        self.shell.overlay = self
            .shell
            .chrome
            .layout
            .overlay
            .map(|side| chrome::overlay(ui, center, side, |ui| self.sidebar(ui, side)));
        if self.exit_guard.pending().is_none() && self.leaving.is_none() {
            if self.shell.jobs.covered() {
                self.shell
                    .jobs
                    .dialog_with_language(ui, self.preferences.language);
            } else {
                self.dialogs(ui, frame);
            }
        }
        if let Some(reason) = self.shell.warning {
            egui::Area::new(egui::Id::new("studio.preference.warning"))
                .anchor(Align2::CENTER_BOTTOM, vec2(0., -36.))
                .order(egui::Order::Foreground)
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(self.tr(reason));
                            if reason == "top.vram_reclaimed"
                                && let Some(bytes) = self.shell.vram_released_bytes
                            {
                                ui.monospace(format!("{bytes} B"));
                            }
                            if ui.button(self.tr("action.close")).clicked() {
                                self.shell.warning = None;
                                self.shell.vram_released_bytes = None;
                            }
                        });
                    });
                });
        }
        [
            self.preferences.left_panel_width,
            self.preferences.right_panel_width,
        ] = self.shell.chrome.layout.widths;
        if self.preferences != initial {
            if let Some(path) = &self.preference_file
                && self.preferences.save(path).is_err()
            {
                self.shell.warning = Some("error.preference_write");
            }
            ui.ctx().request_repaint();
        }
        self.sync_shell();
    }
}

// The standalone legacy Metal binary also imports app.rs without a
// libtest harness. Keep the offscreen fixture local to this test.
#[cfg(target_os = "macos")]
#[test]
fn fixed_layout_mode_shell_metal() {
    // Gpu::register pins one owner for the process lifetime. The scoped
    // desktop test owns a different device in the parent libtest process.
    if std::env::var_os("PENSIEVE_SHELL_METAL_CHILD").is_some() {
        tests::exercise();
        return;
    }
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "app::shell::fixed_layout_mode_shell_metal",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PENSIEVE_SHELL_METAL_CHILD", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8(result.stdout).unwrap();
    println!("{stdout}");
    eprintln!("{}", String::from_utf8_lossy(&result.stderr));
    assert!(result.status.success() && stdout.contains("SHELL METAL Existing"));
}

#[cfg(target_os = "macos")]
#[test]
fn unify_training_entry_redirects_to_photos_in_default_build() {
    if std::env::var_os("PENSIEVE_UNIFY_TRAINING_METAL_CHILD").is_some() {
        tests::exercise_unify_training_entry();
        return;
    }
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "app::shell::unify_training_entry_redirects_to_photos_in_default_build",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PENSIEVE_UNIFY_TRAINING_METAL_CHILD", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8(result.stdout).unwrap();
    println!("{stdout}");
    eprintln!("{}", String::from_utf8_lossy(&result.stderr));
    assert!(result.status.success());
}

#[cfg(all(test, target_os = "macos"))]
#[allow(unused_imports)]
mod r2_vram_tests {
    use super::super::{Native, Studio, setup};
    use super::egui;
    use eframe::{App, egui_wgpu, wgpu};
    use egui::{Event, Key, PointerButton, Pos2, RawInput, Rect, vec2};
    use pensieve_studio::input::Action;
    use std::time::Duration;

    #[test]
    fn native_studio_dispatcher_keeps_fly_through_vram_popup_dismissal() {
        if std::env::var_os("PENSIEVE_VRAM_POPUP_METAL_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "app::shell::r2_vram_tests::native_studio_dispatcher_keeps_fly_through_vram_popup_dismissal",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("PENSIEVE_VRAM_POPUP_METAL_CHILD", "1")
                .output()
                .unwrap();
            println!("{}", String::from_utf8_lossy(&result.stdout));
            eprintln!("{}", String::from_utf8_lossy(&result.stderr));
            assert!(result.status.success());
            return;
        }
        let source = pollster::block_on(pensieve_gpu::Source::request(wgpu::Backends::METAL))
            .expect("Metal source");
        let owner = pollster::block_on(source.open()).expect("Metal handles");
        let config = egui_wgpu::WgpuConfiguration {
            wgpu_setup: setup(&owner),
            ..Default::default()
        };
        let state = pollster::block_on(egui_wgpu::RenderState::create(
            &config,
            owner.instance(),
            None,
            Default::default(),
        ))
        .expect("egui render state");
        let mut studio = Studio::new(owner.clone(), state.renderer.clone()).expect("Studio");
        studio.input = Some(Default::default());
        let mut native = Native::new(owner, state.renderer.clone(), studio);
        native.app.input.as_mut().unwrap().set_fly(true);
        native.app.shell.vram.open = true;
        // Match the real foreground Area geometry so dispatcher hit testing
        // sees the same popup rectangle that egui owns.
        native.app.shell.vram.capsule_rect =
            Some(Rect::from_min_size(Pos2::new(700., 16.), vec2(168., 28.)));
        native.app.shell.vram.popup_rect =
            Some(Rect::from_min_size(Pos2::new(600., 52.), vec2(300., 180.)));

        let ctx = egui::Context::default();
        let popup = Pos2::new(700., 100.);
        let mut raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(960., 640.))),
            events: vec![
                Event::PointerMoved(popup),
                Event::PointerButton {
                    pos: popup,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                Event::PointerButton {
                    pos: popup,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        native.raw_input_hook(&ctx, &mut raw);
        assert_eq!(raw.events.len(), 3);
        assert!(native.app.input.as_ref().unwrap().flying());
        assert!(native.app.shell.vram.open);

        let mut raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(960., 640.))),
            events: vec![Event::Key {
                key: Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        native.raw_input_hook(&ctx, &mut raw);
        assert!(raw.events.is_empty());
        assert!(!native.app.shell.vram.open);
        assert!(native.app.input.as_ref().unwrap().flying());
        assert!(
            !native
                .app
                .input
                .as_ref()
                .unwrap()
                .deliveries
                .iter()
                .any(|delivery| delivery.action == Some(Action::ClearSelection))
        );
    }
}
