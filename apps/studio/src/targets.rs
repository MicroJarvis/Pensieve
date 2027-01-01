use std::collections::BTreeSet;

use pensieve_application::viewer::{SceneNodeId, Viewer};
use pensieve_ui::scene::{MenuAction, SceneAction, menu_enabled, merge_available};

#[derive(Default)]
pub(crate) struct Targets {
    selected: BTreeSet<SceneNodeId>,
    anchor: Option<SceneNodeId>,
    active: Option<SceneNodeId>,
}

impl Targets {
    pub(crate) fn selected(&self) -> &BTreeSet<SceneNodeId> {
        &self.selected
    }

    pub(crate) fn active(&self) -> Option<SceneNodeId> {
        self.active
    }

    pub(crate) fn adopt_viewer_selection(&mut self, viewer: &Viewer) {
        if let Some(id) = viewer.selected() {
            self.selected.clear();
            self.selected.insert(id);
            self.active = Some(id);
            self.anchor = Some(id);
        }
    }

    pub(crate) fn restore_selection(
        &mut self,
        viewer: &mut Viewer,
        selected: BTreeSet<SceneNodeId>,
        active: Option<SceneNodeId>,
    ) {
        self.selected = selected;
        self.selected
            .retain(|id| viewer.project().is_some_and(|p| p.nodes().contains_key(id)));
        self.active = active.filter(|id| self.selected.contains(id));
        self.anchor = self.active.or_else(|| self.selected.iter().next().copied());
        self.sync_viewer(viewer);
    }

    pub(crate) fn apply(
        &mut self,
        viewer: &mut Viewer,
        action: SceneAction,
        order: &[SceneNodeId],
    ) {
        match action {
            SceneAction::Select { id, modifiers } => {
                if modifiers.shift {
                    if let Some(anchor) = self.anchor
                        && let (Some(a), Some(b)) = (
                            order.iter().position(|candidate| *candidate == anchor),
                            order.iter().position(|candidate| *candidate == id),
                        )
                    {
                        self.selected.clear();
                        let (start, end) = if a <= b { (a, b) } else { (b, a) };
                        self.selected.extend(order[start..=end].iter().copied());
                    } else {
                        self.selected.clear();
                        self.selected.insert(id);
                        self.anchor = Some(id);
                    }
                    self.active = Some(id);
                } else if modifiers.command {
                    if !self.selected.remove(&id) {
                        self.selected.insert(id);
                    }
                    self.active = if self.selected.contains(&id) {
                        Some(id)
                    } else {
                        self.selected.iter().next_back().copied()
                    };
                    self.anchor = Some(id);
                } else {
                    self.selected.clear();
                    self.selected.insert(id);
                    self.active = Some(id);
                    self.anchor = Some(id);
                }
            }
            SceneAction::Clear => {
                self.selected.clear();
                self.active = None;
                self.anchor = None;
            }
            _ => return,
        }
        self.sync_viewer(viewer);
    }

    fn sync_viewer(&mut self, viewer: &mut Viewer) {
        self.selected
            .retain(|id| viewer.project().is_some_and(|p| p.nodes().contains_key(id)));
        self.active = self.active.filter(|id| self.selected.contains(id));
        if let Some(id) = self.active {
            let _ = viewer.select(id);
        } else {
            viewer.clear_selected();
        }
    }

    pub(crate) fn dispatch_menu(
        &mut self,
        viewer: &mut Viewer,
        action: MenuAction,
        read_only: bool,
    ) -> Result<Option<MenuAction>, String> {
        if !menu_enabled(action, read_only, merge_available(viewer, &self.selected)) {
            return Ok(None);
        }
        match action {
            MenuAction::Delete => {
                viewer
                    .remove_selected(&self.selected)
                    .map_err(|error| error.to_string())?;
                *self = Self::default();
                viewer.clear_selected();
                Ok(None)
            }
            other => Ok(Some(other)),
        }
    }
}
