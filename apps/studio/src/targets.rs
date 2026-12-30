use std::collections::BTreeSet;

use pensieve_application::viewer::{SceneNodeId, Viewer};
use pensieve_ui::scene::{MenuAction, SceneAction};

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
                viewer.clear_selected();
            }
            _ => return,
        }
        self.sync_viewer(viewer);
    }

    pub(crate) fn remove(&mut self, viewer: &mut Viewer, id: SceneNodeId) {
        self.selected.remove(&id);
        if self.active == Some(id) {
            self.active = self.selected.iter().next_back().copied();
        }
        if self.anchor == Some(id) {
            self.anchor = self.active;
        }
        self.sync_viewer(viewer);
    }

    pub(crate) fn sync_viewer(&mut self, viewer: &mut Viewer) {
        self.selected
            .retain(|id| viewer.rows().iter().any(|row| row.id == *id));
        self.active = self.active.filter(|id| self.selected.contains(id));
        if let Some(id) = self.active {
            let _ = viewer.select(id);
        }
    }

    pub(crate) fn dispatch_menu(
        &mut self,
        viewer: &mut Viewer,
        action: MenuAction,
    ) -> Result<Option<MenuAction>, String> {
        match action {
            MenuAction::Delete => {
                let ids: Vec<_> = self.selected.iter().copied().collect();
                for id in ids {
                    viewer.remove(id).map_err(|e| e.to_string())?;
                    self.remove(viewer, id);
                }
                Ok(None)
            }
            other => Ok(Some(other)),
        }
    }
}
