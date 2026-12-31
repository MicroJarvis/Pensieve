//! Scene-tree transaction boundary shared by Studio menus, row gestures and
//! the import completion path.
//!
//! The shell is intentionally not imported here. `SceneBridge` only receives a
//! mutable Viewer and owns one before/after history entry per accepted edit.
//! This keeps the later app/shell wiring small and gives Metal tests a single
//! API to exercise. The pending integration points are read-only state,
//! localized i18n messages and the native file-dialog completion callback.

use pensieve_application::viewer::{
    AssetId, IMPORTS_ROOT, NodeKind, PointVersion, Project, SCENE_ROOT, SceneNode, SceneNodeId,
    SceneState, Viewer,
};
use pensieve_gpu::{AssetError, AssetPin, Holder};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneBridgeError {
    NoScene,
    ReadOnly,
    NoOp,
    InvalidName,
    MissingNode(SceneNodeId),
    ProtectedNode(SceneNodeId),
    InjectedFailure,
    Graph(String),
    Gpu(String),
}

impl std::fmt::Display for SceneBridgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoScene => f.write_str("scene is not mounted"),
            Self::ReadOnly => f.write_str("scene is read-only"),
            Self::NoOp => f.write_str("scene edit has no effect"),
            Self::InvalidName => f.write_str("scene name must be 1–128 characters"),
            Self::MissingNode(id) => write!(f, "scene node {} is missing", id.0),
            Self::ProtectedNode(id) => write!(f, "scene node {} is protected", id.0),
            Self::InjectedFailure => f.write_str("scene transaction publish was rejected"),
            Self::Graph(error) => f.write_str(error),
            Self::Gpu(error) => f.write_str(error),
        }
    }
}

impl std::error::Error for SceneBridgeError {}

#[allow(dead_code)]
struct Transaction {
    label: &'static str,
    before: SceneState,
    after: SceneState,
    /// Pins belong to the history entry that needs them.  Keeping them on the
    /// entry lets truncating a redo branch release exactly the discarded
    /// resources instead of growing one process-wide pin ledger forever.
    _pins: Vec<AssetPin>,
}

/// One undoable command stream for all scene-tree edits.
#[derive(Default)]
pub struct SceneBridge {
    history: Vec<Transaction>,
    cursor: usize,
    read_only: bool,
    fail_next_publish: bool,
}

#[allow(dead_code)]
impl SceneBridge {
    pub fn new(viewer: &Viewer) -> Self {
        let _ = viewer;
        Self::default()
    }

    pub fn set_read_only(&mut self, read_only: bool) {
        self.read_only = read_only;
    }

    /// Test-only failure injection. It runs before GPU publication and leaves
    /// the graph, selection and history cursor untouched.
    pub fn fail_next_publish_for_tests(&mut self) {
        self.fail_next_publish = true;
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn undo_len(&self) -> usize {
        self.cursor
    }

    pub fn redo_len(&self) -> usize {
        self.history.len().saturating_sub(self.cursor)
    }

    pub fn is_dirty(&self) -> bool {
        self.cursor != 0
    }

    pub fn history_labels(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.history.iter().map(|transaction| transaction.label)
    }

    fn current(viewer: &Viewer) -> Result<SceneState, SceneBridgeError> {
        viewer.scene_state().ok_or(SceneBridgeError::NoScene)
    }

    fn protected(id: SceneNodeId) -> bool {
        matches!(id, SCENE_ROOT | IMPORTS_ROOT)
    }

    fn ensure_writable(&self) -> Result<(), SceneBridgeError> {
        if self.read_only {
            Err(SceneBridgeError::ReadOnly)
        } else {
            Ok(())
        }
    }

    fn pin_states(
        viewer: &Viewer,
        before: &SceneState,
        after: &SceneState,
    ) -> Result<Vec<AssetPin>, SceneBridgeError> {
        let mut pins = Vec::new();
        let assets = before
            .project
            .referenced_assets()
            .chain(after.project.referenced_assets())
            .collect::<std::collections::BTreeSet<_>>();
        for asset in assets {
            let version = viewer.versions().get(&asset).ok_or_else(|| {
                SceneBridgeError::Gpu(format!("asset {} is unregistered", asset.0))
            })?;
            let host = viewer
                .resolve(version.version)
                .map_err(SceneBridgeError::from)?;
            pins.push(host.pin(Holder::History).map_err(SceneBridgeError::from)?);
        }
        Ok(pins)
    }

    fn commit<F, T>(
        &mut self,
        viewer: &mut Viewer,
        label: &'static str,
        mutate: F,
    ) -> Result<T, SceneBridgeError>
    where
        F: FnOnce(&mut SceneState) -> Result<T, SceneBridgeError>,
    {
        self.ensure_writable()?;
        let before = Self::current(viewer)?;
        let mut after = before.clone();
        let result = mutate(&mut after)?;
        if before == after {
            return Err(SceneBridgeError::NoOp);
        }
        if self.fail_next_publish {
            self.fail_next_publish = false;
            return Err(SceneBridgeError::InjectedFailure);
        }
        let pins = Self::pin_states(viewer, &before, &after)?;
        viewer
            .apply_scene_state(&after)
            .map_err(|error| SceneBridgeError::Gpu(error.to_string()))?;
        self.history.truncate(self.cursor);
        self.history.push(Transaction {
            label,
            before,
            after,
            _pins: pins,
        });
        self.cursor += 1;
        Ok(result)
    }

    /// Publish a loader result and record its scene attachment as one history
    /// entry. The loader owns the upload, while this bridge owns selection,
    /// cursor and undo state.
    pub fn import(
        &mut self,
        viewer: &mut Viewer,
        version: PointVersion,
        name: String,
    ) -> Result<(), SceneBridgeError> {
        self.ensure_writable()?;
        if self.fail_next_publish {
            self.fail_next_publish = false;
            return Err(SceneBridgeError::InjectedFailure);
        }
        // The first imported asset creates the project itself. There is no
        // pre-existing SceneState to restore, so establish the scene baseline
        // through the viewer's loader path and start history with the next
        // scene edit.
        let Some(before) = viewer.scene_state() else {
            viewer
                .import(version, name)
                .map_err(SceneBridgeError::from)?;
            return Ok(());
        };
        viewer
            .import(version, name)
            .map_err(SceneBridgeError::from)?;
        let after = Self::current(viewer)?;
        if before == after {
            return Err(SceneBridgeError::NoOp);
        }
        let pins = match Self::pin_states(viewer, &before, &after) {
            Ok(pins) => pins,
            Err(error) => {
                // Import publishes the loader result before attaching it.  If
                // history admission fails, restore the graph and selection in
                // the same frame.  The uploaded source remains reusable in
                // the asset store and is not physically destroyed.
                let _ = viewer.apply_scene_state(&before);
                return Err(error);
            }
        };
        self.history.truncate(self.cursor);
        self.history.push(Transaction {
            label: "import-attach",
            before,
            after,
            _pins: pins,
        });
        self.cursor += 1;
        Ok(())
    }

    fn node(project: &Project, id: SceneNodeId) -> Result<&SceneNode, SceneBridgeError> {
        project
            .nodes()
            .get(&id)
            .ok_or(SceneBridgeError::MissingNode(id))
    }

    fn insertion_parent(state: &SceneState) -> Result<Option<SceneNodeId>, SceneBridgeError> {
        let Some(selected) = state.selected else {
            return Ok(Some(SCENE_ROOT));
        };
        let node = Self::node(&state.project, selected)?;
        Ok((node.kind == NodeKind::Group)
            .then_some(selected)
            .or(node.parent)
            .or(Some(SCENE_ROOT)))
    }

    fn next_group_name(project: &Project) -> String {
        let mut next = 0_u64;
        for node in project.nodes().values() {
            let Some(number) = node.name.strip_prefix("Group ") else {
                continue;
            };
            if let Ok(number) = number.parse::<u64>() {
                next = next.max(number);
            }
        }
        format!("Group {}", next + 1)
    }

    pub fn new_group(&mut self, viewer: &mut Viewer) -> Result<SceneNodeId, SceneBridgeError> {
        self.commit(viewer, "new-group", |state| {
            let parent = Self::insertion_parent(state)?;
            let id = SceneNodeId(state.next_node);
            state.next_node = state.next_node.saturating_add(1);
            state
                .project
                .add_node(
                    id,
                    SceneNode {
                        name: Self::next_group_name(&state.project),
                        parent,
                        kind: NodeKind::Group,
                    },
                )
                .map_err(|error| SceneBridgeError::Graph(error.to_string()))?;
            state.selected = Some(id);
            Ok(id)
        })
    }

    pub fn rename(
        &mut self,
        viewer: &mut Viewer,
        id: SceneNodeId,
        name: impl Into<String>,
    ) -> Result<(), SceneBridgeError> {
        self.commit(viewer, "rename", |state| {
            if Self::protected(id) {
                return Err(SceneBridgeError::ProtectedNode(id));
            }
            let original = Self::node(&state.project, id)?.name.clone();
            let name = name.into();
            if name.trim().is_empty() || name.chars().count() > 128 {
                return Err(SceneBridgeError::InvalidName);
            }
            let current = state
                .names
                .get(&id)
                .map(String::as_str)
                .unwrap_or(original.as_str());
            if current == name {
                return Err(SceneBridgeError::NoOp);
            }
            state.names.insert(id, name);
            Ok(())
        })
    }

    pub fn reparent(
        &mut self,
        viewer: &mut Viewer,
        id: SceneNodeId,
        parent: SceneNodeId,
        index: usize,
    ) -> Result<(), SceneBridgeError> {
        self.commit(viewer, "reparent", |state| {
            if Self::protected(id) {
                return Err(SceneBridgeError::ProtectedNode(id));
            }
            state
                .project
                .reparent_with_index(id, Some(parent), index)
                .map_err(|error| SceneBridgeError::Graph(error.to_string()))
        })
    }

    pub fn reorder(
        &mut self,
        viewer: &mut Viewer,
        id: SceneNodeId,
        index: usize,
    ) -> Result<(), SceneBridgeError> {
        self.commit(viewer, "reorder", |state| {
            if Self::protected(id) {
                return Err(SceneBridgeError::ProtectedNode(id));
            }
            let parent = Self::node(&state.project, id)?.parent;
            state
                .project
                .reparent_with_index(id, parent, index)
                .map_err(|error| SceneBridgeError::Graph(error.to_string()))
        })
    }

    pub fn set_visibility(
        &mut self,
        viewer: &mut Viewer,
        id: SceneNodeId,
        visible: bool,
    ) -> Result<(), SceneBridgeError> {
        self.commit(viewer, "visibility", |state| {
            let node = Self::node(&state.project, id)?.clone();
            match node.kind {
                NodeKind::Group => {
                    if visible {
                        state.hidden_groups.remove(&id);
                    } else {
                        state.hidden_groups.insert(id);
                    }
                }
                NodeKind::Instance(_) => {
                    let mut instance = *state
                        .project
                        .instance(id)
                        .map_err(|error| SceneBridgeError::Graph(error.to_string()))?;
                    instance.visible = visible;
                    state
                        .project
                        .set_instance(id, instance)
                        .map_err(|error| SceneBridgeError::Graph(error.to_string()))?;
                }
                NodeKind::Camera | NodeKind::CropVolume => return Err(SceneBridgeError::NoOp),
            }
            Ok(())
        })
    }

    pub fn delete(&mut self, viewer: &mut Viewer, id: SceneNodeId) -> Result<(), SceneBridgeError> {
        self.delete_many(viewer, std::iter::once(id))
    }

    /// Delete a command selection as one scene transaction. Descendants of a
    /// selected group are removed with that group, while an overlapping child
    /// selection remains harmless and cannot create a second history entry.
    pub fn delete_many(
        &mut self,
        viewer: &mut Viewer,
        ids: impl IntoIterator<Item = SceneNodeId>,
    ) -> Result<(), SceneBridgeError> {
        let ids = ids.into_iter().collect::<std::collections::BTreeSet<_>>();
        self.commit(viewer, "delete", |state| {
            let mut roots = ids.iter().copied().collect::<Vec<_>>();
            roots.sort_by_key(|id| {
                let mut depth = 0;
                let mut current = state.project.nodes().get(id).and_then(|node| node.parent);
                while let Some(parent) = current {
                    depth += 1;
                    current = state
                        .project
                        .nodes()
                        .get(&parent)
                        .and_then(|node| node.parent);
                }
                depth
            });
            let mut delete = std::collections::BTreeSet::new();
            for id in roots {
                if Self::protected(id) {
                    return Err(SceneBridgeError::ProtectedNode(id));
                }
                Self::node(&state.project, id)?;
                let mut descendants = vec![id];
                while let Some(ancestor) = descendants.pop() {
                    let children = state
                        .project
                        .nodes()
                        .iter()
                        .filter_map(|(&candidate, node)| {
                            (node.parent == Some(ancestor)).then_some(candidate)
                        })
                        .collect::<Vec<_>>();
                    if children.iter().any(|candidate| !ids.contains(candidate)) {
                        return Err(SceneBridgeError::Graph(format!(
                            "Referenced descendant of node {}",
                            id.0
                        )));
                    }
                    descendants.extend(children);
                }
                delete.insert(id);
                let mut descendants = vec![id];
                while let Some(ancestor) = descendants.pop() {
                    let children = state
                        .project
                        .nodes()
                        .iter()
                        .filter_map(|(&candidate, node)| {
                            (node.parent == Some(ancestor)).then_some(candidate)
                        })
                        .collect::<Vec<_>>();
                    delete.extend(children.iter().copied());
                    descendants.extend(children);
                }
            }
            let mut ordered = delete.into_iter().collect::<Vec<_>>();
            ordered.sort_by_key(|id| {
                std::cmp::Reverse(
                    state
                        .project
                        .preorder()
                        .position(|(candidate, _)| candidate == *id)
                        .unwrap_or(0),
                )
            });
            for id in ordered {
                state
                    .project
                    .remove_node(id)
                    .map_err(|error| SceneBridgeError::Graph(error.to_string()))?;
            }
            state
                .names
                .retain(|candidate, _| state.project.nodes().contains_key(candidate));
            // Deletion clears the target selection. This matches the shell's
            // multi-selection contract and avoids silently promoting a parent
            // into a new active target after a destructive command.
            state.selected = None;
            if state.preview.is_some_and(|candidate| {
                !state.project.nodes().contains_key(&candidate)
                    || !matches!(
                        state.project.nodes()[&candidate].kind,
                        NodeKind::Instance(_)
                    )
            }) {
                state.preview = state.project.preorder().find_map(|(candidate, node)| {
                    matches!(node.kind, NodeKind::Instance(_)).then_some(candidate)
                });
            }
            Ok(())
        })
    }

    /// Attach an already-published asset to the scene. The loader owns the
    /// upload and version registration. This method owns only the scene edge,
    /// which makes cancellation and undo independent of the file dialog.
    pub fn attach_import(
        &mut self,
        viewer: &mut Viewer,
        asset: AssetId,
        name: impl Into<String>,
        parent: SceneNodeId,
    ) -> Result<SceneNodeId, SceneBridgeError> {
        if !viewer.versions().contains_key(&asset) {
            return Err(SceneBridgeError::Gpu(format!(
                "asset {} is not published",
                asset.0
            )));
        }
        self.commit(viewer, "import-attach", |state| {
            Self::node(&state.project, parent)?;
            let name = name.into();
            if name.trim().is_empty() || name.chars().count() > 128 {
                return Err(SceneBridgeError::InvalidName);
            }
            let id = SceneNodeId(state.next_node);
            state.next_node = state.next_node.saturating_add(1);
            if !state.project.assets().contains_key(&asset) {
                state
                    .project
                    .add_asset(asset, name.clone())
                    .map_err(|error| SceneBridgeError::Graph(error.to_string()))?;
            }
            state
                .project
                .add_node(
                    id,
                    SceneNode {
                        name,
                        parent: Some(parent),
                        kind: NodeKind::Instance(asset),
                    },
                )
                .map_err(|error| SceneBridgeError::Graph(error.to_string()))?;
            state.selected = Some(id);
            state.preview = Some(id);
            Ok(id)
        })
    }

    pub fn undo(&mut self, viewer: &mut Viewer) -> Result<bool, SceneBridgeError> {
        self.ensure_writable()?;
        let Some(index) = self.cursor.checked_sub(1) else {
            return Ok(false);
        };
        let Some(transaction) = self.history.get(index) else {
            return Ok(false);
        };
        if self.fail_next_publish {
            self.fail_next_publish = false;
            return Err(SceneBridgeError::InjectedFailure);
        }
        viewer
            .apply_scene_state(&transaction.before)
            .map_err(|error| SceneBridgeError::Gpu(error.to_string()))?;
        self.cursor -= 1;
        Ok(true)
    }

    pub fn redo(&mut self, viewer: &mut Viewer) -> Result<bool, SceneBridgeError> {
        self.ensure_writable()?;
        let Some(transaction) = self.history.get(self.cursor) else {
            return Ok(false);
        };
        if self.fail_next_publish {
            self.fail_next_publish = false;
            return Err(SceneBridgeError::InjectedFailure);
        }
        viewer
            .apply_scene_state(&transaction.after)
            .map_err(|error| SceneBridgeError::Gpu(error.to_string()))?;
        self.cursor += 1;
        Ok(true)
    }
}

impl From<AssetError> for SceneBridgeError {
    fn from(error: AssetError) -> Self {
        Self::Gpu(error.to_string())
    }
}
