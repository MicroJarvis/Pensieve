//! Scene-tree transaction boundary shared by Studio menus, row gestures and
//! the import completion path.
//!
//! The shell is intentionally not imported here. `SceneBridge` only receives a
//! mutable Viewer and owns one before/after history entry per accepted edit.
//! This keeps the later app/shell wiring small and gives Metal tests a single
//! API to exercise. The pending integration points are read-only state,
//! localized i18n messages and the native file-dialog completion callback.

use pensieve_application::viewer::{IMPORTS_ROOT, SCENE_ROOT, SceneNodeId, SceneState, Viewer};
use pensieve_gpu::{AssetError, AssetPin, Holder};
use pensieve_scene::{AssetId, NodeKind, Project, SceneNode};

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

#[derive(Clone, Debug)]
struct Transaction {
    label: &'static str,
    before: SceneState,
    after: SceneState,
}

/// One undoable command stream for all scene-tree edits.
pub struct SceneBridge {
    history: Vec<Transaction>,
    cursor: usize,
    read_only: bool,
    fail_next_publish: bool,
    history_pins: Vec<AssetPin>,
}

impl Default for SceneBridge {
    fn default() -> Self {
        Self {
            history: Vec::new(),
            cursor: 0,
            read_only: false,
            fail_next_publish: false,
            history_pins: Vec::new(),
        }
    }
}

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
        });
        self.history_pins.extend(pins);
        self.cursor += 1;
        Ok(result)
    }

    fn node<'a>(project: &'a Project, id: SceneNodeId) -> Result<&'a SceneNode, SceneBridgeError> {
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
        let _ = (viewer, id, name.into());
        // The scene graph currently exposes read-only node records. The
        // editor Document already has validated rename semantics, so app
        // wiring should route this call through that document until the
        // viewer graph gets the same narrow mutation method.
        Err(SceneBridgeError::Graph(
            "rename awaits the viewer graph mutation adapter".into(),
        ))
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

    pub fn delete(&mut self, viewer: &mut Viewer, id: SceneNodeId) -> Result<(), SceneBridgeError> {
        self.commit(viewer, "delete", |state| {
            if Self::protected(id) {
                return Err(SceneBridgeError::ProtectedNode(id));
            }
            let parent = Self::node(&state.project, id)?.parent;
            let mut descendants = state
                .project
                .nodes()
                .iter()
                .filter_map(|(&candidate, node)| (node.parent == Some(id)).then_some(candidate))
                .collect::<Vec<_>>();
            while let Some(candidate) = descendants.pop() {
                descendants.extend(state.project.nodes().iter().filter_map(|(&child, node)| {
                    (node.parent == Some(candidate)).then_some(child)
                }));
                state
                    .project
                    .remove_node(candidate)
                    .map_err(|error| SceneBridgeError::Graph(error.to_string()))?;
            }
            state
                .project
                .remove_node(id)
                .map_err(|error| SceneBridgeError::Graph(error.to_string()))?;
            state.selected =
                parent.filter(|candidate| state.project.nodes().contains_key(candidate));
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
        let Some(index) = self.cursor.checked_sub(1) else {
            return Ok(false);
        };
        let Some(transaction) = self.history.get(index) else {
            return Ok(false);
        };
        viewer
            .apply_scene_state(&transaction.before)
            .map_err(|error| SceneBridgeError::Gpu(error.to_string()))?;
        self.cursor -= 1;
        Ok(true)
    }

    pub fn redo(&mut self, viewer: &mut Viewer) -> Result<bool, SceneBridgeError> {
        let Some(transaction) = self.history.get(self.cursor) else {
            return Ok(false);
        };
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
