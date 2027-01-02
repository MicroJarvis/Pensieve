//! Scene-tree transaction boundary shared by Studio menus, row gestures and
//! the import completion path.
//!
//! The shell is intentionally not imported here. `SceneBridge` only receives a
//! mutable Viewer and owns one before/after history entry per accepted edit.
use pensieve_application::viewer::{
    AssetId, IMPORTS_ROOT, PointVersion, Project, SCENE_ROOT, SceneNode, SceneNodeId, SceneState,
    Target, Viewer,
};
use pensieve_gpu::{AssetError, AssetPin, Holder};
use pensieve_scene::{LocalTransform, Mat4, NodeKind, Quat, Vec3, modifiers::Transform};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneBridgeError {
    NoScene,
    ReadOnly,
    NoOp,
    InvalidName,
    MissingNode(SceneNodeId),
    ProtectedNode(SceneNodeId),
    InjectedFailure,
    StaleTarget,
    Unlocked,
    Unavailable,
    Graph(String),
    Gpu(String),
    Budget(&'static str, pensieve_gpu::OverBudget),
    InvalidTransform,
    SingularTransform(SceneNodeId),
    TransformTarget(SceneNodeId),
}

impl std::fmt::Display for SceneBridgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StaleTarget => f.write_str("the selected instance changed"),
            Self::Unlocked => f.write_str("pause training and lock the snapshot first"),
            Self::Unavailable => f.write_str("asset data is no longer resident"),
            Self::NoScene => f.write_str("scene is not mounted"),
            Self::ReadOnly => f.write_str("scene is read-only"),
            Self::NoOp => f.write_str("scene edit has no effect"),
            Self::InvalidName => f.write_str("scene name must be 1–128 characters"),
            Self::MissingNode(id) => write!(f, "scene node {} is missing", id.0),
            Self::ProtectedNode(id) => write!(f, "scene node {} is protected", id.0),
            Self::InjectedFailure => f.write_str("scene transaction publish was rejected"),
            Self::Graph(error) => f.write_str(error),
            Self::Gpu(error) => f.write_str(error),
            Self::Budget(resource, detail) => write!(f, "{resource} budget exceeded: {detail}"),
            Self::InvalidTransform => f.write_str("transform values are invalid"),
            Self::SingularTransform(id) => write!(f, "transform parent {} is singular", id.0),
            Self::TransformTarget(id) => write!(f, "node {} cannot be transformed", id.0),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransformSpace {
    Local,
    World,
}

impl std::error::Error for SceneBridgeError {}

#[allow(dead_code)]
struct Transaction {
    label: &'static str,
    before: SceneState,
    after: SceneState,
}

/// One undoable command stream for all scene-tree edits.
#[derive(Default)]
pub struct SceneBridge {
    history: Vec<Transaction>,
    // One pin per detached version needed by any reachable history state.
    // Reattaching from a different card or branch must release it as well.
    pins: BTreeMap<AssetId, AssetPin>,
    cursor: usize,
    read_only: bool,
    fail_next_publish: bool,
}

#[allow(dead_code)]
impl SceneBridge {
    pub fn new(_viewer: &Viewer) -> Self {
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

    pub fn history_bytes(&self) -> usize {
        self.history
            .iter()
            .map(|transaction| {
                std::mem::size_of_val(transaction)
                    + std::mem::size_of_val(&transaction.before)
                    + std::mem::size_of_val(&transaction.after)
            })
            .sum()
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

    fn publish(
        viewer: &mut Viewer,
        reject: &mut bool,
        write: impl FnOnce(&mut Viewer) -> Result<(), AssetError>,
    ) -> Result<(), SceneBridgeError> {
        // A test lease uses the same exclusive GPU binding check as training.
        let lease = std::mem::take(reject).then(|| viewer.share_gpu());
        write(viewer).map_err(|error| {
            if lease.is_some() {
                SceneBridgeError::InjectedFailure
            } else {
                error.into()
            }
        })
    }

    fn pin_detached(
        viewer: &Viewer,
        before: &SceneState,
        after: &SceneState,
    ) -> Result<BTreeMap<AssetId, AssetPin>, SceneBridgeError> {
        let mut pins = BTreeMap::new();
        // Only the last detached edge needs a history pin.
        let live = after
            .project
            .referenced_assets()
            .collect::<std::collections::BTreeSet<_>>();
        let assets = before
            .project
            .referenced_assets()
            .filter(|asset| !live.contains(asset))
            .collect::<std::collections::BTreeSet<_>>();
        for asset in assets {
            let version = viewer.versions().get(&asset).ok_or_else(|| {
                SceneBridgeError::Gpu(format!("asset {} is unregistered", asset.0))
            })?;
            let host = viewer
                .resolve(version.version)
                .map_err(SceneBridgeError::from)?;
            pins.insert(
                asset,
                host.pin(Holder::History).map_err(SceneBridgeError::from)?,
            );
        }
        Ok(pins)
    }

    fn reconcile(
        held: &mut BTreeMap<AssetId, AssetPin>,
        state: &SceneState,
        pins: BTreeMap<AssetId, AssetPin>,
    ) {
        held.extend(pins);
        for asset in state.project.referenced_assets() {
            held.remove(&asset);
        }
    }

    pub fn asset_history(&self, undo: bool) -> bool {
        let index = if undo {
            self.cursor.checked_sub(1)
        } else {
            Some(self.cursor)
        };
        index
            .and_then(|i| self.history.get(i))
            .is_some_and(|tx| matches!(tx.label, "instantiate" | "replace" | "reimport"))
    }

    fn record(
        &mut self,
        label: &'static str,
        before: SceneState,
        after: SceneState,
        pins: BTreeMap<AssetId, AssetPin>,
    ) {
        Self::reconcile(&mut self.pins, &after, pins);
        if self.cursor < self.history.len() {
            self.history.truncate(self.cursor);
            let needed: BTreeSet<_> = self
                .history
                .iter()
                .flat_map(|tx| [&tx.before, &tx.after])
                .chain([&before])
                .flat_map(|state| state.project.referenced_assets())
                .collect();
            self.pins.retain(|asset, _| needed.contains(asset));
        }
        self.history.push(Transaction {
            label,
            before,
            after,
        });
        self.cursor += 1;
    }

    fn commit<T>(
        &mut self,
        viewer: &mut Viewer,
        label: &'static str,
        mutate: impl FnOnce(&mut SceneState) -> Result<T, SceneBridgeError>,
    ) -> Result<T, SceneBridgeError> {
        self.commit_with(viewer, label, mutate, Viewer::apply_scene_state)
    }

    fn commit_with<T>(
        &mut self,
        viewer: &mut Viewer,
        label: &'static str,
        mutate: impl FnOnce(&mut SceneState) -> Result<T, SceneBridgeError>,
        apply: impl FnOnce(&mut Viewer, &SceneState) -> Result<(), AssetError>,
    ) -> Result<T, SceneBridgeError> {
        self.ensure_writable()?;
        let before = Self::current(viewer)?;
        let mut after = before.clone();
        let result = mutate(&mut after)?;
        if before == after {
            return Err(SceneBridgeError::NoOp);
        }
        let pins = Self::pin_detached(viewer, &before, &after)?;
        Self::publish(viewer, &mut self.fail_next_publish, |viewer| {
            apply(viewer, &after)
        })?;
        self.record(label, before, after, pins);
        Ok(result)
    }

    fn available(&self, viewer: &Viewer, version: PointVersion) -> Result<(), SceneBridgeError> {
        self.ensure_writable()?;
        if viewer.training_unlocked() {
            return Err(SceneBridgeError::Unlocked);
        }
        viewer
            .resolve(version)
            .map_err(|_| SceneBridgeError::Unavailable)?;
        Ok(())
    }

    pub fn validate_target(&self, viewer: &Viewer, target: Target) -> Result<(), SceneBridgeError> {
        self.ensure_writable()?;
        if viewer.selected() != Some(target.node) || viewer.target(target.node).ok() != Some(target)
        {
            return Err(SceneBridgeError::StaleTarget);
        }
        self.available(viewer, target.expected)
    }

    pub fn instantiate(
        &mut self,
        viewer: &mut Viewer,
        version: PointVersion,
    ) -> Result<SceneNodeId, SceneBridgeError> {
        self.available(viewer, version)?;
        let name = viewer
            .project()
            .and_then(|p| p.assets().get(&version.asset))
            .ok_or(SceneBridgeError::Unavailable)?
            .name
            .clone();
        self.attach(viewer, version.asset, name, IMPORTS_ROOT, "instantiate")
    }

    pub fn replace(
        &mut self,
        viewer: &mut Viewer,
        target: Target,
        version: PointVersion,
    ) -> Result<(), SceneBridgeError> {
        self.validate_target(viewer, target)?;
        self.available(viewer, version)?;
        if version == target.expected {
            return Err(SceneBridgeError::NoOp);
        }
        self.commit(viewer, "replace", |state| {
            let name = state
                .project
                .assets()
                .get(&version.asset)
                .ok_or(SceneBridgeError::Unavailable)?
                .name
                .clone();
            state
                .project
                .replace_instance(target.node, target.expected.asset, version.asset, name)
                .map_err(|_| SceneBridgeError::StaleTarget)
        })
    }

    pub fn bake(
        &mut self,
        viewer: &mut Viewer,
        brush: &pensieve_brush::BrushViewer,
        target: Target,
        asset: AssetId,
        stack: pensieve_editor::ModifierEvaluator,
    ) -> Result<PointVersion, SceneBridgeError> {
        self.bake_with_mode(
            viewer,
            brush,
            target,
            asset,
            stack,
            pensieve_application::delivery::BakeMode::CompactLogicalDeleted,
        )
    }

    pub fn bake_with_mode(
        &mut self,
        viewer: &mut Viewer,
        brush: &pensieve_brush::BrushViewer,
        target: Target,
        asset: AssetId,
        stack: pensieve_editor::ModifierEvaluator,
        mode: pensieve_application::delivery::BakeMode,
    ) -> Result<PointVersion, SceneBridgeError> {
        self.validate_target(viewer, target)?;
        let before = Self::current(viewer)?;
        let version = viewer
            .bake_with_mode(brush, target, asset, stack, mode)
            .map_err(|error| {
                if let Some(detail) = error.downcast_ref::<pensieve_gpu::AssetError>() {
                    match detail {
                        pensieve_gpu::AssetError::HostBudget(detail) => {
                            return SceneBridgeError::Budget("CPU", *detail);
                        }
                        pensieve_gpu::AssetError::Allocation(
                            pensieve_gpu::AllocationError::Budget(detail),
                        ) => return SceneBridgeError::Budget("GPU", *detail),
                        _ => {}
                    }
                }
                SceneBridgeError::Gpu(error.to_string())
            })?;
        let after = Self::current(viewer)?;
        if before == after {
            return Err(SceneBridgeError::NoOp);
        }
        let pins = Self::pin_detached(viewer, &before, &after)?;
        self.record("replace", before, after, pins);
        Ok(version)
    }

    /// A loader result belongs to this command only. The caller releases the
    /// unbound upload on rejection, just as for a first import.
    pub fn reimport(
        &mut self,
        viewer: &mut Viewer,
        target: Target,
        version: PointVersion,
        path: PathBuf,
    ) -> Result<(), SceneBridgeError> {
        self.validate_target(viewer, target)?;
        let name = path
            .file_name()
            .ok_or(SceneBridgeError::InvalidName)?
            .to_string_lossy()
            .into_owned();
        self.commit_with(
            viewer,
            "reimport",
            |state| {
                state
                    .project
                    .replace_instance(target.node, target.expected.asset, version.asset, name)
                    .map_err(|_| SceneBridgeError::StaleTarget)
            },
            |viewer, state| viewer.apply_reimport(target, version, path, state),
        )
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
        let previous = viewer.scene_state();
        if viewer.versions().contains_key(&version.asset) {
            return Err(SceneBridgeError::NoOp);
        }
        Self::publish(viewer, &mut self.fail_next_publish, |viewer| {
            viewer.import(version, name)
        })?;
        // Import only adds edges. No historical ownership is needed until undo.
        let after = viewer.scene_state().expect("import mounted the scene");
        let before = previous.unwrap_or_else(|| {
            let mut empty = after.clone();
            empty
                .project
                .remove_node(after.selected.expect("import selects its instance"))
                .expect("new instance has no children");
            empty.selected = None;
            empty.preview = None;
            empty
        });
        self.record("import-attach", before, after, BTreeMap::new());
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

    fn next_group_name(state: &SceneState) -> String {
        let mut next = 0_u64;
        let originals = state.project.nodes().values().map(|node| &node.name);
        for name in originals.chain(state.names.values()) {
            let Some(number) = name.strip_prefix("Group ") else {
                continue;
            };
            if let Ok(number) = number.parse::<u64>() {
                next = next.max(number);
            }
        }
        format!("Group {}", u128::from(next) + 1)
    }

    pub fn new_group(&mut self, viewer: &mut Viewer) -> Result<SceneNodeId, SceneBridgeError> {
        self.commit(viewer, "new-group", |state| {
            let parent = Self::insertion_parent(state)?;
            let id = SceneNodeId(state.next_node);
            state.next_node = state
                .next_node
                .checked_add(1)
                .ok_or(SceneBridgeError::NoOp)?;
            state
                .project
                .add_node(
                    id,
                    SceneNode {
                        name: Self::next_group_name(state),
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
        if viewer
            .project()
            .and_then(|p| p.nodes().get(&id))
            .is_some_and(|n| n.parent == Some(parent))
        {
            return self.reorder(viewer, id, index);
        }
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

    /// Apply one relative TRS delta to a deduplicated set of transform roots.
    /// All validation and matrix inversion happens before the single publish,
    /// so a singular parent rejects the complete batch without a partial edit.
    pub fn transform_many(
        &mut self,
        viewer: &mut Viewer,
        ids: impl IntoIterator<Item = SceneNodeId>,
        space: TransformSpace,
        delta: Transform,
    ) -> Result<(), SceneBridgeError> {
        delta
            .validate()
            .map_err(|_| SceneBridgeError::InvalidTransform)?;
        let selected = ids.into_iter().collect::<BTreeSet<_>>();
        if selected.is_empty() {
            return Err(SceneBridgeError::NoOp);
        }
        self.commit(viewer, "transform", |state| {
            if let Some(id) = selected.iter().find(|id| Self::protected(**id)) {
                return Err(SceneBridgeError::ProtectedNode(*id));
            }
            let mut roots = selected.clone();
            for id in &selected {
                let mut parent = state
                    .project
                    .nodes()
                    .get(id)
                    .ok_or(SceneBridgeError::MissingNode(*id))?
                    .parent;
                while let Some(ancestor) = parent {
                    if selected.contains(&ancestor) {
                        roots.remove(id);
                        break;
                    }
                    parent = state
                        .project
                        .nodes()
                        .get(&ancestor)
                        .ok_or(SceneBridgeError::MissingNode(ancestor))?
                        .parent;
                }
            }
            let delta_matrix = Mat4::from_scale_rotation_translation(
                Vec3::from_array(delta.scale),
                Quat::from_array(delta.rotation_xyzw).normalize(),
                Vec3::from_array(delta.translation),
            );
            let mut world_cache = BTreeMap::new();
            for id in &roots {
                let node = state
                    .project
                    .nodes()
                    .get(id)
                    .ok_or(SceneBridgeError::MissingNode(*id))?;
                if !matches!(node.kind, NodeKind::Group | NodeKind::Instance(_)) {
                    return Err(SceneBridgeError::TransformTarget(*id));
                }
                let mut parent = node.parent;
                while let Some(ancestor) = parent {
                    let matrix = local_matrix(state, ancestor)?;
                    if !matrix.is_finite() || matrix.determinant().abs() <= 1e-8 {
                        return Err(SceneBridgeError::SingularTransform(ancestor));
                    }
                    parent = state
                        .project
                        .nodes()
                        .get(&ancestor)
                        .ok_or(SceneBridgeError::MissingNode(ancestor))?
                        .parent;
                }
                let parent_world = node
                    .parent
                    .map(|parent| world_matrix(state, parent, &mut world_cache))
                    .transpose()?
                    .unwrap_or(Mat4::IDENTITY);
                if !parent_world.is_finite() || parent_world.determinant().abs() <= 1e-8 {
                    return Err(SceneBridgeError::SingularTransform(
                        node.parent.unwrap_or(*id),
                    ));
                }
                let world = world_matrix(state, *id, &mut world_cache)?;
                if !world.is_finite() || world.determinant().abs() <= 1e-8 {
                    return Err(SceneBridgeError::SingularTransform(*id));
                }
            }
            for id in roots {
                let current_world = world_matrix(state, id, &mut world_cache)?;
                let updated_world = match space {
                    TransformSpace::World => delta_matrix * current_world,
                    TransformSpace::Local => {
                        let local = local_matrix(state, id)?;
                        let updated_local = local * delta_matrix;
                        let parent = state
                            .project
                            .nodes()
                            .get(&id)
                            .and_then(|node| node.parent)
                            .map(|parent| world_matrix(state, parent, &mut world_cache))
                            .transpose()?
                            .unwrap_or(Mat4::IDENTITY);
                        parent * updated_local
                    }
                };
                let parent = state
                    .project
                    .nodes()
                    .get(&id)
                    .and_then(|node| node.parent)
                    .map(|parent| world_matrix(state, parent, &mut world_cache))
                    .transpose()?
                    .unwrap_or(Mat4::IDENTITY);
                if !parent.is_finite() || parent.determinant().abs() <= 1e-8 {
                    return Err(SceneBridgeError::SingularTransform(
                        state
                            .project
                            .nodes()
                            .get(&id)
                            .and_then(|node| node.parent)
                            .unwrap_or(id),
                    ));
                }
                let updated_local = parent.inverse() * updated_world;
                if !updated_local.is_finite() || updated_local.determinant().abs() <= 1e-8 {
                    return Err(SceneBridgeError::InvalidTransform);
                }
                let (scale, rotation, translation) = updated_local.to_scale_rotation_translation();
                let local = LocalTransform::from_trs(
                    translation.to_array(),
                    rotation.to_array(),
                    scale.to_array(),
                )
                .ok_or(SceneBridgeError::InvalidTransform)?;
                match state
                    .project
                    .nodes()
                    .get(&id)
                    .ok_or(SceneBridgeError::MissingNode(id))?
                    .kind
                {
                    NodeKind::Group => {
                        state.node_transforms.insert(id, local);
                    }
                    NodeKind::Instance(_) => {
                        let mut instance = *state
                            .project
                            .instance(id)
                            .map_err(|_| SceneBridgeError::TransformTarget(id))?;
                        instance.local = local;
                        state
                            .project
                            .set_instance(id, instance)
                            .map_err(|_| SceneBridgeError::TransformTarget(id))?;
                    }
                    _ => unreachable!(),
                }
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
        if ids.is_empty() {
            return Err(SceneBridgeError::NoOp);
        }
        self.commit(viewer, "delete", |state| {
            let mut delete = ids.clone();
            for &id in &ids {
                if Self::protected(id) {
                    return Err(SceneBridgeError::ProtectedNode(id));
                }
                Self::node(&state.project, id)?;
            }
            // Single groups own their subtree. Multi-selection deletes only
            // explicitly selected nodes, preserving the selection contract.
            let mut ordered = Vec::new();
            for (id, node) in state.project.preorder() {
                if node.parent.is_some_and(|parent| delete.contains(&parent))
                    && !delete.contains(&id)
                {
                    if ids.len() > 1 {
                        return Err(SceneBridgeError::Graph(format!(
                            "Referenced descendant {}",
                            id.0
                        )));
                    }
                    delete.insert(id);
                }
                if delete.contains(&id) {
                    ordered.push(id);
                }
            }
            for id in ordered.into_iter().rev() {
                state
                    .project
                    .remove_node(id)
                    .map_err(|error| SceneBridgeError::Graph(error.to_string()))?;
                state.hidden_groups.remove(&id);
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
        self.attach(viewer, asset, name.into(), parent, "import-attach")
    }

    fn attach(
        &mut self,
        viewer: &mut Viewer,
        asset: AssetId,
        name: String,
        parent: SceneNodeId,
        label: &'static str,
    ) -> Result<SceneNodeId, SceneBridgeError> {
        if !viewer.versions().contains_key(&asset) {
            return Err(SceneBridgeError::Gpu(format!(
                "asset {} is not published",
                asset.0
            )));
        }
        self.commit(viewer, label, |state| {
            Self::node(&state.project, parent)?;
            if name.trim().is_empty() || name.chars().count() > 128 {
                return Err(SceneBridgeError::InvalidName);
            }
            let id = SceneNodeId(state.next_node);
            state.next_node = state
                .next_node
                .checked_add(1)
                .ok_or(SceneBridgeError::NoOp)?;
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
        self.replay(viewer, true)
    }

    pub fn redo(&mut self, viewer: &mut Viewer) -> Result<bool, SceneBridgeError> {
        self.replay(viewer, false)
    }

    fn replay(&mut self, viewer: &mut Viewer, undo: bool) -> Result<bool, SceneBridgeError> {
        self.ensure_writable()?;
        let (before, after) = if undo {
            let Some(tx) = self.cursor.checked_sub(1).and_then(|i| self.history.get(i)) else {
                return Ok(false);
            };
            (&tx.after, &tx.before)
        } else {
            let Some(tx) = self.history.get(self.cursor) else {
                return Ok(false);
            };
            (&tx.before, &tx.after)
        };
        let pins = Self::pin_detached(viewer, before, after)?;
        Self::publish(viewer, &mut self.fail_next_publish, |viewer| {
            viewer.apply_scene_state(after)
        })?;
        Self::reconcile(&mut self.pins, after, pins);
        if undo {
            self.cursor -= 1;
        } else {
            self.cursor += 1;
        }
        Ok(true)
    }
}

impl From<AssetError> for SceneBridgeError {
    fn from(error: AssetError) -> Self {
        Self::Gpu(error.to_string())
    }
}

fn local_matrix(state: &SceneState, id: SceneNodeId) -> Result<Mat4, SceneBridgeError> {
    let node = state
        .project
        .nodes()
        .get(&id)
        .ok_or(SceneBridgeError::MissingNode(id))?;
    match node.kind {
        NodeKind::Group => Ok(state
            .node_transforms
            .get(&id)
            .copied()
            .unwrap_or_default()
            .matrix()),
        NodeKind::Instance(_) => Ok(state
            .project
            .instance(id)
            .map_err(|_| SceneBridgeError::TransformTarget(id))?
            .local
            .matrix()),
        _ => Err(SceneBridgeError::TransformTarget(id)),
    }
}

fn world_matrix(
    state: &SceneState,
    id: SceneNodeId,
    cache: &mut BTreeMap<SceneNodeId, Mat4>,
) -> Result<Mat4, SceneBridgeError> {
    if let Some(matrix) = cache.get(&id) {
        return Ok(*matrix);
    }
    let node = state
        .project
        .nodes()
        .get(&id)
        .ok_or(SceneBridgeError::MissingNode(id))?;
    let local = local_matrix(state, id)?;
    let world = match node.parent {
        Some(parent) => world_matrix(state, parent, cache)? * local,
        None => local,
    };
    cache.insert(id, world);
    Ok(world)
}

#[cfg(test)]
#[allow(dead_code)]
mod tests {
    use super::*;
    use pensieve_application::viewer::{SCENE_ROOT, SceneState};
    use pensieve_scene::{AssetId, Project, SceneId};

    fn nested_state() -> SceneState {
        let mut project = Project::new(SceneId(1));
        let group = SceneNodeId(3);
        let instance = SceneNodeId(4);
        project
            .add_node(
                SCENE_ROOT,
                SceneNode {
                    name: "root".into(),
                    parent: None,
                    kind: NodeKind::Group,
                },
            )
            .unwrap();
        project
            .add_node(
                group,
                SceneNode {
                    name: "group".into(),
                    parent: Some(SCENE_ROOT),
                    kind: NodeKind::Group,
                },
            )
            .unwrap();
        project.add_asset(AssetId(1), "model").unwrap();
        project
            .add_node(
                instance,
                SceneNode {
                    name: "instance".into(),
                    parent: Some(group),
                    kind: NodeKind::Instance(AssetId(1)),
                },
            )
            .unwrap();
        let mut node_transforms = BTreeMap::new();
        node_transforms.insert(
            group,
            LocalTransform::from_trs([2., 0., 0.], [0., 0., 0., 1.], [1.; 3]).unwrap(),
        );
        SceneState {
            project,
            selected: Some(instance),
            preview: Some(instance),
            hidden_groups: BTreeSet::new(),
            names: BTreeMap::new(),
            next_node: 5,
            node_transforms,
        }
    }

    #[test]
    fn nested_world_matrix_round_trips_local_transform() {
        let state = nested_state();
        let mut cache = BTreeMap::new();
        let world = world_matrix(&state, SceneNodeId(4), &mut cache).unwrap();
        assert!((world.transform_point3(Vec3::ZERO).x - 2.).abs() < 1e-6);
        let (scale, rotation, translation) = world.to_scale_rotation_translation();
        assert!(
            LocalTransform::from_trs(
                translation.to_array(),
                rotation.to_array(),
                scale.to_array()
            )
            .is_some()
        );
    }

    #[test]
    fn singular_parent_is_detectable_before_a_batch_publish() {
        let mut state = nested_state();
        state.node_transforms.insert(
            SceneNodeId(3),
            LocalTransform::from_trs([0.; 3], [0., 0., 0., 1.], [0., 1., 1.]).unwrap(),
        );
        let mut cache = BTreeMap::new();
        let parent = world_matrix(&state, SceneNodeId(3), &mut cache).unwrap();
        assert!(parent.determinant().abs() <= 1e-8);
    }
}
