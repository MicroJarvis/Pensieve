//! A session owns the scene and its active edit target. Group switches belong to the
//! session, while each model keeps its own visibility on the live Project.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
mod merge;
mod versions;
pub use merge::{MergeHistory, MergeInput, MergeStorage, MergeTarget};
pub use versions::{AssetAction, AssetCard, AssetState, Origin, Target, Version};

use pensieve_gpu::{AssetError, Gpu};
pub use pensieve_scene::{
    AssetId, LocalTransform, Mat4, NodeKind, PointVersion, Project, SceneNode, SceneNodeId,
};
use pensieve_scene::{EvaluatedScene, GraphError, ObjectId, SceneId};
use pensieve_viewport::{ModelRequest, ModelRequestError};

/// The two graph nodes owned by the Studio document shell.
pub const SCENE_ROOT: SceneNodeId = SceneNodeId(1);
pub const IMPORTS_ROOT: SceneNodeId = SceneNodeId(2);
const ROOT: SceneNodeId = SCENE_ROOT;
const IMPORTS: SceneNodeId = IMPORTS_ROOT;

pub struct Viewer {
    identity: Arc<()>,
    last_merged: u64,
    versions: BTreeMap<AssetId, Version>,
    next_node: u64,
    replacements: BTreeMap<SceneNodeId, u64>,
    gpu: Arc<Gpu>,
    active: Option<SceneId>,
    selected: Option<SceneNodeId>,
    preview: Option<SceneNodeId>,
    hidden_groups: BTreeSet<SceneNodeId>,
    scene_names: BTreeMap<SceneNodeId, String>,
    node_transforms: BTreeMap<SceneNodeId, LocalTransform>,
    view_visibility: BTreeMap<SceneNodeId, bool>,
    solo_snapshot: Option<BTreeMap<SceneNodeId, bool>>,
    solo_node: Option<SceneNodeId>,
}

/// Complete CPU state required by the Studio scene transaction layer.
///
/// The graph is cloned before a transaction is attempted. This lets the UI
/// validate all graph edges and selection references before publishing one
/// replacement to the GPU. `next_node` is monotonic across undo and redo so a
/// deleted node ID is never reused by a later edit.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneState {
    pub project: Project,
    pub selected: Option<SceneNodeId>,
    pub preview: Option<SceneNodeId>,
    pub hidden_groups: BTreeSet<SceneNodeId>,
    pub names: BTreeMap<SceneNodeId, String>,
    pub next_node: u64,
    pub node_transforms: BTreeMap<SceneNodeId, LocalTransform>,
}

/// Metadata needed to rebind a disk asset to the live GPU asset table. The
/// point payload is already resident in `AssetStore` when this record is
/// consumed, so no disk path or mutable project handle crosses the boundary.
#[derive(Clone, Debug)]
pub struct PersistedAsset {
    pub version: PointVersion,
    pub parent: Option<PointVersion>,
    pub sources: Vec<PointVersion>,
}

pub struct Row<'a> {
    pub id: SceneNodeId,
    pub node: &'a SceneNode,
    pub name: &'a str,
    pub depth: usize,
    pub visible: bool,
    pub effective: bool,
}

pub struct AssetInfo<'a> {
    pub name: &'a str,
    pub version: PointVersion,
    pub points: usize,
    pub sh_count: usize,
    pub bytes: u64,
    pub sources: Vec<PointVersion>,
}

impl Viewer {
    pub fn new(gpu: Gpu) -> Self {
        Self {
            gpu: Arc::new(gpu),
            identity: Arc::new(()),
            // Regular uploads start at 1 and are limited to u32::MAX rows.
            last_merged: u32::MAX as u64,
            versions: Default::default(),
            next_node: 3,
            replacements: Default::default(),
            active: None,
            selected: None,
            preview: None,
            hidden_groups: BTreeSet::new(),
            scene_names: BTreeMap::new(),
            node_transforms: BTreeMap::new(),
            view_visibility: BTreeMap::new(),
            solo_snapshot: None,
            solo_node: None,
        }
    }
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Capture the scene and all Studio-owned scene presentation state.
    pub fn scene_state(&self) -> Option<SceneState> {
        Some(SceneState {
            project: self.project()?.clone(),
            selected: self.selected,
            preview: self.preview,
            hidden_groups: self.hidden_groups.clone(),
            names: self.scene_names.clone(),
            next_node: self.next_node,
            node_transforms: self.node_transforms.clone(),
        })
    }

    /// Publish a previously validated scene state in one GPU graph swap.
    ///
    /// Asset references are checked before the swap. Selection and visibility
    /// state are changed only after `replace_scene` succeeds, so a rejected
    /// upload or binding cannot leave a half-applied UI transaction.
    pub fn apply_scene_state(&mut self, state: &SceneState) -> Result<(), AssetError> {
        for asset in state.project.referenced_assets() {
            if let Some(registered) = self.versions.get(&asset) {
                self.resolve(registered.version)?;
            } else if self.gpu.asset_store().get(asset).is_none() {
                return Err(AssetError::Missing(asset));
            }
        }
        // Version metadata outlives individual attachments, including imports
        // added after this history snapshot was taken.
        let mut graph = state.project.clone();
        if let Some(current) = self.project() {
            for (&id, asset) in current.assets() {
                if !graph.assets().contains_key(&id) {
                    graph.add_asset(id, asset.name.clone())?;
                }
            }
        }
        // Removal and rebinding invalidate outstanding targets, even when
        // history later restores the same node and version (A -> B -> A).
        let mut changes = Vec::new();
        if let Some(current) = self.project() {
            for (&id, old) in current.nodes() {
                if matches!(old.kind, NodeKind::Instance(_))
                    && graph.nodes().get(&id).map(|node| node.kind) != Some(old.kind)
                {
                    let generation = self
                        .replacements
                        .get(&id)
                        .copied()
                        .unwrap_or(0)
                        .checked_add(1)
                        .ok_or_else(|| {
                            AssetError::Upload("reference generation exhausted".into())
                        })?;
                    changes.push((id, generation));
                }
            }
        }
        // `replace_scene` changes only document data. Keep presentation state
        // across undo and redo, then discard entries for nodes that vanished.
        // This prevents document replay from consuming eye or solo state.
        let view_visibility = self.view_visibility.clone();
        let solo_snapshot = self.solo_snapshot.clone();
        let solo_node = self.solo_node;
        self.edit()?.replace_scene(graph)?;
        self.replacements.extend(changes);
        let ids = state.project.nodes();
        self.selected = state.selected.filter(|id| ids.contains_key(id));
        self.preview = state.preview.filter(|id| {
            ids.get(id)
                .is_some_and(|node| matches!(node.kind, NodeKind::Instance(_)))
        });
        self.hidden_groups = state
            .hidden_groups
            .iter()
            .copied()
            .filter(|id| ids.get(id).is_some_and(|node| node.kind == NodeKind::Group))
            .collect();
        self.node_transforms = state
            .node_transforms
            .iter()
            .filter(|(id, _)| ids.get(id).is_some_and(|node| node.kind == NodeKind::Group))
            .map(|(id, transform)| (*id, *transform))
            .collect();
        self.scene_names = state
            .names
            .iter()
            .filter(|(id, name)| {
                ids.contains_key(id) && !name.is_empty() && name.chars().count() <= 128
            })
            .map(|(id, name)| (*id, name.clone()))
            .collect();
        self.next_node = self.next_node.max(state.next_node);
        let existing = ids
            .iter()
            .filter_map(|(&id, node)| {
                matches!(node.kind, NodeKind::Group | NodeKind::Instance(_)).then_some(id)
            })
            .collect::<BTreeSet<_>>();
        self.view_visibility = view_visibility
            .into_iter()
            .filter(|(id, _)| existing.contains(id))
            .collect();
        self.solo_snapshot = solo_snapshot.map(|snapshot| {
            snapshot
                .into_iter()
                .filter(|(id, _)| existing.contains(id))
                .collect()
        });
        self.solo_node = solo_node.filter(|id| existing.contains(id));
        if self.solo_node.is_none() {
            self.solo_snapshot = None;
        }
        Ok(())
    }

    /// A training worker may render and publish but cannot mutate the scene.
    pub fn share_gpu(&self) -> Arc<Gpu> {
        self.gpu.clone()
    }
    /// A live training lease excludes mutations until the snapshot is locked.
    pub fn training_unlocked(&self) -> bool {
        Arc::strong_count(&self.gpu) > 1
    }

    /// End the session without carrying version metadata into the next project.
    pub fn close_scene(&mut self) -> Result<(), AssetError> {
        if let Some(scene) = self.active {
            self.edit()?.remove_scene(scene)?;
        }
        self.active = None;
        self.selected = None;
        self.preview = None;
        self.versions.clear();
        self.hidden_groups.clear();
        self.scene_names.clear();
        self.node_transforms.clear();
        self.clear_view_overrides();
        self.replacements.clear();
        Ok(())
    }

    /// Mount one fully validated disk scene after its point payloads have been
    /// uploaded. All graph edges and payload identities are checked before the
    /// current scene is released. The caller therefore has a safe preflight
    /// point for preserving the current editor on malformed input.
    #[allow(clippy::too_many_arguments)]
    pub fn mount_persisted(
        &mut self,
        project: Project,
        assets: impl IntoIterator<Item = PersistedAsset>,
        selected: Option<SceneNodeId>,
        preview: Option<SceneNodeId>,
        hidden_groups: BTreeSet<SceneNodeId>,
        names: BTreeMap<SceneNodeId, String>,
        node_transforms: BTreeMap<SceneNodeId, LocalTransform>,
        next_node: u64,
    ) -> Result<(), AssetError> {
        let records = assets
            .into_iter()
            .map(|asset| {
                self.gpu
                    .asset_store()
                    .get(asset.version.asset)
                    .filter(|host| host.points().version() == asset.version)
                    .ok_or(AssetError::Missing(asset.version.asset))?;
                let origin = if asset.sources.is_empty() {
                    Origin::Import
                } else {
                    Origin::Merge {
                        sources: asset.sources,
                    }
                };
                let record = Version::new(&self.gpu, asset.version, asset.parent, origin)?;
                Ok((asset.version.asset, record))
            })
            .collect::<Result<Vec<_>, AssetError>>()?;
        let referenced = project.referenced_assets().collect::<BTreeSet<_>>();
        if referenced
            .iter()
            .any(|asset| !records.iter().any(|(id, _)| id == asset))
        {
            return Err(AssetError::Upload(
                "persisted scene references a missing asset".into(),
            ));
        }
        let graph = project;
        for id in selected.iter().copied().chain(preview.iter().copied()) {
            if !graph.nodes().contains_key(&id) {
                return Err(AssetError::Upload(
                    "persisted selection references a missing node".into(),
                ));
            }
        }
        let hidden_groups = hidden_groups
            .into_iter()
            .filter(|id| {
                graph
                    .nodes()
                    .get(id)
                    .is_some_and(|node| node.kind == NodeKind::Group)
            })
            .collect::<BTreeSet<_>>();
        let names = names
            .into_iter()
            .filter(|(id, name)| graph.nodes().contains_key(id) && !name.is_empty())
            .collect::<BTreeMap<_, _>>();
        let node_transforms = node_transforms
            .into_iter()
            .filter(|(id, _)| {
                graph
                    .nodes()
                    .get(id)
                    .is_some_and(|node| node.kind == NodeKind::Group)
            })
            .collect::<BTreeMap<_, _>>();
        if self.active.is_some() {
            self.close_scene()?;
        }
        self.edit()?.add_scene(graph.clone())?;
        self.active = Some(graph.scene_id());
        self.versions = records.into_iter().collect();
        self.selected = selected.filter(|id| graph.nodes().contains_key(id));
        self.preview = preview.filter(|id| {
            graph
                .nodes()
                .get(id)
                .is_some_and(|node| matches!(node.kind, NodeKind::Instance(_)))
        });
        self.hidden_groups = hidden_groups;
        self.scene_names = names;
        self.node_transforms = node_transforms;
        self.next_node = self.next_node.max(next_node);
        Ok(())
    }

    /// Reclaim detached point payloads after a transactional scene switch.
    /// The UI uses this only after all scene references have been removed.
    pub fn collect_released_assets(&mut self) {
        if let Some(gpu) = Arc::get_mut(&mut self.gpu) {
            gpu.collect_assets();
        }
    }

    fn edit(&mut self) -> Result<&mut Gpu, AssetError> {
        Arc::get_mut(&mut self.gpu)
            .ok_or_else(|| AssetError::Upload("training still active".into()))
    }
    pub fn project(&self) -> Option<&Project> {
        self.gpu.scene(self.active?).ok()
    }

    pub fn selected(&self) -> Option<SceneNodeId> {
        self.selected
    }

    /// Clear the edit target without changing scene data or the preview camera.
    pub fn clear_selected(&mut self) {
        self.selected = None;
    }

    pub fn preview(&self) -> Option<SceneNodeId> {
        self.preview
    }

    /// Preflight the complete deletion against a copy of the scene graph.
    /// A fixed node or an unselected child must not leave a partial edit.
    pub fn remove_selected(&mut self, ids: &BTreeSet<SceneNodeId>) -> Result<(), AssetError> {
        for &id in ids {
            self.node(id)?;
            if matches!(id, ROOT | IMPORTS) {
                return Err(AssetError::Upload("system group is fixed".into()));
            }
        }
        if let Some(mut graph) = self.project().cloned() {
            let order: Vec<_> = self
                .rows()
                .into_iter()
                .rev()
                .map(|row| row.id)
                .filter(|id| ids.contains(id))
                .collect();
            for &id in &order {
                graph.remove_node(id)?;
            }
            for id in order {
                self.remove(id)?;
            }
        }
        Ok(())
    }

    pub fn activate(&mut self, version: PointVersion) -> Result<(), AssetError> {
        self.import(version, format!("PLY {}", version.asset.0))
    }

    /// Only commit selection after validating the published version and all
    /// scene edges. Repeated progress polls must never reset a user's choice.
    pub fn import(&mut self, version: PointVersion, name: String) -> Result<(), AssetError> {
        let asset = version.asset;
        if self.versions.contains_key(&asset) {
            self.resolve(version)?;
            return Ok(());
        }
        let source = Version::new(self.gpu(), version, None, Origin::Import)?;
        if name.trim().is_empty() {
            return Err(AssetError::Upload("empty asset name".into()));
        }
        let next = self.advance()?;
        let id = if let Some(scene) = self.active {
            let project = self.gpu.scene(scene)?;
            let (id, parent) = self.insertion(project);
            self.edit()?.add_model(scene, id, parent, asset, name)?;
            id
        } else {
            let scene = SceneId(asset.0);
            let mut project = Project::new(scene);
            project.add_node(ROOT, group("Models", None))?;
            project.add_node(IMPORTS, group("Imports", Some(ROOT)))?;
            let id = SceneNodeId(self.next_node);
            project.add_asset(asset, name.clone())?;
            project.add_node(
                id,
                SceneNode {
                    name,
                    kind: NodeKind::Instance(asset),
                    parent: Some(IMPORTS),
                },
            )?;
            self.edit()?.add_scene(project)?;
            self.active = Some(scene);
            id
        };
        self.versions.insert(asset, source);
        self.next_node = next;
        self.select(id)
    }

    // IDs are monotonic across deletion. Insert into the selected group or
    // alongside the selected model.
    fn insertion(&self, project: &Project) -> (SceneNodeId, SceneNodeId) {
        let selected = self.selected.unwrap_or(ROOT);
        let node = &project.nodes()[&selected];
        let parent = if node.kind == NodeKind::Group {
            selected
        } else {
            node.parent.unwrap_or(ROOT)
        };
        (SceneNodeId(self.next_node), parent)
    }

    pub fn add_group(&mut self) -> Result<(), AssetError> {
        if let Some(scene) = self.active {
            let next = self.advance()?;
            let (id, parent) = self.insertion(self.gpu.scene(scene)?);
            self.edit()?
                .add_node(scene, id, group(&format!("Group {}", id.0), Some(parent)))?;
            self.next_node = next;
            self.select(id)?;
        }
        Ok(())
    }

    fn node(&self, id: SceneNodeId) -> Result<&SceneNode, AssetError> {
        self.project()
            .and_then(|p| p.nodes().get(&id))
            .ok_or_else(|| GraphError::Missing(ObjectId::Node(id)).into())
    }

    pub fn select(&mut self, id: SceneNodeId) -> Result<(), AssetError> {
        if matches!(self.node(id)?.kind, NodeKind::Instance(_)) {
            self.preview = Some(id);
        }
        self.selected = Some(id);
        Ok(())
    }

    pub fn set_node_visible(&mut self, id: SceneNodeId, visible: bool) -> Result<(), AssetError> {
        match self.node(id)?.kind {
            NodeKind::Group => {
                if visible {
                    self.hidden_groups.remove(&id);
                } else {
                    self.hidden_groups.insert(id);
                }
            }
            _ => {
                let scene = self.active.expect("validated node");
                let mut state = *self.gpu.scene(scene)?.instance(id)?;
                state.visible = visible;
                self.edit()?.set_instance(scene, id, state)?;
            }
        }
        Ok(())
    }

    /// Change the effective viewport visibility without touching the document,
    /// dirty state, or undo history. Local eye values remain available in rows.
    pub fn set_view_visibility(
        &mut self,
        id: SceneNodeId,
        visible: bool,
    ) -> Result<(), AssetError> {
        let node = self.node(id)?;
        match node.kind {
            NodeKind::Group | NodeKind::Instance(_) => {
                self.view_visibility.insert(id, visible);
            }
            NodeKind::Camera | NodeKind::CropVolume => {
                return Err(AssetError::Upload("unsupported visibility target".into()));
            }
        }
        Ok(())
    }

    pub fn toggle_solo(&mut self, id: SceneNodeId) -> Result<(), AssetError> {
        let node = self.node(id)?.clone();
        if let Some(solo_node) = self.solo_node {
            if solo_node == id {
                if let Some(visibility) = self.solo_snapshot.take() {
                    self.view_visibility = visibility;
                }
                self.solo_node = None;
                return Ok(());
            }
            self.view_visibility = self.solo_visibility(id, &node)?;
            self.solo_node = Some(id);
            return Ok(());
        }
        self.solo_snapshot = Some(self.view_visibility.clone());
        self.view_visibility = self.solo_visibility(id, &node)?;
        self.solo_node = Some(id);
        Ok(())
    }

    fn solo_visibility(
        &self,
        id: SceneNodeId,
        node: &SceneNode,
    ) -> Result<BTreeMap<SceneNodeId, bool>, AssetError> {
        let project = self
            .project()
            .ok_or_else(|| AssetError::Upload("scene is not mounted".into()))?;
        let mut visibility = project
            .nodes()
            .iter()
            .filter_map(|(&node_id, node)| {
                matches!(node.kind, NodeKind::Group | NodeKind::Instance(_))
                    .then_some((node_id, false))
            })
            .collect::<BTreeMap<_, _>>();
        visibility.insert(id, true);
        if node.kind == NodeKind::Group {
            for (candidate, candidate_node) in project.preorder() {
                let mut parent = candidate_node.parent;
                while let Some(ancestor) = parent {
                    if ancestor == id {
                        if matches!(candidate_node.kind, NodeKind::Group | NodeKind::Instance(_)) {
                            visibility.insert(candidate, true);
                        }
                        break;
                    }
                    parent = project.nodes().get(&ancestor).and_then(|item| item.parent);
                }
            }
        }
        let mut parent = node.parent;
        while let Some(group) = parent {
            visibility.insert(group, true);
            parent = project.nodes().get(&group).and_then(|item| item.parent);
        }
        Ok(visibility)
    }

    pub fn restore_all_view_visibility(&mut self) {
        self.clear_view_overrides();
    }

    pub fn clear_view_overrides(&mut self) {
        self.view_visibility.clear();
        self.solo_snapshot = None;
        self.solo_node = None;
    }

    pub fn has_view_overrides(&self) -> bool {
        !self.view_visibility.is_empty() || self.solo_snapshot.is_some()
    }

    pub fn effective_visibility(&self, id: SceneNodeId) -> bool {
        self.rows()
            .into_iter()
            .find(|row| row.id == id)
            .is_some_and(|row| row.effective)
    }

    pub fn eye_visible(&self, id: SceneNodeId) -> bool {
        self.view_visibility.get(&id).copied().unwrap_or_else(|| {
            self.rows()
                .into_iter()
                .find(|row| row.id == id)
                .is_some_and(|row| row.visible)
        })
    }

    pub fn all_effectively_hidden(&self) -> bool {
        let instances = self
            .rows()
            .into_iter()
            .filter(|row| matches!(row.node.kind, NodeKind::Instance(_)))
            .collect::<Vec<_>>();
        !instances.is_empty() && instances.iter().all(|row| !row.effective)
    }

    pub fn node_transform(&self, id: SceneNodeId) -> Option<LocalTransform> {
        let project = self.project()?;
        let node = project.nodes().get(&id)?;
        match node.kind {
            NodeKind::Instance(_) => project.instance(id).ok().map(|state| state.local),
            NodeKind::Group => Some(self.node_transforms.get(&id).copied().unwrap_or_default()),
            _ => None,
        }
    }

    pub fn world_matrix(&self, id: SceneNodeId) -> Option<Mat4> {
        let project = self.project()?;
        let node = project.nodes().get(&id)?;
        let local = self.node_transform(id)?.matrix();
        Some(node.parent.map_or(local, |parent| {
            self.world_matrix(parent).unwrap_or(Mat4::IDENTITY) * local
        }))
    }

    pub fn parent_world_matrix(&self, id: SceneNodeId) -> Option<Mat4> {
        let parent = self.project()?.nodes().get(&id)?.parent?;
        self.world_matrix(parent)
    }

    pub fn set_group_transform(
        &mut self,
        id: SceneNodeId,
        transform: LocalTransform,
    ) -> Result<(), AssetError> {
        let node = self.node(id)?;
        if node.kind != NodeKind::Group {
            return Err(AssetError::Upload("transform target is not a group".into()));
        }
        self.node_transforms.insert(id, transform);
        Ok(())
    }

    pub fn set_node_transform(
        &mut self,
        id: SceneNodeId,
        transform: LocalTransform,
    ) -> Result<(), AssetError> {
        let node = self.node(id)?;
        match node.kind {
            NodeKind::Group => self.set_group_transform(id, transform),
            NodeKind::Instance(_) => {
                let scene = self
                    .active
                    .ok_or_else(|| AssetError::Upload("scene is not mounted".into()))?;
                let mut state = *self.gpu.scene(scene)?.instance(id)?;
                state.local = transform;
                self.edit()?.set_instance(scene, id, state)
            }
            _ => Err(AssetError::Upload(
                "transform target is not editable".into(),
            )),
        }
    }

    pub fn visible(&self) -> Option<bool> {
        Some(self.eye_visible(self.preview?))
    }

    pub fn set_visible(&mut self, visible: bool) -> Result<(), AssetError> {
        if let Some(id) = self.preview {
            self.set_node_visible(id, visible)?;
        }
        Ok(())
    }

    pub fn rows(&self) -> Vec<Row<'_>> {
        let Some(project) = self.project() else {
            return Vec::new();
        };
        let mut rows = Vec::with_capacity(project.nodes().len());
        let mut ancestors = Vec::<(SceneNodeId, bool)>::new();
        for (id, node) in project.preorder() {
            while ancestors.last().map(|a| a.0) != node.parent {
                ancestors.pop();
            }
            let visible = match node.kind {
                NodeKind::Instance(_) => project.instance(id).expect("instance state").visible,
                _ => !self.hidden_groups.contains(&id),
            };
            let view_visible = self.view_visibility.get(&id).copied().unwrap_or(visible);
            let effective = view_visible && ancestors.last().is_none_or(|a| a.1);
            rows.push(Row {
                id,
                node,
                name: self
                    .scene_names
                    .get(&id)
                    .map(String::as_str)
                    .unwrap_or(&node.name),
                depth: ancestors.len(),
                visible,
                effective,
            });
            if node.kind == NodeKind::Group {
                ancestors.push((id, effective));
            }
        }
        rows
    }

    pub fn selected_asset(&self) -> Option<AssetInfo<'_>> {
        let project = self.project()?;
        let NodeKind::Instance(id) = project.nodes().get(&self.selected?)?.kind else {
            return None;
        };
        let host = self.gpu.asset_store().get(id)?;
        let points = host.points();
        Some(AssetInfo {
            name: &project.assets().get(&id)?.name,
            version: points.version(),
            points: points.parameters().len(),
            sh_count: points.parameters().sh_count(),
            bytes: self.gpu.asset_status(id).ok()?.bytes,
            sources: self
                .versions
                .get(&id)
                .map(|record| match &record.origin {
                    Origin::Merge { sources } => sources.clone(),
                    _ => record.parent_version.into_iter().collect(),
                })
                .unwrap_or_default(),
        })
    }

    /// Include all effective nodes, even if the active edit target is hidden.
    pub fn scene_request(&self, size: [u32; 2]) -> Option<ModelRequest> {
        let rows = self.rows();
        if rows.is_empty() {
            return None;
        }
        let nodes = rows
            .into_iter()
            .filter_map(|row| {
                (row.effective && matches!(row.node.kind, NodeKind::Instance(_))).then_some(row.id)
            })
            .collect::<Vec<_>>();
        if nodes.is_empty() {
            return None;
        }
        let mut request = ModelRequest::from_instances(self.project()?, self.preview, nodes, size)?;
        if let Some(scene) = request.instances_mut_for_viewer() {
            for item in scene {
                if let Some(world) = self.world_matrix(item.node) {
                    let (scale, rotation, translation) = world.to_scale_rotation_translation();
                    item.state.local = LocalTransform::from_trs(
                        translation.to_array(),
                        rotation.to_array(),
                        scale.to_array(),
                    )
                    .unwrap_or(item.state.local);
                }
            }
        }
        Some(request)
    }

    /// Build the normal multi-instance request and attach the already
    /// published per-instance evaluations. Every publication is fenced by the
    /// instance's current PointVersion before it reaches the renderer.
    pub fn scene_request_with_evaluated(
        &self,
        size: [u32; 2],
        evaluated: impl IntoIterator<Item = (SceneNodeId, Arc<EvaluatedScene>)>,
    ) -> Option<ModelRequest> {
        let mut request = self.scene_request(size)?;
        let mut fenced = Vec::new();
        for (node, scene) in evaluated {
            let target = self.target(node).ok()?;
            fenced.push((node, target.expected, scene));
        }
        request = request.with_evaluated_instances_for_versions(fenced).ok()?;
        Some(request)
    }

    /// Convenience form for callers that already keyed publications by node.
    pub fn scene_request_with_evaluated_map(
        &self,
        size: [u32; 2],
        evaluated: &BTreeMap<SceneNodeId, Arc<EvaluatedScene>>,
    ) -> Option<ModelRequest> {
        self.scene_request_with_evaluated(
            size,
            evaluated.iter().map(|(&node, scene)| (node, scene.clone())),
        )
    }

    /// Strict scene publication for the Studio frame loop. Every visible
    /// instance must have an evaluation fenced by its current PointVersion.
    /// The caller receives the version error instead of silently falling back
    /// to a resident or source-only request.
    pub fn scene_request_with_evaluated_map_strict(
        &self,
        size: [u32; 2],
        evaluated: &BTreeMap<SceneNodeId, Arc<EvaluatedScene>>,
    ) -> Result<Option<ModelRequest>, ModelRequestError> {
        let Some(mut request) = self.scene_request(size) else {
            return Ok(None);
        };
        let instances = request
            .instances()
            .ok_or(ModelRequestError::WrongAsset)?
            .iter()
            .map(|instance| instance.node)
            .collect::<Vec<_>>();
        for node in instances {
            let scene = evaluated
                .get(&node)
                .ok_or(ModelRequestError::MissingEvaluation(node))?;
            let expected = self
                .target(node)
                .map_err(|_| ModelRequestError::MissingEvaluation(node))?
                .expected;
            request = request.with_instance_evaluated_for_version(node, expected, scene.clone())?;
        }
        Ok(Some(request))
    }

    /// Keep the original resident fast path for one unmodified instance.
    pub fn viewport_request(&self, size: [u32; 2]) -> Option<ModelRequest> {
        let request = self.scene_request(size)?;
        if let [only] = request.instances()?
            && only.state == Default::default()
            && !matches!(self.versions.get(&only.asset)?.origin, Origin::Merge { .. })
            && Some(only.node) == self.preview
            && self
                .project()?
                .nodes()
                .values()
                .filter(|n| matches!(n.kind, NodeKind::Instance(_)))
                .count()
                == 1
        {
            return self.request(size);
        }
        Some(request)
    }

    /// Isolated active-node preview for version comparisons and local tools.
    pub fn request(&self, size: [u32; 2]) -> Option<ModelRequest> {
        let project = self.project()?;
        let id = self.preview?;
        let request = ModelRequest::from_scene(project, id, size)?;
        if !self.effective_visibility(id) {
            return Some(request.cleared());
        }
        Some(request)
    }

    pub fn request_with_evaluated(
        &self,
        size: [u32; 2],
        evaluated: Arc<EvaluatedScene>,
    ) -> Option<ModelRequest> {
        self.request(size)?.with_evaluated(evaluated).ok()
    }

    /// Strict single-instance publication used by Studio even when the scene
    /// has only one visible node. This keeps the single-model path on the same
    /// evaluator and PointVersion fence as the composite path.
    pub fn request_with_evaluated_for_version(
        &self,
        size: [u32; 2],
        node: SceneNodeId,
        expected: PointVersion,
        evaluated: Arc<EvaluatedScene>,
    ) -> Result<Option<ModelRequest>, ModelRequestError> {
        let Some(request) = self.request(size) else {
            return Ok(None);
        };
        let current = self
            .target(node)
            .map_err(|_| ModelRequestError::MissingEvaluation(node))?;
        if current.expected != expected {
            return Err(ModelRequestError::StalePointVersion {
                node,
                expected,
                actual: current.expected,
            });
        }
        if evaluated.source_version() != expected {
            return Err(ModelRequestError::StalePointVersion {
                node,
                expected,
                actual: evaluated.source_version(),
            });
        }
        request
            .with_evaluated(evaluated)
            .map(Some)
            .map_err(|_| ModelRequestError::WrongAsset)
    }
}

fn group(name: &str, parent: Option<SceneNodeId>) -> SceneNode {
    SceneNode {
        name: name.into(),
        kind: NodeKind::Group,
        parent,
    }
}
