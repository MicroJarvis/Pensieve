//! A project owns one scene and the records referenced by its nodes, runs and animations.
//! IDs are unique per collection. Collections are read-only to callers. Every edit
//! validates all affected edges before changing the graph.
//!
//! A run must identify its dataset and asset in that order.
//! ```compile_fail,E0308
//! use pensieve_scene::{AssetId, DatasetId, Project, SceneId, TrainingRunId};
//! let mut project = Project::new(SceneId(1));
//! project.add_training_run(TrainingRunId(1), AssetId(2), DatasetId(3)).unwrap();
//! ```
//!
//! Camera paths reference scene nodes.
//! ```compile_fail,E0308
//! use pensieve_scene::{AnimationId, AssetId, Project, SceneId};
//! let mut project = Project::new(SceneId(1));
//! project.add_animation(AnimationId(1), vec![AssetId(2)]).unwrap();
//! ```
//!
//! Scene and node IDs have different scopes.
//! ```compile_fail,E0308
//! use pensieve_scene::{Project, SceneId};
//! let mut project = Project::new(SceneId(1));
//! project.reparent(SceneId(1), None).unwrap();
//! ```
//!
//! Training and animation records are distinct.
//! ```compile_fail,E0308
//! use pensieve_scene::{Project, SceneId, TrainingRunId};
//! let mut project = Project::new(SceneId(1));
//! project.remove_animation(TrainingRunId(1)).unwrap();
//! ```

use std::collections::BTreeMap;

pub use glam::{DVec2, DVec3, Mat4, Quat, Vec3};

pub mod camera;
mod evaluated;
pub mod modifiers;
pub mod reconstruction;
use camera::Camera;
mod instance;
mod masks;
mod merge;
pub use merge::{MergeMap, SourcePoint};
mod points;
pub use evaluated::EvaluatedScene;
pub use instance::{InstanceState, LocalTransform};
pub use masks::{EditMasks, Mask, MaskError};
pub use pensieve_core::{AnimationId, AssetId, DatasetId, SceneId, SceneNodeId, TrainingRunId};
pub use points::{
    AssetPoints, PointAttributes, PointError, PointRef, PointSnapshot, PointVersion, StablePointId,
    VersionMapping,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Dataset {
    pub name: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Asset {
    pub name: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NodeKind {
    Group,
    Instance(AssetId),
    Camera,
    CropVolume,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneNode {
    pub name: String,
    /// None attaches the node directly to the scene. Only groups can have children.
    pub parent: Option<SceneNodeId>,
    pub kind: NodeKind,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrainingRun {
    pub dataset: DatasetId,
    pub asset: AssetId,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Animation {
    /// Nonempty, ordered camera visits. Revisiting a camera is allowed.
    pub camera_path: Vec<SceneNodeId>,
}

/// Identifies either end of a rejected edit for diagnostics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObjectId {
    Dataset(DatasetId),
    Asset(AssetId),
    Node(SceneNodeId),
    TrainingRun(TrainingRunId),
    Animation(AnimationId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphError {
    Duplicate(ObjectId),
    Missing(ObjectId),
    ExpectedGroup(SceneNodeId),
    ExpectedCamera(SceneNodeId),
    ExpectedInstance(SceneNodeId),
    StaleInstance(SceneNodeId),
    SelfParent(SceneNodeId),
    NoOp,
    Cycle {
        node: SceneNodeId,
        parent: SceneNodeId,
    },
    Referenced {
        target: ObjectId,
        by: ObjectId,
    },
    EmptyCameraPath(AnimationId),
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "project graph error: {self:?}")
    }
}

impl std::error::Error for GraphError {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Project {
    scene_id: SceneId,
    datasets: BTreeMap<DatasetId, Dataset>,
    assets: BTreeMap<AssetId, Asset>,
    nodes: BTreeMap<SceneNodeId, SceneNode>,
    instances: BTreeMap<SceneNodeId, InstanceState>,
    cameras: BTreeMap<SceneNodeId, Camera>,
    training_runs: BTreeMap<TrainingRunId, TrainingRun>,
    animations: BTreeMap<AnimationId, Animation>,
    order: BTreeMap<Option<SceneNodeId>, Vec<SceneNodeId>>,
}

impl Project {
    pub fn new(scene_id: SceneId) -> Self {
        Self {
            scene_id,
            datasets: BTreeMap::new(),
            assets: BTreeMap::new(),
            nodes: BTreeMap::new(),
            instances: BTreeMap::new(),
            cameras: BTreeMap::new(),
            training_runs: BTreeMap::new(),
            animations: BTreeMap::new(),
            order: BTreeMap::new(),
        }
    }

    pub fn scene_id(&self) -> SceneId {
        self.scene_id
    }

    pub fn datasets(&self) -> &BTreeMap<DatasetId, Dataset> {
        &self.datasets
    }

    pub fn assets(&self) -> &BTreeMap<AssetId, Asset> {
        &self.assets
    }

    pub fn nodes(&self) -> &BTreeMap<SceneNodeId, SceneNode> {
        &self.nodes
    }

    /// A camera path can reference a placeholder before calibration is available.
    pub fn camera(&self, id: SceneNodeId) -> Result<Option<&Camera>, GraphError> {
        if self.require_node(id)?.kind != NodeKind::Camera {
            return Err(GraphError::ExpectedCamera(id));
        }
        Ok(self.cameras.get(&id))
    }

    pub fn set_camera(&mut self, id: SceneNodeId, camera: Camera) -> Result<(), GraphError> {
        self.camera(id)?;
        self.cameras.insert(id, camera);
        Ok(())
    }

    pub fn instance(&self, id: SceneNodeId) -> Result<&InstanceState, GraphError> {
        self.require_node(id)?;
        self.instances
            .get(&id)
            .ok_or(GraphError::ExpectedInstance(id))
    }

    pub fn set_instance(
        &mut self,
        id: SceneNodeId,
        state: InstanceState,
    ) -> Result<(), GraphError> {
        self.require_node(id)?;
        *self
            .instances
            .get_mut(&id)
            .ok_or(GraphError::ExpectedInstance(id))? = state;
        Ok(())
    }

    /// Asset records are metadata. Only instance edges and training runs pin parameters.
    pub fn referenced_assets(&self) -> impl Iterator<Item = AssetId> + '_ {
        self.nodes
            .values()
            .filter_map(|node| match node.kind {
                NodeKind::Instance(asset) => Some(asset),
                _ => None,
            })
            .chain(self.training_runs.values().map(|run| run.asset))
    }

    pub fn training_runs(&self) -> &BTreeMap<TrainingRunId, TrainingRun> {
        &self.training_runs
    }

    pub fn animations(&self) -> &BTreeMap<AnimationId, Animation> {
        &self.animations
    }

    /// Visit roots and siblings in their explicit insertion order.
    pub fn preorder(&self) -> impl Iterator<Item = (SceneNodeId, &SceneNode)> {
        let nodes = &self.nodes;
        let order = &self.order;
        let mut stack = order
            .get(&None)
            .into_iter()
            .flatten()
            .rev()
            .copied()
            .collect::<Vec<_>>();
        std::iter::from_fn(move || {
            let id = stack.pop()?;
            let node = nodes.get(&id)?;
            if let Some(descendants) = order.get(&Some(id)) {
                stack.extend(descendants.iter().rev().copied());
            }
            Some((id, node))
        })
    }

    pub fn add_dataset(
        &mut self,
        id: DatasetId,
        name: impl Into<String>,
    ) -> Result<(), GraphError> {
        if self.datasets.contains_key(&id) {
            return Err(GraphError::Duplicate(ObjectId::Dataset(id)));
        }
        self.datasets.insert(id, Dataset { name: name.into() });
        Ok(())
    }

    pub fn add_asset(&mut self, id: AssetId, name: impl Into<String>) -> Result<(), GraphError> {
        if self.assets.contains_key(&id) {
            return Err(GraphError::Duplicate(ObjectId::Asset(id)));
        }
        self.assets.insert(id, Asset { name: name.into() });
        Ok(())
    }

    fn require_asset(&self, id: AssetId) -> Result<(), GraphError> {
        if !self.assets.contains_key(&id) {
            return Err(GraphError::Missing(ObjectId::Asset(id)));
        }
        Ok(())
    }

    fn require_node(&self, id: SceneNodeId) -> Result<&SceneNode, GraphError> {
        self.nodes
            .get(&id)
            .ok_or(GraphError::Missing(ObjectId::Node(id)))
    }

    fn check_parent(&self, id: SceneNodeId, parent: Option<SceneNodeId>) -> Result<(), GraphError> {
        let Some(parent) = parent else { return Ok(()) };
        // Check before lookup so even a new node cannot be its own parent.
        if parent == id {
            return Err(GraphError::SelfParent(id));
        }
        let group = self.require_node(parent)?;
        if group.kind != NodeKind::Group {
            return Err(GraphError::ExpectedGroup(parent));
        }
        // Existing edges can only point to live nodes. A fresh ID cannot
        // occur higher up, even when building a deep chain one node at a time.
        if !self.nodes.contains_key(&id) {
            return Ok(());
        }
        let mut ancestor = group.parent;
        while let Some(next) = ancestor {
            if next == id {
                return Err(GraphError::Cycle { node: id, parent });
            }
            ancestor = self.require_node(next)?.parent;
        }
        Ok(())
    }

    pub fn add_node(&mut self, id: SceneNodeId, node: SceneNode) -> Result<(), GraphError> {
        if self.nodes.contains_key(&id) {
            return Err(GraphError::Duplicate(ObjectId::Node(id)));
        }
        self.check_parent(id, node.parent)?;
        if let NodeKind::Instance(asset) = node.kind {
            self.require_asset(asset)?;
            self.instances.insert(id, InstanceState::default());
        }
        self.order.entry(node.parent).or_default().push(id);
        self.nodes.insert(id, node);
        Ok(())
    }

    /// A replacement changes one edge only. Keep the node's name, parent and overrides.
    pub fn replace_instance(
        &mut self,
        id: SceneNodeId,
        expected: AssetId,
        asset: AssetId,
        name: String,
    ) -> Result<(), GraphError> {
        self.instance(id)?;
        if self.require_node(id)?.kind != NodeKind::Instance(expected) {
            return Err(GraphError::StaleInstance(id));
        }
        self.assets.entry(asset).or_insert(Asset { name });
        self.nodes.get_mut(&id).unwrap().kind = NodeKind::Instance(asset);
        Ok(())
    }

    pub fn reparent(
        &mut self,
        id: SceneNodeId,
        parent: Option<SceneNodeId>,
    ) -> Result<(), GraphError> {
        let old_parent = self
            .nodes
            .get(&id)
            .ok_or(GraphError::Missing(ObjectId::Node(id)))?
            .parent;
        if old_parent == parent {
            return Err(GraphError::NoOp);
        }
        let index = self
            .order
            .get(&parent)
            .map(|ids| {
                ids.iter()
                    .position(|candidate| *candidate > id)
                    .unwrap_or(ids.len())
            })
            .unwrap_or(0);
        self.reparent_with_index(id, parent, index)
    }

    /// Move a node and insert it at a deterministic sibling index. An index at
    /// or beyond the end means append. The operation is atomic on rejection.
    pub fn reparent_with_index(
        &mut self,
        id: SceneNodeId,
        parent: Option<SceneNodeId>,
        index: usize,
    ) -> Result<(), GraphError> {
        self.check_parent(id, parent)?;
        let old_parent = self
            .nodes
            .get(&id)
            .ok_or(GraphError::Missing(ObjectId::Node(id)))?
            .parent;
        let old_index = self
            .order
            .get(&old_parent)
            .and_then(|ids| ids.iter().position(|candidate| *candidate == id))
            .ok_or(GraphError::Missing(ObjectId::Node(id)))?;
        let mut source_ids = self
            .order
            .get(&old_parent)
            .cloned()
            .ok_or(GraphError::NoOp)?;
        source_ids.remove(old_index);
        let target_len = if old_parent == parent {
            source_ids.len()
        } else {
            self.order.get(&parent).map_or(0, Vec::len)
        };
        let target_index = index.min(target_len);
        if old_parent == parent && target_index == old_index {
            return Err(GraphError::NoOp);
        }
        if old_parent == parent {
            source_ids.insert(target_index, id);
            self.order.insert(old_parent, source_ids);
        } else {
            if source_ids.is_empty() {
                self.order.remove(&old_parent);
            } else {
                self.order.insert(old_parent, source_ids);
            }
            self.order
                .entry(parent)
                .or_default()
                .insert(target_index, id);
        }
        self.nodes
            .get_mut(&id)
            .ok_or(GraphError::Missing(ObjectId::Node(id)))?
            .parent = parent;
        Ok(())
    }

    /// Reorder a node under its current parent. An index at or beyond the end
    /// means append.
    pub fn reorder(&mut self, id: SceneNodeId, index: usize) -> Result<(), GraphError> {
        let parent = self
            .nodes
            .get(&id)
            .ok_or(GraphError::Missing(ObjectId::Node(id)))?
            .parent;
        self.reparent_with_index(id, parent, index)
    }

    pub fn add_training_run(
        &mut self,
        id: TrainingRunId,
        dataset: DatasetId,
        asset: AssetId,
    ) -> Result<(), GraphError> {
        if self.training_runs.contains_key(&id) {
            return Err(GraphError::Duplicate(ObjectId::TrainingRun(id)));
        }
        if !self.datasets.contains_key(&dataset) {
            return Err(GraphError::Missing(ObjectId::Dataset(dataset)));
        }
        self.require_asset(asset)?;
        self.training_runs
            .insert(id, TrainingRun { dataset, asset });
        Ok(())
    }

    pub fn add_animation(
        &mut self,
        id: AnimationId,
        camera_path: Vec<SceneNodeId>,
    ) -> Result<(), GraphError> {
        if self.animations.contains_key(&id) {
            return Err(GraphError::Duplicate(ObjectId::Animation(id)));
        }
        if camera_path.is_empty() {
            return Err(GraphError::EmptyCameraPath(id));
        }
        for &camera in &camera_path {
            self.camera(camera)?;
        }
        self.animations.insert(id, Animation { camera_path });
        Ok(())
    }

    pub fn remove_dataset(&mut self, id: DatasetId) -> Result<Dataset, GraphError> {
        let target = ObjectId::Dataset(id);
        if let Some((&run, _)) = self.training_runs.iter().find(|(_, run)| run.dataset == id) {
            return Err(GraphError::Referenced {
                target,
                by: ObjectId::TrainingRun(run),
            });
        }
        self.datasets.remove(&id).ok_or(GraphError::Missing(target))
    }

    pub fn remove_asset(&mut self, id: AssetId) -> Result<Asset, GraphError> {
        let target = ObjectId::Asset(id);
        if let Some((&run, _)) = self.training_runs.iter().find(|(_, run)| run.asset == id) {
            return Err(GraphError::Referenced {
                target,
                by: ObjectId::TrainingRun(run),
            });
        }
        if let Some((&node, _)) = self
            .nodes
            .iter()
            .find(|(_, node)| node.kind == NodeKind::Instance(id))
        {
            return Err(GraphError::Referenced {
                target,
                by: ObjectId::Node(node),
            });
        }
        self.assets.remove(&id).ok_or(GraphError::Missing(target))
    }

    pub fn remove_node(&mut self, id: SceneNodeId) -> Result<SceneNode, GraphError> {
        let target = ObjectId::Node(id);
        if let Some((&child, _)) = self.nodes.iter().find(|(_, node)| node.parent == Some(id)) {
            return Err(GraphError::Referenced {
                target,
                by: ObjectId::Node(child),
            });
        }
        if let Some((&animation, _)) = self
            .animations
            .iter()
            .find(|(_, a)| a.camera_path.contains(&id))
        {
            return Err(GraphError::Referenced {
                target,
                by: ObjectId::Animation(animation),
            });
        }
        let node = self.nodes.remove(&id).ok_or(GraphError::Missing(target))?;
        let empty = if let Some(ids) = self.order.get_mut(&node.parent) {
            ids.retain(|candidate| *candidate != id);
            ids.is_empty()
        } else {
            false
        };
        if empty {
            self.order.remove(&node.parent);
        }
        self.order.remove(&Some(id));
        self.instances.remove(&id);
        self.cameras.remove(&id);
        Ok(node)
    }

    pub fn remove_training_run(&mut self, id: TrainingRunId) -> Result<TrainingRun, GraphError> {
        self.training_runs
            .remove(&id)
            .ok_or(GraphError::Missing(ObjectId::TrainingRun(id)))
    }

    pub fn remove_animation(&mut self, id: AnimationId) -> Result<Animation, GraphError> {
        self.animations
            .remove(&id)
            .ok_or(GraphError::Missing(ObjectId::Animation(id)))
    }
}

#[cfg(test)]
mod tests;
