//! Device-local parameters and the live project graphs that reference them.
//! The unique Gpu owns the only manager. Detached Project snapshots are CPU data.
use crate::{AllocationError, Gpu, Managed};
use pensieve_scene::{
    AssetId, DatasetId, GraphError, InstanceState, NodeKind, Project, SceneId, SceneNode,
    SceneNodeId, TrainingRunId,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoder, SubmissionIndex};

#[derive(Debug)]
pub enum AssetError {
    Duplicate(AssetId),
    Missing(AssetId),
    Retiring(AssetId),
    Referenced(AssetId),
    InvalidSize(u64),
    Allocation(AllocationError),
    Map(wgpu::MapRangeError),
    Upload(String),
    HostBudget(crate::OverBudget),
    PointBudget(crate::BudgetError),
    Points(pensieve_scene::PointError),
    DuplicateScene(SceneId),
    MissingScene(SceneId),
    Graph(GraphError),
}

impl std::fmt::Display for AssetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "asset manager error: {self:?}")
    }
}

impl std::error::Error for AssetError {}

impl From<GraphError> for AssetError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AssetStatus {
    pub bytes: u64,
    pub references: usize,
    pub retiring: bool,
    /// Submissions whose completion callback has not yet released its hold.
    pub pending: usize,
}

/// The loader can write directly into the renderer's allocation. The adapter
/// owns its private layout. Only the manager can recover a published instance.
pub trait PlyStorage: std::any::Any + Send + Sync {
    fn write(
        &self,
        owner: &crate::Handles,
        first: usize,
        fields: [&[u8]; 3],
    ) -> Result<(), AssetError>;
    fn finish(&self, model: &pensieve_engine::PackedGaussians) -> Result<(), AssetError>;
}

enum Storage {
    Packed(Managed<Buffer>),
    Adapter {
        data: Box<dyn PlyStorage>,
        bytes: u64,
        _charge: crate::Allocation,
    },
}
impl Storage {
    fn size(&self) -> u64 {
        match self {
            Self::Packed(buffer) => buffer.resource().size(),
            Self::Adapter { bytes, .. } => *bytes,
        }
    }

    fn resource(&self) -> &Buffer {
        let Self::Packed(buffer) = self else {
            unreachable!("packed path only")
        };
        buffer.resource()
    }
}

/// Each live consumer owns one token, irrespective of how many commands,
/// previews or metadata copies it contains. Admission shares the retirement lock.
#[derive(Clone, Copy)]
pub enum Holder {
    Snapshot,
    History,
    Lineage,
}

#[must_use]
pub struct AssetPin {
    _token: Arc<()>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Holders {
    pub snapshots: usize,
    pub histories: usize,
    pub lineages: usize,
}

impl Holders {
    pub fn total(self) -> usize {
        self.snapshots + self.histories + self.lineages
    }
}

struct Parameters {
    tokens: [Arc<()>; 3],
    detached: bool,
    buffer: Arc<Storage>,
    retiring: bool,
    host: Option<Arc<HostPoints>>,
}

impl Parameters {
    fn holders(&self) -> Holders {
        let [snapshots, histories, lineages] =
            self.tokens.each_ref().map(|t| Arc::strong_count(t) - 1);
        Holders {
            snapshots,
            histories,
            lineages,
        }
    }

    fn pending(&self) -> usize {
        // The manager owns one strong reference. No raw handle or Arc escapes.
        Arc::strong_count(&self.buffer) - 1
    }
}

#[derive(Default)]
pub(super) struct AssetManager {
    scenes: BTreeMap<SceneId, Project>,
    parameters: Table,
}

impl AssetManager {
    fn live(&self, id: AssetId) -> Result<(), AssetError> {
        match self.parameters.lock().unwrap().get_mut(&id) {
            None => Err(AssetError::Missing(id)),
            Some(p) if p.retiring => Err(AssetError::Retiring(id)),
            Some(_) => Ok(()),
        }
    }

    fn attach(&self, id: AssetId) {
        if let Some(parameters) = self.parameters.lock().unwrap().get_mut(&id) {
            // Clear the stale eviction mark only after every graph validation
            // and mutation that can still fail has completed.
            parameters.detached = false;
        }
    }

    // Derive the count from both kinds of edge. Visibility never affects ownership.
    fn references(&self, id: AssetId) -> usize {
        self.scenes
            .values()
            .flat_map(Project::referenced_assets)
            .filter(|&asset| asset == id)
            .count()
    }

    fn scene_mut(&mut self, id: SceneId) -> Result<&mut Project, AssetError> {
        self.scenes.get_mut(&id).ok_or(AssetError::MissingScene(id))
    }

    fn retire_if_unused(&mut self, id: AssetId) {
        if self.references(id) == 0 {
            match self.retire(id, true) {
                Ok(()) | Err(AssetError::Referenced(_)) => (),
                _ => unreachable!("validated live edge"),
            }
        }
    }

    /// A worker can release an unreferenced training upload via a shared
    /// GPU borrow. Check and retire under one lock, even on competing drops.
    fn retire(&self, id: AssetId, detached: bool) -> Result<(), AssetError> {
        let mut table = self.parameters.lock().unwrap();
        let parameters = table.get_mut(&id).ok_or(AssetError::Missing(id))?;
        if parameters.retiring {
            return Err(AssetError::Retiring(id));
        }
        // Standalone staging/selection uploads retain their explicit eviction
        // contract. Once an edge leaves the live graph, preserve the version
        // for every active reader, including across later release requests.
        let holders = parameters.holders();
        parameters.detached |= detached || holders.histories > 0 || holders.lineages > 0;
        if parameters.detached && holders.total() > 0 {
            return Err(AssetError::Referenced(id));
        }
        if parameters.pending() == 0 {
            table.remove(&id);
        } else {
            parameters.retiring = true
        }
        Ok(())
    }
}

impl Gpu {
    /// Upload one nonempty, word-aligned parameter block. A fresh upload with no
    /// edges stays available for first use until explicitly released.
    pub fn upload_asset(
        &mut self,
        id: AssetId,
        data: &[u8],
    ) -> Result<SubmissionIndex, AssetError> {
        if self.assets.parameters.lock().unwrap().contains_key(&id) {
            return Err(AssetError::Duplicate(id));
        }
        let size = data.len() as u64;
        if size == 0 || !size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(AssetError::InvalidSize(size));
        }
        let buffer = self
            .create_buffer_kind(
                crate::AllocationKind::Parameters,
                &BufferDescriptor {
                    label: Some("Pensieve asset parameters"),
                    size,
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                    mapped_at_creation: true,
                },
            )
            .map_err(AssetError::Allocation)?;
        buffer
            .resource()
            .get_mapped_range_mut(..)
            .map_err(AssetError::Map)?
            .copy_from_slice(data);
        buffer.resource().unmap();
        let parameters = Parameters {
            tokens: Default::default(),
            detached: false,
            buffer: Arc::new(Storage::Packed(buffer)),
            retiring: false,
            host: None,
        };
        // Queue submission can invoke callbacks. Never hold the catalog lock
        // over a submit, including a concurrent insert of this same ID.
        let index = self.submit_parameters(&parameters, |_, _| {});
        let mut table = self.assets.parameters.lock().unwrap();
        if table.contains_key(&id) {
            return Err(AssetError::Duplicate(id));
        }
        table.insert(id, parameters);
        Ok(index)
    }

    // All parameter users, including the initial queued write, must submit here.
    // Keep encoding private: even &Buffer would let a client clone or destroy it.
    // Each completion owns a separate hold, including if Gpu itself is dropped.
    fn submit_parameters(
        &self,
        parameters: &Parameters,
        encode: impl FnOnce(&Buffer, &mut CommandEncoder),
    ) -> SubmissionIndex {
        let mut encoder = self
            .handles()
            .device()
            .create_command_encoder(&Default::default());
        encode(parameters.buffer.resource(), &mut encoder);
        let hold = Arc::clone(&parameters.buffer);
        encoder.on_submitted_work_done(move || drop(hold));
        self.handles().queue().submit([encoder.finish()])
    }

    /// Keep the private adapter allocation and its budget charge through
    /// completion, without holding the catalog lock during GPU calls.
    pub fn encode_asset<T: PlyStorage>(
        &self,
        id: AssetId,
        encode: impl FnOnce(&T) -> Result<wgpu::CommandBuffer, Box<dyn std::error::Error + Send + Sync>>,
    ) -> Result<wgpu::CommandBuffer, Box<dyn std::error::Error + Send + Sync>> {
        let hold = {
            let table = self.assets.parameters.lock().unwrap();
            let p = table.get(&id).ok_or(AssetError::Missing(id))?;
            if p.retiring {
                return Err(AssetError::Retiring(id).into());
            }
            p.buffer.clone()
        };
        let Storage::Adapter { data, .. } = &*hold else {
            return Err("not an adapter asset".into());
        };
        let data: &dyn std::any::Any = data.as_ref();
        let command = encode(data.downcast_ref::<T>().ok_or("wrong asset backend")?)?;
        command.on_submitted_work_done(move || drop(hold));
        Ok(command)
    }

    pub fn asset_holders(&self, id: AssetId) -> Result<Holders, AssetError> {
        self.assets
            .parameters
            .lock()
            .unwrap()
            .get(&id)
            .map(Parameters::holders)
            .ok_or(AssetError::Missing(id))
    }

    pub fn asset_status(&self, id: AssetId) -> Result<AssetStatus, AssetError> {
        let table = self.assets.parameters.lock().unwrap();
        let p = table.get(&id).ok_or(AssetError::Missing(id))?;
        Ok(AssetStatus {
            bytes: p.buffer.size(),
            references: self.assets.references(id),
            retiring: p.retiring,
            pending: p.pending(),
        })
    }

    /// Read back the packed resident parameter allocation for diagnostics.
    /// This is intentionally separate from the host point snapshot so tests
    /// can prove that selection publication did not mutate renderer storage.
    pub fn read_asset_bytes(&self, id: AssetId) -> Result<Vec<u8>, AssetError> {
        let hold = {
            let table = self.assets.parameters.lock().unwrap();
            let parameters = table.get(&id).ok_or(AssetError::Missing(id))?;
            if parameters.retiring {
                return Err(AssetError::Retiring(id));
            }
            parameters.buffer.clone()
        };
        let Storage::Packed(buffer) = &*hold else {
            return Err(AssetError::Upload(
                "resident byte readback is unavailable for adapter storage".into(),
            ));
        };
        let size = buffer.resource().size();
        let mapped = std::sync::Arc::new(
            self.create_buffer_kind(
                crate::AllocationKind::SaveStaging,
                &BufferDescriptor {
                    label: Some("Pensieve asset parameter readback"),
                    size,
                    usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
            .map_err(AssetError::Allocation)?,
        );
        let mut encoder = self
            .handles()
            .device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer.resource(), 0, mapped.resource(), 0, size);
        let keep = (hold, mapped.clone());
        let submission = self
            .handles()
            .submit_tracked(vec![encoder.finish()], move || drop(keep));
        let raw = mapped.resource();
        let (tx, rx) = std::sync::mpsc::channel();
        raw.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });
        self.handles()
            .wait(Some(submission))
            .map_err(|e| AssetError::Upload(e.to_string()))?;
        rx.try_recv()
            .map_err(|e| AssetError::Upload(e.to_string()))?
            .map_err(|e| AssetError::Upload(e.to_string()))?;
        let bytes = raw.get_mapped_range(..).map_err(AssetError::Map)?.to_vec();
        raw.unmap();
        Ok(bytes)
    }

    pub fn release_asset(&self, id: AssetId) -> Result<(), AssetError> {
        if self.assets.references(id) != 0 {
            return Err(AssetError::Referenced(id));
        }
        self.assets.retire(id, false)?;
        Gpu::notify_asset_release(id);
        Ok(())
    }

    /// Call after polling or waiting on the registered device. A failed wait or
    /// unrelated submission cannot release an outstanding completion's hold.
    pub fn collect_assets(&mut self) -> usize {
        let mut table = self.assets.parameters.lock().unwrap();
        let before = table.len();
        table.retain(|&id, p| {
            if p.detached
                && !p.retiring
                && p.holders().total() == 0
                && self.assets.references(id) == 0
            {
                p.retiring = true;
            }
            !p.retiring || p.pending() != 0
        });
        before - table.len()
    }

    /// Shared-owner variant used by the Studio action bar.  It only retires
    /// assets that have no scene edge, history/lineage pin, or in-flight GPU
    /// submission.  The method deliberately takes `&self` so the UI can call
    /// it through the viewer's shared GPU capability.
    pub fn collect_reclaimable(&self) -> usize {
        let mut table = self.assets.parameters.lock().unwrap();
        let before = table.len();
        table.retain(|&id, p| {
            if p.detached
                && !p.retiring
                && p.holders().total() == 0
                && self.assets.references(id) == 0
            {
                p.retiring = true;
            }
            !p.retiring || p.pending() != 0
        });
        before - table.len()
    }

    /// Bytes that the reclaim action can release at this instant. This uses
    /// the same ownership guard as `collect_reclaimable`, so the button never
    /// advertises scene, history, lineage, or in-flight assets as reclaimable.
    pub fn reclaimable_bytes(&self) -> u64 {
        let table = self.assets.parameters.lock().unwrap();
        table
            .iter()
            .filter(|(id, p)| {
                p.detached
                    && !p.retiring
                    && p.holders().total() == 0
                    && self.assets.references(**id) == 0
            })
            .map(|(_, p)| p.buffer.size())
            .sum()
    }

    /// Admit a complete project atomically, including existing runs and instances.
    pub fn add_scene(&mut self, project: Project) -> Result<(), AssetError> {
        let id = project.scene_id();
        if self.assets.scenes.contains_key(&id) {
            return Err(AssetError::DuplicateScene(id));
        }
        let assets = project.referenced_assets().collect::<BTreeSet<_>>();
        for &asset in &assets {
            self.assets.live(asset)?;
        }
        self.assets.scenes.insert(id, project);
        for asset in assets {
            self.assets.attach(asset);
        }
        Ok(())
    }

    pub fn scene(&self, id: SceneId) -> Result<&Project, AssetError> {
        self.assets
            .scenes
            .get(&id)
            .ok_or(AssetError::MissingScene(id))
    }

    /// Validate all incoming edges before swapping a staged graph. No
    /// temporary unreferenced interval for assets common to both graphs.
    pub fn replace_scene(&mut self, project: Project) -> Result<(), AssetError> {
        let scene = project.scene_id();
        let old = self
            .scene(scene)?
            .referenced_assets()
            .collect::<BTreeSet<_>>();
        let new = project.referenced_assets().collect::<BTreeSet<_>>();
        for &asset in new.difference(&old) {
            self.assets.live(asset)?;
        }
        self.assets.scenes.insert(scene, project);
        for &asset in new.difference(&old) {
            self.assets.attach(asset);
        }
        for &asset in old.difference(&new) {
            self.assets.retire_if_unused(asset);
        }
        Ok(())
    }

    pub fn remove_scene(&mut self, id: SceneId) -> Result<Project, AssetError> {
        let scene = self
            .assets
            .scenes
            .remove(&id)
            .ok_or(AssetError::MissingScene(id))?;
        for asset in scene.referenced_assets().collect::<BTreeSet<_>>() {
            self.assets.retire_if_unused(asset);
        }
        Ok(scene)
    }

    /// Add a published asset and its first instance as a single scene edit.
    pub fn add_model(
        &mut self,
        scene: SceneId,
        node: SceneNodeId,
        parent: SceneNodeId,
        asset: AssetId,
        name: String,
    ) -> Result<(), AssetError> {
        self.assets.live(asset)?;
        let project = self.assets.scene_mut(scene)?;
        project.add_asset(asset, name.clone())?;
        if let Err(error) = project.add_node(
            node,
            SceneNode {
                name,
                kind: NodeKind::Instance(asset),
                parent: Some(parent),
            },
        ) {
            // The new metadata had no inbound edges before this edit.
            project.remove_asset(asset)?;
            return Err(error.into());
        }
        self.assets.attach(asset);
        Ok(())
    }

    pub fn add_node(
        &mut self,
        scene: SceneId,
        id: SceneNodeId,
        node: SceneNode,
    ) -> Result<(), AssetError> {
        if let NodeKind::Instance(asset) = node.kind {
            self.assets.live(asset)?;
        }
        let asset = match node.kind {
            NodeKind::Instance(asset) => Some(asset),
            _ => None,
        };
        self.assets.scene_mut(scene)?.add_node(id, node)?;
        if let Some(asset) = asset {
            self.assets.attach(asset);
        }
        Ok(())
    }

    pub fn reparent(
        &mut self,
        scene: SceneId,
        id: SceneNodeId,
        parent: SceneNodeId,
    ) -> Result<(), AssetError> {
        self.assets.scene_mut(scene)?.reparent(id, Some(parent))?;
        Ok(())
    }

    pub fn replace_instance(
        &mut self,
        scene: SceneId,
        node: SceneNodeId,
        expected: AssetId,
        asset: AssetId,
        name: String,
    ) -> Result<(), AssetError> {
        self.assets.live(asset)?;
        self.assets
            .scene_mut(scene)?
            .replace_instance(node, expected, asset, name)?;
        self.assets.attach(asset);
        self.assets.retire_if_unused(expected);
        Ok(())
    }

    pub fn set_instance(
        &mut self,
        scene: SceneId,
        id: SceneNodeId,
        state: InstanceState,
    ) -> Result<(), AssetError> {
        self.assets.scene_mut(scene)?.set_instance(id, state)?;
        Ok(())
    }

    pub fn remove_node(
        &mut self,
        scene: SceneId,
        id: SceneNodeId,
    ) -> Result<SceneNode, AssetError> {
        let node = self.assets.scene_mut(scene)?.remove_node(id)?;
        if let NodeKind::Instance(asset) = node.kind {
            self.assets.retire_if_unused(asset);
        }
        Ok(node)
    }

    pub fn add_training_run(
        &mut self,
        scene: SceneId,
        id: TrainingRunId,
        dataset: DatasetId,
        asset: AssetId,
    ) -> Result<(), AssetError> {
        self.assets.live(asset)?;
        self.assets
            .scene_mut(scene)?
            .add_training_run(id, dataset, asset)?;
        self.assets.attach(asset);
        Ok(())
    }

    pub fn remove_training_run(
        &mut self,
        scene: SceneId,
        id: TrainingRunId,
    ) -> Result<(), AssetError> {
        let run = self.assets.scene_mut(scene)?.remove_training_run(id)?;
        self.assets.retire_if_unused(run.asset);
        Ok(())
    }
}

type Catalog = Mutex<BTreeMap<AssetId, Parameters>>;
type Table = Arc<Catalog>;
mod upload;
pub use upload::{AssetStore, HostPoints, PendingUpload, StagedAsset};

#[cfg(all(test, target_os = "macos"))]
mod metal;
