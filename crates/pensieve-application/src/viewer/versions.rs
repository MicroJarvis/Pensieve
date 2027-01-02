//! Every publication gets a fresh asset namespace. Lineage is retained as
//! metadata after eviction. Never resolve an ID against a recycled upload.
use super::*;
use crate::{
    delivery::{self, Error},
    loading::Load,
};
use pensieve_brush::{BrushPly, BrushViewer};
use pensieve_gpu::HostPoints;
use pensieve_scene::{LocalTransform, modifiers::ModifierEvaluator};
use std::{path::PathBuf, sync::Weak, time::Duration};

#[derive(Debug)]
pub enum Origin {
    Import,
    Merge { sources: Vec<PointVersion> },
    Reimport(PathBuf),
    Bake { lineage_sha256: String },
}

pub struct Version {
    pub version: PointVersion,
    pub parent_version: Option<PointVersion>,
    pub origin: Origin,
    // Scalar metadata survives eviction. No parameter storage is retained here.
    points: usize,
    sh_degree: usize,
    bytes: u64,
    host: Weak<HostPoints>,
}

impl Version {
    pub(super) fn new(
        gpu: &Gpu,
        version: PointVersion,
        parent_version: Option<PointVersion>,
        origin: Origin,
    ) -> Result<Self, AssetError> {
        let host = gpu
            .asset_store()
            .get(version.asset)
            .filter(|h| h.points().version() == version)
            .ok_or(AssetError::Missing(version.asset))?;
        Ok(Self {
            version,
            parent_version,
            origin,
            points: host.points().parameters().len(),
            sh_degree: host.points().parameters().sh_count().isqrt() - 1,
            bytes: gpu.asset_status(version.asset)?.bytes,
            host: Arc::downgrade(&host),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub node: SceneNodeId,
    pub expected: PointVersion,
    generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetState {
    InUse,
    Available,
    Training,
    SourceRun,
    Metadata,
}

/// The complete identity is needed for disk projects with several generations
/// in one namespace. A card never owns a host or device allocation.
#[derive(Clone, Debug)]
pub struct AssetCard {
    pub version: PointVersion,
    pub name: String,
    pub points: usize,
    pub sh_degree: usize,
    pub bytes: u64,
    pub instances: usize,
    pub state: AssetState,
    pub parent: Option<PointVersion>,
    /// Direct immutable source versions. Merge cards retain every distinct
    /// input version so the asset panel can inspect provenance without
    /// resolving or retaining source payloads.
    pub sources: Vec<PointVersion>,
    pub source: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetAction {
    Instantiate(PointVersion),
    Replace(Target, PointVersion),
    Reimport(Target),
    /// Rebind a retained metadata record to a freshly verified GPU payload.
    Reload(PointVersion),
}

impl Viewer {
    /// Install a verified disk version after its payload has been published to
    /// the shared GPU asset table. No scene edge is changed here, so a failed
    /// metadata rebind cannot alter nodes, selections or edit history.
    pub fn remount_asset(
        &mut self,
        version: PointVersion,
        parent: Option<PointVersion>,
        sources: Vec<PointVersion>,
    ) -> Result<(), AssetError> {
        // Disk catalogs can contain a version that has no live scene instance.
        // Keep its asset identity in the active scene graph so a successful
        // remount can immediately flow through Instantiate or Replace. The
        // catalog owns the user-facing name, while this fallback only makes
        // the graph metadata complete for the subsequent scene transaction.
        if let Some(scene) = self.active {
            let mut project = self
                .project()
                .cloned()
                .ok_or(AssetError::MissingScene(scene))?;
            if !project.assets().contains_key(&version.asset) {
                project.add_asset(version.asset, format!("asset-{}", version.asset.0))?;
                self.edit()?.replace_scene(project)?;
            }
        }
        let record = Version::new(
            self.gpu(),
            version,
            parent,
            if sources.is_empty() {
                Origin::Import
            } else {
                Origin::Merge { sources }
            },
        )?;
        self.versions.insert(version.asset, record);
        Ok(())
    }

    pub fn asset_cards(&self) -> Vec<AssetCard> {
        let Some(project) = self.project() else {
            return Vec::new();
        };
        let mut counts = BTreeMap::new();
        for node in project.nodes().values() {
            if let NodeKind::Instance(id) = node.kind {
                *counts.entry(id).or_default() += 1;
            }
        }
        let runs: BTreeSet<_> = project.training_runs().values().map(|r| r.asset).collect();
        self.versions
            .iter()
            .map(|(&id, record)| {
                let instances = counts.get(&id).copied().unwrap_or(0);
                let state = if self.resolve(record.version).is_err() {
                    AssetState::Metadata
                } else if self.training_unlocked() {
                    AssetState::Training
                } else if runs.contains(&id) {
                    AssetState::SourceRun
                } else if instances > 0 {
                    AssetState::InUse
                } else {
                    AssetState::Available
                };
                AssetCard {
                    version: record.version,
                    name: project
                        .assets()
                        .get(&id)
                        .map_or_else(|| format!("#{}", id.0), |a| a.name.clone()),
                    points: record.points,
                    sh_degree: record.sh_degree,
                    bytes: record.bytes,
                    instances,
                    state,
                    parent: record.parent_version,
                    sources: match &record.origin {
                        Origin::Merge { sources } => sources.clone(),
                        _ => record.parent_version.into_iter().collect(),
                    },
                    source: match &record.origin {
                        Origin::Reimport(path) => Some(path.clone()),
                        _ => None,
                    },
                }
            })
            .collect()
    }

    /// Bind an already uploaded loader result. Only publish the new record
    /// after validating the original target and completing the GPU graph swap.
    pub fn apply_reimport(
        &mut self,
        target: Target,
        version: PointVersion,
        path: PathBuf,
        state: &SceneState,
    ) -> Result<(), AssetError> {
        self.validate(target)?;
        if self.versions.contains_key(&version.asset) {
            return Err(AssetError::Duplicate(version.asset));
        }
        if state
            .project
            .nodes()
            .get(&target.node)
            .map(|node| node.kind)
            != Some(NodeKind::Instance(version.asset))
        {
            return Err(GraphError::StaleInstance(target.node).into());
        }
        let record = Version::new(
            self.gpu(),
            version,
            Some(target.expected),
            Origin::Reimport(path),
        )?;
        self.apply_scene_state(state)?;
        self.versions.insert(version.asset, record);
        Ok(())
    }

    pub fn versions(&self) -> &BTreeMap<AssetId, Version> {
        &self.versions
    }

    /// Read-only direct provenance for an in-memory version. The returned
    /// values are metadata only and do not acquire a host or device lease.
    pub fn asset_lineage(&self, version: PointVersion) -> Result<Vec<PointVersion>, AssetError> {
        let record = self
            .versions
            .get(&version.asset)
            .filter(|record| record.version == version)
            .ok_or(AssetError::Missing(version.asset))?;
        Ok(match &record.origin {
            Origin::Merge { sources } => sources.clone(),
            _ => record.parent_version.into_iter().collect(),
        })
    }

    pub(super) fn advance(&self) -> Result<u64, AssetError> {
        self.next_node
            .checked_add(1)
            .ok_or_else(|| AssetError::Upload("node IDs exhausted".into()))
    }

    pub fn resolve(&self, version: PointVersion) -> Result<Arc<HostPoints>, AssetError> {
        let id = version.asset;
        self.gpu
            .asset_store()
            .get(id)
            .filter(|h| {
                self.versions.get(&id).is_some_and(|v| {
                    v.version == version && std::ptr::eq(v.host.as_ptr(), Arc::as_ptr(h))
                })
            })
            .ok_or(AssetError::Missing(id))
    }

    pub fn target(&self, node: SceneNodeId) -> Result<Target, AssetError> {
        let NodeKind::Instance(asset) = self.node(node)?.kind else {
            return Err(GraphError::ExpectedInstance(node).into());
        };
        let expected = self
            .versions
            .get(&asset)
            .ok_or(AssetError::Missing(asset))?
            .version;
        self.resolve(expected)?;
        Ok(Target {
            node,
            expected,
            generation: self.replacements.get(&node).copied().unwrap_or(0),
        })
    }

    fn validate(&self, target: Target) -> Result<SceneId, AssetError> {
        if self.target(target.node)? != target {
            return Err(GraphError::StaleInstance(target.node).into());
        }
        Ok(self.active.unwrap())
    }

    pub fn instantiate(
        &mut self,
        version: PointVersion,
        parent: SceneNodeId,
    ) -> Result<SceneNodeId, AssetError> {
        self.resolve(version)?;
        let scene = self.active.unwrap();
        let id = SceneNodeId(self.next_node);
        let next = self.advance()?;
        let name = self.project().unwrap().assets()[&version.asset]
            .name
            .clone();
        self.edit()?.add_node(
            scene,
            id,
            SceneNode {
                name,
                kind: NodeKind::Instance(version.asset),
                parent: Some(parent),
            },
        )?;
        self.next_node = next;
        self.select(id)?;
        Ok(id)
    }

    fn editable_node(&self, id: SceneNodeId) -> Result<SceneId, AssetError> {
        self.node(id)?;
        if matches!(id, ROOT | IMPORTS) {
            return Err(AssetError::Upload("system group is fixed".into()));
        }
        Ok(self.active.unwrap())
    }

    pub fn reparent(&mut self, id: SceneNodeId, parent: SceneNodeId) -> Result<(), AssetError> {
        let scene = self.editable_node(id)?;
        self.edit()?.reparent(scene, id, parent)
    }

    pub fn remove(&mut self, id: SceneNodeId) -> Result<(), AssetError> {
        let scene = self.editable_node(id)?;
        let old = self.edit()?.remove_node(scene, id)?;
        self.replacements.remove(&id);
        self.hidden_groups.remove(&id);
        self.scene_names.remove(&id);
        self.node_transforms.remove(&id);
        self.view_visibility.remove(&id);
        if self.solo_node == Some(id) {
            self.solo_node = None;
            self.solo_snapshot = None;
        }
        if self.preview == Some(id) {
            self.preview = self
                .project()
                .unwrap()
                .nodes()
                .iter()
                .find_map(|(&id, n)| matches!(n.kind, NodeKind::Instance(_)).then_some(id));
        }
        if self.selected == Some(id) {
            self.selected = self.preview.or(old.parent);
        }
        Ok(())
    }

    /// Apply a complete instance override, including reflected local axes.
    pub fn set_instance(
        &mut self,
        target: Target,
        state: pensieve_scene::InstanceState,
    ) -> Result<(), AssetError> {
        let scene = self.validate(target)?;
        self.edit()?.set_instance(scene, target.node, state)
    }

    pub fn set_transform(
        &mut self,
        target: Target,
        transform: pensieve_scene::modifiers::Transform,
    ) -> Result<(), AssetError> {
        let scene = self.validate(target)?;
        transform
            .validate()
            .map_err(|e| AssetError::Upload(e.to_string()))?;
        let mut state = *self.gpu.scene(scene)?.instance(target.node)?;
        state.local = LocalTransform::from_trs(
            transform.translation,
            transform.rotation_xyzw,
            transform.scale,
        )
        .ok_or_else(|| AssetError::Upload("invalid transform".into()))?;
        self.edit()?.set_instance(scene, target.node, state)
    }

    pub fn set_position(&mut self, target: Target, position: [f32; 3]) -> Result<(), AssetError> {
        let scene = self.validate(target)?;
        if !position.iter().all(|x| x.abs() <= 1e6) {
            return Err(AssetError::Upload(
                "position must be finite and within ±1000000".into(),
            ));
        }
        let mut state = *self.gpu.scene(scene)?.instance(target.node)?;
        state.local = state
            .local
            .with_position(position)
            .ok_or_else(|| AssetError::Upload("invalid position".into()))?;
        self.edit()?.set_instance(scene, target.node, state)
    }

    pub fn replace(&mut self, target: Target, version: PointVersion) -> Result<(), AssetError> {
        let scene = self.validate(target)?;
        self.resolve(version)?;
        if target.expected == version {
            return Err(AssetError::Duplicate(version.asset));
        }
        let name = self.gpu.scene(scene)?.assets()[&version.asset].name.clone();
        self.redirect(scene, target, version.asset, name)
    }

    // Reject stale work even after the same node cycles from A to B and back.
    fn redirect(
        &mut self,
        scene: SceneId,
        target: Target,
        id: AssetId,
        name: String,
    ) -> Result<(), AssetError> {
        let next = target
            .generation
            .checked_add(1)
            .ok_or_else(|| AssetError::Upload("reference generation exhausted".into()))?;
        self.edit()?
            .replace_instance(scene, target.node, target.expected.asset, id, name)?;
        self.replacements.insert(target.node, next);
        Ok(())
    }

    fn prepare(&mut self, target: Target, id: AssetId) -> Result<(), AssetError> {
        self.validate(target)?;
        if self.versions.contains_key(&id) || self.gpu.asset_status(id).is_ok() {
            return Err(AssetError::Duplicate(id));
        }
        self.edit()?;
        Ok(())
    }

    // No fallible work after the scene edge commits. On rejection the new
    // publication belongs to this operation alone and can be discarded.
    fn install(
        &mut self,
        target: Target,
        version: PointVersion,
        origin: Origin,
    ) -> Result<PointVersion, Error> {
        let commit = || -> Result<(), AssetError> {
            let scene = self.validate(target)?;
            let record = Version::new(self.gpu(), version, Some(target.expected), origin)?;
            let name = self.gpu.scene(scene)?.assets()[&target.expected.asset]
                .name
                .clone();
            self.redirect(scene, target, version.asset, name)?;
            self.versions.insert(version.asset, record);
            Ok(())
        };
        if let Err(e) = commit() {
            self.gpu.release_asset(version.asset)?;
            return Err(e.into());
        }
        Ok(version)
    }

    pub fn reimport(
        &mut self,
        brush: &BrushViewer,
        target: Target,
        id: AssetId,
        path: PathBuf,
    ) -> Result<PointVersion, Error> {
        self.prepare(target, id)?;
        let store = brush.assets(self.gpu());
        let load = if path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("sog"))
        {
            Load::start_sog(store, id, path.clone(), Duration::ZERO)?
        } else {
            Load::start(store, id, path.clone(), BrushPly, Duration::ZERO)?
        };
        self.install(target, load.wait()?, Origin::Reimport(path))
    }

    /// Use the same validated gather, mapping and sealed payload as delivery.
    /// The instance transform stays on the node and is never applied twice.
    pub fn bake(
        &mut self,
        brush: &BrushViewer,
        target: Target,
        id: AssetId,
        mut stack: ModifierEvaluator,
    ) -> Result<PointVersion, Error> {
        self.prepare(target, id)?;
        let host = self.resolve(target.expected)?;
        let points = host.points();
        let evaluated = stack.evaluate(points)?;
        let stage = tempfile::tempdir()?;
        let path = stage.path().join("bake");
        let meta = delivery::deliver(
            points,
            &stack,
            &evaluated,
            delivery::Format::Bake { asset: id.0 },
            &path,
            &Default::default(),
        )?;
        let (baked, reopened) = delivery::reopen(&path, id)?;
        if reopened != meta {
            return Err("bake changed".into());
        }
        let p = baked.parameters();
        let mut upload = brush
            .assets(self.gpu())
            .begin(id, p.len(), p.sh_count(), p.len())?;
        upload.write(p, || {})?;
        let version = upload.finish()?.publish()?;
        self.install(
            target,
            version,
            Origin::Bake {
                lineage_sha256: meta.lineage_sha256,
            },
        )
    }

    pub fn collect(&mut self) -> Result<usize, AssetError> {
        Ok(self.edit()?.collect_assets())
    }
}
