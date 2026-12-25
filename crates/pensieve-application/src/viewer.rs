//! Each successful import adds an independent scene. Failed/cancelled jobs
//! never change the active scene or expose half an asset.
use pensieve_gpu::{AssetError, Gpu};
use pensieve_scene::{NodeKind, PointVersion, Project, SceneId, SceneNode, SceneNodeId};
use pensieve_viewport::ModelRequest;

const NODE: SceneNodeId = SceneNodeId(1);

pub struct Viewer {
    gpu: Gpu,
    active: Option<SceneId>,
}

impl Viewer {
    pub fn new(gpu: Gpu) -> Self {
        Self { gpu, active: None }
    }
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub fn activate(&mut self, version: PointVersion) -> Result<(), AssetError> {
        let id = version.asset;
        if self
            .gpu
            .asset_store()
            .get(id)
            .is_none_or(|h| h.points().version() != version)
        {
            return Err(AssetError::Missing(id));
        }
        let scene = SceneId(id.0);
        if self.active == Some(scene) {
            return Ok(());
        }
        let mut project = Project::new(scene);
        let name = format!("PLY {}", id.0);
        project.add_asset(id, name.clone())?;
        project.add_node(
            NODE,
            SceneNode {
                name,
                kind: NodeKind::Instance(id),
                parent: None,
            },
        )?;
        self.gpu.add_scene(project)?;
        self.active = Some(scene);
        Ok(())
    }
    pub fn visible(&self) -> Option<bool> {
        Some(
            self.gpu
                .scene(self.active?)
                .ok()?
                .instance(NODE)
                .ok()?
                .visible,
        )
    }
    pub fn set_visible(&mut self, visible: bool) -> Result<(), AssetError> {
        if let Some(scene) = self.active {
            let mut state = *self.gpu.scene(scene)?.instance(NODE)?;
            state.visible = visible;
            self.gpu.set_instance(scene, NODE, state)?;
        }
        Ok(())
    }
    pub fn request(&self, size: [u32; 2]) -> Option<ModelRequest> {
        let scene = self.gpu.scene(self.active?).ok()?;
        ModelRequest::from_scene(scene, NODE, size)
    }
}
