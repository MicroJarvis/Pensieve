use crate::{Navigation, ProjectionMode};
use glam::DVec3;
use pensieve_scene::{
    AssetId, EvaluatedScene, InstanceState, NodeKind, Project, SceneNodeId,
    camera::{Camera, CameraError},
};
use std::sync::Arc;

/// A visible node and the exact modifier publication used for this frame.
#[derive(Clone, Debug)]
pub struct SceneInstance {
    pub node: SceneNodeId,
    pub asset: AssetId,
    pub state: InstanceState,
    pub evaluated: Option<Arc<EvaluatedScene>>,
}

impl PartialEq for SceneInstance {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node
            && self.asset == other.asset
            && self.state == other.state
            && match (&self.evaluated, &other.evaluated) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }
}

/// Physical pixels. Hidden instances still request a new cleared attachment.
#[derive(Clone, Debug)]
pub struct ModelRequest {
    asset: Option<AssetId>,
    scene: Option<Arc<[SceneInstance]>>,
    size: [u32; 2],
    navigation: Navigation,
    projection: ProjectionMode,
    camera: Option<Camera>,
    evaluated: Option<Arc<EvaluatedScene>>,
    crop_overlay: bool,
    node: Option<SceneNodeId>,
    state: InstanceState,
    world_preview: bool,
    sphere: Option<pensieve_gpu::SphereSelectQuery>,
    box_guide: Option<pensieve_gpu::BoxSelectQuery>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelRequestError {
    WrongAsset,
}

impl std::fmt::Display for ModelRequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "model request error: {self:?}")
    }
}

impl std::error::Error for ModelRequestError {}

impl PartialEq for ModelRequest {
    fn eq(&self, other: &Self) -> bool {
        self.asset == other.asset
            && self.scene == other.scene
            && self.size == other.size
            && self.node == other.node
            && self.state == other.state
            && self.world_preview == other.world_preview
            && self.sphere == other.sphere
            && self.box_guide == other.box_guide
            && self.crop_overlay == other.crop_overlay
            && self.navigation == other.navigation
            && self.projection == other.projection
            && self.camera == other.camera
            // Independent stacks may have identical generation counters.
            && match (&self.evaluated, &other.evaluated) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }
}

impl Eq for ModelRequest {}

impl ModelRequest {
    pub fn from_scene(project: &Project, node: SceneNodeId, size: [u32; 2]) -> Option<Self> {
        let NodeKind::Instance(asset) = project.nodes().get(&node)?.kind else {
            return None;
        };
        if size.contains(&0) {
            return None;
        }
        let state = *project.instance(node).ok()?;
        Some(Self {
            asset: state.visible.then_some(asset),
            size,
            scene: None,
            navigation: Navigation::default(),
            projection: ProjectionMode::Perspective,
            camera: None,
            evaluated: None,
            crop_overlay: false,
            node: Some(node),
            state,
            world_preview: false,
            sphere: None,
            box_guide: None,
        })
    }

    /// Freeze the effective instance traversal supplied by the scene owner.
    /// Group visibility is session state. Local visibility is checked here too.
    /// The active node identifies the edit target, never the draw order.
    pub fn from_instances(
        project: &Project,
        active: Option<SceneNodeId>,
        nodes: impl IntoIterator<Item = SceneNodeId>,
        size: [u32; 2],
    ) -> Option<Self> {
        if size.contains(&0) {
            return None;
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut instances = Vec::new();
        for node in nodes {
            if !seen.insert(node) {
                return None;
            }
            let NodeKind::Instance(asset) = project.nodes().get(&node)?.kind else {
                return None;
            };
            let state = *project.instance(node).ok()?;
            if state.visible {
                instances.push(SceneInstance {
                    node,
                    asset,
                    state,
                    evaluated: None,
                });
            }
        }
        let selected = instances.iter().find(|i| Some(i.node) == active);
        Some(Self {
            asset: selected.map(|i| i.asset),
            state: selected.map(|i| i.state).unwrap_or_default(),
            node: active,
            size,
            scene: Some(instances.into()),
            camera: None,
            navigation: Navigation::default(),
            projection: ProjectionMode::Perspective,
            evaluated: None,
            crop_overlay: false,
            world_preview: true,
            sphere: None,
            box_guide: None,
        })
    }

    pub fn instances(&self) -> Option<&[SceneInstance]> {
        self.scene.as_deref()
    }

    pub fn instances_mut_for_viewer(&mut self) -> Option<&mut [SceneInstance]> {
        self.scene.as_mut().map(Arc::make_mut)
    }

    pub fn with_instance_evaluated(
        mut self,
        node: SceneNodeId,
        evaluated: Arc<EvaluatedScene>,
    ) -> Result<Self, ModelRequestError> {
        let scene = self.scene.as_mut().ok_or(ModelRequestError::WrongAsset)?;
        let instance = Arc::make_mut(scene)
            .iter_mut()
            .find(|i| i.node == node && i.asset == evaluated.asset())
            .ok_or(ModelRequestError::WrongAsset)?;
        if self.node == Some(node) {
            self.evaluated = Some(evaluated.clone());
        }
        instance.evaluated = Some(evaluated);
        Ok(self)
    }

    pub fn with_camera(mut self, camera: Camera) -> Self {
        self.size = camera.intrinsics.size().to_array();
        self.camera = Some(camera);
        self
    }

    /// Override the immutable per-instance appearance carried by this request.
    /// Scene requests update their active instance, while authored model
    /// requests use the same state for the single-model projection path.
    pub fn with_instance_state(mut self, state: InstanceState) -> Self {
        self.state = state;
        if let (Some(scene), Some(node)) = (&mut self.scene, self.node)
            && let Some(instance) = Arc::make_mut(scene)
                .iter_mut()
                .find(|item| item.node == node)
        {
            instance.state = state;
        }
        self
    }

    /// Construct an immutable render request for an authored camera. Offline
    /// evaluation uses this path so the held-out view is rendered at its own
    /// calibrated pose and extent instead of being fitted to the viewport.
    pub fn from_camera(asset: AssetId, camera: Camera) -> Self {
        Self {
            asset: Some(asset),
            size: camera.intrinsics.size().to_array(),
            scene: None,
            navigation: Navigation::default(),
            projection: ProjectionMode::Perspective,
            camera: Some(camera),
            evaluated: None,
            crop_overlay: false,
            node: None,
            state: InstanceState::default(),
            world_preview: false,
            sphere: None,
            box_guide: None,
        }
    }
    /// Keep the physical extent when an ancestor gates this preview.
    pub fn cleared(self) -> Self {
        Self {
            asset: None,
            size: self.size,
            scene: None,
            navigation: Navigation::default(),
            projection: ProjectionMode::Perspective,
            camera: None,
            evaluated: None,
            crop_overlay: false,
            node: None,
            state: InstanceState::default(),
            world_preview: false,
            sphere: None,
            box_guide: None,
        }
    }

    pub fn asset(&self) -> Option<AssetId> {
        self.asset
    }

    pub fn evaluated(&self) -> Option<&Arc<EvaluatedScene>> {
        self.evaluated.as_ref()
    }

    pub fn with_evaluated(
        mut self,
        evaluated: Arc<EvaluatedScene>,
    ) -> Result<Self, ModelRequestError> {
        let asset = self.asset.ok_or(ModelRequestError::WrongAsset)?;
        if evaluated.asset() != asset {
            return Err(ModelRequestError::WrongAsset);
        }
        if self.scene.is_some() {
            let node = self.node.ok_or(ModelRequestError::WrongAsset)?;
            return self.with_instance_evaluated(node, evaluated);
        }
        self.evaluated = Some(evaluated);
        Ok(self)
    }
    /// Display outlines from this publication only. Export and ordinary
    /// previews omit editor guides by default.
    pub fn with_crop_overlay(mut self, show: bool) -> Self {
        self.crop_overlay = show;
        self
    }

    pub fn instance(&self) -> (Option<SceneNodeId>, InstanceState) {
        (self.node, self.state)
    }

    /// Legacy screen picks use asset coordinates. Only a world tool opts
    /// into a transformed transient preview and a world-space guide.
    pub fn with_sphere_tool(
        mut self,
        active: bool,
        guide: Option<pensieve_gpu::SphereSelectQuery>,
    ) -> Result<Self, pensieve_gpu::SphereSelectError> {
        self.world_preview = active && self.state != InstanceState::default();
        self.box_guide = None;
        self.sphere = guide
            .filter(|_| active)
            .map(|s| s.normalized())
            .transpose()?;
        Ok(self)
    }

    pub fn with_box_tool(
        mut self,
        active: bool,
        guide: Option<pensieve_gpu::BoxSelectQuery>,
    ) -> Result<Self, pensieve_gpu::BoxSelectError> {
        self.world_preview = active && self.state != InstanceState::default();
        self.sphere = None;
        self.box_guide = guide
            .filter(|_| active)
            .map(|s| s.normalized())
            .transpose()?;
        Ok(self)
    }

    /// Restore the scene request used for navigation comparisons.
    pub fn without_world_tool(mut self) -> Self {
        self.world_preview = self.scene.is_some();
        self.sphere = None;
        self.box_guide = None;
        self
    }

    pub fn preview_state(&self) -> InstanceState {
        if self.world_preview {
            self.state
        } else {
            InstanceState::default()
        }
    }

    pub fn sphere_overlay(&self) -> Option<pensieve_gpu::SphereSelectQuery> {
        self.sphere
    }

    pub fn box_overlay(&self) -> Option<pensieve_gpu::BoxSelectQuery> {
        self.box_guide
    }

    pub fn guide_lines(&self, camera: Camera) -> Vec<[f32; 2]> {
        let mut lines = self.crop_lines(camera);
        if let Some(query) = self.sphere {
            crate::crop::CropGeometry::append_sphere(query, camera, &mut lines);
        }
        if let Some(query) = self.box_guide {
            crate::crop::CropGeometry::append_box(query, camera, &mut lines);
        }
        lines
    }

    pub fn crop_lines(&self, camera: Camera) -> Vec<[f32; 2]> {
        let mut lines = Vec::new();
        if self.crop_overlay
            && let Some(scene) = self.evaluated()
        {
            for &volume in scene.crops() {
                crate::crop::CropGeometry::validated(volume).append_lines(camera, &mut lines);
            }
        }
        lines
    }
    pub fn size(&self) -> [u32; 2] {
        self.size
    }
    pub fn with_navigation(mut self, navigation: Navigation) -> Self {
        if self.asset.is_some() || self.scene.is_some() {
            self.navigation = navigation;
            self.camera = None;
        }
        self
    }

    pub fn navigation(&self) -> Navigation {
        self.navigation
    }

    pub fn with_projection(mut self, projection: ProjectionMode) -> Self {
        self.projection = projection;
        self
    }

    pub fn projection(&self) -> ProjectionMode {
        self.projection
    }

    pub fn uses_authored_camera(&self) -> bool {
        self.camera.is_some()
    }

    pub fn camera(&self, min: DVec3, max: DVec3) -> Result<Camera, CameraError> {
        match self.camera {
            Some(camera) => Ok(camera),
            None => self.navigation.camera(self.size, Some((min, max))),
        }
    }
}
