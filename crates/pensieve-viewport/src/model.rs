use crate::Navigation;
use glam::DVec3;
use pensieve_scene::{
    AssetId, EvaluatedScene, NodeKind, Project, SceneNodeId,
    camera::{Camera, CameraError},
};
use std::sync::Arc;

/// Physical pixels. Hidden instances still request a new cleared attachment.
#[derive(Clone, Debug)]
pub struct ModelRequest {
    asset: Option<AssetId>,
    size: [u32; 2],
    navigation: Navigation,
    camera: Option<Camera>,
    evaluated: Option<Arc<EvaluatedScene>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelRequestError {
    WrongAsset,
    WrongPointCount,
    WrongShCount,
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
            && self.size == other.size
            && self.navigation == other.navigation
            && self.camera == other.camera
            && self.evaluation_key() == other.evaluation_key()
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
        Some(Self {
            asset: project.instance(node).ok()?.visible.then_some(asset),
            size,
            navigation: Navigation::default(),
            camera: None,
            evaluated: None,
        })
    }

    /// Construct an immutable render request for an authored camera. Offline
    /// evaluation uses this path so the held-out view is rendered at its own
    /// calibrated pose and extent instead of being fitted to the viewport.
    pub fn from_camera(asset: AssetId, camera: Camera) -> Self {
        Self {
            asset: Some(asset),
            size: camera.intrinsics.size().to_array(),
            navigation: Navigation::default(),
            camera: Some(camera),
            evaluated: None,
        }
    }
    /// Keep the physical extent when an ancestor gates this preview.
    pub fn cleared(self) -> Self {
        Self {
            asset: None,
            size: self.size,
            navigation: Navigation::default(),
            camera: None,
            evaluated: None,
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
        self.evaluated = Some(evaluated);
        Ok(self)
    }
    pub fn size(&self) -> [u32; 2] {
        self.size
    }
    pub fn with_navigation(mut self, navigation: Navigation) -> Self {
        if self.asset.is_some() {
            self.navigation = navigation;
            self.camera = None;
        }
        self
    }

    pub fn navigation(&self) -> Navigation {
        self.navigation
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

    fn evaluation_key(&self) -> Option<(pensieve_scene::PointVersion, u64)> {
        self.evaluated
            .as_ref()
            .map(|scene| (scene.source_version(), scene.stack_version()))
    }
}
