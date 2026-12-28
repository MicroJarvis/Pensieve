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
    crop_overlay: bool,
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
            && self.size == other.size
            && self.crop_overlay == other.crop_overlay
            && self.navigation == other.navigation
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
        Some(Self {
            asset: project.instance(node).ok()?.visible.then_some(asset),
            size,
            navigation: Navigation::default(),
            camera: None,
            evaluated: None,
            crop_overlay: false,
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
            crop_overlay: false,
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
            crop_overlay: false,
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
    /// Display outlines from this publication only. Export and ordinary
    /// previews omit editor guides by default.
    pub fn with_crop_overlay(mut self, show: bool) -> Self {
        self.crop_overlay = show;
        self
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
}
