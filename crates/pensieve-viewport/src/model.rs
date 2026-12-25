use crate::Navigation;
use glam::DVec3;
use pensieve_scene::{
    AssetId, NodeKind, Project, SceneNodeId,
    camera::{Camera, CameraError},
};

/// Physical pixels. Hidden instances still request a new cleared attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelRequest {
    asset: Option<AssetId>,
    size: [u32; 2],
    navigation: Navigation,
}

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
        })
    }
    /// Keep the physical extent when an ancestor gates this preview.
    pub fn cleared(self) -> Self {
        Self {
            asset: None,
            size: self.size,
            navigation: Navigation::default(),
        }
    }

    pub fn asset(self) -> Option<AssetId> {
        self.asset
    }
    pub fn size(self) -> [u32; 2] {
        self.size
    }
    pub fn with_navigation(mut self, navigation: Navigation) -> Self {
        if self.asset.is_some() {
            self.navigation = navigation;
        }
        self
    }

    pub fn navigation(self) -> Navigation {
        self.navigation
    }

    pub fn camera(self, min: DVec3, max: DVec3) -> Result<Camera, CameraError> {
        self.navigation.camera(self.size, Some((min, max)))
    }
}
