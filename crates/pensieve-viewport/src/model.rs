use glam::{DQuat, DVec2, DVec3, UVec2};
use pensieve_scene::{
    AssetId, NodeKind, Project, SceneNodeId,
    camera::{Camera, CameraError, ClipPlanes, Distortion, Intrinsics, Pose},
};

/// Physical pixels. Hidden instances still request a new cleared attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelRequest {
    asset: Option<AssetId>,
    size: [u32; 2],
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
        })
    }
    pub fn asset(self) -> Option<AssetId> {
        self.asset
    }
    pub fn size(self) -> [u32; 2] {
        self.size
    }
    /// Identity axes, fit the bounds with a margin along the shorter edge.
    /// Changing aspect therefore preserves depth order and square pixels.
    pub fn camera(self, min: DVec3, max: DVec3) -> Result<Camera, CameraError> {
        let size = UVec2::from(self.size);
        let center = (min + max) * 0.5;
        let radius = (max - min).max_element() * 0.5;
        let distance = radius * 4.;
        Ok(Camera {
            pose: Pose::new(DQuat::IDENTITY, DVec3::Z * distance - center)?,
            intrinsics: Intrinsics::new(
                size,
                DVec2::splat(size.min_element() as f64),
                size.as_dvec2() * 0.5,
                Distortion::None,
            )?,
            clip: ClipPlanes::new(radius, 8. * radius)?,
        })
    }
}
