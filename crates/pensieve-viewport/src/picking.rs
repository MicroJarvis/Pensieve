//! Physical pixel queries on the same calibrated camera as ModelRequest.
use glam::DVec3;
use pensieve_gpu::picking::Region;
use pensieve_scene::{AssetPoints, PointVersion, SceneNodeId, camera::Camera};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickQuery {
    camera: Camera,
    region: Region,
}

impl PickQuery {
    /// Supply ModelRequest::camera for the rendered scene. A cropped query
    /// never changes the projection, principal point or physical resolution.
    pub fn new(camera: Camera, origin: [u32; 2], extent: [u32; 2], slots: u32) -> Option<Self> {
        let size = camera.intrinsics.size().to_array();
        Some(Self {
            camera,
            region: Region::new(size, origin, extent, slots)?,
        })
    }

    pub fn camera(self) -> Camera {
        self.camera
    }
    pub fn region(self) -> Region {
        self.region
    }
}

/// One visible instance in world coordinates. Borrow the indivisible point
/// table so masks, parameters and row identities cannot drift independently.
#[derive(Clone, Copy)]
pub struct PickInstance<'a> {
    pub node: SceneNodeId,
    pub version: PointVersion,
    pub points: &'a AssetPoints,
}

/// Camera-space Z, including the view translation, for clipping and sorting.
pub fn axial_depth(camera: Camera) -> impl Fn(&[f32; 10]) -> f64 {
    let view = camera.pose.world_to_camera();
    let forward = view.matrix3.row(2);
    move |row| {
        forward.dot(DVec3::new(row[0].into(), row[1].into(), row[2].into())) + view.translation.z
    }
}

/// Premultiplied color draws far to near, lower row first at equal Z.
/// Front-to-back compositing reverses the entire order, including ties.
pub fn draw_order<T: Ord>((az, a): (f64, T), (bz, b): (f64, T)) -> Ordering {
    bz.total_cmp(&az).then_with(|| a.cmp(&b))
}
