//! Projection and picking in physical pixels. See docs/camera.md.

pub mod click;
pub mod crop;
mod frames;
pub mod gizmo;
pub mod live;
pub use frames::{DoubleBuffer, ReadFrame};
mod image;
pub use image::NativeImage;

use glam::{DMat2, DMat4, DVec2, DVec3, DVec4};
use pensieve_scene::camera::{Camera, ClipPlanes, Distortion, Pose};

/// The two display projections supported by the viewport.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ProjectionMode {
    #[default]
    Perspective,
    Orthographic,
}

/// A calibrated, parallel-ray projection. The pose and clip planes are shared
/// with [`Camera`], so picking and display can use one immutable description.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthographicProjection {
    pose: Pose,
    size: [u32; 2],
    half_height: f64,
    clip: ClipPlanes,
}

impl OrthographicProjection {
    pub const DEFAULT_FOV_Y: f64 = std::f64::consts::FRAC_PI_4;
    pub const MIN_DISTANCE: f64 = 0.05;
    pub const MAX_DISTANCE: f64 = 500.0;

    pub fn sanitize_distance(distance: f64) -> f64 {
        if distance.is_finite() {
            distance.clamp(Self::MIN_DISTANCE, Self::MAX_DISTANCE)
        } else {
            1.0
        }
    }

    pub fn sanitize_fov_y(fov_y: f64) -> f64 {
        if fov_y.is_finite()
            && fov_y > 1.0e-4
            && fov_y < std::f64::consts::PI - 1.0e-4
            && (fov_y * 0.5).tan().is_finite()
        {
            fov_y
        } else {
            Self::DEFAULT_FOV_Y
        }
    }

    pub fn half_height_for(distance: f64, fov_y: f64) -> f64 {
        let distance = Self::sanitize_distance(distance);
        let half_height = distance * (Self::sanitize_fov_y(fov_y) * 0.5).tan();
        if half_height.is_finite() {
            half_height.clamp(f64::MIN_POSITIVE, f64::MAX / 4.0)
        } else {
            distance
        }
    }

    /// Build a parallel projection from a perspective camera and a focus
    /// distance. Invalid FOVs and distances use finite, conservative defaults.
    pub fn from_camera(camera: Camera, distance: f64) -> Self {
        let size = camera.intrinsics.size().to_array();
        let height = f64::from(size[1].max(1));
        let focal_y = camera.intrinsics.focal().y;
        let fov_y = if focal_y.is_finite() && focal_y > 0.0 {
            2.0 * (height / (2.0 * focal_y)).atan()
        } else {
            Self::DEFAULT_FOV_Y
        };
        let half_height = Self::half_height_for(distance, fov_y);
        Self {
            pose: camera.pose,
            size,
            half_height,
            clip: camera.clip,
        }
    }

    pub fn new(camera: Camera, half_height: f64) -> Self {
        let mut result = Self::from_camera(camera, 1.0);
        if half_height.is_finite() && half_height > 0.0 {
            result.half_height = half_height.min(f64::MAX / 4.0);
        }
        result
    }

    pub fn from_camera_with_fov(camera: Camera, distance: f64, fov_y: f64) -> Self {
        Self::new(camera, Self::half_height_for(distance, fov_y))
    }

    pub fn size(self) -> [u32; 2] {
        self.size
    }

    pub fn half_height(self) -> f64 {
        self.half_height
    }

    pub fn matrix(self) -> DMat4 {
        let width = f64::from(self.size[0].max(1));
        let height = f64::from(self.size[1].max(1));
        let half_width = self.half_height * width / height;
        let near = self.clip.near();
        let far = self.clip.far();
        let depth = 1.0 / (far - near);
        let scale = DVec3::new(1.0 / half_width, 1.0 / self.half_height, depth);
        let view = DMat4::from(self.pose.world_to_camera());
        DMat4::from_cols(
            DVec4::X * scale.x,
            -DVec4::Y * scale.y,
            DVec4::new(0.0, 0.0, depth, 0.0),
            DVec4::new(0.0, 0.0, -near * depth, 1.0),
        ) * view
    }

    /// Project a world point into physical pixels. X is right and Y is down.
    pub fn project_point(self, world: DVec3) -> Result<DVec2, ProjectionError> {
        Ok(self.project(world)?.pixel)
    }

    pub fn project(self, world: DVec3) -> Result<Projection, ProjectionError> {
        let projection = self.project_unbounded(world)?;
        let width = f64::from(self.size[0]);
        let height = f64::from(self.size[1]);
        if projection.pixel.x < 0.0
            || projection.pixel.x >= width
            || projection.pixel.y < 0.0
            || projection.pixel.y >= height
        {
            return Err(ProjectionError::OutsideImage);
        }
        Ok(projection)
    }

    /// Project a finite point with valid depth without restricting its center
    /// to the image rectangle. Rasterization and picking clip the footprint.
    pub fn project_unbounded(self, world: DVec3) -> Result<Projection, ProjectionError> {
        let camera = self.pose.view_point(world, self.clip);
        if !camera.is_finite() {
            return Err(ProjectionError::NonFinite);
        }
        if camera.z <= 0.0 {
            return Err(ProjectionError::BehindCamera);
        }
        if camera.z < self.clip.near() {
            return Err(ProjectionError::BeforeNear);
        }
        if camera.z > self.clip.far() {
            return Err(ProjectionError::BeyondFar);
        }
        let width = f64::from(self.size[0]);
        let height = f64::from(self.size[1]);
        let half_width = self.half_height * width / height.max(1.0);
        let pixel = DVec2::new(
            (camera.x / half_width + 1.0) * width * 0.5,
            (camera.y / self.half_height + 1.0) * height * 0.5,
        );
        if !pixel.is_finite() {
            return Err(ProjectionError::NonFinite);
        }
        let depth = (camera.z - self.clip.near()) / (self.clip.far() - self.clip.near());
        Ok(Projection {
            camera,
            normalized: DVec2::new(camera.x / half_width, camera.y / self.half_height),
            pixel,
            ndc: DVec3::new(
                pixel.x / width * 2.0 - 1.0,
                -camera.y / self.half_height,
                depth,
            ),
        })
    }

    pub fn contains(self, world: DVec3) -> bool {
        self.project(world).is_ok()
    }

    pub fn unproject(self, pixel: DVec2, z: f64) -> Result<DVec3, ProjectionError> {
        if !z.is_finite() {
            return Err(ProjectionError::NonFinite);
        }
        if z < self.clip.near() {
            return Err(ProjectionError::BeforeNear);
        }
        if z > self.clip.far() {
            return Err(ProjectionError::BeyondFar);
        }
        let ray = self.ray(pixel)?;
        let camera = self.pose.view_point(ray.origin, self.clip);
        let target = self
            .pose
            .camera_to_world()
            .transform_point3(DVec3::new(camera.x, camera.y, z));
        target
            .is_finite()
            .then_some(target)
            .ok_or(ProjectionError::NonFinite)
    }

    pub fn ray(self, pixel: DVec2) -> Result<Ray, ProjectionError> {
        let width = f64::from(self.size[0]);
        let height = f64::from(self.size[1]);
        if !pixel.is_finite()
            || pixel.x < 0.0
            || pixel.x >= width
            || pixel.y < 0.0
            || pixel.y >= height
        {
            return Err(ProjectionError::OutsideImage);
        }
        let half_width = self.half_height * width / height.max(1.0);
        let camera = DVec3::new(
            (2.0 * pixel.x / width - 1.0) * half_width,
            (2.0 * pixel.y / height - 1.0) * self.half_height,
            self.clip.near(),
        );
        let origin = self.pose.camera_to_world().transform_point3(camera);
        let direction = (self.pose.orientation() * DVec3::Z)
            .try_normalize()
            .ok_or(ProjectionError::NonFinite)?;
        Ok(Ray { origin, direction })
    }

    /// Constant screen-space Jacobian for a camera-space point. The rows are
    /// pixel X and pixel Y with respect to camera X, Y, and Z respectively.
    pub fn jacobian(self) -> [[f64; 3]; 2] {
        let width = f64::from(self.size[0]);
        let height = f64::from(self.size[1]);
        let half_width = self.half_height * width / height.max(1.0);
        [
            [width / (2.0 * half_width), 0.0, 0.0],
            [0.0, height / (2.0 * self.half_height), 0.0],
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectionError {
    NonFinite,
    BehindCamera,
    BeforeNear,
    BeyondFar,
    OutsideImage,
    OutsideLens,
    InverseDidNotConverge,
}

impl std::fmt::Display for ProjectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "projection error: {self:?}")
    }
}

impl std::error::Error for ProjectionError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projection {
    /// Camera space. Z is axial depth in scene units.
    pub camera: DVec3,
    /// Undistorted (X/Z,Y/Z).
    pub normalized: DVec2,
    /// Distorted physical pixels.
    pub pixel: DVec2,
    /// Screen coordinates (X right, Y up, depth near 0, far 1).
    pub ndc: DVec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: DVec3,
    /// Unit world direction.
    pub direction: DVec3,
}

/// An asymmetric frustum with potentially curved sides. Test the final
/// distorted pixel instead of intersecting four ideal pinhole side planes.
#[derive(Clone, Copy, Debug)]
pub struct Frustum(pub Camera);

impl Frustum {
    fn depth(&self, z: f64) -> Result<f64, ProjectionError> {
        use ProjectionError::*;
        if !z.is_finite() {
            return Err(NonFinite);
        }
        if z <= 0.0 {
            return Err(BehindCamera);
        }
        self.0.clip.ndc_depth(z).ok_or(if z < self.0.clip.near() {
            BeforeNear
        } else {
            BeyondFar
        })
    }

    fn check_pixel(&self, pixel: DVec2) -> Result<(), ProjectionError> {
        if !pixel.is_finite() {
            return Err(ProjectionError::NonFinite);
        }
        if !self.0.intrinsics.contains(pixel) {
            return Err(ProjectionError::OutsideImage);
        }
        Ok(())
    }

    pub fn project(&self, world: DVec3) -> Result<Projection, ProjectionError> {
        let camera = self.0.pose.view_point(world, self.0.clip);
        if !camera.is_finite() {
            return Err(ProjectionError::NonFinite);
        }
        let depth = self.depth(camera.z)?;
        let normalized = camera.truncate() / camera.z;
        let k = self.0.intrinsics;
        let pixel = k.focal() * distort(k.distortion(), normalized)?.0 + k.center();
        self.check_pixel(pixel)?;
        Ok(Projection {
            camera,
            normalized,
            pixel,
            ndc: k.screen_ndc(pixel).extend(depth),
        })
    }

    pub fn contains(&self, world: DVec3) -> bool {
        self.project(world).is_ok()
    }

    fn bearing(&self, pixel: DVec2) -> Result<DVec3, ProjectionError> {
        self.check_pixel(pixel)?;
        let k = self.0.intrinsics;
        let target = (pixel - k.center()) / k.focal();
        if !target.is_finite() {
            return Err(ProjectionError::NonFinite);
        }
        if k.distortion() == Distortion::None {
            return Ok(target.extend(1.0));
        }
        // Damped Newton from the optical axis, never stepping across a fold.
        let mut x = DVec2::ZERO;
        for _ in 0..32 {
            let (value, jacobian) = distort(k.distortion(), x)?;
            let residual = value - target;
            let error = (residual * k.focal()).length();
            if error <= 1e-9 {
                return Ok(x.extend(1.0));
            }
            let Some(inverse) = jacobian.try_inverse() else {
                break;
            };
            let mut step = inverse * residual;
            let next = (0..24).find_map(|_| {
                let candidate = x - step;
                step *= 0.5;
                let (trial, _) = distort(k.distortion(), candidate).ok()?;
                (((trial - target) * k.focal()).length() < error).then_some(candidate)
            });
            let Some(next) = next else { break };
            x = next;
        }
        Err(ProjectionError::InverseDidNotConverge)
    }

    /// Lift a physical pixel at a camera-space Z depth (not distance along a ray).
    pub fn unproject(&self, pixel: DVec2, z: f64) -> Result<DVec3, ProjectionError> {
        self.depth(z)?;
        let world = self
            .0
            .pose
            .camera_to_world()
            .transform_point3(self.bearing(pixel)? * z);
        world
            .is_finite()
            .then_some(world)
            .ok_or(ProjectionError::NonFinite)
    }

    pub fn ray(&self, pixel: DVec2) -> Result<Ray, ProjectionError> {
        let vector = self.0.pose.orientation() * self.bearing(pixel)?;
        let direction = vector.try_normalize().ok_or(ProjectionError::NonFinite)?;
        Ok(Ray {
            origin: self.0.pose.center(),
            direction,
        })
    }
}

// Brown–Conrady with p=(p2,p1), tangential term r²p + 2(p·x)x.
// Bound the smallest Jacobian eigenvalue throughout the disk, so a point
// past a polynomial fold cannot re-enter the image on a second branch.
fn distort(lens: Distortion, x: DVec2) -> Result<(DVec2, DMat2), ProjectionError> {
    if !x.is_finite() {
        return Err(ProjectionError::NonFinite);
    }
    let Distortion::OpenCv { k1, k2, p1, p2 } = lens else {
        return Ok((x, DMat2::IDENTITY));
    };
    let r2 = x.length_squared();
    let p = DVec2::new(p2, p1);
    // Minimum of d(r * radial)/dr = 1 + 3 k1 r² + 5 k2 r⁴.
    // The other radial eigenvalue is its average over [0,r].
    let t = if k2 > 0.0 {
        (-0.3 * k1 / k2).clamp(0.0, r2)
    } else {
        r2
    };
    let lower = (1.0 + t * (3.0 * k1 + 5.0 * k2 * t)).min(1.0) - 6.0 * p.length() * r2.sqrt();
    if !lower.is_finite() || lower <= 0.0 {
        return Err(ProjectionError::OutsideLens);
    }
    let scale = 1.0 + r2 * (k1 + k2 * r2) + 2.0 * p.dot(x);
    let value = x * scale + p * r2;
    let slope = 2.0 * (k1 + 2.0 * k2 * r2);
    let column =
        |i: DVec2| i * scale + x * (slope * x.dot(i) + 2.0 * p.dot(i)) + p * (2.0 * x.dot(i));
    let jacobian = DMat2::from_cols(column(DVec2::X), column(DVec2::Y));
    if !jacobian.is_finite() || !value.is_finite() {
        return Err(ProjectionError::NonFinite);
    }
    Ok((value, jacobian))
}

#[cfg(test)]
mod tests;

mod model;
pub use model::{ModelRequest, ModelRequestError, SceneInstance};

mod navigation;
pub use navigation::Navigation;

pub mod inspection;

pub mod picking;
