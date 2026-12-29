//! Projection and picking in physical pixels. See docs/camera.md.

pub mod click;
pub mod crop;
mod frames;
pub mod gizmo;
pub mod live;
pub use frames::{DoubleBuffer, ReadFrame};
mod image;
pub use image::NativeImage;

use glam::{DMat2, DVec2, DVec3};
use pensieve_scene::camera::{Camera, Distortion};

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
