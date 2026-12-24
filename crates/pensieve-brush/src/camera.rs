use brush_render::{
    camera::{Camera as UpstreamCamera, focal_to_fov},
    kernels::camera_model::{CameraModel, radial_tangential_8::RadialTangential8Params},
};
use glam::UVec2;
use pensieve_scene::camera::{Camera, ClipPlanes, Distortion, Intrinsics, Pose};

/// The adapter retains resolution and clip planes. The upstream camera has
/// neither. Apply viewport clipping separately before submitting geometry.
pub struct RenderCamera {
    raw: UpstreamCamera,
    size: UVec2,
    clip: ClipPlanes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraConversionError {
    UnsupportedModel,
    UnsupportedCoefficients,
    PrecisionLoss,
    InvalidFieldOfView,
    InvalidPose,
    InvalidCalibration,
}

impl std::fmt::Display for CameraConversionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "camera conversion error: {self:?}")
    }
}

impl std::error::Error for CameraConversionError {}

fn narrow(value: f64) -> Result<f32, CameraConversionError> {
    let result = value as f32;
    if !result.is_finite() || (value != 0.0 && result == 0.0) {
        return Err(CameraConversionError::PrecisionLoss);
    }
    Ok(result)
}

impl TryFrom<Camera> for RenderCamera {
    type Error = CameraConversionError;

    fn try_from(camera: Camera) -> Result<Self, Self::Error> {
        let k = camera.intrinsics;
        let size = k.size();
        let model = match k.distortion() {
            Distortion::None => CameraModel::Pinhole,
            Distortion::OpenCv { k1, k2, p1, p2 } => {
                CameraModel::RadialTangential8(RadialTangential8Params {
                    k1: narrow(k1)?,
                    k2: narrow(k2)?,
                    p1: narrow(p1)?,
                    p2: narrow(p2)?,
                    ..Default::default()
                })
            }
        };
        let focal = k.focal();
        let raw = UpstreamCamera::new(
            camera.pose.center().as_vec3(),
            camera.pose.orientation().as_quat().normalize(),
            focal_to_fov(focal.x, size.x, &model),
            focal_to_fov(focal.y, size.y, &model),
            (k.center() / size.as_dvec2()).as_vec2(),
            model,
        );
        let mapped = Self {
            raw,
            size,
            clip: camera.clip,
        };
        // Brush inverts the RT8 radial polynomial by fixed-point iteration.
        // A finite angle alone does not guarantee a usable calibration.
        let recovered = mapped.to_scene()?.intrinsics;
        let edge_error = ((recovered.focal() / focal - 1.0) * size.as_dvec2()).abs();
        if edge_error.max_element() > 0.01 || recovered.center().distance(k.center()) > 0.01 {
            return Err(CameraConversionError::PrecisionLoss);
        }
        Ok(mapped)
    }
}

impl RenderCamera {
    /// Recover the actual FP32 calibration seen by the renderer.
    pub fn to_scene(&self) -> Result<Camera, CameraConversionError> {
        use CameraConversionError::*;
        let raw = self.raw;
        let lens = match raw.camera_model {
            CameraModel::Pinhole => Distortion::None,
            CameraModel::RadialTangential8(p) => {
                if [p.k3, p.k4, p.k5, p.k6] != [0.0; 4] {
                    return Err(UnsupportedCoefficients);
                }
                Distortion::OpenCv {
                    k1: p.k1.into(),
                    k2: p.k2.into(),
                    p1: p.p1.into(),
                    p2: p.p2.into(),
                }
            }
            _ => return Err(UnsupportedModel),
        };
        if ![raw.fov_x, raw.fov_y]
            .into_iter()
            .all(|f| f > 0.0 && f < std::f64::consts::PI)
        {
            return Err(InvalidFieldOfView);
        }
        if !raw.rotation.is_normalized()
            || !raw.position.is_finite()
            || !raw.world_to_local().is_finite()
        {
            return Err(InvalidPose);
        }
        let intrinsics = Intrinsics::new(
            self.size,
            raw.focal(self.size).as_dvec2(),
            raw.center(self.size).as_dvec2(),
            lens,
        )
        .map_err(|_| InvalidCalibration)?;
        let rotation = raw.rotation.as_dquat().normalize().conjugate();
        let pose =
            Pose::new(rotation, rotation * -raw.position.as_dvec3()).map_err(|_| InvalidPose)?;
        Ok(Camera {
            intrinsics,
            pose,
            clip: self.clip,
        })
    }
}

#[cfg(test)]
mod tests;
