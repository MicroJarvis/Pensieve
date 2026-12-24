use brush_render::{
    camera::{Camera as UpstreamCamera, focal_to_fov},
    kernels::camera_model::{CameraModel, radial_tangential_8::RadialTangential8Params},
};
use glam::{DMat3, DVec2, UVec2};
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
    /// FP32 world coordinates or the actual view transform can exhaust
    /// the pixel budget anywhere in the camera's visible depth interval.
    ViewPrecisionLoss,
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
        check_view_precision(camera, &raw, recovered)?;
        Ok(mapped)
    }
}

// Find a disk containing all visible undistorted directions. Its boundary
// must map beyond the farthest image corner or already be outside the
// viewport's monotone branch. The tangential displacement is <= 3 |p| r².
fn view_radius(k: Intrinsics, k1: f64, k2: f64, p: f64) -> Option<f64> {
    let edge = k
        .center()
        .abs()
        .max((k.size().as_dvec2() - k.center()).abs());
    let corner = (edge / k.focal()).length();
    let mut r = corner;
    for _ in 0..64 {
        let s = r * r;
        let scale = 1.0 + s * (k1 + k2 * s) - 3.0 * p * r;
        let slope = 1.0 + s * (3.0 * k1 + 5.0 * k2 * s) - 6.0 * p * r;
        if r * scale >= corner || slope <= 0.0 {
            return Some(r);
        }
        r *= 1.125;
    }
    None
}

fn check_view_precision(
    camera: Camera,
    raw: &UpstreamCamera,
    recovered: Intrinsics,
) -> Result<(), CameraConversionError> {
    use CameraConversionError::ViewPrecisionLoss;
    let k = camera.intrinsics;
    let (k1, k2, p) = match k.distortion() {
        Distortion::None => (0.0, 0.0, 0.0),
        Distortion::OpenCv { k1, k2, p1, p2 } => (k1, k2, p1.hypot(p2)),
    };
    let radius = view_radius(k, k1, k2, p).ok_or(ViewPrecisionLoss)?;
    let direction = DVec2::splat(radius).extend(1.0);
    let near = camera.clip.near();
    let inverse = camera.pose.camera_to_world();
    let view = raw.world_to_local().as_daffine3();

    // Divide all coordinate bounds by the true Z. For Pw = C + Z Rᵀ d
    // the constant term is largest at near. Compose in f64 to measure
    // the actual FP32 matrix and translation bias, including inversion.
    let world = inverse.translation.abs() / near + inverse.matrix3.abs() * direction;
    let residual = view * inverse;
    let bias =
        residual.translation.abs() / near + (residual.matrix3 - DMat3::IDENTITY).abs() * direction;
    // Each term in a dot product of n nonzero terms is rounded once
    // on input, once on multiplication and at most n-1 times on addition.
    // Adding the translation rounds the *result* after cancellation.
    // Counting it against |t| would penalize even an axial displacement.
    let linear = view.matrix3.abs() * world;
    let magnitude = linear + view.translation.abs() / near;
    let u = f64::from(f32::EPSILON) * 0.5;
    // Include absolute error for very small coordinates flushed to zero.
    let mut error = bias + 16.0 * f64::from(f32::MIN_POSITIVE) / near;
    for axis in 0..3 {
        let row = view.matrix3.row(axis);
        let n = row.to_array().into_iter().filter(|&v| v != 0.0).count();
        // An exact signed permutation needs only the input cast.
        let ops = if n == 1 && row.abs().max_element() == 1.0 {
            1
        } else {
            n + 1
        };
        let gamma = ops as f64 * u / (1.0 - ops as f64 * u);
        error[axis] += gamma * linear[axis];
        error[axis] += u * (direction[axis] + error[axis]);
    }
    if !error.is_finite()
        || error.z >= 1.0
        || near < f64::from(f32::MIN_POSITIVE)
        || world.max(magnitude).max_element() * camera.clip.far() >= f64::from(f32::MAX)
    {
        return Err(ViewPrecisionLoss);
    }
    // Perspective divide followed by a Lipschitz bound for Brown–Conrady.
    let shift = (error.truncate().length() + radius * error.z) / (1.0 - error.z);
    let r = radius + shift;
    let gain = 1.0 + 3.0 * k1.abs() * r * r + 5.0 * k2.abs() * r.powi(4) + 6.0 * p * r;
    let focal = recovered.focal().max_element();
    // The pinhole kernel multiplies by focal before dividing by Z.
    // RT8 computes r^6 even when the high-order coefficients are zero.
    let intermediate = match k.distortion() {
        Distortion::None => focal * (radius + error.truncate().max_element()) * camera.clip.far(),
        Distortion::OpenCv { .. } => r.powi(6).max(gain * r),
    };
    if intermediate >= f64::from(f32::MAX) * (1.0 - 32.0 * u) {
        return Err(ViewPrecisionLoss);
    }
    let calibration = recovered.center().distance(k.center())
        + (recovered.focal() - k.focal()).abs().max_element() * gain * r;
    // Reserve rounding headroom for the FP32 lens and pixel operations.
    let rounding = 32.0 * u * (focal * gain * r + recovered.center().length());
    let pixels = shift * gain * focal + calibration + rounding;
    if !pixels.is_finite() || pixels > 0.5 {
        return Err(ViewPrecisionLoss);
    }
    Ok(())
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
