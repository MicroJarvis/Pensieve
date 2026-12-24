//! Versioned GPU-independent render request and CPU projection reference.
//!
//! P4-F01 stops at a validated scene/camera boundary. Upload, projection
//! kernels, sorting, rasterization, compositing and readback belong to later
//! features and therefore do not appear in this API.

use spirula_core::{
    DomainError, ErrorCode, PinholeCamera, SplatSet, try_mat_vec, try_vec_sub, vec3_array,
};

pub const RENDER_CONTRACT_VERSION: u32 = 1;
const SUPPORTED_SH_DEGREE: u8 = 0;

fn error(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("render error message")
        .with_context(spirula_core::ContextKey::Field, field)
        .expect("render field")
}

/// Primitive parameterization admitted by the P4-F01 CPU reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderPrimitive {
    /// Degree-0 Gaussian splats with log scales, logit opacity and DC color.
    Gaussian3d,
    /// Future reference primitive; kept explicit so it cannot be silently used.
    MipGaussian,
    /// Future generalized Gaussian primitive.
    GutGaussian,
}

impl RenderPrimitive {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gaussian3d => "3dgs",
            Self::MipGaussian => "mip",
            Self::GutGaussian => "3dgut",
        }
    }
}

/// Color encoding at the scene/render boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorSpace {
    LinearRgb,
    Srgb,
}

impl ColorSpace {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LinearRgb => "linear-rgb",
            Self::Srgb => "srgb",
        }
    }
}

/// Numerical thresholds shared by later projection/raster stages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderThresholds {
    /// Hard alpha cutoff used by later rasterization stages.
    pub alpha_cutoff: f64,
    /// Stop compositing when remaining transmittance is at or below this value.
    pub early_out_transmittance: f64,
}

impl Default for RenderThresholds {
    fn default() -> Self {
        Self {
            alpha_cutoff: 1e-4,
            early_out_transmittance: 1e-4,
        }
    }
}

impl RenderThresholds {
    pub(crate) fn validate(self) -> Result<(), DomainError> {
        if !self.alpha_cutoff.is_finite() || !(0.0..=1.0).contains(&self.alpha_cutoff) {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "alpha_cutoff",
                "must be finite and in [0,1]",
            ));
        }
        if !self.early_out_transmittance.is_finite()
            || !(0.0..=1.0).contains(&self.early_out_transmittance)
            || self.early_out_transmittance == 0.0
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "early_out_transmittance",
                "must be finite and in (0,1]",
            ));
        }
        Ok(())
    }
}

/// Visibility contract for tile projection, independent of opacity and storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectionPolicy {
    /// Retain full image coverage, including the outer half-pixel strip.
    Conservative,
    /// Apply the native training producer's clipped-AABB mask before binning.
    NativeTraining,
}

/// Complete, validated host-side render request.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderRequest {
    pub contract_version: u32,
    pub camera: PinholeCamera,
    pub scene: SplatSet,
    pub primitive: RenderPrimitive,
    pub color_space: ColorSpace,
    pub sh_degree: u8,
    pub thresholds: RenderThresholds,
    pub projection_policy: ProjectionPolicy,
    pub(crate) native: Option<NativeSnapshot>,
}

/// Internal immutable render adaptation, never a second trainable model.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NativeSnapshot {
    pub raw_quats: Vec<[f32; 4]>,
    pub colors: Vec<[f64; 3]>,
    pub source_digest: [u8; 32],
}

#[derive(Debug)]
pub(crate) struct ResidentRenderFrame {
    pub projection_policy: ProjectionPolicy,
    pub device_radii: bool,
    pub camera: PinholeCamera,
    pub count: usize,
    pub thresholds: RenderThresholds,
    pub source_digest: [u8; 32],
    pub model_slot: (spirula_gpu::ContextId, spirula_gpu::ContextGeneration, u64),
}

#[derive(Clone, Copy)]
pub(crate) enum RenderInput<'a> {
    Host(&'a RenderRequest),
    Resident(&'a ResidentRenderFrame),
}

impl<'a> RenderInput<'a> {
    pub(crate) fn projection_policy(self) -> ProjectionPolicy {
        match self {
            Self::Host(request) => request.projection_policy,
            Self::Resident(frame) => frame.projection_policy,
        }
    }

    pub(crate) fn camera(self) -> &'a PinholeCamera {
        match self {
            Self::Host(request) => &request.camera,
            Self::Resident(frame) => &frame.camera,
        }
    }

    pub(crate) fn count(self) -> usize {
        match self {
            Self::Host(request) => request.scene.len(),
            Self::Resident(frame) => frame.count,
        }
    }

    pub(crate) fn thresholds(self) -> RenderThresholds {
        match self {
            Self::Host(request) => request.thresholds,
            Self::Resident(frame) => frame.thresholds,
        }
    }

    pub(crate) fn extent(self) -> (u32, u32) {
        (self.camera().width(), self.camera().height())
    }

    pub(crate) fn validate(self) -> Result<(), DomainError> {
        match self {
            Self::Host(request) => request.validate(),
            Self::Resident(frame) => frame.thresholds.validate(),
        }
    }

    pub(crate) fn host(self) -> Result<&'a RenderRequest, DomainError> {
        match self {
            Self::Host(request) => Ok(request),
            Self::Resident(_) => Err(error(
                ErrorCode::InvalidArgument,
                "scene",
                "operation requires host render parameters",
            )),
        }
    }
}

impl RenderRequest {
    pub fn try_new(
        camera: PinholeCamera,
        scene: SplatSet,
        primitive: RenderPrimitive,
        color_space: ColorSpace,
        sh_degree: u8,
        thresholds: RenderThresholds,
    ) -> Result<Self, DomainError> {
        let request = Self {
            contract_version: RENDER_CONTRACT_VERSION,
            camera,
            scene,
            primitive,
            color_space,
            sh_degree,
            thresholds,
            projection_policy: ProjectionPolicy::Conservative,
            native: None,
        };
        request.validate()?;
        Ok(request)
    }

    /// Revalidate public fields at every execution boundary.
    pub fn validate(&self) -> Result<(), DomainError> {
        if self.contract_version != RENDER_CONTRACT_VERSION {
            return Err(error(
                ErrorCode::UnsupportedVersion,
                "contract_version",
                "unsupported render contract version",
            ));
        }
        if self.primitive != RenderPrimitive::Gaussian3d {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "primitive",
                format!("{} is not implemented by P4-F01", self.primitive.as_str()),
            ));
        }
        if self.color_space != ColorSpace::LinearRgb {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "color_space",
                format!("{} is not implemented by P4-F01", self.color_space.as_str()),
            ));
        }
        if self.sh_degree != SUPPORTED_SH_DEGREE {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "sh_degree",
                "only degree-0 DC color is available in P4-F01",
            ));
        }
        self.thresholds.validate()?;
        if let Some(native) = &self.native
            && (native.raw_quats.len() != self.scene.len()
                || native.colors.len() != self.scene.len()
                || native.raw_quats.iter().flatten().any(|v| !v.is_finite())
                || native.raw_quats.iter().any(|q| {
                    let norm = nalgebra::Vector4::from_row_slice(q).norm_squared();
                    !norm.is_finite() || norm <= 0.0
                })
                || native.colors.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "native_snapshot",
                "invalid native render adaptation",
            ));
        }
        if self.scene.is_empty() {
            return Err(error(
                ErrorCode::InvalidArgument,
                "scene",
                "scene must contain at least one splat",
            ));
        }
        if self.camera.width() == 0 || self.camera.height() == 0 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "image_size",
                "render dimensions must be positive",
            ));
        }
        Ok(())
    }
    pub(crate) fn native_storage(&self) -> bool {
        self.native.is_some()
    }
    pub(crate) fn quaternion(&self, index: usize) -> [f64; 4] {
        if let Some(native) = &self.native {
            native.raw_quats[index].map(f64::from)
        } else {
            spirula_core::quat_wxyz(&self.scene.splats()[index].rotation())
        }
    }
    pub(crate) fn rotation_matrix(&self, index: usize) -> nalgebra::Matrix3<f64> {
        if self.native.is_none() {
            return spirula_core::quat_to_rotation(&self.scene.splats()[index].rotation());
        }
        let q = self.quaternion(index);
        nalgebra::UnitQuaternion::new_normalize(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]))
            .to_rotation_matrix()
            .into_inner()
    }
}

/// CPU reference output for the scene/camera boundary. Later stages consume
/// this stable projection record to build tiles and rasterize.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectedGaussian {
    pub source_index: usize,
    pub pixel: [f64; 2],
    /// Positive OpenGL camera depth (`-camera_z`).
    pub depth: f64,
    pub opacity: f64,
    pub base_color: [f64; 3],
}

pub struct CpuReference;

impl CpuReference {
    /// Project all splat means using the P3 camera convention. This function
    /// intentionally emits no pixels and performs no sorting or compositing.
    pub fn project(request: &RenderRequest) -> Result<Vec<ProjectedGaussian>, DomainError> {
        request.validate()?;
        let pose = request.camera.pose();
        let rotation = pose.rotation().transpose();
        let translation = pose.translation();
        request
            .scene
            .splats()
            .iter()
            .enumerate()
            .map(|(source_index, splat)| {
                let delta = try_vec_sub(splat.mean(), translation)?;
                let camera = try_mat_vec(rotation, delta)?;
                if !camera.z.is_finite() || camera.z >= 0.0 {
                    return Err(error(
                        ErrorCode::ValueOutOfRange,
                        "camera_z",
                        "splat is behind or on the OpenGL camera plane",
                    ));
                }
                let pixel = request.camera.project_world(splat.mean())?;
                let base = splat.base_color();
                Ok(ProjectedGaussian {
                    source_index,
                    pixel: [pixel.x, pixel.y],
                    depth: -camera.z,
                    opacity: splat.opacity(),
                    base_color: vec3_array(&base),
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::{CameraPose, GaussianSplat, OpenCvDistortion, Quat, try_vec3};

    fn camera() -> PinholeCamera {
        PinholeCamera::try_new(
            64,
            48,
            32.0,
            32.0,
            32.0,
            24.0,
            OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
            CameraPose::identity(),
        )
        .unwrap()
    }

    fn scene() -> SplatSet {
        SplatSet::try_from_splats(vec![
            GaussianSplat::try_new(
                try_vec3(0.0, 0.0, -2.0).unwrap(),
                Quat::identity(),
                try_vec3(0.0, 0.0, 0.0).unwrap(),
                0.0,
                try_vec3(0.0, 0.0, 0.0).unwrap(),
            )
            .unwrap(),
        ])
        .unwrap()
    }

    #[test]
    fn cpu_projection_matches_opengl_center_and_depth() {
        let request = RenderRequest::try_new(
            camera(),
            scene(),
            RenderPrimitive::Gaussian3d,
            ColorSpace::LinearRgb,
            0,
            RenderThresholds::default(),
        )
        .unwrap();
        let projected = CpuReference::project(&request).unwrap();
        assert_eq!(projected.len(), 1);
        assert_eq!(projected[0].source_index, 0);
        assert_eq!(projected[0].pixel, [32.0, 24.0]);
        assert_eq!(projected[0].depth, 2.0);
        assert!((projected[0].opacity - 0.5).abs() < 1e-12);
    }

    #[test]
    fn unsupported_options_and_thresholds_are_typed() {
        let err = RenderRequest::try_new(
            camera(),
            scene(),
            RenderPrimitive::MipGaussian,
            ColorSpace::LinearRgb,
            0,
            RenderThresholds::default(),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);

        let err = RenderRequest::try_new(
            camera(),
            scene(),
            RenderPrimitive::Gaussian3d,
            ColorSpace::LinearRgb,
            1,
            RenderThresholds::default(),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);

        let err = RenderRequest::try_new(
            camera(),
            scene(),
            RenderPrimitive::Gaussian3d,
            ColorSpace::LinearRgb,
            0,
            RenderThresholds {
                alpha_cutoff: f64::NAN,
                ..RenderThresholds::default()
            },
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn behind_camera_is_rejected_without_partial_output() {
        let scene = SplatSet::try_from_splats(vec![
            GaussianSplat::try_new(
                try_vec3(0.0, 0.0, 2.0).unwrap(),
                Quat::identity(),
                try_vec3(0.0, 0.0, 0.0).unwrap(),
                0.0,
                try_vec3(0.0, 0.0, 0.0).unwrap(),
            )
            .unwrap(),
        ])
        .unwrap();
        let request = RenderRequest::try_new(
            camera(),
            scene,
            RenderPrimitive::Gaussian3d,
            ColorSpace::LinearRgb,
            0,
            RenderThresholds::default(),
        )
        .unwrap();
        let err = CpuReference::project(&request).unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn contract_version_is_checked_at_projection() {
        let mut request = RenderRequest::try_new(
            camera(),
            scene(),
            RenderPrimitive::Gaussian3d,
            ColorSpace::LinearRgb,
            0,
            RenderThresholds::default(),
        )
        .unwrap();
        request.contract_version += 1;
        let err = CpuReference::project(&request).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnsupportedVersion);
    }
}
