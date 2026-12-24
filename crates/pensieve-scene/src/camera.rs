//! Right-handed scene units, column vectors. At identity +X right, +Y down,
//! +Z forward. Poses map world to camera, with the same units for translation,
//! camera Z and clip distances. No assumption about meters in an SfM scene.
//! Pixel coordinates start at the image corner, so index (i,j) has center
//! (i+0.5,j+0.5). Intrinsics use physical pixels, never logical UI points.

use glam::{DAffine3, DQuat, DVec2, DVec3, DVec4, UVec2};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CameraError {
    UnsupportedCamera(String),
    UnsupportedDistortion(String),
    ParameterCount { expected: usize, actual: usize },
    Resolution,
    FocalLength,
    PrincipalPoint,
    DistortionCoefficients,
    Rotation,
    Translation,
    ClipPlanes,
    PixelIndex,
}

impl std::fmt::Display for CameraError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "camera error: {self:?}")
    }
}

impl std::error::Error for CameraError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Distortion {
    None,
    /// Brown–Conrady in normalized coordinates. COLMAP OPENCV order.
    OpenCv {
        k1: f64,
        k2: f64,
        p1: f64,
        p2: f64,
    },
}

fn parameters<const N: usize>(values: &[f64]) -> Result<[f64; N], CameraError> {
    values.try_into().map_err(|_| CameraError::ParameterCount {
        expected: N,
        actual: values.len(),
    })
}

impl Distortion {
    /// Strict identifiers for a distortion record separate from the camera model.
    pub fn from_named(name: &str, coefficients: &[f64]) -> Result<Self, CameraError> {
        match name {
            "NONE" => {
                parameters::<0>(coefficients)?;
                Ok(Self::None)
            }
            "OPENCV" => {
                let [k1, k2, p1, p2] = parameters(coefficients)?;
                let lens = Self::OpenCv { k1, k2, p1, p2 };
                lens.validate()?;
                Ok(lens)
            }
            _ => Err(CameraError::UnsupportedDistortion(name.into())),
        }
    }

    fn validate(self) -> Result<(), CameraError> {
        if let Self::OpenCv { k1, k2, p1, p2 } = self
            && ![k1, k2, p1, p2].into_iter().all(f64::is_finite)
        {
            return Err(CameraError::DistortionCoefficients);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Intrinsics {
    size: UVec2,
    focal: DVec2,
    center: DVec2,
    distortion: Distortion,
}

impl Intrinsics {
    /// Zero skew. Off-image principal points are legal for cropped images.
    pub fn new(
        size: UVec2,
        focal: DVec2,
        center: DVec2,
        distortion: Distortion,
    ) -> Result<Self, CameraError> {
        if size.min_element() == 0 {
            return Err(CameraError::Resolution);
        }
        if !focal.is_finite() || focal.min_element() <= 0.0 {
            return Err(CameraError::FocalLength);
        }
        if !center.is_finite() {
            return Err(CameraError::PrincipalPoint);
        }
        distortion.validate()?;
        Ok(Self {
            size,
            focal,
            center,
            distortion,
        })
    }

    /// Strict COLMAP camera record, no implicit model fallback or extra terms.
    pub fn from_colmap(size: UVec2, model: &str, values: &[f64]) -> Result<Self, CameraError> {
        let (fx, fy, cx, cy, lens) = match model {
            "SIMPLE_PINHOLE" => {
                let [f, cx, cy] = parameters(values)?;
                (f, f, cx, cy, Distortion::None)
            }
            "PINHOLE" => {
                let [fx, fy, cx, cy] = parameters(values)?;
                (fx, fy, cx, cy, Distortion::None)
            }
            "OPENCV" => {
                let [fx, fy, cx, cy, k1, k2, p1, p2] = parameters(values)?;
                (fx, fy, cx, cy, Distortion::OpenCv { k1, k2, p1, p2 })
            }
            _ => return Err(CameraError::UnsupportedCamera(model.into())),
        };
        Self::new(size, DVec2::new(fx, fy), DVec2::new(cx, cy), lens)
    }

    pub fn size(self) -> UVec2 {
        self.size
    }
    pub fn focal(self) -> DVec2 {
        self.focal
    }
    pub fn center(self) -> DVec2 {
        self.center
    }
    pub fn distortion(self) -> Distortion {
        self.distortion
    }

    pub fn pixel_center(self, index: UVec2) -> Result<DVec2, CameraError> {
        if !index.cmplt(self.size).all() {
            return Err(CameraError::PixelIndex);
        }
        Ok(index.as_dvec2() + DVec2::splat(0.5))
    }

    pub fn contains(self, pixel: DVec2) -> bool {
        pixel.cmpge(DVec2::ZERO).all() && pixel.cmplt(self.size.as_dvec2()).all()
    }

    /// Physical pixels to screen NDC, X right and Y up.
    pub fn screen_ndc(self, pixel: DVec2) -> DVec2 {
        (pixel / self.size.as_dvec2() * 2.0 - DVec2::ONE) * DVec2::new(1.0, -1.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    rotation: DQuat,
    translation: DVec3,
}

impl Pose {
    /// Pc = R Pw + t. glam's quaternion component order is XYZW.
    pub fn new(rotation: DQuat, translation: DVec3) -> Result<Self, CameraError> {
        let unit = DVec4::from_array(rotation.to_array())
            .try_normalize()
            .ok_or(CameraError::Rotation)?;
        let rotation = DQuat::from_vec4(unit);
        if !rotation.is_normalized() {
            return Err(CameraError::Rotation);
        }
        let pose = Self {
            rotation,
            translation,
        };
        if !translation.is_finite() || !pose.center().is_finite() {
            return Err(CameraError::Translation);
        }
        Ok(pose)
    }

    /// Hamilton quaternion in images.txt order, WXYZ, followed by world-to-camera t.
    pub fn from_colmap([w, x, y, z]: [f64; 4], translation: DVec3) -> Result<Self, CameraError> {
        Self::new(DQuat::from_xyzw(x, y, z, w), translation)
    }

    pub fn world_to_camera(self) -> DAffine3 {
        DAffine3::from_rotation_translation(self.rotation, self.translation)
    }

    /// World-to-view transform for inclusive depth clipping. A rotated dot
    /// product and its inverse can lose low bits at either clip plane. Keep
    /// supplied depths and exact Z pass-through strictly ordered.
    pub fn view_point(self, world: DVec3, clip: ClipPlanes) -> DVec3 {
        let transform = self.world_to_camera();
        let mut point = transform.transform_point3(world);
        if !point.is_finite() || point.z <= 0.0 {
            return point;
        }
        let axis = transform.matrix3.row(2);
        if axis.abs() == DVec3::Z && self.translation.z == 0.0 {
            return point;
        }
        // Scale the allowance with operands, not just the result after
        // cancellation. Never bridge an unresolved or very thin depth range.
        let scale = if axis.abs() == DVec3::Z {
            world.z.abs().max(self.translation.z.abs())
        } else {
            world
                .abs()
                .max_element()
                .max(self.translation.abs().max_element())
        };
        let tolerance = (16.0 * f64::EPSILON * scale)
            .min(point.z * f64::EPSILON.sqrt())
            .min((clip.far - clip.near) * 0.25);
        if (point.z - clip.near).abs() <= tolerance {
            point.z = clip.near;
        } else if (point.z - clip.far).abs() <= tolerance {
            point.z = clip.far;
        }
        point
    }

    pub fn camera_to_world(self) -> DAffine3 {
        DAffine3::from_rotation_translation(self.orientation(), self.center())
    }

    /// Local camera axes in world space.
    pub fn orientation(self) -> DQuat {
        self.rotation.conjugate()
    }

    pub fn center(self) -> DVec3 {
        self.orientation() * -self.translation
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipPlanes {
    near: f64,
    far: f64,
}

impl ClipPlanes {
    pub fn new(near: f64, far: f64) -> Result<Self, CameraError> {
        if !near.is_finite() || !far.is_finite() || near <= 0.0 || near >= far {
            return Err(CameraError::ClipPlanes);
        }
        Ok(Self { near, far })
    }

    pub fn near(self) -> f64 {
        self.near
    }
    pub fn far(self) -> f64 {
        self.far
    }

    /// Perspective depth in [0,1], inclusive. Factored to avoid overflowing near*far.
    pub fn ndc_depth(self, z: f64) -> Option<f64> {
        (self.near..=self.far)
            .contains(&z)
            .then(|| ((z - self.near) / z / ((self.far - self.near) / self.far)).min(1.0))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub intrinsics: Intrinsics,
    pub pose: Pose,
    pub clip: ClipPlanes,
}

// All floating-point fields are private inside validated, finite value types.
impl Eq for Camera {}

#[cfg(test)]
mod tests;
