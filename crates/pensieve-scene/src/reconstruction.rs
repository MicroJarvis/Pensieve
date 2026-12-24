//! Scene conventions shared by reconstruction adapters and scene consumers.
//! Preserve source coefficients and quaternions exactly. Normalize only when
//! constructing a math pose, never by rewriting the persisted parameters.

use crate::camera::{CameraError, Intrinsics, Pose};
use serde::{Deserialize, Serialize};

/// Both frames are right handed. At identity their axes coincide.
/// Every translation and point uses the same world unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorldFrame {
    RightHandedXRightYDownZForward,
    /// Reject unfamiliar conventions before interpreting any pose.
    #[serde(other)]
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Scale {
    Unknown,
    MetersPerUnit(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleError {
    Unknown,
    Invalid,
}

impl Scale {
    /// A metric consumer must never infer a conversion for an unscaled scene.
    pub fn meters_per_unit(self) -> Result<f64, ScaleError> {
        match self {
            Self::Unknown => Err(ScaleError::Unknown),
            Self::MetersPerUnit(value) if value.is_finite() && value > 0.0 => Ok(value),
            Self::MetersPerUnit(_) => Err(ScaleError::Invalid),
        }
    }
}

/// Original sensor dimensions and the exact COLMAP model and parameter order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    pub width: u32,
    pub height: u32,
    pub model: String,
    pub parameters: Vec<f64>,
}

impl Calibration {
    pub fn intrinsics(&self) -> Result<Intrinsics, CameraError> {
        Intrinsics::from_colmap(
            [self.width, self.height].into(),
            &self.model,
            &self.parameters,
        )
    }
}

/// Column vectors, Pc = R Pw + t. The quaternion is Hamilton WXYZ.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldToCamera {
    pub rotation_wxyz: [f64; 4],
    pub translation: [f64; 3],
}

impl WorldToCamera {
    pub fn pose(self) -> Result<Pose, CameraError> {
        Pose::from_colmap(self.rotation_wxyz, self.translation.into())
    }
}
