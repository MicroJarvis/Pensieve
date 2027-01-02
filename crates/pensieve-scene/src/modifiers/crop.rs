//! Stable asset-space predicates for non-destructive spatial cropping.

use super::{ModifierError, Transform};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

const MAX_EXTENT: f32 = 1_000_000.0;
const MIN_EXTENT: f32 = 1.0e-6;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CropKeep {
    KeepInside,
    KeepOutside,
}

impl CropKeep {
    pub const fn complement(self) -> Self {
        match self {
            Self::KeepInside => Self::KeepOutside,
            Self::KeepOutside => Self::KeepInside,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum CropShape {
    Box { half_extents: [f32; 3] },
    Sphere { radius: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct CropVolume {
    pub transform: Transform,
    pub shape: CropShape,
    pub keep: CropKeep,
}

impl<'de> Deserialize<'de> for CropVolume {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            transform: Transform,
            shape: CropShape,
            keep: CropKeep,
        }
        let Fields {
            transform,
            shape,
            keep,
        } = Fields::deserialize(deserializer)?;
        let volume = Self {
            transform,
            shape,
            keep,
        };
        volume.validate().map_err(serde::de::Error::custom)?;
        Ok(volume)
    }
}

impl CropVolume {
    pub fn boxed(
        transform: Transform,
        half_extents: [f32; 3],
        keep: CropKeep,
    ) -> Result<Self, ModifierError> {
        let value = Self {
            transform,
            shape: CropShape::Box { half_extents },
            keep,
        };
        value.validate()?;
        Ok(value)
    }

    pub fn sphere(
        transform: Transform,
        radius: f32,
        keep: CropKeep,
    ) -> Result<Self, ModifierError> {
        let value = Self {
            transform,
            shape: CropShape::Sphere { radius },
            keep,
        };
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), ModifierError> {
        self.transform.validate()?;
        match self.shape {
            CropShape::Box { half_extents }
                if half_extents
                    .iter()
                    .all(|v| v.is_finite() && (MIN_EXTENT..=MAX_EXTENT).contains(v)) =>
            {
                Ok(())
            }
            CropShape::Sphere { radius }
                if radius.is_finite() && (MIN_EXTENT..=MAX_EXTENT).contains(&radius) =>
            {
                Ok(())
            }
            CropShape::Box { .. } | CropShape::Sphere { .. } => Err(ModifierError::InvalidVolume),
        }
    }

    /// Evaluate the same local-space predicate for both keep modes. Boundary
    /// points belong to the inside half-space and outside is its complement.
    pub fn keeps(&self, world: DVec3) -> bool {
        self.validate().is_ok() && world.is_finite() && self.predicate()(world)
    }

    /// Prepare inverse TRS and linear local tolerances once per validated node.
    pub(super) fn predicate(self) -> impl Fn(DVec3) -> bool {
        let translation = DVec3::from_array(self.transform.translation.map(f64::from));
        let inverse = DQuat::from_array(self.transform.rotation_xyzw.map(f64::from))
            .normalize()
            .conjugate();
        let scale = DVec3::from_array(self.transform.scale.map(f64::from));
        let expand = |v: f32| {
            let v = f64::from(v);
            v + 1e-9 * v.max(1.)
        };
        let limit = match self.shape {
            CropShape::Box { half_extents } => DVec3::from_array(half_extents.map(expand)),
            CropShape::Sphere { radius } => DVec3::splat(expand(radius).powi(2)),
        };
        move |world| {
            let local = (inverse * (world - translation)) / scale;
            let inside = match self.shape {
                CropShape::Box { .. } => local.abs().cmple(limit).all(),
                CropShape::Sphere { .. } => local.length_squared() <= limit.x,
            };
            match self.keep {
                CropKeep::KeepInside => inside,
                CropKeep::KeepOutside => !inside,
            }
        }
    }
}
