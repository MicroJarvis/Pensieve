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

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CropShape {
    Box { half_extents: [f32; 3] },
    Sphere { radius: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CropVolume {
    pub transform: Transform,
    pub shape: CropShape,
    pub keep: CropKeep,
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
        if !world.is_finite() {
            return false;
        }
        let local = self.local_point(world);
        let inside = match self.shape {
            CropShape::Box { half_extents } => {
                let extent = DVec3::from_array(half_extents.map(f64::from));
                let tolerance = 1.0e-9 * extent.max_element().max(1.0);
                local.abs().cmple(extent + DVec3::splat(tolerance)).all()
            }
            CropShape::Sphere { radius } => {
                let radius = f64::from(radius);
                let tolerance = 1.0e-9 * radius.max(1.0);
                local.length_squared() <= radius * radius + tolerance
            }
        };
        match self.keep {
            CropKeep::KeepInside => inside,
            CropKeep::KeepOutside => !inside,
        }
    }

    pub fn local_point(&self, world: DVec3) -> DVec3 {
        let translation = DVec3::from_array(self.transform.translation.map(f64::from));
        let rotation = DQuat::from_array(self.transform.rotation_xyzw.map(f64::from)).normalize();
        let scale = DVec3::from_array(self.transform.scale.map(f64::from));
        (rotation.conjugate() * (world - translation)) / scale
    }
}
