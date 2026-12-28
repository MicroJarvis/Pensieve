//! Asset-space handles for a Transform node. Feed rays from Frustum::ray in
//! the same asset frame. The caller selects the handle and draws its geometry.
use crate::Ray;
use glam::{DQuat, DVec3};
use pensieve_scene::modifiers::{
    Modifier, ModifierError, ModifierEvaluator, ModifierId, Transform,
};
use pensieve_scene::{AssetPoints, EvaluatedScene};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    fn vector(self) -> DVec3 {
        [DVec3::X, DVec3::Y, DVec3::Z][self as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handle {
    Translate(Axis),
    Rotate(Axis),
    Scale(Axis),
    UniformScale,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Geometry {
    Segment {
        origin: DVec3,
        tip: DVec3,
    },
    Ring {
        center: DVec3,
        normal: DVec3,
        radius: f64,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub enum DragError {
    MissingTransform(ModifierId),
    InvalidGeometry,
    AmbiguousRay,
    Modifier(ModifierError),
}

impl std::fmt::Display for DragError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "transform drag error: {self:?}")
    }
}

impl std::error::Error for DragError {}

impl From<ModifierError> for DragError {
    fn from(error: ModifierError) -> Self {
        Self::Modifier(error)
    }
}

fn rotation(value: Transform) -> DQuat {
    DQuat::from_array(value.rotation_xyzw.map(f64::from)).normalize()
}

impl Handle {
    /// Translation and rotation use asset axes. Scale follows the rotated
    /// basis, since the scale channels precede rotation in the node.
    pub fn geometry(self, value: Transform, size: f64) -> Result<Geometry, DragError> {
        value.validate()?;
        if !size.is_finite() || !(1e-6..=1e6).contains(&size) {
            return Err(DragError::InvalidGeometry);
        }
        let origin = DVec3::from_array(value.translation.map(f64::from));
        let direction = match self {
            Self::Rotate(axis) => {
                return Ok(Geometry::Ring {
                    center: origin,
                    normal: axis.vector(),
                    radius: size,
                });
            }
            Self::Translate(axis) => axis.vector(),
            Self::Scale(axis) => rotation(value) * axis.vector(),
            Self::UniformScale => rotation(value) * (DVec3::X + DVec3::Y).normalize(),
        };
        Ok(Geometry::Segment {
            origin,
            tip: origin + size * direction,
        })
    }
}

impl Geometry {
    // Offset from the pivot at the closest point on the axis or the unit
    // radial vector at the ray/plane intersection. Reject edge-on views.
    fn project(self, ray: Ray) -> Result<DVec3, DragError> {
        let d = ray
            .direction
            .try_normalize()
            .ok_or(DragError::AmbiguousRay)?;
        let (t, offset) = match self {
            Self::Segment { origin, tip } => {
                let axis = (tip - origin).normalize();
                let v = ray.origin - origin;
                let perp = d - axis * d.dot(axis);
                if perp.length_squared() < 1e-12 {
                    return Err(DragError::AmbiguousRay);
                }
                let t = -v.dot(perp) / perp.length_squared();
                (t, axis * (v + t * d).dot(axis))
            }
            Self::Ring { center, normal, .. } => {
                let v = ray.origin - center;
                let denom = d.dot(normal);
                if denom.abs() < 1e-6 {
                    return Err(DragError::AmbiguousRay);
                }
                let t = -v.dot(normal) / denom;
                let radial = v + t * d;
                if radial.length_squared() < 1e-24 {
                    return Err(DragError::AmbiguousRay);
                }
                (t, radial.normalize())
            }
        };
        if t <= 0. || !t.is_finite() || !offset.is_finite() {
            return Err(DragError::AmbiguousRay);
        }
        Ok(offset)
    }
}

/// Capturing the evaluator keeps a drag bound to one instance and node.
/// Release by dropping the drag. Each update is relative to pointer-down.
pub struct Drag<'a> {
    stack: &'a mut ModifierEvaluator,
    id: ModifierId,
    initial: Transform,
    handle: Handle,
    geometry: Geometry,
    start: DVec3,
}

impl<'a> Drag<'a> {
    pub fn begin(
        stack: &'a mut ModifierEvaluator,
        id: ModifierId,
        handle: Handle,
        size: f64,
        ray: Ray,
    ) -> Result<Self, DragError> {
        let Some(Modifier::Transform(initial)) = stack
            .nodes()
            .iter()
            .find(|n| n.id == id)
            .map(|n| &n.modifier)
        else {
            return Err(DragError::MissingTransform(id));
        };
        let initial = *initial;
        let geometry = handle.geometry(initial, size)?;
        let start = geometry.project(ray)?;
        if matches!(handle, Handle::Scale(_) | Handle::UniformScale) && start.length() < size * 1e-6
        {
            return Err(DragError::AmbiguousRay);
        }
        Ok(Self {
            stack,
            id,
            initial,
            handle,
            geometry,
            start,
        })
    }

    pub fn update(&mut self, points: &AssetPoints, ray: Ray) -> Result<EvaluatedScene, DragError> {
        let current = self.geometry.project(ray)?;
        let mut value = self.initial;
        match self.handle {
            Handle::Translate(_) => {
                let origin = DVec3::from_array(value.translation.map(f64::from));
                value.translation = (origin + (current - self.start)).as_vec3().to_array();
            }
            Handle::Rotate(axis) => {
                let n = axis.vector();
                let angle = n
                    .dot(self.start.cross(current))
                    .atan2(self.start.dot(current));
                value.rotation_xyzw = (DQuat::from_axis_angle(n, angle) * rotation(value))
                    .normalize()
                    .as_quat()
                    .to_array();
            }
            Handle::Scale(_) | Handle::UniformScale => {
                let ratio = current.dot(self.start) / self.start.length_squared();
                for (i, s) in value.scale.iter_mut().enumerate() {
                    if self.handle == Handle::UniformScale
                        || matches!(self.handle, Handle::Scale(a) if a as usize == i)
                    {
                        *s = (f64::from(*s) * ratio) as f32;
                    }
                }
            }
        }
        // Arc-backed prefix and source are shared until evaluation succeeds.
        let mut staged = self.stack.clone();
        staged.set_modifier(self.id, Modifier::Transform(value))?;
        let scene = staged.evaluate(points)?;
        *self.stack = staged;
        Ok(scene)
    }
}

#[cfg(test)]
mod tests;
