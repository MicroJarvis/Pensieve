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
    pub const fn vector(self) -> DVec3 {
        [DVec3::X, DVec3::Y, DVec3::Z][self as usize]
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GizmoSpace {
    World,
    Local,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handle {
    Translate(Axis),
    TranslatePlane(Axis),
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
    Plane {
        origin: DVec3,
        normal: DVec3,
        u: DVec3,
        v: DVec3,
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
    /// Build a handle in world space. Call `geometry_in_space` for a local
    /// handle aligned to the node's rotated basis.
    pub fn geometry(self, value: Transform, size: f64) -> Result<Geometry, DragError> {
        self.geometry_in_space(value, size, GizmoSpace::World)
    }

    pub fn geometry_in_space(
        self,
        value: Transform,
        size: f64,
        space: GizmoSpace,
    ) -> Result<Geometry, DragError> {
        value.validate()?;
        if !size.is_finite() || !(1e-6..=1e6).contains(&size) {
            return Err(DragError::InvalidGeometry);
        }
        let origin = DVec3::from_array(value.translation.map(f64::from));
        let basis = |axis: Axis| {
            if space == GizmoSpace::Local {
                rotation(value) * axis.vector()
            } else {
                axis.vector()
            }
        };
        let direction = match self {
            Self::Rotate(axis) => {
                return Ok(Geometry::Ring {
                    center: origin,
                    normal: basis(axis),
                    radius: size,
                });
            }
            Self::Translate(axis) => basis(axis),
            Self::TranslatePlane(axis) => {
                let normal = basis(axis);
                let u = basis(match axis {
                    Axis::X => Axis::Y,
                    Axis::Y => Axis::Z,
                    Axis::Z => Axis::X,
                });
                return Ok(Geometry::Plane {
                    origin,
                    normal,
                    u,
                    v: normal.cross(u).normalize(),
                });
            }
            Self::Scale(axis) => basis(axis),
            Self::UniformScale => {
                if space == GizmoSpace::Local {
                    rotation(value) * (DVec3::X + DVec3::Y).normalize()
                } else {
                    (DVec3::X + DVec3::Y).normalize()
                }
            }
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
            Self::Plane { origin, normal, .. } => {
                let v = ray.origin - origin;
                let denom = d.dot(normal);
                if denom.abs() < 1e-6 {
                    return Err(DragError::AmbiguousRay);
                }
                let t = -v.dot(normal) / denom;
                (t, v + t * d)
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
    initial_stack: ModifierEvaluator,
    id: ModifierId,
    initial: Transform,
    handle: Handle,
    geometry: Geometry,
    start: DVec3,
    space: GizmoSpace,
    snap: Option<f64>,
    fine: bool,
}

impl<'a> Drag<'a> {
    pub fn begin(
        stack: &'a mut ModifierEvaluator,
        id: ModifierId,
        handle: Handle,
        size: f64,
        ray: Ray,
    ) -> Result<Self, DragError> {
        Self::begin_in_space(stack, id, handle, size, ray, GizmoSpace::World)
    }

    pub fn begin_in_space(
        stack: &'a mut ModifierEvaluator,
        id: ModifierId,
        handle: Handle,
        size: f64,
        ray: Ray,
        space: GizmoSpace,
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
        let initial_stack = stack.clone();
        let geometry = handle.geometry_in_space(initial, size, space)?;
        let start = geometry.project(ray)?;
        if matches!(handle, Handle::Scale(_) | Handle::UniformScale) && start.length() < size * 1e-6
        {
            return Err(DragError::AmbiguousRay);
        }
        Ok(Self {
            stack,
            initial_stack,
            id,
            initial,
            handle,
            geometry,
            start,
            space,
            snap: None,
            fine: false,
        })
    }

    pub fn with_snap(mut self, step: f64) -> Result<Self, DragError> {
        if !step.is_finite() || step <= 0. {
            return Err(DragError::InvalidGeometry);
        }
        self.snap = Some(step);
        Ok(self)
    }

    pub fn with_fine_nudge(mut self, enabled: bool) -> Self {
        self.fine = enabled;
        self
    }

    /// Restore the pointer-down transform without publishing a history entry.
    pub fn cancel(self) -> Result<(), DragError> {
        *self.stack = self.initial_stack;
        Ok(())
    }

    pub fn update(&mut self, points: &AssetPoints, ray: Ray) -> Result<EvaluatedScene, DragError> {
        let current = self.geometry.project(ray)?;
        let mut value = self.initial;
        match self.handle {
            Handle::Translate(axis) => {
                let origin = DVec3::from_array(value.translation.map(f64::from));
                let direction = if self.space == GizmoSpace::Local {
                    rotation(self.initial) * axis.vector()
                } else {
                    axis.vector()
                };
                let mut amount = (current - self.start).dot(direction);
                if self.fine {
                    amount *= 0.1;
                }
                if let Some(step) = self.snap {
                    amount = (amount / step).round() * step;
                }
                value.translation = (origin + direction * amount).as_vec3().to_array();
            }
            Handle::TranslatePlane(_) => {
                let geometry = self
                    .handle
                    .geometry_in_space(self.initial, 1., self.space)?;
                let Geometry::Plane { u, v, .. } = geometry else {
                    return Err(DragError::InvalidGeometry);
                };
                let mut u_amount = (current - self.start).dot(u);
                let mut v_amount = (current - self.start).dot(v);
                if self.fine {
                    u_amount *= 0.1;
                    v_amount *= 0.1;
                }
                if let Some(step) = self.snap {
                    u_amount = (u_amount / step).round() * step;
                    v_amount = (v_amount / step).round() * step;
                }
                let origin = DVec3::from_array(value.translation.map(f64::from));
                value.translation = (origin + u * u_amount + v * v_amount).as_vec3().to_array();
            }
            Handle::Rotate(axis) => {
                let n = if self.space == GizmoSpace::Local {
                    rotation(value) * axis.vector()
                } else {
                    axis.vector()
                };
                let mut angle = n
                    .dot(self.start.cross(current))
                    .atan2(self.start.dot(current));
                if self.fine {
                    angle *= 0.1;
                }
                if let Some(step) = self.snap {
                    angle = (angle / step).round() * step;
                }
                value.rotation_xyzw = (DQuat::from_axis_angle(n, angle) * rotation(value))
                    .normalize()
                    .as_quat()
                    .to_array();
            }
            Handle::Scale(_) | Handle::UniformScale => {
                let mut ratio = current.dot(self.start) / self.start.length_squared();
                if self.fine {
                    ratio = 1. + (ratio - 1.) * 0.1;
                }
                if let Some(step) = self.snap {
                    ratio = 1. + ((ratio - 1.) / step).round() * step;
                }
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
