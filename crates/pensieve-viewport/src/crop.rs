//! Lightweight line geometry for the live crop-volume overlay.

use crate::Ray;
use glam::{DQuat, DVec3};
use pensieve_scene::modifiers::{CropShape, CropVolume};

#[derive(Clone, Debug, PartialEq)]
pub struct CropGeometry {
    pub vertices: Vec<[f64; 3]>,
    pub edges: Vec<[u32; 2]>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CropHandle {
    Corner(usize),
    Face { axis: usize, side: i8 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropHandlePoint {
    pub handle: CropHandle,
    pub position: [f64; 3],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CropDragError {
    AmbiguousRay,
    InvalidHandle,
}

impl std::fmt::Display for CropDragError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CropDragError {}

impl CropGeometry {
    /// Project two pointer rays onto the selected crop axis. The result is a
    /// local-space delta suitable for `resize_box`, with parallel rays
    /// rejected before any preview or document state is changed.
    pub fn drag_delta(
        volume: CropVolume,
        handle: CropHandle,
        start: Ray,
        current: Ray,
    ) -> Result<DVec3, CropDragError> {
        volume
            .validate()
            .map_err(|_| CropDragError::InvalidHandle)?;
        let CropShape::Box { .. } = volume.shape else {
            return Err(CropDragError::InvalidHandle);
        };
        let (center, rotation, scale) = {
            let center = DVec3::from_array(volume.transform.translation.map(f64::from));
            let rotation =
                DQuat::from_array(volume.transform.rotation_xyzw.map(f64::from)).normalize();
            let scale = DVec3::from_array(volume.transform.scale.map(f64::from));
            (center, rotation, scale)
        };
        let axes = [
            rotation * DVec3::X,
            rotation * DVec3::Y,
            rotation * DVec3::Z,
        ];
        let indices = match handle {
            CropHandle::Face { axis, side } if axis < 3 && (side == -1 || side == 1) => {
                vec![axis]
            }
            CropHandle::Corner(index) if index < 8 => vec![0, 1, 2],
            _ => return Err(CropDragError::InvalidHandle),
        };
        let project = |ray: Ray, axis: DVec3| -> Result<f64, CropDragError> {
            let direction = ray
                .direction
                .try_normalize()
                .ok_or(CropDragError::AmbiguousRay)?;
            let axis = axis.try_normalize().ok_or(CropDragError::AmbiguousRay)?;
            let dot = axis.dot(direction);
            let denominator = 1. - dot * dot;
            if !denominator.is_finite() || denominator <= 1.0e-12 {
                return Err(CropDragError::AmbiguousRay);
            }
            let offset = ray.origin - center;
            Ok((offset.dot(axis) - offset.dot(direction) * dot) / denominator)
        };
        let mut delta = DVec3::ZERO;
        for axis in indices {
            let world_delta = project(current, axes[axis])? - project(start, axes[axis])?;
            let local_delta = world_delta / scale[axis];
            delta[axis] = local_delta;
        }
        Ok(delta)
    }

    /// Begin a crop drag. The returned draft remains detached from document
    /// history until the caller submits the final `resize_box` value.
    pub fn resize_from_rays(
        volume: CropVolume,
        handle: CropHandle,
        start: Ray,
        current: Ray,
    ) -> Result<CropVolume, CropDragError> {
        let delta = Self::drag_delta(volume, handle, start, current)?;
        Self::resize_box(volume, handle, delta).map_err(|_| CropDragError::InvalidHandle)
    }

    /// Return the eight corners and six face centers for a box crop. This is
    /// display geometry only. It never evaluates points or mutates history.
    pub fn handles(
        volume: CropVolume,
    ) -> Result<Vec<CropHandlePoint>, pensieve_scene::modifiers::ModifierError> {
        volume.validate()?;
        let CropShape::Box { half_extents } = volume.shape else {
            return Ok(Vec::new());
        };
        let translation = DVec3::from_array(volume.transform.translation.map(f64::from));
        let rotation = DQuat::from_array(volume.transform.rotation_xyzw.map(f64::from)).normalize();
        let scale = DVec3::from_array(volume.transform.scale.map(f64::from));
        let world = |local: DVec3| rotation * (scale * local) + translation;
        let e = DVec3::from_array(half_extents.map(f64::from));
        let mut result = Vec::with_capacity(14);
        for index in 0..8 {
            let local = DVec3::new(
                if index & 1 == 0 { -e.x } else { e.x },
                if index & 2 == 0 { -e.y } else { e.y },
                if index & 4 == 0 { -e.z } else { e.z },
            );
            result.push(CropHandlePoint {
                handle: CropHandle::Corner(index),
                position: world(local).to_array(),
            });
        }
        for axis in 0..3 {
            for side in [-1_i8, 1_i8] {
                let mut local = DVec3::ZERO;
                local[axis] = f64::from(side) * e[axis];
                result.push(CropHandlePoint {
                    handle: CropHandle::Face { axis, side },
                    position: world(local).to_array(),
                });
            }
        }
        Ok(result)
    }

    /// Resize a box in local coordinates while preserving a strictly positive
    /// extent on every axis. The returned value is a draft for the caller to
    /// preview or commit through its normal document transaction.
    pub fn resize_box(
        mut volume: CropVolume,
        handle: CropHandle,
        delta_local: DVec3,
    ) -> Result<CropVolume, pensieve_scene::modifiers::ModifierError> {
        volume.validate()?;
        let CropShape::Box { mut half_extents } = volume.shape else {
            return Err(pensieve_scene::modifiers::ModifierError::InvalidVolume);
        };
        if !delta_local.is_finite() {
            return Err(pensieve_scene::modifiers::ModifierError::InvalidVolume);
        }
        let mut center_delta = DVec3::ZERO;
        match handle {
            CropHandle::Corner(index) if index < 8 => {
                for axis in 0..3 {
                    let sign = if index & (1 << axis) == 0 { -1. } else { 1. };
                    let movement = sign * delta_local[axis];
                    half_extents[axis] += (movement * 0.5) as f32;
                    center_delta[axis] += delta_local[axis] * 0.5;
                }
            }
            CropHandle::Face { axis, side } if axis < 3 && (side == -1 || side == 1) => {
                half_extents[axis] += (f64::from(side) * delta_local[axis] * 0.5) as f32;
                center_delta[axis] = delta_local[axis] * 0.5;
            }
            _ => return Err(pensieve_scene::modifiers::ModifierError::InvalidVolume),
        }
        if half_extents
            .iter()
            .any(|extent| !extent.is_finite() || *extent < 1.0e-6)
        {
            return Err(pensieve_scene::modifiers::ModifierError::InvalidVolume);
        }
        let rotation = DQuat::from_array(volume.transform.rotation_xyzw.map(f64::from)).normalize();
        let scale = DVec3::from_array(volume.transform.scale.map(f64::from));
        let translation = DVec3::from_array(volume.transform.translation.map(f64::from));
        let translated = translation + rotation * (scale * center_delta);
        volume.transform.translation = translated.as_vec3().to_array();
        CropVolume::boxed(volume.transform, half_extents, volume.keep)
    }
}

impl CropGeometry {
    // Clip before perspective division. Leave lateral clipping to the GPU
    // so a segment can cross the screen even with both endpoints outside.
    pub(crate) fn append_lines(
        &self,
        camera: pensieve_scene::camera::Camera,
        lines: &mut Vec<[f32; 2]>,
    ) {
        let k = camera.intrinsics;
        let project = |p: DVec3| {
            let xy = crate::distort(k.distortion(), p.truncate() / p.z).ok()?.0;
            let ndc = k.screen_ndc(k.focal() * xy + k.center()).as_vec2();
            ndc.is_finite().then(|| ndc.to_array())
        };
        for edge in &self.edges {
            let [mut a, mut b] = edge.map(|i| {
                camera
                    .pose
                    .view_point(DVec3::from_array(self.vertices[i as usize]), camera.clip)
            });
            if a.z > b.z {
                std::mem::swap(&mut a, &mut b);
            }
            let (near, far) = (camera.clip.near(), camera.clip.far());
            if b.z < near || a.z > far {
                continue;
            }
            if a.z < near {
                a = a.lerp(b, (near - a.z) / (b.z - a.z));
            }
            if b.z > far {
                b = a.lerp(b, (far - a.z) / (b.z - a.z));
            }
            if let (Some(start), Some(end)) = (project(a), project(b)) {
                lines.extend([start, end]);
            }
        }
    }

    pub fn from_volume(
        volume: CropVolume,
    ) -> Result<Self, pensieve_scene::modifiers::ModifierError> {
        volume.validate()?;
        Ok(Self::validated(volume))
    }

    pub(crate) fn validated(volume: CropVolume) -> Self {
        let translation = DVec3::from_array(volume.transform.translation.map(f64::from));
        let rotation = DQuat::from_array(volume.transform.rotation_xyzw.map(f64::from)).normalize();
        let scale = DVec3::from_array(volume.transform.scale.map(f64::from));
        let world = |local: DVec3| (rotation * (scale * local) + translation).to_array();
        match volume.shape {
            CropShape::Box { half_extents } => {
                let e = DVec3::from_array(half_extents.map(f64::from));
                Self::cuboid(-e, e, world)
            }
            CropShape::Sphere { radius } => Self::rings(radius, world),
        }
    }

    fn cuboid(lo: DVec3, hi: DVec3, world: impl Fn(DVec3) -> [f64; 3]) -> Self {
        let vertices: Vec<_> = [
            DVec3::new(lo.x, lo.y, lo.z),
            DVec3::new(hi.x, lo.y, lo.z),
            DVec3::new(hi.x, hi.y, lo.z),
            DVec3::new(lo.x, hi.y, lo.z),
            DVec3::new(lo.x, lo.y, hi.z),
            DVec3::new(hi.x, lo.y, hi.z),
            DVec3::new(hi.x, hi.y, hi.z),
            DVec3::new(lo.x, hi.y, hi.z),
        ]
        .into_iter()
        .map(world)
        .collect();
        let edges = vec![
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];
        Self { vertices, edges }
    }

    pub(crate) fn append_box(
        query: pensieve_gpu::BoxSelectQuery,
        camera: pensieve_scene::camera::Camera,
        lines: &mut Vec<[f32; 2]>,
    ) {
        // Do not draw coincident or zero-length segments for flat queries.
        if (0..3).any(|i| query.corner_a[i] == query.corner_b[i]) {
            return;
        }
        let [lo, hi] =
            [query.corner_a, query.corner_b].map(|p| DVec3::from_array(p.map(f64::from)));
        Self::cuboid(lo, hi, |p| p.to_array()).append_lines(camera, lines);
    }

    pub(crate) fn append_sphere(
        query: pensieve_gpu::SphereSelectQuery,
        camera: pensieve_scene::camera::Camera,
        lines: &mut Vec<[f32; 2]>,
    ) {
        let center = DVec3::from_array(query.center.map(f64::from));
        if query.radius > 0. {
            Self::rings(query.radius, |p| (center + p).to_array()).append_lines(camera, lines);
        }
        // A fixed-size cross keeps even a point sphere visible.
        if let Ok(p) = crate::Frustum(camera).project(center) {
            let [x, y] = p.ndc.truncate().as_vec2().to_array();
            let [w, h] = camera.intrinsics.size().as_vec2().to_array();
            lines.extend([
                [x - 8. / w, y],
                [x + 8. / w, y],
                [x, y - 8. / h],
                [x, y + 8. / h],
            ]);
        }
    }

    fn rings(radius: f32, world: impl Fn(DVec3) -> [f64; 3]) -> Self {
        const SEGMENTS: usize = 32;
        let radius = f64::from(radius);
        let mut vertices = Vec::with_capacity(SEGMENTS * 3);
        for ring in 0..3 {
            for segment in 0..SEGMENTS {
                let angle = std::f64::consts::TAU * segment as f64 / SEGMENTS as f64;
                let point = match ring {
                    0 => DVec3::new(radius * angle.cos(), radius * angle.sin(), 0.),
                    1 => DVec3::new(radius * angle.cos(), 0., radius * angle.sin()),
                    _ => DVec3::new(0., radius * angle.cos(), radius * angle.sin()),
                };
                vertices.push(world(point));
            }
        }
        let mut edges = Vec::with_capacity(SEGMENTS * 3);
        for ring in 0..3 {
            let start = (ring * SEGMENTS) as u32;
            for segment in 0..SEGMENTS {
                let a = start + segment as u32;
                let b = start + ((segment + 1) % SEGMENTS) as u32;
                edges.push([a, b]);
            }
        }
        Self { vertices, edges }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_scene::modifiers::{CropKeep, Transform};

    fn ray(origin: DVec3, direction: DVec3) -> Ray {
        Ray { origin, direction }
    }

    #[test]
    fn rotated_box_overlay_has_stable_world_edges() {
        let volume = CropVolume::boxed(
            Transform {
                translation: [2., 3., 4.],
                rotation_xyzw: [0., 0., 0.70710677, 0.70710677],
                ..Default::default()
            },
            [1., 2., 3.],
            CropKeep::KeepInside,
        )
        .unwrap();
        let geometry = CropGeometry::from_volume(volume).unwrap();
        assert_eq!(geometry.vertices.len(), 8);
        assert_eq!(geometry.edges.len(), 12);
        assert!(DVec3::from_array(geometry.vertices[0]).abs_diff_eq(DVec3::new(4., 2., 1.), 1e-12));
    }

    #[test]
    fn sphere_overlay_is_closed_in_all_three_planes() {
        let volume = CropVolume::sphere(Transform::default(), 2., CropKeep::KeepOutside).unwrap();
        let geometry = CropGeometry::from_volume(volume).unwrap();
        assert_eq!(geometry.vertices.len(), 96);
        assert_eq!(geometry.edges.len(), 96);
        assert_eq!(geometry.edges[31], [31, 0]);
        assert_eq!(geometry.edges[63], [63, 32]);
        assert_eq!(geometry.edges[95], [95, 64]);
    }

    #[test]
    fn face_ray_delta_rejects_parallel_and_preserves_opposite_face() {
        let volume =
            CropVolume::boxed(Transform::default(), [1., 1., 1.], CropKeep::KeepInside).unwrap();
        let start = ray(DVec3::new(0.5, 0., 3.), -DVec3::Z);
        let current = ray(DVec3::new(1., 0., 3.), -DVec3::Z);
        let delta = CropGeometry::drag_delta(
            volume,
            CropHandle::Face { axis: 0, side: 1 },
            start,
            current,
        )
        .unwrap();
        assert_eq!(delta, DVec3::new(0.5, 0., 0.));
        let resized =
            CropGeometry::resize_box(volume, CropHandle::Face { axis: 0, side: 1 }, delta).unwrap();
        assert_eq!(resized.transform.translation, [0.25, 0., 0.]);
        assert!(matches!(
            CropGeometry::drag_delta(
                volume,
                CropHandle::Face { axis: 0, side: 1 },
                ray(DVec3::ZERO, DVec3::X),
                ray(DVec3::new(1., 0., 0.), DVec3::X),
            ),
            Err(CropDragError::AmbiguousRay)
        ));
    }
}
