//! Lightweight line geometry for the live crop-volume overlay.

use glam::{DQuat, DVec3};
use pensieve_scene::modifiers::{CropShape, CropVolume};

#[derive(Clone, Debug, PartialEq)]
pub struct CropGeometry {
    pub vertices: Vec<[f64; 3]>,
    pub edges: Vec<[u32; 2]>,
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
}
