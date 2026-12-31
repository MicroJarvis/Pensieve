//! Physical pixel queries on the same calibrated camera as ModelRequest.
use crate::{Frustum, OrthographicProjection, ProjectionMode, click::PixelRect};
use glam::DVec3;
use pensieve_gpu::picking::{Hit, Identity, Picks, Region};
use pensieve_scene::{
    AssetId, AssetPoints, EvaluatedScene, Mask, PointVersion, SceneNodeId, StablePointId,
    camera::Camera,
};
use std::{cmp::Ordering, collections::HashSet};

/// A non-zero contribution must survive local compositing to count as visible.
/// The boundary is inclusive, so `>= VISIBLE_CONTRIBUTION_THRESHOLD` passes.
pub const VISIBLE_CONTRIBUTION_THRESHOLD: f32 = 1.0 / 255.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickingMode {
    /// Select the nearest candidate whose contribution reaches the threshold.
    VisibleOnly,
    /// Select all projected centers for a rectangle, or all occupied slots for a click.
    Through,
    /// Select the highest-contribution candidate in each pixel.
    Dominant,
}

pub type PickMode = PickingMode;

impl PickingMode {
    #[allow(non_upper_case_globals)]
    pub const VisibleFrontmost: Self = Self::VisibleOnly;
    /// Depth-ordered compositing and contribution cutoff, as in #140.
    #[allow(non_upper_case_globals)]
    pub const DepthFiltered: Self = Self::Dominant;
    #[allow(non_upper_case_globals)]
    pub const AllProjected: Self = Self::Through;
    #[allow(non_upper_case_globals)]
    pub const XRay: Self = Self::Through;
    #[allow(non_upper_case_globals)]
    pub const ByContribution: Self = Self::Dominant;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PickPoint {
    pub asset: AssetId,
    pub instance: SceneNodeId,
    pub stable_id: StablePointId,
}

impl From<Identity> for PickPoint {
    fn from(identity: Identity) -> Self {
        Self {
            asset: identity.asset,
            instance: identity.instance,
            stable_id: identity.stable_id,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PickSelection {
    /// De-duplicated in row-major query order. Through preserves each pixel's
    /// depth order before de-duplication.
    pub points: Vec<PickPoint>,
    /// Selected points for every row-major query pixel.
    pub per_pixel: Vec<Vec<PickPoint>>,
}

impl PickSelection {
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// Apply a selection mode to the bounded local hit table. Hidden points never
/// arrive here because the Brush picking pass excludes them before projection.
pub fn select(picks: &Picks, mode: PickingMode) -> PickSelection {
    let mut points = Vec::new();
    let mut seen = HashSet::new();
    let mut per_pixel = Vec::with_capacity(picks.pixels.len());
    for hits in &picks.pixels {
        let selected = select_pixel(hits, mode);
        let mut pixel = Vec::with_capacity(selected.len());
        for hit in selected {
            let point = PickPoint::from(hit.id);
            if seen.insert(point) {
                points.push(point);
            }
            pixel.push(point);
        }
        per_pixel.push(pixel);
    }
    PickSelection { points, per_pixel }
}

fn select_pixel(hits: &[Hit], mode: PickingMode) -> Vec<Hit> {
    let visible = hits
        .iter()
        .copied()
        .filter(|hit| !hit.occluded && hit.contribution >= VISIBLE_CONTRIBUTION_THRESHOLD);
    match mode {
        PickingMode::VisibleOnly => visible.take(1).collect(),
        PickingMode::Through => hits.to_vec(),
        PickingMode::Dominant => visible
            .min_by(|a, b| dominant_order(*a, *b))
            .into_iter()
            .collect(),
    }
}

fn dominant_order(a: Hit, b: Hit) -> Ordering {
    b.contribution
        .total_cmp(&a.contribution)
        .then_with(|| a.id.depth_order(&b.id))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickQuery {
    camera: Camera,
    region: Region,
    projection: ProjectionMode,
    orthographic: Option<OrthographicProjection>,
}

impl PickQuery {
    /// Supply ModelRequest::camera for the rendered scene. A cropped query
    /// never changes the projection, principal point or physical resolution.
    pub fn new(camera: Camera, origin: [u32; 2], extent: [u32; 2], slots: u32) -> Option<Self> {
        let size = camera.intrinsics.size().to_array();
        Some(Self {
            camera,
            region: Region::new(size, origin, extent, slots)?,
            projection: ProjectionMode::Perspective,
            orthographic: None,
        })
    }

    pub fn with_projection(
        mut self,
        projection: ProjectionMode,
        orthographic: Option<OrthographicProjection>,
    ) -> Self {
        self.projection = projection;
        self.orthographic = (projection == ProjectionMode::Orthographic)
            .then_some(orthographic)
            .flatten();
        self
    }

    pub fn new_with_projection(
        camera: Camera,
        origin: [u32; 2],
        extent: [u32; 2],
        slots: u32,
        projection: ProjectionMode,
        orthographic: Option<OrthographicProjection>,
    ) -> Option<Self> {
        Self::new(camera, origin, extent, slots)
            .map(|query| query.with_projection(projection, orthographic))
    }

    pub fn camera(self) -> Camera {
        self.camera
    }
    pub fn region(self) -> Region {
        self.region
    }
    pub fn projection(self) -> ProjectionMode {
        self.projection
    }
    pub fn orthographic(self) -> Option<OrthographicProjection> {
        self.orthographic
    }
}

/// One visible instance in world coordinates. Borrow the indivisible point
/// table so masks, parameters and row identities cannot drift independently.
#[derive(Clone, Copy)]
pub struct PickInstance<'a> {
    pub node: SceneNodeId,
    pub version: PointVersion,
    pub points: &'a AssetPoints,
}

/// A rectangle owns a point exactly when it contains its projected center.
/// A footprint crossing the boundary never moves the point to another cell.
#[derive(Debug)]
pub struct RectanglePoint {
    pub pixel: [u32; 2],
    pub depth: f32,
    pub id: StablePointId,
    pub row: usize,
}

/// A projected point retained for polygon membership on the GPU. The center
/// is kept in physical pixels, while row and depth retain the live snapshot
/// identity and depth ordering.
#[derive(Debug)]
pub struct LassoPoint {
    pub pixel: [f32; 2],
    pub depth: f32,
    pub id: StablePointId,
    pub row: usize,
}

impl PickInstance<'_> {
    /// Filter before sampling opacity. Through uses this complete list, and
    /// the visible modes composite the rows sharing each occupied cell.
    pub fn rectangle_points(
        self,
        camera: Camera,
        rect: PixelRect,
    ) -> Result<Vec<RectanglePoint>, &'static str> {
        self.rectangle_points_evaluated(camera, rect, None)
    }

    pub fn rectangle_points_with_projection(
        self,
        camera: Camera,
        rect: PixelRect,
        orthographic: Option<OrthographicProjection>,
    ) -> Result<Vec<RectanglePoint>, &'static str> {
        self.rectangle_points_evaluated_with_projection(camera, rect, None, orthographic)
    }

    pub fn rectangle_points_evaluated(
        self,
        camera: Camera,
        rect: PixelRect,
        scene: Option<&EvaluatedScene>,
    ) -> Result<Vec<RectanglePoint>, &'static str> {
        self.rectangle_points_evaluated_with_projection(camera, rect, scene, None)
    }

    pub fn rectangle_points_evaluated_with_projection(
        self,
        camera: Camera,
        rect: PixelRect,
        scene: Option<&EvaluatedScene>,
        orthographic: Option<OrthographicProjection>,
    ) -> Result<Vec<RectanglePoint>, &'static str> {
        let size = camera.intrinsics.size().to_array();
        if self.version != self.points.version()
            || rect.is_empty()
            || (0..2).any(|i| {
                rect.origin[i]
                    .checked_add(rect.extent[i])
                    .is_none_or(|end| end > size[i])
            })
        {
            return Err("stale point table or invalid rectangle");
        }
        let end = rect.end();
        let mut points =
            self.project_centers(camera, scene, orthographic, |projected, row, id| {
                RectanglePoint {
                    pixel: projected.pixel.floor().as_uvec2().to_array(),
                    depth: projected.camera.z as f32,
                    id,
                    row,
                }
            })?;
        points.retain(|p| (0..2).all(|i| (rect.origin[i]..end[i]).contains(&p.pixel[i])));
        Ok(points)
    }

    pub fn lasso_points(self, camera: Camera) -> Result<Vec<LassoPoint>, &'static str> {
        self.project_centers(camera, None, None, lasso_point)
    }

    pub fn lasso_points_with_projection(
        self,
        camera: Camera,
        orthographic: Option<OrthographicProjection>,
    ) -> Result<Vec<LassoPoint>, &'static str> {
        self.project_centers(camera, None, orthographic, lasso_point)
    }

    pub fn lasso_points_evaluated(
        self,
        camera: Camera,
        scene: &EvaluatedScene,
    ) -> Result<Vec<LassoPoint>, &'static str> {
        self.project_centers(camera, Some(scene), None, lasso_point)
    }

    /// Preserve every depth in a cell until compositing, including occluders
    /// with centers outside the stroke. Bin before narrowing to f32.
    pub fn brush_points(
        self,
        camera: Camera,
        scene: Option<&EvaluatedScene>,
        brush: &crate::click::PixelBrush,
    ) -> Result<Vec<(RectanglePoint, bool)>, &'static str> {
        if camera.intrinsics.size().to_array() != brush.size() {
            return Err("brush viewport mismatch");
        }
        self.project_centers(camera, scene, None, |projected, row, id| {
            (
                RectanglePoint {
                    pixel: projected.pixel.floor().as_uvec2().to_array(),
                    depth: projected.camera.z as f32,
                    id,
                    row,
                },
                brush.contains(projected.pixel.to_array()),
            )
        })
    }

    pub fn brush_points_with_projection(
        self,
        camera: Camera,
        scene: Option<&EvaluatedScene>,
        brush: &crate::click::PixelBrush,
        orthographic: Option<OrthographicProjection>,
    ) -> Result<Vec<(RectanglePoint, bool)>, &'static str> {
        if camera.intrinsics.size().to_array() != brush.size() {
            return Err("brush viewport mismatch");
        }
        self.project_centers(camera, scene, orthographic, |projected, row, id| {
            (
                RectanglePoint {
                    pixel: projected.pixel.floor().as_uvec2().to_array(),
                    depth: projected.camera.z as f32,
                    id,
                    row,
                },
                brush.contains(projected.pixel.to_array()),
            )
        })
    }

    fn project_centers<T>(
        self,
        camera: Camera,
        scene: Option<&EvaluatedScene>,
        orthographic: Option<OrthographicProjection>,
        pack: impl Fn(crate::Projection, usize, StablePointId) -> T,
    ) -> Result<Vec<T>, &'static str> {
        if self.version != self.points.version()
            || scene.is_some_and(|s| !s.matches_source(self.points))
        {
            return Err(if scene.is_some() {
                "stale evaluated point table"
            } else {
                "stale point table"
            });
        }
        let mut points = Vec::new();
        for (row, t) in scene
            .map_or_else(|| self.points.parameters(), |s| s.parameters())
            .transforms()
            .as_chunks::<10>()
            .0
            .iter()
            .enumerate()
        {
            if !self
                .points
                .masks()
                .get(Mask::Visibility, row)
                .map_err(|_| "invalid visibility mask")?
                || scene.is_some_and(|s| !s.is_visible(row))
            {
                continue;
            }
            let world = DVec3::new(t[0].into(), t[1].into(), t[2].into());
            let Ok(projected) = orthographic.map_or_else(
                || Frustum(camera).project(world),
                |projection| projection.project_unbounded(world),
            ) else {
                continue;
            };
            let id = self
                .points
                .point_at(self.version, row)
                .map_err(|_| "invalid lasso row")?
                .id;
            points.push(pack(projected, row, id));
        }
        Ok(points)
    }
}

fn lasso_point(projected: crate::Projection, row: usize, id: StablePointId) -> LassoPoint {
    LassoPoint {
        pixel: projected.pixel.as_vec2().to_array(),
        depth: projected.camera.z as f32,
        id,
        row,
    }
}

/// Camera-space Z, including the view translation, for clipping and sorting.
pub fn axial_depth(camera: Camera) -> impl Fn(&[f32; 10]) -> f64 {
    let view = camera.pose.world_to_camera();
    let forward = view.matrix3.row(2);
    move |row| {
        forward.dot(DVec3::new(row[0].into(), row[1].into(), row[2].into())) + view.translation.z
    }
}

/// Premultiplied color draws far to near, lower row first at equal Z.
/// Edit picking uses its own near-first order with stable identities for ties.
pub fn draw_order<T: Ord>((az, a): (f64, T), (bz, b): (f64, T)) -> Ordering {
    bz.total_cmp(&az).then_with(|| a.cmp(&b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_gpu::picking::{Metrics, Picks};

    fn hit(stable_id: u64, depth: f32, contribution: f32) -> Hit {
        Hit {
            id: Identity {
                asset: AssetId(1),
                instance: SceneNodeId(2),
                stable_id: StablePointId(stable_id),
                depth,
            },
            transmittance: 1.,
            contribution,
            occluded: false,
        }
    }

    fn picks(pixels: Vec<Vec<Hit>>) -> Picks {
        Picks {
            pixels,
            metrics: Metrics {
                projected: 3,
                readback_bytes: 108,
                frame_bytes: 640 * 480 * 4,
            },
        }
    }

    #[test]
    fn threshold_is_inclusive_and_cutoff_excludes_the_crossing_sample() {
        assert_eq!(VISIBLE_CONTRIBUTION_THRESHOLD, 1.0 / 255.0);
        let at = hit(10, 2., VISIBLE_CONTRIBUTION_THRESHOLD);
        let below = hit(11, 1., VISIBLE_CONTRIBUTION_THRESHOLD.next_down());
        let mut crossing = hit(12, 3., 0.00999);
        crossing.transmittance = 0.01;
        crossing.occluded = true;
        let table = picks(vec![
            vec![below, at, crossing],
            vec![below],
            vec![crossing],
            vec![],
        ]);
        for mode in [PickingMode::VisibleOnly, PickingMode::Dominant] {
            let selected = select(&table, mode);
            assert_eq!(selected.points, [PickPoint::from(at.id)]);
            assert_eq!(
                selected.per_pixel,
                [selected.points.clone(), vec![], vec![], vec![]]
            );
        }
        assert_eq!(
            select(&table, PickingMode::Through).points,
            [below, at, crossing].map(|h| PickPoint::from(h.id))
        );
    }

    #[test]
    fn dominant_breaks_exact_ties_independently_of_input_order() {
        let winner = hit(3, 1., 0.2);
        let mut other_instance = hit(1, 1., 0.2);
        other_instance.id.instance = SceneNodeId(3);
        for other in [
            hit(1, 2., 0.2),
            other_instance,
            hit(4, 1., 0.2),
            hit(1, 0.5, 0.2f32.next_down()),
        ] {
            for order in [[winner, other], [other, winner]] {
                assert_eq!(select_pixel(&order, PickingMode::ByContribution), [winner]);
            }
        }
    }
}

#[test]
fn rectangle_projection_resolves_live_ids_and_clips_before_sampling() {
    use pensieve_engine::PackedGaussians;
    use pensieve_scene::{
        EditMasks,
        camera::{ClipPlanes, Intrinsics, Pose},
    };
    let camera = Camera {
        pose: Pose::from_colmap([1., 0., 0., 0.], [0.; 3].into()).unwrap(),
        clip: ClipPlanes::new(1., 4.).unwrap(),
        intrinsics: Intrinsics::from_colmap([8, 8].into(), "PINHOLE", &[4., 4., 4., 4.]).unwrap(),
    };
    // x=4+4*X/Z with integral image boundaries. Only the left edge and
    // last fractional cell are inside [2,6), even with tiny opacities.
    let samples = [
        (-0.5, 1.),
        (1.75, 4.),
        (1., 2.),
        (-1.25, 2.),
        (0., -2.),
        (0., 0.5),
        (0., 5.),
        (0., 2.),
    ];
    let n = samples.len();
    let model = PackedGaussians::from_parts(
        n,
        1,
        samples
            .into_iter()
            .flat_map(|(x, z)| [x, 0., z, 1., 0., 0., 0., -4., -4., -4.])
            .collect(),
        vec![0.; 3 * n],
        vec![-12.; n],
    )
    .unwrap();
    let mut masks = EditMasks::new(n).unwrap();
    masks.set_many(Mask::Visibility, &[7], false).unwrap();
    let mut points = AssetPoints::new(AssetId(143), model, masks, 1 << 40).unwrap();
    let old = points.version();
    let ids = [0, 1].map(|row| points.point_at(old, row).unwrap().id);
    points
        .permute(old, &(0..n).rev().collect::<Vec<_>>())
        .unwrap();
    let instance = PickInstance {
        node: SceneNodeId(1),
        version: points.version(),
        points: &points,
    };
    let rect = PixelRect {
        origin: [2, 4],
        extent: [4, 1],
    };
    let result = instance.rectangle_points(camera, rect).unwrap();
    assert_eq!(
        result.iter().map(|p| (p.pixel, p.id)).collect::<Vec<_>>(),
        [([5, 4], ids[1]), ([2, 4], ids[0])]
    );
    assert!(
        PickInstance {
            version: old,
            ..instance
        }
        .rectangle_points(camera, rect)
        .is_err()
    );
    assert!(instance.rectangle_points(camera, PixelRect::EMPTY).is_err());
    assert!(
        instance
            .rectangle_points(
                camera,
                PixelRect {
                    origin: [u32::MAX, 0],
                    extent: [1, 1]
                }
            )
            .is_err()
    );
}
