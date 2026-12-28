//! Physical pixel queries on the same calibrated camera as ModelRequest.
use glam::DVec3;
use pensieve_gpu::picking::{Hit, Identity, Picks, Region};
use pensieve_scene::{
    AssetId, AssetPoints, PointVersion, SceneNodeId, StablePointId, camera::Camera,
};
use std::{cmp::Ordering, collections::HashSet};

/// A non-zero contribution must survive local compositing to count as visible.
/// The boundary is inclusive, so `>= VISIBLE_CONTRIBUTION_THRESHOLD` passes.
pub const VISIBLE_CONTRIBUTION_THRESHOLD: f32 = 1.0 / 255.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickingMode {
    /// Select the nearest candidate whose contribution reaches the threshold.
    VisibleOnly,
    /// Select every candidate in the projected region, up to the per-pixel slot limit.
    Through,
    /// Select the highest-contribution candidate in each pixel.
    Dominant,
}

pub type PickMode = PickingMode;

impl PickingMode {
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
        .then_with(|| a.id.depth.total_cmp(&b.id.depth))
        .then_with(|| a.id.instance.cmp(&b.id.instance))
        .then_with(|| a.id.stable_id.cmp(&b.id.stable_id))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickQuery {
    camera: Camera,
    region: Region,
}

impl PickQuery {
    /// Supply ModelRequest::camera for the rendered scene. A cropped query
    /// never changes the projection, principal point or physical resolution.
    pub fn new(camera: Camera, origin: [u32; 2], extent: [u32; 2], slots: u32) -> Option<Self> {
        let size = camera.intrinsics.size().to_array();
        Some(Self {
            camera,
            region: Region::new(size, origin, extent, slots)?,
        })
    }

    pub fn camera(self) -> Camera {
        self.camera
    }
    pub fn region(self) -> Region {
        self.region
    }
}

/// One visible instance in world coordinates. Borrow the indivisible point
/// table so masks, parameters and row identities cannot drift independently.
#[derive(Clone, Copy)]
pub struct PickInstance<'a> {
    pub node: SceneNodeId,
    pub version: PointVersion,
    pub points: &'a AssetPoints,
    /// Optional evaluated-stack visibility. `None` preserves the source-only
    /// picking contract, while `Some` excludes cropped rows before projection.
    pub visibility: Option<&'a [bool]>,
}

impl<'a> PickInstance<'a> {
    pub fn with_visibility(mut self, visibility: &'a [bool]) -> Self {
        self.visibility = Some(visibility);
        self
    }

    pub fn visible(&self, row: usize) -> bool {
        self.visibility
            .and_then(|visible| visible.get(row))
            .copied()
            .unwrap_or(true)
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
