//! Reproject sparse tracks at original sensor resolution, before UI scaling.
use crate::{Frustum, ProjectionError};
use glam::DVec3;
use pensieve_scene::camera::{Camera, ClipPlanes, Intrinsics, Pose};

/// A visual warning only. This is not a reconstruction quality gate.
pub const WARNING_PX: f64 = 2.0;
/// The original raster preview is capped to this fraction of its source size
/// before it is fitted into the available panel rectangle.
pub const ORIGINAL_PREVIEW_FRACTION: f32 = 0.44;
/// Presentation budget for sparse points and camera overlays.
pub const INSPECTION_SAMPLE_LIMIT: usize = 500;

#[derive(Clone, Debug)]
pub struct Track {
    pub point: u64,
    pub keypoint: u32,
    pub observed: [f64; 2],
    pub projected: Result<[f64; 2], ProjectionError>,
}

impl Track {
    pub fn residual(&self) -> Option<f64> {
        let [x, y] = self.projected.ok()?;
        Some((x - self.observed[0]).hypot(y - self.observed[1]))
    }

    pub fn warning(&self) -> bool {
        self.residual().is_none_or(|e| e > WARNING_PX)
    }
}

pub struct Overlay {
    pub image: u64,
    pub camera: u64,
    pub center: [f64; 3],
    /// Camera right, down, forward in world coordinates.
    pub axes: [[f64; 3]; 3],
    pub tracks: Vec<Track>,
    frustum: Frustum,
}

impl Overlay {
    pub fn new(image: u64, camera: u64, intrinsics: Intrinsics, pose: Pose) -> Self {
        // No display-dependent near/far clipping of source observations.
        let clip = ClipPlanes::new(f64::from_bits(1), f64::MAX).unwrap();
        Self {
            image,
            camera,
            center: pose.center().into(),
            axes: [DVec3::X, DVec3::Y, DVec3::Z].map(|axis| (pose.orientation() * axis).into()),
            tracks: Vec::new(),
            frustum: Frustum(Camera {
                intrinsics,
                pose,
                clip,
            }),
        }
    }

    pub fn observe(&mut self, point: u64, xyz: [f64; 3], keypoint: u32, observed: [f64; 2]) {
        self.tracks.push(Track {
            point,
            keypoint,
            observed,
            projected: self.frustum.project(xyz.into()).map(|p| p.pixel.into()),
        });
    }

    pub fn warning(&self) -> bool {
        self.tracks.is_empty() || self.tracks.iter().any(Track::warning)
    }

    /// Return the four world-space rays through the original image corners.
    /// The caller chooses a finite drawing depth from the scene bounds, so the
    /// unbounded inspection frustum never changes the shared camera source.
    pub fn frustum_rays(&self) -> Result<[[f64; 3]; 4], ProjectionError> {
        let size = self.frustum.0.intrinsics.size();
        let max_x = f64::from(size.x.saturating_sub(1));
        let max_y = f64::from(size.y.saturating_sub(1));
        [(0., 0.), (max_x, 0.), (max_x, max_y), (0., max_y)]
            .map(|(x, y)| self.frustum.ray(glam::DVec2::new(x, y)))
            .map(|ray| ray.map(|ray| ray.direction.into()))
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .and_then(|rays| rays.try_into().map_err(|_| ProjectionError::NonFinite))
    }
}

/// Return ordered source indices for a bounded inspection display.
///
/// The current selection is retained even when the source exceeds the display
/// budget. This helper is intentionally deterministic so a camera switch does
/// not make the highlighted source disappear.
pub fn sample_indices(len: usize, selected: Option<usize>, limit: usize) -> Vec<usize> {
    if len == 0 || limit == 0 {
        return Vec::new();
    }
    if len <= limit {
        return (0..len).collect();
    }
    let target = limit.min(len);
    let mut indices = std::collections::BTreeSet::new();
    if let Some(selected) = selected.filter(|&index| index < len) {
        indices.insert(selected);
    }
    let slots = target.saturating_sub(indices.len()).max(1);
    let stride = (len.saturating_add(slots - 1) / slots).max(1);
    for index in (0..len).step_by(stride) {
        indices.insert(index);
        if indices.len() == target {
            break;
        }
    }
    if indices.len() < target {
        for index in (0..len).rev() {
            indices.insert(index);
            if indices.len() == target {
                break;
            }
        }
    }
    indices.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_retains_current_selection() {
        let indices = sample_indices(1001, Some(1000), INSPECTION_SAMPLE_LIMIT);
        assert_eq!(indices.len(), INSPECTION_SAMPLE_LIMIT);
        assert!(indices.contains(&1000));
        assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
    }
}
