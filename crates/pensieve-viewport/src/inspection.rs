//! Reproject sparse tracks at original sensor resolution, before UI scaling.
use crate::{Frustum, ProjectionError};
use glam::DVec3;
use pensieve_scene::camera::{Camera, ClipPlanes, Intrinsics, Pose};

/// A visual warning only. This is not a reconstruction quality gate.
pub const WARNING_PX: f64 = 2.0;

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
}
