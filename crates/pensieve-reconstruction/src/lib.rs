//! Versioned, solver-independent reconstruction data. A [Manifest] is an
//! unchecked adapter input. Only [Reconstruction] has passed graph, camera,
//! scale and on-disk dimension checks. No image is resized or rewritten.

use std::path::Path;

pub use pensieve_scene::reconstruction::{
    Calibration, Scale, ScaleError, WorldFrame, WorldToCamera,
};
use serde::{Deserialize, Serialize};

pub mod admission;
pub mod external;
pub mod loopmap;
pub mod preprocess;
mod validate;
pub use validate::{Code, Diagnostic};

pub const VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ImageId(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CameraId(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PointId(pub u64);

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source {
    #[serde(rename = "COLMAP")]
    Colmap,
    #[serde(rename = "GLOMAP")]
    Glomap,
    LoopMap,
    External(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Raster {
    /// Relative to the caller's dataset root.
    pub path: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Image {
    pub id: ImageId,
    pub original: Raster,
    pub mask: Option<Raster>,
    /// Ordered physical pixel coordinates, origin at the top left corner.
    pub keypoints: Vec<[f64; 2]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    pub id: CameraId,
    pub calibration: Calibration,
}

/// Exactly one per image. Several frames may share one calibration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub image_id: ImageId,
    pub camera_id: CameraId,
    pub world_to_camera: WorldToCamera,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub image_id: ImageId,
    /// Zero-based index in the referenced image's keypoints.
    pub keypoint_index: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparsePoint {
    pub id: PointId,
    pub xyz: [f64; 3],
    pub rgb: [u8; 3],
    pub error_px: f64,
    pub observations: Vec<Observation>,
}

/// Sequence order is significant. IDs identify objects independently of order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub version: u32,
    pub source: Source,
    pub source_version: String,
    pub world_frame: WorldFrame,
    pub scale: Scale,
    pub images: Vec<Image>,
    pub cameras: Vec<Camera>,
    pub frames: Vec<Frame>,
    pub points: Vec<SparsePoint>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalePolicy {
    RequireMetric,
    AllowUnknown,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Reconstruction(Manifest);

impl Manifest {
    /// Validate both directions of a sparse graph even when media are offline.
    /// This does not admit the manifest for use as a Reconstruction.
    pub fn validate_linked_graph(
        &self,
        links: Vec<Vec<Option<PointId>>>,
        policy: ScalePolicy,
    ) -> Result<(), Diagnostic> {
        self.validate_graph(policy)?;
        self.check_links(links)
    }

    fn check_links(&self, mut links: Vec<Vec<Option<PointId>>>) -> Result<(), Diagnostic> {
        let images = &self.images;
        if links.len() != images.len() {
            return Err(Diagnostic::new("images", Code::PointLinkMismatch));
        }
        let mut indices = std::collections::BTreeMap::new();
        for (i, image) in images.iter().enumerate() {
            if links[i].len() != image.keypoints.len() {
                return Err(Diagnostic::new(
                    format!("images[{i}].keypoints"),
                    Code::PointLinkMismatch,
                ));
            }
            indices.insert(image.id, i);
        }
        let mismatch = |i: usize, k: usize| {
            Diagnostic::new(
                format!("images[{i}].keypoints[{k}].point_id"),
                Code::PointLinkMismatch,
            )
        };
        // Validation above guarantees unique observations and valid indices.
        for point in &self.points {
            for obs in &point.observations {
                let i = indices[&obs.image_id];
                let k = obs.keypoint_index as usize;
                if links[i][k].take() != Some(point.id) {
                    return Err(mismatch(i, k));
                }
            }
        }
        for (i, row) in links.iter().enumerate() {
            if let Some(k) = row.iter().position(Option::is_some) {
                return Err(mismatch(i, k));
            }
        }
        Ok(())
    }
}

impl Reconstruction {
    /// For formats that also store the point at each image keypoint. Both
    /// dimensions follow manifest order. None denotes an unmatched keypoint.
    /// Only discard those redundant links after proving exact agreement.
    pub fn new_with_point_links(
        input: Manifest,
        links: Vec<Vec<Option<PointId>>>,
        root: &Path,
        policy: ScalePolicy,
    ) -> Result<Self, Diagnostic> {
        let model = Self::new(input, root, policy)?;
        model.0.check_links(links)?;
        Ok(model)
    }

    pub fn new(input: Manifest, root: &Path, policy: ScalePolicy) -> Result<Self, Diagnostic> {
        input.validate(root, policy)?;
        Ok(Self(input))
    }

    pub fn manifest(&self) -> &Manifest {
        &self.0
    }

    /// Compact UTF-8 JSON. Validation excludes all non-finite floats. Parsing
    /// uses float_roundtrip to preserve each f64, including signed zero.
    pub fn to_json(&self) -> Result<Vec<u8>, Diagnostic> {
        serde_json::to_vec(&self.0).map_err(Diagnostic::json)
    }

    pub fn from_json(bytes: &[u8], root: &Path, policy: ScalePolicy) -> Result<Self, Diagnostic> {
        // A future version may change required fields. Inspect its version
        // separately on schema errors without parsing valid inputs twice.
        #[derive(Deserialize)]
        struct Header {
            version: u32,
        }
        let input = serde_json::from_slice(bytes).map_err(|error| {
            if let Ok(Header { version }) = serde_json::from_slice(bytes)
                && version != VERSION
            {
                return Diagnostic::new("version", Code::UnsupportedVersion(version));
            }
            Diagnostic::json(error)
        })?;
        Self::new(input, root, policy)
    }

    /// Publish only after all checks, including files, have succeeded.
    pub fn replace_from_json(
        &mut self,
        bytes: &[u8],
        root: &Path,
        policy: ScalePolicy,
    ) -> Result<(), Diagnostic> {
        *self = Self::from_json(bytes, root, policy)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
