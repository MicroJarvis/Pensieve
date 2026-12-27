//! Import geometry from the bounded NPZ reader after job and photo binding.
//! No tool discovery or authority to train, redistribute or load arbitrary NPZs.
use crate::{
    colmap::import_linked,
    dataset::{self, View, ViewError},
};
use pensieve_reconstruction::{
    Reconstruction, ScalePolicy,
    loopmap::{self, Profile, Quality},
};
use pensieve_scene::camera::ClipPlanes;
use std::path::Path;

/// Keep the model, pre-filter statistics and immutable job root together.
/// A source string on an arbitrary v1 manifest cannot create an import.
pub struct Imported<'a> {
    model: Reconstruction,
    quality: Quality,
    root: &'a Path,
}

impl Imported<'_> {
    pub fn model(&self) -> &Reconstruction {
        &self.model
    }
    pub fn quality(&self) -> &Quality {
        &self.quality
    }

    /// Metadata and on-demand decoding for local inspection. This shares
    /// the dataset reader without admitting this source to training.
    pub fn views(&self, clip: ClipPlanes) -> Result<Vec<View>, ViewError> {
        dataset::views(&self.model, self.root, clip)
    }
}

/// The caller owns the verified job and must keep its root immutable.
pub fn import<'a>(
    samples: &[u8],
    root: &'a Path,
    policy: ScalePolicy,
    profile: Profile<'_>,
) -> Result<Imported<'a>, String> {
    let prepared = loopmap::prepare(samples, profile)?;
    let model = import_linked(prepared.manifest, prepared.links, root, policy)
        .map_err(|e| e.to_string())?;
    Ok(Imported {
        model,
        quality: prepared.quality,
        root,
    })
}
