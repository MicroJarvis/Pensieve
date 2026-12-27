//! Import geometry from the bounded NPZ reader after job and photo binding.
//! No tool discovery or authority to train, redistribute or load arbitrary NPZs.
use crate::colmap::import_linked;
use pensieve_reconstruction::{
    Reconstruction, ScalePolicy,
    loopmap::{self, Profile, Quality},
};
use std::path::Path;

/// Return the same validated v1 snapshot as other frontends plus the pre-filter statistics.
pub fn import(
    samples: &[u8],
    root: &Path,
    policy: ScalePolicy,
    profile: Profile<'_>,
) -> Result<(Reconstruction, Quality), String> {
    let prepared = loopmap::prepare(samples, profile)?;
    let model = import_linked(prepared.manifest, prepared.links, root, policy)
        .map_err(|e| e.to_string())?;
    Ok((model, prepared.quality))
}
