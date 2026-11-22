//! Owned prepared-input payload accounting for native owner setup/runtime.
//!
//! Contract: typed object shells once, plus inspectable backing capacities
//! (String / PathBuf / Vec element storage) and nested observation / track /
//! camera param payloads. Shared Arc targets are counted once per run.
//! `PreparedDataset` holds `Arc<Vec<FrameContent>>`, so the ledger charges the
//! `Vec` shell once in addition to element backing; the Arc handle itself is
//! already inside the `PreparedDataset` shell.
//!
//! Explicitly outside this contract: Arc control blocks, BTreeMap unused slots
//! and node/allocator storage, thread stacks, transient parse/prepare peaks,
//! process RSS, and full allocator coverage. Occupied BTreeMap entries
//! contribute only their key/value typed payload plus nested backings.

use std::collections::BTreeMap;
use std::mem::size_of;
use std::path::PathBuf;

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};

use crate::colmap::types::{ColmapCamera, ColmapPoints3D, LoadedFrame, ParsedDataset};
use crate::ply::NativeSplatPly;
use crate::prepared::{FrameContent, PreparedDataset, PreparedDatasetIdentity};

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("prepared payload")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

fn overflow() -> DomainError {
    err(
        ErrorCode::AllocationFailed,
        "prepared_input_bytes",
        "prepared input payload byte overflow",
    )
}

fn add(acc: u64, n: u64) -> Result<u64, DomainError> {
    acc.checked_add(n).ok_or_else(overflow)
}

fn usize_bytes(n: usize) -> Result<u64, DomainError> {
    u64::try_from(n).map_err(|_| overflow())
}

fn string_capacity_bytes(value: &String) -> Result<u64, DomainError> {
    usize_bytes(value.capacity())
}

fn path_capacity_bytes(path: &PathBuf) -> Result<u64, DomainError> {
    usize_bytes(path.capacity())
}

fn vec_backing_bytes<T>(items: &Vec<T>) -> Result<u64, DomainError> {
    let cap = usize_bytes(items.capacity())?;
    let elem = usize_bytes(size_of::<T>())?;
    cap.checked_mul(elem).ok_or_else(overflow)
}

/// Owned payload for one parsed dataset (single shared allocation view).
pub(crate) fn parsed_dataset_owned_payload_bytes(
    dataset: &ParsedDataset,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let mut total = usize_bytes(size_of::<ParsedDataset>())?;
    total = add(total, path_capacity_bytes(&dataset.dataset_dir)?)?;
    total = add(total, path_capacity_bytes(&dataset.recon_dir)?)?;
    total = add(total, string_capacity_bytes(&dataset.center_mode)?)?;
    total = add(total, cameras_payload_bytes(&dataset.cameras, cancel)?)?;
    cancel.check()?;
    total = add(total, frames_payload_bytes(&dataset.frames, cancel)?)?;
    cancel.check()?;
    total = add(total, points_backing_bytes(&dataset.points, cancel)?)?;
    total = add(total, vec_backing_bytes(&dataset.split.train)?)?;
    total = add(total, vec_backing_bytes(&dataset.split.eval)?)?;
    total = add(total, vec_backing_bytes(&dataset.split.validation)?)?;
    total = add(total, string_capacity_bytes(&dataset.summary.path)?)?;
    total = add(total, string_capacity_bytes(&dataset.summary.format)?)?;
    total = add(total, string_capacity_bytes(&dataset.summary.recon_dir)?)?;
    Ok(total)
}

/// Owned payload for a prepared dataset: parsed Arc payload + frame-content
/// Vec shell and element backing + identity strings and optional init PLY.
pub(crate) fn prepared_dataset_owned_payload_bytes(
    prepared: &PreparedDataset,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let mut total = usize_bytes(size_of::<PreparedDataset>())?;
    total = add(
        total,
        parsed_dataset_owned_payload_bytes(prepared.dataset(), cancel)?,
    )?;
    total = add(total, identity_string_bytes(prepared.identity())?)?;
    total = add(total, frame_content_payload_bytes(prepared)?)?;
    if let Some(masks) = prepared.colmap_masks() {
        total = add(total, masks.retained_bytes(cancel)?)?;
    }
    if let Some(model) = prepared.init_ply() {
        total = add(total, native_ply_payload_bytes(model)?)?;
    }
    cancel.check()?;
    Ok(total)
}

fn native_ply_payload_bytes(model: &NativeSplatPly) -> Result<u64, DomainError> {
    [
        vec_backing_bytes(&model.means)?,
        vec_backing_bytes(&model.quats_wxyz)?,
        vec_backing_bytes(&model.scales_log)?,
        vec_backing_bytes(&model.opacities_logit)?,
        vec_backing_bytes(&model.features_dc)?,
        vec_backing_bytes(&model.features_sh)?,
    ]
    .into_iter()
    .try_fold(usize_bytes(size_of::<NativeSplatPly>())?, add)
}

fn frame_content_payload_bytes(prepared: &PreparedDataset) -> Result<u64, DomainError> {
    add(
        usize_bytes(size_of::<Vec<FrameContent>>())?,
        vec_backing_bytes(prepared.frame_contents())?,
    )
}

impl PreparedDataset {
    /// Immutable retained prepared-input payload for native setup/runtime.
    ///
    /// See module contract: capacities and nested backings only; BTreeMap
    /// node/unused-slot storage and RSS are outside this bound.
    pub fn retained_owned_payload_bytes(&self, cancel: &CancelToken) -> Result<u64, DomainError> {
        prepared_dataset_owned_payload_bytes(self, cancel)
    }
}

impl ParsedDataset {
    /// Immutable retained parsed-dataset payload (shared Arc counted once).
    ///
    /// See module contract: capacities and nested backings only; BTreeMap
    /// node/unused-slot storage and RSS are outside this bound.
    pub fn retained_owned_payload_bytes(&self, cancel: &CancelToken) -> Result<u64, DomainError> {
        parsed_dataset_owned_payload_bytes(self, cancel)
    }
}

fn identity_string_bytes(identity: &PreparedDatasetIdentity) -> Result<u64, DomainError> {
    let mut total = string_capacity_bytes(&identity.schema)?;
    total = add(total, string_capacity_bytes(&identity.format)?)?;
    add(total, string_capacity_bytes(&identity.digest)?)
}

fn cameras_payload_bytes(
    cameras: &BTreeMap<i32, ColmapCamera>,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    let mut total = 0u64;
    for camera in cameras.values() {
        cancel.check()?;
        total = add(total, usize_bytes(size_of::<i32>())?)?;
        total = add(total, usize_bytes(size_of::<ColmapCamera>())?)?;
        total = add(total, string_capacity_bytes(&camera.model)?)?;
        total = add(total, vec_backing_bytes(&camera.params)?)?;
    }
    Ok(total)
}

fn frames_payload_bytes(
    frames: &Vec<LoadedFrame>,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    let mut total = vec_backing_bytes(frames)?;
    for frame in frames {
        cancel.check()?;
        total = add(total, string_capacity_bytes(&frame.name)?)?;
        total = add(total, path_capacity_bytes(&frame.path)?)?;
        total = add(total, vec_backing_bytes(&frame.observations)?)?;
    }
    Ok(total)
}

fn points_backing_bytes(points: &ColmapPoints3D, cancel: &CancelToken) -> Result<u64, DomainError> {
    let mut total = vec_backing_bytes(&points.points)?;
    for point in &points.points {
        cancel.check()?;
        total = add(total, vec_backing_bytes(&point.track)?)?;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colmap::types::ColmapObservation;
    use crate::{ColmapLoadConfig, TempHarness, load_colmap_dataset};
    use spirula_core::CancelReason;
    use std::mem::size_of;
    use std::path::PathBuf;

    fn tiny() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap")
    }

    fn load() -> ParsedDataset {
        load_colmap_dataset(&tiny(), &ColmapLoadConfig::default(), None).unwrap()
    }

    #[test]
    fn spare_frame_name_delta_is_exact() {
        let cancel = CancelToken::new();
        let mut ds = load();
        let before_cap = ds.frames[0].name.capacity();
        let base = ds.retained_owned_payload_bytes(&cancel).unwrap();
        ds.frames[0].name.reserve(before_cap.saturating_add(128));
        let grown = ds.frames[0].name.capacity() - before_cap;
        assert!(grown > 0);
        assert_eq!(
            ds.retained_owned_payload_bytes(&cancel).unwrap() - base,
            grown as u64
        );
    }

    #[test]
    fn spare_frame_path_delta_is_exact() {
        let cancel = CancelToken::new();
        let mut ds = load();
        let before_cap = ds.frames[0].path.capacity();
        let base = ds.retained_owned_payload_bytes(&cancel).unwrap();
        ds.frames[0].path.reserve(before_cap.saturating_add(128));
        let grown = ds.frames[0].path.capacity() - before_cap;
        assert!(grown > 0);
        assert_eq!(
            ds.retained_owned_payload_bytes(&cancel).unwrap() - base,
            grown as u64
        );
    }

    #[test]
    fn spare_observations_delta_is_exact() {
        let cancel = CancelToken::new();
        let mut ds = load();
        let before_cap = ds.frames[0].observations.capacity();
        let base = ds.retained_owned_payload_bytes(&cancel).unwrap();
        ds.frames[0]
            .observations
            .reserve(before_cap.saturating_add(16));
        let grown = ds.frames[0].observations.capacity() - before_cap;
        assert!(grown > 0);
        assert_eq!(
            ds.retained_owned_payload_bytes(&cancel).unwrap() - base,
            (grown * size_of::<ColmapObservation>()) as u64
        );
    }

    #[test]
    fn spare_frames_vector_delta_is_exact() {
        let cancel = CancelToken::new();
        let mut ds = load();
        let before_cap = ds.frames.capacity();
        let base = ds.retained_owned_payload_bytes(&cancel).unwrap();
        ds.frames.reserve(before_cap.saturating_add(8));
        let grown = ds.frames.capacity() - before_cap;
        assert!(grown > 0);
        assert_eq!(
            ds.retained_owned_payload_bytes(&cancel).unwrap() - base,
            (grown * size_of::<LoadedFrame>()) as u64
        );
    }

    #[test]
    fn spare_point_track_delta_is_exact() {
        let cancel = CancelToken::new();
        let mut ds = load();
        assert!(!ds.points.points.is_empty());
        let before_cap = ds.points.points[0].track.capacity();
        let base = ds.retained_owned_payload_bytes(&cancel).unwrap();
        ds.points.points[0]
            .track
            .reserve(before_cap.saturating_add(16));
        let grown = ds.points.points[0].track.capacity() - before_cap;
        assert!(grown > 0);
        assert_eq!(
            ds.retained_owned_payload_bytes(&cancel).unwrap() - base,
            (grown * size_of::<crate::colmap::types::ColmapTrackElem>()) as u64
        );
    }

    #[test]
    fn spare_points_vector_delta_is_exact() {
        let cancel = CancelToken::new();
        let mut ds = load();
        let before_cap = ds.points.points.capacity();
        let base = ds.retained_owned_payload_bytes(&cancel).unwrap();
        ds.points.points.reserve(before_cap.saturating_add(8));
        let grown = ds.points.points.capacity() - before_cap;
        assert!(grown > 0);
        assert_eq!(
            ds.retained_owned_payload_bytes(&cancel).unwrap() - base,
            (grown * size_of::<crate::colmap::types::ColmapPoint3D>()) as u64
        );
    }

    #[test]
    fn spare_split_vectors_delta_is_exact() {
        let cancel = CancelToken::new();
        let mut ds = load();
        let base = ds.retained_owned_payload_bytes(&cancel).unwrap();
        let t0 = ds.split.train.capacity();
        let e0 = ds.split.eval.capacity();
        let v0 = ds.split.validation.capacity();
        ds.split.train.reserve(t0.saturating_add(8));
        ds.split.eval.reserve(e0.saturating_add(4));
        ds.split.validation.reserve(v0.saturating_add(4));
        let expected = ((ds.split.train.capacity() - t0)
            + (ds.split.eval.capacity() - e0)
            + (ds.split.validation.capacity() - v0))
            * size_of::<usize>();
        assert!(expected > 0);
        assert_eq!(
            ds.retained_owned_payload_bytes(&cancel).unwrap() - base,
            expected as u64
        );
    }

    #[test]
    fn spare_camera_model_and_params_delta_is_exact() {
        let cancel = CancelToken::new();
        let mut ds = load();
        let cam = ds.cameras.values_mut().next().unwrap();
        let model0 = cam.model.capacity();
        let params0 = cam.params.capacity();
        let base = ds.retained_owned_payload_bytes(&cancel).unwrap();
        let cam = ds.cameras.values_mut().next().unwrap();
        cam.model.reserve(model0.saturating_add(64));
        cam.params.reserve(params0.saturating_add(8));
        let expected =
            (cam.model.capacity() - model0) + (cam.params.capacity() - params0) * size_of::<f64>();
        assert!(expected > 0);
        assert_eq!(
            ds.retained_owned_payload_bytes(&cancel).unwrap() - base,
            expected as u64
        );
    }

    #[test]
    fn occupied_camera_entry_delta_is_key_value_and_nested_only() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        std::fs::create_dir_all(root.join("images")).unwrap();
        for name in ["cameras.txt", "images.txt", "points3D.txt"] {
            std::fs::copy(tiny().join(name), root.join(name)).unwrap();
        }
        std::fs::copy(tiny().join("images/tiny.png"), root.join("images/tiny.png")).unwrap();
        let mut ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        let cancel = CancelToken::new();
        let one = ds.retained_owned_payload_bytes(&cancel).unwrap();
        let cam = ds.cameras.values().next().unwrap().clone();
        let expected = size_of::<i32>()
            + size_of::<ColmapCamera>()
            + cam.model.capacity()
            + cam.params.capacity() * size_of::<f64>();
        ds.cameras.insert(99, cam);
        assert_eq!(
            ds.retained_owned_payload_bytes(&cancel).unwrap() - one,
            expected as u64
        );
    }

    #[test]
    fn prepared_counts_image_records_and_clone_is_invariant() {
        let cancel = CancelToken::new();
        let ds = load();
        let parsed = ds.retained_owned_payload_bytes(&cancel).unwrap();
        let prepared = PreparedDataset::prepare(ds, &cancel).unwrap();
        let images_backing = prepared.image_identity_bytes();
        assert!(images_backing > 0);
        assert_eq!(
            images_backing,
            (prepared.frame_contents().capacity() * size_of::<FrameContent>()) as u64
        );
        let images_shell = size_of::<Vec<FrameContent>>() as u64;
        let identity = prepared.identity();
        let identity_strings =
            identity.schema.capacity() + identity.format.capacity() + identity.digest.capacity();
        let expected = parsed
            + size_of::<PreparedDataset>() as u64
            + identity_strings as u64
            + images_shell
            + images_backing;
        let prepared_bytes = prepared.retained_owned_payload_bytes(&cancel).unwrap();
        assert_eq!(prepared_bytes, expected);
        let _clone = prepared.clone();
        assert_eq!(
            prepared.retained_owned_payload_bytes(&cancel).unwrap(),
            prepared_bytes
        );
    }

    #[test]
    fn cancellation_during_payload_walk() {
        let ds = load();
        let cancel = CancelToken::new();
        assert!(cancel.request(CancelReason::User));
        let err = ds.retained_owned_payload_bytes(&cancel).unwrap_err();
        assert_eq!(err.code(), ErrorCode::Canceled);
    }

    #[test]
    fn spare_summary_and_center_mode_deltas_are_exact() {
        let cancel = CancelToken::new();
        let mut ds = load();
        let p0 = ds.summary.path.capacity();
        let f0 = ds.summary.format.capacity();
        let r0 = ds.summary.recon_dir.capacity();
        let c0 = ds.center_mode.capacity();
        let base = ds.retained_owned_payload_bytes(&cancel).unwrap();
        ds.summary.path.reserve(p0.saturating_add(64));
        ds.summary.format.reserve(f0.saturating_add(16));
        ds.summary.recon_dir.reserve(r0.saturating_add(64));
        ds.center_mode.reserve(c0.saturating_add(32));
        let expected = (ds.summary.path.capacity() - p0)
            + (ds.summary.format.capacity() - f0)
            + (ds.summary.recon_dir.capacity() - r0)
            + (ds.center_mode.capacity() - c0);
        assert!(expected > 0);
        assert_eq!(
            ds.retained_owned_payload_bytes(&cancel).unwrap() - base,
            expected as u64
        );
    }
}
