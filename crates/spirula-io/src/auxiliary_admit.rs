//! Dataset-dependent auxiliary absence admission for formal configured train.
//!
//! Mirrors pinned C++ (`9a24f099…`) `find_aux_file` / `relative_under` discovery
//! and TrainerCore activity for the supported **absent-modality** case only.
//! Does not decode aux maps, synthesize white masks, or claim exact C++
//! `probe_alpha_masks` opacity semantics. Formal routes also require a
//! bounded source RGB8 header proof because `background_mode=color` configures
//! `composite_alpha` independently of `load_masks`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::mem::size_of;
use std::path::{Component, Path, PathBuf};

use sha2::{Digest, Sha256};
use spirula_core::{CameraModel, CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};

use crate::colmap::types::{DatasetFormat, LoadedFrame, ParsedDataset};
use crate::image_orient::{MAX_ENCODED_BYTES, jpeg_has_exif};
use crate::image_probe::{ensure_pixel_budget, is_jpeg, is_png};
use crate::prepared::{
    FrameContent, PREPARE_HASH_SCRATCH_BYTES, PreparedDataset, scan_image, verified_image_bytes,
};

const AUX_EXTS: [&str; 6] = [".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".JPEG"];
const HEADER_READ_CHUNK: usize = 64 * 1024;

pub(crate) fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("aux admit")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

pub(crate) fn err_path(
    code: ErrorCode,
    field: &str,
    path: &Path,
    message: impl Into<String>,
) -> DomainError {
    err(code, field, message)
        .with_context(ContextKey::Path, path.display().to_string())
        .expect("path")
}

/// Outcome when formal train may keep default `load_*` flags without an aux consumer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbsentAuxiliaryAdmission {
    pub format: &'static str,
    pub load_masks: bool,
    pub load_depths: bool,
    pub load_normals: bool,
    pub depth_weight_active: bool,
    pub normal_weight_active: bool,
}

/// Evidence required to resolve the default input options on the COLMAP route.
#[derive(Clone, Copy, Debug)]
pub struct ColmapInputDefaults {
    pub jpeg_color: bool,
    pub exif_orient: bool,
    pub spherical_warp: bool,
}

/// Verify default color and identity-only preprocessing against prepared inputs.
pub fn admit_colmap_input_defaults(
    prepared: &PreparedDataset,
    defaults: ColmapInputDefaults,
    cancel: &CancelToken,
    host_budget: u64,
) -> Result<(), DomainError> {
    cancel.check()?;
    if !(defaults.jpeg_color || defaults.exif_orient || defaults.spherical_warp) {
        return Ok(());
    }
    let dataset = prepared.dataset();
    if dataset.format != DatasetFormat::Colmap {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "input_pipeline",
            "default input metadata admission currently requires COLMAP",
        ));
    }
    if defaults.jpeg_color && dataset.frames.is_empty() {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "color_space",
            "default color admission requires JPEG source frames",
        ));
    }
    for (frame, content) in dataset.frames.iter().zip(prepared.frame_contents()) {
        cancel.check()?;
        if defaults.spherical_warp && frame.model != CameraModel::Pinhole {
            return Err(err_path(
                ErrorCode::UnimplementedOption,
                "warp_spherical_to_pinhole",
                &frame.path,
                "identity spherical-warp admission requires pinhole cameras",
            ));
        }
        let is_jpeg_path = frame
            .path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|extension| {
                extension.eq_ignore_ascii_case("jpg") || extension.eq_ignore_ascii_case("jpeg")
            });
        if defaults.jpeg_color && !is_jpeg_path {
            return Err(err_path(
                ErrorCode::UnimplementedOption,
                "color_space",
                &frame.path,
                "default Rec.709/nonlinear color admission requires JPEG source frames",
            ));
        }
        if is_jpeg_path && (defaults.jpeg_color || defaults.exif_orient) {
            if content
                .encoded_len
                .saturating_add(PREPARE_HASH_SCRATCH_BYTES)
                > host_budget
            {
                return Err(err_path(
                    ErrorCode::AllocationFailed,
                    "input_metadata_bytes",
                    &frame.path,
                    "prepared JPEG metadata proof exceeds the host budget",
                ));
            }
            let bytes = verified_image_bytes(&frame.path, content, cancel)?;
            if !is_jpeg(&bytes) {
                return Err(err_path(
                    ErrorCode::UnimplementedOption,
                    "input_pipeline",
                    &frame.path,
                    "default input metadata requires JPEG bytes for a JPEG source path",
                ));
            }
            if defaults.exif_orient && jpeg_has_exif(&bytes)? {
                return Err(err_path(
                    ErrorCode::UnimplementedOption,
                    "exif_orientation",
                    &frame.path,
                    "identity EXIF orient admission requires JPEGs without an EXIF APP1 segment",
                ));
            }
        }
    }
    Ok(())
}

/// Admit the absent-modality case for formal configured native train.
///
/// Preserves config flags. Rejects present/active COLMAP sidecars and
/// unproven alpha-capable / non-RGB8 image headers before GPU/setup. Source
/// RGB8 proof always runs on this formal path (constant-color background
/// composites alpha independently of `load_masks`). Non-COLMAP datasets reject
/// when any `load_masks`/`load_depths`/`load_normals` flag is enabled.
pub fn admit_absent_auxiliary_inputs(
    dataset: &ParsedDataset,
    config: &TrainConfig,
    cancel: &CancelToken,
    header_budget_bytes: u64,
) -> Result<AbsentAuxiliaryAdmission, DomainError> {
    admit_auxiliary_inputs(dataset, config, cancel, header_budget_bytes, true)
}

/// Check the remaining auxiliary input rules after resolving prepared masks.
pub fn admit_prepared_auxiliary_inputs(
    prepared: &PreparedDataset,
    config: &TrainConfig,
    cancel: &CancelToken,
    header_budget_bytes: u64,
) -> Result<AbsentAuxiliaryAdmission, DomainError> {
    admit_auxiliary_inputs(
        prepared.dataset(),
        config,
        cancel,
        header_budget_bytes,
        !prepared.colmap_masks_probed(),
    )
}

fn admit_auxiliary_inputs(
    dataset: &ParsedDataset,
    config: &TrainConfig,
    cancel: &CancelToken,
    header_budget_bytes: u64,
    reject_mask_files: bool,
) -> Result<AbsentAuxiliaryAdmission, DomainError> {
    cancel.check()?;
    let depth_weight_active = config.depth_supervision_weight > 0.0;
    let normal_weight_active =
        config.normal_supervision_weight > 0.0 || config.median_normal_supervision_weight > 0.0;
    let outcome = AbsentAuxiliaryAdmission {
        format: dataset.format.as_str(),
        load_masks: config.load_masks,
        load_depths: config.load_depths,
        load_normals: config.load_normals,
        depth_weight_active,
        normal_weight_active,
    };

    let need_mask_files = config.load_masks;
    let need_depth_files = config.load_depths && depth_weight_active;
    let need_normal_files = config.load_normals && normal_weight_active;
    let need_sidecar_scan = need_mask_files || need_depth_files || need_normal_files;

    if need_sidecar_scan {
        if dataset.format != DatasetFormat::Colmap {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "auxiliary_inputs",
                format!(
                    "formal native train cannot admit enabled load_masks/depths/normals on {} datasets until non-COLMAP aux metadata is ported",
                    dataset.format.as_str()
                ),
            ));
        }
        validate_relative_option(&config.mask_dir, "mask_dir")?;
        validate_relative_option(&config.depth_dir, "depth_dir")?;
        validate_relative_option(&config.normal_dir, "normal_dir")?;
        validate_relative_option(&config.image_dir, "image_dir")?;

        let mask_dir = if need_mask_files && reject_mask_files {
            resolve_optional_aux_dir(&dataset.dataset_dir.join(&config.mask_dir), "mask_dir")?
        } else {
            None
        };
        let depth_dir = if need_depth_files {
            resolve_optional_aux_dir(&dataset.dataset_dir.join(&config.depth_dir), "depth_dir")?
        } else {
            None
        };
        let normal_dir = if need_normal_files {
            resolve_optional_aux_dir(&dataset.dataset_dir.join(&config.normal_dir), "normal_dir")?
        } else {
            None
        };

        let image_dir = lexical_normal(&dataset.dataset_dir.join(&config.image_dir));
        let dataset_dir = lexical_normal(&dataset.dataset_dir);

        for frame in &dataset.frames {
            cancel.check()?;
            let aux_name = frame_aux_rel_name(frame, &image_dir, &dataset_dir)?;
            if let Some(dir) = mask_dir.as_deref()
                && let Some(path) = find_aux_file(dir, &aux_name, "mask", cancel)?
            {
                return Err(err_path(
                    ErrorCode::UnimplementedOption,
                    "load_masks",
                    &path,
                    format!(
                        "formal native train found active mask sidecar for aux name `{aux_name}`; aux consumers are not admitted"
                    ),
                ));
            }
            if let Some(dir) = depth_dir.as_deref()
                && let Some(path) = find_aux_file(dir, &aux_name, "depth", cancel)?
            {
                // Active depth is consumed by FT4 depth supervision / geometry.
                // Keep scanning so later frames still prove RGB8 headers; path
                // maps are resolved by `admit_active_depth_sidecars`.
                let _ = path;
            }
            if let Some(dir) = normal_dir.as_deref()
                && let Some(path) = find_aux_file(dir, &aux_name, "normal", cancel)?
            {
                // Active normal is consumed by FT4 normal supervision / geometry.
                // Keep scanning so later frames still prove RGB8 headers; path
                // maps are resolved by `admit_active_normal_sidecars`.
                let _ = path;
            }
        }
    }

    for frame in &dataset.frames {
        cancel.check()?;
        prove_header_native_rgb8_no_alpha(&frame.path, cancel, header_budget_bytes)?;
    }

    Ok(outcome)
}

pub(crate) fn validate_relative_option(value: &str, field: &str) -> Result<(), DomainError> {
    let path = Path::new(value);
    if value.is_empty() || path.as_os_str().is_empty() {
        return Err(err(
            ErrorCode::InvalidArgument,
            field,
            format!("{field} must be a non-empty relative path"),
        ));
    }
    if path.is_absolute() {
        return Err(err(
            ErrorCode::InvalidArgument,
            field,
            format!("illegal absolute {field} `{value}`"),
        ));
    }
    for component in path.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    field,
                    format!("illegal {field} `{value}`"),
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn resolve_optional_aux_dir(
    path: &Path,
    field: &str,
) -> Result<Option<PathBuf>, DomainError> {
    match fs::metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(err_path(
            ErrorCode::ReadFailed,
            field,
            path,
            format!("stat {}: {e}", path.display()),
        )),
        Ok(meta) if meta.is_dir() => Ok(Some(path.to_path_buf())),
        Ok(_) => Ok(None),
    }
}

pub(crate) fn lexical_normal(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(component);
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn relative_under(path: &Path, dir: &Path) -> Option<PathBuf> {
    let path = lexical_normal(path);
    let dir = lexical_normal(dir);
    let rel = path.strip_prefix(&dir).ok()?;
    if rel.as_os_str().is_empty() {
        return None;
    }
    if rel.components().next() == Some(Component::ParentDir) {
        return None;
    }
    for component in rel.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(rel.to_path_buf())
}

pub(crate) fn frame_aux_rel_name(
    frame: &LoadedFrame,
    image_dir: &Path,
    dataset_dir: &Path,
) -> Result<String, DomainError> {
    let path = lexical_normal(&frame.path);
    let rel = relative_under(&path, image_dir)
        .or_else(|| relative_under(&path, dataset_dir))
        .ok_or_else(|| {
            err_path(
                ErrorCode::InvalidArgument,
                "name",
                &frame.path,
                format!(
                    "frame path is not representable under image_dir/dataset_dir for aux discovery (`{}`)",
                    frame.name
                ),
            )
        })?;
    let text = rel
        .to_str()
        .ok_or_else(|| {
            err_path(
                ErrorCode::InvalidArgument,
                "name",
                &frame.path,
                "aux relative name is not valid UTF-8",
            )
        })?
        .to_owned();
    if text.is_empty() {
        return Err(err_path(
            ErrorCode::InvalidArgument,
            "name",
            &frame.path,
            "empty aux relative name",
        ));
    }
    for component in Path::new(&text).components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(err_path(
                    ErrorCode::InvalidArgument,
                    "name",
                    &frame.path,
                    format!("unsafe aux relative name `{text}`"),
                ));
            }
        }
    }
    Ok(text)
}

/// Pinned `TrainerCore` depth/normal activity: file on disk with positive weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrainerCoreAuxActivity {
    pub has_depth: bool,
    pub has_normal: bool,
}

/// Probe whether depth/normal supervision sidecars exist on train frames.
///
/// Matches pinned `TrainerCore` (`has_depth` / `has_normal`) for geometry gating.
/// Absent files leave the corresponding flag false even when config weights are positive.
pub fn probe_trainer_core_aux_activity(
    dataset: &ParsedDataset,
    config: &TrainConfig,
    cancel: &CancelToken,
) -> Result<TrainerCoreAuxActivity, DomainError> {
    cancel.check()?;
    let depth_weight_active = config.load_depths && config.depth_supervision_weight > 0.0;
    let normal_weight_active = config.load_normals
        && (config.normal_supervision_weight > 0.0
            || config.median_normal_supervision_weight > 0.0);
    if !depth_weight_active && !normal_weight_active {
        return Ok(TrainerCoreAuxActivity::default());
    }
    if dataset.format != DatasetFormat::Colmap {
        return Ok(TrainerCoreAuxActivity::default());
    }
    validate_relative_option(&config.depth_dir, "depth_dir")?;
    validate_relative_option(&config.normal_dir, "normal_dir")?;
    validate_relative_option(&config.image_dir, "image_dir")?;
    let image_dir = lexical_normal(&dataset.dataset_dir.join(&config.image_dir));
    let dataset_dir = lexical_normal(&dataset.dataset_dir);
    let depth_dir = if depth_weight_active {
        resolve_optional_aux_dir(&dataset.dataset_dir.join(&config.depth_dir), "depth_dir")?
    } else {
        None
    };
    let normal_dir = if normal_weight_active {
        resolve_optional_aux_dir(&dataset.dataset_dir.join(&config.normal_dir), "normal_dir")?
    } else {
        None
    };
    let mut out = TrainerCoreAuxActivity::default();
    for &frame_index in &dataset.split.train {
        cancel.check()?;
        if frame_index >= dataset.frames.len() {
            continue;
        }
        let frame = &dataset.frames[frame_index];
        let Ok(aux_name) = frame_aux_rel_name(frame, &image_dir, &dataset_dir) else {
            continue;
        };
        if !out.has_depth
            && let Some(dir) = depth_dir.as_deref()
            && find_aux_file(dir, &aux_name, "depth", cancel)?.is_some()
        {
            out.has_depth = true;
        }
        if !out.has_normal
            && let Some(dir) = normal_dir.as_deref()
            && find_aux_file(dir, &aux_name, "normal", cancel)?.is_some()
        {
            out.has_normal = true;
        }
        if out.has_depth && out.has_normal {
            break;
        }
    }
    Ok(out)
}

/// Pinned `DatasetCommon.cpp::find_aux_file` candidate order. `aux_dir` must
/// already be a confirmed directory from [`resolve_optional_aux_dir`].
pub(crate) fn find_aux_file(
    aux_dir: &Path,
    rel_name: &str,
    suffix_tag: &str,
    cancel: &CancelToken,
) -> Result<Option<PathBuf>, DomainError> {
    cancel.check()?;
    let rel = lexical_normal(Path::new(rel_name));
    if rel.as_os_str().is_empty() || rel.is_absolute() {
        return Ok(None);
    }
    if rel.components().next() == Some(Component::ParentDir) {
        return Ok(None);
    }
    for component in rel.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return Ok(None),
        }
    }
    let rel_text = rel.to_string_lossy();
    let stem_rel = rel
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .join(rel.file_stem().unwrap_or_default());
    let stem_text = stem_rel.to_string_lossy();

    for ext in AUX_EXTS {
        cancel.check()?;
        let mut cand = String::with_capacity(rel_text.len() + ext.len());
        cand.push_str(&rel_text);
        cand.push_str(ext);
        if let Some(path) = probe_aux_candidate(aux_dir, &cand)? {
            return Ok(Some(path));
        }
        cancel.check()?;
        let mut cand = String::with_capacity(stem_text.len() + ext.len());
        cand.push_str(&stem_text);
        cand.push_str(ext);
        if let Some(path) = probe_aux_candidate(aux_dir, &cand)? {
            return Ok(Some(path));
        }
    }
    cancel.check()?;
    let mut tagged = String::with_capacity(stem_text.len() + suffix_tag.len() + 6);
    tagged.push_str(&stem_text);
    tagged.push('_');
    tagged.push_str(suffix_tag);
    tagged.push_str(".png");
    probe_aux_candidate(aux_dir, &tagged)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedGeometrySidecar {
    pub path: PathBuf,
    pub encoded_len: u64,
    hash: Option<[u8; 32]>,
}

pub type AdmittedDepthSidecar = AdmittedGeometrySidecar;
pub type AdmittedNormalSidecar = AdmittedGeometrySidecar;

impl AdmittedGeometrySidecar {
    pub fn read_verified(&self, cancel: &CancelToken) -> Result<Vec<u8>, DomainError> {
        let hash = self.hash.ok_or_else(|| {
            err_path(
                ErrorCode::InvalidState,
                "geometry_sidecar",
                &self.path,
                "sidecar content has not been bound",
            )
        })?;
        let content = FrameContent {
            transform: Default::default(),
            encoded_len: self.encoded_len,
            hash,
        };
        let mut bytes = Vec::new();
        scan_image(
            &self.path,
            Some(&content),
            cancel,
            Some(&mut bytes),
            &mut [0; 4096],
        )?;
        Ok(bytes)
    }
}

pub fn bind_geometry_sidecar_contents(
    sidecars: &mut BTreeMap<usize, AdmittedGeometrySidecar>,
    cancel: &CancelToken,
) -> Result<[u8; 32], DomainError> {
    let mut scratch = [0; 4096];
    let mut hasher = Sha256::new();
    hasher.update((sidecars.len() as u64).to_le_bytes());
    for (&index, side) in sidecars.iter_mut() {
        let content = scan_image(&side.path, None, cancel, None, &mut scratch)?;
        if content.encoded_len != side.encoded_len {
            return Err(err_path(
                ErrorCode::IntegrityMismatch,
                "geometry_sidecar",
                &side.path,
                "geometry sidecar changed size after admission",
            ));
        }
        side.hash = Some(content.hash);
        hasher.update((index as u64).to_le_bytes());
        hasher.update(content.hash);
    }
    cancel.check()?;
    Ok(hasher.finalize().into())
}

/// Path-table retained bytes for admitted depth sidecars (capacities + keys).
pub fn depth_sidecar_path_table_bytes(
    sidecars: &std::collections::BTreeMap<usize, AdmittedDepthSidecar>,
) -> Result<u64, DomainError> {
    let mut total = 0u64;
    for (idx, side) in sidecars {
        let key = u64::try_from(size_of::<usize>()).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "depth_path_table",
                "usize width unsupported",
            )
        })?;
        let path = u64::try_from(side.path.capacity()).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "depth_path_table",
                "depth path capacity unsupported",
            )
        })?;
        let entry = key
            .checked_add(path)
            .and_then(|v| v.checked_add(size_of::<AdmittedDepthSidecar>() as u64))
            .and_then(|v| v.checked_add(48))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "depth_path_table",
                    "depth path table entry overflow",
                )
            })?;
        let _ = idx;
        total = total.checked_add(entry).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "depth_path_table",
                "depth path table overflow",
            )
        })?;
    }
    Ok(total)
}

/// Resolve optional per-train-frame depth sidecars for active depth supervision.
///
/// Requires COLMAP, `load_depths`, and `depth_supervision_weight>0`. At least one
/// train frame must have a discoverable grayscale PNG16 under `depth_dir`.
/// Missing frames stay absent and use a zero-plane sentinel at step time.
pub fn admit_active_depth_sidecars(
    dataset: &ParsedDataset,
    config: &TrainConfig,
    cancel: &CancelToken,
) -> Result<std::collections::BTreeMap<usize, AdmittedDepthSidecar>, DomainError> {
    cancel.check()?;
    if !(config.load_depths && config.depth_supervision_weight > 0.0) {
        return Ok(std::collections::BTreeMap::new());
    }
    if dataset.format != DatasetFormat::Colmap {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "auxiliary_inputs",
            format!(
                "active depth sidecars are only admitted for COLMAP datasets; got {}",
                dataset.format.as_str()
            ),
        ));
    }
    validate_relative_option(&config.depth_dir, "depth_dir")?;
    validate_relative_option(&config.image_dir, "image_dir")?;
    let depth_dir =
        resolve_optional_aux_dir(&dataset.dataset_dir.join(&config.depth_dir), "depth_dir")?
            .ok_or_else(|| {
                err(
                    ErrorCode::NotFound,
                    "depth_dir",
                    format!(
                        "depth_dir `{}` is missing while depth_supervision_weight>0",
                        config.depth_dir
                    ),
                )
            })?;
    let image_dir = lexical_normal(&dataset.dataset_dir.join(&config.image_dir));
    let dataset_dir = lexical_normal(&dataset.dataset_dir);
    let mut out = std::collections::BTreeMap::new();
    for &frame_index in &dataset.split.train {
        cancel.check()?;
        if frame_index >= dataset.frames.len() {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "train_split",
                "train split references unknown frame index",
            ));
        }
        let frame = &dataset.frames[frame_index];
        let aux_name = frame_aux_rel_name(frame, &image_dir, &dataset_dir)?;
        let Some(path) = find_aux_file(&depth_dir, &aux_name, "depth", cancel)? else {
            continue;
        };
        let meta = fs::metadata(&path).map_err(|e| {
            err_path(
                ErrorCode::ReadFailed,
                "depth",
                &path,
                format!("stat depth sidecar: {e}"),
            )
        })?;
        if !meta.is_file() {
            return Err(err_path(
                ErrorCode::InvalidArgument,
                "depth",
                &path,
                "depth sidecar must be a regular file",
            ));
        }
        let encoded_len = meta.len();
        if encoded_len > MAX_ENCODED_BYTES {
            return Err(err_path(
                ErrorCode::ValueOutOfRange,
                "encoded_bytes",
                &path,
                format!("{encoded_len} exceeds MAX_ENCODED_BYTES ({MAX_ENCODED_BYTES})"),
            ));
        }
        let (dw, dh) = prove_png16_grayscale_depth_header(&path, encoded_len, cancel)?;
        if dw != frame.width || dh != frame.height {
            return Err(err_path(
                ErrorCode::UnimplementedOption,
                "depth",
                &path,
                format!(
                    "GT depth {dw}x{dh} does not match render frame {}x{}; shared resampling is not implemented",
                    frame.width, frame.height
                ),
            ));
        }
        out.insert(
            frame_index,
            AdmittedDepthSidecar {
                path,
                encoded_len,
                hash: None,
            },
        );
    }
    if out.is_empty() {
        return Err(err(
            ErrorCode::NotFound,
            "load_depths",
            format!(
                "no train-split depth sidecars found under {} while depth_supervision_weight>0",
                depth_dir.display()
            ),
        ));
    }
    Ok(out)
}

/// Path-table retained bytes for admitted normal sidecars (capacities + keys).
pub fn normal_sidecar_path_table_bytes(
    sidecars: &std::collections::BTreeMap<usize, AdmittedNormalSidecar>,
) -> Result<u64, DomainError> {
    let mut total = 0u64;
    for (idx, side) in sidecars {
        let key = u64::try_from(size_of::<usize>()).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "normal_path_table",
                "usize width unsupported",
            )
        })?;
        let path = u64::try_from(side.path.capacity()).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "normal_path_table",
                "normal path capacity unsupported",
            )
        })?;
        let entry = key
            .checked_add(path)
            .and_then(|v| v.checked_add(size_of::<AdmittedNormalSidecar>() as u64))
            .and_then(|v| v.checked_add(48))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "normal_path_table",
                    "normal path table entry overflow",
                )
            })?;
        let _ = idx;
        total = total.checked_add(entry).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "normal_path_table",
                "normal path table overflow",
            )
        })?;
    }
    Ok(total)
}

/// Resolve optional per-train-frame normal sidecars for active normal supervision.
///
/// Requires COLMAP, `load_normals`, and `normal_supervision_weight>0` (median
/// normal remains explicitly unsupported elsewhere). At least one train frame
/// must have a discoverable RGB8 PNG under `normal_dir`. Missing frames stay
/// absent and use a zero-plane sentinel at step time.
pub fn admit_active_normal_sidecars(
    dataset: &ParsedDataset,
    config: &TrainConfig,
    cancel: &CancelToken,
) -> Result<std::collections::BTreeMap<usize, AdmittedNormalSidecar>, DomainError> {
    cancel.check()?;
    if !(config.load_normals && config.normal_supervision_weight > 0.0) {
        return Ok(std::collections::BTreeMap::new());
    }
    if dataset.format != DatasetFormat::Colmap {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "auxiliary_inputs",
            format!(
                "active normal sidecars are only admitted for COLMAP datasets; got {}",
                dataset.format.as_str()
            ),
        ));
    }
    validate_relative_option(&config.normal_dir, "normal_dir")?;
    validate_relative_option(&config.image_dir, "image_dir")?;
    let normal_dir =
        resolve_optional_aux_dir(&dataset.dataset_dir.join(&config.normal_dir), "normal_dir")?
            .ok_or_else(|| {
                err(
                    ErrorCode::NotFound,
                    "normal_dir",
                    format!(
                        "normal_dir `{}` is missing while normal_supervision_weight>0",
                        config.normal_dir
                    ),
                )
            })?;
    let image_dir = lexical_normal(&dataset.dataset_dir.join(&config.image_dir));
    let dataset_dir = lexical_normal(&dataset.dataset_dir);
    let mut out = std::collections::BTreeMap::new();
    for &frame_index in &dataset.split.train {
        cancel.check()?;
        if frame_index >= dataset.frames.len() {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "train_split",
                "train split references unknown frame index",
            ));
        }
        let frame = &dataset.frames[frame_index];
        let aux_name = frame_aux_rel_name(frame, &image_dir, &dataset_dir)?;
        let Some(path) = find_aux_file(&normal_dir, &aux_name, "normal", cancel)? else {
            continue;
        };
        let meta = fs::metadata(&path).map_err(|e| {
            err_path(
                ErrorCode::ReadFailed,
                "normal",
                &path,
                format!("stat normal sidecar: {e}"),
            )
        })?;
        if !meta.is_file() {
            return Err(err_path(
                ErrorCode::InvalidArgument,
                "normal",
                &path,
                "normal sidecar must be a regular file",
            ));
        }
        let encoded_len = meta.len();
        if encoded_len > MAX_ENCODED_BYTES {
            return Err(err_path(
                ErrorCode::ValueOutOfRange,
                "encoded_bytes",
                &path,
                format!("{encoded_len} exceeds MAX_ENCODED_BYTES ({MAX_ENCODED_BYTES})"),
            ));
        }
        let (nw, nh) = prove_png_rgb8_normal_header(&path, encoded_len, cancel)?;
        if nw != frame.width || nh != frame.height {
            return Err(err_path(
                ErrorCode::UnimplementedOption,
                "normal",
                &path,
                format!(
                    "GT normal {nw}x{nh} does not match render frame {}x{}; shared resampling is not implemented",
                    frame.width, frame.height
                ),
            ));
        }
        out.insert(
            frame_index,
            AdmittedNormalSidecar {
                path,
                encoded_len,
                hash: None,
            },
        );
    }
    if out.is_empty() {
        return Err(err(
            ErrorCode::NotFound,
            "load_normals",
            format!(
                "no train-split normal sidecars found under {} while normal_supervision_weight>0",
                normal_dir.display()
            ),
        ));
    }
    Ok(out)
}

fn prove_png_rgb8_normal_header(
    path: &Path,
    file_len: u64,
    cancel: &CancelToken,
) -> Result<(u32, u32), DomainError> {
    cancel.check()?;
    let mut f = File::open(path).map_err(|e| {
        err_path(
            ErrorCode::ReadFailed,
            "normal",
            path,
            format!("open normal sidecar: {e}"),
        )
    })?;
    let to_read = (file_len as usize).clamp(33, HEADER_READ_CHUNK);
    let mut buf = vec![0u8; to_read];
    let n = f.read(&mut buf).map_err(|e| {
        err_path(
            ErrorCode::ReadFailed,
            "normal",
            path,
            format!("read normal header: {e}"),
        )
    })?;
    buf.truncate(n);
    if !is_png(&buf) {
        return Err(err_path(
            ErrorCode::UnimplementedOption,
            "normal",
            path,
            "active normal admits only RGB8 PNG normal maps on this slice",
        ));
    }
    if buf.len() < 33 || &buf[12..16] != b"IHDR" {
        return Err(err_path(
            ErrorCode::MalformedRecord,
            "normal",
            path,
            "normal PNG missing IHDR",
        ));
    }
    let width = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]);
    let height = u32::from_be_bytes([buf[20], buf[21], buf[22], buf[23]]);
    let bit_depth = buf[24];
    let color_type = buf[25];
    ensure_pixel_budget(width, height)?;
    if color_type != 2 || bit_depth != 8 {
        return Err(err_path(
            ErrorCode::UnimplementedOption,
            "normal",
            path,
            format!(
                "active normal requires PNG RGB8 (color_type=2 bit_depth=8); got color_type={color_type} bit_depth={bit_depth}"
            ),
        ));
    }
    Ok((width, height))
}

fn prove_png16_grayscale_depth_header(
    path: &Path,
    file_len: u64,
    cancel: &CancelToken,
) -> Result<(u32, u32), DomainError> {
    cancel.check()?;
    let mut f = File::open(path).map_err(|e| {
        err_path(
            ErrorCode::ReadFailed,
            "depth",
            path,
            format!("open depth sidecar: {e}"),
        )
    })?;
    let to_read = (file_len as usize).clamp(33, HEADER_READ_CHUNK);
    let mut buf = vec![0u8; to_read];
    let n = f.read(&mut buf).map_err(|e| {
        err_path(
            ErrorCode::ReadFailed,
            "depth",
            path,
            format!("read depth header: {e}"),
        )
    })?;
    buf.truncate(n);
    if !is_png(&buf) {
        return Err(err_path(
            ErrorCode::UnimplementedOption,
            "depth",
            path,
            "active depth admits only grayscale PNG16 depth maps on this slice",
        ));
    }
    if buf.len() < 33 || &buf[12..16] != b"IHDR" {
        return Err(err_path(
            ErrorCode::MalformedRecord,
            "depth",
            path,
            "depth PNG missing IHDR",
        ));
    }
    let width = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]);
    let height = u32::from_be_bytes([buf[20], buf[21], buf[22], buf[23]]);
    let bit_depth = buf[24];
    let color_type = buf[25];
    ensure_pixel_budget(width, height)?;
    if color_type != 0 || bit_depth != 16 {
        return Err(err_path(
            ErrorCode::UnimplementedOption,
            "depth",
            path,
            format!(
                "active depth requires PNG16 grayscale (color_type=0 bit_depth=16); got color_type={color_type} bit_depth={bit_depth}"
            ),
        ));
    }
    Ok((width, height))
}

fn probe_aux_candidate(aux_dir: &Path, cand: &str) -> Result<Option<PathBuf>, DomainError> {
    let path = aux_dir.join(cand);
    match path.try_exists() {
        Ok(true) => Ok(Some(path)),
        Ok(false) => Ok(None),
        Err(e) => Err(err_path(
            ErrorCode::ReadFailed,
            "auxiliary",
            &path,
            format!("aux candidate exists check failed: {e}"),
        )),
    }
}

pub(crate) fn prove_header_native_rgb8_no_alpha(
    path: &Path,
    cancel: &CancelToken,
    budget: u64,
) -> Result<(), DomainError> {
    cancel.check()?;
    let meta = fs::metadata(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            err_path(
                ErrorCode::NotFound,
                "path",
                path,
                format!("missing {}", path.display()),
            )
        } else {
            err_path(
                ErrorCode::ReadFailed,
                "path",
                path,
                format!("stat {}: {e}", path.display()),
            )
        }
    })?;
    if !meta.is_file() {
        return Err(err_path(
            ErrorCode::InvalidArgument,
            "path",
            path,
            "auxiliary RGB8 header proof requires a regular file",
        ));
    }
    let file_len = meta.len();
    if file_len > MAX_ENCODED_BYTES {
        return Err(err_path(
            ErrorCode::ValueOutOfRange,
            "encoded_bytes",
            path,
            format!("{file_len} exceeds MAX_ENCODED_BYTES ({MAX_ENCODED_BYTES})"),
        ));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut file = File::open(path).map_err(|e| {
        err_path(
            ErrorCode::ReadFailed,
            "path",
            path,
            format!("open {}: {e}", path.display()),
        )
    })?;
    match ext.as_str() {
        "jpg" | "jpeg" => prove_jpeg_header_rgb(path, &mut file, file_len, cancel, budget),
        "png" => prove_png_header_rgb8_no_trns(path, &mut file, file_len, cancel, budget),
        _ => Err(err_path(
            ErrorCode::UnimplementedOption,
            "image_type",
            path,
            format!(
                "formal native train requires header-proven JPEG/PNG RGB8 source; unsupported image type for {}",
                path.display()
            ),
        )),
    }
}

fn prove_jpeg_header_rgb(
    path: &Path,
    reader: &mut impl Read,
    file_len: u64,
    cancel: &CancelToken,
    budget: u64,
) -> Result<(), DomainError> {
    let bytes = read_header_budgeted(path, reader, file_len, cancel, budget, |buf| {
        if buf.len() < 2 {
            return Ok(HeaderScan::NeedMore);
        }
        if !is_jpeg(buf) {
            return Err(err_path(
                ErrorCode::MalformedRecord,
                "image_type",
                path,
                "not a JPEG stream",
            ));
        }
        match jpeg_sof_rgb8(buf)? {
            SofScan::Complete => Ok(HeaderScan::Done),
            SofScan::Incomplete => Ok(HeaderScan::NeedMore),
            SofScan::Rejected(message) => Err(err_path(
                ErrorCode::UnimplementedOption,
                "image_type",
                path,
                message,
            )),
        }
    })?;
    match jpeg_sof_rgb8(&bytes)? {
        SofScan::Complete => Ok(()),
        SofScan::Incomplete => Err(err_path(
            ErrorCode::MalformedRecord,
            "image_type",
            path,
            "truncated JPEG SOF while proving RGB8 source",
        )),
        SofScan::Rejected(message) => Err(err_path(
            ErrorCode::UnimplementedOption,
            "image_type",
            path,
            message,
        )),
    }
}

fn prove_png_header_rgb8_no_trns(
    path: &Path,
    reader: &mut impl Read,
    file_len: u64,
    cancel: &CancelToken,
    budget: u64,
) -> Result<(), DomainError> {
    let bytes = read_header_budgeted(path, reader, file_len, cancel, budget, |buf| {
        if buf.len() < 8 {
            return Ok(HeaderScan::NeedMore);
        }
        if !is_png(buf) {
            return Err(err_path(
                ErrorCode::MalformedRecord,
                "image_type",
                path,
                "not a PNG stream",
            ));
        }
        match png_rgb8_scan(buf)? {
            PngScan::Complete { .. } => Ok(HeaderScan::Done),
            PngScan::NeedMore => Ok(HeaderScan::NeedMore),
            PngScan::Rejected(message) => Err(err_path(
                ErrorCode::UnimplementedOption,
                "image_type",
                path,
                message,
            )),
            PngScan::Malformed(message) => Err(err_path(
                ErrorCode::MalformedRecord,
                "image_type",
                path,
                message,
            )),
        }
    })?;
    match png_rgb8_scan(&bytes)? {
        PngScan::Complete { .. } => Ok(()),
        PngScan::NeedMore => Err(err_path(
            ErrorCode::MalformedRecord,
            "image_type",
            path,
            "truncated PNG header while proving RGB8 source",
        )),
        PngScan::Rejected(message) => Err(err_path(
            ErrorCode::UnimplementedOption,
            "image_type",
            path,
            message,
        )),
        PngScan::Malformed(message) => Err(err_path(
            ErrorCode::MalformedRecord,
            "image_type",
            path,
            message,
        )),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeaderScan {
    NeedMore,
    Done,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SofScan {
    Incomplete,
    Complete,
    Rejected(String),
}

pub(crate) fn prove_prepared_jpeg_rgb8(path: &Path, bytes: &[u8]) -> Result<(), DomainError> {
    if is_jpeg(bytes) && jpeg_sof_rgb8(bytes)? == SofScan::Complete {
        return Ok(());
    }
    Err(err_path(
        ErrorCode::UnimplementedOption,
        "exif_orientation",
        path,
        "COLMAP apply requires an RGB8 JPEG source",
    ))
}

pub(crate) fn prove_prepared_rgb8(path: &Path, bytes: &[u8]) -> Result<(), DomainError> {
    let ext = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    let valid = if ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg") {
        is_jpeg(bytes) && jpeg_sof_rgb8(bytes)? == SofScan::Complete
    } else if ext.eq_ignore_ascii_case("png") {
        is_png(bytes) && matches!(png_rgb8_scan(bytes)?, PngScan::Complete { .. })
    } else {
        false
    };
    if valid {
        Ok(())
    } else {
        Err(err_path(
            ErrorCode::UnimplementedOption,
            "image_type",
            path,
            "fixed resolution requires an RGB8 JPEG or PNG source without alpha",
        ))
    }
}

fn jpeg_sof_rgb8(bytes: &[u8]) -> Result<SofScan, DomainError> {
    let mut i = 2usize;
    while i + 3 < bytes.len() {
        if bytes[i] != 0xFF {
            return Err(err(
                ErrorCode::MalformedRecord,
                "jpeg",
                "expected marker 0xFF",
            ));
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            return Ok(SofScan::Incomplete);
        }
        let marker = bytes[i];
        i += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if i + 1 >= bytes.len() {
            return Ok(SofScan::Incomplete);
        }
        let seglen = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
        if seglen < 2 {
            return Err(err(
                ErrorCode::MalformedRecord,
                "jpeg",
                "invalid JPEG segment length",
            ));
        }
        if i + seglen > bytes.len() {
            return Ok(SofScan::Incomplete);
        }
        let seg = &bytes[i + 2..i + seglen];
        i += seglen;
        let is_sof = matches!(
            marker,
            0xC0 | 0xC1
                | 0xC2
                | 0xC3
                | 0xC5
                | 0xC6
                | 0xC7
                | 0xC9
                | 0xCA
                | 0xCB
                | 0xCD
                | 0xCE
                | 0xCF
        );
        if !is_sof {
            continue;
        }
        if seg.len() < 6 {
            return Ok(SofScan::Incomplete);
        }
        let precision = seg[0];
        let height = u16::from_be_bytes([seg[1], seg[2]]) as u32;
        let width = u16::from_be_bytes([seg[3], seg[4]]) as u32;
        let components = seg[5];
        let need = 6usize.saturating_add((components as usize).saturating_mul(3));
        if seg.len() < need {
            return Ok(SofScan::Incomplete);
        }
        if width == 0 || height == 0 {
            return Err(err(
                ErrorCode::MalformedRecord,
                "jpeg",
                format!("non-positive JPEG SOF size {width}x{height}"),
            ));
        }
        ensure_pixel_budget(width, height)?;
        if precision != 8 {
            return Ok(SofScan::Rejected(format!(
                "formal native train rejects JPEG SOF precision={precision} (requires 8)"
            )));
        }
        if components != 3 {
            return Ok(SofScan::Rejected(format!(
                "formal native train rejects JPEG with {components} SOF components"
            )));
        }
        for c in 0..3 {
            let base = 6 + c * 3;
            let _id = seg[base];
            let sampling = seg[base + 1];
            let _qt = seg[base + 2];
            if sampling == 0 {
                return Ok(SofScan::Rejected(
                    "formal native train rejects JPEG SOF with zero sampling factors".into(),
                ));
            }
        }
        return Ok(SofScan::Complete);
    }
    Ok(SofScan::Incomplete)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PngScan {
    NeedMore,
    Complete { has_trns: bool },
    Rejected(String),
    Malformed(String),
}

fn png_rgb8_scan(bytes: &[u8]) -> Result<PngScan, DomainError> {
    if bytes.len() < 33 {
        return Ok(PngScan::NeedMore);
    }
    if &bytes[12..16] != b"IHDR" {
        return Ok(PngScan::Malformed("missing PNG IHDR".into()));
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let bit_depth = bytes[24];
    let color_type = bytes[25];
    let compression = bytes[26];
    let filter = bytes[27];
    let interlace = bytes[28];
    if width == 0 || height == 0 {
        return Ok(PngScan::Malformed(format!(
            "non-positive PNG IHDR size {width}x{height}"
        )));
    }
    ensure_pixel_budget(width, height)?;
    if compression != 0 || filter != 0 || interlace > 1 {
        return Ok(PngScan::Malformed(
            "unsupported PNG IHDR compression/filter/interlace".into(),
        ));
    }
    match color_type {
        2 if bit_depth == 8 => {}
        2 => {
            return Ok(PngScan::Rejected(format!(
                "formal native train requires 8-bit RGB PNG (bit_depth={bit_depth})"
            )));
        }
        3 => {
            return Ok(PngScan::Rejected(
                "formal native train rejects paletted PNG for RGB8 source proof (tRNS/alpha unproven; not an exact C++ opacity probe)"
                    .into(),
            ));
        }
        4 | 6 => {
            return Ok(PngScan::Rejected(
                "formal native train rejects alpha-capable PNG color type for RGB8 source proof (not an exact C++ opacity probe)"
                    .into(),
            ));
        }
        0 => {
            return Ok(PngScan::Rejected(
                "formal native train rejects grayscale PNG for RGB8 source proof".into(),
            ));
        }
        other => {
            return Ok(PngScan::Rejected(format!(
                "formal native train rejects PNG color_type={other} for RGB8 source proof"
            )));
        }
    }

    let mut i = 8usize;
    let mut has_trns = false;
    while i + 8 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as usize;
        let ty = &bytes[i + 4..i + 8];
        if ty == b"IDAT" {
            if has_trns {
                return Ok(PngScan::Rejected(
                    "formal native train rejects PNG with tRNS while proving RGB8 source (not an exact C++ opacity probe)"
                        .into(),
                ));
            }
            return Ok(PngScan::Complete { has_trns: false });
        }
        if ty == b"IEND" {
            return Ok(PngScan::Malformed(
                "PNG IEND before IDAT while proving RGB8 source".into(),
            ));
        }
        let data_end = match i.checked_add(8).and_then(|s| s.checked_add(len)) {
            Some(v) => v,
            None => {
                return Ok(PngScan::Malformed("PNG chunk length overflow".into()));
            }
        };
        let crc_end = match data_end.checked_add(4) {
            Some(v) => v,
            None => return Ok(PngScan::Malformed("PNG chunk CRC overflow".into())),
        };
        if crc_end > bytes.len() {
            return Ok(PngScan::NeedMore);
        }
        if ty == b"tRNS" {
            has_trns = true;
        }
        i = crc_end;
    }
    Ok(PngScan::NeedMore)
}

fn read_header_budgeted(
    path: &Path,
    reader: &mut impl Read,
    file_len: u64,
    cancel: &CancelToken,
    budget: u64,
    mut enough: impl FnMut(&[u8]) -> Result<HeaderScan, DomainError>,
) -> Result<Vec<u8>, DomainError> {
    cancel.check()?;
    if budget == 0 && file_len > 0 {
        return Err(err_path(
            ErrorCode::ValueOutOfRange,
            "image_probe",
            path,
            "no remaining load budget for formal RGB8 header proof",
        ));
    }
    let max_total = file_len.min(budget);
    let mut buf = Vec::new();
    loop {
        cancel.check()?;
        match enough(&buf)? {
            HeaderScan::Done => return Ok(buf),
            HeaderScan::NeedMore => {}
        }
        if (buf.len() as u64) >= max_total {
            if max_total < file_len {
                return Err(err_path(
                    ErrorCode::ValueOutOfRange,
                    "image_probe",
                    path,
                    format!("formal RGB8 header proof exhausted byte budget ({max_total})"),
                ));
            }
            return Err(err_path(
                ErrorCode::MalformedRecord,
                "image_type",
                path,
                "truncated image header while proving RGB8 source",
            ));
        }
        let room = (max_total as usize)
            .saturating_sub(buf.len())
            .min(HEADER_READ_CHUNK);
        let need = buf.len() + room;
        if need > buf.capacity() {
            let additional = need.saturating_sub(buf.len());
            if (need as u64) > budget {
                return Err(err_path(
                    ErrorCode::ValueOutOfRange,
                    "image_probe",
                    path,
                    "formal RGB8 header proof scratch exceeds budget",
                ));
            }
            buf.try_reserve_exact(additional).map_err(|_| {
                err_path(
                    ErrorCode::ValueOutOfRange,
                    "image_probe",
                    path,
                    "formal RGB8 header proof reservation failed",
                )
            })?;
            if buf.capacity() < need {
                return Err(err_path(
                    ErrorCode::ValueOutOfRange,
                    "image_probe",
                    path,
                    format!(
                        "formal RGB8 header proof capacity {} below need {need}",
                        buf.capacity()
                    ),
                ));
            }
            if (buf.capacity() as u64) > budget {
                return Err(err_path(
                    ErrorCode::ValueOutOfRange,
                    "image_probe",
                    path,
                    "formal RGB8 header proof capacity exceeds budget",
                ));
            }
        }
        let start = buf.len();
        buf.resize(need, 0);
        let n = reader.read(&mut buf[start..need]).map_err(|e| {
            err_path(
                ErrorCode::ReadFailed,
                "path",
                path,
                format!("read {}: {e}", path.display()),
            )
        })?;
        buf.truncate(start + n);
        if n == 0 {
            return Err(err_path(
                ErrorCode::MalformedRecord,
                "image_type",
                path,
                "unexpected EOF while proving RGB8 source",
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ColmapLoadConfig, TempHarness, load_colmap_dataset};
    use spirula_core::{CancelReason, TrainConfig};
    use std::io::Cursor;
    use std::path::PathBuf;

    fn tiny() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap")
    }

    fn supported_config() -> TrainConfig {
        TrainConfig {
            quantization_level: 0,
            use_fused_proj_bwd_optim: false,
            progressive_resolution: false,
            progressive_splat_budget: false,
            use_ppisp: false,
            use_bilateral_grid: false,
            use_bilateral_grid_for_geometry: false,
            load_masks: true,
            load_depths: true,
            load_normals: true,
            background_mode: "color".into(),
            background_color: [0.0; 3],
            noise_lr: 0.0,
            noise_lr_final: 0.0,
            refine_every: 0,
            steps_per_save: 0,
            max_screen_size_clip_hardness: 1.0,
            max_world_size: f32::INFINITY,
            depth_supervision_weight: 0.0,
            normal_supervision_weight: 0.01,
            median_normal_supervision_weight: 0.0,
            ..TrainConfig::default()
        }
    }

    #[test]
    fn tiny_colmap_default_load_flags_admit_without_aux_dirs() {
        let ds = load_colmap_dataset(&tiny(), &ColmapLoadConfig::default(), None).unwrap();
        let cfg = supported_config();
        let cancel = CancelToken::new();
        let admitted = admit_absent_auxiliary_inputs(&ds, &cfg, &cancel, 1 << 20).unwrap();
        assert!(admitted.load_masks && admitted.load_depths && admitted.load_normals);
        assert!(!admitted.depth_weight_active);
        assert!(admitted.normal_weight_active);
    }

    #[test]
    fn colmap_input_defaults_bind_jpeg_identity_and_reject_active_metadata() {
        let temp = TempHarness::new().unwrap();
        let path = temp.child("view.jpg").unwrap();
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .encode(&[100; 12], 2, 2, image::ExtendedColorType::Rgb8)
            .unwrap();
        fs::write(&path, &jpeg).unwrap();
        let mut dataset = load_colmap_dataset(&tiny(), &ColmapLoadConfig::default(), None).unwrap();
        dataset.frames[0].path = path.clone();
        let defaults = ColmapInputDefaults {
            jpeg_color: true,
            exif_orient: true,
            spherical_warp: true,
        };
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset.clone(), &cancel).unwrap();
        admit_colmap_input_defaults(&prepared, defaults, &cancel, 1 << 20).unwrap();

        let exif_app1 = [
            0xff, 0xe1, 0, 34, b'E', b'x', b'i', b'f', 0, 0, b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0,
            0x12, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
        ];
        jpeg.splice(2..2, exif_app1);
        fs::write(&path, jpeg).unwrap();
        assert_eq!(
            admit_colmap_input_defaults(&prepared, defaults, &cancel, 1 << 20)
                .unwrap_err()
                .code(),
            ErrorCode::IntegrityMismatch,
        );
        let prepared_with_exif = PreparedDataset::prepare(dataset.clone(), &cancel).unwrap();
        assert_eq!(
            admit_colmap_input_defaults(&prepared_with_exif, defaults, &cancel, 1 << 20)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("exif_orientation"),
        );
        dataset.frames[0].model = CameraModel::Equirectangular;
        let prepared_with_spherical = PreparedDataset::prepare(dataset, &cancel).unwrap();
        assert_eq!(
            admit_colmap_input_defaults(&prepared_with_spherical, defaults, &cancel, 1 << 20)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("warp_spherical_to_pinhole"),
        );
    }

    #[test]
    fn colmap_input_defaults_admit_local_truck_when_requested() {
        let Some(root) = std::env::var_os("SPIRULA_TRUCK_DATASET") else {
            return;
        };
        let cancel = CancelToken::new();
        let defaults = ColmapInputDefaults {
            jpeg_color: true,
            exif_orient: true,
            spherical_warp: true,
        };
        let config = ColmapLoadConfig {
            eval_mode: "interval".into(),
            split: "all".into(),
            ..Default::default()
        };
        let dataset = load_colmap_dataset(Path::new(&root), &config, Some(&cancel)).unwrap();
        let prepared = PreparedDataset::prepare(dataset, &cancel).unwrap();
        assert_eq!(prepared.identity().frame_count, 251);
        assert_eq!(prepared.identity().train_count, 219);
        assert_eq!(prepared.identity().eval_count, 32);
        admit_colmap_input_defaults(&prepared, defaults, &cancel, 1 << 20).unwrap();
        admit_absent_auxiliary_inputs(
            prepared.dataset(),
            &TrainConfig::default(),
            &cancel,
            1 << 20,
        )
        .unwrap();
    }

    #[test]
    fn empty_aux_dirs_are_ordinary_absence() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        copy_tiny(root);
        fs::create_dir_all(root.join("masks")).unwrap();
        fs::create_dir_all(root.join("depths")).unwrap();
        fs::create_dir_all(root.join("normals")).unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        admit_absent_auxiliary_inputs(&ds, &supported_config(), &CancelToken::new(), 1 << 20)
            .unwrap();
    }

    #[test]
    fn mask_sidecar_rejects_with_path_before_any_decode() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        copy_tiny(root);
        fs::create_dir_all(root.join("masks")).unwrap();
        fs::write(root.join("masks/tiny_mask.png"), b"not-decoded").unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        let err =
            admit_absent_auxiliary_inputs(&ds, &supported_config(), &CancelToken::new(), 1 << 20)
                .unwrap_err();
        assert_eq!(err.context_value(ContextKey::Field), Some("load_masks"));
        assert!(
            err.context_value(ContextKey::Path)
                .is_some_and(|p| p.contains("tiny_mask.png")),
            "{err:?}"
        );
    }

    #[test]
    fn dataset_dir_fallback_aux_name_finds_nested_mask_not_image_prefix() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        fs::create_dir_all(root.join("images/nested")).unwrap();
        fs::copy(tiny().join("cameras.txt"), root.join("cameras.txt")).unwrap();
        fs::write(
            root.join("images.txt"),
            "1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 images/nested/frame.png\n\n",
        )
        .unwrap();
        fs::write(root.join("points3D.txt"), "").unwrap();
        fs::copy(
            tiny().join("images/tiny.png"),
            root.join("images/nested/frame.png"),
        )
        .unwrap();
        fs::create_dir_all(root.join("masks/nested")).unwrap();
        fs::write(root.join("masks/nested/frame.png"), b"sidec").unwrap();
        fs::create_dir_all(root.join("masks/images/nested")).unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        assert_eq!(ds.frames[0].name, "images/nested/frame.png");
        let err =
            admit_absent_auxiliary_inputs(&ds, &supported_config(), &CancelToken::new(), 1 << 20)
                .unwrap_err();
        assert_eq!(err.context_value(ContextKey::Field), Some("load_masks"));
        let path = err.context_value(ContextKey::Path).unwrap();
        assert!(path.contains("masks/nested/frame.png"), "{path}");
        assert!(!path.contains("masks/images/nested"), "{path}");
    }

    #[test]
    fn lexical_dot_components_normalize_in_aux_name() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        fs::create_dir_all(root.join("images/nested")).unwrap();
        fs::copy(tiny().join("cameras.txt"), root.join("cameras.txt")).unwrap();
        fs::write(
            root.join("images.txt"),
            "1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 ./nested/frame.png\n\n",
        )
        .unwrap();
        fs::write(root.join("points3D.txt"), "").unwrap();
        fs::copy(
            tiny().join("images/tiny.png"),
            root.join("images/nested/frame.png"),
        )
        .unwrap();
        fs::create_dir_all(root.join("masks/nested")).unwrap();
        fs::write(root.join("masks/nested/frame_mask.png"), b"x").unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        let err =
            admit_absent_auxiliary_inputs(&ds, &supported_config(), &CancelToken::new(), 1 << 20)
                .unwrap_err();
        assert_eq!(err.context_value(ContextKey::Field), Some("load_masks"));
        assert!(
            err.context_value(ContextKey::Path)
                .unwrap()
                .contains("nested/frame_mask.png")
        );
    }

    #[test]
    fn candidate_precedence_prefers_rel_plus_ext_over_tagged() {
        let h = TempHarness::new().unwrap();
        let aux = h.path().join("masks");
        fs::create_dir_all(aux.join("nested")).unwrap();
        fs::write(aux.join("nested/img.jpg.png"), b"first").unwrap();
        fs::write(aux.join("nested/img_mask.png"), b"tagged").unwrap();
        let found = find_aux_file(&aux, "nested/img.jpg", "mask", &CancelToken::new())
            .unwrap()
            .unwrap();
        assert!(found.ends_with("nested/img.jpg.png"), "{found:?}");
    }

    #[test]
    fn depth_files_ignored_when_supervision_weight_zero() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        copy_tiny(root);
        fs::create_dir_all(root.join("depths")).unwrap();
        fs::write(root.join("depths/tiny_depth.png"), b"depth").unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        let mut cfg = supported_config();
        cfg.depth_supervision_weight = 0.0;
        admit_absent_auxiliary_inputs(&ds, &cfg, &CancelToken::new(), 1 << 20).unwrap();
        // Weight>0 admits the absent-scan (FT4 depth consumer resolves paths).
        cfg.depth_supervision_weight = 1.0;
        admit_absent_auxiliary_inputs(&ds, &cfg, &CancelToken::new(), 1 << 20).unwrap();
    }

    fn geometry_fixture_depth() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/images/ft4_geometry_depth_64x48.png")
    }

    fn geometry_fixture_normal() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/images/ft4_geometry_normal_64x48.png")
    }

    #[test]
    fn active_depth_sidecars_require_png16_train_maps() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        copy_tiny(root);
        fs::create_dir_all(root.join("depths")).unwrap();
        fs::copy(geometry_fixture_depth(), root.join("depths/tiny.png")).unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        let mut cfg = supported_config();
        cfg.depth_supervision_weight = 0.1;
        cfg.load_depths = true;
        let map = admit_active_depth_sidecars(&ds, &cfg, &CancelToken::new()).unwrap();
        assert_eq!(map.len(), ds.split.train.len());
        let side = map.values().next().unwrap();
        assert_eq!(side.encoded_len, fs::metadata(&side.path).unwrap().len());
        assert!(depth_sidecar_path_table_bytes(&map).unwrap() > 0);
    }

    #[test]
    fn active_depth_allows_missing_train_frame_sentinel() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        copy_tiny(root);
        // Two-frame tiny is uncommon; simulate by requiring at least one map and
        // accepting a partial table when only the discovered name is present.
        fs::create_dir_all(root.join("depths")).unwrap();
        fs::copy(geometry_fixture_depth(), root.join("depths/tiny.png")).unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        let mut cfg = supported_config();
        cfg.depth_supervision_weight = 0.1;
        cfg.load_depths = true;
        let map = admit_active_depth_sidecars(&ds, &cfg, &CancelToken::new()).unwrap();
        assert!(!map.is_empty());
    }

    #[test]
    fn active_normal_sidecars_require_rgb8_train_maps() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        copy_tiny(root);
        fs::create_dir_all(root.join("normals")).unwrap();
        fs::copy(geometry_fixture_normal(), root.join("normals/tiny.png")).unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        let mut cfg = supported_config();
        cfg.normal_supervision_weight = 0.01;
        cfg.load_normals = true;
        let map = admit_active_normal_sidecars(&ds, &cfg, &CancelToken::new()).unwrap();
        assert_eq!(map.len(), ds.split.train.len());
        let side = map.values().next().unwrap();
        assert_eq!(side.encoded_len, fs::metadata(&side.path).unwrap().len());
        assert!(normal_sidecar_path_table_bytes(&map).unwrap() > 0);
    }

    #[test]
    fn active_depth_rejects_gt_render_resolution_mismatch() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        copy_tiny(root);
        fs::create_dir_all(root.join("depths")).unwrap();
        // Valid PNG16 gray, but 1x1 ≠ tiny frame 64x48.
        let path = root.join("depths/tiny.png");
        let file = fs::File::create(&path).unwrap();
        let mut encoder = png::Encoder::new(file, 1, 1);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Sixteen);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[0, 1]).unwrap();
        drop(writer);
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        let mut cfg = supported_config();
        cfg.depth_supervision_weight = 0.1;
        cfg.load_depths = true;
        let err = admit_active_depth_sidecars(&ds, &cfg, &CancelToken::new()).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
        assert_eq!(err.context_value(ContextKey::Field), Some("depth"));
        assert!(
            err.message()
                .contains("shared resampling is not implemented"),
            "{}",
            err.message()
        );
    }

    #[test]
    fn active_depth_rejects_oversize_encoded_file() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        copy_tiny(root);
        fs::create_dir_all(root.join("depths")).unwrap();
        let path = root.join("depths/tiny.png");
        // Minimal PNG signature + IHDR gray16 claiming tiny size, but file length
        // over the encoded cap is rejected before decode.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
        bytes.extend_from_slice(&(13u32).to_be_bytes());
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&[16, 0, 0, 0, 0]);
        bytes.extend_from_slice(&[0, 0, 0, 0]); // crc placeholder
        bytes.resize((MAX_ENCODED_BYTES as usize) + 1, 0);
        fs::write(&path, &bytes).unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        let mut cfg = supported_config();
        cfg.depth_supervision_weight = 0.1;
        cfg.load_depths = true;
        let err = admit_active_depth_sidecars(&ds, &cfg, &CancelToken::new()).unwrap_err();
        assert_eq!(err.context_value(ContextKey::Field), Some("encoded_bytes"));
    }

    #[test]
    fn normal_files_admit_absent_scan_when_weight_positive() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        copy_tiny(root);
        fs::create_dir_all(root.join("normals")).unwrap();
        fs::copy(geometry_fixture_normal(), root.join("normals/tiny.png")).unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        admit_absent_auxiliary_inputs(&ds, &supported_config(), &CancelToken::new(), 1 << 20)
            .unwrap();
    }

    #[test]
    fn non_colmap_rejects_enabled_load_flags() {
        let mut ds = load_colmap_dataset(&tiny(), &ColmapLoadConfig::default(), None).unwrap();
        ds.format = DatasetFormat::Nerfstudio;
        let err =
            admit_absent_auxiliary_inputs(&ds, &supported_config(), &CancelToken::new(), 1 << 20)
                .unwrap_err();
        assert_eq!(
            err.context_value(ContextKey::Field),
            Some("auxiliary_inputs")
        );
    }

    #[test]
    fn rgba_png_rejects_even_when_load_masks_false() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        copy_tiny(root);
        write_rgba_png(&root.join("images/tiny.png"));
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        let mut cfg = supported_config();
        cfg.load_masks = false;
        cfg.load_depths = false;
        cfg.load_normals = false;
        let err =
            admit_absent_auxiliary_inputs(&ds, &cfg, &CancelToken::new(), 1 << 20).unwrap_err();
        assert_eq!(err.context_value(ContextKey::Field), Some("image_type"));
    }

    #[test]
    fn explicit_disabled_aux_still_admits_rgb8_source() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        copy_tiny(root);
        fs::create_dir_all(root.join("masks")).unwrap();
        fs::write(root.join("masks/tiny_mask.png"), b"x").unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        let mut cfg = supported_config();
        cfg.load_masks = false;
        cfg.load_depths = false;
        cfg.load_normals = false;
        admit_absent_auxiliary_inputs(&ds, &cfg, &CancelToken::new(), 1 << 20).unwrap();
    }

    #[test]
    fn cancellation_during_mask_header_proof() {
        let ds = load_colmap_dataset(&tiny(), &ColmapLoadConfig::default(), None).unwrap();
        let cancel = CancelToken::new();
        assert!(cancel.request(CancelReason::User));
        let err =
            admit_absent_auxiliary_inputs(&ds, &supported_config(), &cancel, 1 << 20).unwrap_err();
        assert_eq!(err.code(), ErrorCode::Canceled);
    }

    #[test]
    fn header_budget_one_byte_short_fails_visibly() {
        let ds = load_colmap_dataset(&tiny(), &ColmapLoadConfig::default(), None).unwrap();
        let err = admit_absent_auxiliary_inputs(&ds, &supported_config(), &CancelToken::new(), 8)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(err.context_value(ContextKey::Field), Some("image_probe"));
    }

    #[test]
    fn large_idat_rgb8_png_admits_with_exact_idat_header_budget() {
        let h = TempHarness::new().unwrap();
        let path = h.path().join("big-idat.png");
        let bytes = write_valid_incompressible_rgb8_png(&path, 256, 256);
        crate::decode_rgb8_bytes(&bytes).expect("encoded PNG must decode");
        let (idat_header_end, idat_payload) = first_idat_extents(&bytes).unwrap();
        assert!(
            idat_payload > 4096,
            "first IDAT payload {idat_payload} must exceed tiny proof budget"
        );
        let budget = idat_header_end as u64;
        let meta_len = bytes.len() as u64;
        prove_png_header_rgb8_no_trns(
            &path,
            &mut Cursor::new(bytes.as_slice()),
            meta_len,
            &CancelToken::new(),
            budget,
        )
        .unwrap();
        let err = prove_png_header_rgb8_no_trns(
            &path,
            &mut Cursor::new(bytes.as_slice()),
            meta_len,
            &CancelToken::new(),
            budget - 1,
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(err.context_value(ContextKey::Field), Some("image_probe"));
    }

    #[test]
    fn sequential_many_frames_reuse_live_scratch_budget() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        fs::create_dir_all(root.join("images")).unwrap();
        fs::copy(tiny().join("cameras.txt"), root.join("cameras.txt")).unwrap();
        let mut images = String::new();
        for i in 0..8 {
            let name = format!("{i:03}.png");
            fs::copy(
                tiny().join("images/tiny.png"),
                root.join("images").join(&name),
            )
            .unwrap();
            images.push_str(&format!(
                "{id} 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 {name}\n\n",
                id = i + 1
            ));
        }
        fs::write(root.join("images.txt"), images).unwrap();
        fs::write(root.join("points3D.txt"), "").unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        admit_absent_auxiliary_inputs(&ds, &supported_config(), &CancelToken::new(), 4096).unwrap();
    }

    #[test]
    fn short_read_reader_reserves_need_minus_len() {
        let path = Path::new("short-read.bin");
        let payload = {
            let mut v = Vec::from([137u8, 80, 78, 71, 13, 10, 26, 10]);
            v.extend_from_slice(&(13u32).to_be_bytes());
            v.extend_from_slice(b"IHDR");
            v.extend_from_slice(&2u32.to_be_bytes());
            v.extend_from_slice(&2u32.to_be_bytes());
            v.extend_from_slice(&[8, 2, 0, 0, 0]);
            v.extend_from_slice(&[0, 0, 0, 0]);
            v.extend_from_slice(&0u32.to_be_bytes());
            v.extend_from_slice(b"IDAT");
            v
        };
        let mut reader = ShortRead(Cursor::new(payload.clone()), 3);
        let out = read_header_budgeted(
            path,
            &mut reader,
            payload.len() as u64,
            &CancelToken::new(),
            256,
            |buf| {
                if buf.len() < 8 {
                    return Ok(HeaderScan::NeedMore);
                }
                match png_rgb8_scan(buf)? {
                    PngScan::Complete { .. } => Ok(HeaderScan::Done),
                    PngScan::NeedMore => Ok(HeaderScan::NeedMore),
                    PngScan::Rejected(m) => {
                        Err(err(ErrorCode::UnimplementedOption, "image_type", m))
                    }
                    PngScan::Malformed(m) => Err(err(ErrorCode::MalformedRecord, "image_type", m)),
                }
            },
        )
        .unwrap();
        assert!(out.len() >= 33);
    }

    #[cfg(unix)]
    #[test]
    fn literal_backslash_filename_discovers_matching_sidecar() {
        let h = TempHarness::new().unwrap();
        let root = h.path();
        fs::create_dir_all(root.join("images")).unwrap();
        fs::copy(tiny().join("cameras.txt"), root.join("cameras.txt")).unwrap();
        let image_name = "weird\\frame.png";
        fs::copy(
            tiny().join("images/tiny.png"),
            root.join("images").join(image_name),
        )
        .unwrap();
        fs::write(
            root.join("images.txt"),
            format!("1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 {image_name}\n\n"),
        )
        .unwrap();
        fs::write(root.join("points3D.txt"), "").unwrap();
        fs::create_dir_all(root.join("masks")).unwrap();
        fs::write(root.join("masks").join("weird\\frame_mask.png"), b"sidecar").unwrap();
        let ds = load_colmap_dataset(root, &ColmapLoadConfig::default(), None).unwrap();
        assert_eq!(ds.frames[0].name, image_name);
        let err =
            admit_absent_auxiliary_inputs(&ds, &supported_config(), &CancelToken::new(), 1 << 20)
                .unwrap_err();
        assert_eq!(err.context_value(ContextKey::Field), Some("load_masks"));
        let path = err.context_value(ContextKey::Path).unwrap();
        assert!(
            path.contains("weird\\frame_mask.png"),
            "must keep literal backslash semantics, path={path}"
        );
        assert!(
            !path.contains("weird/frame"),
            "must not rewrite backslash to slash, path={path}"
        );
    }

    #[test]
    fn jpeg_sof_accepts_8bit_rgb_rejects_12bit_and_truncated_components() {
        let ok = jpeg_sof_segment(8, 3, true);
        assert_eq!(jpeg_sof_rgb8(&ok).unwrap(), SofScan::Complete);

        let twelve = jpeg_sof_segment(12, 3, true);
        match jpeg_sof_rgb8(&twelve).unwrap() {
            SofScan::Rejected(msg) => assert!(msg.contains("precision=12"), "{msg}"),
            other => panic!("expected reject, got {other:?}"),
        }

        let truncated = jpeg_sof_segment(8, 3, false);
        assert_eq!(jpeg_sof_rgb8(&truncated).unwrap(), SofScan::Incomplete);
    }

    #[test]
    fn png_scan_rejects_iend_before_idat_and_missing_idat_need_more() {
        let mut bytes = png_signature_ihdr_rgb8(2, 2);
        bytes.extend_from_slice(&(0u32).to_be_bytes());
        bytes.extend_from_slice(b"IEND");
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        match png_rgb8_scan(&bytes).unwrap() {
            PngScan::Malformed(msg) => assert!(msg.contains("IEND before IDAT"), "{msg}"),
            other => panic!("expected malformed, got {other:?}"),
        }

        let header_only = png_signature_ihdr_rgb8(2, 2);
        assert_eq!(png_rgb8_scan(&header_only).unwrap(), PngScan::NeedMore);
    }

    #[test]
    fn png_rgb_with_trns_rejects_for_source_proof() {
        let mut bytes = png_signature_ihdr_rgb8(2, 2);
        let trns = [0u8, 0, 0, 0, 0, 0];
        bytes.extend_from_slice(&(trns.len() as u32).to_be_bytes());
        bytes.extend_from_slice(b"tRNS");
        bytes.extend_from_slice(&trns);
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        bytes.extend_from_slice(&(0u32).to_be_bytes());
        bytes.extend_from_slice(b"IDAT");
        match png_rgb8_scan(&bytes).unwrap() {
            PngScan::Rejected(msg) => assert!(msg.contains("tRNS"), "{msg}"),
            other => panic!("expected reject, got {other:?}"),
        }
    }

    #[test]
    fn absolute_mask_dir_rejects() {
        let ds = load_colmap_dataset(&tiny(), &ColmapLoadConfig::default(), None).unwrap();
        let mut cfg = supported_config();
        cfg.mask_dir = "/tmp/masks".into();
        let err =
            admit_absent_auxiliary_inputs(&ds, &cfg, &CancelToken::new(), 1 << 20).unwrap_err();
        assert_eq!(err.context_value(ContextKey::Field), Some("mask_dir"));
    }

    struct ShortRead<R>(R, usize);
    impl<R: Read> Read for ShortRead<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = buf.len().min(self.1);
            self.0.read(&mut buf[..n])
        }
    }

    fn copy_tiny(root: &Path) {
        fs::create_dir_all(root.join("images")).unwrap();
        for name in ["cameras.txt", "images.txt", "points3D.txt"] {
            fs::copy(tiny().join(name), root.join(name)).unwrap();
        }
        fs::copy(tiny().join("images/tiny.png"), root.join("images/tiny.png")).unwrap();
    }

    fn write_rgba_png(path: &Path) {
        let rgba = [1u8, 2, 3, 128, 1, 2, 3, 255, 1, 2, 3, 200, 1, 2, 3, 255];
        let file = fs::File::create(path).unwrap();
        let mut encoder = png::Encoder::new(file, 2, 2);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&rgba).unwrap();
    }

    fn write_valid_incompressible_rgb8_png(path: &Path, width: u32, height: u32) -> Vec<u8> {
        let mut raw = vec![0u8; (width as usize) * (height as usize) * 3];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(1103515245).wrapping_add(12345)) >> 16) as u8;
        }
        let file = fs::File::create(path).unwrap();
        let mut encoder = png::Encoder::new(file, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder.set_filter(png::Filter::NoFilter);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&raw).unwrap();
        drop(writer);
        fs::read(path).unwrap()
    }

    fn first_idat_extents(bytes: &[u8]) -> Option<(usize, usize)> {
        let mut i = 8usize;
        while i + 8 <= bytes.len() {
            let len =
                u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as usize;
            let ty = &bytes[i + 4..i + 8];
            if ty == b"IDAT" {
                return Some((i + 8, len));
            }
            i = i.checked_add(12 + len)?;
        }
        None
    }

    fn png_signature_ihdr_rgb8(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = Vec::from([137u8, 80, 78, 71, 13, 10, 26, 10]);
        bytes.extend_from_slice(&(13u32).to_be_bytes());
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes.extend_from_slice(&[8, 2, 0, 0, 0]);
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        bytes
    }

    fn jpeg_sof_segment(precision: u8, components: u8, complete_components: bool) -> Vec<u8> {
        let mut seg = vec![precision, 0, 2, 0, 2, components];
        let n = if complete_components {
            components as usize
        } else {
            (components as usize).saturating_sub(1)
        };
        for i in 0..n {
            seg.push(i as u8 + 1);
            seg.push(0x11);
            seg.push(0);
        }
        let seglen = (seg.len() + 2) as u16;
        let mut out = vec![0xFF, 0xD8, 0xFF, 0xC0];
        out.extend_from_slice(&seglen.to_be_bytes());
        out.extend_from_slice(&seg);
        out
    }
}
