//! Production COLMAP load pipeline (P3-F03). No scene center/normalize (P3-F05).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use spirula_core::{CancelToken, ErrorCode, camera_outlier_keep_mask};

use super::bake::bake_and_fit_cancelable;
use super::binary::{
    read_cameras_binary_with_mem, read_images_binary_with_mem, read_points3d_binary_with_mem,
};
use super::budget::{
    MAX_LOAD_MEMORY_BYTES, ParseCancel, ParseMem, err, err_path, try_reserve_elems,
};
use super::config::ColmapLoadConfig;
use super::pose::colmap_to_c2w;
use super::probe::{
    colmap_model_fmt, find_colmap_recon_cancelable, preferred_table_path, probe_dataset_cancelable,
};
use super::split::compute_splits;
use super::text::{
    read_cameras_text_with_mem, read_images_text_with_mem, read_points3d_text_with_mem,
};
use super::types::{
    BakedIntrinsics, ColmapCamera, ColmapFileFmt, ColmapImage, ColmapObservation, ColmapPoint3D,
    ColmapPoints3D, DatasetFormat, DatasetLoadSummary, DatasetProbe, LoadedFrame, ParsedDataset,
    SplitIndices,
};
use crate::camera_resolution::{CameraResolutionState, fit_camera_to_probed_size};
use crate::image_probe::probe_image_size_streaming;
use crate::ply::read_colmap_seed_ply_mem;

fn bake_cameras(
    cameras: &BTreeMap<i32, ColmapCamera>,
    checkpoint: &mut ParseCancel<'_>,
    mut bake: impl FnMut(&ColmapCamera) -> Result<BakedIntrinsics, spirula_core::DomainError>,
) -> Result<BTreeMap<i32, BakedIntrinsics>, spirula_core::DomainError> {
    let mut baked = BTreeMap::new();
    for (&id, camera) in cameras {
        checkpoint.poll_now()?;
        baked.insert(id, bake(camera)?);
        checkpoint.poll_now()?;
    }
    Ok(baked)
}

fn read_cameras(
    recon: &Path,
    fmt: ColmapFileFmt,
    cancel: Option<&CancelToken>,
    mem: &mut ParseMem,
) -> Result<BTreeMap<i32, ColmapCamera>, spirula_core::DomainError> {
    let path = preferred_table_path(recon, "cameras", fmt)
        .ok_or_else(|| err(ErrorCode::NotFound, "cameras", "cameras.bin/txt missing"))?;
    match fmt {
        ColmapFileFmt::Bin => read_cameras_binary_with_mem(&path, cancel, mem),
        ColmapFileFmt::Text => read_cameras_text_with_mem(&path, cancel, mem),
        ColmapFileFmt::None => Err(err(ErrorCode::NotFound, "cameras", "cameras missing")),
    }
}

fn read_images(
    recon: &Path,
    fmt: ColmapFileFmt,
    cancel: Option<&CancelToken>,
    mem: &mut ParseMem,
) -> Result<BTreeMap<i32, ColmapImage>, spirula_core::DomainError> {
    let path = preferred_table_path(recon, "images", fmt)
        .ok_or_else(|| err(ErrorCode::NotFound, "images", "images.bin/txt missing"))?;
    match fmt {
        ColmapFileFmt::Bin => read_images_binary_with_mem(&path, cancel, mem),
        ColmapFileFmt::Text => read_images_text_with_mem(&path, cancel, mem),
        ColmapFileFmt::None => Err(err(ErrorCode::NotFound, "images", "images missing")),
    }
}

fn read_points(
    recon: &Path,
    fmt: ColmapFileFmt,
    cancel: Option<&CancelToken>,
    mem: &mut ParseMem,
) -> Result<ColmapPoints3D, spirula_core::DomainError> {
    match preferred_table_path(recon, "points3D", fmt) {
        None => Ok(ColmapPoints3D::default()),
        Some(path) => match fmt {
            ColmapFileFmt::Bin => read_points3d_binary_with_mem(&path, cancel, mem),
            ColmapFileFmt::Text => read_points3d_text_with_mem(&path, cancel, mem),
            ColmapFileFmt::None => Ok(ColmapPoints3D::default()),
        },
    }
}

fn read_explicit_seed(
    dataset_dir: &Path,
    path: &Path,
    cancel: Option<&CancelToken>,
    mem: &mut ParseMem,
) -> Result<ColmapPoints3D, spirula_core::DomainError> {
    let resolved = if path.is_absolute() {
        Cow::Borrowed(path)
    } else {
        let capacity = dataset_dir
            .as_os_str()
            .len()
            .saturating_add(path.as_os_str().len())
            .saturating_add(1);
        mem.charge_str_bytes(capacity, "seed_pointcloud")?;
        let mut resolved = PathBuf::new();
        resolved.try_reserve_exact(capacity).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "seed_pointcloud",
                "seed PLY path reservation failed",
            )
        })?;
        if resolved.capacity() != capacity {
            return Err(err(
                ErrorCode::AllocationFailed,
                "seed_pointcloud",
                "seed PLY path capacity differs from the admitted size",
            ));
        }
        resolved.push(dataset_dir);
        resolved.push(path);
        Cow::Owned(resolved)
    };
    let metadata = std::fs::metadata(&resolved).map_err(|source| {
        let code = match source.kind() {
            std::io::ErrorKind::NotFound => ErrorCode::NotFound,
            std::io::ErrorKind::PermissionDenied => ErrorCode::PermissionDenied,
            _ => ErrorCode::ReadFailed,
        };
        err_path(code, &resolved.to_string_lossy(), source.to_string())
    })?;
    if !metadata.is_file() {
        return Err(err_path(
            ErrorCode::UnsupportedFormat,
            &resolved.to_string_lossy(),
            "seed PLY must be a regular file",
        ));
    }
    let points = read_colmap_seed_ply_mem(&resolved, cancel, mem)?;
    if points.num() == 0 {
        return Err(err_path(
            ErrorCode::MalformedRecord,
            &resolved.to_string_lossy(),
            "seed PLY has no points",
        ));
    }
    Ok(points)
}

/// Read one table against the shared load budget, then replace the reader's
/// transient file+record charges with the retained load-wide ledger formula so
/// previous tables remain charged while the current raw file overlaps.
fn read_table_then_retain<T>(
    mem: &mut ParseMem,
    read: impl FnOnce(&mut ParseMem) -> Result<T, spirula_core::DomainError>,
    retain: impl FnOnce(&mut ParseMem, &T) -> Result<(), spirula_core::DomainError>,
) -> Result<T, spirula_core::DomainError> {
    let before = mem.used();
    let value = read(mem)?;
    let added = mem.used().saturating_sub(before);
    mem.release(added);
    retain(mem, &value)?;
    Ok(value)
}

fn path_sort_key(path: &Path) -> String {
    // Match C++ `path.generic_string()` — forward slashes.
    path.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

struct FrameBuild {
    im: ColmapImage,
    path: PathBuf,
    sort_key: String,
}

fn filter_outlier_frames(
    builds: &mut Vec<FrameBuild>,
    threshold: f32,
    mem: &mut ParseMem,
    cp: &mut ParseCancel<'_>,
) -> Result<(), spirula_core::DomainError> {
    let live_before = mem.used();
    let len = builds.len();
    let mut positions = Vec::new();
    let mut scratch = Vec::new();
    let mut keep = Vec::new();
    try_reserve_elems(&mut positions, len.max(8), mem, "outlier_positions")?;
    try_reserve_elems(&mut scratch, len.max(8), mem, "outlier_distances")?;
    try_reserve_elems(&mut keep, len.max(8), mem, "outlier_mask")?;
    for build in builds.iter() {
        cp.tick(1)?;
        let pose = colmap_to_c2w(build.im.qvec, build.im.tvec)?;
        positions.push([pose[3], pose[7], pose[11]]);
    }
    scratch.resize(len, 0.0);
    keep.resize(len, false);
    camera_outlier_keep_mask(&positions, threshold, &mut scratch, &mut keep, || {
        cp.poll_now()
    })?;
    let mut keep = keep.into_iter();
    builds.retain(|_| keep.next().unwrap());
    drop(keep);
    drop(scratch);
    drop(positions);
    mem.release(mem.used() - live_before);
    cp.poll_now()
}

/// Charge retained camera table using inspectable String/Vec capacities (not
/// `.len()`), so text `prepare_vec_push` spare backing stays on the load ledger
/// before the next table overlaps.
fn charge_cameras(
    mem: &mut ParseMem,
    cameras: &BTreeMap<i32, ColmapCamera>,
) -> Result<(), spirula_core::DomainError> {
    mem.charge_btree_entries::<(i32, ColmapCamera)>(cameras.len(), "cameras")?;
    for cam in cameras.values() {
        mem.charge_str_bytes(cam.model.capacity(), "cameras")?;
        mem.charge_elems::<f64>(cam.params.capacity(), "cameras")?;
    }
    Ok(())
}

/// Charge retained image table using inspectable name/observation capacities.
fn charge_images(
    mem: &mut ParseMem,
    images: &BTreeMap<i32, ColmapImage>,
) -> Result<(), spirula_core::DomainError> {
    mem.charge_btree_entries::<(i32, ColmapImage)>(images.len(), "images")?;
    for im in images.values() {
        mem.charge_str_bytes(im.name.capacity(), "images")?;
        mem.charge_elems::<ColmapObservation>(im.observations.capacity(), "observations")?;
    }
    Ok(())
}

/// Charge retained points + tracks using Vec capacities.
fn charge_points(
    mem: &mut ParseMem,
    points: &ColmapPoints3D,
) -> Result<(), spirula_core::DomainError> {
    mem.charge_elems::<ColmapPoint3D>(points.points.capacity(), "points3D")?;
    for pt in &points.points {
        mem.charge_elems::<super::types::ColmapTrackElem>(pt.track.capacity(), "track")?;
    }
    Ok(())
}

/// Reject names that could escape `image_dir` via `Path::join` (absolute / `..` /
/// root / prefix). Relative `Normal` and `.` components only.
pub(crate) fn validate_image_name(name: &str) -> Result<(), spirula_core::DomainError> {
    let name_path = Path::new(name);
    if name.is_empty() || name_path.as_os_str().is_empty() {
        return Err(err(
            ErrorCode::InvalidArgument,
            "name",
            "illegal empty image path",
        ));
    }
    if name_path.is_absolute() {
        return Err(err(
            ErrorCode::InvalidArgument,
            "name",
            format!("illegal absolute image path `{name}`"),
        ));
    }
    for component in name_path.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "name",
                    format!("illegal image path `{name}`"),
                ));
            }
        }
    }
    Ok(())
}

/// Load a COLMAP dataset. Points optional.
pub fn load_colmap_dataset(
    dataset_dir: &Path,
    cfg: &ColmapLoadConfig,
    cancel: Option<&CancelToken>,
) -> Result<ParsedDataset, spirula_core::DomainError> {
    load_colmap_dataset_budgeted(dataset_dir, cfg, cancel, MAX_LOAD_MEMORY_BYTES)
}

/// Same as [`load_colmap_dataset`] with an explicit cumulative live-structure
/// budget (bytes). Used by tests to inject small-budget cross-table / emit OOM.
pub fn load_colmap_dataset_budgeted(
    dataset_dir: &Path,
    cfg: &ColmapLoadConfig,
    cancel: Option<&CancelToken>,
    memory_budget_bytes: u64,
) -> Result<ParsedDataset, spirula_core::DomainError> {
    let mut cp = ParseCancel::new(cancel);
    let mut mem = ParseMem::with_cap(memory_budget_bytes);
    cp.poll_now()?;
    if cfg.outlier_threshold.is_nan() || cfg.outlier_threshold <= 0.0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "outlier_threshold",
            "outlier_threshold must be positive or +Infinity",
        ));
    }

    let recon_hint = cfg.recon_dir.as_deref();
    let (recon_dir, _, _) = find_colmap_recon_cancelable(dataset_dir, recon_hint, cancel)?;
    // Prefer live fmt from the chosen recon (bin preferred per file).
    let fmt = colmap_model_fmt(&recon_dir);
    if !fmt.has_recon() {
        return Err(err(
            ErrorCode::NotFound,
            "recon_dir",
            "COLMAP cameras/images missing",
        ));
    }

    cp.poll_now()?;
    let cameras = read_table_then_retain(
        &mut mem,
        |m| read_cameras(&recon_dir, fmt.cameras, cancel, m),
        charge_cameras,
    )?;
    cp.poll_now()?;
    let images = read_table_then_retain(
        &mut mem,
        |m| read_images(&recon_dir, fmt.images, cancel, m),
        charge_images,
    )?;
    cp.poll_now()?;
    let points = read_table_then_retain(
        &mut mem,
        |mem| match cfg.seed_pointcloud.as_str() {
            "" | "sparse" => read_points(&recon_dir, fmt.points3d, cancel, mem),
            seed => read_explicit_seed(dataset_dir, Path::new(seed), cancel, mem),
        },
        charge_points,
    )?;
    cp.poll_now()?;

    // Bake once per camera id. Cancelable fit polls azimuth/candidate steps;
    // dense mid-`fit_model` LM remains non-preemptible. Poll around each cam.
    mem.charge_btree_entries::<(i32, BakedIntrinsics)>(cameras.len(), "baked")?;
    let baked = bake_cameras(&cameras, &mut cp, |camera| {
        bake_and_fit_cancelable(camera, cancel)
    })?;

    // Association set for track checks (before consuming `images`).
    mem.charge_btree_entries::<i32>(images.len(), "image_ids")?;
    let image_ids: BTreeSet<i32> = images.keys().copied().collect();

    // Verify point tracks reference known image ids when present.
    for (pi, pt) in points.points.iter().enumerate() {
        cp.tick(1)?;
        for (ti, t) in pt.track.iter().enumerate() {
            cp.tick(1)?;
            if !image_ids.contains(&t.image_id) {
                return Err(err(
                    ErrorCode::MalformedRecord,
                    "track",
                    format!(
                        "point {pi} track[{ti}] references missing image_id {}",
                        t.image_id
                    ),
                ));
            }
        }
        for (k, v) in pt.xyz.iter().enumerate() {
            if !v.is_finite() {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "xyz",
                    format!("point {} xyz[{k}] is nonfinite", pt.point3d_id),
                ));
            }
        }
    }

    // Consume images into builds (move observations — no full clone).
    let image_dir = dataset_dir.join(&cfg.image_dir);
    let mut missing = Vec::new();
    let n_images = images.len();
    let mut builds = Vec::new();
    try_reserve_elems(&mut builds, n_images, &mut mem, "builds")?;
    for (_, im) in images {
        cp.tick(1)?;
        validate_image_name(&im.name)?;
        let mut path = image_dir.join(&im.name);
        if !path.is_file() {
            let alt = dataset_dir.join(&im.name);
            if alt.is_file() {
                path = alt;
            }
        }
        if cfg.require_image_files && !path.is_file() {
            missing.push(path.display().to_string());
            continue;
        }
        let sort_key = path_sort_key(&path);
        mem.charge_str_bytes(sort_key.len(), "sort_key")?;
        mem.charge_str_bytes(path.as_os_str().len(), "path")?;
        builds.push(FrameBuild { im, path, sort_key });
    }
    if builds.is_empty() {
        if !missing.is_empty() {
            return Err(err_path(
                ErrorCode::NotFound,
                &missing[0],
                format!(
                    "all images missing (first: {}); check --image-dir",
                    missing[0]
                ),
            ));
        }
        return Err(err(
            ErrorCode::MalformedRecord,
            "images",
            "reconstruction has no images",
        ));
    }
    builds.sort_by(|a, b| a.sort_key.cmp(&b.sort_key));

    // Association: every kept frame must reference a known camera.
    for b in &builds {
        if !cameras.contains_key(&b.im.camera_id) {
            return Err(err(
                ErrorCode::MalformedRecord,
                "camera_id",
                format!(
                    "image {} references missing camera id {}",
                    b.im.name, b.im.camera_id
                ),
            ));
        }
    }

    if cfg.outlier_threshold.is_finite() {
        filter_outlier_frames(&mut builds, cfg.outlier_threshold, &mut mem, &mut cp)?;
    }

    let mut names = Vec::new();
    try_reserve_elems(&mut names, builds.len(), &mut mem, "names")?;
    for b in &builds {
        cp.tick(1)?;
        let s = b.path.display().to_string();
        mem.charge_str_bytes(s.len(), "names")?;
        names.push(s);
    }
    let split_cfg = cfg.split_config();
    // Indices in the emitted-frame domain; validation applied once inside.
    let plan = compute_splits(&names, &split_cfg)?;
    mem.charge_elems::<usize>(plan.emit.len(), "split_emit")?;
    mem.charge_elems::<usize>(plan.train.len(), "split_train")?;
    mem.charge_elems::<usize>(plan.eval.len(), "split_eval")?;
    mem.charge_elems::<usize>(plan.validation.len(), "split_validation")?;

    // Empty eval split is legal (caller skips eval); empty train already erred.
    // Move observations / name / path out of builds for emitted frames only.
    let mut frames = Vec::new();
    try_reserve_elems(&mut frames, plan.emit.len(), &mut mem, "frames")?;
    for &i in &plan.emit {
        cp.tick(1)?;
        let b = &mut builds[i];
        let cam = &cameras[&b.im.camera_id];
        let bi = &baked[&b.im.camera_id];
        let c2w = colmap_to_c2w(b.im.qvec, b.im.tvec)?;
        let mut width = u32::try_from(cam.width).map_err(|_| {
            err(
                ErrorCode::ValueOutOfRange,
                "width",
                format!("width {} exceeds u32", cam.width),
            )
        })?;
        let mut height = u32::try_from(cam.height).map_err(|_| {
            err(
                ErrorCode::ValueOutOfRange,
                "height",
                format!("height {} exceeds u32", cam.height),
            )
        })?;
        let name = std::mem::take(&mut b.im.name);
        let path = std::mem::take(&mut b.path);
        let observations = std::mem::take(&mut b.im.observations);
        let mut redistort = bi.source.clone();
        let mut state = CameraResolutionState {
            width: f64::from(width),
            height: f64::from(height),
            fx: f64::from(bi.fx),
            fy: f64::from(bi.fy),
            cx: f64::from(bi.cx),
            cy: f64::from(bi.cy),
        };
        if cfg.fit_to_image && path.is_file() {
            let used_before = mem.used();
            let remaining = mem.remaining();
            let mut peak_scratch = 0usize;
            let probe = probe_image_size_streaming(&path, remaining, cancel, |need| {
                if need > peak_scratch {
                    let add = (need - peak_scratch) as u64;
                    mem.charge(add, "image_probe")?;
                    peak_scratch = need;
                }
                Ok(())
            });
            let released = mem.used().saturating_sub(used_before);
            mem.release(released);
            let (probed_width, probed_height) = probe?;
            fit_camera_to_probed_size(
                &mut state,
                probed_width,
                probed_height,
                Some(&mut redistort),
            )?;
            width = state.width.round() as u32;
            height = state.height.round() as u32;
        }
        frames.push(LoadedFrame {
            image_id: b.im.image_id,
            camera_id: b.im.camera_id,
            name,
            path,
            c2w,
            width,
            height,
            intrins: [
                state.fx as f32,
                state.fy as f32,
                state.cx as f32,
                state.cy as f32,
            ],
            model: bi.model,
            distortion: bi.distortion,
            dist_coeffs: bi.dist,
            redistort,
            observations,
        });
    }

    let split = SplitIndices {
        train: plan.train,
        eval: plan.eval,
        validation: plan.validation,
    };

    let summary = DatasetLoadSummary {
        path: dataset_dir.display().to_string(),
        format: DatasetFormat::Colmap.as_str().to_owned(),
        recon_dir: recon_dir.display().to_string(),
        num_cameras: cameras.len() as u64,
        num_images: frames.len() as u64,
        num_points: points.num() as u64,
        num_train: split.train.len() as u64,
        num_eval: split.eval.len() as u64,
        num_validation: split.validation.len() as u64,
    };

    cp.poll_now()?;
    let _ = mem;
    Ok(ParsedDataset {
        dataset_dir: dataset_dir.to_path_buf(),
        recon_dir,
        format: DatasetFormat::Colmap,
        cameras,
        frames,
        points,
        split,
        summary,
        center_mode: String::new(),
        center: [0.0; 3],
        center_json: [0.0; 3],
        raw_to_file: [0.0; 16],
        train_frame_scale: 0.0,
        train_to_normalized: [0.0; 16],
        normalized_rotation: [0.0; 9],
    }
    .with_identity_scene())
}

/// Unified entry: explicit `cfg.format` or auto-detect (NS > COLMAP > Metashape).
pub fn load_dataset(
    dataset_dir: &Path,
    cfg: &ColmapLoadConfig,
    cancel: Option<&CancelToken>,
) -> Result<ParsedDataset, spirula_core::DomainError> {
    load_dataset_budgeted(dataset_dir, cfg, cancel, MAX_LOAD_MEMORY_BYTES)
}

/// Same as [`load_dataset`] with an explicit cumulative memory budget.
pub fn load_dataset_budgeted(
    dataset_dir: &Path,
    cfg: &ColmapLoadConfig,
    cancel: Option<&CancelToken>,
    memory_budget_bytes: u64,
) -> Result<ParsedDataset, spirula_core::DomainError> {
    let fmt_hint = cfg
        .format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let format = if let Some(name) = fmt_hint {
        match name {
            "colmap" => DatasetFormat::Colmap,
            "nerfstudio" => DatasetFormat::Nerfstudio,
            "metashape" => DatasetFormat::Metashape,
            other => {
                return Err(err(
                    ErrorCode::UnsupportedFormat,
                    "format",
                    format!(
                        "unsupported data format: '{other}' (expected colmap, nerfstudio or metashape)"
                    ),
                ));
            }
        }
    } else {
        match probe_dataset_cancelable(dataset_dir, cfg.recon_dir.as_deref(), cancel)? {
            DatasetProbe::Available { format, .. } => format,
            DatasetProbe::Unavailable { format, reason } => {
                return Err(err(
                    ErrorCode::UnimplementedOption,
                    "format",
                    format!("{reason} ({})", format.as_str()),
                )
                .with_context(spirula_core::ContextKey::Format, format.as_str())
                .expect("format"));
            }
            DatasetProbe::NotADataset { hint } => {
                return Err(err(
                    ErrorCode::UnsupportedFormat,
                    "dataset",
                    format!("not a supported dataset: {hint}"),
                ));
            }
        }
    };

    if format != DatasetFormat::Colmap && !cfg.seed_pointcloud.is_empty() {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "seed_pointcloud",
            "seed_pointcloud is supported only for COLMAP input",
        ));
    }
    if cfg.outlier_threshold != f32::INFINITY
        && (format != DatasetFormat::Colmap
            || (cfg.apply_scene && cfg.eval_mode != "all" && cfg.split != "all"))
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "outlier_threshold",
            "outlier_threshold requires COLMAP and all retained frames for scene normalization",
        ));
    }

    let mut ds = match format {
        DatasetFormat::Colmap => {
            load_colmap_dataset_budgeted(dataset_dir, cfg, cancel, memory_budget_bytes)?
        }
        DatasetFormat::Nerfstudio => crate::nerfstudio::load_nerfstudio_dataset_budgeted(
            dataset_dir,
            cfg,
            cancel,
            memory_budget_bytes,
        )?,
        DatasetFormat::Metashape => crate::metashape::load_metashape_dataset_budgeted(
            dataset_dir,
            cfg,
            cancel,
            memory_budget_bytes,
        )?,
    };

    if cfg.apply_scene {
        let mut apply_cfg = crate::scene_apply::SceneApplyConfig {
            center_mode: cfg.scene_center.clone(),
            center_auto_threshold: cfg.scene_center_threshold,
            center: cfg.scene_center_explicit,
            applied_transform: crate::scene_apply::AppliedTransform::identity(),
            compute_normalize: true,
        };
        if matches!(format, DatasetFormat::Nerfstudio | DatasetFormat::Metashape) {
            let transforms = dataset_dir.join("transforms.json");
            if transforms.is_file()
                && let Ok(bytes) = std::fs::read(&transforms)
                && let Ok(meta) = serde_json::from_slice::<serde_json::Value>(&bytes)
                && let Some(at) = meta.get("applied_transform")
            {
                apply_cfg.applied_transform =
                    crate::scene_apply::AppliedTransform::from_json_value(at)?;
            }
        }
        let _ = crate::scene_apply::apply_scene_to_dataset(&mut ds, &apply_cfg)?;
    }
    Ok(ds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::ErrorCode;
    use std::fs;

    use crate::temp_harness::TempHarness;

    #[test]
    fn bake_stops_after_cancel_during_first_camera() {
        let cameras = [1, 2].map(|camera_id| {
            (
                camera_id,
                ColmapCamera {
                    camera_id,
                    model: "PINHOLE".into(),
                    width: 64,
                    height: 48,
                    params: vec![50.0, 50.0, 32.0, 24.0],
                },
            )
        });
        let cancel = CancelToken::new();
        let mut checkpoint = ParseCancel::new(Some(&cancel));
        let mut baked = Vec::new();
        let err = bake_cameras(&BTreeMap::from(cameras), &mut checkpoint, |camera| {
            let result = bake_and_fit_cancelable(camera, Some(&cancel))?;
            baked.push(camera.camera_id);
            assert!(cancel.request(spirula_core::CancelReason::User));
            Ok(result)
        })
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Canceled);
        assert_eq!(baked, [1]);
    }

    #[test]
    fn rejects_parent_absolute_and_root_names() {
        assert!(validate_image_name("ok/rel.png").is_ok());
        assert!(validate_image_name("./ok.png").is_ok());
        assert_eq!(
            validate_image_name("../secret.png").unwrap_err().code(),
            ErrorCode::InvalidArgument
        );
        assert_eq!(
            validate_image_name("/abs/secret.png").unwrap_err().code(),
            ErrorCode::InvalidArgument
        );
        assert_eq!(
            validate_image_name("/").unwrap_err().code(),
            ErrorCode::InvalidArgument
        );
    }

    fn write_min_recon(dir: &Path, n_cams: usize, n_images: usize, model: &str, params: &str) {
        fs::create_dir_all(dir).unwrap();
        let mut cams = String::new();
        for i in 1..=n_cams {
            cams.push_str(&format!("{i} {model} 64 48 {params}\n"));
        }
        fs::write(dir.join("cameras.txt"), cams).unwrap();
        let mut imgs = String::new();
        for i in 1..=n_images {
            let cam = ((i - 1) % n_cams) + 1;
            imgs.push_str(&format!("{i} 1 0 0 0 0 0 0 {cam} frame_{i:04}.png\n\n"));
        }
        fs::write(dir.join("images.txt"), imgs).unwrap();
    }

    #[test]
    fn colmap_outlier_scratch_is_budgeted_and_released() {
        use spirula_core::ContextKey;

        let mut builds: Vec<_> = (0..8)
            .map(|index| FrameBuild {
                im: ColmapImage {
                    image_id: 1,
                    camera_id: 1,
                    qvec: [1.0, 0.0, 0.0, 0.0],
                    tvec: [if index == 7 { 100.0 } else { 0.0 }, 0.0, 0.0],
                    name: String::new(),
                    observations: Vec::new(),
                },
                path: PathBuf::new(),
                sort_key: String::new(),
            })
            .collect();
        let exact_bytes = 8 * (size_of::<[f64; 3]>() + size_of::<f64>() + size_of::<bool>()) as u64;
        let error = filter_outlier_frames(
            &mut builds,
            2.0,
            &mut ParseMem::with_cap(exact_bytes - 1),
            &mut ParseCancel::new(None),
        )
        .unwrap_err();
        assert_eq!(error.context_value(ContextKey::Field), Some("outlier_mask"));
        assert_eq!(builds.len(), 8);
        let mut mem = ParseMem::with_cap(exact_bytes);
        filter_outlier_frames(&mut builds, 2.0, &mut mem, &mut ParseCancel::new(None)).unwrap();
        assert_eq!(builds.len(), 8);
        assert_eq!(mem.used(), 0);
    }

    #[test]
    fn small_budget_rejects_cross_table_accumulation() {
        let h = TempHarness::new().unwrap();
        let ds = h.path().join("ds");
        write_min_recon(&ds, 4, 1, "PINHOLE", "100 100 32 24");
        // Enough for cameras charge, too small once images join the live set.
        let err = load_colmap_dataset_budgeted(
            &ds,
            &ColmapLoadConfig {
                require_image_files: false,
                ..Default::default()
            },
            None,
            256,
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn small_budget_rejects_emit_phase() {
        let h = TempHarness::new().unwrap();
        let ds = h.path().join("ds");
        // Many frames so names/frames/split vectors dominate after tables fit.
        write_min_recon(&ds, 1, 32, "PINHOLE", "100 100 32 24");
        let ok = load_colmap_dataset(
            &ds,
            &ColmapLoadConfig {
                require_image_files: false,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(ok.frames.len(), 32);
        assert_eq!(ok.split.train.len(), 32);

        // Cap sits above table+build charges but below names/frames/splits.
        let err = load_colmap_dataset_budgeted(
            &ds,
            &ColmapLoadConfig {
                require_image_files: false,
                ..Default::default()
            },
            None,
            12_000,
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn default_budget_loads_minimal_recon() {
        let h = TempHarness::new().unwrap();
        let ds = h.path().join("ds");
        write_min_recon(&ds, 1, 1, "PINHOLE", "100 100 32 24");
        let loaded = load_colmap_dataset(
            &ds,
            &ColmapLoadConfig {
                require_image_files: false,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(loaded.frames.len(), 1);
        assert_eq!(loaded.split.train, vec![0]);
    }
}
