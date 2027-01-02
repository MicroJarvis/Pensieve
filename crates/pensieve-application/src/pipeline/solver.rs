use super::{Error, Stage};
use crate::handoff::{Purpose, Revision, Wizard};
use pensieve_core::Cancellation;
use pensieve_io::{dataset::View, loopmap, media};
use pensieve_reconstruction::{Reconstruction, ScalePolicy, loopmap::Profile};
use pensieve_scene::{DVec3, camera::ClipPlanes};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
    time::Duration,
};

pub const MIN_PHOTOS: usize = 3;
pub const MAX_PHOTOS: usize = 64;

fn inspection_summary(views: usize, registered_views: usize) -> crate::pipeline::InspectionSummary {
    let registration_rate = if views == 0 {
        0.
    } else {
        registered_views as f32 / views as f32
    };
    let warning = (registration_rate < 0.8).then(|| {
        format!(
            "注册率较低（{:.0}%），结果可能不稳定 / Low registration rate ({:.0}%), results may be unstable",
            registration_rate * 100.,
            registration_rate * 100.
        )
    });
    crate::pipeline::InspectionSummary {
        views,
        registered_views,
        registration_rate,
        warning,
    }
}

/// Receives a private directory of ordered upright RGB PNGs. The caller
/// validates solver output and the immutable input binding before delivery.
pub trait Solver {
    fn name(&self) -> &'static str {
        "injected"
    }
    fn solve(&self, images: &Path, cancel: &Cancellation) -> Result<Vec<u8>, Error>;
}

pub struct LocalSolver;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoopMapDevice {
    Auto,
    Mps,
    Cuda,
    Cpu,
}

impl LoopMapDevice {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Mps => "mps",
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
        }
    }
}

fn parse_loopmap_device(value: Option<&std::ffi::OsStr>) -> Result<LoopMapDevice, Error> {
    let Some(raw) = value else {
        return Ok(LoopMapDevice::Auto);
    };
    let text = raw
        .to_str()
        .ok_or("PENSIEVE_LOOPMAP_DEVICE must be valid UTF-8 (auto, mps, cuda, or cpu)")?;
    match text.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(LoopMapDevice::Auto),
        "mps" => Ok(LoopMapDevice::Mps),
        "cuda" => Ok(LoopMapDevice::Cuda),
        "cpu" => Ok(LoopMapDevice::Cpu),
        _ => Err(format!(
            "invalid PENSIEVE_LOOPMAP_DEVICE {text:?}: expected one of auto, mps, cuda, cpu"
        )
        .into()),
    }
}

/// Read-only admission and readiness check for the sole supported solver.
/// This function deliberately does not execute a solver and never selects a
/// fallback implementation.
pub fn loopmap_preflight() -> Result<(), String> {
    if let Some(path) = std::env::var_os("PENSIEVE_LOOPMAP_SOLVER") {
        let path = PathBuf::from(path);
        if !path.is_absolute() {
            return Err(
                "PENSIEVE_LOOPMAP_SOLVER 必须是绝对路径 / PENSIEVE_LOOPMAP_SOLVER must be an absolute path".into(),
            );
        }
        if !path.is_file() {
            return Err(format!(
                "LoopMap 求姿可执行文件不存在：{} / LoopMap solver executable is missing: {}",
                path.display(),
                path.display()
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if path
                .metadata()
                .map_or(true, |m| m.permissions().mode() & 0o111 == 0)
            {
                return Err(format!(
                    "LoopMap 求姿文件不可执行：{} / LoopMap solver is not executable: {}",
                    path.display(),
                    path.display()
                ));
            }
        }
        return Ok(());
    }

    let base = match std::env::var_os("PENSIEVE_LOOPMAP_HOME") {
        Some(path) if Path::new(&path).is_absolute() => PathBuf::from(path),
        Some(_) => {
            return Err(
                "PENSIEVE_LOOPMAP_HOME 必须是绝对路径 / PENSIEVE_LOOPMAP_HOME must be an absolute path".into(),
            )
        }
        None => std::env::home_dir()
            .filter(|home| home.is_absolute())
            .map(|home| home.join("Projects/loopmap-local"))
            .filter(|path| path.is_dir())
            .ok_or_else(|| "未找到 LoopMap 本地安装，请配置已准入路径 / No admitted LoopMap installation was found".to_owned())?,
    };
    let python = base.join(".venv/bin/python");
    let repo = base.join("repo/loopmap");
    let model = base.join("model.safetensors");
    if !python.is_file() || !repo.is_dir() || !model.is_file() {
        return Err(format!(
            "LoopMap 安装不完整：{} / LoopMap installation is incomplete: {}",
            base.display(),
            base.display()
        ));
    }
    Ok(())
}

impl Solver for LocalSolver {
    fn name(&self) -> &'static str {
        if std::env::var_os("PENSIEVE_LOOPMAP_SOLVER").is_some() {
            "injected"
        } else {
            "loopmap-local"
        }
    }
    #[cfg(unix)]
    fn solve(&self, images: &Path, cancel: &Cancellation) -> Result<Vec<u8>, Error> {
        use std::process::Command;
        let work = tempfile::tempdir()?;
        let out = work.path().join("samples.json");
        let (mut command, device_arg) = if let Some(path) =
            std::env::var_os("PENSIEVE_LOOPMAP_SOLVER")
        {
            if !Path::new(&path).is_absolute() {
                return Err("PENSIEVE_LOOPMAP_SOLVER must be absolute".into());
            }
            (Command::new(path), None)
        } else {
            let device =
                parse_loopmap_device(std::env::var_os("PENSIEVE_LOOPMAP_DEVICE").as_deref())?;
            let base = match std::env::var_os("PENSIEVE_LOOPMAP_HOME") {
                Some(path) if Path::new(&path).is_absolute() => PathBuf::from(path),
                Some(_) => return Err("PENSIEVE_LOOPMAP_HOME must be an absolute path".into()),
                None => std::env::home_dir()
                    .filter(|home| home.is_absolute())
                    .map(|home| home.join("Projects/loopmap-local"))
                    .filter(|path| path.is_dir())
                    .ok_or("No loopmap-local installation at ~/Projects/loopmap-local. Set PENSIEVE_LOOPMAP_HOME to an authorized installation or PENSIEVE_LOOPMAP_SOLVER to a trusted executable (absolute paths).")?,
            };
            let python = base.join(".venv/bin/python");
            if !python.is_file()
                || !base.join("model.safetensors").is_file()
                || !base.join("repo/loopmap").is_dir()
            {
                return Err(format!("loopmap-local at {} requires .venv/bin/python, repo/loopmap and model.safetensors. Check PENSIEVE_LOOPMAP_HOME.", base.display()).into());
            }
            let mut cmd = Command::new(python);
            cmd.args(["-I", "-B", "-c", include_str!("loopmap_local.py")])
                .arg(base);
            (cmd, Some(device))
        };
        command.current_dir(work.path()).arg(images).arg(&out);
        if let Some(device) = device_arg {
            command.arg(device.as_str());
        }
        crate::external::monitor_solver(&mut command, cancel).map_err(|(problem, stderr)| {
            if stderr.is_empty() {
                format!("loopmap-local: {problem:?}")
            } else {
                format!("loopmap-local: {problem:?}\n{stderr}")
            }
        })?;
        if !out.symlink_metadata()?.is_file() {
            return Err("expected regular solver output".into());
        }
        let mut bytes = Vec::new();
        fs::File::open(out)?
            .take(16 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)?;
        Ok(bytes)
    }
    #[cfg(not(unix))]
    fn solve(&self, _: &Path, _: &Cancellation) -> Result<Vec<u8>, Error> {
        Err("loopmap-local requires a Unix process supervisor".into())
    }
}

pub(super) struct Dataset {
    _job: Option<tempfile::TempDir>,
    pub model: Reconstruction,
    pub views: Vec<View>,
    pub digest: String,
    wizard: Option<Wizard>,
    revision: Option<Revision>,
    summary: crate::pipeline::InspectionSummary,
}

impl Dataset {
    pub fn from_colmap(model: Reconstruction, views: Vec<View>, digest: String) -> Self {
        let count = views.len();
        Self {
            _job: None,
            model,
            views,
            digest,
            wizard: None,
            revision: None,
            summary: inspection_summary(count, count),
        }
    }

    pub fn inspection_summary(&self) -> crate::pipeline::InspectionSummary {
        self.summary.clone()
    }

    pub fn confirm(mut self) -> Result<Self, Error> {
        let (Some(mut wizard), Some(revision)) = (self.wizard.take(), self.revision.take()) else {
            return Ok(self);
        };
        wizard
            .confirm(&revision)
            .map_err(|e| format!("confirmation: {e:?}"))?;
        let mut delivered = None;
        wizard
            .deliver(&revision, Some(Purpose::Training), |_, model| {
                delivered = Some(model.clone())
            })
            .map_err(|e| format!("delivery: {e:?}"))?;
        self.model = delivered.ok_or("missing training handoff")?;
        Ok(self)
    }
}

fn photos_with_symlinks(folder: &Path, follow_symlinks: bool) -> Result<Vec<PathBuf>, Error> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(folder).map_err(|e| format!("{}: {e}", folder.display()))? {
        let entry = entry?;
        let path = entry.path();
        let is_file = if follow_symlinks {
            fs::metadata(&path).is_ok_and(|meta| meta.is_file())
        } else {
            entry.file_type()?.is_file()
        };
        if is_file
            && path
                .extension()
                .and_then(|v| v.to_str())
                .is_some_and(|ext| {
                    matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "jpeg" | "jpg" | "png" | "tif" | "tiff"
                    )
                })
        {
            paths.push(path);
        }
    }
    if !(MIN_PHOTOS..=MAX_PHOTOS).contains(&paths.len()) {
        return Err(format!(
            "at least {MIN_PHOTOS} and at most {MAX_PHOTOS} valid PNG, JPEG or TIFF photos are required / 至少需要 {MIN_PHOTOS} 张且最多 {MAX_PHOTOS} 张有效 PNG、JPEG 或 TIFF 图片"
        ).into());
    }
    paths.sort();
    Ok(paths)
}

pub fn stage_photos(
    folder: &Path,
    images: &Path,
    cancel: &Cancellation,
) -> Result<Vec<[u8; 32]>, Error> {
    stage(folder, images, cancel)
}

fn stage(folder: &Path, images: &Path, cancel: &Cancellation) -> Result<Vec<[u8; 32]>, Error> {
    stage_with_options(folder, images, 384, false, cancel).map(|(hashes, _)| hashes)
}

fn stage_with_options(
    folder: &Path,
    images: &Path,
    long_side: u32,
    follow_symlinks: bool,
    cancel: &Cancellation,
) -> Result<(Vec<[u8; 32]>, [u32; 2]), Error> {
    cancel.check()?;
    fs::create_dir(images)?;
    let blocks = (long_side / 16).max(1) as f64;
    let mut hashes = Vec::new();
    let mut size = None;
    let mut source_hw = None;
    for (i, path) in photos_with_symlinks(folder, follow_symlinks)?
        .into_iter()
        .enumerate()
    {
        cancel.check()?;
        let (mut image, orientation) =
            media::decode(&path).map_err(|e| format!("{}: {e:?}", path.display()))?;
        image.apply_orientation(orientation);
        let (w, h) = (image.width(), image.height());
        source_hw.get_or_insert([h, w]);
        let side = |v: u32| ((v as f64 * blocks / w.max(h) as f64).round() as u32).max(1) * 16;
        let grid = (side(w), side(h));
        if size.replace(grid).is_some_and(|previous| previous != grid) {
            return Err("photos must share the same upright aspect ratio".into());
        }
        let out = images.join(format!("{i:03}.png"));
        image
            .resize_exact(grid.0, grid.1, image::imageops::FilterType::CatmullRom)
            .into_rgb8()
            .save(&out)?;
        hashes.push(Sha256::digest(fs::read(out)?).into());
    }
    Ok((hashes, source_hw.unwrap_or([0, 0])))
}

pub(super) fn prepare(
    folder: &Path,
    solver: &dyn Solver,
    cancel: &Cancellation,
    stage_changed: impl FnMut(Stage),
) -> Result<Dataset, Error> {
    prepare_with_options(folder, solver, 384, false, cancel, stage_changed).map(|(data, _)| data)
}

pub(super) fn prepare_benchmark_loopmap(
    folder: &Path,
    solver: &dyn Solver,
    long_side: u32,
    cancel: &Cancellation,
    stage_changed: impl FnMut(Stage),
) -> Result<(Dataset, [u32; 2]), Error> {
    prepare_with_options(folder, solver, long_side, true, cancel, stage_changed)
}

fn prepare_with_options(
    folder: &Path,
    solver: &dyn Solver,
    long_side: u32,
    follow_symlinks: bool,
    cancel: &Cancellation,
    mut stage_changed: impl FnMut(Stage),
) -> Result<(Dataset, [u32; 2]), Error> {
    let job = tempfile::tempdir()?;
    let root = job.path().canonicalize()?;
    let images = root.join("images");
    let (hashes, source_hw) =
        stage_with_options(folder, &images, long_side, follow_symlinks, cancel)?;
    stage_changed(Stage::Solving);
    cancel.check()?;
    let samples = solver.solve(&images, cancel)?;
    cancel.check()?;
    stage_changed(Stage::Inspecting);
    for (i, expected) in hashes.iter().enumerate() {
        let path = images.join(format!("{i:03}.png"));
        if !path.symlink_metadata()?.is_file()
            || Sha256::digest(fs::read(path)?).as_slice() != expected
        {
            return Err("solver modified a photo".into());
        }
    }
    let imported = loopmap::import(
        &samples,
        &root,
        ScalePolicy::AllowUnknown,
        Profile::LocalJob,
    )?;
    let mut wizard = Wizard::new(Duration::from_secs(120));
    wizard
        .inspect_job(&root, imported.model())
        .map_err(|e| format!("inspection: {e:?}"))?;
    let inspection = wizard.current().ok_or("inspection revoked")?;
    if inspection.views().len() != hashes.len() {
        return Err("missing view / 缺少视图".into());
    }
    let registered_views = inspection.registered_views();
    if registered_views < 2 {
        return Err(format!(
            "registration is too low: {registered_views}/{} valid views / 注册率过低：{registered_views}/{} 个有效视图",
            inspection.views().len(),
            inspection.views().len()
        )
        .into());
    }
    // Never seed colors from an unrelated solver capture. LocalJob uses
    // one-based dense image IDs and original pixel centers at index + 0.5.
    let manifest = inspection.model().manifest();
    for point in &manifest.points {
        let anchor = point.observations[0];
        let index = anchor.image_id.0 as usize - 1;
        let image = &manifest.images[index];
        let [x, y] = image.keypoints[anchor.keypoint_index as usize];
        let offset = (y as usize * image.original.width as usize + x as usize) * 3;
        if inspection.rgb(index).get(offset..offset + 3) != Some(&point.rgb[..]) {
            return Err("solver color differs from input photo".into());
        }
    }
    let revision = inspection.revision().clone();
    let summary = inspection_summary(inspection.views().len(), registered_views);
    cancel.check()?;
    let model = inspection.model().clone();
    let clip = camera_space_clip_planes(&model)?;
    let views = imported.views(clip).map_err(|e| format!("views: {e:?}"))?;
    Ok((
        Dataset {
            _job: Some(job),
            model,
            views,
            digest: revision.digest().into(),
            wizard: Some(wizard),
            revision: Some(revision),
            summary,
        },
        source_hw,
    ))
}

pub(super) fn camera_space_clip_planes(model: &Reconstruction) -> Result<ClipPlanes, Error> {
    let manifest = model.manifest();
    let mut transforms = BTreeMap::new();
    for frame in &manifest.frames {
        let pose = frame
            .world_to_camera
            .pose()
            .map_err(|e| format!("frame pose: {e:?}"))?;
        transforms.insert(frame.image_id, pose.world_to_camera());
    }
    let mut min_cam_depth = f64::INFINITY;
    let mut max_cam_depth = 0.0_f64;
    for point in &manifest.points {
        let world = DVec3::from_array(point.xyz);
        for obs in &point.observations {
            if let Some(transform) = transforms.get(&obs.image_id) {
                let z = transform.transform_point3(world).z;
                if z.is_finite() && z > 0.0 {
                    min_cam_depth = min_cam_depth.min(z);
                    max_cam_depth = max_cam_depth.max(z);
                }
            }
        }
    }
    if !min_cam_depth.is_finite() || max_cam_depth <= 0.0 {
        for transform in transforms.values() {
            for point in &manifest.points {
                let z = transform.transform_point3(DVec3::from_array(point.xyz)).z;
                if z.is_finite() && z > 0.0 {
                    min_cam_depth = min_cam_depth.min(z);
                    max_cam_depth = max_cam_depth.max(z);
                }
            }
        }
    }
    let (min_depth, max_depth) = if min_cam_depth.is_finite()
        && min_cam_depth > 0.0
        && max_cam_depth.is_finite()
        && max_cam_depth >= min_cam_depth
    {
        (min_cam_depth, max_cam_depth)
    } else {
        (1e-2, 100.0)
    };
    let near = if min_depth > 1e-3 {
        (min_depth * 0.25).max(1e-3)
    } else {
        (min_depth * 0.25).max(f64::from(f32::MIN_POSITIVE) * 1024.0)
    };
    let far = (max_depth * 10.0).max(near * 1000.0);
    Ok(ClipPlanes::new(near, far)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_photo(root: &Path, name: &str) {
        image::RgbImage::new(32, 24).save(root.join(name)).unwrap();
    }

    #[test]
    fn stage_rejects_fewer_than_three_valid_photos() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("staged");
        write_photo(root.path(), "a.png");
        write_photo(root.path(), "b.png");
        let error = stage_photos(root.path(), &output, &Cancellation::default()).unwrap_err();
        assert!(error.to_string().contains("at least 3"));
    }

    #[test]
    fn stage_accepts_three_valid_photos_and_preserves_deterministic_order() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("staged");
        for name in ["c.png", "a.png", "b.png"] {
            write_photo(root.path(), name);
        }
        let hashes = stage_photos(root.path(), &output, &Cancellation::default()).unwrap();
        assert_eq!(hashes.len(), 3);
        assert!(output.join("000.png").is_file());
        assert!(output.join("001.png").is_file());
        assert!(output.join("002.png").is_file());
    }

    #[test]
    fn cancelled_staging_does_not_create_an_output_directory() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("staged");
        for name in ["a.png", "b.png", "c.png"] {
            write_photo(root.path(), name);
        }
        let cancel = Cancellation::default();
        cancel.cancel();
        assert!(stage_photos(root.path(), &output, &cancel).is_err());
        assert!(!output.exists());
    }

    #[test]
    fn low_registration_has_a_bilingual_warning_and_full_registration_is_clear() {
        let low = inspection_summary(3, 2);
        assert!(low.warning.as_deref().is_some_and(|warning| {
            warning.contains("注册率较低") && warning.contains("Low registration rate")
        }));
        assert!(inspection_summary(3, 3).warning.is_none());
    }

    #[test]
    fn camera_space_clip_planes_passes_render_camera_for_360_turntable_spanning_world_z_zero() {
        use pensieve_brush::{CameraConversionError, RenderCamera};
        use serde_json::json;

        // 4 cameras arranged 360° around (0, 0, 2) at radius 2.0 looking inward.
        // Camera 0 is at world origin with identity camera_to_world (matching LoopMap's contract).
        let angles = [
            0.0_f64,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
            3.0 * std::f64::consts::FRAC_PI_2,
        ];
        let radius = 2.0_f64;
        let width = 384u32;
        let height = 256u32;
        let fx = 120.0_f64;
        let fy = 120.0_f64;
        let cx = 192.0_f64;
        let cy = 128.0_f64;

        let make_c2w = |theta: f64| -> [[f64; 4]; 4] {
            let (s, c) = theta.sin_cos();
            // Center C = (R sin(theta), 0, R - R cos(theta)) -> at theta=0, C=(0,0,0) and R=I.
            // Forward (+Z_cam) = (-sin(theta), 0, cos(theta)) -> points at (0, 0, R)
            // Down (+Y_cam) = (0, 1, 0)
            // Right (+X_cam) = (cos(theta), 0, sin(theta))
            [
                [c, 0.0, -s, radius * s],
                [0.0, 1.0, 0.0, 0.0],
                [s, 0.0, c, radius - radius * c],
                [0.0, 0.0, 0.0, 1.0],
            ]
        };
        let project = |c2w: &[[f64; 4]; 4], pt: [f64; 3]| -> ([f64; 2], f64) {
            let dx = pt[0] - c2w[0][3];
            let dy = pt[1] - c2w[1][3];
            let dz = pt[2] - c2w[2][3];
            // cam = R^T * (pt - C)
            let xc = c2w[0][0] * dx + c2w[1][0] * dy + c2w[2][0] * dz;
            let yc = c2w[0][1] * dx + c2w[1][1] * dy + c2w[2][1] * dz;
            let zc = c2w[0][2] * dx + c2w[1][2] * dy + c2w[2][2] * dz;
            ([xc / zc * fx + cx, yc / zc * fy + cy], zc)
        };

        struct TurntableSolver {
            payload: Vec<u8>,
        }
        impl Solver for TurntableSolver {
            fn solve(&self, _: &Path, _: &Cancellation) -> Result<Vec<u8>, Error> {
                Ok(self.payload.clone())
            }
        }

        let photos_dir = tempfile::tempdir().unwrap();
        for name in ["0.png", "1.png", "2.png", "3.png"] {
            image::RgbImage::new(width, height)
                .save(photos_dir.path().join(name))
                .unwrap();
        }
        let c2ws: Vec<_> = angles.iter().map(|&a| make_c2w(a)).collect();
        let views: Vec<_> = c2ws
            .iter()
            .enumerate()
            .map(|(i, pose)| {
                json!({
                    "name": format!("{i:03}.png"),
                    "size": [width, height],
                    "camera_to_world": pose,
                    "intrinsics": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
                })
            })
            .collect();

        let unproject = |c2w: &[[f64; 4]; 4], px: [u32; 2], zc: f64| -> [f64; 3] {
            let xc = (f64::from(px[0]) - cx) * zc / fx;
            let yc = (f64::from(px[1]) - cy) * zc / fy;
            [
                c2w[0][0] * xc + c2w[0][1] * yc + c2w[0][2] * zc + c2w[0][3],
                c2w[1][0] * xc + c2w[1][1] * yc + c2w[1][2] * zc + c2w[1][3],
                c2w[2][0] * xc + c2w[2][1] * yc + c2w[2][2] * zc + c2w[2][3],
            ]
        };
        // Points near (0,0,2) are seen by all 4 views; additional points at world Z <= 0 and
        // world Z = 1e-4 are seen by cameras 1, 2, 3 with positive camera-space depth (~2..4.4).
        let mut tracks = Vec::new();
        let mut used = std::collections::BTreeSet::new();
        let mut push_track = |a: usize, b: usize, pt: [f64; 3]| {
            let (p0, z0) = project(&c2ws[a], pt);
            let (p1, z1) = project(&c2ws[b], pt);
            if z0 <= 1.0 || z1 <= 1.0 {
                return;
            }
            if p0[0] < 1.0
                || p0[1] < 1.0
                || p1[0] < 1.0
                || p1[1] < 1.0
                || p0[0] >= f64::from(width - 1)
                || p0[1] >= f64::from(height - 1)
                || p1[0] >= f64::from(width - 1)
                || p1[1] >= f64::from(height - 1)
            {
                return;
            }
            let px0 = [p0[0].round() as u32, p0[1].round() as u32];
            let px1 = [p1[0].round() as u32, p1[1].round() as u32];
            if !used.insert((a, px0[0], px0[1])) || !used.insert((b, px1[0], px1[1])) {
                return;
            }
            let xyz0 = unproject(&c2ws[a], px0, z0);
            let xyz1 = unproject(&c2ws[b], px1, z1);
            tracks.push(json!([
                {"view": a, "pixel": px0, "xyz": xyz0, "rgb": [0, 0, 0]},
                {"view": b, "pixel": px1, "xyz": xyz1, "rgb": [0, 0, 0]}
            ]));
        };

        for zi in 0..4 {
            for xi in 0..6 {
                let wx = -0.5 + 0.2 * f64::from(xi);
                let wy = -0.3 + 0.2 * f64::from(zi);
                let wz = 1.6 + 0.25 * f64::from(zi);
                let pt = [wx, wy, wz];
                for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
                    push_track(a, b, pt);
                }
            }
        }
        // Points crossing world Z <= 0 and world Z = 1e-4 anchored in camera 2 (facing -Z),
        // so unprojecting at z0 = 4.0 - wz yields exact world Z = wz.
        for (yi, &wz) in [-0.4_f64, -0.1, 0.0, 1e-4].iter().enumerate() {
            for xi in 0..5 {
                let wx = -0.4 + 0.2 * f64::from(xi);
                let wy = -0.3 + 0.2 * (yi as f64);
                let pt = [wx, wy, wz];
                push_track(2, 1, pt);
                push_track(2, 3, pt);
            }
        }
        assert!(tracks.len() >= 32);
        let payload = serde_json::to_vec(&json!({
            "grid": [width, height],
            "views": views,
            "tracks": tracks
        }))
        .unwrap();

        let dataset = prepare(
            photos_dir.path(),
            &TurntableSolver { payload },
            &Cancellation::default(),
            |_| {},
        )
        .unwrap();
        assert_eq!(dataset.views.len(), 4);
        assert!(
            dataset
                .model
                .manifest()
                .points
                .iter()
                .any(|p| p.xyz[2] <= 0.0)
        );
        assert!(
            dataset
                .model
                .manifest()
                .points
                .iter()
                .any(|p| (p.xyz[2] - 1e-4).abs() < 1e-9)
        );

        // Verify the regression: the old world-Z clip plane (min_z = 1e-4) fails with ViewPrecisionLoss
        // on non-identity turntable cameras.
        let legacy_clip = ClipPlanes::new(1e-4 * 0.25, 1e-4 * 1e5).unwrap();
        let mut legacy_cam = dataset.views[2].camera();
        legacy_cam.clip = legacy_clip;
        assert_eq!(
            RenderCamera::try_from(legacy_cam).err(),
            Some(CameraConversionError::ViewPrecisionLoss)
        );

        // With camera-space depth clip planes, every generated view passes RenderCamera::try_from.
        for view in &dataset.views {
            assert!(
                RenderCamera::try_from(view.camera()).is_ok(),
                "view {:?} failed RenderCamera::try_from with clip {:?}",
                view.id(),
                view.camera().clip
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn loopmap_local_skips_stationary_zero_baseline_frames_and_rejects_all_static() {
        use std::process::Command;

        let script = include_str!("loopmap_local.py");
        let check = Command::new("python3")
            .args(["-B", "-c", "import numpy, PIL"])
            .status();
        if !check.is_ok_and(|s| s.success()) {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let script_path = dir.path().join("loopmap_local.py");
        fs::write(&script_path, script).unwrap();
        let images_dir = dir.path().join("images");
        fs::create_dir(&images_dir).unwrap();
        for i in 0..4 {
            image::RgbImage::new(64, 48)
                .save(images_dir.join(format!("{i:03}.png")))
                .unwrap();
        }
        let driver = r#"
import importlib.util, json, sys
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("loopmap_local", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

images_dir = Path(sys.argv[2])
paths = sorted(images_dir.glob("*.png"))
w, h = 64, 48
fx, fy, cx, cy = 50.0, 50.0, 32.0, 24.0
K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

def build_arrays(xs):
    n = len(xs)
    poses = np.repeat(np.eye(4, dtype=np.float64)[None], n, axis=0)
    for i, x0 in enumerate(xs):
        poses[i, 0, 3] = x0
    ks = np.repeat(K[None], n, axis=0)
    ys, xs_grid = np.mgrid[0:h, 0:w]
    z = 8.0
    points = np.zeros((n, h, w, 3), dtype=np.float64)
    for i, x0 in enumerate(xs):
        points[i, :, :, 0] = x0 + (xs_grid - cx) * z / fx
        points[i, :, :, 1] = (ys - cy) * z / fy
        points[i, :, :, 2] = z
    return {"camera_to_world": poses, "intrinsics": ks, "points": points}

out_dir = Path(sys.argv[3])
for name, xs in [("leading_static", [0.0, 0.0, 0.5, 1.0]), ("trailing_static", [0.0, 0.5, 1.0, 1.0])]:
    res = mod.samples(paths, build_arrays(xs), w, h)
    (out_dir / f"{name}.json").write_text(json.dumps(res))

try:
    mod.samples(paths, build_arrays([0.0, 0.0, 0.0, 0.0]), w, h)
except ValueError as exc:
    assert "near-zero baseline" in str(exc), str(exc)
else:
    raise AssertionError("expected ValueError for all-stationary frames")
"#;
        let output = Command::new("python3")
            .args(["-B", "-c", driver])
            .arg(&script_path)
            .arg(&images_dir)
            .arg(dir.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "python check failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        for case in ["leading_static.json", "trailing_static.json"] {
            let bytes = fs::read(dir.path().join(case)).unwrap();
            let imported = loopmap::import(
                &bytes,
                dir.path(),
                ScalePolicy::AllowUnknown,
                Profile::LocalJob,
            )
            .unwrap_or_else(|e| panic!("{case} failed Rust LoopMap import: {e}"));
            assert_eq!(imported.model().manifest().images.len(), 4);
        }
    }

    #[test]
    fn parse_loopmap_device_accepts_default_overrides_and_rejects_invalid() {
        use std::ffi::OsStr;

        assert_eq!(parse_loopmap_device(None).unwrap(), LoopMapDevice::Auto);
        assert_eq!(LoopMapDevice::Auto.as_str(), "auto");

        for (raw, expected, label) in [
            ("auto", LoopMapDevice::Auto, "auto"),
            ("  AUTO\t", LoopMapDevice::Auto, "auto"),
            ("mps", LoopMapDevice::Mps, "mps"),
            ("MPS", LoopMapDevice::Mps, "mps"),
            ("cuda", LoopMapDevice::Cuda, "cuda"),
            ("cpu", LoopMapDevice::Cpu, "cpu"),
            (" Cpu ", LoopMapDevice::Cpu, "cpu"),
        ] {
            let parsed = parse_loopmap_device(Some(OsStr::new(raw))).unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.as_str(), label);
        }

        for bad in ["", "   ", "metal", "gpu", "mlx", "mps:0"] {
            let err = parse_loopmap_device(Some(OsStr::new(bad))).unwrap_err();
            assert!(
                err.to_string().contains("PENSIEVE_LOOPMAP_DEVICE"),
                "unexpected error for {bad:?}: {err}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn loopmap_local_device_priority_cache_cleanup_and_cli_compatibility() {
        use std::process::Command;

        let script = include_str!("loopmap_local.py");
        let check = Command::new("python3")
            .args(["-B", "-c", "import numpy, PIL"])
            .status();
        if !check.is_ok_and(|s| s.success()) {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let script_path = dir.path().join("loopmap_local.py");
        fs::write(&script_path, script).unwrap();
        let images_dir = dir.path().join("images");
        fs::create_dir(&images_dir).unwrap();
        for i in 0..3 {
            image::RgbImage::new(64, 48)
                .save(images_dir.join(format!("{i:03}.png")))
                .unwrap();
        }

        let driver = r#"
import importlib.util, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

spec = importlib.util.spec_from_file_location("loopmap_local", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def fake_torch(mps_ok, cuda_ok):
    calls = []
    mps_ns = SimpleNamespace(
        synchronize=lambda: calls.append("mps.sync"),
        empty_cache=lambda: calls.append("mps.empty"),
    )
    cuda_ns = SimpleNamespace(
        is_available=lambda: cuda_ok,
        synchronize=lambda: calls.append("cuda.sync"),
        empty_cache=lambda: calls.append("cuda.empty"),
    )
    backends_ns = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps_ok))
    return SimpleNamespace(backends=backends_ns, mps=mps_ns, cuda=cuda_ns, calls=calls)

# 1. Auto resolution priority: mps -> cuda -> cpu
t_both = fake_torch(True, True)
t_cuda = fake_torch(False, True)
t_none = fake_torch(False, False)
assert mod.resolve_device("auto", torch_module=t_both) == "mps"
assert mod.resolve_device("auto", torch_module=t_cuda) == "cuda"
assert mod.resolve_device("auto", torch_module=t_none) == "cpu"
assert mod.resolve_device("auto", torch_module=None) == "cpu"

# 2. Explicit overrides & availability checks
assert mod.resolve_device("mps", torch_module=t_both) == "mps"
assert mod.resolve_device("cuda", torch_module=t_both) == "cuda"
assert mod.resolve_device("cpu", torch_module=t_both) == "cpu"
assert mod.resolve_device("CPU", torch_module=t_none) == "cpu"
for req, tm in [("mps", t_none), ("cuda", t_none)]:
    try:
        mod.resolve_device(req, torch_module=tm)
    except RuntimeError:
        pass
    else:
        raise AssertionError(f"expected RuntimeError for unavailable {req}")

# 3. Invalid value guard
for bad in ["", "metal", "mlx", "tpu", 123]:
    try:
        mod.resolve_device(bad, torch_module=t_both)
    except ValueError:
        pass
    else:
        raise AssertionError(f"expected ValueError for {bad!r}")

# 4. Environment fallback when requested=None
os.environ["PENSIEVE_LOOPMAP_DEVICE"] = "cpu"
assert mod.resolve_device(None, torch_module=t_both) == "cpu"
os.environ["PENSIEVE_LOOPMAP_DEVICE"] = "auto"
assert mod.resolve_device(None, torch_module=t_both) == "mps"
os.environ.pop("PENSIEVE_LOOPMAP_DEVICE", None)

# 5. Inference options per device
assert mod.inference_options("cpu") == {"accelerate": "off", "memory_efficient": "off"}
assert mod.inference_options("mps") == {"accelerate": "auto", "memory_efficient": "auto"}
assert mod.inference_options("cuda") == {"accelerate": "auto", "memory_efficient": "auto"}

# 6. Cache cleanup invokes synchronize + empty_cache cleanly
mod.release_device_cache("mps", torch_module=t_both)
assert t_both.calls == ["mps.sync", "mps.empty"], t_both.calls
mod.release_device_cache("cuda", torch_module=t_cuda)
assert t_cuda.calls == ["cuda.sync", "cuda.empty"], t_cuda.calls
mod.release_device_cache("cpu", torch_module=t_none)
assert t_none.calls == []

# 7. Depth guard in samples() when optional depth key is present
images_dir = Path(sys.argv[2])
paths = sorted(images_dir.glob("*.png"))
w, h = 64, 48
fx, fy, cx, cy = 50.0, 50.0, 32.0, 24.0
K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
poses = np.repeat(np.eye(4, dtype=np.float64)[None], 3, axis=0)
poses[:, 0, 3] = [0.0, 0.5, 1.0]
ks = np.repeat(K[None], 3, axis=0)
ys, xs_grid = np.mgrid[0:h, 0:w]
z = 8.0
points = np.zeros((3, h, w, 3), dtype=np.float64)
for i, x0 in enumerate([0.0, 0.5, 1.0]):
    points[i, :, :, 0] = x0 + (xs_grid - cx) * z / fx
    points[i, :, :, 1] = (ys - cy) * z / fy
    points[i, :, :, 2] = z
good_depth = np.full((3, h, w), z, dtype=np.float32)
res = mod.samples(paths, {"camera_to_world": poses, "intrinsics": ks, "points": points, "depth": good_depth}, w, h)
assert len(res["tracks"]) >= 32
for bad_val in [0.0, -1.0, float("nan"), float("inf")]:
    bad_depth = good_depth.copy()
    bad_depth[0, 0, 0] = bad_val
    try:
        mod.samples(paths, {"camera_to_world": poses, "intrinsics": ks, "points": points, "depth": bad_depth}, w, h)
    except ValueError as exc:
        assert "depth" in str(exc)
    else:
        raise AssertionError(f"expected ValueError for bad depth {bad_val}")

# 8. CLI argument compatibility (both 3-arg legacy and 4-arg explicit device)
work = Path(sys.argv[3])
base = work / "stub_base"
pkg = base / "repo" / "loopmap"
pkg.mkdir(parents=True)
(base / "model.safetensors").write_bytes(b"")
(pkg / "__init__.py").write_text("")
recorded = work / "recorded.jsonl"
(pkg / "inference.py").write_text(f"""
import json, os
from types import SimpleNamespace
import numpy as np

def load_images(paths, *, long_side, resize_policy):
    assert len(paths) == 3 and long_side == 64 and resize_policy == "strict"
    return paths

class LoopMapper:
    @classmethod
    def from_checkpoint(cls, path, *, device, accelerate, memory_efficient):
        with open({str(recorded)!r}, "a") as fh:
            fh.write(json.dumps({{
                "device": device,
                "accelerate": accelerate,
                "memory_efficient": memory_efficient,
                "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
                "hf_offline": os.environ.get("HF_HUB_OFFLINE"),
                "tf_offline": os.environ.get("TRANSFORMERS_OFFLINE"),
            }}) + "\\n")
        return cls()

    def loop(self, paths, *, max_steps, adaptive_stopping):
        assert max_steps == 8 and adaptive_stopping is False
        w, h = 64, 48
        fx, fy, cx, cy = 50.0, 50.0, 32.0, 24.0
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        poses = np.repeat(np.eye(4, dtype=np.float64)[None], 3, axis=0)
        poses[:, 0, 3] = [0.0, 0.5, 1.0]
        ks = np.repeat(K[None], 3, axis=0)
        ys, xs_grid = np.mgrid[0:h, 0:w]
        z = 8.0
        points = np.zeros((3, h, w, 3), dtype=np.float64)
        for i, x0 in enumerate([0.0, 0.5, 1.0]):
            points[i, :, :, 0] = x0 + (xs_grid - cx) * z / fx
            points[i, :, :, 1] = (ys - cy) * z / fy
            points[i, :, :, 2] = z
        depth = np.full((3, h, w), z, dtype=np.float32)
        return SimpleNamespace(primary=SimpleNamespace(to_numpy=lambda: {{
            "camera_to_world": poses, "intrinsics": ks, "points": points, "depth": depth
        }}))
""")

out3 = work / "out3.json"
out4 = work / "out4.json"
os.environ["PENSIEVE_LOOPMAP_DEVICE"] = "cpu"
mod._cli([str(base), str(images_dir), str(out3)])
os.environ.pop("PENSIEVE_LOOPMAP_DEVICE", None)
mod._cli([str(base), str(images_dir), str(out4), "cpu"])

entries = [json.loads(line) for line in recorded.read_text().splitlines()]
assert len(entries) == 2
for entry in entries:
    assert entry == {
        "device": "cpu",
        "accelerate": "off",
        "memory_efficient": "off",
        "mps_fallback": "1",
        "hf_offline": "1",
        "tf_offline": "1",
    }, entry
assert out3.is_file() and out4.is_file()

try:
    mod._cli([str(base), str(images_dir)])
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError for 2 args")
"#;

        let output = Command::new("python3")
            .args(["-B", "-c", driver])
            .arg(&script_path)
            .arg(&images_dir)
            .arg(dir.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "python check failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
