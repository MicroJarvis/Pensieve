use super::{Error, Stage};
use crate::handoff::{Purpose, Wizard};
use pensieve_core::Cancellation;
use pensieve_io::{dataset::View, loopmap, media};
use pensieve_reconstruction::{Reconstruction, ScalePolicy, loopmap::Profile};
use pensieve_scene::camera::ClipPlanes;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    time::Duration,
};

/// Receives a private directory of ordered upright RGB PNGs. The caller
/// validates solver output and the immutable input binding before delivery.
pub trait Solver {
    fn name(&self) -> &'static str {
        "injected"
    }
    fn solve(&self, images: &Path, cancel: &Cancellation) -> Result<Vec<u8>, Error>;
}

pub struct LocalSolver;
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
        let mut command = if let Some(path) = std::env::var_os("PENSIEVE_LOOPMAP_SOLVER") {
            if !Path::new(&path).is_absolute() {
                return Err("PENSIEVE_LOOPMAP_SOLVER must be absolute".into());
            }
            Command::new(path)
        } else {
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
            cmd
        };
        command.current_dir(work.path()).arg(images).arg(&out);
        crate::external::monitor_solver(&mut command, cancel)
            .map_err(|e| format!("loopmap-local: {e:?}"))?;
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
    _job: tempfile::TempDir,
    pub model: Reconstruction,
    pub views: Vec<View>,
    pub digest: String,
}

fn photos(folder: &Path) -> Result<Vec<PathBuf>, Error> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(folder).map_err(|e| format!("{}: {e}", folder.display()))? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_file()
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
    if !(2..=64).contains(&paths.len()) {
        return Err("expected 2 to 64 PNG, JPEG or TIFF photos".into());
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
    fs::create_dir(images)?;
    let mut hashes = Vec::new();
    let mut size = None;
    for (i, path) in photos(folder)?.into_iter().enumerate() {
        cancel.check()?;
        let (mut image, orientation) =
            media::decode(&path).map_err(|e| format!("{}: {e:?}", path.display()))?;
        image.apply_orientation(orientation);
        let (w, h) = (image.width(), image.height());
        let side = |v: u32| ((v as f64 * 24. / w.max(h) as f64).round() as u32).max(1) * 16;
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
    Ok(hashes)
}

pub(super) fn prepare(
    folder: &Path,
    solver: &dyn Solver,
    cancel: &Cancellation,
    mut stage_changed: impl FnMut(Stage),
) -> Result<Dataset, Error> {
    let job = tempfile::tempdir()?;
    let root = job.path().canonicalize()?;
    let images = root.join("images");
    let hashes = stage(folder, &images, cancel)?;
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
    if inspection.views().len() != hashes.len()
        || inspection.views().iter().any(|view| {
            view.tracks.is_empty()
                || view
                    .tracks
                    .iter()
                    .any(|t| t.residual().is_none_or(|r| r > 12.))
        })
    {
        return Err("missing view or invalid reprojection".into());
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
    cancel.check()?;
    wizard
        .confirm(&revision)
        .map_err(|e| format!("confirmation: {e:?}"))?;
    let mut delivered = None;
    wizard
        .deliver(&revision, Some(Purpose::Training), |_, model| {
            delivered = Some(model.clone())
        })
        .map_err(|e| format!("delivery: {e:?}"))?;
    let model = delivered.ok_or("missing training handoff")?;
    let min_depth = model
        .manifest()
        .points
        .iter()
        .map(|p| p.xyz[2])
        .filter(|&z| z > 0.)
        .fold(f64::INFINITY, f64::min);
    let clip = ClipPlanes::new(min_depth * 0.25, min_depth * 1e5)?;
    let views = imported.views(clip).map_err(|e| format!("views: {e:?}"))?;
    Ok(Dataset {
        _job: job,
        model,
        views,
        digest: revision.digest().into(),
    })
}
