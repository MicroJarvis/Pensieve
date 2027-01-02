//! Lazy views over a validated, project-authored reconstruction. The caller
//! owns the trusted, immutable fixture root for the lifetime of every view.
use crate::media::{self, Failure, MediaError};
use image::DynamicImage;
use pensieve_reconstruction::{ImageId, Raster, Reconstruction, Source};
use pensieve_scene::camera::{Camera, ClipPlanes};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Debug, PartialEq, Eq)]
pub enum ViewError {
    UnsupportedSource,
    InvalidPath(PathBuf),
    AliasedRaster(PathBuf),
}

/// Contains only metadata. Raster bytes are read on demand, in stored axes.
#[derive(Debug)]
pub struct View {
    id: ImageId,
    camera: Camera,
    original: PathBuf,
    mask: Option<PathBuf>,
}

/// Only the synthetic fixture convention is supported. The label filters
/// sources, it does not establish ownership or grant permission to use data.
pub fn synthetic_views(
    model: &Reconstruction,
    root: &Path,
    clip: ClipPlanes,
) -> Result<Vec<View>, ViewError> {
    let m = model.manifest();
    if !matches!(&m.source, Source::External(name) if name == "pensieve-synthetic") {
        return Err(ViewError::UnsupportedSource);
    }
    views(model, root, clip)
}

/// Views over a validated COLMAP reconstruction staged by the caller.
/// Preserves the provenance guard on [`synthetic_views`] while enabling
/// read-only offline evaluation and benchmark harnesses on COLMAP datasets.
pub fn colmap_views(
    model: &Reconstruction,
    root: &Path,
    clip: ClipPlanes,
) -> Result<Vec<View>, ViewError> {
    if !matches!(model.manifest().source, Source::Colmap) {
        return Err(ViewError::UnsupportedSource);
    }
    views(model, root, clip)
}

// Entry points enforce their respective provenance and usage restrictions.
pub(crate) fn views(
    model: &Reconstruction,
    root: &Path,
    clip: ClipPlanes,
) -> Result<Vec<View>, ViewError> {
    let m = model.manifest();
    let root = root
        .canonicalize()
        .map_err(|_| ViewError::InvalidPath(root.into()))?;
    let mut files = BTreeSet::new();
    let mut resolve = |raster: &Raster| {
        let invalid = || ViewError::InvalidPath(raster.path.clone().into());
        let file = root
            .join(&raster.path)
            .canonicalize()
            .map_err(|_| invalid())?;
        if !file.starts_with(&root) || !file.is_file() {
            return Err(invalid());
        }
        // Distinct IDs must not smuggle a held-out image into another view.
        #[cfg(unix)]
        let key = {
            use std::os::unix::fs::MetadataExt;
            let meta = file.metadata().map_err(|_| invalid())?;
            (meta.dev(), meta.ino())
        };
        #[cfg(not(unix))]
        let key = file.clone();
        if !files.insert(key) {
            return Err(ViewError::AliasedRaster(file));
        }
        Ok(file)
    };
    // Reconstruction guarantees total, unique mappings and valid camera math.
    let cameras: BTreeMap<_, _> = m.cameras.iter().map(|c| (c.id, &c.calibration)).collect();
    let frames: BTreeMap<_, _> = m.frames.iter().map(|f| (f.image_id, f)).collect();
    m.images
        .iter()
        .map(|image| {
            let frame = frames[&image.id];
            Ok(View {
                id: image.id,
                camera: Camera {
                    intrinsics: cameras[&frame.camera_id]
                        .intrinsics()
                        .expect("validated calibration"),
                    pose: frame.world_to_camera.pose().expect("validated pose"),
                    clip,
                },
                original: resolve(&image.original)?,
                mask: image.mask.as_ref().map(&mut resolve).transpose()?,
            })
        })
        .collect()
}

impl View {
    pub fn id(&self) -> ImageId {
        self.id
    }

    pub fn camera(&self) -> Camera {
        self.camera
    }

    pub fn masked(&self) -> bool {
        self.mask.is_some()
    }

    /// L8 mask values replace source alpha without modifying RGB. Without a
    /// mask preserve native alpha for transparent compositing by the adapter.
    pub fn decode(&self) -> Result<DynamicImage, MediaError> {
        let error = |path: &Path, failure| MediaError {
            media_path: self.original.clone(),
            source_frame: None,
            file: Some(path.into()),
            failure,
        };
        let read = |path: &Path| {
            media::decode(path)
                .map(|(img, _)| img)
                .map_err(|e| error(path, e))
        };
        let image = read(&self.original)?;
        let expected = self.camera.intrinsics.size().to_array();
        let actual = [image.width(), image.height()];
        if actual != expected {
            return Err(error(
                &self.original,
                Failure::CameraSize { expected, actual },
            ));
        }
        let Some(path) = &self.mask else {
            return Ok(image);
        };
        let DynamicImage::ImageLuma8(mask) = read(path)? else {
            return Err(error(path, Failure::MaskFormat));
        };
        let actual = [mask.width(), mask.height()];
        if actual != expected {
            return Err(error(path, Failure::MaskSize { expected, actual }));
        }
        let mut rgba = image.into_rgba8();
        for (pixel, weight) in rgba.pixels_mut().zip(mask.pixels()) {
            pixel[3] = weight[0];
        }
        Ok(rgba.into())
    }
}
