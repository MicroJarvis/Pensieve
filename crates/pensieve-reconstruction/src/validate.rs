use std::collections::{BTreeMap, BTreeSet};
use std::io::ErrorKind;
use std::path::{Component, Path};

use pensieve_scene::camera::CameraError;

use crate::admission::{self, Action, Denial};
use crate::{
    CameraId, ImageId, Manifest, Raster, ScaleError, ScalePolicy, Source, VERSION, WorldFrame,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Code {
    Admission(Denial),
    Json {
        line: usize,
        column: usize,
        message: String,
    },
    UnsupportedVersion(u32),
    UnsupportedWorldFrame,
    EmptySource,
    Scale(ScaleError),
    NoImages,
    DuplicateId,
    InvalidPath,
    MissingFile,
    UnreadableFile,
    InvalidRaster,
    FileSizeMismatch,
    MaskSizeMismatch,
    CameraSizeMismatch,
    Camera(CameraError),
    MissingImage(ImageId),
    MissingCamera(CameraId),
    DuplicateFrame,
    UnmappedImage,
    UnusedCamera,
    InvalidKeypoint,
    InvalidPosition,
    InvalidError,
    EmptyTrack,
    KeypointOutOfBounds,
    DuplicateObservation,
    PointLinkMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    /// Zero-based manifest field path, or "$" with JSON line and column.
    pub field: String,
    pub code: Code,
}

impl Diagnostic {
    pub(crate) fn new(field: impl Into<String>, code: Code) -> Self {
        Self {
            field: field.into(),
            code,
        }
    }

    pub(crate) fn json(error: serde_json::Error) -> Self {
        Self::new(
            "$",
            Code::Json {
                line: error.line(),
                column: error.column(),
                message: error.to_string(),
            },
        )
    }
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {:?}", self.field, self.code)
    }
}

impl std::error::Error for Diagnostic {}

impl Raster {
    fn check_size(
        &self,
        width: u32,
        height: u32,
        field: &str,
        code: Code,
    ) -> Result<(), Diagnostic> {
        if self.width != width {
            return Err(Diagnostic::new(format!("{field}.width"), code));
        }
        if self.height != height {
            return Err(Diagnostic::new(format!("{field}.height"), code));
        }
        Ok(())
    }

    fn check_file(&self, root: &Path, field: &str) -> Result<(), Diagnostic> {
        let at_path = |code| Diagnostic::new(format!("{field}.path"), code);
        let path = Path::new(&self.path);
        if self.path.trim().is_empty()
            || path
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err(at_path(Code::InvalidPath));
        }
        let file = root.join(path).canonicalize().map_err(|e| {
            at_path(match e.kind() {
                ErrorKind::NotFound => Code::MissingFile,
                _ => Code::UnreadableFile,
            })
        })?;
        if !file.starts_with(root) || !file.is_file() {
            return Err(at_path(Code::InvalidPath));
        }
        // Check in-process use separately from any external invocation.
        admission::authorize(admission::Component::Image, Action::Format)
            .map_err(|d| at_path(Code::Admission(d)))?;
        let reader = image::ImageReader::open(file)
            .and_then(|r| r.with_guessed_format())
            .map_err(|_| at_path(Code::UnreadableFile))?;
        let codec = match reader.format() {
            Some(image::ImageFormat::Png) => admission::Component::Png,
            Some(image::ImageFormat::Jpeg) => admission::Component::ZuneJpeg,
            Some(image::ImageFormat::Tiff) => admission::Component::Tiff,
            _ => return Err(at_path(Code::InvalidRaster)),
        };
        admission::authorize(codec, Action::Format).map_err(|d| at_path(Code::Admission(d)))?;
        // Inspect the stored raster before any EXIF orientation or resizing.
        let (width, height) = reader
            .into_dimensions()
            .map_err(|_| at_path(Code::InvalidRaster))?;
        self.check_size(width, height, field, Code::FileSizeMismatch)
    }
}

impl Manifest {
    pub fn validate(&self, root: &Path, policy: ScalePolicy) -> Result<(), Diagnostic> {
        self.validate_graph(policy)?;
        let root = root
            .canonicalize()
            .map_err(|_| Diagnostic::new("root", Code::UnreadableFile))?;
        for (i, image) in self.images.iter().enumerate() {
            image
                .original
                .check_file(&root, &format!("images[{i}].original"))?;
            if let Some(mask) = &image.mask {
                mask.check_file(&root, &format!("images[{i}].mask"))?;
            }
        }
        Ok(())
    }

    /// Check in-memory geometry independently of external file availability.
    pub(crate) fn validate_graph(&self, policy: ScalePolicy) -> Result<(), Diagnostic> {
        if self.version != VERSION {
            return Err(Diagnostic::new(
                "version",
                Code::UnsupportedVersion(self.version),
            ));
        }
        if self.world_frame != WorldFrame::RightHandedXRightYDownZForward {
            return Err(Diagnostic::new("world_frame", Code::UnsupportedWorldFrame));
        }
        if matches!(&self.source, Source::External(name) if name.trim().is_empty()) {
            return Err(Diagnostic::new("source", Code::EmptySource));
        }
        if self.source_version.trim().is_empty() {
            return Err(Diagnostic::new("source_version", Code::EmptySource));
        }
        match (self.scale.meters_per_unit(), policy) {
            (Ok(_), _) | (Err(ScaleError::Unknown), ScalePolicy::AllowUnknown) => {}
            (Err(reason), _) => return Err(Diagnostic::new("scale", Code::Scale(reason))),
        }
        if self.images.is_empty() {
            return Err(Diagnostic::new("images", Code::NoImages));
        }
        let mut images = BTreeMap::new();
        for (i, image) in self.images.iter().enumerate() {
            if images.insert(image.id, i).is_some() {
                return Err(Diagnostic::new(
                    format!("images[{i}].id"),
                    Code::DuplicateId,
                ));
            }
            if let Some(mask) = &image.mask {
                mask.check_size(
                    image.original.width,
                    image.original.height,
                    &format!("images[{i}].mask"),
                    Code::MaskSizeMismatch,
                )?;
            }
        }
        self.check_frames(&images)?;
        self.check_points(&images)?;

        Ok(())
    }

    fn check_frames(&self, images: &BTreeMap<ImageId, usize>) -> Result<(), Diagnostic> {
        let mut cameras = BTreeMap::new();
        for (i, camera) in self.cameras.iter().enumerate() {
            let intrinsics = camera.calibration.intrinsics().map_err(|e| {
                Diagnostic::new(format!("cameras[{i}].calibration"), Code::Camera(e))
            })?;
            if cameras.insert(camera.id, intrinsics).is_some() {
                return Err(Diagnostic::new(
                    format!("cameras[{i}].id"),
                    Code::DuplicateId,
                ));
            }
        }
        let mut mapped = BTreeSet::new();
        let mut used = BTreeSet::new();
        for (i, frame) in self.frames.iter().enumerate() {
            let j = *images.get(&frame.image_id).ok_or_else(|| {
                Diagnostic::new(
                    format!("frames[{i}].image_id"),
                    Code::MissingImage(frame.image_id),
                )
            })?;
            let camera = cameras.get(&frame.camera_id).ok_or_else(|| {
                Diagnostic::new(
                    format!("frames[{i}].camera_id"),
                    Code::MissingCamera(frame.camera_id),
                )
            })?;
            if !mapped.insert(frame.image_id) {
                return Err(Diagnostic::new(
                    format!("frames[{i}].image_id"),
                    Code::DuplicateFrame,
                ));
            }
            used.insert(frame.camera_id);
            frame.world_to_camera.pose().map_err(|e| {
                Diagnostic::new(format!("frames[{i}].world_to_camera"), Code::Camera(e))
            })?;
            let image = &self.images[j];
            let size = camera.size();
            image.original.check_size(
                size.x,
                size.y,
                &format!("images[{j}].original"),
                Code::CameraSizeMismatch,
            )?;
            for (k, &pixel) in image.keypoints.iter().enumerate() {
                if !camera.contains(pixel.into()) {
                    return Err(Diagnostic::new(
                        format!("images[{j}].keypoints[{k}]"),
                        Code::InvalidKeypoint,
                    ));
                }
            }
        }
        if let Some(i) = self
            .images
            .iter()
            .position(|image| !mapped.contains(&image.id))
        {
            return Err(Diagnostic::new(
                format!("images[{i}].id"),
                Code::UnmappedImage,
            ));
        }
        if let Some(i) = self
            .cameras
            .iter()
            .position(|camera| !used.contains(&camera.id))
        {
            return Err(Diagnostic::new(
                format!("cameras[{i}].id"),
                Code::UnusedCamera,
            ));
        }
        Ok(())
    }

    fn check_points(&self, images: &BTreeMap<ImageId, usize>) -> Result<(), Diagnostic> {
        let mut ids = BTreeSet::new();
        let mut observed = BTreeSet::new();
        for (i, point) in self.points.iter().enumerate() {
            if !ids.insert(point.id) {
                return Err(Diagnostic::new(
                    format!("points[{i}].id"),
                    Code::DuplicateId,
                ));
            }
            if !point.xyz.into_iter().all(f64::is_finite) {
                return Err(Diagnostic::new(
                    format!("points[{i}].xyz"),
                    Code::InvalidPosition,
                ));
            }
            if !point.error_px.is_finite() || point.error_px < 0.0 {
                return Err(Diagnostic::new(
                    format!("points[{i}].error_px"),
                    Code::InvalidError,
                ));
            }
            if point.observations.is_empty() {
                return Err(Diagnostic::new(
                    format!("points[{i}].observations"),
                    Code::EmptyTrack,
                ));
            }
            let mut track = BTreeSet::new();
            for (k, obs) in point.observations.iter().enumerate() {
                let field = || format!("points[{i}].observations[{k}]");
                let j = *images.get(&obs.image_id).ok_or_else(|| {
                    Diagnostic::new(
                        format!("{}.image_id", field()),
                        Code::MissingImage(obs.image_id),
                    )
                })?;
                if obs.keypoint_index as usize >= self.images[j].keypoints.len() {
                    return Err(Diagnostic::new(
                        format!("{}.keypoint_index", field()),
                        Code::KeypointOutOfBounds,
                    ));
                }
                // One keypoint belongs to at most one point. Each track visits
                // a given image at most once, even at different keypoints.
                if !track.insert(obs.image_id)
                    || !observed.insert((obs.image_id, obs.keypoint_index))
                {
                    return Err(Diagnostic::new(field(), Code::DuplicateObservation));
                }
            }
        }
        Ok(())
    }
}
