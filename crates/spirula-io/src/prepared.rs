//! Read-only prepared dataset identity for the training boundary (S02.1).

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::sync::Arc;

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};

use crate::ParsedDataset;
use crate::image_orient::MAX_ENCODED_BYTES;

pub const PREPARED_DATASET_SCHEMA: &str = "spirula.prepared_dataset.v1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedDatasetIdentity {
    pub schema: String,
    pub format: String,
    pub frame_count: u64,
    pub train_count: u64,
    pub eval_count: u64,
    pub validation_count: u64,
    pub digest: String,
}

#[derive(Clone, Debug)]
pub(crate) struct FrameContent {
    pub encoded_len: u64,
    hash: [u8; 32],
}

/// Parsed scene plus an immutable content identity. The absolute dataset
/// directory is deliberately excluded from the digest; relocating an
/// unchanged dataset preserves identity while changing a camera, split,
/// transform, point, or referenced image changes it.
#[derive(Clone, Debug)]
pub struct PreparedDataset {
    dataset: Arc<ParsedDataset>,
    identity: PreparedDatasetIdentity,
    images: Arc<Vec<FrameContent>>,
}

impl PreparedDataset {
    pub fn prepare(dataset: ParsedDataset, cancel: &CancelToken) -> Result<Self, DomainError> {
        cancel.check()?;
        let (digest, images) = digest_dataset(&dataset, cancel)?;
        cancel.check()?;
        let identity = PreparedDatasetIdentity {
            schema: PREPARED_DATASET_SCHEMA.into(),
            format: dataset.format.as_str().into(),
            frame_count: dataset.frames.len() as u64,
            train_count: dataset.split.train.len() as u64,
            eval_count: dataset.split.eval.len() as u64,
            validation_count: dataset.split.validation.len() as u64,
            digest,
        };
        Ok(Self {
            dataset: Arc::new(dataset),
            identity,
            images: Arc::new(images),
        })
    }

    pub fn dataset(&self) -> &ParsedDataset {
        &self.dataset
    }

    pub fn identity(&self) -> &PreparedDatasetIdentity {
        &self.identity
    }

    /// Retained per-frame content records; parsed scene storage is separate.
    pub fn image_identity_bytes(&self) -> u64 {
        (self.images.capacity() * size_of::<FrameContent>()) as u64
    }

    pub(crate) fn into_parts(self) -> (Arc<ParsedDataset>, Arc<Vec<FrameContent>>) {
        (self.dataset, self.images)
    }

    pub fn into_dataset(self) -> Result<ParsedDataset, DomainError> {
        Arc::try_unwrap(self.dataset).map_err(|_| {
            DomainError::try_new(
                ErrorCode::InvalidArgument,
                "prepared dataset still has shared readers",
            )
            .expect("message")
        })
    }
}

fn image_error(code: ErrorCode, path: &std::path::Path, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("message")
        .with_context(ContextKey::Path, path.display().to_string())
        .expect("path")
}

/// Metadata is taken from the opened handle. At most that many bytes are read
/// plus one growth-detection byte; cancellation is checked every 64 KiB.
fn scan_image(
    path: &std::path::Path,
    expected: Option<&FrameContent>,
    cancel: &CancelToken,
    mut bytes: Option<&mut Vec<u8>>,
) -> Result<FrameContent, DomainError> {
    cancel.check()?;
    let read_error = |source| {
        image_error(ErrorCode::ReadFailed, path, "prepared image cannot be read")
            .with_source(source)
    };
    let mut file = File::open(path).map_err(read_error)?;
    let meta = file.metadata().map_err(read_error)?;
    let len = meta.len();
    if !meta.is_file() || len > MAX_ENCODED_BYTES {
        return Err(image_error(
            ErrorCode::ValueOutOfRange,
            path,
            "prepared image must be a regular file within the encoded byte cap",
        ));
    }
    if expected.is_some_and(|content| content.encoded_len != len) {
        return Err(image_error(
            ErrorCode::IntegrityMismatch,
            path,
            "prepared image length changed",
        ));
    }
    if let Some(out) = &mut bytes {
        out.try_reserve_exact(len as usize).map_err(|_| {
            image_error(
                ErrorCode::ValueOutOfRange,
                path,
                "prepared image allocation failed",
            )
        })?;
    }
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    let mut remaining = len;
    while remaining > 0 {
        cancel.check()?;
        let chunk = remaining.min(buffer.len() as u64) as usize;
        let count = file.read(&mut buffer[..chunk]).map_err(read_error)?;
        if count == 0 {
            return Err(image_error(
                ErrorCode::IntegrityMismatch,
                path,
                "prepared image was truncated during read",
            ));
        }
        hasher.update(&buffer[..count]);
        if let Some(out) = &mut bytes {
            out.extend_from_slice(&buffer[..count]);
        }
        remaining -= count as u64;
    }
    cancel.check()?;
    if file.read(&mut buffer[..1]).map_err(read_error)? != 0 {
        return Err(image_error(
            ErrorCode::IntegrityMismatch,
            path,
            "prepared image grew during read",
        ));
    }
    let content = FrameContent {
        encoded_len: len,
        hash: hasher.finalize().into(),
    };
    if expected.is_some_and(|expected| expected.hash != content.hash) {
        return Err(image_error(
            ErrorCode::IntegrityMismatch,
            path,
            "prepared image content changed",
        ));
    }
    cancel.check()?;
    Ok(content)
}

pub(crate) fn verified_image_bytes(
    path: &std::path::Path,
    content: &FrameContent,
    cancel: &CancelToken,
) -> Result<Vec<u8>, DomainError> {
    let mut bytes = Vec::new();
    scan_image(path, Some(content), cancel, Some(&mut bytes))?;
    Ok(bytes)
}

fn put_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn put_str(hasher: &mut Sha256, value: &str) {
    put_bytes(hasher, value.as_bytes());
}

fn put_f64(hasher: &mut Sha256, value: f64) -> Result<(), DomainError> {
    if !value.is_finite() {
        return Err(DomainError::try_new(
            ErrorCode::ValueOutOfRange,
            "prepared metadata must be finite",
        )
        .expect("message"));
    }
    hasher.update(value.to_bits().to_le_bytes());
    Ok(())
}

fn put_f32(hasher: &mut Sha256, value: f32) -> Result<(), DomainError> {
    if !value.is_finite() {
        return Err(DomainError::try_new(
            ErrorCode::ValueOutOfRange,
            "prepared metadata must be finite",
        )
        .expect("message"));
    }
    hasher.update(value.to_bits().to_le_bytes());
    Ok(())
}

fn digest_dataset(
    dataset: &ParsedDataset,
    cancel: &CancelToken,
) -> Result<(String, Vec<FrameContent>), DomainError> {
    let mut images = Vec::new();
    images
        .try_reserve_exact(dataset.frames.len())
        .map_err(|_| {
            DomainError::try_new(
                ErrorCode::ValueOutOfRange,
                "prepared frame identity allocation failed",
            )
            .expect("message")
        })?;
    let mut hasher = Sha256::new();
    put_str(&mut hasher, PREPARED_DATASET_SCHEMA);
    put_str(&mut hasher, dataset.format.as_str());
    put_str(&mut hasher, &dataset.center_mode);
    for value in dataset.center {
        put_f64(&mut hasher, value)?;
    }
    for value in dataset.center_json {
        put_f64(&mut hasher, value)?;
    }
    for value in dataset.raw_to_file {
        put_f64(&mut hasher, value)?;
    }
    put_f32(&mut hasher, dataset.train_frame_scale)?;
    for value in dataset.train_to_normalized {
        put_f32(&mut hasher, value)?;
    }
    for value in dataset.normalized_rotation {
        put_f32(&mut hasher, value)?;
    }

    hasher.update((dataset.cameras.len() as u64).to_le_bytes());
    for (id, camera) in &dataset.cameras {
        cancel.check()?;
        hasher.update(id.to_le_bytes());
        hasher.update(camera.camera_id.to_le_bytes());
        put_str(&mut hasher, &camera.model);
        hasher.update(camera.width.to_le_bytes());
        hasher.update(camera.height.to_le_bytes());
        hasher.update((camera.params.len() as u64).to_le_bytes());
        for value in &camera.params {
            cancel.check()?;
            put_f64(&mut hasher, *value)?;
        }
    }

    hasher.update((dataset.frames.len() as u64).to_le_bytes());
    for frame in &dataset.frames {
        cancel.check()?;
        crate::ensure_pixel_budget(frame.width, frame.height)?;
        hasher.update(frame.image_id.to_le_bytes());
        hasher.update(frame.camera_id.to_le_bytes());
        put_str(&mut hasher, &frame.name);
        hasher.update(frame.width.to_le_bytes());
        hasher.update(frame.height.to_le_bytes());
        for value in frame.c2w {
            put_f64(&mut hasher, value)?;
        }
        for value in frame.intrins {
            put_f32(&mut hasher, value)?;
        }
        hasher.update((frame.model as u8).to_le_bytes());
        hasher.update((frame.distortion as u8).to_le_bytes());
        for value in frame.dist_coeffs {
            put_f32(&mut hasher, value)?;
        }
        hasher.update(frame.redistort.source_model.to_le_bytes());
        for value in frame.redistort.params {
            put_f32(&mut hasher, value)?;
        }
        put_f32(&mut hasher, frame.redistort.fit_max_px)?;
        hasher.update((frame.observations.len() as u64).to_le_bytes());
        for observation in &frame.observations {
            cancel.check()?;
            put_f64(&mut hasher, observation.x)?;
            put_f64(&mut hasher, observation.y)?;
            hasher.update(observation.point3d_id.to_le_bytes());
        }
        let content = scan_image(&frame.path, None, cancel, None)?;
        hasher.update(content.hash);
        images.push(content);
    }

    for indices in [
        &dataset.split.train,
        &dataset.split.eval,
        &dataset.split.validation,
    ] {
        hasher.update((indices.len() as u64).to_le_bytes());
        for index in indices {
            cancel.check()?;
            if *index >= dataset.frames.len() {
                return Err(DomainError::try_new(
                    ErrorCode::InvalidArgument,
                    "prepared split index is out of range",
                )
                .expect("message"));
            }
            hasher.update((*index as u64).to_le_bytes());
        }
    }

    hasher.update((dataset.points.points.len() as u64).to_le_bytes());
    for point in &dataset.points.points {
        cancel.check()?;
        hasher.update(point.point3d_id.to_le_bytes());
        for value in point.xyz {
            put_f64(&mut hasher, value)?;
        }
        hasher.update(point.rgb);
        put_f64(&mut hasher, point.error)?;
        hasher.update((point.track.len() as u64).to_le_bytes());
        for track in &point.track {
            cancel.check()?;
            hasher.update(track.image_id.to_le_bytes());
            hasher.update(track.point2d_idx.to_le_bytes());
        }
    }

    Ok((crate::hash::sha256_hex(&hasher.finalize()), images))
}
