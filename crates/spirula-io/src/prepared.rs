//! Read-only prepared dataset identity for the training boundary (S02.1).

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::sync::Arc;

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};

use crate::ParsedDataset;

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

/// Parsed scene plus an immutable content identity. The absolute dataset
/// directory is deliberately excluded from the digest; relocating an
/// unchanged dataset preserves identity while changing a camera, split,
/// transform, point, or referenced image changes it.
#[derive(Clone, Debug)]
pub struct PreparedDataset {
    dataset: Arc<ParsedDataset>,
    identity: PreparedDatasetIdentity,
}

impl PreparedDataset {
    pub fn prepare(dataset: ParsedDataset, cancel: &CancelToken) -> Result<Self, DomainError> {
        cancel.check()?;
        let digest = digest_dataset(&dataset, cancel)?;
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
        })
    }

    pub fn dataset(&self) -> &ParsedDataset {
        &self.dataset
    }

    pub fn identity(&self) -> &PreparedDatasetIdentity {
        &self.identity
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

fn read_file_hash(path: &std::path::Path, cancel: &CancelToken) -> Result<[u8; 32], DomainError> {
    let mut file = File::open(path).map_err(|source| {
        DomainError::try_new(
            ErrorCode::ReadFailed,
            "prepared dataset image cannot be opened",
        )
        .expect("message")
        .with_context(ContextKey::Path, path.display().to_string())
        .expect("path")
        .with_source(source)
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        cancel.check()?;
        let count = file.read(&mut buffer).map_err(|source| {
            DomainError::try_new(
                ErrorCode::ReadFailed,
                "prepared dataset image cannot be read",
            )
            .expect("message")
            .with_context(ContextKey::Path, path.display().to_string())
            .expect("path")
            .with_source(source)
        })?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hasher.finalize().into())
}

fn put_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn put_str(hasher: &mut Sha256, value: &str) {
    put_bytes(hasher, value.as_bytes());
}

fn put_f64(hasher: &mut Sha256, value: f64) {
    hasher.update(value.to_bits().to_le_bytes());
}

fn put_f32(hasher: &mut Sha256, value: f32) {
    hasher.update(value.to_bits().to_le_bytes());
}

fn digest_dataset(dataset: &ParsedDataset, cancel: &CancelToken) -> Result<String, DomainError> {
    let mut hasher = Sha256::new();
    put_str(&mut hasher, PREPARED_DATASET_SCHEMA);
    put_str(&mut hasher, dataset.format.as_str());
    put_str(&mut hasher, &dataset.center_mode);
    for value in dataset.center {
        put_f64(&mut hasher, value);
    }
    for value in dataset.center_json {
        put_f64(&mut hasher, value);
    }
    for value in dataset.raw_to_file {
        put_f64(&mut hasher, value);
    }
    put_f32(&mut hasher, dataset.train_frame_scale);
    for value in dataset.train_to_normalized {
        put_f32(&mut hasher, value);
    }
    for value in dataset.normalized_rotation {
        put_f32(&mut hasher, value);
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
            put_f64(&mut hasher, *value);
        }
    }

    hasher.update((dataset.frames.len() as u64).to_le_bytes());
    for frame in &dataset.frames {
        cancel.check()?;
        hasher.update(frame.image_id.to_le_bytes());
        hasher.update(frame.camera_id.to_le_bytes());
        put_str(&mut hasher, &frame.name);
        hasher.update(frame.width.to_le_bytes());
        hasher.update(frame.height.to_le_bytes());
        for value in frame.c2w {
            put_f64(&mut hasher, value);
        }
        for value in frame.intrins {
            put_f32(&mut hasher, value);
        }
        hasher.update((frame.model as u8).to_le_bytes());
        hasher.update((frame.distortion as u8).to_le_bytes());
        for value in frame.dist_coeffs {
            put_f32(&mut hasher, value);
        }
        hasher.update(frame.redistort.source_model.to_le_bytes());
        for value in frame.redistort.params {
            put_f32(&mut hasher, value);
        }
        put_f32(&mut hasher, frame.redistort.fit_max_px);
        hasher.update((frame.observations.len() as u64).to_le_bytes());
        for observation in &frame.observations {
            put_f64(&mut hasher, observation.x);
            put_f64(&mut hasher, observation.y);
            hasher.update(observation.point3d_id.to_le_bytes());
        }
        hasher.update(read_file_hash(&frame.path, cancel)?);
    }

    for indices in [
        &dataset.split.train,
        &dataset.split.eval,
        &dataset.split.validation,
    ] {
        hasher.update((indices.len() as u64).to_le_bytes());
        for index in indices {
            hasher.update((*index as u64).to_le_bytes());
        }
    }

    hasher.update((dataset.points.points.len() as u64).to_le_bytes());
    for point in &dataset.points.points {
        cancel.check()?;
        hasher.update(point.point3d_id.to_le_bytes());
        for value in point.xyz {
            put_f64(&mut hasher, value);
        }
        hasher.update(point.rgb);
        put_f64(&mut hasher, point.error);
        hasher.update((point.track.len() as u64).to_le_bytes());
        for track in &point.track {
            hasher.update(track.image_id.to_le_bytes());
            hasher.update(track.point2d_idx.to_le_bytes());
        }
    }

    Ok(crate::hash::sha256_hex(&hasher.finalize()))
}
