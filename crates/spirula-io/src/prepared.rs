//! Read-only prepared dataset identity for the training boundary (S02.1).

use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::fs::File;
use std::io::Read;
use std::mem::size_of;
use std::path::Path;
use std::sync::Arc;

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};

use crate::ParsedDataset;
use crate::auxiliary_admit::{
    admit_active_depth_sidecars, admit_active_normal_sidecars, bind_geometry_sidecar_contents,
    probe_trainer_core_aux_activity, prove_prepared_jpeg_rgb8, prove_prepared_rgb8,
};
use crate::camera_resolution::{CameraResolutionState, fit_camera_to_probed_size};
use crate::image_orient::{MAX_ENCODED_BYTES, oriented_size, read_colmap_apply_orientation};
use crate::ply::{NativeSplatPly, read_init_ply_snapshot};
use crate::prepared_colmap_masks::PreparedColmapMasks;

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
    pub(crate) hash: [u8; 32],
    pub(crate) transform: FrameImageTransform,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum FrameImageTransform {
    #[default]
    None,
    ExifApply(u8),
    FixedResize {
        source_width: u32,
        source_height: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GeometryContent {
    depth: Option<[u8; 32]>,
    normal: Option<[u8; 32]>,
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
    colmap_masks: Option<Arc<PreparedColmapMasks>>,
    colmap_masks_probed: bool,
    geometry: Option<GeometryContent>,
    init_ply: Option<Arc<NativeSplatPly>>,
}

/// Hash-scan scratch charged alongside retained parsed payload during prepare.
pub const PREPARE_HASH_SCRATCH_BYTES: u64 = 64 * 1024;

impl PreparedDataset {
    pub fn prepare(dataset: ParsedDataset, cancel: &CancelToken) -> Result<Self, DomainError> {
        Self::prepare_budgeted(dataset, cancel, u64::MAX)
    }

    /// Host peak for the hash-scan stage: retained parsed payload + FrameContent
    /// vector shell + [`PREPARE_HASH_SCRATCH_BYTES`]. Allocation-free.
    pub fn prepare_scan_peak_bytes(
        dataset: &ParsedDataset,
        cancel: &CancelToken,
    ) -> Result<u64, DomainError> {
        cancel.check()?;
        let parsed_bytes = dataset.retained_owned_payload_bytes(cancel)?;
        let frame_vec = (dataset.frames.len() as u64)
            .checked_mul(size_of::<FrameContent>() as u64)
            .ok_or_else(|| {
                DomainError::try_new(
                    ErrorCode::ValueOutOfRange,
                    "prepared frame identity allocation overflow",
                )
                .expect("message")
            })?;
        parsed_bytes
            .checked_add(frame_vec)
            .and_then(|v| v.checked_add(PREPARE_HASH_SCRATCH_BYTES))
            .ok_or_else(|| {
                DomainError::try_new(ErrorCode::ValueOutOfRange, "prepared peak byte overflow")
                    .expect("message")
            })
    }

    /// Prepare under an explicit host payload budget covering retained parsed
    /// bytes plus the FrameContent vector backing and hash-scan scratch before
    /// any scan/reserve.
    pub fn prepare_budgeted(
        dataset: ParsedDataset,
        cancel: &CancelToken,
        memory_budget_bytes: u64,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        let parsed_bytes = dataset.retained_owned_payload_bytes(cancel)?;
        let need = Self::prepare_scan_peak_bytes(&dataset, cancel)?;
        if need > memory_budget_bytes {
            return Err(DomainError::try_new(
                ErrorCode::ValueOutOfRange,
                format!(
                    "prepared peak {need} (parsed {parsed_bytes} + FrameContent shell + \
                     hash scratch {PREPARE_HASH_SCRATCH_BYTES}) exceeds budget {memory_budget_bytes}"
                ),
            )
            .expect("message")
            .with_context(ContextKey::Field, "prepare_bytes")
            .expect("field"));
        }
        let frame_vec = need
            .checked_sub(parsed_bytes)
            .and_then(|v| v.checked_sub(PREPARE_HASH_SCRATCH_BYTES))
            .ok_or_else(|| {
                DomainError::try_new(ErrorCode::Internal, "prepared peak decomposition underflow")
                    .expect("message")
            })?;
        let (digest, images) = digest_dataset(&dataset, cancel)?;
        cancel.check()?;
        let images_cap = (images.capacity() as u64)
            .checked_mul(size_of::<FrameContent>() as u64)
            .ok_or_else(|| {
                DomainError::try_new(
                    ErrorCode::ValueOutOfRange,
                    "prepared FrameContent capacity overflow",
                )
                .expect("message")
            })?;
        if images_cap > frame_vec {
            return Err(DomainError::try_new(
                ErrorCode::ValueOutOfRange,
                format!(
                    "prepared FrameContent capacity bytes {images_cap} exceed admitted {frame_vec}"
                ),
            )
            .expect("message")
            .with_context(ContextKey::Field, "prepare_bytes")
            .expect("field"));
        }
        let identity = PreparedDatasetIdentity {
            schema: PREPARED_DATASET_SCHEMA.into(),
            format: dataset.format.as_str().into(),
            frame_count: dataset.frames.len() as u64,
            train_count: dataset.split.train.len() as u64,
            eval_count: dataset.split.eval.len() as u64,
            validation_count: dataset.split.validation.len() as u64,
            digest,
        };
        let identity_bytes = (identity.schema.capacity()
            + identity.format.capacity()
            + identity.digest.capacity()) as u64;
        let scan_peak = need;
        let final_peak = parsed_bytes
            .checked_add(images_cap)
            .and_then(|v| v.checked_add(identity_bytes))
            .and_then(|v| v.checked_add(size_of::<PreparedDataset>() as u64))
            .ok_or_else(|| {
                DomainError::try_new(ErrorCode::ValueOutOfRange, "prepared final peak overflow")
                    .expect("message")
            })?;
        let stage_peak = scan_peak.max(final_peak);
        if stage_peak > memory_budget_bytes {
            return Err(DomainError::try_new(
                ErrorCode::ValueOutOfRange,
                format!("prepared stage peak {stage_peak} exceeds budget {memory_budget_bytes}"),
            )
            .expect("message")
            .with_context(ContextKey::Field, "prepare_bytes")
            .expect("field"));
        }
        Ok(Self {
            dataset: Arc::new(dataset),
            identity,
            images: Arc::new(images),
            colmap_masks: None,
            colmap_masks_probed: false,
            geometry: None,
            init_ply: None,
        })
    }

    /// Bind turns-only `apply` to verified COLMAP JPEGs with camera metadata
    /// already in the loaded pixel coordinates. The allowance is additional
    /// to the current prepared payload. Use a dataset loaded without raw-size fit.
    pub fn with_colmap_exif_apply(
        mut self,
        cancel: &CancelToken,
        additional_host_bytes: u64,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        let unsupported = |message| {
            crate::colmap::budget::err(ErrorCode::UnimplementedOption, "exif_orientation", message)
        };
        if self.dataset.format != crate::DatasetFormat::Colmap {
            return Err(unsupported("EXIF apply requires COLMAP"));
        }
        if self.colmap_masks.is_some()
            || self.geometry.is_some()
            || self.init_ply.is_some()
            || self
                .images
                .first()
                .is_some_and(|image| image.transform != FrameImageTransform::None)
        {
            return Err(crate::colmap::budget::err(
                ErrorCode::InvalidState,
                "exif_orientation",
                "bind EXIF apply once, before other prepared inputs",
            ));
        }
        let images = Arc::get_mut(&mut self.images).ok_or_else(|| {
            crate::colmap::budget::err(
                ErrorCode::InvalidState,
                "exif_orientation",
                "bind EXIF apply before sharing prepared image identities",
            )
        })?;
        let mut digest = Sha256::new();
        put_str(&mut digest, "spirula.prepared_colmap_exif_apply.v1");
        put_str(&mut digest, &self.identity.digest);
        for (frame, content) in self.dataset.frames.iter().zip(images) {
            cancel.check()?;
            let camera = self
                .dataset
                .cameras
                .get(&frame.camera_id)
                .ok_or_else(|| unsupported("EXIF apply requires a declared COLMAP camera"))?;
            let jpeg_path = frame
                .path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg")
                });
            if !jpeg_path
                || frame.model != spirula_core::CameraModel::Pinhole
                || frame.distortion != spirula_core::DistortionTier::None
            {
                return Err(unsupported(
                    "EXIF apply requires undistorted pinhole JPEG frames",
                ));
            }
            if content.encoded_len + PREPARE_HASH_SCRATCH_BYTES > additional_host_bytes {
                return Err(crate::colmap::budget::err(
                    ErrorCode::AllocationFailed,
                    "input_metadata_bytes",
                    "verified EXIF JPEG metadata exceeds the host allowance",
                ));
            }
            let bytes = verified_image_bytes(&frame.path, content, cancel)?;
            prove_prepared_jpeg_rgb8(&frame.path, &bytes)?;
            let turns = read_colmap_apply_orientation(&bytes)?.transform().turns_cw;
            let (width, height) = crate::image_probe::probe_jpeg_sof(&bytes)?;
            let size = oriented_size(width, height, turns);
            if size != (frame.width, frame.height)
                || u64::from(size.0) != camera.width
                || u64::from(size.1) != camera.height
            {
                return Err(unsupported(
                    "EXIF apply requires turned JPEG dimensions equal to declared camera dimensions",
                )
                .with_context(ContextKey::Path, frame.path.display().to_string())
                .expect("path"));
            }
            content.transform = FrameImageTransform::ExifApply(turns);
            digest.update([turns]);
        }
        cancel.check()?;
        self.identity.digest = crate::hash::sha256_hex(&digest.finalize());
        Ok(self)
    }

    /// Bind fixed COLMAP RGB8 dimensions for all emitted frames, including eval.
    /// `additional_host_bytes` is the remaining budget after retaining `self`.
    pub fn with_colmap_fixed_resolution(
        mut self,
        divisor: f32,
        rounding: &str,
        cancel: &CancelToken,
        additional_host_bytes: u64,
    ) -> Result<Self, DomainError> {
        use crate::colmap::budget::err;
        const FIELD: &str = "train_resolution_divisor";
        cancel.check()?;
        if !divisor.is_finite() || divisor <= 1.0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                FIELD,
                "expected a finite divisor greater than one",
            ));
        }
        let round = match rounding {
            "floor" => f64::floor,
            "ceil" => f64::ceil,
            "round" => f64::round,
            _ => {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "downscale_rounding_mode",
                    "expected floor, ceil, or round",
                ));
            }
        };
        if self.dataset.format != crate::DatasetFormat::Colmap {
            return Err(err(
                ErrorCode::UnimplementedOption,
                FIELD,
                "fixed resolution requires COLMAP",
            ));
        }
        if self.colmap_masks.is_some()
            || self.geometry.is_some()
            || self.init_ply.is_some()
            || self
                .images
                .first()
                .is_some_and(|image| image.transform != FrameImageTransform::None)
        {
            return Err(err(
                ErrorCode::InvalidState,
                FIELD,
                "bind fixed resolution once, before other prepared inputs",
            ));
        }
        let shared = || {
            err(
                ErrorCode::InvalidState,
                FIELD,
                "bind fixed resolution before sharing the prepared dataset",
            )
        };
        let images = Arc::get_mut(&mut self.images).ok_or_else(shared)?;
        let dataset = Arc::get_mut(&mut self.dataset).ok_or_else(shared)?;
        let mut digest = Sha256::new();
        put_str(&mut digest, "spirula.prepared_colmap_fixed_resolution.v1");
        put_str(&mut digest, &self.identity.digest);
        put_f32(&mut digest, divisor)?;
        put_str(&mut digest, rounding);
        for (frame, content) in dataset.frames.iter_mut().zip(images) {
            cancel.check()?;
            let supported_camera = dataset.cameras.get(&frame.camera_id).is_some_and(|camera| {
                matches!(camera.model.as_str(), "PINHOLE" | "SIMPLE_PINHOLE")
                    && camera.width == u64::from(frame.width)
                    && camera.height == u64::from(frame.height)
            });
            if !supported_camera
                || frame.model != spirula_core::CameraModel::Pinhole
                || frame.distortion != spirula_core::DistortionTier::None
                || frame.redistort.source_model >= 0
            {
                return Err(err(
                    ErrorCode::UnimplementedOption,
                    FIELD,
                    "fixed resolution requires an undistorted pinhole camera matching the source dimensions",
                ));
            }
            if content.encoded_len + PREPARE_HASH_SCRATCH_BYTES > additional_host_bytes {
                return Err(err(
                    ErrorCode::AllocationFailed,
                    "input_metadata_bytes",
                    "verified fixed-resolution image metadata exceeds the host allowance",
                ));
            }
            let bytes = verified_image_bytes(&frame.path, content, cancel)?;
            prove_prepared_rgb8(&frame.path, &bytes)?;
            let (source_width, source_height) = crate::image_probe::probe_image_size_bytes(&bytes)?;
            if (source_width, source_height) != (frame.width, frame.height) {
                return Err(err(
                    ErrorCode::UnimplementedOption,
                    FIELD,
                    "fixed resolution requires source dimensions matching the declared camera",
                ));
            }
            let target =
                |extent: u32| round(f64::from(extent) / f64::from(divisor)).max(1.0) as u32;
            let (width, height) = (target(source_width), target(source_height));
            let [fx, fy, cx, cy] = frame.intrins.map(f64::from);
            let mut state = CameraResolutionState {
                width: f64::from(source_width),
                height: f64::from(source_height),
                fx,
                fy,
                cx,
                cy,
            };
            fit_camera_to_probed_size(&mut state, width, height, None)?;
            frame.width = width;
            frame.height = height;
            frame.intrins = [state.fx, state.fy, state.cx, state.cy].map(|value| value as f32);
            content.transform = FrameImageTransform::FixedResize {
                source_width,
                source_height,
            };
            digest.update(width.to_le_bytes());
            digest.update(height.to_le_bytes());
            for value in frame.intrins {
                put_f32(&mut digest, value)?;
            }
        }
        cancel.check()?;
        self.identity.digest = crate::hash::sha256_hex(&digest.finalize());
        Ok(self)
    }

    /// Attach the native binary SH PLY before geometry binding and plan creation.
    ///
    /// Accepts an explicit `.ply` file or a directory's `splat.ply`. `max_rows`
    /// limits the original vertex count. `max_host_bytes` includes the current
    /// prepared payload and the peak of reading and decoding the PLY. The
    /// digest binds the bytes consumed, independent of the source path.
    pub fn bind_init_ply(
        &mut self,
        path: &Path,
        max_rows: usize,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        let error = |code, message| crate::colmap::budget::err(code, "init_ply", message);
        if self.init_ply.is_some() || self.geometry.is_some() {
            return Err(error(
                ErrorCode::InvalidState,
                "bind init PLY once, before binding geometry supervision",
            ));
        }
        if max_rows == 0 {
            return Err(error(
                ErrorCode::InvalidArgument,
                "init PLY row limit must be positive",
            ));
        }
        let live = self.retained_owned_payload_bytes(cancel)?;
        let attachment_bytes = size_of::<NativeSplatPly>() as u64;
        let replacement_digest_bytes = 64u64;
        let allowance = max_host_bytes
            .checked_sub(live)
            .and_then(|remaining| {
                remaining.checked_sub(attachment_bytes + replacement_digest_bytes)
            })
            .ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "no host budget remains for init PLY",
                )
            })?;
        let (model, source_hash) = read_init_ply_snapshot(path, max_rows, allowance, cancel)?;
        let mut hash = Sha256::new();
        put_str(&mut hash, "spirula.prepared_init_ply.v1");
        put_str(&mut hash, &self.identity.digest);
        put_bytes(&mut hash, &source_hash);
        let mut digest = String::new();
        digest
            .try_reserve_exact(replacement_digest_bytes as usize)
            .map_err(|_| {
                error(
                    ErrorCode::AllocationFailed,
                    "init PLY digest reservation failed",
                )
            })?;
        if digest.capacity() as u64 != replacement_digest_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "init PLY digest capacity differs from the admitted size",
            ));
        }
        write!(&mut digest, "{:x}", hash.finalize()).expect("SHA-256 hex string");
        cancel.check()?;
        self.init_ply = Some(Arc::new(model));
        self.identity.digest = digest;
        Ok(())
    }

    /// Borrow the immutable tensors decoded by [`Self::bind_init_ply`] during
    /// model construction, before passing this dataset to the frame loader.
    pub fn init_ply(&self) -> Option<&NativeSplatPly> {
        self.init_ply.as_deref()
    }

    pub fn seed_source_count(&self) -> usize {
        self.init_ply()
            .map_or_else(|| self.dataset.points.num(), |ply| ply.means.len())
    }

    /// Bind selected mask content after finalizing RGB geometry, before making a
    /// train plan. `additional_host_bytes` excludes the current prepared input.
    pub fn bind_colmap_masks(
        &mut self,
        config: &TrainConfig,
        cancel: &CancelToken,
        additional_host_bytes: u64,
    ) -> Result<(), DomainError> {
        if self.colmap_masks_probed {
            return Err(crate::colmap::budget::err(
                ErrorCode::InvalidState,
                "load_masks",
                "prepared COLMAP masks already bound",
            ));
        }
        if let Some((masks, mask_digest)) =
            PreparedColmapMasks::prepare(self, config, cancel, additional_host_bytes)?
        {
            let mut digest = Sha256::new();
            put_str(&mut digest, "spirula.prepared_colmap_masks.v1");
            put_str(&mut digest, &self.identity.digest);
            put_bytes(&mut digest, &mask_digest);
            cancel.check()?;
            self.identity.digest = crate::hash::sha256_hex(&digest.finalize());
            self.colmap_masks = Some(Arc::new(masks));
        }
        self.colmap_masks_probed = config.load_masks;
        Ok(())
    }

    pub(crate) fn colmap_masks_probed(&self) -> bool {
        self.colmap_masks_probed
    }

    pub fn colmap_masks(&self) -> Option<&PreparedColmapMasks> {
        self.colmap_masks.as_deref()
    }

    pub fn shared_colmap_masks(&self) -> Option<Arc<PreparedColmapMasks>> {
        self.colmap_masks.clone()
    }

    pub fn bind_geometry_supervision(
        &mut self,
        config: &TrainConfig,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        if self.geometry.is_some() {
            return Err(DomainError::try_new(
                ErrorCode::InvalidState,
                "prepared geometry supervision already bound",
            )
            .expect("message"));
        }
        let depth = if config.load_depths && config.depth_supervision_weight > 0.0 {
            let mut sidecars = admit_active_depth_sidecars(&self.dataset, config, cancel)?;
            Some(bind_geometry_sidecar_contents(&mut sidecars, cancel)?)
        } else {
            None
        };
        let normal = if config.load_normals
            && config.normal_supervision_weight > 0.0
            && probe_trainer_core_aux_activity(&self.dataset, config, cancel)?.has_normal
        {
            let mut sidecars = admit_active_normal_sidecars(&self.dataset, config, cancel)?;
            Some(bind_geometry_sidecar_contents(&mut sidecars, cancel)?)
        } else {
            None
        };
        cancel.check()?;
        if depth.is_some() || normal.is_some() {
            let mut hash = Sha256::new();
            put_str(&mut hash, "spirula.prepared_geometry.v1");
            put_str(&mut hash, &self.identity.digest);
            for modality in [&depth, &normal] {
                put_bytes(
                    &mut hash,
                    modality.as_ref().map_or(&[], |value| value.as_slice()),
                );
            }
            self.identity.digest = crate::hash::sha256_hex(&hash.finalize());
        }
        self.geometry = Some(GeometryContent { depth, normal });
        Ok(())
    }

    pub fn validate_geometry_supervision(
        &self,
        depth: Option<[u8; 32]>,
        normal: Option<[u8; 32]>,
    ) -> Result<(), DomainError> {
        if self
            .geometry
            .as_ref()
            .is_some_and(|geometry| geometry.depth != depth || geometry.normal != normal)
        {
            return Err(DomainError::try_new(
                ErrorCode::IntegrityMismatch,
                "geometry supervision content differs from prepared dataset",
            )
            .expect("message")
            .with_context(ContextKey::Field, "geometry_sidecar")
            .expect("field"));
        }
        Ok(())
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

    pub(crate) fn frame_contents(&self) -> &Vec<FrameContent> {
        &self.images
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
pub(crate) fn scan_image(
    path: &std::path::Path,
    expected: Option<&FrameContent>,
    cancel: &CancelToken,
    mut bytes: Option<&mut Vec<u8>>,
    scratch: &mut [u8],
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
    if scratch.is_empty() {
        return Err(image_error(
            ErrorCode::Internal,
            path,
            "prepared hash scratch is empty",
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
        if out.capacity() as u64 != len {
            return Err(image_error(
                ErrorCode::AllocationFailed,
                path,
                "prepared image capacity exceeds admitted length",
            ));
        }
    }
    let mut hasher = Sha256::new();
    let mut remaining = len;
    while remaining > 0 {
        cancel.check()?;
        let chunk = remaining.min(scratch.len() as u64) as usize;
        let count = file.read(&mut scratch[..chunk]).map_err(read_error)?;
        if count == 0 {
            return Err(image_error(
                ErrorCode::IntegrityMismatch,
                path,
                "prepared image was truncated during read",
            ));
        }
        hasher.update(&scratch[..count]);
        if let Some(out) = &mut bytes {
            out.extend_from_slice(&scratch[..count]);
        }
        remaining -= count as u64;
    }
    cancel.check()?;
    if file.read(&mut scratch[..1]).map_err(read_error)? != 0 {
        return Err(image_error(
            ErrorCode::IntegrityMismatch,
            path,
            "prepared image grew during read",
        ));
    }
    let content = FrameContent {
        encoded_len: len,
        hash: hasher.finalize().into(),
        transform: FrameImageTransform::None,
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
    let mut scratch = vec![0_u8; PREPARE_HASH_SCRATCH_BYTES as usize];
    scan_image(path, Some(content), cancel, Some(&mut bytes), &mut scratch)?;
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
    let mut scratch = Vec::new();
    scratch
        .try_reserve_exact(PREPARE_HASH_SCRATCH_BYTES as usize)
        .map_err(|_| {
            DomainError::try_new(
                ErrorCode::ValueOutOfRange,
                "prepared hash scratch allocation failed",
            )
            .expect("message")
        })?;
    scratch.resize(PREPARE_HASH_SCRATCH_BYTES as usize, 0);
    if scratch.capacity() < PREPARE_HASH_SCRATCH_BYTES as usize {
        return Err(DomainError::try_new(
            ErrorCode::ValueOutOfRange,
            "prepared hash scratch capacity below admitted bound",
        )
        .expect("message"));
    }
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
        let content = scan_image(&frame.path, None, cancel, None, &mut scratch)?;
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
