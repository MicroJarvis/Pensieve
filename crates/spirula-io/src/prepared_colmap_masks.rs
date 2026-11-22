//! Content-bound COLMAP mask rows for opaque pinhole RGB input.

use std::io::Cursor;
use std::mem::size_of;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use spirula_core::{CameraModel, CancelToken, DistortionTier, DomainError, ErrorCode, TrainConfig};

use crate::auxiliary_admit::{
    err, err_path, find_aux_file, frame_aux_rel_name, lexical_normal,
    prove_header_native_rgb8_no_alpha, resolve_optional_aux_dir, validate_relative_option,
};
use crate::image_edt::{apply_mask_boundary_offset_frac_cancelable, boundary_offset_scratch_bytes};
use crate::image_mask::nearest_resize_u8_cancelable;
use crate::image_probe::{ensure_pixel_budget, is_png, probe_image_size_streaming};
use crate::prepared::{
    FrameContent, FrameImageTransform, PREPARE_HASH_SCRATCH_BYTES, PreparedDataset, scan_image,
    verified_image_bytes,
};

const FIELD: &str = "load_masks";
const TRAINING: u8 = 1;
const HELD_OUT: u8 = 2;

/// Training and validation share a parser activation decision in TrainerCore.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaskPartition {
    Training,
    HeldOut,
}

impl MaskPartition {
    fn bit(self) -> u8 {
        match self {
            Self::Training => TRAINING,
            Self::HeldOut => HELD_OUT,
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
pub enum MaskRow {
    /// This parser partition has no mask tensor.
    Disabled,
    /// This frame has a mask tensor with every pixel valid.
    AllValid,
    /// Row-major 0/1 samples. A 1×1 row broadcasts to the RGB dimensions.
    Binary {
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    },
}

#[derive(Debug)]
struct Sidecar {
    path: PathBuf,
    content: FrameContent,
    width: u32,
    height: u32,
    upsample_to: Option<(u32, u32)>,
}

#[derive(Debug, Default)]
struct RowRecord {
    partitions: u8,
    sidecar: Option<Sidecar>,
}

/// Immutable per-index source selection and normalization policy.
#[derive(Debug)]
pub struct PreparedColmapMasks {
    rows: Vec<RowRecord>,
    active: u8,
    flip: bool,
    boundary: f32,
}

impl PreparedColmapMasks {
    pub fn is_active(&self, partition: MaskPartition) -> bool {
        self.active & partition.bit() != 0
    }

    /// Additional per-row host bytes, including the returned pixel backing.
    pub fn read_peak_bytes(
        &self,
        frame_index: usize,
        partition: MaskPartition,
    ) -> Result<u64, DomainError> {
        self.row(frame_index, partition)?
            .filter(|_| self.is_active(partition))
            .map_or(Ok(0), |side| self.sidecar_peak(side))
    }

    /// Read the selected immutable content and normalize it at its admitted shape.
    /// The allowance excludes retained prepared metadata and any other live rows.
    pub fn read(
        &self,
        frame_index: usize,
        partition: MaskPartition,
        host_allowance: u64,
        cancel: &CancelToken,
    ) -> Result<MaskRow, DomainError> {
        cancel.check()?;
        let row = self.row(frame_index, partition)?;
        if !self.is_active(partition) {
            return Ok(MaskRow::Disabled);
        }
        let Some(side) = row else {
            return Ok(MaskRow::AllValid);
        };
        let need = self.sidecar_peak(side)?;
        admit_bytes(need, host_allowance)?;
        let mut pixels = {
            let bytes = verified_image_bytes(&side.path, &side.content, cancel)?;
            decode_mask(&bytes, side, cancel)?
        };
        for chunk in pixels.chunks_mut(crate::CANCEL_WORK_CHUNK) {
            cancel.check()?;
            for pixel in chunk {
                *pixel = u8::from((*pixel != 0) ^ self.flip);
            }
        }
        let (width, height) = if let Some((width, height)) = side.upsample_to {
            let mut expanded = vec![0; width as usize * height as usize];
            nearest_resize_u8_cancelable(
                &pixels,
                side.width,
                side.height,
                width,
                height,
                &mut expanded,
                Some(cancel),
            )?;
            pixels = expanded;
            (width, height)
        } else {
            apply_mask_boundary_offset_frac_cancelable(
                &mut pixels,
                side.height,
                side.width,
                self.boundary,
                Some(cancel),
            )?;
            (side.width, side.height)
        };
        cancel.check()?;
        Ok(MaskRow::Binary {
            width,
            height,
            pixels,
        })
    }

    fn row(
        &self,
        frame_index: usize,
        partition: MaskPartition,
    ) -> Result<Option<&Sidecar>, DomainError> {
        let index_err = || {
            err(
                ErrorCode::InvalidArgument,
                FIELD,
                format!("frame {frame_index} does not belong to the {partition:?} mask partition"),
            )
        };
        let row = self.rows.get(frame_index).ok_or_else(index_err)?;
        if row.partitions & partition.bit() == 0 {
            return Err(index_err());
        }
        Ok(row.sidecar.as_ref())
    }

    pub(crate) fn retained_bytes(&self, cancel: &CancelToken) -> Result<u64, DomainError> {
        let mut bytes = table_bytes(self.rows.capacity());
        for row in &self.rows {
            cancel.check()?;
            if let Some(side) = &row.sidecar {
                bytes += side.path.capacity() as u64;
            }
        }
        Ok(bytes)
    }

    fn sidecar_peak(&self, side: &Sidecar) -> Result<u64, DomainError> {
        let encoded = side.content.encoded_len;
        let width = side.width;
        let height = side.height;
        let pixels = u64::from(width) * u64::from(height);
        let offset_px = self.boundary * ((width as f32) * (height as f32)).sqrt();
        if !offset_px.is_finite() {
            return Err(err_path(
                ErrorCode::ValueOutOfRange,
                "mask_boundary_offset",
                &side.path,
                "mask boundary offset in pixels must be finite",
            ));
        }
        let scratch = boundary_offset_scratch_bytes(width, height, offset_px);
        let expanded = side
            .upsample_to
            .map_or(0, |(width, height)| u64::from(width) * u64::from(height));
        Ok((encoded + PREPARE_HASH_SCRATCH_BYTES)
            .max(encoded + pixels + png_scratch_bytes(side)?)
            .max(pixels + scratch.max(expanded)))
    }

    pub(crate) fn prepare(
        prepared: &PreparedDataset,
        config: &TrainConfig,
        cancel: &CancelToken,
        allowance: u64,
    ) -> Result<Option<(Self, [u8; 32])>, DomainError> {
        cancel.check()?;
        if !config.load_masks {
            return Ok(None);
        }
        let dataset = prepared.dataset();
        if dataset.format != crate::DatasetFormat::Colmap {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "auxiliary_inputs",
                "prepared masks require a COLMAP dataset",
            ));
        }
        validate_relative_option(&config.mask_dir, "mask_dir")?;
        validate_relative_option(&config.image_dir, "image_dir")?;
        let Some(mask_dir) =
            resolve_optional_aux_dir(&dataset.dataset_dir.join(&config.mask_dir), "mask_dir")?
        else {
            return Ok(None);
        };
        let image_dir = lexical_normal(&dataset.dataset_dir.join(&config.image_dir));
        let dataset_dir = lexical_normal(&dataset.dataset_dir);
        let partitions = [
            (&dataset.split.train, TRAINING),
            (&dataset.split.validation, TRAINING),
            (&dataset.split.eval, HELD_OUT),
        ];
        let mut masks = Self {
            rows: Vec::new(),
            active: 0,
            flip: config.flip_mask,
            boundary: config.mask_boundary_offset,
        };
        let mut retained = 0;
        let mut has_upsample = false;
        for (indices, partition) in partitions {
            for &index in indices {
                cancel.check()?;
                let frame = dataset.frames.get(index).ok_or_else(|| {
                    err(
                        ErrorCode::IntegrityMismatch,
                        FIELD,
                        "mask partition references an unknown frame",
                    )
                })?;
                if masks
                    .rows
                    .get(index)
                    .is_some_and(|row| row.sidecar.is_some())
                {
                    masks.active |= partition;
                    continue;
                }
                let rel = frame_aux_rel_name(frame, &image_dir, &dataset_dir)?;
                let Some(path) = find_aux_file(&mask_dir, &rel, "mask", cancel)? else {
                    continue;
                };
                if masks.rows.is_empty() {
                    if config.progressive_resolution
                        || config.exif_orientation.eq_ignore_ascii_case("apply")
                    {
                        return Err(err_path(
                            ErrorCode::UnimplementedOption,
                            FIELD,
                            &path,
                            "prepared masks require fixed RGB dimensions and no EXIF apply",
                        ));
                    }
                    admit_bytes(table_bytes(dataset.frames.len()), allowance)?;
                    masks
                        .rows
                        .try_reserve_exact(dataset.frames.len())
                        .map_err(|_| {
                            err(
                                ErrorCode::AllocationFailed,
                                FIELD,
                                "cannot reserve mask rows",
                            )
                        })?;
                    retained = table_bytes(masks.rows.capacity());
                    admit_bytes(retained, allowance)?;
                    masks
                        .rows
                        .resize_with(dataset.frames.len(), RowRecord::default);
                }
                retained += path.capacity() as u64;
                admit_bytes(retained + PREPARE_HASH_SCRATCH_BYTES, allowance)?;
                if !path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
                {
                    return Err(err_path(
                        ErrorCode::UnimplementedOption,
                        FIELD,
                        &path,
                        "prepared masks require an 8-bit grayscale PNG sidecar",
                    ));
                }
                let content = {
                    let mut scratch = vec![0; PREPARE_HASH_SCRATCH_BYTES as usize];
                    scan_image(&path, None, cancel, None, &mut scratch)?
                };
                admit_bytes(
                    retained + content.encoded_len + PREPARE_HASH_SCRATCH_BYTES,
                    allowance,
                )?;
                let bytes = verified_image_bytes(&path, &content, cancel)?;
                let (width, height) = mask_dimensions(&bytes, &path)?;
                let upsample_to = if (width, height) == (1, 1)
                    || (width, height) == (frame.width, frame.height)
                {
                    None
                } else if width <= frame.width && height <= frame.height && masks.boundary == 0.0 {
                    ensure_pixel_budget(frame.width, frame.height)?;
                    Some((frame.width, frame.height))
                } else {
                    return Err(err_path(
                        ErrorCode::UnimplementedOption,
                        FIELD,
                        &path,
                        format!(
                            "mask size {width}x{height} must match the final RGB size {}x{} or be 1x1",
                            frame.width, frame.height
                        ),
                    ));
                };
                let side = Sidecar {
                    path,
                    content,
                    width,
                    height,
                    upsample_to,
                };
                has_upsample |= upsample_to.is_some();
                admit_bytes(retained + masks.sidecar_peak(&side)?, allowance)?;
                decode_mask(&bytes, &side, cancel)?;
                masks.rows[index].sidecar = Some(side);
                masks.active |= partition;
            }
        }
        if masks.rows.is_empty() {
            return Ok(None);
        }
        for (indices, partition) in partitions {
            for &index in indices {
                cancel.check()?;
                masks.rows[index].partitions |= partition;
            }
        }
        if has_upsample {
            masks.validate_training_upsamples(dataset, allowance - retained, cancel)?;
        }
        for (index, row) in masks.rows.iter().enumerate() {
            cancel.check()?;
            if row.partitions & masks.active == 0 {
                continue;
            }
            let frame = &dataset.frames[index];
            let transform = prepared.frame_contents()[index].transform;
            if frame.model != CameraModel::Pinhole
                || frame.distortion != DistortionTier::None
                || matches!(transform, FrameImageTransform::ExifApply(_))
            {
                return Err(err_path(
                    ErrorCode::UnimplementedOption,
                    FIELD,
                    &frame.path,
                    "prepared masks require opaque pinhole RGB without EXIF apply",
                ));
            }
            let image_allowance = allowance - retained;
            prove_header_native_rgb8_no_alpha(&frame.path, cancel, image_allowance)?;
            let source =
                probe_image_size_streaming(&frame.path, image_allowance, Some(cancel), |bytes| {
                    admit_bytes(bytes as u64, image_allowance)
                })?;
            let expected = match transform {
                FrameImageTransform::FixedResize {
                    source_width,
                    source_height,
                } => (source_width, source_height),
                _ => (frame.width, frame.height),
            };
            if source != expected {
                return Err(err_path(
                    ErrorCode::IntegrityMismatch,
                    FIELD,
                    &frame.path,
                    "RGB source dimensions differ from the prepared camera geometry",
                ));
            }
        }

        let mut digest = Sha256::new();
        digest.update([masks.active, u8::from(masks.flip)]);
        digest.update(masks.boundary.to_bits().to_le_bytes());
        let relative_dir = lexical_normal(Path::new(&config.mask_dir));
        let relative_dir = relative_dir.as_os_str().as_encoded_bytes();
        digest.update((relative_dir.len() as u64).to_le_bytes());
        digest.update(relative_dir);
        for (index, row) in masks.rows.iter().enumerate() {
            cancel.check()?;
            let Some(side) = &row.sidecar else { continue };
            let rel = side.path.strip_prefix(&mask_dir).expect("resolved sidecar");
            let rel = rel.as_os_str().as_encoded_bytes();
            digest.update((index as u64).to_le_bytes());
            digest.update([row.partitions]);
            digest.update((rel.len() as u64).to_le_bytes());
            digest.update(rel);
            digest.update(side.width.to_le_bytes());
            digest.update(side.height.to_le_bytes());
            digest.update(side.content.encoded_len.to_le_bytes());
            digest.update(side.content.hash);
        }
        Ok(Some((masks, digest.finalize().into())))
    }

    /// With zero offset, binarization and flip commute with nearest sampling.
    /// DataManager puts the largest non-scalar mask in each exact pinhole RGB
    /// group. An RGB-sized sidecar or synthesized mask fixes the group shape.
    fn validate_training_upsamples(
        &self,
        dataset: &crate::ParsedDataset,
        allowance: u64,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let split = &dataset.split;
        for &index in split.validation.iter().chain(&split.eval) {
            cancel.check()?;
            if let Some(side) = &self.rows[index].sidecar
                && side.upsample_to.is_some()
            {
                return Err(err_path(
                    ErrorCode::UnimplementedOption,
                    FIELD,
                    &side.path,
                    "undersized masks are supported only in training groups",
                ));
            }
        }
        let exact_group = |index: usize| {
            let frame = &dataset.frames[index];
            let exact_camera = dataset.cameras.get(&frame.camera_id).is_some_and(|camera| {
                matches!(camera.model.as_str(), "PINHOLE" | "SIMPLE_PINHOLE")
            });
            (exact_camera
                && frame.model == CameraModel::Pinhole
                && frame.distortion == DistortionTier::None
                && frame.redistort.source_model < 0)
                .then_some((frame.width, frame.height))
        };
        let mut anchors = Vec::<(u32, u32)>::new();
        let anchor_bytes = |capacity: usize| capacity as u64 * size_of::<(u32, u32)>() as u64;
        admit_bytes(anchor_bytes(split.train.len()), allowance)?;
        anchors.try_reserve_exact(split.train.len()).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "mask_host_bytes",
                "cannot reserve mask groups",
            )
        })?;
        admit_bytes(anchor_bytes(anchors.capacity()), allowance)?;
        for &index in &split.train {
            cancel.check()?;
            if let Some(shape) = exact_group(index)
                && self.rows[index]
                    .sidecar
                    .as_ref()
                    .is_none_or(|side| (side.width, side.height) == shape)
            {
                anchors.push(shape);
            }
        }
        anchors.sort_unstable();
        for &index in &split.train {
            cancel.check()?;
            if let Some(side) = &self.rows[index].sidecar
                && let Some(shape) = side.upsample_to
                && (exact_group(index) != Some(shape) || anchors.binary_search(&shape).is_err())
            {
                return Err(err_path(
                    ErrorCode::UnimplementedOption,
                    FIELD,
                    &side.path,
                    "undersized mask requires an undistorted COLMAP pinhole training group with an RGB-sized or missing sidecar",
                ));
            }
        }
        Ok(())
    }
}

fn table_bytes(capacity: usize) -> u64 {
    (size_of::<PreparedColmapMasks>() + capacity * size_of::<RowRecord>()) as u64
}

fn admit_bytes(need: u64, allowance: u64) -> Result<(), DomainError> {
    if need > allowance {
        return Err(err(
            ErrorCode::AllocationFailed,
            "mask_host_bytes",
            format!("mask payload requires {need} bytes, allowance is {allowance}"),
        ));
    }
    Ok(())
}

fn mask_dimensions(bytes: &[u8], path: &Path) -> Result<(u32, u32), DomainError> {
    if bytes.len() < 33 || !is_png(bytes) || &bytes[8..16] != b"\0\0\0\rIHDR" {
        return Err(err_path(
            ErrorCode::MalformedRecord,
            FIELD,
            path,
            "mask PNG signature or IHDR is invalid",
        ));
    }
    if bytes[24..26] != [8, 0] {
        return Err(err_path(
            ErrorCode::UnimplementedOption,
            FIELD,
            path,
            "prepared masks require an 8-bit grayscale PNG sidecar",
        ));
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().expect("width bytes"));
    let height = u32::from_be_bytes(bytes[20..24].try_into().expect("height bytes"));
    ensure_pixel_budget(width, height)?;
    Ok((width, height))
}

/// The RGB8 unfilter bound covers gray rows, including Adam7 filter bytes.
/// Text and ICC expansion are disabled. Reserve ancillary and chunk backing.
fn png_scratch_bytes(side: &Sidecar) -> Result<u64, DomainError> {
    Ok(
        crate::preview_png_decode_scratch_bytes(side.width, side.height)?
            + 2 * side.content.encoded_len,
    )
}

fn decode_mask(bytes: &[u8], side: &Sidecar, cancel: &CancelToken) -> Result<Vec<u8>, DomainError> {
    cancel.check()?;
    let decode_error = |error| {
        err_path(
            ErrorCode::DecodeFailed,
            FIELD,
            &side.path,
            format!("mask PNG decode failed: {error}"),
        )
    };
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    decoder.set_limits(png::Limits {
        bytes: png_scratch_bytes(side)? as usize,
    });
    let mut reader = decoder.read_info().map_err(decode_error)?;
    if reader.info().animation_control.is_some() {
        return Err(err_path(
            ErrorCode::UnimplementedOption,
            FIELD,
            &side.path,
            "prepared masks require a single-frame PNG",
        ));
    }
    let len = (u64::from(side.width) * u64::from(side.height)) as usize;
    let mut pixels = vec![0; len];
    let output = reader.next_frame(&mut pixels).map_err(decode_error)?;
    reader.finish().map_err(decode_error)?;
    cancel.check()?;
    if (output.width, output.height, output.buffer_size()) != (side.width, side.height, len) {
        return Err(err_path(
            ErrorCode::MalformedRecord,
            FIELD,
            &side.path,
            "decoded mask shape differs from the admitted grayscale PNG",
        ));
    }
    Ok(pixels)
}
