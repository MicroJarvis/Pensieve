//! Reference FP16 RGB image storage boundary (S11 / FT6 image slice).
//!
//! Matches pinned C++ `PixelFormat::F16` packing between raster/appearance and
//! loss: even pixel padding, three `u32` words per global pixel pair, host RTE
//! via locked `half` 2.7.1. This is storage only — not SH/optimizer codecs,
//! fused reporting, or `quantization_level=1` admission.
//!
//! CPU pack→decode is an accounted transient projection into the existing f32
//! loss. WGSL `pack2x16float` is not claimed universal RTE here.

use half::f16;
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};

/// Smallest positive normal binary16 magnitude (`2^-14`).
pub const IMAGE16_NORMAL_MIN: f32 = f32::from_bits(0x3880_0000);
/// Largest finite binary16 magnitude.
pub const IMAGE16_NORMAL_MAX: f32 = 65504.0;
/// Reference storage reconstruction bound floor: `2^-24`
/// (`pixel_format_parity.cpp` `expect_rounded`).
pub const IMAGE16_STORAGE_ABS_FLOOR: f32 = 5.9604645e-8;
/// Reference storage reconstruction relative term: `2^-10`.
pub const IMAGE16_STORAGE_REL: f32 = 9.765625e-4;

fn err(code: ErrorCode, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("image16 message")
        .with_context(ContextKey::Field, "native_image16")
        .expect("field")
}

fn range(message: impl Into<String>) -> DomainError {
    err(ErrorCode::ValueOutOfRange, message)
}

fn alloc(message: impl Into<String>) -> DomainError {
    err(ErrorCode::AllocationFailed, message)
}

fn invalid(message: impl Into<String>) -> DomainError {
    err(ErrorCode::InvalidArgument, message)
}

/// How the native render→loss seam holds full-resolution RGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeImageStorageKind {
    /// Reference `image_bits == 32` / `PixelFormat::F32`.
    Fp32,
    /// Reference `image_bits == 16` packed RGB (`PixelFormat::F16`).
    Fp16Packed,
}

/// TrainerCore mapping: `quantization_level == 0 → 32`, else `16`.
pub fn resolve_native_image_bits(quantization_level: i32) -> Result<i32, DomainError> {
    match quantization_level {
        0 => Ok(32),
        1 => Ok(16),
        _ => Err(range(
            "native image storage admits only quantization_level 0 or 1",
        )),
    }
}

/// EngineTrainStep arming: F16 only when `image_bits == 16` and appearance
/// stages may keep float16 (`appearance.allow`; color-shift reg ≤ 0).
pub fn resolve_native_image_storage(
    image_bits: i32,
    appearance_allow: bool,
) -> Result<NativeImageStorageKind, DomainError> {
    match image_bits {
        32 => Ok(NativeImageStorageKind::Fp32),
        16 if appearance_allow => Ok(NativeImageStorageKind::Fp16Packed),
        16 => Ok(NativeImageStorageKind::Fp32),
        _ => Err(range(
            "native image storage admits only image_bits 16 or 32",
        )),
    }
}

/// Production selector from TrainConfig fields. Does not change admission.
pub fn resolve_native_image_storage_from_config(
    quantization_level: i32,
    color_shift_reg_weight: f32,
) -> Result<NativeImageStorageKind, DomainError> {
    if !color_shift_reg_weight.is_finite() {
        return Err(range("color_shift_reg_weight must be finite"));
    }
    let image_bits = resolve_native_image_bits(quantization_level)?;
    let appearance_allow = color_shift_reg_weight <= 0.0;
    resolve_native_image_storage(image_bits, appearance_allow)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeImage16Budget {
    pub max_host_bytes: u64,
}

impl Default for NativeImage16Budget {
    fn default() -> Self {
        Self {
            max_host_bytes: 1 << 30,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeImage16Bounds {
    pub pixel_count: u64,
    pub padded_pixel_count: u64,
    pub pair_count: u64,
    pub packed_bytes: u64,
    pub decoded_bridge_bytes: u64,
    /// Peak while rgb source, packed words, and decoded bridge may overlap.
    pub host_peak_bytes: u64,
}

impl NativeImage16Bounds {
    pub fn for_pixel_count(pixel_count: u64) -> Result<Self, DomainError> {
        if pixel_count == 0 || pixel_count > u64::from(u32::MAX) {
            return Err(invalid("image16 pixel count out of range"));
        }
        let padded_pixel_count = pixel_count
            .checked_add(pixel_count & 1)
            .ok_or_else(|| range("image16 padded pixel overflow"))?;
        let pair_count = padded_pixel_count / 2;
        let packed_bytes = pair_count
            .checked_mul(12)
            .ok_or_else(|| range("image16 packed bytes overflow"))?;
        let decoded_bridge_bytes = pixel_count
            .checked_mul(12)
            .ok_or_else(|| range("image16 decoded bridge overflow"))?;
        let source_rgb_bytes = decoded_bridge_bytes;
        let host_peak_bytes = source_rgb_bytes
            .checked_add(packed_bytes)
            .and_then(|total| total.checked_add(decoded_bridge_bytes))
            .ok_or_else(|| range("image16 host peak overflow"))?;
        Ok(Self {
            pixel_count,
            padded_pixel_count,
            pair_count,
            packed_bytes,
            decoded_bridge_bytes,
            host_peak_bytes,
        })
    }

    pub fn for_shape(width: u32, height: u32) -> Result<Self, DomainError> {
        if width == 0 || height == 0 {
            return Err(invalid("image16 rejects zero width/height"));
        }
        let pixel_count = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| range("image16 pixel count overflow"))?;
        Self::for_pixel_count(pixel_count)
    }
}

/// Render RGB after the storage boundary, ready for existing f32 loss.
#[derive(Debug)]
pub struct PreparedNativeRenderRgb {
    pub storage: NativeImageStorageKind,
    pub decoded: Vec<[f32; 3]>,
    /// Present only for [`NativeImageStorageKind::Fp16Packed`].
    pub packed: Option<Vec<u32>>,
    pub bounds: Option<NativeImage16Bounds>,
    pub retained_host_bytes: u64,
    pub host_peak_bytes: u64,
}

impl PreparedNativeRenderRgb {
    pub fn as_slice(&self) -> &[[f32; 3]] {
        &self.decoded
    }
}

pub fn image16_padded_pixel_count(pixel_count: usize) -> Result<usize, DomainError> {
    pixel_count
        .checked_add(pixel_count & 1)
        .ok_or_else(|| range("image16 padded pixel overflow"))
}

pub fn image16_pair_count(pixel_count: usize) -> Result<usize, DomainError> {
    Ok(image16_padded_pixel_count(pixel_count)? / 2)
}

pub fn image16_packed_words(pixel_count: usize) -> Result<usize, DomainError> {
    image16_pair_count(pixel_count)?
        .checked_mul(3)
        .ok_or_else(|| range("image16 packed words overflow"))
}

pub fn image16_packed_bytes(pixel_count: usize) -> Result<u64, DomainError> {
    let words = image16_packed_words(pixel_count)? as u64;
    words
        .checked_mul(4)
        .ok_or_else(|| range("image16 packed bytes overflow"))
}

pub fn image16_storage_bound(before: f32) -> f32 {
    IMAGE16_STORAGE_ABS_FLOOR + before.abs() * IMAGE16_STORAGE_REL
}

pub fn admit_image16_pack_domain_scalar(value: f32, field: &str) -> Result<(), DomainError> {
    if let Some(reason) = image16_domain_error(value) {
        return Err(range(format!("image16 {field} {reason}")));
    }
    Ok(())
}

fn image16_domain_error(value: f32) -> Option<&'static str> {
    if !value.is_finite() {
        Some("must be finite")
    } else if value.abs() > IMAGE16_NORMAL_MAX {
        Some("exceeds finite binary16 range")
    } else {
        None
    }
}

fn admit_render_image16(
    rgb: &[[f32; 3]],
    budget: NativeImage16Budget,
    cancel: &CancelToken,
) -> Result<NativeImage16Bounds, DomainError> {
    let bounds = NativeImage16Bounds::for_pixel_count(rgb.len() as u64)?;
    if bounds.host_peak_bytes > budget.max_host_bytes {
        return Err(alloc(
            "image16 pack/decode host peak exceeds budget before domain scan",
        ));
    }
    for (index, pixel) in rgb.iter().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        for (channel, &value) in pixel.iter().enumerate() {
            if let Some(reason) = image16_domain_error(value) {
                return Err(range(format!("image16 render[{index}].{channel} {reason}"))
                    .with_context(ContextKey::Actual, value.to_string())
                    .expect("image16 channel value"));
            }
        }
    }
    Ok(bounds)
}

fn admit_render_fp32(capacity: usize, budget: NativeImage16Budget) -> Result<u64, DomainError> {
    let retained = (capacity as u64)
        .checked_mul(12)
        .ok_or_else(|| range("fp32 render rgb retained overflow"))?;
    if retained > budget.max_host_bytes {
        return Err(alloc("fp32 render rgb exceeds host budget"));
    }
    Ok(retained)
}

pub(crate) fn project_render_rgb_in_place(
    storage: NativeImageStorageKind,
    rgb: &mut Vec<[f32; 3]>,
    budget: NativeImage16Budget,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    match storage {
        NativeImageStorageKind::Fp32 => {
            admit_render_fp32(rgb.capacity(), budget)?;
            for (index, pixel) in rgb.iter().enumerate() {
                if index.is_multiple_of(256) {
                    cancel.check()?;
                }
                for (channel, &value) in pixel.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(DomainError::try_new(
                            ErrorCode::ValueOutOfRange,
                            format!("nonfinite f32 rendered RGB at render[{index}].{channel}"),
                        )
                        .expect("render RGB error")
                        .with_context(ContextKey::Field, "render_rgb")
                        .expect("render RGB field")
                        .with_context(ContextKey::Actual, value.to_string())
                        .expect("render RGB value"));
                    }
                }
            }
        }
        NativeImageStorageKind::Fp16Packed => {
            admit_render_image16(rgb, budget, cancel)?;
            for (index, pixel) in rgb.iter_mut().enumerate() {
                if index.is_multiple_of(256) {
                    cancel.check()?;
                }
                *pixel = pixel.map(|value| f16::from_f32(value).to_f32());
            }
        }
    }
    Ok(())
}

pub fn f32_to_binary16_bits_rte(value: f32) -> Result<u16, DomainError> {
    admit_image16_pack_domain_scalar(value, "pack")?;
    Ok(f16::from_f32(value).to_bits())
}

pub fn binary16_bits_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

pub fn pack_rgb_pair_words(pixel0: [f32; 3], pixel1: [f32; 3]) -> Result<[u32; 3], DomainError> {
    let red0 = f32_to_binary16_bits_rte(pixel0[0])?;
    let green0 = f32_to_binary16_bits_rte(pixel0[1])?;
    let blue0 = f32_to_binary16_bits_rte(pixel0[2])?;
    let red1 = f32_to_binary16_bits_rte(pixel1[0])?;
    let green1 = f32_to_binary16_bits_rte(pixel1[1])?;
    let blue1 = f32_to_binary16_bits_rte(pixel1[2])?;
    Ok([
        u32::from(red0) | (u32::from(green0) << 16),
        u32::from(blue0) | (u32::from(red1) << 16),
        u32::from(green1) | (u32::from(blue1) << 16),
    ])
}

pub fn unpack_rgb_pair_words(words: [u32; 3]) -> ([f32; 3], [f32; 3]) {
    let red0 = binary16_bits_to_f32((words[0] & 0xffff) as u16);
    let green0 = binary16_bits_to_f32((words[0] >> 16) as u16);
    let blue0 = binary16_bits_to_f32((words[1] & 0xffff) as u16);
    let red1 = binary16_bits_to_f32((words[1] >> 16) as u16);
    let green1 = binary16_bits_to_f32((words[2] & 0xffff) as u16);
    let blue1 = binary16_bits_to_f32((words[2] >> 16) as u16);
    ([red0, green0, blue0], [red1, green1, blue1])
}

pub fn pack_rgb_image16(rgb: &[[f32; 3]], cancel: &CancelToken) -> Result<Vec<u32>, DomainError> {
    cancel.check()?;
    let words_len = image16_packed_words(rgb.len())?;
    let mut out = Vec::new();
    out.try_reserve_exact(words_len)
        .map_err(|_| alloc("image16 pack reserve"))?;
    let pairs = image16_pair_count(rgb.len())?;
    for pair in 0..pairs {
        if pair.is_multiple_of(256) {
            cancel.check()?;
        }
        let pixel_index0 = pair * 2;
        let pixel0 = rgb[pixel_index0];
        let pixel1 = if pixel_index0 + 1 < rgb.len() {
            rgb[pixel_index0 + 1]
        } else {
            [0.0, 0.0, 0.0]
        };
        let pair_words = pack_rgb_pair_words(pixel0, pixel1)?;
        out.extend_from_slice(&pair_words);
    }
    if out.len() != words_len || out.capacity() != words_len {
        return Err(alloc("image16 pack length/capacity guard"));
    }
    // Odd-tail pad must be an all-zero pixel in the high halves of the last
    // pair (`rgb_format.slang` zero fill for inactive partner).
    if rgb.len() % 2 == 1 {
        let base = (pairs - 1) * 3;
        let (_p0, p1) = unpack_rgb_pair_words([out[base], out[base + 1], out[base + 2]]);
        if p1 != [0.0, 0.0, 0.0] {
            return Err(range("image16 odd-tail pad must decode to zero RGB"));
        }
    }
    Ok(out)
}

pub fn unpack_rgb_image16(
    words: &[u32],
    pixel_count: usize,
    cancel: &CancelToken,
) -> Result<Vec<[f32; 3]>, DomainError> {
    cancel.check()?;
    let expect = image16_packed_words(pixel_count)?;
    if words.len() != expect {
        return Err(invalid("image16 unpack word length mismatch"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(pixel_count)
        .map_err(|_| alloc("image16 unpack reserve"))?;
    let pairs = image16_pair_count(pixel_count)?;
    for pair in 0..pairs {
        if pair.is_multiple_of(256) {
            cancel.check()?;
        }
        let base = pair * 3;
        let (pixel0, pixel1) =
            unpack_rgb_pair_words([words[base], words[base + 1], words[base + 2]]);
        let pixel_index0 = pair * 2;
        if pixel_index0 < pixel_count {
            out.push(pixel0);
        }
        if pixel_index0 + 1 < pixel_count {
            out.push(pixel1);
        }
    }
    if out.len() != pixel_count || out.capacity() != pixel_count {
        return Err(alloc("image16 unpack length/capacity guard"));
    }
    Ok(out)
}

/// Project rendered RGB through the selected storage kind for native loss.
///
/// `Fp32` returns the source ownership without packing. `Fp16Packed` packs with
/// RTE, then widens into a decoded bridge counted in `host_peak_bytes`.
pub fn prepare_render_rgb_for_native_loss(
    storage: NativeImageStorageKind,
    rgb: Vec<[f32; 3]>,
    budget: NativeImage16Budget,
    cancel: &CancelToken,
) -> Result<PreparedNativeRenderRgb, DomainError> {
    cancel.check()?;
    match storage {
        NativeImageStorageKind::Fp32 => {
            let retained = admit_render_fp32(rgb.capacity(), budget)?;
            Ok(PreparedNativeRenderRgb {
                storage,
                decoded: rgb,
                packed: None,
                bounds: None,
                retained_host_bytes: retained,
                host_peak_bytes: retained,
            })
        }
        NativeImageStorageKind::Fp16Packed => {
            let bounds = admit_render_image16(&rgb, budget, cancel)?;
            let packed = pack_rgb_image16(&rgb, cancel)?;
            let decoded = unpack_rgb_image16(&packed, rgb.len(), cancel)?;
            let retained = bounds
                .packed_bytes
                .checked_add(bounds.decoded_bridge_bytes)
                .ok_or_else(|| range("image16 retained overflow"))?;
            if decoded.capacity() != rgb.len()
                || packed.capacity() != image16_packed_words(rgb.len())?
            {
                return Err(alloc("image16 prepare capacity guard"));
            }
            Ok(PreparedNativeRenderRgb {
                storage,
                decoded,
                packed: Some(packed),
                bounds: Some(bounds),
                retained_host_bytes: retained,
                host_peak_bytes: bounds.host_peak_bytes,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owner_projection_matches_packed_round_trip_without_reallocating() {
        let cancel = CancelToken::new();
        let source = vec![
            [-0.0, IMAGE16_NORMAL_MAX, -IMAGE16_NORMAL_MAX],
            [
                IMAGE16_NORMAL_MIN,
                f32::from_bits(0x3380_0000),
                2.0_f32.powi(-25),
            ],
            [
                1.0 + 2.0_f32.powi(-11),
                1.0 + 3.0 * 2.0_f32.powi(-11),
                -0.01789,
            ],
        ];
        let budget = NativeImage16Budget::default();
        let packed = prepare_render_rgb_for_native_loss(
            NativeImageStorageKind::Fp16Packed,
            source.clone(),
            budget,
            &cancel,
        )
        .unwrap();
        for (storage, expected) in [
            (NativeImageStorageKind::Fp32, source.as_slice()),
            (
                NativeImageStorageKind::Fp16Packed,
                packed.decoded.as_slice(),
            ),
        ] {
            let mut rgb = source.clone();
            let pointer = rgb.as_ptr();
            let capacity = rgb.capacity();
            project_render_rgb_in_place(storage, &mut rgb, budget, &cancel).unwrap();
            assert_eq!(rgb.as_ptr(), pointer);
            assert_eq!(rgb.capacity(), capacity);
            assert!(
                rgb.as_flattened()
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(expected.as_flattened().iter().map(|value| value.to_bits()))
            );
        }
    }

    #[test]
    fn owner_projection_reports_first_invalid_channel_without_rounding_input() {
        let cancel = CancelToken::new();
        let budget = NativeImage16Budget::default();
        for (value, reason) in [
            (65505.0, "exceeds finite binary16 range"),
            (f32::NEG_INFINITY, "must be finite"),
            (f32::NAN, "must be finite"),
        ] {
            let mut rgb = vec![[0.1, 0.2, 0.3], [0.4, value, f32::INFINITY], [65505.0; 3]];
            let error = project_render_rgb_in_place(
                NativeImageStorageKind::Fp16Packed,
                &mut rgb,
                budget,
                &cancel,
            )
            .unwrap_err();
            assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
            assert_eq!(error.message(), format!("image16 render[1].1 {reason}"));
            assert_eq!(
                error.context_value(ContextKey::Actual),
                Some(value.to_string().as_str())
            );
            assert_eq!(rgb[0], [0.1, 0.2, 0.3]);
            assert_eq!(rgb[1][1].to_bits(), value.to_bits());
        }
    }
}
