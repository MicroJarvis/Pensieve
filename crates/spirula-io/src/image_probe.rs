//! Image size probe and decode helpers (P3-F02 / C-DATA-07).
//!
//! Formats: PNG, JPEG, BMP, TGA, TIFF, EXR. Pixel and encoded-byte budgets
//! are enforced before allocating decoded buffers. Preferred path: magic /
//! header size; TGA (weak magic) uses `image` dimension probe after the
//! encoded-byte cap without retaining pixels.

use std::fs;
use std::io::Cursor;
use std::io::Read;
use std::path::Path;

use image::ImageDecoder;
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};

use crate::image_orient::{MAX_ENCODED_BYTES, MAX_IMAGE_PIXELS};

/// Chunk size for streaming header probes (JPEG SOF scan / capped formats).
const PROBE_READ_CHUNK: usize = 64 * 1024;

fn err(code: ErrorCode, field: &str, msg: impl Into<String>) -> DomainError {
    DomainError::try_new(code, msg)
        .expect("msg")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

/// Reject zero / oversize dimensions before decode or destination allocation.
pub fn ensure_pixel_budget(w: u32, h: u32) -> Result<(), DomainError> {
    let n = u64::from(w).saturating_mul(u64::from(h));
    if w == 0 || h == 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "image_size",
            format!("positive dimensions required, got {w}x{h}"),
        ));
    }
    if n > MAX_IMAGE_PIXELS {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "image_size",
            format!("{w}x{h} exceeds MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})"),
        ));
    }
    Ok(())
}

pub(crate) fn ensure_encoded_budget(len: usize) -> Result<(), DomainError> {
    if (len as u64) > MAX_ENCODED_BYTES {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "encoded_bytes",
            format!("{len} exceeds MAX_ENCODED_BYTES ({MAX_ENCODED_BYTES})"),
        ));
    }
    Ok(())
}

fn supported_ext(path: &Path) -> Result<(), DomainError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "png" | "jpg" | "jpeg" | "bmp" | "tga" | "tif" | "tiff" | "exr" => Ok(()),
        "" => Err(err(
            ErrorCode::UnsupportedFormat,
            "path",
            "missing image extension (supported: png, jpg, jpeg, bmp, tga, tif, tiff, exr)",
        )),
        other => Err(err(
            ErrorCode::UnsupportedFormat,
            "path",
            format!("unsupported image extension .{other} in P3-F02"),
        )),
    }
}

/// Read a path with an encoded-byte cap (size checked before full read).
pub fn read_image_bytes_capped(path: &Path) -> Result<Vec<u8>, DomainError> {
    let meta = fs::metadata(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            err(
                ErrorCode::NotFound,
                "path",
                format!("missing {}", path.display()),
            )
        } else {
            err(
                ErrorCode::ReadFailed,
                "path",
                format!("stat {}: {e}", path.display()),
            )
        }
    })?;
    let len = meta.len();
    if len > MAX_ENCODED_BYTES {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "encoded_bytes",
            format!("{len} exceeds MAX_ENCODED_BYTES ({MAX_ENCODED_BYTES})"),
        ));
    }
    let mut f = fs::File::open(path).map_err(|e| {
        err(
            ErrorCode::ReadFailed,
            "path",
            format!("open {}: {e}", path.display()),
        )
    })?;
    let mut buf = Vec::with_capacity(len as usize);
    f.by_ref()
        .take(MAX_ENCODED_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| {
            err(
                ErrorCode::ReadFailed,
                "path",
                format!("read {}: {e}", path.display()),
            )
        })?;
    ensure_encoded_budget(buf.len())?;
    Ok(buf)
}

pub fn probe_image_size(path: &Path) -> Result<(u32, u32), DomainError> {
    supported_ext(path)?;
    let bytes = read_image_bytes_capped(path)?;
    let hint = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    probe_image_size_bytes_hinted(&bytes, hint.as_deref())
}

pub fn probe_image_size_bytes(bytes: &[u8]) -> Result<(u32, u32), DomainError> {
    probe_image_size_bytes_hinted(bytes, None)
}

pub(crate) fn probe_image_size_bytes_hinted(
    bytes: &[u8],
    ext_hint: Option<&str>,
) -> Result<(u32, u32), DomainError> {
    ensure_encoded_budget(bytes.len())?;
    let (w, h) = if is_png(bytes) {
        probe_png_ihdr(bytes)?
    } else if is_jpeg(bytes) {
        probe_jpeg_sof(bytes)?
    } else if is_bmp(bytes) {
        probe_bmp_header(bytes)?
    } else if is_exr(bytes) || is_tiff(bytes) {
        probe_via_image_decoder(bytes, None)?
    } else {
        // TGA lacks a reliable magic; use extension hint or guess.
        probe_via_image_decoder(bytes, ext_hint)?
    };
    ensure_pixel_budget(w, h)?;
    Ok((w, h))
}

pub(crate) fn is_png(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && bytes[..8] == [137, 80, 78, 71, 13, 10, 26, 10]
}

pub(crate) fn is_jpeg(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8
}

fn is_bmp(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes[0] == b'B' && bytes[1] == b'M'
}

fn is_exr(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[..4] == [0x76, 0x2f, 0x31, 0x01]
}

fn is_tiff(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && ((bytes[0] == b'I' && bytes[1] == b'I' && bytes[2] == 42 && bytes[3] == 0)
            || (bytes[0] == b'M' && bytes[1] == b'M' && bytes[2] == 0 && bytes[3] == 42))
}

pub(crate) fn probe_png_ihdr(bytes: &[u8]) -> Result<(u32, u32), DomainError> {
    if bytes.len() < 24 {
        return Err(err(
            ErrorCode::MalformedRecord,
            "png",
            "truncated PNG header",
        ));
    }
    if &bytes[12..16] != b"IHDR" {
        return Err(err(ErrorCode::MalformedRecord, "png", "missing IHDR chunk"));
    }
    let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    Ok((w, h))
}

pub(crate) fn probe_bmp_header(bytes: &[u8]) -> Result<(u32, u32), DomainError> {
    // BITMAPFILEHEADER (14) + DIB header size at offset 14.
    if bytes.len() < 18 {
        return Err(err(
            ErrorCode::MalformedRecord,
            "bmp",
            "truncated BMP header",
        ));
    }
    let dib = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    let (w, h) = if dib == 12 {
        // BITMAPCOREHEADER: width/height are u16
        if bytes.len() < 26 {
            return Err(err(
                ErrorCode::MalformedRecord,
                "bmp",
                "truncated BITMAPCOREHEADER",
            ));
        }
        let w = u32::from(u16::from_le_bytes([bytes[18], bytes[19]]));
        let h = u32::from(u16::from_le_bytes([bytes[20], bytes[21]]));
        (w, h)
    } else if dib >= 40 {
        // BITMAPINFOHEADER (and later): width i32, height i32
        if bytes.len() < 26 {
            return Err(err(
                ErrorCode::MalformedRecord,
                "bmp",
                "truncated BITMAPINFOHEADER",
            ));
        }
        let w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]).unsigned_abs();
        if w <= 0 {
            return Err(err(
                ErrorCode::MalformedRecord,
                "bmp",
                format!("non-positive BMP width {w}"),
            ));
        }
        (w as u32, h)
    } else {
        // Unknown/short DIB schema: fall back to safe decoder dimension probe.
        return probe_via_image_decoder(bytes, Some("bmp"));
    };
    if w == 0 || h == 0 {
        return Err(err(
            ErrorCode::MalformedRecord,
            "bmp",
            format!("non-positive BMP size {w}x{h}"),
        ));
    }
    Ok((w, h))
}

pub(crate) fn probe_jpeg_sof(bytes: &[u8]) -> Result<(u32, u32), DomainError> {
    let mut i = 2usize;
    while i + 3 < bytes.len() {
        if bytes[i] != 0xFF {
            return Err(err(
                ErrorCode::MalformedRecord,
                "jpeg",
                "expected marker 0xFF",
            ));
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if i + 1 >= bytes.len() {
            return Err(err(
                ErrorCode::MalformedRecord,
                "jpeg",
                "truncated segment length",
            ));
        }
        let seglen = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
        if seglen < 2 || i + seglen > bytes.len() {
            return Err(err(
                ErrorCode::MalformedRecord,
                "jpeg",
                "invalid segment length",
            ));
        }
        let seg = &bytes[i + 2..i + seglen];
        i += seglen;
        let is_sof = matches!(
            marker,
            0xC0 | 0xC1
                | 0xC2
                | 0xC3
                | 0xC5
                | 0xC6
                | 0xC7
                | 0xC9
                | 0xCA
                | 0xCB
                | 0xCD
                | 0xCE
                | 0xCF
        );
        if is_sof {
            if seg.len() < 5 {
                return Err(err(ErrorCode::MalformedRecord, "jpeg", "truncated SOF"));
            }
            let h = u16::from_be_bytes([seg[1], seg[2]]) as u32;
            let w = u16::from_be_bytes([seg[3], seg[4]]) as u32;
            return Ok((w, h));
        }
    }
    Err(err(
        ErrorCode::MalformedRecord,
        "jpeg",
        "SOF dimensions not found",
    ))
}

fn probe_via_image_decoder(
    bytes: &[u8],
    ext_hint: Option<&str>,
) -> Result<(u32, u32), DomainError> {
    let mut reader = image::ImageReader::new(Cursor::new(bytes));
    if matches!(ext_hint, Some("tga")) {
        reader.set_format(image::ImageFormat::Tga);
    } else {
        reader = reader.with_guessed_format().map_err(|e| {
            err(
                ErrorCode::UnsupportedFormat,
                "image",
                format!("cannot guess format: {e}"),
            )
        })?;
    }
    let decoder = reader.into_decoder().map_err(|e| {
        err(
            ErrorCode::DecodeFailed,
            "image",
            format!("dimension probe failed: {e}"),
        )
    })?;
    Ok(decoder.dimensions())
}

/// Decoded RGB payload — dtype matches on-disk / DataManager probe.
#[derive(Clone, Debug)]
pub enum DecodedRgb {
    U8 {
        width: u32,
        height: u32,
        rgb: Vec<u8>,
    },
    U16 {
        width: u32,
        height: u32,
        rgb: Vec<u16>,
    },
    F32 {
        width: u32,
        height: u32,
        rgb: Vec<f32>,
    },
}

/// Decode to interleaved RGB8 for orientation bake / LDR callers.
pub fn decode_rgb8(path: &Path) -> Result<(u32, u32, Vec<u8>), DomainError> {
    supported_ext(path)?;
    let bytes = read_image_bytes_capped(path)?;
    let hint = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    decode_rgb8_bytes_hinted(&bytes, hint.as_deref())
}

pub fn decode_rgb8_bytes(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), DomainError> {
    decode_rgb8_bytes_hinted(bytes, None)
}

/// Decode RGB8 with an optional lowercase extension hint.
///
/// TGA has no reliable magic; callers that already know the path/extension
/// must pass `Some("tga")` (same as [`decode_rgb8`]).
pub fn decode_rgb8_bytes_hinted(
    bytes: &[u8],
    ext_hint: Option<&str>,
) -> Result<(u32, u32, Vec<u8>), DomainError> {
    let (w, h, rgb, _) = decode_rgb8_bytes_hinted_source(bytes, ext_hint)?;
    Ok((w, h, rgb))
}

pub(crate) fn decode_rgb8_bytes_hinted_source(
    bytes: &[u8],
    ext_hint: Option<&str>,
) -> Result<(u32, u32, Vec<u8>, bool), DomainError> {
    let (w, h) = probe_image_size_bytes_hinted(bytes, ext_hint)?;
    let (decoded_w, decoded_h, pixels, source_rgb8) = if is_jpeg(bytes) {
        match crate::stb_image_nrp::load_from_memory(
            bytes,
            3,
            &crate::stb_image_nrp::LoadOptions::default(),
        ) {
            Ok(loaded) => {
                if loaded.x < 0 || loaded.y < 0 {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "image",
                        "stb_image returned negative dimensions",
                    ));
                }
                (loaded.x as u32, loaded.y as u32, loaded.data, true)
            }
            // Keep the existing image decoder as a compatibility fallback for
            // legacy JPEGs that the scalar stb_image port refuses. The frozen
            // 000240.jpg path succeeds through stb_image and remains bytewise
            // checked against the C++ reference.
            Err(_) => {
                let img = load_dynamic(bytes, ext_hint)?;
                let source_rgb8 = matches!(img, image::DynamicImage::ImageRgb8(_));
                let rgb = img.into_rgb8();
                (rgb.width(), rgb.height(), rgb.into_raw(), source_rgb8)
            }
        }
    } else {
        let img = load_dynamic(bytes, ext_hint)?;
        let source_rgb8 = matches!(img, image::DynamicImage::ImageRgb8(_));
        let rgb = img.into_rgb8();
        (rgb.width(), rgb.height(), rgb.into_raw(), source_rgb8)
    };
    if decoded_w != w || decoded_h != h {
        return Err(err(
            ErrorCode::MalformedRecord,
            "image",
            format!(
                "decode size {}x{} != header {}x{}",
                decoded_w, decoded_h, w, h
            ),
        ));
    }
    Ok((w, h, pixels, source_rgb8))
}

pub(crate) fn load_dynamic(
    bytes: &[u8],
    ext_hint: Option<&str>,
) -> Result<image::DynamicImage, DomainError> {
    if matches!(ext_hint, Some("tga")) {
        let mut reader = image::ImageReader::new(Cursor::new(bytes));
        reader.set_format(image::ImageFormat::Tga);
        return reader.decode().map_err(|e| {
            err(
                ErrorCode::DecodeFailed,
                "image",
                format!("decode failed: {e}"),
            )
        });
    }
    image::load_from_memory(bytes).map_err(|e| {
        err(
            ErrorCode::DecodeFailed,
            "image",
            format!("decode failed: {e}"),
        )
    })
}

/// Probe dtype then decode: float DynamicImage → F32; 16-bit → U16; else U8.
pub fn decode_rgb_auto_bytes(bytes: &[u8]) -> Result<DecodedRgb, DomainError> {
    let (w, h) = probe_image_size_bytes(bytes)?;
    let img = image::load_from_memory(bytes).map_err(|e| {
        err(
            ErrorCode::DecodeFailed,
            "image",
            format!("decode failed: {e}"),
        )
    })?;
    use image::DynamicImage;
    match img {
        DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_) => {
            let rgb = img.to_rgb32f();
            if rgb.width() != w || rgb.height() != h {
                return Err(err(
                    ErrorCode::MalformedRecord,
                    "image",
                    "decode size mismatch",
                ));
            }
            Ok(DecodedRgb::F32 {
                width: rgb.width(),
                height: rgb.height(),
                rgb: rgb.into_raw(),
            })
        }
        DynamicImage::ImageLuma16(_)
        | DynamicImage::ImageLumaA16(_)
        | DynamicImage::ImageRgb16(_)
        | DynamicImage::ImageRgba16(_) => {
            let rgb = img.to_rgb16();
            if rgb.width() != w || rgb.height() != h {
                return Err(err(
                    ErrorCode::MalformedRecord,
                    "image",
                    "decode size mismatch",
                ));
            }
            Ok(DecodedRgb::U16 {
                width: rgb.width(),
                height: rgb.height(),
                rgb: rgb.into_raw(),
            })
        }
        other => {
            let rgb = other.to_rgb8();
            if rgb.width() != w || rgb.height() != h {
                return Err(err(
                    ErrorCode::MalformedRecord,
                    "image",
                    "decode size mismatch",
                ));
            }
            Ok(DecodedRgb::U8 {
                width: rgb.width(),
                height: rgb.height(),
                rgb: rgb.into_raw(),
            })
        }
    }
}

pub fn decode_rgb_auto(path: &Path) -> Result<DecodedRgb, DomainError> {
    supported_ext(path)?;
    let bytes = read_image_bytes_capped(path)?;
    let hint = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    if matches!(hint.as_deref(), Some("tga")) {
        let (w, h, rgb) = decode_rgb8_bytes_hinted(&bytes, hint.as_deref())?;
        return Ok(DecodedRgb::U8 {
            width: w,
            height: h,
            rgb,
        });
    }
    decode_rgb_auto_bytes(&bytes)
}

/// Streaming dimension probe with caller-owned temporary capacity accounting.
///
/// `ensure_capacity(n)` must make room for an `n`-byte live scratch Vec and is
/// invoked before each growth. `max_bytes` caps how much of the file may be
/// read (derived from the caller's remaining load budget). Cancellation is
/// observed between chunk reads. Does not retain the whole file when a short
/// header (PNG IHDR / JPEG SOF / BMP) is enough.
pub fn probe_image_size_streaming(
    path: &Path,
    max_bytes: u64,
    cancel: Option<&CancelToken>,
    mut ensure_capacity: impl FnMut(usize) -> Result<(), DomainError>,
) -> Result<(u32, u32), DomainError> {
    if let Some(token) = cancel {
        token.check()?;
    }
    supported_ext(path)?;
    let meta = fs::metadata(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            err(
                ErrorCode::NotFound,
                "path",
                format!("missing {}", path.display()),
            )
        } else {
            err(
                ErrorCode::ReadFailed,
                "path",
                format!("stat {}: {e}", path.display()),
            )
        }
    })?;
    let file_len = meta.len();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut file = fs::File::open(path).map_err(|e| {
        err(
            ErrorCode::ReadFailed,
            "path",
            format!("open {}: {e}", path.display()),
        )
    })?;

    if file_len > MAX_ENCODED_BYTES {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "encoded_bytes",
            format!("{file_len} exceeds MAX_ENCODED_BYTES ({MAX_ENCODED_BYTES})"),
        ));
    }
    let max_total = file_len.min(max_bytes);
    if max_total == 0 && file_len > 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "image_probe",
            "no remaining load budget for image header probe",
        ));
    }

    let mut buf = Vec::new();
    let mut admitted_cap = 0usize;
    let mut read_more = |file: &mut fs::File, buf: &mut Vec<u8>| -> Result<usize, DomainError> {
        if let Some(token) = cancel {
            token.check()?;
        }
        if (buf.len() as u64) >= max_total {
            if file_len > max_total {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "image_probe",
                    format!("image header probe exhausted byte budget ({max_total})"),
                ));
            }
            return Ok(0);
        }
        let room = (max_total as usize)
            .saturating_sub(buf.len())
            .min(PROBE_READ_CHUNK);
        if room == 0 {
            return Ok(0);
        }
        let need = buf.len() + room;
        let additional = need.saturating_sub(buf.len());
        if need > admitted_cap {
            ensure_capacity(need)?;
            admitted_cap = need;
        }
        if additional > 0 {
            buf.try_reserve_exact(additional).map_err(|_| {
                err(
                    ErrorCode::ValueOutOfRange,
                    "image_probe",
                    "image probe scratch reservation failed",
                )
            })?;
        }
        let cap = buf.capacity();
        if cap < need {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "image_probe",
                format!("probe capacity {cap} below need {need}"),
            ));
        }
        if cap > admitted_cap {
            ensure_capacity(cap)?;
            admitted_cap = cap;
        }
        let start = buf.len();
        buf.resize(need, 0);
        let n = file.read(&mut buf[start..need]).map_err(|e| {
            err(
                ErrorCode::ReadFailed,
                "path",
                format!("read {}: {e}", path.display()),
            )
        })?;
        buf.truncate(start + n);
        if let Some(token) = cancel {
            token.check()?;
        }
        Ok(n)
    };

    let result = (|| -> Result<(u32, u32), DomainError> {
        match ext.as_str() {
            "png" => {
                while buf.len() < 24 {
                    let n = read_more(&mut file, &mut buf)?;
                    if n == 0 {
                        break;
                    }
                }
                if !is_png(&buf) {
                    return Err(err(ErrorCode::MalformedRecord, "png", "not a PNG stream"));
                }
                let (w, h) = probe_png_ihdr(&buf)?;
                ensure_pixel_budget(w, h)?;
                Ok((w, h))
            }
            "jpg" | "jpeg" => {
                while buf.len() < 2 {
                    let n = read_more(&mut file, &mut buf)?;
                    if n == 0 {
                        break;
                    }
                }
                if !is_jpeg(&buf) {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "jpeg",
                        "missing JPEG SOI magic",
                    ));
                }
                loop {
                    match probe_jpeg_sof(&buf) {
                        Ok((w, h)) => {
                            ensure_pixel_budget(w, h)?;
                            return Ok((w, h));
                        }
                        Err(e) if e.code() == ErrorCode::MalformedRecord => {
                            let n = read_more(&mut file, &mut buf)?;
                            if n == 0 {
                                return Err(e);
                            }
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            "bmp" => {
                while buf.len() < 26 {
                    let n = read_more(&mut file, &mut buf)?;
                    if n == 0 {
                        break;
                    }
                }
                if !is_bmp(&buf) {
                    return Err(err(ErrorCode::MalformedRecord, "bmp", "not a BMP stream"));
                }
                let (w, h) = probe_bmp_header(&buf)?;
                ensure_pixel_budget(w, h)?;
                Ok((w, h))
            }
            "tga" | "tif" | "tiff" | "exr" => {
                if file_len > max_total {
                    return Err(err(
                        ErrorCode::ValueOutOfRange,
                        "image_probe",
                        format!(
                            "{ext} probe needs up to {file_len} encoded bytes; budget allows {max_total}"
                        ),
                    ));
                }
                while (buf.len() as u64) < file_len.min(max_total) {
                    let n = read_more(&mut file, &mut buf)?;
                    if n == 0 {
                        break;
                    }
                }
                ensure_encoded_budget(buf.len())?;
                let (w, h) = probe_image_size_bytes_hinted(&buf, Some(ext.as_str()))?;
                Ok((w, h))
            }
            _ => Err(err(
                ErrorCode::UnsupportedFormat,
                "path",
                format!("unsupported image extension .{ext} in P3-F02"),
            )),
        }
    })();
    match result {
        Ok(size) => Ok(size),
        Err(e) => Err(e
            .with_context(ContextKey::Path, path.display().to_string())
            .expect("image probe path context")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn rejects_unsupported_extension() {
        let e = probe_image_size(Path::new("x.webp")).unwrap_err();
        assert_eq!(e.code(), ErrorCode::UnsupportedFormat);
    }

    #[test]
    fn rejects_oversized_png_ihdr_without_decode() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        bytes.extend_from_slice(&13u32.to_be_bytes());
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&50_000u32.to_be_bytes());
        bytes.extend_from_slice(&50_000u32.to_be_bytes());
        bytes.extend_from_slice(&[8, 2, 0, 0, 0]);
        let e = probe_image_size_bytes(&bytes).unwrap_err();
        assert_eq!(e.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn rejects_encoded_budget() {
        let mut huge = vec![0xFFu8, 0xD8];
        huge.resize((MAX_ENCODED_BYTES as usize) + 1, 0);
        let e = probe_image_size_bytes(&huge).unwrap_err();
        assert_eq!(e.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn bmp_coreheader_1x1_probes_correct_size() {
        // Valid 1x1 24-bit BITMAPCOREHEADER (DIB size 12).
        let mut bmp = Vec::new();
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&30u32.to_le_bytes());
        bmp.extend_from_slice(&[0; 4]);
        bmp.extend_from_slice(&26u32.to_le_bytes());
        bmp.extend_from_slice(&12u32.to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&24u16.to_le_bytes());
        bmp.extend_from_slice(&[10, 20, 30, 0]);
        let decoded = image::load_from_memory(&bmp).expect("image crate CORE");
        assert_eq!((decoded.width(), decoded.height()), (1, 1));
        assert_eq!(probe_image_size_bytes(&bmp).unwrap(), (1, 1));
    }

    #[test]
    fn bmp_infoheader_and_oversize_reject() {
        // Minimal BITMAPINFOHEADER 1x1 (DIB size 40) — dimensions only; may not
        // decode, but probe must read 1x1.
        let mut bmp = vec![0u8; 54];
        bmp[0] = b'B';
        bmp[1] = b'M';
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&1i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&1i32.to_le_bytes());
        assert_eq!(probe_image_size_bytes(&bmp).unwrap(), (1, 1));

        // Oversize INFO width/height rejected before decode.
        let mut huge = bmp.clone();
        huge[18..22].copy_from_slice(&50_000i32.to_le_bytes());
        huge[22..26].copy_from_slice(&50_000i32.to_le_bytes());
        let e = probe_image_size_bytes(&huge).unwrap_err();
        assert_eq!(e.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn decode_rgb_auto_preserves_luma_a16_and_float_tiff() {
        let la =
            image::ImageBuffer::<image::LumaA<u16>, Vec<u16>>::from_raw(1, 1, vec![1000, 65535])
                .unwrap();
        let mut out = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageLumaA16(la)
            .write_to(&mut out, image::ImageFormat::Png)
            .unwrap();
        match decode_rgb_auto_bytes(out.get_ref()).unwrap() {
            DecodedRgb::U16 { width, height, rgb } => {
                assert_eq!((width, height), (1, 1));
                assert_eq!(rgb, vec![1000, 1000, 1000]);
            }
            other => panic!("expected U16, got {other:?}"),
        }

        let tif =
            image::ImageBuffer::<image::Rgb<f32>, Vec<f32>>::from_raw(1, 1, vec![2.5, 0.5, 0.25])
                .unwrap();
        let mut tf = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb32F(tif)
            .write_to(&mut tf, image::ImageFormat::Tiff)
            .unwrap();
        match decode_rgb_auto_bytes(tf.get_ref()).unwrap() {
            DecodedRgb::F32 { width, height, rgb } => {
                assert_eq!((width, height), (1, 1));
                assert!((rgb[0] - 2.5).abs() < 1e-5);
                assert!((rgb[1] - 0.5).abs() < 1e-5);
                assert!((rgb[2] - 0.25).abs() < 1e-5);
            }
            other => panic!("expected F32, got {other:?}"),
        }
    }

    #[test]
    fn u32_max_dims_reject_before_alloc() {
        let e = ensure_pixel_budget(u32::MAX, u32::MAX).unwrap_err();
        assert_eq!(e.code(), ErrorCode::ValueOutOfRange);
    }

    fn jpeg_soi_com_then_sof(pad: usize, width: u16, height: u16) -> Vec<u8> {
        assert!(pad <= (u16::MAX as usize) - 2);
        let mut bytes = vec![0xFFu8, 0xD8];
        let seglen = 2 + pad;
        bytes.push(0xFF);
        bytes.push(0xFE);
        bytes.extend_from_slice(&(seglen as u16).to_be_bytes());
        bytes.resize(bytes.len() + pad, 0x41);
        bytes.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 0x08]);
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&[0x01, 0x01, 0x11, 0x00]);
        bytes
    }

    #[test]
    fn streaming_rejects_jpeg_without_soi_magic() {
        let h = crate::TempHarness::new().unwrap();
        let path = h.path().join("fake.jpg");
        let mut bytes = vec![0x00u8, 0x00, 0xFF, 0xC0, 0x00, 0x0B, 0x08];
        bytes.extend_from_slice(&48u16.to_be_bytes());
        bytes.extend_from_slice(&64u16.to_be_bytes());
        bytes.extend_from_slice(&[0x01, 0x01, 0x11, 0x00]);
        std::fs::write(&path, &bytes).unwrap();
        let err =
            probe_image_size_streaming(&path, MAX_ENCODED_BYTES, None, |_| Ok(())).unwrap_err();
        assert_eq!(err.code(), ErrorCode::MalformedRecord);
        assert!(
            format!("{err}").contains("SOI"),
            "expected SOI magic failure, got {err}"
        );
    }

    #[test]
    fn streaming_jpeg_grows_across_chunks_and_refuses_short_budget() {
        let h = crate::TempHarness::new().unwrap();
        let path = h.path().join("padded.jpg");
        let pad = PROBE_READ_CHUNK - 6;
        let bytes = jpeg_soi_com_then_sof(pad, 64, 48);
        assert!(bytes.len() > PROBE_READ_CHUNK);
        std::fs::write(&path, &bytes).unwrap();

        let mut peaks = Vec::new();
        let (w, hgt) = probe_image_size_streaming(&path, bytes.len() as u64, None, |n| {
            peaks.push(n);
            Ok(())
        })
        .unwrap();
        assert_eq!((w, hgt), (64, 48));
        assert!(
            peaks.iter().any(|&n| n > PROBE_READ_CHUNK),
            "expected multi-chunk growth admissions, got {peaks:?}"
        );

        let short = (PROBE_READ_CHUNK as u64) / 2;
        let err = probe_image_size_streaming(&path, short, None, |_| Ok(())).unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn streaming_png_budget_exhaustion_differs_from_truncation() {
        let h = crate::TempHarness::new().unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        bytes.extend_from_slice(&13u32.to_be_bytes());
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&64u32.to_be_bytes());
        bytes.extend_from_slice(&48u32.to_be_bytes());
        bytes.extend_from_slice(&[8, 2, 0, 0, 0]);
        bytes.resize(4096, 0x5A);

        let padded = h.path().join("padded.png");
        std::fs::write(&padded, &bytes).unwrap();
        let budget_err = probe_image_size_streaming(&padded, 16, None, |_| Ok(())).unwrap_err();
        assert_eq!(budget_err.code(), ErrorCode::ValueOutOfRange);

        let trunc = h.path().join("trunc.png");
        std::fs::write(&trunc, &bytes[..16]).unwrap();
        let trunc_err =
            probe_image_size_streaming(&trunc, MAX_ENCODED_BYTES, None, |_| Ok(())).unwrap_err();
        assert_eq!(trunc_err.code(), ErrorCode::MalformedRecord);
    }

    #[test]
    fn tga_bytes_require_ext_hint() {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/images/tiny_2x2.tga");
        let b = std::fs::read(&path).unwrap();
        let (w, h, rgb) = decode_rgb8_bytes_hinted(&b, Some("tga")).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgb.len(), 12);
        // TGA lacks reliable magic: unhinted byte decode must not be the prepare path.
        assert!(
            decode_rgb8_bytes(&b).is_err(),
            "unhinted TGA bytes must fail so path/extension hint stays required"
        );
        assert_eq!(decode_rgb8(&path).unwrap(), (w, h, rgb));
    }
}
