//! Strict PlayCanvas Spatially Ordered Gaussians (SOG) I/O.
//!
//! This adapter reads standard SOG v2 and v3 bundled ZIPs and unbundled
//! directories. It writes v3 bundled ZIPs by default. The wire format is
//! intentionally separate from [`PackedGaussians`], so a reader validates the
//! complete package before publishing one host-side model.
//!
//! Positions use the SOG symmetric-log transform in the same coordinate frame
//! as a 3DGS PLY. Scales are stored as log-scales in the SOG codebook and are
//! restored to Pensieve's log-scale representation. Both SH codebooks hold
//! raw coefficients in the same units as PackedGaussians. Only a renderer
//! evaluates the DC term as color. SOG is quantized and therefore lossy.

use image::{ExtendedColorType, ImageEncoder, ImageFormat};
use pensieve_core::Cancellation;
use pensieve_engine::{LayoutError, PackedGaussians};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

pub const CURRENT_VERSION: u32 = 3;
pub const SUPPORTED_VERSIONS: &[u32] = &[2, 3];
/// SOG position input/output bound, in scene units.
pub const POSITION_ABS_LIMIT: f32 = 1_000_000.0;
/// Log-scale bound. `exp(±20)` remains finite and useful in FP32.
pub const LOG_SCALE_ABS_LIMIT: f32 = 20.0;
/// SH codebook bound in the gamma-space coefficient domain.
pub const SH_ABS_LIMIT: f32 = 64.0;
/// Finite opacity-logit bound used when SOG represents zero or over-unity mass.
pub const OPACITY_LOGIT_LIMIT: f32 = 32.0;
pub const MAX_COUNT: usize = 16_777_216;
pub const MAX_TEXTURE_DIM: u32 = 16_384;
pub const MAX_ENTRY_BYTES: u64 = 512 * 1024 * 1024;
const MIN_POSITIVE: f32 = 1.0e-30;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SogVersion {
    V2,
    V3,
}
impl SogVersion {
    /// Only higher-order SH uses per-point palette labels (16 bits in v2).
    pub const fn point_limit(self, sh_count: usize) -> usize {
        match self {
            Self::V2 if sh_count > 1 => 65_536,
            _ => MAX_COUNT,
        }
    }

    /// Return the encoder's SH degree without allocating or reading point data.
    pub fn validate_shape(self, n: usize, sh_count: usize) -> Result<u32, SogError> {
        if n == 0 || n > MAX_COUNT {
            return Err(SogError::CountOutOfRange);
        }
        let bands = match sh_count {
            1 => 0,
            4 => 1,
            9 => 2,
            16 => 3,
            25 if self == Self::V3 => 4,
            k => return Err(SogError::UnsupportedShCount(k)),
        };
        if n > self.point_limit(sh_count) {
            return Err(SogError::CountOutOfRange);
        }
        Ok(bands)
    }

    /// Approximate payload before entropy coding. Five base textures, RGB
    /// quantized SH and an optional two/three-byte centroid label. ZIP, JSON,
    /// padding and WebP compression are data-dependent.
    pub fn estimated_bytes(self, n: usize, sh_count: usize) -> u64 {
        let label = match (sh_count, self) {
            (0 | 1, _) => 0,
            (_, Self::V2) => 2,
            (_, Self::V3) => 3,
        };
        let rest = (sh_count.saturating_sub(1) as u64).saturating_mul(3);
        (n as u64).saturating_mul(rest.saturating_add(20 + label))
    }

    pub const fn number(self) -> u32 {
        match self {
            Self::V2 => 2,
            Self::V3 => 3,
        }
    }
}
impl TryFrom<u32> for SogVersion {
    type Error = SogError;
    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            2 => Ok(Self::V2),
            3 => Ok(Self::V3),
            other => Err(SogError::UnsupportedVersion(other)),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SogWriteOptions {
    pub version: SogVersion,
}
impl Default for SogWriteOptions {
    fn default() -> Self {
        Self {
            version: SogVersion::V3,
        }
    }
}

#[derive(Debug)]
pub struct SogRead {
    pub version: SogVersion,
    pub model: PackedGaussians,
    pub count: usize,
    /// Standard SOG model hint. The host model does not retain this hint.
    pub model_kind: Option<String>,
}

#[derive(Debug)]
pub enum SogError {
    Cancelled,
    Io(io::Error),
    Json(serde_json::Error),
    Zip(zip::result::ZipError),
    Image { file: String, message: String },
    InvalidMetadata(&'static str),
    InvalidValue { field: &'static str, index: usize },
    UnsupportedVersion(u32),
    UnsupportedField(&'static str),
    UnsupportedShCount(usize),
    CountOutOfRange,
    DimensionMismatch,
    Truncated,
    DuplicateFile(String),
    UnsafeFileName(String),
    MissingFile(String),
    LossyWebp(String),
    Layout(LayoutError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SogResumeError {
    MissingResumeMetadata,
}

impl std::fmt::Display for SogResumeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingResumeMetadata => {
                f.write_str("SOG does not contain exact training resume metadata")
            }
        }
    }
}

impl std::error::Error for SogResumeError {}

/// SOG is a static, quantized interchange format. It cannot carry optimizer
/// state or the exact checkpoint contract required for resumed training.
pub fn validate_for_exact_training_resume(_bytes: &[u8]) -> Result<(), SogResumeError> {
    Err(SogResumeError::MissingResumeMetadata)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadProgress {
    Reading { bytes: u64, total: u64 },
    Converting { points: usize, total: usize },
}
impl std::fmt::Display for SogError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("SOG operation cancelled"),
            Self::Io(e) => write!(f, "SOG I/O failed: {e}"),
            Self::Json(e) => write!(f, "SOG metadata JSON failed: {e}"),
            Self::Zip(e) => write!(f, "SOG ZIP failed: {e}"),
            Self::Image { file, message } => write!(f, "SOG image {file} failed: {message}"),
            Self::InvalidMetadata(s) => write!(f, "invalid SOG metadata: {s}"),
            Self::InvalidValue { field, index } => {
                write!(f, "invalid SOG value in {field}[{index}]")
            }
            Self::UnsupportedVersion(v) => write!(f, "unsupported SOG version {v}"),
            Self::UnsupportedField(s) => write!(f, "unsupported SOG field {s}"),
            Self::UnsupportedShCount(k) => write!(f, "unsupported SH coefficient count {k}"),
            Self::CountOutOfRange => f.write_str("SOG count is out of range"),
            Self::DimensionMismatch => f.write_str("SOG image dimensions do not agree"),
            Self::Truncated => f.write_str("truncated SOG package"),
            Self::DuplicateFile(s) => write!(f, "duplicate SOG file {s}"),
            Self::UnsafeFileName(s) => write!(f, "unsafe SOG file name {s}"),
            Self::MissingFile(s) => write!(f, "missing SOG file {s}"),
            Self::LossyWebp(s) => write!(f, "SOG asset is not lossless WebP: {s}"),
            Self::Layout(_) => f.write_str("SOG Gaussian layout failed"),
        }
    }
}
impl std::error::Error for SogError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Json(e) => Some(e),
            Self::Zip(e) => Some(e),
            _ => None,
        }
    }
}
impl From<io::Error> for SogError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for SogError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}
impl From<zip::result::ZipError> for SogError {
    fn from(e: zip::result::ZipError) -> Self {
        Self::Zip(e)
    }
}

#[derive(Debug, Deserialize, Serialize)]
struct Meta {
    version: u32,
    count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    means: MeansMeta,
    scales: CodebookMeta,
    quats: FilesMeta,
    sh0: CodebookMeta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    opacity: Option<OpacityMeta>,
    #[serde(default, rename = "shN", skip_serializing_if = "Option::is_none")]
    sh_n: Option<ShNMeta>,
    #[serde(default, rename = "blind", skip_serializing_if = "Option::is_none")]
    blind: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extras: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    comments: Option<Vec<String>>,
}
#[derive(Debug, Deserialize, Serialize)]
struct MeansMeta {
    mins: [f64; 3],
    maxs: [f64; 3],
    files: [String; 2],
}
#[derive(Debug, Deserialize, Serialize)]
struct CodebookMeta {
    codebook: Vec<f64>,
    files: [String; 1],
}
#[derive(Debug, Deserialize, Serialize)]
struct FilesMeta {
    files: [String; 1],
}
#[derive(Debug, Deserialize, Serialize)]
struct OpacityMeta {
    max: f64,
}
#[derive(Debug, Deserialize, Serialize)]
struct ShNMeta {
    count: u64,
    bands: u32,
    codebook: Vec<f64>,
    files: [String; 2],
}

/// Read a bundled `.sog` file or an unbundled directory containing `meta.json`.
pub fn read(path: &Path) -> Result<SogRead, SogError> {
    read_with(path, || Ok(()), |_| Ok(()))
}

pub fn read_with(
    path: &Path,
    mut check: impl FnMut() -> Result<(), SogError>,
    mut progress: impl FnMut(ReadProgress) -> Result<(), SogError>,
) -> Result<SogRead, SogError> {
    if path.is_dir() {
        read_directory_with(path, &mut check, &mut progress)
    } else {
        let total = fs::metadata(path)?.len();
        let mut file = File::open(path)?;
        let capacity = usize::try_from(total).map_err(|_| SogError::CountOutOfRange)?;
        let mut bytes = Vec::with_capacity(capacity);
        let mut chunk = [0u8; 64 * 1024];
        loop {
            check()?;
            let read = file.read(&mut chunk)?;
            if read == 0 {
                break;
            }
            bytes.extend_from_slice(&chunk[..read]);
            progress(ReadProgress::Reading {
                bytes: bytes.len() as u64,
                total,
            })?;
        }
        read_bytes_with(&bytes, &mut check, &mut progress)
    }
}
/// Read a standard bundled SOG ZIP from memory.
pub fn read_bytes(bytes: &[u8]) -> Result<SogRead, SogError> {
    let mut check = || Ok(());
    let mut progress = |_| Ok(());
    read_bytes_with(bytes, &mut check, &mut progress)
}

pub fn read_bytes_with(
    bytes: &[u8],
    check: &mut impl FnMut() -> Result<(), SogError>,
    progress: &mut impl FnMut(ReadProgress) -> Result<(), SogError>,
) -> Result<SogRead, SogError> {
    check()?;
    let mut archive = ZipArchive::new(Cursor::new(bytes))?;
    // zip 6 indexes entries by name, silently replacing earlier duplicates.
    // Compare the physical end-of-central-directory counts before using that
    // index. SOG uses a single disk with far fewer than 65535 texture files.
    let end = bytes
        .len()
        .checked_sub(22 + archive.comment().len())
        .ok_or(SogError::Truncated)?;
    let footer = &bytes[end..];
    if !footer.starts_with(b"PK\x05\x06") || footer[4..8] != [0; 4] {
        return Err(SogError::InvalidMetadata("ZIP directory"));
    }
    let count = u16::from_le_bytes([footer[10], footer[11]]);
    if count == u16::MAX || footer[8..10] != footer[10..12] {
        return Err(SogError::InvalidMetadata("ZIP entry counts"));
    }
    if usize::from(count) != archive.len() {
        return Err(SogError::DuplicateFile("ZIP directory".into()));
    }
    let mut files = Vec::new();
    for i in 0..archive.len() {
        check()?;
        let entry = archive.by_index(i)?;
        let name = entry.name().to_owned();
        validate_name(&name)?;
        if entry.is_dir() {
            continue;
        }
        if entry.size() > MAX_ENTRY_BYTES {
            return Err(SogError::CountOutOfRange);
        }
        files.push((name, i));
    }
    let mut map = std::collections::BTreeMap::new();
    for (name, i) in files {
        check()?;
        let mut entry = archive.by_index(i)?;
        let mut bytes = Vec::new();
        let size = usize::try_from(entry.size()).map_err(|_| SogError::CountOutOfRange)?;
        bytes
            .try_reserve_exact(size)
            .map_err(|_| SogError::CountOutOfRange)?;
        let mut chunk = [0u8; 64 * 1024];
        loop {
            check()?;
            let read = entry.read(&mut chunk).map_err(|_| SogError::Truncated)?;
            if read == 0 {
                break;
            }
            bytes.extend_from_slice(&chunk[..read]);
        }
        map.insert(name, bytes);
    }
    decode_files_with(&map, check, progress)
}

fn read_directory_with(
    path: &Path,
    check: &mut impl FnMut() -> Result<(), SogError>,
    progress: &mut impl FnMut(ReadProgress) -> Result<(), SogError>,
) -> Result<SogRead, SogError> {
    check()?;
    let meta_path = path.join("meta.json");
    let meta_bytes = fs::read(&meta_path).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            SogError::Truncated
        } else {
            SogError::Io(e)
        }
    })?;
    let meta: Meta = serde_json::from_slice(&meta_bytes)?;
    let mut names = BTreeSet::new();
    names.insert("meta.json".to_owned());
    let mut map = std::collections::BTreeMap::new();
    map.insert("meta.json".to_owned(), meta_bytes);
    let refs = referenced_files(&meta)?;
    let total = refs
        .iter()
        .filter_map(|name| fs::metadata(path.join(name)).ok())
        .map(|metadata| metadata.len())
        .sum::<u64>()
        .saturating_add(map["meta.json"].len() as u64);
    let mut read_bytes = map["meta.json"].len() as u64;
    progress(ReadProgress::Reading {
        bytes: read_bytes,
        total,
    })?;
    for name in refs {
        check()?;
        validate_name(&name)?;
        if !names.insert(name.clone()) {
            return Err(SogError::DuplicateFile(name));
        }
        let bytes = read_checked(&path.join(&name), check).map_err(|e| {
            if e.kind() == io::ErrorKind::Interrupted {
                SogError::Cancelled
            } else if e.kind() == io::ErrorKind::UnexpectedEof {
                SogError::Truncated
            } else if e.kind() == io::ErrorKind::InvalidData {
                SogError::CountOutOfRange
            } else {
                SogError::MissingFile(name.clone())
            }
        })?;
        if bytes.len() as u64 > MAX_ENTRY_BYTES {
            return Err(SogError::CountOutOfRange);
        }
        read_bytes = read_bytes.saturating_add(bytes.len() as u64);
        progress(ReadProgress::Reading {
            bytes: read_bytes,
            total,
        })?;
        map.insert(name, bytes);
    }
    decode_files_with_meta_with(&meta, &map, check, progress)
}

fn read_checked(
    path: &Path,
    check: &mut impl FnMut() -> Result<(), SogError>,
) -> io::Result<Vec<u8>> {
    let size = fs::metadata(path)?.len();
    if size > MAX_ENTRY_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "SOG entry too large",
        ));
    }
    let capacity = usize::try_from(size)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "SOG entry too large"))?;
    let mut file = File::open(path)?;
    let mut bytes = Vec::with_capacity(capacity);
    let mut chunk = [0u8; 64 * 1024];
    loop {
        check().map_err(|_| io::Error::new(io::ErrorKind::Interrupted, "SOG read cancelled"))?;
        let read = file.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..read]);
    }
    Ok(bytes)
}

fn decode_files_with(
    files: &std::collections::BTreeMap<String, Vec<u8>>,
    check: &mut impl FnMut() -> Result<(), SogError>,
    progress: &mut impl FnMut(ReadProgress) -> Result<(), SogError>,
) -> Result<SogRead, SogError> {
    check()?;
    let meta_bytes = files
        .get("meta.json")
        .ok_or_else(|| SogError::MissingFile("meta.json".into()))?;
    let meta: Meta = serde_json::from_slice(meta_bytes)?;
    decode_files_with_meta_with(&meta, files, check, progress)
}
fn decode_files_with_meta_with(
    meta: &Meta,
    files: &std::collections::BTreeMap<String, Vec<u8>>,
    check: &mut impl FnMut() -> Result<(), SogError>,
    progress: &mut impl FnMut(ReadProgress) -> Result<(), SogError>,
) -> Result<SogRead, SogError> {
    check()?;
    let version = SogVersion::try_from(meta.version)?;
    validate_meta(meta, version)?;
    let refs = referenced_files(meta)?;
    let mut images = std::collections::BTreeMap::new();
    for name in refs {
        check()?;
        let bytes = files
            .get(&name)
            .ok_or_else(|| SogError::MissingFile(name.clone()))?;
        images.insert(name.clone(), decode_image(&name, bytes)?);
    }
    decode_model_with(meta, version, &images, check, progress)
}

fn decode_model_with(
    meta: &Meta,
    version: SogVersion,
    images: &std::collections::BTreeMap<String, RgbaImage>,
    check: &mut impl FnMut() -> Result<(), SogError>,
    progress: &mut impl FnMut(ReadProgress) -> Result<(), SogError>,
) -> Result<SogRead, SogError> {
    let count = usize::try_from(meta.count).map_err(|_| SogError::CountOutOfRange)?;
    let means_l = image(meta.means.files.first().unwrap(), images)?;
    let means_u = image(&meta.means.files[1], images)?;
    let scales = image(&meta.scales.files[0], images)?;
    let quats = image(&meta.quats.files[0], images)?;
    let sh0 = image(&meta.sh0.files[0], images)?;
    let dimensions = [
        means_l.dimensions(),
        means_u.dimensions(),
        scales.dimensions(),
        quats.dimensions(),
        sh0.dimensions(),
    ];
    if dimensions.iter().any(|d| *d != dimensions[0]) {
        return Err(SogError::DimensionMismatch);
    }
    let (width, height) = dimensions[0];
    if width == 0
        || height == 0
        || width > MAX_TEXTURE_DIM
        || height > MAX_TEXTURE_DIM
        || count > width as usize * height as usize
    {
        return Err(SogError::CountOutOfRange);
    }
    let sh_count = if let Some(shn) = &meta.sh_n {
        match shn.bands {
            1 => 4,
            2 => 9,
            3 => 16,
            4 => 25,
            _ => unreachable!(),
        }
    } else {
        1
    };
    if version == SogVersion::V2 && sh_count > 16 {
        return Err(SogError::UnsupportedShCount(sh_count));
    }
    let shn = meta
        .sh_n
        .as_ref()
        .map(|s| Ok::<_, SogError>((s, image(&s.files[0], images)?, image(&s.files[1], images)?)))
        .transpose()?;
    if let Some((s, centroids, labels)) = &shn {
        let coeffs = coeffs_for_bands(s.bands)?;
        if labels.dimensions() != (width, height) {
            return Err(SogError::DimensionMismatch);
        }
        if centroids.width() != coeffs * 64
            || centroids.height() != ((s.count as u32).saturating_add(63) / 64)
        {
            return Err(SogError::DimensionMismatch);
        }
    }
    let mut transforms = Vec::with_capacity(count.saturating_mul(10));
    let mut sh = Vec::with_capacity(count.saturating_mul(sh_count).saturating_mul(3));
    let mut opacity = Vec::with_capacity(count);
    for i in 0..count {
        if i.is_multiple_of(256) {
            check()?;
            progress(ReadProgress::Converting {
                points: i,
                total: count,
            })?;
        }
        let px = (i as u32 % width, i as u32 / width);
        let lo = means_l.get(px);
        let hi = means_u.get(px);
        for axis in 0..3 {
            let q = (hi[axis] as u32) * 256 + lo[axis] as u32;
            let n = lerp(
                meta.means.mins[axis],
                meta.means.maxs[axis],
                q as f64 / 65535.0,
            );
            let p = symmetric_unlog(n)?;
            check_position(p as f32, axis)?;
            transforms.push(p as f32);
        }
        let qpx = quats.get(px);
        let q = decode_quaternion(version, qpx)?;
        transforms.extend_from_slice(&q);
        let spx = scales.get(px);
        for (axis, &index) in spx.iter().take(3).enumerate() {
            let n = decode_codebook(&meta.scales.codebook, index, "scales", axis)?;
            check_log_scale(n as f32, axis)?;
            transforms.push(n as f32);
        }
        let cpx = sh0.get(px);
        for (channel, &index) in cpx.iter().take(3).enumerate() {
            let c = decode_codebook(&meta.sh0.codebook, index, "sh0", channel)? as f32;
            if !c.is_finite() || c.abs() > SH_ABS_LIMIT {
                return Err(SogError::InvalidValue {
                    field: "sh0",
                    index: channel,
                });
            }
            sh.push(c);
        }
        if let Some((s, centroids, labels)) = &shn {
            let label = if version == SogVersion::V2 {
                labels.get(px)[0] as u32 | ((labels.get(px)[1] as u32) << 8)
            } else {
                labels.get(px)[0] as u32
                    | ((labels.get(px)[1] as u32) << 8)
                    | ((labels.get(px)[2] as u32) << 16)
            };
            if label >= s.count as u32 {
                return Err(SogError::InvalidValue {
                    field: "shN label",
                    index: i,
                });
            }
            let coeffs = coeffs_for_bands(s.bands)?;
            for c in 0..coeffs {
                let x = (label % 64) * coeffs + c;
                let y = label / 64;
                let rgb = centroids.get((x, y));
                for (channel, &index) in rgb.iter().take(3).enumerate() {
                    let value =
                        decode_codebook(&s.codebook, index, "shN", (c as usize) * 3 + channel)?
                            as f32;
                    if !value.is_finite() || value.abs() > SH_ABS_LIMIT {
                        return Err(SogError::InvalidValue {
                            field: "shN",
                            index: (c as usize) * 3 + channel,
                        });
                    }
                    sh.push(value);
                }
            }
        }
        let a = sh0.get(px)[3] as f32
            / if version == SogVersion::V2 {
                255.0
            } else {
                204.0
            };
        let linear = if version == SogVersion::V2 { a } else { a * a };
        if !linear.is_finite()
            || linear < 0.0
            || linear
                > if version == SogVersion::V2 {
                    1.0
                } else {
                    1.5625 + 1.0e-4
                }
        {
            return Err(SogError::InvalidValue {
                field: "opacity",
                index: i,
            });
        }
        opacity.push(opacity_to_logit(linear));
    }
    progress(ReadProgress::Converting {
        points: count,
        total: count,
    })?;
    let model = PackedGaussians::from_parts(count, sh_count, transforms, sh, opacity)
        .map_err(SogError::Layout)?;
    Ok(SogRead {
        version,
        model,
        count,
        model_kind: meta.model.clone(),
    })
}

#[derive(Clone, Debug)]
struct RgbaImage {
    width: u32,
    height: u32,
    data: Vec<u8>,
}
impl RgbaImage {
    fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }
    fn width(&self) -> u32 {
        self.width
    }
    fn height(&self) -> u32 {
        self.height
    }
    fn get(&self, (x, y): (u32, u32)) -> [u8; 4] {
        let i = ((y * self.width + x) * 4) as usize;
        self.data[i..i + 4].try_into().unwrap()
    }
}
fn image<'a>(
    name: &str,
    images: &'a std::collections::BTreeMap<String, RgbaImage>,
) -> Result<&'a RgbaImage, SogError> {
    images
        .get(name)
        .ok_or_else(|| SogError::MissingFile(name.into()))
}
fn decode_image(file: &str, bytes: &[u8]) -> Result<RgbaImage, SogError> {
    ensure_lossless_webp(file, bytes)?;
    let image = image::load_from_memory_with_format(bytes, ImageFormat::WebP).map_err(|e| {
        SogError::Image {
            file: file.into(),
            message: e.to_string(),
        }
    })?;
    let rgba = image.to_rgba8();
    if rgba.width() == 0
        || rgba.height() == 0
        || rgba.width() > MAX_TEXTURE_DIM
        || rgba.height() > MAX_TEXTURE_DIM
    {
        return Err(SogError::CountOutOfRange);
    }
    Ok(RgbaImage {
        width: rgba.width(),
        height: rgba.height(),
        data: rgba.into_raw(),
    })
}
fn ensure_lossless_webp(file: &str, bytes: &[u8]) -> Result<(), SogError> {
    if bytes.len() < 16 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return Err(SogError::Image {
            file: file.into(),
            message: "invalid RIFF/WEBP header".into(),
        });
    }
    let declared = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize + 8;
    if declared != bytes.len() {
        return Err(SogError::Truncated);
    }
    let mut pos = 12usize;
    let mut lossless = false;
    while pos + 8 <= bytes.len() {
        let tag = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos = pos
            .checked_add(8)
            .and_then(|p| p.checked_add(len))
            .ok_or(SogError::Truncated)?;
        if pos > bytes.len() {
            return Err(SogError::Truncated);
        }
        if tag == b"VP8L" {
            lossless = true;
        }
        if tag == b"VP8 " {
            return Err(SogError::LossyWebp(file.into()));
        }
        if len & 1 != 0 {
            if bytes.get(pos) != Some(&0) {
                return Err(SogError::Truncated);
            }
            pos += 1;
        }
    }
    if pos != bytes.len() {
        return Err(SogError::Truncated);
    }
    if !lossless {
        return Err(SogError::LossyWebp(file.into()));
    }
    Ok(())
}
fn validate_name(name: &str) -> Result<(), SogError> {
    let p = Path::new(name);
    if name.is_empty()
        || p.is_absolute()
        || name.contains('\\')
        || name.starts_with("../")
        || name.contains("/../")
        || name.ends_with("/..")
        || name.contains('/')
    {
        return Err(SogError::UnsafeFileName(name.into()));
    }
    Ok(())
}
fn referenced_files(meta: &Meta) -> Result<Vec<String>, SogError> {
    let mut refs = vec![
        meta.means.files[0].clone(),
        meta.means.files[1].clone(),
        meta.scales.files[0].clone(),
        meta.quats.files[0].clone(),
        meta.sh0.files[0].clone(),
    ];
    if let Some(s) = &meta.sh_n {
        refs.extend_from_slice(&s.files);
    }
    let mut seen = BTreeSet::new();
    for name in &refs {
        validate_name(name)?;
        if !seen.insert(name.clone()) {
            return Err(SogError::DuplicateFile(name.clone()));
        }
    }
    Ok(refs)
}
fn validate_meta(meta: &Meta, version: SogVersion) -> Result<(), SogError> {
    if meta.count == 0 || meta.count > MAX_COUNT as u64 {
        return Err(SogError::CountOutOfRange);
    }
    if meta
        .model
        .as_deref()
        .is_some_and(|m| m != "antialiased" && m != "2dgs")
    {
        return Err(SogError::InvalidMetadata("model"));
    }
    if meta.blind.is_some() {
        return Err(SogError::UnsupportedField("blind"));
    }
    for (name, values) in [
        ("means.mins", meta.means.mins.to_vec()),
        ("means.maxs", meta.means.maxs.to_vec()),
    ] {
        for (i, value) in values.iter().enumerate() {
            if !value.is_finite() || value.abs() > (POSITION_ABS_LIMIT as f64).ln_1p() {
                return Err(SogError::InvalidValue {
                    field: name,
                    index: i,
                });
            }
        }
    }
    if meta
        .means
        .mins
        .iter()
        .zip(meta.means.maxs.iter())
        .any(|(min, max)| min > max)
    {
        return Err(SogError::InvalidMetadata("means range order"));
    }
    validate_codebook(&meta.scales.codebook, "scales")?;
    validate_codebook(&meta.sh0.codebook, "sh0")?;
    if meta.scales.codebook.len() != 256 || meta.sh0.codebook.len() != 256 {
        return Err(SogError::InvalidMetadata("codebook length"));
    }
    if let Some(max) = &meta.opacity
        && (!max.max.is_finite() || max.max < 1.0 || max.max > 1.5625 + 1.0e-4)
    {
        return Err(SogError::InvalidMetadata("opacity.max"));
    }
    if let Some(s) = &meta.sh_n {
        let max_bands = if version == SogVersion::V2 { 3 } else { 4 };
        if s.bands == 0
            || s.bands > max_bands
            || s.count == 0
            || s.count
                > if version == SogVersion::V2 {
                    65_536
                } else {
                    16_777_216
                }
        {
            return Err(SogError::InvalidMetadata("shN"));
        }
        if s.codebook.len() != 256 {
            return Err(SogError::InvalidMetadata("shN.codebook length"));
        }
        validate_codebook(&s.codebook, "shN")?;
    }
    Ok(())
}
fn validate_codebook(values: &[f64], field: &'static str) -> Result<(), SogError> {
    let limit = if field == "scales" {
        LOG_SCALE_ABS_LIMIT
    } else {
        SH_ABS_LIMIT
    };
    for (i, value) in values.iter().enumerate() {
        if !value.is_finite() || value.abs() > f64::from(limit) {
            return Err(SogError::InvalidValue { field, index: i });
        }
    }
    Ok(())
}
fn decode_codebook(
    codebook: &[f64],
    index: u8,
    field: &'static str,
    i: usize,
) -> Result<f64, SogError> {
    let value = *codebook
        .get(index as usize)
        .ok_or(SogError::InvalidValue { field, index: i })?;
    if !value.is_finite() {
        return Err(SogError::InvalidValue { field, index: i });
    }
    Ok(value)
}
fn coeffs_for_bands(bands: u32) -> Result<u32, SogError> {
    match bands {
        1 => Ok(3),
        2 => Ok(8),
        3 => Ok(15),
        4 => Ok(24),
        _ => Err(SogError::InvalidMetadata("shN.bands")),
    }
}
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
fn symmetric_unlog(value: f64) -> Result<f64, SogError> {
    if !value.is_finite() {
        return Err(SogError::InvalidMetadata("means range"));
    }
    Ok(value.signum() * value.abs().exp_m1())
}
fn symmetric_log(value: f32) -> f64 {
    f64::from(value.signum()) * f64::from(value.abs()).ln_1p()
}
fn check_position(value: f32, index: usize) -> Result<(), SogError> {
    if !value.is_finite() || value.abs() > POSITION_ABS_LIMIT {
        return Err(SogError::InvalidValue {
            field: "position",
            index,
        });
    }
    Ok(())
}
fn check_log_scale(value: f32, index: usize) -> Result<(), SogError> {
    if !value.is_finite() || value.abs() > LOG_SCALE_ABS_LIMIT {
        return Err(SogError::InvalidValue {
            field: "log_scale",
            index,
        });
    }
    Ok(())
}
fn opacity_to_logit(value: f32) -> f32 {
    if value <= 0.0 {
        -OPACITY_LOGIT_LIMIT
    } else if value >= 1.0 {
        OPACITY_LOGIT_LIMIT
    } else {
        (value / (1.0 - value))
            .ln()
            .clamp(-OPACITY_LOGIT_LIMIT, OPACITY_LOGIT_LIMIT)
    }
}
fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let e = value.exp();
        e / (1.0 + e)
    }
}

/// Encode a host model as one bundled v2/v3 SOG ZIP. The bytes can be handed
/// to another decoder without relying on Pensieve's reader.
pub fn encode(model: &PackedGaussians, options: SogWriteOptions) -> Result<Vec<u8>, SogError> {
    encode_with(model, options, &Cancellation::default(), |_| {})
}

fn check_cancel(cancel: &Cancellation) -> Result<(), SogError> {
    cancel.check().map_err(|_| SogError::Cancelled)
}

/// Report encoding milestones separately from writing the ZIP to disk.
/// The lossless WebP library takes one image at a time. Check on both sides
/// of each call, and in batches inside every long host-side pass.
pub fn encode_with(
    model: &PackedGaussians,
    options: SogWriteOptions,
    cancel: &Cancellation,
    mut progress: impl FnMut(u8),
) -> Result<Vec<u8>, SogError> {
    check_cancel(cancel)?;
    let version = options.version;
    let n = model.len();
    let bands = version.validate_shape(n, model.sh_count())?;
    let width = (n as f64).sqrt().ceil().max(1.0) as u32;
    let height = ((n as u32).saturating_add(width - 1)) / width;
    if width > MAX_TEXTURE_DIM || height > MAX_TEXTURE_DIM {
        return Err(SogError::CountOutOfRange);
    }
    let mut positions = Vec::with_capacity(n * 3);
    let mut scales = Vec::with_capacity(n * 3);
    let mut rotations = Vec::with_capacity(n * 4);
    let mut dc = Vec::with_capacity(n * 3);
    let mut opacity = Vec::with_capacity(n);
    let mut mins = [f64::INFINITY; 3];
    let mut maxs = [f64::NEG_INFINITY; 3];
    for i in 0..n {
        if i % 4096 == 0 {
            check_cancel(cancel)?;
            progress((i * 15 / n) as u8);
        }
        let row = &model.transforms()[i * 10..(i + 1) * 10];
        for (axis, &value) in row[..3].iter().enumerate() {
            check_position(value, axis)?;
            let position = symmetric_log(value);
            positions.push(position);
            mins[axis] = mins[axis].min(position);
            maxs[axis] = maxs[axis].max(position);
        }
        let q = normalize_quaternion(&row[3..7]).ok_or(SogError::InvalidValue {
            field: "rotation",
            index: i,
        })?;
        rotations.push(q);
        for axis in 0..3 {
            check_log_scale(row[7 + axis], axis)?;
            scales.push(row[7 + axis]);
        }
        for channel in 0..3 {
            let coefficient = model.sh()[i * model.sh_count() * 3 + channel];
            if !coefficient.is_finite() || coefficient.abs() > SH_ABS_LIMIT {
                return Err(SogError::InvalidValue {
                    field: "sh",
                    index: i * model.sh_count() * 3 + channel,
                });
            }
            dc.push(coefficient);
        }
        let logit = model.opacity_logits()[i];
        if !logit.is_finite() || logit.abs() > OPACITY_LOGIT_LIMIT {
            return Err(SogError::InvalidValue {
                field: "opacity_logits",
                index: i,
            });
        }
        opacity.push(sigmoid(logit));
    }
    let mut assets = Vec::new();
    progress(15);
    let means_l = encode_rgba(cancel, width, height, |i| {
        if i >= n {
            return [0, 0, 0, 255];
        }
        let mut p = [0; 4];
        for axis in 0..3 {
            let t = if maxs[axis] == mins[axis] {
                0.0
            } else {
                (positions[i * 3 + axis] - mins[axis]) / (maxs[axis] - mins[axis])
            };
            let q = (t.clamp(0.0, 1.0) * 65535.0).round() as u16;
            p[axis] = (q & 255) as u8;
        }
        p[3] = 255;
        p
    })?;
    progress(22);
    let means_u = encode_rgba(cancel, width, height, |i| {
        if i >= n {
            return [0, 0, 0, 255];
        }
        let mut p = [0; 4];
        for axis in 0..3 {
            let t = if maxs[axis] == mins[axis] {
                0.0
            } else {
                (positions[i * 3 + axis] - mins[axis]) / (maxs[axis] - mins[axis])
            };
            let q = (t.clamp(0.0, 1.0) * 65535.0).round() as u16;
            p[axis] = (q >> 8) as u8;
        }
        p[3] = 255;
        p
    })?;
    progress(30);
    let scale_codebook = make_codebook(cancel, &scales)?;
    let scale_indices = indices(&scale_codebook, &scales, cancel)?;
    let scales_webp = encode_rgba(cancel, width, height, |i| {
        if i >= n {
            return [0, 0, 0, 255];
        }
        [
            scale_indices[i * 3],
            scale_indices[i * 3 + 1],
            scale_indices[i * 3 + 2],
            255,
        ]
    })?;
    progress(45);
    let quats_webp = encode_rgba(cancel, width, height, |i| {
        if i >= n {
            [128, 128, 128, 255]
        } else {
            encode_quaternion(version, rotations[i])
        }
    })?;
    progress(52);
    let dc_codebook = make_codebook(cancel, &dc)?;
    let dc_indices = indices(&dc_codebook, &dc, cancel)?;
    let sh0_webp = encode_rgba(cancel, width, height, |i| {
        if i >= n {
            return [0, 0, 0, 0];
        }
        let alpha = if version == SogVersion::V2 {
            (opacity[i].clamp(0.0, 1.0) * 255.0).round() as u8
        } else {
            (opacity[i].max(0.0).sqrt() * 204.0).round().min(255.0) as u8
        };
        [
            dc_indices[i * 3],
            dc_indices[i * 3 + 1],
            dc_indices[i * 3 + 2],
            alpha,
        ]
    })?;
    assets.extend([
        (String::from("means_l.webp"), means_l),
        (String::from("means_u.webp"), means_u),
        (String::from("scales.webp"), scales_webp),
        (String::from("quats.webp"), quats_webp),
        (String::from("sh0.webp"), sh0_webp),
    ]);
    let mut shn_meta = None;
    if bands > 0 {
        let coeffs = coeffs_for_bands(bands)? as usize;
        progress(66);
        let mut values = Vec::with_capacity(n * coeffs * 3);
        for (i, point) in model.sh().chunks_exact(model.sh_count() * 3).enumerate() {
            if i % 1024 == 0 {
                check_cancel(cancel)?;
            }
            if point[3..]
                .iter()
                .any(|v| !v.is_finite() || v.abs() > SH_ABS_LIMIT)
            {
                return Err(SogError::InvalidValue {
                    field: "sh",
                    index: 3,
                });
            }
            values.extend_from_slice(&point[3..]);
        }
        progress(70);
        let codebook = make_codebook(cancel, &values)?;
        let palette_count = n;
        let centroid_width = coeffs as u32 * 64;
        let centroid_height = ((palette_count as u32).saturating_add(63)) / 64;
        progress(75);
        let centroid_indices = indices(&codebook, &values, cancel)?;
        progress(85);
        let centroids = encode_rgba(cancel, centroid_width, centroid_height, |i| {
            let x = i as u32 % centroid_width;
            let y = i as u32 / centroid_width;
            let c = (x as usize) % coeffs;
            let label_slot = (x as usize) / coeffs + y as usize * 64;
            let base = label_slot * coeffs * 3 + c * 3;
            if base < centroid_indices.len() {
                [
                    centroid_indices[base],
                    centroid_indices[base + 1],
                    centroid_indices[base + 2],
                    255,
                ]
            } else {
                [0, 0, 0, 255]
            }
        })?;
        let labels = encode_rgba(cancel, width, height, |i| {
            let label = if i < n { i as u32 } else { 0 };
            [
                label as u8,
                (label >> 8) as u8,
                if version == SogVersion::V3 {
                    (label >> 16) as u8
                } else {
                    0
                },
                255,
            ]
        })?;
        assets.push((String::from("shN_centroids.webp"), centroids));
        assets.push((String::from("shN_labels.webp"), labels));
        shn_meta = Some(ShNMeta {
            count: palette_count as u64,
            bands,
            codebook: codebook.iter().map(|&v| v as f64).collect(),
            files: [
                String::from("shN_centroids.webp"),
                String::from("shN_labels.webp"),
            ],
        });
    }
    progress(95);
    let meta = Meta {
        version: version.number(),
        count: n as u64,
        model: None,
        means: MeansMeta {
            mins,
            maxs,
            files: [String::from("means_l.webp"), String::from("means_u.webp")],
        },
        scales: CodebookMeta {
            codebook: scale_codebook.iter().map(|&v| v as f64).collect(),
            files: [String::from("scales.webp")],
        },
        quats: FilesMeta {
            files: [String::from("quats.webp")],
        },
        sh0: CodebookMeta {
            codebook: dc_codebook.iter().map(|&v| v as f64).collect(),
            files: [String::from("sh0.webp")],
        },
        opacity: if version == SogVersion::V3 && opacity.iter().any(|&a| a > 1.0) {
            Some(OpacityMeta {
                max: opacity.iter().copied().fold(0.0, f32::max) as f64,
            })
        } else {
            None
        },
        sh_n: shn_meta,
        blind: None,
        extras: None,
        comments: None,
    };
    let meta_json = serde_json::to_vec_pretty(&meta)?;
    let mut output = Cursor::new(Vec::new());
    let mut zip = ZipWriter::new(&mut output);
    let file_options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    zip.start_file("meta.json", file_options)?;
    zip.write_all(&meta_json)?;
    for (name, bytes) in assets {
        zip.start_file(name, file_options)?;
        for chunk in bytes.chunks(64 * 1024) {
            check_cancel(cancel)?;
            zip.write_all(chunk)?;
        }
    }
    zip.finish()?;
    check_cancel(cancel)?;
    progress(100);
    Ok(output.into_inner())
}

/// Encode and atomically publish a bundled SOG. The destination is unchanged
/// when cancellation, a write error, or a temporary-name collision occurs.
pub fn write(
    path: &Path,
    model: &PackedGaussians,
    options: SogWriteOptions,
    cancellation: &Cancellation,
) -> Result<(), SogError> {
    cancellation.check().map_err(|_| SogError::Cancelled)?;
    let bytes = encode_with(model, options, cancellation, |_| {})?;
    cancellation.check().map_err(|_| SogError::Cancelled)?;
    write_atomically(path, &bytes, cancellation)
}

/// Encode and atomically publish a bundled SOG without replacing a destination.
/// A same-directory hard-link commit makes the collision check part of the
/// publication operation, so an external writer cannot be overwritten.
pub fn write_noclobber(
    path: &Path,
    model: &PackedGaussians,
    options: SogWriteOptions,
    cancellation: &Cancellation,
) -> Result<(), SogError> {
    cancellation.check().map_err(|_| SogError::Cancelled)?;
    let bytes = encode_with(model, options, cancellation, |_| {})?;
    cancellation.check().map_err(|_| SogError::Cancelled)?;
    write_atomically_noclobber(path, &bytes, cancellation)
}

fn temporary_path(path: &Path) -> PathBuf {
    let seq = TEMP_SEQUENCE.fetch_add(1, AtomicOrdering::Relaxed);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("sog");
    path.with_file_name(format!(".{name}.pensieve-{}-{seq}.tmp", std::process::id()))
}
struct TemporaryFile {
    path: PathBuf,
    committed: bool,
}
impl Drop for TemporaryFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.path);
        }
    }
}
fn write_atomically(
    path: &Path,
    bytes: &[u8],
    cancellation: &Cancellation,
) -> Result<(), SogError> {
    write_atomically_with(path, bytes, cancellation, |file, chunk| {
        file.write_all(chunk)
    })
}

fn write_atomically_noclobber(
    path: &Path,
    bytes: &[u8],
    cancellation: &Cancellation,
) -> Result<(), SogError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        return Err(SogError::Io(io::Error::new(
            io::ErrorKind::NotFound,
            "SOG output directory is missing",
        )));
    }
    let temporary = temporary_path(path);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let mut guard = TemporaryFile {
        path: temporary.clone(),
        committed: false,
    };
    for chunk in bytes.chunks(64 * 1024) {
        cancellation.check().map_err(|_| SogError::Cancelled)?;
        file.write_all(chunk)?;
    }
    cancellation.check().map_err(|_| SogError::Cancelled)?;
    file.sync_all()?;
    drop(file);
    cancellation.check().map_err(|_| SogError::Cancelled)?;
    fs::hard_link(&temporary, path)?;
    fs::remove_file(&temporary)?;
    guard.committed = true;
    Ok(())
}

fn write_atomically_with(
    path: &Path,
    bytes: &[u8],
    cancellation: &Cancellation,
    mut write_chunk: impl FnMut(&mut File, &[u8]) -> io::Result<()>,
) -> Result<(), SogError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        return Err(SogError::Io(io::Error::new(
            io::ErrorKind::NotFound,
            "SOG output directory is missing",
        )));
    }
    let temporary = temporary_path(path);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let mut guard = TemporaryFile {
        path: temporary.clone(),
        committed: false,
    };
    for chunk in bytes.chunks(64 * 1024) {
        cancellation.check().map_err(|_| SogError::Cancelled)?;
        write_chunk(&mut file, chunk)?;
    }
    cancellation.check().map_err(|_| SogError::Cancelled)?;
    file.sync_all()?;
    drop(file);
    cancellation.check().map_err(|_| SogError::Cancelled)?;
    fs::rename(&temporary, path)?;
    guard.committed = true;
    Ok(())
}

fn encode_rgba<F>(
    cancel: &Cancellation,
    width: u32,
    height: u32,
    mut pixel: F,
) -> Result<Vec<u8>, SogError>
where
    F: FnMut(usize) -> [u8; 4],
{
    let mut raw = vec![0u8; width as usize * height as usize * 4];
    for i in 0..width as usize * height as usize {
        if i % 4096 == 0 {
            check_cancel(cancel)?;
        }
        raw[i * 4..i * 4 + 4].copy_from_slice(&pixel(i));
    }
    let mut output = Vec::new();
    check_cancel(cancel)?;
    image::codecs::webp::WebPEncoder::new_lossless(&mut output)
        .write_image(&raw, width, height, ExtendedColorType::Rgba8)
        .map_err(|e| SogError::Image {
            file: "generated.webp".into(),
            message: e.to_string(),
        })?;
    check_cancel(cancel)?;
    Ok(output)
}

fn indices(book: &[f32], values: &[f32], cancel: &Cancellation) -> Result<Vec<u8>, SogError> {
    let mut indices = Vec::with_capacity(values.len());
    for chunk in values.chunks(1024) {
        check_cancel(cancel)?;
        indices.extend(chunk.iter().map(|v| nearest_index(book, *v)));
    }
    Ok(indices)
}

fn make_codebook(cancel: &Cancellation, values: &[f32]) -> Result<Vec<f32>, SogError> {
    // Only <=256 distinct values need sorting. Once the palette overflows,
    // the format uses a linear ramp between min and max. Avoid a long,
    // uninterruptible full sort and a second copy of every SH coefficient.
    let mut sorted = Vec::<f32>::with_capacity(257);
    let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
    for chunk in values.chunks(4096) {
        check_cancel(cancel)?;
        for &value in chunk {
            min = min.min(value);
            max = max.max(value);
            if sorted.len() <= 256
                && let Err(index) = sorted
                    .binary_search_by(|v| v.partial_cmp(&value).expect("validated finite values"))
            {
                sorted.insert(index, value);
            }
        }
    }
    let mut codebook = Vec::with_capacity(256);
    if sorted.len() <= 256 {
        codebook.extend_from_slice(&sorted);
        let fill = *sorted.last().unwrap();
        while codebook.len() < 256 {
            codebook.push(fill);
        }
    } else {
        for i in 0..256 {
            codebook.push(min + (max - min) * i as f32 / 255.0);
        }
    }
    Ok(codebook)
}
fn nearest_index(codebook: &[f32], value: f32) -> u8 {
    let mut best = 0usize;
    let mut distance = f32::INFINITY;
    for (i, &candidate) in codebook.iter().enumerate() {
        let d = (candidate - value).abs();
        if d < distance {
            distance = d;
            best = i;
        }
    }
    best as u8
}
fn normalize_quaternion(values: &[f32]) -> Option<[f32; 4]> {
    if values.len() != 4 || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !norm.is_finite() || norm < MIN_POSITIVE {
        return None;
    }
    Some([
        values[0] / norm,
        values[1] / norm,
        values[2] / norm,
        values[3] / norm,
    ])
}
fn encode_quaternion(version: SogVersion, mut q: [f32; 4]) -> [u8; 4] {
    if version == SogVersion::V3 {
        if q[0] < 0.0 {
            q = q.map(|v| -v);
        }
        let v = [q[1], q[2], q[3]];
        let r = (v.iter().map(|x| x * x).sum::<f32>()).sqrt();
        let k = if r > 0.0 {
            r.atan2(q[0]) / r / std::f32::consts::FRAC_PI_2
        } else {
            2.0 / std::f32::consts::PI
        };
        [
            ((v[0] * k * 127.0 + 128.0).round().clamp(0.0, 255.0)) as u8,
            ((v[1] * k * 127.0 + 128.0).round().clamp(0.0, 255.0)) as u8,
            ((v[2] * k * 127.0 + 128.0).round().clamp(0.0, 255.0)) as u8,
            255,
        ]
    } else {
        let mut largest = 0usize;
        for i in 1..4 {
            if q[i].abs() > q[largest].abs() {
                largest = i;
            }
        }
        // The decoder reconstructs the missing component as a positive
        // square root. Choose the equivalent hemisphere before packing.
        if q[largest] < 0.0 {
            q = q.map(|v| -v);
        }
        let scale = std::f32::consts::SQRT_2;
        let mut out = [0u8; 4];
        let mut j = 0;
        for (i, &value) in q.iter().enumerate() {
            if i != largest {
                out[j] = (((value.clamp(-1.0 / scale, 1.0 / scale) * scale * 0.5 + 0.5) * 255.0)
                    .round())
                .clamp(0.0, 255.0) as u8;
                j += 1;
            }
        }
        out[3] = 252 + largest as u8;
        out
    }
}
fn decode_quaternion(version: SogVersion, px: [u8; 4]) -> Result<[f32; 4], SogError> {
    if version == SogVersion::V3 {
        let p = [
            ((px[0] as f32 - 128.0) / 127.0),
            ((px[1] as f32 - 128.0) / 127.0),
            ((px[2] as f32 - 128.0) / 127.0),
        ];
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let theta = std::f32::consts::FRAC_PI_2 * r;
        let k = if r > 0.0 { theta.sin() / r } else { 0.0 };
        Ok(
            normalize_quaternion(&[theta.cos(), p[0] * k, p[1] * k, p[2] * k])
                .ok_or(SogError::InvalidMetadata("quaternion"))?,
        )
    } else {
        if !(252..=255).contains(&px[3]) {
            return Err(SogError::InvalidValue {
                field: "quats.a",
                index: 0,
            });
        }
        let to_comp = |c: u8| (c as f32 / 255.0 - 0.5) * 2.0 / std::f32::consts::SQRT_2;
        let a = to_comp(px[0]);
        let b = to_comp(px[1]);
        let c = to_comp(px[2]);
        let d = (1.0 - a * a - b * b - c * c).max(0.0).sqrt();
        let mut q = [0.0; 4];
        let omitted = (px[3] - 252) as usize;
        let mut j = 0;
        for (i, value) in q.iter_mut().enumerate() {
            if i == omitted {
                *value = d;
            } else {
                *value = [a, b, c][j];
                j += 1;
            }
        }
        Ok(q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use tempfile::tempdir;
    static LOCK: Mutex<()> = Mutex::new(());
    fn model(n: usize, k: usize) -> PackedGaussians {
        PackedGaussians::from_parts(
            n,
            k,
            (0..n)
                .flat_map(|i| {
                    [
                        i as f32 * 0.25,
                        -0.5,
                        2.0,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        -2.0,
                        -1.0,
                        0.5,
                    ]
                })
                .collect(),
            (0..n * k * 3).map(|i| (i as f32 - 4.0) * 0.01).collect(),
            vec![-2.0; n],
        )
        .unwrap()
    }
    #[test]
    fn v3_round_trip_preserves_shape_and_bounds() {
        let m = model(17, 16);
        let bytes = encode(&m, Default::default()).unwrap();
        let got = read_bytes(&bytes).unwrap();
        assert_eq!(got.version, SogVersion::V3);
        assert_eq!(got.count, 17);
        assert_eq!(got.model.sh_count(), 16);
        assert_eq!(got.model.len(), 17);
    }
    #[test]
    fn v2_round_trip_uses_smallest_three() {
        let m = model(4, 4);
        let bytes = encode(
            &m,
            SogWriteOptions {
                version: SogVersion::V2,
            },
        )
        .unwrap();
        let got = read_bytes(&bytes).unwrap();
        assert_eq!(got.version, SogVersion::V2);
        assert_eq!(got.model.sh_count(), 4);
    }
    #[test]
    fn rejects_nonfinite_and_out_of_range_values() {
        let mut t = model(1, 1).into_parts().0;
        t[0] = f32::NAN;
        let bad = PackedGaussians::from_parts(1, 1, t, vec![0.0; 3], vec![0.0]).unwrap();
        assert!(matches!(
            encode(&bad, Default::default()),
            Err(SogError::InvalidValue {
                field: "position",
                ..
            })
        ));
    }
    #[test]
    fn reads_external_toy_cat() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sog");
        let got = read(&root.join("external-toy-cat.sog")).unwrap();
        assert_eq!(got.version, SogVersion::V2);
        assert_eq!(got.count, 23_261);
        assert_eq!(got.model.sh_count(), 16);
    }

    #[test]
    fn accepts_an_unbundled_directory_fixture() {
        let dir = tempdir().unwrap();
        let bytes = encode(&model(3, 1), Default::default()).unwrap();
        let mut archive = ZipArchive::new(Cursor::new(bytes)).unwrap();
        for i in 0..archive.len() {
            let mut file = archive.by_index(i).unwrap();
            let output = dir.path().join(file.name());
            let mut data = Vec::new();
            file.read_to_end(&mut data).unwrap();
            fs::write(output, data).unwrap();
        }
        let got = read(dir.path()).unwrap();
        assert_eq!(got.count, 3);
        assert_eq!(got.version, SogVersion::V3);
    }
    #[test]
    fn rejects_truncated_zip_and_unknown_version() {
        let bytes = encode(&model(2, 1), Default::default()).unwrap();
        assert!(matches!(
            read_bytes(&bytes[..bytes.len() - 1]),
            Err(SogError::Zip(_))
        ));
        assert!(matches!(
            SogVersion::try_from(99),
            Err(SogError::UnsupportedVersion(99))
        ));
    }
    #[test]
    fn rejects_invalid_webp_and_nonfinite_model_fields() {
        assert!(matches!(
            ensure_lossless_webp("bad.webp", b"bad"),
            Err(SogError::Image { .. })
        ));
        let mut transforms = model(1, 1).into_parts().0;
        transforms[7] = f32::INFINITY;
        let bad = PackedGaussians::from_parts(1, 1, transforms, vec![0.0; 3], vec![0.0]).unwrap();
        assert!(matches!(
            encode(&bad, Default::default()),
            Err(SogError::InvalidValue {
                field: "log_scale",
                ..
            })
        ));
    }

    #[test]
    fn rejects_trailing_webp_bytes_and_reversed_means_range() {
        let mut webp = encode_rgba(&Cancellation::default(), 1, 1, |_| [0, 0, 0, 255]).unwrap();
        webp.push(0);
        assert!(matches!(
            ensure_lossless_webp("trailing.webp", &webp),
            Err(SogError::Truncated)
        ));

        let codebook = vec![0.0; 256];
        let meta = Meta {
            version: 3,
            count: 1,
            model: None,
            means: MeansMeta {
                mins: [1.0; 3],
                maxs: [0.0; 3],
                files: ["means_l.webp".into(), "means_u.webp".into()],
            },
            scales: CodebookMeta {
                codebook: codebook.clone(),
                files: ["scales.webp".into()],
            },
            quats: FilesMeta {
                files: ["quats.webp".into()],
            },
            sh0: CodebookMeta {
                codebook,
                files: ["sh0.webp".into()],
            },
            opacity: None,
            sh_n: None,
            blind: None,
            extras: None,
            comments: None,
        };
        assert!(matches!(
            validate_meta(&meta, SogVersion::V3),
            Err(SogError::InvalidMetadata("means range order"))
        ));
    }
    #[test]
    fn accepts_position_threshold_and_rejects_one_past_it() {
        let accepted = PackedGaussians::from_parts(
            1,
            1,
            vec![
                POSITION_ABS_LIMIT,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            vec![0.0; 3],
            vec![0.0],
        )
        .unwrap();
        let bytes = encode(&accepted, Default::default()).unwrap();
        assert_eq!(
            read_bytes(&bytes).unwrap().model.transforms()[0],
            POSITION_ABS_LIMIT
        );
        let rejected = PackedGaussians::from_parts(
            1,
            1,
            vec![
                POSITION_ABS_LIMIT * 1.01,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            vec![0.0; 3],
            vec![0.0],
        )
        .unwrap();
        assert!(matches!(
            encode(&rejected, Default::default()),
            Err(SogError::InvalidValue {
                field: "position",
                ..
            })
        ));
    }

    #[test]
    fn rejects_orphan_riff_tail_and_invalid_chunk_padding() {
        let valid = encode_rgba(&Cancellation::default(), 1, 1, |_| [0, 0, 0, 255]).unwrap();
        for suffix in [
            &[0][..],
            b"JUNK\x01\x00\x00\x00x",
            b"JUNK\x01\x00\x00\x00xy",
            b"JUNK\x02\x00\x00\x00x",
        ] {
            let mut data = valid.clone();
            data.extend(suffix);
            let len = (data.len() - 8) as u32;
            data[4..8].copy_from_slice(&len.to_le_bytes());
            assert!(ensure_lossless_webp("bad.webp", &data).is_err());
        }
    }

    #[test]
    fn mid_write_cancellation_removes_only_owned_file_and_allows_retry() {
        let _guard = LOCK.lock().unwrap();
        let dir = tempdir().unwrap();
        let path = dir.path().join("model.sog");
        let token = Cancellation::default();
        let result = write_atomically_with(&path, &[1; 1024], &token, |file, chunk| {
            file.write_all(chunk)?;
            token.cancel();
            Ok(())
        });
        assert!(matches!(result, Err(SogError::Cancelled)));
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        write(
            &path,
            &model(2, 1),
            Default::default(),
            &Cancellation::default(),
        )
        .unwrap();
        assert_eq!(read(&path).unwrap().count, 2);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn cancelled_write_leaves_existing_target_and_no_temp() {
        let _guard = LOCK.lock().unwrap();
        let dir = tempdir().unwrap();
        let path = dir.path().join("model.sog");
        fs::write(&path, b"old").unwrap();
        let token = Cancellation::default();
        token.cancel();
        assert!(matches!(
            write(&path, &model(2, 1), Default::default(), &token),
            Err(SogError::Cancelled)
        ));
        assert_eq!(fs::read(&path).unwrap(), b"old");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn noclobber_publish_preserves_existing_target() {
        let _guard = LOCK.lock().unwrap();
        let dir = tempdir().unwrap();
        let path = dir.path().join("model.sog");
        fs::write(&path, b"old").unwrap();
        let result = write_noclobber(
            &path,
            &model(2, 1),
            Default::default(),
            &Cancellation::default(),
        );
        assert!(
            matches!(result, Err(SogError::Io(error)) if error.kind() == io::ErrorKind::AlreadyExists)
        );
        assert_eq!(fs::read(&path).unwrap(), b"old");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }
    #[test]
    fn write_failure_preserves_target_and_cleans_owned_temporary_file() {
        let _guard = LOCK.lock().unwrap();
        let dir = tempdir().unwrap();
        let path = dir.path().join("model.sog");
        fs::write(&path, b"old").unwrap();
        let bytes = vec![7u8; 64 * 1024 + 1];
        let mut writes = 0;
        let result =
            write_atomically_with(&path, &bytes, &Cancellation::default(), |file, chunk| {
                if writes == 1 {
                    return Err(io::Error::other("injected write failure"));
                }
                writes += 1;
                file.write_all(chunk)
            });
        assert!(matches!(result, Err(SogError::Io(error)) if error.kind() == io::ErrorKind::Other));
        assert_eq!(fs::read(&path).unwrap(), b"old");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn collision_preserves_unowned_temporary_file() {
        let _guard = LOCK.lock().unwrap();
        let dir = tempdir().unwrap();
        let path = dir.path().join("model.sog");
        let seq = TEMP_SEQUENCE.load(AtomicOrdering::Relaxed);
        let tmp = temporary_path_for_test(&path, seq);
        fs::write(&tmp, b"unowned").unwrap();
        let result = write(
            &path,
            &model(2, 1),
            Default::default(),
            &Cancellation::default(),
        );
        assert!(matches!(result, Err(SogError::Io(e)) if e.kind() == io::ErrorKind::AlreadyExists));
        assert_eq!(fs::read(&tmp).unwrap(), b"unowned");
    }
    fn temporary_path_for_test(path: &Path, seq: u64) -> PathBuf {
        let name = path.file_name().unwrap().to_str().unwrap();
        path.with_file_name(format!(".{name}.pensieve-{}-{seq}.tmp", std::process::id()))
    }
}
