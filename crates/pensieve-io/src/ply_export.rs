//! Shared PLY export contract and atomic publication.
//!
//! The encoder is supplied by the Brush adapter. This module owns the
//! snapshot contract, metadata declaration, cancellation checks, and the
//! temporary-file replacement protocol so every encoder has the same safety
//! boundary.

use pensieve_core::Cancellation;
use pensieve_engine::PackedGaussians;
use pensieve_scene::{PointSnapshot, PointVersion, reconstruction::WorldFrame};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

pub const FORMAT_VERSION: &str = "pensieve-ply-v1";
pub const LOST_FIELDS: &str =
    "stable IDs, editing-side tables, optimizer state, densification topology history";
pub const RESUME_FORBIDDEN: &str = "Pensieve exact training resume: forbidden";

/// Brush writes eleven transform/opacity floats and one RGB triplet per SH
/// coefficient per vertex. The variable-length header is excluded.
pub fn estimated_bytes(points: usize, sh_count: usize) -> u64 {
    let floats = (sh_count as u64).saturating_mul(3).saturating_add(11);
    (points as u64).saturating_mul(floats).saturating_mul(4)
}

fn format_units_per_meter(value: f32) -> String {
    let fixed = format!("{value:.9}");
    if fixed == "0.000000000" || fixed == "-0.000000000" {
        format!("{value:?}")
    } else {
        fixed
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UpAxis {
    X,
    NegX,
    Y,
    NegY,
    Z,
    NegZ,
}

impl UpAxis {
    pub const fn vector(self) -> [f32; 3] {
        match self {
            Self::X => [1.0, 0.0, 0.0],
            Self::NegX => [-1.0, 0.0, 0.0],
            Self::Y => [0.0, 1.0, 0.0],
            Self::NegY => [0.0, -1.0, 0.0],
            Self::Z => [0.0, 0.0, 1.0],
            Self::NegZ => [0.0, 0.0, -1.0],
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "+X",
            Self::NegX => "-X",
            Self::Y => "+Y",
            Self::NegY => "-Y",
            Self::Z => "+Z",
            Self::NegZ => "-Z",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlyExportOptions {
    /// Number of target units in one source metre. This factor is applied to
    /// positions and Gaussian scales before Brush serializes the PLY.
    pub units_per_meter: f32,
    pub up_axis: UpAxis,
    pub world_frame: WorldFrame,
}

impl Default for PlyExportOptions {
    fn default() -> Self {
        Self {
            units_per_meter: 1.0,
            up_axis: UpAxis::NegZ,
            world_frame: WorldFrame::RightHandedXRightYDownZForward,
        }
    }
}

impl PlyExportOptions {
    pub fn validate(self) -> Result<Self, PlyExportError> {
        if !self.units_per_meter.is_finite() || self.units_per_meter <= 0.0 {
            return Err(PlyExportError::InvalidUnits);
        }
        if self.world_frame == WorldFrame::Unsupported {
            return Err(PlyExportError::InvalidWorldFrame);
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlyExportReport {
    pub destination: PointVersion,
    pub points: usize,
    pub sh_count: usize,
    pub units_per_meter: f32,
    pub up_axis: UpAxis,
}

impl PlyExportReport {
    pub fn for_snapshot(snapshot: &PointSnapshot, options: PlyExportOptions) -> Self {
        Self {
            destination: snapshot.version,
            points: snapshot.parameters.len(),
            sh_count: snapshot.parameters.sh_count(),
            units_per_meter: options.units_per_meter,
            up_axis: options.up_axis,
        }
    }
}

#[derive(Debug)]
pub enum PlyExportError {
    Cancelled,
    EmptySnapshot,
    SnapshotShape,
    InvalidUnits,
    InvalidWorldFrame,
    InvalidPlyHeader,
    InvalidParameters,
    Io(io::Error),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlyResumeError {
    ExactTrainingResumeForbidden,
    MissingResumeMetadata,
}

impl std::fmt::Display for PlyResumeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExactTrainingResumeForbidden => {
                f.write_str("a PLY export cannot be used as an exact training resume")
            }
            Self::MissingResumeMetadata => {
                f.write_str("the PLY has no exact training resume metadata")
            }
        }
    }
}

impl std::error::Error for PlyResumeError {}

impl std::fmt::Display for PlyExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("PLY export cancelled"),
            Self::EmptySnapshot => f.write_str("cannot export an empty snapshot"),
            Self::SnapshotShape => f.write_str("snapshot side tables do not match parameters"),
            Self::InvalidUnits => f.write_str("units_per_meter must be finite and positive"),
            Self::InvalidWorldFrame => f.write_str("unsupported world frame"),
            Self::InvalidParameters => f.write_str("non-finite Gaussian or invalid rotation"),
            Self::InvalidPlyHeader => f.write_str("encoder returned a PLY without a vertex header"),
            Self::Io(error) => write!(f, "PLY export I/O failed: {error}"),
        }
    }
}

impl std::error::Error for PlyExportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for PlyExportError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Validate a snapshot before an encoder allocates device or serialization
/// state. The side tables are deliberately checked even though PLY omits them.
pub fn validate_snapshot(
    snapshot: &PointSnapshot,
    options: PlyExportOptions,
) -> Result<PlyExportOptions, PlyExportError> {
    let options = options.validate()?;
    let n = snapshot.parameters.len();
    if n == 0 {
        return Err(PlyExportError::EmptySnapshot);
    }
    if snapshot.ids.len() != n
        || snapshot.parents.len() != n
        || snapshot.attributes.len() != n
        || snapshot.masks.len() != n
    {
        return Err(PlyExportError::SnapshotShape);
    }
    Ok(options)
}

/// Add Pensieve's explicit loss and coordinate contract to a Brush PLY.
pub fn decorate_ply(
    bytes: Vec<u8>,
    snapshot: &PointSnapshot,
    options: PlyExportOptions,
) -> Result<Vec<u8>, PlyExportError> {
    validate_snapshot(snapshot, options)?;
    metadata(bytes, snapshot.version, options)
}

fn metadata(
    mut bytes: Vec<u8>,
    version: PointVersion,
    options: PlyExportOptions,
) -> Result<Vec<u8>, PlyExportError> {
    let marker = b"element vertex ";
    let Some(offset) = bytes
        .windows(marker.len())
        .position(|window| window == marker)
    else {
        return Err(PlyExportError::InvalidPlyHeader);
    };
    let comments = format!(
        "comment Pensieve format: {FORMAT_VERSION}\ncomment Pensieve target units per metre: {}\ncomment Pensieve world frame: {}\ncomment Pensieve up axis: {}\ncomment Pensieve snapshot: asset={} topology={} data={}\ncomment Pensieve external fields lost: {LOST_FIELDS}\ncomment {RESUME_FORBIDDEN}\n",
        format_units_per_meter(options.units_per_meter),
        match options.world_frame {
            WorldFrame::RightHandedXRightYDownZForward =>
                "right-handed, X right, Y down, Z forward",
            WorldFrame::Unsupported => "unsupported",
        },
        options.up_axis.label(),
        version.asset.0,
        version.topology,
        version.data,
    );
    bytes.splice(offset..offset, comments.into_bytes());
    Ok(bytes)
}

// Real Brush SH basis blocks for Rx(-pi/2), ordered by the same coefficient
// layout as Brush's projection kernel. Each block is orthogonal within its
// band, so all view-dependent coefficients remain present and finite.
const SH_Z_ROTATION_L1: [[f32; 3]; 3] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
const SH_Z_ROTATION_L2: [[f32; 5]; 5] = [
    [0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -0.5, 0.0, -0.866_025_4],
    [-1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -0.866_025_4, 0.0, 0.5],
];
const SH_Z_ROTATION_L3: [[f32; 7]; 7] = [
    [0.0, 0.0, 0.0, -0.790_569_4, 0.0, 0.612_372_46, 0.0],
    [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, -0.612_372_46, 0.0, -0.790_569_4, 0.0],
    [0.790_569_4, 0.0, 0.612_372_46, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, -0.25, 0.0, -0.968_245_86],
    [-0.612_372_46, 0.0, 0.790_569_4, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, -0.968_245_86, 0.0, 0.25],
];
const SH_Z_ROTATION_L4: [[f32; 9]; 9] = [
    [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.935_414_3,
        0.0,
        0.353_553_38,
        0.0,
    ],
    [0.0, -0.75, 0.0, 0.661_437_8, 0.0, 0.0, 0.0, 0.0, 0.0],
    [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.353_553_38,
        0.0,
        -0.935_414_3,
        0.0,
    ],
    [0.0, 0.661_437_8, 0.0, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.375, 0.0, 0.559_017, 0.0, 0.739_509_94],
    [0.935_414_3, 0.0, 0.353_553_38, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.559_017, 0.0, 0.5, 0.0, -0.661_437_8],
    [
        -0.353_553_38,
        0.0,
        0.935_414_3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.0,
        0.0,
        0.0,
        0.0,
        0.739_509_94,
        0.0,
        -0.661_437_8,
        0.0,
        0.125,
    ],
];

fn apply_sh_band<const N: usize>(
    source: &[[f32; 3]],
    target: &mut [[f32; 3]; 25],
    start: usize,
    matrix: &[[f32; N]; N],
) {
    for column in 0..N {
        for channel in 0..3 {
            target[start + column][channel] = (0..N)
                .map(|row| source[start + row][channel] * matrix[row][column])
                .sum();
        }
    }
}

fn rotate_sh(source: &[[f32; 3]], axis: UpAxis) -> [[f32; 3]; 25] {
    let mut target = [[0.0; 3]; 25];
    target[..source.len()].copy_from_slice(source);
    match axis {
        UpAxis::NegY => {}
        UpAxis::Y => {
            const SIGNS: [f32; 25] = [
                1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0,
                1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0,
            ];
            for (index, sign) in SIGNS.into_iter().enumerate().take(source.len()) {
                target[index] = source[index].map(|value| value * sign);
            }
        }
        UpAxis::Z => {
            if source.len() >= 4 {
                apply_sh_band(source, &mut target, 1, &SH_Z_ROTATION_L1);
            }
            if source.len() >= 9 {
                apply_sh_band(source, &mut target, 4, &SH_Z_ROTATION_L2);
            }
            if source.len() >= 16 {
                apply_sh_band(source, &mut target, 9, &SH_Z_ROTATION_L3);
            }
            if source.len() >= 25 {
                apply_sh_band(source, &mut target, 16, &SH_Z_ROTATION_L4);
            }
        }
        _ => {}
    }
    target
}

/// Studio converts from the right-handed camera frame (up = -Y). Keep X
/// fixed and rotate both the centre and the Gaussian frame about X. The
/// caller owns staging and publication. Memory is bounded to one batch.
pub fn write_binary(
    mut out: impl Write,
    version: PointVersion,
    model: &PackedGaussians,
    options: PlyExportOptions,
    cancel: &Cancellation,
    mut written: impl FnMut(usize),
) -> Result<(), PlyExportError> {
    let options = options.validate()?;
    if model.is_empty() {
        return Err(PlyExportError::EmptySnapshot);
    }
    let (c, s) = match options.up_axis {
        UpAxis::NegY => (1., 0.),
        UpAxis::Y => (0., 1.),
        UpAxis::Z => (
            std::f32::consts::FRAC_1_SQRT_2,
            -std::f32::consts::FRAC_1_SQRT_2,
        ),
        _ => return Err(PlyExportError::InvalidWorldFrame),
    };
    let [x, y, z] = options.up_axis.vector();
    let k = model.sh_count();
    let mut header = format!(
        "ply
format binary_little_endian 1.0
comment Vertical axis: {x} {y} {z}
comment SH degree: {}
comment SplatRenderMode: default
element vertex {}
",
        k.isqrt() - 1,
        model.len()
    )
    .into_bytes();
    for name in [
        "x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1", "rot_2",
        "rot_3", "f_dc_0", "f_dc_1", "f_dc_2",
    ] {
        writeln!(header, "property float {name}")?;
    }
    for index in 0..3 * (k - 1) {
        writeln!(header, "property float f_rest_{index}")?;
    }
    writeln!(header, "end_header")?;
    cancel.check().map_err(|_| PlyExportError::Cancelled)?;
    out.write_all(&metadata(header, version, options)?)?;
    let units = options.units_per_meter;
    let offset = units.ln();
    let mut batch = Vec::with_capacity(65536);
    for i in 0..model.len() {
        let point = model.point(i).unwrap();
        if point
            .sh
            .iter()
            .flat_map(|coefficient| coefficient.iter())
            .any(|value| !value.is_finite())
        {
            return Err(PlyExportError::InvalidParameters);
        }
        let sh = rotate_sh(point.sh, options.up_axis);
        let [x, y, z] = *point.position;
        let (y, z) = match options.up_axis {
            UpAxis::Y => (-y, -z),
            UpAxis::Z => (z, -y),
            _ => (y, z),
        };
        let [w, a, b, d] = *point.rotation_wxyz;
        let norm = w * w + a * a + b * b + d * d;
        if !norm.is_finite() || norm <= f32::MIN_POSITIVE {
            return Err(PlyExportError::InvalidParameters);
        }
        let norm = norm.sqrt();
        let [sx, sy, sz] = *point.log_scale;
        let fields = [
            x * units,
            y * units,
            z * units,
            sx + offset,
            sy + offset,
            sz + offset,
            point.opacity_logit,
            (c * w - s * a) / norm,
            (s * w + c * a) / norm,
            (c * b - s * d) / norm,
            (s * b + c * d) / norm,
        ];
        let rest = (0..3).flat_map(|channel| sh[1..k].iter().map(move |rgb| rgb[channel]));
        for value in fields.into_iter().chain(sh[0]).chain(rest) {
            if !value.is_finite() {
                return Err(PlyExportError::InvalidParameters);
            }
            batch.extend_from_slice(&value.to_le_bytes());
        }
        if batch.len() >= 64 * 1024 || i + 1 == model.len() {
            cancel.check().map_err(|_| PlyExportError::Cancelled)?;
            out.write_all(&batch)?;
            written(i + 1);
            batch.clear();
        }
    }
    Ok(())
}

/// Contract boundary for callers that might otherwise mistake a render PLY
/// for a checkpoint. A PLY contains no optimizer state or topology history,
/// so exact training resume is rejected even when Pensieve metadata is absent.
pub fn validate_for_exact_training_resume(bytes: &[u8]) -> Result<(), PlyResumeError> {
    if bytes
        .windows(RESUME_FORBIDDEN.len())
        .any(|window| window == RESUME_FORBIDDEN.as_bytes())
    {
        Err(PlyResumeError::ExactTrainingResumeForbidden)
    } else {
        Err(PlyResumeError::MissingResumeMetadata)
    }
}

/// Publish a complete PLY through a same-directory temporary file. The target
/// is unchanged until all bytes are written, synced and the cancellation token
/// has passed its final check. Failed or cancelled writes remove the temporary
/// file and never leave a pseudo-complete destination.
pub fn write_atomically(
    path: &Path,
    bytes: &[u8],
    cancellation: &Cancellation,
) -> Result<(), PlyExportError> {
    write_atomically_observed(path, bytes, cancellation, |_| {})
}

fn temporary_path(path: &Path) -> PathBuf {
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    temporary_path_for_sequence(path, sequence)
}

fn temporary_path_for_sequence(path: &Path, sequence: u64) -> PathBuf {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("ply");
    path.with_file_name(format!(
        ".{name}.pensieve-{pid}-{sequence}.tmp",
        pid = std::process::id()
    ))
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

fn write_atomically_observed(
    path: &Path,
    bytes: &[u8],
    cancellation: &Cancellation,
    after_chunk: impl FnMut(usize),
) -> Result<(), PlyExportError> {
    write_atomically_observed_with(path, bytes, cancellation, after_chunk, |file, chunk| {
        file.write_all(chunk)
    })
}

fn write_atomically_observed_with(
    path: &Path,
    bytes: &[u8],
    cancellation: &Cancellation,
    mut after_chunk: impl FnMut(usize),
    mut write_chunk: impl FnMut(&mut File, &[u8]) -> io::Result<()>,
) -> Result<(), PlyExportError> {
    cancellation
        .check()
        .map_err(|_| PlyExportError::Cancelled)?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        return Err(PlyExportError::Io(io::Error::new(
            io::ErrorKind::NotFound,
            "PLY output directory is missing",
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
    for (index, chunk) in bytes.chunks(64 * 1024).enumerate() {
        cancellation
            .check()
            .map_err(|_| PlyExportError::Cancelled)?;
        write_chunk(&mut file, chunk)?;
        after_chunk(index);
    }
    cancellation
        .check()
        .map_err(|_| PlyExportError::Cancelled)?;
    file.sync_all()?;
    drop(file);
    cancellation
        .check()
        .map_err(|_| PlyExportError::Cancelled)?;
    fs::rename(&temporary, path)?;
    guard.committed = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_engine::PackedGaussians;
    use pensieve_scene::{AssetId, EditMasks, PointAttributes, StablePointId};
    use std::{collections::BTreeMap, fs, path::PathBuf, sync::Mutex};
    use tempfile::tempdir;

    static IO_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct CurrentDirectory(PathBuf);

    impl Drop for CurrentDirectory {
        fn drop(&mut self) {
            let _ = std::env::set_current_dir(&self.0);
        }
    }

    fn snapshot(n: usize) -> PointSnapshot {
        PointSnapshot {
            version: PointVersion {
                asset: AssetId(9),
                topology: 3,
                data: 4,
            },
            last_issued: n as u64,
            ids: (1..=n as u64).map(StablePointId).collect(),
            parents: vec![None; n],
            attributes: vec![
                PointAttributes {
                    local: 7,
                    overrides: BTreeMap::new()
                };
                n
            ],
            masks: EditMasks::new(n).unwrap(),
            parameters: PackedGaussians::from_parts(
                n,
                1,
                vec![0.0; n * 10],
                vec![0.5; n * 3],
                vec![0.0; n],
            )
            .unwrap(),
        }
    }

    #[test]
    fn metadata_declares_units_axes_snapshot_and_loss_boundary() {
        let mut bytes =
            b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nend_header\n".to_vec();
        let snap = snapshot(1);
        bytes = decorate_ply(bytes, &snap, PlyExportOptions::default()).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("Pensieve target units per metre: 1.000000000"));
        assert!(text.contains("Pensieve world frame: right-handed, X right, Y down, Z forward"));
        assert!(text.contains("Pensieve up axis: -Z"));
        assert!(text.contains(LOST_FIELDS));
        assert!(text.contains(RESUME_FORBIDDEN));
        assert_eq!(
            validate_for_exact_training_resume(&bytes),
            Err(PlyResumeError::ExactTrainingResumeForbidden)
        );
    }

    #[test]
    fn metadata_preserves_positive_subnanometer_units() {
        let bytes = decorate_ply(
            b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nend_header\n".to_vec(),
            &snapshot(1),
            PlyExportOptions {
                units_per_meter: 1e-10,
                ..Default::default()
            },
        )
        .unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("Pensieve target units per metre: 1e-10"));
        assert!(!text.contains("Pensieve target units per metre: 0"));
    }

    #[test]
    fn rejects_empty_invalid_units_and_inconsistent_side_tables() {
        let mut empty = snapshot(0);
        assert!(matches!(
            validate_snapshot(&empty, PlyExportOptions::default()),
            Err(PlyExportError::EmptySnapshot)
        ));
        let options = PlyExportOptions {
            units_per_meter: f32::NAN,
            ..Default::default()
        };
        assert!(matches!(
            validate_snapshot(&snapshot(1), options),
            Err(PlyExportError::InvalidUnits)
        ));
        empty.ids.push(StablePointId(1));
        assert!(matches!(
            validate_snapshot(&empty, PlyExportOptions::default()),
            Err(PlyExportError::EmptySnapshot)
        ));
        let mut malformed = snapshot(1);
        malformed.attributes.clear();
        assert!(matches!(
            validate_snapshot(&malformed, PlyExportOptions::default()),
            Err(PlyExportError::SnapshotShape)
        ));
    }

    #[test]
    fn cancellation_and_rename_failures_leave_no_temp_or_partial_target() {
        let _lock = IO_TEST_LOCK.lock().unwrap();
        let dir = tempdir().unwrap();
        let path = dir.path().join("cloud.ply");
        fs::write(&path, b"old").unwrap();
        let token = Cancellation::default();
        token.cancel();
        assert!(matches!(
            write_atomically(&path, b"new", &token),
            Err(PlyExportError::Cancelled)
        ));
        assert_eq!(fs::read(&path).unwrap(), b"old");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);

        let target_dir = dir.path().join("target-dir");
        fs::create_dir(&target_dir).unwrap();
        let token = Cancellation::default();
        assert!(matches!(
            write_atomically(&target_dir, b"new", &token),
            Err(PlyExportError::Io(_))
        ));
        assert!(target_dir.is_dir());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn replacement_is_atomic_after_sync() {
        let _lock = IO_TEST_LOCK.lock().unwrap();
        let dir = tempdir().unwrap();
        let path = dir.path().join("cloud.ply");
        let token = Cancellation::default();
        write_atomically(&path, b"complete", &token).unwrap();
        assert_eq!(fs::read(path).unwrap(), b"complete");
    }

    #[test]
    fn relative_output_path_uses_the_current_directory() {
        let _lock = IO_TEST_LOCK.lock().unwrap();
        let dir = tempdir().unwrap();
        let previous = std::env::current_dir().unwrap();
        let _restore = CurrentDirectory(previous);
        std::env::set_current_dir(dir.path()).unwrap();

        write_atomically(
            Path::new("cloud.ply"),
            b"relative",
            &Cancellation::default(),
        )
        .unwrap();

        assert_eq!(fs::read("cloud.ply").unwrap(), b"relative");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn cancellation_between_chunks_removes_the_temporary_file() {
        let _lock = IO_TEST_LOCK.lock().unwrap();
        let dir = tempdir().unwrap();
        let path = dir.path().join("cloud.ply");
        let token = Cancellation::default();
        let bytes = vec![7u8; 64 * 1024 + 1];
        let result = write_atomically_observed(&path, &bytes, &token, |index| {
            if index == 0 {
                token.cancel();
            }
        });
        assert!(matches!(result, Err(PlyExportError::Cancelled)));
        assert!(!path.exists());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn temporary_collision_preserves_unowned_temp_and_existing_target() {
        let _lock = IO_TEST_LOCK.lock().unwrap();
        let dir = tempdir().unwrap();
        let path = dir.path().join("cloud.ply");
        let temporary = temporary_path_for_sequence(&path, TEMP_SEQUENCE.load(Ordering::Relaxed));
        fs::write(&path, b"existing-target").unwrap();
        fs::write(&temporary, b"preexisting-unowned-temp").unwrap();

        let result = write_atomically(&path, b"new", &Cancellation::default());
        match result {
            Err(PlyExportError::Io(error)) => {
                assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
            }
            other => panic!("expected AlreadyExists, got {other:?}"),
        }
        assert_eq!(fs::read(&temporary).unwrap(), b"preexisting-unowned-temp");
        assert_eq!(fs::read(&path).unwrap(), b"existing-target");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn write_failure_removes_the_owned_temporary_file_and_preserves_target() {
        let _lock = IO_TEST_LOCK.lock().unwrap();
        let dir = tempdir().unwrap();
        let path = dir.path().join("cloud.ply");
        fs::write(&path, b"existing-target").unwrap();
        let bytes = vec![7u8; 64 * 1024 + 1];
        let mut writes = 0;
        let result = write_atomically_observed_with(
            &path,
            &bytes,
            &Cancellation::default(),
            |_| {},
            |file, chunk| {
                if writes == 1 {
                    return Err(io::Error::other("injected write failure"));
                }
                writes += 1;
                file.write_all(chunk)
            },
        );
        match result {
            Err(PlyExportError::Io(error)) => {
                assert_eq!(error.kind(), io::ErrorKind::Other);
            }
            other => panic!("expected injected write failure, got {other:?}"),
        }
        assert_eq!(fs::read(&path).unwrap(), b"existing-target");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn corrupt_ply_without_a_vertex_header_is_rejected() {
        let error = decorate_ply(
            b"ply\nend_header\n".to_vec(),
            &snapshot(1),
            PlyExportOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(error, PlyExportError::InvalidPlyHeader));
    }
}
