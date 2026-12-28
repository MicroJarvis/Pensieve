//! Decode a validated host batch without creating tensors or a GPU device.
use crate::BrushViewer;
use crate::SplatFields;
use pensieve_core::Cancellation;
use pensieve_engine::PackedGaussians;
use pensieve_io::ply::{DecodeError, PlyBatch, PlyDecoder};
use pensieve_io::ply_export::{
    PlyExportError, PlyExportOptions, PlyExportReport, decorate_ply, validate_snapshot,
    write_atomically,
};
use pensieve_scene::{AssetPoints, PointError, PointSnapshot, PointVersion};

pub struct BrushPly;

#[derive(Debug)]
pub enum BrushPlyExportError {
    Contract(PlyExportError),
    Brush(brush_serde::ExportError),
    InvalidParameters,
    Snapshot(PointError),
}

impl std::fmt::Display for BrushPlyExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Contract(error) => error.fmt(f),
            Self::Brush(error) => write!(f, "Brush PLY serialization failed: {error}"),
            Self::InvalidParameters => f.write_str("snapshot contains invalid Gaussian parameters"),
            Self::Snapshot(error) => write!(f, "snapshot lookup failed: {error:?}"),
        }
    }
}

impl std::error::Error for BrushPlyExportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Contract(error) => Some(error),
            Self::Brush(error) => Some(error),
            Self::InvalidParameters | Self::Snapshot(_) => None,
        }
    }
}

impl From<PlyExportError> for BrushPlyExportError {
    fn from(error: PlyExportError) -> Self {
        Self::Contract(error)
    }
}

/// Use the same Brush device already attached to the viewer for a complete,
/// immutable point snapshot. The source snapshot is cloned before callers can
/// publish another edit or training step, and PLY metadata names all omitted
/// Pensieve state.
impl BrushViewer {
    pub fn export_ply(
        &self,
        snapshot: &PointSnapshot,
        path: &std::path::Path,
        options: PlyExportOptions,
        cancellation: &Cancellation,
    ) -> Result<PlyExportReport, BrushPlyExportError> {
        BrushPly::write_snapshot(snapshot, path, options, cancellation)
    }

    pub fn export_asset(
        &self,
        points: &AssetPoints,
        version: PointVersion,
        path: &std::path::Path,
        options: PlyExportOptions,
        cancellation: &Cancellation,
    ) -> Result<PlyExportReport, BrushPlyExportError> {
        let snapshot = points
            .snapshot_at(version)
            .map_err(BrushPlyExportError::Snapshot)?;
        self.export_ply(&snapshot, path, options, cancellation)
    }
}

impl BrushPly {
    /// Host-only #135 path shared by the viewer and evaluated deliveries.
    pub fn write_snapshot(
        snapshot: &PointSnapshot,
        path: &std::path::Path,
        options: PlyExportOptions,
        cancellation: &Cancellation,
    ) -> Result<PlyExportReport, BrushPlyExportError> {
        let options = validate_snapshot(snapshot, options)?;
        cancellation
            .check()
            .map_err(|_| BrushPlyExportError::Contract(PlyExportError::Cancelled))?;
        validate_parameters(snapshot)?;
        let bytes = encode_snapshot(snapshot, options);
        cancellation
            .check()
            .map_err(|_| BrushPlyExportError::Contract(PlyExportError::Cancelled))?;
        let bytes = decorate_ply(bytes, snapshot, options)?;
        write_atomically(path, &bytes, cancellation).map_err(BrushPlyExportError::Contract)?;
        Ok(PlyExportReport::for_snapshot(snapshot, options))
    }
}

fn encode_snapshot(snapshot: &PointSnapshot, options: PlyExportOptions) -> Vec<u8> {
    let parameters = &snapshot.parameters;
    let count = parameters.len();
    let sh_count = parameters.sh_count();
    let degree = snapshot.parameters.sh_count().isqrt() - 1;
    let mut bytes = format!(
        "ply\nformat binary_little_endian 1.0\ncomment Exported from Brush\ncomment Vertical axis: {} {} {}\ncomment SH degree: {degree}\ncomment SplatRenderMode: default\nelement vertex {count}\n",
        options.up_axis.vector()[0],
        options.up_axis.vector()[1],
        options.up_axis.vector()[2],
    )
    .into_bytes();
    for name in [
        "x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1", "rot_2",
        "rot_3", "f_dc_0", "f_dc_1", "f_dc_2",
    ] {
        bytes.extend_from_slice(format!("property float {name}\n").as_bytes());
    }
    for index in 0..3 * sh_count.saturating_sub(1) {
        bytes.extend_from_slice(format!("property float f_rest_{index}\n").as_bytes());
    }
    bytes.extend_from_slice(b"end_header\n");

    let transforms = parameters.transforms();
    let sh = parameters.sh();
    let opacity = parameters.opacity_logits();
    let scale_offset = options.units_per_meter.ln();
    for point in 0..count {
        let transform = &transforms[point * 10..][..10];
        for value in transform[..3]
            .iter()
            .map(|value| *value * options.units_per_meter)
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in transform[7..10].iter().map(|value| *value + scale_offset) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&opacity[point].to_le_bytes());
        let quaternion = &transform[3..7];
        let norm = quaternion
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        for value in quaternion.iter().map(|value| *value / norm) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for channel in 0..3 {
            bytes.extend_from_slice(&sh[(point * sh_count) * 3 + channel].to_le_bytes());
        }
        for channel in 0..3 {
            for coefficient in 1..sh_count {
                bytes.extend_from_slice(
                    &sh[(point * sh_count + coefficient) * 3 + channel].to_le_bytes(),
                );
            }
        }
    }
    bytes
}

fn validate_parameters(snapshot: &PointSnapshot) -> Result<(), BrushPlyExportError> {
    let parameters = &snapshot.parameters;
    if parameters
        .transforms()
        .iter()
        .chain(parameters.sh())
        .chain(parameters.opacity_logits())
        .any(|value| !value.is_finite())
    {
        return Err(BrushPlyExportError::InvalidParameters);
    }
    for row in parameters.transforms().as_chunks::<10>().0 {
        let norm = row[3..7].iter().map(|value| value * value).sum::<f32>();
        if !norm.is_finite() || norm <= f32::MIN_POSITIVE {
            return Err(BrushPlyExportError::InvalidParameters);
        }
    }
    Ok(())
}

impl PlyDecoder for BrushPly {
    fn decode(&self, batch: PlyBatch<'_>) -> Result<PackedGaussians, DecodeError> {
        let message = pollster::block_on(brush_serde::import::load_splat_from_ply(
            batch.bytes(),
            None,
        ))
        .map_err(|e| DecodeError::Reader(e.to_string()))?;
        let data = message.data;
        if data.num_splats() != message.meta.total_splats as usize {
            return Err(DecodeError::Shape);
        }
        SplatFields {
            positions: data.means,
            rotations_wxyz: data.rotations.ok_or(DecodeError::Missing("rot_0"))?,
            log_scales: data.log_scales.ok_or(DecodeError::Missing("scale_0"))?,
            sh: data.sh_coeffs.ok_or(DecodeError::Missing("f_dc_0"))?,
            opacity_logits: data.raw_opacities.ok_or(DecodeError::Missing("opacity"))?,
            sh_count: batch.sh_count(),
        }
        .try_into()
        .map_err(DecodeError::Layout)
    }
}

#[cfg(test)]
mod tests;
