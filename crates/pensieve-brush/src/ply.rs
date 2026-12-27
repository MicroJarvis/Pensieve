//! Decode a validated host batch without creating tensors or a GPU device.
use crate::BrushViewer;
use crate::SplatFields;
use brush_render::gaussian_splats::{SplatRenderMode, Splats};
use burn::tensor::Device;
use glam::Vec3;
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
        let options = validate_snapshot(snapshot, options)?;
        cancellation
            .check()
            .map_err(|_| BrushPlyExportError::Contract(PlyExportError::Cancelled))?;
        validate_parameters(snapshot)?;
        let device: Device = self.export_device().clone().into();
        let bytes = encode_snapshot(snapshot, options, &device)?;
        cancellation
            .check()
            .map_err(|_| BrushPlyExportError::Contract(PlyExportError::Cancelled))?;
        let bytes = decorate_ply(bytes, snapshot, options)?;
        write_atomically(path, &bytes, cancellation).map_err(BrushPlyExportError::Contract)?;
        Ok(PlyExportReport::for_snapshot(snapshot, options))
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

fn encode_snapshot(
    snapshot: &PointSnapshot,
    options: PlyExportOptions,
    device: &Device,
) -> Result<Vec<u8>, BrushPlyExportError> {
    let fields: SplatFields = snapshot.parameters.clone().into();
    let degree = snapshot.parameters.sh_count().isqrt() - 1;
    let splats = Splats::from_raw(
        fields.positions,
        fields.rotations_wxyz,
        fields.log_scales,
        fields.sh,
        fields.opacity_logits,
        SplatRenderMode::Default,
        device,
    )
    .with_sh_degree(degree as u32)
    .scaled(options.units_per_meter);
    pollster::block_on(brush_serde::splat_to_ply(
        splats,
        Some(Vec3::from_array(options.up_axis.vector())),
    ))
    .map_err(BrushPlyExportError::Brush)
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
