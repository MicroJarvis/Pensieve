//! Decode a validated host batch without creating tensors or a GPU device.
use crate::SplatFields;
use pensieve_engine::PackedGaussians;
use pensieve_io::ply::{DecodeError, PlyBatch, PlyDecoder};

pub struct BrushPly;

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
