use pensieve_engine::{LayoutError, PackedGaussians};

/// Host fields in the order expected by Brush's raw splat constructor.
/// No renderer state or tensor handles. N is the number of opacity logits.
/// Carry K explicitly so that empty models can round-trip on the host.
/// Do not upload an empty model (Brush infers K by dividing by N).
#[derive(Debug)]
pub struct SplatFields {
    pub positions: Vec<f32>,
    pub rotations_wxyz: Vec<f32>,
    pub log_scales: Vec<f32>,
    /// Point-major, coefficient-major, then RGB.
    pub sh: Vec<f32>,
    pub opacity_logits: Vec<f32>,
    pub sh_count: usize,
}

impl TryFrom<SplatFields> for PackedGaussians {
    type Error = LayoutError;

    fn try_from(fields: SplatFields) -> Result<Self, Self::Error> {
        let n = fields.opacity_logits.len();
        let len = n.checked_mul(10).ok_or(LayoutError::SizeOverflow)?;
        if fields.positions.len() != n * 3
            || fields.rotations_wxyz.len() != n * 4
            || fields.log_scales.len() != n * 3
        {
            return Err(LayoutError::TransformShape);
        }
        let mut transforms = Vec::with_capacity(len);
        for i in 0..n {
            transforms.extend_from_slice(&fields.positions[i * 3..][..3]);
            transforms.extend_from_slice(&fields.rotations_wxyz[i * 4..][..4]);
            transforms.extend_from_slice(&fields.log_scales[i * 3..][..3]);
        }
        Self::from_parts(
            n,
            fields.sh_count,
            transforms,
            fields.sh,
            fields.opacity_logits,
        )
    }
}

impl From<PackedGaussians> for SplatFields {
    fn from(model: PackedGaussians) -> Self {
        let n = model.len();
        let sh_count = model.sh_count();
        let (transforms, sh, opacity_logits) = model.into_parts();
        let mut positions = Vec::with_capacity(n * 3);
        let mut rotations_wxyz = Vec::with_capacity(n * 4);
        let mut log_scales = Vec::with_capacity(n * 3);
        for row in transforms.as_chunks::<10>().0 {
            positions.extend_from_slice(&row[..3]);
            rotations_wxyz.extend_from_slice(&row[3..7]);
            log_scales.extend_from_slice(&row[7..]);
        }
        Self {
            positions,
            rotations_wxyz,
            log_scales,
            sh,
            opacity_logits,
            sh_count,
        }
    }
}

#[cfg(test)]
mod tests;
