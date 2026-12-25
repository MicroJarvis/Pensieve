//! Owned, row-major FP32 parameters for a single model revision.
//! No normalization, activation or conversion is applied to stored values.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    UnsupportedShCount(usize),
    SizeOverflow,
    TransformShape,
    ShShape,
    OpacityShape,
}

/// A borrowed point. Rotation is scalar first, unlike scene instance transforms.
#[derive(Debug)]
pub struct Gaussian<'a> {
    pub position: &'a [f32; 3],
    pub rotation_wxyz: &'a [f32; 4],
    pub log_scale: &'a [f32; 3],
    /// K RGB triples, DC first.
    pub sh: &'a [[f32; 3]],
    pub opacity_logit: f32,
}

/// Three contiguous buffers. Empty models retain their SH count.
#[derive(Debug)]
pub struct PackedGaussians {
    k: usize,
    transforms: Vec<f32>,
    sh: Vec<f32>,
    opacity_logits: Vec<f32>,
}

impl PackedGaussians {
    /// Take ownership without copying. K is the number of coefficients per
    /// channel, (degree + 1)^2 for degrees 0 through 4.
    pub fn from_parts(
        n: usize,
        k: usize,
        transforms: Vec<f32>,
        sh: Vec<f32>,
        opacity_logits: Vec<f32>,
    ) -> Result<Self, LayoutError> {
        if !matches!(k, 1 | 4 | 9 | 16 | 25) {
            return Err(LayoutError::UnsupportedShCount(k));
        }
        let transform_len = n.checked_mul(10).ok_or(LayoutError::SizeOverflow)?;
        let sh_len = n.checked_mul(k * 3).ok_or(LayoutError::SizeOverflow)?;
        if transforms.len() != transform_len {
            return Err(LayoutError::TransformShape);
        }
        if sh.len() != sh_len {
            return Err(LayoutError::ShShape);
        }
        if opacity_logits.len() != n {
            return Err(LayoutError::OpacityShape);
        }
        Ok(Self {
            k,
            transforms,
            sh,
            opacity_logits,
        })
    }

    pub fn len(&self) -> usize {
        self.opacity_logits.len()
    }

    pub fn is_empty(&self) -> bool {
        self.opacity_logits.is_empty()
    }

    pub fn sh_count(&self) -> usize {
        self.k
    }

    /// `[N, 10]`, each row XYZ, WXYZ, log-scale XYZ.
    pub fn transforms(&self) -> &[f32] {
        &self.transforms
    }

    /// `[N, K, 3]`, RGB innermost.
    pub fn sh(&self) -> &[f32] {
        &self.sh
    }

    /// `[N]`, before sigmoid.
    pub fn opacity_logits(&self) -> &[f32] {
        &self.opacity_logits
    }

    pub fn point(&self, index: usize) -> Option<Gaussian<'_>> {
        let row = self.transforms.as_chunks::<10>().0.get(index)?;
        let (position, rest) = row.split_first_chunk::<3>()?;
        let (rotation_wxyz, log_scale) = rest.split_first_chunk::<4>()?;
        let start = index * self.k;
        Some(Gaussian {
            position,
            rotation_wxyz,
            log_scale: log_scale.try_into().ok()?,
            sh: &self.sh.as_chunks::<3>().0[start..start + self.k],
            opacity_logit: self.opacity_logits[index],
        })
    }

    /// Return transforms, SH and opacity logits in storage order.
    pub fn into_parts(self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        (self.transforms, self.sh, self.opacity_logits)
    }
}

#[cfg(test)]
mod tests {
    use super::{LayoutError::*, PackedGaussians};

    #[test]
    fn rejects_bad_dimensions_before_exposing_points() {
        for (n, k, t, s, a, error) in [
            (0, 0, 0, 0, 0, UnsupportedShCount(0)),
            (1, 3, 10, 9, 1, UnsupportedShCount(3)),
            (0, usize::MAX, 0, 0, 0, UnsupportedShCount(usize::MAX)),
            (usize::MAX, 1, 0, 0, 0, SizeOverflow),
            (usize::MAX / 10, 16, 0, 0, 0, SizeOverflow),
            (1, 1, 9, 3, 1, TransformShape),
            (1, 1, 11, 3, 1, TransformShape),
            (2, 16, 20, 95, 2, ShShape),
            (2, 16, 20, 97, 2, ShShape),
            (2, 1, 20, 6, 1, OpacityShape),
            (0, 16, 0, 0, 1, OpacityShape),
        ] {
            assert_eq!(
                PackedGaussians::from_parts(n, k, vec![0.; t], vec![0.; s], vec![0.; a])
                    .unwrap_err(),
                error
            );
        }
    }
}
