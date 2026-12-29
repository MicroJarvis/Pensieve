//! Owned, row-major FP32 parameters for a single model revision.
//! No normalization, activation or conversion is applied to stored values.

use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    UnsupportedShCount(usize),
    SizeOverflow,
    TransformShape,
    ShShape,
    OpacityShape,
    OutOfBounds(usize),
    AllocationFailed,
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

/// Three contiguous buffers. Immutable source snapshots share their backing
/// allocations. Detach only the fields actually edited by a writer.
#[derive(Debug, Clone)]
pub struct PackedGaussians {
    k: usize,
    transforms: Arc<Vec<f32>>,
    sh: Arc<Vec<f32>>,
    opacity_logits: Arc<Vec<f32>>,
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
            transforms: Arc::new(transforms),
            sh: Arc::new(sh),
            opacity_logits: Arc::new(opacity_logits),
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

    pub fn transforms_mut(&mut self) -> &mut [f32] {
        Arc::make_mut(&mut self.transforms).as_mut_slice()
    }

    /// `[N, K, 3]`, RGB innermost.
    pub fn sh(&self) -> &[f32] {
        &self.sh
    }

    /// Mutable `[N, K, 3]` storage on an exclusively owned model.
    pub fn sh_mut(&mut self) -> &mut [f32] {
        Arc::make_mut(&mut self.sh).as_mut_slice()
    }

    /// `[N]`, before sigmoid.
    pub fn opacity_logits(&self) -> &[f32] {
        &self.opacity_logits
    }

    /// Mutable raw logits on an exclusively owned model.
    pub fn opacity_logits_mut(&mut self) -> &mut [f32] {
        Arc::make_mut(&mut self.opacity_logits).as_mut_slice()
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

    /// Copy complete rows into output order. Repeated source rows are legal
    /// here. Identity and uniqueness belong to the owning asset.
    pub fn gather(&self, rows: &[usize]) -> Result<Self, LayoutError> {
        for &i in rows {
            self.check_index(i)?;
        }
        let gather = |src: &[f32], width: usize| {
            let mut dst = Vec::new();
            let count = rows
                .len()
                .checked_mul(width)
                .ok_or(LayoutError::SizeOverflow)?;
            dst.try_reserve_exact(count)
                .map_err(|_| LayoutError::AllocationFailed)?;
            for &i in rows {
                dst.extend_from_slice(&src[i * width..(i + 1) * width]);
            }
            Ok(dst)
        };
        Ok(Self {
            k: self.k,
            transforms: Arc::new(gather(&self.transforms, 10)?),
            sh: Arc::new(gather(&self.sh, self.k * 3)?),
            opacity_logits: Arc::new(gather(&self.opacity_logits, 1)?),
        })
    }

    fn check_index(&self, i: usize) -> Result<(), LayoutError> {
        if i >= self.len() {
            return Err(LayoutError::OutOfBounds(i));
        }
        Ok(())
    }

    pub fn swap(&mut self, a: usize, b: usize) -> Result<(), LayoutError> {
        self.check_index(a)?;
        self.check_index(b)?;
        for (buffer, width) in [(&mut self.transforms, 10), (&mut self.sh, self.k * 3)] {
            let buffer = Arc::make_mut(buffer);
            for j in 0..width {
                buffer.swap(a * width + j, b * width + j);
            }
        }
        Arc::make_mut(&mut self.opacity_logits).swap(a, b);
        Ok(())
    }

    /// Reserve all three buffers before changing any row or length.
    pub fn append(&mut self, other: &Self) -> Result<(), LayoutError> {
        if self.k != other.k {
            return Err(LayoutError::ShShape);
        }
        for (dst, src) in [
            (&mut self.transforms, &other.transforms),
            (&mut self.sh, &other.sh),
            (&mut self.opacity_logits, &other.opacity_logits),
        ] {
            Arc::make_mut(dst)
                .try_reserve(src.len())
                .map_err(|_| LayoutError::AllocationFailed)?;
        }
        Arc::make_mut(&mut self.transforms).extend_from_slice(&other.transforms);
        Arc::make_mut(&mut self.sh).extend_from_slice(&other.sh);
        Arc::make_mut(&mut self.opacity_logits).extend_from_slice(&other.opacity_logits);
        Ok(())
    }

    /// Return transforms, SH and opacity logits in storage order.
    pub fn into_parts(self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        (
            Arc::unwrap_or_clone(self.transforms),
            Arc::unwrap_or_clone(self.sh),
            Arc::unwrap_or_clone(self.opacity_logits),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{LayoutError::*, PackedGaussians};

    #[test]
    fn snapshots_share_until_written() {
        let original =
            PackedGaussians::from_parts(1, 1, vec![1.; 10], vec![2.; 3], vec![3.]).unwrap();
        let mut edit = original.clone();
        assert_eq!(edit.transforms().as_ptr(), original.transforms().as_ptr());
        edit.transforms_mut()[0] = 4.;
        assert_ne!(edit.transforms().as_ptr(), original.transforms().as_ptr());
        assert_eq!(edit.sh().as_ptr(), original.sh().as_ptr());
        assert_eq!(
            edit.opacity_logits().as_ptr(),
            original.opacity_logits().as_ptr()
        );
        edit.append(&original).unwrap();
        edit.swap(0, 1).unwrap();
        edit.opacity_logits_mut()[0] = 5.;
        edit.sh_mut()[1] = 6.;
        assert_eq!(edit.transforms()[10], 4.);
        assert_eq!(original.into_parts(), (vec![1.; 10], vec![2.; 3], vec![3.]));
    }

    #[test]
    fn row_edits_reject_invalid_sources_before_writing() {
        let mut p =
            PackedGaussians::from_parts(2, 1, vec![1.; 20], vec![2.; 6], vec![3., 4.]).unwrap();
        let other =
            PackedGaussians::from_parts(1, 16, vec![5.; 10], vec![6.; 48], vec![7.]).unwrap();
        assert_eq!(p.gather(&[1, 0, 2]).unwrap_err(), OutOfBounds(2));
        assert_eq!(p.swap(1, usize::MAX), Err(OutOfBounds(usize::MAX)));
        assert_eq!(p.append(&other), Err(ShShape));
        assert_eq!(
            p.gather(&[1, 1, 0]).unwrap().opacity_logits(),
            &[4., 4., 3.]
        );
        assert_eq!(p.into_parts(), (vec![1.; 20], vec![2.; 6], vec![3., 4.]));
    }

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
