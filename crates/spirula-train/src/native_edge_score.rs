//! One equal-resolution view of the pinned Vulkan `canny.slang` score maps.

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use std::mem::size_of;

const TILE: usize = 16;
const LUMA_HALO: usize = 4;
const LUMA_WIDTH: usize = TILE + 2 * LUMA_HALO;
const BLUR_WIDTH: usize = TILE + 4;
const SOBEL_WIDTH: usize = TILE + 2;
const RADIX_BUCKETS: usize = 256;
const BLUR: [[f32; 5]; 5] = [
    [2.0, 4.0, 5.0, 4.0, 2.0],
    [4.0, 9.0, 12.0, 9.0, 4.0],
    [5.0, 12.0, 15.0, 12.0, 5.0],
    [4.0, 9.0, 12.0, 9.0, 4.0],
    [2.0, 4.0, 5.0, 4.0, 2.0],
];
const SOBEL: [[f32; 3]; 3] = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]];

#[derive(Clone, Copy, Default)]
struct SobelSample {
    dx: f32,
    dy: f32,
    magnitude: f32,
}

struct EdgeTile {
    luma: [[(f32, bool); LUMA_WIDTH]; LUMA_WIDTH],
    blurred: [[f32; BLUR_WIDTH]; BLUR_WIDTH],
    sobel: [[SobelSample; SOBEL_WIDTH]; SOBEL_WIDTH],
}

fn err(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("edge score error")
        .with_context(ContextKey::Field, "edge_aware")
        .expect("field")
}

fn luma([red, green, blue]: [f32; 3]) -> f32 {
    0.299 * red + 0.587 * green + 0.114 * blue
}

/// Host payload peak for [`native_edge_score_cpu`], excluding borrowed input.
pub fn native_edge_score_host_peak(width: u32, height: u32) -> Result<u64, DomainError> {
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 || pixels > u64::from(u32::MAX) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "invalid edge map dimensions",
        ));
    }
    Ok(pixels * size_of::<f32>() as u64 + size_of::<EdgeTile>() as u64)
}

/// Produce a GT-only `edge_aware` score map for one RGB view. `mask` uses
/// equal-resolution keep bits. The budget covers the output and one scratch tile.
pub fn native_edge_score_cpu(
    width: u32,
    height: u32,
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    cancel.check()?;
    let peak = native_edge_score_host_peak(width, height)?;
    let (width, height) = (width as usize, height as usize);
    let pixels = width * height;
    if target.len() != pixels || mask.is_some_and(|keep| keep.len() != pixels) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "edge map input shape mismatch",
        ));
    }
    if peak > max_host_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "edge map host budget exceeded",
        ));
    }
    canny_score_cpu(width, height, mask, |index| luma(target[index]), cancel)
}

pub(crate) fn robust_edge_score_host_peak(width: u32, height: u32) -> Result<u64, DomainError> {
    let pixels = u64::from(width) * u64::from(height);
    if pixels > i32::MAX as u64 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "robust edge map exceeds signed quantile addressing",
        ));
    }
    let plane = pixels * size_of::<f32>() as u64;
    let canny_peak = native_edge_score_host_peak(width, height)? + plane;
    let cutoff_peak = plane + size_of::<[u32; RADIX_BUCKETS]>() as u64;
    Ok(canny_peak.max(cutoff_peak))
}

/// Produce one `robust_edge_aware` score plane from paired RGB and keep bits.
pub(crate) fn native_robust_edge_score_cpu(
    dimensions: (u32, u32),
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    quantile: f32,
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    cancel.check()?;
    let (width, height) = dimensions;
    let peak = robust_edge_score_host_peak(width, height)?;
    let (width, height) = (width as usize, height as usize);
    let pixels = width * height;
    if render.len() != pixels
        || target.len() != pixels
        || mask.is_some_and(|keep| keep.len() != pixels)
    {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "robust edge map input shape mismatch",
        ));
    }
    if !quantile.is_finite() {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "robust edge quantile must be finite",
        ));
    }
    if peak > max_host_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "robust edge map host budget exceeded",
        ));
    }
    let mut residuals = Vec::new();
    residuals.try_reserve_exact(pixels).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "robust edge residual reserve failed",
        )
    })?;
    for (index, (prediction, reference)) in render.iter().zip(target).enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        let residual = if mask.is_some_and(|keep| !keep[index]) {
            f32::INFINITY
        } else {
            let [red, green, blue] = *prediction;
            let [ref_red, ref_green, ref_blue] = *reference;
            luma([red - ref_red, green - ref_green, blue - ref_blue]).abs()
        };
        residuals.push(residual);
    }
    let cutoff = robust_edge_cutoff(&residuals, quantile, cancel)?;
    for (index, residual) in residuals.iter_mut().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        *residual = if cutoff > 0.0 && *residual < cutoff {
            let ratio = *residual / cutoff;
            let weight = 1.0 - ratio * ratio;
            *residual * weight * weight
        } else {
            0.0
        };
    }
    canny_score_cpu(width, height, mask, |index| residuals[index], cancel)
}

fn robust_edge_cutoff(
    residuals: &[f32],
    quantile: f32,
    cancel: &CancelToken,
) -> Result<f32, DomainError> {
    let (mut maximum, mut maximum_count, mut positive_count) = (0u32, 0u32, 0u32);
    for (index, &residual) in residuals.iter().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        if residual <= 0.0 || !residual.is_finite() {
            continue;
        }
        positive_count += 1;
        let key = residual.to_bits();
        match key.cmp(&maximum) {
            std::cmp::Ordering::Greater => {
                maximum = key;
                maximum_count = 1;
            }
            std::cmp::Ordering::Equal => maximum_count += 1,
            std::cmp::Ordering::Less => {}
        }
    }
    if maximum == 0 {
        return Ok(1.0);
    }
    let trimmed_count = positive_count - maximum_count;
    if trimmed_count == 0 {
        return Ok(f32::from_bits(maximum) * 0.5);
    }
    let last = trimmed_count - 1;
    let mut rank = ((quantile.clamp(0.0, 1.0) * last as f32) as u32).min(last);
    let (mut prefix, mut prefix_mask) = (0u32, 0u32);
    for shift in [24, 16, 8, 0] {
        let mut histogram = [0u32; RADIX_BUCKETS];
        for (index, &residual) in residuals.iter().enumerate() {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            let key = residual.to_bits();
            if key > 0 && key < maximum && key & prefix_mask == prefix {
                histogram[((key >> shift) & 255) as usize] += 1;
            }
        }
        let bucket = histogram
            .iter()
            .position(|&count| {
                if rank < count {
                    true
                } else {
                    rank -= count;
                    false
                }
            })
            .ok_or_else(|| err(ErrorCode::IntegrityMismatch, "robust edge quantile rank"))?;
        prefix |= (bucket as u32) << shift;
        prefix_mask |= 255 << shift;
    }
    Ok(f32::from_bits(prefix))
}

fn canny_score_cpu(
    width: usize,
    height: usize,
    mask: Option<&[bool]>,
    luma_at: impl Fn(usize) -> f32,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    cancel.check()?;
    let pixels = width * height;
    let mut score = Vec::new();
    score
        .try_reserve_exact(pixels)
        .map_err(|_| err(ErrorCode::AllocationFailed, "edge map reserve failed"))?;
    while score.len() < pixels {
        cancel.check()?;
        score.resize(score.len().saturating_add(4096).min(pixels), 0.0);
    }
    let mut tile = EdgeTile {
        luma: [[(0.0, false); LUMA_WIDTH]; LUMA_WIDTH],
        blurred: [[0.0; BLUR_WIDTH]; BLUR_WIDTH],
        sobel: [[SobelSample::default(); SOBEL_WIDTH]; SOBEL_WIDTH],
    };
    for tile_y in (0..height).step_by(TILE) {
        for tile_x in (0..width).step_by(TILE) {
            cancel.check()?;
            for (row, luma_row) in tile.luma.iter_mut().enumerate() {
                let image_y = tile_y
                    .saturating_add_signed(row as isize - LUMA_HALO as isize)
                    .min(height - 1);
                for (col, sample) in luma_row.iter_mut().enumerate() {
                    let image_x = tile_x
                        .saturating_add_signed(col as isize - LUMA_HALO as isize)
                        .min(width - 1);
                    let index = image_y * width + image_x;
                    let luma = luma_at(index);
                    if !luma.is_finite() {
                        return Err(err(
                            ErrorCode::ValueOutOfRange,
                            "edge map luma is nonfinite",
                        ));
                    }
                    *sample = (luma, mask.is_none_or(|keep| keep[index]));
                }
            }

            for (row, blurred_row) in tile.blurred.iter_mut().enumerate() {
                for (col, blurred) in blurred_row.iter_mut().enumerate() {
                    let (mut total, mut weight) = (0.0, 0.0);
                    for (dy, kernel_row) in BLUR.iter().enumerate() {
                        for (dx, coefficient) in kernel_row.iter().enumerate() {
                            let (luma, keep) = tile.luma[row + dy][col + dx];
                            if keep {
                                let sample_weight = coefficient / 159.0;
                                total += sample_weight * luma;
                                weight += sample_weight;
                            }
                        }
                    }
                    *blurred = if weight > 0.0 { total / weight } else { 0.0 };
                }
            }
            for (row, sobel_row) in tile.sobel.iter_mut().enumerate() {
                for (col, sample) in sobel_row.iter_mut().enumerate() {
                    let (mut gx, mut gy) = (0.0, 0.0);
                    for (dy, kernel_row) in SOBEL.iter().enumerate() {
                        for (dx, coefficient) in kernel_row.iter().enumerate() {
                            let value = tile.blurred[row + dy][col + dx];
                            gx += coefficient * value;
                            gy += SOBEL[dx][dy] * value;
                        }
                    }
                    let magnitude = (gx * gx + gy * gy).sqrt();
                    if !magnitude.is_finite() {
                        return Err(err(
                            ErrorCode::ValueOutOfRange,
                            "edge map Sobel magnitude is nonfinite",
                        ));
                    }
                    *sample = SobelSample {
                        dx: gx,
                        dy: gy,
                        magnitude,
                    };
                }
            }
            for row in 0..TILE.min(height - tile_y) {
                for col in 0..TILE.min(width - tile_x) {
                    let index = (tile_y + row) * width + tile_x + col;
                    let sample = tile.sobel[row + 1][col + 1];
                    if sample.magnitude == 0.0 || mask.is_some_and(|keep| !keep[index]) {
                        continue;
                    }
                    let dx = ((sample.dx / sample.magnitude).round() as isize).clamp(-1, 1);
                    let dy = ((sample.dy / sample.magnitude).round() as isize).clamp(-1, 1);
                    let neighbour = |y, x| {
                        tile.sobel[(row as isize + 1 + y) as usize][(col as isize + 1 + x) as usize]
                            .magnitude
                    };
                    if sample.magnitude >= neighbour(dy, dx)
                        && sample.magnitude >= neighbour(-dy, -dx)
                    {
                        score[index] = sample.magnitude;
                    }
                }
            }
        }
    }
    cancel.check()?;
    Ok(score)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::CancelReason;

    #[test]
    fn edge_aware_impulses_cross_tile_seam_and_compare_sobel_halo_at_image_border() {
        let mut target = [[0.0; 3]; 21 * 3];
        for row in target.as_chunks_mut::<21>().0 {
            row[1] = [1.0, 0.0, 0.0];
            row[16] = [1.0, 0.0, 0.0];
        }
        let map = native_edge_score_cpu(
            21,
            3,
            &target,
            None,
            native_edge_score_host_peak(21, 3).unwrap(),
            &CancelToken::new(),
        )
        .unwrap();
        for row in map.as_chunks::<21>().0 {
            for (col, value) in row.iter().enumerate() {
                let expected = if [3, 14, 18].contains(&col) {
                    4.0 * 38.0 / 159.0 * 0.299
                } else {
                    0.0
                };
                assert!((value - expected).abs() < 1e-6, "column {col}: {value}");
            }
        }
    }

    #[test]
    fn edge_aware_mask_ignores_silhouette_and_checks_budget_and_cancel() {
        let mut target = [[0.0; 3]; 16];
        target[..8].fill([1.0; 3]);
        let mut keep = [false; 16];
        keep[..8].fill(true);
        let budget = native_edge_score_host_peak(16, 1).unwrap();
        let cancel = CancelToken::new();
        let map = native_edge_score_cpu(16, 1, &target, Some(&keep), budget, &cancel).unwrap();
        assert_eq!(map, [0.0; 16]);
        assert_eq!(
            native_edge_score_cpu(16, 1, &target, Some(&keep), budget - 1, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
        assert_eq!(
            native_edge_score_cpu(16, 1, &target, Some(&keep[..15]), budget, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange
        );
        cancel.request(CancelReason::User);
        assert_eq!(
            native_edge_score_cpu(16, 1, &target, Some(&keep), budget, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );
    }

    #[test]
    fn robust_edge_cutoff_uses_lower_rank_after_excluding_all_maxima() {
        let cancel = CancelToken::new();
        let next = 1.0_f32.next_up();
        let residuals = [8.0, f32::INFINITY, 2.0, 0.0, f32::NAN, next, 8.0, 1.0];
        for (quantile, expected) in [(-1.0, 1.0), (0.5, next), (2.0, 2.0)] {
            assert_eq!(
                robust_edge_cutoff(&residuals, quantile, &cancel)
                    .unwrap()
                    .to_bits(),
                expected.to_bits()
            );
        }
        assert_eq!(
            robust_edge_cutoff(&[f32::NAN, 0.0, f32::INFINITY], 0.5, &cancel).unwrap(),
            1.0
        );
        assert_eq!(
            robust_edge_cutoff(&[8.0, 8.0, 0.0], 0.5, &cancel).unwrap(),
            4.0
        );
    }

    #[test]
    fn robust_edge_map_applies_tukey_before_canny_and_checks_budget_and_cancel() {
        let target = [[0.25; 3]; 21];
        let mut render = target;
        render[0] = [f32::NAN; 3];
        render[8] = [0.0, 0.375, 0.0];
        render[14] = [0.75; 3];
        render[17..19].fill([1.25; 3]);
        render[20] = [1.0; 3];
        let mut keep = [true; 21];
        keep[20] = false;
        let budget = robust_edge_score_host_peak(21, 1).unwrap();
        assert_eq!(budget, native_edge_score_host_peak(21, 1).unwrap() + 84);
        let cancel = CancelToken::new();
        let run = |quantile, budget| {
            native_robust_edge_score_cpu(
                (21, 1),
                &render,
                &target,
                Some(&keep),
                quantile,
                budget,
                &cancel,
            )
        };
        let map = run(1.0, budget).unwrap();
        let residual = 0.029875_f32;
        let weighted = residual * (1.0 - (residual / 0.5).powi(2)).powi(2);
        for (col, value) in map.iter().enumerate() {
            let expected = if [6, 10].contains(&col) {
                4.0 * 38.0 / 159.0 * weighted
            } else {
                0.0
            };
            assert!((value - expected).abs() < 1e-6, "column {col}: {value}");
        }
        assert_eq!(
            run(1.0, budget - 1).unwrap_err().code(),
            ErrorCode::AllocationFailed
        );
        assert_eq!(
            run(f32::NAN, budget).unwrap_err().code(),
            ErrorCode::ValueOutOfRange
        );
        cancel.request(CancelReason::User);
        assert_eq!(run(1.0, budget).unwrap_err().code(), ErrorCode::Canceled);
    }
}
