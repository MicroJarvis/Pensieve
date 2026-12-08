use nalgebra::{SMatrix, SVector};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};

use crate::MetricFloat;

const WINDOW: usize = 11;
const RADIUS: usize = WINDOW / 2;
type Moments = [f64; 5];
type Rgb = [f32; 3];
const DESIGN_COLS: usize = 10;
type DesignRow = SVector<f64, DESIGN_COLS>;
type NormalMatrix = SMatrix<f64, DESIGN_COLS, DESIGN_COLS>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeCommonMetrics {
    pub l1: f32,
    pub psnr: MetricFloat,
    pub ssim: f32,
    pub cc_l1: f32,
    pub cc_psnr: MetricFloat,
    pub cc_ssim: f32,
    /// Live vector-capacity bytes for the SSIM rows and corrected RGB scratch.
    pub metric_heap_peak_bytes: u64,
}

fn error(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("common metric error")
        .with_context(ContextKey::Field, "eval_ssim")
        .expect("field")
}

pub(crate) fn scratch_bytes(width: u32, height: u32) -> Result<u64, DomainError> {
    if width < WINDOW as u32 || height < WINDOW as u32 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "common evaluation requires an image at least 11×11 for SSIM",
        ));
    }
    let rows = row_scratch_bytes(width);
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(size_of::<Rgb>() as u64))
        .and_then(|rgb| rgb.checked_add(rows))
        .ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "common metric scratch size overflow",
            )
        })
}

fn row_scratch_bytes(width: u32) -> u64 {
    u64::from(width) * WINDOW as u64 * size_of::<Moments>() as u64
}

fn reflect(index: usize, size: usize) -> usize {
    match index.checked_sub(RADIUS) {
        None => RADIUS - index,
        Some(value) if value >= size => 2 * (size - 1) - value,
        Some(value) => value,
    }
}

pub(crate) fn score(
    image: &crate::NativeEvalImage<'_>,
    psnr: MetricFloat,
    cancel: &CancelToken,
) -> Result<NativeCommonMetrics, DomainError> {
    let bound = scratch_bytes(image.width, image.height)?;
    let (l1, ssim, raw_rows) = score_l1_ssim(image, cancel)?;
    let corrected = color_correct(image.prediction, image.target, cancel)?;
    let corrected_image = crate::NativeEvalImage {
        prediction: &corrected,
        ..*image
    };
    let (cc_l1, cc_ssim, corrected_rows) = score_l1_ssim(&corrected_image, cancel)?;
    let (_, cc_psnr) =
        crate::native_eval_metrics::image_psnr_f32(&corrected, image.target, &mut || {
            cancel.check()
        })?;
    let metric_heap_peak_bytes =
        raw_rows.max(corrected_rows + (corrected.capacity() * size_of::<Rgb>()) as u64);
    if metric_heap_peak_bytes > bound {
        return Err(error(
            ErrorCode::AllocationFailed,
            "common metric scratch exceeds bound",
        ));
    }
    if [l1, ssim, cc_l1, cc_ssim]
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "common metric result must be finite",
        ));
    }
    cancel.check()?;
    Ok(NativeCommonMetrics {
        l1,
        psnr,
        ssim,
        cc_l1,
        cc_psnr: MetricFloat::from_f32(cc_psnr)?,
        cc_ssim,
        metric_heap_peak_bytes,
    })
}

fn score_l1_ssim(
    image: &crate::NativeEvalImage<'_>,
    cancel: &CancelToken,
) -> Result<(f32, f32, u64), DomainError> {
    let bytes = row_scratch_bytes(image.width);
    let width = image.width as usize;
    let height = image.height as usize;
    let mut horizontal = Vec::new();
    horizontal.try_reserve_exact(width * WINDOW).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "SSIM row buffer allocation failed",
        )
    })?;
    let row_bytes = (horizontal.capacity() * size_of::<Moments>()) as u64;
    if row_bytes > bytes {
        return Err(error(
            ErrorCode::AllocationFailed,
            "SSIM row buffer exceeds bound",
        ));
    }
    horizontal.resize(width * WINDOW, [0.0; 5]);

    let mut window: [f64; WINDOW] = std::array::from_fn(|offset| {
        let distance = offset as f64 - RADIUS as f64;
        (-distance * distance / (2.0 * 1.5 * 1.5)).exp()
    });
    let norm: f64 = window.iter().sum();
    for weight in &mut window {
        *weight /= norm;
    }

    let mut absolute = 0.0;
    for (index, (pred, target)) in image.prediction.iter().zip(image.target).enumerate() {
        if index.is_multiple_of(1024) {
            cancel.check()?;
        }
        for channel in 0..3 {
            absolute += (f64::from(pred[channel]) - f64::from(target[channel])).abs();
        }
    }
    let pixels = (width * height) as f64;
    let mut ssim = 0.0;
    for channel in 0..3 {
        let mut next_row = 0;
        let mut total = 0.0;
        for row in 0..height {
            cancel.check()?;
            while next_row <= (row + RADIUS).min(height - 1) {
                let offset = next_row * width;
                let ring_start = next_row % WINDOW * width;
                for (column, dest) in horizontal[ring_start..ring_start + width]
                    .iter_mut()
                    .enumerate()
                {
                    *dest = [0.0; 5];
                    for (tap, weight) in window.iter().enumerate() {
                        let index = offset + reflect(column + tap, width);
                        let pred = f64::from(image.prediction[index][channel]);
                        let target = f64::from(image.target[index][channel]);
                        for (sum, value) in dest.iter_mut().zip([
                            pred,
                            target,
                            pred * pred,
                            target * target,
                            pred * target,
                        ]) {
                            *sum += value * weight;
                        }
                    }
                }
                next_row += 1;
            }
            let rows: [usize; WINDOW] =
                std::array::from_fn(|tap| reflect(row + tap, height) % WINDOW * width);
            for column in 0..width {
                let mut moments = [0.0; 5];
                for (start, weight) in rows.iter().zip(window) {
                    for (sum, value) in moments.iter_mut().zip(horizontal[start + column]) {
                        *sum += value * weight;
                    }
                }
                let [pred, target, pred_sq, target_sq, cross] = moments;
                let covariance = cross - pred * target;
                let variance = (pred_sq - pred * pred) + (target_sq - target * target);
                let c1 = 0.01_f64 * 0.01;
                let c2 = 0.03_f64 * 0.03;
                total += (2.0 * pred * target + c1) * (2.0 * covariance + c2)
                    / ((pred * pred + target * target + c1) * (variance + c2));
            }
        }
        ssim += total / pixels;
    }
    cancel.check()?;
    Ok((
        (absolute / (3.0 * pixels)) as f32,
        (ssim / 3.0) as f32,
        row_bytes,
    ))
}

fn color_correct(
    prediction: &[Rgb],
    target: &[Rgb],
    cancel: &CancelToken,
) -> Result<Vec<Rgb>, DomainError> {
    let mut current = Vec::new();
    current.try_reserve_exact(prediction.len()).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "color correction buffer allocation failed",
        )
    })?;
    if current.capacity() != prediction.len() {
        return Err(error(
            ErrorCode::AllocationFailed,
            "color correction buffer exceeds bound",
        ));
    }
    for (index, pixel) in prediction.iter().enumerate() {
        if index.is_multiple_of(1024) {
            cancel.check()?;
        }
        current.push(*pixel);
    }
    for _ in 0..5 {
        let mut normal = [NormalMatrix::zeros(); 3];
        let mut rhs = [DesignRow::zeros(); 3];
        for (index, ((pixel, original), reference)) in
            current.iter().zip(prediction).zip(target).enumerate()
        {
            if index.is_multiple_of(1024) {
                cancel.check()?;
            }
            let live = std::array::from_fn::<_, 3, _>(|channel| {
                unclipped(original[channel])
                    && unclipped(pixel[channel])
                    && unclipped(reference[channel])
            });
            if !live.iter().any(|&value| value) {
                continue;
            }
            let row = design_row(*pixel);
            for channel in (0..3).filter(|&channel| live[channel]) {
                let reference = f64::from(reference[channel]);
                for column in 0..DESIGN_COLS {
                    rhs[channel][column] += row[column] * reference;
                    for inner in 0..=column {
                        normal[channel][(column, inner)] += row[column] * row[inner];
                    }
                }
            }
        }
        let warp: [_; 3] = std::array::from_fn(|channel| {
            let tolerance = normal[channel].diagonal() * 1e-12;
            if let Some(factor) = normal[channel].cholesky()
                && factor
                    .l()
                    .diagonal()
                    .zip_map(&tolerance, |diagonal, limit| diagonal * diagonal > limit)
                    .iter()
                    .all(|&valid| valid)
            {
                factor.solve(&rhs[channel])
            } else {
                let mut identity = DesignRow::zeros();
                identity[6 + channel] = 1.0;
                identity
            }
        });
        for (index, pixel) in current.iter_mut().enumerate() {
            if index.is_multiple_of(1024) {
                cancel.check()?;
            }
            let row = design_row(*pixel);
            *pixel = warp.map(|coefficients| {
                let value = row
                    .iter()
                    .zip(coefficients.iter())
                    .map(|(value, coefficient)| value * coefficient)
                    .sum::<f64>();
                value.clamp(0.0, 1.0) as f32
            });
        }
    }
    Ok(current)
}

fn unclipped(value: f32) -> bool {
    const EPSILON: f64 = (0.5_f32 / 255.0) as f64;
    (EPSILON..=1.0 - EPSILON).contains(&f64::from(value))
}

fn design_row(pixel: Rgb) -> DesignRow {
    let [red, green, blue] = pixel.map(f64::from);
    DesignRow::from_row_slice(&[
        red * red,
        red * green,
        red * blue,
        green * green,
        green * blue,
        blue * blue,
        red,
        green,
        blue,
        1.0,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NativeEvalBudget, NativeEvalImage, evaluate_native_psnr};

    #[test]
    fn ft7_common_metrics_match_pinned_cpp_on_asymmetric_image() {
        let width = 13;
        let height = 17;
        let prediction: Vec<[f32; 3]> = (0..width * height)
            .map(|pixel| {
                std::array::from_fn(|channel| (((pixel * 3 + channel) * 17 + 3) % 53) as f32 / 52.0)
            })
            .collect();
        let target: Vec<[f32; 3]> = (0..width * height)
            .map(|pixel| {
                std::array::from_fn(|channel| (((pixel * 3 + channel) * 7 + 11) % 37) as f32 / 36.0)
            })
            .collect();
        let image = NativeEvalImage {
            frame_index: 1,
            frame_id: "asymmetric",
            width: width as u32,
            height: height as u32,
            prediction: &prediction,
            target: &target,
        };
        let cancel = CancelToken::new();
        let psnr = evaluate_native_psnr(&[image], NativeEvalBudget::default(), &cancel)
            .unwrap()
            .scene_psnr;
        let metrics = score(&image, psnr, &cancel).unwrap();
        assert_eq!(metrics.l1, 0.337_000_94);
        assert_eq!(metrics.psnr.as_f32(), 7.686_802);
        assert_eq!(metrics.ssim, 0.010_858_655);
        assert_eq!(
            scratch_bytes(10, 17).unwrap_err().code(),
            ErrorCode::InvalidArgument
        );
    }

    #[test]
    fn corrected_metrics_match_pinned_cpp_with_saturation_and_singular_channels() {
        let width = 13_usize;
        let height = 17_usize;
        let cancel = CancelToken::new();
        for (saturated, expected) in [
            (true, [0x3e85_54b9, 0x4120_5ae4, 0x3dd8_f2ad]),
            (false, [0x3e97_aea8, 0x410e_5885, 0x3c17_6d5d]),
        ] {
            let prediction: Vec<Rgb> = (0..width * height)
                .map(|pixel| {
                    if saturated {
                        std::array::from_fn(|channel| {
                            let index = pixel * 3 + channel;
                            if index % 31 == 1 {
                                1.0
                            } else if index.is_multiple_of(17) {
                                0.0
                            } else {
                                ((index * 17 + 3) % 53) as f32 / 52.0
                            }
                        })
                    } else {
                        [0.25, 0.5, 0.75]
                    }
                })
                .collect();
            let target: Vec<Rgb> = (0..width * height)
                .map(|pixel| {
                    std::array::from_fn(|channel| {
                        let index = pixel * 3 + channel;
                        if saturated && index.is_multiple_of(19) {
                            1.0
                        } else {
                            ((index * 7 + 11) % 37) as f32 / 36.0
                        }
                    })
                })
                .collect();
            let image = NativeEvalImage {
                frame_index: 1,
                frame_id: "corrected",
                width: width as u32,
                height: height as u32,
                prediction: &prediction,
                target: &target,
            };
            let psnr = evaluate_native_psnr(&[image], NativeEvalBudget::default(), &cancel)
                .unwrap()
                .scene_psnr;
            let metrics = score(&image, psnr, &cancel).unwrap();
            assert_eq!(
                [metrics.cc_l1, metrics.cc_psnr.as_f32(), metrics.cc_ssim].map(f32::to_bits),
                expected,
            );
            assert_eq!(metrics.psnr == metrics.cc_psnr, !saturated);
            assert_eq!(
                metrics.metric_heap_peak_bytes,
                scratch_bytes(image.width, image.height).unwrap(),
            );
        }
    }
}
