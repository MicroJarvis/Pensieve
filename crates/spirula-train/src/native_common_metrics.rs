use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};

use crate::MetricFloat;

const WINDOW: usize = 11;
const RADIUS: usize = WINDOW / 2;
type Moments = [f64; 5];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeCommonMetrics {
    pub l1: f32,
    pub psnr: MetricFloat,
    pub ssim: f32,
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
    Ok(u64::from(width) * WINDOW as u64 * size_of::<Moments>() as u64)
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
    let bytes = scratch_bytes(image.width, image.height)?;
    let width = image.width as usize;
    let height = image.height as usize;
    let mut horizontal = Vec::new();
    horizontal.try_reserve_exact(width * WINDOW).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "SSIM row buffer allocation failed",
        )
    })?;
    if horizontal.capacity() as u64 * size_of::<Moments>() as u64 > bytes {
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
    Ok(NativeCommonMetrics {
        l1: (absolute / (3.0 * pixels)) as f32,
        psnr,
        ssim: (ssim / 3.0) as f32,
    })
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
}
