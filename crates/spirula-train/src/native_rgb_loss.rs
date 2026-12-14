//! Restricted single-scale RGB/YUV supervision, before perceptual/auxiliary
//! losses. Independent from the historical SH0 L2 path and its normalization.
use nalgebra::{Matrix3, Vector3};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use spirula_render::PixelGradient;

pub(crate) const SHADER: &str = include_str!("../shaders/native-rgb-loss.wgsl");
pub(crate) fn error(message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, message)
        .expect("loss error")
        .with_context(ContextKey::Field, "native_rgb_loss")
        .expect("field")
}
/// Only the six basic supervision terms. No TrainConfig is admitted here:
/// SSIM, multi-scale, appearance/GT conversion and auxiliary supervision need
/// their actual owners before production strategy admission switches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeRgbLossWeights {
    pub rgb_l1: f32,
    pub rgb_l2: f32,
    pub y_l1: f32,
    pub y_l2: f32,
    pub u_l2: f32,
    pub v_l2: f32,
}
impl NativeRgbLossWeights {
    pub(crate) fn values(self) -> [f32; 6] {
        [
            self.rgb_l1,
            self.rgb_l2,
            self.y_l1,
            self.y_l2,
            self.u_l2,
            self.v_l2,
        ]
    }
}
/// Same-resolution fp32 colors in the already resolved working color space.
/// The loss performs no gamut/transfer conversion or clamping of RGB inputs.
#[derive(Clone, Copy)]
pub struct NativeRgbLossInput<'a> {
    pub width: u32,
    pub height: u32,
    pub render: &'a [[f32; 3]],
    pub target: &'a [[f32; 3]],
    pub mask: Option<&'a [bool]>,
    pub weights: NativeRgbLossWeights,
    /// Positive enables strict all-channel highlight rejection on BOTH images.
    /// Non-positive disables it, matching the reference.
    pub saturation_threshold: f32,
}
#[derive(Clone, Copy, Debug)]
pub struct NativeRgbLossBudget {
    pub max_pixels: u64,
    pub max_host_bytes: u64,
    pub max_gpu_bytes: u64,
}
impl Default for NativeRgbLossBudget {
    fn default() -> Self {
        Self {
            max_pixels: 1 << 24,
            max_host_bytes: 512 << 20,
            max_gpu_bytes: 512 << 20,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct NativeRgbLossBounds {
    pub host_peak_bytes: u64,
    pub gpu_peak_bytes: u64,
    pub retained_host_bytes: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
}
impl NativeRgbLossBounds {
    /// Allocation-free bounds; borrowed render/GT/mask and allocator/driver/RSS
    /// are excluded. Callers subtract their other live owners first.
    pub fn for_shape(width: u32, height: u32) -> Result<Self, DomainError> {
        let n = u64::from(width) * u64::from(height);
        if width == 0 || height == 0 || n > u64::from((u32::MAX - 16) / 8) {
            return Err(error("invalid native RGB loss dimensions/addressing"));
        }
        let input_bytes = 64 + 32 * n;
        let output_bytes = 24 * n;
        let retained_host_bytes = n * (size_of::<PixelGradient>() as u64 + 4) + 512;
        Ok(Self {
            host_peak_bytes: 2 * input_bytes
                + 2 * output_bytes
                + retained_host_bytes
                + 16384
                + 2 * SHADER.len() as u64,
            gpu_peak_bytes: 2 * input_bytes + 2 * output_bytes + 4096,
            retained_host_bytes,
            input_bytes,
            output_bytes,
        })
    }
}
#[derive(Debug)]
pub struct NativeRgbLossOutput {
    pub value: f64,
    /// Training diagnostic: mean of PER-PIXEL RGB MSE clamped to [0,1].
    /// Not the formal held-out PSNR metric and never used as an objective.
    pub clamped_rgb_mse: f64,
    /// Finite training diagnostic only. Zero-MSE/all-masked inputs are rejected:
    /// the pinned native reduction produces nonfinite adjoints there.
    pub training_psnr: f64,
    pub active_pixels: u64,
    pub gradients: Vec<PixelGradient>,
    /// Weighted raw per-pixel loss, BEFORE image-mask normalization. This is
    /// the basic contribution to loss_full, not the full refinement score map.
    pub loss_map: Vec<f32>,
    pub retained_host_bytes: u64,
    pub bounds: NativeRgbLossBounds,
}
pub(crate) fn validate(
    input: NativeRgbLossInput<'_>,
    budget: NativeRgbLossBudget,
    cancel: &CancelToken,
) -> Result<NativeRgbLossBounds, DomainError> {
    let bounds = validate_shape(
        input,
        budget,
        (input.render.len(), input.target.len()),
        cancel,
    )?;
    for (i, (a, b)) in input.render.iter().zip(input.target).enumerate() {
        if i % 256 == 0 {
            cancel.check()?;
        }
        if a.iter().chain(b).any(|v| !v.is_finite()) {
            return Err(error("native RGB loss colors must be finite"));
        }
    }
    Ok(bounds)
}

pub(crate) fn validate_shape(
    input: NativeRgbLossInput<'_>,
    budget: NativeRgbLossBudget,
    (render_len, target_len): (usize, usize),
    cancel: &CancelToken,
) -> Result<NativeRgbLossBounds, DomainError> {
    cancel.check()?;
    let bounds = NativeRgbLossBounds::for_shape(input.width, input.height)?;
    let n = u64::from(input.width) * u64::from(input.height);
    if n > budget.max_pixels || bounds.host_peak_bytes > budget.max_host_bytes {
        return Err(error("native RGB loss exceeds pixel/host budget"));
    }
    if render_len as u64 != n
        || target_len as u64 != n
        || input.mask.is_some_and(|m| m.len() as u64 != n)
        || !input.saturation_threshold.is_finite()
        || input
            .weights
            .values()
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
    {
        return Err(error("native RGB loss shape/options invalid"));
    }
    Ok(bounds)
}
pub(crate) fn allocate(n: usize) -> Result<(Vec<PixelGradient>, Vec<f32>), DomainError> {
    let mut grads = Vec::new();
    let mut map = Vec::new();
    grads
        .try_reserve_exact(n)
        .map_err(|_| error("loss gradient allocation failed"))?;
    map.try_reserve_exact(n)
        .map_err(|_| error("loss map allocation failed"))?;
    Ok((grads, map))
}
pub(crate) fn finish(
    grads: Vec<PixelGradient>,
    map: Vec<f32>,
    loss: f64,
    mse: f64,
    count: u64,
    bounds: NativeRgbLossBounds,
    cancel: &CancelToken,
) -> Result<NativeRgbLossOutput, DomainError> {
    // Original reduce_bwd differentiates PSNR even with upstream zero; at
    // MSE=0 it evaluates 0/0 and contaminates the RGB adjoints. Report the
    // observed invalid state instead of publishing NaNs or claiming a finite
    // zero-gradient replacement is reference-equivalent.
    if count == 0 || fp32_reduced_rgb_mse(mse, count) <= 0.0 {
        return Err(error(
            "pinned native RGB loss has nonfinite adjoints at zero MSE/all-masked input",
        ));
    }
    finish_normalized(grads, map, loss, mse, count, bounds, cancel, false)
}

/// Production FP32 raw channel-mean squared error for zero-MSE / PSNR
/// classification. Uses device float semantics including denormal
/// flush-to-zero (MoltenVK/Metal), separate from the f64 analytic gradient
/// reference. Do not replace with an epsilon gate.
pub(crate) fn fp32_raw_rgb_mse_contrib(render: &[f32; 3], target: &[f32; 3]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..3 {
        let d = render[i] - target[i];
        let mut sq = d * d;
        // Subnormals flush to zero on the production GPU float path.
        if sq.is_subnormal() {
            sq = 0.0;
        }
        sum += sq;
    }
    let mut mean = sum / 3.0;
    if mean.is_subnormal() {
        mean = 0.0;
    }
    mean.clamp(0.0, 1.0)
}

pub(crate) fn fp32_reduced_rgb_mse(raw_mse: f64, count: u64) -> f32 {
    // The original PSNR reduce divides in device f32 as well. A positive
    // normal raw sum can become subnormal only after mask normalization.
    let mean = (raw_mse as f32) / count.max(1) as f32;
    if mean.is_subnormal() { 0.0 } else { mean }
}

/// Multiscale per-level RGB: keep the original 0/0 PSNR contamination as NaN
/// adjoints and defer finite publication to fold + final `zero_masked`.
/// Public single-scale [`finish`] stays strict.
pub(crate) fn finish_multiscale_level(
    grads: Vec<PixelGradient>,
    map: Vec<f32>,
    loss: f64,
    mse: f64,
    count: u64,
    bounds: NativeRgbLossBounds,
    cancel: &CancelToken,
) -> Result<NativeRgbLossOutput, DomainError> {
    finish_normalized(grads, map, loss, mse, count, bounds, cancel, true)
}

#[allow(clippy::too_many_arguments)]
fn finish_normalized(
    mut grads: Vec<PixelGradient>,
    map: Vec<f32>,
    loss: f64,
    mse: f64,
    count: u64,
    bounds: NativeRgbLossBounds,
    cancel: &CancelToken,
    allow_zero_mse_nan: bool,
) -> Result<NativeRgbLossOutput, DomainError> {
    let denom = count.max(1) as f64;
    for (i, g) in grads.iter_mut().enumerate() {
        if i % 256 == 0 {
            cancel.check()?;
        }
        for v in &mut g.rgb {
            *v /= denom;
        }
    }
    let mse_mean = f64::from(fp32_reduced_rgb_mse(mse, count));
    let value = loss / denom;
    if allow_zero_mse_nan && (count == 0 || mse_mean <= 0.0) {
        // Pinned reduce_bwd PSNR path evaluates 0/0 and contaminates every
        // pixel RGB adjoint. Maps stay finite in the original capture.
        for (i, g) in grads.iter_mut().enumerate() {
            if i % 256 == 0 {
                cancel.check()?;
            }
            g.rgb = [f64::NAN; 3];
        }
    }
    let retained =
        (grads.capacity() * size_of::<PixelGradient>() + map.capacity() * 4) as u64 + 512;
    let mut elements_ok = true;
    for (i, (g, m)) in grads.iter().zip(&map).enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        elements_ok &= m.is_finite()
            && *m >= 0.0
            && (allow_zero_mse_nan || g.rgb.iter().all(|v| v.is_finite()));
    }
    let mse_ok = if allow_zero_mse_nan && (count == 0 || mse_mean <= 0.0) {
        true
    } else {
        mse_mean.is_finite() && (0.0..=1.0).contains(&mse_mean)
    };
    if !value.is_finite()
        || value < 0.
        || !mse_ok
        || !elements_ok
        || retained > bounds.retained_host_bytes
    {
        return Err(error("native RGB loss produced invalid output"));
    }
    cancel.check()?;
    let training_psnr = if mse_mean > 0.0 && mse_mean.is_finite() {
        -10. * mse_mean.log10()
    } else {
        0.0
    };
    Ok(NativeRgbLossOutput {
        value,
        clamped_rgb_mse: if mse_mean.is_finite() {
            mse_mean.clamp(0.0, 1.0)
        } else {
            0.0
        },
        training_psnr,
        active_pixels: count,
        gradients: grads,
        loss_map: map,
        retained_host_bytes: retained,
        bounds,
    })
}
/// f64 numerical reference over exact fp32 inputs/coefficients. Returns a
/// complete image result or an error, never partially publishes arrays.
pub fn native_rgb_loss_cpu(
    input: NativeRgbLossInput<'_>,
    budget: NativeRgbLossBudget,
    cancel: &CancelToken,
) -> Result<NativeRgbLossOutput, DomainError> {
    let bounds = validate(input, budget, cancel)?;
    let (mut grads, mut map) = allocate(input.render.len())?;
    let yuv = Matrix3::from_row_slice(&[
        0.299_f32, 0.587, 0.114, -0.14713, -0.28886, 0.436, 0.615, -0.51499, -0.10001,
    ])
    .cast::<f64>();
    let w = input.weights.values().map(f64::from);
    let mut loss = 0.;
    let mut mse = 0.;
    let mut count = 0;
    for (i, (a, b)) in input.render.iter().zip(input.target).enumerate() {
        if i % 256 == 0 {
            cancel.check()?;
        }
        let saturation = input.saturation_threshold;
        let kept = input.mask.is_none_or(|m| m[i])
            && !(saturation > 0.
                && a.iter().all(|v| *v > saturation)
                && b.iter().all(|v| *v > saturation));
        let mut g = PixelGradient::ZERO;
        let mut pixel = 0.;
        if kept {
            count += 1;
            let d =
                Vector3::from_row_slice(a).cast::<f64>() - Vector3::from_row_slice(b).cast::<f64>();
            // Transform the two colors separately, matching the native boundary.
            let uv = yuv * Vector3::from_row_slice(a).cast::<f64>()
                - yuv * Vector3::from_row_slice(b).cast::<f64>();
            pixel = w[0] * d.abs().sum() / 3.
                + w[1] * d.norm_squared() / 3.
                + w[2] * uv.x.abs()
                + w[3] * uv.x * uv.x
                + w[4] * uv.y * uv.y
                + w[5] * uv.z * uv.z;
            let sign = |x: f64| {
                if x > 0. {
                    1.
                } else if x < 0. {
                    -1.
                } else {
                    0.
                }
            };
            let grad = d.map(|x| w[0] * sign(x) / 3. + 2. * w[1] * x / 3.)
                + yuv.transpose()
                    * Vector3::new(
                        w[2] * sign(uv.x) + 2. * w[3] * uv.x,
                        2. * w[4] * uv.y,
                        2. * w[5] * uv.z,
                    );
            g.rgb.copy_from_slice(grad.as_slice());
            // Classify with FP32/FTZ raw MSE; keep f64 only for analytic grads.
            mse += f64::from(fp32_raw_rgb_mse_contrib(a, b));
            loss += pixel;
        }
        grads.push(g);
        map.push(pixel as f32);
    }
    finish(grads, map, loss, mse, count, bounds, cancel)
}

/// Same pixel kernel as [`native_rgb_loss_cpu`], but keeps zero-MSE/all-masked
/// NaN adjoints for the multiscale fold / final mask lifecycle.
pub(crate) fn native_rgb_loss_cpu_multiscale_level(
    input: NativeRgbLossInput<'_>,
    budget: NativeRgbLossBudget,
    cancel: &CancelToken,
) -> Result<NativeRgbLossOutput, DomainError> {
    let bounds = validate(input, budget, cancel)?;
    let (mut grads, mut map) = allocate(input.render.len())?;
    let yuv = Matrix3::from_row_slice(&[
        0.299_f32, 0.587, 0.114, -0.14713, -0.28886, 0.436, 0.615, -0.51499, -0.10001,
    ])
    .cast::<f64>();
    let w = input.weights.values().map(f64::from);
    let mut loss = 0.;
    let mut mse = 0.;
    let mut count = 0;
    for (i, (a, b)) in input.render.iter().zip(input.target).enumerate() {
        if i % 256 == 0 {
            cancel.check()?;
        }
        let saturation = input.saturation_threshold;
        let kept = input.mask.is_none_or(|m| m[i])
            && !(saturation > 0.
                && a.iter().all(|v| *v > saturation)
                && b.iter().all(|v| *v > saturation));
        let mut g = PixelGradient::ZERO;
        let mut pixel = 0.;
        if kept {
            count += 1;
            let d =
                Vector3::from_row_slice(a).cast::<f64>() - Vector3::from_row_slice(b).cast::<f64>();
            let uv = yuv * Vector3::from_row_slice(a).cast::<f64>()
                - yuv * Vector3::from_row_slice(b).cast::<f64>();
            pixel = w[0] * d.abs().sum() / 3.
                + w[1] * d.norm_squared() / 3.
                + w[2] * uv.x.abs()
                + w[3] * uv.x * uv.x
                + w[4] * uv.y * uv.y
                + w[5] * uv.z * uv.z;
            let sign = |x: f64| {
                if x > 0. {
                    1.
                } else if x < 0. {
                    -1.
                } else {
                    0.
                }
            };
            let grad = d.map(|x| w[0] * sign(x) / 3. + 2. * w[1] * x / 3.)
                + yuv.transpose()
                    * Vector3::new(
                        w[2] * sign(uv.x) + 2. * w[3] * uv.x,
                        2. * w[4] * uv.y,
                        2. * w[5] * uv.z,
                    );
            g.rgb.copy_from_slice(grad.as_slice());
            mse += f64::from(fp32_raw_rgb_mse_contrib(a, b));
            loss += pixel;
        }
        grads.push(g);
        map.push(pixel as f32);
    }
    finish_multiscale_level(grads, map, loss, mse, count, bounds, cancel)
}

#[cfg(test)]
mod tests {
    use super::{fp32_raw_rgb_mse_contrib, fp32_reduced_rgb_mse};

    #[test]
    fn ftz_classification_preserves_overflow_clamp_and_nonfinite_values() {
        let zero = [0.0; 3];
        assert!(fp32_raw_rgb_mse_contrib(&[1e-15; 3], &zero) > 0.0);
        assert_eq!(fp32_raw_rgb_mse_contrib(&[1e-25; 3], &zero), 0.0);
        // Infinity is an overflow result, not a denormal: the source's
        // clamp(l2_loss, 0, 1) must produce one, rather than zero-MSE.
        assert_eq!(fp32_raw_rgb_mse_contrib(&[1e20; 3], &zero), 1.0);
        assert!(fp32_raw_rgb_mse_contrib(&[f32::NAN; 3], &zero).is_nan());
    }

    #[test]
    fn normal_raw_mse_can_underflow_only_in_the_psnr_reduce() {
        // Original full-API witness: a 2x2 image with just target[0].r=2e-19
        // has this normal positive raw sum but nonfinite PSNR adjoints.
        let raw = f64::from(fp32_raw_rgb_mse_contrib(&[2e-19, 0.0, 0.0], &[0.0; 3]));
        assert!((raw as f32).is_normal());
        assert_eq!(fp32_reduced_rgb_mse(raw, 4), 0.0);
        assert!(fp32_reduced_rgb_mse(raw, 1) > 0.0);
    }
}
