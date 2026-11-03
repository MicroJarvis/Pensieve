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
    cancel.check()?;
    let bounds = NativeRgbLossBounds::for_shape(input.width, input.height)?;
    let n = u64::from(input.width) * u64::from(input.height);
    if n > budget.max_pixels || bounds.host_peak_bytes > budget.max_host_bytes {
        return Err(error("native RGB loss exceeds pixel/host budget"));
    }
    if input.render.len() as u64 != n
        || input.target.len() as u64 != n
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
    mut grads: Vec<PixelGradient>,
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
    if count == 0 || mse <= 0.0 {
        return Err(error(
            "pinned native RGB loss has nonfinite adjoints at zero MSE/all-masked input",
        ));
    }
    let denom = count.max(1) as f64;
    for (i, g) in grads.iter_mut().enumerate() {
        if i % 256 == 0 {
            cancel.check()?;
        }
        for v in &mut g.rgb {
            *v /= denom;
        }
    }
    let mse = mse / denom;
    let value = loss / denom;
    let retained =
        (grads.capacity() * size_of::<PixelGradient>() + map.capacity() * 4) as u64 + 512;
    if !value.is_finite()
        || value < 0.
        || !mse.is_finite()
        || !(0.0..=1.0).contains(&mse)
        || map.iter().any(|v| !v.is_finite() || *v < 0.)
        || grads.iter().any(|g| g.rgb.iter().any(|v| !v.is_finite()))
        || retained > bounds.retained_host_bytes
    {
        return Err(error("native RGB loss produced invalid output"));
    }
    cancel.check()?;
    Ok(NativeRgbLossOutput {
        value,
        clamped_rgb_mse: mse,
        training_psnr: -10. * mse.log10(),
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
            mse += (d.norm_squared() / 3.).clamp(0., 1.);
            loss += pixel;
        }
        grads.push(g);
        map.push(pixel as f32);
    }
    finish(grads, map, loss, mse, count, bounds, cancel)
}
