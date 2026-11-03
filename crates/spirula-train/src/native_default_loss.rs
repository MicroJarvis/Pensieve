//! Compose basic RGB/YUV supervision + blur-tolerant SSIM at native coefficients.
//!
//! Does not multiply the normalized combined map twice. Pixel gradients stay
//! f32 → existing native backward/update.
use crate::native_loss_weights::{NativeDefaultLossWeights, effective_loss_scales};
use crate::native_multiscale::{native_multiscale_loss_cpu, native_multiscale_loss_gpu};
use crate::native_rgb_loss::{
    NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossOutput, native_rgb_loss_cpu,
};
use crate::native_ssim::{
    NativeSsimBounds, NativeSsimBudget, NativeSsimInput, NativeSsimOutput, native_ssim_cpu,
};
use crate::{native_rgb_loss_gpu, native_ssim_gpu};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use spirula_gpu::GpuContext;
use spirula_render::PixelGradient;
use std::mem::size_of;

fn err(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("default loss")
        .with_context(ContextKey::Field, "native_default_loss")
        .expect("field")
}

/// Combined scalar + map + render VJP for one frame.
#[derive(Debug)]
pub struct NativeDefaultLossOutput {
    pub value: f64,
    pub rgb_value: f64,
    pub ssim_value: f64,
    pub mean_ssim: f64,
    pub gradients: Vec<PixelGradient>,
    pub loss_map: Vec<f32>,
    pub retained_host_bytes: u64,
}

fn merge_outputs(
    rgb: NativeRgbLossOutput,
    ssim: Option<NativeSsimOutput>,
    cancel: &CancelToken,
) -> Result<NativeDefaultLossOutput, DomainError> {
    cancel.check()?;
    let n = rgb.gradients.len();
    let mut gradients = rgb.gradients;
    let mut loss_map = rgb.loss_map;
    let mut ssim_value = 0.0f64;
    let mut mean_ssim = 1.0f64;
    // Drop SSIM's separate retained vectors into the merged buffers; capacity is
    // recomputed from the surviving allocations after the add.
    if let Some(s) = ssim {
        if s.gradients.len() != n || s.loss_map.len() != n {
            return Err(err(ErrorCode::ValueOutOfRange, "RGB/SSIM shape mismatch"));
        }
        for (i, (g, sg)) in gradients.iter_mut().zip(&s.gradients).enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            g.rgb[0] += sg.rgb[0];
            g.rgb[1] += sg.rgb[1];
            g.rgb[2] += sg.rgb[2];
            loss_map[i] += s.loss_map[i];
        }
        ssim_value = s.value;
        mean_ssim = s.mean_ssim;
    }
    cancel.check()?;
    for (i, (g, m)) in gradients.iter().zip(&loss_map).enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        if g.rgb.iter().any(|v| !v.is_finite()) || !m.is_finite() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "combined default loss produced nonfinite gradient/map",
            ));
        }
    }
    let value = rgb.value + ssim_value;
    if !value.is_finite() || !mean_ssim.is_finite() || !ssim_value.is_finite() {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "combined default loss nonfinite",
        ));
    }
    let retained =
        (gradients.capacity() * size_of::<PixelGradient>() + loss_map.capacity() * 4) as u64 + 512;
    cancel.check()?;
    Ok(NativeDefaultLossOutput {
        value,
        rgb_value: rgb.value,
        ssim_value,
        mean_ssim,
        gradients,
        loss_map,
        retained_host_bytes: retained,
    })
}

fn deduct_for_ssim(
    budget_host: u64,
    budget_gpu: u64,
    rgb_retained: u64,
    width: u32,
    height: u32,
    blur_tolerance: f32,
) -> Result<(u64, u64), DomainError> {
    let ssim_bounds = NativeSsimBounds::for_shape_with_blur(width, height, blur_tolerance > 0.0)?;
    let host_left = budget_host.checked_sub(rgb_retained).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "RGB retained leaves no SSIM host budget",
        )
    })?;
    if ssim_bounds.host_peak_bytes > host_left {
        return Err(err(
            ErrorCode::AllocationFailed,
            "SSIM host peak exceeds remaining budget after RGB retained",
        ));
    }
    // RGB GPU buffers are released before SSIM; GPU budget stays the caller's
    // ceiling, but SSIM peak must still fit.
    if ssim_bounds.gpu_peak_bytes > budget_gpu {
        return Err(err(
            ErrorCode::AllocationFailed,
            "SSIM GPU peak exceeds budget",
        ));
    }
    Ok((host_left, budget_gpu))
}

/// CPU composition: RGB terms + optional blur-tolerant SSIM.
#[allow(clippy::too_many_arguments)]
pub fn native_default_loss_cpu(
    width: u32,
    height: u32,
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    weights: NativeDefaultLossWeights,
    budget_host: u64,
    budget_gpu: u64,
    cancel: &CancelToken,
) -> Result<NativeDefaultLossOutput, DomainError> {
    cancel.check()?;
    weights.validate_for_shape(width, height)?;
    let levels = effective_loss_scales(
        weights.num_loss_scales,
        weights.loss_scale_min_pixels,
        width,
        height,
    );
    if levels > 1 {
        return native_multiscale_loss_cpu(
            width,
            height,
            render,
            target,
            mask,
            weights,
            budget_host,
            budget_gpu,
            cancel,
        );
    }
    let rgb = native_rgb_loss_cpu(
        NativeRgbLossInput {
            width,
            height,
            render,
            target,
            mask,
            weights: weights.rgb,
            saturation_threshold: weights.saturation_threshold,
        },
        NativeRgbLossBudget {
            max_host_bytes: budget_host,
            max_gpu_bytes: budget_gpu,
            ..Default::default()
        },
        cancel,
    )?;
    let ssim = if weights.ssim_lambda > 0.0 {
        let (host_left, gpu_left) = deduct_for_ssim(
            budget_host,
            budget_gpu,
            rgb.retained_host_bytes,
            width,
            height,
            weights.blur_tolerance,
        )?;
        cancel.check()?;
        Some(native_ssim_cpu(
            NativeSsimInput {
                width,
                height,
                render,
                target,
                mask,
                loss_weight: weights.ssim_lambda,
                map_weight: weights.ssim_lambda,
                saturation_threshold: weights.saturation_threshold,
                blur_tolerance: weights.blur_tolerance,
            },
            NativeSsimBudget {
                max_host_bytes: host_left,
                max_gpu_bytes: gpu_left,
                ..Default::default()
            },
            cancel,
        )?)
    } else {
        None
    };
    merge_outputs(rgb, ssim, cancel)
}

/// GPU composition with the same coefficients.
#[allow(clippy::too_many_arguments)]
pub fn native_default_loss_gpu(
    ctx: &mut GpuContext,
    width: u32,
    height: u32,
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    weights: NativeDefaultLossWeights,
    budget_host: u64,
    budget_gpu: u64,
    cancel: &CancelToken,
) -> Result<NativeDefaultLossOutput, DomainError> {
    cancel.check()?;
    weights.validate_for_shape(width, height)?;
    let levels = effective_loss_scales(
        weights.num_loss_scales,
        weights.loss_scale_min_pixels,
        width,
        height,
    );
    if levels > 1 {
        return native_multiscale_loss_gpu(
            ctx,
            width,
            height,
            render,
            target,
            mask,
            weights,
            budget_host,
            budget_gpu,
            cancel,
        );
    }
    let rgb = native_rgb_loss_gpu(
        ctx,
        NativeRgbLossInput {
            width,
            height,
            render,
            target,
            mask,
            weights: weights.rgb,
            saturation_threshold: weights.saturation_threshold,
        },
        NativeRgbLossBudget {
            max_host_bytes: budget_host,
            max_gpu_bytes: budget_gpu,
            ..Default::default()
        },
        cancel,
    )?;
    let ssim = if weights.ssim_lambda > 0.0 {
        let (host_left, gpu_left) = deduct_for_ssim(
            budget_host,
            budget_gpu,
            rgb.retained_host_bytes,
            width,
            height,
            weights.blur_tolerance,
        )?;
        cancel.check()?;
        Some(native_ssim_gpu(
            ctx,
            NativeSsimInput {
                width,
                height,
                render,
                target,
                mask,
                loss_weight: weights.ssim_lambda,
                map_weight: weights.ssim_lambda,
                saturation_threshold: weights.saturation_threshold,
                blur_tolerance: weights.blur_tolerance,
            },
            NativeSsimBudget {
                max_host_bytes: host_left,
                max_gpu_bytes: gpu_left,
                ..Default::default()
            },
            cancel,
        )?)
    } else {
        None
    };
    merge_outputs(rgb, ssim, cancel)
}
