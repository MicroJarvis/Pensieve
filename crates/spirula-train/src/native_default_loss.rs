//! Compose basic RGB/YUV supervision + SSIM (plain or blur-tolerant).
//!
//! Diagnostic `loss_map` stays RGB + full-LCS SSIM (fixture compatibility).
//! `raw_score_map` is the restricted densify/score channel (unprocessed;
//! default power=2 is **not** applied). One SSIM pass emits both maps.
use crate::native_loss_weights::{NativeDefaultLossWeights, effective_loss_scales};
use crate::native_multiscale::{native_multiscale_loss_cpu, native_multiscale_loss_gpu};
use crate::native_rgb_loss::{
    NativeRgbLossBounds, NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossOutput,
    native_rgb_loss_cpu,
};
use crate::native_score_map::{NativeDensifyLossMapMode, ResolvedRawScoreMap, SsimLossMapMode};
use crate::native_ssim::{
    NativeSsimBounds, NativeSsimBudget, NativeSsimInput, NativeSsimOutput, native_ssim_cpu,
};
use crate::{native_rgb_loss_gpu, native_ssim_gpu};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use spirula_gpu::GpuContext;
use spirula_render::PixelGradient;
use std::mem::size_of;

fn err(code: ErrorCode, message: impl Into<String>) -> DomainError {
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
    /// Diagnostic full-loss composition (RGB + SSIM full when λ>0).
    pub loss_map: Vec<f32>,
    /// Raw densify/score map (unprocessed). `None` when mode is none.
    pub raw_score_map: Option<Vec<f32>>,
    pub raw_score: ResolvedRawScoreMap,
    pub retained_host_bytes: u64,
}

pub(crate) fn needs_ssim_pass(weights: NativeDefaultLossWeights) -> bool {
    if weights.ssim_lambda > 0.0 {
        return true;
    }
    weights.raw_score.enabled
        && !matches!(
            weights.raw_score.densify_mode,
            NativeDensifyLossMapMode::None | NativeDensifyLossMapMode::LossFull
        )
}

/// Allocation-free host peak for the default loss graph. The train plan uses
/// this to admit the same composition that `TrainingStep` will execute.
pub(crate) fn native_default_loss_host_peak(
    width: u32,
    height: u32,
    weights: NativeDefaultLossWeights,
) -> Result<u64, DomainError> {
    weights.validate_for_shape(width, height)?;
    let levels = effective_loss_scales(
        weights.num_loss_scales,
        weights.loss_scale_min_pixels,
        width,
        height,
    );
    if levels > 1 {
        return crate::native_multiscale::multiscale_host_peak_bytes(
            width,
            height,
            levels,
            false,
            weights.blur_tolerance > 0.0,
        );
    }
    let rgb = NativeRgbLossBounds::for_shape(width, height)?;
    let raw_bytes = if weights.raw_score.enabled {
        u64::from(width) * u64::from(height) * 4
    } else {
        0
    };
    let mut host = rgb
        .host_peak_bytes
        .max(rgb.retained_host_bytes.saturating_add(raw_bytes));
    if needs_ssim_pass(weights) {
        let ssim =
            NativeSsimBounds::for_shape_with_blur(width, height, weights.blur_tolerance > 0.0)?;
        host = host.max(
            rgb.retained_host_bytes
                .saturating_add(ssim.host_peak_bytes)
                .saturating_add(ssim.retained_host_bytes.saturating_mul(2)),
        );
    }
    Ok(host)
}

/// GPU bytes for the configured staged graph, excluding caller-live buffers.
/// Full-resolution RGB/SSIM buffers dominate every coarser level and the
/// pyramid/fold buffers (at most 16N bytes per individual allocation).
pub(crate) fn native_default_loss_gpu_bounds(
    width: u32,
    height: u32,
    weights: NativeDefaultLossWeights,
) -> Result<(u64, u64), DomainError> {
    weights.validate_for_shape(width, height)?;
    let levels = effective_loss_scales(
        weights.num_loss_scales,
        weights.loss_scale_min_pixels,
        width,
        height,
    );
    let rgb = NativeRgbLossBounds::for_shape(width, height)?;
    let mut peak = rgb.gpu_peak_bytes;
    let mut buffer = rgb.input_bytes.max(rgb.output_bytes).max(64);
    // The multiscale owner conservatively admits SSIM scratch even if the
    // configured weights skip that pass. Match its whole-graph preflight.
    if levels > 1 || needs_ssim_pass(weights) {
        let ssim =
            NativeSsimBounds::for_shape_with_blur(width, height, weights.blur_tolerance > 0.0)?;
        peak = peak.max(ssim.gpu_peak_bytes);
        buffer = buffer
            .max(ssim.input_bytes)
            .max(ssim.output_bytes)
            .max(ssim.gpu_scratch_bytes);
    }
    if levels > 1 {
        peak = crate::native_multiscale::multiscale_gpu_peak_bytes(
            width,
            height,
            levels,
            false,
            weights.blur_tolerance > 0.0,
        )?;
    }
    Ok((peak, buffer))
}

pub(crate) fn ssim_pass_map_mode(weights: NativeDefaultLossWeights) -> SsimLossMapMode {
    if weights.raw_score.enabled
        && !matches!(
            weights.raw_score.densify_mode,
            NativeDensifyLossMapMode::None | NativeDensifyLossMapMode::LossFull
        )
    {
        weights.raw_score.ssim_mode
    } else {
        SsimLossMapMode::Full
    }
}

pub(crate) fn ssim_pass_map_weight(weights: NativeDefaultLossWeights) -> f32 {
    if weights.raw_score.enabled && weights.raw_score.densify_mode != NativeDensifyLossMapMode::None
    {
        weights.raw_score.map_weight
    } else {
        weights.ssim_lambda
    }
}

fn merge_outputs(
    rgb: NativeRgbLossOutput,
    ssim: Option<NativeSsimOutput>,
    weights: NativeDefaultLossWeights,
    cancel: &CancelToken,
) -> Result<NativeDefaultLossOutput, DomainError> {
    cancel.check()?;
    let n = rgb.gradients.len();
    let mut gradients = rgb.gradients;
    let mut loss_map = rgb.loss_map;
    let mut ssim_value = 0.0f64;
    let mut mean_ssim = 1.0f64;
    let add_ssim_diag = weights.ssim_lambda > 0.0;
    if let Some(s) = ssim.as_ref() {
        if s.gradients.len() != n || s.loss_map.len() != n || s.full_lcs_map.len() != n {
            return Err(err(ErrorCode::ValueOutOfRange, "RGB/SSIM shape mismatch"));
        }
        if add_ssim_diag {
            for (i, (g, sg)) in gradients.iter_mut().zip(&s.gradients).enumerate() {
                if i.is_multiple_of(256) {
                    cancel.check()?;
                }
                g.rgb[0] += sg.rgb[0];
                g.rgb[1] += sg.rgb[1];
                g.rgb[2] += sg.rgb[2];
                loss_map[i] += s.full_lcs_map[i];
            }
            ssim_value = s.value;
            mean_ssim = s.mean_ssim;
        }
    }
    cancel.check()?;
    let raw_score_map = match weights.raw_score.densify_mode {
        _ if !weights.raw_score.enabled => None,
        NativeDensifyLossMapMode::None => None,
        NativeDensifyLossMapMode::LossFull => {
            let mut out = Vec::new();
            out.try_reserve_exact(n)
                .map_err(|_| err(ErrorCode::AllocationFailed, "raw score clone"))?;
            for (i, m) in loss_map.iter().enumerate() {
                if i.is_multiple_of(256) {
                    cancel.check()?;
                }
                out.push(*m);
            }
            Some(out)
        }
        NativeDensifyLossMapMode::SsimFull
        | NativeDensifyLossMapMode::SsimContrastStruct
        | NativeDensifyLossMapMode::SsimStructure => {
            let s = ssim.as_ref().ok_or_else(|| {
                err(
                    ErrorCode::ValueOutOfRange,
                    "SSIM raw score required but SSIM pass missing",
                )
            })?;
            let mut out = Vec::new();
            out.try_reserve_exact(n)
                .map_err(|_| err(ErrorCode::AllocationFailed, "raw score map"))?;
            for (i, m) in s.loss_map.iter().enumerate() {
                if i.is_multiple_of(256) {
                    cancel.check()?;
                }
                if !m.is_finite() {
                    return Err(err(ErrorCode::ValueOutOfRange, "raw score map nonfinite"));
                }
                out.push(*m);
            }
            Some(out)
        }
    };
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
    let raw_bytes = raw_score_map
        .as_ref()
        .map(|v| v.capacity() * 4)
        .unwrap_or(0) as u64;
    let retained = (gradients.capacity() * size_of::<PixelGradient>() + loss_map.capacity() * 4)
        as u64
        + raw_bytes
        + 512;
    cancel.check()?;
    Ok(NativeDefaultLossOutput {
        value,
        rgb_value: rgb.value,
        ssim_value,
        mean_ssim,
        gradients,
        loss_map,
        raw_score_map,
        raw_score: weights.raw_score,
        retained_host_bytes: retained,
    })
}

// Allocation-free graph bound before the first RGB allocation.
fn preflight_one_scale(
    ctx: Option<&GpuContext>,
    width: u32,
    height: u32,
    weights: NativeDefaultLossWeights,
    budget_host: u64,
    budget_gpu: u64,
) -> Result<(), DomainError> {
    let rgb = NativeRgbLossBounds::for_shape(width, height)?;
    let raw_bytes = if weights.raw_score.enabled {
        u64::from(width) * u64::from(height) * 4
    } else {
        0
    };
    let mut host = rgb
        .host_peak_bytes
        .max(rgb.retained_host_bytes.saturating_add(raw_bytes));
    let mut gpu = rgb.gpu_peak_bytes;
    if needs_ssim_pass(weights) {
        let b = NativeSsimBounds::for_shape_with_blur(width, height, weights.blur_tolerance > 0.0)?;
        host = host.max(
            rgb.retained_host_bytes
                .saturating_add(b.host_peak_bytes)
                .saturating_add(b.retained_host_bytes.saturating_mul(2)),
        );
        gpu = gpu.max(b.gpu_peak_bytes);
    }
    if host > budget_host {
        let ssim = if needs_ssim_pass(weights) {
            NativeSsimBounds::for_shape_with_blur(width, height, weights.blur_tolerance > 0.0)
                .map(|b| b.host_peak_bytes)
                .unwrap_or(0)
        } else {
            0
        };
        return Err(err(
            ErrorCode::AllocationFailed,
            format!(
                "whole loss graph host peak {host} exceeds budget {budget_host} \
                 ({width}x{height}, rgb_host_peak={}, rgb_retained={}, ssim_host_peak={ssim}, \
                 raw_score={}, blur_tol={})",
                rgb.host_peak_bytes,
                rgb.retained_host_bytes,
                weights.raw_score.enabled,
                weights.blur_tolerance
            ),
        ));
    }
    if let Some(ctx) = ctx {
        let account = ctx.resource_accounting();
        let total = account.current_bytes.checked_add(gpu).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "whole loss graph GPU peak overflow",
            )
        })?;
        if total > budget_gpu || account.budget_limit.is_some_and(|v| total > v) {
            return Err(err(
                ErrorCode::AllocationFailed,
                format!(
                    "whole loss graph GPU peak {gpu} plus caller {} exceeds budget {budget_gpu} \
                     ({width}x{height})",
                    account.current_bytes
                ),
            ));
        }
    } else if gpu > budget_gpu {
        return Err(err(
            ErrorCode::AllocationFailed,
            format!(
                "whole loss graph GPU peak {gpu} exceeds budget {budget_gpu} ({width}x{height})"
            ),
        ));
    }
    Ok(())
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
    // Diagnostic + raw maps both retained after SSIM; require headroom for both.
    let dual_retain = ssim_bounds.retained_host_bytes.saturating_mul(2);
    if ssim_bounds.host_peak_bytes.saturating_add(dual_retain) > host_left {
        return Err(err(
            ErrorCode::AllocationFailed,
            "SSIM host peak (+dual maps) exceeds remaining budget after RGB retained",
        ));
    }
    if ssim_bounds.gpu_peak_bytes > budget_gpu {
        return Err(err(
            ErrorCode::AllocationFailed,
            "SSIM GPU peak exceeds budget",
        ));
    }
    Ok((host_left, budget_gpu))
}

#[allow(clippy::too_many_arguments)]
fn run_ssim_cpu(
    width: u32,
    height: u32,
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    weights: NativeDefaultLossWeights,
    host_left: u64,
    gpu_left: u64,
    cancel: &CancelToken,
) -> Result<Option<NativeSsimOutput>, DomainError> {
    if !needs_ssim_pass(weights) {
        return Ok(None);
    }
    cancel.check()?;
    Ok(Some(native_ssim_cpu(
        NativeSsimInput {
            width,
            height,
            render,
            target,
            mask,
            loss_weight: weights.ssim_lambda,
            map_weight: ssim_pass_map_weight(weights),
            saturation_threshold: weights.saturation_threshold,
            // BT train keeps BT blur even at λ=0 (`PerPixelLoss.cpp:1250`).
            blur_tolerance: weights.blur_tolerance,
            map_mode: ssim_pass_map_mode(weights),
        },
        NativeSsimBudget {
            max_host_bytes: host_left,
            max_gpu_bytes: gpu_left,
            ..Default::default()
        },
        cancel,
    )?))
}

#[allow(clippy::too_many_arguments)]
fn run_ssim_gpu(
    ctx: &mut GpuContext,
    width: u32,
    height: u32,
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    weights: NativeDefaultLossWeights,
    host_left: u64,
    gpu_left: u64,
    cancel: &CancelToken,
) -> Result<Option<NativeSsimOutput>, DomainError> {
    if !needs_ssim_pass(weights) {
        return Ok(None);
    }
    cancel.check()?;
    Ok(Some(native_ssim_gpu(
        ctx,
        NativeSsimInput {
            width,
            height,
            render,
            target,
            mask,
            loss_weight: weights.ssim_lambda,
            map_weight: ssim_pass_map_weight(weights),
            saturation_threshold: weights.saturation_threshold,
            blur_tolerance: weights.blur_tolerance,
            map_mode: ssim_pass_map_mode(weights),
        },
        NativeSsimBudget {
            max_host_bytes: host_left,
            max_gpu_bytes: gpu_left,
            ..Default::default()
        },
        cancel,
    )?))
}

/// CPU composition: RGB terms + optional SSIM (one pass → dual maps).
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
    preflight_one_scale(None, width, height, weights, budget_host, budget_gpu)?;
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
    let (host_left, gpu_left) = if needs_ssim_pass(weights) {
        deduct_for_ssim(
            budget_host,
            budget_gpu,
            rgb.retained_host_bytes,
            width,
            height,
            weights.blur_tolerance,
        )?
    } else {
        (
            budget_host.saturating_sub(rgb.retained_host_bytes),
            budget_gpu,
        )
    };
    let ssim = run_ssim_cpu(
        width, height, render, target, mask, weights, host_left, gpu_left, cancel,
    )?;
    merge_outputs(rgb, ssim, weights, cancel)
}

/// GPU composition: RGB + SSIM WGSL one-pass dual maps (no CPU raw substitution).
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
    preflight_one_scale(Some(ctx), width, height, weights, budget_host, budget_gpu)?;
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
    let (host_left, gpu_left) = if needs_ssim_pass(weights) {
        deduct_for_ssim(
            budget_host,
            budget_gpu,
            rgb.retained_host_bytes,
            width,
            height,
            weights.blur_tolerance,
        )?
    } else {
        (
            budget_host.saturating_sub(rgb.retained_host_bytes),
            budget_gpu,
        )
    };
    let ssim = run_ssim_gpu(
        ctx, width, height, render, target, mask, weights, host_left, gpu_left, cancel,
    )?;
    merge_outputs(rgb, ssim, weights, cancel)
}
