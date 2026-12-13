//! Compose basic RGB/YUV supervision + SSIM (plain or blur-tolerant).
//!
//! Diagnostic `loss_map` stays RGB + full-LCS SSIM (fixture compatibility).
//! `raw_score_map` is the restricted densify/score channel. Optional NMS
//! runs before the downstream score conditioner. One SSIM pass emits both maps.
use crate::native_alpha_loss::{
    AlphaLossInput, AlphaPyramidInput, AlphaTransmittance, add_alpha_loss,
};
use crate::native_loss_weights::{NativeDefaultLossWeights, effective_loss_scales};
use crate::native_multiscale::{
    native_multiscale_loss_cpu_with_alpha, native_multiscale_loss_gpu_with_alpha,
};
use crate::native_rgb_loss::{
    NativeRgbLossBounds, NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossOutput,
    native_rgb_loss_cpu,
};
use crate::native_rgb_loss_gpu;
use crate::native_score_map::{
    NativeDensifyLossMapMode, ResolvedRawScoreMap, SsimLossMapMode, suppress_score_map,
};
use crate::native_ssim::{NativeSsimBounds, NativeSsimBudget, NativeSsimInput, NativeSsimOutput};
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
    /// Raw densify/score map after mode-specific NMS, before score conditioning.
    pub raw_score_map: Option<Vec<f32>>,
    pub raw_score: ResolvedRawScoreMap,
    pub retained_host_bytes: u64,
}

pub(crate) fn needs_ssim_pass(weights: NativeDefaultLossWeights) -> bool {
    if weights.ssim_lambda > 0.0 {
        return true;
    }
    weights.raw_score.enabled
        && weights.raw_score.ssim_mode != SsimLossMapMode::None
        && !matches!(
            weights.raw_score.densify_mode.base(),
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
            weights.raw_score.nms_falloff.is_some(),
        );
    }
    one_scale_host_peak(width, height, weights)
}

fn one_scale_host_peak(
    width: u32,
    height: u32,
    weights: NativeDefaultLossWeights,
) -> Result<u64, DomainError> {
    let rgb = NativeRgbLossBounds::for_shape(width, height)?;
    let raw_bytes = if weights.raw_score.enabled {
        u64::from(width) * u64::from(height) * 4
    } else {
        0
    };
    let mut host = rgb
        .host_peak_bytes
        .max(rgb.retained_host_bytes.saturating_add(raw_bytes));
    if weights.raw_score.densify_mode.is_edge() {
        let edge_peak = rgb
            .retained_host_bytes
            .checked_add(weights.raw_score.edge_host_peak(width, height)?)
            .ok_or_else(|| err(ErrorCode::AllocationFailed, "one-scale edge peak overflow"))?;
        host = host.max(edge_peak);
    }
    if needs_ssim_pass(weights) {
        let ssim =
            NativeSsimBounds::for_shape_with_blur(width, height, weights.blur_tolerance > 0.0)?;
        let pixels = u64::from(width) * u64::from(height);
        // Composition accumulates SSIM RGB cotangents into the RGB loss
        // PixelGradient map; do not charge a second full gradient vector.
        let ssim_peak = ssim.host_peak_bytes_with_external_gradients(pixels)?;
        host = host.max(rgb.retained_host_bytes.saturating_add(ssim_peak));
    }
    let nms_scratch = if weights.raw_score.nms_falloff.is_some() {
        u64::from(width) * u64::from(height)
    } else {
        0
    };
    host.checked_add(nms_scratch).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "one-scale NMS scratch overflow",
        )
    })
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
        && weights.raw_score.ssim_mode != SsimLossMapMode::None
        && !matches!(
            weights.raw_score.densify_mode.base(),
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
    input: NativeRgbLossInput<'_>,
    alpha: Option<AlphaPyramidInput<'_>>,
    budget_host: u64,
    cancel: &CancelToken,
) -> Result<NativeDefaultLossOutput, DomainError> {
    cancel.check()?;
    let dimensions = (input.width, input.height);
    let n = rgb.gradients.len();
    let mut gradients = rgb.gradients;
    let mut loss_map = rgb.loss_map;
    let mut ssim_value = 0.0f64;
    let mut mean_ssim = 1.0f64;
    let add_ssim_diag = weights.ssim_lambda > 0.0;
    if let Some(s) = ssim.as_ref() {
        if s.loss_map.len() != n || s.full_lcs_map.len() != n {
            return Err(err(ErrorCode::ValueOutOfRange, "RGB/SSIM shape mismatch"));
        }
        // Into-composition already wrote RGB cotangents; optional owned grads
        // remain for standalone SSIM callers that still allocate a map.
        if !s.gradients.is_empty() && s.gradients.len() != n {
            return Err(err(ErrorCode::ValueOutOfRange, "RGB/SSIM shape mismatch"));
        }
        if add_ssim_diag {
            if !s.gradients.is_empty() {
                for (i, (g, sg)) in gradients.iter_mut().zip(&s.gradients).enumerate() {
                    if i.is_multiple_of(256) {
                        cancel.check()?;
                    }
                    g.rgb[0] += sg.rgb[0];
                    g.rgb[1] += sg.rgb[1];
                    g.rgb[2] += sg.rgb[2];
                }
            }
            for (i, m) in s.full_lcs_map.iter().enumerate() {
                if i.is_multiple_of(256) {
                    cancel.check()?;
                }
                loss_map[i] += *m;
            }
            ssim_value = s.value;
            mean_ssim = s.mean_ssim;
        }
    }
    cancel.check()?;
    let mut raw_score_map = match weights.raw_score.densify_mode {
        _ if !weights.raw_score.enabled => None,
        NativeDensifyLossMapMode::None => None,
        NativeDensifyLossMapMode::EdgeAware | NativeDensifyLossMapMode::RobustEdgeAware => {
            drop(ssim);
            Some(weights.raw_score.edge_map(
                dimensions,
                input.render,
                input.target,
                input.mask,
                budget_host.saturating_sub(rgb.retained_host_bytes),
                cancel,
            )?)
        }
        NativeDensifyLossMapMode::LossFull | NativeDensifyLossMapMode::LossFullNms => {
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
        | NativeDensifyLossMapMode::SsimStructure
        | NativeDensifyLossMapMode::SsimFullNms
        | NativeDensifyLossMapMode::SsimContrastStructNms
        | NativeDensifyLossMapMode::SsimStructureNms => {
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
    let alpha_value = if let Some(alpha) = alpha {
        let score = if weights.raw_score.densify_mode.base() == NativeDensifyLossMapMode::LossFull {
            raw_score_map.as_deref_mut()
        } else {
            None
        };
        add_alpha_loss(
            AlphaLossInput {
                transmittance: AlphaTransmittance::Pixels(alpha.pixels),
                render_rgb: input.render,
                target_rgb: input.target,
                mask: input.mask,
                saturation_threshold: input.saturation_threshold,
            },
            alpha.weights,
            &mut gradients,
            score,
            cancel,
        )?
    } else {
        0.0
    };
    let value = rgb.value + ssim_value + alpha_value;
    if !value.is_finite() || !mean_ssim.is_finite() || !ssim_value.is_finite() {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "combined default loss nonfinite",
        ));
    }
    if let (Some(map), Some(falloff)) = (raw_score_map.as_mut(), weights.raw_score.nms_falloff) {
        suppress_score_map(map, dimensions.0, dimensions.1, falloff, cancel)?;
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
    let host = one_scale_host_peak(width, height, weights)?;
    let mut gpu = rgb.gpu_peak_bytes;
    if needs_ssim_pass(weights) {
        let b = NativeSsimBounds::for_shape_with_blur(width, height, weights.blur_tolerance > 0.0)?;
        gpu = gpu.max(b.gpu_peak_bytes);
    }
    if host > budget_host {
        let ssim = if needs_ssim_pass(weights) {
            NativeSsimBounds::for_shape_with_blur(width, height, weights.blur_tolerance > 0.0)
                .ok()
                .and_then(|b| {
                    b.host_peak_bytes_with_external_gradients(u64::from(width) * u64::from(height))
                        .ok()
                })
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
        let total = account.active_bytes().checked_add(gpu).ok_or_else(|| {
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
                    account.active_bytes()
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
    let pixels = u64::from(width) * u64::from(height);
    let ssim_peak = ssim_bounds.host_peak_bytes_with_external_gradients(pixels)?;
    // Composition writes into the live RGB PixelGradient map.
    if ssim_peak > host_left {
        return Err(err(
            ErrorCode::AllocationFailed,
            "SSIM host peak exceeds remaining budget after RGB retained",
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
    grads: &mut [spirula_render::PixelGradient],
    cancel: &CancelToken,
) -> Result<Option<NativeSsimOutput>, DomainError> {
    if !needs_ssim_pass(weights) {
        return Ok(None);
    }
    cancel.check()?;
    Ok(Some(crate::native_ssim_cpu_accumulate_into(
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
        grads,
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
    grads: &mut [spirula_render::PixelGradient],
    cancel: &CancelToken,
) -> Result<Option<NativeSsimOutput>, DomainError> {
    if !needs_ssim_pass(weights) {
        return Ok(None);
    }
    cancel.check()?;
    Ok(Some(crate::native_ssim_gpu_accumulate_into(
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
        grads,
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
    native_default_loss_cpu_with_alpha(
        width,
        height,
        render,
        target,
        mask,
        weights,
        None,
        budget_host,
        budget_gpu,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn native_default_loss_cpu_with_alpha(
    width: u32,
    height: u32,
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    weights: NativeDefaultLossWeights,
    alpha: Option<AlphaPyramidInput<'_>>,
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
        return native_multiscale_loss_cpu_with_alpha(
            width,
            height,
            render,
            target,
            mask,
            weights,
            alpha,
            budget_host,
            budget_gpu,
            cancel,
        );
    }
    preflight_one_scale(None, width, height, weights, budget_host, budget_gpu)?;
    let input = NativeRgbLossInput {
        width,
        height,
        render,
        target,
        mask,
        weights: weights.rgb,
        saturation_threshold: weights.saturation_threshold,
    };
    let mut rgb = native_rgb_loss_cpu(
        input,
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
        width,
        height,
        render,
        target,
        mask,
        weights,
        host_left,
        gpu_left,
        &mut rgb.gradients,
        cancel,
    )?;
    merge_outputs(rgb, ssim, weights, input, alpha, budget_host, cancel)
}

/// GPU RGB + SSIM composition with host scoring for the edge modes.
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
    native_default_loss_gpu_with_alpha(
        ctx,
        width,
        height,
        render,
        target,
        mask,
        weights,
        None,
        budget_host,
        budget_gpu,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn native_default_loss_gpu_with_alpha(
    ctx: &mut GpuContext,
    width: u32,
    height: u32,
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    weights: NativeDefaultLossWeights,
    alpha: Option<AlphaPyramidInput<'_>>,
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
        return native_multiscale_loss_gpu_with_alpha(
            ctx,
            width,
            height,
            render,
            target,
            mask,
            weights,
            alpha,
            budget_host,
            budget_gpu,
            cancel,
        );
    }
    preflight_one_scale(Some(ctx), width, height, weights, budget_host, budget_gpu)?;
    let input = NativeRgbLossInput {
        width,
        height,
        render,
        target,
        mask,
        weights: weights.rgb,
        saturation_threshold: weights.saturation_threshold,
    };
    let mut rgb = native_rgb_loss_gpu(
        ctx,
        input,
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
        ctx,
        width,
        height,
        render,
        target,
        mask,
        weights,
        host_left,
        gpu_left,
        &mut rgb.gradients,
        cancel,
    )?;
    merge_outputs(rgb, ssim, weights, input, alpha, budget_host, cancel)
}

#[cfg(test)]
mod composition_peak_tests {
    use super::*;
    use crate::native_ssim::{BT_SHADER, SHADER, native_ssim_cpu_accumulate_into};
    use crate::resolve_native_default_loss_weights;
    use spirula_core::{CancelReason, CancelToken, TrainConfig};
    use spirula_gpu::{CapabilityRequest, GpuContext};

    #[test]
    fn edge_score_one_scale_preserves_supervision_and_publishes_the_host_map() {
        let mut target = [[0.2; 3]; 21];
        target[8] = [0.6; 3];
        let mut render = [[0.25; 3]; 21];
        render[14] = [0.5; 3];
        render[17] = [0.9; 3];
        let mut mask = [true; 21];
        mask[20] = false;
        let cancel = CancelToken::new();
        let mut config = TrainConfig {
            densify_loss_map_mode: "none".into(),
            densify_robust_edge_aware_quantile: 1.0,
            perceptual_loss: "ssim".into(),
            num_loss_scales: 0,
            loss_scale_min_pixels: 0,
            ..Default::default()
        };
        let run = |weights, host, cancel| {
            native_default_loss_cpu(
                21,
                1,
                &render,
                &target,
                Some(&mask),
                weights,
                host,
                u64::MAX,
                cancel,
            )
        };
        for lambda in [0.0, 0.2] {
            config.ssim_lambda = lambda;
            config.densify_loss_map_mode = "none".into();
            let base = resolve_native_default_loss_weights(&config).unwrap();
            let baseline = run(base, u64::MAX, &cancel).unwrap();
            for mode in ["edge_aware", "robust_edge_aware"] {
                config.densify_loss_map_mode = mode.into();
                let weights = resolve_native_default_loss_weights(&config).unwrap();
                assert_eq!(needs_ssim_pass(weights), lambda > 0.0);
                assert_eq!(
                    native_default_loss_gpu_bounds(21, 1, weights).unwrap(),
                    native_default_loss_gpu_bounds(21, 1, base).unwrap()
                );
                let peak = native_default_loss_host_peak(21, 1, weights).unwrap();
                assert_eq!(
                    run(weights, peak - 1, &cancel).unwrap_err().code(),
                    ErrorCode::AllocationFailed
                );
                let result = run(weights, peak, &cancel).unwrap();
                let score = result.raw_score_map.unwrap();
                let expected = weights
                    .raw_score
                    .edge_map((21, 1), &render, &target, Some(&mask), peak, &cancel)
                    .unwrap();
                assert_eq!(score, expected);
                assert!(score.iter().any(|&value| value > 0.0));
                assert_eq!(score[20], 0.0);
                assert_eq!(result.raw_score, weights.raw_score);
                assert_eq!(result.value, baseline.value);
                assert_eq!(result.gradients, baseline.gradients);
                assert_eq!(result.loss_map, baseline.loss_map);
                assert_eq!(
                    result.retained_host_bytes,
                    baseline.retained_host_bytes + 84
                );
            }
        }
        cancel.request(CancelReason::User);
        let weights = resolve_native_default_loss_weights(&config).unwrap();
        assert_eq!(
            run(weights, u64::MAX, &cancel).unwrap_err().code(),
            ErrorCode::Canceled
        );
    }

    #[test]
    fn nms_one_scale_matches_base_maps_and_objective_with_bounded_host_scratch() {
        let render = [1.0, 2.0, 4.0, 1.0, 3.0, 3.0].map(|x| [x / 8.0; 3]);
        let target = [[0.0; 3]; 6];
        let mask = [true, true, true, true, true, false];
        let cancel = CancelToken::new();
        let run = |weights, host, cancel| {
            native_default_loss_cpu(
                6,
                1,
                &render,
                &target,
                Some(&mask),
                weights,
                host,
                u64::MAX,
                cancel,
            )
        };
        for mode in ["loss_full", "ssim_full", "ssim_cs", "ssim_structure"] {
            for (perceptual, lambda) in [("ssim", 0.0), ("ssim_blur_tolerant", 0.2)] {
                let mut config = TrainConfig {
                    densify_loss_map_mode: mode.into(),
                    perceptual_loss: perceptual.into(),
                    ssim_lambda: lambda,
                    num_loss_scales: 0,
                    loss_scale_min_pixels: 0,
                    ..Default::default()
                };
                let base = resolve_native_default_loss_weights(&config).unwrap();
                let legacy_peak = native_default_loss_host_peak(6, 1, base).unwrap();
                let legacy = run(base, legacy_peak, &cancel).unwrap();
                config.densify_loss_map_mode = format!("{mode}_nms");
                let nms = resolve_native_default_loss_weights(&config).unwrap();
                let peak = native_default_loss_host_peak(6, 1, nms).unwrap();
                assert_eq!(peak, legacy_peak + 6);
                assert_eq!(
                    run(nms, peak - 1, &cancel).unwrap_err().code(),
                    ErrorCode::AllocationFailed
                );
                let result = run(nms, peak, &cancel).unwrap();
                let mut expected = legacy.raw_score_map.unwrap();
                suppress_score_map(&mut expected, 6, 1, 0.5, &cancel).unwrap();
                assert_eq!(result.raw_score_map.as_deref(), Some(expected.as_slice()));
                assert_eq!(result.raw_score, nms.raw_score);
                assert_eq!(result.gradients, legacy.gradients);
                assert_eq!(result.loss_map, legacy.loss_map);
                assert_eq!(result.value, legacy.value);
                assert_eq!(result.rgb_value, legacy.rgb_value);
                assert_eq!(result.ssim_value, legacy.ssim_value);
                assert_eq!(result.mean_ssim, legacy.mean_ssim);
            }
        }
        let canceled = CancelToken::new();
        canceled.request(CancelReason::User);
        let weights = resolve_native_default_loss_weights(&TrainConfig {
            densify_loss_map_mode: "loss_full_nms".into(),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            run(weights, u64::MAX, &canceled).unwrap_err().code(),
            ErrorCode::Canceled
        );
    }

    #[test]
    fn bt_ssim_composition_peak_drops_duplicate_pixel_gradient() {
        let w = resolve_native_default_loss_weights(&TrainConfig::default()).unwrap();
        assert!(w.blur_tolerance > 0.0);
        let peak = native_default_loss_host_peak(979, 546, w).unwrap();
        let rgb = NativeRgbLossBounds::for_shape(979, 546).unwrap();
        let ssim = NativeSsimBounds::for_shape_with_blur(979, 546, true).unwrap();
        let pixels = 979u64 * 546;
        let pg = pixels * size_of::<PixelGradient>() as u64;
        let gpu_workspace = ssim
            .input_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(ssim.output_bytes.checked_mul(2)?))
            .unwrap();
        let cpu_workspace = ssim.cpu_scratch_bytes.checked_add(pg).unwrap();
        let shader_bytes = SHADER.len() as u64 + BT_SHADER.len() as u64;
        let composed = gpu_workspace
            .max(cpu_workspace)
            .checked_add(ssim.retained_host_bytes)
            .and_then(|v| v.checked_add(16384))
            .and_then(|v| v.checked_add(2 * shader_bytes))
            .unwrap();
        assert_eq!(ssim.host_peak_bytes, composed);
        let expected = rgb.retained_host_bytes.saturating_add(
            ssim.host_peak_bytes_with_external_gradients(pixels)
                .unwrap(),
        );
        assert_eq!(peak, expected.max(rgb.host_peak_bytes));

        // Small BT shape: admit at composed external peak; reject one byte less.
        let (sw, sh) = (3u32, 2u32);
        let small = NativeSsimBounds::for_shape_with_blur(sw, sh, true).unwrap();
        let sn = u64::from(sw) * u64::from(sh);
        let need = small.host_peak_bytes_with_external_gradients(sn).unwrap();
        let render = [[0.1f32, 0.2, 0.3]; 6];
        let target = [[0.2f32, 0.1, 0.7]; 6];
        let mut grads = vec![PixelGradient::ZERO; 6];
        let cancel = CancelToken::new();
        let input = NativeSsimInput {
            width: sw,
            height: sh,
            render: &render,
            target: &target,
            mask: None,
            loss_weight: 1.0,
            map_weight: 1.0,
            saturation_threshold: 0.0,
            blur_tolerance: w.blur_tolerance,
            map_mode: SsimLossMapMode::Full,
        };
        assert!(
            native_ssim_cpu_accumulate_into(
                input,
                NativeSsimBudget {
                    max_host_bytes: need,
                    ..Default::default()
                },
                &mut grads,
                &cancel,
            )
            .is_ok()
        );
        assert!(
            native_ssim_cpu_accumulate_into(
                input,
                NativeSsimBudget {
                    max_host_bytes: need.saturating_sub(1),
                    ..Default::default()
                },
                &mut grads,
                &cancel,
            )
            .is_err()
        );
        if let Ok(mut ctx) = GpuContext::open(&CapabilityRequest::diagnose_default()) {
            grads.fill(PixelGradient::ZERO);
            assert!(
                crate::native_ssim_gpu_accumulate_into(
                    &mut ctx,
                    input,
                    NativeSsimBudget {
                        max_host_bytes: need,
                        ..Default::default()
                    },
                    &mut grads,
                    &cancel,
                )
                .is_ok()
            );
            assert!(
                crate::native_ssim_gpu_accumulate_into(
                    &mut ctx,
                    input,
                    NativeSsimBudget {
                        max_host_bytes: need.saturating_sub(1),
                        ..Default::default()
                    },
                    &mut grads,
                    &cancel,
                )
                .is_err()
            );
        }
    }
}
