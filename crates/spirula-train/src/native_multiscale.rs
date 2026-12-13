//! Multiscale RGB + blur-tolerant SSIM pyramid matching pinned
//! `compute_multi_scale_per_pixel_losses` / `multi_scale_loss.slang`.
//!
//! Production VJP is **not** the exact adjoint of masked mean pooling
//! (see `docs/phase-5/native-multiscale-evidence.md`). This module reproduces
//! that native fold; do not substitute 1/unmasked-count transpose.
use crate::gpu_multiscale_loss::{build_pyramid_gpu, gpu_upsample_accumulate, gpu_zero_masked_rgb};
use crate::gpu_rgb_loss::native_rgb_loss_gpu_multiscale_level;
use crate::native_alpha_loss::{
    AlphaPyramidInput, FoldedAlpha, alpha_pyramid_scratch_bytes, fold_alpha_pyramid,
};
use crate::native_edge_score::robust_edge_score_host_peak;
use crate::native_loss_weights::{NativeDefaultLossWeights, effective_loss_scales};
use crate::native_rgb_loss::{
    NativeRgbLossBounds, NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossOutput,
    native_rgb_loss_cpu_multiscale_level,
};
use crate::native_score_map::{NativeDensifyLossMapMode, ResolvedRawScoreMap, suppress_score_map};
use crate::native_ssim::{
    NativeSsimBounds, NativeSsimBudget, NativeSsimInput, NativeSsimOutput, native_ssim_cpu,
};
use crate::native_ssim_gpu;
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use spirula_gpu::GpuContext;
use spirula_render::PixelGradient;
use std::mem::size_of;

fn err(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("multiscale loss")
        .with_context(ContextKey::Field, "native_multiscale")
        .expect("field")
}

fn reserved<T>(capacity: usize) -> Result<Vec<T>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact(capacity)
        .map_err(|_| err(ErrorCode::AllocationFailed, "multiscale allocation failed"))?;
    Ok(out)
}

fn copy_slice<T: Copy>(source: &[T], cancel: &CancelToken) -> Result<Vec<T>, DomainError> {
    cancel.check()?;
    let mut out = reserved(source.len())?;
    for chunk in source.chunks(256) {
        cancel.check()?;
        out.extend_from_slice(chunk);
    }
    cancel.check()?;
    Ok(out)
}

#[derive(Clone, Debug)]
pub(crate) struct PyramidLevel {
    pub width: u32,
    pub height: u32,
    pub render: Vec<[f32; 3]>,
    pub target: Vec<[f32; 3]>,
    pub mask: Option<Vec<bool>>,
}

/// Half resolution, at least 1×1 (original `max(1, prev/2)`).
pub(crate) fn next_dims(width: u32, height: u32) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (0, 0);
    }
    ((width / 2).max(1), (height / 2).max(1))
}

#[inline]
fn child_xy(coarse: u32, dim: u32) -> (u32, u32) {
    // Clamp odd-tail indices (slang `min(2*id, hs-1)`).
    let a = (2 * coarse).min(dim.saturating_sub(1));
    let b = (2 * coarse + 1).min(dim.saturating_sub(1));
    (a, b)
}

/// Ordinary box mean of four (possibly repeated) children.
pub(crate) fn downsample_rgb_box(
    src: &[[f32; 3]],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    cancel: &CancelToken,
) -> Result<Vec<[f32; 3]>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact((dw * dh) as usize)
        .map_err(|_| err(ErrorCode::AllocationFailed, "pyramid rgb allocation"))?;
    for y in 0..dh {
        for x in 0..dw {
            let i = (y * dw + x) as usize;
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let (y0, y1) = child_xy(y, sh);
            let (x0, x1) = child_xy(x, sw);
            let mut acc = [0.0f32; 3];
            for (yy, xx) in [(y0, x0), (y0, x1), (y1, x0), (y1, x1)] {
                let p = src[(yy * sw + xx) as usize];
                acc[0] += p[0];
                acc[1] += p[1];
                acc[2] += p[2];
            }
            out.push([acc[0] * 0.25, acc[1] * 0.25, acc[2] * 0.25]);
        }
    }
    Ok(out)
}

/// Masked mean over valid children; if none valid, fall back to box mean.
pub(crate) fn downsample_rgb_masked(
    src: &[[f32; 3]],
    mask: &[bool],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    cancel: &CancelToken,
) -> Result<Vec<[f32; 3]>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact((dw * dh) as usize)
        .map_err(|_| err(ErrorCode::AllocationFailed, "pyramid masked rgb allocation"))?;
    for y in 0..dh {
        for x in 0..dw {
            let i = (y * dw + x) as usize;
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let (y0, y1) = child_xy(y, sh);
            let (x0, x1) = child_xy(x, sw);
            let mut acc = [0.0f32; 3];
            let mut boxv = [0.0f32; 3];
            let mut n = 0i32;
            for (yy, xx) in [(y0, x0), (y0, x1), (y1, x0), (y1, x1)] {
                let idx = (yy * sw + xx) as usize;
                let p = src[idx];
                boxv[0] += 0.25 * p[0];
                boxv[1] += 0.25 * p[1];
                boxv[2] += 0.25 * p[2];
                if mask[idx] {
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    n += 1;
                }
            }
            if n != 0 {
                let inv = 1.0 / n as f32;
                out.push([acc[0] * inv, acc[1] * inv, acc[2] * inv]);
            } else {
                out.push(boxv);
            }
        }
    }
    Ok(out)
}

/// Majority mask: ≥2 of 4 children (with clamped skinny indices).
pub(crate) fn downsample_mask(
    mask: &[bool],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    cancel: &CancelToken,
) -> Result<Vec<bool>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact((dw * dh) as usize)
        .map_err(|_| err(ErrorCode::AllocationFailed, "pyramid mask allocation"))?;
    for y in 0..dh {
        for x in 0..dw {
            let i = (y * dw + x) as usize;
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let (y0, y1) = child_xy(y, sh);
            let (x0, x1) = child_xy(x, sw);
            let mut v = 0u32;
            for (yy, xx) in [(y0, x0), (y0, x1), (y1, x0), (y1, x1)] {
                if mask[(yy * sw + xx) as usize] {
                    v += 1;
                }
            }
            out.push(v >= 2);
        }
    }
    Ok(out)
}

/// Build the full pyramid including scale 0.
pub(crate) fn build_pyramid(
    width: u32,
    height: u32,
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    levels: i32,
    cancel: &CancelToken,
) -> Result<Vec<PyramidLevel>, DomainError> {
    if !(1..=4).contains(&levels) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "effective loss scales must be in 1..=4",
        ));
    }
    let n0 = (width * height) as usize;
    if render.len() != n0 || target.len() != n0 || mask.is_some_and(|m| m.len() != n0) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "pyramid input length mismatch",
        ));
    }
    let mut levels_out = Vec::new();
    levels_out
        .try_reserve_exact(levels as usize)
        .map_err(|_| err(ErrorCode::AllocationFailed, "pyramid levels allocation"))?;
    let mut render0 = Vec::new();
    render0
        .try_reserve_exact(n0)
        .map_err(|_| err(ErrorCode::AllocationFailed, "pyramid render0 allocation"))?;
    render0.extend_from_slice(render);
    let mut target0 = Vec::new();
    target0
        .try_reserve_exact(n0)
        .map_err(|_| err(ErrorCode::AllocationFailed, "pyramid target0 allocation"))?;
    target0.extend_from_slice(target);
    let mask0 = if let Some(m) = mask {
        let mut v = Vec::new();
        v.try_reserve_exact(n0)
            .map_err(|_| err(ErrorCode::AllocationFailed, "pyramid mask0 allocation"))?;
        v.extend_from_slice(m);
        Some(v)
    } else {
        None
    };
    levels_out.push(PyramidLevel {
        width,
        height,
        render: render0,
        target: target0,
        mask: mask0,
    });
    for sc in 1..levels {
        cancel.check()?;
        let prev = &levels_out[(sc - 1) as usize];
        let (dw, dh) = next_dims(prev.width, prev.height);
        let (render, target) = if let Some(mk) = prev.mask.as_deref() {
            (
                downsample_rgb_masked(&prev.render, mk, prev.width, prev.height, dw, dh, cancel)?,
                downsample_rgb_masked(&prev.target, mk, prev.width, prev.height, dw, dh, cancel)?,
            )
        } else {
            (
                downsample_rgb_box(&prev.render, prev.width, prev.height, dw, dh, cancel)?,
                downsample_rgb_box(&prev.target, prev.width, prev.height, dw, dh, cancel)?,
            )
        };
        let mask = match prev.mask.as_deref() {
            Some(mk) => Some(downsample_mask(
                mk,
                prev.width,
                prev.height,
                dw,
                dh,
                cancel,
            )?),
            None => None,
        };
        levels_out.push(PyramidLevel {
            width: dw,
            height: dh,
            render,
            target,
            mask,
        });
    }
    Ok(levels_out)
}

/// Native `ms_upsample_f`: `out = a*out + b*coarse[floor(xy/scale)]` (skip OOR).
#[allow(clippy::too_many_arguments)]
pub(crate) fn upsample_accumulate(
    fine: &mut [f32],
    fw: u32,
    fh: u32,
    channels: u32,
    coarse: &[f32],
    cw: u32,
    ch: u32,
    scale_pow2: u32,
    a: f32,
    b: f32,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let n = (fw * fh) as usize;
    if scale_pow2 == 0 || fw == 0 || fh == 0 || cw == 0 || ch == 0 || channels == 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "upsample dimensions/scale must be positive",
        ));
    }
    if fine.len() != n * channels as usize || coarse.len() != (cw * ch * channels) as usize {
        return Err(err(ErrorCode::ValueOutOfRange, "upsample shape mismatch"));
    }
    for y in 0..fh {
        for x in 0..fw {
            let pix = (y * fw + x) as usize;
            if pix.is_multiple_of(256) {
                cancel.check()?;
            }
            let yl = y / scale_pow2;
            let xl = x / scale_pow2;
            for c in 0..channels {
                let hi = pix * channels as usize + c as usize;
                let mut v = if a == 0.0 { 0.0 } else { a * fine[hi] };
                if yl < ch && xl < cw {
                    let li = ((yl * cw + xl) * channels + c) as usize;
                    v += b * coarse[li];
                }
                fine[hi] = v;
            }
        }
    }
    Ok(())
}

pub(crate) fn zero_masked_rgb_grads(
    grads: &mut [PixelGradient],
    mask: &[bool],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    if grads.len() != mask.len() {
        return Err(err(ErrorCode::ValueOutOfRange, "zero-mask length mismatch"));
    }
    for (i, (g, keep)) in grads.iter_mut().zip(mask).enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        if !*keep {
            g.rgb = [0.0; 3];
        }
    }
    Ok(())
}

fn blur_tol_for_scale(base: f32, scale: i32) -> f32 {
    if base <= 0.0 {
        0.0
    } else {
        base / (1u32 << scale) as f32
    }
}

fn run_level_cpu(
    level: &PyramidLevel,
    weights: NativeDefaultLossWeights,
    scale: i32,
    budget_host: u64,
    budget_gpu: u64,
    cancel: &CancelToken,
) -> Result<(NativeRgbLossOutput, Option<NativeSsimOutput>), DomainError> {
    let blur = blur_tol_for_scale(weights.blur_tolerance, scale);
    let rgb = native_rgb_loss_cpu_multiscale_level(
        NativeRgbLossInput {
            width: level.width,
            height: level.height,
            render: &level.render,
            target: &level.target,
            mask: level.mask.as_deref(),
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
    let ssim = if crate::native_default_loss::needs_ssim_pass(weights) {
        let ssim_bounds =
            NativeSsimBounds::for_shape_with_blur(level.width, level.height, blur > 0.0)?;
        let host_left = budget_host.saturating_sub(rgb.retained_host_bytes);
        if ssim_bounds.host_peak_bytes > host_left || ssim_bounds.gpu_peak_bytes > budget_gpu {
            return Err(err(
                ErrorCode::AllocationFailed,
                "SSIM peak exceeds remaining multiscale budget",
            ));
        }
        Some(native_ssim_cpu(
            NativeSsimInput {
                width: level.width,
                height: level.height,
                render: &level.render,
                target: &level.target,
                mask: level.mask.as_deref(),
                loss_weight: weights.ssim_lambda,
                map_weight: crate::native_default_loss::ssim_pass_map_weight(weights),
                saturation_threshold: weights.saturation_threshold,
                blur_tolerance: blur,
                map_mode: crate::native_default_loss::ssim_pass_map_mode(weights),
            },
            NativeSsimBudget {
                max_host_bytes: host_left,
                max_gpu_bytes: budget_gpu,
                ..Default::default()
            },
            cancel,
        )?)
    } else {
        None
    };
    Ok((rgb, ssim))
}

fn run_level_gpu(
    ctx: &mut GpuContext,
    level: &PyramidLevel,
    weights: NativeDefaultLossWeights,
    scale: i32,
    budget_host: u64,
    budget_gpu: u64,
    cancel: &CancelToken,
) -> Result<(NativeRgbLossOutput, Option<NativeSsimOutput>), DomainError> {
    let blur = blur_tol_for_scale(weights.blur_tolerance, scale);
    let rgb = native_rgb_loss_gpu_multiscale_level(
        ctx,
        NativeRgbLossInput {
            width: level.width,
            height: level.height,
            render: &level.render,
            target: &level.target,
            mask: level.mask.as_deref(),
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
    let ssim = if crate::native_default_loss::needs_ssim_pass(weights) {
        let ssim_bounds =
            NativeSsimBounds::for_shape_with_blur(level.width, level.height, blur > 0.0)?;
        let host_left = budget_host.saturating_sub(rgb.retained_host_bytes);
        if ssim_bounds.host_peak_bytes > host_left || ssim_bounds.gpu_peak_bytes > budget_gpu {
            return Err(err(
                ErrorCode::AllocationFailed,
                "SSIM peak exceeds remaining multiscale budget",
            ));
        }
        Some(native_ssim_gpu(
            ctx,
            NativeSsimInput {
                width: level.width,
                height: level.height,
                render: &level.render,
                target: &level.target,
                mask: level.mask.as_deref(),
                loss_weight: weights.ssim_lambda,
                map_weight: crate::native_default_loss::ssim_pass_map_weight(weights),
                saturation_threshold: weights.saturation_threshold,
                blur_tolerance: blur,
                map_mode: crate::native_default_loss::ssim_pass_map_mode(weights),
            },
            NativeSsimBudget {
                max_host_bytes: host_left,
                max_gpu_bytes: budget_gpu,
                ..Default::default()
            },
            cancel,
        )?)
    } else {
        None
    };
    Ok((rgb, ssim))
}

enum UpsampleBackend<'a> {
    Cpu,
    Gpu(&'a mut GpuContext),
}

#[allow(clippy::too_many_arguments)]
fn fold_multiscale_with(
    width: u32,
    height: u32,
    levels: i32,
    per_scale: &[(NativeRgbLossOutput, Option<NativeSsimOutput>)],
    full_mask: Option<&[bool]>,
    weights: NativeDefaultLossWeights,
    alpha: Option<&FoldedAlpha>,
    mut backend: UpsampleBackend<'_>,
    cancel: &CancelToken,
) -> Result<crate::NativeDefaultLossOutput, DomainError> {
    cancel.check()?;
    if per_scale.len() != levels as usize {
        return Err(err(ErrorCode::ValueOutOfRange, "fold level count mismatch"));
    }
    let n = (width * height) as usize;
    let mut grads = copy_slice(&per_scale[0].0.gradients, cancel)?;
    let mut map = copy_slice(&per_scale[0].0.loss_map, cancel)?;
    if let Some(s0) = &per_scale[0].1
        && weights.ssim_lambda > 0.0
    {
        for (i, (g, sg)) in grads.iter_mut().zip(&s0.gradients).enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            g.rgb[0] += sg.rgb[0];
            g.rgb[1] += sg.rgb[1];
            g.rgb[2] += sg.rgb[2];
            map[i] += s0.full_lcs_map[i];
        }
    }
    let nms_falloff = weights.raw_score.nms_falloff;
    let alpha_scores = alpha.and_then(|alpha| alpha.scores.as_deref());
    let fold_full_score = weights.raw_score.densify_mode == NativeDensifyLossMapMode::LossFullNms
        || alpha_scores.is_some();
    let mut raw_map = if weights.raw_score.densify_mode.is_edge() {
        None
    } else if fold_full_score {
        let mut score = copy_slice(&map, cancel)?;
        if let Some(alpha_scores) = alpha_scores {
            merge_alpha_score(&mut score, &alpha_scores[0], cancel)?;
        }
        Some(score)
    } else {
        per_scale[0]
            .1
            .as_ref()
            .map(|ssim| copy_slice(&ssim.loss_map, cancel))
            .transpose()?
    };
    if let Some(falloff) = nms_falloff {
        let score = raw_map
            .as_mut()
            .ok_or_else(|| err(ErrorCode::ValueOutOfRange, "missing scale-0 NMS score map"))?;
        suppress_score_map(score, width, height, falloff, cancel)?;
    }
    let mut rgb_sum = per_scale[0].0.value;
    let mean_ssim = if weights.ssim_lambda > 0.0 {
        per_scale[0].1.as_ref().map(|s| s.mean_ssim).unwrap_or(1.0)
    } else {
        1.0
    };
    let ssim_value = if weights.ssim_lambda > 0.0 {
        per_scale[0].1.as_ref().map(|s| s.value).unwrap_or(0.0)
    } else {
        0.0
    };

    let mut dims = [(width, height); 4];
    for scale in 1..levels as usize {
        let (w, h) = dims[scale - 1];
        dims[scale] = next_dims(w, h);
    }

    for scale in 1..levels {
        cancel.check()?;
        let (cw, ch) = dims[scale as usize];
        let (rgb_s, ssim_s) = &per_scale[scale as usize];
        rgb_sum += rgb_s.value;

        // Merge RGB + SSIM grads/maps at this coarse level.
        let mut coarse_g = reserved((cw * ch * 3) as usize)?;
        let mut coarse_m = copy_slice(&rgb_s.loss_map, cancel)?;
        for (i, g) in rgb_s.gradients.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            coarse_g.extend(g.rgb.map(|v| v as f32));
        }
        let coarse_raw = ssim_s.as_ref().map(|s| s.loss_map.as_slice());
        if let Some(s) = ssim_s
            && weights.ssim_lambda > 0.0
        {
            for (i, sg) in s.gradients.iter().enumerate() {
                if i.is_multiple_of(256) {
                    cancel.check()?;
                }
                coarse_g[i * 3] += sg.rgb[0] as f32;
                coarse_g[i * 3 + 1] += sg.rgb[1] as f32;
                coarse_g[i * 3 + 2] += sg.rgb[2] as f32;
                coarse_m[i] += s.full_lcs_map[i];
            }
        }

        let a_g = if scale == 1 { 1.0 / levels as f32 } else { 1.0 };
        let b_g = 0.25f32.powi(scale) / levels as f32;
        let mut fine_g = reserved(n * 3)?;
        for (i, g) in grads.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            fine_g.extend(g.rgb.map(|v| v as f32));
        }
        match &mut backend {
            UpsampleBackend::Cpu => {
                upsample_accumulate(
                    &mut fine_g,
                    width,
                    height,
                    3,
                    &coarse_g,
                    cw,
                    ch,
                    1 << scale,
                    a_g,
                    b_g,
                    cancel,
                )?;
            }
            UpsampleBackend::Gpu(ctx) => {
                gpu_upsample_accumulate(
                    ctx,
                    &mut fine_g,
                    width,
                    height,
                    3,
                    &coarse_g,
                    cw,
                    ch,
                    1 << scale,
                    a_g,
                    b_g,
                    cancel,
                )?;
            }
        }
        for (i, g) in grads.iter_mut().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            g.rgb[0] = fine_g[i * 3] as f64;
            g.rgb[1] = fine_g[i * 3 + 1] as f64;
            g.rgb[2] = fine_g[i * 3 + 2] as f64;
        }

        let a_m = if scale == 1 { 1.0 / levels as f32 } else { 1.0 };
        let b_m = 1.0 / levels as f32;
        match &mut backend {
            UpsampleBackend::Cpu => {
                upsample_accumulate(
                    &mut map,
                    width,
                    height,
                    1,
                    &coarse_m,
                    cw,
                    ch,
                    1 << scale,
                    a_m,
                    b_m,
                    cancel,
                )?;
            }
            UpsampleBackend::Gpu(ctx) => {
                gpu_upsample_accumulate(
                    ctx,
                    &mut map,
                    width,
                    height,
                    1,
                    &coarse_m,
                    cw,
                    ch,
                    1 << scale,
                    a_m,
                    b_m,
                    cancel,
                )?;
            }
        }
        if fold_full_score || nms_falloff.is_some() {
            let mut coarse_score = if fold_full_score {
                if let Some(alpha_scores) = alpha_scores {
                    merge_alpha_score(&mut coarse_m, &alpha_scores[scale as usize], cancel)?;
                }
                coarse_m
            } else {
                let score = coarse_raw.ok_or_else(|| {
                    err(ErrorCode::ValueOutOfRange, "missing coarse NMS score map")
                })?;
                copy_slice(score, cancel)?
            };
            if let Some(falloff) = nms_falloff {
                suppress_score_map(&mut coarse_score, cw, ch, falloff, cancel)?;
            }
            let raw = raw_map
                .as_mut()
                .ok_or_else(|| err(ErrorCode::ValueOutOfRange, "missing NMS score accumulator"))?;
            upsample_accumulate(
                raw,
                width,
                height,
                1,
                &coarse_score,
                cw,
                ch,
                1 << scale,
                a_m,
                b_m,
                cancel,
            )?;
        } else if let (Some(raw), Some(coarse_r)) = (raw_map.as_mut(), coarse_raw.as_ref()) {
            match &mut backend {
                UpsampleBackend::Cpu => {
                    upsample_accumulate(
                        raw,
                        width,
                        height,
                        1,
                        coarse_r,
                        cw,
                        ch,
                        1 << scale,
                        a_m,
                        b_m,
                        cancel,
                    )?;
                }
                UpsampleBackend::Gpu(ctx) => {
                    gpu_upsample_accumulate(
                        ctx,
                        raw,
                        width,
                        height,
                        1,
                        coarse_r,
                        cw,
                        ch,
                        1 << scale,
                        a_m,
                        b_m,
                        cancel,
                    )?;
                }
            }
        }
    }

    if levels > 1
        && let Some(mk) = full_mask
    {
        match &mut backend {
            UpsampleBackend::Cpu => zero_masked_rgb_grads(&mut grads, mk, cancel)?,
            UpsampleBackend::Gpu(ctx) => {
                let mut packed = reserved(n)?;
                for (i, g) in grads.iter().enumerate() {
                    if i.is_multiple_of(256) {
                        cancel.check()?;
                    }
                    packed.push(g.rgb.map(|v| v as f32));
                }
                gpu_zero_masked_rgb(ctx, &mut packed, mk, cancel)?;
                for (i, (g, p)) in grads.iter_mut().zip(&packed).enumerate() {
                    if i.is_multiple_of(256) {
                        cancel.check()?;
                    }
                    g.rgb = [p[0] as f64, p[1] as f64, p[2] as f64];
                }
            }
        }
    }

    let rgb_value = rgb_sum / f64::from(levels);
    // Scale-0 SSIM is the diagnostic display readout; RGB is level-averaged.
    let mut value = rgb_value + ssim_value;
    if let Some(alpha) = alpha {
        value += alpha.value;
        for (index, (gradient, &cotangent)) in grads.iter_mut().zip(&alpha.gradients).enumerate() {
            if index.is_multiple_of(1024) {
                cancel.check()?;
            }
            gradient.alpha += f64::from(cotangent);
        }
    }
    for (i, (g, m)) in grads.iter().zip(&map).enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        if g.rgb.iter().any(|v| !v.is_finite()) || !m.is_finite() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "multiscale loss produced nonfinite gradient/map",
            ));
        }
    }
    if !value.is_finite() || !mean_ssim.is_finite() || !ssim_value.is_finite() {
        return Err(err(ErrorCode::ValueOutOfRange, "multiscale loss nonfinite"));
    }
    let retained =
        (grads.capacity() * size_of::<PixelGradient>() + map.capacity() * 4) as u64 + 512;
    cancel.check()?;
    let raw_bytes = raw_map.as_ref().map(|v| v.capacity() * 4).unwrap_or(0) as u64;
    Ok(crate::NativeDefaultLossOutput {
        value,
        rgb_value,
        ssim_value,
        mean_ssim,
        gradients: grads,
        loss_map: map,
        raw_score_map: raw_map,
        raw_score: weights.raw_score,
        retained_host_bytes: retained.saturating_add(raw_bytes),
    })
}

fn finalize_multiscale_score(
    mut out: crate::NativeDefaultLossOutput,
    has_full_score: bool,
    cancel: &CancelToken,
) -> Result<crate::NativeDefaultLossOutput, DomainError> {
    match out.raw_score.densify_mode {
        _ if !out.raw_score.enabled => {
            out.raw_score_map = None;
        }
        crate::NativeDensifyLossMapMode::None => {
            out.raw_score_map = None;
        }
        crate::NativeDensifyLossMapMode::LossFull if !has_full_score => {
            let mut clone = Vec::new();
            clone
                .try_reserve_exact(out.loss_map.len())
                .map_err(|_| err(ErrorCode::AllocationFailed, "raw score clone"))?;
            for (i, m) in out.loss_map.iter().enumerate() {
                if i.is_multiple_of(256) {
                    cancel.check()?;
                }
                clone.push(*m);
            }
            out.raw_score_map = Some(clone);
        }
        _ => {
            let score = out.raw_score_map.as_ref().ok_or_else(|| {
                err(
                    ErrorCode::ValueOutOfRange,
                    "multiscale raw score map missing after fold",
                )
            })?;
            if has_full_score
                || out.raw_score.nms_falloff.is_some()
                || out.raw_score.densify_mode.is_edge()
            {
                for (index, value) in score.iter().enumerate() {
                    if index.is_multiple_of(256) {
                        cancel.check()?;
                    }
                    if !value.is_finite() {
                        return Err(err(
                            ErrorCode::ValueOutOfRange,
                            "folded raw score nonfinite",
                        ));
                    }
                }
            }
        }
    }
    out.retained_host_bytes = (out.gradients.capacity() * size_of::<PixelGradient>()
        + out.loss_map.capacity() * 4
        + out.raw_score_map.as_ref().map_or(0, |m| m.capacity() * 4))
        as u64
        + 512;
    cancel.check()?;
    Ok(out)
}

/// Simultaneous host peak: every live pyramid level (render/GT/mask) plus
/// per-level RGB/SSIM retained outputs, SSIM scratch peak, and fold copies.
pub(crate) fn multiscale_host_peak_bytes(
    width: u32,
    height: u32,
    levels: i32,
    has_mask: bool,
    blur: bool,
    nms: bool,
) -> Result<u64, DomainError> {
    if width == 0 || height == 0 || !(1..=4).contains(&levels) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "multiscale peak requires positive dims and 1..=4 levels",
        ));
    }
    let mut w = width;
    let mut h = height;
    let mut live_pyramid = 0u64;
    let mut live_outputs = 0u64;
    let mut max_level_scratch = 0u64;
    for _scale in 0..levels {
        let n = u64::from(w)
            .checked_mul(u64::from(h))
            .ok_or_else(|| err(ErrorCode::AllocationFailed, "pyramid n overflow"))?;
        let img = n
            .checked_mul(12 * 2)
            .ok_or_else(|| err(ErrorCode::AllocationFailed, "pyramid peak overflow"))?;
        let mask_b = if has_mask { n } else { 0 };
        live_pyramid = live_pyramid
            .checked_add(img)
            .and_then(|v| v.checked_add(mask_b))
            .ok_or_else(|| err(ErrorCode::AllocationFailed, "live pyramid overflow"))?;
        let ssim = NativeSsimBounds::for_shape_with_blur(w, h, blur)?;
        let rgb_ret = n
            .checked_mul(size_of::<PixelGradient>() as u64 + 4)
            .and_then(|v| v.checked_add(512))
            .ok_or_else(|| err(ErrorCode::AllocationFailed, "rgb retained overflow"))?;
        // Also covers a plain SSIM level (blur==false) and is conservative
        // when SSIM is disabled entirely.
        let ssim_ret = rgb_ret;
        live_outputs = live_outputs
            .checked_add(rgb_ret)
            .and_then(|v| v.checked_add(ssim_ret))
            .ok_or_else(|| err(ErrorCode::AllocationFailed, "live outputs overflow"))?;
        max_level_scratch = max_level_scratch.max(ssim.host_peak_bytes.saturating_add(rgb_ret));
        let next = next_dims(w, h);
        if next.0 == 0 || next.1 == 0 {
            return Err(err(ErrorCode::ValueOutOfRange, "pyramid next dims invalid"));
        }
        w = next.0;
        h = next.1;
    }
    let n0 = u64::from(width) * u64::from(height);
    // Cloned gradients/map, fine/coarse packs, seeded GPU uploads/readback,
    // and final masked-gradient pack may coexist. Per-level outputs above
    // remain live throughout the fold.
    let fold = n0
        .checked_mul(160)
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(|| err(ErrorCode::AllocationFailed, "fold peak overflow"))?;
    let nms_scratch = if nms {
        let (coarse_width, coarse_height) = next_dims(width, height);
        let coarse = u64::from(coarse_width) * u64::from(coarse_height);
        n0.max(coarse * 5)
    } else {
        0
    };
    let supervision_peak = live_pyramid
        .checked_add(live_outputs)
        .and_then(|v| v.checked_add(max_level_scratch))
        .and_then(|v| v.checked_add(fold))
        .and_then(|v| v.checked_add(nms_scratch))
        .and_then(|v| v.checked_add(2 * crate::gpu_multiscale_loss::SHADER.len() as u64))
        .ok_or_else(|| err(ErrorCode::AllocationFailed, "multiscale host peak overflow"))?;
    let edge_fine = robust_edge_score_host_peak(width, height)?;
    let edge_peak = if levels > 1 {
        let (cw, ch) = next_dims(width, height);
        edge_fine.max(4 * n0 + robust_edge_score_host_peak(cw, ch)?)
    } else {
        edge_fine
    };
    let output = NativeRgbLossBounds::for_shape(width, height)?.retained_host_bytes;
    let score_peak = live_pyramid
        .checked_add(output)
        .and_then(|v| v.checked_add(edge_peak))
        .ok_or_else(|| err(ErrorCode::AllocationFailed, "multiscale edge peak overflow"))?;
    Ok(supervision_peak.max(score_peak))
}

fn validate_multiscale_images(
    width: u32,
    height: u32,
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    if width == 0 || height == 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "multiscale dimensions must be positive",
        ));
    }
    let n = (u64::from(width).checked_mul(u64::from(height))).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "multiscale pixel count overflow",
        )
    })? as usize;
    if render.len() != n || target.len() != n || mask.is_some_and(|m| m.len() != n) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "multiscale input length mismatch",
        ));
    }
    for (i, (a, b)) in render.iter().zip(target).enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "multiscale colors must be finite",
            ));
        }
    }
    Ok(())
}

/// Conservative GPU peak across pyramid downsample/upsample/zero_mask and
/// per-level RGB/SSIM kernels (including caller-retained current bytes).
pub(crate) fn multiscale_gpu_peak_bytes(
    width: u32,
    height: u32,
    levels: i32,
    has_mask: bool,
    blur: bool,
) -> Result<u64, DomainError> {
    if width == 0 || height == 0 || !(1..=4).contains(&levels) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "multiscale GPU peak requires positive dims and 1..=4 levels",
        ));
    }
    let mut peak = 0u64;
    let mut w = width;
    let mut h = height;
    for scale in 0..levels {
        let n = u64::from(w)
            .checked_mul(u64::from(h))
            .ok_or_else(|| err(ErrorCode::AllocationFailed, "gpu peak n overflow"))?;
        let rgb = crate::native_rgb_loss::NativeRgbLossBounds::for_shape(w, h)?;
        let ssim = NativeSsimBounds::for_shape_with_blur(w, h, blur)?;
        peak = peak.max(rgb.gpu_peak_bytes).max(ssim.gpu_peak_bytes);
        if scale + 1 < levels {
            let (dw, dh) = next_dims(w, h);
            if dw == 0 || dh == 0 {
                return Err(err(ErrorCode::ValueOutOfRange, "pyramid next dims invalid"));
            }
            let dn = u64::from(dw) * u64::from(dh);
            let in_rgb = n
                .checked_mul(12)
                .and_then(|v| {
                    if has_mask {
                        v.checked_add(n * 4)
                    } else {
                        Some(v)
                    }
                })
                .ok_or_else(|| err(ErrorCode::AllocationFailed, "downsample input overflow"))?;
            let out_rgb = dn
                .checked_mul(12)
                .ok_or_else(|| err(ErrorCode::AllocationFailed, "downsample output overflow"))?;
            // Uniform/input uploads and output readback each retain staging.
            let pass = 128u64
                .checked_add(2 * in_rgb)
                .and_then(|v| v.checked_add(2 * out_rgb))
                .ok_or_else(|| err(ErrorCode::AllocationFailed, "downsample pass overflow"))?;
            peak = peak.max(pass);
            if has_mask {
                let mask_pass = 128u64
                    .checked_add(n * 8)
                    .and_then(|v| v.checked_add(dn * 8))
                    .ok_or_else(|| err(ErrorCode::AllocationFailed, "mask pass overflow"))?;
                peak = peak.max(mask_pass);
            }
            w = dw;
            h = dh;
        }
    }
    let n0 = u64::from(width) * u64::from(height);
    // Seeded output owns both its upload staging and readback staging.
    let up = 128u64
        .checked_add(n0 * 24)
        .and_then(|v| v.checked_add(n0 * 36))
        .ok_or_else(|| err(ErrorCode::AllocationFailed, "upsample peak overflow"))?;
    let zero = 128u64
        .checked_add(n0 * 8)
        .and_then(|v| v.checked_add(n0 * 36))
        .ok_or_else(|| err(ErrorCode::AllocationFailed, "zero_masked peak overflow"))?;
    Ok(peak.max(up).max(zero))
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub fn native_multiscale_loss_cpu(
    width: u32,
    height: u32,
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    weights: NativeDefaultLossWeights,
    budget_host: u64,
    budget_gpu: u64,
    cancel: &CancelToken,
) -> Result<crate::NativeDefaultLossOutput, DomainError> {
    native_multiscale_loss_cpu_with_alpha(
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
pub(crate) fn native_multiscale_loss_cpu_with_alpha(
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
) -> Result<crate::NativeDefaultLossOutput, DomainError> {
    cancel.check()?;
    weights.validate_for_shape(width, height)?;
    validate_multiscale_images(width, height, render, target, mask, cancel)?;
    let levels = effective_loss_scales(
        weights.num_loss_scales,
        weights.loss_scale_min_pixels,
        width,
        height,
    );
    let blur = weights.blur_tolerance > 0.0;
    let nms = weights.raw_score.nms_falloff.is_some();
    let full_score = weights.raw_score.densify_mode.base() == NativeDensifyLossMapMode::LossFull;
    let peak = with_alpha_peak(
        multiscale_host_peak_bytes(width, height, levels, mask.is_some(), blur, nms)?,
        width,
        height,
        alpha.is_some(),
        full_score,
    )?;
    if peak > budget_host {
        return Err(err(
            ErrorCode::AllocationFailed,
            "multiscale host peak exceeds budget",
        ));
    }
    let _ = budget_gpu; // CPU path does not dispatch; retained for ABI parity.
    let pyramid = build_pyramid(width, height, render, target, mask, levels, cancel)?;
    let mut live_pyramid = 0u64;
    for level in &pyramid {
        let n = u64::from(level.width) * u64::from(level.height);
        live_pyramid = live_pyramid
            .saturating_add(n * 24)
            .saturating_add(if level.mask.is_some() { n } else { 0 });
    }
    let mut host_left = budget_host.saturating_sub(live_pyramid);
    let mut per = reserved(levels as usize)?;
    for (scale, level) in pyramid.iter().enumerate() {
        cancel.check()?;
        let out = run_level_cpu(level, weights, scale as i32, host_left, budget_gpu, cancel)?;
        host_left = host_left
            .saturating_sub(out.0.retained_host_bytes)
            .saturating_sub(out.1.as_ref().map_or(0, |s| s.retained_host_bytes));
        per.push(out);
    }
    let alpha = alpha
        .map(|alpha| {
            fold_alpha_pyramid(
                alpha,
                &pyramid,
                weights.saturation_threshold,
                full_score,
                cancel,
            )
        })
        .transpose()?;
    let folded = fold_multiscale_with(
        width,
        height,
        levels,
        &per,
        mask,
        weights,
        alpha.as_ref(),
        UpsampleBackend::Cpu,
        cancel,
    )?;
    drop(per);
    let has_full_score = full_score && alpha.is_some();
    drop(alpha);
    finish_multiscale_loss(
        folded,
        &pyramid,
        has_full_score,
        budget_host.saturating_sub(live_pyramid),
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub fn native_multiscale_loss_gpu(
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
) -> Result<crate::NativeDefaultLossOutput, DomainError> {
    native_multiscale_loss_gpu_with_alpha(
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
pub(crate) fn native_multiscale_loss_gpu_with_alpha(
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
) -> Result<crate::NativeDefaultLossOutput, DomainError> {
    cancel.check()?;
    weights.validate_for_shape(width, height)?;
    // Full-graph preflight: finite inputs + host/GPU peaks before any pyramid
    // allocation/dispatch (including down/up/finalmask).
    validate_multiscale_images(width, height, render, target, mask, cancel)?;
    let levels = effective_loss_scales(
        weights.num_loss_scales,
        weights.loss_scale_min_pixels,
        width,
        height,
    );
    let blur = weights.blur_tolerance > 0.0;
    let nms = weights.raw_score.nms_falloff.is_some();
    let full_score = weights.raw_score.densify_mode.base() == NativeDensifyLossMapMode::LossFull;
    let host_peak = with_alpha_peak(
        multiscale_host_peak_bytes(width, height, levels, mask.is_some(), blur, nms)?,
        width,
        height,
        alpha.is_some(),
        full_score,
    )?;
    if host_peak > budget_host {
        return Err(err(
            ErrorCode::AllocationFailed,
            "multiscale host peak exceeds budget",
        ));
    }
    let gpu_peak = multiscale_gpu_peak_bytes(width, height, levels, mask.is_some(), blur)?;
    ctx.poll_host_lost();
    let pending = ctx.pending_resource_counts();
    if pending.commands != 0
        || pending.buffers != 0
        || pending.textures != 0
        || pending.stagings != 0
    {
        return Err(err(
            ErrorCode::InvalidArgument,
            "multiscale GPU requires empty unsubmitted queue",
        ));
    }
    // Preserve typed device/context failure (do not remap to AllocationFailed).
    ctx.device_handle()?;
    let account = ctx.resource_accounting();
    let needed = account
        .active_bytes()
        .checked_add(gpu_peak)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "multiscale GPU budget overflow",
            )
        })?;
    if needed > budget_gpu || account.budget_limit.is_some_and(|v| needed > v) {
        return Err(err(
            ErrorCode::AllocationFailed,
            "multiscale GPU peak exceeds budget before pyramid",
        ));
    }
    let pyramid = build_pyramid_gpu(ctx, width, height, render, target, mask, levels, cancel)?;
    // Deduct full live pyramid (all levels render/GT/mask), not only base N*24.
    let mut live_pyramid = 0u64;
    for level in &pyramid {
        let n = u64::from(level.width) * u64::from(level.height);
        live_pyramid = live_pyramid
            .saturating_add(n * 24)
            .saturating_add(if level.mask.is_some() { n } else { 0 });
    }
    let mut host_left = budget_host.saturating_sub(live_pyramid);
    let mut per = reserved(levels as usize)?;
    for (scale, level) in pyramid.iter().enumerate() {
        cancel.check()?;
        // Re-check GPU headroom including any retained timeout resources.
        let account = ctx.resource_accounting();
        let level_need = account
            .active_bytes()
            .checked_add(gpu_peak)
            .ok_or_else(|| err(ErrorCode::AllocationFailed, "level GPU budget overflow"))?;
        if level_need > budget_gpu || account.budget_limit.is_some_and(|v| level_need > v) {
            return Err(err(
                ErrorCode::AllocationFailed,
                "multiscale GPU peak exceeds budget at level",
            ));
        }
        let out = run_level_gpu(
            ctx,
            level,
            weights,
            scale as i32,
            host_left,
            budget_gpu,
            cancel,
        )?;
        host_left = host_left
            .saturating_sub(out.0.retained_host_bytes)
            .saturating_sub(out.1.as_ref().map_or(0, |s| s.retained_host_bytes));
        per.push(out);
    }
    let alpha = alpha
        .map(|alpha| {
            fold_alpha_pyramid(
                alpha,
                &pyramid,
                weights.saturation_threshold,
                full_score,
                cancel,
            )
        })
        .transpose()?;
    let folded = fold_multiscale_with(
        width,
        height,
        levels,
        &per,
        mask,
        weights,
        alpha.as_ref(),
        UpsampleBackend::Gpu(ctx),
        cancel,
    )?;
    drop(per);
    let has_full_score = full_score && alpha.is_some();
    drop(alpha);
    finish_multiscale_loss(
        folded,
        &pyramid,
        has_full_score,
        budget_host.saturating_sub(live_pyramid),
        cancel,
    )
}

pub(crate) fn with_alpha_peak(
    peak: u64,
    width: u32,
    height: u32,
    with_alpha: bool,
    with_full_score: bool,
) -> Result<u64, DomainError> {
    if !with_alpha {
        return Ok(peak);
    }
    peak.checked_add(alpha_pyramid_scratch_bytes(width, height, with_full_score)?)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "multiscale alpha host peak overflow",
            )
        })
}

fn finish_multiscale_loss(
    mut folded: crate::NativeDefaultLossOutput,
    pyramid: &[PyramidLevel],
    has_full_score: bool,
    budget_host: u64,
    cancel: &CancelToken,
) -> Result<crate::NativeDefaultLossOutput, DomainError> {
    if folded.raw_score.densify_mode.is_edge() {
        folded.raw_score_map = Some(fold_edge_scores(
            folded.raw_score,
            pyramid,
            budget_host.saturating_sub(folded.retained_host_bytes),
            cancel,
        )?);
    }
    finalize_multiscale_score(folded, has_full_score, cancel)
}

fn merge_alpha_score(
    score: &mut [f32],
    alpha: &[f32],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    if score.len() != alpha.len() {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "alpha score shape mismatch",
        ));
    }
    for (index, (score, alpha)) in score.iter_mut().zip(alpha).enumerate() {
        if index.is_multiple_of(1024) {
            cancel.check()?;
        }
        *score += alpha;
        if !score.is_finite() {
            return Err(err(ErrorCode::ValueOutOfRange, "nonfinite alpha score"));
        }
    }
    Ok(())
}

fn fold_edge_scores(
    identity: ResolvedRawScoreMap,
    pyramid: &[PyramidLevel],
    budget_host: u64,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    let fine = &pyramid[0];
    let produce = |level: &PyramidLevel, budget| {
        identity.edge_map(
            (level.width, level.height),
            &level.render,
            &level.target,
            level.mask.as_deref(),
            budget,
            cancel,
        )
    };
    let mut map = produce(fine, budget_host)?;
    let coarse_budget = budget_host.saturating_sub(map.capacity() as u64 * 4);
    let weight = 1.0 / pyramid.len() as f32;
    for (scale, level) in pyramid.iter().enumerate().skip(1) {
        let coarse = produce(level, coarse_budget)?;
        upsample_accumulate(
            &mut map,
            fine.width,
            fine.height,
            1,
            &coarse,
            level.width,
            level.height,
            1 << scale,
            if scale == 1 { weight } else { 1.0 },
            weight,
            cancel,
        )?;
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NativeRgbLossWeights;
    use crate::native_default_loss::{native_default_loss_cpu, native_default_loss_host_peak};
    use crate::native_loss_weights::NativeDefaultLossWeights;
    use spirula_core::{CancelToken, TrainConfig};

    #[test]
    fn full_score_includes_raw_alpha_before_each_nms_pass() {
        let target = [[0.25; 3]; 12];
        let render = [[0.5; 3]; 12];
        let mask = [true, true, false, false, false, false].repeat(2);
        let transmittances = [0.875, 0.125, 0.5, 0.125, 0.75, 0.875];
        let pixels = transmittances
            .repeat(2)
            .into_iter()
            .map(|transmittance| spirula_render::CompositePixel {
                transmittance,
                ..Default::default()
            })
            .collect::<Vec<_>>();
        let cancel = CancelToken::new();
        let mut config = TrainConfig {
            densify_loss_map_mode: "loss_full_nms".into(),
            densify_nms_falloff: 0.25,
            ssim_lambda: 0.0,
            loss_scale_min_pixels: 0,
            apply_loss_for_mask: Some(true),
            alpha_loss_weight: 1.0,
            alpha_loss_weight_under: 1.0,
            ..Default::default()
        };
        let alpha = AlphaPyramidInput {
            pixels: &pixels,
            weights: crate::native_alpha_loss::AlphaLossWeights::for_step(&config, 0, true),
        };
        let fine_alpha: Vec<_> = transmittances
            .repeat(2)
            .into_iter()
            .zip(&mask)
            .map(|(ts, &is_foreground)| -((if is_foreground { 1.0 - ts } else { ts }) as f32).ln())
            .collect();
        let coarse_alpha = [-0.5_f32.ln(), -0.3125_f32.ln(), -0.8125_f32.ln()];
        for levels in [1, 2] {
            config.num_loss_scales = levels - 1;
            let weights = crate::resolve_native_default_loss_weights(&config).unwrap();
            let run = |alpha| {
                crate::native_default_loss::native_default_loss_cpu_with_alpha(
                    6,
                    2,
                    &render,
                    &target,
                    Some(&mask),
                    weights,
                    alpha,
                    u64::MAX,
                    u64::MAX,
                    &cancel,
                )
                .unwrap()
            };
            let original = run(None);
            let scored = run(Some(alpha));
            assert_eq!(scored.loss_map, original.loss_map);
            assert_ne!(scored.raw_score_map, original.raw_score_map);
            assert!(scored.value > original.value);

            let mut fine = fine_alpha.clone();
            for (score, &foreground) in fine.iter_mut().zip(&mask) {
                *score += if foreground { 0.25 } else { 0.0 };
            }
            suppress_score_map(&mut fine, 6, 2, 0.25, &cancel).unwrap();
            if levels == 2 {
                let mut coarse = coarse_alpha;
                coarse[0] += 0.25;
                suppress_score_map(&mut coarse, 3, 1, 0.25, &cancel).unwrap();
                for (index, score) in fine.iter_mut().enumerate() {
                    *score = 0.5 * *score + 0.5 * coarse[index % 6 / 2];
                }
            }
            assert_eq!(scored.raw_score_map.unwrap(), fine);
        }
    }

    #[test]
    fn edge_score_multiscale_folds_each_pyramid_map_with_alpha_supervision_active() {
        use crate::native_alpha_loss::AlphaLossWeights;
        use spirula_render::CompositePixel;

        let (width, height) = (21, 3);
        let target: [[f32; 3]; 63] =
            std::array::from_fn(|index| [if index % 21 == 8 { 0.6 } else { 0.2 }; 3]);
        let render: [[f32; 3]; 63] =
            std::array::from_fn(|index| [0.3 + 0.05 * (index % 21 % 6) as f32; 3]);
        let keep: [bool; 63] = std::array::from_fn(|index| index % 21 != 20);
        let pixels = [CompositePixel {
            alpha: 0.5,
            transmittance: 0.5,
            ..Default::default()
        }; 63];
        let cancel = CancelToken::new();
        let mut config = TrainConfig {
            densify_loss_map_mode: "none".into(),
            perceptual_loss: "ssim".into(),
            num_loss_scales: 1,
            loss_scale_min_pixels: 0,
            apply_loss_for_mask: Some(true),
            alpha_loss_weight: 0.5,
            ..Default::default()
        };
        let alpha = AlphaLossWeights::for_step(&config, 1, true);
        assert!(alpha.active());
        let run = |weights, budget| {
            native_multiscale_loss_cpu_with_alpha(
                width,
                height,
                &render,
                &target,
                Some(&keep),
                weights,
                Some(AlphaPyramidInput {
                    pixels: &pixels,
                    weights: alpha,
                }),
                budget,
                u64::MAX,
                &cancel,
            )
        };
        let base = crate::resolve_native_default_loss_weights(&config).unwrap();
        let unconditioned = run(base, u64::MAX).unwrap();
        let pyramid =
            build_pyramid(width, height, &render, &target, Some(&keep), 2, &cancel).unwrap();
        let peak = with_alpha_peak(
            multiscale_host_peak_bytes(width, height, 2, true, false, false).unwrap(),
            width,
            height,
            true,
            false,
        )
        .unwrap();
        for mode in ["edge_aware", "robust_edge_aware"] {
            config.densify_loss_map_mode = mode.into();
            let weights = crate::resolve_native_default_loss_weights(&config).unwrap();
            assert_eq!(
                run(weights, peak - 1).unwrap_err().code(),
                ErrorCode::AllocationFailed
            );
            let result = run(weights, peak).unwrap();
            assert_eq!(result.value, unconditioned.value);
            assert_eq!(result.gradients, unconditioned.gradients);
            assert_eq!(result.loss_map, unconditioned.loss_map);
            let raw = result.raw_score_map.unwrap();
            let [fine, coarse] = std::array::from_fn(|scale| {
                let level = &pyramid[scale];
                weights
                    .raw_score
                    .edge_map(
                        (level.width, level.height),
                        &level.render,
                        &level.target,
                        level.mask.as_deref(),
                        peak,
                        &cancel,
                    )
                    .unwrap()
            });
            let mut observed_coarse = false;
            for (index, (&value, &local)) in raw.iter().zip(&fine).enumerate() {
                let (col, row) = (index % 21 / 2, index / 21 / 2);
                let expected = if col < 10 && row < 1 {
                    observed_coarse |= coarse[col] > 0.0;
                    0.5 * local + 0.5 * coarse[col]
                } else {
                    0.5 * local
                };
                assert_eq!(value, expected);
            }
            assert!(observed_coarse);
        }
    }

    #[test]
    fn nms_multiscale_suppresses_each_level_before_the_score_fold() {
        let render =
            [1.0, 2.0, 4.0, 1.0, 3.0, 3.0, 1.0, 2.0, 4.0, 1.0, 3.0, 3.0].map(|x| [x / 8.0; 3]);
        let target = [[0.0; 3]; 12];
        let cancel = CancelToken::new();
        let pyramid = build_pyramid(6, 2, &render, &target, None, 2, &cancel).unwrap();
        let run = |weights, host| {
            native_default_loss_cpu(
                6,
                2,
                &render,
                &target,
                None,
                weights,
                host,
                u64::MAX,
                &cancel,
            )
        };
        for mode in ["loss_full", "ssim_full", "ssim_cs", "ssim_structure"] {
            let mut config = TrainConfig {
                densify_loss_map_mode: mode.into(),
                perceptual_loss: "ssim".into(),
                ssim_lambda: 0.0,
                num_loss_scales: 1,
                loss_scale_min_pixels: 0,
                ..Default::default()
            };
            let base = crate::resolve_native_default_loss_weights(&config).unwrap();
            let legacy = run(base, u64::MAX).unwrap();
            config.densify_loss_map_mode = format!("{mode}_nms");
            let nms = crate::resolve_native_default_loss_weights(&config).unwrap();
            let peak = native_default_loss_host_peak(6, 2, nms).unwrap();
            assert_eq!(
                peak,
                native_default_loss_host_peak(6, 2, base).unwrap() + 15
            );
            assert_eq!(
                run(nms, peak - 1).unwrap_err().code(),
                ErrorCode::AllocationFailed
            );
            let result = run(nms, peak).unwrap();
            assert_eq!(result.value, legacy.value);
            assert_eq!(result.loss_map, legacy.loss_map);
            assert_eq!(result.gradients, legacy.gradients);
            let [fine, coarse] = std::array::from_fn(|scale| {
                let level = &pyramid[scale];
                native_default_loss_cpu(
                    level.width,
                    level.height,
                    &level.render,
                    &level.target,
                    None,
                    NativeDefaultLossWeights {
                        num_loss_scales: 1,
                        ..nms
                    },
                    u64::MAX,
                    u64::MAX,
                    &cancel,
                )
                .unwrap()
                .raw_score_map
                .unwrap()
            });
            let expected: Vec<_> = fine
                .iter()
                .enumerate()
                .map(|(index, value)| 0.5 * value + 0.5 * coarse[(index % 6) / 2])
                .collect();
            assert_eq!(result.raw_score_map.as_deref(), Some(expected.as_slice()));
            if mode == "loss_full" {
                let mut after_fold = legacy.raw_score_map.unwrap();
                suppress_score_map(&mut after_fold, 6, 2, 0.5, &cancel).unwrap();
                assert_eq!(expected[3], 0.09375);
                assert_ne!(expected[3], after_fold[3]);
            }
        }
    }

    fn l2_weights(levels: i32) -> NativeDefaultLossWeights {
        NativeDefaultLossWeights {
            rgb: NativeRgbLossWeights {
                rgb_l1: 0.0,
                rgb_l2: 1.0,
                y_l1: 0.0,
                y_l2: 0.0,
                u_l2: 0.0,
                v_l2: 0.0,
            },
            ssim_lambda: 0.0,
            saturation_threshold: -1.0,
            blur_tolerance: 0.0,
            num_loss_scales: levels,
            loss_scale_min_pixels: 0,
            perceptual_blur_tolerant: false,
            raw_score: crate::resolve_raw_score_map(&TrainConfig {
                densify_loss_map_mode: "loss_full".into(),
                perceptual_loss: "ssim".into(),
                ssim_lambda: 0.0,
                ..Default::default()
            })
            .unwrap(),
        }
    }

    #[test]
    fn declared_whole_graph_bounds_admit_execution_and_reject_one_byte_less() {
        use spirula_gpu::CapabilityRequest;
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{e:?}"
                );
                return;
            }
        };
        let render = [[0.15, 0.3, 0.5]; 35];
        let target = [[0.7, 0.1, 0.2]; 35];
        let mask = [true; 35];
        let cancel = CancelToken::new();
        for blur in [false, true] {
            let mut weights = crate::resolve_native_default_loss_weights(&TrainConfig {
                num_loss_scales: 3,
                loss_scale_min_pixels: 0,
                ..Default::default()
            })
            .unwrap();
            if !blur {
                weights.blur_tolerance = 0.0;
            }
            let host = multiscale_host_peak_bytes(7, 5, 4, true, blur, false).unwrap();
            let gpu = multiscale_gpu_peak_bytes(7, 5, 4, true, blur).unwrap();
            let before = ctx.resource_accounting().allocated_bytes;
            for (h, g) in [(host - 1, gpu), (host, gpu - 1)] {
                let e = native_multiscale_loss_gpu(
                    &mut ctx,
                    7,
                    5,
                    &render,
                    &target,
                    Some(&mask),
                    weights,
                    h,
                    g,
                    &cancel,
                )
                .unwrap_err();
                assert_eq!(e.code(), ErrorCode::AllocationFailed);
                assert_eq!(ctx.resource_accounting().allocated_bytes, before);
            }
            let cpu = native_multiscale_loss_cpu(
                7,
                5,
                &render,
                &target,
                Some(&mask),
                weights,
                host,
                gpu,
                &cancel,
            )
            .unwrap();
            let out = native_multiscale_loss_gpu(
                &mut ctx,
                7,
                5,
                &render,
                &target,
                Some(&mask),
                weights,
                host,
                gpu,
                &cancel,
            )
            .unwrap();
            assert!((cpu.value - out.value).abs() < 2e-5);
            assert!(out.retained_host_bytes <= host);
            assert!(ctx.resource_accounting().peak_bytes <= gpu);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }

    #[test]
    fn all_masked_multiscale_final_grads_finite_zero() {
        let w = 2u32;
        let h = 2u32;
        let render = [[0.1, 0.2, 0.3]; 4];
        let target = [[0.4, 0.5, 0.6]; 4];
        let mask = [false; 4];
        let cancel = CancelToken::new();
        let out = native_multiscale_loss_cpu(
            w,
            h,
            &render,
            &target,
            Some(&mask),
            l2_weights(2),
            64 << 20,
            64 << 20,
            &cancel,
        )
        .expect("all-masked levels=2 must publish after zero_masked");
        assert!(
            out.gradients
                .iter()
                .all(|g| g.rgb.iter().all(|v| *v == 0.0 && v.is_finite()))
        );
        assert!(out.loss_map.iter().all(|v| v.is_finite()));
        assert!(out.rgb_value.abs() < 1e-12);
    }

    #[test]
    fn all_masked_single_scale_public_path_rejects() {
        // levels==1 goes through public default/RGB strict finish, not multiscale.
        use crate::native_default_loss::native_default_loss_cpu;
        let render = [[0.1, 0.2, 0.3]; 4];
        let target = [[0.4, 0.5, 0.6]; 4];
        let mask = [false; 4];
        let err = native_default_loss_cpu(
            2,
            2,
            &render,
            &target,
            Some(&mask),
            l2_weights(1),
            64 << 20,
            64 << 20,
            &CancelToken::new(),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn all_masked_default_composition_multiscale_finite() {
        use crate::resolve_native_default_loss_weights;
        use spirula_core::TrainConfig;
        let w = resolve_native_default_loss_weights(&TrainConfig {
            num_loss_scales: 1,
            loss_scale_min_pixels: 0,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(w.num_loss_scales, 2);
        assert!((w.ssim_lambda - 0.2).abs() < 1e-6);
        let render = [[0.1f32, 0.2, 0.3]; 4];
        let target = [[0.4f32, 0.5, 0.6]; 4];
        let mask = [false; 4];
        let out = native_multiscale_loss_cpu(
            2,
            2,
            &render,
            &target,
            Some(&mask),
            w,
            64 << 20,
            64 << 20,
            &CancelToken::new(),
        )
        .expect("default all-masked levels=2");
        assert!(
            out.gradients
                .iter()
                .all(|g| g.rgb.iter().all(|v| v.is_finite() && *v == 0.0))
        );
        assert!(out.loss_map.iter().all(|v| v.is_finite()));
    }
}
