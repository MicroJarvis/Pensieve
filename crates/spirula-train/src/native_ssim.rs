//! One-scale f32 SSIM. Plain path when `blur_tolerance==0`; blur-tolerant path
//! (original `ssim_bt_*`, `kSsimBlurTolerance`) when `blur_tolerance>0`.
//! Map mode selects raw score write only; training VJP stays full LCS.
//! Not SCIELAB/FLIP / TrainConfig admission by itself.
use crate::native_score_map::{SsimLossMapMode, select_ssim_map_lm};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use spirula_render::PixelGradient;

pub(crate) const SHADER: &str = include_str!("../shaders/native-ssim.wgsl");
pub(crate) const BT_SHADER: &str = include_str!("../shaders/native-ssim-bt.wgsl");
pub(crate) const HALO: i32 = 5;
/// Exact native `kGauss` bit patterns from fused_ssim.slang / FusedSSIM.cu.
pub(crate) const GAUSS: [f32; 6] = [
    f32::from_bits(0x3a86cab6),
    f32::from_bits(0x3bf8ff01),
    f32::from_bits(0x3d13758c),
    f32::from_bits(0x3ddff87f),
    f32::from_bits(0x3e5a1e1f),
    f32::from_bits(0x3e8832b0),
];
pub(crate) const C1: f32 = 0.01 * 0.01;
pub(crate) const C2: f32 = 0.03 * 0.03;
pub(crate) const GAUSS_SUM: f32 = 0.9999999;
/// Per-pixel scratch for one channel's three derivative maps (N arrays reused).
pub(crate) const SCRATCH_F32_PER_PIXEL: u64 = 3;
/// GPU moments→gather scratch words/pixel (ssim/map/valid/kept, 9 derivs, p1/p2).
pub(crate) const GPU_SCRATCH_F32_PER_PIXEL: u64 = 20;
/// BT moments scratch: plain 20 + 9 blur-branch derivs + pad → 32 words/pixel.
pub(crate) const GPU_BT_SCRATCH_F32_PER_PIXEL: u64 = 32;

pub(crate) fn error(message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, message)
        .expect("ssim error")
        .with_context(ContextKey::Field, "native_ssim")
        .expect("field")
}

/// Full-LCS SSIM. `blur_tolerance==0` is the plain path; `>0` is blur-tolerant
/// (soft-max of unblurred and masked-blurred render vs sharp target).
/// `map_mode` selects the raw score write (`fused_ssim.slang`); training VJP
/// always uses full LCS. SCIELAB/FLIP stay unsupported.
#[derive(Clone, Copy)]
pub struct NativeSsimInput<'a> {
    pub width: u32,
    pub height: u32,
    pub render: &'a [[f32; 3]],
    pub target: &'a [[f32; 3]],
    pub mask: Option<&'a [bool]>,
    /// Non-negative weight on the training objective `(1 - mean_ssim)`.
    /// Gradients use the native `dL_dmap = -loss_weight` convention.
    pub loss_weight: f32,
    /// Weight on the raw map `map_weight * (1 - per-pixel map_lm)`.
    pub map_weight: f32,
    /// Positive enables strict all-channel highlight rejection on BOTH images.
    pub saturation_threshold: f32,
    /// `0` = plain SSIM. `>0` = blur-tolerant (radius `min(6, ceil(3*tol))`).
    pub blur_tolerance: f32,
    /// Kernel map selection (`SsimLossMapMode`). `Full` preserves prior fixtures.
    pub map_mode: SsimLossMapMode,
}

#[derive(Clone, Copy, Debug)]
pub struct NativeSsimBudget {
    pub max_pixels: u64,
    pub max_host_bytes: u64,
    pub max_gpu_bytes: u64,
}
impl Default for NativeSsimBudget {
    fn default() -> Self {
        Self {
            max_pixels: 1 << 24,
            max_host_bytes: 512 << 20,
            max_gpu_bytes: 512 << 20,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NativeSsimBounds {
    pub host_peak_bytes: u64,
    pub gpu_peak_bytes: u64,
    pub retained_host_bytes: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    /// CPU one-channel derivative scratch (`3 * N * 4`).
    pub cpu_scratch_bytes: u64,
    /// GPU moments/gather scratch (`20 * N * 4`).
    pub gpu_scratch_bytes: u64,
}
impl NativeSsimBounds {
    /// Allocation-free bounds for owned payloads, scratch and tracked buffers.
    pub fn for_shape(width: u32, height: u32) -> Result<Self, DomainError> {
        Self::for_shape_with_blur(width, height, false)
    }

    /// When `blur_tolerant`, include masked blur / norm / adjoint / dual-deriv
    /// scratch on top of the plain moments→gather peaks.
    pub fn for_shape_with_blur(
        width: u32,
        height: u32,
        blur_tolerant: bool,
    ) -> Result<Self, DomainError> {
        let n = u64::from(width) * u64::from(height);
        // Moments/gather scratch words/pixel; BT GPU workspace uses 32.
        let gpu_words = if blur_tolerant {
            GPU_BT_SCRATCH_F32_PER_PIXEL
        } else {
            GPU_SCRATCH_F32_PER_PIXEL
        };
        if width == 0 || height == 0 || n > u64::from((u32::MAX - 16) / (gpu_words as u32)) {
            return Err(error("invalid native SSIM dimensions/addressing"));
        }
        let pixel_words = if blur_tolerant { 12u64 } else { 8u64 };
        // Plain packs a 64-byte header into storage; BT carries coefficients in
        // the 64-byte uniform and storage is pure per-pixel workspace.
        let header = if blur_tolerant { 0u64 } else { 64u64 };
        let input_bytes = header
            .checked_add(
                (pixel_words * 4)
                    .checked_mul(n)
                    .ok_or_else(|| error("ssim input overflow"))?,
            )
            .ok_or_else(|| error("ssim input overflow"))?;
        // 7×f32/pixel: mean_ssim, mode_map, valid, grad[3], full_lcs_map
        let output_bytes = 28u64
            .checked_mul(n)
            .ok_or_else(|| error("ssim output overflow"))?;
        // Plain: 3 deriv maps. BT peak: blurred(3)+norm(1)+hor(4)+6 derivs+g_blur(3)+adj(3).
        let cpu_scratch_f32 = if blur_tolerant {
            3u64 + 1 + 4 + 6 + 3 + 3
        } else {
            SCRATCH_F32_PER_PIXEL
        };
        let cpu_scratch_bytes = cpu_scratch_f32
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| error("native SSIM CPU scratch overflow"))?;
        let gpu_scratch_bytes = gpu_words
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| error("native SSIM GPU scratch overflow"))?;
        // BT also keeps a separable hor buffer and blur/g_blur ping-pong on GPU.
        let gpu_aux_bytes = if blur_tolerant {
            (16u64 + 16 + 16)
                .checked_mul(n)
                .ok_or_else(|| error("ssim bt aux overflow"))?
        } else {
            0
        };
        // grads + mode map + full LCS map
        let retained_host_bytes = n
            .checked_mul(size_of::<PixelGradient>() as u64 + 8)
            .and_then(|v| v.checked_add(512))
            .ok_or_else(|| error("native SSIM retained overflow"))?;
        let shader_bytes = if blur_tolerant {
            SHADER.len() as u64 + BT_SHADER.len() as u64
        } else {
            SHADER.len() as u64
        };
        // Host peak: max(GPU packing/readback, CPU scratch + transient owned
        // gradient) then retained + fixed/shader padding once. GPU scratch +
        // BT aux live in device accounting (`gpu_peak_bytes`).
        let gpu_workspace = input_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(output_bytes.checked_mul(2)?))
            .ok_or_else(|| error("native SSIM GPU workspace overflow"))?;
        let cpu_workspace = cpu_scratch_bytes
            .checked_add(
                n.checked_mul(size_of::<PixelGradient>() as u64)
                    .ok_or_else(|| error("native SSIM CPU workspace overflow"))?,
            )
            .ok_or_else(|| error("native SSIM CPU workspace overflow"))?;
        let host_peak_bytes = gpu_workspace
            .max(cpu_workspace)
            .checked_add(retained_host_bytes)
            .and_then(|v| v.checked_add(16384))
            .and_then(|v| v.checked_add(2 * shader_bytes))
            .ok_or_else(|| error("native SSIM host peak overflow"))?;
        let gpu_peak_bytes = input_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(output_bytes.checked_mul(2)?))
            .and_then(|v| v.checked_add(gpu_scratch_bytes.checked_mul(2)?))
            .and_then(|v| v.checked_add(gpu_aux_bytes.checked_mul(2)?))
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(|| error("native SSIM GPU peak overflow"))?;
        Ok(Self {
            host_peak_bytes,
            gpu_peak_bytes,
            retained_host_bytes,
            input_bytes,
            output_bytes,
            cpu_scratch_bytes,
            gpu_scratch_bytes,
        })
    }

    /// Host peak when cotangent RGB accumulates into a caller-owned `PixelGradient`
    /// map (default RGB+SSIM composition). Drops one full gradient vector from
    /// retained; mode/LCS maps and packing scratch stay charged.
    pub fn host_peak_bytes_with_external_gradients(
        &self,
        pixel_count: u64,
    ) -> Result<u64, DomainError> {
        let pg = pixel_count
            .checked_mul(size_of::<PixelGradient>() as u64)
            .ok_or_else(|| error("ssim external gradient byte overflow"))?;
        self.host_peak_bytes
            .checked_sub(pg)
            .ok_or_else(|| error("ssim host peak smaller than external gradient payload"))
    }
}

#[derive(Debug)]
pub struct NativeSsimOutput {
    /// `loss_weight * (1 - mean_ssim)`.
    pub value: f64,
    /// Channel-and-pixel mean SSIM (masked centres contribute 1).
    pub mean_ssim: f64,
    pub active_pixels: u64,
    pub gradients: Vec<PixelGradient>,
    /// Mode-selected raw map: `map_weight * (1 - map_lm)`; masked centres use lm=1.
    pub loss_map: Vec<f32>,
    /// Always full-LCS map at the same `map_weight` (diagnostic LossFull SSIM term).
    pub full_lcs_map: Vec<f32>,
    pub retained_host_bytes: u64,
    pub bounds: NativeSsimBounds,
}

pub(crate) fn validate(
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    cancel: &CancelToken,
) -> Result<NativeSsimBounds, DomainError> {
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
            return Err(error("native SSIM colors must be finite"));
        }
    }
    Ok(bounds)
}

pub(crate) fn validate_shape(
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    (render_len, target_len): (usize, usize),
    cancel: &CancelToken,
) -> Result<NativeSsimBounds, DomainError> {
    cancel.check()?;
    let bounds = NativeSsimBounds::for_shape_with_blur(
        input.width,
        input.height,
        input.blur_tolerance > 0.0,
    )?;
    let n = u64::from(input.width) * u64::from(input.height);
    if n > budget.max_pixels || bounds.host_peak_bytes > budget.max_host_bytes {
        return Err(error("native SSIM exceeds pixel/host budget"));
    }
    if render_len as u64 != n
        || target_len as u64 != n
        || input.mask.is_some_and(|m| m.len() as u64 != n)
        || !input.loss_weight.is_finite()
        || input.loss_weight < 0.
        || !input.map_weight.is_finite()
        || input.map_weight < 0.
        || !input.saturation_threshold.is_finite()
        || !input.blur_tolerance.is_finite()
        || input.blur_tolerance < 0.0
    {
        return Err(error("native SSIM shape/options invalid"));
    }
    Ok(bounds)
}

type SsimArrays = (Vec<PixelGradient>, Vec<f32>, Vec<f32>);

pub(crate) fn allocate(n: usize) -> Result<SsimArrays, DomainError> {
    let mut grads = Vec::new();
    let mut map = Vec::new();
    let mut full = Vec::new();
    grads
        .try_reserve_exact(n)
        .map_err(|_| error("ssim gradient allocation failed"))?;
    map.try_reserve_exact(n)
        .map_err(|_| error("ssim map allocation failed"))?;
    full.try_reserve_exact(n)
        .map_err(|_| error("ssim full map allocation failed"))?;
    Ok((grads, map, full))
}

fn alloc_scratch(n: usize, bytes: u64) -> Result<[Vec<f32>; 3], DomainError> {
    if (n as u64).saturating_mul(12) > bytes {
        return Err(error("native SSIM CPU scratch exceeds bound"));
    }
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    for v in &mut out {
        v.try_reserve_exact(n)
            .map_err(|_| error("ssim derivative scratch allocation failed"))?;
        v.resize(n, 0.);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish(
    grads: Vec<PixelGradient>,
    map: Vec<f32>,
    full_lcs_map: Vec<f32>,
    mean_ssim: f64,
    active: u64,
    loss_weight: f32,
    bounds: NativeSsimBounds,
    cancel: &CancelToken,
) -> Result<NativeSsimOutput, DomainError> {
    cancel.check()?;
    // Isolated fused SSIM keeps finite adjoints for exact/black/all-mask and
    // near-match SSIM≈1. Only actual nonfinite values refuse publication.
    // Full multi-scale RGB+SSIM composition NaNs remain a separate RGB-zero-MSE
    // boundary, not an SSIM primitive failure.
    if !mean_ssim.is_finite() {
        return Err(error(
            "native SSIM produced nonfinite outputs; refusing publication",
        ));
    }
    if full_lcs_map.len() != map.len() {
        return Err(error("ssim mode/full map length mismatch"));
    }
    for (i, ((g, m), f)) in grads.iter().zip(&map).zip(&full_lcs_map).enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        if g.rgb.iter().any(|v| !v.is_finite()) || !m.is_finite() || !f.is_finite() {
            return Err(error(
                "native SSIM produced nonfinite outputs; refusing publication",
            ));
        }
    }
    let value = f64::from(loss_weight) * (1.0 - mean_ssim);
    let retained = (grads.capacity() * size_of::<PixelGradient>()
        + map.capacity() * 4
        + full_lcs_map.capacity() * 4) as u64
        + 512;
    if !value.is_finite() || retained > bounds.retained_host_bytes {
        return Err(error("native SSIM produced invalid output"));
    }
    cancel.check()?;
    Ok(NativeSsimOutput {
        value,
        mean_ssim,
        active_pixels: active,
        gradients: grads,
        loss_map: map,
        full_lcs_map,
        retained_host_bytes: retained,
        bounds,
    })
}

#[inline]
fn kept(input: NativeSsimInput<'_>, x: i32, y: i32) -> bool {
    let w = input.width as i32;
    let h = input.height as i32;
    if x < 0 || y < 0 || x >= w || y >= h {
        return true;
    }
    let i = (y as u32 * input.width + x as u32) as usize;
    if input.mask.is_some_and(|m| !m[i]) {
        return false;
    }
    let sat = input.saturation_threshold;
    if sat > 0. {
        let a = input.render[i];
        let b = input.target[i];
        if a.iter().all(|v| *v > sat) && b.iter().all(|v| *v > sat) {
            return false;
        }
    }
    true
}

#[inline]
fn pix(img: &[[f32; 3]], w: u32, h: u32, x: i32, y: i32, c: usize) -> f32 {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return 0.;
    }
    img[(y as u32 * w + x as u32) as usize][c]
}

/// Horizontal pair coverage (`ssim_mask_cov` 162-165): d=1..5 then center.
fn coverage_horiz_row(input: NativeSsimInput<'_>, cx: i32, yy: i32) -> f32 {
    let mut acc = 0.0f32;
    for d in 1..=HALO {
        let w = GAUSS[(HALO - d) as usize];
        let ml = if kept(input, cx - d, yy) { 1.0 } else { 0.0 };
        let mr = if kept(input, cx + d, yy) { 1.0 } else { 0.0 };
        acc = w.mul_add(ml + mr, acc);
    }
    let mc = if kept(input, cx, yy) { 1.0 } else { 0.0 };
    acc = GAUSS[HALO as usize].mul_add(mc, acc);
    acc
}

/// Pair-separable coverage (`fused_ssim.slang` `ssim_mask_cov:162-184`).
pub(crate) fn coverage_at(input: NativeSsimInput<'_>, cx: i32, cy: i32) -> f32 {
    let h = input.height as i32;
    let mut acc = 0.0f32;
    let mut first = 0.0f32;
    for d in 1..=HALO {
        let w = GAUSS[(HALO - d) as usize];
        let lo = cy - d;
        let hi = cy + d;
        let a = if lo < 0 || lo >= h {
            GAUSS_SUM
        } else {
            coverage_horiz_row(input, cx, lo)
        };
        let c = if hi < 0 || hi >= h {
            GAUSS_SUM
        } else {
            coverage_horiz_row(input, cx, hi)
        };
        if d == 1 {
            first = a + c;
        } else if d == 2 {
            acc = GAUSS[4].mul_add(first, w * (a + c));
        } else {
            acc = w.mul_add(a + c, acc);
        }
    }
    acc = GAUSS[HALO as usize].mul_add(coverage_horiz_row(input, cx, cy), acc);
    acc
}

/// One horizontal moment row: pair taps d=1..HALO then center
/// (`fused_ssim.slang:242-263`). Explicit contractions follow the pinned
/// Slang→SPIR-V→Metal execution, including its first two unrolled products;
/// ordinary host additions drift in low-variance structure maps.
fn moment_horiz_row(input: NativeSsimInput<'_>, cx: i32, yy: i32, c: usize) -> [f32; 5] {
    let mut out = [0.0f32; 5];
    let mut first = [0.0f32; 5];
    for d in 1..=HALO {
        let w = GAUSS[(HALO - d) as usize];
        let xl = if kept(input, cx - d, yy) {
            pix(input.render, input.width, input.height, cx - d, yy, c)
        } else {
            0.
        };
        let xr = if kept(input, cx + d, yy) {
            pix(input.render, input.width, input.height, cx + d, yy, c)
        } else {
            0.
        };
        let yl = if kept(input, cx - d, yy) {
            pix(input.target, input.width, input.height, cx - d, yy, c)
        } else {
            0.
        };
        let yr = if kept(input, cx + d, yy) {
            pix(input.target, input.width, input.height, cx + d, yy, c)
        } else {
            0.
        };
        let terms = [
            xl + xr,
            xl.mul_add(xl, xr * xr),
            yl + yr,
            yl.mul_add(yl, yr * yr),
            xl.mul_add(yl, xr * yr),
        ];
        for j in 0..5 {
            if d == 1 {
                first[j] = terms[j];
            } else if d == 2 {
                out[j] = GAUSS[4].mul_add(first[j], terms[j] * w);
            } else {
                out[j] = terms[j].mul_add(w, out[j]);
            }
        }
    }
    let xx = if kept(input, cx, yy) {
        pix(input.render, input.width, input.height, cx, yy, c)
    } else {
        0.
    };
    let yyv = if kept(input, cx, yy) {
        pix(input.target, input.width, input.height, cx, yy, c)
    } else {
        0.
    };
    let wc = GAUSS[HALO as usize];
    out[0] = (xx).mul_add(wc, out[0]);
    out[1] = (xx * xx).mul_add(wc, out[1]);
    out[2] = (yyv).mul_add(wc, out[2]);
    out[3] = (yyv * yyv).mul_add(wc, out[3]);
    out[4] = (xx * yyv).mul_add(wc, out[4]);
    out
}

/// Separable moments: horiz pair rows, then vertical pair (`:279-294`).
fn separable_moments(input: NativeSsimInput<'_>, cx: i32, cy: i32, c: usize) -> [f32; 5] {
    let mut out = [0.0f32; 5];
    let mut first = [0.0f32; 5];
    for d in 1..=HALO {
        let w = GAUSS[(HALO - d) as usize];
        let lo = moment_horiz_row(input, cx, cy - d, c);
        let hi = moment_horiz_row(input, cx, cy + d, c);
        for j in 0..5 {
            let term = lo[j] + hi[j];
            if d == 1 {
                first[j] = term;
            } else if d == 2 {
                out[j] = GAUSS[4].mul_add(first[j], term * w);
            } else {
                out[j] = term.mul_add(w, out[j]);
            }
        }
    }
    let center = moment_horiz_row(input, cx, cy, c);
    let wc = GAUSS[HALO as usize];
    for j in 0..5 {
        out[j] = center[j].mul_add(wc, out[j]);
    }
    out
}

#[inline]
fn deriv_at(field: &[f32], w: i32, h: i32, x: i32, y: i32) -> f32 {
    if x < 0 || y < 0 || x >= w || y >= h {
        0.
    } else {
        field[(y * w + x) as usize]
    }
}

/// Accumulate SSIM RGB cotangents into a caller-owned gradient map (default loss).
/// Host peak charged by the caller must use [`NativeSsimBounds::host_peak_bytes_with_external_gradients`].
pub fn native_ssim_cpu_accumulate_into(
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    grads: &mut [PixelGradient],
    cancel: &CancelToken,
) -> Result<NativeSsimOutput, DomainError> {
    let n = (input.width as usize)
        .checked_mul(input.height as usize)
        .ok_or_else(|| error("ssim pixel count overflow"))?;
    if grads.len() != n {
        return Err(error("SSIM into-grads length mismatch"));
    }
    let bounds = NativeSsimBounds::for_shape_with_blur(
        input.width,
        input.height,
        input.blur_tolerance > 0.0,
    )?;
    let need = bounds.host_peak_bytes_with_external_gradients(n as u64)?;
    if need > budget.max_host_bytes || (n as u64) > budget.max_pixels {
        return Err(error("native SSIM exceeds pixel/host budget"));
    }
    // Fixture CPU path may still allocate a transient owned map internally, then
    // fold into `grads` and drop it before return. Production GPU uses true into.
    let mut shape_budget = budget;
    shape_budget.max_host_bytes = u64::MAX;
    let mut out = native_ssim_cpu(input, shape_budget, cancel)?;
    if out.gradients.len() != n {
        return Err(error("SSIM into-grads length mismatch"));
    }
    for (i, (dst, src)) in grads.iter_mut().zip(&out.gradients).enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        dst.rgb[0] += src.rgb[0];
        dst.rgb[1] += src.rgb[1];
        dst.rgb[2] += src.rgb[2];
    }
    out.gradients.clear();
    out.gradients.shrink_to_fit();
    out.retained_host_bytes =
        (out.loss_map.capacity() * 4 + out.full_lcs_map.capacity() * 4) as u64 + 512;
    Ok(out)
}

/// f32 reference: moments once per centre, then reverse gather — not O(N·121²).
/// When `blur_tolerance>0`, dispatches to the blur-tolerant path.
pub fn native_ssim_cpu(
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    cancel: &CancelToken,
) -> Result<NativeSsimOutput, DomainError> {
    if input.blur_tolerance > 0.0 {
        return crate::native_ssim_bt::native_ssim_bt_cpu(input, budget, cancel);
    }
    let bounds = validate(input, budget, cancel)?;
    let w = input.width as i32;
    let h = input.height as i32;
    let n = (input.width * input.height) as usize;
    let need_cov = input.mask.is_some() || input.saturation_threshold > 0.;
    let (mut grads, mut map, mut full_map) = allocate(n)?;
    grads.resize(n, PixelGradient::ZERO);
    map.resize(n, 0.);
    full_map.resize(n, 0.);
    let [mut d_mu, mut d_s1, mut d_s12] = alloc_scratch(n, bounds.cpu_scratch_bytes)?;
    let mut ssim_sum = 0.0f64;
    let mut active = 0u64;
    for c in 0..3 {
        cancel.check()?;
        d_mu.fill(0.);
        d_s1.fill(0.);
        d_s12.fill(0.);
        // Pass A: moments + derivative fields at each window centre.
        for cy in 0..h {
            for cx in 0..w {
                if ((cy * w + cx) as u32).is_multiple_of(256) {
                    cancel.check()?;
                }
                let inv_cov = if need_cov {
                    1.0 / coverage_at(input, cx, cy).max(1e-6)
                } else {
                    1.0
                };
                // Forward moments: original separable pair order (not flat 121).
                // Gather/VJP below stays the existing reverse Gaussian for fixtures.
                let [sum_x, sum_x2, sum_y, sum_y2, sum_xy] = separable_moments(input, cx, cy, c);
                let mu1 = sum_x * inv_cov;
                let mu2 = sum_y * inv_cov;
                let sigma1_sq = sum_x2 * inv_cov - mu1 * mu1;
                let sigma2_sq = sum_y2 * inv_cov - mu2 * mu2;
                let sigma12 = sum_xy * inv_cov - mu1 * mu2;
                let a = mu1 * mu1 + mu2 * mu2 + C1;
                let b = sigma1_sq + sigma2_sq + C2;
                let cc = 2.0 * mu1 * mu2 + C1;
                let d = 2.0 * sigma12 + C2;
                let centre_keep = kept(input, cx, cy);
                let ssim_v = (cc * d) / (a * b);
                let cs = d / b;
                let s1s2 = (sigma1_sq.max(0.0) * sigma2_sq.max(0.0)).sqrt();
                let structure = d / (2.0 * s1s2 + C2);
                let lm = select_ssim_map_lm(input.map_mode, ssim_v, cs, structure, centre_keep);
                let full_lm = if centre_keep { ssim_v } else { 1.0 };
                let idx = (cy * w + cx) as usize;
                if c == 0 {
                    map[idx] = lm;
                    full_map[idx] = full_lm;
                    if centre_keep {
                        active += 1;
                    }
                } else {
                    map[idx] += lm;
                    full_map[idx] += full_lm;
                }
                ssim_sum += if centre_keep { f64::from(ssim_v) } else { 1.0 };
                let grad_scale =
                    (-input.loss_weight) / (3.0 * input.width as f32 * input.height as f32);
                let masked_grad = if centre_keep { grad_scale } else { 0.0 };
                let d_m_dmu1 = (mu2 * 2.0 * d) / (a * b)
                    - (mu2 * 2.0 * cc) / (a * b)
                    - (mu1 * 2.0 * cc * d) / (a * a * b)
                    + (mu1 * 2.0 * cc * d) / (a * b * b);
                let d_m_dsigma1_sq = (-cc * d) / (a * b * b);
                let d_m_dsigma12 = (2.0 * cc) / (a * b);
                d_mu[idx] = d_m_dmu1 * masked_grad * inv_cov;
                d_s1[idx] = d_m_dsigma1_sq * masked_grad * inv_cov;
                d_s12[idx] = d_m_dsigma12 * masked_grad * inv_cov;
            }
        }
        // Pass B: reverse Gaussian gather of precomputed derivative fields.
        for py in 0..h {
            for px in 0..w {
                if ((py * w + px) as u32).is_multiple_of(256) {
                    cancel.check()?;
                }
                let mut sum0 = 0.0f32;
                let mut sum1 = 0.0f32;
                let mut sum2 = 0.0f32;
                for dy in -HALO..=HALO {
                    for dx in -HALO..=HALO {
                        let ww =
                            GAUSS[(HALO - dx.abs()) as usize] * GAUSS[(HALO - dy.abs()) as usize];
                        let cx = px - dx;
                        let cy = py - dy;
                        sum0 += ww * deriv_at(&d_mu, w, h, cx, cy);
                        sum1 += ww * deriv_at(&d_s1, w, h, cx, cy);
                        sum2 += ww * deriv_at(&d_s12, w, h, cx, cy);
                    }
                }
                let p1 = pix(input.render, input.width, input.height, px, py, c);
                let p2 = pix(input.target, input.width, input.height, px, py, c);
                let mut d_l = sum0 + (2.0 * p1) * sum1 + p2 * sum2;
                if !kept(input, px, py) {
                    d_l = 0.;
                }
                let delta = f64::from(d_l);
                match c {
                    0 => grads[(py * w + px) as usize].rgb[0] += delta,
                    1 => grads[(py * w + px) as usize].rgb[1] += delta,
                    2 => grads[(py * w + px) as usize].rgb[2] += delta,
                    _ => unreachable!("SSIM channel is limited to RGB"),
                }
            }
        }
    }
    let pixels = (input.width * input.height) as f64;
    let mean_ssim = ssim_sum / (3.0 * pixels);
    for (i, (m, f)) in map.iter_mut().zip(full_map.iter_mut()).enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        *m /= 3.0;
        *m = input.map_weight * (1.0 - *m);
        *f /= 3.0;
        *f = input.map_weight * (1.0 - *f);
    }
    finish(
        grads,
        map,
        full_map,
        mean_ssim,
        active,
        input.loss_weight,
        bounds,
        cancel,
    )
}
