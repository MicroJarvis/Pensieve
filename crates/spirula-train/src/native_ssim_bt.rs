//! Blur-tolerant one-scale SSIM (original `ssim_bt_*` / `kSsimBlurTolerance`).
//! Called only when [`crate::NativeSsimInput::blur_tolerance`] > 0.
use crate::native_score_map::select_ssim_map_lm;
use crate::native_ssim::{
    C1, C2, GAUSS, HALO, NativeSsimBudget, NativeSsimInput, NativeSsimOutput, allocate,
    coverage_at, error, finish, validate,
};
use spirula_core::{CancelToken, DomainError};
use spirula_render::PixelGradient;

/// Original `kBtTemp` (fused_ssim.slang).
pub const BT_TEMP: f32 = 50.0;
/// `log(2)` used by the soft-maximum (native constant, not host f64::consts).
pub const BT_LN2: f32 = std::f32::consts::LN_2;
/// Original `kSsimBlurTolerance` for scale 0.
pub const K_SSIM_BLUR_TOLERANCE: f32 = 1.5;

pub(crate) fn blur_radius(tol: f32) -> i32 {
    if tol <= 0.0 {
        return 0;
    }
    ((3.0 * tol).ceil() as i32).clamp(0, 6)
}

pub(crate) fn blur_taps(tol: f32) -> Result<(i32, [f32; 7]), DomainError> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(error("blur_tolerance must be finite and non-negative"));
    }
    let r = blur_radius(tol);
    if r == 0 {
        return Ok((0, [0.0; 7]));
    }
    let mut w = [0.0f32; 7];
    let mut sum = 0.0f32;
    for d in 0..=r {
        let t = (-0.5 * (d as f32) * (d as f32) / (tol * tol)).exp();
        w[d as usize] = t;
        sum += if d == 0 { t } else { 2.0 * t };
    }
    if sum <= 0.0 {
        return Err(error("blur tap normalization failed"));
    }
    for d in 0..=r {
        w[d as usize] /= sum;
    }
    Ok((r, w))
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
    if sat > 0.0 {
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
        return 0.0;
    }
    img[(y as u32 * w + x as u32) as usize][c]
}

/// Masked normalized blur of render only (target stays sharp).
fn blur_render(
    input: NativeSsimInput<'_>,
    r: i32,
    taps: &[f32; 7],
    cancel: &CancelToken,
) -> Result<(Vec<[f32; 3]>, Vec<f32>), DomainError> {
    let w = input.width as i32;
    let h = input.height as i32;
    let n = (input.width * input.height) as usize;
    let mut hor = Vec::new();
    let mut blurred = Vec::new();
    let mut norm = Vec::new();
    hor.try_reserve_exact(n)
        .map_err(|_| error("ssim blur horizontal allocation failed"))?;
    blurred
        .try_reserve_exact(n)
        .map_err(|_| error("ssim blur allocation failed"))?;
    norm.try_reserve_exact(n)
        .map_err(|_| error("ssim blur norm allocation failed"))?;
    // Chunked zero-init: wide rows must observe cancel during scratch setup.
    let mut done = 0usize;
    while done < n {
        cancel.check()?;
        let end = (done + 256).min(n);
        hor.resize(end, [0.0f32; 4]); // rgb + mask mass
        blurred.resize(end, [0.0f32; 3]);
        norm.resize(end, 0.0f32);
        done = end;
    }

    for y in 0..h {
        for x in 0..w {
            cancel_pixel(cancel, (y * w + x) as u32)?;
            let mut acc = [0.0f32; 4];
            for d in -r..=r {
                let xx = x + d;
                let wt = taps[d.unsigned_abs() as usize];
                if xx < 0 || xx >= w {
                    continue;
                }
                if !kept(input, xx, y) {
                    continue;
                }
                let i = (y as u32 * input.width + xx as u32) as usize;
                let p = input.render[i];
                acc[0] = wt.mul_add(p[0], acc[0]);
                acc[1] = wt.mul_add(p[1], acc[1]);
                acc[2] = wt.mul_add(p[2], acc[2]);
                acc[3] += wt;
            }
            hor[(y * w + x) as usize] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            cancel_pixel(cancel, (y * w + x) as u32)?;
            let mut acc = [0.0f32; 4];
            for d in -r..=r {
                let yy = y + d;
                let wt = taps[d.unsigned_abs() as usize];
                if yy < 0 || yy >= h {
                    continue;
                }
                let row = hor[(yy * w + x) as usize];
                acc[0] = wt.mul_add(row[0], acc[0]);
                acc[1] = wt.mul_add(row[1], acc[1]);
                acc[2] = wt.mul_add(row[2], acc[2]);
                acc[3] = wt.mul_add(row[3], acc[3]);
            }
            let idx = (y * w + x) as usize;
            let nrm = acc[3];
            norm[idx] = nrm;
            if nrm > 0.0 {
                let inv = 1.0 / nrm;
                blurred[idx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
            }
        }
    }
    Ok((blurred, norm))
}

fn soft_max(s0: f32, s1: f32) -> (f32, f32, f32) {
    let top = s0.max(s1);
    let e0 = (BT_TEMP * (s0 - top)).exp();
    let e1 = (BT_TEMP * (s1 - top)).exp();
    let den = e0 + e1;
    let w0 = e0 / den;
    let w1 = 1.0 - w0;
    let s = top + ((e0 + e1).ln() - BT_LN2) / BT_TEMP;
    (s, w0, w1)
}

fn ssim_and_derivs(mu1: f32, mu2: f32, s11: f32, s22: f32, s12: f32) -> (f32, f32, f32, f32) {
    let a = mu1 * mu1 + mu2 * mu2 + C1;
    let b = s11 + s22 + C2;
    let c = 2.0 * mu1 * mu2 + C1;
    let d = 2.0 * s12 + C2;
    let s = (c * d) / (a * b);
    let a_mu =
        (mu2 * 2.0 * d) / (a * b) - (mu2 * 2.0 * c) / (a * b) - (mu1 * 2.0 * c * d) / (a * a * b)
            + (mu1 * 2.0 * c * d) / (a * b * b);
    let a_11 = (-c * d) / (a * b * b);
    let a_12 = (2.0 * c) / (a * b);
    (s, a_mu, a_11, a_12)
}

#[inline]
fn deriv_at(field: &[f32], w: i32, h: i32, x: i32, y: i32) -> f32 {
    if x < 0 || y < 0 || x >= w || y >= h {
        0.0
    } else {
        field[(y * w + x) as usize]
    }
}

#[inline]
fn cancel_pixel(cancel: &CancelToken, linear: u32) -> Result<(), DomainError> {
    if linear.is_multiple_of(256) {
        cancel.check()?;
    }
    Ok(())
}

fn reserve_f32(n: usize, cancel: &CancelToken) -> Result<Vec<f32>, DomainError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| error("ssim bt scratch allocation failed"))?;
    // Chunked zero-init so wide-row scratch cannot ignore cancel.
    let mut done = 0usize;
    while done < n {
        cancel.check()?;
        let end = (done + 256).min(n);
        v.resize(end, 0.0);
        done = end;
    }
    Ok(v)
}

fn reserve_rgb(n: usize, cancel: &CancelToken) -> Result<Vec<[f32; 3]>, DomainError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| error("ssim bt rgb scratch allocation failed"))?;
    let mut done = 0usize;
    while done < n {
        cancel.check()?;
        let end = (done + 256).min(n);
        v.resize(end, [0.0; 3]);
        done = end;
    }
    Ok(v)
}

/// Blur-tolerant CPU path. Callers must pass `blur_tolerance>0` with positive radius.
pub fn native_ssim_bt_cpu(
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    cancel: &CancelToken,
) -> Result<NativeSsimOutput, DomainError> {
    let bounds = validate(input, budget, cancel)?;
    let (r, taps) = blur_taps(input.blur_tolerance)?;
    if r == 0 {
        // blur_tolerance>0 must yield r>=1; refuse silent plain substitution.
        return Err(error(
            "blur-tolerant SSIM requires positive blur radius; refuse plain fallback",
        ));
    }
    // Live BT scratch: blurred(3)+norm(1)+hor(4 during blur)+6 deriv maps + g_blur(3)
    // + hor_adj(3). Preflight against the blur-aware bound before any work.
    let n = (input.width * input.height) as usize;
    let live_scratch = (n as u64)
        .checked_mul(4 * (3 + 1 + 4 + 6 + 3 + 3))
        .ok_or_else(|| error("ssim bt live scratch overflow"))?;
    if live_scratch > bounds.cpu_scratch_bytes {
        return Err(error("ssim bt live scratch exceeds preflight bound"));
    }
    if bounds.host_peak_bytes > budget.max_host_bytes {
        return Err(error("ssim bt host peak exceeds budget"));
    }
    cancel.check()?;
    let (blurred, norm) = blur_render(input, r, &taps, cancel)?;
    let w = input.width as i32;
    let h = input.height as i32;
    let need_cov = input.mask.is_some() || input.saturation_threshold > 0.0;
    let (mut grads, mut map, mut full_map) = allocate(n)?;
    grads.resize(n, PixelGradient::ZERO);
    map.resize(n, 0.0);
    full_map.resize(n, 0.0);
    let mut d_mu0 = reserve_f32(n, cancel)?;
    let mut d_s10 = reserve_f32(n, cancel)?;
    let mut d_s120 = reserve_f32(n, cancel)?;
    let mut d_mu1 = reserve_f32(n, cancel)?;
    let mut d_s11 = reserve_f32(n, cancel)?;
    let mut d_s121 = reserve_f32(n, cancel)?;
    let mut g_blur = reserve_rgb(n, cancel)?;
    let mut ssim_sum = 0.0f64;
    let mut active = 0u64;

    for c in 0..3 {
        cancel.check()?;
        for field in [
            &mut d_mu0,
            &mut d_s10,
            &mut d_s120,
            &mut d_mu1,
            &mut d_s11,
            &mut d_s121,
        ] {
            for (i, slot) in field.iter_mut().enumerate() {
                cancel_pixel(cancel, i as u32)?;
                *slot = 0.0;
            }
        }
        for cy in 0..h {
            for cx in 0..w {
                cancel_pixel(cancel, (cy * w + cx) as u32)?;
                let inv_cov = if need_cov {
                    1.0 / coverage_at(input, cx, cy).max(1e-6)
                } else {
                    1.0
                };
                let mut sx = 0.0f32;
                let mut sx2 = 0.0f32;
                let mut sy = 0.0f32;
                let mut sy2 = 0.0f32;
                let mut sxy = 0.0f32;
                let mut sb = 0.0f32;
                let mut sb2 = 0.0f32;
                let mut sby = 0.0f32;
                // Original BT uses sequential separable sums, unlike plain paired sums.
                let mut first_y = [0.0f32; 8];
                for dy in -HALO..=HALO {
                    let mut row = [0.0f32; 8];
                    let mut first_x = [0.0f32; 8];
                    for dx in -HALO..=HALO {
                        let wx = GAUSS[(HALO - dx.abs()) as usize];
                        let xx = cx + dx;
                        let yy = cy + dy;
                        let keep = kept(input, xx, yy);
                        let x = if keep {
                            pix(input.render, input.width, input.height, xx, yy, c)
                        } else {
                            0.0
                        };
                        let y = if keep {
                            pix(input.target, input.width, input.height, xx, yy, c)
                        } else {
                            0.0
                        };
                        let b = if keep {
                            pix(&blurred, input.width, input.height, xx, yy, c)
                        } else {
                            0.0
                        };
                        let terms = [x, x * x, y, y * y, x * y, b, b * b, b * y];
                        for j in 0..8 {
                            if dx == -HALO {
                                first_x[j] = terms[j];
                            } else if dx == -HALO + 1 {
                                row[j] = terms[j].mul_add(wx, first_x[j] * GAUSS[0]);
                            } else {
                                row[j] = terms[j].mul_add(wx, row[j]);
                            }
                        }
                    }
                    let wy = GAUSS[(HALO - dy.abs()) as usize];
                    let mut values = [sx, sx2, sy, sy2, sxy, sb, sb2, sby];
                    for j in 0..8 {
                        if dy == -HALO {
                            first_y[j] = row[j];
                        } else if dy == -HALO + 1 {
                            values[j] = row[j].mul_add(wy, first_y[j] * GAUSS[0]);
                        } else {
                            values[j] = row[j].mul_add(wy, values[j]);
                        }
                    }
                    [sx, sx2, sy, sy2, sxy, sb, sb2, sby] = values;
                }
                let mx = sx * inv_cov;
                let my = sy * inv_cov;
                let sxx = sx2.mul_add(inv_cov, -(mx * mx));
                let syy = sy2.mul_add(inv_cov, -(my * my));
                let sxyv = sxy.mul_add(inv_cov, -(mx * my));
                let mb = sb * inv_cov;
                let sbb = sb2.mul_add(inv_cov, -(mb * mb));
                let sbyv = sby.mul_add(inv_cov, -(mb * my));
                let (s0, a0, a1, a2) = ssim_and_derivs(mx, my, sxx, syy, sxyv);
                let (s1, b0, b1, b2) = ssim_and_derivs(mb, my, sbb, syy, sbyv);
                let (s, w0, w1) = soft_max(s0, s1);
                // Map CS/Str use BT soft-max branches (`fused_ssim.slang:1418-1423`).
                let cs0 = {
                    let b = sxx + syy + C2;
                    let d = 2.0 * sxyv + C2;
                    d / b
                };
                let cs1 = {
                    let b = sbb + syy + C2;
                    let d = 2.0 * sbyv + C2;
                    d / b
                };
                let cs = w0 * cs0 + w1 * cs1;
                let vy = syy.max(0.0);
                let str0 = (2.0 * sxyv + C2) / (2.0 * (sxx.max(0.0) * vy).sqrt() + C2);
                let str1 = (2.0 * sbyv + C2) / (2.0 * (sbb.max(0.0) * vy).sqrt() + C2);
                let structure = w0 * str0 + w1 * str1;
                let centre_keep = kept(input, cx, cy);
                let lm = select_ssim_map_lm(input.map_mode, s, cs, structure, centre_keep);
                let full_lm = if centre_keep { s } else { 1.0 };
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
                ssim_sum += if centre_keep { f64::from(s) } else { 1.0 };
                let grad_scale =
                    (-input.loss_weight) / (3.0 * input.width as f32 * input.height as f32);
                let gw = if centre_keep {
                    grad_scale * inv_cov
                } else {
                    0.0
                };
                d_mu0[idx] = a0 * w0 * gw;
                d_s10[idx] = a1 * w0 * gw;
                d_s120[idx] = a2 * w0 * gw;
                d_mu1[idx] = b0 * w1 * gw;
                d_s11[idx] = b1 * w1 * gw;
                d_s121[idx] = b2 * w1 * gw;
            }
        }
        // Unblurred reverse gather → render grads.
        for py in 0..h {
            for px in 0..w {
                cancel_pixel(cancel, (py * w + px) as u32)?;
                let mut sum0 = 0.0f32;
                let mut sum1 = 0.0f32;
                let mut sum2 = 0.0f32;
                for dy in -HALO..=HALO {
                    for dx in -HALO..=HALO {
                        let ww =
                            GAUSS[(HALO - dx.abs()) as usize] * GAUSS[(HALO - dy.abs()) as usize];
                        let cx = px - dx;
                        let cy = py - dy;
                        sum0 += ww * deriv_at(&d_mu0, w, h, cx, cy);
                        sum1 += ww * deriv_at(&d_s10, w, h, cx, cy);
                        sum2 += ww * deriv_at(&d_s120, w, h, cx, cy);
                    }
                }
                let p1 = pix(input.render, input.width, input.height, px, py, c);
                let p2 = pix(input.target, input.width, input.height, px, py, c);
                let mut d_l = sum0 + (2.0 * p1) * sum1 + p2 * sum2;
                if !kept(input, px, py) {
                    d_l = 0.0;
                }
                grads[(py * w + px) as usize].rgb[c] += f64::from(d_l);
            }
        }
        // Blurred reverse gather → g_blur / norm.
        for py in 0..h {
            for px in 0..w {
                cancel_pixel(cancel, (py * w + px) as u32)?;
                let mut sum0 = 0.0f32;
                let mut sum1 = 0.0f32;
                let mut sum2 = 0.0f32;
                for dy in -HALO..=HALO {
                    for dx in -HALO..=HALO {
                        let ww =
                            GAUSS[(HALO - dx.abs()) as usize] * GAUSS[(HALO - dy.abs()) as usize];
                        let cx = px - dx;
                        let cy = py - dy;
                        sum0 += ww * deriv_at(&d_mu1, w, h, cx, cy);
                        sum1 += ww * deriv_at(&d_s11, w, h, cx, cy);
                        sum2 += ww * deriv_at(&d_s121, w, h, cx, cy);
                    }
                }
                let idx = (py * w + px) as usize;
                let bv = blurred[idx][c];
                let p2 = pix(input.target, input.width, input.height, px, py, c);
                let nrm = norm[idx];
                let mut g = if kept(input, px, py) && nrm > 0.0 {
                    (sum0 + (2.0 * bv) * sum1 + p2 * sum2) / nrm
                } else {
                    0.0
                };
                if !kept(input, px, py) {
                    g = 0.0;
                }
                g_blur[idx][c] = g;
            }
        }
    }

    // Blur adjoint B^T(g_blur) onto render (masked).
    {
        let mut hor = reserve_rgb(n, cancel)?;
        for y in 0..h {
            for x in 0..w {
                cancel_pixel(cancel, (y * w + x) as u32)?;
                let mut acc = [0.0f32; 3];
                for d in -r..=r {
                    let xx = x + d;
                    let wt = taps[d.unsigned_abs() as usize];
                    if xx < 0 || xx >= w {
                        continue;
                    }
                    let i = (y as u32 * input.width + xx as u32) as usize;
                    let g = g_blur[i];
                    acc[0] += wt * g[0];
                    acc[1] += wt * g[1];
                    acc[2] += wt * g[2];
                }
                hor[(y * w + x) as usize] = acc;
            }
        }
        for y in 0..h {
            for x in 0..w {
                cancel_pixel(cancel, (y * w + x) as u32)?;
                let mut acc = [0.0f32; 3];
                for d in -r..=r {
                    let yy = y + d;
                    let wt = taps[d.unsigned_abs() as usize];
                    if yy < 0 || yy >= h {
                        continue;
                    }
                    let row = hor[(yy * w + x) as usize];
                    acc[0] = wt.mul_add(row[0], acc[0]);
                    acc[1] = wt.mul_add(row[1], acc[1]);
                    acc[2] = wt.mul_add(row[2], acc[2]);
                }
                if kept(input, x, y) {
                    let idx = (y * w + x) as usize;
                    grads[idx].rgb[0] += f64::from(acc[0]);
                    grads[idx].rgb[1] += f64::from(acc[1]);
                    grads[idx].rgb[2] += f64::from(acc[2]);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_ssim::native_ssim_cpu;
    use spirula_core::CancelToken;

    #[test]
    fn default_tolerance_differs_from_plain_and_matches_probe_basic() {
        let render = [
            [0.1f32, 0.3, 0.8],
            [0.2, 0.4, 0.6],
            [0.5, 0.5, 0.5],
            [0.9, 0.1, 0.4],
            [1.2, 1.3, 1.4],
            [0.0, 0.0, 0.0],
        ];
        let target = [
            [0.2f32, 0.1, 0.7],
            [0.2, 0.4, 0.6],
            [0.8, 0.2, 0.4],
            [0.1, 0.7, 0.3],
            [1.1, 1.2, 1.3],
            [0.1, 0.2, 0.3],
        ];
        let cancel = CancelToken::new();
        let plain = native_ssim_cpu(
            NativeSsimInput {
                width: 3,
                height: 2,
                render: &render,
                target: &target,
                mask: None,
                loss_weight: 1.0,
                map_weight: 1.0,
                saturation_threshold: -1.0,
                blur_tolerance: 0.0,
                map_mode: crate::native_score_map::SsimLossMapMode::Full,
            },
            Default::default(),
            &cancel,
        )
        .unwrap();
        let bt = native_ssim_cpu(
            NativeSsimInput {
                width: 3,
                height: 2,
                render: &render,
                target: &target,
                mask: None,
                loss_weight: 1.0,
                map_weight: 1.0,
                saturation_threshold: -1.0,
                blur_tolerance: K_SSIM_BLUR_TOLERANCE,
                map_mode: crate::native_score_map::SsimLossMapMode::Full,
            },
            Default::default(),
            &cancel,
        )
        .unwrap();
        assert!((plain.mean_ssim - 0.8828312754631042).abs() < 1e-5);
        assert!((bt.mean_ssim - 0.8689813017845154).abs() < 5e-5);
        assert!((plain.mean_ssim - bt.mean_ssim).abs() > 1e-3);
        let max_g = plain
            .gradients
            .iter()
            .zip(&bt.gradients)
            .flat_map(|(a, b)| a.rgb.iter().zip(b.rgb).map(|(x, y)| (x - y).abs()))
            .fold(0.0f64, f64::max);
        assert!(max_g > 1e-5);
    }

    #[test]
    fn exact_match_blur_branch_is_not_identity() {
        let render = [
            [0.1f32, 0.3, 0.8],
            [0.2, 0.4, 0.6],
            [0.5, 0.5, 0.5],
            [0.9, 0.1, 0.4],
            [1.2, 1.3, 1.4],
            [0.0, 0.0, 0.0],
        ];
        let cancel = CancelToken::new();
        let bt = native_ssim_cpu(
            NativeSsimInput {
                width: 3,
                height: 2,
                render: &render,
                target: &render,
                mask: None,
                loss_weight: 1.0,
                map_weight: 1.0,
                saturation_threshold: -1.0,
                blur_tolerance: K_SSIM_BLUR_TOLERANCE,
                map_mode: crate::native_score_map::SsimLossMapMode::Full,
            },
            Default::default(),
            &cancel,
        )
        .unwrap();
        assert!((bt.mean_ssim - 0.9861371517181396).abs() < 5e-5);
        assert!(bt.mean_ssim < 1.0);
    }
}
