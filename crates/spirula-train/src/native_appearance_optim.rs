//! PPISP / RGB-bilagrid optimizer math ported from pinned `ppisp.slang` and
//! `bilagrid_optim.slang` (commit `9a24f099…`).

use nalgebra::{Matrix2, Vector2};

use crate::fixed_appearance_vjp::ColorPpispParams;

/// `kAdamEps` from `optim_quant.slang` / `optimizer.slang`.
pub const K_ADAM_EPS: f32 = 1e-15;

const COLOR_PINV_BLOCKS: [[[f32; 2]; 2]; 4] = [
    [[0.0480542, -0.0043631], [-0.0043631, 0.0481283]],
    [[0.0580570, -0.0179872], [-0.0179872, 0.0431061]],
    [[0.0433336, -0.0180537], [-0.0180537, 0.0580500]],
    [[0.0128369, -0.0034654], [-0.0034654, 0.0128158]],
];

#[inline]
fn mat2(block: [[f32; 2]; 2]) -> Matrix2<f32> {
    Matrix2::new(block[0][0], block[0][1], block[1][0], block[1][1])
}

#[inline]
#[allow(dead_code)]
pub fn smooth_l1_loss(x: f32, beta: f32) -> f32 {
    let ax = x.abs();
    if ax < beta {
        0.5 * x * x / beta
    } else {
        ax - 0.5 * beta
    }
}

#[inline]
pub fn smooth_l1_grad(x: f32, beta: f32) -> f32 {
    let ax = x.abs();
    if ax < beta {
        x / beta
    } else if x > 0.0 {
        1.0
    } else {
        -1.0
    }
}

#[inline]
fn ppisp_raw_exposure(exposure: f32, arithmetic_mean: bool) -> f32 {
    if arithmetic_mean {
        (exposure as f64).exp2() as f32
    } else {
        exposure
    }
}

#[inline]
fn latent_offsets_for_slot(params: &[f32; 9]) -> [f32; 8] {
    let (_, color) = ColorPpispParams::from_nine(params);
    let bd = mat2(COLOR_PINV_BLOCKS[0]) * Vector2::new(color.b[0], color.b[1]);
    let rd = mat2(COLOR_PINV_BLOCKS[1]) * Vector2::new(color.r[0], color.r[1]);
    let gd = mat2(COLOR_PINV_BLOCKS[2]) * Vector2::new(color.g[0], color.g[1]);
    let nd = mat2(COLOR_PINV_BLOCKS[3]) * Vector2::new(color.n[0], color.n[1]);
    [bd.x, bd.y, rd.x, rd.y, gd.x, gd.y, nd.x, nd.y]
}

/// Accumulate PPISP exposure/color-mean regularizer gradients across all slots.
pub fn ppisp_no_crf_no_vig_mean_reg_grads(
    ppisp_params: &[f32],
    grads: &mut [f32],
    ncam: usize,
    reg_exposure_mean: f32,
    reg_color_mean: f32,
    exposure_arithmetic_mean: bool,
) {
    if ncam == 0 {
        return;
    }
    let nf = ncam as f32;
    if reg_exposure_mean > 0.0 {
        let mut sum = 0.0f32;
        for slot in 0..ncam {
            let base = slot * 9;
            sum += ppisp_raw_exposure(ppisp_params[base], exposure_arithmetic_mean);
        }
        let mean = sum / nf;
        for slot in 0..ncam {
            let base = slot * 9;
            let d_exp = if exposure_arithmetic_mean {
                let m = mean.max(1e-20);
                let inner = (m as f64).log2() as f32;
                let exp_lin = (ppisp_params[base] as f64).exp2() as f32;
                reg_exposure_mean * smooth_l1_grad(inner, 0.1) * exp_lin / (nf * m)
            } else {
                reg_exposure_mean * smooth_l1_grad(mean, 0.1) / nf
            };
            if d_exp.is_finite() {
                grads[base] += d_exp;
            }
        }
    }
    if reg_color_mean > 0.0 {
        let mut sums = [0.0f32; 8];
        for slot in 0..ncam {
            let base = slot * 9;
            let mut p = [0.0f32; 9];
            p.copy_from_slice(&ppisp_params[base..base + 9]);
            let lat = latent_offsets_for_slot(&p);
            for (i, v) in lat.iter().enumerate() {
                sums[i] += v;
            }
        }
        let mut d_latent = [0.0f32; 8];
        for (i, sum) in sums.iter().enumerate() {
            let mean = sum / nf;
            d_latent[i] = reg_color_mean * smooth_l1_grad(mean, 0.005) / (8.0 * nf);
        }
        for slot in 0..ncam {
            let base = slot * 9;
            let mut p = [0.0f32; 9];
            p.copy_from_slice(&ppisp_params[base..base + 9]);
            let _ = ColorPpispParams::from_nine(&p);
            let blocks = [
                mat2(COLOR_PINV_BLOCKS[0]),
                mat2(COLOR_PINV_BLOCKS[1]),
                mat2(COLOR_PINV_BLOCKS[2]),
                mat2(COLOR_PINV_BLOCKS[3]),
            ];
            for ch in 0..4 {
                let d = Vector2::new(d_latent[ch * 2], d_latent[ch * 2 + 1]);
                let g_vec = blocks[ch].transpose() * d;
                grads[base + 1 + ch * 2] += g_vec.x;
                grads[base + 2 + ch * 2] += g_vec.y;
            }
        }
    }
}

/// TV gradient for one RGB `ppisp` bilagrid slot (all layers/cells/channels).
pub fn bilagrid_ppisp_tv_grads_slot(
    grid_slot: &[f32],
    grads_slot: &mut [f32],
    layers: usize,
    grid_h: usize,
    grid_w: usize,
    tv_weight: f32,
    n_grids: usize,
) {
    if tv_weight <= 0.0 || n_grids == 0 {
        return;
    }
    let l = layers;
    let h = grid_h;
    let w = grid_w;
    let channels = 9usize;
    let per_cam = l * h * w * channels;
    if grid_slot.len() != per_cam || grads_slot.len() != per_cam {
        return;
    }
    let s = tv_weight / (6.0 * n_grids as f32);
    let sx = if w > 1 {
        s / (l * h * (w - 1)) as f32
    } else {
        0.0
    };
    let sy = if h > 1 {
        s / (l * (h - 1) * w) as f32
    } else {
        0.0
    };
    let sz = if l > 1 {
        s / ((l - 1) * h * w) as f32
    } else {
        0.0
    };
    for z in 0..l {
        for y in 0..h {
            for x in 0..w {
                for c in 0..channels {
                    let idx = ((z * h + y) * w + x) * channels + c;
                    let v = grid_slot[idx];
                    let mut g = 0.0f32;
                    if x > 0 {
                        let ni = idx - channels;
                        g += (v - grid_slot[ni]) * sx;
                    }
                    if x + 1 < w {
                        let ni = idx + channels;
                        g += (v - grid_slot[ni]) * sx;
                    }
                    if y > 0 {
                        let ni = idx - w * channels;
                        g += (v - grid_slot[ni]) * sy;
                    }
                    if y + 1 < h {
                        let ni = idx + w * channels;
                        g += (v - grid_slot[ni]) * sy;
                    }
                    if z > 0 {
                        let ni = idx - h * w * channels;
                        g += (v - grid_slot[ni]) * sz;
                    }
                    if z + 1 < l {
                        let ni = idx + h * w * channels;
                        g += (v - grid_slot[ni]) * sz;
                    }
                    if g.is_finite() {
                        grads_slot[idx] += g;
                    }
                }
            }
        }
    }
}

/// Fused AdaGrad single step (`fused_adagrad_fwd`).
pub fn adagrad_step(params: &mut [f32], grads: &mut [f32], accum: &mut [f32], lr: f32) {
    for i in 0..params.len() {
        let mut g = grads[i];
        if !g.is_finite() {
            g = 0.0;
        }
        let mut a0 = accum[i];
        if !a0.is_finite() {
            a0 = 0.0;
        }
        let mut a = a0 + g * g;
        if !a.is_finite() {
            a = a0;
        }
        let step = lr * g / (a.sqrt() + K_ADAM_EPS);
        if step.is_finite() {
            let x_new = params[i] - step;
            if x_new.is_finite() {
                params[i] = x_new;
            }
        }
        accum[i] = a;
        grads[i] = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_l1_matches_reference_transition() {
        let b = 0.1f32;
        let x = 0.05f32;
        assert!((smooth_l1_loss(x, b) - 0.5 * x * x / b).abs() < 1e-6);
        let y = 0.5f32;
        assert!((smooth_l1_loss(y, b) - (y - 0.5 * b)).abs() < 1e-6);
    }

    #[test]
    fn adagrad_uses_k_adam_eps() {
        let mut p = [0.0f32];
        let mut g = [1.0f32];
        let mut a = [0.0f32];
        adagrad_step(&mut p, &mut g, &mut a, 1.0);
        let expected = 1.0 / (1.0f32 + K_ADAM_EPS);
        assert!((p[0] + expected).abs() < 1e-6);
    }

    #[test]
    fn exposure_reg_finite_at_zero() {
        let params = vec![0.0f32; 9];
        let mut grads = vec![0.0f32; 9];
        ppisp_no_crf_no_vig_mean_reg_grads(&params, &mut grads, 1, 1.0, 0.0, true);
        assert!(grads.iter().all(|v| v.is_finite()));
        assert!(grads[0].is_finite());
    }

    fn exposure_mean_reg_loss(ppisp_params: &[f32], ncam: usize, arithmetic: bool) -> f32 {
        let nf = ncam as f32;
        let mut sum = 0.0f32;
        for slot in 0..ncam {
            sum += ppisp_raw_exposure(ppisp_params[slot * 9], arithmetic);
        }
        let mean = sum / nf;
        if arithmetic {
            let m = mean.max(1e-20);
            smooth_l1_loss((m as f64).log2() as f32, 0.1)
        } else {
            smooth_l1_loss(mean, 0.1)
        }
    }

    fn color_mean_reg_loss(ppisp_params: &[f32], ncam: usize) -> f32 {
        let nf = ncam as f32;
        let mut sums = [0.0f32; 8];
        for slot in 0..ncam {
            let base = slot * 9;
            let mut p = [0.0f32; 9];
            p.copy_from_slice(&ppisp_params[base..base + 9]);
            let lat = latent_offsets_for_slot(&p);
            for (i, v) in lat.iter().enumerate() {
                sums[i] += v;
            }
        }
        let mut loss = 0.0f32;
        for sum in sums {
            loss += smooth_l1_loss(sum / nf, 0.005);
        }
        loss / 8.0
    }

    #[test]
    fn exposure_mean_reg_grads_match_finite_diff_multi_slot() {
        const N: usize = 3;
        let mut params = vec![0.0f32; N * 9];
        params[0] = -0.35;
        params[9] = 0.12;
        params[18] = 0.48;

        for &arithmetic in &[true, false] {
            let mut grads = vec![0.0f32; N * 9];
            ppisp_no_crf_no_vig_mean_reg_grads(&params, &mut grads, N, 1.0, 0.0, arithmetic);
            let eps = 1e-4f32;
            for slot in 0..N {
                let idx = slot * 9;
                let mut up = params.clone();
                up[idx] += eps;
                let mut down = params.clone();
                down[idx] -= eps;
                let fd = (exposure_mean_reg_loss(&up, N, arithmetic)
                    - exposure_mean_reg_loss(&down, N, arithmetic))
                    / (2.0 * eps);
                assert!(
                    (grads[idx] - fd).abs() < 2e-3,
                    "slot {slot} arithmetic={arithmetic}: analytic {} vs fd {fd}",
                    grads[idx]
                );
            }
        }
    }

    #[test]
    fn color_mean_reg_latent_vjp_matches_finite_diff() {
        const N: usize = 2;
        let mut params = vec![0.0f32; N * 9];
        params[1] = 0.04;
        params[2] = -0.02;
        params[10] = -0.03;
        params[11] = 0.015;
        params[5] = 0.01;
        params[14] = -0.008;

        let mut grads = vec![0.0f32; N * 9];
        ppisp_no_crf_no_vig_mean_reg_grads(&params, &mut grads, N, 0.0, 1.0, true);

        let eps = 1e-4f32;
        for slot in 0..N {
            for off in 1..9 {
                let idx = slot * 9 + off;
                let mut up = params.clone();
                up[idx] += eps;
                let mut down = params.clone();
                down[idx] -= eps;
                let fd =
                    (color_mean_reg_loss(&up, N) - color_mean_reg_loss(&down, N)) / (2.0 * eps);
                assert!(
                    (grads[idx] - fd).abs() < 5e-3,
                    "slot {slot} param {off}: analytic {} vs fd {fd}",
                    grads[idx]
                );
            }
        }
    }
}
