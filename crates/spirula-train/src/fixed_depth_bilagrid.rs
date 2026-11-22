//! CPU port of pinned `bilagrid_depth.slang` uniform sample forward / VJP (FP32).
//!
//! Identity at zero grid: `exp(exp(0)*log(sr)+0) == sr` with `sr = depth * scalar`.
//! Zero GT depth is the no-supervision sentinel and stays zero.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn grid_at(
    grid: &[f32],
    ncam: usize,
    layers: usize,
    grid_h: usize,
    grid_w: usize,
    cam: usize,
    z: usize,
    y: usize,
    x: usize,
    c: usize,
) -> f32 {
    debug_assert!(cam < ncam && c < 2);
    let per_cam = layers * grid_h * grid_w * 2;
    let idx = cam * per_cam + ((z * grid_h + y) * grid_w + x) * 2 + c;
    grid[idx]
}

#[inline]
fn sample_depth_affine(
    grid: &[f32],
    ncam: usize,
    layers: usize,
    grid_h: usize,
    grid_w: usize,
    cam: usize,
    x0: i32,
    y0: i32,
    z0: i32,
    x1: i32,
    y1: i32,
    z1: i32,
    fx: f32,
    fy: f32,
    fz: f32,
) -> [f32; 2] {
    let mut out = [0.0f32; 2];
    for ci in 0..2 {
        let v000 = grid_at(
            grid,
            ncam,
            layers,
            grid_h,
            grid_w,
            cam,
            z0 as usize,
            y0 as usize,
            x0 as usize,
            ci,
        );
        let v001 = grid_at(
            grid,
            ncam,
            layers,
            grid_h,
            grid_w,
            cam,
            z0 as usize,
            y0 as usize,
            x1 as usize,
            ci,
        );
        let v010 = grid_at(
            grid,
            ncam,
            layers,
            grid_h,
            grid_w,
            cam,
            z0 as usize,
            y1 as usize,
            x0 as usize,
            ci,
        );
        let v011 = grid_at(
            grid,
            ncam,
            layers,
            grid_h,
            grid_w,
            cam,
            z0 as usize,
            y1 as usize,
            x1 as usize,
            ci,
        );
        let v100 = grid_at(
            grid,
            ncam,
            layers,
            grid_h,
            grid_w,
            cam,
            z1 as usize,
            y0 as usize,
            x0 as usize,
            ci,
        );
        let v101 = grid_at(
            grid,
            ncam,
            layers,
            grid_h,
            grid_w,
            cam,
            z1 as usize,
            y0 as usize,
            x1 as usize,
            ci,
        );
        let v110 = grid_at(
            grid,
            ncam,
            layers,
            grid_h,
            grid_w,
            cam,
            z1 as usize,
            y1 as usize,
            x0 as usize,
            ci,
        );
        let v111 = grid_at(
            grid,
            ncam,
            layers,
            grid_h,
            grid_w,
            cam,
            z1 as usize,
            y1 as usize,
            x1 as usize,
            ci,
        );
        let c00 = v000 * (1.0 - fx) + v001 * fx;
        let c01 = v010 * (1.0 - fx) + v011 * fx;
        let c10 = v100 * (1.0 - fx) + v101 * fx;
        let c11 = v110 * (1.0 - fx) + v111 * fx;
        let c0 = c00 * (1.0 - fy) + c01 * fy;
        let c1 = c10 * (1.0 - fy) + c11 * fy;
        out[ci] = c0 * (1.0 - fz) + c1 * fz;
    }
    out
}

/// Inverse-median depth scalar for one plane (`invert_quantile` median of positives).
pub fn depth_inverse_median_scalar(depth: &[f32]) -> f32 {
    let mut vals: Vec<f32> = depth
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if vals.is_empty() {
        return 1.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rank = ((vals.len() - 1) as f32 * 0.5).floor() as usize;
    let med = vals[rank.min(vals.len() - 1)];
    if med > 0.0 && med.is_finite() {
        1.0 / med
    } else {
        1.0
    }
}

/// Depth bilagrid forward. Writes corrected GT depth into `out`.
pub fn depth_bilagrid_forward(
    pre_depth: &[f32],
    grid_full: &[f32],
    scalar: f32,
    cam_index: i32,
    height: usize,
    width: usize,
    ncam: usize,
    layers: usize,
    grid_h: usize,
    grid_w: usize,
    out: &mut [f32],
) {
    assert_eq!(pre_depth.len(), height * width);
    assert_eq!(out.len(), height * width);
    assert_eq!(grid_full.len(), ncam * layers * grid_h * grid_w * 2);
    let cam = cam_index.clamp(0, (ncam as i32) - 1) as usize;
    let l_m1 = (layers - 1) as f32;
    let w_m1 = (width - 1).max(1) as f32;
    let h_m1 = (height - 1).max(1) as f32;
    let gw_m1 = (grid_w - 1).max(1) as f32;
    let gh_m1 = (grid_h - 1).max(1) as f32;
    for hi in 0..height {
        for wi in 0..width {
            let pix = hi * width + wi;
            let sr = pre_depth[pix] * scalar;
            if !sr.is_finite() || sr <= 0.0 {
                out[pix] = 0.0;
                continue;
            }
            let gz = (sr / (sr + 1.0)).clamp(0.0, 1.0);
            let x = (wi as f32) / w_m1 * gw_m1;
            let y = (hi as f32) / h_m1 * gh_m1;
            let z = gz * l_m1;
            let x0 = x.floor() as i32;
            let y0 = y.floor() as i32;
            let z0 = z.floor() as i32;
            let x1 = (x0 + 1).min(grid_w as i32 - 1);
            let y1 = (y0 + 1).min(grid_h as i32 - 1);
            let z1 = (z0 + 1).min(layers as i32 - 1);
            let fx = x - x0 as f32;
            let fy = y - y0 as f32;
            let fz = z - z0 as f32;
            let aff = sample_depth_affine(
                grid_full, ncam, layers, grid_h, grid_w, cam, x0, y0, z0, x1, y1, z1, fx, fy, fz,
            );
            let mut dr = aff[0].exp() * sr.ln() + aff[1];
            dr = dr.exp();
            out[pix] = if dr.is_finite() { dr } else { 0.5 };
        }
    }
}

/// Depth bilagrid VJP into sparse per-slot `image_grad` `[L,H,W,2]` (batch slot only).
///
/// Matches engine hook: skips ∂L/∂pre GT depth (`v_depth=nullptr`).
pub fn depth_bilagrid_vjp_grid(
    v_post: &[f32],
    pre_depth: &[f32],
    grid_full: &[f32],
    scalar: f32,
    cam_index: i32,
    height: usize,
    width: usize,
    ncam: usize,
    layers: usize,
    grid_h: usize,
    grid_w: usize,
    image_grad: &mut [f32],
) {
    assert_eq!(v_post.len(), height * width);
    assert_eq!(pre_depth.len(), height * width);
    assert_eq!(image_grad.len(), layers * grid_h * grid_w * 2);
    image_grad.fill(0.0);
    let cam = cam_index.clamp(0, (ncam as i32) - 1) as usize;
    let l_m1 = (layers - 1) as f32;
    let w_m1 = (width - 1).max(1) as f32;
    let h_m1 = (height - 1).max(1) as f32;
    let gw_m1 = (grid_w - 1).max(1) as f32;
    let gh_m1 = (grid_h - 1).max(1) as f32;
    let corners = |x0: i32, y0: i32, z0: i32, x1: i32, y1: i32, z1: i32| {
        [
            (x0, y0, z0),
            (x1, y0, z0),
            (x0, y1, z0),
            (x1, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x0, y1, z1),
            (x1, y1, z1),
        ]
    };
    for hi in 0..height {
        for wi in 0..width {
            let pix = hi * width + wi;
            let mut dr = v_post[pix];
            if !(dr.is_finite() && dr != 0.0) {
                continue;
            }
            let sr = pre_depth[pix] * scalar;
            if !sr.is_finite() || sr <= 0.0 {
                continue;
            }
            let gz = (sr / (sr + 1.0)).clamp(0.0, 1.0);
            let x = (wi as f32) / w_m1 * gw_m1;
            let y = (hi as f32) / h_m1 * gh_m1;
            let z = gz * l_m1;
            let x0 = x.floor() as i32;
            let y0 = y.floor() as i32;
            let z0 = z.floor() as i32;
            let x1 = (x0 + 1).min(grid_w as i32 - 1);
            let y1 = (y0 + 1).min(grid_h as i32 - 1);
            let z1 = (z0 + 1).min(layers as i32 - 1);
            let fx = x - x0 as f32;
            let fy = y - y0 as f32;
            let fz = z - z0 as f32;
            let aff = sample_depth_affine(
                grid_full, ncam, layers, grid_h, grid_w, cam, x0, y0, z0, x1, y1, z1, fx, fy, fz,
            );
            let a0 = aff[0].exp();
            let a1 = aff[1];
            let log_sr = sr.ln();
            dr *= (a0 * log_sr + a1).exp();
            let gw0 = log_sr * dr * a0;
            let gw1 = dr;
            let w8 = [
                (1.0 - fx) * (1.0 - fy) * (1.0 - fz),
                fx * (1.0 - fy) * (1.0 - fz),
                (1.0 - fx) * fy * (1.0 - fz),
                fx * fy * (1.0 - fz),
                (1.0 - fx) * (1.0 - fy) * fz,
                fx * (1.0 - fy) * fz,
                (1.0 - fx) * fy * fz,
                fx * fy * fz,
            ];
            for (corner, &(cx, cy, cz)) in corners(x0, y0, z0, x1, y1, z1).iter().enumerate() {
                let base = ((cz as usize * grid_h + cy as usize) * grid_w + cx as usize) * 2;
                let aa0 = finite_or_zero(w8[corner] * gw0);
                let aa1 = finite_or_zero(w8[corner] * gw1);
                if aa0 != 0.0 {
                    image_grad[base] += aa0;
                }
                if aa1 != 0.0 {
                    image_grad[base + 1] += aa1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_grid_is_identity_with_unit_scalar() {
        let h = 4usize;
        let w = 4usize;
        let layers = 4usize;
        let gh = 4usize;
        let gw = 4usize;
        let grid = vec![0.0f32; layers * gh * gw * 2];
        let mut depth = vec![0.0f32; h * w];
        for (i, d) in depth.iter_mut().enumerate() {
            *d = if i % 5 == 0 {
                0.0
            } else {
                0.5 + 0.01 * i as f32
            };
        }
        let mut out = vec![-1.0f32; h * w];
        depth_bilagrid_forward(&depth, &grid, 1.0, 0, h, w, 1, layers, gh, gw, &mut out);
        for i in 0..depth.len() {
            if depth[i] == 0.0 {
                assert_eq!(out[i], 0.0);
            } else {
                assert!((out[i] - depth[i]).abs() < 1e-3 * depth[i].max(1e-3));
            }
        }
    }

    #[test]
    fn inverse_median_scalar_inverts_positive_median() {
        let depth = [1.0f32, 2.0, 3.0, 0.0];
        let s = depth_inverse_median_scalar(&depth);
        assert!((s - 0.5).abs() < 1e-6);
    }
}
