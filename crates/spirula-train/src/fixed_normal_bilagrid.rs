//! CPU port of pinned `bilagrid_normal.slang` uniform sample forward / grid VJP (FP32).
//!
//! Three-channel axis-angle grid. Identity at zero grid: Rodrigues(0)·n == n for
//! valid unit normals. Invalid GT (`!(sum > -2.366 && ‖n‖² > 0.25)`) passes
//! through unchanged (pinned “no normal here” sentinel).
//!
//! Engine GT hook: parameter VJP into sparse per-slot `image_grad` `[L,H,W,3]`;
//! ∂L/∂pre GT normal is discarded (`needs_image_grad=false`, BwdV2). This module
//! matches that hook and zeros invalid-pixel grid contribs so the Jacobian of
//! the forward passthrough stays exact when `v_post` is nonzero.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::identity_op
)]

use nalgebra::Vector3;

const GT_NORMAL_SUM_MIN: f32 = -2.366;
const GT_NORMAL_NORM2_MIN: f32 = 0.25;
const AA_EPS: f32 = 1e-5;

#[inline]
fn finite_or_fallback(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Same validity predicate as bilagrid forward / `gt_normal_valid`.
#[inline]
pub fn normal_bilagrid_input_valid(n: Vector3<f32>) -> bool {
    n.x + n.y + n.z > GT_NORMAL_SUM_MIN && n.dot(&n) > GT_NORMAL_NORM2_MIN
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
    debug_assert!(cam < ncam && c < 3);
    let per_cam = layers * grid_h * grid_w * 3;
    let idx = cam * per_cam + ((z * grid_h + y) * grid_w + x) * 3 + c;
    grid[idx]
}

#[inline]
fn sample_axis_angle(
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
) -> Vector3<f32> {
    let mut out = Vector3::zeros();
    for ci in 0..3 {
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

/// Rodrigues forward from pinned `aa_rotate_fwd` / `BilagridAxisAngle.cuh`.
#[inline]
pub fn axis_angle_rotate_fwd(w: Vector3<f32>, v: Vector3<f32>) -> Vector3<f32> {
    let theta2 = w.dot(&w);
    let theta = (theta2 + 1e-20).sqrt();
    let (c, s, t, u) = if theta < AA_EPS {
        let inv6 = 1.0 / 6.0;
        let c = 1.0 - 0.5 * theta2;
        let s = theta - inv6 * theta * theta2;
        let t = 0.5 * theta2;
        let inv_theta = 1.0 / (theta + 1e-20);
        (c, s, t, w * inv_theta)
    } else {
        let c = theta.cos();
        let s = theta.sin();
        let t = 1.0 - c;
        let inv_theta = 1.0 / theta;
        (c, s, t, w * inv_theta)
    };
    let uv = u.cross(&v);
    let uvd = u.dot(&v);
    v * c + uv * s + u * (uvd * t)
}

/// Hand-written Rodrigues VJP from pinned `aa_rotate_bwd` (not autodiff of fwd).
#[inline]
pub fn axis_angle_rotate_bwd(
    w: Vector3<f32>,
    v: Vector3<f32>,
    grad_out: Vector3<f32>,
) -> (Vector3<f32>, Vector3<f32>) {
    let theta2 = w.dot(&w);
    let theta = (theta2 + 1e-20).sqrt();
    let (a, b, da, db) = if theta < AA_EPS {
        let t2 = theta2;
        let t4 = t2 * t2;
        let a = 1.0 - t2 * (1.0 / 6.0) + t4 * (1.0 / 120.0);
        let b = 0.5 - t2 * (1.0 / 24.0) + t4 * (1.0 / 720.0);
        let da = -theta * (1.0 / 3.0) + theta * t2 * (1.0 / 30.0);
        let db = -theta * (1.0 / 12.0) + theta * t2 * (1.0 / 180.0);
        (a, b, da, db)
    } else {
        let s = theta.sin();
        let c = theta.cos();
        let a = s / theta;
        let b = (1.0 - c) / theta2;
        let da = (theta * c - s) / theta2;
        let db = (theta * s - 2.0 * (1.0 - c)) / (theta2 * theta);
        (a, b, da, db)
    };
    let c1 = w.cross(&v);
    let c2 = w.cross(&c1);
    let g_c1 = grad_out.dot(&c1);
    let g_c2 = grad_out.dot(&c2);
    let inv_theta = 1.0 / (theta + 1e-20);
    let alpha = (da * g_c1 + db * g_c2) * inv_theta;
    let w_dot_v = w.dot(&v);
    let g_dot_v = grad_out.dot(&v);
    let term_theta = w * alpha;
    let term_a = v.cross(&grad_out) * a;
    let term_b = c1.cross(&grad_out) * b;
    let term_c = (grad_out * w_dot_v + w * (-g_dot_v)) * b;
    let grad_w = term_theta + term_a + term_b + term_c;
    let grad_v = axis_angle_rotate_fwd(w * (-1.0), grad_out);
    (grad_w, grad_v)
}

/// Normal bilagrid forward. Writes corrected GT normals (packed XYZ) into `out`.
pub fn normal_bilagrid_forward(
    pre_normal: &[f32],
    grid_full: &[f32],
    cam_index: i32,
    height: usize,
    width: usize,
    ncam: usize,
    layers: usize,
    grid_h: usize,
    grid_w: usize,
    out: &mut [f32],
) {
    assert_eq!(pre_normal.len(), height * width * 3);
    assert_eq!(out.len(), height * width * 3);
    assert_eq!(grid_full.len(), ncam * layers * grid_h * grid_w * 3);
    assert!(layers >= 1 && grid_h >= 1 && grid_w >= 1 && height >= 1 && width >= 1);
    let cam = cam_index.clamp(0, (ncam as i32) - 1) as usize;
    let l_m1 = (layers - 1) as f32;
    let w_m1 = (width - 1).max(1) as f32;
    let h_m1 = (height - 1).max(1) as f32;
    let gw_m1 = (grid_w - 1).max(1) as f32;
    let gh_m1 = (grid_h - 1).max(1) as f32;
    for hi in 0..height {
        for wi in 0..width {
            let o = (hi * width + wi) * 3;
            let sr = pre_normal[o];
            let sg = pre_normal[o + 1];
            let sb = pre_normal[o + 2];
            let raw = Vector3::new(sr, sg, sb);
            if !normal_bilagrid_input_valid(raw) {
                out[o] = sr;
                out[o + 1] = sg;
                out[o + 2] = sb;
                continue;
            }
            let inv_norm = 1.0 / (raw.dot(&raw) + 1e-20).sqrt();
            let mut gz = 0.5 + 0.5 * sb * inv_norm;
            gz = gz.clamp(0.0, 1.0);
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
            let axis = sample_axis_angle(
                grid_full, ncam, layers, grid_h, grid_w, cam, x0, y0, z0, x1, y1, z1, fx, fy, fz,
            );
            let unit = raw * inv_norm;
            let rotated = axis_angle_rotate_fwd(axis, unit);
            out[o] = finite_or_fallback(rotated.x, 0.5);
            out[o + 1] = finite_or_fallback(rotated.y, 0.5);
            out[o + 2] = finite_or_fallback(rotated.z, 0.5);
        }
    }
}

/// Normal bilagrid parameter VJP into sparse per-slot `image_grad` `[L,H,W,3]`.
///
/// Matches engine hook: skips ∂L/∂pre GT normal. Invalid inputs contribute zero
/// (forward passthrough Jacobian).
pub fn normal_bilagrid_vjp_grid(
    v_post: &[f32],
    pre_normal: &[f32],
    grid_full: &[f32],
    cam_index: i32,
    height: usize,
    width: usize,
    ncam: usize,
    layers: usize,
    grid_h: usize,
    grid_w: usize,
    image_grad: &mut [f32],
) {
    assert_eq!(v_post.len(), height * width * 3);
    assert_eq!(pre_normal.len(), height * width * 3);
    assert_eq!(grid_full.len(), ncam * layers * grid_h * grid_w * 3);
    assert_eq!(image_grad.len(), layers * grid_h * grid_w * 3);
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
            let o = (hi * width + wi) * 3;
            let grad_out = Vector3::new(v_post[o], v_post[o + 1], v_post[o + 2]);
            if !(grad_out.x.is_finite() && grad_out.y.is_finite() && grad_out.z.is_finite())
                || grad_out.dot(&grad_out) == 0.0
            {
                continue;
            }
            let raw = Vector3::new(pre_normal[o], pre_normal[o + 1], pre_normal[o + 2]);
            if !normal_bilagrid_input_valid(raw) {
                continue;
            }
            let inv_norm = 1.0 / (raw.dot(&raw) + 1e-20).sqrt();
            let unit = raw * inv_norm;
            let mut gz = 0.5 + 0.5 * raw.z * inv_norm;
            gz = gz.clamp(0.0, 1.0);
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
            let axis = sample_axis_angle(
                grid_full, ncam, layers, grid_h, grid_w, cam, x0, y0, z0, x1, y1, z1, fx, fy, fz,
            );
            let (grad_axis, _grad_unit) = axis_angle_rotate_bwd(axis, unit, grad_out);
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
                let base = ((cz as usize * grid_h + cy as usize) * grid_w + cx as usize) * 3;
                for ci in 0..3 {
                    let aa = finite_or_zero(w8[corner] * grad_axis[ci]);
                    if aa != 0.0 {
                        image_grad[base + ci] += aa;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_normals(h: usize, w: usize, n: [f32; 3]) -> Vec<f32> {
        let mut v = vec![0.0f32; h * w * 3];
        for i in 0..h * w {
            v[i * 3] = n[0];
            v[i * 3 + 1] = n[1];
            v[i * 3 + 2] = n[2];
        }
        v
    }

    #[test]
    fn zero_grid_is_identity_on_valid_unit_normals() {
        let h = 4usize;
        let w = 4usize;
        let layers = 4usize;
        let gh = 4usize;
        let gw = 4usize;
        let grid = vec![0.0f32; layers * gh * gw * 3];
        let pre = flat_normals(h, w, [0.0, 0.0, 1.0]);
        let mut out = vec![-2.0f32; h * w * 3];
        normal_bilagrid_forward(&pre, &grid, 0, h, w, 1, layers, gh, gw, &mut out);
        for i in 0..h * w {
            let o = i * 3;
            assert!((out[o] - 0.0).abs() < 1e-5);
            assert!((out[o + 1] - 0.0).abs() < 1e-5);
            assert!((out[o + 2] - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn invalid_sentinel_passthrough() {
        let h = 2usize;
        let w = 2usize;
        let layers = 2usize;
        let gh = 2usize;
        let gw = 2usize;
        let grid = vec![0.1f32; layers * gh * gw * 3];
        let pre = flat_normals(h, w, [-1.0, -1.0, -1.0]);
        let mut out = vec![0.0f32; h * w * 3];
        normal_bilagrid_forward(&pre, &grid, 0, h, w, 1, layers, gh, gw, &mut out);
        assert_eq!(out, pre);
    }

    #[test]
    fn invalid_pixel_contributes_zero_grid_grad() {
        let h = 2usize;
        let w = 2usize;
        let layers = 2usize;
        let gh = 2usize;
        let gw = 2usize;
        let grid = vec![0.0f32; layers * gh * gw * 3];
        let pre = flat_normals(h, w, [-1.0, -1.0, -1.0]);
        let v_post = flat_normals(h, w, [1.0, 2.0, 3.0]);
        let mut image_grad = vec![1.0f32; layers * gh * gw * 3];
        normal_bilagrid_vjp_grid(
            &v_post,
            &pre,
            &grid,
            0,
            h,
            w,
            1,
            layers,
            gh,
            gw,
            &mut image_grad,
        );
        assert!(image_grad.iter().all(|g| *g == 0.0));
    }

    #[test]
    fn axis_angle_bwd_matches_finite_diff() {
        let w = Vector3::new(0.05, -0.02, 0.03);
        let v = Vector3::new(0.1, 0.2, 0.9).normalize();
        let go = Vector3::new(0.3, -0.1, 0.2);
        let (gw, gv) = axis_angle_rotate_bwd(w, v, go);
        let eps = 1e-3f32;
        for i in 0..3 {
            let mut wp = w;
            let mut wm = w;
            wp[i] += eps;
            wm[i] -= eps;
            let fp = axis_angle_rotate_fwd(wp, v).dot(&go);
            let fm = axis_angle_rotate_fwd(wm, v).dot(&go);
            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (gw[i] - fd).abs() < 2e-3,
                "w[{i}] analytic={} fd={}",
                gw[i],
                fd
            );
        }
        for i in 0..3 {
            let mut vp = v;
            let mut vm = v;
            vp[i] += eps;
            vm[i] -= eps;
            let fp = axis_angle_rotate_fwd(w, vp).dot(&go);
            let fm = axis_angle_rotate_fwd(w, vm).dot(&go);
            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (gv[i] - fd).abs() < 2e-3,
                "v[{i}] analytic={} fd={}",
                gv[i],
                fd
            );
        }
    }

    #[test]
    fn grid_vjp_matches_finite_diff_probe() {
        let h = 3usize;
        let w = 3usize;
        let layers = 3usize;
        let gh = 3usize;
        let gw = 3usize;
        let mut grid = vec![0.0f32; layers * gh * gw * 3];
        // Nonzero axis-angle cell so gz coupling exists but grid VJP is on axis only.
        grid[((1 * gh + 1) * gw + 1) * 3] = 0.04;
        grid[((1 * gh + 1) * gw + 1) * 3 + 1] = -0.02;
        grid[((1 * gh + 1) * gw + 1) * 3 + 2] = 0.01;
        let mut pre = flat_normals(h, w, [0.0, 0.0, 1.0]);
        // One invalid corner.
        pre[0] = -1.0;
        pre[1] = -1.0;
        pre[2] = -1.0;
        let mut out = vec![0.0f32; h * w * 3];
        normal_bilagrid_forward(&pre, &grid, 0, h, w, 1, layers, gh, gw, &mut out);
        // Scalar probe: sum of post normals (valid pixels only contribute).
        let mut v_post = vec![1.0f32; h * w * 3];
        // Zero cotangent on the invalid pixel.
        v_post[0] = 0.0;
        v_post[1] = 0.0;
        v_post[2] = 0.0;
        let mut image_grad = vec![0.0f32; layers * gh * gw * 3];
        normal_bilagrid_vjp_grid(
            &v_post,
            &pre,
            &grid,
            0,
            h,
            w,
            1,
            layers,
            gh,
            gw,
            &mut image_grad,
        );
        let eps = 1e-3f32;
        let probe = ((1 * gh + 1) * gw + 1) * 3 + 0;
        let mut gp = grid.clone();
        let mut gm = grid.clone();
        gp[probe] += eps;
        gm[probe] -= eps;
        let mut op = vec![0.0f32; h * w * 3];
        let mut om = vec![0.0f32; h * w * 3];
        normal_bilagrid_forward(&pre, &gp, 0, h, w, 1, layers, gh, gw, &mut op);
        normal_bilagrid_forward(&pre, &gm, 0, h, w, 1, layers, gh, gw, &mut om);
        let mut fp = 0.0f32;
        let mut fm = 0.0f32;
        for i in 0..h * w * 3 {
            fp += v_post[i] * op[i];
            fm += v_post[i] * om[i];
        }
        let fd = (fp - fm) / (2.0 * eps);
        assert!(
            (image_grad[probe] - fd).abs() < 5e-3,
            "analytic={} fd={}",
            image_grad[probe],
            fd
        );
        // Invalid pixel must not have leaked into grads via passthrough.
        assert!(image_grad.iter().all(|g| g.is_finite()));
    }
}
