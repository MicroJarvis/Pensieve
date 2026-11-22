//! Mean-normal supervision math from pinned `per_pixel_losses.slang` and
//! no-warp pinhole ray-depth → normal from `pixel_wise.slang` /
//! `pixel_wise_{render,train}.slang`.
//!
//! Scope:
//! - `is_ray_depth = true` (EngineLoss for 3DGS/mip)
//! - PINHOLE, zero distortion (identity undistort)
//! - DepthNormalSup path only (mean depth normal vs GT normal)
//!
//! Layouts are caller-owned planar buffers: depth `[H*W]`, normals `[H*W*3]`
//! (xyz packed), intrins `(fx, fy, cx, cy)`. Border pixels keep a zero normal;
//! neighbor depth `0` yields a zero point and a zero normal (same as the pin).

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::needless_borrow,
    clippy::unnecessary_map_or,
    clippy::identity_op
)]

use nalgebra::Vector3;

/// GT / bilagrid normal validity from pinned `gt_normal_valid`.
#[inline]
pub fn gt_normal_valid(n: Vector3<f32>) -> bool {
    n.x + n.y + n.z > -2.366 && n.dot(&n) > 0.25
}

/// Cosine-similarity normal loss: `c + sqrt(max(c, 1e-12))`, `c = 0.5 - 0.5·dot`.
#[inline]
pub fn normal_loss(a: Vector3<f32>, b: Vector3<f32>) -> f32 {
    let c = 0.5 - 0.5 * a.dot(&b);
    c + c.max(1e-12).sqrt()
}

/// Analytic ∂`normal_loss`/∂a and ∂`normal_loss`/∂b (unit inputs).
#[inline]
pub fn normal_loss_vjp(
    a: Vector3<f32>,
    b: Vector3<f32>,
    d_loss: f32,
) -> (Vector3<f32>, Vector3<f32>) {
    let c = 0.5 - 0.5 * a.dot(&b);
    // d/dc (c + sqrt(max(c, eps))): 1 + 1/(2s) when c > eps, else 1.
    let d_c = if c > 1e-12 {
        let s = c.sqrt();
        d_loss * (1.0 + 0.5 / s)
    } else {
        d_loss
    };
    let va = b * (-0.5 * d_c);
    let vb = a * (-0.5 * d_c);
    (va, vb)
}

/// Normalize; clears `mask` when `‖n‖² == 0` (pinned `normalize_normal`).
#[inline]
pub fn normalize_normal(n: Vector3<f32>, mask: &mut bool) -> Vector3<f32> {
    let n2 = n.dot(&n);
    if n2 == 0.0 {
        *mask = false;
        return Vector3::zeros();
    }
    n * n2.sqrt().recip()
}

/// VJP of unit normalize: `(v - u (u·v)) / ‖n‖` with `u = n/‖n‖`.
#[inline]
pub fn normalize_normal_vjp(n: Vector3<f32>, v_unit: Vector3<f32>) -> Vector3<f32> {
    let n2 = n.dot(&n);
    if n2 == 0.0 {
        return Vector3::zeros();
    }
    let inv = n2.sqrt().recip();
    let u = n * inv;
    (v_unit - u * u.dot(&v_unit)) * inv
}

/// Pinhole no-warp ray direction for ray-depth (`is_ray_depth=true`).
#[inline]
pub fn pinhole_ray_dir(pix_x: f32, pix_y: f32, fx: f32, fy: f32, cx: f32, cy: f32) -> Vector3<f32> {
    let uv = Vector3::new((pix_x - cx) / fx, (pix_y - cy) / fy, 1.0);
    let len = uv.norm();
    if len > 0.0 {
        uv / len
    } else {
        Vector3::zeros()
    }
}

/// `points_to_normal` from four neighbors: x−, x+, y−, y+.
#[inline]
pub fn points_to_normal(points: &[Vector3<f32>; 4]) -> Vector3<f32> {
    for p in points {
        if p.dot(&p) == 0.0 {
            return Vector3::zeros();
        }
    }
    let dx = points[1] - points[0];
    let dy = points[3] - points[2];
    let mut n = dx.cross(&-dy);
    let n2 = n.dot(&n);
    if n2 != 0.0 {
        n /= n.norm();
    }
    n
}

/// Analytic VJP of `points_to_normal` into the four neighbor points.
pub fn points_to_normal_vjp(
    points: &[Vector3<f32>; 4],
    v_normal: Vector3<f32>,
) -> [Vector3<f32>; 4] {
    let mut v_points = [Vector3::zeros(); 4];
    for p in points {
        if p.dot(&p) == 0.0 {
            return v_points;
        }
    }
    let dx = points[1] - points[0];
    let dy = points[3] - points[2];
    let c = dx.cross(&-dy);
    let c2 = c.dot(&c);
    if c2 == 0.0 {
        return v_points;
    }
    let inv_len = c2.sqrt().recip();
    let n = c * inv_len;
    // VJP of n = c/‖c‖
    let v_c = (v_normal - n * n.dot(&v_normal)) * inv_len;
    // c = a × b with a=dx, b=−dy ⇒ ∇_a = b×v, ∇_b = v×a.
    let v_dx = (-dy).cross(&v_c);
    let v_dy = dx.cross(&v_c);
    v_points[0] = -v_dx;
    v_points[1] = v_dx;
    v_points[2] = -v_dy;
    v_points[3] = v_dy;
    v_points
}

#[inline]
fn depth_at(depth: &[f32], width: usize, x: i32, y: i32, height: usize) -> f32 {
    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
        return 0.0;
    }
    depth[y as usize * width + x as usize]
}

/// Expected ray-depth → camera-space normals (no-warp pinhole, ray depth).
///
/// Writes `out_normals` as packed XYZ (`len == height*width*3`). Border and
/// failed neighborhoods stay zero.
pub fn ray_depth_to_normals_pinhole(
    ray_depth: &[f32],
    height: usize,
    width: usize,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    out_normals: &mut [f32],
) {
    assert_eq!(ray_depth.len(), height * width);
    assert_eq!(out_normals.len(), height * width * 3);
    out_normals.fill(0.0);
    if height < 3 || width < 3 {
        return;
    }
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let mut points = [Vector3::zeros(); 4];
            let nbrs = [
                (x as i32 - 1, y as i32),
                (x as i32 + 1, y as i32),
                (x as i32, y as i32 - 1),
                (x as i32, y as i32 + 1),
            ];
            for (k, &(nx, ny)) in nbrs.iter().enumerate() {
                let d = depth_at(ray_depth, width, nx, ny, height);
                let ray = pinhole_ray_dir(nx as f32 + 0.5, ny as f32 + 0.5, fx, fy, cx, cy);
                points[k] = ray * d;
            }
            let n = points_to_normal(&points);
            let o = (y * width + x) * 3;
            out_normals[o] = n.x;
            out_normals[o + 1] = n.y;
            out_normals[o + 2] = n.z;
        }
    }
}

/// Analytic VJP of [`ray_depth_to_normals_pinhole`]: scatters into `v_ray_depth`
/// (in-place add). Matches Vulkan `d2n_bwd` neighbor taps.
pub fn ray_depth_to_normals_pinhole_vjp(
    ray_depth: &[f32],
    v_normals: &[f32],
    height: usize,
    width: usize,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    v_ray_depth: &mut [f32],
) {
    assert_eq!(ray_depth.len(), height * width);
    assert_eq!(v_normals.len(), height * width * 3);
    assert_eq!(v_ray_depth.len(), height * width);
    if height < 3 || width < 3 {
        return;
    }
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let o = (y * width + x) * 3;
            let v_n = Vector3::new(v_normals[o], v_normals[o + 1], v_normals[o + 2]);
            if v_n.dot(&v_n) == 0.0 {
                continue;
            }
            let mut rays = [Vector3::zeros(); 4];
            let mut points = [Vector3::zeros(); 4];
            let nbrs = [
                (x as i32 - 1, y as i32),
                (x as i32 + 1, y as i32),
                (x as i32, y as i32 - 1),
                (x as i32, y as i32 + 1),
            ];
            for (k, &(nx, ny)) in nbrs.iter().enumerate() {
                let d = depth_at(ray_depth, width, nx, ny, height);
                let ray = pinhole_ray_dir(nx as f32 + 0.5, ny as f32 + 0.5, fx, fy, cx, cy);
                rays[k] = ray;
                points[k] = ray * d;
            }
            let v_points = points_to_normal_vjp(&points, v_n);
            for (k, &(nx, ny)) in nbrs.iter().enumerate() {
                let g = v_points[k].dot(&rays[k]);
                if g.is_finite() && g != 0.0 {
                    v_ray_depth[ny as usize * width + nx as usize] += g;
                }
            }
        }
    }
}

/// Pin per-pixel validity for DepthNormalSup: alpha/`has_mask` plus saturation.
///
/// `mask = has_mask ? ref_alpha : true`, then cleared when
/// `saturation_threshold > 0` and both RGB mins are strictly above the
/// threshold (`per_pixel_losses.slang`). Writes `out` length `n` bools.
#[inline]
pub fn depth_normal_pixel_valid_from_saturation(
    render_rgb: &[[f32; 3]],
    ref_rgb: &[[f32; 3]],
    saturation_threshold: f32,
    alpha_mask: Option<&[bool]>,
    out: &mut [bool],
) {
    let n = out.len();
    assert_eq!(render_rgb.len(), n);
    assert_eq!(ref_rgb.len(), n);
    if let Some(alpha) = alpha_mask {
        assert_eq!(alpha.len(), n);
    }
    for i in 0..n {
        let mut mask = alpha_mask.map_or(true, |a| a[i]);
        if saturation_threshold > 0.0 {
            let a = render_rgb[i];
            let b = ref_rgb[i];
            if a[0] > saturation_threshold
                && a[1] > saturation_threshold
                && a[2] > saturation_threshold
                && b[0] > saturation_threshold
                && b[1] > saturation_threshold
                && b[2] > saturation_threshold
            {
                mask = false;
            }
        }
        out[i] = mask;
    }
}

/// DepthNormalSup mean loss + analytic cotangents on unnormalized inputs.
///
/// `depth_normals` / `ref_normals` are packed XYZ. Writes `v_depth_normals` and
/// `v_ref_normals` (same layout; zeroed first). Invalid GT or zero-length
/// predicted normals are masked out of the mean. No per-pixel scratch Vecs:
/// unit normals are recomputed on the VJP pass (512 MiB managed payload).
pub fn depth_normal_supervision(
    depth_normals: &[f32],
    ref_normals: &[f32],
    weight: f32,
    v_depth_normals: &mut [f32],
    v_ref_normals: &mut [f32],
) -> f32 {
    depth_normal_supervision_with_pixel_valid(
        depth_normals,
        ref_normals,
        weight,
        None,
        v_depth_normals,
        v_ref_normals,
    )
}

/// [`depth_normal_supervision`] with optional pin pixel mask (alpha/saturation).
///
/// `pixel_valid[i] == false` excludes the pixel from the mean and leaves zero
/// cotangents (pin `normal_mask &= mask`). `None` means all pixels eligible.
pub fn depth_normal_supervision_with_pixel_valid(
    depth_normals: &[f32],
    ref_normals: &[f32],
    weight: f32,
    pixel_valid: Option<&[bool]>,
    v_depth_normals: &mut [f32],
    v_ref_normals: &mut [f32],
) -> f32 {
    assert_eq!(depth_normals.len(), ref_normals.len());
    assert_eq!(depth_normals.len() % 3, 0);
    assert_eq!(v_depth_normals.len(), depth_normals.len());
    assert_eq!(v_ref_normals.len(), ref_normals.len());
    let n_pix = depth_normals.len() / 3;
    if let Some(m) = pixel_valid {
        assert_eq!(m.len(), n_pix);
    }
    v_depth_normals.fill(0.0);
    v_ref_normals.fill(0.0);
    if weight <= 0.0 {
        return 0.0;
    }
    let mut raw_sum = 0.0f64;
    let mut mask_total = 0.0f64;

    for i in 0..n_pix {
        if !pixel_ok(pixel_valid, i) {
            continue;
        }
        let (d, r) = packed_pair(depth_normals, ref_normals, i);
        let Some((du, ru)) = unit_pair(d, r) else {
            continue;
        };
        raw_sum += f64::from(weight) * f64::from(normal_loss(du, ru));
        mask_total += 1.0;
    }
    if mask_total <= 0.0 {
        return 0.0;
    }
    let loss = (raw_sum / mask_total) as f32;
    let d_per = weight / mask_total as f32;
    for i in 0..n_pix {
        if !pixel_ok(pixel_valid, i) {
            continue;
        }
        let (d, r) = packed_pair(depth_normals, ref_normals, i);
        let Some((du, ru)) = unit_pair(d, r) else {
            continue;
        };
        let (vd_u, vr_u) = normal_loss_vjp(du, ru, d_per);
        let vd = normalize_normal_vjp(d, vd_u);
        let vr = normalize_normal_vjp(r, vr_u);
        let o = i * 3;
        if vd.x.is_finite() {
            v_depth_normals[o] = vd.x;
        }
        if vd.y.is_finite() {
            v_depth_normals[o + 1] = vd.y;
        }
        if vd.z.is_finite() {
            v_depth_normals[o + 2] = vd.z;
        }
        if vr.x.is_finite() {
            v_ref_normals[o] = vr.x;
        }
        if vr.y.is_finite() {
            v_ref_normals[o + 1] = vr.y;
        }
        if vr.z.is_finite() {
            v_ref_normals[o + 2] = vr.z;
        }
    }
    loss
}

#[inline]
fn pixel_ok(pixel_valid: Option<&[bool]>, i: usize) -> bool {
    pixel_valid.is_none_or(|m| m[i])
}

#[inline]
fn packed_pair(
    depth_normals: &[f32],
    ref_normals: &[f32],
    i: usize,
) -> (Vector3<f32>, Vector3<f32>) {
    let o = i * 3;
    (
        Vector3::new(depth_normals[o], depth_normals[o + 1], depth_normals[o + 2]),
        Vector3::new(ref_normals[o], ref_normals[o + 1], ref_normals[o + 2]),
    )
}

#[inline]
fn unit_pair(d: Vector3<f32>, r: Vector3<f32>) -> Option<(Vector3<f32>, Vector3<f32>)> {
    let mut normal_mask = gt_normal_valid(r);
    let mut depth_mask = true;
    let du = normalize_normal(d, &mut depth_mask);
    let ru = normalize_normal(r, &mut normal_mask);
    if depth_mask && normal_mask {
        Some((du, ru))
    } else {
        None
    }
}

/// DepthNormalSup folded through ray-depth → normal (single plane).
///
/// Writes `v_ray_depth` and `v_ref_normals` (caller-sized; zeroed). Returns the
/// scalar loss. Optional `pixel_valid` applies the pin saturation/alpha mask.
pub fn depth_normal_supervision_from_ray_depth(
    ray_depth: &[f32],
    ref_normals: &[f32],
    height: usize,
    width: usize,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    weight: f32,
    depth_normals_scratch: &mut [f32],
    v_depth_normals_scratch: &mut [f32],
    v_ray_depth: &mut [f32],
    v_ref_normals: &mut [f32],
) -> f32 {
    depth_normal_supervision_from_ray_depth_with_pixel_valid(
        ray_depth,
        ref_normals,
        height,
        width,
        fx,
        fy,
        cx,
        cy,
        weight,
        None,
        depth_normals_scratch,
        v_depth_normals_scratch,
        v_ray_depth,
        v_ref_normals,
    )
}

/// [`depth_normal_supervision_from_ray_depth`] with optional pin pixel mask.
#[allow(clippy::too_many_arguments)]
pub fn depth_normal_supervision_from_ray_depth_with_pixel_valid(
    ray_depth: &[f32],
    ref_normals: &[f32],
    height: usize,
    width: usize,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    weight: f32,
    pixel_valid: Option<&[bool]>,
    depth_normals_scratch: &mut [f32],
    v_depth_normals_scratch: &mut [f32],
    v_ray_depth: &mut [f32],
    v_ref_normals: &mut [f32],
) -> f32 {
    assert_eq!(ray_depth.len(), height * width);
    assert_eq!(ref_normals.len(), height * width * 3);
    assert_eq!(depth_normals_scratch.len(), height * width * 3);
    assert_eq!(v_depth_normals_scratch.len(), height * width * 3);
    assert_eq!(v_ray_depth.len(), height * width);
    assert_eq!(v_ref_normals.len(), height * width * 3);
    v_ray_depth.fill(0.0);
    ray_depth_to_normals_pinhole(
        ray_depth,
        height,
        width,
        fx,
        fy,
        cx,
        cy,
        depth_normals_scratch,
    );
    let loss = depth_normal_supervision_with_pixel_valid(
        depth_normals_scratch,
        ref_normals,
        weight,
        pixel_valid,
        v_depth_normals_scratch,
        v_ref_normals,
    );
    ray_depth_to_normals_pinhole_vjp(
        ray_depth,
        v_depth_normals_scratch,
        height,
        width,
        fx,
        fy,
        cx,
        cy,
        v_ray_depth,
    );
    loss
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_normals(ns: &[[f32; 3]]) -> Vec<f32> {
        ns.iter().flat_map(|n| [n[0], n[1], n[2]]).collect()
    }

    #[test]
    fn gt_normal_valid_rejects_sentinel() {
        assert!(!gt_normal_valid(Vector3::new(-1.0, -1.0, -1.0)));
        assert!(gt_normal_valid(Vector3::new(0.0, 0.0, 1.0)));
        assert!(!gt_normal_valid(Vector3::zeros()));
    }

    #[test]
    fn identical_unit_normals_zero_loss() {
        let n = pack_normals(&[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
        let mut vd = vec![0.0; 6];
        let mut vr = vec![0.0; 6];
        let loss = depth_normal_supervision(&n, &n, 0.1, &mut vd, &mut vr);
        // Pin floors sqrt(max(c,1e-12)) so perfect match is weight*1e-6, not 0.
        assert!((loss - 0.1 * 1e-6).abs() < 1e-12, "loss={loss}");
    }

    #[test]
    fn invalid_ref_excluded_from_mean() {
        let depth = pack_normals(&[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
        let refer = pack_normals(&[[-1.0, -1.0, -1.0], [0.0, 0.0, 1.0]]);
        let mut vd = vec![1.0; 6];
        let mut vr = vec![1.0; 6];
        let loss = depth_normal_supervision(&depth, &refer, 1.0, &mut vd, &mut vr);
        assert!((loss - 1e-6).abs() < 1e-12, "loss={loss}");
        assert_eq!(&vd[0..3], &[0.0, 0.0, 0.0]);
        assert_eq!(&vr[0..3], &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn pixel_valid_saturation_excludes_like_pin_mask() {
        let depth = pack_normals(&[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
        let refer = pack_normals(&[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
        let render_rgb = [[0.99, 0.99, 0.99], [0.1, 0.1, 0.1]];
        let ref_rgb = [[0.99, 0.99, 0.99], [0.2, 0.2, 0.2]];
        let mut pixel_valid = [false; 2];
        depth_normal_pixel_valid_from_saturation(
            &render_rgb,
            &ref_rgb,
            0.98,
            None,
            &mut pixel_valid,
        );
        assert_eq!(pixel_valid, [false, true]);
        let mut vd = vec![1.0; 6];
        let mut vr = vec![1.0; 6];
        let loss = depth_normal_supervision_with_pixel_valid(
            &depth,
            &refer,
            1.0,
            Some(&pixel_valid),
            &mut vd,
            &mut vr,
        );
        assert!((loss - 1e-6).abs() < 1e-12, "loss={loss}");
        assert_eq!(&vd[0..3], &[0.0, 0.0, 0.0]);
        assert_eq!(&vr[0..3], &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn normal_loss_vjp_matches_finite_diff() {
        let a = Vector3::new(0.2, -0.5, 0.8).normalize();
        let b = Vector3::new(-0.3, 0.1, 0.9).normalize();
        let (va, vb) = normal_loss_vjp(a, b, 1.0);
        let eps = 1e-3f32;
        for i in 0..3 {
            let mut ap = a;
            let mut am = a;
            ap[i] += eps;
            am[i] -= eps;
            let fd = (normal_loss(ap, b) - normal_loss(am, b)) / (2.0 * eps);
            assert!(
                (va[i] - fd).abs() < 2e-3,
                "a[{i}]: analytic={} fd={}",
                va[i],
                fd
            );
            let mut bp = b;
            let mut bm = b;
            bp[i] += eps;
            bm[i] -= eps;
            let fd = (normal_loss(a, bp) - normal_loss(a, bm)) / (2.0 * eps);
            assert!(
                (vb[i] - fd).abs() < 2e-3,
                "b[{i}]: analytic={} fd={}",
                vb[i],
                fd
            );
        }
    }

    #[test]
    fn constant_ray_depth_normals_are_unit_and_inward() {
        // Constant ray-depth is a sphere about the camera; pin does not flip
        // orientation, so normals face approximately −ray.
        let h = 5usize;
        let w = 5usize;
        let depth = vec![2.0f32; h * w];
        let mut normals = vec![0.0f32; h * w * 3];
        let fx = 10.0f32;
        let fy = 10.0f32;
        let cx = 2.0f32;
        let cy = 2.0f32;
        ray_depth_to_normals_pinhole(&depth, h, w, fx, fy, cx, cy, &mut normals);
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let o = (y * w + x) * 3;
                let n = Vector3::new(normals[o], normals[o + 1], normals[o + 2]);
                assert!((n.norm() - 1.0).abs() < 1e-4, "‖n‖={}", n.norm());
                let ray = pinhole_ray_dir(x as f32 + 0.5, y as f32 + 0.5, fx, fy, cx, cy);
                assert!(
                    n.dot(&ray) < -0.95,
                    "n={n:?} ray={ray:?} dot={}",
                    n.dot(&ray)
                );
            }
        }
        assert_eq!(&normals[0..3], &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn zero_neighbor_depth_yields_zero_normal() {
        let h = 5usize;
        let w = 5usize;
        let mut depth = vec![2.0f32; h * w];
        depth[2 * w + 1] = 0.0; // left of center
        let mut normals = vec![1.0f32; h * w * 3];
        ray_depth_to_normals_pinhole(&depth, h, w, 10.0, 10.0, 2.0, 2.0, &mut normals);
        let o = (2 * w + 2) * 3;
        assert_eq!(&normals[o..o + 3], &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn d2n_vjp_matches_finite_diff_on_scalar_probe() {
        let h = 5usize;
        let w = 5usize;
        let mut depth = vec![1.5f32; h * w];
        depth[2 * w + 2] = 1.7;
        depth[2 * w + 3] = 1.4;
        let fx = 8.0f32;
        let fy = 8.0f32;
        let cx = 2.0f32;
        let cy = 2.0f32;
        let mut n0 = vec![0.0f32; h * w * 3];
        ray_depth_to_normals_pinhole(&depth, h, w, fx, fy, cx, cy, &mut n0);
        // Probe loss = sum of normal.z at interior center.
        let center = (2 * w + 2) * 3 + 2;
        let mut v_n = vec![0.0f32; h * w * 3];
        v_n[center] = 1.0;
        let mut v_d = vec![0.0f32; h * w];
        ray_depth_to_normals_pinhole_vjp(&depth, &v_n, h, w, fx, fy, cx, cy, &mut v_d);
        let eps = 1e-3f32;
        for idx in [2 * w + 1, 2 * w + 3, 1 * w + 2, 3 * w + 2, 2 * w + 2] {
            let mut dp = depth.clone();
            let mut dm = depth.clone();
            dp[idx] += eps;
            dm[idx] -= eps;
            let mut np = vec![0.0f32; h * w * 3];
            let mut nm = vec![0.0f32; h * w * 3];
            ray_depth_to_normals_pinhole(&dp, h, w, fx, fy, cx, cy, &mut np);
            ray_depth_to_normals_pinhole(&dm, h, w, fx, fy, cx, cy, &mut nm);
            let fd = (np[center] - nm[center]) / (2.0 * eps);
            assert!(
                (v_d[idx] - fd).abs() < 5e-3,
                "idx={idx} analytic={} fd={}",
                v_d[idx],
                fd
            );
        }
    }

    #[test]
    fn folded_supervision_vjp_finite_diff_and_invalid_pixel() {
        let h = 5usize;
        let w = 5usize;
        let mut depth = vec![2.0f32; h * w];
        for (i, d) in depth.iter_mut().enumerate() {
            *d = 1.5 + 0.02 * (i as f32);
        }
        // Valid GT ≈ +Z except one sentinel.
        let mut refer = vec![0.0f32; h * w * 3];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 3;
                if x == 1 && y == 1 {
                    refer[o] = -1.0;
                    refer[o + 1] = -1.0;
                    refer[o + 2] = -1.0;
                } else {
                    refer[o + 2] = 1.0;
                }
            }
        }
        let mut scratch_n = vec![0.0f32; h * w * 3];
        let mut scratch_vn = vec![0.0f32; h * w * 3];
        let mut v_depth = vec![0.0f32; h * w];
        let mut v_ref = vec![0.0f32; h * w * 3];
        let loss0 = depth_normal_supervision_from_ray_depth(
            &depth,
            &refer,
            h,
            w,
            10.0,
            10.0,
            2.0,
            2.0,
            0.25,
            &mut scratch_n,
            &mut scratch_vn,
            &mut v_depth,
            &mut v_ref,
        );
        assert!(loss0.is_finite());
        // Invalid GT pixel: no ref cotangent.
        let o_bad = (1 * w + 1) * 3;
        assert_eq!(&v_ref[o_bad..o_bad + 3], &[0.0, 0.0, 0.0]);

        let eps = 1e-3f32;
        let idx = 2 * w + 2;
        let mut dp = depth.clone();
        let mut dm = depth.clone();
        dp[idx] += eps;
        dm[idx] -= eps;
        let mut sn = vec![0.0f32; h * w * 3];
        let mut svn = vec![0.0f32; h * w * 3];
        let mut vd = vec![0.0f32; h * w];
        let mut vr = vec![0.0f32; h * w * 3];
        let lp = depth_normal_supervision_from_ray_depth(
            &dp, &refer, h, w, 10.0, 10.0, 2.0, 2.0, 0.25, &mut sn, &mut svn, &mut vd, &mut vr,
        );
        let lm = depth_normal_supervision_from_ray_depth(
            &dm, &refer, h, w, 10.0, 10.0, 2.0, 2.0, 0.25, &mut sn, &mut svn, &mut vd, &mut vr,
        );
        let fd = (lp - lm) / (2.0 * eps);
        assert!(
            (v_depth[idx] - fd).abs() < 5e-3,
            "analytic={} fd={} loss0={loss0}",
            v_depth[idx],
            fd
        );
    }
}
