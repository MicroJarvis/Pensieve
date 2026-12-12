//! CPU VJP for fused PPISP (`no_crf_no_vig`) + RGB bilagrid (`type=ppisp`, C=9).
//!
//! Ports `apply_exposure_bwd` / `apply_color_correction_ppisp_bwd` /
//! `compute_homography` (+ bwd) from BilagridPpispMath{,Bwd}.cuh and the
//! uniform-sample BwdV1 RGB/grid scatter path. Clamp stays false; pix/center
//! unused. Does not claim Adam/TV/world grads.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
use nalgebra::{Matrix2, Matrix3, Vector2, Vector3};
use std::f32::consts::LN_2;

const LN2: f32 = LN_2;
const K_COLOR_NORM_MIN_Z: f32 = 0.0001;
const K_C2G: [f32; 3] = [0.299, 0.587, 0.114];
/// ZCA 2×2 blocks (row-major) matching BilagridPpispMath.cuh COLOR_PINV_BLOCKS.
const COLOR_PINV_BLOCKS: [[[f32; 2]; 2]; 4] = [
    [[0.0480542, -0.0043631], [-0.0043631, 0.0481283]],
    [[0.0580570, -0.0179872], [-0.0179872, 0.0431061]],
    [[0.0433336, -0.0180537], [-0.0180537, 0.0580500]],
    [[0.0128369, -0.0034654], [-0.0034654, 0.0128158]],
];

#[derive(Clone, Copy, Debug, Default)]
pub struct ColorPpispParams {
    pub b: [f32; 2],
    pub r: [f32; 2],
    pub g: [f32; 2],
    pub n: [f32; 2],
}

impl ColorPpispParams {
    pub fn from_nine(params: &[f32; 9]) -> (f32, Self) {
        (
            params[0],
            Self {
                b: [params[1], params[2]],
                r: [params[3], params[4]],
                g: [params[5], params[6]],
                n: [params[7], params[8]],
            },
        )
    }

    pub fn to_tail(self) -> [f32; 8] {
        [
            self.b[0], self.b[1], self.r[0], self.r[1], self.g[0], self.g[1], self.n[0], self.n[1],
        ]
    }
}

#[inline]
fn mat2(block: [[f32; 2]; 2]) -> Matrix2<f32> {
    Matrix2::new(block[0][0], block[0][1], block[1][0], block[1][1])
}

/// Forward exposure: `rgb_out = rgb_in * exp2(exposure)`.
#[inline]
pub fn apply_exposure(rgb_in: [f32; 3], exposure: f32) -> [f32; 3] {
    let f = (exposure as f64).exp2() as f32;
    [rgb_in[0] * f, rgb_in[1] * f, rgb_in[2] * f]
}

/// Backward exposure. Computes `grad_exposure` before writing `grad_rgb_in`.
#[inline]
pub fn apply_exposure_bwd(
    rgb_in: [f32; 3],
    exposure: f32,
    grad_rgb_out: [f32; 3],
) -> ([f32; 3], f32) {
    let factor = (exposure as f64).exp2() as f32;
    let rgb_out = [rgb_in[0] * factor, rgb_in[1] * factor, rgb_in[2] * factor];
    let grad_exposure = (grad_rgb_out[0] * rgb_out[0]
        + grad_rgb_out[1] * rgb_out[1]
        + grad_rgb_out[2] * rgb_out[2])
        * LN2;
    let grad_rgb_in = [
        grad_rgb_out[0] * factor,
        grad_rgb_out[1] * factor,
        grad_rgb_out[2] * factor,
    ];
    (grad_rgb_in, grad_exposure)
}

fn compute_homography(color: &ColorPpispParams) -> Matrix3<f32> {
    let bd = mat2(COLOR_PINV_BLOCKS[0]) * Vector2::new(color.b[0], color.b[1]);
    let rd = mat2(COLOR_PINV_BLOCKS[1]) * Vector2::new(color.r[0], color.r[1]);
    let gd = mat2(COLOR_PINV_BLOCKS[2]) * Vector2::new(color.g[0], color.g[1]);
    let nd = mat2(COLOR_PINV_BLOCKS[3]) * Vector2::new(color.n[0], color.n[1]);

    let t_b = Vector3::new(bd.x, bd.y, 1.0);
    let t_r = Vector3::new(1.0 + rd.x, rd.y, 1.0);
    let t_g = Vector3::new(gd.x, 1.0 + gd.y, 1.0);
    let t_gray = Vector3::new(1.0 / 3.0 + nd.x, 1.0 / 3.0 + nd.y, 1.0);

    let t = Matrix3::new(
        t_b.x, t_r.x, t_g.x, t_b.y, t_r.y, t_g.y, t_b.z, t_r.z, t_g.z,
    );
    let skew = Matrix3::new(
        0.0, -t_gray.z, t_gray.y, t_gray.z, 0.0, -t_gray.x, -t_gray.y, t_gray.x, 0.0,
    );
    let m = skew * t;
    let r0 = m.row(0).transpose();
    let r1 = m.row(1).transpose();
    let r2 = m.row(2).transpose();
    let mut lambda = r0.cross(&r1);
    let mut n2 = lambda.dot(&lambda);
    if n2 < 1.0e-20 {
        lambda = r0.cross(&r2);
        n2 = lambda.dot(&lambda);
        if n2 < 1.0e-20 {
            lambda = r1.cross(&r2);
        }
    }
    let s_inv = Matrix3::new(-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
    let d = Matrix3::new(lambda.x, 0.0, 0.0, 0.0, lambda.y, 0.0, 0.0, 0.0, lambda.z);
    let mut h = t * d * s_inv;
    let s = h[(2, 2)];
    if s.abs() > 1.0e-20 {
        h *= 1.0 / s;
    }
    h
}

fn compute_homography_bwd(color: &ColorPpispParams, grad_h: Matrix3<f32>) -> ColorPpispParams {
    let zca_b = mat2(COLOR_PINV_BLOCKS[0]);
    let zca_r = mat2(COLOR_PINV_BLOCKS[1]);
    let zca_g = mat2(COLOR_PINV_BLOCKS[2]);
    let zca_n = mat2(COLOR_PINV_BLOCKS[3]);
    let b_lat = Vector2::new(color.b[0], color.b[1]);
    let r_lat = Vector2::new(color.r[0], color.r[1]);
    let g_lat = Vector2::new(color.g[0], color.g[1]);
    let n_lat = Vector2::new(color.n[0], color.n[1]);
    let bd = zca_b * b_lat;
    let rd = zca_r * r_lat;
    let gd = zca_g * g_lat;
    let nd = zca_n * n_lat;
    let t_b = Vector3::new(bd.x, bd.y, 1.0);
    let t_r = Vector3::new(1.0 + rd.x, rd.y, 1.0);
    let t_g = Vector3::new(gd.x, 1.0 + gd.y, 1.0);
    let t_gray = Vector3::new(1.0 / 3.0 + nd.x, 1.0 / 3.0 + nd.y, 1.0);
    let t = Matrix3::new(
        t_b.x, t_r.x, t_g.x, t_b.y, t_r.y, t_g.y, t_b.z, t_r.z, t_g.z,
    );
    let skew = Matrix3::new(
        0.0, -t_gray.z, t_gray.y, t_gray.z, 0.0, -t_gray.x, -t_gray.y, t_gray.x, 0.0,
    );
    let m = skew * t;
    let r0 = Vector3::new(m[(0, 0)], m[(0, 1)], m[(0, 2)]);
    let r1 = Vector3::new(m[(1, 0)], m[(1, 1)], m[(1, 2)]);
    let r2 = Vector3::new(m[(2, 0)], m[(2, 1)], m[(2, 2)]);
    let mut lambda = r0.cross(&r1);
    let mut n2 = lambda.dot(&lambda);
    let mut branch = 0u8;
    if n2 < 1.0e-20 {
        lambda = r0.cross(&r2);
        n2 = lambda.dot(&lambda);
        if n2 < 1.0e-20 {
            lambda = r1.cross(&r2);
            branch = 2;
        } else {
            branch = 1;
        }
    }
    let s_inv = Matrix3::new(-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
    let d = Matrix3::new(lambda.x, 0.0, 0.0, 0.0, lambda.y, 0.0, 0.0, 0.0, lambda.z);
    let td = t * d;
    let h_unnorm = td * s_inv;

    // normalization bwd
    let mut grad_h_unnorm = Matrix3::zeros();
    let s = h_unnorm[(2, 2)];
    if s.abs() > 1.0e-20 {
        let inv_s = 1.0 / s;
        let inv_s2 = inv_s * inv_s;
        let mut grad_s = 0.0f32;
        for i in 0..3 {
            for j in 0..3 {
                grad_h_unnorm[(i, j)] = grad_h[(i, j)] * inv_s;
                grad_s += -grad_h[(i, j)] * h_unnorm[(i, j)] * inv_s2;
            }
        }
        grad_h_unnorm[(2, 2)] += grad_s;
    } else {
        grad_h_unnorm = grad_h;
    }

    // H = TD * S_inv
    let grad_td = grad_h_unnorm * s_inv.transpose();
    // TD = T * D
    let mut grad_t = grad_td * d.transpose();
    let grad_d = t.transpose() * grad_td;
    let grad_lambda = Vector3::new(grad_d[(0, 0)], grad_d[(1, 1)], grad_d[(2, 2)]);

    // nullspace cross bwd
    let (mut grad_r0, mut grad_r1, mut grad_r2) =
        (Vector3::zeros(), Vector3::zeros(), Vector3::zeros());
    match branch {
        0 => {
            // lambda = r0 × r1; grad_a = b × g, grad_b = g × a
            grad_r0 += r1.cross(&grad_lambda);
            grad_r1 += grad_lambda.cross(&r0);
        }
        1 => {
            grad_r0 += r2.cross(&grad_lambda);
            grad_r2 += grad_lambda.cross(&r0);
        }
        _ => {
            grad_r1 += r2.cross(&grad_lambda);
            grad_r2 += grad_lambda.cross(&r1);
        }
    }
    let mut grad_m = Matrix3::zeros();
    grad_m[(0, 0)] = grad_r0.x;
    grad_m[(0, 1)] = grad_r0.y;
    grad_m[(0, 2)] = grad_r0.z;
    grad_m[(1, 0)] = grad_r1.x;
    grad_m[(1, 1)] = grad_r1.y;
    grad_m[(1, 2)] = grad_r1.z;
    grad_m[(2, 0)] = grad_r2.x;
    grad_m[(2, 1)] = grad_r2.y;
    grad_m[(2, 2)] = grad_r2.z;

    // M = skew * T
    let grad_skew = grad_m * t.transpose();
    let grad_t_from_m = skew.transpose() * grad_m;
    grad_t += grad_t_from_m;

    let mut grad_t_gray = Vector3::zeros();
    grad_t_gray.z += -grad_skew[(0, 1)];
    grad_t_gray.y += grad_skew[(0, 2)];
    grad_t_gray.z += grad_skew[(1, 0)];
    grad_t_gray.x += -grad_skew[(1, 2)];
    grad_t_gray.y += -grad_skew[(2, 0)];
    grad_t_gray.x += grad_skew[(2, 1)];

    let grad_t_b = Vector3::new(grad_t[(0, 0)], grad_t[(1, 0)], grad_t[(2, 0)]);
    let grad_t_r = Vector3::new(grad_t[(0, 1)], grad_t[(1, 1)], grad_t[(2, 1)]);
    let grad_t_g = Vector3::new(grad_t[(0, 2)], grad_t[(1, 2)], grad_t[(2, 2)]);
    let grad_bd = Vector2::new(grad_t_b.x, grad_t_b.y);
    let grad_rd = Vector2::new(grad_t_r.x, grad_t_r.y);
    let grad_gd = Vector2::new(grad_t_g.x, grad_t_g.y);
    let grad_nd = Vector2::new(grad_t_gray.x, grad_t_gray.y);

    let grad_b_lat = zca_b.transpose() * grad_bd;
    let grad_r_lat = zca_r.transpose() * grad_rd;
    let grad_g_lat = zca_g.transpose() * grad_gd;
    let grad_n_lat = zca_n.transpose() * grad_nd;
    ColorPpispParams {
        b: [grad_b_lat.x, grad_b_lat.y],
        r: [grad_r_lat.x, grad_r_lat.y],
        g: [grad_g_lat.x, grad_g_lat.y],
        n: [grad_n_lat.x, grad_n_lat.y],
    }
}

/// Forward color correction (homography in RGI).
pub fn apply_color_correction_ppisp(rgb_in: [f32; 3], color: &ColorPpispParams) -> [f32; 3] {
    let h = compute_homography(color);
    let intensity = rgb_in[0] + rgb_in[1] + rgb_in[2];
    let rgi_in = Vector3::new(rgb_in[0], rgb_in[1], intensity);
    let rgi_out = h * rgi_in;
    let z = rgi_out.z.max(K_COLOR_NORM_MIN_Z * intensity.abs() + 1.0e-8);
    let norm = intensity / z;
    let out_r = rgi_out.x * norm;
    let out_g = rgi_out.y * norm;
    [out_r, out_g, intensity - out_r - out_g]
}

/// Backward color correction. Accumulates into `grad_color`.
pub fn apply_color_correction_ppisp_bwd(
    rgb_in: [f32; 3],
    color: &ColorPpispParams,
    grad_rgb_out: [f32; 3],
    grad_color: &mut ColorPpispParams,
) -> [f32; 3] {
    let h = compute_homography(color);
    let intensity = rgb_in[0] + rgb_in[1] + rgb_in[2];
    let rgi_in = Vector3::new(rgb_in[0], rgb_in[1], intensity);
    let rgi_out = h * rgi_in;
    let floor_z = K_COLOR_NORM_MIN_Z * intensity.abs() + 1.0e-8;
    let z = rgi_out.z.max(floor_z);
    let norm_factor = intensity / z;

    let grad_out_r = grad_rgb_out[0] - grad_rgb_out[2];
    let grad_out_g = grad_rgb_out[1] - grad_rgb_out[2];
    let mut grad_rgi_out = Vector3::new(norm_factor * grad_out_r, norm_factor * grad_out_g, 0.0);
    let grad_norm_factor = rgi_out.x * grad_out_r + rgi_out.y * grad_out_g;

    let grad_z = -grad_norm_factor * norm_factor / z;
    let w_z = if rgi_out.z > floor_z {
        1.0
    } else if rgi_out.z < floor_z {
        0.0
    } else {
        0.5
    };
    grad_rgi_out.z = w_z * grad_z;
    let sign_i = if intensity > 0.0 {
        1.0
    } else if intensity < 0.0 {
        -1.0
    } else {
        0.0
    };
    let mut grad_intensity =
        grad_rgb_out[2] + grad_norm_factor / z + (1.0 - w_z) * grad_z * K_COLOR_NORM_MIN_Z * sign_i;

    // grad_H = grad_rgi_out ⊗ rgi_in^T ; grad_rgi_in = H^T * grad_rgi_out
    let grad_h = grad_rgi_out * rgi_in.transpose();
    let grad_rgi_in = h.transpose() * grad_rgi_out;
    grad_intensity += grad_rgi_in.z;
    let grad_rgb_in = [
        grad_rgi_in.x + grad_intensity,
        grad_rgi_in.y + grad_intensity,
        grad_intensity,
    ];

    let d_color = compute_homography_bwd(color, grad_h);
    grad_color.b[0] += d_color.b[0];
    grad_color.b[1] += d_color.b[1];
    grad_color.r[0] += d_color.r[0];
    grad_color.r[1] += d_color.r[1];
    grad_color.g[0] += d_color.g[0];
    grad_color.g[1] += d_color.g[1];
    grad_color.n[0] += d_color.n[0];
    grad_color.n[1] += d_color.n[1];
    grad_rgb_in
}

/// PPISP `no_crf_no_vig` VJP: exposure then color; clamp=false (pix unused).
pub fn apply_ppisp_no_crf_no_vig_vjp(
    rgb_in: [f32; 3],
    params: &[f32; 9],
    grad_out: [f32; 3],
) -> ([f32; 3], [f32; 9]) {
    let (exposure, color) = ColorPpispParams::from_nine(params);
    let after_exp = apply_exposure(rgb_in, exposure);
    let mut grad_color = ColorPpispParams::default();
    let grad_after = apply_color_correction_ppisp_bwd(after_exp, &color, grad_out, &mut grad_color);
    let (grad_rgb_in, grad_exposure) = apply_exposure_bwd(rgb_in, exposure, grad_after);
    let tail = grad_color.to_tail();
    (
        grad_rgb_in,
        [
            grad_exposure,
            tail[0],
            tail[1],
            tail[2],
            tail[3],
            tail[4],
            tail[5],
            tail[6],
            tail[7],
        ],
    )
}

#[inline]
fn grid_at(
    grid: &[f32],
    ncam: usize,
    l: usize,
    gh: usize,
    gw: usize,
    cam: usize,
    z: usize,
    y: usize,
    x: usize,
    c: usize,
) -> f32 {
    debug_assert!(cam < ncam && z < l && y < gh && x < gw && c < 9);
    let idx = ((((cam * l + z) * gh + y) * gw + x) * 9) + c;
    grid[idx]
}

#[inline]
fn image_grad_add(
    out: &mut [f32],
    _layers: usize,
    gh: usize,
    gw: usize,
    z: usize,
    y: usize,
    x: usize,
    c: usize,
    v: f32,
) {
    if !v.is_finite() || v == 0.0 {
        return;
    }
    let idx = (((z * gh + y) * gw + x) * 9) + c;
    out[idx] += v;
}

/// Trilinear sample of 9 PPISP channels from a full camera grid.
fn sample_ppisp_params(
    grid: &[f32],
    ncam: usize,
    l: usize,
    gh: usize,
    gw: usize,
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
) -> [f32; 9] {
    let mut params = [0.0f32; 9];
    for ci in 0..9 {
        let v000 = grid_at(
            grid,
            ncam,
            l,
            gh,
            gw,
            cam,
            z0 as usize,
            y0 as usize,
            x0 as usize,
            ci,
        );
        let v001 = grid_at(
            grid,
            ncam,
            l,
            gh,
            gw,
            cam,
            z0 as usize,
            y0 as usize,
            x1 as usize,
            ci,
        );
        let v010 = grid_at(
            grid,
            ncam,
            l,
            gh,
            gw,
            cam,
            z0 as usize,
            y1 as usize,
            x0 as usize,
            ci,
        );
        let v011 = grid_at(
            grid,
            ncam,
            l,
            gh,
            gw,
            cam,
            z0 as usize,
            y1 as usize,
            x1 as usize,
            ci,
        );
        let v100 = grid_at(
            grid,
            ncam,
            l,
            gh,
            gw,
            cam,
            z1 as usize,
            y0 as usize,
            x0 as usize,
            ci,
        );
        let v101 = grid_at(
            grid,
            ncam,
            l,
            gh,
            gw,
            cam,
            z1 as usize,
            y0 as usize,
            x1 as usize,
            ci,
        );
        let v110 = grid_at(
            grid,
            ncam,
            l,
            gh,
            gw,
            cam,
            z1 as usize,
            y1 as usize,
            x0 as usize,
            ci,
        );
        let v111 = grid_at(
            grid,
            ncam,
            l,
            gh,
            gw,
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
        params[ci] = c0 * (1.0 - fz) + c1 * fz;
    }
    params
}

/// RGB bilagrid type=ppisp C=9 VJP for B=1.
///
/// `grid_full` is `[Ncam,L,gH,gW,9]`; `image_grad` out is `[1,L,gH,gW,9]`.
/// Returns `(intermediate_rgb_cotan [H*W*3], image_grad)`.
pub fn rgb_bilagrid_ppisp_vjp(
    q_rgb: &[f32],
    fwd_pre_rgb: &[f32],
    grid_full: &[f32],
    cam_index: i32,
    height: usize,
    width: usize,
    ncam: usize,
    layers: usize,
    grid_h: usize,
    grid_w: usize,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(q_rgb.len(), height * width * 3);
    let q_pixels = q_rgb.as_chunks::<3>().0;
    rgb_bilagrid_ppisp_vjp_from(
        |index| q_pixels[index],
        fwd_pre_rgb,
        grid_full,
        cam_index,
        height,
        width,
        ncam,
        layers,
        grid_h,
        grid_w,
    )
}

pub(crate) fn rgb_bilagrid_ppisp_vjp_from(
    read_cotangent: impl Fn(usize) -> [f32; 3],
    fwd_pre_rgb: &[f32],
    grid_full: &[f32],
    cam_index: i32,
    height: usize,
    width: usize,
    ncam: usize,
    layers: usize,
    grid_h: usize,
    grid_w: usize,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(fwd_pre_rgb.len(), height * width * 3);
    assert_eq!(grid_full.len(), ncam * layers * grid_h * grid_w * 9);
    let cam = cam_index.clamp(0, (ncam as i32) - 1) as usize;
    let mut intermediate = vec![0.0f32; height * width * 3];
    let mut image_grad = vec![0.0f32; layers * grid_h * grid_w * 9];
    let l_m1 = (layers - 1) as f32;
    let w_m1 = (width - 1) as f32;
    let h_m1 = (height - 1) as f32;
    let gw_m1 = (grid_w - 1) as f32;
    let gh_m1 = (grid_h - 1) as f32;

    for hi in 0..height {
        for wi in 0..width {
            let pix = hi * width + wi;
            let base = pix * 3;
            let sr = fwd_pre_rgb[base];
            let sg = fwd_pre_rgb[base + 1];
            let sb = fwd_pre_rgb[base + 2];
            let [dr, dg, db] = read_cotangent(pix);
            if dr == 0.0 && dg == 0.0 && db == 0.0 {
                continue;
            }
            let x = (wi as f32) / w_m1 * gw_m1;
            let y = (hi as f32) / h_m1 * gh_m1;
            let gz_raw = K_C2G[0] * sr + K_C2G[1] * sg + K_C2G[2] * sb;
            let gz = gz_raw.clamp(0.0, 1.0);
            let gz_in_range = (0.0..=1.0).contains(&gz_raw);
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

            let params = sample_ppisp_params(
                grid_full, ncam, layers, grid_h, grid_w, cam, x0, y0, z0, x1, y1, z1, fx, fy, fz,
            );
            let rgb = [sr, sg, sb];
            let (exposure, color) = ColorPpispParams::from_nine(&params);
            let after_exp = apply_exposure(rgb, exposure);
            let mut grad_color = ColorPpispParams::default();
            let mut grad_rgb =
                apply_color_correction_ppisp_bwd(after_exp, &color, [dr, dg, db], &mut grad_color);
            let (grad_rgb2, grad_exposure) = apply_exposure_bwd(rgb, exposure, grad_rgb);
            grad_rgb = grad_rgb2;
            let grad_params = [
                grad_exposure,
                grad_color.b[0],
                grad_color.b[1],
                grad_color.r[0],
                grad_color.r[1],
                grad_color.g[0],
                grad_color.g[1],
                grad_color.n[0],
                grad_color.n[1],
            ];

            let corners: [(i32, i32, i32, f32); 8] = [
                (x0, y0, z0, (1.0 - fx) * (1.0 - fy) * (1.0 - fz)),
                (x1, y0, z0, fx * (1.0 - fy) * (1.0 - fz)),
                (x0, y1, z0, (1.0 - fx) * fy * (1.0 - fz)),
                (x1, y1, z0, fx * fy * (1.0 - fz)),
                (x0, y0, z1, (1.0 - fx) * (1.0 - fy) * fz),
                (x1, y0, z1, fx * (1.0 - fy) * fz),
                (x0, y1, z1, (1.0 - fx) * fy * fz),
                (x1, y1, z1, fx * fy * fz),
            ];
            for &(cx, cy, cz, w) in &corners {
                for ci in 0..9 {
                    image_grad_add(
                        &mut image_grad,
                        layers,
                        grid_h,
                        grid_w,
                        cz as usize,
                        cy as usize,
                        cx as usize,
                        ci,
                        w * grad_params[ci],
                    );
                }
            }

            let dwdz = [
                -(1.0 - fx) * (1.0 - fy),
                -fx * (1.0 - fy),
                -(1.0 - fx) * fy,
                -fx * fy,
                (1.0 - fx) * (1.0 - fy),
                fx * (1.0 - fy),
                (1.0 - fx) * fy,
                fx * fy,
            ];
            let corner_xyz = [
                (x0, y0, z0),
                (x1, y0, z0),
                (x0, y1, z0),
                (x1, y1, z0),
                (x0, y0, z1),
                (x1, y0, z1),
                (x0, y1, z1),
                (x1, y1, z1),
            ];
            let mut gz_grad = 0.0f32;
            for (corner, &wdz) in corner_xyz.iter().zip(dwdz.iter()) {
                let (cx, cy, cz) = *corner;
                let mut trilerp = 0.0f32;
                for ci in 0..9 {
                    let v = grid_at(
                        grid_full,
                        ncam,
                        layers,
                        grid_h,
                        grid_w,
                        cam,
                        cz as usize,
                        cy as usize,
                        cx as usize,
                        ci,
                    );
                    trilerp += v * grad_params[ci];
                }
                gz_grad += wdz * l_m1 * trilerp;
            }
            if !gz_in_range {
                gz_grad = 0.0;
            }
            grad_rgb[0] += K_C2G[0] * gz_grad;
            grad_rgb[1] += K_C2G[1] * gz_grad;
            grad_rgb[2] += K_C2G[2] * gz_grad;
            for c in 0..3 {
                intermediate[base + c] = if grad_rgb[c].is_finite() {
                    grad_rgb[c]
                } else {
                    0.0
                };
            }
        }
    }
    (intermediate, image_grad)
}

/// Appearance-stage PPISP table VJP over an HxW image (B=1).
///
/// Returns `(raw_rgb_cotan, ppisp_grads_delta [Ncam*9])`. Ts cotan is identity.
pub fn appearance_ppisp_no_crf_no_vig_vjp(
    raw_rgb: &[f32],
    grad_rgb_out: &[f32],
    ppisp_params: &[f32],
    cam_index: i32,
    height: usize,
    width: usize,
    ncam: usize,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(raw_rgb.len(), height * width * 3);
    assert_eq!(grad_rgb_out.len(), height * width * 3);
    assert_eq!(ppisp_params.len(), ncam * 9);
    let cam = cam_index.clamp(0, (ncam as i32) - 1) as usize;
    let mut raw_cotan = vec![0.0f32; height * width * 3];
    let mut delta = vec![0.0f32; ncam * 9];
    let mut params = [0.0f32; 9];
    params.copy_from_slice(&ppisp_params[cam * 9..cam * 9 + 9]);
    for pix in 0..(height * width) {
        let base = pix * 3;
        let rgb = [raw_rgb[base], raw_rgb[base + 1], raw_rgb[base + 2]];
        let gout = [
            grad_rgb_out[base],
            grad_rgb_out[base + 1],
            grad_rgb_out[base + 2],
        ];
        if gout[0] == 0.0 && gout[1] == 0.0 && gout[2] == 0.0 {
            continue;
        }
        let (gin, gparams) = apply_ppisp_no_crf_no_vig_vjp(rgb, &params, gout);
        for c in 0..3 {
            raw_cotan[base + c] = if gin[c].is_finite() { gin[c] } else { 0.0 };
        }
        for ci in 0..9 {
            if gparams[ci].is_finite() {
                delta[cam * 9 + ci] += gparams[ci];
            }
        }
    }
    (raw_cotan, delta)
}

/// PPISP table `no_crf_no_vig` forward on one pixel.
#[inline]
pub fn apply_ppisp_no_crf_no_vig_pixel(rgb_in: [f32; 3], params: &[f32; 9]) -> [f32; 3] {
    let (exposure, color) = ColorPpispParams::from_nine(params);
    apply_color_correction_ppisp(apply_exposure(rgb_in, exposure), &color)
}

/// RGB bilagrid `type=ppisp` forward (B=1). Writes `out` from `fwd_pre_rgb`.
pub fn rgb_bilagrid_ppisp_forward(
    fwd_pre_rgb: &[f32],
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
    assert_eq!(fwd_pre_rgb.len(), height * width * 3);
    assert_eq!(out.len(), height * width * 3);
    let input = fwd_pre_rgb.as_chunks::<3>().0;
    let output = out.as_chunks_mut::<3>().0;
    visit_rgb_bilagrid_forward(
        grid_full,
        cam_index,
        height,
        width,
        ncam,
        layers,
        grid_h,
        grid_w,
        |index, sample| output[index] = sample.apply(input[index]),
    );
}

pub(crate) fn rgb_bilagrid_ppisp_forward_in_place(
    pixels: &mut [[f32; 3]],
    grid_full: &[f32],
    cam_index: i32,
    height: usize,
    width: usize,
    ncam: usize,
    layers: usize,
    grid_h: usize,
    grid_w: usize,
) {
    assert_eq!(pixels.len(), height * width);
    visit_rgb_bilagrid_forward(
        grid_full,
        cam_index,
        height,
        width,
        ncam,
        layers,
        grid_h,
        grid_w,
        |index, sample| pixels[index] = sample.apply(pixels[index]),
    );
}

struct RgbBilagridForwardSample<'a> {
    grid: &'a [f32],
    cameras: usize,
    layers: usize,
    grid_height: usize,
    grid_width: usize,
    camera: usize,
    x: f32,
    y: f32,
}

impl RgbBilagridForwardSample<'_> {
    fn apply(self, rgb: [f32; 3]) -> [f32; 3] {
        let [red, green, blue] = rgb;
        let gz = (K_C2G[0] * red + K_C2G[1] * green + K_C2G[2] * blue).clamp(0.0, 1.0);
        let z = gz * (self.layers - 1) as f32;
        let x0 = self.x.floor() as i32;
        let y0 = self.y.floor() as i32;
        let z0 = z.floor() as i32;
        let x1 = (x0 + 1).min(self.grid_width as i32 - 1);
        let y1 = (y0 + 1).min(self.grid_height as i32 - 1);
        let z1 = (z0 + 1).min(self.layers as i32 - 1);
        let params = sample_ppisp_params(
            self.grid,
            self.cameras,
            self.layers,
            self.grid_height,
            self.grid_width,
            self.camera,
            x0,
            y0,
            z0,
            x1,
            y1,
            z1,
            self.x - x0 as f32,
            self.y - y0 as f32,
            z - z0 as f32,
        );
        apply_ppisp_no_crf_no_vig_pixel(rgb, &params)
    }
}

fn visit_rgb_bilagrid_forward(
    grid: &[f32],
    cam_index: i32,
    height: usize,
    width: usize,
    cameras: usize,
    layers: usize,
    grid_height: usize,
    grid_width: usize,
    mut visit: impl FnMut(usize, RgbBilagridForwardSample<'_>),
) {
    assert_eq!(grid.len(), cameras * layers * grid_height * grid_width * 9);
    let camera = cam_index.clamp(0, (cameras as i32) - 1) as usize;
    let width_scale = (width - 1).max(1) as f32;
    let height_scale = (height - 1).max(1) as f32;
    let grid_width_scale = (grid_width - 1).max(1) as f32;
    let grid_height_scale = (grid_height - 1).max(1) as f32;
    for row in 0..height {
        for column in 0..width {
            visit(
                row * width + column,
                RgbBilagridForwardSample {
                    grid,
                    cameras,
                    layers,
                    grid_height,
                    grid_width,
                    camera,
                    x: column as f32 / width_scale * grid_width_scale,
                    y: row as f32 / height_scale * grid_height_scale,
                },
            );
        }
    }
}

/// Default training forward: PPISP table then RGB bilagrid (`apply_ppisp_before_bilagrid`).
pub fn fixed_appearance_forward_cpu(
    raw_rgb: &[f32],
    ppisp_params: &[f32],
    grid_full: &[f32],
    appearance_cam: i32,
    bilagrid_cam: i32,
    height: usize,
    width: usize,
    ncam: usize,
    layers: usize,
    grid_h: usize,
    grid_w: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = height * width * 3;
    let mut pre_bilagrid = vec![0.0f32; n];
    let cam = appearance_cam.clamp(0, (ncam as i32) - 1) as usize;
    let mut param9 = [0.0f32; 9];
    param9.copy_from_slice(&ppisp_params[cam * 9..cam * 9 + 9]);
    for pix in 0..(height * width) {
        let base = pix * 3;
        let rgb = [raw_rgb[base], raw_rgb[base + 1], raw_rgb[base + 2]];
        let out = apply_ppisp_no_crf_no_vig_pixel(rgb, &param9);
        pre_bilagrid[base..base + 3].copy_from_slice(&out);
    }
    let mut corrected = vec![0.0f32; n];
    rgb_bilagrid_ppisp_forward(
        &pre_bilagrid,
        grid_full,
        bilagrid_cam,
        height,
        width,
        ncam,
        layers,
        grid_h,
        grid_w,
        &mut corrected,
    );
    (pre_bilagrid, corrected)
}

/// Full fixed-appearance backward chain: bilagrid then appearance.
pub struct FixedAppearanceVjpOutput {
    pub intermediate_rgb_cotan: Vec<f32>,
    pub image_grad: Vec<f32>,
    pub raw_rgb_cotan: Vec<f32>,
    pub ppisp_grads_delta: Vec<f32>,
}

pub fn fixed_appearance_vjp_cpu(
    q_rgb: &[f32],
    fwd_pre_rgb: &[f32],
    grid_full: &[f32],
    bilagrid_cam: i32,
    raw_rgb: &[f32],
    ppisp_params: &[f32],
    appearance_cam: i32,
    height: usize,
    width: usize,
    ncam: usize,
    layers: usize,
    grid_h: usize,
    grid_w: usize,
) -> FixedAppearanceVjpOutput {
    let (intermediate, image_grad) = rgb_bilagrid_ppisp_vjp(
        q_rgb,
        fwd_pre_rgb,
        grid_full,
        bilagrid_cam,
        height,
        width,
        ncam,
        layers,
        grid_h,
        grid_w,
    );
    let (raw_rgb_cotan, ppisp_grads_delta) = appearance_ppisp_no_crf_no_vig_vjp(
        raw_rgb,
        &intermediate,
        ppisp_params,
        appearance_cam,
        height,
        width,
        ncam,
    );
    FixedAppearanceVjpOutput {
        intermediate_rgb_cotan: intermediate,
        image_grad,
        raw_rgb_cotan,
        ppisp_grads_delta,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposure_roundtrip_finite_difference() {
        let rgb = [0.2, 0.4, 0.1];
        let exp = 0.3;
        let gout = [0.5, -0.2, 0.1];
        let (gin, gexp) = apply_exposure_bwd(rgb, exp, gout);
        let eps = 1e-3f32;
        for c in 0..3 {
            let mut r = rgb;
            r[c] += eps;
            let f1 = apply_exposure(r, exp);
            r[c] -= 2.0 * eps;
            let f0 = apply_exposure(r, exp);
            let d =
                ((f1[0] - f0[0]) * gout[0] + (f1[1] - f0[1]) * gout[1] + (f1[2] - f0[2]) * gout[2])
                    / (2.0 * eps);
            assert!(
                (gin[c] - d).abs() < 2e-3,
                "rgb channel {c}: {gin:?} vs fd {d}"
            );
        }
        let f1 = apply_exposure(rgb, exp + eps);
        let f0 = apply_exposure(rgb, exp - eps);
        let d_exp =
            ((f1[0] - f0[0]) * gout[0] + (f1[1] - f0[1]) * gout[1] + (f1[2] - f0[2]) * gout[2])
                / (2.0 * eps);
        assert!((gexp - d_exp).abs() < 2e-3, "{gexp} vs {d_exp}");
    }

    #[test]
    fn ppisp_param_central_fd_matches_analytical() {
        let rgb = [0.22f32, 0.31, 0.17];
        let mut params = [0.0f32; 9];
        params[0] = 0.12;
        params[1..].copy_from_slice(&[0.02, -0.01, 0.03, 0.0, -0.02, 0.015, 0.01, -0.005]);
        let gout = [0.4f32, -0.2, 0.15];
        let (_, gparams) = apply_ppisp_no_crf_no_vig_vjp(rgb, &params, gout);
        let eps = 1e-3f32;
        let fwd = |p: [f32; 9]| {
            let (exp, color) = ColorPpispParams::from_nine(&p);
            apply_color_correction_ppisp(apply_exposure(rgb, exp), &color)
        };
        let y0 = fwd(params);
        for i in 0..9 {
            let mut p = params;
            p[i] += eps;
            let y1 = fwd(p);
            p[i] -= 2.0 * eps;
            let ym = fwd(p);
            let fd =
                ((y1[0] - ym[0]) * gout[0] + (y1[1] - ym[1]) * gout[1] + (y1[2] - ym[2]) * gout[2])
                    / (2.0 * eps);
            assert!(
                (fd - gparams[i]).abs() < 5e-3,
                "param[{i}] fd {fd} vs {}",
                gparams[i]
            );
            let _ = y0;
        }
    }
}
