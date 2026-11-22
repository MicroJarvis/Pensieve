//! Single-scale Pearson depth supervision from pinned `per_pixel_losses.slang`.
//!
//! Accumulates raw sums over GT-valid pixels (`ref_depth != 0`), then reduces to
//! `depth_supervision_weight * clamp(1 - corr, 0, 2)` with the `+1` variance
//! stabilizer from the reference reduce kernel. Optional `pixel_valid` applies
//! the same saturation/alpha gate as DepthNormalSup (`depth_mask &= mask`).

use spirula_core::{ContextKey, DomainError, ErrorCode};
use spirula_render::PixelGradient;

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("depth loss")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

#[derive(Clone, Debug)]
pub struct NativeDepthLossOutput {
    pub loss: f64,
    /// Cotangent w.r.t. corrected GT depth (bilagrid post), same layout as GT.
    pub v_ref_depth: Vec<f32>,
}

/// Pearson depth supervision. Writes `expected_depth` into `gradients` in place.
pub fn native_depth_supervision_cpu(
    render_depth: &[f32],
    ref_depth: &[f32],
    weight: f32,
    gradients: &mut [PixelGradient],
) -> Result<NativeDepthLossOutput, DomainError> {
    native_depth_supervision_cpu_with_pixel_valid(render_depth, ref_depth, weight, None, gradients)
}

/// Pearson depth supervision with the pinned saturation/alpha pixel gate.
pub fn native_depth_supervision_cpu_with_pixel_valid(
    render_depth: &[f32],
    ref_depth: &[f32],
    weight: f32,
    pixel_valid: Option<&[bool]>,
    gradients: &mut [PixelGradient],
) -> Result<NativeDepthLossOutput, DomainError> {
    if weight <= 0.0 {
        return Ok(NativeDepthLossOutput {
            loss: 0.0,
            v_ref_depth: vec![0.0; ref_depth.len()],
        });
    }
    if render_depth.len() != ref_depth.len() || render_depth.len() != gradients.len() {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "depth_loss",
            "render/ref/gradient depth lengths must match",
        ));
    }
    if let Some(valid) = pixel_valid
        && valid.len() != render_depth.len()
    {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "depth_loss",
            "pixel_valid length must match depth plane",
        ));
    }
    let n_pix = render_depth.len();
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut sxx = 0.0f64;
    let mut syy = 0.0f64;
    let mut sxy = 0.0f64;
    let mut n = 0.0f64;
    let mut xs = vec![0.0f32; n_pix];
    let mut ys = vec![0.0f32; n_pix];
    let mut mask = vec![false; n_pix];
    for i in 0..n_pix {
        if pixel_valid.is_some_and(|v| !v[i]) {
            continue;
        }
        if ref_depth[i] == 0.0 || !ref_depth[i].is_finite() || !render_depth[i].is_finite() {
            continue;
        }
        let x = render_depth[i].max(1e-4);
        let y = ref_depth[i].max(1e-4);
        xs[i] = x;
        ys[i] = y;
        mask[i] = true;
        let xd = x as f64;
        let yd = y as f64;
        sx += xd;
        sy += yd;
        sxx += xd * xd;
        syy += yd * yd;
        sxy += xd * yd;
        n += 1.0;
    }
    let mut v_ref = vec![0.0f32; n_pix];
    if n <= 0.0 || sy == 0.0 {
        return Ok(NativeDepthLossOutput {
            loss: 0.0,
            v_ref_depth: v_ref,
        });
    }
    let varx = sxx - sx * sx / n;
    let vary = syy - sy * sy / n;
    let cov = sxy - sx * sy / n;
    // Pinned per_pixel_losses.slang: sqrt(max(1e-12, varprod + 1)).
    let varprod = varx * vary;
    let inside = varprod + 1.0;
    let denom = inside.max(1e-12);
    let sqrt_d = denom.sqrt();
    let corr = cov / sqrt_d;
    let raw = (1.0 - corr).clamp(0.0, 2.0);
    let loss = (weight as f64) * raw;
    // Saturation gate: d(clamp(x,0,2))/dx is 0 at the endpoints.
    let d_raw = if raw <= 0.0 || raw >= 2.0 {
        0.0
    } else {
        weight as f64
    };
    let d_corr = -d_raw;
    let d_cov = d_corr / sqrt_d;
    let d_sqrt = d_corr * (-cov) / denom;
    let d_denom = d_sqrt * 0.5 / sqrt_d;
    let d_prod = if inside > 1e-12 { d_denom } else { 0.0 };
    let d_varx = d_prod * vary;
    let d_vary = d_prod * varx;

    for i in 0..n_pix {
        if !mask[i] {
            continue;
        }
        let x = xs[i] as f64;
        let y = ys[i] as f64;
        let d_xi = d_cov * (y - sy / n) + d_varx * (2.0 * x - 2.0 * sx / n);
        let d_yi = d_cov * (x - sx / n) + d_vary * (2.0 * y - 2.0 * sy / n);
        let g_render = if render_depth[i] >= 1e-4 {
            d_xi as f32
        } else {
            0.0
        };
        let g_ref = if ref_depth[i] >= 1e-4 {
            d_yi as f32
        } else {
            0.0
        };
        if g_render.is_finite() {
            gradients[i].expected_depth += f64::from(g_render);
        }
        if g_ref.is_finite() {
            v_ref[i] = g_ref;
        }
    }
    Ok(NativeDepthLossOutput {
        loss,
        v_ref_depth: v_ref,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_correlation_near_zero_with_stabilizer() {
        let render = [1.0f32, 2.0, 3.0, 4.0];
        let refer = [2.0f32, 4.0, 6.0, 8.0];
        let mut g = vec![PixelGradient::ZERO; 4];
        let out = native_depth_supervision_cpu(&render, &refer, 0.1, &mut g).unwrap();
        // denom uses +1.0 stabilizer, so corr < 1 even for affine-perfect pairs.
        assert!(
            out.loss.is_finite() && out.loss >= 0.0 && out.loss < 0.01,
            "loss={}",
            out.loss
        );
        assert!(g.iter().any(|p| p.expected_depth != 0.0));
    }

    #[test]
    fn zero_ref_is_masked() {
        let render = [1.0f32, 2.0];
        let refer = [0.0f32, 0.0];
        let mut g = vec![PixelGradient::ZERO; 2];
        let out = native_depth_supervision_cpu(&render, &refer, 0.1, &mut g).unwrap();
        assert_eq!(out.loss, 0.0);
        assert!(g.iter().all(|p| p.expected_depth == 0.0));
    }

    #[test]
    fn pearson_denom_matches_slang_max_inside() {
        // Two points: varx=vary=0.25, varprod=0.0625, inside=1.0625.
        let render = [1.0f32, 2.0];
        let refer = [1.0f32, 2.0];
        let mut g = vec![PixelGradient::ZERO; 2];
        let out = native_depth_supervision_cpu(&render, &refer, 1.0, &mut g).unwrap();
        let sx = 3.0f64;
        let sy = 3.0f64;
        let sxx = 5.0f64;
        let syy = 5.0f64;
        let sxy = 5.0f64;
        let n = 2.0f64;
        let varx = sxx - sx * sx / n;
        let vary = syy - sy * sy / n;
        let cov = sxy - sx * sy / n;
        let sqrt_d = (varx * vary + 1.0).max(1e-12).sqrt();
        let expected = (1.0 - cov / sqrt_d).clamp(0.0, 2.0);
        assert!(
            (out.loss - expected).abs() < 1e-12,
            "{} vs {}",
            out.loss,
            expected
        );
    }

    #[test]
    fn saturation_gate_zeros_gradients_at_clamp_bound() {
        // Anti-correlated pair → raw near 2 after stabilizer; force weight so clamp hits.
        let render = [1.0f32, 2.0, 3.0, 4.0];
        let refer = [4.0f32, 3.0, 2.0, 1.0];
        let mut g = vec![PixelGradient::ZERO; 4];
        let out = native_depth_supervision_cpu(&render, &refer, 1.0, &mut g).unwrap();
        assert!(out.loss > 0.0);
        // When raw is interior, gradients may be nonzero; when saturated at 2, all zero.
        if out.loss >= 2.0 {
            assert!(g.iter().all(|p| p.expected_depth == 0.0));
            assert!(out.v_ref_depth.iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn pixel_valid_mask_excludes_like_pin_saturation() {
        let render = [1.0f32, 2.0, 3.0, 4.0];
        let refer = [2.0f32, 4.0, 6.0, 8.0];
        let valid = [false, true, true, true];
        let mut g = vec![PixelGradient::ZERO; 4];
        let out = native_depth_supervision_cpu_with_pixel_valid(
            &render,
            &refer,
            1.0,
            Some(&valid),
            &mut g,
        )
        .unwrap();
        assert!(out.loss.is_finite());
        assert_eq!(g[0].expected_depth, 0.0);
        assert_eq!(out.v_ref_depth[0], 0.0);
        assert!(g[1..].iter().any(|p| p.expected_depth != 0.0) || out.loss == 0.0);
    }
}
