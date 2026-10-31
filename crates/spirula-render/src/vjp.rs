//! P4-F08: CPU raster/compositing vector-Jacobian product reference.
//!
//! This is the differentiable counterpart to the admitted SH0 compositing
//! path. It keeps the production hard cutoff and early-out behavior; smooth
//! finite-difference probes belong in tests and never replace this path.

use crate::sort_raster::coverage_alpha;
use crate::{ProjectedTileSplat, RenderRequest, TrainingForwardState};
use spirula_core::{ContextKey, DomainError, ErrorCode};
use std::mem::size_of;

pub const RASTER_VJP_CONTRACT_VERSION: u32 = 1;

fn error(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("raster-vjp error")
        .with_context(ContextKey::Field, field)
        .expect("raster-vjp field")
}

/// Gradient of one output pixel. `median_depth` is intentionally reserved for
/// a later smooth median derivative; a non-zero request is rejected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelGradient {
    pub rgb: [f64; 3],
    pub alpha: f64,
    pub expected_depth: f64,
    pub median_depth: f64,
}

impl PixelGradient {
    pub const ZERO: Self = Self {
        rgb: [0.0; 3],
        alpha: 0.0,
        expected_depth: 0.0,
        median_depth: 0.0,
    };

    fn validate(self) -> Result<(), DomainError> {
        if self
            .rgb
            .iter()
            .chain([self.alpha, self.expected_depth, self.median_depth].iter())
            .any(|value| !value.is_finite())
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "pixel_gradient",
                "pixel gradient must be finite",
            ));
        }
        if self.median_depth != 0.0 {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "median_depth",
                "median-depth VJP is not admitted by P4-F08",
            ));
        }
        Ok(())
    }
}

/// Gradient accumulated for one full-scene splat. Culled sources remain in
/// the vector with `source_index` and zero derivatives, preserving the P4-F07
/// full-scene indexing contract.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceGradient {
    pub source_index: u32,
    pub color: [f64; 3],
    pub opacity: f64,
    pub pixel: [f64; 2],
    pub covariance: [f64; 3],
    pub ray_depth: f64,
}

impl SourceGradient {
    fn zero(source_index: u32) -> Self {
        Self {
            source_index,
            color: [0.0; 3],
            opacity: 0.0,
            pixel: [0.0; 2],
            covariance: [0.0; 3],
            ray_depth: 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RasterVjpOptions {
    pub max_host_bytes: u64,
}

impl Default for RasterVjpOptions {
    fn default() -> Self {
        Self {
            max_host_bytes: 256 << 20,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RasterVjpOutput {
    pub contract_version: u32,
    pub width: u32,
    pub height: u32,
    pub gradients: Vec<SourceGradient>,
    pub processed_pixels: u64,
    pub processed_layers: u64,
    pub cutoff_skipped_layers: u64,
    pub early_out_pixels: u64,
    pub retained_host_bytes: u64,
}

impl RasterVjpOutput {
    pub fn validate(&self, full_splat_count: usize) -> Result<(), DomainError> {
        if self.contract_version != RASTER_VJP_CONTRACT_VERSION {
            return Err(error(
                ErrorCode::UnsupportedVersion,
                "contract_version",
                "unsupported raster-vjp contract",
            ));
        }
        let pixels = usize::try_from(self.width)
            .ok()
            .and_then(|w| {
                usize::try_from(self.height)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "image_size",
                    "image size overflows usize",
                )
            })?;
        if self.gradients.len() != full_splat_count || self.processed_pixels as usize != pixels {
            return Err(error(
                ErrorCode::InvalidArgument,
                "output",
                "raster-vjp output shape does not match the input",
            ));
        }
        if self.gradients.iter().any(|gradient| {
            gradient
                .color
                .iter()
                .chain(gradient.pixel.iter())
                .chain(gradient.covariance.iter())
                .chain([gradient.opacity, gradient.ray_depth].iter())
                .any(|value| !value.is_finite())
        }) {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "gradient",
                "raster-vjp produced a non-finite gradient",
            ));
        }
        Ok(())
    }
}

pub struct CpuRasterVjp;

impl CpuRasterVjp {
    /// Backpropagate pixel RGB/alpha/expected-depth gradients through the
    /// saved CPU forward state. The output is dense in full-scene splat order.
    pub fn run(
        request: &RenderRequest,
        state: &TrainingForwardState,
        pixel_gradients: &[PixelGradient],
        options: RasterVjpOptions,
    ) -> Result<RasterVjpOutput, DomainError> {
        state.validate()?;
        let (Some(bins), Some(sorted)) = (&state.bins, &state.sorted) else {
            return Err(error(
                ErrorCode::InvalidArgument,
                "state_policy",
                "raster-vjp requires saved forward intermediates",
            ));
        };
        if request.scene.len() != state.full_splat_count as usize {
            return Err(error(
                ErrorCode::InvalidArgument,
                "scene",
                "request scene does not match forward state",
            ));
        }
        let pixels = usize::try_from(state.width)
            .ok()
            .and_then(|w| {
                usize::try_from(state.height)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "image_size",
                    "image size overflows usize",
                )
            })?;
        if pixel_gradients.len() != pixels {
            return Err(error(
                ErrorCode::InvalidArgument,
                "pixel_gradient",
                "pixel gradient length does not match the forward image",
            ));
        }
        for gradient in pixel_gradients {
            gradient.validate()?;
        }
        let gradient_bytes = (request.scene.len() as u64)
            .checked_mul(size_of::<SourceGradient>() as u64)
            .and_then(|bytes| bytes.checked_add(256))
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "max_host_bytes",
                    "gradient bytes overflow",
                )
            })?;
        if gradient_bytes > options.max_host_bytes {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "max_host_bytes",
                format!(
                    "raster-vjp needs {gradient_bytes} bytes, budget is {}",
                    options.max_host_bytes
                ),
            ));
        }

        let colors = crate::compositing::collect_scene_sh0_colors(request)?;
        let mut gradients = (0..request.scene.len())
            .map(|source| SourceGradient::zero(source as u32))
            .collect::<Vec<_>>();
        let mut processed_layers = 0u64;
        let mut cutoff_skipped_layers = 0u64;
        let mut early_out_pixels = 0u64;

        for (pixel_index, pixel_gradient) in pixel_gradients.iter().copied().enumerate() {
            let x = (pixel_index as u32) % state.width;
            let y = (pixel_index as u32) / state.width;
            let tile = (y / sorted.tile_size) * bins.tiles_x + (x / sorted.tile_size);
            let tile_range = sorted.tile_ranges[tile as usize];
            let end = (tile_range.start + tile_range.count) as usize;
            let px = [f64::from(x) + 0.5, f64::from(y) + 0.5];
            let mut layers = Vec::new();
            let mut t = 1.0_f64;
            for pair in &sorted.pairs[tile_range.start as usize..end] {
                let projected = bins.projected[pair.source_index as usize]
                    .as_ref()
                    .ok_or_else(|| range("pair_source"))?;
                let alpha = coverage_alpha(*projected, px)?;
                if alpha <= state.image.alpha_cutoff {
                    cutoff_skipped_layers += 1;
                    continue;
                }
                let next_t = t * (1.0 - alpha);
                if !next_t.is_finite() {
                    return Err(range("transmittance"));
                }
                if next_t <= state.image.early_out_transmittance {
                    early_out_pixels += 1;
                    break;
                }
                layers.push(Layer {
                    source_index: pair.source_index as usize,
                    projected: *projected,
                    pixel: px,
                    color: colors[pair.source_index as usize],
                    alpha,
                    t_before: t,
                    vis: t * alpha,
                });
                t = next_t;
                processed_layers += 1;
            }
            backprop_pixel(
                &layers,
                t,
                pixel_gradient,
                state.image.background.rgb(),
                state.image.alpha_cutoff,
                &mut gradients,
            )?;
        }

        let output = RasterVjpOutput {
            contract_version: RASTER_VJP_CONTRACT_VERSION,
            width: state.width,
            height: state.height,
            gradients,
            processed_pixels: pixels as u64,
            processed_layers,
            cutoff_skipped_layers,
            early_out_pixels,
            retained_host_bytes: gradient_bytes,
        };
        output.validate(request.scene.len())?;
        Ok(output)
    }
}

#[derive(Clone, Copy)]
struct Layer {
    source_index: usize,
    projected: ProjectedTileSplat,
    pixel: [f64; 2],
    color: [f64; 3],
    alpha: f64,
    t_before: f64,
    vis: f64,
}

#[allow(clippy::too_many_arguments)]
fn backprop_pixel(
    layers: &[Layer],
    final_t: f64,
    pixel_gradient: PixelGradient,
    background: [f64; 3],
    cutoff: f64,
    gradients: &mut [SourceGradient],
) -> Result<(), DomainError> {
    let weight = 1.0 - final_t;
    let depth_acc = layers
        .iter()
        .map(|layer| layer.projected.ray_depth * layer.vis)
        .sum::<f64>();
    let mut d_t = pixel_gradient
        .rgb
        .iter()
        .zip(background)
        .map(|(gradient, bg)| gradient * bg)
        .sum::<f64>()
        - pixel_gradient.alpha;
    let mut d_depth_acc = 0.0;
    if weight > 1e-10 {
        d_depth_acc += pixel_gradient.expected_depth / weight;
        d_t -= pixel_gradient.expected_depth * depth_acc / (weight * weight);
    }

    for layer in layers.iter().rev() {
        let source = &mut gradients[layer.source_index];
        let d_vis = pixel_gradient
            .rgb
            .iter()
            .zip(layer.color)
            .map(|(gradient, color)| gradient * color)
            .sum::<f64>()
            + d_depth_acc * layer.projected.ray_depth;
        for (out, gradient) in source.color.iter_mut().zip(pixel_gradient.rgb) {
            *out += gradient * layer.vis;
        }
        let d_alpha = d_vis * layer.t_before - d_t * layer.t_before;
        let d_t_before = d_t * (1.0 - layer.alpha) + d_vis * layer.alpha;
        let alpha = alpha_derivatives(layer.projected, layer.alpha, cutoff, layer.pixel)?;
        source.opacity += d_alpha * alpha.d_opacity;
        let d_sigma = -d_alpha * layer.alpha;
        source.pixel[0] += d_sigma * alpha.d_sigma_d_pixel[0];
        source.pixel[1] += d_sigma * alpha.d_sigma_d_pixel[1];
        for (out, derivative) in source.covariance.iter_mut().zip(alpha.d_sigma_d_covariance) {
            *out += d_sigma * derivative;
        }
        source.ray_depth += d_depth_acc * layer.vis;
        d_t = d_t_before;
    }
    Ok(())
}

struct AlphaDerivatives {
    d_opacity: f64,
    d_sigma_d_pixel: [f64; 2],
    d_sigma_d_covariance: [f64; 3],
}

fn alpha_derivatives(
    projected: ProjectedTileSplat,
    alpha: f64,
    cutoff: f64,
    pixel: [f64; 2],
) -> Result<AlphaDerivatives, DomainError> {
    let [xx, xy, yy] = projected.covariance;
    let det = xx * yy - xy * xy;
    if !det.is_finite() || det <= 0.0 {
        return Err(range("raster_covariance"));
    }
    let dx = projected.pixel[0] - pixel[0];
    let dy = projected.pixel[1] - pixel[1];
    let inv_det = 1.0 / det;
    let a = yy * inv_det;
    let b = xy * inv_det;
    let c = xx * inv_det;
    let sigma = 0.5 * (a * dx * dx + c * dy * dy) - b * dx * dy;
    let raw = projected.opacity * (-sigma).exp();
    if alpha >= 0.999 - 1e-12 || raw >= 0.999 {
        return Ok(AlphaDerivatives {
            d_opacity: 0.0,
            d_sigma_d_pixel: [0.0; 2],
            d_sigma_d_covariance: [0.0; 3],
        });
    }
    if alpha <= cutoff {
        return Ok(AlphaDerivatives {
            d_opacity: 0.0,
            d_sigma_d_pixel: [0.0; 2],
            d_sigma_d_covariance: [0.0; 3],
        });
    }
    let dsigma_dx = a * dx - b * dy;
    let dsigma_dy = c * dy - b * dx;
    let det2 = det * det;
    let da = [-yy * yy / det2, 2.0 * yy * xy / det2, -xy * xy / det2];
    let db = [
        -xy * yy / det2,
        1.0 / det + 2.0 * xy * xy / det2,
        -xy * xx / det2,
    ];
    let dc = [-xy * xy / det2, 2.0 * xx * xy / det2, -xx * xx / det2];
    let mut d_sigma_covariance = [0.0; 3];
    for i in 0..3 {
        d_sigma_covariance[i] = 0.5 * dx * dx * da[i] - dx * dy * db[i] + 0.5 * dy * dy * dc[i];
    }
    Ok(AlphaDerivatives {
        d_opacity: (-sigma).exp(),
        d_sigma_d_pixel: [dsigma_dx, dsigma_dy],
        d_sigma_d_covariance: d_sigma_covariance,
    })
}

fn range(field: &str) -> DomainError {
    error(
        ErrorCode::ValueOutOfRange,
        field,
        "raster-vjp range or non-finite value",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BackgroundPolicy, ColorSpace, CpuTrainingForward, ForwardStatePolicy, RenderPrimitive,
        RenderThresholds, TrainingForwardOptions,
    };
    use spirula_core::{
        CameraPose, GaussianSplat, OpenCvDistortion, PinholeCamera, Quat, SplatSet, try_vec3,
    };

    fn request(logit: f64, opacity_dc: [f64; 3]) -> RenderRequest {
        let camera = PinholeCamera::try_new(
            1,
            1,
            1.0,
            1.0,
            0.5,
            0.5,
            OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
            CameraPose::identity(),
        )
        .unwrap();
        let splat = GaussianSplat::try_new(
            try_vec3(0.0, 0.0, -1.0).unwrap(),
            Quat::identity(),
            try_vec3(0.0, 0.0, 0.0).unwrap(),
            logit,
            try_vec3(opacity_dc[0], opacity_dc[1], opacity_dc[2]).unwrap(),
        )
        .unwrap();
        RenderRequest::try_new(
            camera,
            SplatSet::try_from_splats(vec![splat]).unwrap(),
            RenderPrimitive::Gaussian3d,
            ColorSpace::LinearRgb,
            0,
            RenderThresholds {
                alpha_cutoff: 1e-4,
                early_out_transmittance: 1e-4,
            },
        )
        .unwrap()
    }

    fn state(request: &RenderRequest) -> TrainingForwardState {
        CpuTrainingForward::run(
            request,
            TrainingForwardOptions {
                state_policy: ForwardStatePolicy::Save,
                composite: crate::CompositeOptions {
                    background: BackgroundPolicy::Constant([0.1, 0.2, 0.3]),
                    ..crate::CompositeOptions::default()
                },
                ..TrainingForwardOptions::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn single_layer_color_and_opacity_vjp_are_finite_and_dense() {
        let request = request(0.0, [0.3, 0.1, 0.0]);
        let state = state(&request);
        let output = CpuRasterVjp::run(
            &request,
            &state,
            &[PixelGradient {
                rgb: [1.0, 0.0, 0.0],
                ..PixelGradient::ZERO
            }],
            RasterVjpOptions::default(),
        )
        .unwrap();
        output.validate(1).unwrap();
        assert!(output.gradients[0].color[0] > 0.0);
        assert!(output.gradients[0].opacity.is_finite());
        assert!(output.gradients[0].pixel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn opacity_vjp_matches_logit_finite_difference() {
        let logit = 0.35;
        let req = request(logit, [0.3, 0.1, 0.0]);
        let state_value = state(&req);
        let output = CpuRasterVjp::run(
            &req,
            &state_value,
            &[PixelGradient {
                rgb: [1.0, 0.0, 0.0],
                ..PixelGradient::ZERO
            }],
            RasterVjpOptions::default(),
        )
        .unwrap();
        let eps = 1e-5;
        let plus = state(&request(logit + eps, [0.3, 0.1, 0.0])).image.pixels[0].rgb[0];
        let minus = state(&request(logit - eps, [0.3, 0.1, 0.0])).image.pixels[0].rgb[0];
        let finite = (plus - minus) / (2.0 * eps);
        let opacity = 1.0 / (1.0 + (-logit).exp());
        let analytic = output.gradients[0].opacity * opacity * (1.0 - opacity);
        assert!(
            (analytic - finite).abs() < 2e-5,
            "analytic={analytic} finite={finite}"
        );
    }

    #[test]
    fn unsupported_median_gradient_is_typed() {
        let request = request(0.0, [0.3, 0.1, 0.0]);
        let err = CpuRasterVjp::run(
            &request,
            &state(&request),
            &[PixelGradient {
                median_depth: 1.0,
                ..PixelGradient::ZERO
            }],
            RasterVjpOptions::default(),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
    }

    #[test]
    fn tight_budget_and_bad_gradient_length_are_rejected() {
        let request = request(0.0, [0.3, 0.1, 0.0]);
        let state = state(&request);
        let err =
            CpuRasterVjp::run(&request, &state, &[], RasterVjpOptions::default()).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidArgument);
        let err = CpuRasterVjp::run(
            &request,
            &state,
            &[PixelGradient::ZERO],
            RasterVjpOptions { max_host_bytes: 1 },
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }
}
