//! Source-backed resolver for the six RGB/YUV supervision weights + SSIM λ.
//!
//! Matches pinned `TrainerCore.cpp::build_loss_weights` / `build_step_config`
//! for the terms this owner actually consumes. Does not claim full TrainConfig
//! strategy admission.
use crate::NativeRgbLossWeights;
use crate::native_score_map::{
    NativeDensifyLossMapMode, NativePerceptualLoss, ResolvedRawScoreMap, resolve_raw_score_map,
};
use crate::native_ssim_bt::K_SSIM_BLUR_TOLERANCE;
use spirula_core::{ContextKey, DomainError, ErrorCode, TrainConfig};

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("loss weights error")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

/// Effective loss coefficients consumed by the native owner (1..=4 scales).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeDefaultLossWeights {
    pub rgb: NativeRgbLossWeights,
    /// `cfg.loss.w_ssim` (== `ssim_lambda` after schedule).
    pub ssim_lambda: f32,
    pub saturation_threshold: f32,
    /// Scale-0 blur tolerance (`kSsimBlurTolerance`); coarser levels use `/ 2^scale`.
    pub blur_tolerance: f32,
    /// Original `num_loss_scales + 1` (API levels in 1..=4).
    pub num_loss_scales: i32,
    /// Positive values override explicit scales per actual frame resolution.
    pub loss_scale_min_pixels: i32,
    pub perceptual_blur_tolerant: bool,
    /// Restricted raw densify/score-map identity (power/normalize not applied).
    pub raw_score: ResolvedRawScoreMap,
}

/// Fingerprint of the resolved coefficients (for plan/config cross-checks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeDefaultLossFingerprint {
    pub bits: [u32; 19],
}

impl NativeDefaultLossWeights {
    pub fn fingerprint(self) -> NativeDefaultLossFingerprint {
        let score = self.raw_score.fingerprint_bits();
        NativeDefaultLossFingerprint {
            bits: [
                self.rgb.rgb_l1.to_bits(),
                self.rgb.rgb_l2.to_bits(),
                self.rgb.y_l1.to_bits(),
                self.rgb.y_l2.to_bits(),
                self.rgb.u_l2.to_bits(),
                self.rgb.v_l2.to_bits(),
                self.ssim_lambda.to_bits(),
                self.saturation_threshold.to_bits(),
                self.blur_tolerance.to_bits(),
                self.num_loss_scales as u32,
                self.loss_scale_min_pixels as u32,
                score[0],
                score[1],
                score[2],
                score[3],
                score[4],
                u32::from(self.perceptual_blur_tolerant),
                score[5],
                score[6],
            ],
        }
    }

    /// Validate coefficients and that the effective scale count for this frame
    /// is supported (1..=4).
    pub(crate) fn validate_for_shape(self, width: u32, height: u32) -> Result<(), DomainError> {
        if width == 0 || height == 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "dimensions",
                "loss dimensions must be positive",
            ));
        }
        if !self.ssim_lambda.is_finite()
            || self.ssim_lambda < 0.0
            || !self.blur_tolerance.is_finite()
            || self.blur_tolerance < 0.0
            || !self.saturation_threshold.is_finite()
            || self.rgb.values().iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "loss_weights",
                "loss coefficients must be finite and within their supported ranges",
            ));
        }
        if !(1..=4).contains(&self.num_loss_scales) {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "num_loss_scales",
                "native loss admits API scale counts 1..=4 (config 0..=3)",
            ));
        }
        self.raw_score
            .validate(self.ssim_lambda, self.perceptual_blur_tolerant)?;
        let effective = effective_loss_scales(
            self.num_loss_scales,
            self.loss_scale_min_pixels,
            width,
            height,
        );
        if !(1..=4).contains(&effective) {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "loss_scale_min_pixels",
                format!("effective loss scales {effective} outside 1..=4"),
            ));
        }
        Ok(())
    }
}

/// Pinned EngineLoss.cpp::engine_resolve_num_loss_scales. Its implementation
/// adds TWO at the threshold (the EngineConfig.h comment incorrectly says one).
/// `explicit` is the API count (`config.num_loss_scales + 1`).
pub fn effective_loss_scales(explicit: i32, min_pixels: i32, width: u32, height: u32) -> i32 {
    if min_pixels <= 0 {
        return explicit;
    }
    let min_dim = width.min(height);
    if min_dim < min_pixels as u32 {
        return 1;
    }
    (((f64::from(min_dim) / f64::from(min_pixels)).log2().floor() as i32) + 2).min(4)
}

/// Resolve L1+.2 SSIM/BT coefficients; admits config scales 0..=3 and plain `ssim`.
pub fn resolve_native_default_loss_weights(
    config: &TrainConfig,
) -> Result<NativeDefaultLossWeights, DomainError> {
    let raw_score = resolve_raw_score_map(config)?;
    let perceptual = raw_score.perceptual;
    if !(0..=3).contains(&config.num_loss_scales) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "num_loss_scales",
            "native loss admits config num_loss_scales in 0..=3 (API 1..=4 levels)",
        ));
    }
    if !config.ssim_lambda.is_finite() || config.ssim_lambda < 0.0 || config.ssim_lambda > 1.0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "ssim_lambda",
            "ssim_lambda must be finite in [0, 1]",
        ));
    }
    if !config.loss_saturation_threshold.is_finite() {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "loss_saturation_threshold",
            "loss_saturation_threshold must be finite",
        ));
    }
    if config.loss_scale_min_pixels < 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "loss_scale_min_pixels",
            "loss_scale_min_pixels must be >= 0",
        ));
    }
    for (name, v) in [
        ("l1_weight", config.l1_weight),
        ("l2_weight", config.l2_weight),
        ("l1_weight_y", config.l1_weight_y),
        ("l2_weight_y", config.l2_weight_y),
        ("l2_weight_u", config.l2_weight_u),
        ("l2_weight_v", config.l2_weight_v),
    ] {
        if !v.is_finite() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                name,
                format!("{name} must be finite"),
            ));
        }
    }

    let w_rgb_l1 = config.l1_weight.max(0.0);
    let w_rgb_l2 = config.l2_weight.max(0.0);
    let w_y_l1 = config.l1_weight_y.max(0.0);
    let w_y_l2 = config.l2_weight_y.max(0.0);
    let w_u_l2 = config.l2_weight_u.max(0.0);
    let w_v_l2 = config.l2_weight_v.max(0.0);
    let total = w_rgb_l1 + w_rgb_l2 + w_y_l1 + w_y_l2 + w_u_l2 + w_v_l2;
    let scale = if total > 0.0 {
        (1.0 - config.ssim_lambda) / total
    } else {
        0.0
    };
    let blur_tolerant = matches!(perceptual, NativePerceptualLoss::SsimBlurTolerant);
    // `PerPixelLoss.cpp:1250`: blur = `_ssim_bt ? 1.5/2^scale : 0` — depends on
    // trained perceptual only, **not** on w_ssim. λ=0 BT maps stay on the BT
    // kernel (witness max |Δ|≈0.39 vs plain). Plain map-only is for non-SSIM
    // train (SCIELAB/FLIP), outside this slice.
    let blur_tolerance = if blur_tolerant {
        K_SSIM_BLUR_TOLERANCE
    } else {
        0.0
    };
    let _ = NativeDensifyLossMapMode::None;
    Ok(NativeDefaultLossWeights {
        rgb: NativeRgbLossWeights {
            rgb_l1: w_rgb_l1 * scale,
            rgb_l2: w_rgb_l2 * scale,
            y_l1: w_y_l1 * scale,
            y_l2: w_y_l2 * scale,
            u_l2: w_u_l2 * scale,
            v_l2: w_v_l2 * scale,
        },
        ssim_lambda: config.ssim_lambda,
        saturation_threshold: config.loss_saturation_threshold,
        blur_tolerance,
        num_loss_scales: config.num_loss_scales + 1,
        loss_scale_min_pixels: config.loss_scale_min_pixels,
        perceptual_blur_tolerant: blur_tolerant,
        raw_score,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_l1_plus_blur_ssim() {
        let c = TrainConfig::default();
        let w = resolve_native_default_loss_weights(&c).unwrap();
        assert!((w.rgb.rgb_l1 - 0.8).abs() < 1e-6);
        assert_eq!(w.rgb.rgb_l2, 0.0);
        assert!((w.ssim_lambda - 0.2).abs() < 1e-6);
        assert!((w.blur_tolerance - 1.5).abs() < 1e-6);
        assert_eq!(w.num_loss_scales, 1);
        assert!(w.perceptual_blur_tolerant);
    }

    #[test]
    fn admits_explicit_multiscale_config() {
        let c = TrainConfig {
            num_loss_scales: 2,
            loss_scale_min_pixels: 0,
            ..Default::default()
        };
        let w = resolve_native_default_loss_weights(&c).unwrap();
        assert_eq!(w.num_loss_scales, 3);
        w.validate_for_shape(64, 48).unwrap();
        assert_eq!(effective_loss_scales(3, 0, 64, 48), 3);
    }

    #[test]
    fn rejects_out_of_range_scales() {
        let c = TrainConfig {
            num_loss_scales: 4,
            ..Default::default()
        };
        let err = resolve_native_default_loss_weights(&c).unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn effective_scale_count_matches_original_engine_calls() {
        let f: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-optim/native-ssim-bt.json"
        ))
        .unwrap();
        let cases = f["capture"]["effective_scale_count"]["cases"]
            .as_array()
            .unwrap();
        assert_eq!(cases.len(), 135);
        for c in cases {
            assert_eq!(
                effective_loss_scales(
                    c["explicit_scales"].as_i64().unwrap() as i32,
                    c["min_pixels"].as_i64().unwrap() as i32,
                    c["width"].as_u64().unwrap() as u32,
                    c["height"].as_u64().unwrap() as u32,
                ),
                c["actual_scales"].as_i64().unwrap() as i32,
                "{c}"
            );
        }
    }

    #[test]
    fn auto_scale_policy_is_bound_into_fingerprint() {
        let w = resolve_native_default_loss_weights(&TrainConfig::default()).unwrap();
        // Default threshold 1920: 1920×1920 → effective 2.
        assert_eq!(effective_loss_scales(1, 1920, 1920, 1920), 2);
        w.validate_for_shape(1920, 1920).unwrap();
        let different = NativeDefaultLossWeights {
            loss_scale_min_pixels: 0,
            ..w
        };
        assert_ne!(w.fingerprint(), different.fingerprint());
    }
}
