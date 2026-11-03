//! Restricted raw densify/score-map resolver (S07.2 slice).
//!
//! Mirrors pinned `TrainerCore.cpp::densify_loss_map_mode_int` /
//! `PerPixelLoss.cuh` enums for the admitted subset only. Default
//! `densify_loss_map_power=2` is **post-process** (`EngineLoss.cpp` normalize/
//! clip/power) and is **not** applied here — published scores are raw kernel
//! maps. Unsupported map/perceptual strings return `UnimplementedOption`.

use spirula_core::{ContextKey, DomainError, ErrorCode, TrainConfig};

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("score map error")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

/// `PerceptualLoss` (`PerPixelLoss.cuh:135-140`) — admitted subset only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum NativePerceptualLoss {
    Ssim = 0,
    SsimBlurTolerant = 3,
}

/// Kernel SSIM map selection (`SsimLossMapMode`, `PerPixelLoss.cuh:155-160`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum SsimLossMapMode {
    None = 0,
    Full = 1,
    Cs = 2,
    Str = 3,
}

/// Base densify map modes admitted by this slice (`DensifyLossMapMode` 0..=4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum NativeDensifyLossMapMode {
    None = 0,
    LossFull = 1,
    SsimFull = 2,
    SsimContrastStruct = 3,
    SsimStructure = 4,
}

/// Resolved raw score identity published by the owner (never silent `auto`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedRawScoreMap {
    pub densify_mode: NativeDensifyLossMapMode,
    pub ssim_mode: SsimLossMapMode,
    pub perceptual: NativePerceptualLoss,
    /// Effective SSIM map weight: `(LossFull || λ>0) ? λ : 1` (`PerPixelLoss.cpp:985`).
    pub map_weight: f32,
    /// When false, no raw score buffer is retained / published.
    pub enabled: bool,
}

impl ResolvedRawScoreMap {
    pub(crate) fn validate(self, lambda: f32, blur_tolerant: bool) -> Result<(), DomainError> {
        let perceptual = if blur_tolerant {
            NativePerceptualLoss::SsimBlurTolerant
        } else {
            NativePerceptualLoss::Ssim
        };
        if self.perceptual != perceptual
            || self.enabled != (self.densify_mode != NativeDensifyLossMapMode::None)
            || self.ssim_mode != densify_to_ssim_map_mode(self.densify_mode, self.perceptual)
            || self.map_weight.to_bits()
                != effective_ssim_map_weight(self.densify_mode, lambda).to_bits()
        {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "raw_score",
                "raw score identity/weight differs from its effective loss coefficients",
            ));
        }
        Ok(())
    }

    pub fn fingerprint_bits(self) -> [u32; 5] {
        [
            self.densify_mode as u32,
            self.ssim_mode as u32,
            self.perceptual as u32,
            self.map_weight.to_bits(),
            u32::from(self.enabled),
        ]
    }
}

/// Parse admitted perceptual strings (`TrainerCore.cpp:458-463` subset).
pub fn resolve_native_perceptual_loss(name: &str) -> Result<NativePerceptualLoss, DomainError> {
    match name {
        "" | "ssim_blur_tolerant" => Ok(NativePerceptualLoss::SsimBlurTolerant),
        "ssim" => Ok(NativePerceptualLoss::Ssim),
        "s_cielab" | "flip" => Err(err(
            ErrorCode::UnimplementedOption,
            "perceptual_loss",
            format!("restricted raw score-map admission rejects perceptual_loss={name}"),
        )),
        other => Err(err(
            ErrorCode::ValueOutOfRange,
            "perceptual_loss",
            format!("unknown perceptual_loss: {other}"),
        )),
    }
}

/// `TrainerCore.cpp:468-490` for admitted map strings; `auto` → CS for SSIM/BT.
pub fn resolve_native_densify_loss_map_mode(
    mode: &str,
    perceptual: NativePerceptualLoss,
) -> Result<NativeDensifyLossMapMode, DomainError> {
    let _ = perceptual; // auto uses CS for both admitted SSIM family values
    match mode {
        "auto" => Ok(NativeDensifyLossMapMode::SsimContrastStruct),
        "none" => Ok(NativeDensifyLossMapMode::None),
        "loss_full" => Ok(NativeDensifyLossMapMode::LossFull),
        "ssim_full" => Ok(NativeDensifyLossMapMode::SsimFull),
        "ssim_cs" => Ok(NativeDensifyLossMapMode::SsimContrastStruct),
        "ssim_structure" => Ok(NativeDensifyLossMapMode::SsimStructure),
        "edge_aware" | "robust_edge_aware" | "loss_full_nms" | "ssim_full_nms" | "ssim_cs_nms"
        | "ssim_structure_nms" | "s_cielab" | "s_cielab_nms" | "flip" | "flip_nms"
        | "flip_feature" | "flip_feature_nms" => Err(err(
            ErrorCode::UnimplementedOption,
            "densify_loss_map_mode",
            format!("restricted raw score-map admission rejects densify_loss_map_mode={mode}"),
        )),
        other => Err(err(
            ErrorCode::ValueOutOfRange,
            "densify_loss_map_mode",
            format!("unknown densify_loss_map_mode: {other}"),
        )),
    }
}

/// Map densify base → SSIM kernel mode (`PerPixelLoss.cpp:970-984`).
pub fn densify_to_ssim_map_mode(
    densify: NativeDensifyLossMapMode,
    perceptual: NativePerceptualLoss,
) -> SsimLossMapMode {
    match densify {
        NativeDensifyLossMapMode::None => SsimLossMapMode::None,
        NativeDensifyLossMapMode::LossFull => match perceptual {
            NativePerceptualLoss::Ssim | NativePerceptualLoss::SsimBlurTolerant => {
                SsimLossMapMode::Full
            }
        },
        NativeDensifyLossMapMode::SsimFull => SsimLossMapMode::Full,
        NativeDensifyLossMapMode::SsimContrastStruct => SsimLossMapMode::Cs,
        NativeDensifyLossMapMode::SsimStructure => SsimLossMapMode::Str,
    }
}

/// Effective `_map_w` (`PerPixelLoss.cpp:985`).
pub fn effective_ssim_map_weight(densify: NativeDensifyLossMapMode, ssim_lambda: f32) -> f32 {
    let per_pixel_write = densify == NativeDensifyLossMapMode::LossFull;
    if per_pixel_write || ssim_lambda > 0.0 {
        ssim_lambda
    } else {
        1.0
    }
}

/// Resolve restricted raw score identity from TrainConfig.
///
/// Honours `densify_score_blend_world_grad >= 1` → force None
/// (`TrainerCore.cpp:569`). Does **not** apply power/normalize/clip.
pub fn resolve_raw_score_map(config: &TrainConfig) -> Result<ResolvedRawScoreMap, DomainError> {
    let perceptual = resolve_native_perceptual_loss(&config.perceptual_loss)?;
    if !config.densify_score_blend_world_grad.is_finite() {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "densify_score_blend_world_grad",
            "densify_score_blend_world_grad must be finite",
        ));
    }
    let mut densify =
        resolve_native_densify_loss_map_mode(&config.densify_loss_map_mode, perceptual)?;
    if config.densify_score_blend_world_grad >= 1.0 {
        densify = NativeDensifyLossMapMode::None;
    }
    if !config.ssim_lambda.is_finite() || !(0.0..=1.0).contains(&config.ssim_lambda) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "ssim_lambda",
            "ssim_lambda must be finite in [0, 1]",
        ));
    }
    let ssim_mode = densify_to_ssim_map_mode(densify, perceptual);
    let map_weight = effective_ssim_map_weight(densify, config.ssim_lambda);
    let enabled = densify != NativeDensifyLossMapMode::None;
    Ok(ResolvedRawScoreMap {
        densify_mode: densify,
        ssim_mode,
        perceptual,
        map_weight,
        enabled,
    })
}

/// Select per-channel map contribution before /3 mean (`fused_ssim.slang:327-335`).
#[inline]
pub fn select_ssim_map_lm(
    mode: SsimLossMapMode,
    ssim_full: f32,
    cs: f32,
    structure: f32,
    centre_keep: bool,
) -> f32 {
    if !centre_keep {
        return 1.0;
    }
    match mode {
        SsimLossMapMode::None => 1.0,
        SsimLossMapMode::Full => ssim_full,
        SsimLossMapMode::Cs => cs,
        SsimLossMapMode::Str => structure,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_resolves_to_cs_for_plain_and_bt() {
        for p in [
            NativePerceptualLoss::Ssim,
            NativePerceptualLoss::SsimBlurTolerant,
        ] {
            assert_eq!(
                resolve_native_densify_loss_map_mode("auto", p).unwrap(),
                NativeDensifyLossMapMode::SsimContrastStruct
            );
        }
    }

    #[test]
    fn lambda0_ssim_map_weight_is_one() {
        assert_eq!(
            effective_ssim_map_weight(NativeDensifyLossMapMode::SsimContrastStruct, 0.0),
            1.0
        );
        assert_eq!(
            effective_ssim_map_weight(NativeDensifyLossMapMode::LossFull, 0.0),
            0.0
        );
    }

    #[test]
    fn world_grad_blend_forces_none() {
        let c = TrainConfig {
            densify_loss_map_mode: "ssim_cs".into(),
            densify_score_blend_world_grad: 1.0,
            ..Default::default()
        };
        let r = resolve_raw_score_map(&c).unwrap();
        assert_eq!(r.densify_mode, NativeDensifyLossMapMode::None);
        assert!(!r.enabled);
    }

    #[test]
    fn rejects_edge_and_scielab() {
        let p = NativePerceptualLoss::Ssim;
        assert!(matches!(
            resolve_native_densify_loss_map_mode("edge_aware", p)
                .unwrap_err()
                .code(),
            ErrorCode::UnimplementedOption
        ));
        assert!(matches!(
            resolve_native_perceptual_loss("s_cielab")
                .unwrap_err()
                .code(),
            ErrorCode::UnimplementedOption
        ));
    }
}
