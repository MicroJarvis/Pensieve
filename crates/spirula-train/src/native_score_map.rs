//! Restricted raw densify/score-map resolver (S07.2 slice).
//!
//! Mirrors pinned `TrainerCore.cpp::densify_loss_map_mode_int` /
//! `PerPixelLoss.cuh` enums for the admitted subset only. Default
//! `densify_loss_map_power=2` is **post-process** (`EngineLoss.cpp` normalize/
//! clip/power) and is **not** applied here — published scores are raw kernel
//! maps. Unsupported map/perceptual strings return `UnimplementedOption`.

use crate::native_edge_score::{
    native_edge_score_cpu, native_edge_score_host_peak, native_robust_edge_score_cpu,
    robust_edge_score_host_peak,
};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};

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

/// Densify map modes admitted by this slice (pinned `DensifyLossMapMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum NativeDensifyLossMapMode {
    None = 0,
    LossFull = 1,
    SsimFull = 2,
    SsimContrastStruct = 3,
    SsimStructure = 4,
    EdgeAware = 5,
    RobustEdgeAware = 6,
    LossFullNms = 7,
    SsimFullNms = 8,
    SsimContrastStructNms = 9,
    SsimStructureNms = 10,
}

impl NativeDensifyLossMapMode {
    pub(crate) fn base(self) -> Self {
        match self {
            Self::LossFullNms => Self::LossFull,
            Self::SsimFullNms => Self::SsimFull,
            Self::SsimContrastStructNms => Self::SsimContrastStruct,
            Self::SsimStructureNms => Self::SsimStructure,
            base => base,
        }
    }

    fn has_nms(self) -> bool {
        self != self.base()
    }

    pub(crate) fn is_edge(self) -> bool {
        matches!(self, Self::EdgeAware | Self::RobustEdgeAware)
    }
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
    /// Active score-only suppression, with the exact resolved falloff.
    pub nms_falloff: Option<f32>,
    /// Effective cutoff quantile for the robust edge producer.
    pub robust_edge_quantile: Option<f32>,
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
            || self.nms_falloff.is_some() != self.densify_mode.has_nms()
            || self.robust_edge_quantile.is_some()
                != (self.densify_mode == NativeDensifyLossMapMode::RobustEdgeAware)
            || self
                .robust_edge_quantile
                .is_some_and(|quantile| !(0.0..=1.0).contains(&quantile))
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
        if let Some(falloff) = self.nms_falloff {
            validate_nms_falloff(falloff)?;
        }
        Ok(())
    }

    pub fn fingerprint_bits(self) -> [u32; 7] {
        [
            self.densify_mode as u32,
            self.ssim_mode as u32,
            self.perceptual as u32,
            self.map_weight.to_bits(),
            u32::from(self.enabled),
            self.nms_falloff.map_or(u32::MAX, f32::to_bits),
            self.robust_edge_quantile.map_or(u32::MAX, f32::to_bits),
        ]
    }

    pub(crate) fn edge_host_peak(self, width: u32, height: u32) -> Result<u64, DomainError> {
        match self.densify_mode {
            NativeDensifyLossMapMode::EdgeAware => native_edge_score_host_peak(width, height),
            NativeDensifyLossMapMode::RobustEdgeAware => robust_edge_score_host_peak(width, height),
            _ => Ok(0),
        }
    }

    pub(crate) fn edge_map(
        self,
        dimensions: (u32, u32),
        render: &[[f32; 3]],
        target: &[[f32; 3]],
        mask: Option<&[bool]>,
        budget: u64,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, DomainError> {
        match self.densify_mode {
            NativeDensifyLossMapMode::EdgeAware => {
                native_edge_score_cpu(dimensions.0, dimensions.1, target, mask, budget, cancel)
            }
            NativeDensifyLossMapMode::RobustEdgeAware => {
                let quantile = self.robust_edge_quantile.ok_or_else(|| {
                    err(
                        ErrorCode::ValueOutOfRange,
                        "raw_score",
                        "missing robust edge quantile",
                    )
                })?;
                native_robust_edge_score_cpu(
                    dimensions, render, target, mask, quantile, budget, cancel,
                )
            }
            _ => Err(err(
                ErrorCode::ValueOutOfRange,
                "raw_score",
                "expected an edge score mode",
            )),
        }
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
    _perceptual: NativePerceptualLoss,
) -> Result<NativeDensifyLossMapMode, DomainError> {
    match mode {
        "auto" => Ok(NativeDensifyLossMapMode::SsimContrastStruct),
        "none" => Ok(NativeDensifyLossMapMode::None),
        "loss_full" => Ok(NativeDensifyLossMapMode::LossFull),
        "ssim_full" => Ok(NativeDensifyLossMapMode::SsimFull),
        "ssim_cs" => Ok(NativeDensifyLossMapMode::SsimContrastStruct),
        "ssim_structure" => Ok(NativeDensifyLossMapMode::SsimStructure),
        "edge_aware" => Ok(NativeDensifyLossMapMode::EdgeAware),
        "robust_edge_aware" => Ok(NativeDensifyLossMapMode::RobustEdgeAware),
        "loss_full_nms" => Ok(NativeDensifyLossMapMode::LossFullNms),
        "ssim_full_nms" => Ok(NativeDensifyLossMapMode::SsimFullNms),
        "ssim_cs_nms" => Ok(NativeDensifyLossMapMode::SsimContrastStructNms),
        "ssim_structure_nms" => Ok(NativeDensifyLossMapMode::SsimStructureNms),
        "s_cielab" | "s_cielab_nms" | "flip" | "flip_nms" | "flip_feature" | "flip_feature_nms" => {
            Err(err(
                ErrorCode::UnimplementedOption,
                "densify_loss_map_mode",
                format!("restricted raw score-map admission rejects densify_loss_map_mode={mode}"),
            ))
        }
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
    _perceptual: NativePerceptualLoss,
) -> SsimLossMapMode {
    match densify {
        NativeDensifyLossMapMode::None
        | NativeDensifyLossMapMode::EdgeAware
        | NativeDensifyLossMapMode::RobustEdgeAware => SsimLossMapMode::None,
        NativeDensifyLossMapMode::LossFull
        | NativeDensifyLossMapMode::LossFullNms
        | NativeDensifyLossMapMode::SsimFull
        | NativeDensifyLossMapMode::SsimFullNms => SsimLossMapMode::Full,
        NativeDensifyLossMapMode::SsimContrastStruct
        | NativeDensifyLossMapMode::SsimContrastStructNms => SsimLossMapMode::Cs,
        NativeDensifyLossMapMode::SsimStructure | NativeDensifyLossMapMode::SsimStructureNms => {
            SsimLossMapMode::Str
        }
    }
}

/// Effective `_map_w` (`PerPixelLoss.cpp:985`).
pub fn effective_ssim_map_weight(densify: NativeDensifyLossMapMode, ssim_lambda: f32) -> f32 {
    let per_pixel_write = densify.base() == NativeDensifyLossMapMode::LossFull;
    if per_pixel_write || ssim_lambda > 0.0 {
        ssim_lambda
    } else {
        1.0
    }
}

fn validate_nms_falloff(falloff: f32) -> Result<(), DomainError> {
    if !(0.0..=1.0).contains(&falloff) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "densify_nms_falloff",
            "active densify NMS falloff must be finite in [0, 1]",
        ));
    }
    Ok(())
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
    let nms_falloff = if densify.has_nms() {
        validate_nms_falloff(config.densify_nms_falloff)?;
        Some(config.densify_nms_falloff)
    } else {
        None
    };
    let robust_edge_quantile = if densify == NativeDensifyLossMapMode::RobustEdgeAware {
        let quantile = config.densify_robust_edge_aware_quantile;
        if !quantile.is_finite() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "densify_robust_edge_aware_quantile",
                "active robust edge quantile must be finite",
            ));
        }
        Some(quantile.clamp(0.0, 1.0))
    } else {
        None
    };
    Ok(ResolvedRawScoreMap {
        densify_mode: densify,
        ssim_mode,
        perceptual,
        map_weight,
        enabled,
        nms_falloff,
        robust_edge_quantile,
    })
}

/// Pinned `ms_nms_mask` and `ms_nms_apply`. The loss graph preflights
/// one scratch byte per pixel. Only an unpublished score map is mutated.
pub(crate) fn suppress_score_map(
    map: &mut [f32],
    width: u32,
    height: u32,
    falloff: f32,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    let (width, height) = (width as usize, height as usize);
    if width == 0 || height == 0 || width.checked_mul(height) != Some(map.len()) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "raw_score",
            "NMS shape mismatch",
        ));
    }
    let mut fails = Vec::new();
    fails
        .try_reserve_exact(map.len())
        .map_err(|_| err(ErrorCode::AllocationFailed, "raw_score", "NMS mask reserve"))?;
    const SOBEL: [[f32; 3]; 3] = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]];
    for row in 0..height {
        for col in 0..width {
            let index = row * width + col;
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            let sample = |dy: isize, dx: isize| {
                let y = row.saturating_add_signed(dy).min(height - 1);
                let x = col.saturating_add_signed(dx).min(width - 1);
                map[y * width + x]
            };
            let (mut gx, mut gy) = (0.0f32, 0.0f32);
            for (ky, kernel_row) in SOBEL.iter().enumerate() {
                for (kx, coefficient) in kernel_row.iter().enumerate() {
                    let value = sample(ky as isize - 1, kx as isize - 1);
                    gx += coefficient * value;
                    gy += SOBEL[kx][ky] * value;
                }
            }
            let magnitude = (gx * gx + gy * gy).sqrt();
            if !magnitude.is_finite() {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "raw_score",
                    "NMS Sobel magnitude is nonfinite",
                ));
            }
            let count = if magnitude > 0.0 {
                let dx = ((gx / magnitude).round() as isize).clamp(-1, 1);
                let dy = ((gy / magnitude).round() as isize).clamp(-1, 1);
                u8::from(map[index] < sample(dy, dx)) + u8::from(map[index] < sample(-dy, -dx))
            } else {
                0
            };
            fails.push(count);
        }
    }
    let factors = [1.0, falloff, falloff * falloff];
    for (index, (value, count)) in map.iter_mut().zip(fails).enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        *value *= factors[usize::from(count)];
    }
    cancel.check()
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
    use spirula_core::CancelReason;

    #[test]
    fn nms_reference_sobel_uses_strict_ties_clamped_edges_and_original_neighbours() {
        let mut strip = [1.0, 2.0, 4.0, 1.0, 3.0, 3.0];
        let cancel = CancelToken::new();
        suppress_score_map(&mut strip, 6, 1, 0.5, &cancel).unwrap();
        assert_eq!(strip, [0.5, 1.0, 4.0, 0.25, 3.0, 3.0]);
        let mut column = [8.0, 4.0, 3.0, 1.0];
        suppress_score_map(&mut column, 1, 4, 0.5, &cancel).unwrap();
        assert_eq!(column, [8.0, 2.0, 1.5, 0.5]);
        let mut diagonal = [0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 1.0, 5.0];
        suppress_score_map(&mut diagonal, 3, 3, 0.5, &cancel).unwrap();
        assert_eq!(diagonal[4], 1.0);
        let mut flat = [0.25; 9];
        suppress_score_map(&mut flat, 3, 3, 0.0, &cancel).unwrap();
        assert_eq!(flat, [0.25; 9]);
    }

    #[test]
    fn nms_cancelled_map_is_not_modified() {
        let cancel = CancelToken::new();
        cancel.request(CancelReason::User);
        let mut map = [1.0, 2.0];
        assert_eq!(
            suppress_score_map(&mut map, 2, 1, 0.0, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );
        assert_eq!(map, [1.0, 2.0]);
    }

    #[test]
    fn nms_identity_binds_mode_and_falloff_only_when_active() {
        let mut config = TrainConfig {
            densify_loss_map_mode: "ssim_cs_nms".into(),
            ssim_lambda: 0.0,
            densify_nms_falloff: 0.0,
            ..Default::default()
        };
        let active = crate::resolve_native_default_loss_weights(&config).unwrap();
        let mut malformed = active;
        malformed.raw_score.nms_falloff = None;
        assert_ne!(malformed.fingerprint(), active.fingerprint());
        assert!(malformed.validate_for_shape(1, 1).is_err());
        assert_eq!(active.raw_score.map_weight, 1.0);
        config.densify_nms_falloff = 0.75;
        let softened = crate::resolve_native_default_loss_weights(&config).unwrap();
        assert_ne!(active.fingerprint(), softened.fingerprint());
        config.densify_loss_map_mode = "ssim_structure_nms".into();
        let structure = crate::resolve_native_default_loss_weights(&config).unwrap();
        assert_ne!(softened.fingerprint(), structure.fingerprint());
        for invalid in [f32::NAN, -0.01, 1.01] {
            config.densify_nms_falloff = invalid;
            assert_eq!(
                resolve_raw_score_map(&config).unwrap_err().code(),
                ErrorCode::ValueOutOfRange
            );
        }
        config.densify_loss_map_mode = "ssim_cs".into();
        let legacy = crate::resolve_native_default_loss_weights(&config).unwrap();
        config.densify_nms_falloff = 0.25;
        let legacy_other = crate::resolve_native_default_loss_weights(&config).unwrap();
        assert_eq!(legacy.fingerprint(), legacy_other.fingerprint());
        assert!(legacy.raw_score.nms_falloff.is_none());
        config.densify_loss_map_mode = "ssim_cs_nms".into();
        config.densify_score_blend_world_grad = 1.0;
        assert_eq!(resolve_raw_score_map(&config).unwrap().nms_falloff, None);
        config.densify_loss_map_mode = "flip_nms".into();
        assert_eq!(
            resolve_raw_score_map(&config).unwrap_err().code(),
            ErrorCode::UnimplementedOption
        );
    }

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
    fn edge_score_identity_binds_only_the_active_robust_cutoff() {
        let mut config = TrainConfig {
            densify_loss_map_mode: "robust_edge_aware".into(),
            densify_robust_edge_aware_quantile: 0.75,
            ..Default::default()
        };
        let robust = crate::resolve_native_default_loss_weights(&config).unwrap();
        assert_eq!(robust.raw_score.ssim_mode, SsimLossMapMode::None);
        assert_eq!(robust.raw_score.robust_edge_quantile, Some(0.75));
        config.densify_robust_edge_aware_quantile = 1.25;
        let clamped = crate::resolve_native_default_loss_weights(&config).unwrap();
        assert_ne!(robust.fingerprint(), clamped.fingerprint());
        assert_eq!(clamped.raw_score.robust_edge_quantile, Some(1.0));
        let mut malformed = robust;
        malformed.raw_score.robust_edge_quantile = None;
        assert!(malformed.validate_for_shape(1, 1).is_err());
        config.densify_robust_edge_aware_quantile = f32::NAN;
        let rejected = resolve_raw_score_map(&config).unwrap_err();
        assert_eq!(
            rejected.context_value(ContextKey::Field),
            Some("densify_robust_edge_aware_quantile")
        );
        config.densify_loss_map_mode = "edge_aware".into();
        let plain = crate::resolve_native_default_loss_weights(&config).unwrap();
        assert_eq!(plain.raw_score.robust_edge_quantile, None);
        config.densify_robust_edge_aware_quantile = 0.5;
        assert_eq!(
            plain.fingerprint(),
            crate::resolve_native_default_loss_weights(&config)
                .unwrap()
                .fingerprint()
        );
        config.densify_loss_map_mode = "robust_edge_aware".into();
        config.densify_score_blend_world_grad = 1.0;
        let disabled = resolve_raw_score_map(&config).unwrap();
        assert_eq!(disabled.densify_mode, NativeDensifyLossMapMode::None);
        assert_eq!(disabled.robust_edge_quantile, None);
    }

    #[test]
    fn rejects_perceptual_score_maps() {
        let p = NativePerceptualLoss::Ssim;
        assert!(matches!(
            resolve_native_densify_loss_map_mode("s_cielab", p)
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
