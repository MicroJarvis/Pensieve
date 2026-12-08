//! Formal configured-native executable-config admission (FT1).
//!
//! Narrower than [`crate::admit_native_model_owner_config`]: the formal
//! `spirula train` route must reject enabled options the owner/loss/init/
//! schedule path would silently ignore. The historical diagnostic
//! `train-native-owner` path does not call this guard.
//!
//! Densify/noise/save semantics follow pinned C++
//! `9a24f09927944a795e7ba1bd8243a625bf419479` (EngineDensify /
//! EngineTrainStep / TrainerCore). Refinement has a configured owner consumer.
//! Default `load_masks`/`load_depths`/`load_normals` are deferred to
//! dataset-dependent IO admission; this guard does not flip those flags.

use spirula_core::{
    ColorGamut, ColorTransfer, ContextKey, DomainError, ErrorCode, TrainConfig,
    TrainingColorSpaces, WorkingColorSpace, linear_to_srgb,
};
use spirula_render::BackgroundPolicy;

use crate::{admit_native_model_owner_config, appearance_enabled};

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("formal native admit")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

/// Admit a config for the formal configured native train route.
///
/// `run_iterations` is the committed run length (`num_iterations` /
/// `TrainPlan.resolved.iterations`), not the LR horizon (`max_steps`).
pub fn admit_formal_configured_native_train(
    config: &TrainConfig,
    run_iterations: u64,
) -> Result<(), DomainError> {
    if run_iterations == 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "num_iterations",
            "run iterations must be positive",
        ));
    }
    admit_native_model_owner_config(config)?;
    admit_formal_executable_options(config)
}

fn admit_formal_executable_options(config: &TrainConfig) -> Result<(), DomainError> {
    admit_formal_color_and_appearance(config)?;
    admit_formal_input_pipeline(config)?;
    admit_formal_scene_and_init_sources(config)?;
    admit_formal_background(config)?;
    crate::native_owner_refinement::admit(config)?;
    admit_formal_persistence(config)?;
    Ok(())
}

pub fn admit_configured_native_refinement_batch(
    config: &TrainConfig,
    batch: usize,
) -> Result<(), DomainError> {
    crate::native_owner_refinement::admit(config)?;
    if crate::native_owner_refinement::active(config) && batch != 1 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "refinement_batch",
            "configured refinement requires exactly one rendered view per update",
        ));
    }
    Ok(())
}

/// Same formal admission predicate used by an owner after
/// `enable_configured_refinement`: the bridge must activate the owner for
/// positive-noise-only configs as well as growth configs, otherwise MCMC
/// noise is silently skipped.
pub fn configured_native_refinement_active(config: &TrainConfig) -> bool {
    crate::native_owner_refinement::active(config)
}

fn admit_formal_color_and_appearance(config: &TrainConfig) -> Result<(), DomainError> {
    let spaces = TrainingColorSpaces::resolve(config)?;
    let rgb = spirula_core::WorkingColorSpace {
        gamut: spirula_core::ColorGamut::Rec709,
        linear: false,
        transfer: spirula_core::ColorTransfer::Srgb,
    };
    if spaces.splat != rgb
        || config.image_color_gamut.is_empty()
        || config.image_color_gamut == "none"
        || config.image_color_is_linear.is_none()
        || config.splat_color_gamut != "Rec.709"
        || config.splat_color_is_linear != Some(false)
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "color_space",
            "formal native train requires explicit source image colors and nonlinear Rec.709 sRGB splats",
        ));
    }
    if appearance_enabled(config) {
        crate::admit_native_default_appearance_config(config)?;
    } else if config.use_bilateral_grid_for_geometry
        && !crate::depth_supervision_enabled(config)
        && !crate::normal_supervision_enabled(config)
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "appearance",
            "geometry-only bilateral grid without RGB appearance is unsupported on formal native train",
        ));
    }
    if crate::depth_supervision_enabled(config) {
        crate::admit_native_depth_geometry_config(config)?;
    }
    // Always run normal config admit so median_normal cannot silently activate.
    crate::admit_native_normal_geometry_config(config)?;
    Ok(())
}

fn admit_formal_input_pipeline(config: &TrainConfig) -> Result<(), DomainError> {
    if config.view_sampling == "deficit" && config.quantization_level != 0 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "view_sampling",
            "configured native deficit sampling requires FP32 training",
        ));
    }
    if config.warp_to_pinhole
        || config.warp_spherical_to_pinhole
        || config.deblur_training_images
        || config.exif_orientation != "none"
        || !matches!(config.train_resolution_divisor, 0.0 | 1.0)
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "input_pipeline",
            "formal native train rejects warp/deblur/exif/rescale preprocessing without a consumer; disable explicitly",
        ));
    }
    Ok(())
}

fn admit_formal_scene_and_init_sources(config: &TrainConfig) -> Result<(), DomainError> {
    if config
        .relative_scale
        .is_some_and(|scale| !scale.is_finite() || scale <= 0.0)
    {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "relative_scale",
            "relative_scale must be finite and positive",
        ));
    }
    if config.orientation_method != "up" || config.center_method != "poses" {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "scene_transform",
            "formal native train rejects non-default orientation_method/center_method without a configured consumer",
        ));
    }
    if config.outlier_threshold.is_nan() || config.outlier_threshold <= 0.0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "outlier_threshold",
            "outlier_threshold must be positive or +Infinity",
        ));
    }
    if config.outlier_threshold.is_finite() && !matches!(config.data_format.as_str(), "" | "colmap")
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "outlier_threshold",
            "formal native outlier_threshold requires COLMAP input",
        ));
    }
    if !config.resume.is_empty()
        || !config.partition.is_empty()
        || config.partition_part != -1
        || !config.roi_region.is_empty()
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "init_source",
            "formal native train rejects resume/partition/ROI requests the prepared owner path would ignore",
        ));
    }
    if !config.seed_pointcloud.is_empty() && !matches!(config.data_format.as_str(), "" | "colmap") {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "seed_pointcloud",
            "formal native seed_pointcloud requires COLMAP input",
        ));
    }
    crate::native_production_init::admit_native_ply_config(config)
}

pub(crate) fn admit_formal_background(config: &TrainConfig) -> Result<(), DomainError> {
    resolve_native_background(config).map(|_| ())
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum NativeTrainingBackground {
    Constant(BackgroundPolicy),
    Random {
        warmup: i32,
        initial_weight: f32,
    },
    Pattern {
        warmup: i32,
        initial_weight: f32,
        blocky: bool,
    },
}

impl NativeTrainingBackground {
    pub(crate) fn is_randomized(self) -> bool {
        !matches!(self, Self::Constant(_))
    }

    pub(crate) fn for_step(self, step: Option<i32>, exponent: f32) -> BackgroundPolicy {
        match self {
            Self::Constant(policy) => policy,
            Self::Pattern { .. } => BackgroundPolicy::Clear,
            Self::Random {
                warmup,
                initial_weight,
            } => {
                let display_rgb = match step {
                    Some(step) => {
                        let ramp = (step as f32 / warmup as f32).min(1.0);
                        let weight = 1.0 - (1.0 - initial_weight) * (1.0 - ramp);
                        let seed = step as u32 & 0x7fff_ffff;
                        [seed, seed + 1, seed + 2].map(|channel_seed| {
                            let hash = crate::native_weighted_sample::native_refinement_hash(
                                channel_seed,
                                0,
                                0,
                            );
                            let sample = hash as f32 * (1.0 / 2_147_483_648.0) - 1.0;
                            let display = 0.5 + 0.5 * weight * sample;
                            if exponent == 1.0 {
                                display
                            } else {
                                display.max(0.0).powf(exponent)
                            }
                        })
                    }
                    None => [0.5; 3],
                };
                BackgroundPolicy::Constant(
                    display_rgb.map(|display| {
                        f64::from(linear_to_srgb(ColorTransfer::Srgb.decode(display)))
                    }),
                )
            }
        }
    }

    pub(crate) fn pattern_for_view(
        self,
        step: Option<i32>,
        exponent: f32,
        width: u32,
        levels: i32,
    ) -> Option<NativeBackgroundPattern> {
        let Self::Pattern {
            warmup,
            initial_weight,
            blocky,
        } = self
        else {
            return None;
        };
        let seed = step.unwrap_or(0) as u32 & 0x7fff_ffff;
        let weight = step.map_or(0.0, |step| {
            let ramp = (step as f32 / warmup as f32).min(1.0);
            1.0 - (1.0 - initial_weight) * (1.0 - ramp)
        });
        let draw = crate::seed_rng::SeedRng::with_seed(seed).next() % levels.max(1) as u32;
        let cell_side = (if blocky { 64 } else { 1 }) << draw;
        Some(NativeBackgroundPattern {
            width,
            blocky,
            cell_side,
            offset_x: background_mix(seed.wrapping_mul(2).wrapping_add(1)) % cell_side,
            offset_y: background_mix(seed.wrapping_mul(2).wrapping_add(7)) % cell_side,
            seed,
            weight,
            exponent,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct NativeBackgroundPattern {
    width: u32,
    blocky: bool,
    cell_side: u32,
    offset_x: u32,
    offset_y: u32,
    seed: u32,
    weight: f32,
    exponent: f32,
}

impl NativeBackgroundPattern {
    pub(crate) fn rgb_at(self, index: usize) -> [f32; 3] {
        let col = ((index % self.width as usize) as u32 + self.offset_x) / self.cell_side;
        let row = ((index / self.width as usize) as u32 + self.offset_y) / self.cell_side;
        let sample = if self.blocky {
            let hash = background_mix(
                col.wrapping_mul(2_654_435_761) ^ row.wrapping_mul(40_503) ^ self.seed,
            );
            [1, 2, 4].map(|mask| if hash & mask != 0 { 1.0 } else { -1.0 })
        } else {
            let row_stride = self.width / self.cell_side + 2;
            let cell = row.wrapping_mul(row_stride).wrapping_add(col);
            [0, 1, 2].map(|channel| {
                let hash = crate::native_weighted_sample::native_refinement_hash(
                    self.seed + channel,
                    cell,
                    0,
                );
                hash as f32 * (1.0 / 2_147_483_648.0) - 1.0
            })
        };
        sample.map(|sample| {
            let display = 0.5 + 0.5 * self.weight * sample;
            let display = if self.exponent == 1.0 {
                display
            } else {
                display.max(0.0).powf(self.exponent)
            };
            linear_to_srgb(ColorTransfer::Srgb.decode(display))
        })
    }
}

fn background_mix(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

pub(crate) fn resolve_native_background(
    config: &TrainConfig,
) -> Result<NativeTrainingBackground, DomainError> {
    let randomized = match config.background_mode.as_str() {
        "color" if config.background_color == [0.0; 3] => {
            return Ok(NativeTrainingBackground::Constant(BackgroundPolicy::Clear));
        }
        "color" => false,
        "random" | "noise" | "pseudorandom" => true,
        _ => {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "background_mode",
                "native training supports color, random, noise and pseudorandom backgrounds",
            ));
        }
    };
    if randomized && config.background_match_luminance && config.progressive_resolution {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "background_match_luminance",
            "luminance-matched random background requires fixed resolution",
        ));
    }
    let splat = TrainingColorSpaces::resolve(config)?.splat;
    if config.quantization_level != 0
        || splat
            != (WorkingColorSpace {
                gamut: ColorGamut::Rec709,
                linear: false,
                transfer: ColorTransfer::Srgb,
            })
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "background",
            "nonblack background requires FP32 nonlinear Rec.709 sRGB",
        ));
    }
    if randomized {
        if !(0.0..=1.0).contains(&config.background_noise_pre_warmup) {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "background_noise_pre_warmup",
                "randomized background weight must be finite and within [0, 1]",
            ));
        }
        let warmup = config.background_noise_warmup.max(1);
        let initial_weight = config.background_noise_pre_warmup;
        return Ok(if config.background_mode == "random" {
            NativeTrainingBackground::Random {
                warmup,
                initial_weight,
            }
        } else {
            NativeTrainingBackground::Pattern {
                warmup,
                initial_weight,
                blocky: config.background_mode == "pseudorandom",
            }
        });
    }
    let rgb = config
        .background_color
        .map(|display| linear_to_srgb(splat.transfer.decode(display)));
    if rgb.iter().any(|channel| !channel.is_finite()) {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "background_color",
            "background color must convert to finite working RGB",
        ));
    }
    Ok(NativeTrainingBackground::Constant(
        BackgroundPolicy::Constant(rgb.map(f64::from)),
    ))
}

fn admit_formal_persistence(config: &TrainConfig) -> Result<(), DomainError> {
    if config.save_eval_images || config.save_full_checkpoint {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "persistence",
            "formal native train supports PLY and common metrics artifacts; save_eval_images and save_full_checkpoint are unsupported",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn supported_short() -> TrainConfig {
        TrainConfig {
            num_iterations: 2,
            max_steps: Some(30_000),
            sh_degree: 2,
            sb_lobes: 0,
            cap_max: 64,
            min_init_fraction: 0.0,
            preallocate_splat_tensors: true,
            quantization_level: 0,
            use_fused_proj_bwd_optim: false,
            use_per_splat_bias_correction: true,
            split_batch: false,
            progressive_resolution: false,
            progressive_splat_budget: true,
            scale_init: Some(0.3),
            use_ppisp: false,
            use_bilateral_grid: false,
            use_bilateral_grid_for_geometry: false,
            load_masks: true,
            load_depths: true,
            load_normals: true,
            warp_to_pinhole: false,
            warp_spherical_to_pinhole: false,
            exif_orientation: "none".into(),
            image_color_gamut: "Rec.709".into(),
            image_color_is_linear: Some(false),
            splat_color_gamut: "Rec.709".into(),
            splat_color_is_linear: Some(false),
            background_mode: "color".into(),
            background_color: [0.0; 3],
            background_match_luminance: false,
            noise_lr: 0.0,
            noise_lr_final: 0.0,
            refine_every: 0,
            steps_per_save: 0,
            max_screen_size_clip_hardness: 1.0,
            max_world_size: f32::INFINITY,
            ..TrainConfig::default()
        }
    }

    #[test]
    fn default_inactive_progressive_splat_budget_admits() {
        let c = supported_short();
        assert!(c.progressive_splat_budget);
        assert!(!c.progressive_resolution);
        admit_formal_configured_native_train(&c, 2).unwrap();
    }

    #[test]
    fn nonblack_background_admission_checks_working_color_and_execution() {
        let mut cfg = supported_short();
        cfg.background_color = [0.2, 0.5, 0.75];
        cfg.background_match_luminance = true;
        admit_formal_configured_native_train(&cfg, 2).unwrap();
        cfg.background_color[2] = f32::INFINITY;
        assert_eq!(
            admit_formal_background(&cfg).unwrap_err().code(),
            ErrorCode::ValueOutOfRange
        );
        cfg.background_color[2] = 0.75;
        cfg.quantization_level = 1;
        assert_eq!(
            admit_formal_background(&cfg).unwrap_err().code(),
            ErrorCode::UnimplementedOption
        );
    }

    #[test]
    fn random_background_matches_reference_draw_and_warmup() {
        let mut cfg = supported_short();
        cfg.quantization_level = 0;
        cfg.background_mode = "random".into();
        cfg.background_noise_warmup = 4;
        cfg.background_noise_pre_warmup = 0.25;
        admit_formal_configured_native_train(&cfg, 2).unwrap();
        let background = resolve_native_background(&cfg).unwrap();
        for (step, expected) in [
            (None, [0.5, 0.5, 0.5]),
            (Some(0), [0.375, 0.552_036_166, 0.495_578_647]),
            (Some(2), [0.488_946_587, 0.497_156_65, 0.242_238_641]),
            (Some(4), [0.087_581_813_3, 0.718_164_444, 0.915_580_988]),
            (Some(5), [0.718_164_444, 0.915_580_988, 0.706_580_102]),
        ] {
            let BackgroundPolicy::Constant(rgb) = background.for_step(step, 1.0) else {
                panic!("whole-image random background must resolve to a constant color")
            };
            for (actual, reference) in rgb.into_iter().zip(expected) {
                assert!((actual - reference).abs() < 2e-7, "step {step:?}");
            }
        }
        cfg.background_match_luminance = true;
        admit_formal_configured_native_train(&cfg, 2).unwrap();
        cfg.progressive_resolution = true;
        assert_eq!(
            admit_formal_background(&cfg).unwrap_err().code(),
            ErrorCode::UnimplementedOption
        );
        cfg.background_match_luminance = false;
        cfg.progressive_resolution = false;
        cfg.background_noise_pre_warmup = f32::NAN;
        assert_eq!(
            admit_formal_background(&cfg).unwrap_err().code(),
            ErrorCode::ValueOutOfRange
        );
    }

    #[test]
    fn patterned_background_uses_cpp_cell_levels_and_seeded_shift() {
        let mut config = supported_short();
        config.quantization_level = 0;
        config.background_noise_pre_warmup = 1.0;
        config.background_mode = "pseudorandom".into();
        let background = resolve_native_background(&config).unwrap();
        let first = background.pattern_for_view(Some(0), 1.0, 128, 2).unwrap();
        assert_eq!(first.cell_side, 64);
        assert_eq!((first.offset_x, first.offset_y), (0, 38));
        assert_eq!(first.rgb_at(25 * 128), [0.0, 0.0, 0.0]);
        assert!((first.rgb_at(26 * 128)[2] - 1.0).abs() < 1e-7);
        assert_eq!(first.rgb_at(26 * 128)[..2], [0.0, 0.0]);
        let second = background.pattern_for_view(Some(1), 1.0, 128, 2).unwrap();
        assert_eq!(second.cell_side, 128);

        config.background_mode = "noise".into();
        let noise = resolve_native_background(&config).unwrap();
        let first = noise.pattern_for_view(Some(0), 1.0, 128, 2).unwrap();
        assert_eq!(first.cell_side, 1);
        assert_ne!(first.rgb_at(0), first.rgb_at(1));
        config.background_mode = "random".into();
        let random = resolve_native_background(&config).unwrap();
        assert_eq!(
            BackgroundPolicy::Constant(first.rgb_at(0).map(f64::from)),
            random.for_step(Some(0), 1.0)
        );
    }

    #[test]
    fn progressive_deficit_admits_with_fp32() {
        let mut cfg = supported_short();
        cfg.view_sampling = "deficit".into();
        cfg.progressive_resolution = true;
        cfg.load_depths = false;
        cfg.load_normals = false;
        admit_formal_configured_native_train(&cfg, cfg.num_iterations as u64).unwrap();
        cfg.progressive_resolution = false;
        cfg.quantization_level = 1;
        assert_eq!(
            admit_formal_input_pipeline(&cfg)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("view_sampling")
        );
    }

    #[test]
    fn progressive_resolution_with_appearance_rejects() {
        let mut c = supported_short();
        c.progressive_resolution = true;
        c.use_ppisp = true;
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("progressive_resolution")
        );
    }

    #[test]
    fn supported_short_run_admits_with_lr_horizon_preserved() {
        let c = supported_short();
        assert_eq!(c.max_steps, Some(30_000));
        assert_eq!(c.num_iterations, 2);
        assert_ne!(c.sh_degree, 1);
        assert_ne!(c.cap_max, 32);
        admit_formal_configured_native_train(&c, 2).unwrap();
    }

    #[test]
    fn linear_rec709_targets_admit_with_nonlinear_splats() {
        let mut cfg = supported_short();
        cfg.image_color_is_linear = Some(true);
        admit_formal_configured_native_train(&cfg, 2).unwrap();
        cfg.splat_color_is_linear = None;
        assert_eq!(
            admit_formal_configured_native_train(&cfg, 2)
                .unwrap_err()
                .code(),
            ErrorCode::UnimplementedOption
        );
    }

    #[test]
    fn appearance_rejects_non_default_ppisp_param_type() {
        let mut c = supported_short();
        c.use_ppisp = true;
        c.use_bilateral_grid = true;
        c.ppisp_param_type = "original".into();
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("ppisp_param_type")
        );
    }

    #[test]
    fn default_rgb_appearance_admits_on_formal_route() {
        let mut c = supported_short();
        c.use_ppisp = true;
        c.use_bilateral_grid = true;
        c.use_bilateral_grid_for_geometry = true;
        c.depth_supervision_weight = 0.0;
        c.normal_supervision_weight = 0.0;
        admit_formal_configured_native_train(&c, 2).unwrap();
    }

    #[test]
    fn depth_geometry_admits_with_rgb_and_default_normals_flags() {
        let mut c = supported_short();
        c.use_ppisp = true;
        c.use_bilateral_grid = true;
        c.use_bilateral_grid_for_geometry = true;
        c.load_depths = true;
        // Default-like flags: load_normals + positive weight remain config-admitted;
        // live normal sidecars activate NativeNormalGeometry via dataset probe.
        c.load_normals = true;
        c.depth_supervision_weight = 0.1;
        c.normal_supervision_weight = 0.01;
        c.bilagrid_shape_geometry = [8, 8, 4];
        c.use_adagrad_bilagrid_optim = true;
        c.bilagrid_adagrad_depth_lr = 0.04;
        c.bilagrid_adagrad_normal_lr = 0.01;
        c.num_loss_scales = 0;
        admit_formal_configured_native_train(&c, 2).unwrap();
    }

    #[test]
    fn median_normal_weight_rejects_on_formal_route() {
        let mut c = supported_short();
        c.use_ppisp = true;
        c.use_bilateral_grid = true;
        c.load_normals = true;
        c.normal_supervision_weight = 0.01;
        c.median_normal_supervision_weight = 0.1;
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("median_normal_supervision_weight")
        );
    }

    #[test]
    fn revised_noise_admits_at_step_zero_and_mixed_rates_reject() {
        let mut c = supported_short();
        c.noise_lr = 160.0;
        c.noise_lr_final = 1.6;
        admit_formal_configured_native_train(&c, 1).unwrap();
        c.noise_lr_final = 0.0;
        assert_eq!(
            admit_formal_configured_native_train(&c, 1)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("noise_lr")
        );
    }

    #[test]
    fn formal_native_admits_ply_saves_and_rejects_full_checkpoint() {
        let mut c = supported_short();
        c.steps_per_save = 2000;
        admit_formal_configured_native_train(&c, 2).unwrap();
        c.save_full_checkpoint = true;
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("persistence")
        );
    }

    #[test]
    fn finite_world_clip_admits_positive_q1_and_keeps_q0_rejection() {
        let mut c = supported_short();
        c.max_world_size = 1.0;
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("max_world_size")
        );
        c.quantization_level = 1;
        c.use_fused_proj_bwd_optim = true;
        admit_formal_configured_native_train(&c, 2).unwrap();
        c.max_world_size = 0.0;
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("max_world_size")
        );
        c.max_world_size = f32::INFINITY;
        c.max_screen_size_clip_hardness = 1.5;
        admit_formal_configured_native_train(&c, 2).unwrap();
        c.max_screen_size_clip_hardness = f32::NAN;
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("max_screen_size_clip_hardness")
        );
    }

    #[test]
    fn refine_every_positive_not_disabled_by_algorithm_flags() {
        let mut c = supported_short();
        c.refine_every = 100;
        c.use_revised_densification = false;
        c.use_long_axis_split = false;
        c.dead_criterion = "opacity".into();
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("refine_every")
        );
    }

    #[test]
    fn configured_refinement_admits_default_score_and_rejects_unowned_variants() {
        let mut config = TrainConfig {
            refine_every: 100,
            ..supported_short()
        };
        admit_configured_native_refinement_batch(&config, 1).unwrap();
        assert_eq!(
            admit_configured_native_refinement_batch(&config, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("refinement_batch")
        );
        config.densify_loss_map_clip_quantile = 0.5;
        admit_configured_native_refinement_batch(&config, 1).unwrap();
        config.densify_loss_map_clip_quantile = f32::NAN;
        assert_eq!(
            admit_configured_native_refinement_batch(&config, 1)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("densify_loss_map_clip_quantile")
        );
        config.densify_loss_map_clip_quantile = 0.5;
        config.densify_loss_map_normalize = true;
        admit_configured_native_refinement_batch(&config, 1).unwrap();
        config.densify_learned_score = true;
        assert_eq!(
            admit_configured_native_refinement_batch(&config, 1)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("densify_score")
        );
        config.densify_learned_score = false;
        config.quantization_level = 1;
        config.use_fused_proj_bwd_optim = false;
        assert_eq!(
            admit_configured_native_refinement_batch(&config, 1)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("quantization_level")
        );
        config.use_fused_proj_bwd_optim = true;
        admit_configured_native_refinement_batch(&config, 1).unwrap();
    }

    #[test]
    fn nondefault_scene_or_init_source_rejects() {
        let mut c = supported_short();
        c.orientation_method = "pca".into();
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("scene_transform")
        );
        c = supported_short();
        c.resume = "checkpoint".into();
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("init_source")
        );
    }

    #[test]
    fn finite_outlier_threshold_admits_only_colmap() {
        let mut config = supported_short();
        config.outlier_threshold = 2.0;
        for format in ["", "colmap"] {
            config.data_format = format.into();
            admit_formal_configured_native_train(&config, 2).unwrap();
        }
        config.data_format = "nerfstudio".into();
        let error = admit_formal_configured_native_train(&config, 2).unwrap_err();
        assert_eq!(error.code(), ErrorCode::UnimplementedOption);
        assert_eq!(
            error.context_value(ContextKey::Field),
            Some("outlier_threshold")
        );
        config.data_format = "colmap".into();
        config.outlier_threshold = 0.0;
        let error = admit_formal_configured_native_train(&config, 2).unwrap_err();
        assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(
            error.context_value(ContextKey::Field),
            Some("outlier_threshold")
        );
    }

    #[test]
    fn seed_pointcloud_admission_requires_colmap() {
        let mut config = supported_short();
        for seed in ["sparse", "lidar.ply"] {
            config.seed_pointcloud = seed.into();
            for format in ["", "colmap"] {
                config.data_format = format.into();
                admit_formal_configured_native_train(&config, 2).unwrap();
            }
            for format in ["nerfstudio", "metashape"] {
                config.data_format = format.into();
                let error = admit_formal_configured_native_train(&config, 2).unwrap_err();
                assert_eq!(error.code(), ErrorCode::UnimplementedOption);
                assert_eq!(
                    error.context_value(ContextKey::Field),
                    Some("seed_pointcloud")
                );
            }
        }
    }
}
