//! Formal configured-native executable-config admission (FT1).
//!
//! Narrower than [`crate::admit_native_model_owner_config`]: the formal
//! `spirula train` route must reject enabled options the owner/loss/init/
//! schedule path would silently ignore. The historical diagnostic
//! `train-native-owner` path does not call this guard.
//!
//! Densify/noise/save semantics follow pinned C++
//! `9a24f09927944a795e7ba1bd8243a625bf419479` (EngineDensify /
//! EngineTrainStep / TrainerCore). This slice conservatively requires
//! `refine_every=0`, zero MCMC noise, and `steps_per_save=0` rather than
//! re-implementing the full densify schedule consumer (FT2/FT5/FT7).
//! Default `load_masks`/`load_depths`/`load_normals` are deferred to
//! dataset-dependent IO admission; this guard does not flip those flags.

use spirula_core::{ContextKey, DomainError, ErrorCode, TrainConfig, TrainingColorSpaces};

use crate::admit_native_model_owner_config;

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
    admit_formal_noise(config)?;
    admit_formal_densify_schedule(config)?;
    admit_formal_hard_clip(config)?;
    admit_formal_persistence(config)?;
    Ok(())
}

fn admit_formal_color_and_appearance(config: &TrainConfig) -> Result<(), DomainError> {
    let spaces = TrainingColorSpaces::resolve(config)?;
    let rgb = spirula_core::WorkingColorSpace {
        gamut: spirula_core::ColorGamut::Rec709,
        linear: false,
        transfer: spirula_core::ColorTransfer::Srgb,
    };
    if spaces.image != rgb
        || spaces.splat != rgb
        || config.image_color_gamut != "Rec.709"
        || config.image_color_is_linear != Some(false)
        || config.splat_color_gamut != "Rec.709"
        || config.splat_color_is_linear != Some(false)
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "color_space",
            "formal native train requires explicit Rec.709/nonlinear image and splat colors; file-metadata inference is unsupported",
        ));
    }
    if config.use_ppisp || config.use_bilateral_grid || config.use_bilateral_grid_for_geometry {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "appearance",
            "formal native train rejects enabled appearance (ppisp/bilateral grid); disable explicitly",
        ));
    }
    Ok(())
}

fn admit_formal_input_pipeline(config: &TrainConfig) -> Result<(), DomainError> {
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
    if config.orientation_method != "up"
        || config.center_method != "poses"
        || !config.auto_scale_poses
        || config.outlier_threshold != f32::INFINITY
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "scene_transform",
            "formal native train rejects non-default orientation_method/center_method/auto_scale_poses/outlier_threshold without a configured consumer",
        ));
    }
    if !config.resume.is_empty()
        || !config.init_ply.is_empty()
        || config.init_ply_add_points
        || !config.seed_pointcloud.is_empty()
        || !config.partition.is_empty()
        || config.partition_part != -1
        || !config.roi_region.is_empty()
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "init_source",
            "formal native train rejects resume/init_ply/seed_pointcloud/partition/ROI requests the prepared owner path would ignore",
        ));
    }
    Ok(())
}

fn admit_formal_background(config: &TrainConfig) -> Result<(), DomainError> {
    if config.background_mode != "color"
        || config.background_color != [0.0; 3]
        || config.background_match_luminance
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "background",
            "formal native train admits only black constant background_mode=color",
        ));
    }
    Ok(())
}

/// C++ `EngineDensify.cpp`: MCMC noise runs every densify_step call when both
/// rates are positive, independently of densify_grows_at / refine_start_iter,
/// including logical step 0.
fn admit_formal_noise(config: &TrainConfig) -> Result<(), DomainError> {
    if config.noise_lr > 0.0 && config.noise_lr_final > 0.0 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "noise_lr",
            "formal native train rejects MCMC noise (noise_lr>0 and noise_lr_final>0); set both to 0 (runs from logical step 0)",
        ));
    }
    if config.noise_lr != 0.0 || config.noise_lr_final != 0.0 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "noise_lr",
            "formal native train requires explicit noise_lr=0 and noise_lr_final=0",
        ));
    }
    Ok(())
}

/// C++ densify_grows_at uses refine_every; revised/long_axis select algorithm,
/// not whether densification is enabled. Until FT2/FT5 consumers exist, require
/// refine_every=0 rather than claiming algorithm flags disable densify.
fn admit_formal_densify_schedule(config: &TrainConfig) -> Result<(), DomainError> {
    if config.refine_every > 0 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "refine_every",
            "formal native train requires refine_every=0 until densify schedule consumers land (FT2/FT5); revised/long_axis flags do not disable densification",
        ));
    }
    Ok(())
}

/// Hard scale clip runs inside engine_densify_step. Soft max_screen_size
/// penalty math remains admitted; hardness>1 or finite max_world_size would
/// exercise unsupported hard-clip consumers.
fn admit_formal_hard_clip(config: &TrainConfig) -> Result<(), DomainError> {
    if config.max_world_size.is_finite() {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "max_world_size",
            "formal native train requires max_world_size=+Infinity until FT5 hard-clip consumer",
        ));
    }
    if !(config.max_screen_size_clip_hardness.is_finite()
        && config.max_screen_size_clip_hardness <= 1.0)
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "max_screen_size_clip_hardness",
            "formal native train requires max_screen_size_clip_hardness<=1 (finite) so screen hard clip is a no-op until FT5",
        ));
    }
    Ok(())
}

/// C++ TrainerCore final checkpoint: steps_per_save!=0 && save_on_stop saves
/// even when the run never hits a periodic interval (including 2-step runs).
fn admit_formal_persistence(config: &TrainConfig) -> Result<(), DomainError> {
    if config.steps_per_save != 0 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "steps_per_save",
            "formal native train requires steps_per_save=0; nonzero triggers a final checkpoint even below the periodic interval (FT7)",
        ));
    }
    if config.save_eval_images || config.save_full_checkpoint {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "persistence",
            "formal native train rejects save_eval_images/save_full_checkpoint without a persistence consumer",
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
    fn active_progressive_resolution_rejects() {
        let mut c = supported_short();
        c.progressive_resolution = true;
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
    fn appearance_family_rejects_when_enabled() {
        let mut c = supported_short();
        c.use_ppisp = true;
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("appearance")
        );
    }

    #[test]
    fn default_noise_rejects_even_for_one_step() {
        let mut c = supported_short();
        c.noise_lr = 160.0;
        c.noise_lr_final = 1.6;
        assert_eq!(
            admit_formal_configured_native_train(&c, 1)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("noise_lr")
        );
    }

    #[test]
    fn steps_per_save_rejects_even_below_periodic_interval() {
        let mut c = supported_short();
        c.steps_per_save = 2000;
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("steps_per_save")
        );
    }

    #[test]
    fn finite_world_or_hard_screen_clip_rejects() {
        let mut c = supported_short();
        c.max_world_size = 1.0;
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("max_world_size")
        );
        c.max_world_size = f32::INFINITY;
        c.max_screen_size_clip_hardness = 1.5;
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
        c.init_ply = "seed.ply".into();
        assert_eq!(
            admit_formal_configured_native_train(&c, 2)
                .unwrap_err()
                .context_value(ContextKey::Field),
            Some("init_source")
        );
    }
}
