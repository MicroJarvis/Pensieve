//! Preset / quality / macro expansion for S01.1 strategy resolution.
//!
//! Order matches pinned CLI: defaults → preset → explicit fields → macros,
//! where macros never overwrite fields present in `explicit_flags`.

use std::collections::BTreeSet;

use spirula_core::{
    ContextKey, DomainError, ErrorCode, JsonKind, LoadedTrainConfig, TrainConfig, parse_json,
};

fn error(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("nonempty strategy error")
        .with_context(ContextKey::Field, field)
        .expect("field context")
}

/// Apply a named preset onto `config`. Unknown names are rejected.
pub fn apply_preset(config: &mut TrainConfig, name: &str) -> Result<(), DomainError> {
    match name {
        "3dgs" => Ok(()),
        "360-camera" => {
            config.warp_to_pinhole = true;
            config.mask_boundary_offset = -0.005;
            config.erank_reg = 0.01;
            config.long_axis_split_opacity_k = [0.5, 0.55, 15_000.0];
            Ok(())
        }
        "in-the-wild" => {
            config.center_method = "focus".into();
            config.outlier_threshold = 10.0;
            config.load_depths = true;
            config.load_normals = true;
            config.mask_boundary_offset = -0.005;
            config.sh_degree_warmup_every = 0;
            config.long_axis_split_opacity_k = [0.5, 0.55, 30_000.0];
            config.noise_lr = 20.0;
            config.noise_lr_final = 0.2;
            config.erank_reg = 0.1;
            config.means_lr = 1e-4;
            config.means_lr_final = Some(2e-7);
            Ok(())
        }
        "centered-object" => {
            config.cap_max = 200_000;
            config.apply_loss_for_mask = Some(true);
            config.center_method = "focus".into();
            config.background_mode = "sh".into();
            config.depth_distortion_reg = 0.01;
            config.rgb_distortion_reg = 0.01;
            config.erank_reg = 0.05;
            Ok(())
        }
        "hdr" => {
            config.splat_color_gamut = "ACEScg".into();
            config.splat_color_is_linear = Some(true);
            config.image_color_gamut = "Rec.709".into();
            config.image_color_is_linear = Some(false);
            config.ppisp_exposure_from_exif = true;
            config.background_mode = "random".into();
            config.background_match_luminance = true;
            config.loss_saturation_threshold = 0.98;
            config.dc_reg = 0.0;
            config.max_screen_size = 0.15;
            config.features_sh_lr = 0.0001;
            config.ssim_lambda = 0.1;
            Ok(())
        }
        "synthetic" => {
            config.use_bilateral_grid = false;
            config.use_ppisp = false;
            config.use_bilateral_grid_for_geometry = false;
            config.long_axis_split_opacity_k = [0.5, 0.55, 25_000.0];
            Ok(())
        }
        "meshing" => {
            // Preset is recognized; plan admission later rejects non-3dgs.
            config.primitive = "mip".into();
            config.sh_degree = 0;
            config.dc_reg = 10.0;
            config.sh_reg = 10.0;
            config.overexposure_reg = 10.0;
            config.background_mode = "noise".into();
            config.depth_distortion_reg = 0.01;
            config.normal_distortion_reg = 0.01;
            config.mean_median_depth_weight = 0.01;
            config.median_depth_normal_reg_weight = 0.01;
            config.normal_supervision_weight = 0.01;
            config.median_normal_supervision_weight = 0.01;
            config.median_render_normal_reg_weight = 0.01;
            config.erank_reg = 0.01;
            config.erank_reg_s3 = 0.01;
            Ok(())
        }
        // Hidden from kTrainPresets, but accepted by train_apply_preset and CLI.
        "academic-baseline" => {
            config.eval_mode = "interval".into();
            config.eval_interval = 8;
            config.center_method = "gsplat".into();
            config.orientation_method = "gsplat".into();
            config.max_batch_per_epoch = 387_420_489;
            config.load_depths = false;
            config.load_normals = false;
            config.primitive = "3dgs".into();
            config.relative_scale = Some(1.0);
            config.use_bilateral_grid = false;
            config.use_bilateral_grid_for_geometry = false;
            config.use_ppisp = false;
            config.use_revised_densification = false;
            config.reg_rendered_only = false;
            config.dead_after_epochs = 0.0;
            config.split_weight_by_renders = false;
            config.max_split_fraction = 1.0;
            config.densify_loss_map_mode = "none".into();
            config.use_long_axis_split = false;
            config.use_fused_proj_bwd_optim = false;
            config.quantization_level = 0;
            config.max_screen_size = f32::INFINITY;
            config.max_world_size = f32::INFINITY;
            config.suppress_initial_scales = false;
            config.scale_init = Some(0.1);
            config.opacity_init = Some(0.5);
            config.depth_distortion_reg = 0.0;
            config.normal_reg_weight = 0.0;
            config.alpha_reg_weight = 0.0;
            config.alpha_loss_weight = 0.0;
            config.alpha_loss_weight_under = 0.0;
            config.erank_reg = 0.0;
            config.erank_reg_s3 = 0.0;
            config.quat_norm_reg = 0.0;
            config.dc_reg = 0.0;
            config.sh_reg = 0.0;
            config.normal_supervision_weight = 0.0;
            config.opacity_reg = 0.01;
            config.scale_reg = 0.01;
            config.max_steps = Some(30_000);
            config.use_scale_agnostic_mean = false;
            config.use_per_splat_bias_correction = false;
            config.means_lr = 0.00016;
            config.means_lr_final = Some(1.6e-6);
            config.scales_lr = 0.005;
            config.scales_lr_final = None;
            config.quats_lr = 0.001;
            config.opacities_lr = 0.05;
            config.features_dc_lr = 0.0025;
            config.features_sh_lr = 0.000125;
            Ok(())
        }
        other => Err(error(
            ErrorCode::UnimplementedOption,
            "preset",
            format!("preset `{other}` is not supported"),
        )),
    }
}

/// Resolve quality / distraction / floater / sb_lobes macros.
pub fn resolve_macros(
    config: &mut TrainConfig,
    explicit_flags: &BTreeSet<String>,
) -> Result<(), DomainError> {
    let put_i32 = |key: &str, field: &mut i32, value: i32| {
        if !explicit_flags.contains(key) {
            *field = value;
        }
    };
    let put_f32 = |key: &str, field: &mut f32, value: f32| {
        if !explicit_flags.contains(key) {
            *field = value;
        }
    };
    let put_string = |key: &str, field: &mut String, value: &str| {
        if !explicit_flags.contains(key) {
            *field = value.to_owned();
        }
    };

    if config.quality != "medium" || explicit_flags.contains("quality") {
        match config.quality.as_str() {
            "low" => {
                put_i32("cap_max", &mut config.cap_max, 200_000);
                put_i32("num_iterations", &mut config.num_iterations, 15_000);
            }
            "medium" => {
                put_i32("cap_max", &mut config.cap_max, 1_000_000);
                put_i32("num_iterations", &mut config.num_iterations, 30_000);
            }
            "high" => {
                put_i32("cap_max", &mut config.cap_max, 3_000_000);
                put_i32("num_iterations", &mut config.num_iterations, 50_000);
            }
            "ultra" => {
                put_i32("cap_max", &mut config.cap_max, 10_000_000);
                put_i32("num_iterations", &mut config.num_iterations, 80_000);
            }
            other => {
                return Err(error(
                    ErrorCode::UnimplementedOption,
                    "quality",
                    format!("quality `{other}` is not supported"),
                ));
            }
        }
    }

    if config.distraction_robustness != "off" {
        put_f32(
            "densify_loss_map_power",
            &mut config.densify_loss_map_power,
            1.0,
        );
        put_f32("densify_score_power", &mut config.densify_score_power, 1.0);
        put_f32("ssim_lambda", &mut config.ssim_lambda, 0.1);
        if config.distraction_robustness == "strong" {
            put_string(
                "densify_loss_map_mode",
                &mut config.densify_loss_map_mode,
                "robust_edge_aware",
            );
            put_f32(
                "densify_robust_edge_aware_quantile",
                &mut config.densify_robust_edge_aware_quantile,
                0.75,
            );
            put_string(
                "densify_score_mode",
                &mut config.densify_score_mode,
                "median",
            );
        } else if config.distraction_robustness != "mild" {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "distraction_robustness",
                format!(
                    "distraction_robustness `{}` is not supported",
                    config.distraction_robustness
                ),
            ));
        }
    }

    if config.sb_lobes > 0 && config.resume.is_empty() {
        put_i32("sh_degree", &mut config.sh_degree, 0);
    }

    if config.floater_suppression != "off" {
        let strong = config.floater_suppression == "strong";
        if !strong && config.floater_suppression != "mild" {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "floater_suppression",
                format!(
                    "floater_suppression `{}` is not supported",
                    config.floater_suppression
                ),
            ));
        }
        put_f32(
            "depth_distortion_reg",
            &mut config.depth_distortion_reg,
            if strong { 0.03 } else { 0.01 },
        );
        put_f32(
            "rgb_distortion_reg",
            &mut config.rgb_distortion_reg,
            if strong { 0.05 } else { 0.01 },
        );
        put_f32(
            "sh_reg",
            &mut config.sh_reg,
            if strong { 0.05 } else { 0.01 },
        );
        put_f32(
            "max_screen_size",
            &mut config.max_screen_size,
            if strong { 0.1 } else { 0.2 },
        );
        put_f32(
            "max_screen_size_clip_hardness",
            &mut config.max_screen_size_clip_hardness,
            if strong { 1.1 } else { 1.25 },
        );
    }
    Ok(())
}

/// Expand input config through preset + macros into the config that admission sees.
pub fn expand_train_config(
    mut config: TrainConfig,
    preset: &str,
    explicit_flags: &BTreeSet<String>,
) -> Result<TrainConfig, DomainError> {
    if explicit_flags.is_empty() {
        apply_preset(&mut config, preset)?;
        resolve_macros(&mut config, explicit_flags)?;
        return Ok(config);
    }
    let input = config.to_current_json()?;
    apply_preset(&mut config, preset)?;
    // The CLI applies the preset before reading user flags. Restore every
    // explicit field, including optional/null values, through the existing
    // config codec so this cannot drift from its 251-field catalog.
    let JsonKind::Object(input_fields) = parse_json(&input)?.kind else {
        unreachable!("TrainConfig codec emits an object")
    };
    let JsonKind::Object(preset_fields) = parse_json(&config.to_current_json()?)?.kind else {
        unreachable!("TrainConfig codec emits an object")
    };
    let mut merged = String::from("{");
    for (index, (name, value)) in preset_fields.iter().enumerate() {
        if index != 0 {
            merged.push(',');
        }
        merged.push_str(&serde_json::to_string(name).expect("string serializes"));
        merged.push(':');
        let value = if explicit_flags.contains(name) {
            &input_fields
                .iter()
                .find(|(key, _)| key == name)
                .expect("same config catalog")
                .1
        } else {
            value
        };
        merged.push_str(value.raw());
    }
    merged.push('}');
    config = LoadedTrainConfig::parse(&merged)?.config;
    resolve_macros(&mut config, explicit_flags)?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_macros_match_s00_golden_table() {
        for (quality, cap, iters) in [
            ("low", 200_000, 15_000),
            ("medium", 1_000_000, 30_000),
            ("high", 3_000_000, 50_000),
            ("ultra", 10_000_000, 80_000),
        ] {
            let mut explicit = BTreeSet::new();
            explicit.insert("quality".into());
            let config = TrainConfig {
                quality: quality.into(),
                ..TrainConfig::default()
            };
            let expanded = expand_train_config(config, "3dgs", &explicit).unwrap();
            assert_eq!(expanded.cap_max, cap, "{quality}");
            assert_eq!(expanded.num_iterations, iters, "{quality}");
            assert_eq!(expanded.quality, quality);
        }
    }

    #[test]
    fn explicit_num_iterations_beats_quality_macro() {
        let mut explicit = BTreeSet::new();
        explicit.insert("quality".into());
        explicit.insert("num_iterations".into());
        let config = TrainConfig {
            quality: "low".into(),
            num_iterations: 42,
            ..TrainConfig::default()
        };
        let expanded = expand_train_config(config, "3dgs", &explicit).unwrap();
        assert_eq!(expanded.num_iterations, 42);
        assert_eq!(expanded.cap_max, 200_000);
    }

    #[test]
    fn unknown_preset_is_rejected() {
        let err =
            expand_train_config(TrainConfig::default(), "nope", &BTreeSet::new()).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
        assert_eq!(err.context_value(ContextKey::Field), Some("preset"));
    }
}
