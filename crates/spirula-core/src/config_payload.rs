//! Checked retained TrainConfig payload accounting (typed shells + string capacities).
//!
//! Counts `size_of::<TrainConfig>()` once plus each String field's capacity.
//! Optional non-string fields live in the shell. This is not allocator/RSS,
//! HashMap/BTree node storage, or parse/document transient peak coverage.

use std::mem::size_of;

use crate::config::TrainConfig;
use crate::config_doc::UnknownField;
use crate::{CancelToken, ContextKey, DomainError, ErrorCode};

/// Worst `Display` byte length for [`f32`] under [`crate::json_doc::format_f32`].
///
/// Binary32's smallest subnormal prints as `0.` followed by up to 44 zeros and
/// one significant digit. Including a negative sign needs at most 48 bytes.
/// The largest finite integer and the nonfinite tokens are shorter.
pub const F32_CANONICAL_DISPLAY_MAX_BYTES: usize = 48;

pub fn quote_json_upper_bound_bytes(text: &str) -> Result<u64, DomainError> {
    let mut total = 2u64;
    for ch in text.chars() {
        let unit = match ch {
            '"' | '\\' => 2u64,
            '\n' | '\r' | '\t' => 2u64,
            control if control.is_control() => 6u64,
            _ => ch.len_utf8() as u64,
        };
        total = add(total, unit)?;
    }
    Ok(total)
}

/// Number of String-typed rows in [`TRAIN_CONFIG_FIELDS`] / [`TrainConfig`].
pub const TRAIN_CONFIG_STRING_FIELD_COUNT: usize = 53;

/// Nonempty default string literals; empty defaults contribute no heap bytes.
pub(crate) const TRAIN_CONFIG_DEFAULT_STRINGS: &[&str] = &[
    "outputs",
    "images",
    "masks",
    "depths",
    "normals",
    "floor",
    "all",
    "uniform",
    "orient",
    "up",
    "poses",
    "auto",
    "points",
    "3dgs",
    "color",
    "auto",
    "isotropic-gaussian",
    "camera-median",
    "median",
    "medium",
    "off",
    "either",
    "mean",
    "auto",
    "sum",
    "ssim_blur_tolerant",
    "uniform",
    "off",
    "ppisp",
    "no_crf_no_vig",
    "disk",
];

/// String field names in table order, matching [`TRAIN_CONFIG_FIELDS`].
pub const TRAIN_CONFIG_STRING_FIELDS: &[&str] = &[
    "data",
    "resume",
    "output_dir_prefix",
    "output_dir_name",
    "lpips_checkpoints",
    "data_format",
    "image_dir",
    "mask_dir",
    "depth_dir",
    "normal_dir",
    "colmap_recon_dir",
    "metashape_xml",
    "metashape_ply",
    "metashape_psx",
    "seed_pointcloud",
    "init_ply",
    "partition",
    "roi_region",
    "downscale_rounding_mode",
    "progressive_resolution_schedule",
    "progressive_splat_budget_schedule",
    "eval_mode",
    "warp_face_fit",
    "exif_orientation",
    "orientation_method",
    "center_method",
    "scene_center",
    "train_frame",
    "primitive",
    "background_mode",
    "random_init",
    "random_init_distribution",
    "random_init_center",
    "random_init_spread",
    "quality",
    "distraction_robustness",
    "dead_criterion",
    "densify_score_mode",
    "densify_loss_map_mode",
    "densify_accum_mode",
    "perceptual_loss",
    "view_sampling",
    "floater_suppression",
    "bilagrid_type",
    "ppisp_param_type",
    "image_color_transfer",
    "image_color_gamut",
    "splat_color_transfer",
    "splat_color_gamut",
    "point_color_transfer",
    "point_color_gamut",
    "cache_images",
    "optimizer_offload",
];

fn overflow() -> DomainError {
    DomainError::try_new(
        ErrorCode::AllocationFailed,
        "train config payload byte overflow",
    )
    .expect("message")
    .with_context(ContextKey::Field, "train_config_bytes")
    .expect("field")
}

fn add(acc: u64, n: u64) -> Result<u64, DomainError> {
    acc.checked_add(n).ok_or_else(overflow)
}

fn usize_bytes(n: usize) -> Result<u64, DomainError> {
    u64::try_from(n).map_err(|_| overflow())
}

/// Allocation-free bound for constructing the default configuration.
pub fn train_config_default_owned_payload_bytes(cancel: &CancelToken) -> Result<u64, DomainError> {
    cancel.check()?;
    TRAIN_CONFIG_DEFAULT_STRINGS
        .iter()
        .try_fold(usize_bytes(size_of::<TrainConfig>())?, |total, literal| {
            add(total, literal.len() as u64)
        })
}

/// Heap buffer bytes for one retained `String` (capacity, not length).
pub fn string_capacity_bytes(value: &String) -> Result<u64, DomainError> {
    usize_bytes(value.capacity())
}

/// Heap buffer for a retained `Option<String>` (None contributes 0).
pub fn option_string_capacity_bytes(value: &Option<String>) -> Result<u64, DomainError> {
    match value {
        Some(text) => string_capacity_bytes(text),
        None => Ok(0),
    }
}

/// Invoke `f` for every String-typed TrainConfig field (table order).
pub fn for_each_train_config_string_field(
    config: &TrainConfig,
    mut f: impl FnMut(&'static str, &String),
) {
    f("data", &config.data);
    f("resume", &config.resume);
    f("output_dir_prefix", &config.output_dir_prefix);
    f("output_dir_name", &config.output_dir_name);
    f("lpips_checkpoints", &config.lpips_checkpoints);
    f("data_format", &config.data_format);
    f("image_dir", &config.image_dir);
    f("mask_dir", &config.mask_dir);
    f("depth_dir", &config.depth_dir);
    f("normal_dir", &config.normal_dir);
    f("colmap_recon_dir", &config.colmap_recon_dir);
    f("metashape_xml", &config.metashape_xml);
    f("metashape_ply", &config.metashape_ply);
    f("metashape_psx", &config.metashape_psx);
    f("seed_pointcloud", &config.seed_pointcloud);
    f("init_ply", &config.init_ply);
    f("partition", &config.partition);
    f("roi_region", &config.roi_region);
    f("downscale_rounding_mode", &config.downscale_rounding_mode);
    f(
        "progressive_resolution_schedule",
        &config.progressive_resolution_schedule,
    );
    f(
        "progressive_splat_budget_schedule",
        &config.progressive_splat_budget_schedule,
    );
    f("eval_mode", &config.eval_mode);
    f("warp_face_fit", &config.warp_face_fit);
    f("exif_orientation", &config.exif_orientation);
    f("orientation_method", &config.orientation_method);
    f("center_method", &config.center_method);
    f("scene_center", &config.scene_center);
    f("train_frame", &config.train_frame);
    f("primitive", &config.primitive);
    f("background_mode", &config.background_mode);
    f("random_init", &config.random_init);
    f("random_init_distribution", &config.random_init_distribution);
    f("random_init_center", &config.random_init_center);
    f("random_init_spread", &config.random_init_spread);
    f("quality", &config.quality);
    f("distraction_robustness", &config.distraction_robustness);
    f("dead_criterion", &config.dead_criterion);
    f("densify_score_mode", &config.densify_score_mode);
    f("densify_loss_map_mode", &config.densify_loss_map_mode);
    f("densify_accum_mode", &config.densify_accum_mode);
    f("perceptual_loss", &config.perceptual_loss);
    f("view_sampling", &config.view_sampling);
    f("floater_suppression", &config.floater_suppression);
    f("bilagrid_type", &config.bilagrid_type);
    f("ppisp_param_type", &config.ppisp_param_type);
    f("image_color_transfer", &config.image_color_transfer);
    f("image_color_gamut", &config.image_color_gamut);
    f("splat_color_transfer", &config.splat_color_transfer);
    f("splat_color_gamut", &config.splat_color_gamut);
    f("point_color_transfer", &config.point_color_transfer);
    f("point_color_gamut", &config.point_color_gamut);
    f("cache_images", &config.cache_images);
    f("optimizer_offload", &config.optimizer_offload);
}

/// Owned typed payload for a retained [`TrainConfig`] (shell + string capacities).
pub fn train_config_owned_payload_bytes(
    config: &TrainConfig,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let mut total = usize_bytes(size_of::<TrainConfig>())?;
    let mut seen = 0usize;
    let mut err: Option<DomainError> = None;
    for_each_train_config_string_field(config, |_name, value| {
        if err.is_some() {
            return;
        }
        if seen.is_multiple_of(8)
            && let Err(e) = cancel.check()
        {
            err = Some(e);
            return;
        }
        match string_capacity_bytes(value).and_then(|n| add(total, n)) {
            Ok(n) => total = n,
            Err(e) => err = Some(e),
        }
        seen += 1;
    });
    if let Some(e) = err {
        return Err(e);
    }
    debug_assert_eq!(seen, TRAIN_CONFIG_STRING_FIELD_COUNT);
    cancel.check()?;
    Ok(total)
}

impl TrainConfig {
    /// Retained owned payload for native owner / formal admission.
    pub fn retained_owned_payload_bytes(&self, cancel: &CancelToken) -> Result<u64, DomainError> {
        train_config_owned_payload_bytes(self, cancel)
    }
}

/// Backing payload for a retained [`UnknownField`] vector (shell headers in the
/// parent typed object are charged by the parent). Takes `&Vec` so capacity is
/// visible (a slice alone cannot expose spare slots).
pub fn unknown_fields_backing_bytes(
    fields: &Vec<UnknownField>,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let mut total = 0u64;
    for (i, field) in fields.iter().enumerate() {
        if i.is_multiple_of(8) {
            cancel.check()?;
        }
        total = add(total, string_capacity_bytes(&field.name)?)?;
        total = add(total, string_capacity_bytes(&field.raw)?)?;
    }
    let element_bytes = fields
        .capacity()
        .checked_mul(size_of::<UnknownField>())
        .ok_or_else(overflow)?;
    total = add(total, usize_bytes(element_bytes)?)?;
    cancel.check()?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CancelReason;
    use crate::config::{FieldType, TRAIN_CONFIG_FIELDS};
    use crate::config_doc::UnknownField;

    #[test]
    fn string_catalog_matches_train_config_fields() {
        let catalog: Vec<_> = TRAIN_CONFIG_FIELDS
            .iter()
            .filter(|s| s.value_type == FieldType::String)
            .map(|s| s.name)
            .collect();
        assert_eq!(catalog.len(), TRAIN_CONFIG_STRING_FIELD_COUNT);
        assert_eq!(catalog, TRAIN_CONFIG_STRING_FIELDS);
        let mut visited = Vec::new();
        for_each_train_config_string_field(&TrainConfig::default(), |name, _| {
            visited.push(name);
        });
        assert_eq!(visited, TRAIN_CONFIG_STRING_FIELDS);
    }

    #[test]
    fn spare_string_capacity_raises_payload_exactly() {
        let cancel = CancelToken::new();
        let mut cfg = TrainConfig::default();
        let base = cfg.retained_owned_payload_bytes(&cancel).unwrap();
        let before = cfg.data.capacity();
        cfg.data.reserve(before.saturating_add(128));
        let grown = cfg.data.capacity() - before;
        assert!(grown > 0);
        assert_eq!(
            cfg.retained_owned_payload_bytes(&cancel).unwrap() - base,
            grown as u64
        );
    }

    #[test]
    fn cancellation_during_config_payload_walk() {
        let cancel = CancelToken::new();
        assert!(cancel.request(CancelReason::User));
        let err = TrainConfig::default()
            .retained_owned_payload_bytes(&cancel)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Canceled);
    }

    #[test]
    fn f32_canonical_display_max_covers_extremes() {
        use crate::json_doc::format_f32;
        let values = [
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ];
        let mut observed = 0usize;
        for value in values {
            observed = observed.max(format_f32(value).len());
        }
        assert!(
            F32_CANONICAL_DISPLAY_MAX_BYTES >= observed,
            "observed {observed}"
        );
    }

    #[test]
    fn quote_json_upper_bound_is_exact_for_catalog_names() {
        for name in TRAIN_CONFIG_STRING_FIELDS.iter().copied().chain([
            "训练/照片",
            "🦀",
            "\"\\\n\r\t\u{0000}\u{007f}",
            "",
        ]) {
            let quoted = crate::json_doc::quote_json(name);
            let bound = quote_json_upper_bound_bytes(name).unwrap();
            assert!(bound >= quoted.len() as u64, "{name}");
        }
    }

    #[test]
    fn default_string_bound_matches_actual_default() {
        let mut actual = 0;
        for_each_train_config_string_field(&TrainConfig::default(), |_, value| {
            actual += value.capacity();
        });
        assert_eq!(
            actual,
            TRAIN_CONFIG_DEFAULT_STRINGS.iter().map(|s| s.len()).sum()
        );
        let cancel = CancelToken::new();
        assert_eq!(
            train_config_default_owned_payload_bytes(&cancel).unwrap(),
            TrainConfig::default()
                .retained_owned_payload_bytes(&cancel)
                .unwrap(),
        );
    }

    #[test]
    fn unknown_fields_count_name_raw_and_vec_spare_capacity() {
        let cancel = CancelToken::new();
        let mut fields = Vec::with_capacity(1);
        fields.push(UnknownField {
            name: String::new(),
            raw: String::new(),
        });
        let base = unknown_fields_backing_bytes(&fields, &cancel).unwrap();
        let name_before = fields[0].name.capacity();
        fields[0].name.reserve(name_before.saturating_add(64));
        let name_grown = (fields[0].name.capacity() - name_before) as u64;
        assert!(name_grown > 0);
        assert_eq!(
            unknown_fields_backing_bytes(&fields, &cancel).unwrap() - base,
            name_grown
        );
        let after_name = unknown_fields_backing_bytes(&fields, &cancel).unwrap();
        let raw_before = fields[0].raw.capacity();
        fields[0].raw.reserve(raw_before.saturating_add(128));
        let raw_grown = (fields[0].raw.capacity() - raw_before) as u64;
        assert_eq!(
            unknown_fields_backing_bytes(&fields, &cancel).unwrap() - after_name,
            raw_grown
        );
        let after_raw = unknown_fields_backing_bytes(&fields, &cancel).unwrap();
        let slot_before = fields.capacity();
        fields.reserve(slot_before + 3);
        let slot_grown = ((fields.capacity() - slot_before) * size_of::<UnknownField>()) as u64;
        assert!(slot_grown > 0);
        assert_eq!(
            unknown_fields_backing_bytes(&fields, &cancel).unwrap() - after_raw,
            slot_grown
        );
    }
}
