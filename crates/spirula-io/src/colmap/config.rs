//! Load configuration for dataset reading (P3-F03/F04 subset of DatasetParserConfig).

use spirula_core::{ContextKey, DomainError, ErrorCode, TrainConfig};

use super::split::SplitConfig;

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("colmap load config")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

/// Options for [`super::load::load_colmap_dataset`] / [`crate::load_dataset`].
#[derive(Clone, Debug)]
pub struct ColmapLoadConfig {
    /// Reconstruction dir relative to dataset dir. Empty / `None` = auto-detect.
    pub recon_dir: Option<String>,
    /// COLMAP seed PLY path, relative to the dataset or absolute.
    /// Empty or `"sparse"` uses the reconstruction's own points.
    pub seed_pointcloud: String,
    pub image_dir: String,
    /// When true, frames whose image file is missing are skipped; all missing → error.
    pub require_image_files: bool,
    pub eval_mode: String,
    pub train_split_fraction: f32,
    pub eval_interval: i32,
    /// `"train"` | `"eval"` | `"all"`.
    pub split: String,
    pub validation_fraction: f32,
    /// Explicit format: `"colmap"` | `"nerfstudio"` | `"metashape"`. Empty = auto.
    pub format: Option<String>,
    /// Optional Metashape camera-export XML path (relative to dataset or absolute).
    pub metashape_xml: Option<String>,
    /// Optional Metashape PLY path.
    pub metashape_ply: Option<String>,
    /// Optional Metashape `.psx` path (typed unsupported without zip runtime).
    pub metashape_psx: Option<String>,
    /// Scene-center mode: `none` / named / `auto` (P3-F05). Default `none`.
    pub scene_center: String,
    /// Auto threshold in scene radii (C++ `center_auto_threshold`). Default 20.
    pub scene_center_threshold: f32,
    /// COLMAP camera cutoff in median-distance units. Positive infinity disables it.
    pub outlier_threshold: f32,
    /// Explicit center override; when set, `scene_center` must not be `auto`.
    pub scene_center_explicit: Option<[f64; 3]>,
    /// When true (default), undo applied_transform (NS), apply center, fill normalize.
    pub apply_scene: bool,
    /// When true (default), probe each image and fit frame W/H + intrinsics.
    pub fit_to_image: bool,
}

impl Default for ColmapLoadConfig {
    fn default() -> Self {
        Self {
            recon_dir: None,
            seed_pointcloud: String::new(),
            image_dir: "images".into(),
            require_image_files: true,
            eval_mode: "all".into(),
            train_split_fraction: 0.9,
            eval_interval: 8,
            split: "train".into(),
            validation_fraction: 0.0,
            format: None,
            metashape_xml: None,
            metashape_ply: None,
            metashape_psx: None,
            scene_center: "none".into(),
            scene_center_threshold: 20.0,
            outlier_threshold: f32::INFINITY,
            scene_center_explicit: None,
            apply_scene: true,
            fit_to_image: true,
        }
    }
}

impl ColmapLoadConfig {
    /// Inspectable String/Option<String> capacities for early formal live accounting.
    pub fn retained_string_payload_bytes(&self) -> u64 {
        let mut total = self.image_dir.capacity() as u64;
        total = total.saturating_add(self.seed_pointcloud.capacity() as u64);
        total = total.saturating_add(self.eval_mode.capacity() as u64);
        total = total.saturating_add(self.split.capacity() as u64);
        total = total.saturating_add(self.scene_center.capacity() as u64);
        if let Some(v) = &self.recon_dir {
            total = total.saturating_add(v.capacity() as u64);
        }
        if let Some(v) = &self.format {
            total = total.saturating_add(v.capacity() as u64);
        }
        if let Some(v) = &self.metashape_xml {
            total = total.saturating_add(v.capacity() as u64);
        }
        if let Some(v) = &self.metashape_ply {
            total = total.saturating_add(v.capacity() as u64);
        }
        if let Some(v) = &self.metashape_psx {
            total = total.saturating_add(v.capacity() as u64);
        }
        total
    }

    pub fn split_config(&self) -> SplitConfig {
        SplitConfig {
            eval_mode: self.eval_mode.clone(),
            train_split_fraction: self.train_split_fraction,
            eval_interval: self.eval_interval,
            split: self.split.clone(),
            validation_fraction: self.validation_fraction,
        }
    }

    /// Map supported [`TrainConfig`] load/split/scene fields into a loader config.
    ///
    /// Eval modes other than `all` force `split=all` so held-out frames remain in
    /// the prepared dataset (same rule as the diagnostic eval-mode overlay).
    /// Unsupported non-default Metashape-only path hints without a matching
    /// `data_format` are rejected rather than ignored.
    pub fn try_from_train_config(config: &TrainConfig) -> Result<Self, DomainError> {
        match config.eval_mode.as_str() {
            "all" | "fraction" | "interval" | "filename" => {}
            other => {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "eval_mode",
                    format!("unknown eval_mode '{other}'"),
                ));
            }
        }
        if config.eval_mode == "interval" && config.eval_interval <= 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "eval_interval",
                "eval_interval must be positive when eval_mode=interval",
            ));
        }

        let format = match config.data_format.as_str() {
            "" => None,
            "colmap" | "nerfstudio" | "metashape" => Some(config.data_format.clone()),
            "none" => {
                return Err(err(
                    ErrorCode::UnimplementedOption,
                    "data_format",
                    "data_format=none is not a loadable formal-route format",
                ));
            }
            other => {
                return Err(err(
                    ErrorCode::UnsupportedFormat,
                    "data_format",
                    format!("unsupported data_format '{other}'"),
                ));
            }
        };

        let has_metashape_hint = !config.metashape_xml.is_empty()
            || !config.metashape_ply.is_empty()
            || !config.metashape_psx.is_empty();
        if has_metashape_hint && format.as_deref() != Some("metashape") {
            return Err(err(
                ErrorCode::InvalidArgument,
                "metashape",
                "metashape_xml/ply/psx require data_format=metashape",
            ));
        }

        let cfg = Self {
            recon_dir: if config.colmap_recon_dir.is_empty() {
                None
            } else {
                Some(config.colmap_recon_dir.clone())
            },
            seed_pointcloud: config.seed_pointcloud.clone(),
            image_dir: config.image_dir.clone(),
            require_image_files: true,
            eval_mode: config.eval_mode.clone(),
            train_split_fraction: config.train_split_fraction,
            eval_interval: config.eval_interval,
            split: if config.eval_mode == "all" {
                "train".into()
            } else {
                "all".into()
            },
            validation_fraction: config.validation_fraction,
            format,
            metashape_xml: nonempty_opt(&config.metashape_xml),
            metashape_ply: nonempty_opt(&config.metashape_ply),
            metashape_psx: nonempty_opt(&config.metashape_psx),
            scene_center: config.scene_center.clone(),
            scene_center_threshold: config.scene_center_threshold,
            outlier_threshold: config.outlier_threshold,
            scene_center_explicit: None,
            apply_scene: true,
            fit_to_image: true,
        };
        Ok(cfg)
    }
}

fn nonempty_opt(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_image_recon_fraction_and_interval() {
        let config = TrainConfig {
            image_dir: "rgb".into(),
            colmap_recon_dir: "sparse/0".into(),
            train_split_fraction: 0.75,
            validation_fraction: 0.1,
            eval_mode: "interval".into(),
            eval_interval: 8,
            scene_center: "auto".into(),
            scene_center_threshold: 15.0,
            data_format: "colmap".into(),
            ..Default::default()
        };
        let load = ColmapLoadConfig::try_from_train_config(&config).unwrap();
        assert_eq!(load.image_dir, "rgb");
        assert_eq!(load.recon_dir.as_deref(), Some("sparse/0"));
        assert_eq!(load.train_split_fraction, 0.75);
        assert_eq!(load.validation_fraction, 0.1);
        assert_eq!(load.eval_mode, "interval");
        assert_eq!(load.eval_interval, 8);
        assert_eq!(load.split, "all");
        assert_eq!(load.scene_center, "auto");
        assert_eq!(load.scene_center_threshold, 15.0);
        assert_eq!(load.format.as_deref(), Some("colmap"));
    }

    #[test]
    fn rejects_metashape_hints_without_format() {
        let config = TrainConfig {
            metashape_xml: "cams.xml".into(),
            ..Default::default()
        };
        let err = ColmapLoadConfig::try_from_train_config(&config).unwrap_err();
        assert_eq!(err.context_value(ContextKey::Field), Some("metashape"));
    }
}
