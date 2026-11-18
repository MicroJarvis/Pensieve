//! Formal-entry preset expansion with staged typed admission.

use std::collections::BTreeSet;

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};

use crate::strategy::{apply_preset, resolve_macros};

fn error(message: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::AllocationFailed, message)
        .expect("strategy admission")
        .with_context(ContextKey::Field, "plan_config_bytes")
        .expect("field")
}

/// Expand through the existing preset/macros and per-field codec. The caller
/// charges unknown fields, preset text and explicit-set backing separately.
pub fn expand_train_config_budgeted(
    mut config: TrainConfig,
    preset: &str,
    explicit: &BTreeSet<String>,
    budget: u64,
    cancel: &CancelToken,
) -> Result<TrainConfig, DomainError> {
    const PRESET_STRINGS: &[&str] = &[
        "focus", "sh", "ACEScg", "Rec.709", "random", "mip", "noise", "interval", "gsplat",
        "gsplat", "3dgs", "none",
    ];
    const MACRO_STRINGS: &[&str] = &["robust_edge_aware", "median"];
    let string_bytes = |values: &[&str]| -> Result<u64, DomainError> {
        values.iter().try_fold(0u64, |sum, value| {
            sum.checked_add(value.len() as u64)
                .ok_or_else(|| error("strategy string bound overflow"))
        })
    };
    let admit = |need: u64| -> Result<(), DomainError> {
        if need > budget {
            Err(error(format!(
                "strategy expansion typed peak {need} exceeds host remainder {budget}"
            )))
        } else {
            Ok(())
        }
    };
    cancel.check()?;
    let owned = config.retained_owned_payload_bytes(cancel)?;
    let preset_bytes = string_bytes(PRESET_STRINGS)?;
    let initial = owned
        .checked_mul(2)
        .and_then(|v| v.checked_add(preset_bytes))
        .ok_or_else(|| error("strategy config bound overflow"))?;
    admit(initial)?;
    if explicit.is_empty() {
        apply_preset(&mut config, preset)?;
    } else {
        let original = config.clone();
        apply_preset(&mut config, preset)?;
        config.restore_explicit_fields_budgeted(&original, explicit, budget, cancel)?;
    }
    let macro_peak = config
        .retained_owned_payload_bytes(cancel)?
        .checked_add(string_bytes(MACRO_STRINGS)?)
        .ok_or_else(|| error("strategy macro bound overflow"))?;
    admit(macro_peak)?;
    resolve_macros(&mut config, explicit)?;
    cancel.check()?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategy::expand_train_config;
    use spirula_core::LoadedTrainConfig;

    #[test]
    fn budgeted_expansion_matches_legacy_for_presets_and_explicit_values() {
        let cancel = CancelToken::new();
        for preset in [
            "3dgs",
            "360-camera",
            "in-the-wild",
            "centered-object",
            "hdr",
            "synthetic",
            "meshing",
            "academic-baseline",
        ] {
            let loaded = LoadedTrainConfig::parse(
                r#"{"data":"训练/🦀","center_method":"poses","means_lr_final":null,"max_steps":30000,"num_iterations":2,"quality":"low","distraction_robustness":"strong"}"#,
            ).unwrap();
            let explicit = loaded.explicit_field_names();
            let legacy = expand_train_config(loaded.config.clone(), preset, &explicit).unwrap();
            let bounded =
                expand_train_config_budgeted(loaded.config, preset, &explicit, u64::MAX, &cancel)
                    .unwrap();
            assert!(bounded.same_values(&legacy), "{preset}");
        }
        assert_eq!(
            expand_train_config_budgeted(
                TrainConfig::default(),
                "3dgs",
                &BTreeSet::new(),
                1,
                &cancel
            )
            .unwrap_err()
            .code(),
            ErrorCode::AllocationFailed,
        );
        cancel.request(spirula_core::CancelReason::User);
        assert_eq!(
            expand_train_config_budgeted(
                TrainConfig::default(),
                "3dgs",
                &BTreeSet::new(),
                u64::MAX,
                &cancel
            )
            .unwrap_err()
            .code(),
            ErrorCode::Canceled,
        );
    }
}
