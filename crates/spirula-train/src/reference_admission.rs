//! Common `TrainerCore.cpp::train_config_unsupported` guards at the fixed pin.
//!
//! This is the production Vulkan host admission profile, not the complete
//! strategy capability matrix. Rust execution owners apply their own narrower
//! limits afterwards. Historical plan decoding never invokes these new guards.
use spirula_core::{ColorBasis, ContextKey, DomainError, ErrorCode, TrainConfig};
use std::cmp::Ordering;

pub(crate) fn validate_reference_training_options(c: &TrainConfig) -> Result<(), DomainError> {
    let rejected = if c.use_bvh {
        Some(("use_bvh", ErrorCode::UnimplementedOption))
    } else if c.use_camera_optimizer {
        Some(("use_camera_optimizer", ErrorCode::UnimplementedOption))
    } else if c.deblur_training_images {
        Some(("deblur_training_images", ErrorCode::UnimplementedOption))
    } else if !c.optimizer_offload.is_empty() {
        Some(("optimizer_offload", ErrorCode::UnimplementedOption))
    } else if c.cache_images == "gpu" {
        Some(("cache_images", ErrorCode::UnimplementedOption))
    } else if c.train_frame != "points" {
        Some(("train_frame", ErrorCode::UnimplementedOption))
    } else if !matches!(c.primitive.as_str(), "3dgs" | "mip" | "3dgut") {
        Some(("primitive", ErrorCode::UnimplementedOption))
    } else if !matches!(c.quantization_level, 0 | 1) {
        Some(("quantization_level", ErrorCode::ValueOutOfRange))
    } else if c.sb_lobes < 0 || c.sb_lobes as u32 > ColorBasis::MAX_SB_LOBES {
        Some(("sb_lobes", ErrorCode::ValueOutOfRange))
    } else if c.dead_criterion != "opacity" && !c.use_revised_densification {
        Some(("dead_criterion", ErrorCode::UnimplementedOption))
    } else if c.densify_learned_score
        && (!c.use_revised_densification
            || c.densify_loss_map_mode == "none"
            || c.densify_score_blend_world_grad != 0.0
            || c.densify_score_power.partial_cmp(&0.0) != Some(Ordering::Greater)
            || c.densify_loss_map_power.partial_cmp(&0.0) != Some(Ordering::Greater))
    {
        Some(("densify_learned_score", ErrorCode::UnimplementedOption))
    } else {
        None
    };
    if let Some((field, code)) = rejected {
        return Err(DomainError::try_new(
            code,
            format!("pinned reference training guard rejects {field}"),
        )
        .expect("message")
        .with_context(ContextKey::Field, field)
        .expect("field"));
    }
    validate_reference_resolution_options(c)
}

// TrainerSession::check_config calls resolution_setpoints only when enabled.
// This validates that call's input; it does not execute a progressive schedule
// or validate the separate progressive splat-budget parser.
fn validate_reference_resolution_options(c: &TrainConfig) -> Result<(), DomainError> {
    fn invalid(field: &str, message: &str) -> DomainError {
        DomainError::try_new(ErrorCode::ValueOutOfRange, message)
            .expect("message")
            .with_context(ContextKey::Field, field)
            .expect("field")
    }
    if !c.progressive_resolution {
        return Ok(());
    }
    if c.progressive_resolution_schedule.is_empty() {
        if c.progressive_resolution_start < 2 || c.progressive_resolution_start.count_ones() != 1 {
            return Err(invalid(
                "progressive_resolution_start",
                "progressive resolution start must be a power of two of at least 2",
            ));
        }
        if !(c.progressive_resolution_full_at > 0.0 && c.progressive_resolution_full_at <= 1.0) {
            return Err(invalid(
                "progressive_resolution_full_at",
                "progressive resolution full_at must be in (0,1]",
            ));
        }
        return Ok(());
    }
    let field = "progressive_resolution_schedule";
    let mut points = Vec::new();
    // C++ uses the classic stream whitespace set, including vertical tab.
    // parse::<i64> consumes the entire decimal token and checks signed overflow,
    // matching the reference's stoll/stol + used-character check on this profile.
    for token in c
        .progressive_resolution_schedule
        .split([',', ' ', '\t', '\n', '\r', '\u{b}', '\u{c}'])
    {
        if token.is_empty() {
            continue;
        }
        let pair = token.split_once(':').and_then(|(step, divisor)| {
            Some((step.parse::<i64>().ok()?, divisor.parse::<i64>().ok()?))
        });
        let Some((step, divisor)) = pair.filter(|(step, d)| *step >= 0 && (1..=64).contains(d))
        else {
            return Err(invalid(
                field,
                "progressive schedule requires step:divisor with step >= 0 and divisor 1..64",
            ));
        };
        points.push((step, divisor));
    }
    if points.is_empty() {
        return Err(invalid(field, "progressive resolution schedule is empty"));
    }
    points.sort_unstable();
    for pair in points.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(invalid(
                field,
                "progressive resolution schedule repeats a step",
            ));
        }
        if pair[1].1 > pair[0].1 {
            return Err(invalid(
                field,
                "progressive resolution schedule may only get finer",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use sha2::{Digest, Sha256};
    use spirula_core::{JsonKind, LoadedTrainConfig, parse_json};

    fn config(overrides: &str, preset: &str) -> TrainConfig {
        let baseline = if preset.is_empty() {
            TrainConfig::default()
        } else {
            crate::expand_train_config(TrainConfig::default(), preset, &Default::default()).unwrap()
        };
        let defaults = parse_json(&baseline.to_current_json().unwrap()).unwrap();
        let JsonKind::Object(defaults) = defaults.kind else {
            panic!("object")
        };
        let JsonKind::Object(overrides) = parse_json(overrides).unwrap().kind else {
            panic!("object")
        };
        let string_guards = [
            "optimizer_offload",
            "cache_images",
            "train_frame",
            "primitive",
            "dead_criterion",
        ];
        let fields = defaults
            .iter()
            .map(|(key, value)| {
                let value = overrides
                    .iter()
                    .find(|(k, _)| k == key && !string_guards.contains(&k.as_str()))
                    .map(|(_, v)| v)
                    .unwrap_or(value);
                format!("{}:{}", serde_json::to_string(key).unwrap(), value.raw())
            })
            .collect::<Vec<_>>();
        let mut config = LoadedTrainConfig::parse(&format!("{{{}}}", fields.join(",")))
            .unwrap()
            .config;
        // The production pure guard can be called before the closed-choice
        // codec; keep these intentionally unknown-string probes distinct from
        // execution-plan admission, whose codec still rejects them.
        for (key, value) in overrides {
            let slot = match key.as_str() {
                "optimizer_offload" => &mut config.optimizer_offload,
                "cache_images" => &mut config.cache_images,
                "train_frame" => &mut config.train_frame,
                "primitive" => &mut config.primitive,
                "dead_criterion" => &mut config.dead_criterion,
                _ => continue,
            };
            let JsonKind::String(text) = value.kind else {
                panic!("string override")
            };
            *slot = text;
        }
        config
    }

    #[test]
    fn every_observed_guard_control_and_precedence_matches_production() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../fixtures/oracle/config-admission-v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["schema"], "spirula.native-config-admission.v1");
        assert_eq!(fixture["capture"]["backend_profile"], "SS_BACKEND_VULKAN");
        for (key, source) in [
            (
                "observer_sha256",
                include_bytes!("../../../tools/native-config-admission-golden/main.cpp").as_slice(),
            ),
            (
                "generator_sha256",
                include_bytes!("../../../tools/native-config-admission-golden/build.py").as_slice(),
            ),
        ] {
            assert_eq!(
                fixture["provenance"][key],
                format!("{:x}", Sha256::digest(source))
            );
        }
        let cases = fixture["capture"]["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 63);
        let mut ids = std::collections::BTreeSet::new();
        for case in cases {
            let id = case["id"].as_str().unwrap();
            assert!(ids.insert(id), "duplicate {id}");
            let config = config(
                case["overrides_json"].as_str().unwrap(),
                case["preset"].as_str().unwrap(),
            );
            let result = validate_reference_training_options(&config);
            let accepted = case["accepted"].as_bool().unwrap();
            assert_eq!(
                result.is_ok(),
                accepted,
                "{id}: {:?}; reference={}",
                result,
                case["reference_message"]
            );
            assert_eq!(
                case["reference_message"].as_str().unwrap().is_empty(),
                accepted
            );
            if let Err(error) = result {
                assert_eq!(
                    error.context_value(ContextKey::Field),
                    case["rust_field"].as_str(),
                    "{id}"
                );
            }
        }
    }

    #[test]
    fn session_resolution_guards_match_all_production_observations() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../fixtures/oracle/session-resolution-v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["schema"], "spirula.native-session-resolution.v1");
        assert_eq!(
            fixture["capture"]["schema"],
            "spirula.reference-session-resolution.v1"
        );
        assert_eq!(
            fixture["provenance"]["reference_commit"],
            "9a24f09927944a795e7ba1bd8243a625bf419479"
        );
        for (key, source) in [
            (
                "observer_sha256",
                include_bytes!("../../../tools/native-session-resolution-golden/main.cpp")
                    .as_slice(),
            ),
            (
                "generator_sha256",
                include_bytes!("../../../tools/native-session-resolution-golden/build.py")
                    .as_slice(),
            ),
        ] {
            assert_eq!(
                fixture["provenance"][key],
                format!("{:x}", Sha256::digest(source))
            );
        }
        let cases = fixture["capture"]["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 91);
        let mut ids = std::collections::BTreeSet::new();
        for case in cases {
            let id = case["id"].as_str().unwrap();
            assert!(ids.insert(id));
            let config = config(case["overrides_json"].as_str().unwrap(), "");
            let result = validate_reference_training_options(&config);
            assert_eq!(
                result.is_ok(),
                case["accepted"],
                "{id}: {result:?}; reference={}",
                case["reference_message"]
            );
            assert_eq!(
                case["reference_message"].as_str().unwrap().is_empty(),
                case["accepted"]
            );
            if let Err(error) = result {
                assert_eq!(
                    error.context_value(ContextKey::Field),
                    case["rust_field"].as_str(),
                    "{id}"
                );
                assert_eq!(
                    error.code(),
                    if id == "common-before-schedule" {
                        ErrorCode::UnimplementedOption
                    } else {
                        ErrorCode::ValueOutOfRange
                    }
                );
            }
        }
    }
}
