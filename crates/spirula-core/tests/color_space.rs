use nalgebra::Vector3;
use spirula_core::{
    ColorGamut, ColorTransfer, ErrorCode, PointToSplatTransform, TrainConfig, TrainingColorSpaces,
    WorkingColorSpace,
};

// Chosen before comparing the implementation: f32 gamut/inverse/curve
// operations, including nonlinear HDR inverses. Not a PSNR acceptance bound.
const COLOR_ABS: f32 = 2e-5;
const COLOR_REL: f32 = 2e-5;

fn fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/train-init/seed-colors.json"
    ))
    .unwrap()
}
fn scalar(bits: &serde_json::Value) -> f32 {
    f32::from_bits(bits.as_u64().unwrap().try_into().unwrap())
}
fn space(v: &serde_json::Value) -> WorkingColorSpace {
    WorkingColorSpace {
        gamut: match v["gamut"].as_str().unwrap() {
            "" | "Rec.709" => ColorGamut::Rec709,
            "ACES2065-1" => ColorGamut::Aces2065,
            "ACEScg" => ColorGamut::AcesCg,
            "Rec.2020" => ColorGamut::Rec2020,
            "AdobeRGB" => ColorGamut::AdobeRgb,
            "DCI-P3" => ColorGamut::DciP3,
            _ => unreachable!(),
        },
        linear: v["linear"].as_bool().unwrap(),
        transfer: match v["transfer"].as_str().unwrap() {
            "srgb" => ColorTransfer::Srgb,
            "srgb-clamped" => ColorTransfer::SrgbClamped,
            "aces" => ColorTransfer::Aces,
            "filmic" => ColorTransfer::Filmic,
            "uncharted2" => ColorTransfer::Uncharted2,
            _ => unreachable!(),
        },
    }
}

#[test]
fn all_native_color_pairs_match_on_negative_threshold_saturated_and_hdr_inputs() {
    let f = fixture();
    assert_eq!(
        f["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    let profiles = f["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .map(space)
        .collect::<Vec<_>>();
    let probes = f["probes_f32_bits"]
        .as_array()
        .unwrap()
        .iter()
        .map(scalar)
        .collect::<Vec<_>>();
    let mut max_abs = 0.0_f32;
    let mut max_scaled = 0.0_f32;
    for pair in f["pairs"].as_array().unwrap() {
        let a = pair["source"].as_u64().unwrap() as usize;
        let b = pair["target"].as_u64().unwrap() as usize;
        let transform = PointToSplatTransform::new(profiles[a], profiles[b]).unwrap();
        let expected = pair["rgb_f32_bits"].as_array().unwrap();
        for (i, input) in probes.as_chunks::<3>().0.iter().enumerate() {
            let actual = transform.apply(Vector3::from(*input)).unwrap();
            for axis in 0..3 {
                let expected = scalar(&expected[3 * i + axis]);
                let abs = (actual[axis] - expected).abs();
                let limit = COLOR_ABS + COLOR_REL * expected.abs();
                max_abs = max_abs.max(abs);
                max_scaled = max_scaled.max(abs / limit);
                assert!(
                    actual[axis].is_finite() && abs <= limit,
                    "source={a} target={b} probe={i} axis={axis}: {} != {expected} abs={abs} limit={limit}",
                    actual[axis]
                );
                if a == b {
                    assert_eq!(actual[axis].to_bits(), input[axis].to_bits());
                }
            }
        }
    }
    assert_eq!(profiles.len(), 60);
    assert_eq!(f["pairs"].as_array().unwrap().len(), 3600);
    eprintln!("native color RGB maxabs={max_abs} max fraction of bound={max_scaled}");
}

#[test]
fn native_resolved_declarations_preserve_per_half_fallback_and_rec709_override() {
    let f = fixture();
    for row in f["resolutions"].as_array().unwrap() {
        let c = &row["config"];
        let config = TrainConfig {
            image_color_gamut: c["image_color_gamut"].as_str().unwrap().into(),
            point_color_gamut: c["point_color_gamut"].as_str().unwrap().into(),
            splat_color_gamut: c["splat_color_gamut"].as_str().unwrap().into(),
            image_color_transfer: c["image_color_transfer"].as_str().unwrap().into(),
            point_color_transfer: c["point_color_transfer"].as_str().unwrap().into(),
            splat_color_transfer: c["splat_color_transfer"].as_str().unwrap().into(),
            image_color_is_linear: c["image_color_is_linear"].as_bool(),
            point_color_is_linear: c["point_color_is_linear"].as_bool(),
            splat_color_is_linear: c["splat_color_is_linear"].as_bool(),
            ..Default::default()
        };
        let resolved = TrainingColorSpaces::resolve(&config).unwrap();
        assert_eq!(resolved.image, space(&row["resolved"]["image"]));
        assert_eq!(resolved.point, space(&row["resolved"]["point"]));
        assert_eq!(resolved.splat, space(&row["resolved"]["splat"]));
    }
    assert_eq!(f["resolutions"].as_array().unwrap().len(), 64);
}

#[test]
fn equal_clipped_curves_do_not_clamp_hdr_or_negative_on_storage_encoding_change() {
    for transfer in [
        ColorTransfer::SrgbClamped,
        ColorTransfer::Aces,
        ColorTransfer::Filmic,
        ColorTransfer::Uncharted2,
    ] {
        let source = WorkingColorSpace {
            gamut: ColorGamut::Rec709,
            linear: true,
            transfer,
        };
        let target = WorkingColorSpace {
            linear: false,
            ..source
        };
        let output = PointToSplatTransform::new(source, target)
            .unwrap()
            .apply(Vector3::new(-0.25, 0.5, 16.0))
            .unwrap();
        assert!(output.x < 0.0 && output.z > 1.0, "{transfer:?}: {output:?}");
    }
}

#[test]
fn invalid_declarations_and_nonfinite_color_results_are_typed_failures() {
    for field in [
        "image_color_gamut",
        "point_color_gamut",
        "splat_color_gamut",
        "image_color_transfer",
        "point_color_transfer",
        "splat_color_transfer",
    ] {
        let mut config = TrainConfig::default();
        match field {
            "image_color_gamut" => config.image_color_gamut = "invalid".into(),
            "point_color_gamut" => config.point_color_gamut = "invalid".into(),
            "splat_color_gamut" => config.splat_color_gamut = "invalid".into(),
            "image_color_transfer" => config.image_color_transfer = "invalid".into(),
            "point_color_transfer" => config.point_color_transfer = "invalid".into(),
            "splat_color_transfer" => config.splat_color_transfer = "invalid".into(),
            _ => unreachable!(),
        }
        let error = TrainingColorSpaces::resolve(&config).unwrap_err();
        assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(
            error.context_value(spirula_core::ContextKey::Field),
            Some(field)
        );
    }
    let source = TrainingColorSpaces::resolve(&TrainConfig::default())
        .unwrap()
        .point;
    let transform = PointToSplatTransform::new(source, source).unwrap();
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            transform.apply(Vector3::repeat(x)).unwrap_err().code(),
            ErrorCode::ValueOutOfRange
        );
    }
    let transform = PointToSplatTransform::new(
        source,
        WorkingColorSpace {
            linear: true,
            ..source
        },
    )
    .unwrap();
    assert_eq!(
        transform
            .apply(Vector3::repeat(f32::MAX))
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    let f = fixture();
    let profiles = f["profiles"].as_array().unwrap();
    let overflows = f["overflow_pairs"].as_array().unwrap();
    assert_eq!(overflows.len(), 4);
    for pair in overflows {
        assert!(
            pair["output_f32_bits"]
                .as_array()
                .unwrap()
                .iter()
                .all(|v| !scalar(v).is_finite())
        );
        let source = space(&profiles[pair["source"].as_u64().unwrap() as usize]);
        let target = space(&profiles[pair["target"].as_u64().unwrap() as usize]);
        assert_eq!(
            PointToSplatTransform::new(source, target)
                .unwrap()
                .apply(Vector3::repeat(f32::MAX))
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange
        );
    }
}
