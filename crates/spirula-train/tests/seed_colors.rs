use nalgebra::Vector3;
use spirula_core::{CancelReason, CancelToken, ErrorCode, TrainConfig, TrainingColorSpaces};
use spirula_io::colmap::{ColmapPoint3D, ColmapPoints3D};
use spirula_train::{ReferenceSplatModel, SeedLayout, initialize_seed_points};

// Predeclared f32 conversion bound propagated through DC=(color-.5)/SH_C0.
// Geometry/SH padding/RNG retain the existing 2e-6/bit-exact gates.
const DC_ABS: f32 = 8e-5;
const DC_REL: f32 = 2e-5;

fn fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/train-init/seed-colors.json"
    ))
    .unwrap()
}
fn scalar(bits: &serde_json::Value) -> f32 {
    f32::from_bits(bits.as_u64().unwrap().try_into().unwrap())
}
fn config(source: &serde_json::Value, target: &serde_json::Value) -> TrainConfig {
    TrainConfig {
        cap_max: 1,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: false,
        sh_degree: 0,
        sb_lobes: 0,
        scale_init: Some(0.35),
        opacity_init: Some(0.1),
        point_color_gamut: source["gamut"].as_str().unwrap().into(),
        point_color_transfer: source["transfer"].as_str().unwrap().into(),
        point_color_is_linear: source["linear"].as_bool(),
        splat_color_gamut: target["gamut"].as_str().unwrap().into(),
        splat_color_transfer: target["transfer"].as_str().unwrap().into(),
        splat_color_is_linear: target["linear"].as_bool(),
        ..Default::default()
    }
}
fn point(rgb: [u8; 3]) -> ColmapPoints3D {
    ColmapPoints3D {
        points: vec![ColmapPoint3D {
            point3d_id: 0,
            xyz: [0.0; 3],
            rgb,
            error: 0.0,
            track: vec![],
        }],
    }
}

#[test]
fn initializer_consumes_all_native_resolved_point_to_splat_profiles() {
    let f = fixture();
    let profiles = f["profiles"].as_array().unwrap();
    let points = point([64, 128, 192]);
    let mut max_error = 0.0_f32;
    for pair in f["pairs"].as_array().unwrap() {
        let a = pair["source"].as_u64().unwrap() as usize;
        let b = pair["target"].as_u64().unwrap() as usize;
        let config = config(&profiles[a], &profiles[b]);
        let layout = SeedLayout::for_points(1, &config).unwrap();
        assert_eq!(layout.splat_color_space.gamut.name(), profiles[b]["gamut"]);
        assert_eq!(
            layout.splat_color_space.transfer.name(),
            profiles[b]["transfer"]
        );
        assert_eq!(
            layout.splat_color_space.linear,
            profiles[b]["linear"].as_bool().unwrap()
        );
        let seed = initialize_seed_points(
            &points,
            &config,
            layout.host_peak_bound_bytes,
            &CancelToken::new(),
        )
        .unwrap();
        for (actual, native) in seed.features_dc[0]
            .iter()
            .zip(pair["seed_dc_f32_bits"].as_array().unwrap())
        {
            let expected = scalar(native);
            let error = (actual - expected).abs();
            max_error = max_error.max(error);
            assert!(
                error <= DC_ABS + DC_REL * expected.abs(),
                "source={a} target={b} DC {actual} != {expected}, abs={error}"
            );
        }
        let geometry = seed
            .means
            .iter()
            .flat_map(|v| v.iter())
            .chain(seed.quats_wxyz.iter().flatten())
            .chain(seed.scales_log.iter().flat_map(|v| v.iter()))
            .chain(&seed.opacities_logit);
        for (actual, native) in geometry.zip(f["seed_geometry_f32_bits"].as_array().unwrap()) {
            assert_eq!(
                actual.to_bits(),
                scalar(native).to_bits(),
                "source={a} target={b} geometry/RNG"
            );
        }
    }
    eprintln!("native seed conversion DC maxabs={max_error}");
}

#[test]
fn random_gray_repeat_preallocation_and_mixed_basis_keep_native_rng_and_padding() {
    let f = fixture();
    let profiles = f["profiles"].as_array().unwrap();
    let points = point([128; 3]);
    let mut max_dc = 0.0_f32;
    for case in f["gray_seeds"].as_array().unwrap() {
        let b = case["target"].as_u64().unwrap() as usize;
        let mut config = config(&profiles[0], &profiles[b]);
        config.cap_max = 8;
        config.min_init_fraction = 0.5;
        config.preallocate_splat_tensors = true;
        config.sh_degree = 2;
        config.sb_lobes = 2;
        let model =
            ReferenceSplatModel::initialize(&points, &config, u64::MAX, &CancelToken::new())
                .unwrap();
        assert_eq!(model.layout().source_count(), 1);
        assert_eq!(model.layout().count(), 4);
        assert_eq!(model.layout().capacity(), 8);
        assert_eq!(
            model.layout().color_space(),
            TrainingColorSpaces::resolve(&config).unwrap().splat
        );
        let view = model.tensors();
        let flatten =
            |v: &[Vector3<f32>]| v.iter().flat_map(|v| v.iter().copied()).collect::<Vec<_>>();
        for (field, actual) in [
            ("means", flatten(view.means)),
            (
                "quats_wxyz",
                view.quats_wxyz.iter().flatten().copied().collect(),
            ),
            ("scales_log", flatten(view.scales_log)),
            ("opacities_logit", view.opacities_logit.to_vec()),
            ("features_dc", flatten(view.features_dc)),
            ("features_sh", view.features_sh.to_vec()),
        ] {
            let expected = case["tensors_f32_bits"][field].as_array().unwrap();
            assert_eq!(actual.len(), expected.len());
            for (i, (actual, native)) in actual.iter().zip(expected).enumerate() {
                let expected = scalar(native);
                let error = (actual - expected).abs();
                if field == "features_dc" {
                    max_dc = max_dc.max(error);
                    assert!(
                        error <= DC_ABS + DC_REL * expected.abs(),
                        "target={b} {field}[{i}]: {actual} != {expected}"
                    );
                } else {
                    assert!(
                        error <= 2e-6,
                        "target={b} {field}[{i}]: {actual} != {expected}"
                    );
                }
                if expected.to_bits() == 0 {
                    assert_eq!(actual.to_bits(), 0);
                }
            }
        }
    }
    eprintln!("native randomized-gray DC maxabs={max_dc}");
}

#[test]
fn model_color_space_cannot_be_relabelled_and_failed_color_initialization_is_retryable() {
    let f = fixture();
    let profiles = f["profiles"].as_array().unwrap();
    let points = point([64, 128, 192]);
    let config = config(&profiles[0], &profiles[0]);
    for field in ["gamut", "linear", "transfer"] {
        let seed = initialize_seed_points(&points, &config, u64::MAX, &CancelToken::new()).unwrap();
        let mut changed = config.clone();
        match field {
            "gamut" => changed.splat_color_gamut = "ACEScg".into(),
            "linear" => changed.splat_color_is_linear = Some(true),
            "transfer" => changed.splat_color_transfer = "aces".into(),
            _ => unreachable!(),
        }
        assert_eq!(
            ReferenceSplatModel::try_from_seed(seed, &changed, u64::MAX, &CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::IntegrityMismatch
        );
    }
    let mut config = config;
    config.splat_color_gamut = "ACEScg".into();
    config.splat_color_transfer = "aces".into();
    let layout = SeedLayout::for_points(1, &config).unwrap();
    assert_eq!(
        ReferenceSplatModel::initialize(
            &points,
            &config,
            layout.host_peak_bound_bytes - 1,
            &CancelToken::new()
        )
        .unwrap_err()
        .code(),
        ErrorCode::ValueOutOfRange
    );
    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    assert_eq!(
        ReferenceSplatModel::initialize(&points, &config, u64::MAX, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    let model = ReferenceSplatModel::initialize(
        &points,
        &config,
        layout.host_peak_bound_bytes,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(
        model.layout().color_space(),
        TrainingColorSpaces::resolve(&config).unwrap().splat
    );
    assert_eq!(
        spirula_train::REFERENCE_MODEL_CONTRACT,
        "reference-f32-soa-v2"
    );
    assert_eq!(points.points[0].rgb, [64, 128, 192]);
}
