use nalgebra::Vector3;
use spirula_core::{CancelReason, CancelToken, ErrorCode, TrainConfig};
use spirula_io::colmap::{ColmapPoint3D, ColmapPoints3D, read_points3d_binary};
use spirula_train::{
    ReferenceModelLayout, ReferenceSplatModel, SeedLayout,
    growth_disabled_q1_uses_initialized_physical_rows, initialize_seed_points, seed_knn_distances,
    seed_knn_host_bytes,
};

fn cases() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/train-init/seed-splats.json"
    ))
    .unwrap()
}
fn inputs(case: &serde_json::Value) -> (ColmapPoints3D, TrainConfig) {
    let xyz = case["xyz"].as_array().unwrap();
    let rgb = case["rgb"].as_array().unwrap();
    let points = ColmapPoints3D {
        points: (0..xyz.len() / 3)
            .map(|i| ColmapPoint3D {
                point3d_id: i as u64,
                xyz: std::array::from_fn(|j| xyz[3 * i + j].as_f64().unwrap()),
                rgb: std::array::from_fn(|j| rgb[3 * i + j].as_u64().unwrap() as u8),
                error: 0.0,
                track: vec![],
            })
            .collect(),
    };
    let c = &case["config"];
    let config = TrainConfig {
        cap_max: c["cap_max"].as_i64().unwrap() as i32,
        min_init_fraction: c["min_init_fraction"].as_f64().unwrap() as f32,
        preallocate_splat_tensors: c["preallocate_splat_tensors"].as_bool().unwrap(),
        sh_degree: c["sh_degree"].as_i64().unwrap() as i32,
        sb_lobes: c["sb_lobes"].as_i64().unwrap() as i32,
        scale_init: c["scale_init"].as_f64().map(|v| v as f32),
        opacity_init: c["opacity_init"].as_f64().map(|v| v as f32),
        ..Default::default()
    };
    (points, config)
}

#[test]
fn native_seed_layout_and_every_active_and_padding_tensor_match() {
    let bundle = spirula_io::oracle_manifest::OracleBundle::open(
        &spirula_io::fixtures::default_fixture_root().join("oracle/seed-config-step-v1"),
        spirula_io::oracle_manifest::OracleBudget::default(),
    )
    .unwrap();
    let mut max_error = 0.0_f32;
    for seed in bundle.seeds() {
        let case = bundle.seed_input(seed).unwrap();
        let (points, config) = inputs(&case);
        let basis =
            spirula_core::ColorBasis::try_new(config.sh_degree as u32, config.sb_lobes as u32)
                .unwrap();
        assert_eq!(
            basis.sh_cells() as u64,
            case["stored_basis"]["sh_cells"].as_u64().unwrap()
        );
        assert_eq!(
            basis.sb_cells() as u64,
            case["stored_basis"]["sb_cells"].as_u64().unwrap()
        );
        for native in case["stored_basis"]["launches"].as_array().unwrap() {
            let active = basis.activate_sh(native["requested"].as_i64().unwrap() as i32);
            assert_eq!(active.stored(), basis);
            assert_eq!(
                u64::from(active.sh_degree()),
                native["sh_degree"].as_u64().unwrap()
            );
            assert_eq!(
                u64::from(active.sb_lobes()),
                native["sb_lobes"].as_u64().unwrap()
            );
            assert_eq!(
                active.sb_first_cell() as u64,
                native["sb_base"].as_u64().unwrap()
            );
        }
        if case.get("error").is_some() {
            assert_eq!(
                initialize_seed_points(&points, &config, u64::MAX, &CancelToken::new())
                    .unwrap_err()
                    .code(),
                ErrorCode::ValueOutOfRange
            );
            continue;
        }
        let layout = SeedLayout::for_points(points.num(), &config).unwrap();
        assert_eq!(layout.count as u64, case["num"].as_u64().unwrap());
        assert_eq!(layout.capacity as u64, case["cap"].as_u64().unwrap());
        assert_eq!(
            layout.color_coefficients as u64,
            case["K"].as_u64().unwrap()
        );
        let result = initialize_seed_points(
            &points,
            &config,
            layout.host_peak_bound_bytes,
            &CancelToken::new(),
        )
        .unwrap();
        let flatten =
            |v: &Vec<Vector3<f32>>| v.iter().flat_map(|v| v.iter().copied()).collect::<Vec<_>>();
        for (field, actual) in [
            ("means", flatten(&result.means)),
            (
                "quats_wxyz",
                result.quats_wxyz.iter().flatten().copied().collect(),
            ),
            ("scales_log", flatten(&result.scales_log)),
            ("opacities_logit", result.opacities_logit.clone()),
            ("features_dc", flatten(&result.features_dc)),
            ("features_sh", result.features_sh.clone()),
        ] {
            let expected = bundle.read_tensor_f32(seed, field).unwrap();
            assert_eq!(actual.len(), expected.len(), "{} {field}", case["name"]);
            let mut group_error = 0.0_f32;
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                let error = (actual - expected).abs();
                group_error = group_error.max(error);
                max_error = max_error.max(error);
                assert!(
                    error <= 2e-6,
                    "{} {field}[{index}] {actual} != {expected} abs={error}",
                    case["name"]
                );
                // Padding is a storage contract, not a numeric approximation.
                let active = match field {
                    "quats_wxyz" => layout.count * 4,
                    "opacities_logit" => layout.count,
                    "features_sh" => layout.count * layout.color_coefficients * 3,
                    _ => layout.count * 3,
                };
                if index >= active {
                    assert_eq!(actual.to_bits(), 0);
                }
            }
            eprintln!(
                "seed {} {field}: {} floats, maxabs={group_error}",
                case["name"],
                actual.len()
            );
        }
        let distances = seed_knn_distances(
            &result.means[..layout.distinct_count],
            u64::MAX,
            &CancelToken::new(),
        )
        .unwrap();
        for (actual, expected) in distances
            .iter()
            .zip(case["distinct_knn_f32_bits"].as_array().unwrap())
        {
            assert_eq!(
                u64::from(actual.to_bits()),
                expected.as_u64().unwrap(),
                "{} KNN",
                case["name"]
            );
        }
        assert!(result.rng_draws > 0);
        let pointers = (
            result.means.as_ptr(),
            result.quats_wxyz.as_ptr(),
            result.scales_log.as_ptr(),
            result.opacities_logit.as_ptr(),
            result.features_dc.as_ptr(),
            result.features_sh.as_ptr(),
        );
        let model = ReferenceSplatModel::try_from_seed(
            result,
            &config,
            layout.retained_payload_bytes,
            &CancelToken::new(),
        )
        .unwrap();
        let view = model.tensors();
        assert_eq!(
            pointers,
            (
                view.means.as_ptr(),
                view.quats_wxyz.as_ptr(),
                view.scales_log.as_ptr(),
                view.opacities_logit.as_ptr(),
                view.features_dc.as_ptr(),
                view.features_sh.as_ptr(),
            ),
            "native model ownership must move all six allocations without normalization/copy"
        );
        assert_eq!(model.retained_host_bytes(), layout.retained_payload_bytes);
        let facts = model.layout();
        assert_eq!(facts.source_count(), points.num());
        assert_eq!(facts.distinct_count(), layout.distinct_count);
        assert_eq!(facts.count(), layout.count);
        assert_eq!(facts.capacity(), layout.capacity);
        assert_eq!(facts.basis().sh_degree(), config.sh_degree as u32);
        assert_eq!(facts.basis().sb_lobes(), config.sb_lobes as u32);
        assert_eq!(facts.basis().row_cells(), layout.color_coefficients);
        assert_eq!(facts.storage_payload_bytes(), layout.retained_payload_bytes);
        assert_eq!(
            facts.initialization_peak_bytes(),
            layout.host_peak_bound_bytes
        );
    }
    eprintln!("seed native oracle max absolute error={max_error}");
}

#[test]
fn equal_color_row_lengths_cannot_relabel_sh_as_spherical_beta() {
    use spirula_core::ColorBasis;
    let fixture = cases();
    let (points, mut config) = inputs(&fixture["cases"][0]);
    config.sh_degree = 2;
    let sh = SeedLayout::for_points(points.num(), &config).unwrap();
    let seed = initialize_seed_points(&points, &config, u64::MAX, &CancelToken::new()).unwrap();
    config.sh_degree = 0;
    config.sb_lobes = 4;
    let sb = SeedLayout::for_points(points.num(), &config).unwrap();
    assert_eq!(sh.color_coefficients, sb.color_coefficients);
    assert_eq!(sh.retained_payload_bytes, sb.retained_payload_bytes);
    assert_ne!(sh, sb);
    assert_eq!(
        ReferenceSplatModel::try_from_seed(seed, &config, u64::MAX, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::IntegrityMismatch
    );
    assert!(ColorBasis::try_new(5, 0).is_err());
    assert!(ColorBasis::try_new(0, 9).is_err());
    assert!(ColorBasis::try_new(u32::MAX, 0).is_err());
    assert_eq!(ColorBasis::try_new(4, 8).unwrap().row_cells(), 40);
}

#[test]
fn native_model_rejects_bad_layout_shapes_nonfinite_quaternions_and_padding() {
    let fixture = cases();
    let (points, mut config) = inputs(&fixture["cases"][0]);
    config.preallocate_splat_tensors = true;
    let original = initialize_seed_points(&points, &config, u64::MAX, &CancelToken::new()).unwrap();
    for mutation in [
        "layout",
        "means",
        "quats",
        "scales",
        "opacity",
        "dc",
        "sh",
        "nan",
        "zero_quat",
        "padding",
        "negative_zero_padding",
    ] {
        let mut bad = original.clone();
        match mutation {
            "layout" => bad.layout.count += 1,
            "means" => {
                bad.means.pop();
            }
            "quats" => {
                bad.quats_wxyz.pop();
            }
            "scales" => {
                bad.scales_log.pop();
            }
            "opacity" => {
                bad.opacities_logit.pop();
            }
            "dc" => {
                bad.features_dc.pop();
            }
            "sh" => bad.features_sh.push(0.0),
            "nan" => bad.scales_log[0].x = f32::NAN,
            "zero_quat" => bad.quats_wxyz[0] = [0.0; 4],
            "padding" => bad.opacities_logit[bad.layout.count] = 0.1,
            "negative_zero_padding" => bad.quats_wxyz[bad.layout.count][3] = -0.0,
            _ => unreachable!(),
        }
        assert_eq!(
            ReferenceSplatModel::try_from_seed(bad, &config, u64::MAX, &CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::IntegrityMismatch,
            "{mutation}"
        );
    }
    assert!(
        ReferenceSplatModel::try_from_seed(original, &config, u64::MAX, &CancelToken::new())
            .is_ok()
    );
}

#[test]
fn native_model_accounts_actual_vec_capacity_and_retries_after_rejection() {
    let fixture = cases();
    let (points, config) = inputs(&fixture["cases"][0]);
    let layout = ReferenceModelLayout::for_points(points.num(), &config).unwrap();
    let mut seed = initialize_seed_points(&points, &config, u64::MAX, &CancelToken::new()).unwrap();
    seed.features_dc.reserve_exact(32);
    let bytes = layout.storage_payload_bytes()
        + ((seed.features_dc.capacity() - seed.features_dc.len()) * size_of::<Vector3<f32>>())
            as u64;
    let duplicate = seed.clone();
    assert_eq!(
        ReferenceSplatModel::try_from_seed(seed, &config, bytes - 1, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    // Vec::clone need not preserve spare capacity: re-account, never reuse the
    // source model's byte counter. The input cloud/config remain reusable.
    let model =
        ReferenceSplatModel::try_from_seed(duplicate, &config, u64::MAX, &CancelToken::new())
            .unwrap();
    assert!(model.retained_host_bytes() >= layout.storage_payload_bytes());
    let mut enlarged =
        initialize_seed_points(&points, &config, u64::MAX, &CancelToken::new()).unwrap();
    enlarged.features_dc.reserve_exact(32);
    let enlarged_bytes = layout.storage_payload_bytes()
        + ((enlarged.features_dc.capacity() - enlarged.features_dc.len())
            * size_of::<Vector3<f32>>()) as u64;
    let enlarged_model =
        ReferenceSplatModel::try_from_seed(enlarged, &config, enlarged_bytes, &CancelToken::new())
            .unwrap();
    assert_eq!(enlarged_model.retained_host_bytes(), enlarged_bytes);
    assert_eq!(
        ReferenceSplatModel::initialize(
            &points,
            &config,
            layout.initialization_peak_bytes() - 1,
            &CancelToken::new()
        )
        .unwrap_err()
        .code(),
        ErrorCode::ValueOutOfRange
    );
    assert!(
        ReferenceSplatModel::initialize(
            &points,
            &config,
            layout.initialization_peak_bytes(),
            &CancelToken::new()
        )
        .is_ok()
    );
    let canceled = CancelToken::new();
    canceled.request(CancelReason::User);
    assert_eq!(
        ReferenceSplatModel::initialize(&points, &config, u64::MAX, &canceled)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    let seed = initialize_seed_points(&points, &config, u64::MAX, &CancelToken::new()).unwrap();
    assert_eq!(
        ReferenceSplatModel::try_from_seed(seed, &config, u64::MAX, &canceled)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
}

#[test]
fn layout_queries_keep_reference_color_fallback_and_explicit_rec709_distinct() {
    use spirula_core::{ColorGamut, TrainingColorSpaces};
    let config = TrainConfig {
        cap_max: 16,
        sh_degree: 0,
        image_color_gamut: "ACEScg".into(),
        image_color_transfer: "filmic".into(),
        point_color_gamut: "none".into(),
        splat_color_gamut: "ACEScg".into(),
        splat_color_transfer: "filmic".into(),
        ..Default::default()
    };
    let layout = ReferenceModelLayout::for_points(4, &config).unwrap();
    let mut explicit = config.clone();
    explicit.point_color_gamut = "Rec.709".into();
    let colors = TrainingColorSpaces::resolve(&explicit).unwrap();
    assert_eq!(colors.point.gamut, ColorGamut::Rec709);
    assert_ne!(colors.point, colors.splat);
    assert_eq!(
        ReferenceModelLayout::for_points(4, &explicit).unwrap(),
        layout
    );
    explicit.splat_color_gamut = "Rec.709".into();
    assert_ne!(
        ReferenceModelLayout::for_points(4, &explicit).unwrap(),
        layout
    );
    explicit.point_color_transfer = "srgb".into();
    assert!(ReferenceModelLayout::for_points(4, &explicit).is_ok());
}

#[test]
fn seed_budget_cancel_and_invalid_inputs_never_publish_partial_output() {
    let fixture = cases();
    let (points, mut config) = inputs(&fixture["cases"][0]);
    let layout = SeedLayout::for_points(points.num(), &config).unwrap();
    assert_eq!(
        initialize_seed_points(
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
        initialize_seed_points(&points, &config, u64::MAX, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    config.cap_max = 0;
    assert_eq!(
        SeedLayout::for_points(points.num(), &config)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    config.cap_max = 16;
    config.opacity_init = Some(1.0);
    assert_eq!(
        SeedLayout::for_points(points.num(), &config)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    config.opacity_init = Some(0.1);
    config.scale_init = Some(f32::NAN);
    assert_eq!(
        SeedLayout::for_points(points.num(), &config)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    config.scale_init = Some(0.35);
    config.point_color_is_linear = Some(true);
    assert!(SeedLayout::for_points(points.num(), &config).is_ok());
    config.splat_color_is_linear = Some(true);
    assert!(SeedLayout::for_points(points.num(), &config).is_ok());
    let mut invalid = points.clone();
    invalid.points[0].xyz[0] = f64::MAX;
    assert_eq!(
        initialize_seed_points(&invalid, &config, u64::MAX, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    assert_eq!(
        SeedLayout::for_points(usize::MAX, &config)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
}

#[test]
fn knn_matches_independent_quadratic_reference_with_duplicates_and_outlier() {
    let mut state = 42u64;
    let mut points = Vec::new();
    for i in 0..257 {
        let mut component = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 32) as i32) as f32 / 1e7
        };
        let point = if i % 11 == 0 {
            Vector3::zeros()
        } else {
            Vector3::new(component(), component(), component())
        };
        points.push(point);
    }
    points.push(Vector3::repeat(1e9));
    let actual = seed_knn_distances(
        &points,
        seed_knn_host_bytes(points.len()).unwrap(),
        &CancelToken::new(),
    )
    .unwrap();
    for (i, point) in points.iter().enumerate() {
        let mut distances = points
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, p)| {
                let x = point.x - p.x;
                let y = point.y - p.y;
                let z = point.z - p.z;
                z.mul_add(z, x.mul_add(x, y * y))
            })
            .collect::<Vec<_>>();
        distances.sort_by(f32::total_cmp);
        let expected =
            (distances[..4].iter().map(|&v| f64::from(v)).sum::<f64>() / 4.0).sqrt() as f32;
        assert_eq!(actual[i].to_bits(), expected.to_bits(), "row {i}");
    }
}

#[test]
fn knn_empty_single_budgets_and_cancel() {
    let cancel = CancelToken::new();
    assert!(
        seed_knn_distances(&[], seed_knn_host_bytes(0).unwrap(), &cancel)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        seed_knn_distances(&[Vector3::zeros()], u64::MAX, &cancel).unwrap(),
        vec![0.01]
    );
    assert_eq!(
        seed_knn_distances(&[Vector3::zeros()], 0, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    assert_eq!(
        seed_knn_distances(&[Vector3::repeat(f32::NAN)], u64::MAX, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    cancel.request(CancelReason::Shutdown);
    assert_eq!(
        seed_knn_distances(&[Vector3::zeros()], u64::MAX, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
}

#[test]
fn representative_knn_pressure_uses_bounded_linear_storage() {
    let count = 20_000;
    let points: Vec<_> = (0..count)
        .map(|i| {
            Vector3::new(
                (i % 100) as f32,
                (i / 100 % 100) as f32,
                (i / 10_000) as f32,
            )
        })
        .chain([Vector3::repeat(1e9)])
        .collect();
    let bound = seed_knn_host_bytes(points.len()).unwrap();
    let begin = std::time::Instant::now();
    let output = seed_knn_distances(&points, bound, &CancelToken::new()).unwrap();
    assert_eq!(output.len(), points.len());
    assert!(output.iter().all(|v| v.is_finite() && *v > 0.0));
    assert_eq!(output[0], (5.0_f64 / 4.0).sqrt() as f32);
    eprintln!(
        "seed_knn pressure: rows={} host_payload_bound={} elapsed_ms={}",
        points.len(),
        bound,
        begin.elapsed().as_millis()
    );
}

#[test]
fn truck_knn_reports_real_cloud_working_set_and_duration() {
    let Some(root) = std::env::var_os("SPIRULA_TRUCK_DATASET").map(std::path::PathBuf::from) else {
        eprintln!("Truck KNN measurement skipped because SPIRULA_TRUCK_DATASET is unset");
        return;
    };
    let cancel = CancelToken::new();
    let cloud = read_points3d_binary(&root.join("sparse/0/points3D.bin"), Some(&cancel)).unwrap();
    let points: Vec<_> = cloud
        .points
        .iter()
        .map(|point| Vector3::from(point.xyz.map(|coordinate| coordinate as f32)))
        .collect();
    drop(cloud);
    assert_eq!(points.len(), 136_029);
    let host_payload_bound = seed_knn_host_bytes(points.len()).unwrap();
    let started = std::time::Instant::now();
    let distances = seed_knn_distances(&points, host_payload_bound, &cancel).unwrap();
    let elapsed_ms = started.elapsed().as_millis();
    assert_eq!(distances.len(), points.len());
    assert!(
        distances
            .iter()
            .all(|&value| value.is_finite() && value >= 0.0)
    );
    eprintln!(
        "Truck seed KNN rows={} host_payload_bound={host_payload_bound} borrowed_point_bytes={} elapsed_ms={elapsed_ms}",
        points.len(),
        std::mem::size_of_val(points.as_slice())
    );
}

#[test]
fn in_progress_knn_cancellation_returns_no_output_and_can_retry() {
    let points: Vec<_> = (0..100_000)
        .map(|i| {
            Vector3::new(
                (i % 100) as f32,
                (i / 100 % 100) as f32,
                (i / 10_000) as f32,
            )
        })
        .collect();
    let original = points.clone();
    let cancel = CancelToken::new();
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let worker_cancel = cancel.clone();
        let worker_points = &points;
        let worker = scope.spawn(move || {
            tx.send(()).unwrap();
            seed_knn_distances(worker_points, u64::MAX, &worker_cancel)
        });
        rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(3));
        cancel.request(CancelReason::User);
        assert_eq!(
            worker.join().unwrap().unwrap_err().code(),
            ErrorCode::Canceled
        );
    });
    assert_eq!(points, original);
    let retry = seed_knn_distances(&points[..100], u64::MAX, &CancelToken::new()).unwrap();
    assert_eq!(retry.len(), 100);
}

#[test]
fn returned_capacity_payload_is_within_admitted_layout_and_repeat_is_deterministic() {
    let fixture = cases();
    let (points, config) = inputs(
        fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "preallocated")
            .unwrap(),
    );
    let layout = SeedLayout::for_points(points.num(), &config).unwrap();
    let result = initialize_seed_points(
        &points,
        &config,
        layout.host_peak_bound_bytes,
        &CancelToken::new(),
    )
    .unwrap();
    let payload =
        (result.means.capacity() + result.scales_log.capacity() + result.features_dc.capacity())
            * size_of::<Vector3<f32>>()
            + result.quats_wxyz.capacity() * size_of::<[f32; 4]>()
            + result.opacities_logit.capacity() * size_of::<f32>()
            + result.features_sh.capacity() * size_of::<f32>();
    assert!(payload as u64 <= layout.retained_payload_bytes);
    let repeated = initialize_seed_points(
        &points,
        &config,
        layout.host_peak_bound_bytes,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(repeated.means, result.means);
    assert_eq!(repeated.quats_wxyz, result.quats_wxyz);
    assert_eq!(repeated.rng_draws, result.rng_draws);
}

#[test]
fn growth_disabled_q1_keeps_logical_cap_but_allocates_initialized_rows() {
    let mut config = TrainConfig {
        cap_max: 1_000_000,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: true,
        sh_degree: 3,
        quantization_level: 1,
        use_fused_proj_bwd_optim: true,
        refine_every: 0,
        ..Default::default()
    };
    assert!(growth_disabled_q1_uses_initialized_physical_rows(&config));
    let layout = SeedLayout::for_points(136_029, &config).unwrap();
    assert_eq!(layout.count, 136_029);
    assert_eq!(layout.capacity, 136_029);
    assert_eq!(config.cap_max, 1_000_000);
    assert!(config.preallocate_splat_tensors);
    config.quantization_level = 0;
    assert!(!growth_disabled_q1_uses_initialized_physical_rows(&config));
    let q0 = SeedLayout::for_points(136_029, &config).unwrap();
    assert_eq!(q0.count, 136_029);
    assert_eq!(q0.capacity, 1_000_000);
}
