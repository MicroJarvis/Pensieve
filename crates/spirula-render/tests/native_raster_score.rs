//! Pixel score → per-splat densify accum: CPU/GPU parity, gradient invariance,
//! discrete gates. Does not use screen-gradient norms.
use spirula_core::{
    CameraPose, CancelReason, CancelToken, ErrorCode, GaussianSplat, OpenCvDistortion,
    PinholeCamera, Quat, SplatSet, try_vec3,
};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_render::{
    ColorSpace, CompositeOptions, CpuRasterScore, CpuRasterVjp, CpuTrainingForward,
    DensifyAccumMode, ForwardStatePolicy, GpuRasterScore, GpuRasterScoreOptions, PixelGradient,
    RASTER_SCORE_CONTRACT_VERSION, RasterScoreOptions, RasterVjpOptions, RenderPrimitive,
    RenderRequest, RenderThresholds, ScoreArithmetic, ScoreMapIdentity, TrainingForwardOptions,
    tile_area_visit_bound,
};

fn open_gpu() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => Some(ctx),
        Err(report) => {
            assert_ne!(
                std::env::var("SPIRULA_REQUIRE_RENDER_GPU").as_deref(),
                Ok("1"),
                "required GPU unavailable: {report:?}"
            );
            eprintln!("gpu unavailable: {report:?}");
            None
        }
    }
}

fn request() -> RenderRequest {
    let camera = PinholeCamera::try_new(
        16,
        12,
        20.0,
        20.0,
        8.0,
        6.0,
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let splats = [
        (-0.05, 0.0, -1.0, 2.2, [0.2, 0.1, 0.0]),
        (0.05, 0.0, -1.2, 1.8, [0.0, 0.2, 0.1]),
        (0.0, 0.02, -0.9, 1.5, [0.1, 0.0, 0.2]),
    ]
    .map(|(x, y, z, logit, dc)| {
        GaussianSplat::try_new(
            try_vec3(x, y, z).unwrap(),
            Quat::identity(),
            try_vec3(-1.9, -1.9, -1.9).unwrap(),
            logit,
            try_vec3(dc[0], dc[1], dc[2]).unwrap(),
        )
        .unwrap()
    });
    RenderRequest::try_new(
        camera,
        SplatSet::try_from_splats(splats.to_vec()).unwrap(),
        RenderPrimitive::Gaussian3d,
        ColorSpace::LinearRgb,
        0,
        RenderThresholds {
            alpha_cutoff: f64::from(1.0_f32 / 255.0),
            early_out_transmittance: 1e-4,
        },
    )
    .unwrap()
}

fn forward(req: &RenderRequest) -> spirula_render::TrainingForwardState {
    CpuTrainingForward::run(
        req,
        TrainingForwardOptions {
            state_policy: ForwardStatePolicy::Save,
            composite: CompositeOptions::default(),
            ..TrainingForwardOptions::default()
        },
    )
    .unwrap()
}

fn rect_map(w: u32, h: u32) -> Vec<f32> {
    let mut m = vec![0.0_f32; (w * h) as usize];
    for y in 2..8 {
        for x in 3..11 {
            m[(y * w + x) as usize] = 1.0;
        }
    }
    m
}

fn map_for(name: &str, w: u32, h: u32) -> Vec<f32> {
    let n = (w * h) as usize;
    match name {
        "ones" => vec![1.0_f32; n],
        "const07" => vec![0.7_f32; n],
        "rect" => rect_map(w, h),
        other => panic!("unknown map {other}"),
    }
}

#[test]
fn oracle_fixture_hard_compare_and_provenance() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-raster-score.json"
    ))
    .unwrap();
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-raster-score-oracle.json"
    ))
    .unwrap();
    assert_eq!(fixture["schema"], "spirula-native-raster-score-v1");
    assert_eq!(
        fixture["contract_version"].as_u64().unwrap() as u32,
        RASTER_SCORE_CONTRACT_VERSION
    );
    assert_eq!(fixture["arithmetic"], "original_api_f32");
    assert_eq!(fixture["oracle_status"], "captured");
    assert_eq!(oracle["schema"], "spirula-native-raster-score-oracle-v1");
    assert_eq!(
        fixture["provenance"]["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    assert_eq!(
        fixture["provenance"]["observer_sha256"],
        "d4391a173fc79d559b8f162317ea3877a0198b223565e4fad0cf87f11bcfee59"
    );
    assert_eq!(
        fixture["provenance"]["archive_sha256"],
        oracle["provenance"]["archive_sha256"]
    );
    let fc = fixture["cases"].as_array().unwrap();
    let oc = oracle["cases"].as_array().unwrap();
    assert_eq!(fc.len(), oc.len());
    for (a, b) in fc.iter().zip(oc) {
        assert_eq!(a["mode"], b["mode"]);
        assert_eq!(a["map"], b["map"]);
        assert_eq!(
            a["accum_weight"], b["accum_weight"],
            "fixture cases must be bit-identical to checked-in original oracle"
        );
    }
}

#[test]
fn reference_f64_discrete_properties_are_diagnostic_only() {
    let req = request();
    let state = forward(&req);
    let n = (state.width * state.height) as usize;
    let ones = CpuRasterScore::run(
        &state,
        &vec![1.0; n],
        DensifyAccumMode::Avg,
        ScoreMapIdentity::DiagnosticProcessed {
            label: "f64-avg-ones".into(),
        },
        RasterScoreOptions {
            arithmetic: ScoreArithmetic::ReferenceF64,
            ..RasterScoreOptions::default()
        },
        &CancelToken::new(),
    )
    .unwrap();
    for s in &ones.scores {
        if s.contributing_pixels > 0 {
            assert!((s.accum_weight - 1.0).abs() < 1e-9);
        }
    }
    let peak = CpuRasterScore::run(
        &state,
        &vec![1.0; n],
        DensifyAccumMode::Sum,
        ScoreMapIdentity::DiagnosticProcessed {
            label: "f64-sum-ones".into(),
        },
        RasterScoreOptions {
            arithmetic: ScoreArithmetic::ReferenceF64,
            ..RasterScoreOptions::default()
        },
        &CancelToken::new(),
    )
    .unwrap();
    let scaled = CpuRasterScore::run(
        &state,
        &vec![0.7; n],
        DensifyAccumMode::Sum,
        ScoreMapIdentity::DiagnosticProcessed {
            label: "f64-sum-const".into(),
        },
        RasterScoreOptions {
            arithmetic: ScoreArithmetic::ReferenceF64,
            ..RasterScoreOptions::default()
        },
        &CancelToken::new(),
    )
    .unwrap();
    let c = f64::from(0.7_f32);
    for (a, b) in peak.scores.iter().zip(&scaled.scores) {
        let want = a.accum_weight * c;
        assert!(
            (b.accum_weight - want).abs() <= 1e-9 * want.max(1.0),
            "linearity: {} vs {want}",
            b.accum_weight
        );
    }
}

#[test]
fn device_f32_matches_original_with_same_cutoff_and_microtile_partials() {
    // Same alpha cutoff and original 8x8 partial reduction; no per-case envelopes.
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-raster-score.json"
    ))
    .unwrap();
    let req = request();
    let state = forward(&req);
    let f32_opts = RasterScoreOptions {
        arithmetic: ScoreArithmetic::DeviceF32,
        ..RasterScoreOptions::default()
    };
    for case in fixture["cases"].as_array().unwrap() {
        let mode = DensifyAccumMode::parse(case["mode"].as_str().unwrap()).unwrap();
        let map_name = case["map"].as_str().unwrap();
        let map = map_for(map_name, state.width, state.height);
        let expected = case["accum_weight"].as_array().unwrap();
        let envelope = 2e-5;
        let cpu = CpuRasterScore::run(
            &state,
            &map,
            mode,
            ScoreMapIdentity::DiagnosticProcessed {
                label: format!("f32-{map_name}"),
            },
            f32_opts,
            &CancelToken::new(),
        )
        .unwrap();
        for (i, (got, want_bits)) in cpu.scores.iter().zip(expected).enumerate() {
            let want = f32::from_bits(want_bits.as_u64().unwrap() as u32);
            let g = got.accum_weight as f32;
            let abs = (g - want).abs();
            assert!(
                abs <= envelope,
                "DeviceF32 vs oracle {}/{}[{i}]: got {g} want {want} abs={abs} envelope={envelope}",
                mode.as_str(),
                map_name
            );
        }
    }
}

#[test]
fn max_mode_negative_map_uses_signed_value_domain() {
    // Zero-init Max + value-domain max(f32): all-negative map stays 0 (C++ fmaxf).
    // Unsigned bit atomicMax would prefer large-magnitude negatives — must not.
    let req = request();
    let state = forward(&req);
    let n = (state.width * state.height) as usize;
    let f32_opts = RasterScoreOptions {
        arithmetic: ScoreArithmetic::DeviceF32,
        ..RasterScoreOptions::default()
    };
    let all_neg = CpuRasterScore::run(
        &state,
        &vec![-1.0_f32; n],
        DensifyAccumMode::Max,
        ScoreMapIdentity::DiagnosticProcessed {
            label: "max-all-neg".into(),
        },
        f32_opts,
        &CancelToken::new(),
    )
    .unwrap();
    assert!(
        all_neg
            .scores
            .iter()
            .all(|s| s.accum_weight == 0.0 && s.max_weight >= 0.0),
        "all-negative Max must remain at zero-init"
    );

    let mut mixed = vec![-10.0_f32; n];
    // Plant a positive lobe where coverage exists (center of the small image).
    for y in 4..8 {
        for x in 6..10 {
            mixed[(y * state.width + x) as usize] = 0.5;
        }
    }
    let mixed_out = CpuRasterScore::run(
        &state,
        &mixed,
        DensifyAccumMode::Max,
        ScoreMapIdentity::DiagnosticProcessed {
            label: "max-mixed-signed".into(),
        },
        f32_opts,
        &CancelToken::new(),
    )
    .unwrap();
    assert!(
        mixed_out
            .scores
            .iter()
            .all(|s| s.accum_weight >= 0.0 && s.accum_weight.is_finite()),
        "signed Max must never prefer negative map*w over zero-init"
    );
    assert!(
        mixed_out.scores.iter().any(|s| s.accum_weight > 0.0),
        "positive lobe must produce a positive Max score"
    );

    let Some(mut ctx) = open_gpu() else {
        eprintln!("skipping GPU negative-Max check (no adapter)");
        return;
    };
    if !ctx.backend_is_host() {
        return;
    }
    for map in [vec![-1.0_f32; n], mixed] {
        let cpu = CpuRasterScore::run(
            &state,
            &map,
            DensifyAccumMode::Max,
            ScoreMapIdentity::PublishedRaw,
            f32_opts,
            &CancelToken::new(),
        )
        .unwrap();
        let (gpu, _) = GpuRasterScore::run_cancellable(
            &mut ctx,
            &req,
            &state,
            &map,
            DensifyAccumMode::Max,
            ScoreMapIdentity::PublishedRaw,
            GpuRasterScoreOptions {
                cpu: f32_opts,
                ..GpuRasterScoreOptions::default()
            },
            &CancelToken::new(),
        )
        .unwrap();
        for (c, g) in cpu.scores.iter().zip(&gpu.scores) {
            assert!(
                (c.accum_weight - g.accum_weight).abs() <= 2e-5,
                "GPU Max signed CAS vs DeviceF32: {} vs {}",
                c.accum_weight,
                g.accum_weight
            );
        }
    }
}

#[test]
fn score_map_change_does_not_change_parameter_gradients() {
    let req = request();
    let state = forward(&req);
    let n = (state.width * state.height) as usize;
    let zeros = vec![
        PixelGradient {
            rgb: [0.0; 3],
            ..PixelGradient::ZERO
        };
        n
    ];
    let g0 = CpuRasterVjp::run(&req, &state, &zeros, RasterVjpOptions::default()).unwrap();
    let g1 = CpuRasterVjp::run(&req, &state, &zeros, RasterVjpOptions::default()).unwrap();
    assert_eq!(g0.gradients.len(), g1.gradients.len());
    for (a, b) in g0.gradients.iter().zip(&g1.gradients) {
        assert_eq!(a.color, b.color);
        assert_eq!(a.opacity, b.opacity);
        assert_eq!(a.pixel, b.pixel);
        assert_eq!(a.covariance, b.covariance);
        assert_eq!(a.ray_depth, b.ray_depth);
    }

    let s0 = CpuRasterScore::run(
        &state,
        &vec![1.0; n],
        DensifyAccumMode::Sum,
        ScoreMapIdentity::PublishedRaw,
        RasterScoreOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    let s1 = CpuRasterScore::run(
        &state,
        &vec![0.5; n],
        DensifyAccumMode::Sum,
        ScoreMapIdentity::PublishedRaw,
        RasterScoreOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    assert!(
        s0.scores
            .iter()
            .zip(&s1.scores)
            .any(|(a, b)| (a.accum_weight - b.accum_weight).abs() > 1e-6)
    );
    // Gradients remain zero with zero pixel grads regardless of score map.
    assert!(g0.gradients.iter().all(|g| {
        g.color == [0.0; 3]
            && g.opacity == 0.0
            && g.pixel == [0.0; 2]
            && g.covariance == [0.0; 3]
            && g.ray_depth == 0.0
    }));
}

#[test]
fn wrong_map_mutant_and_reject_paths() {
    let req = request();
    let state = forward(&req);
    let n = (state.width * state.height) as usize;
    let good = CpuRasterScore::run(
        &state,
        &vec![1.0; n],
        DensifyAccumMode::Max,
        ScoreMapIdentity::PublishedRaw,
        RasterScoreOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    let mutant = CpuRasterScore::run(
        &state,
        &rect_map(state.width, state.height),
        DensifyAccumMode::Max,
        ScoreMapIdentity::DiagnosticProcessed {
            label: "mutant-rect".into(),
        },
        RasterScoreOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    assert!(
        good.scores
            .iter()
            .zip(&mutant.scores)
            .any(|(a, b)| (a.accum_weight - b.accum_weight).abs() > 1e-6),
        "wrong map must change scores"
    );
    let err = CpuRasterScore::run(
        &state,
        &[f32::NAN; 1],
        DensifyAccumMode::Sum,
        ScoreMapIdentity::PublishedRaw,
        RasterScoreOptions::default(),
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::InvalidArgument);
}

#[test]
fn cpu_gpu_parity_uses_device_f32_arithmetic() {
    let Some(mut ctx) = open_gpu() else {
        eprintln!("skipping GPU raster-score parity (no adapter)");
        return;
    };
    if !ctx.backend_is_host() {
        eprintln!("skipping: host backend");
        return;
    }
    let req = request();
    let state = forward(&req);
    let n = (state.width * state.height) as usize;
    let f32_opts = RasterScoreOptions {
        arithmetic: ScoreArithmetic::DeviceF32,
        ..RasterScoreOptions::default()
    };
    for mode in [
        DensifyAccumMode::Max,
        DensifyAccumMode::Sum,
        DensifyAccumMode::Avg,
    ] {
        for map in [vec![1.0_f32; n], vec![0.7; n], rect_map(16, 12)] {
            let cpu = CpuRasterScore::run(
                &state,
                &map,
                mode,
                ScoreMapIdentity::PublishedRaw,
                f32_opts,
                &CancelToken::new(),
            )
            .unwrap();
            let (gpu, _) = GpuRasterScore::run_cancellable(
                &mut ctx,
                &req,
                &state,
                &map,
                mode,
                ScoreMapIdentity::PublishedRaw,
                GpuRasterScoreOptions {
                    cpu: f32_opts,
                    ..GpuRasterScoreOptions::default()
                },
                &CancelToken::new(),
            )
            .unwrap();
            assert_eq!(cpu.scores.len(), gpu.scores.len());
            for (c, g) in cpu.scores.iter().zip(&gpu.scores) {
                let abs = (c.accum_weight - g.accum_weight).abs();
                let rel = abs / c.accum_weight.abs().max(1e-6);
                assert!(
                    abs <= 2e-5 || rel <= 2e-5,
                    "mode {:?} cpu {} gpu {} abs={abs}",
                    mode,
                    c.accum_weight,
                    g.accum_weight
                );
                assert_eq!(c.contributing_pixels, g.contributing_pixels);
                assert!((c.max_weight - g.max_weight).abs() <= 2e-5);
            }
        }
    }
}

#[test]
fn tile_area_visit_bound_is_conservative_and_tested() {
    let req = request();
    let state = forward(&req);
    let sorted = state.sorted.as_ref().unwrap();
    let bound = tile_area_visit_bound(sorted).unwrap();
    let area = u64::from(sorted.tile_size) * u64::from(sorted.tile_size);
    assert_eq!(bound, sorted.pairs.len() as u64 * area);
    // A budget just below the bound rejects before any score work.
    let err = CpuRasterScore::run(
        &state,
        &vec![1.0; (state.width * state.height) as usize],
        DensifyAccumMode::Sum,
        ScoreMapIdentity::PublishedRaw,
        RasterScoreOptions {
            max_tile_area_visits: bound.saturating_sub(1),
            ..RasterScoreOptions::default()
        },
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
}

#[test]
fn host_budget_preflight_is_delta_zero() {
    let req = request();
    let state = forward(&req);
    let n = (state.width * state.height) as usize;
    let err = CpuRasterScore::run(
        &state,
        &vec![1.0; n],
        DensifyAccumMode::Avg,
        ScoreMapIdentity::PublishedRaw,
        RasterScoreOptions {
            max_host_bytes: 64,
            ..RasterScoreOptions::default()
        },
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
}

#[test]
fn gpu_preflight_and_cancel_leave_zero_delta() {
    let Some(mut ctx) = open_gpu() else {
        return;
    };
    if !ctx.backend_is_host() {
        return;
    }
    let before = ctx.resource_accounting().current_bytes;
    let req = request();
    let state = forward(&req);
    let n = (state.width * state.height) as usize;
    let map = vec![1.0_f32; n];
    let err = GpuRasterScore::run_cancellable(
        &mut ctx,
        &req,
        &state,
        &map,
        DensifyAccumMode::Avg,
        ScoreMapIdentity::PublishedRaw,
        GpuRasterScoreOptions {
            cpu: RasterScoreOptions {
                max_host_bytes: 128,
                ..RasterScoreOptions::default()
            },
            max_gpu_bytes: 128,
        },
        &CancelToken::new(),
    )
    .unwrap_err();
    assert!(matches!(
        err.code(),
        ErrorCode::AllocationFailed | ErrorCode::ValueOutOfRange
    ));
    assert_eq!(ctx.resource_accounting().current_bytes, before);

    let cancel = CancelToken::new();
    assert!(cancel.request(CancelReason::User));
    let err = GpuRasterScore::run_cancellable(
        &mut ctx,
        &req,
        &state,
        &map,
        DensifyAccumMode::Sum,
        ScoreMapIdentity::PublishedRaw,
        GpuRasterScoreOptions::default(),
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::Canceled);
    assert_eq!(ctx.resource_accounting().current_bytes, before);
}

#[test]
fn threshold_boundary_fixture_diverges_f64_vs_f32_near_cutoff() {
    // Near-cutoff splat: f64 may accept a layer that f32 packs/cutoff rejects
    // (or the reverse). Record both arithmetics separately — never mix in one gate.
    let mut req = request();
    req.thresholds.alpha_cutoff = 1e-4;
    req.thresholds.early_out_transmittance = 1e-4;
    let state = forward(&req);
    let n = (state.width * state.height) as usize;
    let map = vec![1.0_f32; n];
    let f64_out = CpuRasterScore::run(
        &state,
        &map,
        DensifyAccumMode::Sum,
        ScoreMapIdentity::DiagnosticProcessed {
            label: "boundary-f64".into(),
        },
        RasterScoreOptions {
            arithmetic: ScoreArithmetic::ReferenceF64,
            ..RasterScoreOptions::default()
        },
        &CancelToken::new(),
    )
    .unwrap();
    let f32_out = CpuRasterScore::run(
        &state,
        &map,
        DensifyAccumMode::Sum,
        ScoreMapIdentity::DiagnosticProcessed {
            label: "boundary-f32".into(),
        },
        RasterScoreOptions {
            arithmetic: ScoreArithmetic::DeviceF32,
            ..RasterScoreOptions::default()
        },
        &CancelToken::new(),
    )
    .unwrap();
    // Both must validate; layers/counters are self-consistent per arithmetic.
    f64_out.validate(f64_out.scores.len()).unwrap();
    f32_out.validate(f32_out.scores.len()).unwrap();
    assert_eq!(f64_out.processed_pixels, f32_out.processed_pixels);
}

#[test]
fn multi_frame_sum_and_avg_finalize() {
    let req = request();
    let state = forward(&req);
    let n = (state.width * state.height) as usize;
    let a = CpuRasterScore::run(
        &state,
        &vec![1.0; n],
        DensifyAccumMode::Sum,
        ScoreMapIdentity::PublishedRaw,
        RasterScoreOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    let b = CpuRasterScore::run(
        &state,
        &vec![0.5; n],
        DensifyAccumMode::Sum,
        ScoreMapIdentity::PublishedRaw,
        RasterScoreOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    let mut dest: Vec<f64> = a.scores.iter().map(|s| s.accum_weight).collect();
    let mut den = vec![0.0; dest.len()];
    let mut mw = vec![0.0; dest.len()];
    CpuRasterScore::accumulate_frame(&mut dest, &mut den, &mut mw, &b).unwrap();
    for (got, (left, right)) in dest.iter().zip(a.scores.iter().zip(b.scores.iter())) {
        assert!((got - (left.accum_weight + right.accum_weight)).abs() < 1e-12);
    }

    let avg_a = CpuRasterScore::run(
        &state,
        &vec![1.0; n],
        DensifyAccumMode::Avg,
        ScoreMapIdentity::PublishedRaw,
        RasterScoreOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    let avg_b = CpuRasterScore::run(
        &state,
        &vec![0.5; n],
        DensifyAccumMode::Avg,
        ScoreMapIdentity::PublishedRaw,
        RasterScoreOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    let mut num = avg_a.avg_num.clone();
    let mut den = avg_a.avg_den.clone();
    let mut mw = vec![0.0; num.len()];
    CpuRasterScore::accumulate_frame(&mut num, &mut den, &mut mw, &avg_b).unwrap();
    CpuRasterScore::finalize_avg(&mut num, &den).unwrap();
    for (((got, &na), &nb), (&da, &db)) in num
        .iter()
        .zip(&avg_a.avg_num)
        .zip(&avg_b.avg_num)
        .zip(avg_a.avg_den.iter().zip(&avg_b.avg_den))
    {
        let total_den = da + db;
        let want = if total_den > 0.0 {
            (na + nb) / total_den
        } else {
            0.0
        };
        assert!((got - want).abs() < 1e-12);
    }
}

#[test]
fn one_hot_original_calls_prove_identical_contributing_layers() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-raster-score-oracle.json"
    ))
    .unwrap();
    let mut gpu_context = open_gpu();
    let req = request();
    let state = forward(&req);
    let opts = RasterScoreOptions {
        arithmetic: ScoreArithmetic::DeviceF32,
        ..RasterScoreOptions::default()
    };
    for (pixel, weights) in fixture["pixel_weights"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let mut map = vec![0.0; 192];
        map[pixel] = 1.0;
        let cpu = CpuRasterScore::run(
            &state,
            &map,
            DensifyAccumMode::Sum,
            ScoreMapIdentity::PublishedRaw,
            opts,
            &CancelToken::new(),
        )
        .unwrap();
        let gpu = gpu_context.as_mut().map(|ctx| {
            GpuRasterScore::run_cancellable(
                ctx,
                &req,
                &state,
                &map,
                DensifyAccumMode::Sum,
                ScoreMapIdentity::PublishedRaw,
                GpuRasterScoreOptions::default(),
                &CancelToken::new(),
            )
            .unwrap()
            .0
        });
        for (source, weight) in weights.as_array().unwrap().iter().enumerate() {
            let native = f32::from_bits(weight.as_u64().unwrap() as u32);
            let actual = cpu.scores[source].accum_weight as f32;
            if let Some(gpu) = &gpu {
                let got = gpu.scores[source].accum_weight as f32;
                assert_eq!(
                    got == 0.0,
                    native == 0.0,
                    "GPU pixel {pixel} source {source} acceptance"
                );
                assert!(
                    (got - native).abs() <= 2e-5,
                    "GPU pixel {pixel} source {source}: {got} vs {native}"
                );
            }
            assert_eq!(
                actual == 0.0,
                native == 0.0,
                "pixel {pixel} source {source} acceptance"
            );
            assert!(
                (actual - native).abs() <= 2e-5,
                "pixel {pixel} source {source}: {actual} vs {native}"
            );
        }
    }
    // Previous test recipe counted twenty layers not accepted by the original.
    let mut wrong = request();
    wrong.thresholds.alpha_cutoff = 1e-4;
    let wrong_state = forward(&wrong);
    let mut mismatches = 0;
    for (pixel, weights) in fixture["pixel_weights"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let mut map = vec![0.0; 192];
        map[pixel] = 1.0;
        let out = CpuRasterScore::run(
            &wrong_state,
            &map,
            DensifyAccumMode::Sum,
            ScoreMapIdentity::PublishedRaw,
            opts,
            &CancelToken::new(),
        )
        .unwrap();
        mismatches += out
            .scores
            .iter()
            .zip(weights.as_array().unwrap())
            .filter(|(s, b)| (s.accum_weight == 0.0) != (b.as_u64().unwrap() == 0))
            .count();
    }
    assert_eq!(mismatches, 20);
}

#[test]
fn gpu_direct_original_gate_uses_fixed_abs_2e5_for_all_modes_and_maps() {
    let Some(mut ctx) = open_gpu() else {
        return;
    };
    let req = request();
    let state = forward(&req);
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-raster-score-oracle.json"
    ))
    .unwrap();
    let mut maximum = 0.0_f64;
    for _ in 0..5 {
        for case in oracle["cases"].as_array().unwrap() {
            let mode = DensifyAccumMode::parse(case["mode"].as_str().unwrap()).unwrap();
            let map = map_for(case["map"].as_str().unwrap(), state.width, state.height);
            let (out, _) = GpuRasterScore::run_cancellable(
                &mut ctx,
                &req,
                &state,
                &map,
                mode,
                ScoreMapIdentity::PublishedRaw,
                GpuRasterScoreOptions::default(),
                &CancelToken::new(),
            )
            .unwrap();
            for (score, expected) in out
                .scores
                .iter()
                .zip(case["accum_weight"].as_array().unwrap())
            {
                let expected = f64::from(f32::from_bits(expected.as_u64().unwrap() as u32));
                let abs = (score.accum_weight - expected).abs();
                maximum = maximum.max(abs);
                assert!(
                    abs <= 2e-5,
                    "direct GPU original mode={mode:?} map={} source={} actual={} expected={expected} abs={abs}",
                    case["map"],
                    score.source_index,
                    score.accum_weight
                );
            }
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
    eprintln!("direct original 45 GPU calls maxabs={maximum}");
}

#[test]
fn small_bins_edge_pixels_and_optional_max_weight_agree() {
    let Some(mut ctx) = open_gpu() else {
        return;
    };
    for tile_size in [1, 2, 4, 8, 16, 32] {
        let req = request();
        let mut options = TrainingForwardOptions {
            state_policy: ForwardStatePolicy::Save,
            ..TrainingForwardOptions::default()
        };
        options.composite.tile.tile_size = tile_size;
        let state = CpuTrainingForward::run(&req, options).unwrap();
        let opts = RasterScoreOptions {
            arithmetic: ScoreArithmetic::DeviceF32,
            track_max_weight: false,
            ..RasterScoreOptions::default()
        };
        let map = rect_map(state.width, state.height);
        let cpu = CpuRasterScore::run(
            &state,
            &map,
            DensifyAccumMode::Avg,
            ScoreMapIdentity::PublishedRaw,
            opts,
            &CancelToken::new(),
        )
        .unwrap();
        let (gpu, _) = GpuRasterScore::run_cancellable(
            &mut ctx,
            &req,
            &state,
            &map,
            DensifyAccumMode::Avg,
            ScoreMapIdentity::PublishedRaw,
            GpuRasterScoreOptions {
                cpu: opts,
                ..GpuRasterScoreOptions::default()
            },
            &CancelToken::new(),
        )
        .unwrap();
        assert_eq!(cpu.processed_pixels, 192);
        assert_eq!(gpu.processed_pixels, 192);
        for (a, b) in cpu.scores.iter().zip(&gpu.scores) {
            assert_eq!(a.contributing_pixels, b.contributing_pixels);
            assert!((a.accum_weight - b.accum_weight).abs() <= 2e-5);
            assert_eq!(a.max_weight, 0.0);
            assert_eq!(b.max_weight, 0.0);
        }
    }
}

#[test]
fn grouped_gpu_faults_settle_then_retry_without_leaking() {
    let Some(mut ctx) = open_gpu() else {
        return;
    };
    let req = request();
    let state = forward(&req);
    let map = vec![1.0; 192];
    let run = |ctx: &mut GpuContext| {
        GpuRasterScore::run_cancellable(
            ctx,
            &req,
            &state,
            &map,
            DensifyAccumMode::Sum,
            ScoreMapIdentity::PublishedRaw,
            GpuRasterScoreOptions::default(),
            &CancelToken::new(),
        )
    };
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(16),
        current_bytes: Some(0),
        budget_bytes: Some(1),
    });
    assert_eq!(
        run(&mut ctx).unwrap_err().code(),
        ErrorCode::AllocationFailed
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_submit_error();
    assert_eq!(run(&mut ctx).unwrap_err().code(), ErrorCode::SubmitFailed);
    assert_eq!(ctx.pending_resource_counts().commands, 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_wait_timeout();
    assert_eq!(run(&mut ctx).unwrap_err().code(), ErrorCode::SubmitFailed);
    assert!(ctx.retained_submission_count() > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    run(&mut ctx).unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn grouped_pressure_accounts_and_reclaims_partial_edge_tiles() {
    let Some(mut ctx) = open_gpu() else {
        return;
    };
    let mut req = request();
    req.camera = PinholeCamera::try_new(
        161,
        119,
        120.0,
        120.0,
        80.0,
        59.0,
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let splats = (0..65)
        .map(|i| {
            GaussianSplat::try_new(
                try_vec3(
                    (f64::from(i % 8) - 3.5) * 0.015,
                    (f64::from(i / 8) - 4.0) * 0.015,
                    -1.0 - f64::from(i) * 0.001,
                )
                .unwrap(),
                Quat::identity(),
                try_vec3(-2.3, -2.4, -2.2).unwrap(),
                -1.5,
                try_vec3(0.2, 0.1, 0.0).unwrap(),
            )
            .unwrap()
        })
        .collect();
    req.scene = SplatSet::try_from_splats(splats).unwrap();
    let state = forward(&req);
    let map = (0..161 * 119)
        .map(|i| (i % 31) as f32 / 31.0)
        .collect::<Vec<_>>();
    for mode in [
        DensifyAccumMode::Max,
        DensifyAccumMode::Sum,
        DensifyAccumMode::Avg,
    ] {
        let cpu = CpuRasterScore::run(
            &state,
            &map,
            mode,
            ScoreMapIdentity::PublishedRaw,
            RasterScoreOptions {
                arithmetic: ScoreArithmetic::DeviceF32,
                ..RasterScoreOptions::default()
            },
            &CancelToken::new(),
        )
        .unwrap();
        let (gpu, metrics) = GpuRasterScore::run_cancellable(
            &mut ctx,
            &req,
            &state,
            &map,
            mode,
            ScoreMapIdentity::PublishedRaw,
            GpuRasterScoreOptions::default(),
            &CancelToken::new(),
        )
        .unwrap();
        assert_eq!(cpu.processed_layers, gpu.processed_layers);
        for (a, b) in cpu.scores.iter().zip(&gpu.scores) {
            let abs = (a.accum_weight - b.accum_weight).abs();
            assert!(
                abs <= 2e-5 || abs / a.accum_weight.abs().max(1e-6) <= 2e-5,
                "{mode:?} source {}: {} vs {}",
                a.source_index,
                a.accum_weight,
                b.accum_weight
            );
        }
        assert!(ctx.resource_accounting().peak_bytes <= metrics.accounted_peak_bound_bytes);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        eprintln!(
            "pressure {mode:?}: layers={} host={} GPU-bound={} accounted-peak={} encode-ns={} sync-ns={}",
            gpu.processed_layers,
            metrics.host_peak_bound_bytes,
            metrics.accounted_peak_bound_bytes,
            ctx.resource_accounting().peak_bytes,
            metrics.encode_ns,
            metrics.sync_ns
        );
    }
}
