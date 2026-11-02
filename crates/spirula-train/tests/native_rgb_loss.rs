use serde_json::Value;
use spirula_core::{CancelReason, CancelToken};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_train::{
    NativeRgbLossBounds, NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossWeights,
    native_rgb_loss_cpu, native_rgb_loss_gpu,
};
fn vals(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| f32::from_bits(x.as_u64().unwrap() as u32))
        .collect()
}
fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-rgb-loss.json"
    ))
    .unwrap()
}
fn weights(w: &Value) -> NativeRgbLossWeights {
    let w = vals(w);
    NativeRgbLossWeights {
        rgb_l1: w[0],
        rgb_l2: w[1],
        y_l1: w[2],
        y_l2: w[3],
        u_l2: w[4],
        v_l2: w[5],
    }
}
fn gpu() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(c) => Some(c),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU: {e:?}"
            );
            None
        }
    }
}
fn close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol + tol * b.abs(),
        "{a} vs {b}, diff {}",
        (a - b).abs()
    );
}
#[test]
fn original_api_scalar_map_and_all_pixel_adjoints_cpu_gpu() {
    use sha2::{Digest, Sha256};
    let f = fixture();
    assert_eq!(f["schema"], "spirula.native_rgb_loss.v1");
    assert_eq!(
        f["provenance"]["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    assert_eq!(f["provenance"]["verified_archived_source_files"], 1837);
    for (key, bytes) in [
        (
            "observer_sha256",
            include_bytes!("../../../tools/native-rgb-loss-golden/main.cpp").as_slice(),
        ),
        (
            "build_script_sha256",
            include_bytes!("../../../tools/native-rgb-loss-golden/build.py").as_slice(),
        ),
        (
            "shared_build_helper_sha256",
            include_bytes!("../../../tools/native-optim-golden/build.py").as_slice(),
        ),
    ] {
        assert_eq!(f["provenance"][key], format!("{:x}", Sha256::digest(bytes)));
    }
    let mut ctx = gpu();
    let cancel = CancelToken::new();
    for c in f["capture"]["cases"].as_array().unwrap() {
        let a = vals(&c["render"]).as_chunks::<3>().0.to_vec();
        let b = vals(&c["target"]).as_chunks::<3>().0.to_vec();
        let mask: Vec<_> = c["mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v == 1)
            .collect();
        let input = NativeRgbLossInput {
            width: 3,
            height: 2,
            render: &a,
            target: &b,
            mask: if c["has_mask"] == true {
                Some(&mask)
            } else {
                None
            },
            weights: weights(&c["weights"]),
            saturation_threshold: vals(&c["saturation"])[0],
        };
        if [8, 11].contains(&c["case"].as_u64().unwrap()) {
            assert!(vals(&c["gradient"]).iter().any(|v| !v.is_finite()));
            assert_eq!(vals(&c["loss_psnr"]), [0., 0.]);
            assert!(native_rgb_loss_cpu(input, Default::default(), &cancel).is_err());
            if let Some(ctx) = &mut ctx {
                assert!(native_rgb_loss_gpu(ctx, input, Default::default(), &cancel).is_err());
                assert_eq!(ctx.resource_accounting().current_bytes, 0);
            }
            continue;
        }
        let cpu = native_rgb_loss_cpu(input, Default::default(), &cancel).unwrap();
        let expected = vals(&c["loss_psnr"]);
        let expected_g = vals(&c["gradient"]);
        let expected_map = vals(&c["map"]);
        let gpu = ctx
            .as_mut()
            .map(|ctx| native_rgb_loss_gpu(ctx, input, Default::default(), &cancel).unwrap());
        for out in std::iter::once(&cpu).chain(gpu.as_ref()) {
            close(out.value, expected[0] as f64, 2e-6);
            if expected[1].is_infinite() {
                assert_eq!(out.training_psnr, f64::INFINITY);
            } else {
                close(out.training_psnr, expected[1] as f64, 2e-6);
            }
            for (a, b) in out.loss_map.iter().zip(&expected_map) {
                close(*a as f64, *b as f64, 2e-6);
            }
            for (i, g) in out.gradients.iter().enumerate() {
                for (j, v) in g.rgb.iter().enumerate() {
                    close(*v, expected_g[3 * i + j] as f64, 2e-6);
                }
                assert_eq!([g.alpha, g.expected_depth, g.median_depth], [0.; 3]);
            }
            assert!(out.retained_host_bytes <= out.bounds.retained_host_bytes);
        }
        if let Some(ctx) = &ctx {
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
            assert!(ctx.resource_accounting().peak_bytes <= cpu.bounds.gpu_peak_bytes);
        }
        eprintln!(
            "native RGB case{} loss={} valid={} training_psnr={}",
            c["case"], cpu.value, cpu.active_pixels, cpu.training_psnr
        );
    }
}
#[test]
fn independent_cpu_finite_difference_all_six_terms_and_every_pixel() {
    let f = fixture();
    let cancel = CancelToken::new();
    let mut max: f64 = 0.;
    for c in &f["capture"]["cases"].as_array().unwrap()[..7] {
        let mut a = vals(&c["render"]).as_chunks::<3>().0.to_vec();
        let b = vals(&c["target"]).as_chunks::<3>().0.to_vec();
        let w = weights(&c["weights"]);
        let run = |a: &[[f32; 3]]| {
            native_rgb_loss_cpu(
                NativeRgbLossInput {
                    width: 3,
                    height: 2,
                    render: a,
                    target: &b,
                    mask: None,
                    weights: w,
                    saturation_threshold: -1.,
                },
                Default::default(),
                &cancel,
            )
            .unwrap()
        };
        let base = run(&a);
        for i in 0..6 {
            for j in 0..3 {
                let original = a[i][j];
                let eps = 1e-3;
                a[i][j] = original + eps;
                let plus = run(&a).value;
                let dx_plus = a[i][j] as f64;
                a[i][j] = original - eps;
                let minus = run(&a).value;
                let dx_minus = a[i][j] as f64;
                a[i][j] = original;
                let fd = (plus - minus) / (dx_plus - dx_minus);
                let diff = (fd - base.gradients[i].rgb[j]).abs();
                max = max.max(diff);
                // L1 cusps at an exactly matching channel have centered subgradient0;
                // unequal finite f32 steps cause an O(epsilon) rounding discrepancy.
                assert!(
                    diff < 2e-5,
                    "case{} pixel{i}/{j},fd{fd} vs{}",
                    c["case"],
                    base.gradients[i].rgb[j]
                );
            }
        }
    }
    eprintln!("native basic RGB/YUV126 CPU finite differences max_error={max}");
}
#[test]
fn input_budgets_cancel_and_gpu_failure_recovery() {
    let f = fixture();
    let c = &f["capture"]["cases"][6];
    let a = vals(&c["render"]).as_chunks::<3>().0.to_vec();
    let b = vals(&c["target"]).as_chunks::<3>().0.to_vec();
    let cancel = CancelToken::new();
    let w = weights(&c["weights"]);
    let request = |a| NativeRgbLossInput {
        width: 3,
        height: 2,
        render: a,
        target: &b,
        mask: None,
        weights: w,
        saturation_threshold: -1.,
    };
    assert!(NativeRgbLossBounds::for_shape(0, 2).is_err());
    assert!(NativeRgbLossBounds::for_shape(u32::MAX, u32::MAX).is_err());
    for budget in [
        NativeRgbLossBudget {
            max_pixels: 5,
            ..Default::default()
        },
        NativeRgbLossBudget {
            max_host_bytes: 1,
            ..Default::default()
        },
    ] {
        assert!(native_rgb_loss_cpu(request(&a), budget, &cancel).is_err());
    }
    let mut bad = a.clone();
    bad[0][0] = f32::NAN;
    assert!(native_rgb_loss_cpu(request(&bad), Default::default(), &cancel).is_err());
    let mut invalid = request(&a);
    invalid.weights.y_l2 = -1.;
    assert!(native_rgb_loss_cpu(invalid, Default::default(), &cancel).is_err());
    let stop = CancelToken::new();
    stop.request(CancelReason::User);
    assert!(native_rgb_loss_cpu(request(&a), Default::default(), &stop).is_err());
    let Some(mut ctx) = gpu() else { return };
    let peak = ctx.resource_accounting().peak_bytes;
    assert!(
        native_rgb_loss_gpu(
            &mut ctx,
            request(&a),
            NativeRgbLossBudget {
                max_gpu_bytes: 1,
                ..Default::default()
            },
            &cancel
        )
        .is_err()
    );
    assert!(native_rgb_loss_gpu(&mut ctx, request(&a), Default::default(), &stop).is_err());
    assert_eq!(ctx.resource_accounting().peak_bytes, peak);
    let live = ctx
        .create_buffer(spirula_gpu::BufferDesc {
            label: spirula_gpu::ResourceLabel::parse("spirula:train:buffer:loss-external").unwrap(),
            size: 64,
            usage: spirula_gpu::BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let b = NativeRgbLossBounds::for_shape(3, 2).unwrap();
    assert!(
        native_rgb_loss_gpu(
            &mut ctx,
            request(&a),
            NativeRgbLossBudget {
                max_gpu_bytes: b.gpu_peak_bytes,
                ..Default::default()
            },
            &cancel
        )
        .is_err()
    );
    ctx.upload_buffer(&live, 0, &[0; 64]).unwrap();
    let pending = ctx.pending_resource_counts();
    assert!(native_rgb_loss_gpu(&mut ctx, request(&a), Default::default(), &cancel).is_err());
    assert_eq!(pending, ctx.pending_resource_counts());
    ctx.abandon_unsubmitted_pending();
    drop(live);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(4096),
        current_bytes: Some(0),
        budget_bytes: Some(4095),
    });
    assert!(native_rgb_loss_gpu(&mut ctx, request(&a), Default::default(), &cancel).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_submit_error();
    assert!(native_rgb_loss_gpu(&mut ctx, request(&a), Default::default(), &cancel).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_wait_timeout();
    assert!(native_rgb_loss_gpu(&mut ctx, request(&a), Default::default(), &cancel).is_err());
    assert!(ctx.resource_accounting().current_bytes > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let output = native_rgb_loss_gpu(&mut ctx, request(&a), Default::default(), &cancel).unwrap();
    assert!(output.value > 0.);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let mut overflow = a.clone();
    overflow[0][0] = f32::MAX;
    assert!(
        native_rgb_loss_gpu(&mut ctx, request(&overflow), Default::default(), &cancel).is_err()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn representative_image_pressure_matches_cpu_with_tracked_peak_and_releases() {
    let Some(mut ctx) = gpu() else { return };
    let (width, height) = (641, 479);
    let n = (width * height) as usize;
    let render: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            [
                (i % 97) as f32 / 80.,
                (i % 37) as f32 / 30.,
                (i % 13) as f32 / 10.,
            ]
        })
        .collect();
    let target: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            [
                (i % 89) as f32 / 75.,
                (i % 31) as f32 / 30.,
                (i % 19) as f32 / 15.,
            ]
        })
        .collect();
    let mask: Vec<bool> = (0..n).map(|i| i % 7 != 0).collect();
    let input = NativeRgbLossInput {
        width,
        height,
        render: &render,
        target: &target,
        mask: Some(&mask),
        weights: NativeRgbLossWeights {
            rgb_l1: 0.2,
            rgb_l2: 0.5,
            y_l1: 0.1,
            y_l2: 0.3,
            u_l2: 0.4,
            v_l2: 0.6,
        },
        saturation_threshold: 1.,
    };
    let cancel = CancelToken::new();
    let cpu = native_rgb_loss_cpu(input, Default::default(), &cancel).unwrap();
    let start = std::time::Instant::now();
    let actual = native_rgb_loss_gpu(&mut ctx, input, Default::default(), &cancel).unwrap();
    let elapsed = start.elapsed();
    close(actual.value, cpu.value, 2e-6);
    assert_eq!(actual.active_pixels, cpu.active_pixels);
    let mut max = 0f64;
    for (a, b) in actual.gradients.iter().zip(&cpu.gradients) {
        for j in 0..3 {
            max = max.max((a.rgb[j] - b.rgb[j]).abs());
            close(a.rgb[j], b.rgb[j], 2e-10);
        }
    }
    for (a, b) in actual.loss_map.iter().zip(&cpu.loss_map) {
        close(*a as f64, *b as f64, 2e-6);
    }
    assert!(ctx.resource_accounting().peak_bytes <= actual.bounds.gpu_peak_bytes);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!(
        "native RGB pressure {width}x{height}, n={n}, active={}, GPU+host-reduce_ms={}, max_gradient_error={max}, tracked_peak={}, bounds={:?}",
        actual.active_pixels,
        elapsed.as_secs_f64() * 1000.,
        ctx.resource_accounting().peak_bytes,
        actual.bounds
    );
}

#[test]
fn initialized_model_forward_new_loss_and_native_backward_are_connected() {
    use spirula_core::{CameraPose, OpenCvDistortion, PinholeCamera, TrainConfig};
    use spirula_io::colmap::{ColmapPoint3D, ColmapPoints3D};
    use spirula_render::{
        NativeRenderOptions, NativeRenderRequest, NativeRenderer, RenderThresholds,
    };
    use spirula_train::ReferenceSplatModel;
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let points = ColmapPoints3D {
        points: vec![
            ColmapPoint3D {
                point3d_id: 1,
                xyz: [0.1, -0.1, -2.],
                rgb: [180, 90, 60],
                error: 0.,
                track: vec![],
            },
            ColmapPoint3D {
                point3d_id: 2,
                xyz: [-0.2, 0.1, -2.2],
                rgb: [50, 140, 220],
                error: 0.,
                track: vec![],
            },
        ],
    };
    let config = TrainConfig {
        cap_max: 8,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: 2,
        sb_lobes: 0,
        scale_init: Some(0.3),
        ..Default::default()
    };
    let model = ReferenceSplatModel::initialize(&points, &config, u64::MAX, &cancel).unwrap();
    let layout = model.layout();
    let camera = PinholeCamera::try_new(
        12,
        8,
        9.,
        9.,
        6.,
        4.,
        OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let request = NativeRenderRequest::try_new(
        camera,
        model.tensors(),
        layout.count(),
        layout.basis().activate_sh(2),
        layout.color_space(),
        RenderThresholds {
            alpha_cutoff: 1. / 255.,
            ..Default::default()
        },
        &cancel,
    )
    .unwrap();
    let options = NativeRenderOptions::default();
    let forward = NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).unwrap();
    let rgb: Vec<_> = forward
        .image()
        .pixels
        .iter()
        .map(|p| p.rgb.map(|v| v as f32))
        .collect();
    let target = vec![[0.1f32; 3]; rgb.len()];
    let loss_input = NativeRgbLossInput {
        width: 12,
        height: 8,
        render: &rgb,
        target: &target,
        mask: None,
        weights: NativeRgbLossWeights {
            rgb_l1: 0.,
            rgb_l2: 1.,
            y_l1: 0.,
            y_l2: 0.,
            u_l2: 0.,
            v_l2: 0.,
        },
        saturation_threshold: -1.,
    };
    let caller_live =
        forward.retained_host_bytes() + ((rgb.capacity() + target.capacity()) * 12) as u64;
    let budget = NativeRgbLossBudget {
        max_host_bytes: (64u64 << 20) - caller_live,
        ..Default::default()
    };
    let l2 = native_rgb_loss_gpu(&mut ctx, loss_input, budget, &cancel).unwrap();
    let cpu = native_rgb_loss_cpu(loss_input, budget, &cancel).unwrap();
    close(l2.value, cpu.value, 2e-6);
    let g2 = NativeRenderer::backward_gpu(
        &mut ctx,
        &request,
        &forward,
        &l2.gradients,
        options,
        &cancel,
    )
    .unwrap();
    let mut l1_input = loss_input;
    l1_input.weights.rgb_l1 = 1.;
    l1_input.weights.rgb_l2 = 0.;
    let l1 = native_rgb_loss_gpu(&mut ctx, l1_input, budget, &cancel).unwrap();
    let g1 = NativeRenderer::backward_gpu(
        &mut ctx,
        &request,
        &forward,
        &l1.gradients,
        options,
        &cancel,
    )
    .unwrap();
    assert_ne!(l1.value, l2.value);
    assert_ne!(g1.features_dc, g2.features_dc);
    assert!(
        g1.features_dc[..layout.count()]
            .iter()
            .any(|v| v.norm() > 0.)
    );
    assert!(
        g1.features_dc[layout.count()..]
            .iter()
            .all(|v| v.norm() == 0.)
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!(
        "actual native model -> GPU RGB L1/L2 -> full native backward: L1={}, L2={}, capacity={}",
        l1.value,
        l2.value,
        layout.capacity()
    );
}
