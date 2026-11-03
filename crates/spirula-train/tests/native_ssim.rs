use serde_json::Value;
use spirula_core::{CancelReason, CancelToken};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_train::{
    NativeSsimBounds, NativeSsimBudget, NativeSsimInput, native_ssim_cpu, native_ssim_gpu,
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
        "../../../fixtures/train-optim/native-ssim.json"
    ))
    .unwrap()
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
fn run_case<'a>(
    c: &'a Value,
    render: &'a [[f32; 3]],
    target: &'a [[f32; 3]],
    mask: &'a [bool],
) -> NativeSsimInput<'a> {
    NativeSsimInput {
        width: c["width"].as_u64().unwrap() as u32,
        height: c["height"].as_u64().unwrap() as u32,
        render,
        target,
        mask: if c["has_mask"] == true {
            Some(mask)
        } else {
            None
        },
        loss_weight: vals(&c["w_ssim"])[0],
        map_weight: vals(&c["w_ssim"])[0],
        saturation_threshold: vals(&c["saturation"])[0],
        blur_tolerance: 0.,
        map_mode: spirula_train::SsimLossMapMode::Full,
    }
}
fn check_against(c: &Value, cpu_gpu: bool) {
    let a = vals(&c["render"]).as_chunks::<3>().0.to_vec();
    let b = vals(&c["target"]).as_chunks::<3>().0.to_vec();
    let mask: Vec<_> = c["mask"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v == 1)
        .collect();
    let input = run_case(c, &a, &b, &mask);
    let expected_ssim = vals(&c["ssim"])[0] as f64;
    let expected_g = vals(&c["gradient"]);
    let expected_map = vals(&c["map"]);
    assert!(
        expected_g.iter().all(|v| v.is_finite()),
        "isolated oracle case {} must be finite",
        c["name"]
    );
    let cancel = CancelToken::new();
    let cpu = native_ssim_cpu(input, Default::default(), &cancel).unwrap();
    close(cpu.mean_ssim, expected_ssim, 2e-6);
    close(
        cpu.value,
        (1.0 - expected_ssim) * input.loss_weight as f64,
        2e-6,
    );
    for (i, (eg, mg)) in expected_g.chunks(3).zip(expected_map.iter()).enumerate() {
        close(cpu.loss_map[i] as f64, *mg as f64, 2e-5);
        for (j, egj) in eg.iter().enumerate() {
            close(cpu.gradients[i].rgb[j], f64::from(*egj), 2e-5);
        }
    }
    if !cpu_gpu {
        return;
    }
    let Some(mut ctx) = gpu() else { return };
    let g = native_ssim_gpu(&mut ctx, input, Default::default(), &cancel).unwrap();
    close(g.mean_ssim, cpu.mean_ssim, 2e-6);
    close(g.value, cpu.value, 2e-6);
    for (a, b) in g.gradients.iter().zip(&cpu.gradients) {
        for j in 0..3 {
            close(a.rgb[j], b.rgb[j], 2e-5);
        }
    }
    for (a, b) in g.loss_map.iter().zip(&cpu.loss_map) {
        close(*a as f64, *b as f64, 2e-5);
    }
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn isolated_original_api_scalar_map_and_all_pixel_adjoints_cpu_gpu() {
    use sha2::{Digest, Sha256};
    let f = fixture();
    assert_eq!(f["schema"], "spirula.native_ssim.v1");
    assert_eq!(
        f["provenance"]["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    assert_eq!(f["provenance"]["verified_archived_source_files"], 1837);
    for (key, bytes) in [
        (
            "observer_sha256",
            include_bytes!("../../../tools/native-ssim-golden/main.cpp").as_slice(),
        ),
        (
            "build_script_sha256",
            include_bytes!("../../../tools/native-ssim-golden/build.py").as_slice(),
        ),
        (
            "shared_build_helper_sha256",
            include_bytes!("../../../tools/native-optim-golden/build.py").as_slice(),
        ),
    ] {
        assert_eq!(f["provenance"][key], format!("{:x}", Sha256::digest(bytes)));
    }
    let iso = &f["capture"]["isolated"];
    assert_eq!(iso["scope"], "isolated");
    let cases = iso["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 18);
    // Exact / black / all-mask / near-match (SSIM displayed as 1) stay finite.
    for idx in [2usize, 3, 4, 14, 15, 16, 17] {
        let g = vals(&cases[idx]["gradient"]);
        assert!(
            g.iter().all(|v| v.is_finite()),
            "isolated case {} must publish finite grads",
            cases[idx]["name"]
        );
    }
    for c in cases {
        check_against(c, true);
    }
    // Composition evidence: RGB zero-MSE NaNs are not an SSIM primitive failure.
    let comp = &f["capture"]["full_composition"];
    assert_eq!(comp["scope"], "full_composition");
    for idx in [2usize, 3, 4] {
        let g = vals(&comp["cases"][idx]["gradient"]);
        assert!(
            g.iter().any(|v| !v.is_finite()),
            "composition case {} should retain RGB-path NaNs as separate evidence",
            comp["cases"][idx]["name"]
        );
    }
    for idx in [16usize, 17] {
        let g = vals(&comp["cases"][idx]["gradient"]);
        let s = vals(&comp["cases"][idx]["ssim"])[0];
        assert_eq!(s, 1.0, "composition case {idx} displays SSIM=1");
        assert!(
            g.iter().all(|v| v.is_finite()),
            "composition near-match with displayed SSIM=1 keeps finite grads"
        );
    }
}

#[test]
fn cpu_finite_differences_match_analytic_grads() {
    let cancel = CancelToken::new();
    let render = [
        [0.1f32, 0.3, 0.8],
        [0.2, 0.4, 0.6],
        [0.5, 0.5, 0.5],
        [0.9, 0.1, 0.4],
        [1.2, 1.3, 1.4],
        [0.0, 0.0, 0.0],
    ];
    let target = [
        [0.2f32, 0.1, 0.7],
        [0.2, 0.4, 0.6],
        [0.8, 0.2, 0.4],
        [0.1, 0.7, 0.3],
        [1.1, 1.2, 1.3],
        [0.1, 0.2, 0.3],
    ];
    let base = NativeSsimInput {
        width: 3,
        height: 2,
        render: &render,
        target: &target,
        mask: None,
        loss_weight: 1.,
        map_weight: 1.,
        saturation_threshold: -1.,
        blur_tolerance: 0.,
        map_mode: spirula_train::SsimLossMapMode::Full,
    };
    let analytic = native_ssim_cpu(base, Default::default(), &cancel).unwrap();
    let mut max_err = 0.0f64;
    for i in 0..6 {
        for c in 0..3 {
            let mut up = render;
            let mut dn = render;
            let x = render[i][c];
            let step = 1e-3f32;
            let xp = x + step;
            let xm = x - step;
            if !xp.is_finite() || !xm.is_finite() || xp == xm {
                continue;
            }
            up[i][c] = xp;
            dn[i][c] = xm;
            let mut iu = base;
            iu.render = &up;
            let mut id = base;
            id.render = &dn;
            let vu = native_ssim_cpu(iu, Default::default(), &cancel)
                .unwrap()
                .value;
            let vd = native_ssim_cpu(id, Default::default(), &cancel)
                .unwrap()
                .value;
            let fd = (vu - vd) / f64::from(xp - xm);
            let err = (fd - analytic.gradients[i].rgb[c]).abs();
            max_err = max_err.max(err);
            assert!(
                err <= 2e-5 + 2e-5 * analytic.gradients[i].rgb[c].abs(),
                "FD mismatch pixel {i} ch {c}: fd={fd} analytic={} err={err}",
                analytic.gradients[i].rgb[c]
            );
        }
    }
    eprintln!("native SSIM CPU FD max err={max_err}");
}

#[test]
fn long_narrow_cpu_scratch_fits_pixel_budget_and_cancel_checks() {
    let cancel = CancelToken::new();
    let (w, h) = (1u32, 10_000u32);
    let n = (w * h) as usize;
    let bounds = NativeSsimBounds::for_shape(w, h).unwrap();
    // N-sized derivative scratch (not padded (w+10)(h+10)).
    assert_eq!(bounds.cpu_scratch_bytes, 3 * n as u64 * 4);
    assert!(bounds.host_peak_bytes < 4 << 20);
    let render = vec![[0.2f32, 0.3, 0.4]; n];
    let mut target = render.clone();
    target[0][0] = 0.5;
    let input = NativeSsimInput {
        width: w,
        height: h,
        render: &render,
        target: &target,
        mask: None,
        loss_weight: 1.,
        map_weight: 1.,
        saturation_threshold: -1.,
        blur_tolerance: 0.,
        map_mode: spirula_train::SsimLossMapMode::Full,
    };
    let budget = NativeSsimBudget {
        max_host_bytes: bounds.host_peak_bytes,
        ..Default::default()
    };
    let out = native_ssim_cpu(input, budget, &cancel).unwrap();
    assert!(out.mean_ssim.is_finite());
    assert!(
        out.gradients
            .iter()
            .all(|g| g.rgb.iter().all(|v| v.is_finite()))
    );
    let stop = CancelToken::new();
    stop.request(CancelReason::User);
    assert!(native_ssim_cpu(input, budget, &stop).is_err());
}

#[test]
fn pressure_161x119_masked_cpu_gpu_peak_and_release() {
    let cancel = CancelToken::new();
    let (width, height) = (161u32, 119u32);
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
    let input = NativeSsimInput {
        width,
        height,
        render: &render,
        target: &target,
        mask: Some(&mask),
        loss_weight: 1.,
        map_weight: 1.,
        saturation_threshold: -1.,
        blur_tolerance: 0.,
        map_mode: spirula_train::SsimLossMapMode::Full,
    };
    let bounds = NativeSsimBounds::for_shape(width, height).unwrap();
    let t0 = std::time::Instant::now();
    let cpu = native_ssim_cpu(input, Default::default(), &cancel).unwrap();
    let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert!(cpu.mean_ssim.is_finite() && cpu.mean_ssim < 1.0);
    assert!(
        cpu.gradients
            .iter()
            .all(|g| g.rgb.iter().all(|v| v.is_finite()))
    );
    let Some(mut ctx) = gpu() else {
        eprintln!("161x119 CPU-only mean={} cpu_ms={cpu_ms:.1}", cpu.mean_ssim);
        return;
    };
    let t1 = std::time::Instant::now();
    let gpu = native_ssim_gpu(&mut ctx, input, Default::default(), &cancel).unwrap();
    let gpu_ms = t1.elapsed().as_secs_f64() * 1e3;
    let peak = ctx.resource_accounting().peak_bytes;
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    close(gpu.mean_ssim, cpu.mean_ssim, 2e-6);
    for (a, b) in gpu.gradients.iter().zip(&cpu.gradients) {
        for j in 0..3 {
            close(a.rgb[j], b.rgb[j], 5e-5);
        }
    }
    assert!(peak <= gpu.bounds.gpu_peak_bytes.max(bounds.gpu_peak_bytes));
    eprintln!(
        "161x119 masked: mean={} cpu_ms={cpu_ms:.1} gpu_ms={gpu_ms:.1} peak={peak} bounds_gpu={}",
        cpu.mean_ssim, gpu.bounds.gpu_peak_bytes
    );
}

fn recovery_input<'a>(
    render: &'a [[f32; 3]],
    target: &'a [[f32; 3]],
    mask: Option<&'a [bool]>,
    loss_weight: f32,
    map_weight: f32,
) -> NativeSsimInput<'a> {
    NativeSsimInput {
        width: 3,
        height: 2,
        render,
        target,
        mask,
        loss_weight,
        map_weight,
        saturation_threshold: -1.,
        blur_tolerance: 0.,
        map_mode: spirula_train::SsimLossMapMode::Full,
    }
}

#[test]
fn input_budgets_pending_malformed_overflow_and_gpu_recovery() {
    // Allocation-free admission must also bound the 20-word scratch index,
    // even if a caller supplies budgets larger than normal device limits.
    assert!(NativeSsimBounds::for_shape(u32::MAX / 20 + 1, 1).is_err());
    let f = fixture();
    let c = &f["capture"]["isolated"]["cases"][0];
    let a = vals(&c["render"]).as_chunks::<3>().0.to_vec();
    let b = vals(&c["target"]).as_chunks::<3>().0.to_vec();
    let cancel = CancelToken::new();
    assert!(NativeSsimBounds::for_shape(0, 2).is_err());
    assert!(
        native_ssim_cpu(
            recovery_input(&a, &b, None, 1., 1.),
            NativeSsimBudget {
                max_pixels: 5,
                ..Default::default()
            },
            &cancel
        )
        .is_err()
    );
    let host = NativeSsimBounds::for_shape(3, 2).unwrap().host_peak_bytes;
    assert!(
        native_ssim_cpu(
            recovery_input(&a, &b, None, 1., 1.),
            NativeSsimBudget {
                max_host_bytes: host.saturating_sub(1),
                ..Default::default()
            },
            &cancel
        )
        .is_err()
    );
    let mut bad = a.clone();
    bad[0][0] = f32::NAN;
    assert!(
        native_ssim_cpu(
            recovery_input(&bad, &b, None, 1., 1.),
            Default::default(),
            &cancel
        )
        .is_err()
    );
    assert!(
        native_ssim_cpu(
            recovery_input(&a, &b, None, -1., 1.),
            Default::default(),
            &cancel
        )
        .is_err()
    );
    assert!(
        native_ssim_cpu(
            recovery_input(&a, &b, None, 1., f32::INFINITY),
            Default::default(),
            &cancel
        )
        .is_err()
    );
    let short = [true, false];
    assert!(
        native_ssim_cpu(
            recovery_input(&a, &b, Some(&short), 1., 1.),
            Default::default(),
            &cancel
        )
        .is_err()
    );
    let stop = CancelToken::new();
    stop.request(CancelReason::User);
    assert!(
        native_ssim_cpu(
            recovery_input(&a, &b, None, 1., 1.),
            Default::default(),
            &stop
        )
        .is_err()
    );
    let Some(mut ctx) = gpu() else { return };
    assert!(
        native_ssim_gpu(
            &mut ctx,
            recovery_input(&a, &b, None, 1., 1.),
            NativeSsimBudget {
                max_gpu_bytes: 1,
                ..Default::default()
            },
            &cancel
        )
        .is_err()
    );
    let live = ctx
        .create_buffer(spirula_gpu::BufferDesc {
            label: spirula_gpu::ResourceLabel::parse("spirula:train:buffer:ssim-external").unwrap(),
            size: 64,
            usage: spirula_gpu::BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let bnds = NativeSsimBounds::for_shape(3, 2).unwrap();
    assert!(
        native_ssim_gpu(
            &mut ctx,
            recovery_input(&a, &b, None, 1., 1.),
            NativeSsimBudget {
                max_gpu_bytes: bnds.gpu_peak_bytes,
                ..Default::default()
            },
            &cancel
        )
        .is_err()
    );
    ctx.upload_buffer(&live, 0, &[0; 64]).unwrap();
    let pending = ctx.pending_resource_counts();
    assert!(
        native_ssim_gpu(
            &mut ctx,
            recovery_input(&a, &b, None, 1., 1.),
            Default::default(),
            &cancel
        )
        .is_err()
    );
    assert_eq!(pending, ctx.pending_resource_counts());
    ctx.abandon_unsubmitted_pending();
    drop(live);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let early = CancelToken::new();
    early.request(CancelReason::User);
    assert!(
        native_ssim_gpu(
            &mut ctx,
            recovery_input(&a, &b, None, 1., 1.),
            Default::default(),
            &early
        )
        .is_err()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(4096),
        current_bytes: Some(0),
        budget_bytes: Some(4095),
    });
    assert!(
        native_ssim_gpu(
            &mut ctx,
            recovery_input(&a, &b, None, 1., 1.),
            Default::default(),
            &cancel
        )
        .is_err()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_submit_error();
    assert!(
        native_ssim_gpu(
            &mut ctx,
            recovery_input(&a, &b, None, 1., 1.),
            Default::default(),
            &cancel
        )
        .is_err()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_wait_timeout();
    assert!(
        native_ssim_gpu(
            &mut ctx,
            recovery_input(&a, &b, None, 1., 1.),
            Default::default(),
            &cancel
        )
        .is_err()
    );
    assert!(ctx.resource_accounting().current_bytes > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let ok = native_ssim_gpu(
        &mut ctx,
        recovery_input(&a, &b, None, 1., 1.),
        Default::default(),
        &cancel,
    )
    .unwrap();
    assert!(ok.value >= 0.);
    let mut overflow = a.clone();
    overflow[0][0] = f32::MAX;
    assert!(
        native_ssim_gpu(
            &mut ctx,
            recovery_input(&overflow, &b, None, 1., 1.),
            Default::default(),
            &cancel
        )
        .is_err(),
        "finite-input overflow that yields nonfinite SSIM outputs must refuse publication"
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn initialized_model_forward_ssim_and_native_backward_are_connected() {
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
    let loss_input = NativeSsimInput {
        width: 12,
        height: 8,
        render: &rgb,
        target: &target,
        mask: None,
        loss_weight: 1.,
        map_weight: 1.,
        saturation_threshold: -1.,
        blur_tolerance: 0.,
        map_mode: spirula_train::SsimLossMapMode::Full,
    };
    let caller_live =
        forward.retained_host_bytes() + ((rgb.capacity() + target.capacity()) * 12) as u64;
    let budget = NativeSsimBudget {
        max_host_bytes: (64u64 << 20) - caller_live,
        ..Default::default()
    };
    let s1 = native_ssim_gpu(&mut ctx, loss_input, budget, &cancel).unwrap();
    let g1 = NativeRenderer::backward_gpu(
        &mut ctx,
        &request,
        &forward,
        &s1.gradients,
        options,
        &cancel,
    )
    .unwrap();
    let mut half = loss_input;
    half.loss_weight = 0.5;
    half.map_weight = 0.5;
    let s2 = native_ssim_gpu(&mut ctx, half, budget, &cancel).unwrap();
    let g2 = NativeRenderer::backward_gpu(
        &mut ctx,
        &request,
        &forward,
        &s2.gradients,
        options,
        &cancel,
    )
    .unwrap();
    assert_ne!(s1.value, s2.value);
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
        "actual native model -> GPU SSIM -> full native backward: w1={}, w0.5={}, mean_ssim={}",
        s1.value, s2.value, s1.mean_ssim
    );
}
