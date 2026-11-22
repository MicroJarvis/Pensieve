//! Blur-tolerant SSIM: original API fixture, CPU/GPU, FD, pressure, faults.
use serde_json::Value;
use spirula_core::{CancelReason, CancelToken};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_train::{
    K_SSIM_BLUR_TOLERANCE, NativeSsimBounds, NativeSsimBudget, NativeSsimInput, native_ssim_cpu,
    native_ssim_gpu,
};
use std::time::Instant;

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

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-ssim-bt.json"
    ))
    .unwrap()
}
fn vals(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| f32::from_bits(x.as_u64().unwrap() as u32))
        .collect()
}
fn close(a: f64, b: f64, eps: f64) {
    assert!(
        (a - b).abs() <= eps || ((a - b).abs() / b.abs().max(1e-12) <= eps),
        "{a} !~ {b} (eps={eps})"
    );
}
fn input_from<'a>(
    c: &'a Value,
    render: &'a [[f32; 3]],
    target: &'a [[f32; 3]],
    mask: &'a [bool],
    blur: f32,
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
        blur_tolerance: blur,
        map_mode: spirula_train::SsimLossMapMode::Full,
    }
}

fn bt_input<'a>(
    w: u32,
    h: u32,
    render: &'a [[f32; 3]],
    target: &'a [[f32; 3]],
    mask: Option<&'a [bool]>,
) -> NativeSsimInput<'a> {
    NativeSsimInput {
        width: w,
        height: h,
        render,
        target,
        mask,
        loss_weight: 1.,
        map_weight: 1.,
        saturation_threshold: -1.,
        blur_tolerance: K_SSIM_BLUR_TOLERANCE,
        map_mode: spirula_train::SsimLossMapMode::Full,
    }
}

#[test]
fn fixture_provenance_binds_observer_and_archive() {
    use sha2::{Digest, Sha256};
    let f = fixture();
    assert_eq!(f["schema"], "spirula.native_ssim_bt.v1");
    assert_eq!(
        f["provenance"]["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    assert_eq!(f["provenance"]["verified_archived_source_files"], 1837);
    for (key, bytes) in [
        (
            "observer_sha256",
            include_bytes!("../../../tools/native-ssim-bt-golden/main.cpp").as_slice(),
        ),
        (
            "composition_observer_sha256",
            include_bytes!("../../../tools/native-ssim-bt-golden/composition.cpp").as_slice(),
        ),
        (
            "build_script_sha256",
            include_bytes!("../../../tools/native-ssim-bt-golden/build.py").as_slice(),
        ),
        (
            "shared_build_helper_sha256",
            include_bytes!("../../../tools/native-optim-golden/build.py").as_slice(),
        ),
    ] {
        assert_eq!(f["provenance"][key], format!("{:x}", Sha256::digest(bytes)));
    }
    let tols = f["provenance"]["blur_tolerances"].as_array().unwrap();
    assert_eq!(
        f["provenance"]["scale_count"]["observer_sha256"],
        format!(
            "{:x}",
            Sha256::digest(include_bytes!(
                "../../../tools/native-ssim-bt-golden/scale-count.cpp"
            ))
        )
    );
    assert_eq!(tols.len(), 5);
    assert!(tols.iter().any(|t| t.as_f64() == Some(3.0)));
    let names: Vec<_> = f["capture"]["isolated_by_tolerance"]["1.5"]["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap().to_string())
        .collect();
    assert!(names.iter().any(|n| n.contains("1x97")));
    assert!(names.iter().any(|n| n.contains("97x1")));
    assert!(names.iter().any(|n| n.contains("49x25")));
}

#[test]
fn isolated_blur_tolerant_matches_original_api_cpu_gpu() {
    let f = fixture();
    let cases = f["capture"]["isolated_by_tolerance"]["1.5"]["cases"]
        .as_array()
        .unwrap();
    assert!(cases.len() >= 21, "expected skinny/cross-tile cases");
    let cancel = CancelToken::new();
    let mut ctx = gpu();
    for c in cases {
        let a = vals(&c["render"]).as_chunks::<3>().0.to_vec();
        let b = vals(&c["target"]).as_chunks::<3>().0.to_vec();
        let mask: Vec<_> = c["mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v == 1)
            .collect();
        let input = input_from(c, &a, &b, &mask, K_SSIM_BLUR_TOLERANCE);
        let cpu = native_ssim_cpu(input, Default::default(), &cancel).unwrap();
        let expect_s = vals(&c["ssim"])[0] as f64;
        close(cpu.mean_ssim, expect_s, 2e-5);
        let eg = vals(&c["gradient"]);
        for (i, g) in cpu.gradients.iter().enumerate() {
            for j in 0..3 {
                close(g.rgb[j], eg[i * 3 + j] as f64, 2e-5);
            }
        }
        let em = vals(&c["map"]);
        for (i, m) in cpu.loss_map.iter().enumerate() {
            close(*m as f64, em[i] as f64, 2e-5);
        }
        if let Some(ctx) = ctx.as_mut() {
            let gpu_out = native_ssim_gpu(ctx, input, Default::default(), &cancel).unwrap();
            close(gpu_out.mean_ssim, cpu.mean_ssim, 2e-5);
            assert_eq!(gpu_out.gradients.len(), cpu.gradients.len());
            for (a, b) in gpu_out.gradients.iter().zip(&cpu.gradients) {
                for j in 0..3 {
                    close(a.rgb[j], b.rgb[j], 2e-5);
                }
            }
            for map in [&gpu_out.loss_map, &gpu_out.full_lcs_map] {
                assert_eq!(map.len(), em.len());
                for (&actual, &expected) in map.iter().zip(&em) {
                    close(f64::from(actual), f64::from(expected), 2e-5);
                }
            }
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
    // Radius-cap tol=3.0 must also match the checked-in original capture.
    let cap = &f["capture"]["isolated_by_tolerance"]["3.0"]["cases"][0];
    let a = vals(&cap["render"]).as_chunks::<3>().0.to_vec();
    let b = vals(&cap["target"]).as_chunks::<3>().0.to_vec();
    let mask = vec![];
    let cpu = native_ssim_cpu(
        input_from(cap, &a, &b, &mask, 3.0),
        Default::default(),
        &cancel,
    )
    .unwrap();
    close(cpu.mean_ssim, vals(&cap["ssim"])[0] as f64, 2e-5);
}

#[test]
fn zero_tolerance_matches_plain_fixture_branch() {
    let f = fixture();
    let plain = &f["capture"]["isolated_by_tolerance"]["0.0"]["cases"][0];
    let blur = &f["capture"]["isolated_by_tolerance"]["1.5"]["cases"][0];
    let ps = vals(&plain["ssim"])[0];
    let bs = vals(&blur["ssim"])[0];
    assert!(
        (ps - bs).abs() > 1e-3,
        "plain must differ from blur default"
    );
    let cancel = CancelToken::new();
    let a = vals(&plain["render"]).as_chunks::<3>().0.to_vec();
    let b = vals(&plain["target"]).as_chunks::<3>().0.to_vec();
    let mask = vec![];
    let cpu0 = native_ssim_cpu(
        input_from(plain, &a, &b, &mask, 0.0),
        Default::default(),
        &cancel,
    )
    .unwrap();
    close(cpu0.mean_ssim, ps as f64, 2e-5);
}

#[test]
fn cpu_finite_differences_match_blur_tolerant_grads() {
    // Independent FD evidence: eps=1e-3 max abs err ≈1.73e-5 under fixed 2e-5.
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
    let cancel = CancelToken::new();
    let base = bt_input(3, 2, &render, &target, None);
    let analytic = native_ssim_cpu(base, Default::default(), &cancel).unwrap();
    let mut max_err = 0.0f64;
    let step = 1e-3f32;
    for i in 0..6 {
        for c in 0..3 {
            let mut up = render;
            let mut dn = render;
            let x = render[i][c];
            up[i][c] = x + step;
            dn[i][c] = x - step;
            let delta = f64::from(up[i][c]) - f64::from(dn[i][c]);
            assert!(delta != 0.0, "f32 perturbation collapsed at {i}/{c}");
            let vp = native_ssim_cpu(
                NativeSsimInput {
                    render: &up,
                    ..base
                },
                Default::default(),
                &cancel,
            )
            .unwrap()
            .value;
            let vm = native_ssim_cpu(
                NativeSsimInput {
                    render: &dn,
                    ..base
                },
                Default::default(),
                &cancel,
            )
            .unwrap()
            .value;
            let fd = (vp - vm) / delta;
            let err = (fd - analytic.gradients[i].rgb[c]).abs();
            max_err = max_err.max(err);
            assert!(
                err <= 2e-5,
                "FD mismatch pixel {i} ch {c}: fd={fd} analytic={} err={err} delta={delta}",
                analytic.gradients[i].rgb[c]
            );
        }
    }
    eprintln!("BT CPU FD (eps=1e-3, actual f32 delta) max abs err={max_err}");

    // Soft-max / mask branch: holes force keep-gate + dual-branch weights.
    let mask = [true, false, true, false, true, true];
    let masked = bt_input(3, 2, &render, &target, Some(&mask));
    let analytic_m = native_ssim_cpu(masked, Default::default(), &cancel).unwrap();
    let mut max_masked = 0.0f64;
    for i in 0..6 {
        if !mask[i] {
            assert!(
                analytic_m.gradients[i].rgb.iter().all(|v| v.abs() < 1e-12),
                "masked-out pixel {i} must carry ~0 BT grad"
            );
            continue;
        }
        for c in 0..3 {
            let mut up = render;
            let mut dn = render;
            let x = render[i][c];
            up[i][c] = x + step;
            dn[i][c] = x - step;
            let delta = f64::from(up[i][c]) - f64::from(dn[i][c]);
            assert!(delta != 0.0, "masked f32 perturbation collapsed at {i}/{c}");
            let vp = native_ssim_cpu(
                NativeSsimInput {
                    render: &up,
                    ..masked
                },
                Default::default(),
                &cancel,
            )
            .unwrap()
            .value;
            let vm = native_ssim_cpu(
                NativeSsimInput {
                    render: &dn,
                    ..masked
                },
                Default::default(),
                &cancel,
            )
            .unwrap()
            .value;
            let fd = (vp - vm) / delta;
            let err = (fd - analytic_m.gradients[i].rgb[c]).abs();
            max_masked = max_masked.max(err);
            assert!(
                err <= 2e-5,
                "masked FD mismatch pixel {i} ch {c}: fd={fd} analytic={} err={err} delta={delta}",
                analytic_m.gradients[i].rgb[c]
            );
        }
    }
    eprintln!("BT masked FD (eps=1e-3, actual f32 delta) max abs err={max_masked}");
}

#[test]
fn wide_thin_and_realistic_pressure() {
    let cancel = CancelToken::new();
    let mut ctx = gpu();
    for (w, h) in [(64u32, 1), (1, 64), (17, 13), (1, 97), (97, 1)] {
        let n = (w * h) as usize;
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
        let input = bt_input(w, h, &render, &target, None);
        let b = NativeSsimBounds::for_shape_with_blur(w, h, true).unwrap();
        assert!(b.host_peak_bytes > 0 && b.gpu_peak_bytes > 0);
        let cpu = native_ssim_cpu(input, Default::default(), &cancel).unwrap();
        if let Some(ctx) = ctx.as_mut() {
            let gpu_out = native_ssim_gpu(ctx, input, Default::default(), &cancel).unwrap();
            close(gpu_out.mean_ssim, cpu.mean_ssim, 2e-5);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
        assert!(
            cpu.gradients
                .iter()
                .all(|g| g.rgb.iter().all(|v| v.is_finite()))
        );
    }

    // Actual 641×479 masked execution (not bounds-only).
    let (w, h) = (641u32, 479u32);
    let n = (w * h) as usize;
    let bounds = NativeSsimBounds::for_shape_with_blur(w, h, true).unwrap();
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
    let input = bt_input(w, h, &render, &target, Some(&mask));
    let budget = NativeSsimBudget {
        max_host_bytes: bounds.host_peak_bytes,
        max_gpu_bytes: bounds.gpu_peak_bytes,
        ..Default::default()
    };
    let t_cpu = Instant::now();
    let cpu = native_ssim_cpu(input, budget, &cancel).unwrap();
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;
    assert!(cpu.mean_ssim.is_finite());
    let Some(ctx) = ctx.as_mut() else {
        eprintln!("BT pressure {w}x{h} CPU-only {cpu_ms:.1}ms (no GPU)");
        return;
    };
    let t_gpu = Instant::now();
    let gpu_out = native_ssim_gpu(ctx, input, budget, &cancel).unwrap();
    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
    let peak = ctx.resource_accounting().peak_bytes;
    close(gpu_out.mean_ssim, cpu.mean_ssim, 2e-5);
    let mut max_g = 0.0f64;
    for (a, b) in gpu_out.gradients.iter().zip(&cpu.gradients) {
        for j in 0..3 {
            max_g = max_g.max((a.rgb[j] - b.rgb[j]).abs());
        }
    }
    assert!(max_g <= 2e-5, "641x479 gradient max err {max_g}");
    assert!(
        peak <= bounds.gpu_peak_bytes,
        "GPU peak {peak} exceeds bound {}",
        bounds.gpu_peak_bytes
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!(
        "BT pressure {w}x{h}: CPU_ms={cpu_ms:.1} GPU_ms={gpu_ms:.1} peak={peak} <= bound={} release_current=0 max_grad_err={max_g:e}",
        bounds.gpu_peak_bytes
    );
}

#[test]
fn long_narrow_bt_scratch_budget_and_cancel() {
    let cancel = CancelToken::new();
    let (w, h) = (1u32, 10_000u32);
    let n = (w * h) as usize;
    let bounds = NativeSsimBounds::for_shape_with_blur(w, h, true).unwrap();
    assert!(bounds.cpu_scratch_bytes >= 20 * n as u64 * 4);
    assert!(bounds.host_peak_bytes < 64 << 20);
    let render = vec![[0.2f32, 0.3, 0.4]; n];
    let mut target = render.clone();
    target[0][0] = 0.5;
    let input = bt_input(w, h, &render, &target, None);
    let budget = NativeSsimBudget {
        max_host_bytes: bounds.host_peak_bytes,
        max_gpu_bytes: bounds.gpu_peak_bytes,
        ..Default::default()
    };
    let out = native_ssim_cpu(input, budget, &cancel).unwrap();
    assert!(out.mean_ssim.is_finite());
    let stop = CancelToken::new();
    stop.request(CancelReason::User);
    assert!(native_ssim_cpu(input, budget, &stop).is_err());
}

#[test]
fn delayed_cancel_on_wide_row_observes_in_flight_x_loop() {
    // Reproduces independent cancel_wide evidence: cancel mid-flight on a
    // wide 1-row image must abort via per-256 x-loop checks (row-boundary-only
    // checks leave 400000-wide rows ~1s after request).
    use std::time::{Duration, Instant};
    let width = 100_000u32;
    let n = width as usize;
    let render = vec![[0.2f32, 0.3, 0.4]; n];
    let target = vec![[0.3f32, 0.25, 0.45]; n];
    let cancel = CancelToken::new();
    let stopper = cancel.clone();
    let started = Instant::now();
    let joiner = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        let at = Instant::now();
        stopper.request(CancelReason::User);
        at
    });
    let err = native_ssim_cpu(
        bt_input(width, 1, &render, &target, None),
        Default::default(),
        &cancel,
    )
    .expect_err("in-flight wide-row cancel");
    let requested_at = joiner.join().unwrap();
    let after_request = Instant::now().saturating_duration_since(requested_at);
    // Bounded response after request: must not require finishing the whole row.
    // Avoid a flaky tight wall-clock; require observed abort and that latency
    // stays well under the prior ~1.3s row-boundary-only failure mode.
    assert!(
        after_request < Duration::from_millis(500),
        "wide-row cancel latency {:?} (total {:?}) too close to row-boundary-only behavior: {err}",
        after_request,
        started.elapsed()
    );
    eprintln!(
        "BT wide-row delayed cancel width={width}: after_request_ms={} total_ms={} err={err}",
        after_request.as_millis(),
        started.elapsed().as_millis()
    );
}

#[test]
fn bt_budgets_cancel_oom_submit_timeout_settle_retry() {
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
    let cancel = CancelToken::new();
    let input = bt_input(3, 2, &render, &target, None);
    let bounds = NativeSsimBounds::for_shape_with_blur(3, 2, true).unwrap();
    assert!(
        native_ssim_cpu(
            input,
            NativeSsimBudget {
                max_pixels: 5,
                ..Default::default()
            },
            &cancel
        )
        .is_err()
    );
    assert!(
        native_ssim_cpu(
            input,
            NativeSsimBudget {
                max_host_bytes: bounds.host_peak_bytes.saturating_sub(1),
                ..Default::default()
            },
            &cancel
        )
        .is_err()
    );
    let stop = CancelToken::new();
    stop.request(CancelReason::User);
    assert!(native_ssim_cpu(input, Default::default(), &stop).is_err());

    let Some(mut ctx) = gpu() else { return };
    assert!(
        native_ssim_gpu(
            &mut ctx,
            input,
            NativeSsimBudget {
                max_gpu_bytes: 1,
                ..Default::default()
            },
            &cancel
        )
        .is_err()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    let early = CancelToken::new();
    early.request(CancelReason::User);
    assert!(native_ssim_gpu(&mut ctx, input, Default::default(), &early).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(4096),
        current_bytes: Some(0),
        budget_bytes: Some(4095),
    });
    assert!(native_ssim_gpu(&mut ctx, input, Default::default(), &cancel).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    ctx.inject_next_submit_error();
    assert!(native_ssim_gpu(&mut ctx, input, Default::default(), &cancel).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    ctx.inject_next_wait_timeout();
    assert!(native_ssim_gpu(&mut ctx, input, Default::default(), &cancel).is_err());
    assert!(ctx.resource_accounting().current_bytes > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    let ok = native_ssim_gpu(&mut ctx, input, Default::default(), &cancel).unwrap();
    assert!(ok.mean_ssim.is_finite());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    // Combined default-loss budget rejection after RGB retained deduction.
    let w = resolve_native_default_for_bt();
    assert!(
        spirula_train::native_default_loss_cpu(
            3, 2, &render, &target, None, w, 1024, 1024, &cancel
        )
        .is_err()
    );
}

fn resolve_native_default_for_bt() -> spirula_train::NativeDefaultLossWeights {
    spirula_train::resolve_native_default_loss_weights(&spirula_core::TrainConfig::default())
        .unwrap()
}
