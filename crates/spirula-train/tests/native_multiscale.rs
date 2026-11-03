//! Native multiscale RGB+SSIM: original VJP parity, all-masked lifecycle,
//! partially-valid nonfinite reject, GPU pyramid, budgets.
use serde_json::Value;
use spirula_core::{CancelToken, ErrorCode, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_train::{
    NativeDefaultLossWeights, effective_loss_scales, native_default_loss_cpu,
    native_default_loss_gpu, resolve_native_default_loss_weights,
};

fn bits_f32(v: &Value) -> f32 {
    f32::from_bits(v.as_u64().unwrap() as u32)
}

fn open_gpu() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => Some(ctx),
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {error:?}"
            );
            None
        }
    }
}

fn l2_weights(levels: i32) -> NativeDefaultLossWeights {
    let mut w = resolve_native_default_loss_weights(&TrainConfig {
        num_loss_scales: levels - 1,
        loss_scale_min_pixels: 0,
        l1_weight: 0.0,
        l2_weight: 1.0,
        ssim_lambda: 0.0,
        ..Default::default()
    })
    .unwrap();
    w.blur_tolerance = 0.0;
    w
}

#[test]
fn rgbl2_vjp_fixture_matches_original_within_2e5() {
    let raw = include_str!("../../../fixtures/train-optim/native-multiscale-rgbl2.json");
    let data: Value = serde_json::from_str(raw).unwrap();
    assert_eq!(data["case_count"].as_u64().unwrap(), 10);
    let cancel = CancelToken::new();
    let mut max_g = 0.0f64;
    let mut max_m = 0.0f64;
    let mut max_rgb = 0.0f64;
    let Some(mut ctx) = open_gpu() else {
        panic!("RGBL2 fixture requires live GPU under SPIRULA_REQUIRE_RENDER_GPU");
    };
    for case in data["cases"].as_array().unwrap() {
        let c = decode_case(case);
        let mask = if c.mask.is_empty() {
            None
        } else {
            Some(c.mask.as_slice())
        };
        assert!(
            c.gradient.iter().all(|x| x.is_finite()),
            "{} rgbl2 fixture expects finite VJP",
            case["name"]
        );
        let cpu = native_default_loss_cpu(
            c.width,
            c.height,
            &c.render,
            &c.target,
            mask,
            l2_weights(c.levels),
            64 << 20,
            64 << 20,
            &cancel,
        )
        .unwrap_or_else(|e| panic!("{} cpu: {e:?}", case["name"]));
        let gpu = native_default_loss_gpu(
            &mut ctx,
            c.width,
            c.height,
            &c.render,
            &c.target,
            mask,
            l2_weights(c.levels),
            64 << 20,
            64 << 20,
            &cancel,
        )
        .unwrap_or_else(|e| panic!("{} gpu: {e:?}", case["name"]));
        for (label, out) in [("cpu", &cpu), ("gpu", &gpu)] {
            let dg = max_abs_diff_grad(out, &c.gradient);
            let dm = max_abs_diff_map(out, &c.map);
            let dr = (out.rgb_value - c.rgb_loss).abs();
            max_g = max_g.max(dg);
            max_m = max_m.max(dm);
            max_rgb = max_rgb.max(dr);
            assert!(
                dg <= 2e-5 && dm <= 2e-5 && dr <= 2e-5,
                "{} {label} dg={dg} dm={dm} dr={dr}",
                case["name"]
            );
        }
    }
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!("RGBL2 VJP gate max_g={max_g:.3e} max_m={max_m:.3e} max_rgb={max_rgb:.3e}");
}

#[test]
fn fp32_raw_mse_underflow_fixture_cpu_gpu_agree() {
    // Source/device FP32 FTZ: 1e-15 → 4 finite; 1e-20/23/25 → 12 ValueOutOfRange.
    // No epsilon gate; f64 analytic residual alone must not reclassify.
    check_underflow_fixture(
        include_str!("../../../fixtures/train-optim/native-multiscale-underflow.json"),
        0,
    );
}

#[test]
fn fp32_normalized_sparse_mse_underflow_fixture_cpu_gpu_agree() {
    // A normal positive raw RGB sum can flush to zero only after division by N.
    // This originally escaped BOTH CPU and GPU validation at single scale.
    check_underflow_fixture(
        include_str!("../../../fixtures/train-optim/native-multiscale-sparse-underflow.json"),
        2,
    );
}

fn check_underflow_fixture(raw: &str, expected_positive_raw_rejects: usize) {
    let data: Value = serde_json::from_str(raw).unwrap();
    assert_eq!(data["case_count"].as_u64().unwrap(), 16);
    let cancel = CancelToken::new();
    let Some(mut ctx) = open_gpu() else {
        panic!("underflow fixture requires live GPU");
    };
    let mut finite = 0usize;
    let mut rejected = 0usize;
    let mut positive_raw_rejects = 0usize;
    for case in data["cases"].as_array().unwrap() {
        let c = decode_case(case);
        assert!(c.mask.is_empty());
        let weights = resolve_native_default_loss_weights(&TrainConfig {
            num_loss_scales: c.levels - 1,
            loss_scale_min_pixels: 0,
            ..Default::default()
        })
        .unwrap();
        let expect_reject = oracle_grad_nonfinite(&c.gradient);
        let raw_l2 = case
            .get("current_raw_rgb_l2")
            .and_then(|v| v.as_array())
            .map(|a| bits_f32(&a[0]));
        if expect_reject {
            let raw = raw_l2.expect("raw RGBL2 is captured from the original API");
            if raw > 0.0 {
                assert!(raw.is_normal());
                assert_eq!(c.levels, 1);
                assert!((raw / (c.width * c.height) as f32).is_subnormal());
                positive_raw_rejects += 1;
            } else {
                assert_eq!(raw, 0.0, "{} raw RGBL2", case["name"]);
            }
        } else {
            assert!(
                raw_l2.is_some_and(|v| v > 0.0 && v.is_finite()),
                "{} raw RGBL2 must be positive finite",
                case["name"]
            );
        }
        let cpu = native_default_loss_cpu(
            c.width,
            c.height,
            &c.render,
            &c.target,
            None,
            weights,
            64 << 20,
            64 << 20,
            &cancel,
        );
        let gpu = native_default_loss_gpu(
            &mut ctx,
            c.width,
            c.height,
            &c.render,
            &c.target,
            None,
            weights,
            64 << 20,
            64 << 20,
            &cancel,
        );
        if expect_reject {
            assert_eq!(
                cpu.unwrap_err().code(),
                ErrorCode::ValueOutOfRange,
                "{} cpu",
                case["name"]
            );
            assert_eq!(
                gpu.unwrap_err().code(),
                ErrorCode::ValueOutOfRange,
                "{} gpu",
                case["name"]
            );
            rejected += 1;
        } else {
            let cpu = cpu.unwrap_or_else(|e| panic!("{} cpu finite: {e:?}", case["name"]));
            let gpu = gpu.unwrap_or_else(|e| panic!("{} gpu finite: {e:?}", case["name"]));
            assert!(
                cpu.gradients
                    .iter()
                    .all(|g| g.rgb.iter().all(|v| v.is_finite()))
            );
            assert!(
                gpu.gradients
                    .iter()
                    .all(|g| g.rgb.iter().all(|v| v.is_finite()))
            );
            finite += 1;
        }
    }
    assert_eq!(finite, 4);
    assert_eq!(rejected, 12);
    assert_eq!(positive_raw_rejects, expected_positive_raw_rejects);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!(
        "underflow FTZ classification finite={finite} rejected={rejected} positive_raw_rejects={positive_raw_rejects}"
    );
}

#[test]
fn all_masked_multiscale_publishes_zero_after_final_mask() {
    let render = [
        [0.1f32, 0.3, 0.5],
        [0.2, 0.4, 0.6],
        [0.15, 0.35, 0.55],
        [0.25, 0.45, 0.65],
    ];
    let target = [[0.7f32, 0.1, 0.2]; 4];
    let mask = [false; 4];
    let cancel = CancelToken::new();
    for levels in [2, 3, 4] {
        let out = native_default_loss_cpu(
            2,
            2,
            &render,
            &target,
            Some(&mask),
            l2_weights(levels),
            64 << 20,
            64 << 20,
            &cancel,
        )
        .unwrap_or_else(|e| panic!("levels={levels}: {e:?}"));
        assert!(
            out.gradients
                .iter()
                .all(|g| g.rgb.iter().all(|v| v.is_finite() && *v == 0.0)),
            "levels={levels}"
        );
        assert!(out.loss_map.iter().all(|v| v.is_finite()));
        assert!(out.rgb_value.abs() < 1e-12);
    }
    // Public single-scale remains strict.
    let err = native_default_loss_cpu(
        2,
        2,
        &render,
        &target,
        Some(&mask),
        l2_weights(1),
        64 << 20,
        64 << 20,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
}

#[test]
fn partially_valid_coarse_zero_mse_rejects_after_fold() {
    // 2x2 with only one valid child → coarse majority mask false → original
    // nonfinite after upsample onto the unmasked fine pixel.
    let render = [
        [0.1f32, 0.2, 0.3],
        [0.11, 0.21, 0.31],
        [0.12, 0.22, 0.32],
        [0.13, 0.23, 0.33],
    ];
    let target = [
        [0.5f32, 0.4, 0.3],
        [0.51, 0.41, 0.31],
        [0.52, 0.42, 0.32],
        [0.53, 0.43, 0.33],
    ];
    let mask = [true, false, false, false];
    let err = native_default_loss_cpu(
        2,
        2,
        &render,
        &target,
        Some(&mask),
        l2_weights(2),
        64 << 20,
        64 << 20,
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
}

#[test]
fn effective_scales_bound_into_plan_identity() {
    // Threshold gate uses min(width,height); 1080<1920 stays single-scale.
    assert_eq!(effective_loss_scales(1, 1920, 1920, 1080), 1);
    assert_eq!(effective_loss_scales(1, 1920, 1920, 1920), 2);
    assert_eq!(effective_loss_scales(3, 0, 64, 48), 3);
    let w = resolve_native_default_loss_weights(&TrainConfig {
        num_loss_scales: 2,
        loss_scale_min_pixels: 0,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(w.num_loss_scales, 3);
    assert_eq!(
        effective_loss_scales(w.num_loss_scales, w.loss_scale_min_pixels, 64, 48),
        3
    );
}

#[test]
fn host_budget_rejects_before_pyramid_work() {
    let render = [[0.1f32, 0.2, 0.3]; 4];
    let target = [[0.4f32, 0.5, 0.6]; 4];
    let err = native_default_loss_cpu(
        2,
        2,
        &render,
        &target,
        None,
        l2_weights(2),
        64, // far below simultaneous peak
        64 << 20,
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
}

#[test]
fn gpu_multiscale_matches_cpu_when_available() {
    let Some(mut ctx) = open_gpu() else {
        return;
    };
    let render = [
        [0.1f32, 0.3, 0.6],
        [0.117, 0.313, 0.589],
        [0.134, 0.326, 0.578],
        [0.151, 0.339, 0.6],
    ];
    let target = [
        [0.25f32, 0.18, 0.4],
        [0.257, 0.189, 0.421],
        [0.264, 0.198, 0.442],
        [0.25, 0.207, 0.463],
    ];
    let cancel = CancelToken::new();
    let cpu = native_default_loss_cpu(
        2,
        2,
        &render,
        &target,
        None,
        l2_weights(2),
        64 << 20,
        64 << 20,
        &cancel,
    )
    .unwrap();
    let before = ctx.resource_accounting().current_bytes;
    let gpu = native_default_loss_gpu(
        &mut ctx,
        2,
        2,
        &render,
        &target,
        None,
        l2_weights(2),
        64 << 20,
        64 << 20,
        &cancel,
    )
    .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, before);
    let dg = cpu
        .gradients
        .iter()
        .zip(&gpu.gradients)
        .flat_map(|(a, b)| a.rgb.iter().zip(b.rgb).map(|(x, y)| (x - y).abs()))
        .fold(0.0f64, f64::max);
    let dm = cpu
        .loss_map
        .iter()
        .zip(&gpu.loss_map)
        .map(|(a, b)| (*a - *b).abs() as f64)
        .fold(0.0f64, f64::max);
    assert!(dg <= 2e-5 && dm <= 2e-5, "dg={dg} dm={dm}");
    assert!((cpu.rgb_value - gpu.rgb_value).abs() <= 2e-5);
}

#[test]
fn gpu_preflight_rejects_zero_budget_and_nan_before_pyramid() {
    let Some(mut ctx) = open_gpu() else { return };
    let render = vec![[0.2f32, 0.4, 0.6]; 16];
    let target = vec![[0.3f32, 0.5, 0.7]; 16];
    let w = resolve_native_default_loss_weights(&TrainConfig {
        num_loss_scales: 3,
        loss_scale_min_pixels: 0,
        ..Default::default()
    })
    .unwrap();
    let before = ctx.resource_accounting();
    let err = native_default_loss_gpu(
        &mut ctx,
        4,
        4,
        &render,
        &target,
        None,
        w,
        512 << 20,
        0,
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    let after = ctx.resource_accounting();
    assert_eq!(
        after.current_bytes, before.current_bytes,
        "zero GPU budget must not leave pyramid allocations"
    );
    assert_eq!(
        after.peak_bytes, before.peak_bytes,
        "preflight reject must not grow GPU peak; before={before:?} after={after:?}"
    );
    assert_eq!(ctx.pending_resource_counts().buffers, 0);

    let mut nan_render = render.clone();
    nan_render[0][0] = f32::NAN;
    let before = ctx.resource_accounting();
    let err = native_default_loss_gpu(
        &mut ctx,
        4,
        4,
        &nan_render,
        &target,
        None,
        w,
        512 << 20,
        512 << 20,
        &CancelToken::new(),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    let after = ctx.resource_accounting();
    assert_eq!(after.current_bytes, before.current_bytes);
    assert_eq!(
        after.peak_bytes, before.peak_bytes,
        "NaN reject must not grow GPU peak; before={before:?} after={after:?}"
    );
    assert_eq!(ctx.pending_resource_counts().buffers, 0);
}

#[test]
fn gpu_new_pass_submit_oom_timeout_settle_and_retry() {
    use spirula_gpu::ScopeErrorInject;
    let Some(mut ctx) = open_gpu() else { return };
    let render = vec![[0.2f32, 0.4, 0.6]; 16];
    let target = vec![[0.3f32, 0.5, 0.7]; 16];
    let w = resolve_native_default_loss_weights(&TrainConfig {
        num_loss_scales: 3,
        loss_scale_min_pixels: 0,
        ..Default::default()
    })
    .unwrap();
    for mode in ["submit", "oom", "timeout"] {
        match mode {
            "submit" => ctx.inject_next_submit_error(),
            "oom" => ctx.inject_next_scope_error(ScopeErrorInject::OutOfMemory {
                requested_bytes: Some(4096),
                current_bytes: Some(0),
                budget_bytes: Some(4095),
            }),
            _ => ctx.inject_next_wait_timeout(),
        }
        let err = native_default_loss_gpu(
            &mut ctx,
            4,
            4,
            &render,
            &target,
            None,
            w,
            512 << 20,
            512 << 20,
            &CancelToken::new(),
        );
        assert!(err.is_err(), "{mode}");
        if mode == "timeout" {
            ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
                .unwrap();
        }
        assert_eq!(ctx.pending_resource_counts().buffers, 0, "{mode} pending");
        let ok = native_default_loss_gpu(
            &mut ctx,
            4,
            4,
            &render,
            &target,
            None,
            w,
            512 << 20,
            512 << 20,
            &CancelToken::new(),
        )
        .unwrap_or_else(|e| panic!("{mode} retry: {e:?}"));
        assert!(ok.rgb_value.is_finite(), "{mode}");
        assert_eq!(ctx.resource_accounting().current_bytes, 0, "{mode} current");
    }
}

#[test]
fn wide_row_cancel_is_bounded() {
    use std::time::{Duration, Instant};
    // Wide enough that validate/downsample loops run after work starts.
    let width = 262_144u32;
    let height = 1u32;
    let n = (width * height) as usize;
    let render = vec![[0.1f32, 0.2, 0.3]; n];
    let target = vec![[0.4f32, 0.5, 0.6]; n];
    let cancel = CancelToken::new();
    let signal = cancel.clone();
    let started = Instant::now();
    let requester = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        signal.request(spirula_core::CancelReason::User);
        Instant::now()
    });
    let err = native_default_loss_cpu(
        width,
        height,
        &render,
        &target,
        None,
        l2_weights(2),
        512 << 20,
        512 << 20,
        &cancel,
    )
    .unwrap_err();
    let end = Instant::now();
    let canceled_at = requester.join().unwrap();
    assert_eq!(err.code(), ErrorCode::Canceled);
    let observe = end.saturating_duration_since(canceled_at);
    assert!(
        observe < Duration::from_millis(250),
        "in-flight cancel observe {observe:?}"
    );
    assert!(
        end.duration_since(started) < Duration::from_secs(2),
        "wide-row cancel total {:?}",
        end.duration_since(started)
    );
}

#[test]
fn wide_row_gpu_cancel_cleans_pending() {
    use std::time::{Duration, Instant};
    let Some(mut ctx) = open_gpu() else { return };
    let width = 65_536u32;
    let height = 1u32;
    let n = (width * height) as usize;
    let render = vec![[0.1f32, 0.2, 0.3]; n];
    let target = vec![[0.4f32, 0.5, 0.6]; n];
    let cancel = CancelToken::new();
    let signal = cancel.clone();
    let requester = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        signal.request(spirula_core::CancelReason::User);
        Instant::now()
    });
    let err = native_default_loss_gpu(
        &mut ctx,
        width,
        height,
        &render,
        &target,
        None,
        l2_weights(2),
        512 << 20,
        512 << 20,
        &cancel,
    )
    .unwrap_err();
    let _ = requester.join();
    assert_eq!(err.code(), ErrorCode::Canceled);
    assert_eq!(ctx.pending_resource_counts().buffers, 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn pressure_641x479_multiscale_cpu_gpu_releases() {
    let Some(mut ctx) = open_gpu() else { return };
    let width = 641u32;
    let height = 479u32;
    let n = (width * height) as usize;
    let mut render = Vec::with_capacity(n);
    let mut target = Vec::with_capacity(n);
    let mut mask = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i % width as usize) as f32 / width as f32;
        let y = (i / width as usize) as f32 / height as f32;
        render.push([0.2 + 0.3 * x, 0.1 + 0.4 * y, 0.5]);
        target.push([0.25 + 0.2 * x, 0.15 + 0.3 * y, 0.45]);
        mask.push(i % 7 != 0);
    }
    let w = resolve_native_default_loss_weights(&TrainConfig {
        num_loss_scales: 2, // API 3 levels
        loss_scale_min_pixels: 0,
        ..Default::default()
    })
    .unwrap();
    let cancel = CancelToken::new();
    let t0 = std::time::Instant::now();
    let cpu = native_default_loss_cpu(
        width,
        height,
        &render,
        &target,
        Some(&mask),
        w,
        512 << 20,
        512 << 20,
        &cancel,
    )
    .unwrap();
    let cpu_ms = t0.elapsed().as_millis();
    let t1 = std::time::Instant::now();
    let gpu = native_default_loss_gpu(
        &mut ctx,
        width,
        height,
        &render,
        &target,
        Some(&mask),
        w,
        512 << 20,
        512 << 20,
        &cancel,
    )
    .unwrap();
    let gpu_ms = t1.elapsed().as_millis();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let dg = cpu
        .gradients
        .iter()
        .zip(&gpu.gradients)
        .flat_map(|(a, b)| a.rgb.iter().zip(b.rgb).map(|(x, y)| (x - y).abs()))
        .fold(0.0f64, f64::max);
    assert!(dg <= 2e-5, "pressure dg={dg}");
    eprintln!(
        "641x479 levels=3 cpu_ms={cpu_ms} gpu_ms={gpu_ms} peak={} (debug timing, not wall-time gate)",
        ctx.resource_accounting().peak_bytes
    );
}

struct DecodedCase {
    width: u32,
    height: u32,
    levels: i32,
    render: Vec<[f32; 3]>,
    target: Vec<[f32; 3]>,
    mask: Vec<bool>,
    gradient: Vec<f32>,
    map: Vec<f32>,
    rgb_loss: f64,
}

fn decode_case(case: &Value) -> DecodedCase {
    let w = case["width"].as_u64().unwrap() as u32;
    let h = case["height"].as_u64().unwrap() as u32;
    let levels = case["levels"].as_i64().unwrap() as i32;
    let n = (w * h) as usize;
    let render_bits = case["render"].as_array().unwrap();
    let target_bits = case["target"].as_array().unwrap();
    let grad_bits = case["gradient"].as_array().unwrap();
    let map_bits = case["map"].as_array().unwrap();
    assert_eq!(render_bits.len(), n * 3, "{} render len", case["name"]);
    assert_eq!(target_bits.len(), n * 3, "{} target len", case["name"]);
    assert_eq!(grad_bits.len(), n * 3, "{} grad len", case["name"]);
    assert_eq!(map_bits.len(), n, "{} map len", case["name"]);
    let render: Vec<[f32; 3]> = render_bits
        .chunks(3)
        .map(|c| [bits_f32(&c[0]), bits_f32(&c[1]), bits_f32(&c[2])])
        .collect();
    let target: Vec<[f32; 3]> = target_bits
        .chunks(3)
        .map(|c| [bits_f32(&c[0]), bits_f32(&c[1]), bits_f32(&c[2])])
        .collect();
    let mask_bits: Vec<bool> = case["mask"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() != 0)
        .collect();
    if !mask_bits.is_empty() {
        assert_eq!(mask_bits.len(), n, "{} mask len", case["name"]);
    }
    DecodedCase {
        width: w,
        height: h,
        levels,
        render,
        target,
        mask: mask_bits,
        gradient: grad_bits.iter().map(bits_f32).collect(),
        map: map_bits.iter().map(bits_f32).collect(),
        rgb_loss: bits_f32(&case["rgb_loss"].as_array().unwrap()[0]) as f64,
    }
}

fn oracle_grad_nonfinite(ng: &[f32]) -> bool {
    ng.iter().any(|x| !x.is_finite())
}

fn max_abs_diff_grad(out: &spirula_train::NativeDefaultLossOutput, ng: &[f32]) -> f64 {
    assert_eq!(out.gradients.len() * 3, ng.len(), "grad shape");
    let mut max = 0.0f64;
    for (g, bits) in out.gradients.iter().zip(ng.chunks(3)) {
        for (a, b) in g.rgb.iter().zip(bits) {
            assert!(a.is_finite() && b.is_finite(), "pair must be finite");
            max = max.max((*a - f64::from(*b)).abs());
        }
    }
    max
}

fn max_abs_diff_map(out: &spirula_train::NativeDefaultLossOutput, nm: &[f32]) -> f64 {
    assert_eq!(out.loss_map.len(), nm.len(), "map shape");
    let mut max = 0.0f64;
    for (a, b) in out.loss_map.iter().zip(nm) {
        assert!(a.is_finite() && b.is_finite(), "map pair must be finite");
        max = max.max((*a as f64 - f64::from(*b)).abs());
    }
    max
}

#[test]
fn checked_in_default_and_allmask_fixtures_parity() {
    // Uses only fixtures/; never /private/tmp manager paths.
    let default_raw = include_str!("../../../fixtures/train-optim/native-multiscale-default.json");
    let allmask_raw = include_str!("../../../fixtures/train-optim/native-multiscale-allmask.json");
    let default: Value = serde_json::from_str(default_raw).unwrap();
    let allmask: Value = serde_json::from_str(allmask_raw).unwrap();
    assert_eq!(default["case_count"].as_u64().unwrap(), 128);
    assert_eq!(allmask["case_count"].as_u64().unwrap(), 32);
    let cases: Vec<&Value> = default["cases"]
        .as_array()
        .unwrap()
        .iter()
        .chain(allmask["cases"].as_array().unwrap())
        .collect();
    assert_eq!(cases.len(), 160, "exact fixture case count");

    let mut accepted = 0usize;
    let mut rejected = 0usize;
    let mut skipped_large = 0usize;
    let cancel = CancelToken::new();
    let Some(mut ctx) = open_gpu() else {
        panic!("SPIRULA_REQUIRE_RENDER_GPU fixture GPU parity requires a live device");
    };
    for case in &cases {
        let c = decode_case(case);
        // Current fixtures are all <=64x48; report any future larger cases.
        if c.width * c.height > 64 * 48 {
            skipped_large += 1;
            eprintln!(
                "skip large fixture case {} {}x{}",
                case["name"], c.width, c.height
            );
            continue;
        }
        let mask = if c.mask.is_empty() {
            None
        } else {
            Some(c.mask.as_slice())
        };
        let weights = resolve_native_default_loss_weights(&TrainConfig {
            num_loss_scales: c.levels - 1,
            loss_scale_min_pixels: 0,
            ..Default::default()
        })
        .unwrap();
        let expect_reject = oracle_grad_nonfinite(&c.gradient);
        let cpu = native_default_loss_cpu(
            c.width,
            c.height,
            &c.render,
            &c.target,
            mask,
            weights,
            512 << 20,
            512 << 20,
            &cancel,
        );
        let gpu = native_default_loss_gpu(
            &mut ctx,
            c.width,
            c.height,
            &c.render,
            &c.target,
            mask,
            weights,
            512 << 20,
            512 << 20,
            &cancel,
        );
        if expect_reject {
            let cpu_err = cpu.expect_err("cpu should reject nonfinite oracle");
            let gpu_err = gpu.expect_err("gpu should reject nonfinite oracle");
            assert_eq!(
                cpu_err.code(),
                ErrorCode::ValueOutOfRange,
                "{} cpu {:?}",
                case["name"],
                cpu_err
            );
            assert_eq!(
                gpu_err.code(),
                ErrorCode::ValueOutOfRange,
                "{} gpu {:?}",
                case["name"],
                gpu_err
            );
            rejected += 1;
            continue;
        }
        let cpu = cpu.unwrap_or_else(|e| panic!("{} cpu: {e:?}", case["name"]));
        let gpu = gpu.unwrap_or_else(|e| panic!("{} gpu: {e:?}", case["name"]));
        assert!(cpu.rgb_value.is_finite() && gpu.rgb_value.is_finite());
        let dg_c = max_abs_diff_grad(&cpu, &c.gradient);
        let dm_c = max_abs_diff_map(&cpu, &c.map);
        let dr_c = (cpu.rgb_value - c.rgb_loss).abs();
        let dg_g = max_abs_diff_grad(&gpu, &c.gradient);
        let dm_g = max_abs_diff_map(&gpu, &c.map);
        let dr_g = (gpu.rgb_value - c.rgb_loss).abs();
        assert!(
            dg_c <= 2e-5 && dm_c <= 2e-5 && dr_c <= 2e-5,
            "{} cpu dg={dg_c} dm={dm_c} dr={dr_c}",
            case["name"]
        );
        assert!(
            dg_g <= 2e-5 && dm_g <= 2e-5 && dr_g <= 2e-5,
            "{} gpu dg={dg_g} dm={dm_g} dr={dr_g}",
            case["name"]
        );
        accepted += 1;
    }
    assert_eq!(
        skipped_large, 0,
        "unexpected large fixture skips={skipped_large}"
    );
    assert_eq!(accepted, 143, "finite accepted={accepted}");
    assert_eq!(rejected, 17, "native-nonfinite rejected={rejected}");
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!("fixture parity accepted={accepted} rejected={rejected} (CPU+GPU)");
}
