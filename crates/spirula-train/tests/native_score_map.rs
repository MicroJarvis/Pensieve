//! Restricted raw densify/score-map slice: plain+BT, dual-map one-pass,
//! GPU WGSL consumption, owner publish transaction.
use serde_json::Value;
use spirula_core::{CancelToken, ErrorCode, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_train::{
    K_SSIM_BLUR_TOLERANCE, NativeDefaultLossWeights, NativeDensifyLossMapMode,
    NativeRgbLossWeights, NativeSsimBudget, NativeSsimInput, SsimLossMapMode,
    native_default_loss_cpu, native_default_loss_gpu, native_ssim_cpu, native_ssim_gpu,
    resolve_native_default_loss_weights, resolve_raw_score_map,
};

fn open_gpu() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "GPU required: {e:?}"
            );
            None
        }
    }
}

fn bits_f32(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| f32::from_bits(x.as_u64().unwrap() as u32))
        .collect()
}

fn rgb_triples(bits: &[f32]) -> Vec<[f32; 3]> {
    bits.as_chunks::<3>().0.to_vec()
}

#[test]
fn bt_lambda0_blur_differs_from_plain_on_structure_map() {
    let w = 17u32;
    let h = 13u32;
    let n = (w * h) as usize;
    let mut render = vec![[0.1f32, 0.2, 0.3]; n];
    let mut target = vec![[0.4f32, 0.5, 0.6]; n];
    for i in 0..n {
        render[i] = [
            0.1 + 0.017 * (i % 7) as f32,
            0.3 + 0.013 * (i % 5) as f32,
            0.6 - 0.011 * (i % 3) as f32,
        ];
        target[i] = [
            0.25 + 0.007 * (i % 3) as f32,
            0.18 + 0.009 * (i % 7) as f32,
            0.4 + 0.021 * (i % 5) as f32,
        ];
    }
    let cancel = CancelToken::new();
    let plain = native_ssim_cpu(
        NativeSsimInput {
            width: w,
            height: h,
            render: &render,
            target: &target,
            mask: None,
            loss_weight: 0.0,
            map_weight: 1.0,
            saturation_threshold: -1.0,
            blur_tolerance: 0.0,
            map_mode: SsimLossMapMode::Str,
        },
        NativeSsimBudget::default(),
        &cancel,
    )
    .unwrap();
    let bt = native_ssim_cpu(
        NativeSsimInput {
            width: w,
            height: h,
            render: &render,
            target: &target,
            mask: None,
            loss_weight: 0.0,
            map_weight: 1.0,
            saturation_threshold: -1.0,
            blur_tolerance: K_SSIM_BLUR_TOLERANCE,
            map_mode: SsimLossMapMode::Str,
        },
        NativeSsimBudget::default(),
        &cancel,
    )
    .unwrap();
    let mut max_d = 0.0f32;
    for (a, b) in plain.loss_map.iter().zip(&bt.loss_map) {
        max_d = max_d.max((a - b).abs());
    }
    assert!(
        max_d > 0.2,
        "BT λ=0 structure map must differ from plain (got max|Δ|={max_d})"
    );
    let cfg = TrainConfig {
        ssim_lambda: 0.0,
        perceptual_loss: "ssim_blur_tolerant".into(),
        densify_loss_map_mode: "ssim_structure".into(),
        ..Default::default()
    };
    let wts = resolve_native_default_loss_weights(&cfg).unwrap();
    assert!((wts.blur_tolerance - K_SSIM_BLUR_TOLERANCE).abs() < 1e-6);
}

#[test]
fn plain_separable_moment_order_matches_native_capture() {
    // Probe tensors from fused_ssim.slang:243-304; flat 121 exceeds 2e-5,
    // pair-separable stays inside the fixed gate (no FMA, no fitted coeffs).
    let raw = include_str!("../../../fixtures/train-optim/native-score-map-moment-order.json");
    let data: Value = serde_json::from_str(raw).unwrap();
    assert_eq!(data["schema"], "spirula-native-score-map-moment-order-v1");
    let cancel = CancelToken::new();
    for case in data["cases"].as_array().unwrap() {
        let mode_n = case["mode"].as_u64().unwrap();
        let mode = match mode_n {
            2 => SsimLossMapMode::Full,
            3 => SsimLossMapMode::Cs,
            4 => SsimLossMapMode::Str,
            _ => panic!("unexpected probe mode {mode_n}"),
        };
        let render = rgb_triples(&bits_f32(&case["render"]));
        let target = rgb_triples(&bits_f32(&case["target"]));
        let expect = bits_f32(&case["map"]);
        let input = NativeSsimInput {
            width: 17,
            height: 13,
            render: &render,
            target: &target,
            mask: None,
            loss_weight: 0.0,
            map_weight: 1.0,
            saturation_threshold: -1.0,
            blur_tolerance: 0.0,
            map_mode: mode,
        };
        let cpu = native_ssim_cpu(input, Default::default(), &cancel).unwrap();
        let mut max_m = 0.0f32;
        for (a, b) in cpu.loss_map.iter().zip(&expect) {
            max_m = max_m.max((a - b).abs());
        }
        // Independent probe is CPU f32 pair-separable (slang:243-304). Flat 121
        // exceeds 2e-5; explicit source-order contractions preserve the fixed gate.
        assert!(
            max_m <= 2e-5,
            "mode {mode_n} CPU map max err {max_m} (pair-separable required)"
        );
    }
}

#[test]
fn fixture_score_map_cpu_gpu_parity_and_grad_invariance() {
    let raw = include_str!("../../../fixtures/train-optim/native-score-map.json");
    let data: Value = serde_json::from_str(raw).unwrap();
    assert_eq!(data["case_count"].as_u64().unwrap(), 304);
    assert_eq!(data["schema"], "spirula-native-score-map-v1");
    let mut ctx = open_gpu().expect("score-map fixture requires live GPU");
    let cancel = CancelToken::new();
    let mut checked = 0u32;
    for case in data["cases"].as_array().unwrap().iter() {
        let w = case["width"].as_u64().unwrap() as u32;
        let h = case["height"].as_u64().unwrap() as u32;
        let levels = case["levels"].as_i64().unwrap() as i32;
        let perc = case["perceptual_loss"].as_i64().unwrap();
        let densify = case["densify_loss_map_mode"].as_i64().unwrap();
        let w_ssim = bits_f32(&case["w_ssim"])[0];
        let render = rgb_triples(&bits_f32(&case["render"]));
        let target = rgb_triples(&bits_f32(&case["target"]));
        let mask_arr = case["mask"].as_array().unwrap();
        let mask: Option<Vec<bool>> = if mask_arr.is_empty() {
            None
        } else {
            Some(mask_arr.iter().map(|v| v.as_u64().unwrap() != 0).collect())
        };
        let oracle_grad = bits_f32(&case["gradient"]);
        let oracle_map = bits_f32(&case["map"]);

        // Fixture composition fixes rgb_l1=0.8 even when train λ=0 (map-only).
        let densify_s = match densify {
            0 => "none",
            1 => "loss_full",
            2 => "ssim_full",
            3 => "ssim_cs",
            4 => "ssim_structure",
            _ => panic!("bad densify {densify}"),
        };
        let perc_s = if perc == 0 {
            "ssim"
        } else {
            "ssim_blur_tolerant"
        };
        let cfg = TrainConfig {
            num_loss_scales: levels - 1,
            loss_scale_min_pixels: 0,
            ssim_lambda: w_ssim,
            loss_saturation_threshold: bits_f32(&case["saturation"])[0],
            l1_weight: 1.0,
            perceptual_loss: perc_s.into(),
            densify_loss_map_mode: densify_s.into(),
            ..Default::default()
        };
        let raw_score = resolve_raw_score_map(&cfg).unwrap();
        let weights = NativeDefaultLossWeights {
            rgb: NativeRgbLossWeights {
                rgb_l1: 0.8,
                rgb_l2: 0.0,
                y_l1: 0.0,
                y_l2: 0.0,
                u_l2: 0.0,
                v_l2: 0.0,
            },
            ssim_lambda: w_ssim,
            saturation_threshold: bits_f32(&case["saturation"])[0],
            blur_tolerance: if perc == 0 {
                0.0
            } else {
                K_SSIM_BLUR_TOLERANCE
            },
            num_loss_scales: levels,
            loss_scale_min_pixels: 0,
            perceptual_blur_tolerant: perc != 0,
            raw_score,
        };
        let cpu = native_default_loss_cpu(
            w,
            h,
            &render,
            &target,
            mask.as_deref(),
            weights,
            256 << 20,
            256 << 20,
            &cancel,
        );
        let gpu = native_default_loss_gpu(
            &mut ctx,
            w,
            h,
            &render,
            &target,
            mask.as_deref(),
            weights,
            256 << 20,
            256 << 20,
            &cancel,
        );
        let oracle_finite = oracle_grad.iter().all(|v| v.is_finite())
            && (oracle_map.is_empty() || oracle_map.iter().all(|v| v.is_finite()));
        if !oracle_finite {
            assert!(cpu.is_err() && gpu.is_err(), "{}", case["name"]);
            assert_eq!(cpu.unwrap_err().code(), ErrorCode::ValueOutOfRange);
            checked += 1;
            continue;
        }
        let cpu = cpu.unwrap();
        let gpu = gpu.unwrap();
        for out in [&cpu, &gpu] {
            let retained = (out.gradients.capacity()
                * std::mem::size_of::<spirula_render::PixelGradient>()
                + out.loss_map.capacity() * 4
                + out.raw_score_map.as_ref().map_or(0, |m| m.capacity() * 4))
                as u64
                + 512;
            assert_eq!(
                out.retained_host_bytes, retained,
                "{} retained capacity",
                case["name"]
            );
        }
        for (i, g) in gpu.gradients.iter().enumerate() {
            for c in 0..3 {
                assert!(
                    (g.rgb[c] - f64::from(oracle_grad[i * 3 + c])).abs() <= 2e-5,
                    "{} GPU gradient",
                    case["name"]
                );
            }
        }
        let mut max_g = 0.0f64;
        for (i, g) in cpu.gradients.iter().enumerate() {
            for c in 0..3 {
                let d = (g.rgb[c] - f64::from(oracle_grad[i * 3 + c])).abs();
                max_g = max_g.max(d);
            }
        }
        assert!(max_g <= 2e-5, "{} grad max err {max_g}", case["name"]);
        match densify {
            0 => {
                assert!(cpu.raw_score_map.is_none());
                assert!(gpu.raw_score_map.is_none());
            }
            _ => {
                let cr = cpu.raw_score_map.as_ref().unwrap();
                let gr = gpu.raw_score_map.as_ref().unwrap();
                assert_eq!(cr.len(), oracle_map.len());
                let mut max_m = 0.0f32;
                let mut max_cg = 0.0f32;
                for i in 0..cr.len() {
                    max_m = max_m.max((cr[i] - oracle_map[i]).abs());
                    max_cg = max_cg.max((cr[i] - gr[i]).abs());
                }
                assert!(max_m <= 2e-5, "{} raw map err {max_m}", case["name"]);
                assert!(
                    max_cg <= 2e-5,
                    "{} CPU/GPU raw map err {max_cg}",
                    case["name"]
                );
            }
        }
        if densify != 0 && w_ssim > 0.0 {
            let mut cfg2 = cfg.clone();
            cfg2.densify_loss_map_mode = "none".into();
            let mut w2 = weights;
            w2.raw_score = resolve_raw_score_map(&cfg2).unwrap();
            let other = native_default_loss_cpu(
                w,
                h,
                &render,
                &target,
                mask.as_deref(),
                w2,
                256 << 20,
                256 << 20,
                &cancel,
            )
            .unwrap();
            let mut max_inv = 0.0f64;
            for (a, b) in cpu.gradients.iter().zip(&other.gradients) {
                for c in 0..3 {
                    max_inv = max_inv.max((a.rgb[c] - b.rgb[c]).abs());
                }
            }
            assert!(
                max_inv <= 1e-12,
                "{} map-mode must not change train VJP (Δ={max_inv})",
                case["name"]
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 304, "every map mode must be checked");
}

#[test]
fn deliberately_zero_cs_mutant_fails_against_oracle() {
    let cancel = CancelToken::new();
    let render = [
        [0.2, 0.3, 0.4],
        [0.5, 0.1, 0.7],
        [0.9, 0.2, 0.1],
        [0.0, 0.4, 0.8],
    ];
    let target = [
        [0.1, 0.8, 0.2],
        [0.3, 0.3, 0.3],
        [0.6, 0.6, 0.0],
        [0.4, 0.1, 0.9],
    ];
    let full = native_ssim_cpu(
        NativeSsimInput {
            width: 2,
            height: 2,
            render: &render,
            target: &target,
            mask: None,
            loss_weight: 0.2,
            map_weight: 0.2,
            saturation_threshold: -1.0,
            blur_tolerance: 0.0,
            map_mode: SsimLossMapMode::Full,
        },
        Default::default(),
        &cancel,
    )
    .unwrap();
    let cs = native_ssim_cpu(
        NativeSsimInput {
            width: 2,
            height: 2,
            render: &render,
            target: &target,
            mask: None,
            loss_weight: 0.2,
            map_weight: 0.2,
            saturation_threshold: -1.0,
            blur_tolerance: 0.0,
            map_mode: SsimLossMapMode::Cs,
        },
        Default::default(),
        &cancel,
    )
    .unwrap();
    let mut max_d = 0.0f32;
    for (a, b) in full.loss_map.iter().zip(&cs.loss_map) {
        max_d = max_d.max((a - b).abs());
    }
    assert!(max_d > 1e-4, "CS map must differ from full");
    for (a, b) in full.gradients.iter().zip(&cs.gradients) {
        for c in 0..3 {
            assert!((a.rgb[c] - b.rgb[c]).abs() < 1e-12);
        }
    }
}

#[test]
fn auto_alias_and_world_blend_off() {
    let mut c = TrainConfig {
        densify_loss_map_mode: "auto".into(),
        ..Default::default()
    };
    let r = resolve_raw_score_map(&c).unwrap();
    assert_eq!(r.densify_mode, NativeDensifyLossMapMode::SsimContrastStruct);
    c.densify_score_blend_world_grad = 1.0;
    let r2 = resolve_raw_score_map(&c).unwrap();
    assert!(!r2.enabled);
}

#[test]
fn gpu_plain_and_bt_dual_map_readback() {
    let mut ctx = open_gpu().expect("GPU");
    let cancel = CancelToken::new();
    let render = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9],
        [0.2, 0.1, 0.0],
    ];
    let target = [
        [0.3, 0.1, 0.4],
        [0.5, 0.5, 0.5],
        [0.0, 0.2, 0.8],
        [0.9, 0.3, 0.1],
    ];
    for blur in [0.0, K_SSIM_BLUR_TOLERANCE] {
        let input = NativeSsimInput {
            width: 2,
            height: 2,
            render: &render,
            target: &target,
            mask: None,
            loss_weight: 0.2,
            map_weight: 0.2,
            saturation_threshold: -1.0,
            blur_tolerance: blur,
            map_mode: SsimLossMapMode::Cs,
        };
        let cpu = native_ssim_cpu(input, Default::default(), &cancel).unwrap();
        let gpu = native_ssim_gpu(&mut ctx, input, Default::default(), &cancel).unwrap();
        assert_eq!(cpu.full_lcs_map.len(), 4);
        assert_eq!(gpu.full_lcs_map.len(), 4);
        for i in 0..4 {
            assert!((cpu.loss_map[i] - gpu.loss_map[i]).abs() <= 2e-5);
            assert!((cpu.full_lcs_map[i] - gpu.full_lcs_map[i]).abs() <= 2e-5);
        }
        // CS selected map differs from full LCS on this pattern.
        let mut max_d = 0.0f32;
        for i in 0..4 {
            max_d = max_d.max((cpu.loss_map[i] - cpu.full_lcs_map[i]).abs());
        }
        assert!(max_d > 1e-6, "CS dual-map must diverge from full LCS");
    }
}

#[test]
fn whole_graph_rejects_known_remainders_before_gpu_allocation() {
    use spirula_gpu::{BufferDesc, BufferUsage, ResourceLabel};
    use spirula_train::{NativeRgbLossBounds, NativeSsimBounds};
    let Some(mut ctx) = open_gpu() else { return };
    for blur in [false, true] {
        for caller_gpu in [false, true] {
            let cfg = TrainConfig {
                perceptual_loss: if blur { "ssim_blur_tolerant" } else { "ssim" }.into(),
                ssim_lambda: 0.2,
                num_loss_scales: 0,
                loss_scale_min_pixels: 0,
                densify_loss_map_mode: "ssim_cs".into(),
                ..Default::default()
            };
            let weights = resolve_native_default_loss_weights(&cfg).unwrap();
            let bounds = NativeSsimBounds::for_shape_with_blur(13, 1, blur).unwrap();
            let rgb_bounds = NativeRgbLossBounds::for_shape(13, 1).unwrap();
            let ssim_peak = bounds.host_peak_bytes_with_external_gradients(13).unwrap();
            let host_peak = rgb_bounds
                .host_peak_bytes
                .max(rgb_bounds.retained_host_bytes + ssim_peak);
            let caller = if caller_gpu {
                Some(
                    ctx.create_buffer(BufferDesc {
                        label: ResourceLabel::parse("spirula:train:buffer:raw-score-caller")
                            .unwrap(),
                        size: 64,
                        usage: BufferUsage::STORAGE_COPY,
                    })
                    .unwrap(),
                )
            } else {
                None
            };
            let host = if caller_gpu { 512 << 20 } else { host_peak - 1 };
            let gpu = if caller_gpu {
                bounds.gpu_peak_bytes
            } else {
                512 << 20
            };
            let before = ctx.resource_accounting();
            let e = native_default_loss_gpu(
                &mut ctx,
                13,
                1,
                &[[0.1, 0.3, 0.7]; 13],
                &[[0.5, 0.2, 0.1]; 13],
                None,
                weights,
                host,
                gpu,
                &CancelToken::new(),
            )
            .unwrap_err();
            assert_eq!(e.code(), ErrorCode::AllocationFailed);
            let after = ctx.resource_accounting();
            assert_eq!(after.allocated_bytes, before.allocated_bytes);
            assert_eq!(after.peak_bytes, before.peak_bytes);
            assert_eq!(after.current_bytes, before.current_bytes);
            drop(caller);
        }
    }
}

#[test]
fn malformed_raw_score_identity_rejects_before_any_gpu_work() {
    let Some(mut ctx) = open_gpu() else { return };
    let cfg = TrainConfig {
        num_loss_scales: 0,
        loss_scale_min_pixels: 0,
        ..Default::default()
    };
    let good = resolve_native_default_loss_weights(&cfg).unwrap();
    for mutation in 0..4 {
        let mut bad = good;
        match mutation {
            0 => bad.raw_score.enabled = !bad.raw_score.enabled,
            1 => bad.raw_score.map_weight = f32::NAN,
            2 => bad.raw_score.ssim_mode = SsimLossMapMode::Str,
            _ => bad.perceptual_blur_tolerant = !bad.perceptual_blur_tolerant,
        }
        assert_ne!(good.fingerprint(), bad.fingerprint());
        let before = ctx.resource_accounting();
        let e = native_default_loss_gpu(
            &mut ctx,
            2,
            2,
            &[[0.1, 0.2, 0.3]; 4],
            &[[0.3, 0.1, 0.2]; 4],
            None,
            bad,
            512 << 20,
            512 << 20,
            &CancelToken::new(),
        )
        .unwrap_err();
        assert_eq!(e.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(
            ctx.resource_accounting().allocated_bytes,
            before.allocated_bytes
        );
    }
}
