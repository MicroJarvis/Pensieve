//! Live original LossFull Max/Sum/Avg oracle (24 cases × CPU + actual GPU).
//!
//! Adapted from the manager harness at
//! `/private/tmp/spirula-native-batch-score-audit/src/bin/oracle.rs`: real
//! forward/loss/raster_score/backward/update against pinned capture, folding
//! with production DeviceF32 helpers (not captured-tensor-only math).
//! Not a conditioning/refinement or full-training acceptance gate.
use nalgebra::{Matrix3, Vector3};
use serde_json::Value;
use spirula_core::{
    CameraPose, CancelToken, OpenCvDistortion, PinholeCamera, ReferenceModelTensors, TrainConfig,
};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_render::{
    CpuRasterScore, DensifyAccumMode, NativeModelGradients, NativeRenderOptions,
    NativeRenderRequest, NativeRenderer, RenderThresholds,
};
use spirula_train::*;

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|v| f32::from_bits(v.as_u64().unwrap() as u32))
        .collect()
}

fn triples(v: &Value) -> Vec<Vector3<f32>> {
    floats(v)
        .as_chunks::<3>()
        .0
        .iter()
        .map(|v| Vector3::from_row_slice(v))
        .collect()
}

fn seed(v: &Value, layout: SeedLayout) -> SeedInitialization {
    SeedInitialization {
        layout,
        means: triples(&v["means"]),
        quats_wxyz: floats(&v["quats_wxyz"]).as_chunks::<4>().0.to_vec(),
        scales_log: triples(&v["scales_log"]),
        opacities_logit: floats(&v["opacities_logit"]),
        features_dc: triples(&v["features_dc"]),
        features_sh: floats(&v["features_sh"]),
        rng_draws: 0,
    }
}

fn rows(t: ReferenceModelTensors<'_>) -> Vec<f32> {
    let k = t.features_sh.len() / t.means.len();
    (0..t.means.len())
        .flat_map(|i| {
            t.means[i]
                .iter()
                .chain(&t.quats_wxyz[i])
                .chain(t.scales_log[i].iter())
                .chain(std::iter::once(&t.opacities_logit[i]))
                .chain(t.features_dc[i].iter())
                .chain(&t.features_sh[i * k..(i + 1) * k])
                .copied()
        })
        .collect()
}

fn gradient_rows(g: &NativeModelGradients) -> Vec<f32> {
    rows(ReferenceModelTensors {
        means: &g.means,
        quats_wxyz: &g.quats_wxyz,
        scales_log: &g.scales_log,
        opacities_logit: &g.opacities_logit,
        features_dc: &g.features_dc,
        features_sh: &g.features_sh,
    })
}

fn expected_rows(v: &Value, layout: SeedLayout) -> Vec<f32> {
    let s = seed(v, layout);
    rows(ReferenceModelTensors {
        means: &s.means,
        quats_wxyz: &s.quats_wxyz,
        scales_log: &s.scales_log,
        opacities_logit: &s.opacities_logit,
        features_dc: &s.features_dc,
        features_sh: &s.features_sh,
    })
}

fn gate(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len());
    let mut worst = 0f32;
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        let e = (a - b).abs();
        worst = worst.max(e);
        assert!(
            a.is_finite() && e <= 2e-5 + 3e-5 * b.abs(),
            "{label}[{i}] {a} vs {b}; error={e}"
        );
    }
    eprintln!("{label} maxabs={worst}");
}

fn settings(scale: f32) -> NativeFp32UpdateConfig {
    NativeFp32UpdateConfig {
        scalar_step: 1,
        scale_agnostic: false,
        color_trust: false,
        linear: false,
        per_splat_steps: true,
        plain_color_extent: spirula_train::NativePlainColorExtent::ActiveRows,
        zero_grad: true,
        reg_rendered_only: false,
        lr_means: 0.00016,
        lr_quats: 0.001,
        lr_scales: 0.005,
        lr_opacities: 0.05,
        lr_dc: 0.0025,
        lr_sh: 0.000125,
        lr_sb: 0.,
        grad_scale: scale,
        eps_tr: 1e-6,
        max_gauss_ratio: 0.,
        scale_reg: 0.,
        mcmc_opacity_reg: 0.,
        mcmc_scale_reg: 0.,
        erank_reg: 0.,
        erank_s3: 0.,
        quat_norm_reg: 0.,
        dc_reg: 0.,
        sh_reg: 0.,
        max_screen_size: 0.,
        screen_penalty: 0.,
    }
}

fn mode_from_case(case: &Value) -> DensifyAccumMode {
    match case["mode"].as_u64().unwrap() {
        1 => DensifyAccumMode::Max,
        2 => DensifyAccumMode::Sum,
        _ => DensifyAccumMode::Avg,
    }
}

fn flatten_f32_bits(value: &Value, output: &mut Vec<f32>) {
    match value {
        Value::Array(values) => {
            for value in values {
                flatten_f32_bits(value, output);
            }
        }
        Value::Object(values) => {
            for value in values.values() {
                flatten_f32_bits(value, output);
            }
        }
        Value::Number(value) => output.push(f32::from_bits(value.as_u64().unwrap() as u32)),
        _ => panic!("unexpected tensor fixture value {value}"),
    }
}

fn compare_f32_fixture_tensors(left: &Value, right: &Value, label: &str) {
    let mut left_values = Vec::new();
    let mut right_values = Vec::new();
    flatten_f32_bits(left, &mut left_values);
    flatten_f32_bits(right, &mut right_values);
    assert_eq!(left_values.len(), right_values.len(), "{label} length");
    for (i, (&left, &right)) in left_values.iter().zip(&right_values).enumerate() {
        let tolerance = 2e-5 + 3e-5 * right.abs();
        assert!(
            left.is_finite() && right.is_finite() && (left - right).abs() <= tolerance,
            "{label}[{i}] {left} vs {right}; tol={tolerance}"
        );
    }
}

#[test]
fn enabling_raw_scores_preserves_the_existing_split_batch_update_golden() {
    let scored: Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-batch-score.json"
    ))
    .unwrap();
    let score_none: Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-split-batch.json"
    ))
    .unwrap();
    let mut compared = 0;
    for candidate in scored["capture"]["cases"].as_array().unwrap() {
        let batch = candidate["batch"].as_u64().unwrap();
        if batch <= 1 || candidate["start"].as_u64() != Some(0) {
            continue;
        }
        let heterogeneous = candidate["heterogeneous"].as_u64().unwrap();
        let baseline = score_none["capture"]["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| {
                v["batch"].as_u64() == Some(batch)
                    && v["heterogeneous"].as_u64() == Some(heterogeneous)
            })
            .expect("matching score-none split-batch golden");
        for key in [
            "gradient",
            "radii",
            "output",
            "m1",
            "m2",
            "steps",
            "visits",
            "gradient_after",
        ] {
            compare_f32_fixture_tensors(
                &candidate[key],
                &baseline[key],
                &format!("B{batch} {key}"),
            );
        }
        assert_eq!(candidate["grad_scale_bits"], baseline["grad_scale_bits"]);
        assert_eq!(candidate["zero_grad"], baseline["zero_grad"]);
        compared += 1;
    }
    assert_eq!(
        compared, 9,
        "B2, B3 and heterogeneous operator baselines per mode"
    );
}

fn run(gpu: bool) {
    let token = CancelToken::new();
    let f: Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-batch-score.json"
    ))
    .unwrap();
    for (key, bytes) in [
        (
            "observer_sha256",
            include_bytes!("../../../tools/native-batch-score-golden/main.cpp").as_slice(),
        ),
        (
            "build_script_sha256",
            include_bytes!("../../../tools/native-batch-score-golden/build.py").as_slice(),
        ),
    ] {
        use sha2::{Digest, Sha256};
        assert_eq!(f["provenance"][key], format!("{:x}", Sha256::digest(bytes)));
    }
    assert_eq!(
        f["provenance"]["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    let cases = f["capture"]["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 24);
    let mut ctx = if gpu {
        match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => Some(ctx),
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "GPU required {e:?}"
                );
                return;
            }
        }
    } else {
        None
    };
    let mut raw_worst = 0.0_f32;
    let mut avg_counterexamples = 0usize;
    for (c, case) in cases.iter().enumerate() {
        let config = TrainConfig {
            cap_max: 3,
            min_init_fraction: 0.,
            preallocate_splat_tensors: true,
            sh_degree: 1,
            sb_lobes: 0,
            splat_color_is_linear: Some(false),
            ..Default::default()
        };
        let layout = SeedLayout::for_points(3, &config).unwrap();
        let mut model = ReferenceSplatModel::try_from_seed(
            seed(&case["input"], layout),
            &config,
            u64::MAX,
            &token,
        )
        .unwrap();
        let mut accum: Option<NativeSplitBatchGradients> = None;
        let mode = mode_from_case(case);
        let mut num = vec![0.0_f32; 3];
        let mut den = vec![0.0_f32; 3];
        let mut avg_of_avgs = [0.0_f32; 3];
        let frames = case["frames"].as_array().unwrap();
        let scratch = 3u64 * if mode == DensifyAccumMode::Avg { 8 } else { 4 };
        for frame in frames {
            let w = frame["width"].as_u64().unwrap() as u32;
            let h = frame["height"].as_u64().unwrap() as u32;
            let intr = floats(&frame["intrinsics"]);
            let vm = floats(&frame["viewmat"]);
            // Native engine takes OpenCV world-to-camera; Rust camera stores GL c2w.
            let pose = CameraPose::try_new(
                Matrix3::identity(),
                Vector3::new(-f64::from(vm[3]), f64::from(vm[7]), 0.),
            )
            .unwrap();
            let camera = PinholeCamera::try_new(
                w,
                h,
                intr[0] as f64,
                intr[1] as f64,
                intr[2] as f64,
                intr[3] as f64,
                OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
                pose,
            )
            .unwrap();
            let request = NativeRenderRequest::try_new(
                camera,
                model.tensors(),
                3,
                layout.color_basis.activate_sh(1),
                layout.splat_color_space,
                RenderThresholds {
                    alpha_cutoff: 1. / 255.,
                    ..Default::default()
                },
                &token,
            )
            .unwrap();
            let options = NativeRenderOptions::default();
            let forward = if let Some(ctx) = ctx.as_mut() {
                NativeRenderer::forward_gpu(ctx, &request, options, &token)
            } else {
                NativeRenderer::forward_cpu(&request, options, &token)
            }
            .unwrap();
            let rgb: Vec<[f32; 3]> = forward
                .image()
                .pixels
                .iter()
                .map(|p| p.rgb.map(|x| x as f32))
                .collect();
            let target: Vec<[f32; 3]> = frame["rgb"]
                .as_array()
                .unwrap()
                .chunks(3)
                .map(|v| std::array::from_fn(|i| v[i].as_u64().unwrap() as f32 / 255.))
                .collect();
            let input = NativeRgbLossInput {
                width: w,
                height: h,
                render: &rgb,
                target: &target,
                mask: None,
                saturation_threshold: 0.,
                weights: NativeRgbLossWeights {
                    rgb_l1: 0.,
                    rgb_l2: 1.,
                    y_l1: 0.,
                    y_l2: 0.,
                    u_l2: 0.,
                    v_l2: 0.,
                },
            };
            let loss = if let Some(ctx) = ctx.as_mut() {
                native_rgb_loss_gpu(ctx, input, Default::default(), &token)
            } else {
                native_rgb_loss_cpu(input, Default::default(), &token)
            }
            .unwrap();
            let score = if let Some(ctx) = ctx.as_mut() {
                NativeRenderer::raster_score_gpu(
                    ctx,
                    &request,
                    &forward,
                    &loss.loss_map,
                    mode,
                    spirula_render::ScoreMapIdentity::PublishedRaw,
                    options,
                    &token,
                )
            } else {
                NativeRenderer::raster_score_cpu(
                    &request,
                    &forward,
                    &loss.loss_map,
                    mode,
                    spirula_render::ScoreMapIdentity::PublishedRaw,
                    options,
                    &token,
                )
            }
            .unwrap();
            CpuRasterScore::accumulate_device_f32_frame(
                &mut num, &mut den, &score, &token, scratch,
            )
            .unwrap();
            if mode == DensifyAccumMode::Avg {
                for (i, avg) in avg_of_avgs.iter_mut().enumerate() {
                    let q = if score.avg_den[i] > 0.0 {
                        (score.avg_num[i] as f32) / (score.avg_den[i] as f32)
                    } else {
                        0.0
                    };
                    *avg += q;
                }
            }
            let gradients = if let Some(ctx) = ctx.as_mut() {
                NativeRenderer::backward_gpu(
                    ctx,
                    &request,
                    &forward,
                    &loss.gradients,
                    options,
                    &token,
                )
            } else {
                NativeRenderer::backward_cpu(&request, &forward, &loss.gradients, options, &token)
            }
            .unwrap();
            let radii = forward.normalized_radii().collect();
            if let Some(accum) = &mut accum {
                accum
                    .accumulate(gradients, radii, loss.value, &token)
                    .unwrap();
            } else {
                accum = Some(
                    NativeSplitBatchGradients::from_frame(gradients, radii, loss.value, &token)
                        .unwrap(),
                );
            }
        }
        // Capture stores Max/Sum reduced scores or Avg planar [num|den].
        let raw: Vec<f32> = if mode == DensifyAccumMode::Avg {
            num.iter().chain(den.iter()).copied().collect()
        } else {
            num.clone()
        };
        let expected = floats(&case["accum_weight_raw"]);
        let maxabs = raw
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            maxabs <= 2e-5,
            "raw gpu={gpu} case{c} mode={mode:?} maxabs={maxabs} actual={raw:?} expected={expected:?}"
        );
        raw_worst = raw_worst.max(maxabs);
        eprintln!("raw gpu={gpu} case{c} mode={mode:?} maxabs={maxabs}");
        if mode == DensifyAccumMode::Avg && frames.len() > 1 {
            let mut finalized = num.clone();
            CpuRasterScore::finalize_avg_f32(&mut finalized, &den, &token, 12).unwrap();
            for i in 0..3 {
                avg_of_avgs[i] /= frames.len() as f32;
                if (finalized[i] - avg_of_avgs[i]).abs() > 1e-5 {
                    avg_counterexamples += 1;
                }
            }
        }
        let batch = accum.unwrap();
        assert_eq!(batch.view_count() as u64, case["batch"].as_u64().unwrap());
        assert_eq!(
            batch.grad_scale().to_bits(),
            floats(&case["grad_scale_bits"])[0].to_bits()
        );
        gate(
            &gradient_rows(batch.gradients()),
            &expected_rows(&case["gradient"], layout),
            &format!("case{c} gradient"),
        );
        gate(
            batch.radii(),
            &floats(&case["radii"]),
            &format!("case{c} radii"),
        );
        assert!(batch.mean_loss().is_finite());
        // Original EngineLoss returns asynchronous prior-readout diagnostics,
        // not this batch's current objective. Preserve its capture separately.
        let mut cfg = settings(batch.grad_scale());
        cfg.zero_grad = case["zero_grad"] == 1;
        let (mut grad, radii) = batch.into_parts();
        let mut life = NativeFp32StepLifecycle::fresh(&model, u64::MAX, &token).unwrap();
        if let Some(ctx) = ctx.as_mut() {
            life.update_gpu(
                ctx,
                &mut model,
                &mut grad,
                &radii,
                cfg,
                Default::default(),
                &token,
            )
            .unwrap();
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        } else {
            life.update_cpu(
                &mut model,
                &mut grad,
                &radii,
                cfg,
                Default::default(),
                &token,
                None,
            )
            .unwrap();
        }
        gate(
            &rows(model.tensors()),
            &expected_rows(&case["output"], layout),
            &format!("case{c} parameters"),
        );
        gate(
            life.optimizer().first(),
            &expected_rows(&case["m1"], layout),
            &format!("case{c} m1"),
        );
        gate(
            life.optimizer().second(),
            &expected_rows(&case["m2"], layout),
            &format!("case{c} m2"),
        );
        assert_eq!(
            life.optimizer().visits(),
            case["visits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect::<Vec<_>>()
        );
        gate(
            &gradient_rows(&grad),
            &expected_rows(&case["gradient_after"], layout),
            &format!("case{c} cleared gradients"),
        );
        assert_eq!(life.steps(), &[1, 1, 1]);
        assert_eq!(life.logical_step(), 1);
    }
    eprintln!("live raw-lane worst gpu={gpu} maxabs={raw_worst}");
    assert!(
        avg_counterexamples > 0,
        "expected live Avg-of-averages counterexamples (incl. culled/asymmetric coverage)"
    );
}

#[test]
fn cpu_original_batch_score_live_pipeline_and_device_f32_fold() {
    run(false);
}

#[test]
fn gpu_original_batch_score_live_pipeline_and_device_f32_fold() {
    run(true);
}
