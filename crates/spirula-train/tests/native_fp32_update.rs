use nalgebra::Vector3;
use serde_json::Value;
use spirula_core::{CancelToken, ReferenceModelTensors, TrainConfig};
use spirula_render::NativeModelGradients;
use spirula_train::{
    NativeFp32Optimizer, NativeFp32UpdateConfig, NativeUpdateBudget, ReferenceSplatModel,
    SeedInitialization, SeedLayout,
};

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| f32::from_bits(x.as_u64().unwrap() as u32))
        .collect()
}
fn vec3(v: &Value) -> Vec<Vector3<f32>> {
    floats(v)
        .as_chunks::<3>()
        .0
        .iter()
        .map(|x| Vector3::from_row_slice(x))
        .collect()
}
fn quats(v: &Value) -> Vec<[f32; 4]> {
    floats(v).as_chunks::<4>().0.to_vec()
}
fn tensors(seed: &SeedInitialization) -> ReferenceModelTensors<'_> {
    ReferenceModelTensors {
        means: &seed.means,
        quats_wxyz: &seed.quats_wxyz,
        scales_log: &seed.scales_log,
        opacities_logit: &seed.opacities_logit,
        features_dc: &seed.features_dc,
        features_sh: &seed.features_sh,
    }
}
fn seed(c: &Value, stage: &str, layout: SeedLayout) -> SeedInitialization {
    let v = &c[stage];
    SeedInitialization {
        layout,
        means: vec3(&v["means"]),
        quats_wxyz: quats(&v["quats_wxyz"]),
        scales_log: vec3(&v["scales_log"]),
        opacities_logit: floats(&v["opacities_logit"]),
        features_dc: vec3(&v["features_dc"]),
        features_sh: floats(&v["features_sh"]),
        rng_draws: 0,
    }
}
fn rows(t: ReferenceModelTensors<'_>) -> Vec<f32> {
    let cap = t.means.len();
    let k = t.features_sh.len() / cap;
    (0..cap)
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
fn gt(g: &NativeModelGradients) -> ReferenceModelTensors<'_> {
    ReferenceModelTensors {
        means: &g.means,
        quats_wxyz: &g.quats_wxyz,
        scales_log: &g.scales_log,
        opacities_logit: &g.opacities_logit,
        features_dc: &g.features_dc,
        features_sh: &g.features_sh,
    }
}
fn model(c: &Value) -> (ReferenceSplatModel, SeedLayout) {
    let config = TrainConfig {
        cap_max: c["capacity"].as_i64().unwrap() as i32,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: c["sh"].as_i64().unwrap() as i32,
        sb_lobes: c["sb"].as_i64().unwrap() as i32,
        splat_color_is_linear: Some(c["config"]["linear"] == 1),
        ..Default::default()
    };
    let layout = SeedLayout::for_points(c["count"].as_u64().unwrap() as usize, &config).unwrap();
    (
        ReferenceSplatModel::try_from_seed(
            seed(c, "input", layout),
            &config,
            u64::MAX,
            &CancelToken::new(),
        )
        .unwrap(),
        layout,
    )
}
fn settings(c: &Value) -> NativeFp32UpdateConfig {
    let v = &c["config"];
    let f = |k: &str| v[k].as_f64().unwrap() as f32;
    let b = |k: &str| v[k] == 1;
    NativeFp32UpdateConfig {
        scalar_step: c["step"].as_i64().unwrap() as i32,
        scale_agnostic: b("scale_agnostic"),
        color_trust: b("color_trust"),
        linear: b("linear"),
        per_splat_steps: b("per_splat_steps"),
        plain_color_extent: spirula_train::NativePlainColorExtent::ActiveRows,
        zero_grad: b("zero_grad"),
        reg_rendered_only: b("reg_rendered_only"),
        lr_means: f("lr_means"),
        lr_quats: f("lr_quats"),
        lr_scales: f("lr_scales"),
        lr_opacities: f("lr_opacities"),
        lr_dc: f("lr_dc"),
        lr_sh: f("lr_sh"),
        lr_sb: f("lr_sb"),
        grad_scale: f("grad_scale"),
        eps_tr: f("eps_tr"),
        max_gauss_ratio: f("max_gauss_ratio"),
        scale_reg: f("scale_reg"),
        mcmc_opacity_reg: f("mcmc_opacity_reg"),
        mcmc_scale_reg: f("mcmc_scale_reg"),
        erank_reg: f("erank_reg"),
        erank_s3: f("erank_s3"),
        quat_norm_reg: f("quat_norm_reg"),
        dc_reg: f("dc_reg"),
        sh_reg: f("sh_reg"),
        max_screen_size: f("max_screen_size"),
        screen_penalty: f("screen_penalty"),
    }
}
fn check(actual: &[f32], expected: &[f32], case: usize, name: &str) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let mut max = 0_f32;
    let mut normalized = 0_f32;
    let mut worst = (0, 0_f32, 0_f32);
    for (j, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let error = (a - b).abs();
        if error > max {
            max = error;
            worst = (j, a, b);
        }
        normalized = normalized.max(error / (2e-5 + 3e-5 * b.abs()));
        // Declared before first replay: full f32 update/state gate, not training PSNR.
        assert!(
            a.is_finite() && error <= 2e-5 + 3e-5 * b.abs(),
            "case{case} {name}[{j}]:{a} != {b}, diff{error}"
        );
    }
    if max > 1.0 {
        eprintln!(
            "large native SAM value case{case}/{name}: maxabs{max}, worst(index,actual,reference)={worst:?}; max gate fraction {normalized}"
        );
    }
    max
}
fn replay(gpu: bool, steps: u32) {
    replay_mode(gpu, steps, false, false);
}
fn replay_mode(gpu: bool, steps: u32, device_bias: bool, timing: bool) {
    let fixture: Value = serde_json::from_str(match steps {
        0 => include_str!("../../../fixtures/train-optim/native-fp32.json"),
        29 => include_str!("../../../fixtures/train-optim/native-fp32-29.json"),
        100 => include_str!("../../../fixtures/train-optim/native-fp32-100.json"),
        _ => unreachable!("only frozen native capture lengths"),
    })
    .unwrap();
    let cancel = CancelToken::new();
    let mut ctx = if gpu || device_bias {
        match spirula_gpu::GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
            Ok(c) => Some(c),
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
    let mut max = [0_f32; 5];
    for (case, c) in fixture["cases"].as_array().unwrap().iter().enumerate() {
        let (mut model, layout) = model(c);
        let gradseed = seed(c, "grad", layout);
        let mut grad = NativeModelGradients::bind_raw(
            model.tensors(),
            layout.count,
            layout.color_basis,
            layout.splat_color_space,
            tensors(&gradseed),
            u64::MAX,
            &cancel,
        )
        .unwrap();
        let mut state = NativeFp32Optimizer::from_parts(
            &model,
            rows(tensors(&seed(c, "m1", layout))),
            rows(tensors(&seed(c, "m2", layout))),
            c["steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect(),
            c["visits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect(),
            vec![0.; layout.capacity],
            u64::MAX,
            &cancel,
        )
        .unwrap();
        let radii = floats(&c["radii"]);
        let mut config = settings(c);
        for round in 0..c["repeats"].as_i64().unwrap() {
            if round > 0 {
                grad = NativeModelGradients::bind_raw(
                    model.tensors(),
                    layout.count,
                    layout.color_basis,
                    layout.splat_color_space,
                    gt(&grad),
                    u64::MAX,
                    &cancel,
                )
                .unwrap();
            }
            config.scalar_step = c["step"].as_i64().unwrap() as i32 + round as i32;
            if gpu {
                let ctx = ctx.as_mut().unwrap();
                if timing {
                    ctx.start_stage_timing().unwrap();
                }
                state
                    .update_gpu(
                        ctx,
                        &mut model,
                        &mut grad,
                        &radii,
                        config,
                        NativeUpdateBudget::default(),
                        &cancel,
                    )
                    .unwrap();
                if timing {
                    let report = ctx.finish_stage_timing().unwrap();
                    assert!(report.stages.contains_key("adam_update"));
                    assert_eq!(report.dropped_passes, 0);
                }
            } else if device_bias {
                let steps = if config.per_splat_steps {
                    state.steps()[..layout.count].to_vec()
                } else {
                    vec![config.scalar_step; layout.count]
                };
                let bias = spirula_train::capture_native_device_bias(
                    ctx.as_mut().unwrap(),
                    &steps,
                    NativeUpdateBudget::default(),
                    &cancel,
                )
                .unwrap();
                state
                    .update_cpu_with_device_bias(
                        &mut model,
                        &mut grad,
                        &radii,
                        config,
                        &bias,
                        NativeUpdateBudget::default(),
                        &cancel,
                    )
                    .unwrap();
            } else {
                state
                    .update_cpu(
                        &mut model,
                        &mut grad,
                        &radii,
                        config,
                        NativeUpdateBudget::default(),
                        &cancel,
                    )
                    .unwrap();
            }
        }
        if case == 0 {
            eprintln!(
                "gpu={gpu} q={:?} m1q={:?} m2q={:?}, nativeq={:?} nativem1={:?}",
                model.tensors().quats_wxyz[0],
                &state.first()[3..7],
                &state.second()[3..7],
                &floats(&c["output"]["quats_wxyz"])[..4],
                &floats(&c["output_m1"]["quats_wxyz"])[..4]
            );
        }
        max[0] = max[0].max(check(
            &rows(model.tensors()),
            &rows(tensors(&seed(c, "output", layout))),
            case,
            "param",
        ));
        max[1] = max[1].max(check(
            state.first(),
            &rows(tensors(&seed(c, "output_m1", layout))),
            case,
            "m1",
        ));
        max[2] = max[2].max(check(
            state.second(),
            &rows(tensors(&seed(c, "output_m2", layout))),
            case,
            "m2",
        ));
        max[3] = max[3].max(check(
            state.scores(),
            &floats(&c["output_score"]),
            case,
            "score",
        ));
        max[4] = max[4].max(check(
            &rows(gt(&grad)),
            &rows(tensors(&seed(c, "output_grad", layout))),
            case,
            "grad",
        ));
        assert_eq!(
            state.visits(),
            c["output_visits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect::<Vec<_>>()
        );
        if let Some(ctx) = &ctx {
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
    eprintln!("native fp32 gpu={gpu} steps={steps} 17 cases max(param/m1/m2/score/grad)={max:?}");
}
#[test]
fn cpu_all_native_fp32_parameters_moments_colors_scores_and_visits() {
    replay(false, 0);
}
#[test]
fn gpu_all_native_fp32_parameters_moments_colors_scores_and_visits() {
    replay(true, 0);
}

#[test]
fn gpu_timing_preserves_frozen_native_update_replay() {
    replay_mode(true, 0, false, true);
}
#[test]
fn cpu_native_100_update_trajectories() {
    replay(false, 100);
}
#[test]
fn gpu_native_100_update_trajectories() {
    replay(true, 100);
}

// Preserve the complete strict intermediate-trajectory regression. CPU algebra
// now takes explicit device pow inputs, not a host approximation or a measured
// fixture lookup. The separate host counterexample below keeps that numerical
// boundary visible. This is GPU-assisted CPU validation, not a host-only claim.
#[test]
fn cpu_native_29_update_intermediate_trajectory() {
    replay_mode(false, 29, true, false);
}
#[test]
fn cpu_with_device_bias_100_update_trajectories() {
    replay_mode(false, 100, true, false);
}
#[test]
fn gpu_native_29_update_intermediate_trajectory() {
    replay(true, 29);
}

fn first_case() -> Value {
    serde_json::from_str::<Value>(include_str!(
        "../../../fixtures/train-optim/native-fp32.json"
    ))
    .unwrap()["cases"][0]
        .clone()
}
fn bound(
    model: &ReferenceSplatModel,
    layout: SeedLayout,
    source: &SeedInitialization,
) -> NativeModelGradients {
    NativeModelGradients::bind_raw(
        model.tensors(),
        layout.count,
        layout.color_basis,
        layout.splat_color_space,
        tensors(source),
        u64::MAX,
        &CancelToken::new(),
    )
    .unwrap()
}
fn host() -> Option<spirula_gpu::GpuContext> {
    match spirula_gpu::GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
        Ok(c) => Some(c),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "GPU required{e:?}"
            );
            None
        }
    }
}
fn snapshot(
    model: &ReferenceSplatModel,
    state: &NativeFp32Optimizer,
    grad: &NativeModelGradients,
) -> Vec<u32> {
    rows(model.tensors())
        .into_iter()
        .chain(state.first().iter().copied())
        .chain(state.second().iter().copied())
        .chain(state.scores().iter().copied())
        .chain(rows(gt(grad)))
        .map(f32::to_bits)
        .chain(state.visits().iter().copied())
        .chain(state.steps().iter().map(|x| *x as u32))
        .collect()
}
#[test]
fn native_view_radius_rejects_out_of_range_without_publication_or_gpu_work() {
    let cancel = CancelToken::new();
    let mut ctx = host();
    for gpu in [false, true] {
        if gpu && ctx.is_none() {
            continue;
        }
        for radius in [1.0001, f32::MAX, f32::INFINITY, f32::NAN, -f32::EPSILON] {
            let case = first_case();
            let (mut model, layout) = model(&case);
            let mut grad = bound(&model, layout, &seed(&case, "grad", layout));
            let mut state = NativeFp32Optimizer::new(&model, u64::MAX, &cancel).unwrap();
            let before = snapshot(&model, &state, &grad);
            let peak = ctx.as_ref().map(|c| c.resource_accounting().peak_bytes);
            let mut radii = floats(&case["radii"]);
            radii[0] = radius;
            let config = settings(&case);
            let result = if gpu {
                state.update_gpu(
                    ctx.as_mut().unwrap(),
                    &mut model,
                    &mut grad,
                    &radii,
                    config,
                    NativeUpdateBudget::default(),
                    &cancel,
                )
            } else {
                state.update_cpu(
                    &mut model,
                    &mut grad,
                    &radii,
                    config,
                    NativeUpdateBudget::default(),
                    &cancel,
                )
            };
            assert!(result.is_err(), "accepted radius {radius}, gpu={gpu}");
            assert_eq!(before, snapshot(&model, &state, &grad));
            assert_eq!(
                peak,
                ctx.as_ref().map(|c| c.resource_accounting().peak_bytes)
            );
        }
    }
}
#[test]
fn stale_gradients_and_state_malformed_inputs_and_budgets_never_publish() {
    let c = first_case();
    let (mut model, layout) = model(&c);
    let gs = seed(&c, "grad", layout);
    let mut grad = bound(&model, layout, &gs);
    let cancel = CancelToken::new();
    let mut state = NativeFp32Optimizer::new(&model, u64::MAX, &cancel).unwrap();
    let radii = floats(&c["radii"]);
    let config = settings(&c);
    let before = snapshot(&model, &state, &grad);
    assert!(NativeFp32Optimizer::new(&model, 1, &cancel).is_err());
    let budget = NativeUpdateBudget {
        max_host_bytes: 1,
        max_gpu_bytes: u64::MAX,
    };
    assert!(
        state
            .update_cpu(&mut model, &mut grad, &radii, config, budget, &cancel)
            .is_err()
    );
    assert_eq!(before, snapshot(&model, &state, &grad));
    let canceled = CancelToken::new();
    canceled.request(spirula_core::CancelReason::User);
    assert!(
        state
            .update_cpu(
                &mut model,
                &mut grad,
                &radii,
                config,
                NativeUpdateBudget::default(),
                &canceled
            )
            .is_err()
    );
    let mut wrong = config;
    wrong.linear = !wrong.linear;
    assert!(
        state
            .update_cpu(
                &mut model,
                &mut grad,
                &radii,
                wrong,
                NativeUpdateBudget::default(),
                &cancel
            )
            .is_err()
    );
    let mut bad = radii.clone();
    bad[0] = f32::NAN;
    assert!(
        state
            .update_cpu(
                &mut model,
                &mut grad,
                &bad,
                config,
                NativeUpdateBudget::default(),
                &cancel
            )
            .is_err()
    );
    let value = grad.means.pop().unwrap();
    assert!(
        state
            .update_cpu(
                &mut model,
                &mut grad,
                &radii,
                config,
                NativeUpdateBudget::default(),
                &cancel
            )
            .is_err()
    );
    grad.means.push(value);
    assert_eq!(before, snapshot(&model, &state, &grad));
    // Same capacity/layout, different content: neither stale moments nor stale
    // renderer/raw adjoints may be rebound by shape alone.
    let mut altered = c.clone();
    let x = floats(&altered["input"]["means"])[0] + 0.01;
    altered["input"]["means"][0] = Value::from(x.to_bits());
    let (mut changed, _) = model_fn(&altered);
    assert!(
        state
            .update_cpu(
                &mut changed,
                &mut grad,
                &radii,
                config,
                NativeUpdateBudget::default(),
                &cancel
            )
            .is_err()
    );
    let mut changed_state = NativeFp32Optimizer::new(&changed, u64::MAX, &cancel).unwrap();
    assert!(
        changed_state
            .update_cpu(
                &mut changed,
                &mut grad,
                &radii,
                config,
                NativeUpdateBudget::default(),
                &cancel
            )
            .is_err()
    );
    state
        .update_cpu(
            &mut model,
            &mut grad,
            &radii,
            config,
            NativeUpdateBudget::default(),
            &cancel,
        )
        .unwrap();
    let updated = snapshot(&model, &state, &grad);
    assert!(
        state
            .update_cpu(
                &mut model,
                &mut grad,
                &radii,
                config,
                NativeUpdateBudget::default(),
                &cancel
            )
            .is_err()
    );
    assert_eq!(updated, snapshot(&model, &state, &grad));
}
fn model_fn(c: &Value) -> (ReferenceSplatModel, SeedLayout) {
    model(c)
}

#[test]
fn gpu_failure_cancel_budget_and_accepted_timeout_reclaim_and_retry() {
    let Some(mut ctx) = host() else { return };
    let c = first_case();
    let (mut model, layout) = model(&c);
    let mut grad = bound(&model, layout, &seed(&c, "grad", layout));
    let cancel = CancelToken::new();
    let mut state = NativeFp32Optimizer::new(&model, u64::MAX, &cancel).unwrap();
    let radii = floats(&c["radii"]);
    let config = settings(&c);
    let before = snapshot(&model, &state, &grad);
    let peak = ctx.resource_accounting().peak_bytes;
    for budget in [
        NativeUpdateBudget {
            max_host_bytes: 1,
            max_gpu_bytes: u64::MAX,
        },
        NativeUpdateBudget {
            max_host_bytes: u64::MAX,
            max_gpu_bytes: 1,
        },
    ] {
        assert!(
            state
                .update_gpu(
                    &mut ctx, &mut model, &mut grad, &radii, config, budget, &cancel
                )
                .is_err()
        );
        assert_eq!(before, snapshot(&model, &state, &grad));
        assert_eq!(ctx.resource_accounting().peak_bytes, peak);
    }
    let canceled = CancelToken::new();
    canceled.request(spirula_core::CancelReason::User);
    assert!(
        state
            .update_gpu(
                &mut ctx,
                &mut model,
                &mut grad,
                &radii,
                config,
                NativeUpdateBudget::default(),
                &canceled
            )
            .is_err()
    );
    assert_eq!(ctx.resource_accounting().peak_bytes, peak);
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(4096),
        current_bytes: Some(0),
        budget_bytes: Some(4095),
    });
    assert!(
        state
            .update_gpu(
                &mut ctx,
                &mut model,
                &mut grad,
                &radii,
                config,
                NativeUpdateBudget::default(),
                &cancel
            )
            .is_err()
    );
    assert_eq!(before, snapshot(&model, &state, &grad));
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_submit_error();
    assert!(
        state
            .update_gpu(
                &mut ctx,
                &mut model,
                &mut grad,
                &radii,
                config,
                NativeUpdateBudget::default(),
                &cancel
            )
            .is_err()
    );
    assert_eq!(before, snapshot(&model, &state, &grad));
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_wait_timeout();
    assert!(
        state
            .update_gpu(
                &mut ctx,
                &mut model,
                &mut grad,
                &radii,
                config,
                NativeUpdateBudget::default(),
                &cancel
            )
            .is_err()
    );
    assert_eq!(before, snapshot(&model, &state, &grad));
    assert!(ctx.retained_submission_count() > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let bounds = state
        .update_gpu(
            &mut ctx,
            &mut model,
            &mut grad,
            &radii,
            config,
            NativeUpdateBudget::default(),
            &cancel,
        )
        .unwrap();
    assert!(ctx.resource_accounting().peak_bytes <= bounds.gpu_peak_bytes);
    assert_ne!(before, snapshot(&model, &state, &grad));
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn actual_initialized_model_gpu_render_backward_update_and_new_pixels_share_owner() {
    let Some((params, first, second)) = initialized_owner_step(true, 0.2) else {
        return;
    };
    let (without_sam, sam_first, sam_second) = initialized_owner_step(false, 0.2).unwrap();
    let (without_screen, _, _) = initialized_owner_step(true, 0.0).unwrap();
    // Same initialized model, actual raster adjoints and radius input. The
    // toggles must change the corresponding update, not merely enter a branch.
    assert_ne!(&first[..3], &sam_first[..3]);
    assert_ne!(&second[..3], &sam_second[..3]);
    assert_ne!(&params[..3], &without_sam[..3]);
    assert_ne!(&params[7..10], &without_screen[7..10]);
}
fn initialized_owner_step(
    scale_agnostic: bool,
    screen_penalty: f32,
) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    use spirula_core::{CameraPose, OpenCvDistortion, PinholeCamera};
    use spirula_io::colmap::{ColmapPoint3D, ColmapPoints3D};
    use spirula_render::{
        NativeRenderOptions, NativeRenderRequest, NativeRenderer, RenderThresholds,
    };
    let mut ctx = host()?;
    let cancel = CancelToken::new();
    let points = ColmapPoints3D {
        points: vec![
            ColmapPoint3D {
                point3d_id: 1,
                xyz: [0.1, -0.1, -2.0],
                rgb: [180, 90, 60],
                error: 0.0,
                track: vec![],
            },
            ColmapPoint3D {
                point3d_id: 2,
                xyz: [-0.2, 0.1, -2.2],
                rgb: [50, 140, 220],
                error: 0.0,
                track: vec![],
            },
        ],
    };
    let config = TrainConfig {
        cap_max: 8,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: true,
        sh_degree: 4,
        sb_lobes: 8,
        scale_init: Some(0.3),
        splat_color_is_linear: Some(false),
        ..Default::default()
    };
    let mut model = ReferenceSplatModel::initialize(&points, &config, u64::MAX, &cancel).unwrap();
    let pointers = [
        model.tensors().means.as_ptr() as usize,
        model.tensors().quats_wxyz.as_ptr() as usize,
        model.tensors().features_sh.as_ptr() as usize,
    ];
    let original = rows(model.tensors());
    let l = model.layout();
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
        l.count(),
        l.basis().activate_sh(4),
        l.color_space(),
        RenderThresholds {
            alpha_cutoff: 1. / 255.,
            ..Default::default()
        },
        &cancel,
    )
    .unwrap();
    let options = NativeRenderOptions::default();
    let forward = NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).unwrap();
    let target = vec![[0.0_f32; 3]; 96];
    let rendered_rgb: Vec<[f32; 3]> = forward
        .image()
        .pixels
        .iter()
        .map(|p| p.rgb.map(|v| v as f32))
        .collect();
    let caller_budget = 64_u64 << 20;
    let loss_live =
        forward.retained_host_bytes() + ((rendered_rgb.capacity() + target.capacity()) * 12) as u64;
    let loss_budget = spirula_train::NativeRgbLossBudget {
        max_host_bytes: caller_budget.checked_sub(loss_live).unwrap(),
        ..Default::default()
    };
    let evaluate = |ctx: &mut spirula_gpu::GpuContext, rgb: &[[f32; 3]]| {
        spirula_train::native_rgb_loss_gpu(
            ctx,
            spirula_train::NativeRgbLossInput {
                width: 12,
                height: 8,
                render: rgb,
                target: &target,
                mask: None,
                weights: spirula_train::NativeRgbLossWeights {
                    rgb_l1: 0.,
                    rgb_l2: 1.,
                    y_l1: 0.,
                    y_l2: 0.,
                    u_l2: 0.,
                    v_l2: 0.,
                },
                saturation_threshold: -1.,
            },
            loss_budget,
            &cancel,
        )
        .unwrap()
    };
    let loss = evaluate(&mut ctx, &rendered_rgb);
    let before_pixels = forward.image().pixels.clone();
    let mut grad = NativeRenderer::backward_gpu(
        &mut ctx,
        &request,
        &forward,
        &loss.gradients,
        options,
        &cancel,
    )
    .unwrap();
    assert!(grad.features_sh[..120].iter().any(|x| x.abs() > 1e-6));
    let d = 14 + l.basis().row_floats();
    // A controlled positive old-m2 state makes the screen hinge observable on
    // this step. Native original-kernel golden tests separately cover the exact
    // optimizer rule; this checks the real renderer->same-owner input connection.
    let mut second_seed = vec![0.; l.capacity() * d];
    second_seed[..l.count() * d].fill(0.001);
    // Keep mean m2 zero so the native channel-mean loss's tiny mean gradients
    // remain observable in f32. A .001 mean m2 swallows their squared EMA below
    // half an ULP, making SAM/non-SAM m2 legitimately bit-identical. Scale m2
    // remains positive to exercise the screen hinge in the same operation.
    for i in 0..l.count() {
        second_seed[i * d..i * d + 3].fill(0.);
    }
    let mut steps = vec![0; l.capacity()];
    steps[..l.count()].fill(1);
    let mut state = NativeFp32Optimizer::from_parts(
        &model,
        vec![0.; l.capacity() * d],
        second_seed,
        steps,
        vec![0; l.capacity()],
        vec![0.; l.capacity()],
        u64::MAX,
        &cancel,
    )
    .unwrap();
    let radius_bytes = 4 * l.capacity() as u64;
    assert!(forward.retained_host_bytes() + radius_bytes <= caller_budget);
    let radii: Vec<f32> = forward.normalized_radii().collect();
    assert_eq!(radii.len(), l.capacity());
    assert!(radii[..l.count()].iter().all(|r| *r > 0. && *r <= 1.));
    assert!(radii[l.count()..].iter().all(|r| r.to_bits() == 0));
    let mut update = settings(&first_case());
    update.scalar_step = 1;
    update.zero_grad = true;
    // S06 production loss/schedules remain pending. These actual normalized
    // stats now feed both SAM and an active screen hinge; never use pixel radii.
    update.scale_agnostic = scale_agnostic;
    update.screen_penalty = screen_penalty;
    update.max_screen_size = radii[..l.count()]
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min)
        * 0.5;
    let caller_live = forward.retained_host_bytes()
        + loss.retained_host_bytes
        + (radii.capacity() * 4
            + rendered_rgb.capacity() * std::mem::size_of::<[f32; 3]>()
            + target.capacity() * std::mem::size_of::<[f32; 3]>()
            + before_pixels.capacity() * std::mem::size_of::<spirula_render::CompositePixel>())
            as u64;
    let budget = NativeUpdateBudget {
        max_host_bytes: caller_budget.checked_sub(caller_live).unwrap(),
        ..Default::default()
    };
    let start = std::time::Instant::now();
    let bounds = state
        .update_gpu(
            &mut ctx, &mut model, &mut grad, &radii, update, budget, &cancel,
        )
        .unwrap();
    let elapsed = start.elapsed();
    assert!(grad.features_sh.iter().all(|x| x.to_bits() == 0));
    assert_ne!(original, rows(model.tensors()));
    assert_eq!(
        pointers,
        [
            model.tensors().means.as_ptr() as usize,
            model.tensors().quats_wxyz.as_ptr() as usize,
            model.tensors().features_sh.as_ptr() as usize
        ]
    );
    let request = NativeRenderRequest::try_new(
        camera,
        model.tensors(),
        l.count(),
        l.basis().activate_sh(4),
        l.color_space(),
        RenderThresholds {
            alpha_cutoff: 1. / 255.,
            ..Default::default()
        },
        &cancel,
    )
    .unwrap();
    assert!(
        NativeRenderer::backward_gpu(
            &mut ctx,
            &request,
            &forward,
            &loss.gradients,
            options,
            &cancel
        )
        .is_err()
    );
    let after = NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).unwrap();
    let changed = before_pixels
        .iter()
        .zip(&after.image().pixels)
        .any(|(a, b)| a.rgb != b.rgb);
    assert!(changed);
    let after_rgb: Vec<[f32; 3]> = after
        .image()
        .pixels
        .iter()
        .map(|p| p.rgb.map(|v| v as f32))
        .collect();
    let newloss = evaluate(&mut ctx, &after_rgb);
    assert!(
        newloss.value < loss.value,
        "{} -> {}",
        loss.value,
        newloss.value
    );
    assert!(
        rows(model.tensors())[2 * 134..]
            .iter()
            .all(|x| x.to_bits() == 0)
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!(
        "initialized owner native GPU step SAM={scale_agnostic} screen={screen_penalty}, radii={radii:?}, loss {} -> {}; update {:?}, bound host{} GPU{}; stable tensor allocations",
        loss.value, newloss.value, elapsed, bounds.host_peak_bytes, bounds.gpu_peak_bytes
    );
    Some((
        rows(model.tensors()),
        state.first().to_vec(),
        state.second().to_vec(),
    ))
}

#[test]
fn plain_color_self_heal_saturated_visits_and_nonfinite_geometry_rejection() {
    let Some(mut ctx) = host() else { return };
    let c = first_case();
    let cancel = CancelToken::new();
    let mut outputs = Vec::new();
    for gpu in [false, true] {
        let (mut model, layout) = model(&c);
        let mut grad = bound(&model, layout, &seed(&c, "grad", layout));
        let d = 14 + layout.color_basis.row_floats();
        let mut first = vec![0.0; layout.capacity * d];
        let mut second = first.clone();
        first[11] = f32::NAN;
        second[12] = f32::INFINITY;
        let mut visits = vec![0; layout.capacity];
        visits[..layout.count].fill(u32::MAX);
        let mut steps = vec![0; layout.capacity];
        steps[..layout.count].fill(7);
        let mut state = NativeFp32Optimizer::from_parts(
            &model,
            first,
            second,
            steps,
            visits,
            vec![0.; layout.capacity],
            u64::MAX,
            &cancel,
        )
        .unwrap();
        grad.features_dc[0][0] = f32::NAN;
        grad.features_sh[0] = f32::INFINITY;
        grad.opacities_logit[0] = 0.0;
        let config = settings(&c);
        let radii = floats(&c["radii"]);
        if gpu {
            state
                .update_gpu(
                    &mut ctx,
                    &mut model,
                    &mut grad,
                    &radii,
                    config,
                    NativeUpdateBudget::default(),
                    &cancel,
                )
                .unwrap();
        } else {
            state
                .update_cpu(
                    &mut model,
                    &mut grad,
                    &radii,
                    config,
                    NativeUpdateBudget::default(),
                    &cancel,
                )
                .unwrap();
        }
        assert!(
            state
                .first()
                .iter()
                .chain(state.second())
                .all(|v| v.is_finite())
        );
        assert_eq!(state.visits()[0], u32::MAX);
        assert_eq!(state.visits()[1], 65535);
        assert!(grad.features_dc[0][0].is_nan()); // zero_grad=false preserves raw buffers.
        assert!(grad.features_sh[0].is_infinite());
        outputs.push(rows(model.tensors()));
    }
    check(&outputs[0], &outputs[1], 0, "self-healed model CPU/GPU");
    let (mut model, layout) = model(&c);
    let mut grad = bound(&model, layout, &seed(&c, "grad", layout));
    let mut state = NativeFp32Optimizer::new(&model, u64::MAX, &cancel).unwrap();
    grad.means[0][0] = f32::NAN;
    let before = snapshot(&model, &state, &grad);
    let peak = ctx.resource_accounting().peak_bytes;
    assert!(
        state
            .update_gpu(
                &mut ctx,
                &mut model,
                &mut grad,
                &floats(&c["radii"]),
                settings(&c),
                NativeUpdateBudget::default(),
                &cancel
            )
            .is_err()
    );
    assert_eq!(before, snapshot(&model, &state, &grad));
    assert_eq!(ctx.resource_accounting().peak_bytes, peak);
    // Finite inputs can overflow computed geometry. The staged result must be
    // rejected, with the original model/moments/gradients still intact.
    grad.means[0][0] = f32::MAX;
    grad.scales_log[0][0] = f32::MAX;
    let before = snapshot(&model, &state, &grad);
    assert!(
        state
            .update_gpu(
                &mut ctx,
                &mut model,
                &mut grad,
                &floats(&c["radii"]),
                settings(&c),
                NativeUpdateBudget::default(),
                &cancel
            )
            .is_err()
    );
    assert_eq!(before, snapshot(&model, &state, &grad));
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn full_basis_partial_workgroup_pressure_matches_cpu_and_accounts_live_gpu() {
    let Some(mut ctx) = host() else { return };
    let cancel = CancelToken::new();
    let n = 2049;
    let cap = 2112;
    let config = TrainConfig {
        cap_max: cap as i32,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: true,
        sh_degree: 4,
        sb_lobes: 8,
        splat_color_is_linear: Some(false),
        ..Default::default()
    };
    let layout = SeedLayout::for_points(n, &config).unwrap();
    let mut s = SeedInitialization {
        layout,
        means: vec![Vector3::zeros(); cap],
        quats_wxyz: vec![[0.; 4]; cap],
        scales_log: vec![Vector3::zeros(); cap],
        opacities_logit: vec![0.; cap],
        features_dc: vec![Vector3::zeros(); cap],
        features_sh: vec![0.; cap * 120],
        rng_draws: 0,
    };
    let mut g = s.clone();
    for i in 0..n {
        s.means[i] = Vector3::new(0.01 * (i % 19) as f32, 0.02 * (i % 13) as f32, -2.);
        s.quats_wxyz[i] = [0.8, 0.3, -0.2, 0.5];
        s.scales_log[i] = Vector3::new(-1.5, -1., -0.5);
        s.opacities_logit[i] = -0.5;
        s.features_dc[i] = Vector3::new(0.2, -0.3, 0.4);
        s.features_sh[i * 120..(i + 1) * 120].fill(0.01);
        g.means[i] = Vector3::new(0.02, 0.01, -0.03);
        g.quats_wxyz[i] = [0.2, 0.04, -0.07, 0.09];
        g.scales_log[i] = Vector3::new(-0.01, 0.03, 0.02);
        g.opacities_logit[i] = 0.01;
        g.features_dc[i] = Vector3::new(-0.02, 0.03, 0.01);
        g.features_sh[i * 120..(i + 1) * 120].fill(0.003);
    }
    let mut cpu =
        ReferenceSplatModel::try_from_seed(s.clone(), &config, u64::MAX, &cancel).unwrap();
    let mut gpu = ReferenceSplatModel::try_from_seed(s, &config, u64::MAX, &cancel).unwrap();
    let mut cg = bound(&cpu, layout, &g);
    let mut gg = bound(&gpu, layout, &g);
    let mut cs = NativeFp32Optimizer::new(&cpu, u64::MAX, &cancel).unwrap();
    let mut gs = NativeFp32Optimizer::new(&gpu, u64::MAX, &cancel).unwrap();
    let mut radii = vec![0.; cap];
    radii[..n].fill(0.2);
    let mut update = settings(&first_case());
    update.scale_agnostic = true;
    update.color_trust = true;
    let query = spirula_train::NativeUpdateBounds::for_model(&gpu).unwrap();
    let live = ctx
        .create_buffer(spirula_gpu::BufferDesc {
            label: spirula_gpu::ResourceLabel::parse("spirula:train:buffer:native-existing-owner")
                .unwrap(),
            size: 4096,
            usage: spirula_gpu::BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let peak = ctx.resource_accounting().peak_bytes;
    assert!(
        gs.update_gpu(
            &mut ctx,
            &mut gpu,
            &mut gg,
            &radii,
            update,
            NativeUpdateBudget {
                max_host_bytes: query.host_peak_bytes,
                max_gpu_bytes: query.gpu_peak_bytes + 4095
            },
            &cancel
        )
        .is_err()
    );
    assert_eq!(ctx.resource_accounting().peak_bytes, peak);
    drop(live);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let start = std::time::Instant::now();
    let actual = gs
        .update_gpu(
            &mut ctx,
            &mut gpu,
            &mut gg,
            &radii,
            update,
            NativeUpdateBudget {
                max_host_bytes: query.host_peak_bytes,
                max_gpu_bytes: query.gpu_peak_bytes,
            },
            &cancel,
        )
        .unwrap();
    let elapsed = start.elapsed();
    assert_eq!(actual.host_peak_bytes, query.host_peak_bytes);
    cs.update_cpu(
        &mut cpu,
        &mut cg,
        &radii,
        update,
        NativeUpdateBudget::default(),
        &cancel,
    )
    .unwrap();
    let error = check(
        &rows(gpu.tensors()),
        &rows(cpu.tensors()),
        0,
        "pressure GPU/CPU params",
    );
    check(gs.first(), cs.first(), 0, "pressure m1");
    check(gs.second(), cs.second(), 0, "pressure m2");
    assert_eq!(gs.visits(), cs.visits());
    assert!(ctx.resource_accounting().peak_bytes <= actual.gpu_peak_bytes);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!(
        "native update full SH4/SB8 pressure n{n} cap{cap}: maxerr{error}; update{elapsed:?}; hostbound{} GPUpeak{} <= bound{}",
        actual.host_peak_bytes,
        ctx.resource_accounting().peak_bytes,
        actual.gpu_peak_bytes
    );
}

// This counterexample survives the explicit device-input contract: portable
// host libm replay is still outside the Metal gate at the original source and
// step. Passing the GPU-assisted CPU test does not erase this discrepancy.
#[test]
fn host_only_cpu29_powf_counterexample_remains_observable() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-fp32-29.json"
    ))
    .unwrap();
    let c = &fixture["cases"][1];
    let (mut model, layout) = model(c);
    let cancel = CancelToken::new();
    let gradseed = seed(c, "grad", layout);
    let mut grad = bound(&model, layout, &gradseed);
    let mut state = NativeFp32Optimizer::from_parts(
        &model,
        rows(tensors(&seed(c, "m1", layout))),
        rows(tensors(&seed(c, "m2", layout))),
        c["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect(),
        c["visits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect(),
        vec![0.; layout.capacity],
        u64::MAX,
        &cancel,
    )
    .unwrap();
    let mut config = settings(c);
    let radii = floats(&c["radii"]);
    for round in 0..29 {
        if round > 0 {
            grad = NativeModelGradients::bind_raw(
                model.tensors(),
                layout.count,
                layout.color_basis,
                layout.splat_color_space,
                gt(&grad),
                u64::MAX,
                &cancel,
            )
            .unwrap();
        }
        config.scalar_step = c["step"].as_i64().unwrap() as i32 + round;
        state
            .update_cpu(
                &mut model,
                &mut grad,
                &radii,
                config,
                NativeUpdateBudget::default(),
                &cancel,
            )
            .unwrap();
    }
    let actual = model.tensors().opacities_logit[1];
    let native = floats(&c["output"]["opacities_logit"])[1];
    assert!((actual - -0.034918882).abs() < 1e-8);
    assert!((actual - native).abs() > 2e-5 + 3e-5 * native.abs());
    eprintln!(
        "known host-only CPU29 opacity {actual}, native {native}; outside unchanged Metal gate"
    );
}

#[test]
fn device_bias_snapshot_steps_budget_failures_and_recovery() {
    use spirula_train::capture_native_device_bias as capture;
    let Some(mut ctx) = host() else {
        return;
    };
    let cancel = CancelToken::new();
    let budget = NativeUpdateBudget::default();
    let peak = ctx.resource_accounting().peak_bytes;
    for steps in [&[][..], &[0][..], &[-1][..]] {
        assert!(capture(&mut ctx, steps, budget, &cancel).is_err());
    }
    let canceled = CancelToken::new();
    canceled.request(spirula_core::CancelReason::User);
    assert!(capture(&mut ctx, &[2], budget, &canceled).is_err());
    assert!(
        capture(
            &mut ctx,
            &[2],
            NativeUpdateBudget {
                max_host_bytes: 1,
                ..budget
            },
            &cancel
        )
        .is_err()
    );
    assert!(
        capture(
            &mut ctx,
            &[2],
            NativeUpdateBudget {
                max_gpu_bytes: 1,
                ..budget
            },
            &cancel
        )
        .is_err()
    );
    assert_eq!(ctx.resource_accounting().peak_bytes, peak);
    // Non-contiguous, duplicate, very large positive steps exercise the actual
    // intrinsic, no fixture-sized table or assumed sequential step interval.
    let steps = [2, 1, 29, 100_003, i32::MAX, 2, 17];
    let bias = capture(&mut ctx, &steps, budget, &cancel).unwrap();
    assert_eq!(bias.steps(), steps);
    assert_eq!(bias.device().context_id(), ctx.id());
    assert_eq!(bias.device().generation(), ctx.generation());
    assert_eq!(bias.factors()[0], bias.factors()[5]);
    // Apple/MoltenVK profile observation, kept in the test, never production.
    assert_eq!(bias.factors()[0][1].to_bits(), 0x3b030200);
    assert_ne!(bias.factors()[0][1], 1.0 - 0.999_f32.powf(2.0));
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let held = ctx
        .create_buffer(spirula_gpu::BufferDesc {
            label: spirula_gpu::ResourceLabel::parse("spirula:train:buffer:bias-owner").unwrap(),
            size: 4,
            usage: spirula_gpu::BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    ctx.upload_buffer(&held, 0, &[0; 4]).unwrap();
    let pending = ctx.pending_resource_counts();
    assert!(capture(&mut ctx, &[2], budget, &cancel).is_err());
    assert_eq!(ctx.pending_resource_counts(), pending);
    ctx.abandon_unsubmitted_pending();
    drop(held);
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(4096),
        current_bytes: Some(0),
        budget_bytes: Some(4095),
    });
    assert!(capture(&mut ctx, &[2], budget, &cancel).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_submit_error();
    assert!(capture(&mut ctx, &[2], budget, &cancel).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_wait_timeout();
    assert!(capture(&mut ctx, &[2], budget, &cancel).is_err());
    assert!(ctx.retained_submission_count() > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let again = capture(&mut ctx, &steps, budget, &cancel).unwrap();
    assert_eq!(bias.factors(), again.factors());
    let c = first_case();
    let (mut model, layout) = model(&c);
    let gs = seed(&c, "grad", layout);
    let mut grad = bound(&model, layout, &gs);
    let mut state = NativeFp32Optimizer::new(&model, u64::MAX, &cancel).unwrap();
    let before = snapshot(&model, &state, &grad);
    let radii = floats(&c["radii"]);
    let config = settings(&c);
    // Wrong count and right count/wrong birth/scalar step must both be rejected.
    for supplied in [
        &bias,
        &capture(&mut ctx, &vec![2; layout.count], budget, &cancel).unwrap(),
    ] {
        assert!(
            state
                .update_cpu_with_device_bias(
                    &mut model, &mut grad, &radii, config, supplied, budget, &cancel
                )
                .is_err()
        );
        assert_eq!(before, snapshot(&model, &state, &grad));
    }
    let valid = capture(
        &mut ctx,
        &vec![config.scalar_step; layout.count],
        budget,
        &cancel,
    )
    .unwrap();
    let base = spirula_train::NativeUpdateBounds::for_model(&model).unwrap();
    assert!(
        state
            .update_cpu_with_device_bias(
                &mut model,
                &mut grad,
                &radii,
                config,
                &valid,
                NativeUpdateBudget {
                    max_host_bytes: base.host_peak_bytes,
                    ..budget
                },
                &cancel
            )
            .is_err()
    );
    assert_eq!(before, snapshot(&model, &state, &grad));
}
