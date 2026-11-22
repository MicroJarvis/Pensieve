use nalgebra::Vector3;
use serde_json::Value;
use spirula_core::{CancelReason, CancelToken, ReferenceModelTensors, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_render::{
    NativeModelGradients, NativeRenderOptions, NativeRenderRequest, NativeRenderer,
    RenderThresholds,
};
use spirula_train::{
    NativeFp32Optimizer, NativeFp32StepLifecycle, NativeFp32UpdateConfig, NativeRgbLossBudget,
    NativeRgbLossInput, NativeRgbLossWeights, NativeUpdateBudget, ReferenceSplatModel,
    SeedInitialization, SeedLayout, capture_native_device_bias, native_rgb_loss_gpu,
    resolve_admitted_native_fp32_update, resolve_admitted_native_fp32_update_with_lifecycle,
};

fn minimal_cfg(scalar_step: i32) -> NativeFp32UpdateConfig {
    NativeFp32UpdateConfig {
        scalar_step,
        per_splat_steps: true,
        plain_color_extent: spirula_train::NativePlainColorExtent::ActiveRows,
        scale_agnostic: true,
        color_trust: false,
        linear: false,
        zero_grad: true,
        reg_rendered_only: false,
        lr_means: 1e-4,
        lr_quats: 1e-3,
        lr_scales: 5e-3,
        lr_opacities: 5e-2,
        lr_dc: 2.5e-3,
        lr_sh: 1e-4,
        lr_sb: 7e-4,
        grad_scale: 0.5,
        eps_tr: 1e-4,
        max_gauss_ratio: 4.,
        scale_reg: 0.1,
        mcmc_opacity_reg: 0.05,
        mcmc_scale_reg: 0.02,
        erank_reg: 0.1,
        erank_s3: 0.05,
        quat_norm_reg: 0.1,
        dc_reg: 0.01,
        sh_reg: 0.01,
        max_screen_size: 0.3,
        screen_penalty: 1.5,
    }
}

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-step-counters.json"
    ))
    .unwrap()
}
fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| f32::from_bits(x.as_u64().unwrap() as u32))
        .collect()
}
fn ints(v: &Value) -> Vec<i32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect()
}
fn uints(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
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
fn boolish(v: &Value) -> bool {
    v.as_bool().unwrap_or(v.as_u64() == Some(1))
}
fn settings(c: &Value, scalar_step: i32) -> NativeFp32UpdateConfig {
    let v = &c["config"];
    let f = |k: &str| v[k].as_f64().unwrap() as f32;
    NativeFp32UpdateConfig {
        scalar_step,
        scale_agnostic: boolish(&v["scale_agnostic"]),
        color_trust: boolish(&v["color_trust"]),
        linear: boolish(&v["linear"]),
        per_splat_steps: true,
        plain_color_extent: spirula_train::NativePlainColorExtent::ActiveRows,
        zero_grad: boolish(&v["zero_grad"]),
        reg_rendered_only: boolish(&v["reg_rendered_only"]),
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
fn check(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} len");
    for (j, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let error = (a - b).abs();
        assert!(
            a.is_finite() && error <= 2e-5 + 3e-5 * b.abs(),
            "{label}[{j}]: {a} != {b} diff={error}"
        );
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
fn capture() -> Value {
    fixture()["capture"].clone()
}

#[test]
fn diagnostic_new_stays_kernel_ready_and_does_not_age() {
    let cancel = CancelToken::new();
    let train = TrainConfig {
        cap_max: 4,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: 0,
        sb_lobes: 0,
        ..Default::default()
    };
    let mut means = vec![Vector3::zeros(); 4];
    let mut quats = vec![[0.; 4]; 4];
    let mut scales = vec![Vector3::zeros(); 4];
    for i in 0..2 {
        means[i] = Vector3::new(0., 0., -2.);
        quats[i] = [1., 0., 0., 0.];
        scales[i] = Vector3::new(-2., -2., -2.);
    }
    let model = ReferenceSplatModel::try_from_seed(
        SeedInitialization {
            layout: SeedLayout::for_points(2, &train).unwrap(),
            means,
            quats_wxyz: quats,
            scales_log: scales,
            opacities_logit: vec![0.; 4],
            features_dc: vec![Vector3::zeros(); 4],
            features_sh: vec![],
            rng_draws: 0,
        },
        &train,
        u64::MAX,
        &cancel,
    )
    .unwrap();
    let state = NativeFp32Optimizer::new(&model, u64::MAX, &cancel).unwrap();
    assert_eq!(state.steps(), &[1, 1, 0, 0]);
    let life = NativeFp32StepLifecycle::fresh(&model, u64::MAX, &cancel).unwrap();
    assert_eq!(life.logical_step(), 0);
    assert_eq!(life.steps(), &[0, 0, 0, 0]);
}

#[test]
fn original_increment_then_update_oracle_cpu_device_bias_and_gpu() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let c = capture();
    let train = TrainConfig {
        cap_max: c["capacity"].as_i64().unwrap() as i32,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: c["sh"].as_i64().unwrap() as i32,
        sb_lobes: c["sb"].as_i64().unwrap() as i32,
        ..Default::default()
    };
    let layout = SeedLayout::for_points(c["count"].as_u64().unwrap() as usize, &train).unwrap();
    let make_model = || {
        ReferenceSplatModel::try_from_seed(seed(&c, "input", layout), &train, u64::MAX, &cancel)
            .unwrap()
    };
    let make_life = |model: &ReferenceSplatModel| {
        NativeFp32StepLifecycle::from_imported(
            model,
            rows(tensors(&seed(&c, "m1", layout))),
            rows(tensors(&seed(&c, "m2", layout))),
            ints(&c["steps_initial"]),
            uints(&c["visits"]),
            vec![0.; layout.capacity],
            0,
            u64::MAX,
            &cancel,
        )
        .unwrap()
    };
    let make_grad = |model: &ReferenceSplatModel| {
        NativeModelGradients::bind_raw(
            model.tensors(),
            layout.count,
            layout.color_basis,
            layout.splat_color_space,
            tensors(&seed(&c, "grad", layout)),
            u64::MAX,
            &cancel,
        )
        .unwrap()
    };
    let radii = floats(&c["radii"]);
    let prefixes = c["prefixes"].as_array().unwrap();
    assert!(prefixes.len() >= 3);

    for mode in ["cpu_bias", "gpu"] {
        let mut model = make_model();
        let mut life = make_life(&model);
        let mut grad = make_grad(&model);
        for prefix in prefixes {
            let logical = prefix["logical"].as_i64().unwrap() as i32;
            assert_eq!(life.logical_step(), logical);
            assert_eq!(life.steps(), ints(&prefix["steps_initial"]).as_slice());
            let config = settings(&c, logical + 1);
            if mode == "cpu_bias" {
                let bias = life
                    .capture_device_bias_for_next(
                        &mut ctx,
                        layout.count,
                        NativeUpdateBudget::default(),
                        &cancel,
                    )
                    .unwrap();
                life.update_cpu(
                    &mut model,
                    &mut grad,
                    &radii,
                    config,
                    NativeUpdateBudget::default(),
                    &cancel,
                    Some(&bias),
                )
                .unwrap();
            } else {
                life.update_gpu(
                    &mut ctx,
                    &mut model,
                    &mut grad,
                    &radii,
                    config,
                    NativeUpdateBudget::default(),
                    &cancel,
                )
                .unwrap();
            }
            assert_eq!(
                life.steps(),
                ints(&prefix["steps_after_update"]).as_slice(),
                "{mode} ages"
            );
            assert_eq!(life.logical_step(), logical + 1);
            check(
                &rows(model.tensors()),
                &rows(tensors(&seed(prefix, "output", layout))),
                &format!("{mode}/params"),
            );
            check(
                life.optimizer().first(),
                &rows(tensors(&seed(prefix, "output_m1", layout))),
                &format!("{mode}/m1"),
            );
            check(
                life.optimizer().second(),
                &rows(tensors(&seed(prefix, "output_m2", layout))),
                &format!("{mode}/m2"),
            );
            assert_eq!(
                life.optimizer().visits(),
                uints(&prefix["output_visits"]).as_slice()
            );
            check(
                life.optimizer().scores(),
                &floats(&prefix["output_score"]),
                &format!("{mode}/score"),
            );
            // zero_grad path: rebind so identity tracks published model.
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
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        eprintln!("counter oracle {mode}: 3 prefixes exact ages + gated params/moments");
    }
}

#[test]
fn overflow_malformed_and_cancel_leave_owners_unchanged() {
    let cancel = CancelToken::new();
    let train = TrainConfig {
        cap_max: 3,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: 0,
        ..Default::default()
    };
    let layout = SeedLayout::for_points(2, &train).unwrap();
    let mut means = vec![Vector3::zeros(); 3];
    let mut quats = vec![[0.; 4]; 3];
    let mut scales = vec![Vector3::zeros(); 3];
    for i in 0..2 {
        means[i] = Vector3::new(0., 0., -2.);
        quats[i] = [1., 0., 0., 0.];
        scales[i] = Vector3::new(-2., -2., -2.);
    }
    let mut model = ReferenceSplatModel::try_from_seed(
        SeedInitialization {
            layout,
            means,
            quats_wxyz: quats,
            scales_log: scales,
            opacities_logit: vec![0., 1., 0.],
            features_dc: vec![Vector3::zeros(); 3],
            features_sh: vec![],
            rng_draws: 0,
        },
        &train,
        u64::MAX,
        &cancel,
    )
    .unwrap();
    let overflow = NativeFp32StepLifecycle::from_imported(
        &model,
        vec![0.; 3 * 14],
        vec![0.; 3 * 14],
        vec![i32::MAX, 0, 0],
        vec![0; 3],
        vec![0.; 3],
        0,
        u64::MAX,
        &cancel,
    )
    .unwrap();
    assert!(
        overflow
            .optimizer()
            .candidate_pre_step_ages(&cancel)
            .is_err()
    );
    assert!(NativeFp32Optimizer::new(&model, 1, &cancel).is_err());
    assert!(NativeFp32StepLifecycle::fresh(&model, 1, &cancel).is_err());
    let mut life = NativeFp32StepLifecycle::fresh(&model, u64::MAX, &cancel).unwrap();
    let before = life.owner_fingerprint();
    let zeros3 = vec![Vector3::zeros(); 3];
    let zeros_q = vec![[0_f32; 4]; 3];
    let zeros_f = vec![0_f32; 3];
    let mut grad = NativeModelGradients::bind_raw(
        model.tensors(),
        2,
        layout.color_basis,
        layout.splat_color_space,
        ReferenceModelTensors {
            means: &zeros3,
            quats_wxyz: &zeros_q,
            scales_log: &zeros3,
            opacities_logit: &zeros_f,
            features_dc: &zeros3,
            features_sh: &[],
        },
        u64::MAX,
        &cancel,
    )
    .unwrap();
    let stop = CancelToken::new();
    stop.request(CancelReason::User);
    let cfg = NativeFp32UpdateConfig {
        scalar_step: 1,
        per_splat_steps: true,
        plain_color_extent: spirula_train::NativePlainColorExtent::ActiveRows,
        scale_agnostic: true,
        color_trust: false,
        linear: false,
        zero_grad: true,
        reg_rendered_only: false,
        lr_means: 1e-4,
        lr_quats: 1e-3,
        lr_scales: 5e-3,
        lr_opacities: 5e-2,
        lr_dc: 2.5e-3,
        lr_sh: 1e-4,
        lr_sb: 7e-4,
        grad_scale: 0.5,
        eps_tr: 1e-4,
        max_gauss_ratio: 4.,
        scale_reg: 0.1,
        mcmc_opacity_reg: 0.05,
        mcmc_scale_reg: 0.02,
        erank_reg: 0.1,
        erank_s3: 0.05,
        quat_norm_reg: 0.1,
        dc_reg: 0.01,
        sh_reg: 0.01,
        max_screen_size: 0.3,
        screen_penalty: 1.5,
    };
    assert!(
        life.update_cpu(
            &mut model,
            &mut grad,
            &[0.1, 0.1, 0.],
            cfg,
            NativeUpdateBudget::default(),
            &stop,
            None,
        )
        .is_err()
    );
    assert_eq!(life.owner_fingerprint(), before);
    assert!(
        life.update_cpu(
            &mut model,
            &mut grad,
            &[0.1, 0.1, 0.],
            cfg,
            NativeUpdateBudget {
                max_host_bytes: 1,
                max_gpu_bytes: u64::MAX,
            },
            &cancel,
            None,
        )
        .is_err()
    );
    assert_eq!(life.owner_fingerprint(), before);
}

#[test]
fn candidate_ages_staging_counted_in_host_budget() {
    let cancel = CancelToken::new();
    let train = TrainConfig {
        cap_max: 3,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: 0,
        ..Default::default()
    };
    let layout = SeedLayout::for_points(2, &train).unwrap();
    let mut means = vec![Vector3::zeros(); 3];
    let mut quats = vec![[0.; 4]; 3];
    let mut scales = vec![Vector3::zeros(); 3];
    for i in 0..2 {
        means[i] = Vector3::new(0., 0., -2.);
        quats[i] = [1., 0., 0., 0.];
        scales[i] = Vector3::new(-2., -2., -2.);
    }
    let make_model = || {
        ReferenceSplatModel::try_from_seed(
            SeedInitialization {
                layout,
                means: means.clone(),
                quats_wxyz: quats.clone(),
                scales_log: scales.clone(),
                opacities_logit: vec![0., 1., 0.],
                features_dc: vec![Vector3::zeros(); 3],
                features_sh: vec![],
                rng_draws: 0,
            },
            &train,
            u64::MAX,
            &cancel,
        )
        .unwrap()
    };
    let make_grad = |model: &ReferenceSplatModel| {
        let zeros3 = vec![Vector3::zeros(); 3];
        let zeros_q = vec![[0_f32; 4]; 3];
        let zeros_f = vec![0_f32; 3];
        NativeModelGradients::bind_raw(
            model.tensors(),
            2,
            layout.color_basis,
            layout.splat_color_space,
            ReferenceModelTensors {
                means: &zeros3,
                quats_wxyz: &zeros_q,
                scales_log: &zeros3,
                opacities_logit: &zeros_f,
                features_dc: &zeros3,
                features_sh: &[],
            },
            u64::MAX,
            &cancel,
        )
        .unwrap()
    };
    let mut probe_model = make_model();
    let mut probe_life = NativeFp32StepLifecycle::fresh(&probe_model, u64::MAX, &cancel).unwrap();
    let mut probe_grad = make_grad(&probe_model);
    let peak = probe_life
        .update_cpu(
            &mut probe_model,
            &mut probe_grad,
            &[0.1, 0.1, 0.],
            minimal_cfg(1),
            NativeUpdateBudget::default(),
            &cancel,
            None,
        )
        .unwrap()
        .host_peak_bytes;
    let staging =
        NativeFp32Optimizer::candidate_ages_staging_bytes(probe_life.steps().len()).unwrap();
    assert!(peak >= staging);
    let mut model = make_model();
    let mut life = NativeFp32StepLifecycle::fresh(&model, u64::MAX, &cancel).unwrap();
    let mut grad = make_grad(&model);
    let before = life.owner_fingerprint();
    let model_before = rows(model.tensors());
    // Budget that would fit if candidate ages staging were omitted from host_peak.
    assert!(
        life.update_cpu(
            &mut model,
            &mut grad,
            &[0.1, 0.1, 0.],
            minimal_cfg(1),
            NativeUpdateBudget {
                max_host_bytes: peak - staging,
                max_gpu_bytes: u64::MAX,
            },
            &cancel,
            None,
        )
        .is_err()
    );
    assert_eq!(life.owner_fingerprint(), before);
    assert_eq!(rows(model.tensors()), model_before);
    assert_eq!(life.logical_step(), 0);
}

#[test]
fn logical_step_max_refuses_update_before_dispatch_without_mutating_owners() {
    // from_imported may hold i32::MAX; next logical must fail before any pack/dispatch
    // so a successful publish cannot be followed by bump overflow.
    let cancel = CancelToken::new();
    let train = TrainConfig {
        cap_max: 3,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: 0,
        ..Default::default()
    };
    let layout = SeedLayout::for_points(2, &train).unwrap();
    let mut means = vec![Vector3::zeros(); 3];
    let mut quats = vec![[0.; 4]; 3];
    let mut scales = vec![Vector3::zeros(); 3];
    for i in 0..2 {
        means[i] = Vector3::new(0., 0., -2.);
        quats[i] = [1., 0., 0., 0.];
        scales[i] = Vector3::new(-2., -2., -2.);
    }
    let mut model = ReferenceSplatModel::try_from_seed(
        SeedInitialization {
            layout,
            means,
            quats_wxyz: quats,
            scales_log: scales,
            opacities_logit: vec![0., 1., 0.],
            features_dc: vec![Vector3::zeros(); 3],
            features_sh: vec![],
            rng_draws: 0,
        },
        &train,
        u64::MAX,
        &cancel,
    )
    .unwrap();
    let mut life = NativeFp32StepLifecycle::from_imported(
        &model,
        vec![0.; 3 * 14],
        vec![0.; 3 * 14],
        vec![0; 3],
        vec![0; 3],
        vec![0.; 3],
        i32::MAX,
        u64::MAX,
        &cancel,
    )
    .unwrap();
    assert_eq!(life.logical_step(), i32::MAX);
    let before = life.owner_fingerprint();
    let model_before = rows(model.tensors());
    let zeros3 = vec![Vector3::zeros(); 3];
    let zeros_q = vec![[0_f32; 4]; 3];
    let zeros_f = vec![0_f32; 3];
    let mut grad = NativeModelGradients::bind_raw(
        model.tensors(),
        2,
        layout.color_basis,
        layout.splat_color_space,
        ReferenceModelTensors {
            means: &zeros3,
            quats_wxyz: &zeros_q,
            scales_log: &zeros3,
            opacities_logit: &zeros_f,
            features_dc: &zeros3,
            features_sh: &[],
        },
        u64::MAX,
        &cancel,
    )
    .unwrap();
    // Wrapping i32::MAX+1 must never be used for scalar_step comparison or dispatch.
    let cfg = NativeFp32UpdateConfig {
        scalar_step: i32::MAX.wrapping_add(1),
        per_splat_steps: true,
        plain_color_extent: spirula_train::NativePlainColorExtent::ActiveRows,
        scale_agnostic: true,
        color_trust: false,
        linear: false,
        zero_grad: true,
        reg_rendered_only: false,
        lr_means: 1e-4,
        lr_quats: 1e-3,
        lr_scales: 5e-3,
        lr_opacities: 5e-2,
        lr_dc: 2.5e-3,
        lr_sh: 1e-4,
        lr_sb: 7e-4,
        grad_scale: 0.5,
        eps_tr: 1e-4,
        max_gauss_ratio: 4.,
        scale_reg: 0.1,
        mcmc_opacity_reg: 0.05,
        mcmc_scale_reg: 0.02,
        erank_reg: 0.1,
        erank_s3: 0.05,
        quat_norm_reg: 0.1,
        dc_reg: 0.01,
        sh_reg: 0.01,
        max_screen_size: 0.3,
        screen_penalty: 1.5,
    };
    assert!(
        life.update_cpu(
            &mut model,
            &mut grad,
            &[0.1, 0.1, 0.],
            cfg,
            NativeUpdateBudget::default(),
            &cancel,
            None,
        )
        .is_err()
    );
    assert_eq!(life.owner_fingerprint(), before);
    assert_eq!(rows(model.tensors()), model_before);
    if let Some(mut ctx) = gpu() {
        assert!(
            life.update_gpu(
                &mut ctx,
                &mut model,
                &mut grad,
                &[0.1, 0.1, 0.],
                cfg,
                NativeUpdateBudget::default(),
                &cancel,
            )
            .is_err()
        );
        assert_eq!(life.owner_fingerprint(), before);
        assert_eq!(rows(model.tensors()), model_before);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }
}

#[test]
fn gpu_pre_step_failure_settle_retry_and_owner_equality() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let c = capture();
    let train = TrainConfig {
        cap_max: c["capacity"].as_i64().unwrap() as i32,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: c["sh"].as_i64().unwrap() as i32,
        sb_lobes: c["sb"].as_i64().unwrap() as i32,
        ..Default::default()
    };
    let layout = SeedLayout::for_points(c["count"].as_u64().unwrap() as usize, &train).unwrap();
    let mut model =
        ReferenceSplatModel::try_from_seed(seed(&c, "input", layout), &train, u64::MAX, &cancel)
            .unwrap();
    let mut life = NativeFp32StepLifecycle::from_imported(
        &model,
        rows(tensors(&seed(&c, "m1", layout))),
        rows(tensors(&seed(&c, "m2", layout))),
        ints(&c["steps_initial"]),
        uints(&c["visits"]),
        vec![0.; layout.capacity],
        0,
        u64::MAX,
        &cancel,
    )
    .unwrap();
    let mut grad = NativeModelGradients::bind_raw(
        model.tensors(),
        layout.count,
        layout.color_basis,
        layout.splat_color_space,
        tensors(&seed(&c, "grad", layout)),
        u64::MAX,
        &cancel,
    )
    .unwrap();
    let radii = floats(&c["radii"]);
    let config = settings(&c, 1);
    let before = life.owner_fingerprint();
    let model_before = rows(model.tensors());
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
            life.update_gpu(
                &mut ctx, &mut model, &mut grad, &radii, config, budget, &cancel
            )
            .is_err()
        );
        assert_eq!(life.owner_fingerprint(), before);
        assert_eq!(rows(model.tensors()), model_before);
    }
    let stop = CancelToken::new();
    stop.request(CancelReason::User);
    assert!(
        life.update_gpu(
            &mut ctx,
            &mut model,
            &mut grad,
            &radii,
            config,
            NativeUpdateBudget::default(),
            &stop
        )
        .is_err()
    );
    assert_eq!(life.owner_fingerprint(), before);
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(4096),
        current_bytes: Some(0),
        budget_bytes: Some(4095),
    });
    assert!(
        life.update_gpu(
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
    assert_eq!(life.owner_fingerprint(), before);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_submit_error();
    assert!(
        life.update_gpu(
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
    assert_eq!(life.owner_fingerprint(), before);
    ctx.inject_next_wait_timeout();
    assert!(
        life.update_gpu(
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
    assert_eq!(life.owner_fingerprint(), before);
    assert!(ctx.retained_submission_count() > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    // Accepted timeout settled: retry must age once, not double.
    life.update_gpu(
        &mut ctx,
        &mut model,
        &mut grad,
        &radii,
        config,
        NativeUpdateBudget::default(),
        &cancel,
    )
    .unwrap();
    assert_eq!(
        life.steps(),
        ints(&c["prefixes"][0]["steps_after_update"]).as_slice()
    );
    assert_eq!(life.logical_step(), 1);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn schedule_admit_requires_lifecycle_for_per_splat() {
    let cancel = CancelToken::new();
    let train = TrainConfig {
        cap_max: 4,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: 1,
        quantization_level: 0,
        use_fused_proj_bwd_optim: false,
        use_per_splat_bias_correction: true,
        split_batch: false,
        num_iterations: 8,
        max_steps: Some(4),
        ..Default::default()
    };
    let model = {
        use spirula_io::colmap::{ColmapPoint3D, ColmapPoints3D};
        ReferenceSplatModel::initialize(
            &ColmapPoints3D {
                points: vec![ColmapPoint3D {
                    point3d_id: 1,
                    xyz: [0., 0., -2.],
                    rgb: [100, 100, 100],
                    error: 0.,
                    track: vec![],
                }],
            },
            &train,
            u64::MAX,
            &cancel,
        )
        .unwrap()
    };
    assert!(resolve_admitted_native_fp32_update(&train, &model, 1., 0, &cancel).is_err());
    let life = NativeFp32StepLifecycle::fresh(&model, u64::MAX, &cancel).unwrap();
    let (schedule, update) =
        resolve_admitted_native_fp32_update_with_lifecycle(&train, &model, 1., &life, &cancel)
            .unwrap();
    assert!(update.per_splat_steps);
    assert_eq!(update.scalar_step, 1);
    assert_eq!(schedule.logical_step, 0);
    let scalar = TrainConfig {
        use_per_splat_bias_correction: false,
        ..train
    };
    assert!(
        resolve_admitted_native_fp32_update_with_lifecycle(&scalar, &model, 1., &life, &cancel)
            .is_err()
    );
}

fn initialized_model(train: &TrainConfig) -> ReferenceSplatModel {
    use spirula_io::colmap::{ColmapPoint3D, ColmapPoints3D};
    ReferenceSplatModel::initialize(
        &ColmapPoints3D {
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
        },
        train,
        u64::MAX,
        &CancelToken::new(),
    )
    .unwrap()
}

#[test]
fn gpu_level1_transfers_active_rows_and_advances_padding_ages() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let case = capture();
    let train = TrainConfig {
        cap_max: case["capacity"].as_i64().unwrap() as i32,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: case["sh"].as_i64().unwrap() as i32,
        sb_lobes: case["sb"].as_i64().unwrap() as i32,
        ..Default::default()
    };
    let layout = SeedLayout::for_points(case["count"].as_u64().unwrap() as usize, &train).unwrap();
    let mut model =
        ReferenceSplatModel::try_from_seed(seed(&case, "input", layout), &train, u64::MAX, &cancel)
            .unwrap();
    let ages = ints(&case["steps_initial"]);
    let mut life = NativeFp32StepLifecycle::from_imported(
        &model,
        rows(tensors(&seed(&case, "m1", layout))),
        rows(tensors(&seed(&case, "m2", layout))),
        ages.clone(),
        uints(&case["visits"]),
        vec![0.; layout.capacity],
        0,
        u64::MAX,
        &cancel,
    )
    .unwrap();
    let mut grad = NativeModelGradients::bind_raw(
        model.tensors(),
        layout.count,
        layout.color_basis,
        layout.splat_color_space,
        tensors(&seed(&case, "grad", layout)),
        u64::MAX,
        &cancel,
    )
    .unwrap();
    let mut quant = spirula_train::Level1QuantStorage::for_model_layout(model.layout()).unwrap();
    let radii = floats(&case["radii"]);
    let config = settings(&case, 1);
    let before = life.owner_fingerprint();
    let before_quant = quant.sh_adam_packed().to_vec();
    ctx.inject_next_submit_error();
    assert!(
        life.update_gpu_level1(
            &mut ctx,
            &mut model,
            &mut grad,
            &radii,
            config,
            NativeUpdateBudget::default(),
            &cancel,
            &mut quant,
        )
        .is_err()
    );
    assert_eq!(life.owner_fingerprint(), before);
    assert_eq!(quant.sh_adam_packed(), before_quant);
    let start = ctx.work_counters();
    life.update_gpu_level1(
        &mut ctx,
        &mut model,
        &mut grad,
        &radii,
        config,
        NativeUpdateBudget::default(),
        &cancel,
        &mut quant,
    )
    .unwrap();
    let work = ctx.work_counters().since(start);
    let row_bytes = (4 * (14 + layout.color_basis.row_floats()) + 4) * 4;
    assert_eq!(work.readback_bytes, (layout.count * row_bytes) as u64);
    assert_eq!(work.upload_bytes, work.readback_bytes + 128);
    let advanced_ages: Vec<_> = ages.iter().map(|age| age + 1).collect();
    assert_eq!(life.steps(), advanced_ages);
    assert_eq!(life.logical_step(), 1);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn lifecycle_schedule_drives_three_gpu_steps_with_full_capacity_ages() {
    use spirula_core::{CameraPose, OpenCvDistortion, PinholeCamera};
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let train = TrainConfig {
        cap_max: 8,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: 2,
        sb_lobes: 0,
        scale_init: Some(0.3),
        sh_degree_warmup_every: 1,
        quantization_level: 0,
        use_fused_proj_bwd_optim: false,
        use_per_splat_bias_correction: true,
        split_batch: false,
        use_scale_agnostic_mean: true,
        num_iterations: 6,
        max_steps: Some(3),
        opacity_reg: 0.05,
        scale_reg: 0.02,
        opacity_reg_decay_power: 2.,
        scale_reg_decay_power: 2.,
        ..Default::default()
    };
    let mut model = initialized_model(&train);
    let layout = model.layout();
    let mut life = NativeFp32StepLifecycle::fresh(&model, u64::MAX, &cancel).unwrap();
    assert!(life.steps().iter().all(|s| *s == 0));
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
    let options = NativeRenderOptions::default();
    let target = vec![[0.05_f32; 3]; 96];
    let mut means = Vec::new();
    for _ in 0..3 {
        let (schedule, mut update) =
            resolve_admitted_native_fp32_update_with_lifecycle(&train, &model, 1., &life, &cancel)
                .unwrap();
        assert_eq!(schedule.logical_step, life.logical_step());
        assert!(update.per_splat_steps);
        let request = NativeRenderRequest::try_new(
            camera,
            model.tensors(),
            layout.count(),
            layout.basis().activate_sh(schedule.active_sh),
            layout.color_space(),
            RenderThresholds {
                alpha_cutoff: 1. / 255.,
                ..Default::default()
            },
            &cancel,
        )
        .unwrap();
        let forward = NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).unwrap();
        let rgb: Vec<_> = forward
            .image()
            .pixels
            .iter()
            .map(|p| p.rgb.map(|v| v as f32))
            .collect();
        let caller = 64_u64 << 20;
        let loss_live =
            forward.retained_host_bytes() + ((rgb.capacity() + target.capacity()) * 12) as u64;
        let loss = native_rgb_loss_gpu(
            &mut ctx,
            NativeRgbLossInput {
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
            },
            NativeRgbLossBudget {
                max_host_bytes: caller - loss_live,
                ..Default::default()
            },
            &cancel,
        )
        .unwrap();
        let mut grad = NativeRenderer::backward_gpu(
            &mut ctx,
            &request,
            &forward,
            &loss.gradients,
            options,
            &cancel,
        )
        .unwrap();
        let radii: Vec<f32> = forward.normalized_radii().collect();
        let live = forward.retained_host_bytes()
            + loss.retained_host_bytes
            + (radii.capacity() * 4 + rgb.capacity() * 12 + target.capacity() * 12) as u64;
        update.zero_grad = true;
        let before_ages = life.steps().to_vec();
        life.update_gpu(
            &mut ctx,
            &mut model,
            &mut grad,
            &radii,
            update,
            NativeUpdateBudget {
                max_host_bytes: caller - live,
                ..Default::default()
            },
            &cancel,
        )
        .unwrap();
        assert_eq!(life.steps().len(), layout.capacity());
        for (old, new) in before_ages.iter().zip(life.steps()) {
            assert_eq!(*new, old + 1);
        }
        means.push(model.tensors().means[..layout.count() * 3].to_vec());
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }
    assert_eq!(life.logical_step(), 3);
    assert_ne!(means[0], means[1]);
    assert_ne!(means[1], means[2]);
    eprintln!(
        "lifecycle GPU consumer: 3 steps, capacity ages={:?}, means changed",
        life.steps()
    );
}

#[test]
fn sh4_sb8_preflight_accounts_counters_without_hidden_clone() {
    let cancel = CancelToken::new();
    let train = TrainConfig {
        cap_max: 4,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: 4,
        sb_lobes: 8,
        ..Default::default()
    };
    let layout = SeedLayout::for_points(2, &train).unwrap();
    let d = 14 + layout.color_basis.row_floats();
    let mut means = vec![Vector3::zeros(); 4];
    let mut quats = vec![[0.; 4]; 4];
    let mut scales = vec![Vector3::zeros(); 4];
    for i in 0..2 {
        means[i] = Vector3::new(0., 0., -2.);
        quats[i] = [1., 0., 0., 0.];
        scales[i] = Vector3::new(-2., -2., -2.);
    }
    let model = ReferenceSplatModel::try_from_seed(
        SeedInitialization {
            layout,
            means,
            quats_wxyz: quats,
            scales_log: scales,
            opacities_logit: vec![0.; 4],
            features_dc: vec![Vector3::zeros(); 4],
            features_sh: vec![0.; 4 * (d - 14)],
            rng_draws: 0,
        },
        &train,
        u64::MAX,
        &cancel,
    )
    .unwrap();
    let life = NativeFp32StepLifecycle::fresh(&model, u64::MAX, &cancel).unwrap();
    let retained = life.retained_host_bytes().unwrap();
    let ages = life.optimizer().candidate_pre_step_ages(&cancel).unwrap();
    assert_eq!(ages, vec![1, 1, 1, 1]);
    let staging = NativeFp32Optimizer::candidate_ages_staging_bytes(ages.capacity()).unwrap();
    assert_eq!(
        retained,
        life.optimizer().retained_host_bytes() + 64 + staging
    );
    // Staging ages is O(capacity), not a whole model/moment clone.
    assert!(staging < retained / 4);
    let Some(mut ctx) = gpu() else { return };
    let bias = capture_native_device_bias(
        &mut ctx,
        &ages[..layout.count],
        NativeUpdateBudget::default(),
        &cancel,
    )
    .unwrap();
    assert!(bias.retained_host_bytes() > 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}
