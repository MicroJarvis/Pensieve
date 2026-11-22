//! S09.1/S09.2 focused gates for the GPU-resident optimizer loop.
use nalgebra::Vector3;
use serde_json::Value;
use spirula_core::{CancelToken, ErrorCode, ReferenceModelTensors, TrainConfig};
use spirula_gpu::{
    AffineU32Params, BufferDesc, BufferUsage, CapabilityRequest, GpuContext, ResourceLabel,
};
use spirula_render::NativeModelGradients;
use spirula_train::{
    NativeFp32Optimizer, NativeFp32UpdateConfig, NativeResidentLoop, NativeUpdateBounds,
    NativeUpdateBudget, ReferenceSplatModel, SeedInitialization, SeedLayout,
    resident_update_publish,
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
fn first_case() -> Value {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-fp32.json"
    ))
    .unwrap();
    fixture["cases"].as_array().unwrap()[0].clone()
}
fn host() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(c) => Some(c),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "GPU required {e:?}"
            );
            None
        }
    }
}
fn bound(
    model: &ReferenceSplatModel,
    layout: SeedLayout,
    seed: &SeedInitialization,
) -> NativeModelGradients {
    NativeModelGradients::bind_raw(
        model.tensors(),
        layout.count,
        layout.color_basis,
        layout.splat_color_space,
        tensors(seed),
        u64::MAX,
        &CancelToken::new(),
    )
    .unwrap()
}
fn check(actual: &[f32], expected: &[f32], name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name} len");
    for (j, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let error = (a - b).abs();
        assert!(
            a.is_finite() && error <= 2e-5 + 3e-5 * b.abs(),
            "{name}[{j}]:{a} != {b}, diff{error}"
        );
    }
}
fn opt_rows(state: &NativeFp32Optimizer) -> (Vec<f32>, Vec<f32>) {
    (state.first().to_vec(), state.second().to_vec())
}

#[test]
fn contract_and_peak_helpers() {
    assert_eq!(NativeResidentLoop::contract(), "native-resident-loop-v1");
    let c = first_case();
    let (model, _) = model(&c);
    let peak = NativeResidentLoop::resident_gpu_peak_bytes(&model).unwrap();
    let packed = NativeUpdateBounds::for_model(&model).unwrap().packed_bytes;
    assert!(peak >= 3 * packed);
}

#[test]
fn one_step_resident_matches_staged_gpu_and_cpu() {
    let Some(mut ctx) = host() else { return };
    let c = first_case();
    let cancel = CancelToken::new();
    let radii = floats(&c["radii"]);
    let config = settings(&c);

    let (mut cpu_model, layout) = model(&c);
    let mut cpu_grad = bound(&cpu_model, layout, &seed(&c, "grad", layout));
    let mut cpu = NativeFp32Optimizer::from_parts(
        &cpu_model,
        rows(tensors(&seed(&c, "m1", layout))),
        rows(tensors(&seed(&c, "m2", layout))),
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
    cpu.update_cpu(
        &mut cpu_model,
        &mut cpu_grad,
        &radii,
        config,
        NativeUpdateBudget::default(),
        &cancel,
    )
    .unwrap();

    let (mut staged_model, _) = model(&c);
    let mut staged_grad = bound(&staged_model, layout, &seed(&c, "grad", layout));
    let mut staged = NativeFp32Optimizer::from_parts(
        &staged_model,
        rows(tensors(&seed(&c, "m1", layout))),
        rows(tensors(&seed(&c, "m2", layout))),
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
    staged
        .update_gpu(
            &mut ctx,
            &mut staged_model,
            &mut staged_grad,
            &radii,
            config,
            NativeUpdateBudget::default(),
            &cancel,
        )
        .unwrap();

    let (mut res_model, _) = model(&c);
    let mut res_grad = bound(&res_model, layout, &seed(&c, "grad", layout));
    let mut res = NativeFp32Optimizer::from_parts(
        &res_model,
        rows(tensors(&seed(&c, "m1", layout))),
        rows(tensors(&seed(&c, "m2", layout))),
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
    let (report, stats) = resident_update_publish(
        &mut ctx,
        &mut res,
        &mut res_model,
        &mut res_grad,
        &radii,
        config,
        NativeUpdateBudget::default(),
        &cancel,
    )
    .unwrap();
    assert!(report.continuable);
    assert!(report.wrote_device_state);
    assert_eq!(stats.full_state_uploads, 1);
    assert_eq!(stats.readbacks, 1);
    assert!(stats.submits >= 2);
    assert!(stats.waits >= 2);

    check(
        &rows(res_model.tensors()),
        &rows(cpu_model.tensors()),
        "resident-vs-cpu-param",
    );
    check(
        &rows(res_model.tensors()),
        &rows(staged_model.tensors()),
        "resident-vs-staged-param",
    );
    let (rm1, rm2) = opt_rows(&res);
    let (cm1, cm2) = opt_rows(&cpu);
    let (sm1, sm2) = opt_rows(&staged);
    check(&rm1, &cm1, "resident-vs-cpu-m1");
    check(&rm2, &cm2, "resident-vs-cpu-m2");
    check(&rm1, &sm1, "resident-vs-staged-m1");
    check(&rm2, &sm2, "resident-vs-staged-m2");
    eprintln!(
        "S09.1 one-step ok cold_bind_ms≈n/a(helper); wall_ms={:.3}; uploads={} readbacks={}",
        report.wall_ms, stats.uploads, stats.readbacks
    );
}

#[test]
fn two_step_warm_no_full_state_reupload_matches_cpu() {
    check_two_step_resident_update(false);
}

#[test]
fn gpu_produced_gradients_feed_warm_update_without_host_round_trip() {
    check_two_step_resident_update(true);
}

fn check_two_step_resident_update(use_device_gradients: bool) {
    let Some(mut ctx) = host() else { return };
    let c = first_case();
    let cancel = CancelToken::new();
    let radii = floats(&c["radii"]);
    let mut config = settings(&c);

    // CPU reference: two diagnostic steps with fixed ages (kernel diagnostic).
    let (mut cpu_model, layout) = model(&c);
    let mut cpu_grad = bound(&cpu_model, layout, &seed(&c, "grad", layout));
    let mut next_grad = seed(&c, "grad", layout);
    next_grad.means[0].x += 0.25;
    let mut cpu = NativeFp32Optimizer::from_parts(
        &cpu_model,
        rows(tensors(&seed(&c, "m1", layout))),
        rows(tensors(&seed(&c, "m2", layout))),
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
    for round in 0..2 {
        if round > 0 {
            let next_tensors = if use_device_gradients {
                tensors(&next_grad)
            } else {
                gt(&cpu_grad)
            };
            cpu_grad = NativeModelGradients::bind_raw(
                cpu_model.tensors(),
                layout.count,
                layout.color_basis,
                layout.splat_color_space,
                next_tensors,
                u64::MAX,
                &cancel,
            )
            .unwrap();
        }
        config.scalar_step = c["step"].as_i64().unwrap() as i32 + round;
        cpu.update_cpu(
            &mut cpu_model,
            &mut cpu_grad,
            &radii,
            config,
            NativeUpdateBudget::default(),
            &cancel,
        )
        .unwrap();
    }

    let (mut model_r, layout) = model(&c);
    let mut grad = bound(&model_r, layout, &seed(&c, "grad", layout));
    let mut opt = NativeFp32Optimizer::from_parts(
        &model_r,
        rows(tensors(&seed(&c, "m1", layout))),
        rows(tensors(&seed(&c, "m2", layout))),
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
    config.scalar_step = c["step"].as_i64().unwrap() as i32;
    let baseline = ctx.resource_accounting().current_bytes;
    let mut loop_ = NativeResidentLoop::bind(
        &mut ctx,
        &opt,
        &model_r,
        &grad,
        &radii,
        config,
        NativeUpdateBudget::default(),
        &cancel,
    )
    .unwrap();
    let cold = loop_.cold_bind_ms().unwrap();
    let after_bind = loop_.transfer_stats();
    assert_eq!(after_bind.full_state_uploads, 1);
    assert_eq!(after_bind.upload_bytes, loop_.packed_bytes());
    let initial_generation = loop_.device_model_generation();
    let r1 = loop_
        .update(
            &mut ctx,
            &opt,
            &model_r,
            config,
            NativeUpdateBudget::default(),
            &cancel,
        )
        .unwrap();
    config.scalar_step = c["step"].as_i64().unwrap() as i32 + 1;
    let before_warm = loop_.transfer_stats();
    let r2 = if use_device_gradients {
        let generation = loop_.device_model_generation();
        let row_width = 14 + layout.color_basis.row_floats();
        let words = (layout.count * row_width) as u32;
        let bytes: Vec<u8> = rows(tensors(&next_grad))
            .into_iter()
            .take(words as usize)
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut buffer = |name, size, usage| {
            ctx.create_buffer(BufferDesc {
                label: ResourceLabel::parse(name).unwrap(),
                size,
                usage,
            })
            .unwrap()
        };
        let input = buffer(
            "spirula:train:buffer:test-gradient-input",
            bytes.len() as u64,
            BufferUsage::STORAGE_COPY,
        );
        let output = buffer(
            "spirula:train:buffer:test-gradient-output",
            bytes.len() as u64,
            BufferUsage::STORAGE_COPY,
        );
        let params = buffer(
            "spirula:train:buffer:test-gradient-params",
            16,
            BufferUsage::UNIFORM_UPLOAD,
        );
        let undersized = buffer(
            "spirula:train:buffer:test-gradient-undersized",
            4,
            BufferUsage::STORAGE_COPY,
        );
        let run_update = |loop_: &mut NativeResidentLoop, ctx: &mut GpuContext, token, handle| {
            loop_.update_from_device_gradients(
                ctx,
                token,
                handle,
                config,
                NativeUpdateBudget::default(),
                &cancel,
            )
        };
        let before_invalid = ctx.resource_accounting().current_bytes;
        assert!(run_update(&mut loop_, &mut ctx, generation, &undersized).is_err());
        assert_eq!(ctx.resource_accounting().current_bytes, before_invalid);
        assert_eq!(ctx.pending_resource_counts().commands, 0);
        assert!(loop_.continuable());
        let after_invalid = loop_.transfer_stats();
        assert_eq!(after_invalid.submits, before_warm.submits);

        let producer = ctx.obtain_affine_u32_pipeline(0).unwrap();
        ctx.upload_buffer(&input, 0, &bytes).unwrap();
        ctx.upload_buffer(&params, 0, &AffineU32Params::new(1, 0, words).as_bytes())
            .unwrap();
        ctx.dispatch_affine_u32(&producer, &params, &input, &output, words)
            .unwrap();
        let pending_commands = ctx.pending_resource_counts().commands;
        assert_eq!(
            run_update(&mut loop_, &mut ctx, generation, &output)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidState
        );
        assert_eq!(ctx.pending_resource_counts().commands, pending_commands);
        let produced = ctx.submit().unwrap();
        assert_eq!(
            run_update(&mut loop_, &mut ctx, initial_generation, &output)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidState
        );
        assert_eq!(loop_.transfer_stats(), after_invalid);

        let report = run_update(&mut loop_, &mut ctx, generation, &output).unwrap();
        let stats = report.stats;
        assert_eq!(stats.upload_bytes - after_invalid.upload_bytes, 128);
        assert_eq!(stats.submits - after_invalid.submits, 1);
        assert_eq!(stats.waits - after_invalid.waits, 1);
        assert_eq!(stats.readbacks, after_invalid.readbacks);
        assert_ne!(loop_.device_model_generation(), generation);
        assert!(run_update(&mut loop_, &mut ctx, generation, &output).is_err());
        assert_eq!(loop_.transfer_stats(), stats);
        ctx.wait(produced, Some(std::time::Duration::from_secs(30)))
            .unwrap();
        report
    } else {
        loop_
            .update(
                &mut ctx,
                &opt,
                &model_r,
                config,
                NativeUpdateBudget::default(),
                &cancel,
            )
            .unwrap()
    };
    let after_warm = loop_.transfer_stats();
    assert_eq!(
        after_warm.full_state_uploads, before_warm.full_state_uploads,
        "warm step must not re-upload full optimizer pack"
    );
    assert_eq!(after_warm.gradient_uploads, 0);
    assert!(
        after_warm.upload_bytes - before_warm.upload_bytes < 1024,
        "warm step should upload only the 128B uniform, not the pack"
    );
    assert!(
        after_warm.upload_bytes - before_warm.upload_bytes < after_bind.upload_bytes,
        "warm upload must be smaller than cold full-state upload"
    );
    loop_
        .publish_to_host(&mut ctx, &mut opt, &mut model_r, &mut grad, config, &cancel)
        .unwrap();
    check(
        &rows(model_r.tensors()),
        &rows(cpu_model.tensors()),
        "2step-resident-vs-cpu-param",
    );
    let (rm1, rm2) = opt_rows(&opt);
    let (cm1, cm2) = opt_rows(&cpu);
    check(&rm1, &cm1, "2step-resident-vs-cpu-m1");
    check(&rm2, &cm2, "2step-resident-vs-cpu-m2");
    let final_stats = loop_.transfer_stats();
    drop(loop_);
    assert_eq!(
        ctx.resource_accounting().current_bytes,
        baseline,
        "resident drop must reclaim GPU bytes"
    );
    eprintln!(
        "S09.1 two-step ok cold_ms={cold:.3} warm1_ms={:.3} warm2_ms={:.3} uploads={} readbacks={}",
        r1.wall_ms, r2.wall_ms, final_stats.uploads, final_stats.readbacks
    );
}

#[test]
fn identity_stale_and_budget_reject_before_dispatch() {
    let Some(mut ctx) = host() else { return };
    let c = first_case();
    let cancel = CancelToken::new();
    let (model_a, layout) = model(&c);
    let grad = bound(&model_a, layout, &seed(&c, "grad", layout));
    let opt = NativeFp32Optimizer::from_parts(
        &model_a,
        rows(tensors(&seed(&c, "m1", layout))),
        rows(tensors(&seed(&c, "m2", layout))),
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
    let config = settings(&c);
    assert!(
        NativeResidentLoop::bind(
            &mut ctx,
            &opt,
            &model_a,
            &grad,
            &radii,
            config,
            NativeUpdateBudget {
                max_host_bytes: 1,
                max_gpu_bytes: u64::MAX,
            },
            &cancel,
        )
        .is_err()
    );
    assert!(
        NativeResidentLoop::bind(
            &mut ctx,
            &opt,
            &model_a,
            &grad,
            &radii,
            config,
            NativeUpdateBudget {
                max_host_bytes: u64::MAX,
                max_gpu_bytes: 1,
            },
            &cancel,
        )
        .is_err()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    let mut model_live = model_a;
    let mut grad_live = grad;
    let mut opt_live = opt;
    let mut loop_ = NativeResidentLoop::bind(
        &mut ctx,
        &opt_live,
        &model_live,
        &grad_live,
        &radii,
        config,
        NativeUpdateBudget::default(),
        &cancel,
    )
    .unwrap();
    loop_
        .update(
            &mut ctx,
            &opt_live,
            &model_live,
            config,
            NativeUpdateBudget::default(),
            &cancel,
        )
        .unwrap();
    loop_
        .publish_to_host(
            &mut ctx,
            &mut opt_live,
            &mut model_live,
            &mut grad_live,
            config,
            &cancel,
        )
        .unwrap();
    // commit rotates host model identity; further resident update must reject.
    assert!(
        loop_
            .update(
                &mut ctx,
                &opt_live,
                &model_live,
                config,
                NativeUpdateBudget::default(),
                &cancel,
            )
            .is_err(),
        "post-publish identity drift must reject without re-bind"
    );
    drop(loop_);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn cancel_pre_write_retry_and_post_write_restore() {
    let Some(mut ctx) = host() else { return };
    let c = first_case();
    let cancel = CancelToken::new();
    let (mut model_r, layout) = model(&c);
    let mut grad = bound(&model_r, layout, &seed(&c, "grad", layout));
    let mut opt = NativeFp32Optimizer::from_parts(
        &model_r,
        rows(tensors(&seed(&c, "m1", layout))),
        rows(tensors(&seed(&c, "m2", layout))),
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
    let config = settings(&c);
    let baseline = ctx.resource_accounting().current_bytes;

    let canceled = CancelToken::new();
    canceled.request(spirula_core::CancelReason::User);
    assert!(
        NativeResidentLoop::bind(
            &mut ctx,
            &opt,
            &model_r,
            &grad,
            &radii,
            config,
            NativeUpdateBudget::default(),
            &canceled,
        )
        .is_err()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, baseline);

    let mut loop_ = NativeResidentLoop::bind(
        &mut ctx,
        &opt,
        &model_r,
        &grad,
        &radii,
        config,
        NativeUpdateBudget::default(),
        &cancel,
    )
    .unwrap();
    let snap = loop_.snapshot(&mut ctx, &cancel).unwrap();

    // Pre-dispatch OOM: continuable, retryable.
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(4096),
        current_bytes: Some(0),
        budget_bytes: Some(4095),
    });
    assert!(
        loop_
            .update(
                &mut ctx,
                &opt,
                &model_r,
                config,
                NativeUpdateBudget::default(),
                &cancel,
            )
            .is_err()
    );
    assert!(loop_.continuable(), "pre-write OOM must remain continuable");
    assert!(!loop_.device_state_dirty());

    // Successful update, then post-write wait timeout → non-continuable.
    loop_
        .update(
            &mut ctx,
            &opt,
            &model_r,
            config,
            NativeUpdateBudget::default(),
            &cancel,
        )
        .unwrap();
    assert!(loop_.device_state_dirty());
    // Inject wait timeout on the next update after dispatch has written.
    ctx.inject_next_wait_timeout();
    // Need a second step so dispatch runs then wait fails.
    // First re-patch grads so the second update is meaningful.
    loop_
        .write_gradients(&mut ctx, &opt, &model_r, &grad, &cancel)
        .unwrap();
    let err = loop_
        .update(
            &mut ctx,
            &opt,
            &model_r,
            config,
            NativeUpdateBudget::default(),
            &cancel,
        )
        .expect_err("wait timeout");
    let _ = err;
    if ctx.retained_submission_count() > 0 {
        let _ = ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)));
    }
    assert!(
        !loop_.continuable(),
        "post-dispatch wait fault must mark non-continuable"
    );
    assert!(
        loop_
            .update(
                &mut ctx,
                &opt,
                &model_r,
                config,
                NativeUpdateBudget::default(),
                &cancel,
            )
            .is_err(),
        "must refuse update while non-continuable"
    );

    // Restore from pre-update snapshot; host remains unpublished until publish.
    let before_restore = loop_.transfer_stats();
    loop_.restore(&mut ctx, &snap, &cancel).unwrap();
    let after_restore = loop_.transfer_stats();
    assert_eq!(
        after_restore.full_state_uploads - before_restore.full_state_uploads,
        1
    );
    assert_eq!(
        after_restore.upload_bytes - before_restore.upload_bytes,
        loop_.packed_bytes()
    );
    assert!(loop_.continuable());
    assert!(!loop_.device_state_dirty());
    let r = loop_
        .update(
            &mut ctx,
            &opt,
            &model_r,
            config,
            NativeUpdateBudget::default(),
            &cancel,
        )
        .unwrap();
    assert!(r.continuable);
    loop_
        .publish_to_host(&mut ctx, &mut opt, &mut model_r, &mut grad, config, &cancel)
        .unwrap();
    drop(loop_);
    assert_eq!(ctx.resource_accounting().current_bytes, baseline);
    eprintln!("S09.2 cancel/OOM/timeout/restore ok");
}

#[test]
fn submit_fault_before_write_stays_continuable() {
    let Some(mut ctx) = host() else { return };
    let c = first_case();
    let cancel = CancelToken::new();
    let (model_r, layout) = model(&c);
    let grad = bound(&model_r, layout, &seed(&c, "grad", layout));
    let opt = NativeFp32Optimizer::from_parts(
        &model_r,
        rows(tensors(&seed(&c, "m1", layout))),
        rows(tensors(&seed(&c, "m2", layout))),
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
    let config = settings(&c);
    let mut loop_ = NativeResidentLoop::bind(
        &mut ctx,
        &opt,
        &model_r,
        &grad,
        &radii,
        config,
        NativeUpdateBudget::default(),
        &cancel,
    )
    .unwrap();
    // Force submit failure: inject on bind-like path is hard mid-update;
    // inject_next_submit_error fails the submit after dispatch → non-continuable.
    // Separate path: Validation inject on create_buffer (params) is pre-write.
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::Validation);
    assert!(
        loop_
            .update(
                &mut ctx,
                &opt,
                &model_r,
                config,
                NativeUpdateBudget::default(),
                &cancel,
            )
            .is_err()
    );
    assert!(loop_.continuable());
    // Retry succeeds.
    loop_
        .update(
            &mut ctx,
            &opt,
            &model_r,
            config,
            NativeUpdateBudget::default(),
            &cancel,
        )
        .unwrap();
    drop(loop_);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}
