use serde_json::Value;
use spirula_core::{CancelReason, CancelToken, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_train::{
    NativeFp32Optimizer, NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossWeights,
    NativeStepScheduleInput, NativeUpdateBudget, ReferenceSplatModel, native_rgb_loss_gpu,
    resolve_admitted_native_fp32_update, resolve_native_step_schedule, scheduled_lr,
};

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-step-schedule.json"
    ))
    .unwrap()
}
fn bits(v: &Value) -> f32 {
    f32::from_bits(v.as_u64().unwrap() as u32)
}
fn opt_bits(v: &Value) -> Option<f32> {
    if v.is_null() { None } else { Some(bits(v)) }
}
fn close(a: f32, b: f32) {
    // Zero and subnormal schedules must not disappear inside an absolute gate.
    // Host libm / original compiler pow may differ by a few f32 ULPs.
    let ulps = a.to_bits().abs_diff(b.to_bits());
    assert!(
        a.is_finite()
            && b.is_finite()
            && a.is_sign_negative() == b.is_sign_negative()
            && ulps <= 4
            && (a == 0.) == (b == 0.),
        "{a} != {b} ulps={ulps}"
    );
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

fn config_from_case(c: &Value) -> TrainConfig {
    let mut cfg = TrainConfig {
        num_iterations: c["num_iterations"].as_i64().unwrap() as i32,
        max_steps: c["max_steps"].as_i64().map(|v| v as i32),
        means_lr: bits(&c["means_lr"]),
        means_lr_final: opt_bits(&c["means_lr_final"]),
        use_scale_agnostic_mean: c["use_scale_agnostic_mean"] == true,
        sh_degree_warmup_every: c["sh_degree_warmup_every"].as_i64().unwrap() as i32,
        opacity_reg_decay_power: bits(&c["opacity_reg_decay_power"]),
        scale_reg_decay_power: bits(&c["scale_reg_decay_power"]),
        ..Default::default()
    };
    let o = &c["input_optimizer"];
    macro_rules! read_fields {
        ($($field:ident),+ $(,)?) => { $(cfg.$field = bits(&o[stringify!($field)]);)+ };
    }
    read_fields!(
        scales_lr,
        quats_lr,
        opacities_lr,
        features_dc_lr,
        features_sh_lr,
        features_sb_lr,
        opacity_reg,
        scale_reg,
        erank_reg,
        erank_reg_s3,
        quat_norm_reg,
        dc_reg,
        sh_reg,
        max_gauss_ratio,
        scale_regularization_weight,
        max_screen_size,
        max_screen_size_penalty
    );
    cfg.scales_lr_final = opt_bits(&o["scales_lr_final"]);
    cfg.reg_rendered_only = o["reg_rendered_only"].as_bool().unwrap();
    match c["name"].as_str().unwrap() {
        "scales_final_none" => cfg.scales_lr_final = None,
        "fp32_scalar_effective" => {
            cfg.quantization_level = 0;
            cfg.use_fused_proj_bwd_optim = false;
            cfg.use_per_splat_bias_correction = false;
            cfg.split_batch = false;
        }
        _ => {}
    }
    cfg
}

#[test]
fn original_build_step_config_and_scheduled_lr_match_cpu() {
    use sha2::{Digest, Sha256};
    let f = fixture();
    assert_eq!(f["schema"], "spirula.native_step_schedule.v1");
    assert_eq!(
        f["provenance"]["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    assert_eq!(f["provenance"]["verified_archived_source_files"], 1837);
    let dependencies = f["provenance"]["non_system_dependencies_sha256"]
        .as_object()
        .unwrap();
    assert!(dependencies.contains_key("<source>/src/app/TrainerCore.h"));
    assert!(dependencies.keys().all(|k| k.starts_with("<source>/")
        || k.starts_with("<build>/")
        || k.starts_with("<sdk>/")));
    for (key, bytes) in [
        (
            "observer_sha256",
            include_bytes!("../../../tools/native-step-schedule-golden/main.cpp").as_slice(),
        ),
        (
            "build_script_sha256",
            include_bytes!("../../../tools/native-step-schedule-golden/build.py").as_slice(),
        ),
    ] {
        assert_eq!(f["provenance"][key], format!("{:x}", Sha256::digest(bytes)));
    }
    let cancel = CancelToken::new();
    let bundle = spirula_io::oracle_manifest::OracleBundle::open(
        &spirula_io::fixtures::default_fixture_root().join("oracle/seed-config-step-v1"),
        spirula_io::oracle_manifest::OracleBudget::default(),
    )
    .unwrap();
    for step in bundle.steps() {
        let record = bundle.step_record(step).unwrap();
        assert_eq!(record, f["capture"]["cases"][step.ordinal]);
        let c = &record;
        if c["kind"] == "scheduled_lr" {
            let got = scheduled_lr(
                c["step"].as_i64().unwrap() as i32,
                c["slr_horizon"].as_i64().unwrap() as i32,
                bits(&c["slr_lr"]),
                opt_bits(&c["slr_final"]),
                c["slr_warmup"].as_i64().map(|v| v as i32),
            );
            close(got, bits(&c["scheduled_lr"]));
            continue;
        }
        let cfg = config_from_case(c);
        let input = NativeStepScheduleInput {
            config: &cfg,
            train_frame_scale: bits(&c["train_frame_scale"]),
            splat_linear: c["splat_linear"] == true,
            logical_step: c["step"].as_i64().unwrap() as i32,
            stored_sh_degree: 4,
        };
        let schedule = resolve_native_step_schedule(input, &cancel).unwrap();
        assert_eq!(
            schedule.lr_horizon,
            c["lr_horizon"].as_i64().unwrap() as i32
        );
        assert_eq!(
            schedule.active_sh_uncapped,
            c["active_sh_uncapped"].as_i64().unwrap() as i32
        );
        assert_eq!(
            schedule.active_sh,
            schedule.active_sh_uncapped.min(input.stored_sh_degree)
        );
        let o = &c["optim"];
        let u = schedule.update;
        close(u.lr_means, bits(&o["lr_means"]));
        close(u.lr_quats, bits(&o["lr_quats"]));
        close(u.lr_scales, bits(&o["lr_scales"]));
        close(u.lr_opacities, bits(&o["lr_opacities"]));
        close(u.lr_dc, bits(&o["lr_dc"]));
        close(u.lr_sh, bits(&o["lr_sh"]));
        close(u.lr_sb, bits(&o["lr_sb"]));
        close(u.eps_tr, bits(&o["eps_tr"]));
        close(u.mcmc_opacity_reg, bits(&o["mcmc_opacity_reg"]));
        close(u.mcmc_scale_reg, bits(&o["mcmc_scale_reg"]));
        close(u.max_gauss_ratio, bits(&o["max_gauss_ratio"]));
        close(u.scale_reg, bits(&o["scale_reg"]));
        close(u.erank_reg, bits(&o["erank_reg"]));
        close(u.erank_s3, bits(&o["erank_s3"]));
        close(u.quat_norm_reg, bits(&o["quat_norm_reg"]));
        close(u.dc_reg, bits(&o["dc_reg"]));
        close(u.sh_reg, bits(&o["sh_reg"]));
        close(u.max_screen_size, bits(&o["max_screen_size"]));
        close(u.screen_penalty, bits(&o["screen_penalty"]));
        assert_eq!(u.scale_agnostic, o["scale_agnostic"] == true);
        assert_eq!(u.color_trust, o["color_trust"] == true);
        assert_eq!(u.linear, o["linear"] == true);
        assert_eq!(u.per_splat_steps, o["per_splat_steps"] == true);
        assert_eq!(u.reg_rendered_only, o["reg_rendered_only"] == true);
        assert_eq!(
            schedule.quantization_level,
            o["quantization_level"].as_i64().unwrap() as i32
        );
        assert_eq!(
            schedule.use_fused_proj_bwd_optim,
            o["use_fused_proj_bwd_optim"] == true
        );
        assert_eq!(schedule.split_batch, o["split_batch"] == true);
        assert_eq!(u.scalar_step, input.logical_step + 1);
    }
}

fn admit_base<'a>(config: &'a TrainConfig) -> NativeStepScheduleInput<'a> {
    NativeStepScheduleInput {
        config,
        train_frame_scale: 1.,
        splat_linear: false,
        logical_step: 0,
        stored_sh_degree: 3,
    }
}

#[test]
fn malformed_cancel_and_runtime_admission_boundaries() {
    let cancel = CancelToken::new();
    let cfg = TrainConfig {
        cap_max: 8,
        min_init_fraction: 0.,
        quantization_level: 0,
        use_fused_proj_bwd_optim: false,
        use_per_splat_bias_correction: false,
        split_batch: false,
        ..Default::default()
    };
    let model = initialized_model(&cfg);
    let (sched, upd) = resolve_admitted_native_fp32_update(&cfg, &model, 1., 0, &cancel).unwrap();
    assert_eq!(upd.scalar_step, 1);
    assert_eq!(sched.active_sh, 0);

    assert!(
        resolve_native_step_schedule(
            NativeStepScheduleInput {
                train_frame_scale: 0.,
                ..admit_base(&cfg)
            },
            &cancel
        )
        .is_err()
    );
    assert!(
        resolve_native_step_schedule(
            NativeStepScheduleInput {
                logical_step: -1,
                ..admit_base(&cfg)
            },
            &cancel
        )
        .is_err()
    );
    assert!(
        resolve_native_step_schedule(
            NativeStepScheduleInput {
                logical_step: i32::MAX,
                ..admit_base(&cfg)
            },
            &cancel
        )
        .is_err()
    );
    let mut bad_iters = cfg.clone();
    bad_iters.num_iterations = 0;
    assert!(resolve_native_step_schedule(admit_base(&bad_iters), &cancel).is_err());
    let mut bad_lr = cfg.clone();
    bad_lr.means_lr = f32::NAN;
    assert!(resolve_native_step_schedule(admit_base(&bad_lr), &cancel).is_err());
    // Default production flags resolve mathematically but are not admitted.
    let production = TrainConfig::default();
    let prod = resolve_native_step_schedule(admit_base(&production), &cancel).unwrap();
    assert!(prod.quantization_level != 0 || prod.use_per_splat_bias_correction);
    assert!(resolve_admitted_native_fp32_update(&production, &model, 1., 0, &cancel).is_err());
    for primitive in ["2dgs", "opaque-triangle", "bogus"] {
        let bad = TrainConfig {
            primitive: primitive.to_owned(),
            ..cfg.clone()
        };
        assert!(resolve_admitted_native_fp32_update(&bad, &model, 1., 0, &cancel).is_err());
    }
    // FT6: fused request is admitted on the scalar FP32 path (explicit split).
    let mut fused_ok = cfg.clone();
    fused_ok.use_fused_proj_bwd_optim = true;
    let (sched_fused, _) =
        resolve_admitted_native_fp32_update(&fused_ok, &model, 1., 0, &cancel).unwrap();
    assert!(sched_fused.use_fused_proj_bwd_optim);
    for field in ["quantized", "birth", "split", "negative", "nonfinite"] {
        let mut bad = cfg.clone();
        match field {
            "quantized" => bad.quantization_level = 1,
            "birth" => bad.use_per_splat_bias_correction = true,
            "split" => bad.split_batch = true,
            "negative" => bad.features_dc_lr = -1.,
            "nonfinite" => bad.scales_lr_final = Some(f32::INFINITY),
            _ => unreachable!(),
        }
        assert!(
            resolve_admitted_native_fp32_update(&bad, &model, 1., 0, &cancel).is_err(),
            "{field}"
        );
    }
    assert!(
        resolve_native_step_schedule(
            NativeStepScheduleInput {
                stored_sh_degree: 99,
                ..admit_base(&cfg)
            },
            &cancel
        )
        .is_err()
    );
    let linear_cfg = TrainConfig {
        splat_color_is_linear: Some(true),
        ..cfg.clone()
    };
    let linear_model = initialized_model(&linear_cfg);
    let (_, linear) =
        resolve_admitted_native_fp32_update(&cfg, &linear_model, 1., 0, &cancel).unwrap();
    assert!(linear.linear && linear.color_trust);
    let stop = CancelToken::new();
    stop.request(CancelReason::User);
    assert!(resolve_native_step_schedule(admit_base(&cfg), &stop).is_err());
    assert!(resolve_admitted_native_fp32_update(&cfg, &model, 1., 0, &stop).is_err());
}

fn initialized_model(train: &TrainConfig) -> ReferenceSplatModel {
    use spirula_io::colmap::{ColmapPoint3D, ColmapPoints3D};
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
    ReferenceSplatModel::initialize(&points, train, u64::MAX, &CancelToken::new()).unwrap()
}

#[test]
fn resolved_schedule_drives_two_gpu_update_steps_with_active_sh() {
    use spirula_core::{CameraPose, OpenCvDistortion, PinholeCamera};
    use spirula_render::{
        NativeRenderOptions, NativeRenderRequest, NativeRenderer, RenderThresholds,
    };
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
        use_per_splat_bias_correction: false,
        split_batch: false,
        use_scale_agnostic_mean: true,
        num_iterations: 4,
        max_steps: Some(2),
        opacity_reg: 0.05,
        scale_reg: 0.02,
        opacity_reg_decay_power: 2.,
        scale_reg_decay_power: 2.,
        ..Default::default()
    };
    let mut run = |mode: &str| {
        let mut model = initialized_model(&train);
        let layout = model.layout();
        let mut state = NativeFp32Optimizer::new(&model, u64::MAX, &cancel).unwrap();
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
        let mut means_snapshots = Vec::new();
        let mut sh_used = Vec::new();
        let initial_update = resolve_admitted_native_fp32_update(&train, &model, 1., 0, &cancel)
            .unwrap()
            .1;
        for logical in [0_i32, 1] {
            let (schedule, mut update) =
                resolve_admitted_native_fp32_update(&train, &model, 1., logical, &cancel).unwrap();
            if mode == "freeze_lr" {
                update.lr_means = initial_update.lr_means;
            }
            if mode == "freeze_regs" {
                update.mcmc_opacity_reg = initial_update.mcmc_opacity_reg;
                update.mcmc_scale_reg = initial_update.mcmc_scale_reg;
            }
            let active_sh = if mode == "freeze_sh" {
                0
            } else {
                schedule.active_sh
            };
            sh_used.push(active_sh);
            assert_eq!(update.scalar_step, logical + 1);
            let request = NativeRenderRequest::try_new(
                camera,
                model.tensors(),
                layout.count(),
                layout.basis().activate_sh(active_sh),
                layout.color_space(),
                RenderThresholds {
                    alpha_cutoff: 1. / 255.,
                    ..Default::default()
                },
                &cancel,
            )
            .unwrap();
            let forward =
                NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).unwrap();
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
            let mut upd = update;
            upd.zero_grad = true;
            state
                .update_gpu(
                    &mut ctx,
                    &mut model,
                    &mut grad,
                    &radii,
                    upd,
                    NativeUpdateBudget {
                        max_host_bytes: caller - live,
                        ..Default::default()
                    },
                    &cancel,
                )
                .unwrap();
            means_snapshots.push(model.tensors().means[..layout.count() * 3].to_vec());
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
        assert_eq!(
            sh_used,
            if mode == "freeze_sh" {
                vec![0, 0]
            } else {
                vec![0, 1]
            }
        );
        assert_ne!(means_snapshots[0], means_snapshots[1]);
        // Distinct admitted LRs at the two logical steps must change the update.
        let s0 = resolve_admitted_native_fp32_update(&train, &model, 1., 0, &cancel)
            .unwrap()
            .1;
        let s1 = resolve_admitted_native_fp32_update(&train, &model, 1., 1, &cancel)
            .unwrap()
            .1;
        assert_ne!(s0.lr_means.to_bits(), s1.lr_means.to_bits());
        assert_ne!(s0.eps_tr.to_bits(), s1.eps_tr.to_bits());
        eprintln!(
            "schedule-driven GPU steps {mode}: active_sh={sh_used:?}, lr0={}, lr1={}",
            s0.lr_means, s1.lr_means
        );
        (
            model.tensors().means.to_vec(),
            model.tensors().features_sh.to_vec(),
            model.tensors().opacities_logit.to_vec(),
            model.tensors().scales_log.to_vec(),
        )
    };
    let baseline = run("resolved");
    let frozen_lr = run("freeze_lr");
    let frozen_sh = run("freeze_sh");
    let frozen_regs = run("freeze_regs");
    assert_ne!(
        baseline.0, frozen_lr.0,
        "LR scheduling must affect actual means"
    );
    assert_ne!(
        baseline.1, frozen_sh.1,
        "active SH scheduling must affect actual higher coefficients"
    );
    assert_ne!(
        baseline.2, frozen_regs.2,
        "opacity-reg decay must affect actual opacity"
    );
    assert_ne!(
        baseline.3, frozen_regs.3,
        "scale-reg decay must affect actual scales"
    );
}

#[test]
fn strict_oracle_gate_does_not_accept_zeroed_epsilon() {
    // The old mixed 2e-5 absolute gate accepted these corrupted outputs.
    for value in [1e-6_f32, 1e-8, 1e-40] {
        assert!((0. - value).abs() <= 2e-5 + 3e-5 * value.abs());
        assert!(std::panic::catch_unwind(|| close(0., value)).is_err());
    }
}
