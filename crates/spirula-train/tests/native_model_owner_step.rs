use std::path::PathBuf;

use spirula_core::{CancelReason, CancelToken, ErrorCode, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    BoundedSamplerTraceSink, DatasetSummary, GpuCapabilitySnapshot,
    NATIVE_MODEL_OWNER_STEP_CONTRACT, NativeModelOwnerBudgets, NativeModelOwnerStep,
    TrainPlanRequest, resolve_train_plan,
};

fn dataset() -> spirula_io::ParsedDataset {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap()
}

fn owner_config() -> TrainConfig {
    TrainConfig {
        num_iterations: 4,
        max_steps: Some(4),
        sh_degree: 1,
        sb_lobes: 0,
        cap_max: 32,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: true,
        quantization_level: 0,
        use_fused_proj_bwd_optim: false,
        use_per_splat_bias_correction: true,
        split_batch: false,
        progressive_resolution: false,
        progressive_splat_budget: false,
        scale_init: Some(0.3),
        use_ppisp: false,
        use_bilateral_grid: false,
        use_bilateral_grid_for_geometry: false,
        ..Default::default()
    }
}

fn plan_for(
    prepared: &PreparedDataset,
    config: TrainConfig,
    gpu: GpuCapabilitySnapshot,
) -> spirula_train::TrainPlan {
    let dataset = prepared.dataset();
    let mut request = TrainPlanRequest::new(
        config,
        DatasetSummary {
            dataset_id: prepared.identity().digest.clone(),
            train_images: dataset.split.train.len() as u64,
            eval_images: dataset.split.eval.len() as u64,
            validation_images: dataset.split.validation.len() as u64,
            point_count: dataset.points.num() as u64,
            max_width: dataset.frames.iter().map(|f| f.width).max().unwrap(),
            max_height: dataset.frames.iter().map(|f| f.height).max().unwrap(),
        },
        Some(gpu.clone()),
    );
    if !gpu.is_synthetic_host_test() {
        request = request.with_production_gpu_guard();
    }
    resolve_train_plan(&request).unwrap()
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

fn make_owner(
    gpu: &GpuCapabilitySnapshot,
    budgets: NativeModelOwnerBudgets,
) -> NativeModelOwnerStep {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = owner_config();
    let plan = plan_for(&prepared, config.clone(), gpu.clone());
    NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        budgets,
        &cancel,
    )
    .unwrap()
}

fn gate(actual: &[f32], reference: &[f32], label: &str) {
    assert_eq!(actual.len(), reference.len(), "{label} len");
    let mut worst = 0.0_f32;
    for (i, (a, r)) in actual.iter().zip(reference).enumerate() {
        let tol = 2e-5 + 3e-5 * r.abs();
        let err = (a - r).abs();
        worst = worst.max(err);
        assert!(
            err <= tol,
            "{label}[{i}] actual={a} ref={r} err={err} tol={tol}"
        );
    }
    eprintln!("{label}: worst abs err {worst}");
}

#[test]
fn prepared_colmap_owner_constructs_and_rejects_unsupported_modes() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut bad = owner_config();
    bad.primitive = "2dgs".into();
    let plan = plan_for(&prepared, owner_config(), gpu.clone());
    let err = NativeModelOwnerStep::try_new(
        plan,
        bad,
        prepared.clone(),
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .err()
    .expect("primitive rejection");
    assert_eq!(err.code(), ErrorCode::UnimplementedOption);

    // Matching plan.config + TrainConfig identity must construct.
    let matched = NativeModelOwnerStep::try_new(
        plan_for(&prepared, owner_config(), gpu.clone()),
        owner_config(),
        prepared.clone(),
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .expect("matching plan/config identity");
    assert!((matched.loss_weights().rgb.rgb_l1 - 0.8).abs() < 1e-6);
    assert!((matched.loss_weights().ssim_lambda - 0.2).abs() < 1e-6);
    assert!((matched.loss_weights().blur_tolerance - 1.5).abs() < 1e-6);

    // The engine's positive pixel threshold overrides the explicit scale count.
    // This fixture is 64x48: threshold 1 resolves FOUR scales, now admitted.
    let mut auto_multi = owner_config();
    auto_multi.loss_scale_min_pixels = 1;
    let multi_owner = NativeModelOwnerStep::try_new(
        plan_for(&prepared, auto_multi.clone(), gpu.clone()),
        auto_multi,
        prepared.clone(),
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .expect("automatic multi-scale must construct once S06 admits 1..=4");
    assert_eq!(
        spirula_train::effective_loss_scales(
            multi_owner.loss_weights().num_loss_scales,
            multi_owner.loss_weights().loss_scale_min_pixels,
            64,
            48
        ),
        4
    );

    // Even when both policies resolve to one scale here, the admitted policy
    // cannot be replaced by a different supplied configuration.
    let mut disabled_auto = owner_config();
    disabled_auto.loss_scale_min_pixels = 0;
    let error = NativeModelOwnerStep::try_new(
        plan_for(&prepared, owner_config(), gpu.clone()),
        disabled_auto,
        prepared.clone(),
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .err()
    .expect("scale policy is part of admitted loss identity");
    assert_eq!(error.code(), ErrorCode::IntegrityMismatch);

    // External identity counterexample: valid plan admits default L1+.2 blur, but
    // a separate L2-only/no-SSIM TrainConfig must reject before initialization.
    let plan = plan_for(&prepared, owner_config(), gpu.clone());
    let mut l2_only = owner_config();
    l2_only.l1_weight = 0.0;
    l2_only.l2_weight = 1.0;
    l2_only.ssim_lambda = 0.0;
    let err = NativeModelOwnerStep::try_new(
        plan,
        l2_only,
        prepared.clone(),
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .err()
    .expect("loss plan/config mismatch");
    assert_eq!(err.code(), ErrorCode::IntegrityMismatch);
    assert!(
        format!("{err:?}").contains("loss") || format!("{err}").contains("loss"),
        "mismatch must cite loss identity: {err}"
    );

    let mut fused = owner_config();
    fused.use_fused_proj_bwd_optim = true;
    let plan = plan_for(&prepared, fused.clone(), gpu.clone());
    let fused_owner = NativeModelOwnerStep::try_new(
        plan,
        fused.clone(),
        prepared.clone(),
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .expect("FT6 admits fused=true with explicit-split execution");
    assert!(fused.use_fused_proj_bwd_optim);
    drop(fused_owner);

    let mut progressive = owner_config();
    progressive.progressive_resolution = true;
    let plan = plan_for(&prepared, owner_config(), gpu.clone());
    assert!(
        NativeModelOwnerStep::try_new(
            plan,
            progressive,
            prepared.clone(),
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            Default::default(),
            &cancel
        )
        .is_err()
    );

    let plan = plan_for(&prepared, owner_config(), gpu);
    let mut other = prepared.dataset().clone();
    other.frames[0].c2w[0] += 0.05;
    let changed = PreparedDataset::prepare(other, &cancel).unwrap();
    let err = NativeModelOwnerStep::try_new(
        plan,
        owner_config(),
        changed,
        Default::default(),
        Default::default(),
        &cancel,
    )
    .err()
    .expect("identity mismatch");
    assert_eq!(err.code(), ErrorCode::IntegrityMismatch);
}

#[test]
fn native_owner_rejects_initialization_schedule_and_update_outside_plan_identity() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let config = owner_config();
    let plan = plan_for(
        &prepared,
        config.clone(),
        GpuCapabilitySnapshot::host_test(),
    );
    type ConfigChange = (&'static str, fn(&mut TrainConfig));
    let changes: [ConfigChange; 15] = [
        ("scale_init", |c| c.scale_init = Some(0.6)),
        ("scale_init_unset", |c| c.scale_init = None),
        ("opacity_init", |c| c.opacity_init = Some(0.4)),
        ("cap_max", |c| c.cap_max = 64),
        ("sh_degree", |c| c.sh_degree = 2),
        ("means_lr", |c| c.means_lr *= 2.0),
        ("features_sh_lr", |c| c.features_sh_lr *= 2.0),
        ("max_steps", |c| c.max_steps = Some(8)),
        ("num_iterations", |c| c.num_iterations = 8),
        ("opacity_reg", |c| c.opacity_reg = 0.4),
        ("reg_rendered_only", |c| {
            c.reg_rendered_only = !c.reg_rendered_only
        }),
        ("splat_color_is_linear", |c| {
            c.splat_color_is_linear = Some(true)
        }),
        ("background_color", |c| c.background_color = [0.1; 3]),
        ("background_signed_zero", |c| c.background_color[0] = -0.0),
        ("save_eval_images", |c| {
            c.save_eval_images = !c.save_eval_images
        }),
    ];
    for (field, change) in changes {
        let mut other = config.clone();
        change(&mut other);
        let error = NativeModelOwnerStep::try_new(
            plan.clone(),
            other,
            prepared.clone(),
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            NativeModelOwnerBudgets::default(),
            &cancel,
        )
        .err()
        .unwrap_or_else(|| {
            panic!("{field} outside the signed plan must reject before initialization")
        });
        assert_eq!(
            error.code(),
            ErrorCode::IntegrityMismatch,
            "{field}: {error}"
        );
        assert_eq!(
            error.context_value(spirula_core::ContextKey::Field),
            Some("plan.config"),
            "{field}: {error}"
        );
    }
}

#[test]
fn native_owner_binds_materialized_config_instead_of_reexpanding_input() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let mut input = owner_config();
    input.use_ppisp = true;
    let unexpanded = plan_for(&prepared, input.clone(), GpuCapabilitySnapshot::host_test());
    let mut request = TrainPlanRequest::new(
        input.clone(),
        unexpanded.dataset,
        Some(GpuCapabilitySnapshot::host_test()),
    );
    request.preset = "synthetic".into();
    request.materialize_strategy = true;
    let plan = resolve_train_plan(&request).unwrap();
    let effective = spirula_core::LoadedTrainConfig::parse(&plan.config)
        .unwrap()
        .config;
    assert!(input.use_ppisp);
    assert!(!effective.use_ppisp);
    let construct = |config| {
        NativeModelOwnerStep::try_new(
            plan.clone(),
            config,
            prepared.clone(),
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            NativeModelOwnerBudgets::default(),
            &cancel,
        )
    };
    let error = construct(input)
        .err()
        .expect("raw preset input differs from resolved config");
    assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
    let owner = construct(effective).expect("materialized config is the executable identity");
    assert_eq!(owner.plan().digest, plan.digest);
    assert_eq!(owner.lifecycle().logical_step(), 0);
    assert_eq!(owner.sampler().cursor, 0);
}

#[test]
fn host_budget_rejection_at_construction() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let plan = plan_for(
        &prepared,
        owner_config(),
        GpuCapabilitySnapshot::host_test(),
    );
    let err = NativeModelOwnerStep::try_new(
        plan,
        owner_config(),
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets {
            max_host_bytes: 1024,
            max_gpu_bytes: 1 << 20,
        },
        &cancel,
    )
    .err()
    .expect("tiny host budget");
    assert!(matches!(
        err.code(),
        ErrorCode::AllocationFailed | ErrorCode::ValueOutOfRange
    ));
}

#[test]
fn one_real_gpu_step_and_cpu_bias_reference() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut gpu_owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    let mut cpu_owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    assert_eq!(gpu_owner.contract(), NATIVE_MODEL_OWNER_STEP_CONTRACT);
    assert_eq!(gpu_owner.lifecycle().logical_step(), 0);
    assert_eq!(gpu_owner.sampler().cursor, 0);
    let lw = gpu_owner.loss_weights();
    assert!((lw.rgb.rgb_l1 - 0.8).abs() < 1e-6);
    assert_eq!(lw.rgb.rgb_l2, 0.0);
    assert!((lw.ssim_lambda - 0.2).abs() < 1e-6);
    assert!((lw.blur_tolerance - 1.5).abs() < 1e-6);

    let bias = cpu_owner
        .capture_next_device_bias(&mut ctx, &cancel)
        .unwrap();
    let cpu = cpu_owner.execute_cpu(Some(&bias), &cancel).unwrap();
    let gpu_step = gpu_owner.execute_gpu(&mut ctx, &cancel).unwrap();

    assert_eq!(gpu_step.committed_trace_steps, 1);
    assert_eq!(gpu_step.lifecycle_logical_step, 1);
    assert_eq!(gpu_step.sampler_cursor, 1);
    assert_eq!(cpu.sampler_cursor, 1);
    assert_eq!(cpu.lifecycle_logical_step, 1);
    assert_eq!(gpu_step.frame_index, cpu.frame_index);
    assert!(gpu_step.loss_value.is_finite());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    let layout = gpu_owner.model().layout();
    let n = layout.count() * (14 + layout.basis().row_floats());
    let flatten = |means: &[nalgebra::Vector3<f32>]| -> Vec<f32> {
        means[..layout.count()]
            .iter()
            .flat_map(|v| [v.x, v.y, v.z])
            .collect()
    };
    gate(
        &flatten(gpu_owner.model().tensors().means),
        &flatten(cpu_owner.model().tensors().means),
        "means",
    );
    gate(
        &gpu_owner.lifecycle().optimizer().first()[..n],
        &cpu_owner.lifecycle().optimizer().first()[..n],
        "m1",
    );
    gate(
        &gpu_owner.lifecycle().optimizer().second()[..n],
        &cpu_owner.lifecycle().optimizer().second()[..n],
        "m2",
    );
    assert_eq!(gpu_owner.lifecycle().steps(), cpu_owner.lifecycle().steps());
    eprintln!(
        "owner GPU↔CPU(device-bias) one step: frame={} loss_gpu={:.6} loss_cpu={:.6}",
        gpu_step.frame_index, gpu_step.loss_value, cpu.loss_value
    );
}

#[test]
fn owner_schedule_uses_prepared_frame_scale_when_auto_scale_is_enabled() {
    let cancel = CancelToken::new();
    let mut parsed = dataset();
    parsed.train_frame_scale = 2.5;
    let prepared = PreparedDataset::prepare(parsed, &cancel).unwrap();
    for auto_scale_poses in [false, true] {
        let config = TrainConfig {
            auto_scale_poses,
            means_lr: 0.002,
            use_scale_agnostic_mean: false,
            scale_reg: 0.075,
            scale_reg_decay_power: 0.0,
            ..owner_config()
        };
        let plan = plan_for(
            &prepared,
            config.clone(),
            GpuCapabilitySnapshot::host_test(),
        );
        let owner = NativeModelOwnerStep::try_new(
            plan,
            config.clone(),
            prepared.clone(),
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            Default::default(),
            &cancel,
        )
        .unwrap();
        let schedule = owner.peek_next_training_schedule(&cancel).unwrap();
        let expected_scale = if auto_scale_poses { 2.5 } else { 1.0 };
        assert_eq!(
            schedule.step.update.lr_means,
            config.means_lr * expected_scale
        );
        assert_eq!(
            schedule.step.update.mcmc_scale_reg,
            config.scale_reg / expected_scale
        );
    }
}

#[test]
fn owner_sampler_snapshot_captures_the_last_committed_step() {
    let cancel = CancelToken::new();
    let mut owner = make_owner(
        &GpuCapabilitySnapshot::host_test(),
        NativeModelOwnerBudgets::default(),
    );
    let first = owner.execute_cpu(None, &cancel).unwrap();
    let (schedule, view, trace) = owner.sampler_snapshot(1 << 20, &cancel).unwrap().restore();
    let second = owner.execute_cpu(None, &cancel).unwrap();
    assert_eq!(trace.committed_step(), first.committed_trace_steps);
    assert_eq!(view.epoch, first.sampler_epoch);
    assert_eq!(view.cursor, first.sampler_cursor);
    assert_eq!(view.remaining(), 0);
    let (_, next) = schedule.prepare_next_epoch(1 << 20, &cancel).unwrap();
    assert_eq!(next.peek(), Some(second.frame_index));
    assert_eq!(next.epoch, second.sampler_epoch);
}

#[test]
fn two_gpu_steps_progress_ages_and_sampler_once_each() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    let before = owner.lifecycle().steps().to_vec();
    let first = owner.execute_gpu(&mut ctx, &cancel).unwrap();
    let mid = owner.lifecycle().steps().to_vec();
    let second = owner.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(first.committed_trace_steps, 1);
    assert_eq!(second.committed_trace_steps, 2);
    assert_eq!(owner.lifecycle().logical_step(), 2);
    assert_eq!(owner.committed_trace_steps(), 2);
    for (a, b) in before.iter().zip(&mid) {
        assert_eq!(*b, a + 1);
    }
    for (a, b) in mid.iter().zip(owner.lifecycle().steps()) {
        assert_eq!(*b, a + 1);
    }
    // tiny-colmap has one train frame; the second step must wrap the epoch.
    assert!(
        second.sampler_epoch > first.sampler_epoch
            || (second.sampler_epoch == first.sampler_epoch
                && second.sampler_cursor > first.sampler_cursor),
        "expected sampler progress across steps: first=({},{}); second=({},{})",
        first.sampler_epoch,
        first.sampler_cursor,
        second.sampler_epoch,
        second.sampler_cursor
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

fn flatten_means(owner: &NativeModelOwnerStep) -> Vec<f32> {
    let layout = owner.model().layout();
    owner.model().tensors().means[..layout.count()]
        .iter()
        .flat_map(|v| [v.x, v.y, v.z])
        .collect()
}

fn flatten_moments(owner: &NativeModelOwnerStep) -> (Vec<f32>, Vec<f32>) {
    let layout = owner.model().layout();
    let n = layout.count() * (14 + layout.basis().row_floats());
    (
        owner.lifecycle().optimizer().first()[..n].to_vec(),
        owner.lifecycle().optimizer().second()[..n].to_vec(),
    )
}

fn make_owner_with_config(
    gpu: &GpuCapabilitySnapshot,
    config: TrainConfig,
) -> NativeModelOwnerStep {
    make_owner_from_dataset(gpu, dataset(), config)
}

fn make_owner_from_dataset(
    gpu: &GpuCapabilitySnapshot,
    data: spirula_io::ParsedDataset,
    config: TrainConfig,
) -> NativeModelOwnerStep {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(data, &cancel).unwrap();
    let plan = plan_for(&prepared, config.clone(), gpu.clone());
    NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        NativeModelOwnerBudgets::default(),
        &cancel,
    )
    .unwrap()
}

#[test]
fn two_gpu_steps_default_vs_ablations_update_parameters() {
    // Same initial seed/model; 2 committed GPU steps under default vs L2-only
    // and SSIM-off, each with matching plan.config identity. Plain blur0 is
    // covered only by the crate-internal cfg(test) unit (no public bypass).
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);

    let mut default_owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    let start_means = flatten_means(&default_owner);
    let (start_m1, start_m2) = flatten_moments(&default_owner);

    let mut l2_cfg = owner_config();
    l2_cfg.l1_weight = 0.0;
    l2_cfg.l2_weight = 1.0;
    l2_cfg.ssim_lambda = 0.0;
    let mut l2_owner = make_owner_with_config(&gpu, l2_cfg);
    assert_eq!(flatten_means(&l2_owner), start_means);

    let mut off_cfg = owner_config();
    off_cfg.ssim_lambda = 0.0;
    let mut off_owner = make_owner_with_config(&gpu, off_cfg);
    assert_eq!(flatten_means(&off_owner), start_means);

    for owner in [&mut default_owner, &mut l2_owner, &mut off_owner] {
        let s1 = owner.execute_gpu(&mut ctx, &cancel).unwrap();
        let s2 = owner.execute_gpu(&mut ctx, &cancel).unwrap();
        assert_eq!(s1.committed_trace_steps, 1);
        assert_eq!(s2.committed_trace_steps, 2);
        assert_eq!(owner.lifecycle().logical_step(), 2);
    }

    let def_means = flatten_means(&default_owner);
    let l2_means = flatten_means(&l2_owner);
    let off_means = flatten_means(&off_owner);
    assert!(def_means != start_means, "default must update parameters");
    assert!(l2_means != start_means, "L2-only must update parameters");
    assert!(off_means != start_means, "SSIM-off must update parameters");
    assert!(
        def_means != l2_means,
        "default vs L2-only parameter updates must differ"
    );
    assert!(
        def_means != off_means,
        "default vs SSIM-off parameter updates must differ"
    );

    let (def_m1, def_m2) = flatten_moments(&default_owner);
    let (l2_m1, _) = flatten_moments(&l2_owner);
    let (off_m1, _) = flatten_moments(&off_owner);
    assert!(
        def_m1 != start_m1 && def_m2 != start_m2,
        "default moments move"
    );
    assert!(def_m1 != l2_m1, "default vs L2 moments differ");
    assert!(def_m1 != off_m1, "default vs SSIM-off moments differ");
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!(
        "ablation 2-step GPU: default≠L2≠SSIMoff on means/moments; blur0=cfg(test) unit only; start_means_shared={}",
        start_means.len()
    );
}

#[test]
fn same_owner_consumes_regularizer_and_view_radius_config() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let mut baseline = make_owner_with_config(&gpu, owner_config());
    let mut config = owner_config();
    config.opacity_reg = 0.5;
    config.opacity_reg_decay_power = 0.0;
    config.scale_regularization_weight = 0.25;
    config.quat_norm_reg = 0.2;
    config.max_screen_size = 0.01;
    config.max_screen_size_penalty = 1.0;
    config.reg_rendered_only = false;
    config.use_scale_agnostic_mean = false;
    let mut regularized = make_owner_with_config(&gpu, config);
    let baseline_start = flatten_means(&baseline);
    let regularized_start = flatten_means(&regularized);
    assert_eq!(baseline_start, regularized_start);
    let baseline_step = baseline.execute_gpu(&mut ctx, &cancel).unwrap();
    let regularized_step = regularized.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(baseline_step.frame_index, regularized_step.frame_index);
    assert_eq!(
        baseline.lifecycle().steps(),
        regularized.lifecycle().steps()
    );
    assert_ne!(flatten_means(&baseline), flatten_means(&regularized));
    assert_ne!(
        baseline.lifecycle().optimizer().first(),
        regularized.lifecycle().optimizer().first()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn split_batch_regularizer_uses_max_radius_across_views() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let mut data = dataset();
    let source = data.frames[0].clone();
    data.frames = (0..4)
        .map(|i| {
            let mut frame = source.clone();
            frame.image_id = i;
            frame.name = format!("regularizer{i}.png");
            frame
        })
        .collect();
    data.split.train = (0..4).rev().collect();
    data.split.eval.clear();
    data.split.validation.clear();
    let mut baseline_config = owner_config();
    baseline_config.split_batch = true;
    baseline_config.max_batch_per_epoch = 2;
    baseline_config.densify_loss_map_mode = "none".into();
    let mut regularized_config = baseline_config.clone();
    regularized_config.opacity_reg = 0.5;
    regularized_config.opacity_reg_decay_power = 0.0;
    regularized_config.scale_regularization_weight = 0.25;
    regularized_config.quat_norm_reg = 0.2;
    regularized_config.max_screen_size = 0.01;
    regularized_config.max_screen_size_penalty = 1.0;
    regularized_config.reg_rendered_only = false;
    let mut baseline = make_owner_from_dataset(&gpu, data.clone(), baseline_config);
    let mut regularized = make_owner_from_dataset(&gpu, data, regularized_config);
    let baseline_start = flatten_means(&baseline);
    assert_eq!(baseline_start, flatten_means(&regularized));
    let b = baseline.execute_gpu(&mut ctx, &cancel).unwrap();
    let r = regularized.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(b.frame_indices, r.frame_indices);
    assert_eq!(b.frame_indices.len(), 2);
    assert_eq!(
        baseline.lifecycle().steps(),
        regularized.lifecycle().steps()
    );
    assert_eq!(flatten_means(&baseline), flatten_means(&regularized));
    assert_ne!(
        baseline.lifecycle().optimizer().first(),
        regularized.lifecycle().optimizer().first()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn cancel_before_submit_leaves_owners_unchanged() {
    let Some(mut ctx) = open_gpu() else { return };
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    let cursor = owner.sampler().cursor;
    let life = owner.lifecycle().owner_fingerprint();
    let stop = CancelToken::new();
    stop.request(CancelReason::User);
    assert!(owner.execute_gpu(&mut ctx, &stop).is_err());
    assert_eq!(owner.sampler().cursor, cursor);
    assert_eq!(owner.lifecycle().owner_fingerprint(), life);
    assert_eq!(owner.committed_trace_steps(), 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn injected_oom_submit_timeout_settle_retry_once() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    let before = owner.lifecycle().owner_fingerprint();
    let cursor = owner.sampler().cursor;

    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(4096),
        current_bytes: Some(0),
        budget_bytes: Some(4095),
    });
    assert!(owner.execute_gpu(&mut ctx, &cancel).is_err());
    assert_eq!(owner.lifecycle().owner_fingerprint(), before);
    assert_eq!(owner.sampler().cursor, cursor);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    ctx.inject_next_submit_error();
    assert!(owner.execute_gpu(&mut ctx, &cancel).is_err());
    assert_eq!(owner.lifecycle().owner_fingerprint(), before);
    assert_eq!(owner.sampler().cursor, cursor);

    ctx.inject_next_wait_timeout();
    assert!(owner.execute_gpu(&mut ctx, &cancel).is_err());
    assert_eq!(owner.lifecycle().owner_fingerprint(), before);
    assert_eq!(owner.sampler().cursor, cursor);
    assert!(ctx.retained_submission_count() > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    let ok = owner.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(ok.committed_trace_steps, 1);
    assert_eq!(ok.lifecycle_logical_step, 1);
    assert_eq!(owner.sampler().cursor, cursor + 1);
    for age in owner.lifecycle().steps() {
        assert_eq!(*age, 1);
    }
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn device_budget_rejection_on_step() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut owner = make_owner(
        &gpu,
        NativeModelOwnerBudgets {
            max_host_bytes: 512 << 20,
            max_gpu_bytes: 1,
        },
    );
    let before = owner.lifecycle().owner_fingerprint();
    assert!(owner.execute_gpu(&mut ctx, &cancel).is_err());
    assert_eq!(owner.lifecycle().owner_fingerprint(), before);
    assert_eq!(owner.sampler().cursor, 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn injected_commit_admit_sink_failure_does_not_start_update() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    let mut owner = make_owner(&gpu, NativeModelOwnerBudgets::default());
    let before = owner.lifecycle().owner_fingerprint();
    let cursor = owner.sampler().cursor;
    let epoch = owner.sampler().epoch;
    // Rejecting sink: base retained already equals max, so any event is oversized.
    let empty = BoundedSamplerTraceSink::empty_storage_bound_bytes(64).unwrap();
    let rejecting = BoundedSamplerTraceSink::try_new(64, empty).unwrap();
    owner.inject_next_commit_admit_sink(rejecting);
    let err = owner
        .execute_gpu(&mut ctx, &cancel)
        .expect_err("commit admit sink OOM");
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    assert_eq!(owner.lifecycle().owner_fingerprint(), before);
    assert_eq!(owner.sampler().cursor, cursor);
    assert_eq!(owner.sampler().epoch, epoch);
    assert_eq!(owner.committed_trace_steps(), 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    // Retry with a healthy admit sink publishes exactly once.
    let ok = owner.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(ok.committed_trace_steps, 1);
    assert_eq!(ok.lifecycle_logical_step, 1);
    assert_eq!(owner.lifecycle().owner_fingerprint().logical_step, 1);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn two_gpu_steps_multiscale_differs_from_single_scale() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);

    let mut single_cfg = owner_config();
    single_cfg.loss_scale_min_pixels = 0;
    single_cfg.num_loss_scales = 0;
    let mut multi_cfg = owner_config();
    multi_cfg.loss_scale_min_pixels = 0;
    multi_cfg.num_loss_scales = 1; // API levels = 2

    let mut single = make_owner_with_config(&gpu, single_cfg);
    let mut multi = make_owner_with_config(&gpu, multi_cfg);
    assert_eq!(single.loss_weights().num_loss_scales, 1);
    assert_eq!(multi.loss_weights().num_loss_scales, 2);

    let s0 = flatten_means(&single);
    let m0 = flatten_means(&multi);
    assert_eq!(s0, m0, "same seed init");

    let mut last_single = 0.0;
    let mut last_multi = 0.0;
    for step in 1..=2 {
        let a = single.execute_gpu(&mut ctx, &cancel).unwrap();
        let b = multi.execute_gpu(&mut ctx, &cancel).unwrap();
        assert_eq!(a.committed_trace_steps, step);
        assert_eq!(b.committed_trace_steps, step);
        assert!(a.loss_value.is_finite() && b.loss_value.is_finite());
        last_single = a.loss_value;
        last_multi = b.loss_value;
    }
    let s1 = flatten_means(&single);
    let m1 = flatten_means(&multi);
    let (sm1, sm2) = flatten_moments(&single);
    let (mm1, mm2) = flatten_moments(&multi);
    let mean_diff = s1
        .iter()
        .zip(&m1)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let mom_diff = sm1
        .iter()
        .zip(&mm1)
        .chain(sm2.iter().zip(&mm2))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        mean_diff > 0.0,
        "multiscale owner must move means vs single-scale (got {mean_diff})"
    );
    assert!(
        mom_diff > 0.0,
        "multiscale owner must move moments vs single-scale (got {mom_diff})"
    );
    assert!(
        (last_single - last_multi).abs() > 1e-8,
        "multiscale owner loss must differ from single-scale"
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!(
        "owner single vs multiscale(2): loss_s={last_single:.6} loss_m={last_multi:.6} mean_diff={mean_diff:.3e} mom_diff={mom_diff:.3e}"
    );
}

#[test]
fn raw_score_map_publishes_on_commit_and_rolls_back_on_gpu_oom() {
    let Some(mut ctx) = open_gpu() else { return };
    let cancel = CancelToken::new();
    let report = ctx.report().unwrap();
    let gpu = GpuCapabilitySnapshot::from_device_report(report);

    let mut cfg = owner_config();
    cfg.densify_loss_map_mode = "ssim_cs".into();
    cfg.perceptual_loss = "ssim_blur_tolerant".into();
    cfg.ssim_lambda = 0.2;
    let mut owner = make_owner_with_config(&gpu, cfg);
    assert!(owner.published_raw_score_map().is_none());
    assert!(owner.loss_weights().raw_score.enabled);

    let s1 = owner.execute_gpu(&mut ctx, &cancel).unwrap();
    assert!(s1.raw_score_published);
    assert_eq!(
        s1.raw_score_mode,
        spirula_train::NativeDensifyLossMapMode::SsimContrastStruct
    );
    let map1 = owner
        .published_raw_score_map()
        .expect("raw score after commit")
        .to_vec();
    assert!(!map1.is_empty());
    assert!(map1.iter().all(|v| v.is_finite()));

    let s2 = owner.execute_gpu(&mut ctx, &cancel).unwrap();
    assert!(s2.raw_score_published);
    let map2 = owner.published_raw_score_map().unwrap().to_vec();
    assert_eq!(map2.len(), map1.len());

    // OOM on next step must not clear the previously published map.
    let before = map2.clone();
    let life = owner.lifecycle().owner_fingerprint();
    let cursor = owner.sampler().cursor;
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(4096),
        current_bytes: Some(0),
        budget_bytes: Some(4095),
    });
    let err = owner.execute_gpu(&mut ctx, &cancel).unwrap_err();
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    assert_eq!(owner.lifecycle().owner_fingerprint(), life);
    assert_eq!(owner.sampler().cursor, cursor);
    assert_eq!(owner.published_raw_score_map().unwrap(), before.as_slice());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    // densify none clears publication on a successful commit.
    let mut none_cfg = owner_config();
    none_cfg.densify_loss_map_mode = "none".into();
    let mut none_owner = make_owner_with_config(&gpu, none_cfg);
    let r = none_owner.execute_gpu(&mut ctx, &cancel).unwrap();
    assert!(!r.raw_score_published);
    assert!(none_owner.published_raw_score_map().is_none());
}

#[test]
fn real_gpu_reference_uniform_schedule_crosses_epochs_and_retries_failed_first_step() {
    let Some(mut ctx) = open_gpu() else { return };
    let token = CancelToken::new();
    let mut ds = dataset();
    let source = ds.frames[0].clone();
    ds.frames = (0..7)
        .map(|i| {
            let mut f = source.clone();
            f.image_id = i;
            f.name = format!("frame{i}.png");
            f
        })
        .collect();
    ds.split.train = (0..7).rev().collect();
    ds.split.eval.clear();
    ds.split.validation.clear();
    let prepared = PreparedDataset::prepare(ds, &token).unwrap();
    let mut config = owner_config();
    config.num_iterations = 21;
    config.max_steps = Some(21);
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let plan = plan_for(&prepared, config.clone(), gpu);
    let mut owner = NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &token,
    )
    .unwrap();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-uniform-schedule.json"
    ))
    .unwrap();
    let expected = fixture["capture"]["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "seven_seed42")
        .unwrap()["consumed"]
        .as_array()
        .unwrap();
    for (step, next) in expected.iter().take(21).enumerate() {
        if step == 7 || step == 14 {
            let before = owner.sampler().clone();
            ctx.inject_next_submit_error();
            assert_eq!(
                owner.execute_gpu(&mut ctx, &token).unwrap_err().code(),
                ErrorCode::SubmitFailed
            );
            assert_eq!(
                owner.sampler(),
                &before,
                "epoch/RNG staging must not publish on failure"
            );
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
        let result = owner.execute_gpu(&mut ctx, &token).unwrap();
        assert_eq!(
            result.frame_index,
            next.as_u64().unwrap() as usize,
            "step {step}"
        );
        assert_eq!(result.sampler_epoch, step as u64 / 7);
        assert_eq!(result.committed_trace_steps, step as u64 + 1);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }
}

fn batch_owner(
    gpu: &GpuCapabilitySnapshot,
    n: usize,
    max_batches: i32,
    steps: i32,
) -> NativeModelOwnerStep {
    let token = CancelToken::new();
    let mut ds = dataset();
    let source = ds.frames[0].clone();
    ds.frames = (0..n)
        .map(|i| {
            let mut f = source.clone();
            f.image_id = i as i32;
            f.name = format!("frame{i}.png");
            f
        })
        .collect();
    ds.split.train = (0..n).rev().collect();
    ds.split.eval.clear();
    ds.split.validation.clear();
    let prepared = PreparedDataset::prepare(ds, &token).unwrap();
    let mut config = owner_config();
    config.num_iterations = steps;
    config.max_steps = Some(steps);
    config.max_batch_per_epoch = max_batches;
    config.split_batch = true;
    config.densify_loss_map_mode = "none".into();
    let plan = plan_for(&prepared, config.clone(), gpu.clone());
    NativeModelOwnerStep::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &token,
    )
    .unwrap()
}

#[test]
fn real_split_batch_owner_consumes_original_steps_and_ages_once_with_tail_retries() {
    let Some(mut ctx) = open_gpu() else { return };
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let token = CancelToken::new();
    let f: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-batch-schedule.json"
    ))
    .unwrap();
    for (n, b, divisor) in [(5, 2, 3), (7, 2, 4), (5, 3, 2)] {
        let mut owner = batch_owner(&gpu, n, divisor, 12);
        let c = f["capture"]["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["n"] == n && c["batch"] == b)
            .unwrap();
        for (step, ids) in c["steps"].as_array().unwrap().iter().enumerate() {
            let before = owner.lifecycle().owner_fingerprint();
            let sampler = owner.sampler().clone();
            if step == 1 || sampler.remaining() == 0 {
                ctx.inject_next_submit_error();
                assert_eq!(
                    owner.execute_gpu(&mut ctx, &token).unwrap_err().code(),
                    ErrorCode::SubmitFailed
                );
                assert_eq!(owner.lifecycle().owner_fingerprint(), before);
                assert_eq!(owner.sampler(), &sampler);
            }
            let result = owner.execute_gpu(&mut ctx, &token).unwrap_or_else(|e| {
                panic!(
                    "N{n}/B{b}/step{step}: {e:?}; model={:?}",
                    owner.model().tensors()
                )
            });
            let expected: Vec<usize> = ids
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(result.frame_indices, expected);
            assert_eq!(result.frame_index, expected[0]);
            assert_eq!(result.committed_trace_steps, step as u64 + 1);
            assert_eq!(owner.lifecycle().logical_step(), step as i32 + 1);
            assert!(
                owner
                    .lifecycle()
                    .steps()
                    .iter()
                    .all(|&age| age == step as i32 + 1)
            );
            assert!(!result.raw_score_published);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
}

#[test]
fn split_batch_streams_33_views_without_multiplying_gpu_payload_peak() {
    let mut peaks = Vec::new();
    for (n, divisor, expected_views) in [(1, 1, 1), (66, 2, 33)] {
        let Some(mut ctx) = open_gpu() else { return };
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let mut owner = batch_owner(&gpu, n, divisor, 1);
        let start = std::time::Instant::now();
        let result = owner.execute_gpu(&mut ctx, &CancelToken::new()).unwrap();
        assert_eq!(result.frame_indices.len(), expected_views);
        assert!(owner.lifecycle().steps().iter().all(|&age| age == 1));
        let accounting = ctx.resource_accounting();
        assert_eq!(accounting.current_bytes, 0);
        peaks.push(accounting.peak_bytes);
        eprintln!(
            "split pressure B={expected_views},64x48,cap32: elapsed_ms={:.3}, accounted_gpu_peak={}, reclaimed={}",
            start.elapsed().as_secs_f64() * 1000.,
            accounting.peak_bytes,
            accounting.current_bytes
        );
    }
    assert_eq!(
        peaks[0], peaks[1],
        "streamed batch keeps identical per-view GPU payload peak"
    );
}

fn q1_owner_config() -> TrainConfig {
    TrainConfig {
        quantization_level: 1,
        use_fused_proj_bwd_optim: true,
        use_ppisp: false,
        use_bilateral_grid: false,
        use_bilateral_grid_for_geometry: false,
        ..owner_config()
    }
}

#[test]
fn q1_fused_owner_constructs_and_rejects_non_fused_q1() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut non_fused = q1_owner_config();
    non_fused.use_fused_proj_bwd_optim = false;
    let err = NativeModelOwnerStep::try_new(
        plan_for(&prepared, non_fused.clone(), gpu.clone()),
        non_fused,
        prepared.clone(),
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .err()
    .expect("non-fused q1 must reject");
    assert_eq!(err.code(), ErrorCode::UnimplementedOption);

    let owner = NativeModelOwnerStep::try_new(
        plan_for(&prepared, q1_owner_config(), gpu),
        q1_owner_config(),
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .expect("q1+fused B1 owner");
    assert_eq!(owner.lifecycle().logical_step(), 0);
}

#[test]
fn q1_fused_cpu_step_cancel_then_retry_preserves_then_advances() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut owner = NativeModelOwnerStep::try_new(
        plan_for(&prepared, q1_owner_config(), gpu),
        q1_owner_config(),
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .expect("q1 owner");
    let before = owner.lifecycle().owner_fingerprint();
    let stopped = CancelToken::new();
    stopped.request(CancelReason::User);
    let err = owner.execute_cpu(None, &stopped).expect_err("pre-cancel");
    assert_eq!(err.code(), ErrorCode::Canceled);
    assert_eq!(owner.lifecycle().owner_fingerprint(), before);
    assert_eq!(owner.lifecycle().logical_step(), 0);
    let ok = owner.execute_cpu(None, &CancelToken::new()).expect("retry");
    assert_eq!(ok.lifecycle_logical_step, 1);
    assert_eq!(owner.lifecycle().logical_step(), 1);
}

#[test]
fn q0_cpu_owner_step_regression_untouched() {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut owner = NativeModelOwnerStep::try_new(
        plan_for(&prepared, owner_config(), gpu),
        owner_config(),
        prepared,
        BoundedLoaderConfig {
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .expect("q0 owner");
    let result = owner.execute_cpu(None, &cancel).expect("q0 step");
    assert_eq!(result.lifecycle_logical_step, 1);
}
