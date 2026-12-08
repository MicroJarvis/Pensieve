use super::*;
use spirula_core::CancelReason;
use spirula_io::load_colmap_dataset;
use spirula_io::temp_harness::TempHarness;
use spirula_train::{NativeTrainingWorker, NativeTrainingWorkerBackend};

fn request(gpu: GpuCapabilitySnapshot) -> (TempHarness, NativeOwnerBridgeRequest) {
    request_with_views(gpu, 1)
}

fn request_with_views(
    gpu: GpuCapabilitySnapshot,
    held_out_count: usize,
) -> (TempHarness, NativeOwnerBridgeRequest) {
    let temp = TempHarness::new().unwrap();
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/datasets/tiny-colmap");
    let mut ds = load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap();
    for view in 0..held_out_count {
        let mut other = ds.frames[0].clone();
        other.name = if view == 0 {
            "held-out.png".into()
        } else {
            format!("held-out-{view}.png")
        };
        other.image_id = 2 + view as i32;
        other.path = temp.child(&other.name).unwrap();
        let rgb = vec![95 + view as u8; (other.width * other.height * 3) as usize];
        let png =
            spirula_io::preview::encode_preview_png_rgb8(other.width, other.height, &rgb, 1 << 20)
                .unwrap();
        std::fs::write(&other.path, png).unwrap();
        other.c2w[3] += 0.02;
        ds.frames.push(other);
    }
    ds.split.train = vec![0];
    ds.split.eval = (1..=held_out_count).collect();
    let prepared = PreparedDataset::prepare(ds, &CancelToken::new()).unwrap();
    let mut config = native_owner_cli_config(2);
    config.use_ppisp = false;
    config.use_bilateral_grid = false;
    config.use_bilateral_grid_for_geometry = false;
    config.load_masks = false;
    config.load_depths = false;
    config.load_normals = false;
    config.warp_spherical_to_pinhole = false;
    config.exif_orientation = "none".into();
    config.image_color_gamut = "Rec.709".into();
    config.image_color_is_linear = Some(false);
    let mut req = TrainPlanRequest::new(
        config.clone(),
        dataset_summary_from_prepared(&prepared),
        Some(gpu.clone()),
    );
    if !gpu.is_synthetic_host_test() {
        req = req.with_production_gpu_guard();
    }
    let plan = resolve_train_plan(&req).unwrap();
    (
        temp,
        NativeOwnerBridgeRequest {
            plan,
            prepared,
            config,
            max_steps: 2,
            budgets: Default::default(),
            loader: BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
        },
    )
}

fn gpu() -> Option<GpuCapabilitySnapshot> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => Some(GpuCapabilitySnapshot::from_device_report(
            ctx.report().unwrap(),
        )),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "{e:?}"
            );
            None
        }
    }
}

fn assert_terminal(report: &NativeOwnerBridgeReport) {
    assert_eq!(report.events.iter().filter(|e| e.is_terminal()).count(), 1);
    assert!(report.events.last().unwrap().is_terminal());
}

#[test]
fn ft7_cpu_evaluates_all_held_out_views_and_saves_the_committed_model() {
    let (temp, mut req) = request_with_views(GpuCapabilitySnapshot::host_test(), 2);
    req.config.steps_per_save = 1;
    req.config.save_only_latest_checkpoint = true;
    req.plan = resolve_train_plan(&TrainPlanRequest::new(
        req.config.clone(),
        dataset_summary_from_prepared(&req.prepared),
        Some(GpuCapabilitySnapshot::host_test()),
    ))
    .unwrap();
    let cancel = CancelToken::new();
    let output = temp.child("artifacts").unwrap();
    let mut control = NativeTrainingWorker::try_new(
        req.plan.clone(),
        req.config.clone(),
        req.prepared.clone(),
        req.loader.clone(),
        req.budgets,
        req.max_steps,
        &cancel,
    )
    .unwrap();
    control.enable_configured_refinement().unwrap();
    control
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap();
    let step_one_model = control
        .owner()
        .evaluate_fixed_view_cpu(1, req.budgets, &cancel)
        .unwrap()
        .model_identity;
    control
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap();
    let step_two_model = control
        .owner()
        .evaluate_fixed_view_cpu(1, req.budgets, &cancel)
        .unwrap()
        .model_identity;
    assert_ne!(step_one_model, step_two_model);
    let report = run_native_owner_bridge_with_artifacts(
        req,
        NativeOwnerBridgeMode::Cpu,
        None,
        &output,
        &cancel,
        |_| {},
    )
    .unwrap();
    assert_terminal(&report);
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 2 }
    ));
    assert!(
        report
            .events
            .iter()
            .filter_map(|event| match event {
                NativeOwnerBridgeEvent::StepCommitted { frame_indices, .. } => Some(frame_indices),
                _ => None,
            })
            .all(|indices| indices.as_slice() == [0])
    );
    let saves: Vec<_> = report
        .events
        .iter()
        .filter_map(|event| match event {
            NativeOwnerBridgeEvent::ArtifactSaved {
                steps_committed,
                model_identity,
                path,
                ..
            } => Some((*steps_committed, *model_identity, path.as_path())),
            _ => None,
        })
        .collect();
    assert_eq!(saves.len(), 2);
    assert_eq!((saves[0].0, saves[0].1), (1, step_one_model));
    assert!(!saves[0].2.exists());
    assert_eq!((saves[1].0, saves[1].1), (2, step_two_model));
    let model = control.owner().model();
    let layout = model.layout();
    let expected = temp.child("expected.ply").unwrap();
    spirula_io::write_native_splat_ply(
        &expected,
        model.tensors(),
        layout.count(),
        layout.basis(),
        &cancel,
    )
    .unwrap();
    assert_eq!(
        std::fs::read(saves[1].2).unwrap(),
        std::fs::read(expected).unwrap()
    );
    let event = &report.events[report.events.len() - 2];
    let NativeOwnerBridgeEvent::HeldOutEvaluated { evaluation } = event else {
        panic!("missing held-out evaluation");
    };
    assert_eq!(evaluation.steps_committed, 2);
    assert_eq!(evaluation.model_identity, step_two_model);
    let json: serde_json::Value = serde_json::from_str(&event.json_line()).unwrap();
    assert_eq!(json["num_eval_images"], 2);
    assert_eq!(json["per_view"][0]["image_id"], 2);
    assert_eq!(json["per_view"][1]["image_id"], 3);
    for metric in ["psnr", "ssim", "l1"] {
        let first = json["per_view"][0][metric].as_f64().unwrap();
        let second = json["per_view"][1][metric].as_f64().unwrap();
        let mean = json[format!("avg_{metric}")].as_f64().unwrap();
        assert!((mean - (first + second) / 2.0).abs() < 0.000_01);
    }
    for field in [
        "io_elapsed_ns",
        "render_elapsed_ns",
        "metric_elapsed_ns",
        "host_peak_bound_bytes",
        "gpu_peak_bound_bytes",
    ] {
        assert!(
            json[field].as_u64().is_some_and(|value| value > 0),
            "{field}"
        );
    }
    for view in json["per_view"].as_array().unwrap() {
        for field in [
            "io_elapsed_ns",
            "render_elapsed_ns",
            "metric_elapsed_ns",
            "host_peak_bound_bytes",
            "gpu_peak_bound_bytes",
        ] {
            assert!(
                view[field].as_u64().is_some_and(|value| value > 0),
                "per_view.{field}"
            );
        }
    }
    assert_eq!(
        std::fs::read_to_string(&evaluation.metrics_path).unwrap(),
        event.json_line()
    );
}

#[test]
fn default_owner_commits_one_configured_growth_with_artifacts() {
    let (temp, mut req) = request(GpuCapabilitySnapshot::host_test());
    req.config.refine_every = 1;
    req.config.refine_start_iter = 0;
    req.config.refine_stop_iter = 3;
    req.config.refine_stop_num_iter = 4;
    req.config.growth_factor = 2.0;
    req.config.max_split_fraction = 1.0;
    req.config.dead_after_epochs = 0.0;
    req.config.dead_criterion = "either".into();
    req.config.min_opacity = 0.0;
    req.config.use_revised_densification = true;
    req.config.use_long_axis_split = true;
    req.config.densify_oversize_split_fraction = 0.5;
    req.config.densify_loss_map_mode = "auto".into();
    req.config.densify_loss_map_normalize = false;
    req.config.densify_loss_map_clip_quantile = 1.0;
    req.config.densify_score_mode = "mean".into();
    req.config.densify_accum_mode = "sum".into();
    req.config.densify_score_power = 1.0;
    req.config.densify_final_score_power = 1.0;
    req.config.densify_oversize_score_blend = 0.0;
    req.config.densify_score_blend_world_grad = 0.0;
    req.config.densify_score_clip_quantile = 1.0;
    req.config.densify_learned_score = false;
    req.config.split_weight_by_renders = false;
    req.plan = resolve_train_plan(&TrainPlanRequest::new(
        req.config.clone(),
        dataset_summary_from_prepared(&req.prepared),
        Some(GpuCapabilitySnapshot::host_test()),
    ))
    .unwrap();
    req.max_steps = 2;

    let initial = req.prepared.dataset().points.num() as u64;
    let output = temp.child("growth-artifacts").unwrap();
    let report = run_native_owner_bridge_with_artifacts(
        req,
        NativeOwnerBridgeMode::Cpu,
        None,
        &output,
        &CancelToken::new(),
        |_| {},
    )
    .unwrap();
    assert_terminal(&report);
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 2 }
    ));
    let splats: Vec<_> = report
        .events
        .iter()
        .filter_map(|event| match event {
            NativeOwnerBridgeEvent::StepCommitted { splats, .. } => Some(*splats),
            _ => None,
        })
        .collect();
    assert_eq!(splats, vec![initial, initial * 2]);
}

#[test]
fn positive_noise_only_config_activates_configured_refinement_owner() {
    let (_temp, mut req) = request(GpuCapabilitySnapshot::host_test());
    req.config.refine_every = 0;
    req.config.noise_lr = 160.0;
    req.config.noise_lr_final = 1.6;
    req.config.use_revised_densification = true;
    req.config.max_screen_size = 0.3;
    req.config.max_screen_size_clip_hardness = 1.5;
    req.config.densify_loss_map_mode = "auto".into();
    req.config.densify_loss_map_normalize = false;
    req.config.densify_loss_map_clip_quantile = 1.0;
    req.config.densify_loss_map_power = 2.0;
    req.config.densify_accum_mode = "sum".into();
    req.config.densify_score_mode = "mean".into();
    req.config.densify_score_power = 0.2;
    req.config.densify_score_clip_quantile = 1.0;
    req.config.densify_final_score_power = 1.0;
    req.config.densify_score_blend_world_grad = 0.0;
    req.config.densify_learned_score = false;
    req.config.densify_oversize_split_fraction = 0.15;
    req.config.densify_oversize_score_blend = 1.0;
    req.config.use_long_axis_split = true;
    req.config.max_split_fraction = 0.1;
    req.config.split_weight_by_renders = false;
    req.config.dead_after_epochs = 2.0;
    req.config.dead_criterion = "either".into();
    req.config.min_opacity = 0.005;
    req.config.max_world_size = f32::INFINITY;
    req.plan = resolve_train_plan(&TrainPlanRequest::new(
        req.config.clone(),
        dataset_summary_from_prepared(&req.prepared),
        Some(GpuCapabilitySnapshot::host_test()),
    ))
    .unwrap();

    let cancel = CancelToken::new();
    let mut control = NativeTrainingWorker::try_new(
        req.plan.clone(),
        req.config.clone(),
        req.prepared.clone(),
        req.loader.clone(),
        req.budgets,
        req.max_steps,
        &cancel,
    )
    .unwrap();
    control.enable_configured_refinement().unwrap();
    control
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap();
    control
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap();

    let report =
        run_native_owner_bridge_with_eval(req, NativeOwnerBridgeMode::Cpu, 1, &cancel, |_| {})
            .unwrap();
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 2 }
    ));

    let bridge_state = report
        .events
        .iter()
        .find_map(|event| match event {
            NativeOwnerBridgeEvent::Evaluated { result, .. } => Some((
                result.model_identity,
                result.logical_step,
                result.committed_trace_steps,
            )),
            _ => None,
        })
        .expect("bridge evaluation");
    let control_state = (
        control
            .owner()
            .evaluate_fixed_view_cpu(1, NativeModelOwnerBudgets::default(), &cancel)
            .unwrap()
            .model_identity,
        2,
        2,
    );
    assert_eq!(
        bridge_state, control_state,
        "noise-only bridge run must activate the same staged owner path"
    );
    assert!(!report.events.iter().any(|event| matches!(
        event,
        NativeOwnerBridgeEvent::Failed { .. } | NativeOwnerBridgeEvent::Cancelled { .. }
    )));
}

fn positive_noise_only_config(req: &mut NativeOwnerBridgeRequest) {
    req.config.refine_every = 0;
    req.config.noise_lr = 160.0;
    req.config.noise_lr_final = 1.6;
    req.config.use_revised_densification = true;
    req.config.max_screen_size = 0.3;
    req.config.max_screen_size_clip_hardness = 1.5;
    req.config.densify_loss_map_mode = "auto".into();
    req.config.densify_loss_map_normalize = false;
    req.config.densify_loss_map_clip_quantile = 1.0;
    req.config.densify_loss_map_power = 2.0;
    req.config.densify_accum_mode = "sum".into();
    req.config.densify_score_mode = "mean".into();
    req.config.densify_score_power = 0.2;
    req.config.densify_score_clip_quantile = 1.0;
    req.config.densify_final_score_power = 1.0;
    req.config.densify_score_blend_world_grad = 0.0;
    req.config.densify_learned_score = false;
    req.config.densify_oversize_split_fraction = 0.15;
    req.config.densify_oversize_score_blend = 1.0;
    req.config.use_long_axis_split = true;
    req.config.max_split_fraction = 0.1;
    req.config.split_weight_by_renders = false;
    req.config.dead_after_epochs = 2.0;
    req.config.dead_criterion = "either".into();
    req.config.min_opacity = 0.005;
    req.config.max_world_size = f32::INFINITY;
    let gpu = gpu();
    req.plan = resolve_train_plan(&TrainPlanRequest::new(
        req.config.clone(),
        dataset_summary_from_prepared(&req.prepared),
        gpu,
    ))
    .unwrap();
}

#[test]
fn gpu_noise_only_falls_back_from_resident_for_mcmc_noise() {
    let Some(gpu) = gpu() else { return };
    let (_temp, mut req) = request(gpu);
    positive_noise_only_config(&mut req);
    let report = run_native_owner_bridge_with_eval(
        req,
        NativeOwnerBridgeMode::Gpu,
        1,
        &CancelToken::new(),
        |_| {},
    )
    .unwrap();
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 2 }
    ));
    let reasons: Vec<_> = report
        .events
        .iter()
        .filter_map(|event| match event {
            NativeOwnerBridgeEvent::StepCommitted {
                resident_fallback_reason,
                ..
            } => Some(*resident_fallback_reason),
            _ => None,
        })
        .collect();
    assert_eq!(
        reasons,
        vec![Some(ResidentFallbackReason::RequiresMcmcNoise); 2],
        "noise-only GPU steps must report the staged refinement fallback"
    );
    let lines: Vec<_> = report
        .events
        .iter()
        .filter(|event| matches!(event, NativeOwnerBridgeEvent::StepCommitted { .. }))
        .map(|event| event.json_line())
        .collect();
    assert_eq!(lines.len(), 2);
    assert!(
        lines
            .iter()
            .all(|line| line.contains("\"resident_fallback_reason\":\"requires_mcmc_noise\""))
    );
}

#[test]
fn gpu_appearance_staged_fallback_does_not_report_refinement() {
    let Some(gpu) = gpu() else { return };
    let (_temp, mut req) = request(gpu.clone());
    req.config.use_ppisp = true;
    req.config.use_bilateral_grid = true;
    req.config.noise_lr = 0.0;
    req.config.noise_lr_final = 0.0;
    req.config.refine_every = 0;
    req.config.max_screen_size_clip_hardness = 1.0;
    req.plan = resolve_train_plan(&TrainPlanRequest::new(
        req.config.clone(),
        dataset_summary_from_prepared(&req.prepared),
        Some(gpu),
    ))
    .unwrap();
    let report = run_native_owner_bridge_with_eval(
        req,
        NativeOwnerBridgeMode::Gpu,
        1,
        &CancelToken::new(),
        |_| {},
    )
    .unwrap();
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 2 }
    ));
    let reasons: Vec<_> = report
        .events
        .iter()
        .filter_map(|event| match event {
            NativeOwnerBridgeEvent::StepCommitted {
                resident_fallback_reason,
                ..
            } => Some(*resident_fallback_reason),
            _ => None,
        })
        .collect();
    assert_eq!(
        reasons,
        vec![None; 2],
        "non-refinement staged fallback must remain unknown"
    );
    let lines: Vec<_> = report
        .events
        .iter()
        .filter(|event| matches!(event, NativeOwnerBridgeEvent::StepCommitted { .. }))
        .map(|event| event.json_line())
        .collect();
    assert_eq!(lines.len(), 2);
    assert!(
        lines
            .iter()
            .all(|line| line.contains("\"resident_fallback_reason\":null"))
    );
}

#[test]
fn host_endpoint_metric_matches_independent_lower_api_at_exact_committed_state() {
    let (_temp, req) = request(GpuCapabilitySnapshot::host_test());
    let cancel = CancelToken::new();
    let mut control = NativeTrainingWorker::try_new(
        req.plan.clone(),
        req.config.clone(),
        req.prepared.clone(),
        req.loader.clone(),
        req.budgets,
        req.max_steps,
        &cancel,
    )
    .unwrap();
    control.enable_configured_refinement().unwrap();
    control
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap();
    control
        .execute_step(NativeTrainingWorkerBackend::Cpu, None, None, &cancel)
        .unwrap();
    let independent = control
        .owner()
        .evaluate_fixed_view_cpu(1, req.budgets, &cancel)
        .unwrap();
    let mut labels = Vec::new();
    let report =
        run_native_owner_bridge_with_eval(req, NativeOwnerBridgeMode::Cpu, 1, &cancel, |e| {
            labels.push(e.json_line())
        })
        .unwrap();
    assert_terminal(&report);
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 2 }
    ));
    assert_eq!(labels.len(), 5);
    assert!(labels[3].contains("\"event\":\"Evaluated\""));
    assert!(labels[4].contains("\"event\":\"Finished\""));
    let NativeOwnerBridgeEvent::Evaluated { result, .. } = &report.events[3] else {
        panic!("missing metric")
    };
    assert_eq!(result.logical_step, 2);
    assert_eq!(result.committed_trace_steps, 2);
    assert_eq!(result.frame_index, 1);
    assert_eq!(result.metrics.per_image[0].frame_id, "held-out.png");
    assert_eq!(result.model_identity, independent.model_identity);
    assert_eq!(result.metrics, independent.metrics);
    assert_eq!(result.prepared_digest, independent.prepared_digest);
}

#[test]
fn host_endpoint_rejects_same_length_heldout_change_after_final_commit() {
    let (_temp, req) = request(GpuCapabilitySnapshot::host_test());
    let path = req.prepared.dataset().frames[1].path.clone();
    let mut replacement = std::fs::read(&path).unwrap();
    let middle = replacement.len() / 2;
    replacement[middle] ^= 1;
    let report = run_native_owner_bridge_with_eval(
        req,
        NativeOwnerBridgeMode::Cpu,
        1,
        &CancelToken::new(),
        |event| {
            if matches!(
                event,
                NativeOwnerBridgeEvent::StepCommitted { step_index: 2, .. }
            ) {
                std::fs::write(&path, &replacement).unwrap();
            }
        },
    )
    .unwrap();
    assert_terminal(&report);
    assert!(matches!(
        report.events.as_slice(),
        [
            NativeOwnerBridgeEvent::Started { .. },
            NativeOwnerBridgeEvent::StepCommitted { step_index: 1, .. },
            NativeOwnerBridgeEvent::StepCommitted { step_index: 2, .. },
            NativeOwnerBridgeEvent::Failed { after_steps: 2, .. },
        ]
    ));
    let NativeOwnerBridgeTerminal::Failed {
        steps_committed: 2,
        error,
    } = &report.terminal
    else {
        panic!("{:?}", report.terminal)
    };
    assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
    assert_eq!(error.message(), "prepared image content changed");
}

#[test]
fn bad_eval_admission_and_cancellation_never_train_or_publish_success() {
    for index in [0, 2, usize::MAX] {
        let (_temp, req) = request(GpuCapabilitySnapshot::host_test());
        let report = run_native_owner_bridge_with_eval(
            req,
            NativeOwnerBridgeMode::Cpu,
            index,
            &CancelToken::new(),
            |_| {},
        )
        .unwrap();
        assert_terminal(&report);
        assert!(matches!(
            report.terminal,
            NativeOwnerBridgeTerminal::Failed {
                steps_committed: 0,
                ..
            }
        ));
        assert!(!report.events.iter().any(|e| matches!(
            e,
            NativeOwnerBridgeEvent::StepCommitted { .. } | NativeOwnerBridgeEvent::Evaluated { .. }
        )));
    }
    let (_temp, req) = request(GpuCapabilitySnapshot::host_test());
    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    let mut emitted = 0;
    assert_eq!(
        run_native_owner_bridge_with_eval(req, NativeOwnerBridgeMode::Cpu, 1, &cancel, |_| {
            emitted += 1
        })
        .unwrap_err()
        .code(),
        ErrorCode::Canceled
    );
    assert_eq!(emitted, 0);
    let (_temp, req) = request(GpuCapabilitySnapshot::host_test());
    let cancel = CancelToken::new();
    let report =
        run_native_owner_bridge_with_eval(req, NativeOwnerBridgeMode::Cpu, 1, &cancel, |event| {
            if matches!(
                event,
                NativeOwnerBridgeEvent::StepCommitted { step_index: 2, .. }
            ) {
                cancel.request(CancelReason::User);
            }
        })
        .unwrap();
    assert_terminal(&report);
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Cancelled { steps_committed: 2 }
    ));
    assert!(!report.events.iter().any(|e| matches!(
        e,
        NativeOwnerBridgeEvent::Evaluated { .. } | NativeOwnerBridgeEvent::Finished { .. }
    )));
}

#[test]
fn requested_eval_failures_do_not_become_finished_and_pending_gpu_is_settled() {
    let Some(gpu) = gpu() else { return };
    for fault in 1..=3 {
        let (_temp, req) = request(gpu.clone());
        EVAL_FAULT.with(|cell| cell.set(fault));
        let report = run_native_owner_bridge_with_eval(
            req,
            NativeOwnerBridgeMode::Gpu,
            1,
            &CancelToken::new(),
            |_| {},
        )
        .unwrap();
        assert_terminal(&report);
        let NativeOwnerBridgeTerminal::Failed {
            steps_committed,
            error,
        } = &report.terminal
        else {
            panic!("{report:?}")
        };
        assert_eq!(*steps_committed, 2);
        assert_eq!(
            error.code(),
            if fault == 2 {
                ErrorCode::AllocationFailed
            } else {
                ErrorCode::SubmitFailed
            }
        );
        assert!(!report.events.iter().any(|e| matches!(
            e,
            NativeOwnerBridgeEvent::Evaluated { .. } | NativeOwnerBridgeEvent::Finished { .. }
        )));
        if fault == 3 {
            assert!(EVAL_PENDING_BEFORE_SETTLE.with(|cell| cell.get()) > 0);
        }
        assert_eq!(EVAL_PENDING_AFTER_SETTLE.with(|cell| cell.get()), 0);
    }
}

#[test]
fn actual_gpu_endpoint_event_and_changed_image_failure_are_source_bound() {
    let Some(gpu) = gpu() else { return };
    let (_temp, req) = request(gpu.clone());
    let expected_digest = req.prepared.identity().digest.clone();
    let report = run_native_owner_bridge_with_eval(
        req,
        NativeOwnerBridgeMode::Gpu,
        1,
        &CancelToken::new(),
        |_| {},
    )
    .unwrap();
    assert_terminal(&report);
    assert!(matches!(
        report.terminal,
        NativeOwnerBridgeTerminal::Finished { steps_committed: 2 }
    ));
    let NativeOwnerBridgeEvent::Evaluated { result, .. } = &report.events[3] else {
        panic!("missing metric")
    };
    assert_eq!(result.logical_step, 2);
    assert_eq!(result.prepared_digest, expected_digest);
    assert_eq!(result.metrics.per_image[0].frame_index, 1);
    eprintln!(
        "application endpoint step={} frame={} PSNR={}",
        result.logical_step,
        result.frame_index,
        result.metrics.scene_psnr.as_f64()
    );
    let (_temp, req) = request(gpu);
    let path = req.prepared.dataset().frames[1].path.clone();
    let report = run_native_owner_bridge_with_eval(
        req,
        NativeOwnerBridgeMode::Gpu,
        1,
        &CancelToken::new(),
        |e| {
            if matches!(
                e,
                NativeOwnerBridgeEvent::StepCommitted { step_index: 2, .. }
            ) {
                std::fs::write(&path, b"changed").unwrap();
            }
        },
    )
    .unwrap();
    assert_terminal(&report);
    assert!(
        matches!(report.terminal,NativeOwnerBridgeTerminal::Failed {steps_committed:2,ref error} if error.code()==ErrorCode::IntegrityMismatch)
    );
}

#[test]
fn transcript_budget_rejects_before_any_run_events() {
    let (_temp, mut req) = request(GpuCapabilitySnapshot::host_test());
    req.budgets.max_host_bytes = 128;
    let mut emitted = 0;
    assert_eq!(
        run_native_owner_bridge_with_eval(
            req,
            NativeOwnerBridgeMode::Cpu,
            1,
            &CancelToken::new(),
            |_| emitted += 1
        )
        .unwrap_err()
        .code(),
        ErrorCode::AllocationFailed
    );
    assert_eq!(emitted, 0);
}
