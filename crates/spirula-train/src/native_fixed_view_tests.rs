use super::*;
use crate::{DatasetSummary, GpuCapabilitySnapshot, TrainPlanRequest, resolve_train_plan};
use spirula_gpu::CapabilityRequest;
use spirula_io::{
    ColmapLoadConfig, PreparedDataset, load_colmap_dataset, temp_harness::TempHarness,
};
use std::path::PathBuf;

fn data() -> (TempHarness, ParsedDataset) {
    let temp = TempHarness::new().unwrap();
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    let mut ds = load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap();
    for i in 1..=2 {
        let mut f = ds.frames[0].clone();
        f.image_id = 30 + i;
        f.name = format!("held-{i}.png");
        f.path = temp.child(&f.name).unwrap();
        let rgb = vec![if i == 1 { 60 } else { 190 }; (f.width * f.height * 3) as usize];
        let png =
            spirula_io::preview::encode_preview_png_rgb8(f.width, f.height, &rgb, 1 << 20).unwrap();
        std::fs::write(&f.path, png).unwrap();
        f.c2w[3] += i as f64 * 0.01;
        ds.frames.push(f);
    }
    ds.split.train = vec![0];
    ds.split.eval = vec![1, 2];
    (temp, ds)
}

fn config() -> TrainConfig {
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
        load_masks: false,
        load_depths: false,
        load_normals: false,
        warp_spherical_to_pinhole: false,
        exif_orientation: "none".into(),
        image_color_gamut: "Rec.709".into(),
        image_color_is_linear: Some(false),
        ..Default::default()
    }
}

fn owner(
    ds: ParsedDataset,
    config: TrainConfig,
    gpu: GpuCapabilitySnapshot,
) -> NativeModelOwnerStep {
    let cancel = CancelToken::new();
    let prepared = PreparedDataset::prepare(ds, &cancel).unwrap();
    let ds = prepared.dataset();
    let mut req = TrainPlanRequest::new(
        config.clone(),
        DatasetSummary {
            dataset_id: prepared.identity().digest.clone(),
            train_images: ds.split.train.len() as u64,
            eval_images: ds.split.eval.len() as u64,
            validation_images: 0,
            point_count: ds.points.num() as u64,
            max_width: ds.frames.iter().map(|f| f.width).max().unwrap(),
            max_height: ds.frames.iter().map(|f| f.height).max().unwrap(),
        },
        Some(gpu.clone()),
    );
    if !gpu.is_synthetic_host_test() {
        req = req.with_production_gpu_guard();
    }
    NativeModelOwnerStep::try_new(
        resolve_train_plan(&req).unwrap(),
        config,
        prepared,
        BoundedLoaderConfig {
            worker_count: 1,
            cache_byte_cap: 1 << 20,
            in_flight_decode_byte_cap: 2 << 20,
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .unwrap()
}

fn open() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(c) => Some(c),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "{e:?}"
            );
            None
        }
    }
}

fn fingerprint(owner: &NativeModelOwnerStep) -> String {
    format!(
        "{:?}/{:?}/{:?}/{:?}/{:?}/{:?}",
        owner.model,
        owner.lifecycle.owner_fingerprint(),
        owner.sampler,
        owner.trace.committed_step(),
        owner.published_raw_score_map,
        owner.published_raster_score
    )
}

fn nondegenerate_diagnostic_seed(owner: &mut NativeModelOwnerStep) {
    // Explicit controlled probe, not a production initialization policy. The
    // default isotropic cross-run sensitivity remains a separate open gate.
    let mut seed = crate::initialize_seed_points(
        &owner.dataset().points,
        &owner.config,
        512 << 20,
        &CancelToken::new(),
    )
    .unwrap();
    for scale in &mut seed.scales_log[..seed.layout.count] {
        scale[0] += 0.2;
        scale[1] -= 0.1;
    }
    owner.model =
        ReferenceSplatModel::try_from_seed(seed, &owner.config, 512 << 20, &CancelToken::new())
            .unwrap();
    owner.lifecycle =
        NativeFp32StepLifecycle::fresh(&owner.model, 512 << 20, &CancelToken::new()).unwrap();
}

#[test]
fn heldout_real_gpu_and_cpu_metrics_bind_identity_and_leave_training_unchanged() {
    let Some(mut ctx) = open() else { return };
    let (_tmp, ds) = data();
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let mut candidate = owner(ds.clone(), config(), gpu.clone());
    let mut control = owner(ds, config(), gpu);
    nondegenerate_diagnostic_seed(&mut candidate);
    nondegenerate_diagnostic_seed(&mut control);
    let cancel = CancelToken::new();
    candidate.execute_gpu(&mut ctx, &cancel).unwrap();
    control.execute_gpu(&mut ctx, &cancel).unwrap();
    let before = fingerprint(&candidate);
    let bounds = candidate.fixed_view_bounds(1, &cancel).unwrap();
    let budget = NativeModelOwnerBudgets {
        max_host_bytes: bounds.host_peak_bytes,
        max_gpu_bytes: bounds.gpu_peak_bytes,
    };
    let gpu_metric = candidate
        .evaluate_fixed_view_gpu(&mut ctx, 1, budget, &cancel)
        .unwrap();
    assert_eq!(fingerprint(&candidate), before);
    let cpu_metric = candidate
        .evaluate_fixed_view_cpu(1, budget, &cancel)
        .unwrap();
    assert_eq!(fingerprint(&candidate), before);
    assert_eq!(gpu_metric.prepared_digest, candidate.prepared_digest);
    assert_eq!(gpu_metric.plan_digest, candidate.plan.digest);
    assert_eq!(gpu_metric.model_identity, cpu_metric.model_identity);
    assert_eq!(gpu_metric.logical_step, 1);
    assert_eq!(gpu_metric.committed_trace_steps, 1);
    assert_eq!(gpu_metric.sh_degree, 1);
    assert_eq!(gpu_metric.image_id, 31);
    assert_eq!(gpu_metric.metrics.per_image[0].frame_id, "held-1.png");
    let difference =
        (gpu_metric.metrics.scene_psnr.as_f64() - cpu_metric.metrics.scene_psnr.as_f64()).abs();
    eprintln!(
        "fixed-view actual GPU PSNR={} CPU={} absdiff={} hostbound={} gpubound={} actualcontextpeak={}",
        gpu_metric.metrics.scene_psnr.as_f64(),
        cpu_metric.metrics.scene_psnr.as_f64(),
        difference,
        bounds.host_peak_bytes,
        bounds.gpu_peak_bytes,
        ctx.resource_accounting().peak_bytes
    );
    assert!(difference <= 2e-5);
    let other = candidate
        .evaluate_fixed_view_cpu(2, Default::default(), &cancel)
        .unwrap();
    assert_ne!(other.metrics.scene_psnr, gpu_metric.metrics.scene_psnr);
    assert_eq!(other.metrics.per_image[0].frame_id, "held-2.png");
    assert_ne!(other.camera, gpu_metric.camera);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    candidate.execute_gpu(&mut ctx, &cancel).unwrap();
    control.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(candidate.sampler, control.sampler);
    assert_eq!(
        candidate.trace.committed_step(),
        control.trace.committed_step()
    );
    let a = candidate.lifecycle.owner_fingerprint();
    let b = control.lifecycle.owner_fingerprint();
    assert_eq!(a.steps, b.steps);
    assert_eq!(a.logical_step, b.logical_step);
    let flatten = |owner: &NativeModelOwnerStep| {
        let t = owner.model.tensors();
        t.means
            .iter()
            .flat_map(|x| x.iter())
            .chain(t.quats_wxyz.iter().flatten())
            .chain(t.scales_log.iter().flat_map(|x| x.iter()))
            .chain(t.opacities_logit.iter())
            .chain(t.features_dc.iter().flat_map(|x| x.iter()))
            .chain(t.features_sh.iter())
            .copied()
            .collect::<Vec<_>>()
    };
    let pa = flatten(&candidate);
    let pb = flatten(&control);
    let mut worst = 0.0_f32;
    for (x, y) in pa
        .iter()
        .chain(&a.first)
        .chain(&a.second)
        .zip(pb.iter().chain(&b.first).chain(&b.second))
    {
        worst = worst.max((x - y).abs());
        assert!(
            (x - y).abs() <= 2e-5 + 3e-5 * y.abs(),
            "post-eval control x={x} y={y}"
        );
    }
    eprintln!(
        "independent GPU training continuation maxabs={worst}; per-owner eval nonmutation exact"
    );
}

#[test]
fn fixed_view_bounds_include_prepared_input() {
    let (_tmp, ds) = data();
    let owner = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    let cancel = CancelToken::new();
    let input = owner.prepared_input_bytes();
    let meta = owner.plan_config_bytes();
    assert!(input > 0);
    assert!(meta > 0);
    let bounds = owner.fixed_view_bounds(1, &cancel).unwrap();
    assert!(
        bounds.host_peak_bytes >= input + meta + owner.model().retained_host_bytes(),
        "host={} input={} meta={} model={}",
        bounds.host_peak_bytes,
        input,
        meta,
        owner.model().retained_host_bytes()
    );
}

#[test]
fn eval_admission_budget_and_gpu_faults_preserve_full_owner_then_retry() {
    let Some(mut ctx) = open() else { return };
    let (_tmp, ds) = data();
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let mut owner = owner(ds, config(), gpu);
    let cancel = CancelToken::new();
    owner.execute_gpu(&mut ctx, &cancel).unwrap();
    let before = fingerprint(&owner);
    let bounds = owner.fixed_view_bounds(1, &cancel).unwrap();
    let exact = NativeModelOwnerBudgets {
        max_host_bytes: bounds.host_peak_bytes,
        max_gpu_bytes: bounds.gpu_peak_bytes,
    };
    {
        let _reader = owner.fixed_view_guard.lock().unwrap();
        let allocated = ctx.resource_accounting().allocated_bytes;
        assert_eq!(
            owner
                .evaluate_fixed_view_gpu(&mut ctx, 1, exact, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidState
        );
        assert_eq!(ctx.resource_accounting().allocated_bytes, allocated);
    }
    for index in [0, 3, usize::MAX] {
        assert_eq!(
            owner
                .evaluate_fixed_view_gpu(&mut ctx, index, exact, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidArgument
        );
    }
    for budget in [
        NativeModelOwnerBudgets {
            max_host_bytes: exact.max_host_bytes - 1,
            ..exact
        },
        NativeModelOwnerBudgets {
            max_gpu_bytes: exact.max_gpu_bytes - 1,
            ..exact
        },
    ] {
        let allocated = ctx.resource_accounting().allocated_bytes;
        assert_eq!(
            owner
                .evaluate_fixed_view_gpu(&mut ctx, 1, budget, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
        assert_eq!(ctx.resource_accounting().allocated_bytes, allocated);
    }
    let canceled = CancelToken::new();
    canceled.request(spirula_core::CancelReason::User);
    assert_eq!(
        owner
            .evaluate_fixed_view_gpu(&mut ctx, 1, exact, &canceled)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    for fault in 0..3 {
        match fault {
            0 => ctx.inject_next_submit_error(),
            1 => ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
                requested_bytes: Some(4),
                current_bytes: Some(0),
                budget_bytes: Some(3),
            }),
            _ => ctx.inject_next_wait_timeout(),
        }
        let e = owner
            .evaluate_fixed_view_gpu(&mut ctx, 1, exact, &cancel)
            .unwrap_err();
        assert_eq!(
            e.code(),
            if fault == 1 {
                ErrorCode::AllocationFailed
            } else {
                ErrorCode::SubmitFailed
            }
        );
        assert_eq!(fingerprint(&owner), before);
        ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
            .unwrap();
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        owner
            .evaluate_fixed_view_gpu(&mut ctx, 1, exact, &cancel)
            .unwrap();
        assert_eq!(fingerprint(&owner), before);
    }
}

#[test]
fn full_sh_eval_is_not_training_warmup_and_source_color_rejection_is_explicit() {
    let (_tmp, ds) = data();
    let mut owner = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    let cancel = CancelToken::new();
    let step = owner.execute_cpu(None, &cancel).unwrap();
    assert_eq!(step.active_sh, 0);
    // Deliberately set nonzero higher SH in a diagnostic test model. This does
    // not introduce a production mutation API or pretend zero-initialized SH
    // proves that eval uses the full basis.
    let mut seed =
        crate::initialize_seed_points(&owner.dataset().points, &owner.config, 512 << 20, &cancel)
            .unwrap();
    for row in 0..seed.layout.count {
        let stride = seed.layout.color_basis.row_floats();
        for v in &mut seed.features_sh[row * stride..(row + 1) * stride] {
            *v = 0.8;
        }
    }
    owner.model =
        ReferenceSplatModel::try_from_seed(seed, &owner.config, 512 << 20, &cancel).unwrap();
    let old = owner.lifecycle.owner_fingerprint();
    owner.lifecycle = NativeFp32StepLifecycle::from_imported(
        &owner.model,
        old.first,
        old.second,
        old.steps,
        old.visits,
        old.scores,
        old.logical_step,
        512 << 20,
        &cancel,
    )
    .unwrap();
    let full = owner
        .evaluate_fixed_view_cpu(1, Default::default(), &cancel)
        .unwrap();
    let frame = owner
        .loader
        .read_indexed(1, 1 << 20, Some(&cancel))
        .unwrap();
    let meta = &owner.dataset().frames[1];
    let layout = owner.model.layout();
    let req = NativeRenderRequest::try_new(
        camera_from_meta(meta).unwrap(),
        owner.model.tensors(),
        layout.count(),
        layout.basis().activate_sh(0),
        layout.color_space(),
        owner.thresholds,
        &cancel,
    )
    .unwrap();
    let forward = NativeRenderer::forward_cpu(&req, Default::default(), &cancel).unwrap();
    let pred: Vec<_> = forward
        .image()
        .pixels
        .iter()
        .map(|p| clamp_eval_prediction(p.rgb).unwrap())
        .collect();
    let gt: Vec<_> = frame
        .rgb()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            [
                p[0] as f32 / 255.0,
                p[1] as f32 / 255.0,
                p[2] as f32 / 255.0,
            ]
        })
        .collect();
    let warm = crate::evaluate_native_psnr(
        &[crate::NativeEvalImage {
            frame_index: 1,
            frame_id: &meta.name,
            width: meta.width,
            height: meta.height,
            prediction: &pred,
            target: &gt,
        }],
        Default::default(),
        &cancel,
    )
    .unwrap();
    assert_ne!(full.metrics.scene_psnr, warm.scene_psnr);
    assert_eq!(
        clamp_eval_prediction([-0.3, 0.4, 2.0]).unwrap(),
        [0.0, 0.4, 1.0]
    );
    for bad in [f64::NAN, f64::INFINITY, f64::MAX] {
        assert_eq!(
            clamp_eval_prediction([bad, 0.0, 0.0]).unwrap_err().code(),
            ErrorCode::ValueOutOfRange
        );
    }
    let mut bad = owner.config.clone();
    bad.use_ppisp = true;
    assert_eq!(
        admit_fixed_view_config(&bad).unwrap_err().code(),
        ErrorCode::UnimplementedOption
    );
    for change in 0..8 {
        let mut bad = owner.config.clone();
        match change {
            0 => bad.image_color_is_linear = None,
            1 => bad.image_color_gamut.clear(),
            2 => bad.load_masks = true,
            3 => bad.exif_orientation = "orient".into(),
            4 => bad.background_mode = "noise".into(),
            5 => bad.background_color = [1.0; 3],
            6 => bad.warp_to_pinhole = true,
            _ => bad.train_resolution_divisor = 2.0,
        }
        assert_eq!(
            admit_fixed_view_config(&bad).unwrap_err().code(),
            ErrorCode::UnimplementedOption
        );
    }
    bad = owner.config.clone();
    bad.splat_color_is_linear = Some(true);
    assert_eq!(
        admit_fixed_view_config(&bad).unwrap_err().code(),
        ErrorCode::UnimplementedOption
    );
}

#[test]
fn changed_prepared_bytes_cannot_be_substituted_for_heldout_gt() {
    let (_tmp, ds) = data();
    let eval_path = ds.frames[1].path.clone();
    let owner = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    let mut bytes = std::fs::read(&eval_path).unwrap();
    let at = bytes.len() / 2;
    bytes[at] ^= 1;
    std::fs::write(eval_path, bytes).unwrap();
    assert_eq!(
        owner
            .evaluate_fixed_view_cpu(1, Default::default(), &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::IntegrityMismatch
    );
}

#[test]
fn evaluation_pixel_conversion_checks_cancellation_at_every_chunk_and_rejects_shapes() {
    let pixels = vec![
        spirula_render::CompositePixel {
            rgb: [0.3, 0.4, 0.5],
            ..Default::default()
        };
        4096
    ];
    let rgb = vec![128; 4096 * 3];
    let mut total = 0;
    fixed_view_pixels(&pixels, &rgb, 4096, &mut || {
        total += 1;
        Ok(())
    })
    .unwrap();
    assert!(total >= 6);
    for at in 1..=total {
        let mut calls = 0;
        let cancel = CancelToken::new();
        let e = fixed_view_pixels(&pixels, &rgb, 4096, &mut || {
            calls += 1;
            if calls == at {
                cancel.request(spirula_core::CancelReason::User);
            }
            cancel.check()
        })
        .unwrap_err();
        assert_eq!(e.code(), ErrorCode::Canceled);
    }
    assert_eq!(
        fixed_view_pixels(&pixels, &rgb, 4095, &mut || Ok(()))
            .unwrap_err()
            .code(),
        ErrorCode::IntegrityMismatch
    );
}

#[test]
fn heldout_pressure_accounts_resources_and_returns_independently_recomputable_metric() {
    let Some(mut training_ctx) = open() else {
        return;
    };
    let (tmp, mut ds) = data();
    ds.frames[1].width = 161;
    ds.frames[1].height = 119;
    ds.frames[1].intrins = [130.0, 130.0, 80.5, 59.5];
    ds.frames[1].path = tmp.child("pressure.png").unwrap();
    let rgb: Vec<u8> = (0..161 * 119 * 3).map(|i| (i % 251) as u8).collect();
    let png = spirula_io::preview::encode_preview_png_rgb8(161, 119, &rgb, 1 << 20).unwrap();
    std::fs::write(&ds.frames[1].path, png).unwrap();
    let source = ds.points.points.clone();
    ds.points.points = (0..65)
        .map(|i| {
            let mut p = source[i % source.len()].clone();
            p.point3d_id = i as u64 + 1;
            p.xyz[0] += (i / 4) as f64 * 0.001;
            p
        })
        .collect();
    let mut cfg = config();
    cfg.cap_max = 128;
    let gpu = GpuCapabilitySnapshot::from_device_report(training_ctx.report().unwrap());
    let mut owner = owner(ds, cfg, gpu);
    nondegenerate_diagnostic_seed(&mut owner);
    let cancel = CancelToken::new();
    owner.execute_gpu(&mut training_ctx, &cancel).unwrap();
    assert_eq!(owner.model.layout().count(), 65);
    let Some(mut eval_ctx) = open() else { return };
    let bounds = owner.fixed_view_bounds(1, &cancel).unwrap();
    let budget = NativeModelOwnerBudgets {
        max_host_bytes: bounds.host_peak_bytes,
        max_gpu_bytes: bounds.gpu_peak_bytes,
    };
    let start = std::time::Instant::now();
    let gpu = owner
        .evaluate_fixed_view_gpu(&mut eval_ctx, 1, budget, &cancel)
        .unwrap();
    let gpu_ms = start.elapsed().as_secs_f64() * 1000.0;
    let cpu = owner
        .evaluate_fixed_view_cpu(
            1,
            NativeModelOwnerBudgets {
                max_gpu_bytes: 0,
                ..budget
            },
            &cancel,
        )
        .unwrap();
    assert!((gpu.metrics.scene_psnr.as_f64() - cpu.metrics.scene_psnr.as_f64()).abs() <= 2e-5);
    let accounting = eval_ctx.resource_accounting();
    assert!(accounting.peak_bytes <= bounds.gpu_peak_bytes);
    assert_eq!(accounting.current_bytes, 0);
    eprintln!(
        "heldout161x119/65: GPUwall_ms={gpu_ms} hostbound={} gpubound={} accountedpeak={} PSNRdelta={}",
        bounds.host_peak_bytes,
        bounds.gpu_peak_bytes,
        accounting.peak_bytes,
        (gpu.metrics.scene_psnr.as_f64() - cpu.metrics.scene_psnr.as_f64()).abs()
    );
}

#[test]
fn empty_overlap_distorted_and_converted_input_paths_are_not_silently_evaluated() {
    let (_tmp, mut ds) = data();
    ds.split.eval.clear();
    let no_eval = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    assert_eq!(
        no_eval
            .fixed_view_bounds(1, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    let (_tmp, mut ds) = data();
    ds.split.eval.push(0);
    let overlap = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    assert_eq!(
        overlap
            .fixed_view_bounds(0, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    let (_tmp, mut ds) = data();
    ds.frames[1].dist_coeffs[0] = 0.1;
    let distorted = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    assert_eq!(
        distorted
            .fixed_view_bounds(1, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::UnimplementedOption
    );
    let (_tmp, mut ds) = data();
    ds.frames[1].path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/images/mask_4x2.png");
    ds.frames[1].width = 4;
    ds.frames[1].height = 2;
    let converted = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    assert_eq!(
        converted
            .evaluate_fixed_view_cpu(1, Default::default(), &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::UnimplementedOption
    );
}
