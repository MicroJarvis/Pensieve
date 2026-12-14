use spirula_core::{
    CameraPose, CancelReason, CancelToken, GaussianSplat, OpenCvDistortion, PinholeCamera, Quat,
    SplatSet, Vec3, quat_wxyz, try_quat_wxyz,
};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_render::{
    ColorSpace, CpuProjectionVjp, CpuRasterVjp, CpuTrainingForward, GpuBackward, GpuRasterVjp,
    GpuRasterVjpOptions, GpuTrainingForward, ParameterGradient, PixelGradient,
    ProjectionVjpOptions, RasterVjpOptions, RenderPrimitive, RenderRequest, RenderThresholds,
    TrainingForwardOptions,
};

#[test]
fn deferred_raster_validation_accepts_external_call_without_context() {
    // Compile the public call through the projection, as a downstream crate would.
    let _validate = |projection: &spirula_render::EncodedProjectionGradients, footer: &[u8]| {
        if let Some(validation) = projection.raster_validation() {
            validation
                .validate(footer, None, &CancelToken::new())
                .unwrap();
        }
    };
}

fn host() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {err:?}"
            );
            eprintln!("GPU backward test skipped: {err:?}");
            None
        }
    }
}

fn request(n: usize, width: u32, height: u32) -> RenderRequest {
    let camera = PinholeCamera::try_new(
        width,
        height,
        8.0,
        8.2,
        width as f64 / 2.0,
        height as f64 / 2.0,
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let splats = (0..n)
        .map(|i| {
            GaussianSplat::try_new(
                Vec3::new(
                    0.12,
                    -0.07,
                    if i == n - 1 {
                        2.0
                    } else {
                        -2.0 - i as f64 * 0.1
                    },
                ),
                try_quat_wxyz(0.8, 0.3, -0.2, 0.5).unwrap(),
                Vec3::new(-0.2, -0.4, 0.1),
                -0.4,
                Vec3::new(0.2 + i as f64 * 0.01, -0.1, 0.3),
            )
            .unwrap()
        })
        .collect();
    RenderRequest::try_new(
        camera,
        SplatSet::try_from_splats(splats).unwrap(),
        RenderPrimitive::Gaussian3d,
        ColorSpace::LinearRgb,
        0,
        RenderThresholds::default(),
    )
    .unwrap()
}
fn pixels(request: &RenderRequest) -> Vec<PixelGradient> {
    (0..request.camera.width() * request.camera.height())
        .map(|i| PixelGradient {
            rgb: [0.3 + i as f64 * 0.001, -0.2, 0.4],
            alpha: -0.1,
            expected_depth: 0.7,
            ..PixelGradient::ZERO
        })
        .collect()
}
fn values(g: ParameterGradient) -> [f64; 14] {
    [
        g.mean[0],
        g.mean[1],
        g.mean[2],
        g.rotation_wxyz[0],
        g.rotation_wxyz[1],
        g.rotation_wxyz[2],
        g.rotation_wxyz[3],
        g.scale_log[0],
        g.scale_log[1],
        g.scale_log[2],
        g.opacity_logit,
        g.dc[0],
        g.dc[1],
        g.dc[2],
    ]
}
fn perturb(request: &RenderRequest, source: usize, parameter: usize, delta: f64) -> RenderRequest {
    let mut next = request.clone();
    let old = request.scene.splats()[source];
    let mut mean = old.mean();
    let mut q = quat_wxyz(&old.rotation());
    let mut scale = old.scale_log();
    let mut logit = old.opacity_logit();
    let mut dc = old.dc();
    match parameter {
        0..=2 => mean[parameter] += delta,
        3..=6 => q[parameter - 3] += delta,
        7..=9 => scale[parameter - 7] += delta,
        10 => logit += delta,
        _ => dc[parameter - 11] += delta,
    }
    let mut splats = request.scene.splats().to_vec();
    splats[source] = GaussianSplat::try_new(
        mean,
        try_quat_wxyz(q[0], q[1], q[2], q[3]).unwrap(),
        scale,
        logit,
        dc,
    )
    .unwrap();
    next.scene = SplatSet::try_from_splats(splats).unwrap();
    next
}
fn objective(image: &spirula_render::CompositeImage, gradients: &[PixelGradient]) -> f64 {
    image
        .pixels
        .iter()
        .zip(gradients)
        .map(|(p, g)| {
            p.rgb.iter().zip(g.rgb).map(|(v, g)| v * g).sum::<f64>()
                + p.alpha * g.alpha
                + p.expected_depth * g.expected_depth
        })
        .sum()
}

#[test]
fn gpu_full_backward_matches_cpu_and_complete_finite_differences() {
    let Some(mut ctx) = host() else { return };
    let mut req = request(3, 17, 9);
    // Keep normalized depth well conditioned for direct f32 finite differences.
    req.scene = SplatSet::try_from_splats(
        req.scene
            .splats()
            .iter()
            .map(|old| {
                GaussianSplat::try_new(
                    old.mean(),
                    old.rotation(),
                    Vec3::new(1.0, 0.8, 1.3),
                    old.opacity_logit(),
                    old.dc(),
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap();
    let pixel_gradients = pixels(&req);
    let cpu_state = CpuTrainingForward::run(&req, TrainingForwardOptions::default()).unwrap();
    let cpu_raster = CpuRasterVjp::run(
        &req,
        &cpu_state,
        &pixel_gradients,
        RasterVjpOptions::default(),
    )
    .unwrap();
    let cpu = CpuProjectionVjp::run(&req, &cpu_raster, ProjectionVjpOptions::default()).unwrap();
    let (state, _) =
        GpuTrainingForward::run(&mut ctx, &req, TrainingForwardOptions::default()).unwrap();
    let output = GpuBackward::run(
        &mut ctx,
        &req,
        &state,
        &pixel_gradients,
        GpuRasterVjpOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    assert!(state.image.pixels.iter().all(|p| p.alpha > 0.1));
    let mut max_cpu_error = 0.0_f64;
    let mut max_gpu_fd_error = 0.0_f64;
    for source in 0..3 {
        for (parameter, (cpu, gpu)) in values(cpu.gradients[source])
            .into_iter()
            .zip(values(output.parameters.gradients[source]))
            .enumerate()
        {
            max_cpu_error = max_cpu_error.max((cpu - gpu).abs());
            assert!(
                (cpu - gpu).abs() < 3e-4 + 3e-4 * cpu.abs(),
                "source={source} parameter={parameter} cpu={cpu:e} gpu={gpu:e}"
            );
            let eps = 3e-3;
            let plus = GpuTrainingForward::run(
                &mut ctx,
                &perturb(&req, source, parameter, eps),
                TrainingForwardOptions::default(),
            )
            .unwrap()
            .0;
            let minus = GpuTrainingForward::run(
                &mut ctx,
                &perturb(&req, source, parameter, -eps),
                TrainingForwardOptions::default(),
            )
            .unwrap()
            .0;
            let finite = (objective(&plus.image, &pixel_gradients)
                - objective(&minus.image, &pixel_gradients))
                / (2.0 * eps);
            max_gpu_fd_error = max_gpu_fd_error.max((gpu - finite).abs());
            if (gpu - finite).abs() >= 3e-3 + 3e-3 * finite.abs() {
                let cpu_plus = CpuTrainingForward::run(
                    &perturb(&req, source, parameter, eps),
                    TrainingForwardOptions::default(),
                )
                .unwrap();
                let cpu_minus = CpuTrainingForward::run(
                    &perturb(&req, source, parameter, -eps),
                    TrainingForwardOptions::default(),
                )
                .unwrap();
                let cpu_fd = (objective(&cpu_plus.image, &pixel_gradients)
                    - objective(&cpu_minus.image, &pixel_gradients))
                    / (2.0 * eps);
                let min_weight = state
                    .image
                    .pixels
                    .iter()
                    .map(|p| p.alpha)
                    .fold(f64::INFINITY, f64::min);
                let max_depth_error = plus
                    .image
                    .pixels
                    .iter()
                    .zip(&cpu_plus.image.pixels)
                    .map(|(a, b)| (a.expected_depth - b.expected_depth).abs())
                    .fold(0.0_f64, f64::max);
                eprintln!(
                    "FD diagnosis source={source} parameter={parameter} cpu_vjp={cpu:e} cpu_fd_same_eps={cpu_fd:e} min_primal_weight={min_weight:e} max_gpu_cpu_depth_error={max_depth_error:e} plus_bounds={:?} minus_bounds={:?}",
                    plus.bins.as_ref().unwrap().projected[source]
                        .unwrap()
                        .tile_bounds,
                    minus.bins.as_ref().unwrap().projected[source]
                        .unwrap()
                        .tile_bounds
                );
            }
            assert!(
                (gpu - finite).abs() < 3e-3 + 3e-3 * finite.abs(),
                "GPU FD source={source} parameter={parameter} analytic={gpu:e} finite={finite:e}"
            );
        }
    }
    assert_eq!(
        output.raster.raster.processed_layers,
        cpu_raster.processed_layers
    );
    assert_eq!(output.raster.refinement[2].contributing_pixels, 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!(
        "gpu_backward adapter={} strategy={} max_cpu_error={max_cpu_error:e} gpu_fd_eps=3e-3 max_gpu_fd_error={max_gpu_fd_error:e} host_peak={} gpu_peak={} max_cas_retries={}",
        output.raster_metrics.adapter,
        output.raster_metrics.strategy,
        output.host_peak_bound_bytes,
        output.gpu_peak_bound_bytes,
        output.raster_metrics.max_cas_retries
    );
}

#[test]
fn gpu_refinement_statistics_match_per_pixel_cpu_oracle() {
    let Some(mut ctx) = host() else { return };
    let req = request(3, 17, 9);
    let pixel_gradients = pixels(&req);
    let (state, _) =
        GpuTrainingForward::run(&mut ctx, &req, TrainingForwardOptions::default()).unwrap();
    let (gpu, _) = GpuRasterVjp::run(
        &mut ctx,
        &req,
        &state,
        &pixel_gradients,
        GpuRasterVjpOptions::default(),
    )
    .unwrap();
    let mut absolute = [[0.0_f64; 2]; 3];
    let mut count = [0u32; 3];
    let mut peak = [0.0_f64; 3];
    for pixel in 0..pixel_gradients.len() {
        let mut g = vec![PixelGradient::ZERO; pixel_gradients.len()];
        g[pixel] = pixel_gradients[pixel];
        let cpu = CpuRasterVjp::run(&req, &state, &g, RasterVjpOptions::default()).unwrap();
        for source in 0..3 {
            absolute[source][0] += cpu.gradients[source].pixel[0].abs();
            absolute[source][1] += cpu.gradients[source].pixel[1].abs();
            let vis = cpu.gradients[source].color[0] / g[pixel].rgb[0];
            count[source] += u32::from(vis > 0.0);
            peak[source] = peak[source].max(vis);
        }
    }
    for source in 0..3 {
        assert_eq!(gpu.refinement[source].source_index, source as u32);
        assert_eq!(gpu.refinement[source].contributing_pixels, count[source]);
        assert!((gpu.refinement[source].max_visibility - peak[source]).abs() < 1e-5);
        for (gpu, cpu) in gpu.refinement[source]
            .screen_gradient_abs
            .iter()
            .zip(absolute[source])
        {
            assert!((gpu - cpu).abs() < 1e-4 + 1e-4 * cpu);
        }
    }
    gpu.raster.validate(3).unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let mut corrupt = gpu.clone();
    corrupt.refinement[0].source_index = 100;
    assert!(corrupt.validate(3).is_err());
}

#[test]
fn gpu_backward_narrow_footprint_tails_match_cpu_vjp() {
    let Some(mut ctx) = host() else { return };
    let req = request(3, 17, 9);
    let g = pixels(&req);
    let cpu_state = CpuTrainingForward::run(&req, TrainingForwardOptions::default()).unwrap();
    let cpu_raster = CpuRasterVjp::run(&req, &cpu_state, &g, RasterVjpOptions::default()).unwrap();
    let cpu = CpuProjectionVjp::run(&req, &cpu_raster, ProjectionVjpOptions::default()).unwrap();
    let (state, _) =
        GpuTrainingForward::run(&mut ctx, &req, TrainingForwardOptions::default()).unwrap();
    let gpu = GpuBackward::run(
        &mut ctx,
        &req,
        &state,
        &g,
        GpuRasterVjpOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    for (cpu, gpu) in cpu.gradients.iter().zip(gpu.parameters.gradients) {
        for (cpu, gpu) in values(*cpu).into_iter().zip(values(gpu)) {
            assert!((cpu - gpu).abs() < 3e-4 + 3e-4 * cpu.abs());
        }
    }
}

#[test]
fn gpu_backward_production_cutoff_earlyout_clamp_and_all_culled_are_exact() {
    let Some(mut ctx) = host() else { return };
    let mut req = request(3, 1, 1);
    let base = GaussianSplat::try_new(
        Vec3::new(0.0, 0.0, -1.0),
        Quat::identity(),
        Vec3::zeros(),
        0.0,
        Vec3::new(0.2, 0.1, 0.0),
    )
    .unwrap();
    req.scene = SplatSet::try_from_splats(vec![base; 3]).unwrap();
    req.thresholds.early_out_transmittance = 0.25;
    let g = pixels(&req);
    let (state, _) =
        GpuTrainingForward::run(&mut ctx, &req, TrainingForwardOptions::default()).unwrap();
    let out = GpuBackward::run(
        &mut ctx,
        &req,
        &state,
        &g,
        GpuRasterVjpOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(out.raster.raster.processed_layers, 1);
    assert_eq!(out.raster.raster.early_out_pixels, 1);
    assert!(
        values(out.parameters.gradients[1])
            .iter()
            .all(|v| *v == 0.0)
    );
    assert!(
        values(out.parameters.gradients[2])
            .iter()
            .all(|v| *v == 0.0)
    );
    req.thresholds.alpha_cutoff = 0.5;
    let (state, _) =
        GpuTrainingForward::run(&mut ctx, &req, TrainingForwardOptions::default()).unwrap();
    let (out, _) =
        GpuRasterVjp::run(&mut ctx, &req, &state, &g, GpuRasterVjpOptions::default()).unwrap();
    assert_eq!(out.raster.processed_layers, 0);
    assert!(
        out.raster
            .gradients
            .iter()
            .all(|g| g.color == [0.0; 3] && g.opacity == 0.0 && g.pixel == [0.0; 2])
    );
    req.thresholds = RenderThresholds::default();
    req.scene = SplatSet::try_from_splats(vec![
        GaussianSplat::try_new(
            base.mean(),
            base.rotation(),
            base.scale_log(),
            20.0,
            base.dc(),
        )
        .unwrap(),
    ])
    .unwrap();
    let (state, _) =
        GpuTrainingForward::run(&mut ctx, &req, TrainingForwardOptions::default()).unwrap();
    let (out, _) =
        GpuRasterVjp::run(&mut ctx, &req, &state, &g, GpuRasterVjpOptions::default()).unwrap();
    assert_eq!(out.raster.gradients[0].opacity, 0.0);
    req.scene = SplatSet::try_from_splats(vec![
        GaussianSplat::try_new(
            Vec3::new(0.0, 0.0, 1.0),
            base.rotation(),
            base.scale_log(),
            0.0,
            base.dc(),
        )
        .unwrap(),
    ])
    .unwrap();
    let (state, _) =
        GpuTrainingForward::run(&mut ctx, &req, TrainingForwardOptions::default()).unwrap();
    let out = GpuBackward::run(
        &mut ctx,
        &req,
        &state,
        &g,
        GpuRasterVjpOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(out.raster.raster.processed_layers, 0);
    assert!(
        values(out.parameters.gradients[0])
            .iter()
            .all(|v| *v == 0.0)
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn gpu_backward_budgets_invalid_state_cancel_and_timeout_recover() {
    use spirula_core::ErrorCode;
    use std::time::Duration;
    let Some(mut ctx) = host() else { return };
    let req = request(3, 17, 9);
    let g = pixels(&req);
    let (state, _) =
        GpuTrainingForward::run(&mut ctx, &req, TrainingForwardOptions::default()).unwrap();
    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    assert_eq!(
        GpuRasterVjp::run_cancellable(
            &mut ctx,
            &req,
            &state,
            &g,
            GpuRasterVjpOptions::default(),
            &cancel
        )
        .unwrap_err()
        .code(),
        ErrorCode::Canceled
    );
    for options in [
        GpuRasterVjpOptions {
            max_host_bytes: 1,
            ..GpuRasterVjpOptions::default()
        },
        GpuRasterVjpOptions {
            max_candidate_visits: 1,
            ..GpuRasterVjpOptions::default()
        },
    ] {
        assert_eq!(
            GpuRasterVjp::run(&mut ctx, &req, &state, &g, options)
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange
        );
    }
    assert_eq!(
        GpuRasterVjp::run(
            &mut ctx,
            &req,
            &state,
            &g,
            GpuRasterVjpOptions {
                max_gpu_bytes: 1,
                ..GpuRasterVjpOptions::default()
            }
        )
        .unwrap_err()
        .code(),
        ErrorCode::AllocationFailed
    );
    let changed = perturb(&req, 0, 0, 0.1);
    assert_eq!(
        GpuRasterVjp::run(
            &mut ctx,
            &changed,
            &state,
            &g,
            GpuRasterVjpOptions::default()
        )
        .unwrap_err()
        .code(),
        ErrorCode::InvalidArgument
    );
    let mut bad = g.clone();
    bad[0].rgb[0] = f64::NAN;
    assert_eq!(
        GpuRasterVjp::run(&mut ctx, &req, &state, &bad, GpuRasterVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let before_peak = ctx.resource_accounting().peak_bytes;
    assert_eq!(
        GpuBackward::run(
            &mut ctx,
            &req,
            &state,
            &g,
            GpuRasterVjpOptions {
                max_host_bytes: 1,
                ..GpuRasterVjpOptions::default()
            },
            &CancelToken::new()
        )
        .unwrap_err()
        .code(),
        ErrorCode::ValueOutOfRange
    );
    assert_eq!(ctx.resource_accounting().peak_bytes, before_peak);
    ctx.inject_next_wait_timeout();
    assert_eq!(
        GpuRasterVjp::run(&mut ctx, &req, &state, &g, GpuRasterVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::SubmitFailed
    );
    assert!(ctx.retained_submission_count() > 0);
    ctx.wait_retained_submissions(Some(Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(16),
        current_bytes: Some(0),
        budget_bytes: Some(1),
    });
    assert_eq!(
        GpuRasterVjp::run(&mut ctx, &req, &state, &g, GpuRasterVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::AllocationFailed
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_submit_error();
    assert_eq!(
        GpuRasterVjp::run(&mut ctx, &req, &state, &g, GpuRasterVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::SubmitFailed
    );
    assert_eq!(ctx.pending_resource_counts().commands, 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let mut bad = g.clone();
    for gradient in &mut bad {
        gradient.rgb = [1e38; 3];
    }
    assert_eq!(
        GpuRasterVjp::run(&mut ctx, &req, &state, &bad, GpuRasterVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    GpuBackward::run(
        &mut ctx,
        &req,
        &state,
        &g,
        GpuRasterVjpOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn gpu_backward_high_overlap_cas_variation_and_resource_pressure() {
    let Some(mut ctx) = host() else { return };
    let mut req = request(65, 160, 120);
    req.camera = PinholeCamera::try_new(
        160,
        120,
        120.0,
        122.0,
        80.0,
        60.0,
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    req.scene = SplatSet::try_from_splats(
        req.scene
            .splats()
            .iter()
            .map(|old| {
                GaussianSplat::try_new(
                    old.mean(),
                    old.rotation(),
                    Vec3::new(2.0, 2.0, 2.0),
                    old.opacity_logit(),
                    old.dc(),
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap();
    let g = pixels(&req);
    let (state, forward) =
        GpuTrainingForward::run(&mut ctx, &req, TrainingForwardOptions::default()).unwrap();
    let cpu_raster = CpuRasterVjp::run(&req, &state, &g, RasterVjpOptions::default()).unwrap();
    let cpu = CpuProjectionVjp::run(&req, &cpu_raster, ProjectionVjpOptions::default()).unwrap();
    let mut first: Option<Vec<ParameterGradient>> = None;
    let mut max_variation = 0.0_f64;
    for _ in 0..3 {
        let start = std::time::Instant::now();
        let output = GpuBackward::run(
            &mut ctx,
            &req,
            &state,
            &g,
            GpuRasterVjpOptions::default(),
            &CancelToken::new(),
        )
        .unwrap();
        let wall = start.elapsed();
        let mut max_error = 0.0_f64;
        for (cpu, gpu) in cpu.gradients.iter().zip(&output.parameters.gradients) {
            for (cpu, gpu) in values(*cpu).into_iter().zip(values(*gpu)) {
                max_error = max_error.max((cpu - gpu).abs());
                assert!(
                    (cpu - gpu).abs() < 0.03 + 0.003 * cpu.abs(),
                    "pressure cpu={cpu:e} gpu={gpu:e}"
                );
            }
        }
        if let Some(first) = &first {
            for (a, b) in first.iter().zip(&output.parameters.gradients) {
                for (a, b) in values(*a).into_iter().zip(values(*b)) {
                    max_variation = max_variation.max((a - b).abs());
                    assert!((a - b).abs() < 0.03 + 0.003 * a.abs());
                }
            }
        } else {
            first = Some(output.parameters.gradients.clone());
        }
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        assert!(
            ctx.resource_accounting().peak_bytes
                <= forward
                    .accounted_peak_bound_bytes
                    .max(output.gpu_peak_bound_bytes)
        );
        eprintln!(
            "gpu_backward_pressure pairs={} visits={} layers={} max_cpu_error={max_error:e} wall_ms={} host_peak={} gpu_peak={} actual_accounted_peak={} max_cas_retries={}",
            forward.pair_count,
            output.raster_metrics.candidate_visit_bound,
            output.raster.raster.processed_layers,
            wall.as_secs_f64() * 1000.0,
            output.host_peak_bound_bytes,
            output.gpu_peak_bound_bytes,
            ctx.resource_accounting().peak_bytes,
            output.raster_metrics.max_cas_retries
        );
    }
    eprintln!("gpu_backward_cas_max_parameter_variation={max_variation:e}");
}
