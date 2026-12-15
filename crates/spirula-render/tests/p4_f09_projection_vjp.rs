use spirula_core::{
    CameraPose, CancelReason, CancelToken, ErrorCode, GaussianSplat, OpenCvDistortion,
    PinholeCamera, Quat, SplatSet, Vec3, quat_wxyz, try_quat_wxyz,
};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_render::{
    ColorSpace, CpuProjectionVjp, CpuRasterVjp, CpuTrainingForward, ParameterGradient,
    PixelGradient, ProjectionVjpOptions, RasterVjpOptions, RenderPrimitive, RenderRequest,
    RenderThresholds, TrainingForwardOptions,
};
use spirula_render::{GpuProjectionVjp, GpuProjectionVjpOptions};

fn request(clamp_sign: f64) -> RenderRequest {
    let pose = CameraPose::try_new(
        *Quat::from_euler_angles(0.2, -0.15, 0.3)
            .to_rotation_matrix()
            .matrix(),
        Vec3::new(0.1, -0.2, 0.3),
    )
    .unwrap();
    let camera = PinholeCamera::try_new(
        17,
        9,
        10.0,
        11.0,
        8.5,
        4.5,
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
        pose,
    )
    .unwrap();
    let splats = (0..3)
        .map(|i| {
            let gl = if i == 2 {
                Vec3::new(0.0, 0.0, 2.0)
            } else if clamp_sign != 0.0 {
                Vec3::new(5.0 * clamp_sign, -3.0 * clamp_sign, -2.0 - i as f64)
            } else {
                Vec3::new(0.15, -0.12, -2.0 - i as f64)
            };
            GaussianSplat::try_new(
                pose.rotation() * gl + pose.translation(),
                try_quat_wxyz(0.8, 0.3, -0.2, 0.5).unwrap(),
                if clamp_sign != 0.0 {
                    Vec3::new(2.0, 1.5, 1.0)
                } else {
                    Vec3::new(-0.4, -0.7, -0.3)
                },
                -0.5 + i as f64 * 0.1,
                Vec3::new(0.2, if i == 0 { -2.5 } else { 0.4 }, 0.7),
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

fn pixels() -> Vec<PixelGradient> {
    (0..17 * 9)
        .map(|i| PixelGradient {
            rgb: [0.3 + 0.001 * i as f64, -0.2, 0.4],
            alpha: -0.1,
            expected_depth: 0.25,
            ..PixelGradient::ZERO
        })
        .collect()
}

fn raster(request: &RenderRequest) -> spirula_render::RasterVjpOutput {
    let state = CpuTrainingForward::run(request, TrainingForwardOptions::default()).unwrap();
    CpuRasterVjp::run(request, &state, &pixels(), RasterVjpOptions::default()).unwrap()
}

fn objective(request: &RenderRequest) -> f64 {
    let state = CpuTrainingForward::run(request, TrainingForwardOptions::default()).unwrap();
    state
        .image
        .pixels
        .iter()
        .zip(pixels())
        .map(|(p, g)| {
            p.rgb.iter().zip(g.rgb).map(|(v, g)| v * g).sum::<f64>()
                + p.alpha * g.alpha
                + p.expected_depth * g.expected_depth
        })
        .sum()
}

fn perturb(request: &RenderRequest, source: usize, parameter: usize, delta: f64) -> RenderRequest {
    let mut next = request.clone();
    let old = request.scene.splats()[source];
    let mut mean = old.mean();
    let mut rotation = quat_wxyz(&old.rotation());
    let mut scale = old.scale_log();
    let mut logit = old.opacity_logit();
    let mut dc = old.dc();
    match parameter {
        0..=2 => mean[parameter] += delta,
        3..=6 => rotation[parameter - 3] += delta,
        7..=9 => scale[parameter - 7] += delta,
        10 => logit += delta,
        _ => dc[parameter - 11] += delta,
    }
    let mut splats = request.scene.splats().to_vec();
    splats[source] = GaussianSplat::try_new(
        mean,
        try_quat_wxyz(rotation[0], rotation[1], rotation[2], rotation[3]).unwrap(),
        scale,
        logit,
        dc,
    )
    .unwrap();
    next.scene = SplatSet::try_from_splats(splats).unwrap();
    next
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

fn check_finite_difference(clamp_sign: f64) {
    let request = request(clamp_sign);
    let output =
        CpuProjectionVjp::run(&request, &raster(&request), ProjectionVjpOptions::default())
            .unwrap();
    output.validate(3).unwrap();
    let eps = 1e-5;
    let mut max_error = 0.0_f64;
    for (source, gradient) in output.gradients.iter().take(3).enumerate() {
        for (parameter, analytic) in values(*gradient).into_iter().enumerate() {
            let finite = (objective(&perturb(&request, source, parameter, eps))
                - objective(&perturb(&request, source, parameter, -eps)))
                / (2.0 * eps);
            let error = (analytic - finite).abs();
            max_error = max_error.max(error);
            assert!(
                error < 3e-6 + 3e-5 * finite.abs(),
                "clamp={clamp_sign} source={source} parameter={parameter} analytic={analytic:e} finite={finite:e} error={error:e}"
            );
        }
        let q = quat_wxyz(&request.scene.splats()[source].rotation());
        let radial = q
            .iter()
            .zip(gradient.rotation_wxyz)
            .map(|(q, g)| q * g)
            .sum::<f64>();
        assert!(
            radial.abs() < 1e-10,
            "normalization must remove radial quaternion gradient"
        );
    }
    assert!(values(output.gradients[2]).iter().all(|v| *v == 0.0));
    assert_eq!(output.gradients[0].dc[1], 0.0, "SH0 lower color clamp");
    eprintln!(
        "parameter_vjp_f64 clamp={clamp_sign} parameters=42 eps={eps:e} max_absolute_error={max_error:e} retained={} host_peak={}",
        output.retained_host_bytes, output.host_peak_bound_bytes
    );
}

#[test]
fn full_cpu_rgb_alpha_depth_vjp_matches_every_stored_parameter() {
    check_finite_difference(0.0);
}

#[test]
fn covariance_jacobian_clamp_derivatives_match_both_saturated_sides() {
    check_finite_difference(1.0);
    check_finite_difference(-1.0);
}

#[test]
fn invalid_modes_shapes_budgets_nonfinite_and_cancel_are_typed() {
    let request = request(0.0);
    let raster = raster(&request);
    let mut changed = request.clone();
    changed.sh_degree = 1;
    assert_eq!(
        CpuProjectionVjp::run(&changed, &raster, ProjectionVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::UnimplementedOption
    );
    changed = request.clone();
    changed.camera = PinholeCamera::try_new(
        17,
        9,
        10.0,
        11.0,
        8.5,
        4.5,
        OpenCvDistortion::try_new(0.1, 0.0, 0.0, 0.0).unwrap(),
        request.camera.pose(),
    )
    .unwrap();
    assert_eq!(
        CpuProjectionVjp::run(&changed, &raster, ProjectionVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::UnimplementedOption
    );
    let mut corrupt = raster.clone();
    corrupt.gradients[0].opacity = f64::NAN;
    assert_eq!(
        CpuProjectionVjp::run(&request, &corrupt, ProjectionVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    let mut corrupt = raster.clone();
    corrupt.width += 1;
    assert_eq!(
        CpuProjectionVjp::run(&request, &corrupt, ProjectionVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    assert_eq!(
        CpuProjectionVjp::run(
            &request,
            &raster,
            ProjectionVjpOptions { max_host_bytes: 1 }
        )
        .unwrap_err()
        .code(),
        ErrorCode::ValueOutOfRange
    );
    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    assert_eq!(
        CpuProjectionVjp::run_cancellable(
            &request,
            &raster,
            ProjectionVjpOptions::default(),
            &cancel
        )
        .unwrap_err()
        .code(),
        ErrorCode::Canceled
    );

    let output = CpuProjectionVjp::run(&request, &raster, ProjectionVjpOptions::default()).unwrap();
    let mut corrupt = output.clone();
    corrupt.gradients[0].mean[0] = f64::NAN;
    assert!(corrupt.validate(3).is_err());
    let mut corrupt = output;
    corrupt.gradients[0].source_index = 10;
    assert!(corrupt.validate(3).is_err());
}

#[test]
fn invalid_scene_parameters_and_peak_budget_fail_without_partial_output() {
    let req = request(0.0);
    let raster = raster(&req);
    let old = req.scene.splats()[0];
    for bad in [
        GaussianSplat::try_new(
            Vec3::new(f64::NAN, 0.0, -2.0),
            old.rotation(),
            old.scale_log(),
            old.opacity_logit(),
            old.dc(),
        )
        .unwrap(),
        GaussianSplat::try_new(
            old.mean(),
            old.rotation(),
            Vec3::new(700.0, 700.0, 700.0),
            old.opacity_logit(),
            old.dc(),
        )
        .unwrap(),
    ] {
        let mut changed = req.clone();
        let mut splats = changed.scene.splats().to_vec();
        splats[0] = bad;
        changed.scene = SplatSet::try_from_splats(splats).unwrap();
        assert_eq!(
            CpuProjectionVjp::run(&changed, &raster, ProjectionVjpOptions::default())
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange
        );
    }
    let output = CpuProjectionVjp::run(&req, &raster, ProjectionVjpOptions::default()).unwrap();
    assert_eq!(
        CpuProjectionVjp::run(
            &req,
            &raster,
            ProjectionVjpOptions {
                max_host_bytes: output.retained_host_bytes
            }
        )
        .unwrap_err()
        .code(),
        ErrorCode::ValueOutOfRange
    );
}

#[test]
fn sh0_view_direction_is_constant_and_saturated_opacity_has_zero_chain() {
    let mut req = request(0.0);
    let old = req.scene.splats()[0];
    let mut splats = req.scene.splats().to_vec();
    splats[0] = GaussianSplat::try_new(
        old.mean(),
        old.rotation(),
        old.scale_log(),
        1000.0,
        old.dc(),
    )
    .unwrap();
    req.scene = SplatSet::try_from_splats(splats).unwrap();
    let mut g = raster(&req);
    for source in &mut g.gradients {
        source.pixel = [0.0; 2];
        source.covariance = [0.0; 3];
        source.ray_depth = 0.0;
    }
    let output = CpuProjectionVjp::run(&req, &g, ProjectionVjpOptions::default()).unwrap();
    assert_eq!(output.gradients[0].opacity_logit, 0.0);
    assert_eq!(output.gradients[0].mean, [0.0; 3]);
    assert_eq!(output.gradients[0].rotation_wxyz, [0.0; 4]);
    assert_eq!(output.gradients[0].scale_log, [0.0; 3]);
}

fn host() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {err:?}"
            );
            eprintln!("parameter VJP GPU test skipped: {err:?}");
            None
        }
    }
}

// Truck frame 233, row 89922. Adjacent FP32 covariance inputs previously
// moved a post-Adam quaternion component by 2.91e-5 on Metal.
#[test]
fn near_isotropic_rotation_tracks_cpu_for_adjacent_covariances() {
    let Some(mut ctx) = host() else { return };
    let pose = CameraPose::try_new(
        spirula_core::try_mat3_row_major([
            -0.7817893532105941,
            0.1956909892965862,
            -0.5920392249798024,
            0.07967680721524387,
            -0.9103417065271019,
            -0.40611523456933846,
            -0.6184310904203852,
            -0.3646683617555097,
            0.6961034207185071,
        ])
        .unwrap(),
        Vec3::new(-3.4000842147748105, -0.3531728722191132, 1.4274549376153172),
    )
    .unwrap();
    let camera = PinholeCamera::try_new(
        979,
        546,
        581.924560546875,
        578.6701049804688,
        489.5,
        273.0,
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
        pose,
    )
    .unwrap();
    let word = |bits| f64::from(f32::from_bits(bits));
    let row = [
        1022942730, 1070491291, 3218152730, 3200066742, 1030431452, 3209008770, 1057204689,
        3229829757, 3229833534, 3229832621, 3221867626,
    ]
    .map(word);
    let splat = GaussianSplat::try_new(
        Vec3::from_row_slice(&row[..3]),
        try_quat_wxyz(row[3], row[4], row[5], row[6]).unwrap(),
        Vec3::from_row_slice(&row[7..10]),
        row[10],
        Vec3::zeros(),
    )
    .unwrap();
    let req = RenderRequest::try_new(
        camera,
        SplatSet::try_from_splats(vec![splat]).unwrap(),
        RenderPrimitive::Gaussian3d,
        ColorSpace::LinearRgb,
        0,
        RenderThresholds::default(),
    )
    .unwrap();
    for first in [3033545937, 3033545938] {
        let gradients = vec![spirula_render::SourceGradient {
            source_index: 0,
            color: [0.0; 3],
            opacity: 0.0,
            pixel: [0.0; 2],
            covariance: [first, 866170373, 3028943362].map(word),
            ray_depth: 0.0,
        }];
        let bytes =
            (gradients.capacity() * size_of::<spirula_render::SourceGradient>()) as u64 + 256;
        let raster = spirula_render::RasterVjpOutput {
            contract_version: spirula_render::RASTER_VJP_CONTRACT_VERSION,
            width: 979,
            height: 546,
            gradients,
            processed_pixels: 979 * 546,
            processed_layers: 84,
            cutoff_skipped_layers: 0,
            early_out_pixels: 0,
            retained_host_bytes: bytes,
            host_peak_bound_bytes: bytes,
        };
        let cpu = CpuProjectionVjp::run(&req, &raster, ProjectionVjpOptions::default()).unwrap();
        let (gpu, _) =
            GpuProjectionVjp::run(&mut ctx, &req, &raster, GpuProjectionVjpOptions::default())
                .unwrap();
        let reference = cpu.gradients[0].rotation_wxyz;
        let actual = gpu.gradients[0].rotation_wxyz;
        eprintln!("cov={first} CPU {reference:?} GPU {actual:?}");
        for j in 0..4 {
            assert!(
                (actual[j] - reference[j]).abs() < 1e-14,
                "cov={first} component {j}"
            );
        }
    }
}

#[test]
fn large_finite_log_scales_preserve_rotation_vjp() {
    use spirula_render::{GpuRasterVjp, GpuRasterVjpOptions, GpuTrainingForward};
    let Some(mut ctx) = host() else { return };
    let camera = PinholeCamera::try_new(
        17,
        9,
        10.0,
        11.0,
        8.5,
        4.5,
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    // Keep projected size fixed. Test both sides of the small-gap expansion
    // with the adjacent representable log scales at 44.5.
    let ulp = 2.0_f64.powi(-18);
    for s in [
        0.0_f64,
        42.0 - ulp,
        42.0,
        42.0 + ulp,
        44.0,
        44.25,
        44.375,
        44.5,
        45.0,
    ] {
        for gap in [
            0.0,
            1.0 / 4096.0,
            1.0 / 64.0,
            0.0625 - ulp,
            0.0625,
            0.0625 + ulp,
            0.125,
        ] {
            let rotation = if gap == 0.0 {
                Quat::identity()
            } else {
                try_quat_wxyz(0.8, 0.3, -0.2, 0.5).unwrap()
            };
            let splat = GaussianSplat::try_new(
                Vec3::new(0.0, 0.0, -(s - 2.0).exp()),
                rotation,
                Vec3::new(s, s - gap, s - 2.0 * gap),
                0.1,
                Vec3::zeros(),
            )
            .unwrap();
            let req = RenderRequest::try_new(
                camera,
                SplatSet::try_from_splats(vec![splat]).unwrap(),
                RenderPrimitive::Gaussian3d,
                ColorSpace::LinearRgb,
                0,
                RenderThresholds::default(),
            )
            .unwrap();
            let (state, _) =
                GpuTrainingForward::run(&mut ctx, &req, TrainingForwardOptions::default()).unwrap();
            let pixels = [PixelGradient {
                rgb: [1.0, -1.0, 0.0],
                ..PixelGradient::ZERO
            }; 153];
            let (output, _) = GpuRasterVjp::run(
                &mut ctx,
                &req,
                &state,
                &pixels,
                GpuRasterVjpOptions::default(),
            )
            .unwrap();
            let mut raster = output.raster;
            assert_eq!(raster.processed_layers, 153);
            assert!(raster.gradients[0].color[0] > 0.0);
            assert_eq!(raster.gradients[0].covariance, [0.0; 3]);
            if gap != 0.0 {
                raster.gradients[0].covariance = [0.125, 0.25, -0.125];
            }
            let cpu =
                CpuProjectionVjp::run(&req, &raster, ProjectionVjpOptions::default()).unwrap();
            let (gpu, _) =
                GpuProjectionVjp::run(&mut ctx, &req, &raster, GpuProjectionVjpOptions::default())
                    .unwrap_or_else(|err| panic!("s={s} gap={gap} {err:?}"));
            if gap == 0.0 {
                assert_eq!(gpu.gradients[0].rotation_wxyz, [0.0; 4]);
            }
            for (j, (expected, actual)) in values(cpu.gradients[0])
                .into_iter()
                .zip(values(gpu.gradients[0]))
                .enumerate()
            {
                assert!(
                    (expected - actual).abs() < 2e-4 + 2e-4 * expected.abs(),
                    "s={s} gap={gap} component={j} CPU={expected} GPU={actual}"
                );
            }
            drop(state);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
}

#[test]
fn gpu_parameter_vjp_matches_full_cpu_finite_difference_and_releases() {
    let Some(mut ctx) = host() else { return };
    for sign in [0.0, 1.0, -1.0] {
        let req = request(sign);
        let raster = raster(&req);
        let (gpu, metrics) =
            GpuProjectionVjp::run(&mut ctx, &req, &raster, GpuProjectionVjpOptions::default())
                .unwrap();
        let eps = 1e-5;
        let mut max_error = 0.0_f64;
        for (source, gradient) in gpu.gradients.iter().take(3).enumerate() {
            for (parameter, analytic) in values(*gradient).into_iter().enumerate() {
                let finite = (objective(&perturb(&req, source, parameter, eps))
                    - objective(&perturb(&req, source, parameter, -eps)))
                    / (2.0 * eps);
                let error = (analytic - finite).abs();
                max_error = max_error.max(error);
                assert!(
                    error < 2e-4 + 2e-4 * finite.abs(),
                    "GPU sign={sign} source={source} parameter={parameter} analytic={analytic:e} finite={finite:e} error={error:e}"
                );
            }
        }
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        assert_eq!(ctx.pending_resource_counts().commands, 0);
        eprintln!(
            "parameter_vjp_gpu adapter={} clamp={sign} max_fd_error={max_error:e} gpu_peak={} host_peak={} dispatches={} encode_ns={} sync_ns={} after_drop=0",
            metrics.adapter,
            metrics.accounted_peak_bound_bytes,
            metrics.host_peak_bound_bytes,
            metrics.dispatch_count,
            metrics.encode_ns,
            metrics.sync_ns
        );
    }
}

#[test]
fn gpu_parameter_vjp_budget_cancel_pending_and_f32_failures_are_recoverable() {
    use spirula_gpu::{BufferDesc, BufferUsage, ResourceLabel};
    let Some(mut ctx) = host() else { return };
    let req = request(0.0);
    let raster = raster(&req);
    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    assert_eq!(
        GpuProjectionVjp::run_cancellable(
            &mut ctx,
            &req,
            &raster,
            GpuProjectionVjpOptions::default(),
            &cancel
        )
        .unwrap_err()
        .code(),
        ErrorCode::Canceled
    );
    assert_eq!(
        GpuProjectionVjp::run(
            &mut ctx,
            &req,
            &raster,
            GpuProjectionVjpOptions {
                max_gpu_bytes: 1,
                ..GpuProjectionVjpOptions::default()
            }
        )
        .unwrap_err()
        .code(),
        ErrorCode::AllocationFailed
    );
    let mut bad = raster.clone();
    bad.gradients[0].color[0] = 1e-300;
    assert_eq!(
        GpuProjectionVjp::run(&mut ctx, &req, &bad, GpuProjectionVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let buffer = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:render:buffer:unrelated-vjp-test").unwrap(),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    ctx.upload_buffer(&buffer, 0, &[0; 16]).unwrap();
    let before = ctx.pending_resource_counts();
    assert_eq!(
        GpuProjectionVjp::run(&mut ctx, &req, &raster, GpuProjectionVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    assert_eq!(ctx.pending_resource_counts().commands, before.commands);
    ctx.abandon_unsubmitted_pending();
    drop(buffer);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    GpuProjectionVjp::run(&mut ctx, &req, &raster, GpuProjectionVjpOptions::default()).unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn gpu_parameter_vjp_non_workgroup_aligned_dense_full_order() {
    let Some(mut ctx) = host() else { return };
    let mut req = request(0.0);
    let source = req.scene.splats()[0];
    req.scene = SplatSet::try_from_splats(vec![source; 65]).unwrap();
    let g = raster(&req);
    let cpu = CpuProjectionVjp::run(&req, &g, ProjectionVjpOptions::default()).unwrap();
    let (gpu, _) =
        GpuProjectionVjp::run(&mut ctx, &req, &g, GpuProjectionVjpOptions::default()).unwrap();
    for (cpu, gpu) in cpu.gradients.iter().zip(&gpu.gradients) {
        assert_eq!(cpu.source_index, gpu.source_index);
        for (cpu, gpu) in values(*cpu).into_iter().zip(values(*gpu)) {
            assert!((cpu - gpu).abs() < 2e-4 + 2e-4 * cpu.abs());
        }
    }
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn gpu_parameter_vjp_timeout_retains_then_reclaims_and_shader_range_error_retries() {
    use std::time::Duration;
    let Some(mut ctx) = host() else { return };
    let req = request(1.0);
    let g = raster(&req);
    ctx.inject_next_wait_timeout();
    assert_eq!(
        GpuProjectionVjp::run(&mut ctx, &req, &g, GpuProjectionVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::SubmitFailed
    );
    assert!(ctx.retained_submission_count() > 0);
    assert!(ctx.resource_accounting().current_bytes > 0);
    ctx.wait_retained_submissions(Some(Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.retained_submission_count(), 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let mut bad = g.clone();
    bad.gradients[0].covariance = [1e38; 3];
    assert_eq!(
        GpuProjectionVjp::run(&mut ctx, &req, &bad, GpuProjectionVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_submit_error();
    assert_eq!(
        GpuProjectionVjp::run(&mut ctx, &req, &g, GpuProjectionVjpOptions::default())
            .unwrap_err()
            .code(),
        ErrorCode::SubmitFailed
    );
    assert_eq!(ctx.pending_resource_counts().commands, 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    GpuProjectionVjp::run(&mut ctx, &req, &g, GpuProjectionVjpOptions::default()).unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn parameter_dispatch_rejects_another_shader_family() {
    use spirula_gpu::{
        AFFINE_U32_WGSL, BufferDesc, BufferUsage, ComputePipelineDesc, ResourceLabel, SpecConstants,
    };
    let Some(mut ctx) = host() else { return };
    let pipeline = ctx
        .obtain_compute_pipeline(ComputePipelineDesc {
            source: AFFINE_U32_WGSL.to_owned(),
            entry_point: "main".to_owned(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: ResourceLabel::parse("spirula:render:pipeline:parameter-family-test").unwrap(),
        })
        .unwrap();
    let mut buffers = Vec::new();
    for name in ["params", "input", "output"] {
        buffers.push(
            ctx.create_buffer(BufferDesc {
                label: ResourceLabel::parse(&format!(
                    "spirula:render:buffer:parameter-family-{name}"
                ))
                .unwrap(),
                size: 16,
                usage: if name == "params" {
                    BufferUsage::UNIFORM_UPLOAD
                } else {
                    BufferUsage::STORAGE_COPY
                },
            })
            .unwrap(),
        );
    }
    assert_eq!(
        ctx.dispatch_projection_vjp(&pipeline, &buffers[0], &buffers[1], &buffers[2], 16, 16, 1)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    assert_eq!(ctx.pending_resource_counts().commands, 0);
    drop(buffers);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}
