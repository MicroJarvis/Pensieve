//! Saved training state is produced by the same real GPU chain as preview.
use spirula_core::{
    CameraPose, CancelReason, CancelToken, ErrorCode, GaussianSplat, OpenCvDistortion,
    PinholeCamera, Quat, SplatSet, try_vec3,
};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_render::{
    BackgroundPolicy, ColorSpace, CpuTrainingForward, ForwardStatePolicy, GpuCompositor,
    GpuTrainingForward, NO_SOURCE, RenderPrimitive, RenderRequest, RenderThresholds,
    TrainingForwardOptions,
};

fn host() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable: {err:?}"
            );
            eprintln!("training forward GPU test skipped: {err:?}");
            None
        }
    }
}

fn request(n: usize, culled: bool) -> RenderRequest {
    let camera = PinholeCamera::try_new(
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
    let splats = (0..n)
        .map(|i| {
            GaussianSplat::try_new(
                try_vec3(
                    (i % 3) as f64 * 0.001,
                    0.0,
                    if culled || i == n - 1 { 2.0 } else { -2.0 },
                )
                .unwrap(),
                Quat::identity(),
                try_vec3(2.0, 2.0, 2.0).unwrap(),
                -0.7,
                try_vec3(0.1, -0.2, 0.3).unwrap(),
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

#[test]
fn gpu_saved_pressure_state_matches_preview_cpu_and_releases_resources() {
    let Some(mut ctx) = host() else { return };
    let request = request(65, false);
    let mut options = TrainingForwardOptions::default();
    options.composite.background = BackgroundPolicy::Constant([0.1, 0.2, 0.3]);
    let cpu = CpuTrainingForward::run(&request, options).unwrap();
    let (saved, metrics) = GpuTrainingForward::run(&mut ctx, &request, options).unwrap();
    saved.validate().unwrap();
    assert_eq!(saved.visible_to_full, cpu.visible_to_full);
    assert_eq!(saved.full_to_visible, cpu.full_to_visible);
    assert_eq!(saved.full_to_visible[64], NO_SOURCE);
    assert!(metrics.dispatch_count > 0);
    assert_eq!(metrics.pair_count, 64 * 300);
    assert!(saved.retained_host_bytes <= options.max_state_host_bytes);
    assert!(metrics.host_peak_bound_bytes <= options.composite.max_host_bytes);
    let max_error = saved
        .image
        .pixels
        .iter()
        .zip(&cpu.image.pixels)
        .flat_map(|(gpu, cpu)| {
            gpu.rgb
                .into_iter()
                .zip(cpu.rgb)
                .map(|(a, b)| (a - b).abs())
                .chain([
                    (gpu.transmittance - cpu.transmittance).abs(),
                    (gpu.expected_depth - cpu.expected_depth).abs(),
                    (gpu.median_depth - cpu.median_depth).abs(),
                ])
        })
        .fold(0.0_f64, f64::max);
    assert!(max_error < 2e-5, "maximum GPU/CPU error {max_error}");
    let (preview, _) = GpuCompositor::compose(&mut ctx, &request, options.composite).unwrap();
    assert_eq!(saved.image, preview);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let pending = ctx.pending_resource_counts();
    assert_eq!(
        (
            pending.commands,
            pending.stagings,
            pending.buffers,
            pending.textures
        ),
        (0, 0, 0, 0)
    );
    eprintln!(
        "training_forward adapter={} pairs={} retained={} host_peak={} gpu_peak={} max_cpu_error={max_error:e} after_drop=0",
        metrics.adapter,
        metrics.pair_count,
        saved.retained_host_bytes,
        metrics.host_peak_bound_bytes,
        metrics.accounted_peak_bound_bytes
    );
    drop(saved);
    let (recompute, _) = GpuTrainingForward::run(
        &mut ctx,
        &request,
        TrainingForwardOptions {
            state_policy: ForwardStatePolicy::Recompute,
            ..options
        },
    )
    .unwrap();
    assert_eq!(recompute.image, preview);
    assert!(!recompute.has_saved_intermediates());
    assert!(recompute.retained_host_bytes < cpu.retained_host_bytes);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn all_culled_gpu_state_has_empty_mapping_and_shader_background() {
    let Some(mut ctx) = host() else { return };
    let request = request(3, true);
    let options = TrainingForwardOptions::default();
    let (saved, metrics) = GpuTrainingForward::run(&mut ctx, &request, options).unwrap();
    assert!(saved.visible_to_full.is_empty());
    assert_eq!(saved.full_to_visible, vec![NO_SOURCE; 3]);
    assert_eq!(metrics.pair_count, 0);
    assert!(metrics.dispatch_count > 0);
    assert!(
        saved
            .image
            .pixels
            .iter()
            .all(|p| p.rgb == [0.0; 3] && p.transmittance == 1.0)
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn cancellation_and_insufficient_budgets_leave_no_gpu_resources() {
    let Some(mut ctx) = host() else { return };
    let request = request(3, false);
    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    assert_eq!(
        GpuTrainingForward::run_cancellable(
            &mut ctx,
            &request,
            TrainingForwardOptions::default(),
            &cancel
        )
        .unwrap_err()
        .code(),
        ErrorCode::Canceled
    );
    let tiny_state = TrainingForwardOptions {
        max_state_host_bytes: 1,
        ..TrainingForwardOptions::default()
    };
    assert_eq!(
        GpuTrainingForward::run(&mut ctx, &request, tiny_state)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    let mut tiny_host = TrainingForwardOptions::default();
    tiny_host.composite.max_host_bytes = 64;
    assert_eq!(
        GpuTrainingForward::run(&mut ctx, &request, tiny_host)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    let mut tiny_gpu = TrainingForwardOptions::default();
    tiny_gpu.composite.max_gpu_bytes = 1;
    assert_eq!(
        GpuTrainingForward::run(&mut ctx, &request, tiny_gpu)
            .unwrap_err()
            .code(),
        ErrorCode::AllocationFailed
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    assert_eq!(ctx.pending_resource_counts().commands, 0);
    GpuTrainingForward::run(&mut ctx, &request, TrainingForwardOptions::default()).unwrap();
}
