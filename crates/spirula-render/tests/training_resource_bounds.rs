use spirula_core::{
    CameraPose, CancelToken, GaussianSplat, OpenCvDistortion, PinholeCamera, Quat, SplatSet, Vec3,
};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_render::{
    ColorSpace, CpuTileBuilder, GpuBackward, GpuRasterVjpOptions, GpuTrainingForward,
    PixelGradient, RenderPrimitive, RenderRequest, RenderThresholds, TrainingForwardOptions,
    TrainingRenderBounds,
};

fn request(width: u32, height: u32, n: usize) -> RenderRequest {
    let camera = PinholeCamera::try_new(
        width,
        height,
        16.0,
        16.0,
        f64::from(width) * 0.5,
        f64::from(height) * 0.5,
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let splats = (0..n)
        .map(|i| {
            GaussianSplat::try_new(
                Vec3::new(0.0, 0.0, -2.0 - i as f64 * 0.001),
                Quat::identity(),
                Vec3::repeat(0.0),
                -3.0,
                Vec3::repeat(0.1),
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
fn coincident_sources_are_not_truncated_to_64_per_pixel() {
    let options = TrainingForwardOptions::default();
    let scene = request(1, 1, 65);
    let bounds = TrainingRenderBounds::for_shape(1, 1, 65, options).unwrap();
    let bins = CpuTileBuilder::build(&scene, options.composite.tile).unwrap();
    assert_eq!(bins.pairs.len(), 65);
    assert_eq!(bounds.pair_bound, bins.pairs.len() as u64);
    assert_eq!(bounds.tiles, 1);
    assert_eq!(bounds.candidate_visit_bound, 65 * 8 * 8);
    assert!(bounds.forward_gpu_peak_bytes > bounds.max_buffer_bytes);
    assert!(bounds.backward_gpu_peak_bytes > bounds.max_buffer_bytes);
}

#[test]
fn geometry_pair_bound_respects_explicit_caps_and_dimension_validation() {
    let mut options = TrainingForwardOptions::default();
    options.composite.max_pairs = 70;
    let bounds = TrainingRenderBounds::for_shape(17, 9, 65, options).unwrap();
    assert_eq!(bounds.tiles, 6);
    assert_eq!(bounds.pair_bound, 70);
    assert!(TrainingRenderBounds::for_shape(0, 1, 1, options).is_err());
    assert!(TrainingRenderBounds::for_shape(1, 1, 0, options).is_err());
    assert!(TrainingRenderBounds::for_shape(1, 1, u64::MAX, options).is_err());
    options.state_policy = spirula_render::ForwardStatePolicy::Recompute;
    assert!(TrainingRenderBounds::for_shape(1, 1, 1, options).is_err());
}

#[test]
fn shape_bounds_cover_actual_gpu_forward_backward_and_release() {
    let mut context = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(context) => context,
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "GPU required: {error:?}"
            );
            return;
        }
    };
    for (width, height, count) in [(1, 1, 65), (17, 9, 65), (160, 120, 65)] {
        let scene = request(width, height, count);
        let options = TrainingForwardOptions::default();
        let bounds = TrainingRenderBounds::for_shape(width, height, count as u64, options).unwrap();
        assert_eq!(context.resource_accounting().current_bytes, 0);
        let (forward, metrics) = GpuTrainingForward::run(&mut context, &scene, options).unwrap();
        assert!(metrics.pair_count <= bounds.pair_bound);
        assert!(metrics.accounted_peak_bound_bytes <= bounds.forward_gpu_peak_bytes);
        assert!(metrics.host_peak_bound_bytes <= bounds.forward_host_peak_bytes);
        assert!(forward.retained_host_bytes <= bounds.forward_retained_host_bytes);
        let mut gradient = PixelGradient::ZERO;
        gradient.rgb = [0.1, -0.2, 0.3];
        let backward = GpuBackward::run(
            &mut context,
            &scene,
            &forward,
            &vec![gradient; (width * height) as usize],
            GpuRasterVjpOptions::default(),
            &CancelToken::new(),
        )
        .unwrap();
        assert!(backward.host_peak_bound_bytes <= bounds.backward_host_peak_bytes);
        assert!(backward.gpu_peak_bound_bytes <= bounds.backward_gpu_peak_bytes);
        eprintln!(
            "shape={width}x{height} sources={count} pairs={}/{} forward_gpu={}/{} backward_gpu={}/{} max_buffer={}",
            metrics.pair_count,
            bounds.pair_bound,
            metrics.accounted_peak_bound_bytes,
            bounds.forward_gpu_peak_bytes,
            backward.gpu_peak_bound_bytes,
            bounds.backward_gpu_peak_bytes,
            bounds.max_buffer_bytes,
        );
        assert!(
            context.resource_accounting().peak_bytes
                <= bounds
                    .forward_gpu_peak_bytes
                    .max(bounds.backward_gpu_peak_bytes)
        );
        assert_eq!(context.resource_accounting().current_bytes, 0);
    }
}
