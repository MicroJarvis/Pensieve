use nalgebra::Vector3;
use spirula_core::{
    CameraPose, CancelReason, CancelToken, ColorBasis, ColorGamut, ColorTransfer, DomainError,
    ErrorCode, OpenCvDistortion, PinholeCamera, ReferenceModelTensors, WorkingColorSpace,
};
use spirula_render::{
    DensifyAccumMode, DeviceModelRows, NativeModelGradients, NativeModelIdentity,
    NativeRenderOptions, NativeRenderRequest, NativeRenderer, PixelGradient, RenderThresholds,
    ScoreMapIdentity, TrainingTileMask,
};

#[derive(Clone)]
struct Model {
    means: Vec<Vector3<f32>>,
    q: Vec<[f32; 4]>,
    scales: Vec<Vector3<f32>>,
    opacity: Vec<f32>,
    dc: Vec<Vector3<f32>>,
    row: Vec<f32>,
    count: usize,
    sh: u32,
    sb: u32,
}
impl Model {
    fn new(sh: u32, sb: u32) -> Self {
        let stride = ColorBasis::try_new(sh, sb).unwrap().row_floats();
        let mut m = Self {
            means: vec![Vector3::zeros(); 4],
            q: vec![[0.0; 4]; 4],
            scales: vec![Vector3::zeros(); 4],
            opacity: vec![0.0; 4],
            dc: vec![Vector3::zeros(); 4],
            row: vec![0.0; 4 * stride],
            count: 2,
            sh,
            sb,
        };
        for i in 0..2 {
            m.means[i] = Vector3::new(0.2, -0.3, if i == 0 { -2.0 } else { 2.0 });
            m.q[i] = [0.9, 0.25, -0.2, 0.4];
            m.scales[i] = Vector3::new(-0.2, -0.5, 0.1);
            m.opacity[i] = -0.4;
            m.dc[i] = Vector3::new(0.5, 0.3, 1.0);
            for j in 0..stride {
                m.row[i * stride + j] = ((j * 7 % 19) as f32 - 9.0) * 0.02;
            }
            for l in 0..sb as usize {
                let at = i * stride + 3 * (sh * (sh + 2)) as usize + 6 * l;
                m.row[at..at + 6].copy_from_slice(&[0.4, -0.2, 0.7, 2.7, 0.4, -0.7]);
            }
        }
        m
    }
    fn request(&self, active: i32) -> NativeRenderRequest<'_> {
        self.request_camera(active, camera())
    }
    fn request_camera(&self, active: i32, camera: PinholeCamera) -> NativeRenderRequest<'_> {
        NativeRenderRequest::try_new(
            camera,
            self.tensors(),
            self.count,
            ColorBasis::try_new(self.sh, self.sb)
                .unwrap()
                .activate_sh(active),
            WorkingColorSpace {
                gamut: ColorGamut::Rec709,
                linear: true,
                transfer: ColorTransfer::Srgb,
            },
            RenderThresholds::default(),
            &CancelToken::new(),
        )
        .unwrap()
    }
    fn tensors(&self) -> ReferenceModelTensors<'_> {
        ReferenceModelTensors {
            means: &self.means,
            quats_wxyz: &self.q,
            scales_log: &self.scales,
            opacities_logit: &self.opacity,
            features_dc: &self.dc,
            features_sh: &self.row,
        }
    }
    fn perturb(&mut self, index: usize, delta: f32) {
        match index {
            0..=2 => self.means[0][index] += delta,
            3..=6 => self.q[0][index - 3] += delta,
            7..=9 => self.scales[0][index - 7] += delta,
            10 => self.opacity[0] += delta,
            11..=13 => self.dc[0][index - 11] += delta,
            _ => self.row[index - 14] += delta,
        }
    }
}
fn camera() -> PinholeCamera {
    PinholeCamera::try_new(
        7,
        5,
        4.0,
        4.2,
        3.5,
        2.5,
        OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
        CameraPose::identity(),
    )
    .unwrap()
}
fn pixels() -> Vec<PixelGradient> {
    (0..35)
        .map(|i| PixelGradient {
            rgb: [0.007 + i as f64 * 0.0001, -0.002, 0.005],
            alpha: -0.001,
            expected_depth: 0.003,
            ..PixelGradient::ZERO
        })
        .collect()
}
fn flatten(g: &NativeModelGradients) -> Vec<f32> {
    g.means[0]
        .iter()
        .chain(&g.quats_wxyz[0])
        .chain(g.scales_log[0].iter())
        .chain(std::iter::once(&g.opacities_logit[0]))
        .chain(g.features_dc[0].iter())
        .chain(&g.features_sh[..120.min(g.features_sh.len() / g.means.len())])
        .copied()
        .collect()
}
fn all_gradients(g: &NativeModelGradients) -> Vec<f32> {
    let mut values = Vec::new();
    for i in 0..g.means.len() {
        values.extend_from_slice(g.means[i].as_slice());
        values.extend_from_slice(&g.quats_wxyz[i]);
        values.extend_from_slice(g.scales_log[i].as_slice());
        values.push(g.opacities_logit[i]);
        values.extend_from_slice(g.features_dc[i].as_slice());
    }
    values.extend_from_slice(&g.features_sh);
    values
}

fn objective(state: &spirula_render::NativeForwardState) -> f64 {
    state
        .image()
        .pixels
        .iter()
        .zip(pixels())
        .map(|(p, g)| {
            p.rgb.iter().zip(g.rgb).map(|(a, b)| a * b).sum::<f64>()
                + p.alpha * g.alpha
                + p.expected_depth * g.expected_depth
        })
        .sum()
}
fn host() -> Option<spirula_gpu::GpuContext> {
    match spirula_gpu::GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU {e:?}"
            );
            None
        }
    }
}

#[test]
fn resident_training_uses_device_rows_for_masked_forward_and_sync_backward() {
    use spirula_gpu::{BufferDesc, BufferUsage, ResourceLabel};

    let Some(mut ctx) = host() else { return };
    let cancel = CancelToken::new();
    let options = NativeRenderOptions::default();
    let model = Model::new(4, 8);
    let mut shadow = model.clone();
    shadow.means[0].z = 2.0;
    shadow.q[0] = [1.0, 0.0, 0.0, 0.0];
    shadow.scales[0] = Vector3::repeat(-8.0);
    shadow.opacity[0] = -16.0;
    shadow.dc[0] = Vector3::zeros();
    shadow.row.fill(0.0);
    let basis = ColorBasis::try_new(model.sh, model.sb).unwrap();
    let stride = basis.row_floats();
    let mut packed = Vec::new();
    for row in 0..model.count {
        for word in model.means[row]
            .iter()
            .chain(&model.q[row])
            .chain(model.scales[row].iter())
            .chain(std::iter::once(&model.opacity[row]))
            .chain(model.dc[row].iter())
            .chain(&model.row[row * stride..(row + 1) * stride])
        {
            packed.extend_from_slice(&word.to_le_bytes());
        }
        packed.resize(packed.len() + (3 * (14 + stride) + 4) * 4, 0);
    }
    let slot = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:render:buffer:resident-test").unwrap(),
            size: packed.len() as u64,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    ctx.upload_buffer(&slot, 0, &packed).unwrap();
    let submitted = ctx.submit().unwrap();
    ctx.wait(submitted, None).unwrap();
    let device = ctx.device_handle().unwrap();
    let invalid_shadow_quats = vec![[0.0; 4]; shadow.q.len()];
    let make_request = |step, invalid_shadow| {
        let mut tensors = shadow.tensors();
        if invalid_shadow {
            tensors.quats_wxyz = &invalid_shadow_quats;
        }
        let identity = NativeModelIdentity::for_device_step(device, &slot, step);
        NativeRenderRequest::try_new_resident(
            camera(),
            tensors,
            basis.activate_sh(3),
            WorkingColorSpace {
                gamut: ColorGamut::Rec709,
                linear: true,
                transfer: ColorTransfer::Srgb,
            },
            RenderThresholds::default(),
            DeviceModelRows::adam_slot(&slot, model.count, basis, identity).unwrap(),
            &cancel,
        )
        .unwrap()
    };
    let mask =
        TrainingTileMask::from_pixels(7, 5, options.forward.composite.tile, &[true; 35], &cancel)
            .unwrap();
    let run = |ctx: &mut spirula_gpu::GpuContext, request: &NativeRenderRequest<'_>, mask| {
        let state = NativeRenderer::forward_gpu_for_training_with_tile_mask(
            ctx, request, options, mask, &cancel,
        )
        .unwrap();
        let gradients = NativeRenderer::backward_gpu_for_training(
            ctx,
            request,
            &state,
            &pixels(),
            options,
            &cancel,
            |_| Ok(()),
        )
        .unwrap();
        (state, gradients)
    };
    let (expected, expected_gradients) = run(&mut ctx, &model.request(3), Some(mask.clone()));
    let resident_request = make_request(1, false);
    let (resident, resident_gradients) = run(&mut ctx, &resident_request, Some(mask));
    assert_eq!(resident.image(), expected.image());
    assert!(resident.normalized_radii().eq(expected.normalized_radii()));
    for (expected, actual) in all_gradients(&expected_gradients)
        .into_iter()
        .zip(all_gradients(&resident_gradients))
    {
        assert!((actual - expected).abs() < 3e-5 + 3e-4 * expected.abs());
    }
    assert!(
        resident
            .validate_for_source(&make_request(2, false), &cancel)
            .is_err()
    );
    assert!(NativeRenderer::forward_cpu(&resident_request, options, &cancel).is_err());

    let resident_request = make_request(1, true);
    let (uncaptured, uncaptured_gradients) = run(&mut ctx, &resident_request, None);
    let before = ctx.work_counters();
    let live_before = ctx.resource_accounting().current_bytes;
    ctx.start_stage_timing().unwrap();
    let direct =
        NativeRenderer::forward_gpu_for_training(&mut ctx, &resident_request, options, &cancel)
            .unwrap();
    let direct_bytes = ctx.resource_accounting().current_bytes - live_before;
    let after = ctx.work_counters();
    assert_eq!(after.submissions - before.submissions, 2);
    assert_eq!(direct.image(), expected.image());
    assert_eq!(direct.image(), uncaptured.image());
    assert!(direct.normalized_radii().eq(uncaptured.normalized_radii()));
    assert!(direct.normalized_radii().eq(expected.normalized_radii()));
    direct
        .validate_for_source(&resident_request, &cancel)
        .unwrap();
    assert!(
        direct
            .validate_for_source(&make_request(2, true), &cancel)
            .is_err()
    );
    let direct_gradients = NativeRenderer::backward_gpu_for_training(
        &mut ctx,
        &resident_request,
        &direct,
        &pixels(),
        options,
        &cancel,
        |_| Ok(()),
    )
    .unwrap();
    for (expected, actual) in all_gradients(&expected_gradients)
        .into_iter()
        .zip(all_gradients(&direct_gradients))
    {
        assert!((actual - expected).abs() < 3e-5 + 3e-4 * expected.abs());
    }
    for (expected, actual) in all_gradients(&uncaptured_gradients)
        .into_iter()
        .zip(all_gradients(&direct_gradients))
    {
        assert!((actual - expected).abs() < 3e-5 + 3e-4 * expected.abs());
    }
    let report = ctx.finish_stage_timing().unwrap();
    for stage in [
        "projection",
        "raster_forward",
        "raster_backward",
        "raster_backward_clear",
    ] {
        assert_eq!(report.stages[stage].calls, 1);
        assert_eq!(report.stages[stage].gpu_ns.is_some(), report.gpu_timestamps);
    }
    assert_eq!(report.dropped_passes, 0);
    assert_eq!(report.stages["raster_backward_map"].calls, 1);
    let work_counts = report.work_counts;
    if ctx
        .report()
        .unwrap()
        .device_limits
        .max_compute_workgroup_storage_size
        >= 2_208
    {
        assert!(work_counts["raster_backward_source_writebacks"] > 0);
        assert!(
            work_counts["raster_backward_source_writebacks"]
                < work_counts["raster_backward_contributing_layers"]
        );
    }
    let canceled = CancelToken::new();
    let error = NativeRenderer::backward_gpu_for_training(
        &mut ctx,
        &resident_request,
        &direct,
        &pixels(),
        options,
        &canceled,
        |_| {
            canceled.request(CancelReason::User);
            canceled.check()
        },
    )
    .unwrap_err();
    assert_eq!(error.code(), ErrorCode::Canceled);
    let retried = NativeRenderer::backward_gpu_for_training(
        &mut ctx,
        &resident_request,
        &direct,
        &pixels(),
        options,
        &cancel,
        |_| Ok(()),
    )
    .unwrap();
    for (expected, actual) in all_gradients(&direct_gradients)
        .into_iter()
        .zip(all_gradients(&retried))
    {
        assert!((actual - expected).abs() < 3e-5 + 3e-4 * expected.abs());
    }
    drop(direct);
    assert_eq!(ctx.resource_accounting().current_bytes, live_before);

    let before = ctx.work_counters();
    let mut deferred =
        NativeRenderer::forward_gpu_for_device_loss(&mut ctx, &resident_request, options, &cancel)
            .unwrap();
    let work = ctx.work_counters().since(before);
    assert_eq!(
        (work.submissions, work.waits, work.readback_maps),
        (1, 1, 1)
    );
    let compact = std::env::var_os("SPIRULA_COMPACT_RASTER_GRADIENTS")
        .is_some_and(|value| value == "1")
        && ctx
            .report()
            .unwrap()
            .device_limits
            .max_storage_buffers_per_shader_stage
            >= 5;
    assert_eq!(work.readback_bytes, if compact { 24 } else { 20 });
    assert!(deferred.device_radii().is_some());
    assert_eq!(
        deferred.materialize_image(&mut ctx, &cancel).unwrap(),
        expected.image()
    );
    let host_adjoint_gradients = NativeRenderer::backward_gpu_for_training(
        &mut ctx,
        &resident_request,
        &deferred,
        &pixels(),
        options,
        &cancel,
        |_| Ok(()),
    )
    .unwrap();
    for (expected, actual) in all_gradients(&direct_gradients)
        .into_iter()
        .zip(all_gradients(&host_adjoint_gradients))
    {
        assert!((actual - expected).abs() < 3e-5 + 3e-4 * expected.abs());
    }
    drop(deferred);
    assert_eq!(ctx.resource_accounting().current_bytes, live_before);

    let mut replay_options = options;
    replay_options.backward.max_gpu_bytes = 0;
    let replay = NativeRenderer::forward_gpu_for_training(
        &mut ctx,
        &resident_request,
        replay_options,
        &cancel,
    )
    .unwrap();
    let replay_bytes = ctx.resource_accounting().current_bytes - live_before;
    assert_eq!(direct_bytes - replay_bytes, 16 * 7 * 5);
    let replay_gradients = NativeRenderer::backward_gpu_for_training(
        &mut ctx,
        &resident_request,
        &replay,
        &pixels(),
        options,
        &cancel,
        |_| Ok(()),
    )
    .unwrap();
    for (actual, replay) in all_gradients(&direct_gradients)
        .into_iter()
        .zip(all_gradients(&replay_gradients))
    {
        assert!((actual - replay).abs() < 3e-5 + 3e-4 * replay.abs());
    }
}

#[test]
fn native_cpu_training_tile_mask_preserves_supervised_forward_and_backward() {
    let mut model = Model::new(0, 0);
    model.scales[0] = Vector3::repeat(1.0);
    let camera = PinholeCamera::try_new(
        16,
        8,
        4.0,
        4.0,
        8.0,
        4.0,
        OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let request = model.request_camera(0, camera);
    let options = NativeRenderOptions::default();
    let cancel = CancelToken::new();
    let supervised = 4 * 16 + 5;
    let skipped = 4 * 16 + 9;
    let mut raw_mask = [false; 16 * 8];
    raw_mask[supervised] = true;
    let mask =
        TrainingTileMask::from_pixels(16, 8, options.forward.composite.tile, &raw_mask, &cancel)
            .unwrap();
    let full = NativeRenderer::forward_cpu(&request, options, &cancel).unwrap();
    let masked = NativeRenderer::forward_cpu_for_training_with_tile_mask(
        &request,
        options,
        Some(mask),
        &cancel,
    )
    .unwrap();
    assert!(full.image().pixels[supervised].alpha > 0.0);
    assert_eq!(
        masked.image().pixels[supervised],
        full.image().pixels[supervised]
    );
    assert!(full.image().pixels[skipped].alpha > 0.0);
    assert_eq!(masked.image().pixels[skipped], Default::default());
    assert_eq!(full.forward().bins.as_ref().unwrap().pairs.len(), 2);
    assert_eq!(masked.forward().bins.as_ref().unwrap().pairs.len(), 1);
    assert_eq!(
        masked.bounds().retained_host_bound_bytes,
        full.bounds().retained_host_bound_bytes + 4
    );
    let mut upstream = [PixelGradient::ZERO; 16 * 8];
    upstream[supervised].alpha = 1.0;
    let expected =
        NativeRenderer::backward_cpu(&request, &full, &upstream, options, &cancel).unwrap();
    let actual =
        NativeRenderer::backward_cpu(&request, &masked, &upstream, options, &cancel).unwrap();
    assert_eq!(all_gradients(&actual), all_gradients(&expected));
}
#[test]
fn native_composite_backward_matches_all_raw_model_finite_differences() {
    let model = Model::new(4, 8);
    let request = model.request(4);
    let options = NativeRenderOptions::default();
    let cancel = CancelToken::new();
    let state = NativeRenderer::forward_cpu(&request, options, &cancel).unwrap();
    let gradients =
        NativeRenderer::backward_cpu(&request, &state, &pixels(), options, &cancel).unwrap();
    let values = flatten(&gradients);
    let mut max = 0f64;
    for (index, actual) in values.iter().enumerate() {
        let eps = 0.002;
        let mut plus = model.clone();
        let mut minus = model.clone();
        plus.perturb(index, eps);
        minus.perturb(index, -eps);
        let p = NativeRenderer::forward_cpu(&plus.request(4), options, &cancel).unwrap();
        let m = NativeRenderer::forward_cpu(&minus.request(4), options, &cancel).unwrap();
        let fd = (objective(&p) - objective(&m)) / (2.0 * f64::from(eps));
        let error = (f64::from(*actual) - fd).abs();
        max = max.max(error);
        assert!(
            error < 0.00015 + 0.003 * fd.abs(),
            "parameter {index}: VJP {actual}, FD {fd}, error {error}"
        );
    }
    assert!(gradients.quats_wxyz[0].iter().sum::<f32>().abs() > 0.0001);
    assert!(
        gradients.features_sh[..120]
            .iter()
            .any(|g| g.abs() > 0.0001)
    );
    assert_eq!(gradients.means[1], Vector3::zeros());
    assert!(
        gradients.features_sh[120..]
            .iter()
            .all(|g| g.to_bits() == 0)
    );
    eprintln!("native raw model 134-parameter CPU FD max absolute error {max}");
}
#[test]
fn native_cpu_raster_gradient_exposes_exact_dense_projected_opacity() {
    let mut model = Model::new(0, 0);
    model.means[0] = Vector3::new(0.0, 0.0, -2.0);
    model.means[1] = Vector3::new(0.0, 0.0, 2.0);
    let request = model.request(0);
    let options = NativeRenderOptions::default();
    let cancel = CancelToken::new();
    let state = NativeRenderer::forward_cpu(&request, options, &cancel).unwrap();
    let mut upstream = [PixelGradient::ZERO; 35];
    let screen_opacity_gradient = -(1.0 + f64::EPSILON);
    upstream[17].alpha = screen_opacity_gradient;
    let mut observed = false;
    let gradients = NativeRenderer::backward_cpu_with_raster_gradients(
        &request,
        &state,
        &upstream,
        options,
        &cancel,
        |rows| {
            observed = true;
            assert_eq!(rows.len(), model.count);
            assert_eq!(rows[0].source_index, 0);
            assert_eq!(rows[0].opacity.to_bits(), screen_opacity_gradient.to_bits());
            assert_eq!(rows[1].source_index, 1);
            assert_eq!(rows[1].opacity.to_bits(), 0);
            Ok(())
        },
    )
    .unwrap();
    assert!(observed);
    let ordinary =
        NativeRenderer::backward_cpu(&request, &state, &upstream, options, &cancel).unwrap();
    assert_eq!(all_gradients(&gradients), all_gradients(&ordinary));
    assert_ne!(
        f64::from(gradients.opacities_logit[0]),
        screen_opacity_gradient
    );
}

#[test]
fn native_cpu_raster_gradient_observer_runs_only_after_valid_raster() {
    let model = Model::new(0, 0);
    let request = model.request(0);
    let options = NativeRenderOptions::default();
    let cancel = CancelToken::new();
    let state = NativeRenderer::forward_cpu(&request, options, &cancel).unwrap();
    assert_eq!(
        NativeRenderer::backward_cpu_with_raster_gradients(
            &request,
            &state,
            &[],
            options,
            &cancel,
            |_| panic!("invalid raster must not reach observer"),
        )
        .unwrap_err()
        .code(),
        ErrorCode::InvalidArgument
    );
    assert_eq!(
        NativeRenderer::backward_cpu_with_raster_gradients(
            &request,
            &state,
            &pixels(),
            options,
            &cancel,
            |_| Err(DomainError::try_new(ErrorCode::InvalidState, "observer rejected").unwrap()),
        )
        .unwrap_err()
        .code(),
        ErrorCode::InvalidState
    );
}

#[test]
fn native_gpu_forward_backward_active_basis_and_raw_rotation() {
    let Some(mut ctx) = host() else { return };
    let cancel = CancelToken::new();
    let options = NativeRenderOptions::default();
    let mut max = 0f32;
    for (sh, sb) in [(0, 0), (0, 8), (1, 1), (2, 4), (3, 0), (4, 8)] {
        let model = Model::new(sh, sb);
        for active in [0, sh as i32] {
            let request = model.request(active);
            let cpu = NativeRenderer::forward_cpu(&request, options, &cancel).unwrap();
            let gpu = NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).unwrap();
            for (a, b) in cpu.image().pixels.iter().zip(&gpu.image().pixels) {
                for (a, b) in a.rgb.iter().zip(&b.rgb) {
                    assert!((a - b).abs() < 3e-6, "forward {a} vs {b}");
                }
            }
            let cg =
                NativeRenderer::backward_cpu(&request, &gpu, &pixels(), options, &cancel).unwrap();
            let gg =
                NativeRenderer::backward_gpu(&mut ctx, &request, &gpu, &pixels(), options, &cancel)
                    .unwrap();
            for (i, (a, b)) in all_gradients(&cg)
                .iter()
                .zip(all_gradients(&gg))
                .enumerate()
            {
                let error = (a - b).abs();
                max = max.max(error);
                assert!(
                    error < 3e-5 + 3e-4 * a.abs(),
                    "SH{sh}/SB{sb}/active{active} gradient {i}: {a} vs {b}"
                );
            }
            let stride = ColorBasis::try_new(sh, sb).unwrap().row_floats();
            let active_cells = (active * (active + 2)) as usize;
            let stored_cells = (sh * (sh + 2)) as usize;
            assert!(
                gg.features_sh[3 * active_cells..3 * stored_cells]
                    .iter()
                    .all(|v| v.to_bits() == 0)
            );
            assert!(gg.features_sh[stride..].iter().all(|v| v.to_bits() == 0));
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
    eprintln!("native full GPU VJP vs CPU max absolute error {max}");
}
#[test]
fn native_training_gpu_coverage_elision_matches_full_forward_and_reduces_work() {
    let Some(mut ctx) = host() else { return };
    let cancel = CancelToken::new();
    let options = NativeRenderOptions::default();
    let model = Model::new(4, 8);
    let request = model.request(4);
    let start = ctx.work_counters();
    let allocated = ctx.resource_accounting().allocated_bytes;
    let full = NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).unwrap();
    let full_work = ctx.work_counters().since(start);
    let full_allocated = ctx.resource_accounting().allocated_bytes - allocated;
    assert!(!full.forward().sorted.as_ref().unwrap().pairs.is_empty());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let start = ctx.work_counters();
    let allocated = ctx.resource_accounting().allocated_bytes;
    let train = NativeRenderer::forward_gpu_for_training_with_retained_input(
        &mut ctx, &request, options, false, &cancel,
    )
    .unwrap();
    let train_work = ctx.work_counters().since(start);
    let train_allocated = ctx.resource_accounting().allocated_bytes - allocated;
    train.validate_for_source(&request, &cancel).unwrap();
    assert!(
        train
            .validate_for_source(&model.request(0), &cancel)
            .is_err()
    );
    assert_eq!(full.image(), train.image());
    assert!(full.normalized_radii().eq(train.normalized_radii()));
    let pixel_count = train.image().pixels.len();
    assert_eq!(
        full_work.readback_bytes - train_work.readback_bytes,
        pixel_count as u64 * 16
    );
    assert!(full_allocated - train_allocated >= pixel_count as u64 * 32);
    assert_eq!(full_work.upload_bytes - train_work.upload_bytes, 16);
    assert_eq!(full_work.submissions - train_work.submissions, 1);
    assert_eq!(full_work.waits - train_work.waits, 1);
    assert_eq!(full_work.readback_maps - train_work.readback_maps, 1);
    assert!(
        full.retained_host_bytes() - train.retained_host_bytes()
            >= (pixel_count * size_of::<spirula_render::PixelCoverage>()) as u64
    );
    let gradients = pixels();
    let reference =
        NativeRenderer::backward_gpu(&mut ctx, &request, &full, &gradients, options, &cancel)
            .unwrap();
    let actual = NativeRenderer::backward_gpu_for_training(
        &mut ctx,
        &request,
        &train,
        &gradients,
        options,
        &cancel,
        |_| Ok(()),
    )
    .unwrap();
    for (expected, actual) in all_gradients(&reference)
        .into_iter()
        .zip(all_gradients(&actual))
    {
        assert!((actual - expected).abs() < 3e-5 + 3e-4 * expected.abs());
    }
    let map = vec![1.0; pixel_count];
    let expected = NativeRenderer::raster_score_gpu(
        &mut ctx,
        &request,
        &full,
        &map,
        DensifyAccumMode::Max,
        ScoreMapIdentity::PublishedRaw,
        options,
        &cancel,
    )
    .unwrap();
    let actual = NativeRenderer::raster_score_gpu_for_training(
        &mut ctx,
        &request,
        &train,
        &map,
        DensifyAccumMode::Max,
        ScoreMapIdentity::PublishedRaw,
        options,
        &cancel,
    )
    .unwrap();
    assert_eq!(actual.scores, expected.scores);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    assert_eq!(ctx.retained_submission_count(), 0);
    eprintln!(
        "coverage A/B pixels={pixel_count} full={full_work:?} train={train_work:?} \
         allocated(full={full_allocated}, train={train_allocated}) \
         retained_host(full={}, train={})",
        full.retained_host_bytes(),
        train.retained_host_bytes(),
    );
}

#[test]
fn saved_tile_backward_preserves_equal_depth_order_and_partial_groups() {
    let Some(mut ctx) = host() else { return };
    let cancel = CancelToken::new();
    let width = 33;
    let height = 17;
    let camera = PinholeCamera::try_new(
        width,
        height,
        12.0,
        12.0,
        16.5,
        8.5,
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let count = 35;
    let model = Model {
        means: vec![Vector3::new(0.0, 0.0, -2.0); count],
        q: vec![[1.0, 0.0, 0.0, 0.0]; count],
        scales: vec![Vector3::repeat(-3.9); count],
        opacity: vec![-2.75; count],
        dc: (0..count)
            .map(|source| Vector3::new(0.1 + source as f32 * 0.02, 0.2, 0.3))
            .collect(),
        row: Vec::new(),
        count,
        sh: 0,
        sb: 0,
    };
    let center = (8 * width + 16) as usize;
    let mut gradients = vec![PixelGradient::ZERO; (width * height) as usize];
    gradients[center].rgb = [0.01, -0.005, 0.002];
    let map = vec![0.75; gradients.len()];
    for tile_size in [8, 16] {
        let mut options = NativeRenderOptions::default();
        options.forward.composite.tile.tile_size = tile_size;
        for early_out in [1e-4, 0.27] {
            let request = NativeRenderRequest::try_new(
                camera,
                model.tensors(),
                count,
                ColorBasis::try_new(0, 0).unwrap().activate_sh(0),
                WorkingColorSpace {
                    gamut: ColorGamut::Rec709,
                    linear: true,
                    transfer: ColorTransfer::Srgb,
                },
                RenderThresholds {
                    early_out_transmittance: early_out,
                    ..RenderThresholds::default()
                },
                &cancel,
            )
            .unwrap();
            let mut run = |retain| {
                let state = NativeRenderer::forward_gpu_for_training_with_retained_input(
                    &mut ctx, &request, options, retain, &cancel,
                )
                .unwrap();
                assert_eq!(state.image().pixels[0].alpha, 0.0);
                assert!(state.image().pixels[center].alpha > 0.5);
                if retain {
                    assert!(state.retains_gpu_raster_input(&ctx));
                }
                let gradient = NativeRenderer::backward_gpu_for_training(
                    &mut ctx,
                    &request,
                    &state,
                    &gradients,
                    options,
                    &cancel,
                    |_| Ok(()),
                )
                .unwrap();
                let score = NativeRenderer::raster_score_gpu_for_training(
                    &mut ctx,
                    &request,
                    &state,
                    &map,
                    DensifyAccumMode::Max,
                    ScoreMapIdentity::PublishedRaw,
                    options,
                    &cancel,
                )
                .unwrap();
                (gradient, score)
            };
            let (expected, expected_score) = run(false);
            let (actual, actual_score) = run(true);
            assert!(actual.features_dc[0].x > actual.features_dc[1].x);
            assert_eq!(actual.features_dc[count - 1].x > 0.0, early_out == 1e-4);
            assert_eq!(actual_score.scores, expected_score.scores);
            for (expected, actual) in all_gradients(&expected)
                .into_iter()
                .zip(all_gradients(&actual))
            {
                assert!((actual - expected).abs() < 3e-5 + 3e-4 * expected.abs());
            }
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
}

#[test]
fn native_training_gpu_retained_input_matches_compact_and_reduces_uploads() {
    let Some(mut ctx) = host() else { return };
    let model = Model::new(4, 8);
    let request = model.request(4);
    let options = NativeRenderOptions::default();
    let cancel = CancelToken::new();
    let gradients = pixels();
    let map: Vec<_> = (0..gradients.len())
        .map(|index| 0.5 + index as f32 / 128.0)
        .collect();
    let run = |ctx: &mut spirula_gpu::GpuContext, retain| {
        let start = ctx.work_counters();
        let state = NativeRenderer::forward_gpu_for_training_with_retained_input(
            ctx, &request, options, retain, &cancel,
        )
        .unwrap();
        let live = ctx.resource_accounting().current_bytes;
        let grad = NativeRenderer::backward_gpu_for_training(
            ctx,
            &request,
            &state,
            &gradients,
            options,
            &cancel,
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(ctx.resource_accounting().current_bytes, live);
        let score = NativeRenderer::raster_score_gpu_for_training(
            ctx,
            &request,
            &state,
            &map,
            DensifyAccumMode::Max,
            ScoreMapIdentity::PublishedRaw,
            options,
            &cancel,
        )
        .unwrap();
        assert_eq!(ctx.resource_accounting().current_bytes, live);
        (state, grad, score, ctx.work_counters().since(start), live)
    };
    let (baseline, expected_grad, expected_score, baseline_work, baseline_live) =
        run(&mut ctx, false);
    assert_eq!(baseline_live, 0);
    let (retained, actual_grad, actual_score, retained_work, retained_live) = run(&mut ctx, true);
    let prefix = retained_live
        .checked_sub(32 * gradients.len() as u64)
        .expect("retained allocation holds the raster prefix and gradient tail");
    assert!(prefix > 64);
    assert_eq!(
        baseline_work.upload_bytes - retained_work.upload_bytes,
        2 * prefix - 4
    );
    assert_eq!(baseline_work.readback_bytes, retained_work.readback_bytes);
    assert_eq!(baseline_work.submissions, retained_work.submissions);
    assert_eq!(baseline_work.waits, retained_work.waits);
    assert_eq!(baseline_work.readback_maps, retained_work.readback_maps);
    assert_eq!(baseline.image(), retained.image());
    assert!(baseline.normalized_radii().eq(retained.normalized_radii()));
    assert_eq!(
        baseline.retained_host_bytes(),
        retained.retained_host_bytes()
    );
    assert_eq!(expected_grad.model_identity(), actual_grad.model_identity());
    for (expected, actual) in all_gradients(&expected_grad)
        .into_iter()
        .zip(all_gradients(&actual_grad))
    {
        assert!((actual - expected).abs() < 3e-5 + 3e-4 * expected.abs());
    }
    assert!(expected_score.scores.iter().any(|row| row.max_weight > 0.0));
    assert_eq!(expected_score.scores, actual_score.scores);
    assert_eq!(expected_score.identity, actual_score.identity);
    assert_eq!(
        expected_score.contract_version,
        actual_score.contract_version
    );
    assert_eq!(
        expected_score.processed_layers,
        actual_score.processed_layers
    );
    assert_eq!(
        expected_score.cutoff_skipped_layers,
        actual_score.cutoff_skipped_layers
    );
    assert_eq!(
        expected_score.early_out_pixels,
        actual_score.early_out_pixels
    );
    let error = NativeRenderer::backward_gpu_for_training(
        &mut ctx,
        &request,
        &retained,
        &gradients,
        options,
        &cancel,
        |_| {
            cancel.request(CancelReason::User);
            cancel.check()
        },
    )
    .unwrap_err();
    assert_eq!(error.code(), ErrorCode::Canceled);
    assert_eq!(ctx.resource_accounting().current_bytes, retained_live);
    drop(retained);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    assert_eq!(ctx.retained_submission_count(), 0);
    let pending = ctx.pending_resource_counts();
    assert_eq!(
        (pending.buffers, pending.commands, pending.stagings),
        (0, 0, 0)
    );
}

#[test]
fn cached_source_digest_binds_identically_to_uncached_request() {
    let model = Model::new(4, 8);
    let request = model.request(4);
    let options = NativeRenderOptions::default();
    let cancel = CancelToken::new();
    let cached = request.with_cached_source_digest(&cancel).unwrap();
    let state = NativeRenderer::forward_cpu(&cached, options, &cancel).unwrap();
    let cached_gradient =
        NativeRenderer::backward_cpu(&cached, &state, &pixels(), options, &cancel).unwrap();
    let supplied = request.with_cached_model_identity(cached_gradient.model_identity());
    let supplied_gradient =
        NativeRenderer::backward_cpu(&supplied, &state, &pixels(), options, &cancel).unwrap();
    let uncached_gradient =
        NativeRenderer::backward_cpu(&request, &state, &pixels(), options, &cancel).unwrap();
    assert_eq!(flatten(&cached_gradient), flatten(&uncached_gradient));
    assert_eq!(flatten(&supplied_gradient), flatten(&uncached_gradient));
    assert_eq!(
        cached_gradient.model_identity(),
        uncached_gradient.model_identity()
    );
    let second_camera = PinholeCamera::try_new(
        7,
        5,
        4.0,
        4.2,
        3.1,
        2.5,
        OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let second_request = cached.with_camera(second_camera);
    assert!(
        NativeRenderer::backward_cpu(&second_request, &state, &pixels(), options, &cancel).is_err()
    );
    let second_state = NativeRenderer::forward_cpu(&second_request, options, &cancel).unwrap();
    let uncached_second = model.request_camera(4, second_camera);
    let second_gradient =
        NativeRenderer::backward_cpu(&uncached_second, &second_state, &pixels(), options, &cancel)
            .unwrap();
    assert_eq!(
        second_gradient.model_identity(),
        cached_gradient.model_identity()
    );
    let mut changed = model.clone();
    changed.row[77] += 0.001;
    let different = changed
        .request(4)
        .with_cached_source_digest(&cancel)
        .unwrap();
    assert!(NativeRenderer::backward_cpu(&different, &state, &pixels(), options, &cancel).is_err());
    cancel.request(CancelReason::User);
    assert!(cached.with_cached_source_digest(&cancel).is_err());
}

#[test]
fn native_snapshot_identity_budgets_and_cancel() {
    let model = Model::new(4, 8);
    let request = model.request(4);
    let options = NativeRenderOptions::default();
    let cancel = CancelToken::new();
    let state = NativeRenderer::forward_cpu(&request, options, &cancel).unwrap();
    let mut changed = model.clone();
    changed.row[77] += 0.001;
    assert!(
        NativeRenderer::backward_cpu(&changed.request(4), &state, &pixels(), options, &cancel)
            .is_err()
    );
    assert!(
        NativeRenderer::backward_cpu(&model.request(2), &state, &pixels(), options, &cancel)
            .is_err()
    );
    let small = NativeRenderOptions {
        max_host_bytes: 1,
        ..options
    };
    assert!(NativeRenderer::forward_cpu(&request, small, &cancel).is_err());
    assert!(NativeRenderer::backward_cpu(&request, &state, &pixels(), small, &cancel).is_err());
    let token = CancelToken::new();
    token.request(CancelReason::User);
    assert!(NativeRenderer::forward_cpu(&request, options, &token).is_err());
    assert!(NativeRenderer::backward_cpu(&request, &state, &pixels(), options, &token).is_err());
    let Some(mut ctx) = host() else { return };
    let peak = ctx.resource_accounting().peak_bytes;
    assert!(NativeRenderer::forward_gpu(&mut ctx, &request, small, &cancel).is_err());
    assert_eq!(ctx.resource_accounting().peak_bytes, peak);
    assert!(
        NativeRenderer::backward_gpu(
            &mut ctx,
            &changed.request(4),
            &state,
            &pixels(),
            options,
            &cancel
        )
        .is_err()
    );
    assert_eq!(ctx.resource_accounting().peak_bytes, peak);
    ctx.inject_next_wait_timeout();
    assert!(NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).is_err());
    assert!(ctx.retained_submission_count() > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_submit_error();
    assert!(NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let gpu = NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).unwrap();
    NativeRenderer::backward_gpu(&mut ctx, &request, &gpu, &pixels(), options, &cancel).unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn native_gpu_forward_finite_differences_and_nontrivial_camera() {
    let Some(mut ctx) = host() else { return };
    let model = Model::new(4, 8);
    let options = NativeRenderOptions::default();
    let cancel = CancelToken::new();
    let rotation = *nalgebra::UnitQuaternion::from_euler_angles(0.1, -0.15, 0.07)
        .to_rotation_matrix()
        .matrix();
    let pose = CameraPose::try_new(rotation, Vector3::new(0.1, -0.08, 0.2)).unwrap();
    let cam = PinholeCamera::try_new(
        7,
        5,
        4.,
        4.2,
        3.5,
        2.5,
        OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
        pose,
    )
    .unwrap();
    let request = model.request_camera(4, cam);
    let state = NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).unwrap();
    let gradient =
        NativeRenderer::backward_gpu(&mut ctx, &request, &state, &pixels(), options, &cancel)
            .unwrap();
    let mut max = 0f64;
    for (index, actual) in flatten(&gradient).iter().enumerate() {
        let eps = 0.003;
        let mut plus = model.clone();
        let mut minus = model.clone();
        plus.perturb(index, eps);
        minus.perturb(index, -eps);
        let p =
            NativeRenderer::forward_gpu(&mut ctx, &plus.request_camera(4, cam), options, &cancel)
                .unwrap();
        let m =
            NativeRenderer::forward_gpu(&mut ctx, &minus.request_camera(4, cam), options, &cancel)
                .unwrap();
        let fd = (objective(&p) - objective(&m)) / (2. * f64::from(eps));
        let error = (f64::from(*actual) - fd).abs();
        max = max.max(error);
        assert!(
            error < 0.00015 + 0.004 * fd.abs(),
            "GPU parameter {index}: VJP {actual}, GPU FD {fd}, error {error}"
        );
    }
    assert!(
        NativeRenderer::backward_gpu(
            &mut ctx,
            &model.request(4),
            &state,
            &pixels(),
            options,
            &cancel
        )
        .is_err()
    );
    eprintln!(
        "native 134-parameter GPU-forward FD max absolute error {max}; {:?}",
        state.bounds()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn native_high_overlap_pressure_and_bounds() {
    let Some(mut ctx) = host() else { return };
    let mut model = Model::new(4, 8);
    let n = 33;
    model.count = n;
    model.means = vec![Vector3::new(0.2, -0.3, -2.); n + 3];
    model.q = vec![[0.9, 0.25, -0.2, 0.4]; n + 3];
    model.scales = vec![Vector3::new(1., 1.2, 1.4); n + 3];
    model.opacity = vec![-2.; n + 3];
    model.dc = vec![Vector3::new(0.5, 0.3, 1.); n + 3];
    model.row = vec![0.01; (n + 3) * 120];
    for i in 0..n {
        for l in 0..8 {
            let at = i * 120 + 72 + 6 * l;
            model.row[at..at + 6].copy_from_slice(&[0.01, 0.02, 0.03, 2.7, 0.3, -0.7]);
        }
    }
    for i in n..n + 3 {
        model.means[i] = Vector3::zeros();
        model.q[i] = [0.; 4];
        model.scales[i] = Vector3::zeros();
        model.opacity[i] = 0.;
        model.dc[i] = Vector3::zeros();
        model.row[i * 120..(i + 1) * 120].fill(0.);
    }
    let cam = PinholeCamera::try_new(
        80,
        60,
        50.,
        50.,
        40.,
        30.,
        OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let request = model.request_camera(4, cam);
    let options = NativeRenderOptions::default();
    let cancel = CancelToken::new();
    let start = std::time::Instant::now();
    let state = NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).unwrap();
    let forward_ms = start.elapsed().as_secs_f64() * 1000.;
    let pixels = vec![
        PixelGradient {
            rgb: [0.001, -0.002, 0.003],
            ..PixelGradient::ZERO
        };
        80 * 60
    ];
    let cg = NativeRenderer::backward_cpu(&request, &state, &pixels, options, &cancel).unwrap();
    let mut times = Vec::new();
    let mut max = 0f32;
    for _ in 0..3 {
        let start = std::time::Instant::now();
        let gg =
            NativeRenderer::backward_gpu(&mut ctx, &request, &state, &pixels, options, &cancel)
                .unwrap();
        times.push(start.elapsed().as_secs_f64() * 1000.);
        for (a, b) in all_gradients(&cg).iter().zip(all_gradients(&gg)) {
            let error = (a - b).abs();
            max = max.max(error);
            assert!(error < 0.002 + 0.002 * a.abs(), "pressure VJP {a} vs {b}");
        }
        assert!(gg.features_sh[n * 120..].iter().all(|v| v.to_bits() == 0));
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }
    assert!(ctx.resource_accounting().peak_bytes <= state.bounds().gpu_peak_bytes);
    assert!(state.retained_host_bytes() <= state.bounds().retained_host_bound_bytes);
    eprintln!(
        "native pressure: adapter {:?}, n={n}, pixels=4800, pairs={}, forward_ms={forward_ms}, backward_ms={times:?}, max_error={max}, actual_gpu_peak={}, bounds={:?}",
        ctx.report().unwrap().adapter.identity.name,
        state.forward().sorted.as_ref().unwrap().pairs.len(),
        ctx.resource_accounting().peak_bytes,
        state.bounds()
    );
}

#[test]
fn native_non_normalizable_fp32_quaternion_rejects_before_render() {
    let mut model = Model::new(1, 1);
    for quaternion in [[1e-30, 0.0, 0.0, 0.0], [f32::MAX, 0.0, 0.0, 0.0], [0.0; 4]] {
        model.q[0] = quaternion;
        let request = NativeRenderRequest::try_new(
            camera(),
            ReferenceModelTensors {
                means: &model.means,
                quats_wxyz: &model.q,
                scales_log: &model.scales,
                opacities_logit: &model.opacity,
                features_dc: &model.dc,
                features_sh: &model.row,
            },
            model.count,
            ColorBasis::try_new(1, 1).unwrap().activate_sh(1),
            WorkingColorSpace {
                gamut: ColorGamut::Rec709,
                linear: true,
                transfer: ColorTransfer::Srgb,
            },
            RenderThresholds::default(),
            &CancelToken::new(),
        );
        assert!(
            request.is_err(),
            "invalid normalization input {quaternion:?}"
        );
    }
}
