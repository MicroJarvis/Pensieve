use nalgebra::Vector3;
use spirula_core::{
    CameraPose, CancelReason, CancelToken, ColorBasis, ColorGamut, ColorTransfer, OpenCvDistortion,
    PinholeCamera, ReferenceModelTensors, WorkingColorSpace,
};
use spirula_render::{
    NativeModelGradients, NativeRenderOptions, NativeRenderRequest, NativeRenderer, PixelGradient,
    RenderThresholds,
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
            ReferenceModelTensors {
                means: &self.means,
                quats_wxyz: &self.q,
                scales_log: &self.scales,
                opacities_logit: &self.opacity,
                features_dc: &self.dc,
                features_sh: &self.row,
            },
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
