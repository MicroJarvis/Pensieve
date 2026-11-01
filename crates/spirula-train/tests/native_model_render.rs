//! Actual native initializer/owner consumed by the render crate, without a
//! TrainableSplat/SH0 conversion or a parallel trainable model.
use nalgebra::Vector3;
use spirula_core::{CameraPose, CancelToken, OpenCvDistortion, PinholeCamera, TrainConfig};
use spirula_io::colmap::{ColmapPoint3D, ColmapPoints3D};
use spirula_render::{
    NativeRenderOptions, NativeRenderRequest, NativeRenderer, PixelGradient, RenderThresholds,
};
use spirula_train::{ReferenceSplatModel, initialize_seed_points};
#[test]
fn native_initialized_owner_reaches_gpu_pixels_and_all_stored_color_gradients() {
    let mut ctx =
        match spirula_gpu::GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU {e:?}"
                );
                return;
            }
        };
    let cancel = CancelToken::new();
    let points = ColmapPoints3D {
        points: vec![
            (1, [0.1, -0.1, -2.], [180, 90, 60]),
            (2, [-0.2, 0.1, -2.2], [50, 140, 220]),
        ]
        .into_iter()
        .map(|(point3d_id, xyz, rgb)| ColmapPoint3D {
            point3d_id,
            xyz,
            rgb,
            error: 0.,
            track: vec![],
        })
        .collect(),
    };
    let config = TrainConfig {
        cap_max: 8,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: 4,
        sb_lobes: 8,
        scale_init: Some(0.3),
        ..Default::default()
    };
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
    // First consume a completely unmodified actual initializer result. Then
    // exercise nonzero stored SH/SB using a finite initialized-owner payload.
    for nonzero in [false, true] {
        let model = if nonzero {
            let mut seed = initialize_seed_points(&points, &config, u64::MAX, &cancel).unwrap();
            let stride = seed.layout.color_basis.row_floats();
            for i in 0..seed.layout.count {
                for j in 0..72 {
                    seed.features_sh[i * stride + j] = (j % 7) as f32 * 0.01;
                }
                for l in 0..8 {
                    let at = i * stride + 72 + 6 * l;
                    seed.features_sh[at..at + 6].copy_from_slice(&[0.3, -0.1, 0.4, 2.7, 0.3, -0.7]);
                }
            }
            ReferenceSplatModel::try_from_seed(seed, &config, u64::MAX, &cancel).unwrap()
        } else {
            ReferenceSplatModel::initialize(&points, &config, u64::MAX, &cancel).unwrap()
        };
        let pointers = [
            model.tensors().means.as_ptr() as usize,
            model.tensors().quats_wxyz.as_ptr() as usize,
            model.tensors().features_sh.as_ptr() as usize,
        ];
        let before = model.tensors().features_sh.to_vec();
        let request = NativeRenderRequest::try_new(
            camera,
            model.tensors(),
            model.layout().count(),
            model.layout().basis().activate_sh(4),
            model.layout().color_space(),
            RenderThresholds::default(),
            &cancel,
        )
        .unwrap();
        let options = NativeRenderOptions::default();
        let cpu = NativeRenderer::forward_cpu(&request, options, &cancel).unwrap();
        let gpu = NativeRenderer::forward_gpu(&mut ctx, &request, options, &cancel).unwrap();
        assert!(gpu.image().pixels.iter().any(|p| p.alpha > 0.));
        for (a, b) in cpu.image().pixels.iter().zip(&gpu.image().pixels) {
            for (a, b) in a.rgb.iter().zip(&b.rgb) {
                assert!((a - b).abs() < 3e-6);
            }
        }
        let pixels = vec![
            PixelGradient {
                rgb: [0.01, -0.02, 0.03],
                ..PixelGradient::ZERO
            };
            96
        ];
        let g = NativeRenderer::backward_gpu(&mut ctx, &request, &gpu, &pixels, options, &cancel)
            .unwrap();
        assert_eq!(g.means.len(), 8);
        assert_eq!(g.features_sh.len(), 8 * 120);
        assert!(g.features_sh[..72].iter().any(|v| v.abs() > 1e-6));
        if nonzero {
            assert!(g.features_sh[72..120].iter().any(|v| v.abs() > 1e-6));
        }
        assert!(g.features_sh[240..].iter().all(|v| v.to_bits() == 0));
        assert!(g.means[2..].iter().all(|v| *v == Vector3::zeros()));
        assert_eq!(before, model.tensors().features_sh);
        assert_eq!(
            pointers,
            [
                model.tensors().means.as_ptr() as usize,
                model.tensors().quats_wxyz.as_ptr() as usize,
                model.tensors().features_sh.as_ptr() as usize
            ]
        );
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }
}
