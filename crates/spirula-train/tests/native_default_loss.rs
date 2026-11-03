//! Default L1+.2 blur-tolerant composition and owner ablations.
use spirula_core::{CancelToken, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_train::{
    NativeDefaultLossWeights, NativeRgbLossWeights, native_default_loss_cpu,
    native_default_loss_gpu, resolve_native_default_loss_weights,
};

fn gpu() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(c) => Some(c),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU: {e:?}"
            );
            None
        }
    }
}

fn sample_pair() -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let render = vec![
        [0.1, 0.3, 0.8],
        [0.2, 0.4, 0.6],
        [0.5, 0.5, 0.5],
        [0.9, 0.1, 0.4],
        [1.2, 1.3, 1.4],
        [0.0, 0.0, 0.0],
    ];
    let target = vec![
        [0.2, 0.1, 0.7],
        [0.2, 0.4, 0.6],
        [0.8, 0.2, 0.4],
        [0.1, 0.7, 0.3],
        [1.1, 1.2, 1.3],
        [0.1, 0.2, 0.3],
    ];
    (render, target)
}

#[test]
fn default_weights_compose_l1_and_blur_ssim() {
    let w = resolve_native_default_loss_weights(&TrainConfig::default()).unwrap();
    assert!((w.rgb.rgb_l1 - 0.8).abs() < 1e-6);
    assert!((w.ssim_lambda - 0.2).abs() < 1e-6);
    assert!((w.blur_tolerance - 1.5).abs() < 1e-6);
    let (render, target) = sample_pair();
    let cancel = CancelToken::new();
    let out = native_default_loss_cpu(3, 2, &render, &target, None, w, 64 << 20, 64 << 20, &cancel)
        .unwrap();
    assert!(out.value.is_finite());
    assert!(out.rgb_value.is_finite() && out.ssim_value.is_finite());
    assert!((out.value - (out.rgb_value + out.ssim_value)).abs() < 1e-9);
    assert!(
        out.gradients
            .iter()
            .all(|g| g.rgb.iter().all(|v| v.is_finite()))
    );
    if let Some(mut ctx) = gpu() {
        let gpu_out = native_default_loss_gpu(
            &mut ctx,
            3,
            2,
            &render,
            &target,
            None,
            w,
            64 << 20,
            64 << 20,
            &cancel,
        )
        .unwrap();
        assert!((gpu_out.value - out.value).abs() < 1e-4);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }
}

#[test]
fn ablations_old_l2_ssim_off_and_blur0_differ() {
    let (render, target) = sample_pair();
    let cancel = CancelToken::new();
    let default_w = resolve_native_default_loss_weights(&TrainConfig::default()).unwrap();
    let default = native_default_loss_cpu(
        3,
        2,
        &render,
        &target,
        None,
        default_w,
        64 << 20,
        64 << 20,
        &cancel,
    )
    .unwrap();

    let l2_only = NativeDefaultLossWeights {
        rgb: NativeRgbLossWeights {
            rgb_l1: 0.0,
            rgb_l2: 1.0,
            y_l1: 0.0,
            y_l2: 0.0,
            u_l2: 0.0,
            v_l2: 0.0,
        },
        ssim_lambda: 0.0,
        saturation_threshold: -1.0,
        blur_tolerance: 0.0,
        num_loss_scales: 1,
        loss_scale_min_pixels: 0,
        perceptual_blur_tolerant: false,
        raw_score: spirula_train::resolve_raw_score_map(&spirula_core::TrainConfig {
            densify_loss_map_mode: "loss_full".into(),
            perceptual_loss: "ssim".into(),
            ssim_lambda: 0.0,
            ..Default::default()
        })
        .unwrap(),
    };
    let old = native_default_loss_cpu(
        3,
        2,
        &render,
        &target,
        None,
        l2_only,
        64 << 20,
        64 << 20,
        &cancel,
    )
    .unwrap();
    assert!((old.value - default.value).abs() > 1e-4);

    let ssim_off = NativeDefaultLossWeights {
        ssim_lambda: 0.0,
        blur_tolerance: 0.0,
        raw_score: spirula_train::resolve_raw_score_map(&TrainConfig {
            ssim_lambda: 0.0,
            ..Default::default()
        })
        .unwrap(),
        ..default_w
    };
    let off = native_default_loss_cpu(
        3,
        2,
        &render,
        &target,
        None,
        ssim_off,
        64 << 20,
        64 << 20,
        &cancel,
    )
    .unwrap();
    assert!((off.ssim_value).abs() < 1e-12);
    assert!((off.value - default.value).abs() > 1e-5);

    let blur0 = NativeDefaultLossWeights {
        blur_tolerance: 0.0,
        ..default_w
    };
    let plain = native_default_loss_cpu(
        3,
        2,
        &render,
        &target,
        None,
        blur0,
        64 << 20,
        64 << 20,
        &cancel,
    )
    .unwrap();
    let max_g = default
        .gradients
        .iter()
        .zip(&plain.gradients)
        .flat_map(|(a, b)| a.rgb.iter().zip(b.rgb).map(|(x, y)| (x - y).abs()))
        .fold(0.0f64, f64::max);
    assert!(max_g > 1e-6 || (default.ssim_value - plain.ssim_value).abs() > 1e-5);
}

#[test]
fn admits_explicit_multiscale_num_loss_scales() {
    let c = TrainConfig {
        num_loss_scales: 1,
        loss_scale_min_pixels: 0,
        ..Default::default()
    };
    let w = resolve_native_default_loss_weights(&c).unwrap();
    assert_eq!(w.num_loss_scales, 2);
}

#[test]
fn invalid_composition_coefficients_reject_before_gpu_work() {
    let (render, target) = sample_pair();
    let base = resolve_native_default_loss_weights(&TrainConfig::default()).unwrap();
    let mut ctx = gpu();
    for case in 0..4 {
        let mut w = base;
        match case {
            0 => w.ssim_lambda = f32::NAN,
            1 => w.ssim_lambda = -1.0,
            2 => w.num_loss_scales = 5,
            _ => {
                w.ssim_lambda = 0.0;
                w.blur_tolerance = f32::NAN;
            }
        }
        assert!(
            native_default_loss_cpu(
                3,
                2,
                &render,
                &target,
                None,
                w,
                64 << 20,
                64 << 20,
                &CancelToken::new()
            )
            .is_err()
        );
        if let Some(ctx) = ctx.as_mut() {
            let before = ctx.resource_accounting().peak_bytes;
            assert!(
                native_default_loss_gpu(
                    ctx,
                    3,
                    2,
                    &render,
                    &target,
                    None,
                    w,
                    64 << 20,
                    64 << 20,
                    &CancelToken::new()
                )
                .is_err()
            );
            assert_eq!(ctx.resource_accounting().peak_bytes, before);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
}
