//! Compare statistics to original Vulkan launches, including per-camera culls.
use super::*;
use nalgebra::Matrix3;
use serde_json::Value;
use sha2::{Digest, Sha256};
use spirula_core::{CameraPose, ColorBasis, ColorGamut, ColorTransfer, OpenCvDistortion};

fn values(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| f32::from_bits(v.as_u64().unwrap() as u32))
        .collect()
}
fn triples(value: &Value) -> Vec<Vector3<f32>> {
    values(value)
        .as_chunks::<3>()
        .0
        .iter()
        .map(|v| Vector3::from_row_slice(v))
        .collect()
}
fn close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= 3e-6 + 3e-6 * expected.abs(),
        "{actual} vs {expected}"
    );
}

#[test]
fn original_multicamera_view_radius_full_capacity_and_prior_max() {
    let ctx = match GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "GPU required {e:?}"
            );
            None
        }
    };
    check_multicamera(ctx);
}

#[test]
fn cpu_multicamera_culls_undefined_projections_and_preserves_prior_max() {
    check_multicamera(None);
}

fn check_multicamera(mut ctx: Option<GpuContext>) {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../fixtures/render/native-view-radius.json"
    ))
    .unwrap();
    assert_eq!(fixture["schema"], "spirula.native_view_radius.v1");
    assert_eq!(
        fixture["provenance"]["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    assert_eq!(
        fixture["provenance"]["verified_archived_source_files"],
        1837
    );
    for (key, bytes) in [
        (
            "observer_sha256",
            include_bytes!("../../../tools/native-projection-golden/main.cpp").as_slice(),
        ),
        (
            "build_script_sha256",
            include_bytes!("../../../tools/native-projection-golden/build.py").as_slice(),
        ),
        (
            "shared_build_helper_sha256",
            include_bytes!("../../../tools/native-optim-golden/build.py").as_slice(),
        ),
    ] {
        assert_eq!(
            fixture["provenance"][key],
            format!("{:x}", Sha256::digest(bytes))
        );
    }
    let capture = &fixture["capture"];
    let n = capture["count"].as_u64().unwrap() as usize;
    assert_eq!(n, 14);
    assert_eq!(capture["camera_count"], 2);
    let input = &capture["input"];
    // Two inactive rows verify full-capacity/source-order output without allocation
    // inside the borrowed iterator. Inactive quaternion zeros are never projected.
    let mut means = triples(&input[0]);
    means.resize(n + 2, Vector3::zeros());
    let mut quats = values(&input[1]).as_chunks::<4>().0.to_vec();
    quats.resize(n + 2, [0.; 4]);
    let mut scales = triples(&input[2]);
    scales.resize(n + 2, Vector3::zeros());
    let mut opacity = values(&input[3]);
    opacity.resize(n + 2, 0.);
    let mut dc = triples(&input[4]);
    dc.resize(n + 2, Vector3::zeros());
    let intrinsics = values(&capture["intrinsics"]);
    let native_each = values(&capture["radii_per_camera"]);
    let expected = values(&capture["radii"]);
    let mut cpu_acc = values(&capture["radii_initial"]);
    let mut gpu_acc = cpu_acc.clone();
    let cancel = CancelToken::new();
    let mut peak_bound = 0;
    for camera_index in 0..2 {
        let intr = &intrinsics[4 * camera_index..4 * camera_index + 4];
        let translation = if camera_index == 0 {
            Vector3::zeros()
        } else {
            Vector3::new(0.5, 0., -1.)
        };
        let camera = PinholeCamera::try_new(
            64,
            48,
            intr[0] as f64,
            intr[1] as f64,
            intr[2] as f64,
            intr[3] as f64,
            OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
            CameraPose::try_new(Matrix3::identity(), translation).unwrap(),
        )
        .unwrap();
        let request = NativeRenderRequest::try_new(
            camera,
            ReferenceModelTensors {
                means: &means,
                quats_wxyz: &quats,
                scales_log: &scales,
                opacities_logit: &opacity,
                features_dc: &dc,
                features_sh: &[],
            },
            n,
            ColorBasis::try_new(0, 0).unwrap().activate_sh(0),
            WorkingColorSpace {
                gamut: ColorGamut::Rec709,
                linear: true,
                transfer: ColorTransfer::Srgb,
            },
            RenderThresholds {
                alpha_cutoff: 1. / 255.,
                ..Default::default()
            },
            &cancel,
        )
        .unwrap();
        let options = NativeRenderOptions::default();
        let cpu = NativeRenderer::forward_cpu(&request, options, &cancel).unwrap();
        assert_eq!(cpu.normalized_radii().len(), n + 2);
        assert!(cpu.retained_host_bytes() <= cpu.bounds().retained_host_bound_bytes);
        let actual: Vec<_> = cpu.normalized_radii().collect();
        for (i, &radius) in actual.iter().enumerate() {
            if i < n {
                close(radius, native_each[camera_index * n + i]);
                if capture["screen_defined"][camera_index * n + i] == 0 {
                    assert_eq!(radius, 0.);
                    assert!(cpu.forward().bins.as_ref().unwrap().projected[i].is_none());
                }
                cpu_acc[i] = cpu_acc[i].max(radius);
            } else {
                assert_eq!(radius, 0.);
            }
        }
        if let Some(ctx) = &mut ctx {
            let gpu = NativeRenderer::forward_gpu(ctx, &request, options, &cancel).unwrap();
            assert_eq!(gpu.normalized_radii().len(), n + 2);
            assert!(gpu.retained_host_bytes() <= gpu.bounds().retained_host_bound_bytes);
            for (i, radius) in gpu.normalized_radii().enumerate() {
                close(radius, actual[i]);
                if i < n {
                    close(radius, native_each[camera_index * n + i]);
                    if capture["screen_defined"][camera_index * n + i] == 0 {
                        assert!(gpu.forward().bins.as_ref().unwrap().projected[i].is_none());
                    }
                    gpu_acc[i] = gpu_acc[i].max(radius);
                } else {
                    assert_eq!(radius, 0.);
                }
            }
            peak_bound = peak_bound.max(gpu.bounds().gpu_peak_bytes);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
    for i in 0..n {
        close(cpu_acc[i], expected[i]);
        if ctx.is_some() {
            close(gpu_acc[i], expected[i]);
        }
    }
    // Defined edge cases from the original launches, not fitted Rust outputs.
    assert_eq!(cpu_acc[4], 1.); // prior max remains
    assert_eq!(cpu_acc[5], 0.); // behind both views
    assert_eq!(cpu_acc[6], 0.25); // culled but prior stat remains
    assert_eq!(cpu_acc[7], 0.); // below 1/255 alpha cutoff
    assert_eq!(cpu_acc[9], 1.); // camera inside support sphere
    assert_eq!(cpu_acc[11], 0.); // clipped AABB degenerate in both views
    assert!(cpu_acc[8] > 0. && cpu_acc[8] < 0.001);
    assert!(cpu_acc[10] > 0. && cpu_acc[10] < 0.1);
    if let Some(ctx) = ctx {
        assert!(ctx.resource_accounting().peak_bytes <= peak_bound);
        eprintln!(
            "native radii: 14 sources x 2 views, capacity 16, adapter {:?}, tracked_peak={}, gpu_bound={peak_bound}",
            ctx.report().unwrap().adapter.identity.name,
            ctx.resource_accounting().peak_bytes
        );
    }
}

#[test]
fn gpu_camera_inside_support_sphere_has_exact_unit_radius() {
    let token = CancelToken::new();
    let mut ctx = match GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
        Ok(ctx) => ctx,
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "GPU required {e:?}"
            );
            return;
        }
    };
    let n = 256;
    let means = vec![Vector3::new(-0.5, -0.5, -0.5); n];
    let quats = vec![[0.8, 0.3, -0.2, 0.5]; n];
    let scales: Vec<_> = (0..n)
        .map(|i| Vector3::new(-1.05 + i as f32 * 0.0001, -1.1, -1.2))
        .collect();
    let opacity = vec![-2.097; n];
    let dc = vec![Vector3::zeros(); n];
    let camera = PinholeCamera::try_new(
        64,
        48,
        40.,
        40.,
        32.,
        24.,
        OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let basis = ColorBasis::try_new(0, 0).unwrap();
    let request = NativeRenderRequest::try_new(
        camera,
        ReferenceModelTensors {
            means: &means,
            quats_wxyz: &quats,
            scales_log: &scales,
            opacities_logit: &opacity,
            features_dc: &dc,
            features_sh: &[],
        },
        n,
        basis.activate_sh(0),
        spirula_core::WorkingColorSpace {
            gamut: ColorGamut::Rec709,
            linear: false,
            transfer: ColorTransfer::Srgb,
        },
        RenderThresholds {
            alpha_cutoff: 1. / 255.,
            ..Default::default()
        },
        &token,
    )
    .unwrap();
    // Pinned view_radius_3dgs is exactly radius/radius=1 inside the sphere;
    // the existing native fixture independently covers this branch (source9).
    let cpu = NativeRenderer::forward_cpu(&request, Default::default(), &token).unwrap();
    assert!(cpu.normalized_radii().all(|v| v == 1.));
    let gpu = NativeRenderer::forward_gpu(&mut ctx, &request, Default::default(), &token).unwrap();
    assert!(gpu.normalized_radii().all(|v| v == 1.));
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn gpu_unit_radius_branch_keeps_overflow_rejection() {
    let token = CancelToken::new();
    let mut ctx = match GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
        Ok(ctx) => ctx,
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "{e:?}"
            );
            return;
        }
    };
    let means = [Vector3::new(0., 0., -1.)];
    let quats = [[1., 0., 0., 0.]];
    let scales = [Vector3::repeat(87.6)];
    let opacity = [1.5];
    let dc = [Vector3::zeros()];
    // Projected covariance remains finite with these small focal lengths;
    // world support radius alone overflows f32. The legacy formula rejects it.
    let camera = PinholeCamera::try_new(
        64,
        48,
        1e-30,
        1e-30,
        32.,
        24.,
        OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let basis = ColorBasis::try_new(0, 0).unwrap();
    let request = NativeRenderRequest::try_new(
        camera,
        ReferenceModelTensors {
            means: &means,
            quats_wxyz: &quats,
            scales_log: &scales,
            opacities_logit: &opacity,
            features_dc: &dc,
            features_sh: &[],
        },
        1,
        basis.activate_sh(0),
        spirula_core::WorkingColorSpace {
            gamut: ColorGamut::Rec709,
            linear: false,
            transfer: ColorTransfer::Srgb,
        },
        RenderThresholds {
            alpha_cutoff: 1. / 255.,
            ..Default::default()
        },
        &token,
    )
    .unwrap();
    let Err(error) = NativeRenderer::forward_gpu(&mut ctx, &request, Default::default(), &token)
    else {
        panic!("overflow must remain rejected");
    };
    assert_eq!(error.code(), spirula_core::ErrorCode::ValueOutOfRange);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}
