//! Exact original production forward/backward, not a reimplementation oracle.
use super::*;
use crate::{RASTER_VJP_CONTRACT_VERSION, RasterVjpOutput, SourceGradient};
use nalgebra::Matrix2;
use serde_json::Value;
use spirula_core::{CameraPose, ColorBasis, ColorGamut, ColorTransfer, OpenCvDistortion};
fn values(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|v| f32::from_bits(v.as_u64().unwrap() as u32))
        .collect()
}
fn triples(v: &Value) -> Vec<Vector3<f32>> {
    values(v)
        .as_chunks::<3>()
        .0
        .iter()
        .map(|r| Vector3::from_row_slice(r))
        .collect()
}
fn close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol + tol * b.abs(),
        "{a} vs {b}, diff {}",
        (a - b).abs()
    );
}
#[test]
fn pinned_native_projection_normalizes_stored_wxyz_forward_and_vjp() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../fixtures/render/native-projection-normalization.json"
    ))
    .unwrap();
    use sha2::{Digest, Sha256};
    assert_eq!(
        fixture["provenance"]["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    assert_eq!(
        fixture["provenance"]["verified_archived_source_files"],
        1837
    );
    for (field, bytes) in [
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
            fixture["provenance"][field],
            format!("{:x}", Sha256::digest(bytes))
        );
    }
    let c = &fixture["capture"];
    let input = &c["input"];
    let means = triples(&input[0]);
    let q = values(&input[1]).as_chunks::<4>().0.to_vec();
    let scales = triples(&input[2]);
    let opacity = values(&input[3]);
    let dc = triples(&input[4]);
    let row = values(&input[5]);
    let camera = PinholeCamera::try_new(
        64,
        48,
        60.,
        55.,
        32.,
        24.,
        OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let token = CancelToken::new();
    let source = NativeRenderRequest::try_new(
        camera,
        ReferenceModelTensors {
            means: &means,
            quats_wxyz: &q,
            scales_log: &scales,
            opacities_logit: &opacity,
            features_dc: &dc,
            features_sh: &row,
        },
        5,
        ColorBasis::try_new(0, 0).unwrap().activate_sh(0),
        WorkingColorSpace {
            gamut: ColorGamut::Rec709,
            linear: true,
            transfer: ColorTransfer::Srgb,
        },
        RenderThresholds::default(),
        &token,
    )
    .unwrap();
    let identity = source.model_identity(&token).unwrap();
    let request = source.snapshot(identity, &token).unwrap();
    let bins = CpuTileBuilder::build(&request, Default::default()).unwrap();
    let native = values(&c["screen"]);
    let upstream = values(&c["screen_gradient"]);
    let mut gradients = Vec::new();
    for i in 0..5 {
        let s = &native[10 * i..10 * i + 10];
        let p = bins.projected[i].unwrap();
        let inv = Matrix2::new(s[2] as f64, s[3] as f64, s[3] as f64, s[4] as f64);
        let cov = inv.try_inverse().unwrap();
        close(p.pixel[0], s[0] as f64, 2e-6);
        close(p.pixel[1], s[1] as f64, 2e-6);
        close(p.normalized_radius, values(&c["radii"])[i] as f64, 3e-6);
        close(p.covariance[0], cov[(0, 0)], 3e-5);
        close(p.covariance[1], cov[(0, 1)], 3e-5);
        close(p.covariance[2], cov[(1, 1)], 3e-5);
        let u = &upstream[10 * i..10 * i + 10];
        let gi = Matrix2::new(
            u[2] as f64,
            u[3] as f64 * 0.5,
            u[3] as f64 * 0.5,
            u[4] as f64,
        );
        let gc = -inv * gi * inv;
        gradients.push(SourceGradient {
            source_index: i as u32,
            color: [0.; 3],
            opacity: u[5] as f64,
            pixel: [u[0] as f64, u[1] as f64],
            covariance: [gc[(0, 0)], 2. * gc[(0, 1)], gc[(1, 1)]],
            ray_depth: u[6] as f64,
        });
    }
    let retained = (gradients.capacity() * size_of::<SourceGradient>()) as u64 + 256;
    let output = RasterVjpOutput {
        contract_version: RASTER_VJP_CONTRACT_VERSION,
        width: 64,
        height: 48,
        gradients,
        processed_pixels: 64 * 48,
        processed_layers: 0,
        cutoff_skipped_layers: 0,
        early_out_pixels: 0,
        retained_host_bytes: retained,
        host_peak_bound_bytes: retained,
    };
    let cpu = CpuProjectionVjp::run(&request, &output, Default::default()).unwrap();
    let compare = |result: &crate::ParameterVjpOutput, tol: f64| {
        for (i, g) in result.gradients.iter().enumerate() {
            for (a, key) in [
                (&g.mean[..], 0),
                (&g.rotation_wxyz[..], 1),
                (&g.scale_log[..], 2),
                (&[g.opacity_logit][..], 3),
            ] {
                let target = values(&c["world_gradient"][key]);
                for (j, v) in a.iter().enumerate() {
                    close(*v, target[i * a.len() + j] as f64, tol);
                }
            }
        }
    };
    compare(&cpu, 4e-6);
    for (i, gradient) in cpu.gradients.iter().enumerate() {
        let radial: f64 = q[i]
            .iter()
            .zip(gradient.rotation_wxyz)
            .map(|(&v, g)| f64::from(v) * g)
            .sum();
        assert!(
            radial.abs() < 1e-10,
            "normalization VJP must annihilate radial direction"
        );
    }

    let mut ctx = match GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
        Ok(c) => c,
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "GPU required {e:?}"
            );
            return;
        }
    };
    let (gpu, _) = GpuProjectionVjp::run(&mut ctx, &request, &output, Default::default()).unwrap();
    compare(&gpu, 6e-6);
    let (gpu_bins, _) = GpuTileBuilder::build(&mut ctx, &request, Default::default()).unwrap();
    for i in 0..5 {
        let p = gpu_bins.projected[i].unwrap();
        close(p.normalized_radius, values(&c["radii"])[i] as f64, 3e-6);
        let s = &native[10 * i..10 * i + 10];
        let inv = Matrix2::new(s[2] as f64, s[3] as f64, s[3] as f64, s[4] as f64);
        let cov = inv.try_inverse().unwrap();
        for (a, b) in p
            .covariance
            .into_iter()
            .zip([cov[(0, 0)], cov[(0, 1)], cov[(1, 1)]])
        {
            close(a, b, 3e-5);
        }
    }
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}
