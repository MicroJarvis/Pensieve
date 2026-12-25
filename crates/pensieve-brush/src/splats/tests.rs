use super::*;
use pensieve_scene::{EditMasks, Mask};

const CASES: [usize; 4] = [0, 31, 32, 33];

// Independent tags for every point, field, coefficient and channel.
// Use signed zero to catch comparisons that only check numerical equality.
fn fixture(n: usize, k: usize) -> SplatFields {
    let values = |base, width| {
        (0..n * width)
            .map(|i| -((base + i) as f32 + 0.25))
            .collect()
    };
    let mut fields = SplatFields {
        positions: values(1000, 3),
        rotations_wxyz: values(2000, 4),
        log_scales: values(3000, 3),
        sh: values(4000, k * 3),
        opacity_logits: values(6000, 1),
        sh_count: k,
    };
    if n != 0 {
        fields.positions[0] = -0.;
        fields.rotations_wxyz[..4].copy_from_slice(&[0.5, -0.5, 0.5, 0.5]);
        fields.log_scales[2] = -0.;
        fields.sh[1] = -0.;
        fields.opacity_logits[0] = -0.;
    }
    fields
}

fn same(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "FP32 lane {i}");
    }
}

// Construct the packed oracle by individual column, without using either adapter.
fn reference(f: &SplatFields) -> Vec<f32> {
    let mut rows = Vec::new();
    for i in 0..f.opacity_logits.len() {
        let p = 3 * i;
        let q = 4 * i;
        rows.extend([
            f.positions[p],
            f.positions[p + 1],
            f.positions[p + 2],
            f.rotations_wxyz[q],
            f.rotations_wxyz[q + 1],
            f.rotations_wxyz[q + 2],
            f.rotations_wxyz[q + 3],
            f.log_scales[p],
            f.log_scales[p + 1],
            f.log_scales[p + 2],
        ]);
    }
    rows
}

#[test]
fn host_round_trip_and_edit_isolation() {
    for k in [1, 16] {
        for n in CASES {
            let expected = fixture(n, k);
            let rows = reference(&expected);
            let model = PackedGaussians::try_from(fixture(n, k)).unwrap();
            assert_eq!(
                (model.len(), model.sh_count(), model.is_empty()),
                (n, k, n == 0)
            );
            let check = || {
                same(model.transforms(), &rows);
                same(model.sh(), &expected.sh);
                same(model.opacity_logits(), &expected.opacity_logits);
            };
            check();
            for i in 0..n {
                let point = model.point(i).unwrap();
                same(point.position, &expected.positions[3 * i..3 * i + 3]);
                same(
                    point.rotation_wxyz,
                    &expected.rotations_wxyz[4 * i..4 * i + 4],
                );
                same(point.log_scale, &expected.log_scales[3 * i..3 * i + 3]);
                assert_eq!(point.sh.len(), k);
                for (j, rgb) in point.sh.iter().enumerate() {
                    let start = (i * k + j) * 3;
                    same(rgb, &expected.sh[start..start + 3]);
                }
                assert_eq!(
                    point.opacity_logit.to_bits(),
                    expected.opacity_logits[i].to_bits()
                );
            }
            assert!(model.point(n).is_none() && model.point(usize::MAX).is_none());
            let mut masks = EditMasks::new(model.len()).unwrap();
            for mask in [Mask::Selection, Mask::Visibility] {
                masks.fill(mask, true);
                check();
                masks.invert(mask);
                check();
                if n > 0 {
                    masks.set(mask, n - 1, true).unwrap();
                    check();
                    masks.set_many(mask, &[0, n - 1], false).unwrap();
                    check();
                }
                assert!(masks.set_many(mask, &[0, n], true).is_err());
                check();
            }
            masks.truncate(n.saturating_sub(1)).unwrap();
            check();
            let fields = SplatFields::from(model);
            assert_eq!(fields.sh_count, k);
            same(&fields.positions, &expected.positions);
            same(&fields.rotations_wxyz, &expected.rotations_wxyz);
            same(&fields.log_scales, &expected.log_scales);
            same(&fields.sh, &expected.sh);
            same(&fields.opacity_logits, &expected.opacity_logits);
            println!(
                "host N={n} K={k} verified {} FP32 lanes per comparison",
                n * (11 + 3 * k)
            );
        }
    }
}

#[test]
fn host_preserves_fp32_encodings() {
    // Include a NaN payload, a subnormal and both signs of zero. No GPU math.
    let pattern = [0x7fc1_2345, 1, 0x8000_0000, 0, 0xff80_0000].map(f32::from_bits);
    for k in [1, 4, 9, 16, 25] {
        let original = PackedGaussians::from_parts(
            5,
            k,
            pattern.repeat(10),
            pattern.repeat(3 * k),
            pattern.to_vec(),
        )
        .unwrap();
        let round_trip = PackedGaussians::try_from(SplatFields::from(original)).unwrap();
        same(round_trip.transforms(), &pattern.repeat(10));
        same(round_trip.sh(), &pattern.repeat(3 * k));
        same(round_trip.opacity_logits(), &pattern);
    }
}

#[test]
fn rejects_malformed_split_fields() {
    for field in 0..5 {
        let mut fields = fixture(33, 16);
        [
            &mut fields.positions,
            &mut fields.rotations_wxyz,
            &mut fields.log_scales,
            &mut fields.sh,
            &mut fields.opacity_logits,
        ][field]
            .pop();
        assert!(PackedGaussians::try_from(fields).is_err());
    }
    let mut fields = fixture(31, 1);
    fields.positions.push(fields.rotations_wxyz.pop().unwrap());
    assert!(PackedGaussians::try_from(fields).is_err());
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use brush_render::{
        Splats, burn_glue::resolve_to_cube_float, gaussian_splats::SplatRenderMode,
        kernels::helpers::read_quat_unorm,
    };
    use cubecl::prelude::*;
    use pensieve_gpu::{Gpu, Source};

    #[cube(launch)]
    fn components(rows: &Tensor<f32>, out: &mut Tensor<f32>) {
        let i = ABSOLUTE_POS;
        let q = read_quat_unorm(rows, i * 10);
        out[i * 4] = q.w();
        out[i * 4 + 1] = q.x();
        out[i * 4 + 2] = q.y();
        out[i * 4 + 3] = q.z();
    }

    #[test]
    fn brush_layout() {
        // Device registration is process-global. Isolate from camera and training probes.
        if std::env::var_os("PENSIEVE_LAYOUT_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    concat!(module_path!(), "::brush_layout")
                        .split_once("::")
                        .unwrap()
                        .1,
                    "--nocapture",
                ])
                .env("PENSIEVE_LAYOUT_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }
        let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
        let (device, ()) = crate::compute::with_scalar(&gpu, |_| Ok(())).unwrap();
        let client = device.client();
        for (k, degree) in [(1, 0), (16, 3)] {
            for n in [31, 32, 33] {
                let expected = fixture(n, k);
                let rows = reference(&expected);
                let packed = PackedGaussians::from_parts(
                    n,
                    k,
                    rows.clone(),
                    expected.sh.clone(),
                    expected.opacity_logits.clone(),
                )
                .unwrap();
                let input = SplatFields::from(packed);
                let pending = gpu.ledger().reserve((n * (11 + 3 * k) * 4) as u64).unwrap();
                let model = Splats::from_raw(
                    input.positions,
                    input.rotations_wxyz,
                    input.log_scales,
                    input.sh,
                    input.opacity_logits,
                    SplatRenderMode::Default,
                    &device.clone().into(),
                );
                let _charge = pending.commit();
                assert_eq!(model.sh_degree(), degree);
                assert_eq!(model.transforms.val().dims(), [n, 10]);
                assert_eq!(model.sh_coeffs.val().dims(), [n, k, 3]);
                assert_eq!(model.raw_opacities.val().dims(), [n]);
                macro_rules! read {
                    ($tensor:expr) => {
                        pollster::block_on($tensor.into_data_async())
                            .unwrap()
                            .try_to_vec::<f32>()
                            .unwrap()
                    };
                }
                let result = PackedGaussians::from_parts(
                    n,
                    k,
                    read!(model.transforms.val()),
                    read!(model.sh_coeffs.val()),
                    read!(model.raw_opacities.val()),
                )
                .unwrap();
                // Burn's slice kernels require SHADER_INT64, only enabled
                // by the existing internal compute profile on this device.
                #[cfg(feature = "internal-training")]
                {
                    same(&read!(model.means()), &expected.positions);
                    same(&read!(model.rotations()), &expected.rotations_wxyz);
                    same(&read!(model.log_scales()), &expected.log_scales);
                }
                same(result.transforms(), &rows);
                same(result.sh(), &expected.sh);
                same(result.opacity_logits(), &expected.opacity_logits);

                // Exercise Brush's own shader-side quaternion reader and named lanes.
                let pending = gpu.ledger().reserve((n * 16) as u64).unwrap();
                let dtype = serde_json::from_str(r#""F32""#).unwrap();
                let out = brush_cube::create_tensor([n * 4], &device, dtype);
                let _allocation = pending.commit();
                let transforms = resolve_to_cube_float(model.transforms.val());
                components::launch(
                    &client,
                    CubeCount::new_1d(n as u32),
                    CubeDim::new_1d(1),
                    transforms.into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                );
                let bytes = client.read_one(out.handle).unwrap();
                let lanes: Vec<_> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_ne_bytes(*b))
                    .collect();
                same(&lanes, &expected.rotations_wxyz);
                println!("Metal Brush SH{degree} N={n} K={k} WXYZ and all three buffers verified");
            }
        }
    }
}
