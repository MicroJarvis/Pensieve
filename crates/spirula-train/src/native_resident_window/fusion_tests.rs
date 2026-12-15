use super::*;
use crate::gpu_native_update::Fusion;

fn schedule() -> crate::NativeStepSchedule {
    crate::resolve_native_step_schedule(
        crate::NativeStepScheduleInput {
            config: &TrainConfig::default(),
            train_frame_scale: 1.0,
            splat_linear: false,
            logical_step: 1,
            stored_sh_degree: 3,
        },
        &CancelToken::new(),
    )
    .unwrap()
}

#[test]
fn c10_admission_requires_complete_single_view() {
    let step = schedule();
    assert_eq!(Fusion::Both.admit(step, 1, true, 7), Fusion::Both);
    for (views, ready, bindings) in [(0, true, 7), (2, true, 7), (1, false, 7), (1, true, 6)] {
        assert_eq!(
            Fusion::Both.admit(step, views, ready, bindings),
            Fusion::Split
        );
    }
    let mut trust = step;
    trust.update.color_trust = true;
    for incompatible in [
        trust,
        crate::NativeStepSchedule {
            use_fused_proj_bwd_optim: false,
            ..step
        },
        crate::NativeStepSchedule {
            quantization_level: 0,
            ..step
        },
    ] {
        assert_eq!(Fusion::Both.admit(incompatible, 1, true, 7), Fusion::Split);
    }
}

fn upload(ctx: &mut GpuContext, words: &[u32], usage: BufferUsage) -> BufferHandle {
    let data: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let handle = buffer(ctx, "fusion-fixture", data.len() as u64, usage).unwrap();
    ctx.upload_buffer(&handle, 0, &data).unwrap();
    handle
}

// Both paths consume exactly the same post-reduction gradients. Capture private
// VJP lanes only in this test, before Adam clears the gradient plane.
#[test]
fn c10_fixed_raster_tail_gradients_updates_and_codes() {
    compare_projection_paths(false);
}

#[test]
fn c13_large_scale_split_and_fused_projection() {
    compare_projection_paths(true);
}

fn compare_projection_paths(large: bool) {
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
    const N: usize = 257;
    let q = Level1StorageLayout::try_new(269, N, 3).unwrap();
    let codec = DeviceLevel1Codec::try_new(q).unwrap();
    let d = 14 + q.cells_per_splat;
    let layout = Layout::for_count(N, d).unwrap();
    let n = N as u32;
    let mut params = [0u32; 32];
    params[..8].copy_from_slice(&[
        n,
        269,
        d as u32,
        (d - 14) as u32,
        8 | 16 | 128 | 256 | 512 | 1024 | 4096 | 8192 | 16384,
        2,
        1,
        n,
    ]);
    params[8..31].copy_from_slice(&schedule().update.values().map(f32::to_bits));
    let mut camera = [0u32; 32];
    camera[..2].copy_from_slice(&[64, 64]);
    camera[4..8].copy_from_slice(&[48f32, 48., 32., 32.].map(f32::to_bits));
    for i in [8, 12, 16] {
        camera[i] = 1f32.to_bits();
    }
    let mut model = vec![0u32; layout.packed as usize / 4];
    let mut raster = vec![0u32; 16 * N];
    for row in 0..N {
        model[48 * row..48 * row + 11].copy_from_slice(
            &[0.1f32, 0.2, -3., 1., 0., 0., 0., -2., -2.1, -2.2, 0.1].map(f32::to_bits),
        );
        model[48 * row + 45] = 1;
        if row % 7 != 0 {
            for j in 0..10 {
                raster[row * 16 + j] = ((row + j) as f32 * 0.00001).to_bits();
            }
        }
    }
    if large {
        let s = 44.5_f32;
        let ulp = 2.0_f32.powi(-18);
        for (row, gap) in [0.0, 0.015625, 0.0625 - ulp, 0.0625, 0.0625 + ulp, 0.125]
            .into_iter()
            .enumerate()
        {
            model[48 * row..48 * row + 11].copy_from_slice(
                &[
                    0.0,
                    0.0,
                    -(s - 2.0).exp(),
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    s,
                    s - gap,
                    s - 2.0 * gap,
                    0.1,
                ]
                .map(f32::to_bits),
            );
            raster[16 * row..16 * row + 16].fill(0);
            raster[16 * row] = 1.0_f32.to_bits();
            if gap != 0.0 {
                raster[16 * row + 6..16 * row + 9]
                    .copy_from_slice(&[0.125, 0.25, -0.125].map(f32::to_bits));
            }
        }
    }
    let rgb: Vec<_> = (0..N * (d - 5))
        .map(|i| ((i % 47) as f32 * 0.0001).to_bits())
        .collect();
    let storage = BufferUsage::STORAGE_COPY;
    let uniform = upload(&mut ctx, &params, BufferUsage::UNIFORM_UPLOAD);
    let projection_params = upload(&mut ctx, &[n, 48, 0, 0], BufferUsage::UNIFORM_UPLOAD);
    let camera = upload(&mut ctx, &camera, storage);
    let current = upload(&mut ctx, &model, storage);
    let screen = upload(&mut ctx, &raster, storage);
    let color = upload(&mut ctx, &rgb, storage);
    let radii = upload(&mut ctx, &[0; N], storage);
    let pose_bytes = 64 * N as u64;
    let pose = buffer(&mut ctx, "split-pose", pose_bytes, storage).unwrap();
    let input = (&current, layout.packed);
    let rgb = (&color, rgb.len() as u64 * 4);
    let radius = (&radii, N as u64 * 4);
    let output_size = layout.packed + 8 * N as u64;
    let split = ctx
        .obtain_compute_pipeline(ComputePipelineDesc {
            source: spirula_render::GpuProjectionVjp::DEVICE_WGSL.to_owned(),
            entry_point: "parameter_vjp_device_raster".into(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: ResourceLabel::parse("spirula:render:pipeline:projection-vjp").unwrap(),
        })
        .unwrap();
    ctx.dispatch_projection_vjp_device_raster(
        &split,
        &projection_params,
        (&camera, 128),
        (&pose, pose_bytes),
        input,
        (&screen, pose_bytes),
        None,
        n,
    )
    .unwrap();
    let mut tickets = vec![ctx.readback_buffer(&pose, 0, pose_bytes).unwrap()];
    for fused in [false, true] {
        let candidate = buffer(
            &mut ctx,
            "fusion-candidate",
            output_size + pose_bytes,
            storage,
        )
        .unwrap();
        let output = (&candidate, output_size + pose_bytes);
        let mut state = DeviceLevel1State::new(&mut ctx, codec).unwrap();
        let (packed, blocks) = state.color_destination();
        if fused {
            let color_pipe = pipeline(&mut ctx, "native_color_pack").unwrap();
            ctx.dispatch_native_fusion(
                &color_pipe,
                &uniform,
                input,
                output,
                &[packed, rgb],
                blocks,
            )
            .unwrap();
            let entry = "native_projection_adam";
            let source=crate::gpu_native_update::update_shader(entry).replace("    apply_pose(gid.x);", "    for (var j=0u;j<16u;j++) { output[word(0u)*(4u*word(2u)+6u)+16u*gid.x+j]=bitcast<u32>(pose[j]); }\n    apply_pose(gid.x);");
            let pipe = ctx
                .obtain_compute_pipeline(ComputePipelineDesc {
                    source,
                    entry_point: entry.into(),
                    spec: SpecConstants::empty(),
                    bind_layout_version: 1,
                    label: ResourceLabel::parse("spirula:train:pipeline:fusion-probe").unwrap(),
                })
                .unwrap();
            ctx.dispatch_native_fusion(
                &pipe,
                &uniform,
                input,
                output,
                &[radius, (&camera, 128), rgb, (&screen, pose_bytes)],
                n,
            )
            .unwrap();
            tickets.push(
                ctx.readback_buffer(&candidate, output_size, pose_bytes)
                    .unwrap(),
            );
        } else {
            for entry in [
                "native_update_device_color",
                "native_update_device_geometry",
            ] {
                let pipe = pipeline(&mut ctx, entry).unwrap();
                ctx.dispatch_native_update_device_gradients(
                    &pipe,
                    &uniform,
                    input,
                    output,
                    [radius, (&pose, pose_bytes), rgb],
                    n,
                )
                .unwrap();
            }
        }
        tickets.push(ctx.readback_buffer(&candidate, 0, output_size).unwrap());
        let packed = packed.0.clone();
        let pending = state
            .encode_update(&mut ctx, &candidate, None, 0., fused, &CancelToken::new())
            .unwrap();
        tickets.push(
            ctx.readback_buffer(&packed, 0, codec.packed_bytes())
                .unwrap(),
        );
        let _ = pending;
    }
    let submission = ctx.submit().unwrap();
    ctx.wait(submission, Some(WAIT)).unwrap();
    let data: Vec<_> = tickets
        .iter()
        .map(|t| ctx.map_readback(t).unwrap())
        .collect();
    if large {
        // Equal invalid flags in split and fused must not count as a match.
        for bytes in [&data[0], &data[3]] {
            for row in 0..6 {
                let words = &bytes[64 * row..64 * (row + 1)];
                assert_eq!(&words[60..64], &[0; 4]);
                let g = words[16..32]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| f32::from_le_bytes(*x))
                    .collect::<Vec<_>>();
                assert!(g.iter().all(|x| x.is_finite()));
                assert_eq!(g.iter().any(|x| *x != 0.0), row != 0);
            }
        }
    }
    for (i, label) in ["gradient", "update", "packed"].into_iter().enumerate() {
        let a = &data[i];
        let b = &data[i + 3];
        assert!(a.iter().any(|v| *v != 0));
        assert_eq!(a.len(), b.len());
        let diff = a.iter().zip(b).position(|(x, y)| x != y);
        eprintln!("{label} {} bytes, first difference {diff:?}", a.len());
        assert_eq!(diff, None, "{label}");
    }
}
