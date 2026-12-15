use super::*;

// Frozen C13 adjoint for slot 0 after a [0.037; 9] cold update to slot 1.
const CANCEL_BITS: [u32; 9] = [
    1048716241, 983325187, 983363450, 983142247, 963461968, 963949600, 983093262, 946236270,
    946143280,
];

fn status_result(
    ctx: &mut GpuContext,
    pending: &PendingAppearance,
    candidate: &DeviceAppearance,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let status = allocate(ctx, "test-status", STATUS_BYTES, BufferUsage::STORAGE_COPY).unwrap();
    candidate.append(ctx, &status, 0).unwrap();
    pending.validate(&committed_readback(ctx, &status, 0, STATUS_BYTES, cancel).unwrap())
}

fn check_step(
    ctx: &mut GpuContext,
    cpu: &mut NativeDefaultAppearance,
    pending: &PendingAppearance,
    delta: [f32; 9],
    cancel: &CancelToken,
) -> Vec<u8> {
    ctx.upload_buffer(
        &pending.publication,
        STATUS_BYTES,
        delta.map(f32::to_le_bytes).as_flattened(),
    )
    .unwrap();
    check_device_step(ctx, cpu, pending, Some(delta), cancel)
}

// The caller has already established the device adjoint. In particular, a
// real zero upstream must reach the optimizer without a replacement upload.
fn check_device_step(
    ctx: &mut GpuContext,
    cpu: &mut NativeDefaultAppearance,
    pending: &PendingAppearance,
    injected: Option<[f32; 9]>,
    cancel: &CancelToken,
) -> Vec<u8> {
    // Consume the real device VJP before reading any gradients. The probe
    // writes a separate slot which must never become the next step's input.
    let next = pending.encode(ctx, cpu, None, cancel).unwrap();
    status_result(ctx, pending, &next, cancel).unwrap();
    let snapshot = next.snapshot(ctx, cancel).unwrap();
    let delta = injected.unwrap_or_else(|| {
        let raw = committed_readback(ctx, &pending.publication, 0, pending.bytes, cancel).unwrap();
        pending.validate(&raw[..STATUS_BYTES as usize]).unwrap();
        let gradients: Vec<_> = raw[STATUS_BYTES as usize..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        cpu.scatter_grid_grad_for_slot(pending.grid_slot, &gradients[9..], cancel)
            .unwrap();
        gradients[..9].try_into().unwrap()
    });
    cpu.accumulate_ppisp_slot_delta(pending.slot, &delta)
        .unwrap();
    cpu.prepare_optim_step(cancel).unwrap();
    let probe = pending
        .encode_with_spec(
            ctx,
            cpu,
            None,
            cancel,
            SpecConstants::single("CAPTURE_APPEARANCE_GRADIENT", 1),
        )
        .unwrap();
    status_result(ctx, pending, &probe, cancel).unwrap();
    let bytes = probe.snapshot(ctx, cancel).unwrap();
    let merged: Vec<_> = bytes[..bytes.len() / 2]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    let (gp, gg) = cpu.staged_rgb_gradients();
    let grid_len = usize::from(cpu.rgb_grid_enabled()) * gg.len();
    assert_eq!(&merged[..gp.len()], gp, "adjoint {delta:?}");
    compare_channels(&merged[gp.len()..], &gg[..grid_len]);
    for (i, (&actual, &expected)) in merged[gp.len()..].iter().zip(gg).enumerate() {
        assert_eq!(actual, expected, "merged grid gradient {i}");
    }

    assert_eq!(&snapshot[snapshot.len() / 2..], &bytes[bytes.len() / 2..]);
    cpu.publish_optim_step();
    let expected = [
        &cpu.ppisp_params,
        &cpu.grid[..grid_len],
        &cpu.ppisp_accum,
        &cpu.grid_accum[..grid_len],
    ];
    let mut data = snapshot.as_slice();
    for values in expected {
        let (plane, rest) = data.split_at(values.len() * 4);
        let actual: Vec<_> = plane
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        compare_channels(&actual, values);
        data = rest;
    }
    assert!(data.is_empty());
    for (i, &value) in cpu
        .ppisp_accum
        .iter()
        .chain(&cpu.grid_accum[..grid_len])
        .enumerate()
    {
        let index = snapshot.len() / 8 + i;
        assert_eq!(word(&snapshot, index), value.to_bits(), "accumulator {i}");
    }
    snapshot
}

fn frame_vjp(
    ctx: &mut GpuContext,
    app: &mut NativeDefaultAppearance,
    policy: AppearanceVjpPolicy,
    pixel: [f32; 3],
    upstream: f32,
    cancel: &CancelToken,
) -> PendingAppearance {
    let input = ForwardInput {
        extent: (2, 1),
        source: FrameSource::Rgb(&[pixel; 2], None),
        display: None,
        appearance: app,
        ppisp_slot: 0,
        grid_slot: 0,
        raw16: true,
        round_pre_grid: true,
        save_pre_grid: matches!(policy, AppearanceVjpPolicy::Save),
    };
    let options = VjpOptions {
        policy,
        grid_shards: 8,
        overexposure_weight: 0.0,
    };
    let mut adjoint = run_frame(ctx, &input, 64 << 20, 64 << 20, cancel, Some(options), None)
        .unwrap()
        .unwrap()
        .adjoint
        .unwrap();
    adjoint.append_to_step = true;
    let loss = allocate(ctx, "test-adjoint", 64, BufferUsage::STORAGE_COPY).unwrap();
    let mut input = [0f32; 16];
    input[..3].fill(upstream);
    ctx.upload_buffer(&loss, 0, input.map(f32::to_le_bytes).as_flattened())
        .unwrap();
    adjoint
        .apply_device(ctx, app, &loss, 64 << 20, 64 << 20, cancel)
        .unwrap()
        .unwrap()
}

fn zero_vjp(
    ctx: &mut GpuContext,
    app: &mut NativeDefaultAppearance,
    policy: AppearanceVjpPolicy,
    cancel: &CancelToken,
) -> PendingAppearance {
    let pending = frame_vjp(ctx, app, policy, [0.4, 0.3, 0.2], 0.0, cancel);
    // Check the original VJP before any optional injection of PPISP words.
    let data = committed_readback(ctx, &pending.publication, 0, pending.bytes, cancel).unwrap();
    pending.validate(&data[..STATUS_BYTES as usize]).unwrap();
    assert!(
        data[STATUS_BYTES as usize..]
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&x| f32::from_le_bytes(x) == 0.0)
    );
    pending
}

fn check_zero_reentry(
    ctx: &mut GpuContext,
    cpu: &mut NativeDefaultAppearance,
    snapshot: &[u8],
    policy: AppearanceVjpPolicy,
    cancel: &CancelToken,
) {
    DeviceAppearance::restore(cpu, snapshot);
    let pending = zero_vjp(ctx, cpu, policy, cancel);
    check_device_step(ctx, cpu, &pending, Some([0.0; 9]), cancel);
}

fn exposure_cameras(
    exposures: &[f32],
    arithmetic: bool,
    weight: f32,
    cancel: &CancelToken,
) -> NativeDefaultAppearance {
    let config = TrainConfig {
        quantization_level: 1,
        use_fused_proj_bwd_optim: true,
        depth_supervision_weight: 0.0,
        normal_supervision_weight: 0.0,
        ppisp_exposure_arithmetic_mean: arithmetic,
        ppisp_reg_exposure_mean: weight,
        ..Default::default()
    };
    let mut cpu = configured_cameras(&config, exposures.len(), cancel);
    for (slot, &x) in cpu
        .ppisp_params
        .as_chunks_mut::<9>()
        .0
        .iter_mut()
        .zip(exposures)
    {
        slot[0] = x;
    }
    cpu
}

fn configured_cameras(
    config: &TrainConfig,
    count: usize,
    cancel: &CancelToken,
) -> NativeDefaultAppearance {
    let mut dataset = spirula_io::load_colmap_dataset(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap"),
        &spirula_io::ColmapLoadConfig::default(),
        None,
    )
    .unwrap();
    dataset.frames.resize(count, dataset.frames[0].clone());
    dataset.split.train = (0..count).collect();
    dataset.split.eval.clear();
    dataset.split.validation.clear();
    NativeDefaultAppearance::try_new(config, &dataset, cancel).unwrap()
}

fn regularizer_cameras(color: f32, tv: f32, cancel: &CancelToken) -> NativeDefaultAppearance {
    let config = TrainConfig {
        quantization_level: 1,
        use_fused_proj_bwd_optim: true,
        use_ppisp: true,
        use_bilateral_grid: true,
        depth_supervision_weight: 0.0,
        normal_supervision_weight: 0.0,
        ppisp_reg_color_mean: color,
        bilagrid_tv_loss_weight: tv,
        ..Default::default()
    };
    configured_cameras(&config, 2, cancel)
}

#[test]
fn c14_color_and_grid_subnormal_neighbors_rebind() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
        for (color, tv, center) in [
            (1.0, 10.0, 0x00c00000u32),
            (1e20, 1e24, 0x00c00000),
            (1e20, 4e23, 0x00ffffff),
        ] {
            let mut cpu = regularizer_cameras(color, tv, &cancel);
            let stride = cpu.grid.len() / 2;
            for slot in 0..2 {
                for sign in [-1.0, 1.0] {
                    for offset in [-1, 0, 1] {
                        for history in [0.0, 1e-38, 0.125] {
                            cpu.ppisp_params.fill(0.0);
                            cpu.grid.fill(0.0);
                            cpu.ppisp_accum.fill(history);
                            cpu.grid_accum.fill(history);
                            // The red block produces two subnormal products. For TV
                            // the inputs are normal but their difference is tiny.
                            cpu.ppisp_params[slot * 9 + 3] =
                                sign * f32::from_bits(0x02800000u32.wrapping_add_signed(offset));
                            let grid = &mut cpu.grid[slot * stride..][..stride];
                            for v in grid.iter_mut().step_by(9) {
                                *v = sign * f32::MIN_POSITIVE;
                            }
                            grid[0] = sign * f32::from_bits(center.wrapping_add_signed(offset));
                            let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
                            let snapshot =
                                check_device_step(&mut ctx, &mut cpu, &pending, None, &cancel);
                            check_zero_reentry(&mut ctx, &mut cpu, &snapshot, policy, &cancel);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn c14_color_cancellation_and_tv_sum_overflow() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
        for (weight, value) in [(1e20, f32::from_bits(0x02800000)), (1e-38, 0.0625)] {
            let mut cpu = regularizer_cameras(weight, 46080.0, &cancel);
            // Both columns contribute in every block. Two cameras almost
            // cancel in the first case, and the weight is tiny in the second.
            for pair in [1, 3, 5, 7] {
                cpu.ppisp_params[pair] = value;
                cpu.ppisp_params[pair + 1] = -value;
                if weight > 1.0 {
                    cpu.ppisp_params[9 + pair] = -value.next_up();
                    cpu.ppisp_params[9 + pair + 1] = value.next_down();
                }
            }
            // Each individual TV term is finite. Even the corner cells
            // overflow on addition, so no cell may contribute a gradient.
            let inactive = cpu.grid.len() / 2;
            for (cell, v) in cpu.grid[inactive..].iter_mut().step_by(9).enumerate() {
                let parity = (cell + cell / 16 + cell / 256) % 2;
                *v = if parity == 0 {
                    f32::MAX / 8.0
                } else {
                    -f32::MAX / 8.0
                };
            }
            let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
            let snapshot = check_device_step(&mut ctx, &mut cpu, &pending, None, &cancel);
            assert!(cpu.grid_accum.iter().all(|&a| a == 0.0));
            check_zero_reentry(&mut ctx, &mut cpu, &snapshot, policy, &cancel);
        }
    }
}

#[test]
fn c14_nonfinite_tv_skips_whole_sum_and_preserves_image_gradient() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
        for sign in [-1.0, 1.0] {
            for history in [0.0, 0.125] {
                let mut cpu = regularizer_cameras(1.0, 46080.0, &cancel);
                let inactive = cpu.grid.len() / 2;
                let layer = 16 * 16 * 9;
                // Red 0.5 samples layers 1 and 2. The -z neighbor overflows
                // after the finite +x term. In slot 1, +x overflows first.
                cpu.grid[0] = sign * f32::MAX;
                cpu.grid[layer + 9] = sign * 0.002;
                cpu.grid[inactive + 9] = -sign * f32::MAX;
                cpu.grid[inactive + 16 * 9] = -sign * 0.002;
                cpu.grid_accum.fill(history);
                let pending = frame_vjp(&mut ctx, &mut cpu, policy, [0.5, 0.0, 0.0], 0.25, &cancel);
                let snapshot = check_device_step(&mut ctx, &mut cpu, &pending, None, &cancel);
                let offset = STATUS_BYTES + 4 * (9 + layer) as u64;
                let raw =
                    committed_readback(&mut ctx, &pending.publication, offset, 4, &cancel).unwrap();
                let image = f32::from_bits(word(&raw, 0));
                assert_ne!(image, 0.0);
                assert_eq!(cpu.grid_accum[layer], history + image * image);
                assert_eq!(cpu.grid_accum[inactive], history);
                assert_eq!(cpu.grid[inactive], 0.0);
                check_zero_reentry(&mut ctx, &mut cpu, &snapshot, policy, &cancel);
            }
        }
    }
}

#[test]
fn c14_real_vjp_at_exposure_quotient_midpoint() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let mut exposures = [f32::from_bits(0xbe4544cb); 9];
    exposures[0] = 0.0;
    // C13 at denominator 0x40ffffff. Two consecutive upstream values
    // give exactly the adjoint that cancels the slot-zero regularizer.
    let expected = [0x3dfffffe, 0x3e000000, 0x3e000001, 0x3e000001, 0x3e000002];
    for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
        for (bits, vjp) in (0x3eb8aa3a..=0x3eb8aa3e).zip(expected) {
            let mut cpu = exposure_cameras(&exposures, true, 1.0, &cancel);
            for slot in cpu.ppisp_accum.as_chunks_mut::<9>().0.iter_mut().skip(1) {
                slot[0] = 0.125;
            }
            let pending = frame_vjp(
                &mut ctx,
                &mut cpu,
                policy,
                [0.5, 0.0, 0.0],
                f32::from_bits(bits),
                &cancel,
            );
            let snapshot = check_device_step(&mut ctx, &mut cpu, &pending, None, &cancel);
            let raw = committed_readback(&mut ctx, &pending.publication, STATUS_BYTES, 4, &cancel)
                .unwrap();
            assert_eq!(word(&raw, 0), vjp);
            let g = f32::from_bits(vjp) + f32::from_bits(0xbe000001);
            assert_eq!(cpu.ppisp_accum[0], g * g);
            check_zero_reentry(&mut ctx, &mut cpu, &snapshot, policy, &cancel);
        }
    }
}

#[test]
fn c14_signed_ratio_neighbors_and_histories() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    for (count, active, bits) in [
        (2, 1.0, 0x3f7ffffd),
        (3, 0.0, 0x3f7ffffd),
        (9, 0.0, 0xbe4544cb),
        (18, 0.0, 0xbe38e7ee),
    ] {
        let mut cpu = exposure_cameras(&vec![0.0; count], true, 1.0, &cancel);
        let center = f32::from_bits(bits);
        for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
            for x in [center.next_down(), center, center.next_up()] {
                cpu.ppisp_params.fill(0.0);
                cpu.ppisp_params[0] = active;
                let first = if count == 3 { 2 } else { 1 };
                for slot in cpu
                    .ppisp_params
                    .as_chunks_mut::<9>()
                    .0
                    .iter_mut()
                    .skip(first)
                {
                    slot[0] = x;
                }
                let initial = cpu.ppisp_params.clone();
                cpu.prepare_optim_step(&cancel).unwrap();
                let target = -cpu.staged_rgb_gradients().0[0];
                cpu.discard_step_staging();
                for adjoint in [target.next_down(), target, target.next_up()] {
                    for history in [0.0, 1e-20, 0.125] {
                        cpu.ppisp_params.copy_from_slice(&initial);
                        cpu.ppisp_accum.fill(history);
                        let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
                        let mut delta = [0.0; 9];
                        delta[0] = adjoint;
                        check_step(&mut ctx, &mut cpu, &pending, delta, &cancel);
                    }
                }
            }
        }
    }
}

#[test]
fn c14_inactive_exposure_overflow_and_rebind() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
        for center in [-150f32, -126.0, 126.0, 127.0, 128.0] {
            for x in [center.next_down(), center, center.next_up()] {
                let mut cpu = exposure_cameras(&[0.0, x], true, 1.0, &cancel);
                let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
                let snapshot = check_device_step(&mut ctx, &mut cpu, &pending, None, &cancel);
                check_zero_reentry(&mut ctx, &mut cpu, &snapshot, policy, &cancel);
            }
        }
        // Two individually finite powers can overflow the ordered sum.
        // Even then a finite active-slot image adjoint must be consumed.
        let mut cpu = exposure_cameras(&[0.0, 127.0, 127.0], true, 1.0, &cancel);
        let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
        let mut delta = [0.0; 9];
        delta[0] = 0.125;
        check_step(&mut ctx, &mut cpu, &pending, delta, &cancel);
        assert_eq!(cpu.ppisp_accum[0], 0.125 * 0.125);
    }
}

#[test]
fn c14_signed_raw_mean_subnormal_rounding() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let min = f32::MIN_POSITIVE;
    for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
        for weight in [1.0, 1e19] {
            for center in [min, 2.0 * min, f32::from_bits(3)] {
                for x in [center.next_down(), center, center.next_up()] {
                    for sign in [1.0, -1.0] {
                        for active in [0.0, -sign * min] {
                            let mut cpu =
                                exposure_cameras(&[active, sign * x], false, weight, &cancel);
                            let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
                            let snapshot =
                                check_device_step(&mut ctx, &mut cpu, &pending, None, &cancel);
                            check_zero_reentry(&mut ctx, &mut cpu, &snapshot, policy, &cancel);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn c15_finite_square_overflows_only_the_persistent_accumulator() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let gradient = 1e19_f32;
    let prior = 3e38_f32;
    assert!((gradient * gradient).is_finite());
    assert!((prior + gradient * gradient).is_infinite());
    for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
        let mut cpu = exposure_cameras(&[0.0, 0.0], true, 0.0, &cancel);
        cpu.ppisp_accum[0] = prior;
        cpu.grid_accum[0] = prior;
        let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
        let committed = pending.encode(&mut ctx, &cpu, None, &cancel).unwrap();
        status_result(&mut ctx, &pending, &committed, &cancel).unwrap();
        let before = committed.snapshot(&mut ctx, &cancel).unwrap();
        for offset in [STATUS_BYTES, STATUS_BYTES + 9 * 4] {
            ctx.upload_buffer(&pending.publication, offset, &gradient.to_le_bytes())
                .unwrap();
            let candidate = pending
                .encode(&mut ctx, &cpu, Some(&committed), &cancel)
                .unwrap();
            let error = status_result(&mut ctx, &pending, &candidate, &cancel).unwrap_err();
            assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
            assert_eq!(committed.snapshot(&mut ctx, &cancel).unwrap(), before);
            ctx.upload_buffer(&pending.publication, offset, &[0; 4])
                .unwrap();
        }
        let retry = pending
            .encode(&mut ctx, &cpu, Some(&committed), &cancel)
            .unwrap();
        status_result(&mut ctx, &pending, &retry, &cancel).unwrap();
        assert_eq!(retry.snapshot(&mut ctx, &cancel).unwrap(), before);
    }
}

#[test]
fn c14_invalid_adjoint_or_parameter_rejects_candidate() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
        let mut cpu = exposure_cameras(&[0.0, 128.0], true, 1.0, &cancel);
        let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
        let committed = pending.encode(&mut ctx, &cpu, None, &cancel).unwrap();
        status_result(&mut ctx, &pending, &committed, &cancel).unwrap();
        let before = committed.snapshot(&mut ctx, &cancel).unwrap();
        for spec in [
            SpecConstants::empty(),
            SpecConstants::single("CAPTURE_APPEARANCE_GRADIENT", 1),
        ] {
            // Corrupt the active adjoint or the inactive parameter for
            // exposure, red and grid. A finite 1e20 adjoint overflows g*g.
            for index in [0, 3, 9] {
                let offset = STATUS_BYTES + 4 * index as u64;
                for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e20] {
                    ctx.upload_buffer(&pending.publication, offset, &bad.to_le_bytes())
                        .unwrap();
                    let invalid = pending
                        .encode_with_spec(&mut ctx, &cpu, Some(&committed), &cancel, spec.clone())
                        .unwrap();
                    let error = status_result(&mut ctx, &pending, &invalid, &cancel).unwrap_err();
                    assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
                    assert_eq!(committed.snapshot(&mut ctx, &cancel).unwrap(), before);
                    ctx.upload_buffer(&pending.publication, offset, &[0; 4])
                        .unwrap();
                    if bad.is_finite() {
                        continue;
                    }
                    if index == 9 {
                        let inactive = cpu.grid.len() / 2;
                        cpu.grid[inactive] = bad;
                    } else {
                        cpu.ppisp_params[9 + index] = bad;
                    }
                    let invalid = pending
                        .encode_with_spec(&mut ctx, &cpu, None, &cancel, spec.clone())
                        .unwrap();
                    let error = status_result(&mut ctx, &pending, &invalid, &cancel).unwrap_err();
                    assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
                    assert_eq!(committed.snapshot(&mut ctx, &cancel).unwrap(), before);
                    DeviceAppearance::restore(&mut cpu, &before);
                }
            }
        }
        let retry = pending
            .encode(&mut ctx, &cpu, Some(&committed), &cancel)
            .unwrap();
        status_result(&mut ctx, &pending, &retry, &cancel).unwrap();
        assert_eq!(retry.snapshot(&mut ctx, &cancel).unwrap(), before);
    }
}

#[test]
fn c14_exposure_midpoints_save_replay_and_reentry() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    // The ten reduced-interval disagreements with C13, plus two inputs
    // whose f64 exp2 rounds exactly to the midpoint between adjacent f32s.
    let inputs = [
        0x33b8aa3b, 0x3dc9abe2, 0x3cfe4448, 0x3c02a9ad, 0x3a0b4316, 0x365584c5, 0xb8d3d026,
        0xb63b8cf0, 0xb59bcfa6, 0xb5160a52, 0xbcf3a937, 0x3b429d37,
    ];
    let mut cpu = appearance(true, true, &cancel);
    assert_eq!(cpu.layout().ncam, 2);
    cpu.grid.fill(0.0);
    for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
        for x in inputs.map(f32::from_bits) {
            for exposure in [x.next_down(), x, x.next_up()] {
                let mut initial = [0.0; 18];
                initial[0] = exposure;
                initial[9] = exposure;
                cpu.ppisp_params.copy_from_slice(&initial);
                cpu.prepare_optim_step(&cancel).unwrap();
                let target = -cpu.staged_rgb_gradients().0[0];
                cpu.discard_step_staging();
                let adjoints = [0.0, target.next_down(), target, target.next_up()];
                let count = if target == 0.0 { 1 } else { adjoints.len() };
                for &adjoint in &adjoints[..count] {
                    for history in [0.0, 1e-20, 0.125] {
                        cpu.ppisp_params.copy_from_slice(&initial);
                        cpu.ppisp_accum.fill(history);
                        let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
                        let snapshot = if adjoint == 0.0 {
                            check_device_step(&mut ctx, &mut cpu, &pending, Some([0.0; 9]), &cancel)
                        } else {
                            let mut delta = [0.0; 9];
                            delta[0] = adjoint;
                            check_step(&mut ctx, &mut cpu, &pending, delta, &cancel)
                        };
                        check_zero_reentry(&mut ctx, &mut cpu, &snapshot, policy, &cancel);
                    }
                }
            }
        }
    }
}

#[test]
fn c14_exposure_cold_to_hot_cancellation() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
        let mut cpu = appearance(true, true, &cancel);
        cpu.ppisp_params.fill(0.0);
        cpu.grid.fill(0.0);
        let mut delta = [0.0; 9];
        delta[0] = f32::from_bits(0x1dd32a05);
        cpu.accumulate_ppisp_slot_delta(1, &delta).unwrap();
        cpu.prepare_optim_step(&cancel).unwrap();
        cpu.publish_optim_step();
        assert_eq!(cpu.ppisp_params[9].to_bits(), 0xb5160a52);
        assert!(cpu.ppisp_accum[9].is_subnormal());

        let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
        delta[0] = f32::from_bits(0x35e6d4d0);
        let snapshot = check_step(&mut ctx, &mut cpu, &pending, delta, &cancel);
        assert_eq!(word(&snapshot, 0), 0);
        assert_eq!(word(&snapshot, snapshot.len() / 8), 0);
        check_zero_reentry(&mut ctx, &mut cpu, &snapshot, policy, &cancel);
    }
}

#[test]
fn c14_subnormal_exposures_before_mean_clamp() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let mut cpu = appearance(true, true, &cancel);
    cpu.grid.fill(0.0);
    for x in [
        -126.0f32,
        f32::from_bits(0xc2fc0002),
        -127.5,
        -140.0,
        -149.0,
        -150.0,
    ] {
        for exposure in [x.next_down(), x, x.next_up()] {
            cpu.ppisp_params.fill(0.0);
            cpu.ppisp_params[0] = exposure;
            cpu.ppisp_params[9] = -147.0;
            cpu.ppisp_accum.fill(0.0);
            let pending = zero_vjp(&mut ctx, &mut cpu, AppearanceVjpPolicy::Replay, &cancel);
            check_device_step(&mut ctx, &mut cpu, &pending, Some([0.0; 9]), &cancel);
        }
    }
}

#[test]
fn c14_frozen_ppisp_cancellation_save_replay_and_reentry() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
        for history in [0.0, 1e-20] {
            for offset in [-1, 0, 1] {
                let mut cpu = appearance(true, true, &cancel);
                cpu.ppisp_params.fill(0.0);
                cpu.grid.fill(0.0);
                cpu.accumulate_ppisp_slot_delta(1, &[0.037; 9]).unwrap();
                cpu.prepare_optim_step(&cancel).unwrap();
                cpu.publish_optim_step();
                cpu.ppisp_accum[..9].fill(history);
                let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
                let delta = CANCEL_BITS
                    .map(|bits| f32::from_bits(bits.checked_add_signed(offset).unwrap()));
                let snapshot = check_step(&mut ctx, &mut cpu, &pending, delta, &cancel);
                for &x in &cpu.ppisp_params[..9] {
                    assert_eq!(x.total_cmp(&0.0), 0.cmp(&offset));
                }
                DeviceAppearance::restore(&mut cpu, &snapshot);
                let pending = zero_vjp(&mut ctx, &mut cpu, policy, &cancel);
                check_step(&mut ctx, &mut cpu, &pending, [0.005; 9], &cancel);
            }
        }
    }
}

#[test]
fn c14_unsampled_exposure_and_color_regularizer() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let mut cpu = appearance(true, false, &cancel);
    let bytes = STATUS_BYTES + 36;
    let publication = allocate(&mut ctx, "test-adjoint", bytes, BufferUsage::STORAGE_COPY).unwrap();
    let status = [u32::MAX, u32::MAX, 0, 0].map(u32::to_le_bytes);
    ctx.upload_buffer(&publication, 0, status.as_flattened())
        .unwrap();
    let pending = PendingAppearance {
        publication,
        bytes,
        slot: 0,
        grid_slot: 0,
        invalid_q1_status: false,
        cancel_candidate: false,
    };
    cpu.prepare_optim_step(&cancel).unwrap();
    let delta = std::array::from_fn(|i| -cpu.staged_rgb_gradients().0[i]);
    cpu.discard_step_staging();
    check_step(&mut ctx, &mut cpu, &pending, delta, &cancel);
    assert_eq!(cpu.ppisp_accum[..9], [0.0; 9]);

    for i in 1..=320 {
        let a = i as f32 * 0.001;
        let b = (2.0 - f64::from(a).exp2()).log2() as f32;
        if i == 1 {
            assert_eq!([a.to_bits(), b.to_bits()], [0x3a83126f, 0xba8329b5]);
        }
        cpu.ppisp_params.fill(0.0);
        cpu.ppisp_accum.fill(0.0);
        cpu.ppisp_params[0] = a;
        cpu.ppisp_params[9] = b;
        check_step(&mut ctx, &mut cpu, &pending, [0.005; 9], &cancel);
    }
}

#[test]
fn c14_tiny_gradient_preserves_subnormal_history() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let mut cpu = appearance(true, true, &cancel);
    cpu.ppisp_params.fill(0.0);
    cpu.grid.fill(0.0);
    let delta = [
        1e-19, -1e-19, 1e-20, 2e-20, -3e-21, 0.0, 1e-17, 5e-18, 1e-16,
    ];
    cpu.ppisp_accum[..9]
        .copy_from_slice(&[0.0, 1e-38, 2e-40, 1e-38, 1e-39, 1e-39, 1e-38, 1e-37, 1e-37]);
    let pending = zero_vjp(&mut ctx, &mut cpu, AppearanceVjpPolicy::Replay, &cancel);
    let snapshot = check_step(&mut ctx, &mut cpu, &pending, delta, &cancel);
    DeviceAppearance::restore(&mut cpu, &snapshot);
    assert!(cpu.ppisp_accum[0].is_subnormal());
    assert!(cpu.ppisp_accum[1].is_normal());
    assert_eq!(cpu.ppisp_accum[5], 1e-39);
}
