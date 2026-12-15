use super::*;

// Frozen C13 adjoint for slot 0 after a [0.037; 9] cold update to slot 1.
const CANCEL_BITS: [u32; 9] = [
    1048716241, 983325187, 983363450, 983142247, 963461968, 963949600, 983093262, 946236270,
    946143280,
];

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
    check_device_step(ctx, cpu, pending, delta, cancel)
}

// The caller has already established the device adjoint. In particular, a
// real zero upstream must reach the optimizer without a replacement upload.
fn check_device_step(
    ctx: &mut GpuContext,
    cpu: &mut NativeDefaultAppearance,
    pending: &PendingAppearance,
    delta: [f32; 9],
    cancel: &CancelToken,
) -> Vec<u8> {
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

    // Exercise the production specialization separately. A diagnostic output
    // can never be used as the next step's input.
    let next = pending.encode(ctx, cpu, None, cancel).unwrap();
    let status = allocate(ctx, "test-status", STATUS_BYTES, BufferUsage::STORAGE_COPY).unwrap();
    next.append(ctx, &status, 0).unwrap();
    pending
        .validate(&committed_readback(ctx, &status, 0, STATUS_BYTES, cancel).unwrap())
        .unwrap();
    let snapshot = next.snapshot(ctx, cancel).unwrap();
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
    for (i, &value) in cpu.ppisp_accum.iter().enumerate() {
        let index = snapshot.len() / 8 + i;
        assert_eq!(word(&snapshot, index), value.to_bits(), "accumulator {i}");
    }
    snapshot
}

fn zero_vjp(
    ctx: &mut GpuContext,
    app: &mut NativeDefaultAppearance,
    policy: AppearanceVjpPolicy,
    cancel: &CancelToken,
) -> PendingAppearance {
    let input = ForwardInput {
        extent: (2, 1),
        source: FrameSource::Rgb(&[[0.4, 0.3, 0.2]; 2], None),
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
    let loss = allocate(ctx, "test-zero-adjoint", 64, BufferUsage::STORAGE_COPY).unwrap();
    ctx.upload_buffer(&loss, 0, &[0; 64]).unwrap();
    let pending = adjoint
        .apply_device(ctx, app, &loss, 64 << 20, 64 << 20, cancel)
        .unwrap()
        .unwrap();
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
    check_device_step(ctx, cpu, &pending, [0.0; 9], cancel);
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
                            check_device_step(&mut ctx, &mut cpu, &pending, [0.0; 9], &cancel)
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
            check_device_step(&mut ctx, &mut cpu, &pending, [0.0; 9], &cancel);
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
