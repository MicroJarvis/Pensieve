use spirula_core::{CancelReason, CancelToken, ErrorCode};
use spirula_gpu::{
    BackendKind, BufferDesc, BufferHandle, BufferUsage, CapabilityRequest, GpuContext,
    ResourceLabel,
};
use spirula_train::{
    DeviceLevel1Codec, DeviceLevel1State, Level1QuantStorage, Level1StorageBounds,
    Level1StorageLayout,
};
use std::time::Duration;

const ATTRS: [(usize, usize); 5] = [(0, 3), (3, 4), (7, 3), (10, 1), (11, 3)];
const EPS: f32 = 1e-15;

fn word(layout: Level1StorageLayout, row: usize, plane: usize, field: usize) -> usize {
    if field < 11 {
        row * 48 + plane * 11 + field
    } else {
        layout.count * 48 + (plane * layout.count + row) * (layout.cells_per_splat + 3) + field - 11
    }
}

fn bytes(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn buffer(ctx: &mut GpuContext, label: &str, size: usize) -> BufferHandle {
    ctx.create_buffer(BufferDesc {
        label: ResourceLabel::parse(label).unwrap(),
        size: size as u64,
        usage: BufferUsage::STORAGE_COPY,
    })
    .unwrap()
}

fn assert_bytes(actual: &[u8], expected: &[u8]) {
    assert_eq!(actual.len(), expected.len());
    if let Some(byte) = actual
        .iter()
        .zip(expected)
        .position(|(actual, expected)| actual != expected)
    {
        let offset = byte / 4 * 4;
        panic!(
            "packed word {} at byte {}: GPU {:02x?}, CPU {:02x?}",
            offset / 4,
            byte,
            &actual[offset..offset + 4],
            &expected[offset..offset + 4]
        );
    }
}

fn non_sh_words(
    layout: Level1StorageLayout,
    first: &[f32],
    second: &[f32],
) -> (Vec<u32>, Vec<u32>) {
    let stride = 14 + layout.cells_per_splat;
    let mut packed = Vec::new();
    let mut bounds = Vec::new();
    for (field, width) in ATTRS {
        for block in 0..layout.splat_blocks {
            let begin = block * 256;
            let end = (begin + 256).min(layout.count);
            let values: Vec<_> = (begin..end)
                .flat_map(|row| (field..field + width).map(move |column| row * stride + column))
                .map(|index| {
                    let root = second[index].sqrt();
                    [first[index] / (root + EPS), (root * (1.0 / EPS)).ln_1p()]
                })
                .collect();
            let endpoints = |axis: usize| {
                if values.is_empty() {
                    [0.0; 2]
                } else {
                    values
                        .iter()
                        .fold([f32::INFINITY, f32::NEG_INFINITY], |result, value| {
                            [result[0].min(value[axis]), result[1].max(value[axis])]
                        })
                }
            };
            let normalized = endpoints(0);
            let log_root = endpoints(1);
            bounds.extend(normalized.into_iter().chain(log_root).map(f32::to_bits));
            let encode = |value: f32, [minimum, maximum]: [f32; 2]| {
                (65535.0 * (value - minimum) / (maximum - minimum).max(EPS) + 0.5)
                    .floor()
                    .clamp(0.0, 65535.0) as u32
            };
            packed.extend(
                values
                    .iter()
                    .map(|value| encode(value[0], normalized) | (encode(value[1], log_root) << 16)),
            );
            let allocated = layout.capacity.saturating_sub(begin).min(256) * width;
            packed.extend(std::iter::repeat_n(0, allocated - values.len()));
        }
    }
    (packed, bounds)
}

fn assert_close(value: f32, expected: f32, scale: f32) {
    assert!(
        (value - expected).abs() <= expected.abs().max(scale) * 4e-6,
        "decoded GPU {value:e}, CPU {expected:e}"
    );
}

fn check_codec(ctx: &mut GpuContext, layout: Level1StorageLayout) {
    let codec = DeviceLevel1Codec::try_new(layout).unwrap();
    let stride = layout.cells_per_splat + 14;
    let mut input = vec![0x5a5a0105; codec.row_bytes() as usize / 4 + 4];
    let mut sh = vec![0.0; layout.capacity * layout.cells_per_splat];
    let mut first = vec![0.0; layout.capacity * stride];
    let mut second = first.clone();
    for row in 0..layout.count {
        for field in 0..stride {
            let index = row * stride + field;
            let root = if (row + field) % 3 == 0 && row < 256 {
                EPS
            } else {
                0.0
            };
            let sample = ((61 * row + 43 * field) % 743) as f32 - 364.0;
            first[index] = if row < 256 {
                (sample / 32.0) * (root + EPS)
            } else {
                0.0
            };
            second[index] = root * root;
            input[word(layout, row, 2, field)] = first[index].to_bits();
            input[word(layout, row, 3, field)] = second[index].to_bits();
            if field >= 14 {
                let value = if row < 256 { sample / 64.0 } else { 0.125 };
                sh[row * layout.cells_per_splat + field - 14] = value;
                input[word(layout, row, 0, field)] = value.to_bits();
            }
        }
    }
    let cancel = CancelToken::new();
    let mut cpu = Level1QuantStorage::try_new(layout).unwrap();
    cpu.commit_from_model_and_moments(&sh, &first, &second, &cancel)
        .unwrap();
    let (non_sh, non_sh_bounds) = non_sh_words(layout, &first, &second);
    let mut expected = Vec::new();
    expected.extend_from_slice(cpu.sh_value_packed());
    expected.extend_from_slice(cpu.sh_adam_packed());
    expected.extend(bytes(non_sh));
    expected.extend(bytes(
        cpu.sh_value_bounds()
            .iter()
            .flatten()
            .copied()
            .map(f32::to_bits),
    ));
    expected.extend(bytes(
        cpu.sh_adam_bounds()
            .iter()
            .flatten()
            .copied()
            .map(f32::to_bits),
    ));
    expected.extend(bytes(non_sh_bounds));
    assert_eq!(expected.len(), codec.packed_bytes() as usize);

    let rows = buffer(
        ctx,
        "spirula:train:buffer:level1-test-rows",
        input.len() * 4,
    );
    let packed = buffer(
        ctx,
        "spirula:train:buffer:level1-test-packed",
        expected.len(),
    );
    ctx.upload_buffer(&rows, 0, &bytes(input.iter().copied()))
        .unwrap();
    ctx.upload_buffer(&packed, 0, &vec![0xa5; expected.len()])
        .unwrap();
    codec.pack(ctx, &rows, &packed).unwrap();
    codec.unpack(ctx, &packed, &rows).unwrap();
    let encoded = ctx
        .readback_buffer(&packed, 0, codec.packed_bytes())
        .unwrap();
    let decoded = ctx
        .readback_buffer(&rows, 0, input.len() as u64 * 4)
        .unwrap();
    let submission = ctx.submit().unwrap();
    ctx.wait(submission, Some(Duration::from_secs(30))).unwrap();
    let actual_packed = ctx.map_readback(&encoded).unwrap();
    assert_bytes(&actual_packed, &expected);
    let materialized =
        Level1QuantStorage::from_device_packed(layout, &actual_packed, &cancel).unwrap();

    cpu.hydrate_sh_values(&mut sh, &cancel).unwrap();
    cpu.hydrate_adam_moments(&mut first, &mut second, &cancel)
        .unwrap();
    let mut imported_sh = vec![0.0; sh.len()];
    let mut imported_first = vec![0.0; first.len()];
    let mut imported_second = vec![0.0; second.len()];
    materialized
        .hydrate_sh_values(&mut imported_sh, &cancel)
        .unwrap();
    materialized
        .hydrate_adam_moments(&mut imported_first, &mut imported_second, &cancel)
        .unwrap();
    assert_eq!(imported_sh, sh);
    assert_eq!(imported_first, first);
    assert_eq!(imported_second, second);
    let result = ctx.map_readback(&decoded).unwrap();
    let words: Vec<_> = result
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    for row in 0..layout.count {
        for field in 0..stride {
            for (plane, expected, scale) in [
                (2, first[row * stride + field], EPS),
                (3, second[row * stride + field], EPS * EPS),
            ] {
                let offset = word(layout, row, plane, field);
                assert_close(f32::from_bits(words[offset]), expected, scale);
                input[offset] = words[offset];
            }
            if field >= 14 {
                let offset = word(layout, row, 0, field);
                assert_close(
                    f32::from_bits(words[offset]),
                    sh[row * layout.cells_per_splat + field - 14],
                    1.0,
                );
                input[offset] = words[offset];
            }
        }
    }
    assert_eq!(words, input);
}

#[test]
fn resident_codec_sizes_follow_level1_storage() {
    let layout = Level1StorageLayout::try_new(1_000_000, 1_000_000, 15).unwrap();
    let codec = DeviceLevel1Codec::try_new(layout).unwrap();
    assert_eq!(
        codec.packed_bytes(),
        Level1StorageBounds::for_layout(layout)
            .unwrap()
            .retained_bytes
    );
    assert_eq!(codec.row_bytes(), 960_000_000);
    assert!(
        DeviceLevel1Codec::try_new(Level1StorageLayout {
            cells_per_splat: 3,
            ..layout
        })
        .is_err()
    );
}

#[test]
fn device_payload_import_rejects_bad_length_bounds_and_cancellation() {
    let layout = Level1StorageLayout::try_new(1, 1, 1).unwrap();
    let codec = DeviceLevel1Codec::try_new(layout).unwrap();
    let mut payload = vec![0u8; codec.packed_bytes() as usize];
    let cancel = CancelToken::new();
    assert!(Level1QuantStorage::from_device_packed(layout, &payload[1..], &cancel).is_err());
    assert!(Level1QuantStorage::from_device_packed(layout, &payload, &cancel).is_ok());
    let bounds_word = 4 * layout.sh_fpbo_cells + 14 * 4;
    payload[bounds_word..bounds_word + 4].copy_from_slice(&1.0_f32.to_le_bytes());
    assert!(Level1QuantStorage::from_device_packed(layout, &payload, &cancel).is_err());
    payload[bounds_word..bounds_word + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Level1QuantStorage::from_device_packed(layout, &payload, &cancel).is_err());
    cancel.request(CancelReason::User);
    assert!(Level1QuantStorage::from_device_packed(layout, &payload, &cancel).is_err());
}

fn gpu() -> Option<GpuContext> {
    let ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => ctx,
        Err(error) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU: {error:?}"
            );
            return None;
        }
    };
    if cfg!(target_os = "macos") && std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_some() {
        assert_eq!(ctx.report().unwrap().backend, BackendKind::Metal);
    }
    Some(ctx)
}

#[test]
fn resident_codec_matches_cpu_packed_bytes_and_restores_rows() {
    let Some(mut ctx) = gpu() else { return };
    for (capacity, count, num_sh) in [(1, 0, 1), (521, 259, 15), (256, 256, 8)] {
        check_codec(
            &mut ctx,
            Level1StorageLayout::try_new(capacity, count, num_sh).unwrap(),
        );
    }
}

#[test]
fn resident_codec_timing_preserves_packed_bytes_and_bounds() {
    let Some(mut ctx) = gpu() else { return };
    ctx.start_stage_timing().unwrap();
    check_codec(
        &mut ctx,
        Level1StorageLayout::try_new(521, 259, 15).unwrap(),
    );
    let report = ctx.finish_stage_timing().unwrap();
    assert!(report.stages.contains_key("level1_codec"));
    assert_eq!(report.dropped_passes, 0);
}

fn submit(ctx: &mut GpuContext) {
    let submission = ctx.submit().unwrap();
    ctx.wait(submission, Some(Duration::from_secs(30))).unwrap();
}

#[test]
fn level1_candidate_validates_and_publishes_with_bounded_scratch() {
    let Some(mut ctx) = gpu() else { return };
    let layout = Level1StorageLayout::try_new(2, 2, 1).unwrap();
    let codec = DeviceLevel1Codec::try_new(layout).unwrap();
    let first = buffer(
        &mut ctx,
        "spirula:train:buffer:codec-test-first",
        codec.row_bytes() as usize,
    );
    let second = buffer(
        &mut ctx,
        "spirula:train:buffer:codec-test-second",
        codec.row_bytes() as usize,
    );
    let short = buffer(&mut ctx, "spirula:train:buffer:codec-test-short", 4);
    let existing_gpu = ctx.resource_accounting().current_bytes;
    let mut state = DeviceLevel1State::new(&mut ctx, codec).unwrap();
    assert!(state.published().is_none());
    let retained_gpu = existing_gpu + state.retained_gpu_bytes();
    assert_eq!(ctx.resource_accounting().current_bytes, retained_gpu);
    let cancel = CancelToken::new();

    let before = ctx.work_counters().readback_bytes;
    let pending = state.stage(&mut ctx, &first, &cancel).unwrap();
    assert_eq!(
        ctx.resource_accounting().current_bytes - retained_gpu,
        DeviceLevel1State::candidate_scratch_bytes()
    );
    submit(&mut ctx);
    pending.verify(&mut ctx, &cancel).unwrap().publish();
    assert_eq!(ctx.work_counters().readback_bytes - before, 4);
    assert_eq!(ctx.resource_accounting().current_bytes, retained_gpu);
    let (published_rows, published_packed) = state.published().unwrap();
    assert_eq!(published_rows.id(), first.id());
    let first_packed = published_packed.id();

    assert!(state.stage(&mut ctx, &first, &cancel).is_err());
    assert!(state.stage(&mut ctx, &short, &cancel).is_err());
    ctx.abandon_unsubmitted_pending();
    assert_eq!(ctx.resource_accounting().current_bytes, retained_gpu);

    let pending = state.stage(&mut ctx, &second, &cancel).unwrap();
    assert!(pending.verify(&mut ctx, &cancel).is_err());
    ctx.abandon_unsubmitted_pending();
    assert_eq!(state.published().unwrap().1.id(), first_packed);

    let second_moment = word(layout, 1, 3, 0) as u64 * 4;
    ctx.upload_buffer(&second, second_moment, &(-1.0_f32).to_le_bytes())
        .unwrap();
    let pending = state.stage(&mut ctx, &second, &cancel).unwrap();
    submit(&mut ctx);
    let Err(error) = pending.verify(&mut ctx, &cancel) else {
        panic!("negative m2 passed GPU validation")
    };
    assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
    assert!(error.message().contains("row 1"));
    assert_eq!(state.published().unwrap().1.id(), first_packed);

    let sh_value = word(layout, 0, 0, 14) as u64 * 4;
    ctx.upload_buffer(
        &second,
        sh_value,
        &bytes([(-f32::MAX).to_bits(), f32::MAX.to_bits()]),
    )
    .unwrap();
    let pending = state.stage(&mut ctx, &second, &cancel).unwrap();
    submit(&mut ctx);
    let Err(error) = pending.verify(&mut ctx, &cancel) else {
        panic!("nonfinite decoded SH passed GPU validation")
    };
    assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
    assert_eq!(state.published().unwrap().1.id(), first_packed);

    ctx.upload_buffer(&second, sh_value, &bytes([0, 0]))
        .unwrap();
    let pending = state.stage(&mut ctx, &second, &cancel).unwrap();
    submit(&mut ctx);
    let cancelled = CancelToken::new();
    cancelled.request(CancelReason::User);
    assert!(pending.verify(&mut ctx, &cancelled).is_err());
    assert_eq!(state.published().unwrap().1.id(), first_packed);

    let pending = state.stage(&mut ctx, &second, &cancel).unwrap();
    submit(&mut ctx);
    pending.verify(&mut ctx, &cancel).unwrap().publish();
    let (published_rows, published_packed) = state.published().unwrap();
    assert_eq!(published_rows.id(), second.id());
    assert_ne!(published_packed.id(), first_packed);
    let pending = state.stage(&mut ctx, &first, &cancel).unwrap();
    submit(&mut ctx);
    pending.verify(&mut ctx, &cancel).unwrap().publish();
    assert_eq!(state.published().unwrap().1.id(), first_packed);
    assert_eq!(ctx.resource_accounting().current_bytes, retained_gpu);
}
