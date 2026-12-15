//! Projection and stable radix comparison of the captured Truck step input.
use super::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use spirula_core::{CameraPose, ColorBasis, Mat3, OpenCvDistortion, PinholeCamera, Vec3};

fn number_array<const N: usize>(value: &Value) -> [f64; N] {
    std::array::from_fn(|index| value[index].as_f64().unwrap())
}

#[test]
fn truck_fixed_input_projection_and_sort() {
    let Some(path) = std::env::var_os("SPIRULA_C06_REPLAY_DIR") else {
        return;
    };
    let path = std::path::Path::new(&path);
    let frame: Value =
        serde_json::from_slice(&std::fs::read(path.join("truck-frame.json")).unwrap()).unwrap();
    let value = |name: &str| frame[name].as_u64().unwrap() as u32;
    let cancel = CancelToken::new();
    let [fx, fy, cx, cy] = number_array(&frame["intrinsics"]);
    let [k1, k2, p1, p2] = number_array(&frame["distortion"]);
    let camera = PinholeCamera::try_new(
        value("width"),
        value("height"),
        fx,
        fy,
        cx,
        cy,
        OpenCvDistortion::try_new(k1, k2, p1, p2).unwrap(),
        CameraPose::try_new(
            Mat3::from_row_slice(&number_array::<9>(&frame["rotation"])),
            Vec3::from(number_array::<3>(&frame["translation"])),
        )
        .unwrap(),
    )
    .unwrap();
    let count = value("count");
    let thresholds = crate::RenderThresholds {
        alpha_cutoff: frame["alpha_cutoff"].as_f64().unwrap(),
        early_out_transmittance: frame["early_out"].as_f64().unwrap(),
    };
    let basis = ColorBasis::try_new(value("sh_degree"), value("sb_lobes")).unwrap();
    let mut ctx = GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()).unwrap();
    let mut work = Vec::new();
    for name in ["truck-model.bin", "truck-alternate-model.bin"] {
        let model = std::fs::read(path.join(name)).unwrap();
        let digest = format!("{:x}", Sha256::digest(&model));
        if name == "truck-model.bin" {
            assert_eq!(frame["model_sha256"].as_str().unwrap(), digest);
        }
        eprintln!("fixed model {name} sha256={digest}");
        work.push(compare_projection(
            &mut ctx,
            &model,
            camera,
            thresholds,
            (count, basis, value("tile_size")),
            &cancel,
        ));
        ctx.with_training_buffer_reuse(1 << 30, |ctx| {
            let reserved = compare_projection(
                ctx,
                &model,
                camera,
                thresholds,
                (count, basis, value("tile_size")),
                &cancel,
            );
            assert_eq!(work.last().unwrap(), &reserved);
            Ok(())
        })
        .unwrap();
    }
    let (a_pairs, a_spans) = &work[0];
    let (b_pairs, b_spans) = &work[1];
    let index = |spans: &[[u32; 4]]| -> std::collections::BTreeMap<(u32, u32), [u32; 2]> {
        spans
            .iter()
            .map(|&[source, row, first, end]| ((source, row), [first, end]))
            .collect()
    };
    let a = index(a_spans);
    let b = index(b_spans);
    let keys: std::collections::BTreeSet<_> = a.keys().chain(b.keys()).collect();
    let changes: Vec<_> = keys
        .into_iter()
        .filter(|key| a.get(key) != b.get(key))
        .collect();
    eprintln!(
        "changing input model: pairs={a_pairs}->{b_pairs}, changed_intervals={}",
        changes.len()
    );
    for key in changes.iter().take(10) {
        eprintln!(
            "source={} row={} columns={:?}->{:?}",
            key.0,
            key.1,
            a.get(key),
            b.get(key)
        );
    }
}

fn compare_projection(
    ctx: &mut GpuContext,
    model: &[u8],
    camera: PinholeCamera,
    thresholds: crate::RenderThresholds,
    (count, basis, tile_size): (u32, ColorBasis, u32),
    cancel: &CancelToken,
) -> (u64, Vec<[u32; 4]>) {
    let storage = buffer(
        ctx,
        "truck-replay-input",
        model.len() as u64,
        BufferUsage::STORAGE_COPY,
    )
    .unwrap();
    ctx.upload_buffer(&storage, 0, model).unwrap();
    let submission = ctx.submit().unwrap();
    ctx.wait(submission, None).unwrap();
    let identity =
        crate::NativeModelIdentity::for_device_step(ctx.device_handle().unwrap(), &storage, 2);
    let rows =
        DeviceModelRows::adam_slot_split_color(&storage, count as usize, basis, identity).unwrap();
    let request = ResidentRenderFrame {
        device_radii: true,
        camera,
        count: count as usize,
        thresholds,
        source_digest: [0; 32],
        model_slot: (ctx.id(), ctx.generation(), storage.id()),
    };
    let tile = TileBuildOptions {
        tile_size,
        max_gpu_bytes: 4 << 30,
        ..Default::default()
    };
    let sort = crate::SortRasterOptions {
        max_gpu_bytes: 4 << 30,
        ..Default::default()
    };
    let mut results = Vec::new();
    for batched in [false, true] {
        let limits = batched.then_some(RecordedRasterLimits {
            append_consumers: true,
            forward_tests: sort.max_raster_tests,
            macro_backward_visits: None,
        });
        let output =
            GpuTileBuilder::build_device(ctx, &request, tile, rows, limits, cancel).unwrap();
        let sorted = crate::GpuSortRaster::encode_device(ctx, &output, sort, cancel).unwrap();
        let pairs = u64::from(output.pair_count);
        if batched && ctx.training_buffer_reuse_enabled() {
            let capacity = ctx
                .training_work_buffer_capacity(&output.intersections)
                .unwrap();
            assert!(capacity >= pairs * 8);
            assert_eq!(
                ctx.readback_buffer(&output.intersections, pairs * 8, 4)
                    .err()
                    .unwrap()
                    .code(),
                ErrorCode::ValueOutOfRange
            );
            eprintln!("checked pair bytes={} reserved={capacity}", pairs * 8);
        }
        let projection = ctx
            .readback_buffer(&output.records, 0, u64::from(count) * 68)
            .unwrap();
        let emission = ctx
            .readback_buffer(&output.intersections, 0, pairs * 8)
            .unwrap();
        let sorted = ctx.readback_buffer(&sorted, 32, pairs * 16).unwrap();
        let projected = wait_map(ctx, &projection).unwrap();
        let emitted = ctx.map_readback(&emission).unwrap();
        let sorted = ctx.map_readback(&sorted).unwrap();
        let mut oracle: Vec<_> = emitted
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
            .map(|(index, pair)| {
                let tile = u32::from_le_bytes(pair[..4].try_into().unwrap());
                let source = u32::from_le_bytes(pair[4..].try_into().unwrap());
                let offset = source as usize * 68 + 8;
                let depth = u32::from_le_bytes(projected[offset..offset + 4].try_into().unwrap());
                [tile, depth ^ 0x80000000, source, index as u32]
            })
            .collect();
        oracle.sort_by_key(|row| (row[0], row[1]));
        assert!(
            sorted
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .eq(oracle.iter().flatten().copied()),
            "sort must match stable tile and depth oracle"
        );
        let mut spans: Vec<[u32; 4]> = Vec::new();
        for pair in emitted.as_chunks::<8>().0 {
            let tile_id = u32::from_le_bytes(pair[..4].try_into().unwrap());
            let source = u32::from_le_bytes(pair[4..].try_into().unwrap());
            let row = tile_id / output.tiles_x;
            let column = tile_id % output.tiles_x;
            match spans.last_mut() {
                Some([last_source, last_row, _, end])
                    if *last_source == source && *last_row == row =>
                {
                    assert_eq!(*end, column);
                    *end += 1;
                }
                _ => spans.push([source, row, column, column + 1]),
            }
        }
        if batched {
            let rows = output.tiles_y;
            let narrow = output.tiles_x <= 255 && rows > 1;
            let stride = if narrow { rows.div_ceil(2) } else { rows };
            let ticket = ctx
                .readback_buffer(
                    &output.records,
                    u64::from(count) * 68,
                    u64::from(count) * u64::from(stride) * 4,
                )
                .unwrap();
            let stored = wait_map(ctx, &ticket).unwrap();
            let words = stored.as_chunks::<4>().0;
            let mut expected_spans = Vec::new();
            for (source, record) in projected.as_chunks::<68>().0.iter().enumerate() {
                let word = |index| u32::from_le_bytes(record.as_chunks::<4>().0[index]);
                if word(15) != 1 {
                    continue;
                }
                for row in word(11)..word(13) {
                    let base = source * stride as usize;
                    let (first, end) = if narrow {
                        let bytes = words[base + row as usize / 2];
                        let offset = 2 * (row as usize % 2);
                        (u32::from(bytes[offset]), u32::from(bytes[offset + 1]))
                    } else {
                        let packed = u32::from_le_bytes(words[base + row as usize]);
                        (packed & 0xffff, packed >> 16)
                    };
                    assert!(first <= end && end <= output.tiles_x);
                    if first < end {
                        expected_spans.push([source as u32, row, first, end]);
                    }
                }
            }
            assert_eq!(
                expected_spans, spans,
                "emission must consume the stored band intervals"
            );
        }
        let intervals: Vec<_> = spans
            .iter()
            .flatten()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        eprintln!(
            "{batched}: pairs={pairs} intervals={} projected={:x} intervals={:x} emitted={:x} stable_sorted={:x}",
            spans.len(),
            Sha256::digest(&projected),
            Sha256::digest(&intervals),
            Sha256::digest(&emitted),
            Sha256::digest(&sorted)
        );
        results.push((projected, spans, emitted, sorted));
    }
    let ((a, a_spans, a_emitted, a_sorted), (b, b_spans, b_emitted, b_sorted)) =
        (&results[0], &results[1]);
    let unequal_rows: Vec<_> = a
        .as_chunks::<68>()
        .0
        .iter()
        .zip(b.as_chunks::<68>().0)
        .enumerate()
        .filter(|(_, (left, right))| left != right)
        .collect();
    for (i, (left, right)) in unequal_rows.iter().take(5) {
        eprintln!("first projection difference source {i}: {left:?} -> {right:?}");
    }
    eprintln!("unequal projected rows: {}", unequal_rows.len());
    for (i, (left, right)) in a_spans
        .iter()
        .zip(b_spans)
        .enumerate()
        .filter(|(_, (left, right))| left != right)
        .take(3)
    {
        eprintln!("first interval difference {i}: {left:?} -> {right:?}");
    }
    assert!(unequal_rows.is_empty());
    assert!(a_spans == b_spans);
    assert!(a_emitted == b_emitted);
    assert!(a_sorted == b_sorted);
    let (_, spans, emitted, _) = results.remove(0);
    (emitted.len() as u64 / 8, spans)
}
