use spirula_core::{CancelReason, CancelToken, ErrorCode};
use spirula_io::{ColmapLoadConfig, NativeUniformSchedule, load_colmap_dataset};
fn dataset(case: &serde_json::Value) -> spirula_io::ParsedDataset {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/datasets/tiny-colmap");
    let mut ds = load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap();
    let frame = ds.frames[0].clone();
    ds.frames = case["widths"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let mut f = frame.clone();
            f.width = w.as_u64().unwrap() as u32;
            f.height = 8;
            f.image_id = i as i32;
            f
        })
        .collect();
    ds.split.train = case["train"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    ds
}
fn fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-uniform-schedule.json"
    ))
    .unwrap()
}
#[test]
fn real_data_manager_cpu_uniform_order_matches_every_epoch_and_group() {
    for case in fixture()["capture"]["cases"].as_array().unwrap() {
        let ds = dataset(case);
        let token = CancelToken::new();
        let (mut state, mut view) = NativeUniformSchedule::from_dataset(
            &ds,
            case["seed"].as_str().unwrap().parse().unwrap(),
            1 << 20,
            &token,
        )
        .unwrap();
        for (step, expected) in case["consumed"].as_array().unwrap().iter().enumerate() {
            if view.remaining() == 0 {
                (state, view) = state.prepare_next_epoch(1 << 20, &token).unwrap();
            }
            assert_eq!(view.epoch, step as u64 / ds.split.train.len() as u64);
            assert_eq!(
                view.advance(),
                Some(expected.as_u64().unwrap() as usize),
                "case={} step={step}",
                case["name"]
            );
        }
    }
}
#[test]
fn speculative_epoch_cancel_budget_and_rejected_shape_leave_rng_and_order_unchanged() {
    let f = fixture();
    let case = &f["capture"]["cases"][2];
    let ds = dataset(case);
    let token = CancelToken::new();
    let bound = NativeUniformSchedule::host_peak_bound(ds.split.train.len()).unwrap();
    assert_eq!(
        NativeUniformSchedule::from_dataset(&ds, 42, bound - 1, &token)
            .unwrap_err()
            .code(),
        ErrorCode::AllocationFailed
    );
    let (state, view) = NativeUniformSchedule::from_dataset(&ds, 42, bound, &token).unwrap();
    let draws = state.rng_draws();
    let original = view.clone();
    assert_eq!(
        state
            .prepare_next_epoch(bound - 1, &token)
            .unwrap_err()
            .code(),
        ErrorCode::AllocationFailed
    );
    let canceled = CancelToken::new();
    canceled.request(CancelReason::User);
    assert_eq!(
        state
            .prepare_next_epoch(bound, &canceled)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    assert_eq!(draws, state.rng_draws());
    assert_eq!(original, view);
    let (a, av) = state.prepare_next_epoch(bound, &token).unwrap();
    let (b, bv) = state.prepare_next_epoch(bound, &token).unwrap();
    assert_eq!(a, b);
    assert_eq!(av, bv);
    assert!(state.retained_host_bytes() + (view.frame_indices.capacity() * 8) as u64 <= bound);
    let mut bad = ds.clone();
    bad.split.train.push(bad.split.train[0]);
    assert_eq!(
        NativeUniformSchedule::from_dataset(&bad, 42, 1 << 20, &token)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    bad = ds.clone();
    bad.frames[0].dist_coeffs[0] = 0.1;
    assert_eq!(
        NativeUniformSchedule::from_dataset(&bad, 42, 1 << 20, &token)
            .unwrap_err()
            .code(),
        ErrorCode::UnimplementedOption
    );
    assert!(NativeUniformSchedule::from_dataset(&ds, 0, bound, &token).is_err());
}

#[test]
fn exact_original_batch_boundaries_include_shuffled_short_tail() {
    let f: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-batch-schedule.json"
    ))
    .unwrap();
    let mut tails_before_end = 0;
    for c in f["capture"]["cases"].as_array().unwrap() {
        let n = c["n"].as_u64().unwrap() as usize;
        let b = c["batch"].as_u64().unwrap() as usize;
        let case = serde_json::json!({"widths":vec![8;n],"train":(0..n).rev().collect::<Vec<_>>()});
        let ds = dataset(&case);
        let token = CancelToken::new();
        let bound = NativeUniformSchedule::host_peak_bound_for_batch(n, b).unwrap();
        assert!(
            NativeUniformSchedule::from_dataset_with_batch(&ds, 42, b, bound - 1, &token).is_err()
        );
        let (mut schedule, mut view) =
            NativeUniformSchedule::from_dataset_with_batch(&ds, 42, b, bound, &token).unwrap();
        for expected in c["steps"].as_array().unwrap() {
            if view.remaining() == 0 {
                (schedule, view) = schedule.prepare_next_epoch(bound, &token).unwrap();
            }
            let count = schedule.next_batch_count(view.cursor).unwrap();
            let expected: Vec<usize> = expected
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(
                count,
                expected.len(),
                "N{n}/B{b},epoch{},cursor{}",
                view.epoch,
                view.cursor
            );
            if count < b && count < view.remaining() {
                tails_before_end += 1;
            }
            if count > 1 {
                assert!(schedule.next_batch_count(view.cursor + 1).is_err());
            }
            let actual: Vec<_> = (0..count).map(|_| view.advance().unwrap()).collect();
            assert_eq!(actual, expected, "N{n}/B{b}");
        }
    }
    assert!(
        tails_before_end > 0,
        "short tails must exercise nonterminal positions"
    );
}
