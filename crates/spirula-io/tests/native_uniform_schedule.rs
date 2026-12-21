use spirula_core::{CancelReason, CancelToken, ErrorCode};
use spirula_io::{
    BoundedSamplerTraceSink, ColmapLoadConfig, CompletionPolicy, NativeUniformSchedule,
    SamplerScheduleAdmit, SamplerState, SamplerTraceBoundary, load_colmap_dataset,
};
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

fn issue_and_commit(
    schedule: &NativeUniformSchedule,
    view: &mut SamplerState,
    trace: &mut SamplerTraceBoundary,
    sink: &mut BoundedSamplerTraceSink,
    cancel: &CancelToken,
) {
    let count = schedule.next_batch_count(view.cursor).unwrap();
    let ids = trace.issue_count(view, count, sink, cancel).unwrap();
    for id in ids {
        trace.complete(id, sink, cancel).unwrap();
        trace.consume(id, sink, cancel).unwrap();
    }
    trace.commit_success(view, sink, cancel).unwrap();
}

#[test]
fn uniform_snapshot_continues_identical_traces_across_two_epoch_rolls() {
    let ds = dataset(&serde_json::json!({
        "widths": [8, 8, 8, 8, 8, 8, 16, 16, 16, 16],
        "train": [9, 2, 7, 0, 5, 8, 3, 1, 4, 6],
    }));
    let cancel = CancelToken::new();
    let budget = 1 << 20;
    for batch in [1, 5] {
        let (mut schedule, mut view) =
            NativeUniformSchedule::from_dataset_with_batch(&ds, 42, batch, budget, &cancel)
                .unwrap();
        let mut trace = SamplerTraceBoundary::new(SamplerScheduleAdmit {
            completion: CompletionPolicy::IssueOrdered,
            train_batch_size: batch,
            divisor: 1,
            deficit_sampling: false,
            has_resolution_stages: false,
        })
        .unwrap();
        let mut sink = BoundedSamplerTraceSink::try_new(256, budget).unwrap();
        issue_and_commit(&schedule, &mut view, &mut trace, &mut sink, &cancel);
        let bound = schedule.snapshot_host_bytes();
        let canceled = CancelToken::new();
        canceled.request(CancelReason::User);
        for (allowance, token, expected) in [
            (bound - 1, &cancel, ErrorCode::AllocationFailed),
            (bound, &canceled, ErrorCode::Canceled),
        ] {
            assert_eq!(
                schedule
                    .snapshot(&view, &trace, allowance, token)
                    .unwrap_err()
                    .code(),
                expected
            );
        }
        let count = schedule.next_batch_count(view.cursor).unwrap();
        let issued = trace.issue_count(&view, count, &mut sink, &cancel).unwrap();
        trace.complete(issued[0], &mut sink, &cancel).unwrap();
        trace.consume(issued[0], &mut sink, &cancel).unwrap();
        assert_eq!(
            schedule
                .snapshot(&view, &trace, bound, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidState
        );
        trace.abort("retry", &mut sink).unwrap();

        let (mut restored, mut restored_view, mut restored_trace) = schedule
            .snapshot(&view, &trace, bound, &cancel)
            .unwrap()
            .restore();
        let prefix_len = sink.len();
        let mut suffix = BoundedSamplerTraceSink::try_new(256, budget).unwrap();
        while view.epoch < 2 || view.remaining() > 0 {
            if view.remaining() == 0 {
                (restored, restored_view, restored_trace) = restored
                    .snapshot(
                        &restored_view,
                        &restored_trace,
                        restored.snapshot_host_bytes(),
                        &cancel,
                    )
                    .unwrap()
                    .restore();
                assert_eq!(restored, schedule);
                assert_eq!(restored_view, view);
                (schedule, view) = schedule.prepare_next_epoch(budget, &cancel).unwrap();
                (restored, restored_view) = restored.prepare_next_epoch(budget, &cancel).unwrap();
                assert_eq!(schedule, restored);
            }
            issue_and_commit(&schedule, &mut view, &mut trace, &mut sink, &cancel);
            issue_and_commit(
                &restored,
                &mut restored_view,
                &mut restored_trace,
                &mut suffix,
                &cancel,
            );
            assert_eq!(view, restored_view);
        }
        assert_eq!(sink.dropped(), 0);
        assert_eq!(suffix.dropped(), 0);
        assert!(sink.events().skip(prefix_len).eq(suffix.events()));
    }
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
    let (_, clock_view) = NativeUniformSchedule::from_dataset(&ds, 0, bound, &token).unwrap();
    assert_ne!(clock_view.seed, 0);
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

#[test]
fn actual_heterogeneous_data_manager_subbatch_order_matches_all_epochs() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-heterogeneous-schedule.json"
    ))
    .unwrap();
    let mut mixed = 0;
    for (case, c) in fixture["capture"]["cases"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let ds = dataset(c);
        let b = c["batch"].as_u64().unwrap() as usize;
        let seed = c["seed"].as_str().unwrap().parse().unwrap();
        let token = CancelToken::new();
        let bound =
            NativeUniformSchedule::host_peak_bound_for_batch(ds.split.train.len(), b).unwrap();
        assert_eq!(
            NativeUniformSchedule::from_dataset_with_batch(&ds, seed, b, bound - 1, &token)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
        let (mut schedule, mut view) =
            NativeUniformSchedule::from_dataset_with_batch(&ds, seed, b, bound, &token).unwrap();
        for (epoch, steps) in c["epochs"].as_array().unwrap().iter().enumerate() {
            if epoch > 0 {
                let draws = schedule.rng_draws();
                let before = view.clone();
                let a = schedule.prepare_next_epoch(bound, &token).unwrap();
                let b = schedule.prepare_next_epoch(bound, &token).unwrap();
                assert_eq!(a, b);
                assert_eq!(schedule.rng_draws(), draws);
                assert_eq!(view, before);
                (schedule, view) = a;
            }
            for step in steps.as_array().unwrap() {
                let subs = step.as_array().unwrap();
                if subs.len() > 1 {
                    mixed += 1;
                }
                let expected: Vec<_> = subs
                    .iter()
                    .flat_map(|s| {
                        s.as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_u64().unwrap() as usize)
                    })
                    .collect();
                assert_eq!(
                    schedule.next_batch_count(view.cursor).unwrap(),
                    expected.len(),
                    "case{case},epoch{epoch}"
                );
                let actual: Vec<_> = (0..expected.len())
                    .map(|_| view.advance().unwrap())
                    .collect();
                assert_eq!(actual, expected, "case{case},epoch{epoch}");
            }
            assert_eq!(view.remaining(), 0);
            assert!(
                schedule.retained_host_bytes() + (view.frame_indices.capacity() * 8) as u64
                    <= bound
            );
        }
    }
    assert!(mixed > 100, "must consume mixed-group steps: {mixed}");
}

#[test]
fn heterogeneous_capture_binds_observer_and_build_sources() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-heterogeneous-schedule.json"
    ))
    .unwrap();
    for (field, bytes) in [
        (
            "observer_sha256",
            include_bytes!("../../../tools/native-heterogeneous-schedule-golden/schedule.cpp")
                .as_slice(),
        ),
        (
            "build_script_sha256",
            include_bytes!("../../../tools/native-heterogeneous-schedule-golden/build.py")
                .as_slice(),
        ),
        (
            "included_observer_sha256",
            include_bytes!("../../../tools/native-batch-golden/schedule.cpp").as_slice(),
        ),
    ] {
        assert_eq!(
            fixture["provenance"][field].as_str().unwrap(),
            spirula_io::sha256_hex(bytes)
        );
    }
    assert_eq!(
        fixture["provenance"]["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
}

#[test]
fn heterogeneous_metadata_pressure_preserves_membership_and_speculative_cancel() {
    let n = 20000;
    let case = serde_json::json!({"widths":(0..n).map(|i|8+i%129).collect::<Vec<_>>(),"train":(0..n).rev().collect::<Vec<_>>()});
    let ds = dataset(&case);
    let cancel = CancelToken::new();
    let bound = NativeUniformSchedule::host_peak_bound_for_batch(n, 64).unwrap();
    let start = std::time::Instant::now();
    let (schedule, view) =
        NativeUniformSchedule::from_dataset_with_batch(&ds, 42, 64, bound, &cancel).unwrap();
    let cold = start.elapsed();
    let before = schedule.rng_draws();
    let cancelled = CancelToken::new();
    cancelled.request(CancelReason::User);
    assert_eq!(
        schedule
            .prepare_next_epoch(bound, &cancelled)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    assert_eq!(
        schedule
            .prepare_next_epoch(bound - 1, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::AllocationFailed
    );
    assert_eq!(schedule.rng_draws(), before);
    let start = std::time::Instant::now();
    let (next, next_view) = schedule.prepare_next_epoch(bound, &cancel).unwrap();
    let warm = start.elapsed();
    for v in [&view, &next_view] {
        let mut ids = v.frame_indices.clone();
        ids.sort_unstable();
        assert_eq!(ids, (0..n).collect::<Vec<_>>());
    }
    let retained = schedule.retained_host_bytes()
        + next.retained_host_bytes()
        + ((view.frame_indices.capacity() + next_view.frame_indices.capacity()) * 8) as u64;
    assert!(retained <= bound);
    eprintln!(
        "heterogeneous N={n}/129groups/B64: bound={bound}, retained={retained}, cold={cold:?}, next={warm:?}"
    );
}
