//! Apple arm64 CPU capture of pinned DataManager `9a24f099`, B1, divisor 1,
//! seed 42, default deficit power/ratio. Stats are supplied at steps 4 and 13.

use spirula_core::{CancelReason, CancelToken, ErrorCode};
use spirula_io::{
    BoundedSamplerTraceSink, ColmapLoadConfig, CompletionPolicy, DeficitSamplingConfig,
    DeficitViewStat, NativeDeficitSchedule, NativeUniformSchedule, ParsedDataset,
    SamplerScheduleAdmit, SamplerTraceEvent, load_colmap_dataset,
};

const BUDGET: u64 = 1 << 20;
const REFERENCE: [usize; 51] = [
    2, 3, 6, 7, 5, 1, 9, 8, 4, 0, 6, 9, 3, 8, 7, 5, 8, 0, 0, 2, 3, 1, 7, 4, 1, 8, 5, 6, 2, 3, 3, 9,
    4, 2, 6, 5, 6, 7, 3, 1, 1, 9, 4, 0, 3, 1, 6, 1, 8, 6, 9,
];
const EPOCH_STARTS: [usize; 5] = [0, 10, 21, 32, 42];

fn dataset() -> ParsedDataset {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/datasets/tiny-colmap");
    let mut dataset = load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap();
    let frame = dataset.frames[0].clone();
    dataset.frames = [8, 8, 8, 8, 8, 8, 16, 16, 16, 16, 8, 16]
        .into_iter()
        .enumerate()
        .map(|(index, width)| {
            let mut frame = frame.clone();
            frame.width = width;
            frame.height = 8;
            frame.image_id = index as i32;
            frame
        })
        .collect();
    dataset.split.train = vec![9, 2, 7, 0, 5, 8, 3, 1, 4, 6];
    dataset.split.eval = vec![10, 11];
    dataset
}

fn published_stats() -> [[DeficitViewStat; 12]; 2] {
    let sums = [
        [2., 128., 0., 8., 0., 256., 0., 0., 36., 150., 52., 410.],
        [48., 4., 0., 8., 0., 400., 2., 0., 36., 20., 150., 128.],
    ];
    let counts = [
        [2, 2, 0, 2, 0, 4, 0, 0, 4, 3, 2, 5],
        [2, 2, 0, 2, 0, 4, 2, 0, 4, 4, 2, 8],
    ];
    std::array::from_fn(|table| {
        std::array::from_fn(|row| DeficitViewStat {
            sum: sums[table][row],
            count: counts[table][row],
        })
    })
}

fn commit_one(
    schedule: &mut NativeDeficitSchedule,
    sink: &mut BoundedSamplerTraceSink,
    cancel: &CancelToken,
) -> usize {
    let id = schedule.issue(sink, cancel).unwrap();
    schedule.complete(id, sink, cancel).unwrap();
    schedule.consume(id, sink, cancel).unwrap();
    schedule.commit_success(sink, cancel).unwrap();
    id
}

#[test]
fn pinned_cpu_order_and_idle_snapshot_match_through_weighted_epochs() {
    let cancel = CancelToken::new();
    let mut schedule =
        NativeDeficitSchedule::from_dataset(&dataset(), 42, Default::default(), BUDGET, &cancel)
            .unwrap();
    let mut sink = BoundedSamplerTraceSink::try_new(256, BUDGET).unwrap();
    let mut suffix = BoundedSamplerTraceSink::try_new(256, BUDGET).unwrap();
    let stats = published_stats();
    let snapshot_at = 14;
    let mut restored = None;
    for (step, expected) in REFERENCE.into_iter().enumerate() {
        if step == 4 || step == 13 {
            let table = &stats[usize::from(step == 13)];
            schedule.set_view_stats(table, &cancel).unwrap();
        }
        if step == snapshot_at {
            let bound = schedule.snapshot_host_bytes();
            assert_eq!(
                schedule.snapshot(bound - 1, &cancel).unwrap_err().code(),
                ErrorCode::AllocationFailed
            );
            restored = Some(schedule.snapshot(bound, &cancel).unwrap());
        }
        assert_eq!(commit_one(&mut schedule, &mut sink, &cancel), expected);
        if let Some(restored) = &mut restored {
            assert_eq!(commit_one(restored, &mut suffix, &cancel), expected);
            assert_eq!(restored.committed_view(), schedule.committed_view());
            assert_eq!(restored.rng_draws(), schedule.rng_draws());
        }
    }
    assert_eq!(schedule.committed_step(), REFERENCE.len() as u64);
    assert_eq!(sink.dropped(), 0);
    assert_eq!(suffix.dropped(), 0);
    assert!(sink.events().skip(4 * snapshot_at).eq(suffix.events()));
    let starts: Vec<_> = sink
        .events()
        .filter_map(|event| match event {
            SamplerTraceEvent::Issued {
                logical_step,
                cursor_before: 0,
                ..
            } => Some(*logical_step as usize),
            _ => None,
        })
        .collect();
    assert_eq!(starts, EPOCH_STARTS);
}

#[test]
fn no_known_stats_preserve_uniform_frame_and_rng_order() {
    let cancel = CancelToken::new();
    let dataset = dataset();
    let (mut uniform, mut view) =
        NativeUniformSchedule::from_dataset(&dataset, 42, BUDGET, &cancel).unwrap();
    let mut deficit =
        NativeDeficitSchedule::from_dataset(&dataset, 42, Default::default(), BUDGET, &cancel)
            .unwrap();
    let mut sink = BoundedSamplerTraceSink::try_new(16, BUDGET).unwrap();
    for _ in 0..4 {
        assert_eq!(&view, deficit.committed_view());
        assert_eq!(uniform.rng_draws(), deficit.rng_draws());
        while let Some(expected) = view.advance() {
            assert_eq!(commit_one(&mut deficit, &mut sink, &cancel), expected);
        }
        (uniform, view) = uniform.prepare_next_epoch(BUDGET, &cancel).unwrap();
        assert_eq!(deficit.committed_view().remaining(), 0);
        let expected = view.advance().unwrap();
        assert_eq!(commit_one(&mut deficit, &mut sink, &cancel), expected);
    }
}

#[test]
fn weighted_rollover_retries_without_advancing_committed_state() {
    let cancel = CancelToken::new();
    let canceled = CancelToken::new();
    canceled.request(CancelReason::User);
    let dataset = dataset();
    let bound =
        NativeDeficitSchedule::host_peak_bound(dataset.split.train.len(), dataset.frames.len())
            .unwrap();
    let mut schedule =
        NativeDeficitSchedule::from_dataset(&dataset, 42, Default::default(), bound, &cancel)
            .unwrap();
    let mut sink = BoundedSamplerTraceSink::try_new(128, BUDGET).unwrap();
    for &expected in &REFERENCE[..10] {
        assert_eq!(commit_one(&mut schedule, &mut sink, &cancel), expected);
    }
    let stats = published_stats();
    schedule.set_view_stats(&stats[0], &cancel).unwrap();
    let mut invalid = stats[1];
    invalid[11].sum = f32::NAN;
    assert_eq!(
        schedule
            .set_view_stats(&invalid, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    assert_eq!(
        schedule
            .set_view_stats(&stats[1], &canceled)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    let before = schedule.committed_view().clone();
    let draws = schedule.rng_draws();
    let mut short_sink = BoundedSamplerTraceSink::try_new(
        1,
        BoundedSamplerTraceSink::empty_storage_bound_bytes(1).unwrap(),
    )
    .unwrap();
    assert_eq!(
        schedule.issue(&mut short_sink, &cancel).unwrap_err().code(),
        ErrorCode::AllocationFailed
    );
    assert_eq!(
        schedule.issue(&mut sink, &canceled).unwrap_err().code(),
        ErrorCode::Canceled
    );
    let id = schedule.issue(&mut sink, &cancel).unwrap();
    assert_eq!(id, REFERENCE[10]);
    assert_eq!(
        schedule
            .set_view_stats(&stats[1], &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidState
    );
    assert_eq!(
        schedule.snapshot(BUDGET, &cancel).unwrap_err().code(),
        ErrorCode::InvalidState
    );
    schedule.complete(id, &mut sink, &cancel).unwrap();
    schedule.consume(id, &mut sink, &cancel).unwrap();
    assert_eq!(
        schedule
            .commit_success(&mut sink, &canceled)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    let before_admit = sink.len();
    schedule.admit_commit_success(&mut sink, &cancel).unwrap();
    assert_eq!(sink.len(), before_admit + 1);
    assert_eq!(schedule.committed_view(), &before);
    assert_eq!(schedule.rng_draws(), draws);
    schedule.retract_commit_admit(&mut sink).unwrap();
    assert_eq!(sink.len(), before_admit);
    schedule.abort("retry", &mut sink).unwrap();
    assert_eq!(schedule.committed_view(), &before);
    assert_eq!(schedule.rng_draws(), draws);
    assert_eq!(schedule.committed_step(), 10);
    assert_eq!(commit_one(&mut schedule, &mut sink, &cancel), id);
    assert_eq!(schedule.committed_view().epoch, 1);
    assert_eq!(schedule.committed_view().frame_indices.len(), 11);
    assert_eq!(schedule.committed_view().cursor, 1);
}

#[test]
fn profile_keeps_production_admission_closed_and_checks_sampler_budget() {
    let cancel = CancelToken::new();
    let dataset = dataset();
    let config = DeficitSamplingConfig::default();
    let bound = NativeDeficitSchedule::host_peak_bound(10, 12).unwrap();
    for (seed, budget, code) in [
        (42, bound - 1, ErrorCode::AllocationFailed),
        (0, bound, ErrorCode::UnimplementedOption),
    ] {
        assert_eq!(
            NativeDeficitSchedule::from_dataset(&dataset, seed, config, budget, &cancel)
                .unwrap_err()
                .code(),
            code
        );
    }
    let admit = SamplerScheduleAdmit {
        completion: CompletionPolicy::IssueOrdered,
        train_batch_size: 1,
        divisor: 1,
        deficit_sampling: true,
        has_resolution_stages: false,
    };
    assert_eq!(
        admit.validate().unwrap_err().code(),
        ErrorCode::UnimplementedOption
    );
}
