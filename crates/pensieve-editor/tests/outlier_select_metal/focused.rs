use super::*;
use pensieve_application::editing::EditError;
use pensieve_editor::{EditCommandError, EditCommandHistory, EditCommandTarget, OutlierSelection};
use pensieve_engine::editing::Optimized;

type Failure = Box<dyn std::error::Error + Send + Sync>;

fn reject_unchanged(
    label: &str,
    gpu: &Gpu,
    set: &mut SelectionSet,
    attempt: impl FnOnce(&mut SelectionSet) -> Result<(), Failure>,
) -> Failure {
    let words = set.read_words(gpu, NODE_A).unwrap();
    let (frame, ids) = set.published(NODE_A).unwrap();
    let (frame, ids) = (frame.clone(), ids.clone());
    let previous = set.outlier_selection(NODE_A).unwrap().clone();
    assert!(!ids.is_empty() && !previous.stats().is_empty());
    let calls = gpu.ledger().snapshot().create_calls;
    let result = attempt(set);
    let delta = gpu.ledger().snapshot().create_calls - calls;
    let after = set.read_words(gpu, NODE_A).unwrap();
    let stats = set.outlier_stats(NODE_A).unwrap();
    let word_diff = differences(&words, &after);
    let stat_diff = differences(previous.stats(), stats);
    eprintln!(
        "reject={label} result={result:?} bound_session={} version={:?} instance={NODE_A:?} delta_creates={delta} words={words:?} word_diff={word_diff} stats={} stat_diff={stat_diff}",
        frame.snapshot.session_id,
        frame.snapshot.point_version,
        stats.len()
    );
    assert_eq!((delta, word_diff, stat_diff), (0, 0, 0));
    assert_eq!(set.published(NODE_A), Some((&frame, &ids)));
    assert_eq!(set.outlier_selection(NODE_A), Some(&previous));
    result.unwrap_err()
}

fn differences<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn replay_query(selection: &OutlierSelection) -> OutlierQuery {
    let record = selection.replay();
    OutlierQuery::new(
        f32::from_bits(record.radius_bits),
        f32::from_bits(record.min_neighbors_bits),
    )
}

fn check_release(gpu: &Gpu) {
    gpu.handles().wait(None).unwrap();
    let gpu_state = gpu.ledger().snapshot();
    let cpu = gpu.asset_store().cpu_ledger().snapshot();
    eprintln!(
        "released active={} reserved={} host_active={} host_reserved={}",
        gpu_state.active, gpu_state.reserved, cpu.active, cpu.reserved
    );
    assert_eq!(
        (
            gpu_state.active,
            gpu_state.reserved,
            cpu.active,
            cpu.reserved
        ),
        (0, 0, 0, 0)
    );
}

#[test]
fn published_outlier_replay_rejects_released_and_replaced_hosts() {
    let gpu = gpu();
    let store = gpu.asset_store();
    let model = model_at(&[0., 0.25, 0.5, 4.]);
    let publish = || {
        let mut upload = store.begin(ASSET, 4, 1, 4).unwrap();
        upload.write(&model, || {}).unwrap();
        upload.finish_at(7).unwrap().publish().unwrap();
        store.get(ASSET).unwrap()
    };
    let mut run = Run::published(publish()).unwrap();
    let (lease, frame) = lock(&mut run);
    let source = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let mut set = SelectionSet::default();
    set.sync(&gpu, &source).unwrap();
    let first = set
        .apply_outlier_select(&gpu, &source, OutlierQuery::new(1., 2.), Operation::Replace)
        .unwrap();
    assert_eq!(first.words(), [8]);
    assert_eq!(gpu.read_asset_bytes(ASSET).unwrap(), packed_bytes(&model));
    gpu.handles().wait(None).unwrap();
    gpu.release_asset(ASSET).unwrap();
    assert!(store.get(ASSET).is_none());
    assert!(matches!(
        gpu.asset_status(ASSET),
        Err(pensieve_gpu::AssetError::Missing(ASSET))
    ));
    run.validate_result(lease, &frame).unwrap();
    eprintln!("release_asset missing=true lease={lease:?} old_host_still_locked=true");
    for (label, query) in [
        ("released-replay", replay_query(&first)),
        ("released-empty", OutlierQuery::new(1., 0.)),
    ] {
        let error = reject_unchanged(label, &gpu, &mut set, |set| {
            set.apply_outlier_select(&gpu, &source, query, Operation::Replace)
                .map(drop)
        });
        assert_eq!(
            error.downcast_ref::<EditError>(),
            Some(&EditError::StaleFrame)
        );
    }
    let replacement = publish();
    assert_eq!(replacement.points().version(), source.input().version);
    assert!(!std::ptr::eq(replacement.points(), source.input().points));
    let error = reject_unchanged("republished-same-version", &gpu, &mut set, |set| {
        set.apply_outlier_select(&gpu, &source, replay_query(&first), Operation::Replace)
            .map(drop)
    });
    assert_eq!(
        error.downcast_ref::<EditError>(),
        Some(&EditError::SnapshotChanged)
    );
    drop((source, set, replacement));
    run.release(lease).unwrap();
    drop(run);
    gpu.release_asset(ASSET).unwrap();
    check_release(&gpu);
}

#[test]
fn outlier_rejects_threshold_above_u32_without_saturation() {
    let gpu = gpu();
    let mut run = run_at(&[0., 0.25, 0.5, 4.], None);
    let (lease, frame) = lock(&mut run);
    let source = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let mut set = SelectionSet::default();
    set.sync(&gpu, &source).unwrap();
    set.apply_outlier_select(&gpu, &source, OutlierQuery::new(1., 2.), Operation::Replace)
        .unwrap();
    let error = reject_unchanged("threshold-4294967296", &gpu, &mut set, |set| {
        set.apply_outlier_select(
            &gpu,
            &source,
            OutlierQuery::new(1., 4_294_967_296.),
            Operation::Replace,
        )
        .map(drop)
    });
    assert_eq!(
        error.downcast_ref::<pensieve_editor::OutlierError>(),
        Some(&pensieve_editor::OutlierError::InvalidMinNeighbors)
    );
    drop((source, set));
    run.release(lease).unwrap();
    check_release(&gpu);
}

#[test]
fn outlier_binding_checks_session_document_refresh_and_data_only_change() {
    let gpu = gpu();
    let xs = [0., 0.25, 0.5, 4.];
    let mut run = run_at(&xs, None);
    let (lease, frame) = lock(&mut run);
    let target = EditCommandTarget {
        document_id: 7,
        asset: ASSET,
        instance: NODE_A,
    };
    let mut history = EditCommandHistory::bind(&run, lease, &frame, &gpu, target).unwrap();
    let mut set = history.selection().clone();
    let source = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let scene = evaluate(source.input().points, []);
    let first = set
        .apply_outlier_select(&gpu, &source, OutlierQuery::new(1., 2.), Operation::Replace)
        .unwrap();
    assert_eq!(first.words(), [8]);
    let replay = replay_query(&first);
    let empty = OutlierQuery::new(1., 0.);
    // Only the command layer takes a document ID. Validate the target
    // before dispatching to the instance selection bound to that document.
    let wrong = EditCommandTarget {
        document_id: 9,
        ..target
    };
    eprintln!("document bound={target:?} requested={wrong:?} lease={lease:?}");
    let error = reject_unchanged("wrong-document", &gpu, &mut set, |set| {
        history.begin_transaction(&run, lease, &frame, wrong, 1)?;
        set.apply_outlier_select(&gpu, &source, empty, Operation::Replace)
            .map(drop)
    });
    assert!(matches!(
        error.downcast_ref::<EditCommandError>(),
        Some(EditCommandError::WrongTarget)
    ));
    assert_eq!(history.transaction_group(), None);
    history
        .begin_transaction(&run, lease, &frame, target, 1)
        .unwrap();
    assert_eq!(
        set.apply_outlier_select(&gpu, &source, replay, Operation::Replace)
            .unwrap(),
        first
    );
    history
        .end_transaction(&run, lease, &frame, target)
        .unwrap();
    drop((history, source));

    let mut other = run_at(&xs, None);
    let (other_lease, other_frame) = lock(&mut other);
    let mut expected = frame.snapshot.clone();
    assert_ne!(expected.session_id, other_frame.snapshot.session_id);
    expected.session_id = other_frame.snapshot.session_id;
    assert_eq!(expected, other_frame.snapshot);
    let foreign = other
        .pick_instance(other_lease, &other_frame, NODE_A)
        .unwrap();
    eprintln!(
        "foreign old={lease:?} new={other_lease:?} version={:?} same_except_session=true",
        foreign.input().version
    );
    for (label, q) in [("foreign-session", replay), ("foreign-empty", empty)] {
        let err = reject_unchanged(label, &gpu, &mut set, |set| {
            set.apply_outlier_select(&gpu, &foreign, q, Operation::Replace)
                .map(drop)
        });
        assert_eq!(
            err.downcast_ref::<EditError>(),
            Some(&EditError::StaleFrame)
        );
    }
    drop(foreign);
    other.release(other_lease).unwrap();

    let refreshed = run.preview().unwrap();
    assert_eq!(frame.snapshot, refreshed.snapshot);
    assert_ne!(frame, refreshed);
    let current = run.pick_instance(lease, &refreshed, NODE_A).unwrap();
    set.sync(&gpu, &current).unwrap();
    assert_eq!(
        set.apply_outlier_select(&gpu, &current, replay, Operation::Replace)
            .unwrap(),
        first
    );
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), first.words());
    eprintln!(
        "refresh same_snapshot=true new_frame=true lease={lease:?} words={:?} stats={:?}",
        first.words(),
        first.stats()
    );
    drop(current);
    run.release(lease).unwrap();

    run.request_training().unwrap();
    let work = run.dispatch_boundary().unwrap();
    run.prepare_step(&work, |_, _, rows| {
        Ok(Optimized {
            parameters: model_at(&[0., 0.25, 0.5, 0.75]),
            rows: rows.rows.clone(),
            refinement: None,
        })
    })
    .unwrap();
    run.finish_step(&work).unwrap();
    let (new_lease, next) = lock(&mut run);
    let new_source = run.pick_instance(new_lease, &next, NODE_A).unwrap();
    let old = frame.snapshot.point_version;
    let new = next.snapshot.point_version;
    assert_eq!((old.asset, old.topology), (new.asset, new.topology));
    assert!(new.data > old.data);
    assert_eq!(frame.snapshot.session_id, next.snapshot.session_id);
    assert_eq!(frame.snapshot.id_digest, next.snapshot.id_digest);
    assert_ne!(
        frame.snapshot.parameter_digest,
        next.snapshot.parameter_digest
    );
    eprintln!(
        "data-only old={old:?} new={new:?} ids_unchanged=true parameters_changed=true valid_lease={new_lease:?}"
    );
    for (label, q) in [("data-only-replay", replay), ("data-only-empty", empty)] {
        let err = reject_unchanged(label, &gpu, &mut set, |set| {
            set.apply_outlier_select(&gpu, &new_source, q, Operation::Replace)
                .map(drop)
        });
        assert_eq!(
            err.downcast_ref::<EditError>(),
            Some(&EditError::StaleFrame)
        );
    }
    let err = reject_unchanged("data-only-old-evaluation", &gpu, &mut set, |set| {
        let stale = run
            .pick_instance(new_lease, &next, NODE_A)?
            .with_evaluated(scene)?;
        set.apply_outlier_select(&gpu, &stale, replay, Operation::Replace)
            .map(drop)
    });
    assert_eq!(
        err.downcast_ref::<EditError>(),
        Some(&EditError::StaleFrame)
    );
    set.sync(&gpu, &new_source).unwrap();
    let retry = set
        .apply_outlier_select(&gpu, &new_source, replay, Operation::Replace)
        .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), [0]);
    assert_eq!(retry.count(), 0);
    assert_eq!(retry.stats().len(), 4);
    assert!(retry.stats().iter().all(|s| s.neighbor_count == 3));
    eprintln!(
        "retry synced=true words={:?} stats={:?}",
        retry.words(),
        retry.stats()
    );
    drop((new_source, set));
    run.release(new_lease).unwrap();
    check_release(&gpu);
}

#[test]
fn two_clusters_match_independent_pairs_and_parameter_replay() {
    // IDs 1..5 straddle zero, 3 and 4 coincide. IDs 6..8 form a
    // second cluster. IDs 11/12 and 15/16 probe both signs of saturation.
    let xs = [
        -1.,
        -0.5,
        0.,
        0.,
        0.25,
        10.,
        10.5,
        11.,
        15.,
        21.,
        -8.,
        -8.,
        32.,
        33_f32.next_up(),
        8.,
        8.,
    ];
    let gpu = gpu();
    let mut run = run_at(&xs, None);
    let (lease, frame) = lock(&mut run);
    let source = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let ids = ids_for(&source);
    let mut set = SelectionSet::default();
    set.sync(&gpu, &source).unwrap();
    let mut compare = |label: &str, q: OutlierQuery| {
        let actual = set
            .apply_outlier_select(&gpu, &source, q, Operation::Replace)
            .unwrap();
        let mut stats = Vec::new();
        let mut hits = std::collections::BTreeSet::new();
        let mut word = 0u32;
        let mut bins = [0; 3];
        for (i, &x) in xs.iter().enumerate() {
            let count = xs
                .iter()
                .enumerate()
                .filter(|&(j, &y)| {
                    ids[i] != ids[j] && (f64::from(x) - f64::from(y)).abs() <= f64::from(q.radius)
                })
                .count() as u32;
            stats.push(NeighborhoodStat {
                id: ids[i],
                neighbor_count: count,
            });
            match count.cmp(&(q.min_neighbors as u32)) {
                std::cmp::Ordering::Less => {
                    bins[0] += 1;
                    hits.insert(ids[i]);
                    word |= 1 << i;
                }
                std::cmp::Ordering::Equal => bins[1] += 1,
                std::cmp::Ordering::Greater => bins[2] += 1,
            }
        }
        stats.sort_by_key(|s| s.id);
        let gpu_words = set.read_words(&gpu, NODE_A).unwrap();
        let selected = set.selected(&source).unwrap();
        let stat_diff = differences(actual.stats(), &stats);
        let hit_diff = hits.symmetric_difference(selected).count();
        let gpu_diff = (gpu_words[0] ^ word).count_ones();
        eprintln!(
            "pairs={label} rows={} visible={} radius={:e} min_neighbors={} below_equal_above={bins:?} stats={:?} hits={selected:?} gpu={gpu_words:?} stat_diff={stat_diff} hit_diff={hit_diff} gpu_bit_diff={gpu_diff}",
            xs.len(),
            xs.len(),
            q.radius,
            q.min_neighbors,
            actual.stats()
        );
        assert_eq!((stat_diff, hit_diff, gpu_diff), (0, 0, 0));
        assert_eq!(gpu_words, [word]);
        assert_eq!(actual.words(), [word]);
        assert_eq!(actual.count() as usize, hits.len());
        assert_eq!(set.outlier_selection(NODE_A), Some(&actual));
        assert_eq!(replay_query(&actual), q);
        actual
    };
    let q = OutlierQuery::new(1., 2.);
    let first = compare("base", q);
    assert_eq!(
        first
            .stats()
            .iter()
            .map(|s| s.neighbor_count)
            .collect::<Vec<_>>(),
        [3, 4, 4, 4, 3, 2, 2, 2, 0, 0, 1, 1, 0, 0, 1, 1]
    );
    let radius = compare("radius-only", OutlierQuery::new(0.5, 2.));
    assert_ne!(radius.words(), first.words());
    assert_eq!(compare("restore-radius", q), first);
    let threshold = compare("threshold-only", OutlierQuery::new(1., 3.));
    assert_ne!(threshold.words(), first.words());
    assert_eq!(threshold.stats(), first.stats());
    assert_eq!(compare("restore-threshold", q), first);
    // ±8 and 10 divided by the minimum positive subnormal exceed i64.
    let tiny = compare("saturated-cells", OutlierQuery::new(f32::from_bits(1), 2.));
    assert_eq!(
        tiny.stats()
            .iter()
            .map(|s| s.neighbor_count)
            .collect::<Vec<_>>(),
        [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]
    );
    assert_eq!(compare("replay", replay_query(&first)), first);
    drop((set, source));
    run.release(lease).unwrap();
    check_release(&gpu);
}

#[test]
fn rounded_radius_matches_f64_pairs_under_reflection() {
    let gpu = gpu();
    let tiny = f32::from_bits(1);
    let cases = [
        ("unit-x", [-5.551115e-17, 0., 0.], [1., 0., 0.], 1., true),
        (
            "large-x",
            [-4.768372e-7, 0., 0.],
            [1e10, 0., 0.],
            1e10,
            true,
        ),
        ("subnormal-y", [0., -tiny, 0.], [0., 1., 0.], 1., true),
        ("three-d-z", [-1e-20; 3], [0., 0., 1.], 1., true),
        ("min-radius", [0.; 3], [tiny, 0., 0.], tiny, true),
        (
            "max-radius",
            [-tiny, 0., 0.],
            [f32::MAX, 0., 0.],
            f32::MAX,
            true,
        ),
        // The distance is exactly the next f64 above 1. Both rows are
        // candidates, but widening the final distance test would be wrong.
        (
            "outside",
            [-(f64::EPSILON as f32), 0., 0.],
            [1., 0., 0.],
            1.,
            false,
        ),
    ];
    for (label, a, b, radius, within) in cases {
        for reflected in [false, true] {
            let points = if reflected {
                [a, b].map(|p| p.map(|x| -x))
            } else {
                [a, b]
            };
            let transforms = points
                .into_iter()
                .flat_map(|[x, y, z]| [x, y, z, 1., 0., 0., 0., 0., 0., 0.])
                .collect();
            let model =
                PackedGaussians::from_parts(2, 1, transforms, vec![0.; 6], vec![0.; 2]).unwrap();
            let mut run = Run::start(
                TrainingConfig::default(),
                AssetPoints::fresh(ASSET, model).unwrap(),
                TrainingRows {
                    optimizer_generation: 0,
                    statistics_generation: 0,
                    rows: vec![Default::default(); 2],
                },
            )
            .unwrap();
            let (lease, frame) = lock(&mut run);
            let source = run.pick_instance(lease, &frame, NODE_A).unwrap();
            let ids = ids_for(&source);
            let (words, stats) = reference_3d(
                source.input().points.parameters(),
                &[true; 2],
                &ids,
                f64::from(radius),
                1,
            );
            let hits = stats
                .iter()
                .filter(|s| s.neighbor_count < 1)
                .map(|s| s.id)
                .collect::<std::collections::BTreeSet<_>>();
            assert_eq!(words, [if within { 0 } else { 3 }]);
            assert_eq!(stats.len(), 2);
            assert!(stats.iter().all(|s| s.neighbor_count == u32::from(within)));

            let mut set = SelectionSet::default();
            set.sync(&gpu, &source).unwrap();
            let query = OutlierQuery::new(radius, 1.);
            let actual = set
                .apply_outlier_select(&gpu, &source, query, Operation::Replace)
                .unwrap();
            let selected = set.selected(&source).unwrap();
            let gpu_words = set.read_words(&gpu, NODE_A).unwrap();
            eprintln!(
                "boundary={label} reflected={reflected} points={points:?} radius={radius:e} stats={:?} hits={selected:?} words={:?} gpu={gpu_words:?} stat_diff={} hit_diff={} gpu_bit_diff={}",
                actual.stats(),
                actual.words(),
                differences(&stats, actual.stats()),
                hits.symmetric_difference(selected).count(),
                (words[0] ^ gpu_words[0]).count_ones()
            );
            assert_eq!(actual.stats(), stats);
            assert_eq!(selected, &hits);
            assert_eq!(actual.words(), words);
            assert_eq!(gpu_words, words);
            assert_eq!(replay_query(&actual), query);
            drop((source, set));
            run.release(lease).unwrap();
        }
    }
    check_release(&gpu);
}
