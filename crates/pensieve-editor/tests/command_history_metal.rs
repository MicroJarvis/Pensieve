#![cfg(target_os = "macos")]

use pensieve_application::{
    TrainingConfig,
    editing::{EditError, EditFrame, EditKind, EditLease, EditScheduler},
};
use pensieve_core::Cancellation;
use pensieve_editor::{EditCommandError, HistoryRecord, ModifierNode, TransformAdjustment};
use pensieve_editor::{EditCommandHistory, EditCommandTarget, ModifierId, Transform};
use pensieve_engine::{
    PackedGaussians,
    editing::{Optimized, TrainingRow, TrainingRows},
};
use pensieve_gpu::{Budget, Gpu, Source};
use pensieve_scene::{AssetId, AssetPoints, PointVersion, SceneNodeId, StablePointId};
use std::collections::BTreeSet;

type Run = EditScheduler<(), (), ()>;
const ASSET: AssetId = AssetId(159);
const NODE: SceneNodeId = SceneNodeId(0x15_9001);

fn model() -> PackedGaussians {
    PackedGaussians::from_parts(
        4,
        1,
        vec![
            0., 0., 2., 1., 0., 0., 0., -1., -1., -1., 1., 0., 2., 1., 0., 0., 0., -1., -1., -1.,
            2., 0., 2., 1., 0., 0., 0., -1., -1., -1., 3., 0., 2., 1., 0., 0., 0., -1., -1., -1.,
        ],
        vec![0.; 12],
        vec![0.; 4],
    )
    .unwrap()
}

fn start() -> Run {
    Run::start(
        TrainingConfig {
            max_steps: 10,
            ..Default::default()
        },
        AssetPoints::fresh(ASSET, model()).unwrap(),
        TrainingRows {
            optimizer_generation: 0,
            statistics_generation: 0,
            rows: vec![TrainingRow::default(); 4],
        },
    )
    .unwrap()
}

fn gpu() -> Gpu {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    Gpu::register_with_budget(
        pollster::block_on(source.open()).unwrap(),
        Budget::Custom(64 << 20),
    )
    .unwrap()
}

fn lock(run: &mut Run) -> (EditLease, EditFrame) {
    let request = run.request_edit(EditKind::Delete).unwrap();
    run.confirm_pause(request).unwrap();
    let lease = run.acquire(request).unwrap();
    (lease, run.preview().unwrap())
}

fn adjustment(
    target: EditCommandTarget,
    modifier: u64,
    translation: [f32; 3],
    selected: impl IntoIterator<Item = StablePointId>,
) -> TransformAdjustment {
    TransformAdjustment {
        target,
        modifier: ModifierId(modifier),
        transform: Transform {
            translation,
            ..Transform::default()
        },
        selected: selected.into_iter().collect(),
        merge_key: Some(0xfeed),
    }
}

#[test]
fn real_editor_entry_coalesces_and_replays_modifier_and_selection_state() {
    let gpu = gpu();
    let mut run = start();
    let (lease, frame) = lock(&mut run);
    let target = EditCommandTarget {
        document_id: 7,
        asset: ASSET,
        instance: NODE,
    };
    same_key_after_navigation(&gpu, target);
    snapshot_boundaries(&gpu, target);
    selection_failure_preserves_interaction(&gpu, target);
    let mut history = EditCommandHistory::bind(&run, lease, &frame, &gpu, target).unwrap();
    let peer_target = EditCommandTarget {
        document_id: 8,
        asset: ASSET,
        instance: SceneNodeId(0x15_9002),
    };
    let mut peer = EditCommandHistory::bind(&run, lease, &frame, &gpu, peer_target).unwrap();
    peer.execute_transform(
        &run,
        lease,
        &frame,
        &gpu,
        adjustment(peer_target, 1, [17., 0., 0.], [StablePointId(2)]),
    )
    .unwrap();
    assert_eq!(peer.records().len(), 1);
    assert!(history.records().is_empty());
    assert_eq!(
        peer.selection().selected_ids(peer_target.instance).unwrap(),
        [StablePointId(2)].into_iter().collect()
    );

    for (x, selected) in [(1., 1), (2., 2), (3., 3)] {
        history
            .execute_transform(
                &run,
                lease,
                &frame,
                &gpu,
                adjustment(target, 1, [x, 0., 0.], [StablePointId(selected)]),
            )
            .unwrap();
    }
    assert_eq!(history.records().len(), 1);
    assert_eq!(history.undo_len(), 1);
    assert_eq!(
        history.selection().selected_ids(NODE).unwrap(),
        [StablePointId(3)].into_iter().collect()
    );
    assert_eq!(history.state().modifiers.nodes().len(), 1);
    assert_eq!(history.state().modifiers.nodes()[0].id, ModifierId(1));
    let evaluated = history
        .state()
        .modifiers
        .clone()
        .evaluate(run.points().unwrap())
        .unwrap();
    assert_eq!(evaluated.parameters().transforms()[0], 3.);

    let merged_version = history.current_version();
    history.undo(&run, lease, &frame, &gpu, target).unwrap();
    assert_eq!(history.current_version(), 0);
    assert!(history.selection().selected_ids(NODE).unwrap().is_empty());
    history.redo(&run, lease, &frame, &gpu, target).unwrap();
    assert_eq!(history.current_version(), merged_version);
    assert_eq!(
        history.selection().selected_ids(NODE).unwrap(),
        [StablePointId(3)].into_iter().collect()
    );

    history
        .execute_transform(
            &run,
            lease,
            &frame,
            &gpu,
            adjustment(target, 2, [9., 0., 0.], [StablePointId(1)]),
        )
        .unwrap();
    assert_eq!(history.records().len(), 2);
    let branch_base = history.records()[0].version;
    let old_max = history.records()[1].version;
    history
        .seek(&run, lease, &frame, &gpu, target, branch_base)
        .unwrap();
    let branch = history
        .execute_transform(
            &run,
            lease,
            &frame,
            &gpu,
            adjustment(target, 3, [11., 0., 0.], [StablePointId(2)]),
        )
        .unwrap();
    assert!(branch > old_max);
    assert_eq!(history.redo_len(), 0);
    history.undo(&run, lease, &frame, &gpu, target).unwrap();
    assert_eq!(history.current_version(), branch_base);

    let before = history.records();
    let wrong = EditCommandTarget {
        asset: AssetId(160),
        ..target
    };
    assert!(
        history
            .execute_transform(
                &run,
                lease,
                &frame,
                &gpu,
                adjustment(wrong, 4, [0., 0., 0.], []),
            )
            .is_err()
    );
    assert_eq!(history.records(), before);
    let wrong_document = EditCommandTarget {
        document_id: 9,
        ..target
    };
    assert!(
        history
            .execute_transform(
                &run,
                lease,
                &frame,
                &gpu,
                adjustment(wrong_document, 4, [0., 0., 0.], []),
            )
            .is_err()
    );
    assert_eq!(history.records(), before);

    let stale_point = run
        .points()
        .unwrap()
        .point_at(run.points().unwrap().version(), 0)
        .unwrap();
    run.commit(lease, &frame, &[stale_point], &Cancellation::default())
        .unwrap();
    let before_stale = history.records();
    assert!(
        history
            .execute_transform(
                &run,
                lease,
                &frame,
                &gpu,
                adjustment(target, 5, [0., 0., 0.], []),
            )
            .is_err()
    );
    assert_eq!(history.records(), before_stale);
    run.release(lease).unwrap();
    assert!(
        history
            .execute_transform(
                &run,
                lease,
                &frame,
                &gpu,
                adjustment(target, 6, [0., 0., 0.], []),
            )
            .is_err()
    );
    assert_eq!(history.records(), before_stale);

    drop((history, peer));
    gpu.handles().wait(None).unwrap();
    let ledger = gpu.ledger().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
    eprintln!("released {ledger:?}");
}

fn update(target: EditCommandTarget, key: u64, x: f32, id: u64) -> TransformAdjustment {
    let mut edit = adjustment(target, 1, [x, 0., 0.], [StablePointId(id)]);
    edit.merge_key = Some(key);
    edit
}

#[derive(Debug, PartialEq)]
struct Document {
    nodes: Vec<ModifierNode>,
    stack_version: u64,
    source: PointVersion,
    mode: u8,
    frame: EditFrame,
    ids: BTreeSet<StablePointId>,
    words: Vec<u32>,
}

fn document(history: &EditCommandHistory, gpu: &Gpu) -> Document {
    let state = history.state();
    let (frame, ids) = history.selection().published(NODE).unwrap();
    assert_eq!(ids, &state.selected);
    Document {
        nodes: state.modifiers.nodes().to_vec(),
        stack_version: state.modifiers.stack_version(),
        source: state.modifiers.source_version(),
        mode: state.application_mode,
        frame: frame.clone(),
        ids: ids.clone(),
        words: history.selection().read_words(gpu, NODE).unwrap(),
    }
}

#[derive(Debug, PartialEq)]
struct Checkpoint {
    document: Document,
    records: Vec<HistoryRecord>,
    versions: Vec<u64>,
    current: u64,
    next: u64,
    cursor: usize,
    undo: usize,
    redo: usize,
    group: Option<u64>,
    generation: u64,
}

fn checkpoint(history: &EditCommandHistory, gpu: &Gpu) -> Checkpoint {
    Checkpoint {
        document: document(history, gpu),
        records: history.records(),
        versions: history.valid_versions(),
        current: history.current_version(),
        next: history.next_version(),
        cursor: history.cursor(),
        undo: history.undo_len(),
        redo: history.redo_len(),
        group: history.transaction_group(),
        generation: history.generation(),
    }
}

fn same_key_after_navigation(gpu: &Gpu, target: EditCommandTarget) {
    let mut run = start();
    let (lease, frame) = lock(&mut run);
    for (case, id, word, version) in [("1b", 1, 1, 4), ("1c", 4, 8, 2), ("seek", 4, 8, 2)] {
        let mut h = EditCommandHistory::bind(&run, lease, &frame, gpu, target).unwrap();
        h.execute_transform(&run, lease, &frame, gpu, update(target, 1, 10., id))
            .unwrap();
        let a = document(&h, gpu);
        assert_eq!(a.words, [word]);
        assert_eq!(
            h.state()
                .modifiers
                .clone()
                .evaluate(run.points().unwrap())
                .unwrap()
                .parameters()
                .transforms()[0],
            10.
        );
        match case {
            "1b" => {
                for key in [2, 3] {
                    h.execute_transform(
                        &run,
                        lease,
                        &frame,
                        gpu,
                        update(target, key, key as f32 * 10., key),
                    )
                    .unwrap();
                }
                for _ in 0..2 {
                    assert!(h.undo(&run, lease, &frame, gpu, target).unwrap());
                }
                assert_eq!(h.redo_len(), 2);
            }
            "1c" => {
                assert!(h.undo(&run, lease, &frame, gpu, target).unwrap());
                assert!(h.redo(&run, lease, &frame, gpu, target).unwrap());
            }
            _ => {
                h.seek(&run, lease, &frame, gpu, target, 0).unwrap();
                h.checkout(&run, lease, &frame, gpu, target, 1).unwrap();
            }
        }
        assert_eq!(h.generation(), 2);
        assert_eq!(document(&h, gpu), a);
        h.execute_transform(&run, lease, &frame, gpu, update(target, 1, 40., 2))
            .unwrap();
        assert_eq!(h.valid_versions(), [0, 1, version]);
        assert_eq!(h.redo_len(), 0);
        assert!(h.undo(&run, lease, &frame, gpu, target).unwrap());
        assert_eq!(h.current_version(), 1);
        let restored = document(&h, gpu);
        assert_eq!(restored, a);
        eprintln!(
            "{case} versions={:?} undo_D={} words={:?}",
            h.valid_versions(),
            h.current_version(),
            restored.words
        );
    }
}

fn reject_snapshot(
    h: &mut EditCommandHistory,
    gpu: &Gpu,
    run: &Run,
    lease: EditLease,
    frame: &EditFrame,
) {
    let target = h.target();
    let before = checkpoint(h, gpu);
    let calls = gpu.ledger().snapshot().create_calls;
    for result in [
        h.begin_transaction(run, lease, frame, target, 777),
        h.end_transaction(run, lease, frame, target),
        h.execute_transform(run, lease, frame, gpu, update(target, 1, 20., 2))
            .map(drop),
        h.undo(run, lease, frame, gpu, target).map(drop),
        h.redo(run, lease, frame, gpu, target).map(drop),
        h.seek(run, lease, frame, gpu, target, before.current),
        h.checkout(run, lease, frame, gpu, target, 0),
    ] {
        assert!(
            matches!(
                result,
                Err(EditCommandError::Lock(EditError::SnapshotChanged))
            ),
            "{result:?}"
        );
    }
    assert_eq!(gpu.ledger().snapshot().create_calls, calls);
    assert_eq!(checkpoint(h, gpu), before);
}

fn snapshot_boundaries(gpu: &Gpu, target: EditCommandTarget) {
    let mut run = start();
    let (lease, frame) = lock(&mut run);
    let bind = || EditCommandHistory::bind(&run, lease, &frame, gpu, target).unwrap();
    let mut empty = bind();
    let mut live = bind();
    live.execute_transform(&run, lease, &frame, gpu, update(target, 1, 10., 1))
        .unwrap();
    let mut foreign = start();
    let (other, other_frame) = lock(&mut foreign);
    assert_ne!(frame.snapshot.session_id, other_frame.snapshot.session_id);
    for h in [&mut empty, &mut live] {
        reject_snapshot(h, gpu, &foreign, other, &other_frame);
    }
    let refreshed = run.preview().unwrap();
    assert_eq!(refreshed.snapshot, frame.snapshot);
    let calls = gpu.ledger().snapshot().create_calls;
    assert!(live.seek(&run, lease, &frame, gpu, target, 1).is_err());
    live.seek(&run, lease, &refreshed, gpu, target, 1).unwrap();
    live.checkout(&run, lease, &refreshed, gpu, target, 1)
        .unwrap();
    let delta = gpu.ledger().snapshot().create_calls - calls;
    assert_eq!(delta, 0);
    live.execute_transform(&run, lease, &refreshed, gpu, update(target, 1, 20., 2))
        .unwrap();
    assert_eq!(live.valid_versions(), [0, 2]);
    assert_eq!(live.records()[0].transaction_group, None);
    eprintln!(
        "3g foreign 2x7 SnapshotChanged, current seek/checkout creates={delta}, group={:?}, versions={:?}",
        live.transaction_group(),
        live.valid_versions()
    );

    let points = run.points().unwrap();
    let deleted = points.point_at(points.version(), 0).unwrap();
    run.commit(lease, &refreshed, &[deleted], &Cancellation::default())
        .unwrap();
    run.release(lease).unwrap();
    let (new_lease, new_frame) = lock(&mut run);
    assert_ne!(
        frame.snapshot.point_version.topology,
        new_frame.snapshot.point_version.topology
    );
    for h in [&mut empty, &mut live] {
        reject_snapshot(h, gpu, &run, new_lease, &new_frame);
    }
    eprintln!("3e topology 2x7 SnapshotChanged, creates=0");

    let mut run = start();
    let (lease, frame) = lock(&mut run);
    let mut empty = EditCommandHistory::bind(&run, lease, &frame, gpu, target).unwrap();
    let mut live = EditCommandHistory::bind(&run, lease, &frame, gpu, target).unwrap();
    live.begin_transaction(&run, lease, &frame, target, 42)
        .unwrap();
    live.execute_transform(&run, lease, &frame, gpu, update(target, 1, 10., 1))
        .unwrap();
    run.release(lease).unwrap();
    run.request_training().unwrap();
    let work = run.dispatch_boundary().unwrap();
    run.prepare_step(&work, |_, _, rows| {
        Ok(Optimized {
            parameters: model(),
            rows: rows.rows.clone(),
            refinement: None,
        })
    })
    .unwrap();
    run.finish_step(&work).unwrap();
    let (lease, next) = lock(&mut run);
    assert_ne!(
        frame.snapshot.point_version.data,
        next.snapshot.point_version.data
    );
    assert_eq!(
        frame.snapshot.point_version.topology,
        next.snapshot.point_version.topology
    );
    for h in [&mut empty, &mut live] {
        reject_snapshot(h, gpu, &run, lease, &next);
    }
    eprintln!("3f data 2x7 SnapshotChanged, creates=0");
}

fn selection_failure_preserves_interaction(gpu: &Gpu, target: EditCommandTarget) {
    let mut run = start();
    let (lease, frame) = lock(&mut run);
    let mut h = EditCommandHistory::bind(&run, lease, &frame, gpu, target).unwrap();
    h.begin_transaction(&run, lease, &frame, target, 42)
        .unwrap();
    h.execute_transform(&run, lease, &frame, gpu, update(target, 1, 10., 1))
        .unwrap();
    for forward in [false, true] {
        let before = checkpoint(&h, gpu);
        let ledger = gpu.ledger();
        let usage = ledger.snapshot();
        let guard = ledger
            .reserve(ledger.budget().bytes() - usage.active - usage.reserved)
            .unwrap();
        let result = if forward {
            h.redo(&run, lease, &frame, gpu, target)
        } else {
            h.undo(&run, lease, &frame, gpu, target)
        };
        assert!(matches!(result, Err(EditCommandError::Selection(_))));
        let destination = if forward { 2 } else { 0 };
        assert!(matches!(
            h.seek(&run, lease, &frame, gpu, target, destination),
            Err(EditCommandError::Selection(_))
        ));
        drop(guard);
        assert_eq!(checkpoint(&h, gpu), before);
        eprintln!(
            "GPU staging failure forward={forward} generation={} group={:?} unchanged",
            h.generation(),
            h.transaction_group()
        );
        if !forward {
            h.execute_transform(&run, lease, &frame, gpu, update(target, 1, 20., 2))
                .unwrap();
            assert_eq!(h.valid_versions(), [0, 2]);
            h.undo(&run, lease, &frame, gpu, target).unwrap();
        }
    }
    h.redo(&run, lease, &frame, gpu, target).unwrap();
    assert_eq!(document(&h, gpu).words, [2]);
    h.execute_transform(&run, lease, &frame, gpu, update(target, 1, 30., 3))
        .unwrap();
    assert_eq!(h.valid_versions(), [0, 2, 3]);
}
