#![cfg(target_os = "macos")]

use pensieve_application::{
    TrainingConfig,
    editing::{EditKind, EditScheduler},
};
use pensieve_core::Cancellation;
use pensieve_editor::TransformAdjustment;
use pensieve_editor::{EditCommandHistory, EditCommandTarget, ModifierId, Transform};
use pensieve_engine::{
    PackedGaussians,
    editing::{TrainingRow, TrainingRows},
};
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::{AssetId, AssetPoints, SceneNodeId, StablePointId};

type Run = EditScheduler<(), (), ()>;
const ASSET: AssetId = AssetId(159);
const NODE: SceneNodeId = SceneNodeId(0x15_9001);

fn model() -> PackedGaussians {
    PackedGaussians::from_parts(
        3,
        1,
        vec![
            0., 0., 2., 1., 0., 0., 0., -1., -1., -1., 1., 0., 2., 1., 0., 0., 0., -1., -1., -1.,
            2., 0., 2., 1., 0., 0., 0., -1., -1., -1.,
        ],
        vec![0.; 9],
        vec![0.; 3],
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
            rows: vec![TrainingRow::default(); 3],
        },
    )
    .unwrap()
}

fn gpu() -> Gpu {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap()
}

fn lock(
    run: &mut Run,
) -> (
    pensieve_application::editing::EditLease,
    pensieve_application::editing::EditFrame,
) {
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
}
