#![cfg(target_os = "macos")]

use pensieve_application::{
    TrainingConfig,
    editing::{EditFrame, EditKind, EditLease, EditScheduler},
};
use pensieve_core::Cancellation;
use pensieve_editor::{
    DeltaOperation, EditCommandHistory, EditCommandTarget, Modifier, ModifierAdjustment,
    ModifierId, ModifierNode, ModifierScope, SpatialDelta, Transform, TransformAdjustment,
};
use pensieve_engine::{
    PackedGaussians,
    editing::{TrainingRow, TrainingRows},
};
use pensieve_gpu::{Budget, Gpu, Source};
use pensieve_scene::{AssetId, AssetPoints, SceneNodeId, StablePointId};
use std::collections::BTreeSet;

type Run = EditScheduler<(), (), ()>;
const ASSET: AssetId = AssetId(160);
const NODE: SceneNodeId = SceneNodeId(0x160001);

fn model_with_len(len: usize) -> PackedGaussians {
    let mut transforms = Vec::new();
    for x in 0..len {
        transforms.extend_from_slice(&[x as f32, 0., 2., 1., 0., 0., 0., -1., -1., -1.]);
    }
    PackedGaussians::from_parts(len, 1, transforms, vec![0.; len * 3], vec![0.; len]).unwrap()
}

fn start() -> Run {
    start_with_len(16)
}

fn start_with_len(len: usize) -> Run {
    Run::start(
        TrainingConfig {
            max_steps: 10,
            ..Default::default()
        },
        AssetPoints::fresh(ASSET, model_with_len(len)).unwrap(),
        TrainingRows {
            optimizer_generation: 0,
            statistics_generation: 0,
            rows: vec![TrainingRow::default(); len],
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

fn target() -> EditCommandTarget {
    EditCommandTarget {
        document_id: 160,
        asset: ASSET,
        instance: NODE,
    }
}

fn transform(target: EditCommandTarget, x: f32) -> TransformAdjustment {
    TransformAdjustment {
        target,
        modifier: ModifierId(1),
        transform: Transform {
            translation: [x, 0., 0.],
            ..Transform::default()
        },
        selected: vec![StablePointId(3)],
        merge_key: Some(0x160),
    }
}

#[test]
fn sparse_spatial_delta_replays_and_stays_stable_across_undo_redo() {
    let gpu = gpu();
    let mut run = start();
    let (lease, frame) = lock(&mut run);
    let target = target();
    let mut history = EditCommandHistory::bind(&run, lease, &frame, &gpu, target).unwrap();

    for x in [1., 2., 3.] {
        history
            .execute_transform(&run, lease, &frame, &gpu, transform(target, x))
            .unwrap();
    }
    assert_eq!(history.records().len(), 1);
    assert_eq!(history.deltas().len(), 1);
    let delta = &history.deltas()[0];
    assert_eq!(delta.operation, DeltaOperation::Update);
    let transform = delta.transform.as_ref().unwrap();
    assert_eq!(transform.before.translation, [0., 0., 0.]);
    assert_eq!(transform.after.translation, [3., 0., 0.]);
    assert_ne!(transform.before_matrix, transform.after_matrix);
    assert_eq!(history.records()[0].payload_bytes, delta.encoded_len());

    let mut ids = BTreeSet::new();
    ids.insert(StablePointId(5));
    ids.insert(StablePointId(9));
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            &gpu,
            ModifierAdjustment::Add {
                target,
                node: ModifierNode {
                    id: ModifierId(2),
                    enabled: true,
                    scope: ModifierScope::Ids(ids),
                    modifier: Modifier::Hide,
                },
                merge_key: None,
            },
        )
        .unwrap();
    let mask = &history.deltas()[1].mask;
    assert_eq!(mask.removed_ids, vec![StablePointId(5), StablePointId(9)]);
    assert!(mask.added_ids.is_empty());

    let end = history.state().modifiers.stack_version();
    history.undo(&run, lease, &frame, &gpu, target).unwrap();
    assert_ne!(history.state().modifiers.stack_version(), end);
    history.redo(&run, lease, &frame, &gpu, target).unwrap();
    assert_eq!(
        history.deltas()[1].mask.removed_ids,
        vec![StablePointId(5), StablePointId(9)]
    );
    eprintln!(
        "records={} delta_bytes={} transform_bytes={} mask_removed={:?}",
        history.records().len(),
        history.delta_bytes(),
        history.deltas()[0].encoded_len(),
        history.deltas()[1].mask.removed_ids
    );

    run.release(lease).unwrap();
    drop(history);
    gpu.handles().wait(None).unwrap();
    let ledger = gpu.ledger().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
    one_id_delta_bytes_do_not_scale_with_point_count(&gpu);
    gpu.handles().wait(None).unwrap();
    let ledger = gpu.ledger().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
    let _ = Cancellation::default();
}

fn _assert_delta_sendable(_: &SpatialDelta) {}

fn one_id_delta_bytes_do_not_scale_with_point_count(gpu: &Gpu) {
    let mut sizes = Vec::new();
    for len in [16, 65_536] {
        let mut run = start_with_len(len);
        let (lease, frame) = lock(&mut run);
        let target = target();
        let mut history = EditCommandHistory::bind(&run, lease, &frame, gpu, target).unwrap();
        let ids = [StablePointId(1)].into_iter().collect();
        history
            .execute_modifier(
                &run,
                lease,
                &frame,
                gpu,
                ModifierAdjustment::Add {
                    target,
                    node: ModifierNode {
                        id: ModifierId(8),
                        enabled: true,
                        scope: ModifierScope::Ids(ids),
                        modifier: Modifier::Hide,
                    },
                    merge_key: None,
                },
            )
            .unwrap();
        let bytes = history.records()[0].payload_bytes;
        sizes.push(bytes);
        eprintln!(
            "single_id N={len} record_bytes={bytes} delta_bytes={}",
            history.deltas()[0].encoded_len()
        );
        run.release(lease).unwrap();
        drop(history);
    }
    assert_eq!(sizes[0], sizes[1]);
}
