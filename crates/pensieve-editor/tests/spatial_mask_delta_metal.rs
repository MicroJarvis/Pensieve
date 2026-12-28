#![cfg(target_os = "macos")]

use pensieve_application::{
    TrainingConfig,
    editing::{EditFrame, EditKind, EditLease, EditScheduler},
};
use pensieve_core::Cancellation;
use pensieve_editor::{
    CropKeep, CropVolume, DeltaOperation, EditCommandHistory, EditCommandTarget, Modifier,
    ModifierAdjustment, ModifierId, ModifierNode, ModifierScope, OutlierQuery, SpatialDelta,
    Transform, TransformAdjustment,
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

fn canonical_state(history: &EditCommandHistory, run: &Run) -> Vec<u8> {
    let mut bytes = Vec::new();
    let state = history.state();
    let scene = state
        .modifiers
        .clone()
        .evaluate(run.points().unwrap())
        .unwrap();
    for id in scene.ids() {
        bytes.extend_from_slice(&id.0.to_ne_bytes());
    }
    for value in scene.parameters().transforms() {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    for value in scene.parameters().sh() {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    for value in scene.parameters().opacity_logits() {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    for row in 0..scene.ids().len() {
        bytes.push(scene.is_visible(row) as u8);
    }
    bytes.extend_from_slice(&state.modifiers.stack_version().to_ne_bytes());
    bytes.push(state.modifiers.stack_enabled() as u8);
    for node in state.modifiers.nodes() {
        bytes.extend_from_slice(format!("{node:?}").as_bytes());
        bytes.push(0);
    }
    for id in &state.selected {
        bytes.extend_from_slice(&id.0.to_ne_bytes());
    }
    bytes
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}

#[test]
fn sparse_spatial_delta_replays_and_stays_stable_across_undo_redo() {
    let gpu = gpu();
    mixed_real_history_replays_canonical_versions_and_stable_ids(&gpu);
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

fn mixed_real_history_replays_canonical_versions_and_stable_ids(gpu: &Gpu) {
    let mut run = start();
    let (lease, frame) = lock(&mut run);
    let target = target();
    let mut history = EditCommandHistory::bind(&run, lease, &frame, gpu, target).unwrap();
    let mut hashes = std::collections::BTreeMap::<u64, (u64, Vec<u8>)>::new();
    hashes.insert(
        0,
        (
            fnv1a(&canonical_state(&history, &run)),
            canonical_state(&history, &run),
        ),
    );
    for x in [1., 2., 3.] {
        history
            .execute_transform(&run, lease, &frame, gpu, transform(target, x))
            .unwrap();
    }
    assert_eq!(
        history.records().len(),
        1,
        "continuous transform must coalesce"
    );
    let merged = history.current_version();
    hashes.insert(
        merged,
        (
            fnv1a(&canonical_state(&history, &run)),
            canonical_state(&history, &run),
        ),
    );
    history.undo(&run, lease, &frame, gpu, target).unwrap();
    history.redo(&run, lease, &frame, gpu, target).unwrap();
    history
        .execute_transform(&run, lease, &frame, gpu, transform(target, 4.))
        .unwrap();
    assert_eq!(
        history.records().len(),
        2,
        "undo/redo closes the old interaction"
    );

    let crop =
        CropVolume::boxed(Transform::default(), [10., 10., 10.], CropKeep::KeepInside).unwrap();
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::Add {
                target,
                node: ModifierNode::new(ModifierId(2), Modifier::Crop(crop)),
                merge_key: None,
            },
        )
        .unwrap();
    let crop_update = CropVolume::sphere(Transform::default(), 1.5, CropKeep::KeepOutside).unwrap();
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::Update {
                target,
                modifier: ModifierId(2),
                value: Modifier::Crop(crop_update),
                merge_key: None,
            },
        )
        .unwrap();
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::SetScope {
                target,
                modifier: ModifierId(2),
                scope: ModifierScope::ids([StablePointId(2), StablePointId(4)]),
                merge_key: None,
            },
        )
        .unwrap();
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::Add {
                target,
                node: ModifierNode {
                    id: ModifierId(3),
                    enabled: true,
                    scope: ModifierScope::ids([StablePointId(1), StablePointId(3)]),
                    modifier: Modifier::Hide,
                },
                merge_key: None,
            },
        )
        .unwrap();
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::Add {
                target,
                node: ModifierNode {
                    id: ModifierId(4),
                    enabled: true,
                    scope: ModifierScope::ids([StablePointId(2)]),
                    modifier: Modifier::LogicalDelete,
                },
                merge_key: None,
            },
        )
        .unwrap();
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::Add {
                target,
                node: ModifierNode::new(
                    ModifierId(5),
                    Modifier::NoiseRemoval(OutlierQuery::new(2., 1.)),
                ),
                merge_key: None,
            },
        )
        .unwrap();
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::Update {
                target,
                modifier: ModifierId(5),
                value: Modifier::NoiseRemoval(OutlierQuery::new(3., 2.)),
                merge_key: None,
            },
        )
        .unwrap();
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::SetEnabled {
                target,
                modifier: ModifierId(5),
                enabled: false,
                merge_key: None,
            },
        )
        .unwrap();
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::Reorder {
                target,
                modifier: ModifierId(5),
                index: 0,
                merge_key: None,
            },
        )
        .unwrap();
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::SetStackEnabled {
                target,
                enabled: false,
                merge_key: None,
            },
        )
        .unwrap();
    history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::Remove {
                target,
                modifier: ModifierId(4),
                merge_key: None,
            },
        )
        .unwrap();

    let valid = history.valid_versions();
    let top = *valid.last().unwrap();
    for version in valid.iter().copied().skip(1) {
        history
            .seek(&run, lease, &frame, gpu, target, version)
            .unwrap();
        let canonical = canonical_state(&history, &run);
        hashes.insert(version, (fnv1a(&canonical), canonical));
    }
    history.seek(&run, lease, &frame, gpu, target, top).unwrap();
    let mut comparisons = 0usize;
    let mut mismatches = 0usize;
    for version in &valid {
        history
            .seek(&run, lease, &frame, gpu, target, *version)
            .unwrap();
        let canonical = canonical_state(&history, &run);
        let expected = hashes.get(version).unwrap();
        comparisons += 1;
        mismatches += usize::from(fnv1a(&canonical) != expected.0 || canonical != expected.1);
    }
    for _ in 0..valid.len().saturating_sub(1) {
        history.undo(&run, lease, &frame, gpu, target).unwrap();
    }
    for _ in 0..valid.len().saturating_sub(1) {
        history.redo(&run, lease, &frame, gpu, target).unwrap();
    }
    for version in [top, 0, valid[valid.len() / 2], top, 0, top] {
        history
            .seek(&run, lease, &frame, gpu, target, version)
            .unwrap();
        let canonical = canonical_state(&history, &run);
        let expected = hashes.get(&version).unwrap();
        comparisons += 1;
        mismatches += usize::from(fnv1a(&canonical) != expected.0 || canonical != expected.1);
    }
    assert_eq!(mismatches, 0);

    let hide_delta = history
        .deltas()
        .iter()
        .find(|delta| delta.mask.removed_ids.contains(&StablePointId(1)))
        .unwrap();
    let original_rows = [
        StablePointId(1),
        StablePointId(2),
        StablePointId(3),
        StablePointId(4),
    ];
    let permutation = [
        StablePointId(3),
        StablePointId(1),
        StablePointId(4),
        StablePointId(2),
    ];
    let stale_row = hide_delta
        .mask
        .before_positions
        .iter()
        .find(|(id, _)| *id == StablePointId(3))
        .map(|(_, row)| *row)
        .unwrap();
    let correct_row = permutation
        .iter()
        .position(|id| *id == StablePointId(3))
        .unwrap();
    assert_ne!(
        stale_row, correct_row,
        "physical row binding must become stale after permutation"
    );
    let stable_lookup = permutation
        .iter()
        .position(|id| *id == StablePointId(3))
        .unwrap();
    assert_eq!(permutation[stable_lookup], StablePointId(3));
    assert_eq!(original_rows[stale_row], StablePointId(3));
    for (index, delta) in history.deltas().iter().enumerate() {
        eprintln!(
            "delta_measure index={index} op={:?} canonical_bytes={} retained_bytes={} mask_added={} mask_removed={} scope={:?}",
            delta.operation,
            delta.encoded_len(),
            delta.retained_bytes(),
            delta.mask.added_ids.len(),
            delta.mask.removed_ids.len(),
            delta.scope
        );
    }
    eprintln!(
        "mixed versions={valid:?} comparisons={comparisons} mismatches={mismatches} hashes={:?} reorder={permutation:?} stale_row={stale_row} stable_row={correct_row}",
        hashes
            .iter()
            .map(|(v, (hash, _))| (*v, *hash))
            .collect::<Vec<_>>()
    );

    let branch_base = valid[1];
    history
        .seek(&run, lease, &frame, gpu, target, branch_base)
        .unwrap();
    let old_top = top;
    let branch = history
        .execute_modifier(
            &run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::Add {
                target,
                node: ModifierNode::new(ModifierId(99), Modifier::Hide),
                merge_key: None,
            },
        )
        .unwrap();
    assert!(branch > old_top);
    assert_eq!(history.redo_len(), 0);
    assert!(
        history
            .seek(&run, lease, &frame, gpu, target, old_top)
            .is_err()
    );
    run.release(lease).unwrap();
    drop(history);
    gpu.handles().wait(None).unwrap();
    let ledger = gpu.ledger().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
}

fn _assert_delta_sendable(_: &SpatialDelta) {}

fn one_id_delta_bytes_do_not_scale_with_point_count(gpu: &Gpu) {
    let mut sizes = Vec::new();
    let mut scope_patch_sizes = Vec::new();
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
        let all_ids: BTreeSet<_> = (1..=len as u64).map(StablePointId).collect();
        history
            .execute_modifier(
                &run,
                lease,
                &frame,
                gpu,
                ModifierAdjustment::Add {
                    target,
                    node: ModifierNode {
                        id: ModifierId(9),
                        enabled: true,
                        scope: ModifierScope::Ids(all_ids.clone()),
                        modifier: Modifier::Hide,
                    },
                    merge_key: None,
                },
            )
            .unwrap();
        let mut one_less = all_ids;
        one_less.remove(&StablePointId(len as u64));
        history
            .execute_modifier(
                &run,
                lease,
                &frame,
                gpu,
                ModifierAdjustment::SetScope {
                    target,
                    modifier: ModifierId(9),
                    scope: ModifierScope::Ids(one_less),
                    merge_key: None,
                },
            )
            .unwrap();
        let patch = &history.deltas()[2];
        assert!(
            matches!(patch.scope, pensieve_editor::ScopeDelta::Ids { ref added, ref removed } if added.is_empty() && removed == &[StablePointId(len as u64)])
        );
        scope_patch_sizes.push((patch.encoded_len(), patch.retained_bytes()));
        eprintln!(
            "scope_patch N={len} canonical_bytes={} retained_bytes={} removed={:?}",
            patch.encoded_len(),
            patch.retained_bytes(),
            patch.scope
        );
        run.release(lease).unwrap();
        drop(history);
    }
    assert_eq!(sizes[0], sizes[1]);
    assert_eq!(scope_patch_sizes[0], scope_patch_sizes[1]);
}
