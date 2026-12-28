#![cfg(target_os = "macos")]

use pensieve_application::{
    TrainingConfig,
    editing::{EditFrame, EditKind, EditLease, EditScheduler},
};
use pensieve_core::Cancellation;
use pensieve_editor::{
    CropKeep, CropVolume, DeltaOperation, EditCommandHistory, EditCommandState, EditCommandTarget,
    Modifier, ModifierAdjustment, ModifierEvaluator, ModifierId, ModifierNode, ModifierScope,
    OutlierQuery, SpatialDelta, Transform, TransformAdjustment, replay_spatial_delta,
};
use pensieve_engine::{
    PackedGaussians,
    editing::{TrainingRow, TrainingRows},
};
use pensieve_gpu::{Budget, Gpu, Source};
use pensieve_scene::{AssetId, AssetPoints, SceneNodeId, StablePointId};
use std::collections::{BTreeMap, BTreeSet};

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

fn canonical_state(history: &EditCommandHistory, run: &Run, gpu: &Gpu) -> Vec<u8> {
    let words = history.selection().read_words(gpu, NODE).unwrap();
    state_bytes(history.state(), run, &words)
}

fn state_bytes(state: &EditCommandState, run: &Run, words: &[u32]) -> Vec<u8> {
    let mut bytes = vec![state.application_mode];
    let scene = state
        .modifiers
        .clone()
        .evaluate(run.points().unwrap())
        .unwrap();
    let parameters = scene.parameters();
    let mut rows = scene
        .ids()
        .iter()
        .enumerate()
        .map(|(row, id)| {
            let transform = &parameters.transforms()[row * 10..row * 10 + 10];
            let sh_width = parameters.sh_count() * 3;
            let sh = &parameters.sh()[row * sh_width..(row + 1) * sh_width];
            (
                *id,
                transform.to_vec(),
                sh.to_vec(),
                parameters.opacity_logits()[row],
                scene.is_visible(row),
            )
        })
        .collect::<Vec<_>>();
    rows.sort_by_key(|row| row.0);
    for (id, transform, sh, opacity, visible) in rows {
        bytes.extend_from_slice(&id.0.to_ne_bytes());
        for value in transform.into_iter().chain(sh).chain([opacity]) {
            bytes.extend_from_slice(&value.to_bits().to_ne_bytes());
        }
        bytes.push(visible as u8);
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
    for word in words {
        bytes.extend_from_slice(&word.to_ne_bytes());
    }
    bytes
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}

fn visible_by_id(
    evaluator: &ModifierEvaluator,
    points: &AssetPoints,
) -> BTreeMap<StablePointId, bool> {
    let scene = evaluator.clone().evaluate(points).unwrap();
    scene
        .ids()
        .iter()
        .enumerate()
        .map(|(row, id)| (*id, scene.is_visible(row)))
        .collect()
}

fn double_permutation_replay(gpu: &Gpu) {
    let mut original_run = start();
    let (lease, frame) = lock(&mut original_run);
    let target = target();
    let mut original = EditCommandHistory::bind(&original_run, lease, &frame, gpu, target).unwrap();
    let mut expected = Vec::new();
    for (modifier, value) in [
        (ModifierId(31), Modifier::Hide),
        (ModifierId(32), Modifier::LogicalDelete),
    ] {
        let scope = if modifier == ModifierId(31) {
            ModifierScope::ids([StablePointId(3)])
        } else {
            ModifierScope::ids([StablePointId(1)])
        };
        original
            .execute_modifier(
                &original_run,
                lease,
                &frame,
                gpu,
                ModifierAdjustment::Add {
                    target,
                    node: ModifierNode {
                        id: modifier,
                        enabled: true,
                        scope,
                        modifier: value,
                    },
                    merge_key: None,
                },
            )
            .unwrap();
        expected.push(visible_by_id(
            &original.state().modifiers,
            original_run.points().unwrap(),
        ));
    }
    let deltas = original.deltas().to_vec();
    let first_snapshot = original_run
        .points()
        .unwrap()
        .snapshot_at(frame.snapshot.point_version)
        .unwrap();

    let mut permuted_points = AssetPoints::fresh(ASSET, model_with_len(16)).unwrap();
    let permutation = [2, 0, 3, 1].into_iter().chain(4..16).collect::<Vec<_>>();
    let before_permutation = permuted_points.version();
    permuted_points
        .permute(before_permutation, &permutation)
        .unwrap();
    let second_snapshot = permuted_points
        .snapshot_at(permuted_points.version())
        .unwrap();
    let physical_first = first_snapshot.ids().to_vec();
    let physical_second = second_snapshot.ids().to_vec();
    let mut second = EditCommandState {
        modifiers: ModifierEvaluator::from_snapshot(second_snapshot.clone()),
        selected: BTreeSet::new(),
        application_mode: 0,
    };
    let mut forward_masks = vec![BTreeMap::new()];
    for (index, delta) in deltas.iter().enumerate() {
        replay_spatial_delta(&mut second, delta, true).unwrap();
        let actual = visible_by_id(&second.modifiers, &permuted_points);
        assert_eq!(
            actual, expected[index],
            "forward permutation replay {index}"
        );
        forward_masks.push(actual);
    }
    for (index, delta) in deltas.iter().enumerate().rev() {
        replay_spatial_delta(&mut second, delta, false).unwrap();
        let expected_empty = if index == 0 {
            physical_first
                .iter()
                .map(|id| (*id, true))
                .collect::<BTreeMap<_, _>>()
        } else {
            forward_masks[index].clone()
        };
        assert_eq!(
            visible_by_id(&second.modifiers, &permuted_points),
            expected_empty,
            "reverse permutation replay {index}"
        );
    }
    for (index, delta) in deltas.iter().enumerate() {
        replay_spatial_delta(&mut second, delta, true).unwrap();
        assert_eq!(
            visible_by_id(&second.modifiers, &permuted_points),
            expected[index],
            "second forward permutation replay {index}"
        );
    }
    let hide_delta = &deltas[0];
    let changed = hide_delta.mask.removed_ids.clone();
    let stale_row = hide_delta
        .mask
        .before_positions
        .iter()
        .find(|(id, _)| *id == StablePointId(3))
        .map(|(_, row)| *row)
        .unwrap();
    let new_row = physical_second
        .iter()
        .position(|id| *id == StablePointId(3))
        .unwrap();
    eprintln!(
        "double_permutation first_rows={physical_first:?} second_rows={physical_second:?} before_visible={:?} after_visible={:?} changed_ids={changed:?} preserved_ids={:?} stale_row={stale_row} stale_row_id={:?} stable_row={new_row} stable_row_id={:?}",
        physical_first
            .iter()
            .map(|id| (id, true))
            .collect::<Vec<_>>(),
        expected[0],
        physical_first
            .iter()
            .filter(|id| !changed.contains(id))
            .copied()
            .collect::<Vec<_>>(),
        physical_second[stale_row],
        physical_second[new_row]
    );
    assert_ne!(physical_second[stale_row], StablePointId(3));
    assert_eq!(physical_second[new_row], StablePointId(3));

    let stale_point = original_run
        .points()
        .unwrap()
        .point_at(original_run.points().unwrap().version(), 0)
        .unwrap();
    original_run
        .commit(lease, &frame, &[stale_point], &Cancellation::default())
        .unwrap();
    let stale_result = original
        .execute_modifier(
            &original_run,
            lease,
            &frame,
            gpu,
            ModifierAdjustment::SetEnabled {
                target,
                modifier: ModifierId(31),
                enabled: false,
                merge_key: None,
            },
        )
        .unwrap_err();
    eprintln!("double_permutation stale_lock_error={stale_result}");
    assert!(matches!(
        stale_result,
        pensieve_editor::EditCommandError::Lock(_)
    ));
    original_run.release(lease).unwrap();
}

fn compare_version(
    history: &mut EditCommandHistory,
    run: &Run,
    gpu: &Gpu,
    version: u64,
    expected: &BTreeMap<u64, (u64, Vec<u8>)>,
    label: &str,
) -> bool {
    let actual = canonical_state(history, run, gpu);
    let (hash, bytes) = expected.get(&version).unwrap();
    let matches = fnv1a(&actual) == *hash && actual == *bytes;
    eprintln!(
        "mixed_step mode={label} version={version} bytes={} hash={} match={matches}",
        actual.len(),
        fnv1a(&actual)
    );
    matches
}

fn history_fingerprint(history: &EditCommandHistory, gpu: &Gpu) -> String {
    let ledger = gpu.ledger().snapshot();
    format!(
        "records={:?};deltas={:?};state={:?};versions={:?};cursor={};undo={};redo={};generation={};gpu=({}, {}, {})",
        history.records(),
        history.deltas(),
        history.state(),
        history.valid_versions(),
        history.cursor(),
        history.undo_len(),
        history.redo_len(),
        history.generation(),
        ledger.active,
        ledger.reserved,
        ledger.create_calls,
    )
}

fn binding_rejection_evidence(gpu: &Gpu) {
    let mut run = start();
    let (lease, frame) = lock(&mut run);
    let target = target();
    let mut history = EditCommandHistory::bind(&run, lease, &frame, gpu, target).unwrap();
    for (label, bad_target) in [
        (
            "wrong_document",
            EditCommandTarget {
                document_id: target.document_id + 1,
                ..target
            },
        ),
        (
            "wrong_asset",
            EditCommandTarget {
                asset: AssetId(target.asset.0 + 1),
                ..target
            },
        ),
        (
            "wrong_instance",
            EditCommandTarget {
                instance: SceneNodeId(target.instance.0 + 1),
                ..target
            },
        ),
    ] {
        let before = history_fingerprint(&history, gpu);
        let calls = gpu.ledger().snapshot().create_calls;
        let mut adjustment = transform(bad_target, 1.);
        adjustment.target = bad_target;
        let error = history
            .execute_transform(&run, lease, &frame, gpu, adjustment)
            .unwrap_err();
        let after = history_fingerprint(&history, gpu);
        assert_eq!(
            before, after,
            "binding rejection polluted state for {label}"
        );
        assert_eq!(calls, gpu.ledger().snapshot().create_calls);
        eprintln!("binding case={label} error={error} delta_creates=0 state_unchanged=true");
    }

    let mut other = start();
    let (other_lease, other_frame) = lock(&mut other);
    let before = history_fingerprint(&history, gpu);
    let calls = gpu.ledger().snapshot().create_calls;
    let error = history
        .execute_transform(
            &other,
            other_lease,
            &other_frame,
            gpu,
            transform(target, 2.),
        )
        .unwrap_err();
    assert_eq!(before, history_fingerprint(&history, gpu));
    assert_eq!(calls, gpu.ledger().snapshot().create_calls);
    eprintln!("binding case=different_session error={error} delta_creates=0 state_unchanged=true");
    other.release(other_lease).unwrap();

    let point = run
        .points()
        .unwrap()
        .point_at(run.points().unwrap().version(), 0)
        .unwrap();
    run.commit(lease, &frame, &[point], &Cancellation::default())
        .unwrap();
    let before = history_fingerprint(&history, gpu);
    let calls = gpu.ledger().snapshot().create_calls;
    let error = history
        .execute_transform(&run, lease, &frame, gpu, transform(target, 3.))
        .unwrap_err();
    assert_eq!(before, history_fingerprint(&history, gpu));
    assert_eq!(calls, gpu.ledger().snapshot().create_calls);
    eprintln!("binding case=topology_version error={error} delta_creates=0 state_unchanged=true");
    run.release(lease).unwrap();
    let before = history_fingerprint(&history, gpu);
    let calls = gpu.ledger().snapshot().create_calls;
    let error = history
        .execute_transform(&run, lease, &frame, gpu, transform(target, 4.))
        .unwrap_err();
    assert_eq!(before, history_fingerprint(&history, gpu));
    assert_eq!(calls, gpu.ledger().snapshot().create_calls);
    eprintln!("binding case=released_lease error={error} delta_creates=0 state_unchanged=true");
    drop(history);
    gpu.handles().wait(None).unwrap();
    assert_eq!(
        (
            gpu.ledger().snapshot().active,
            gpu.ledger().snapshot().reserved
        ),
        (0, 0)
    );
}

fn spatial_selection_failure_retry(gpu: &Gpu) {
    let mut run = start();
    let (lease, frame) = lock(&mut run);
    let target = target();
    let mut history = EditCommandHistory::bind(&run, lease, &frame, gpu, target).unwrap();
    history
        .execute_transform(&run, lease, &frame, gpu, transform(target, 7.))
        .unwrap();
    let before = history_fingerprint(&history, gpu);
    let ledger = gpu.ledger();
    let usage = ledger.snapshot();
    let guard = ledger
        .reserve(ledger.budget().bytes() - usage.active - usage.reserved)
        .unwrap();
    let undo_error = history.undo(&run, lease, &frame, gpu, target).unwrap_err();
    let seek_error = history
        .seek(&run, lease, &frame, gpu, target, 0)
        .unwrap_err();
    drop(guard);
    assert_eq!(before, history_fingerprint(&history, gpu));
    eprintln!(
        "failure case=undo_seek_selection undo_error={undo_error} seek_error={seek_error} retryable=true state_unchanged=true"
    );
    history.undo(&run, lease, &frame, gpu, target).unwrap();
    history.redo(&run, lease, &frame, gpu, target).unwrap();
    eprintln!(
        "failure case=undo_seek_selection retry=undo+redo current={} records={} redo={} gpu={:?}",
        history.current_version(),
        history.records().len(),
        history.redo_len(),
        gpu.ledger().snapshot(),
    );
    run.release(lease).unwrap();
    drop(history);
    gpu.handles().wait(None).unwrap();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    let device = gpu.ledger().snapshot();
    eprintln!(
        "failure case=release host_active={} host_reserved={} gpu_active={} gpu_reserved={}",
        host.active, host.reserved, device.active, device.reserved
    );
    assert_eq!(
        (host.active, host.reserved, device.active, device.reserved),
        (0, 0, 0, 0)
    );
}

#[test]
fn sparse_spatial_delta_replays_and_stays_stable_across_undo_redo() {
    let gpu = gpu();
    adversarial_replay(&gpu);
    double_permutation_replay(&gpu);
    binding_rejection_evidence(&gpu);
    spatial_selection_failure_retry(&gpu);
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
            fnv1a(&canonical_state(&history, &run, gpu)),
            canonical_state(&history, &run, gpu),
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
            fnv1a(&canonical_state(&history, &run, gpu)),
            canonical_state(&history, &run, gpu),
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
    assert_eq!(
        valid.len(),
        14,
        "mixed fixture must retain 14 valid versions"
    );
    let top = *valid.last().unwrap();
    for version in valid.iter().copied() {
        history
            .seek(&run, lease, &frame, gpu, target, version)
            .unwrap();
        let canonical = canonical_state(&history, &run, gpu);
        hashes.insert(version, (fnv1a(&canonical), canonical));
    }
    history.seek(&run, lease, &frame, gpu, target, top).unwrap();
    let mut comparisons = 0usize;
    let mut mismatches = 0usize;
    for version in &valid {
        history
            .seek(&run, lease, &frame, gpu, target, *version)
            .unwrap();
        comparisons += 1;
        mismatches += usize::from(!compare_version(
            &mut history,
            &run,
            gpu,
            *version,
            &hashes,
            "baseline",
        ));
    }
    for round in 1..=2 {
        history.seek(&run, lease, &frame, gpu, target, top).unwrap();
        while history.current_version() != 0 {
            history.undo(&run, lease, &frame, gpu, target).unwrap();
            let version = history.current_version();
            comparisons += 1;
            mismatches += usize::from(!compare_version(
                &mut history,
                &run,
                gpu,
                version,
                &hashes,
                &format!("undo_round_{round}"),
            ));
        }
        while history.current_version() != top {
            history.redo(&run, lease, &frame, gpu, target).unwrap();
            let version = history.current_version();
            comparisons += 1;
            mismatches += usize::from(!compare_version(
                &mut history,
                &run,
                gpu,
                version,
                &hashes,
                &format!("redo_round_{round}"),
            ));
        }
    }
    for version in [top, 0, valid[valid.len() / 2], top, 0, top] {
        history
            .seek(&run, lease, &frame, gpu, target, version)
            .unwrap();
        comparisons += 1;
        mismatches += usize::from(!compare_version(
            &mut history,
            &run,
            gpu,
            version,
            &hashes,
            "jump",
        ));
    }
    for version in [3, 12, 5, 14, 0, 9, top] {
        history
            .seek(&run, lease, &frame, gpu, target, version)
            .unwrap();
        comparisons += 1;
        mismatches += usize::from(!compare_version(
            &mut history,
            &run,
            gpu,
            version,
            &hashes,
            "fixed_seed_seek",
        ));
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

fn measure_delta_case(gpu: &Gpu, len: usize, case: &str) -> (usize, usize) {
    let mut run = start_with_len(len);
    let (lease, frame) = lock(&mut run);
    let target = target();
    let source_bytes = run
        .points()
        .unwrap()
        .snapshot_at(frame.snapshot.point_version)
        .unwrap()
        .parameters
        .transforms()
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect::<Vec<_>>();
    let gpu_before = gpu.ledger().snapshot();
    let host_before = gpu.asset_store().cpu_ledger().snapshot();
    let mut history = EditCommandHistory::bind(&run, lease, &frame, gpu, target).unwrap();
    match case {
        "hide" | "logical_delete" => {
            let modifier = if case == "hide" {
                Modifier::Hide
            } else {
                Modifier::LogicalDelete
            };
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
                            scope: ModifierScope::ids([StablePointId(1)]),
                            modifier,
                        },
                        merge_key: None,
                    },
                )
                .unwrap();
        }
        "transform" => {
            history
                .execute_transform(
                    &run,
                    lease,
                    &frame,
                    gpu,
                    TransformAdjustment {
                        target,
                        modifier: ModifierId(8),
                        transform: Transform::default(),
                        selected: vec![StablePointId(1)],
                        merge_key: None,
                    },
                )
                .unwrap();
            history
                .execute_transform(
                    &run,
                    lease,
                    &frame,
                    gpu,
                    TransformAdjustment {
                        target,
                        modifier: ModifierId(8),
                        transform: Transform {
                            translation: [1., 0., 0.],
                            ..Transform::default()
                        },
                        selected: vec![StablePointId(1)],
                        merge_key: None,
                    },
                )
                .unwrap();
        }
        "crop" => {
            let first = CropVolume::boxed(
                Transform::default(),
                [100_000., 100_000., 100_000.],
                CropKeep::KeepInside,
            )
            .unwrap();
            let second = CropVolume::boxed(
                Transform {
                    translation: [1., 0., 0.],
                    ..Transform::default()
                },
                [100_000., 100_000., 100_000.],
                CropKeep::KeepInside,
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
                        node: ModifierNode::new(ModifierId(8), Modifier::Crop(first)),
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
                        modifier: ModifierId(8),
                        value: Modifier::Crop(second),
                        merge_key: None,
                    },
                )
                .unwrap();
        }
        "noise" => {
            history
                .execute_modifier(
                    &run,
                    lease,
                    &frame,
                    gpu,
                    ModifierAdjustment::Add {
                        target,
                        node: ModifierNode::new(
                            ModifierId(8),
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
                        modifier: ModifierId(8),
                        value: Modifier::NoiseRemoval(OutlierQuery::new(3., 1.)),
                        merge_key: None,
                    },
                )
                .unwrap();
        }
        _ => panic!("unknown delta measurement case {case}"),
    }
    let delta = history.deltas().last().unwrap();
    let breakdown = delta.retained_breakdown();
    let source_clone = history.state().modifiers.clone();
    assert_eq!(
        source_clone.source_identity(),
        history.state().modifiers.source_identity(),
        "evaluator clones must share PointSnapshot"
    );
    let source_after = run
        .points()
        .unwrap()
        .snapshot_at(frame.snapshot.point_version)
        .unwrap()
        .parameters
        .transforms()
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect::<Vec<_>>();
    assert_eq!(
        source_bytes, source_after,
        "source parameters changed during history"
    );
    let gpu_after = gpu.ledger().snapshot();
    let host_after = gpu.asset_store().cpu_ledger().snapshot();
    eprintln!(
        "capacity case={case} N={len} canonical_bytes={} retained_bytes={} fixed_bytes={} dynamic_bytes={} scope_bytes={} source_identity={} gpu_before=({},{}) gpu_after=({},{}) host_before=({},{}) host_after=({},{}) gpu_binding={:p} source_readback_diff=0",
        delta.encoded_len(),
        breakdown.total_bytes,
        breakdown.fixed_bytes,
        breakdown.dynamic_bytes,
        breakdown.scope_bytes,
        source_clone.source_identity(),
        gpu_before.active,
        gpu_before.reserved,
        gpu_after.active,
        gpu_after.reserved,
        host_before.active,
        host_before.reserved,
        host_after.active,
        host_after.reserved,
        gpu.handles(),
    );
    let result = (delta.encoded_len(), delta.retained_bytes());
    run.release(lease).unwrap();
    drop(history);
    gpu.handles().wait(None).unwrap();
    assert_eq!(
        (
            gpu.ledger().snapshot().active,
            gpu.ledger().snapshot().reserved
        ),
        (0, 0)
    );
    assert_eq!(
        (
            gpu.asset_store().cpu_ledger().snapshot().active,
            gpu.asset_store().cpu_ledger().snapshot().reserved,
        ),
        (0, 0)
    );
    result
}

fn one_id_delta_bytes_do_not_scale_with_point_count(gpu: &Gpu) {
    for case in ["hide", "logical_delete", "transform", "crop", "noise"] {
        let small = measure_delta_case(gpu, 16, case);
        let large = measure_delta_case(gpu, 65_536, case);
        assert_eq!(small, large, "{case} delta scaled with N");
    }
    let mut patch_sizes = Vec::new();
    for len in [16, 65_536] {
        let mut run = start_with_len(len);
        let (lease, frame) = lock(&mut run);
        let target = target();
        let mut history = EditCommandHistory::bind(&run, lease, &frame, gpu, target).unwrap();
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
        let patch = history.deltas().last().unwrap();
        assert!(matches!(
            patch.scope,
            pensieve_editor::ScopeDelta::Ids { ref added, ref removed }
                if added.is_empty() && removed == &[StablePointId(len as u64)]
        ));
        let breakdown = patch.retained_breakdown();
        patch_sizes.push((patch.encoded_len(), patch.retained_bytes()));
        eprintln!(
            "capacity case=scope_patch N={len} canonical_bytes={} retained_bytes={} fixed_bytes={} dynamic_bytes={} scope_bytes={} removed={:?} full_scope_add_retained={} scope_patch_is_sparse=true",
            patch.encoded_len(),
            breakdown.total_bytes,
            breakdown.fixed_bytes,
            breakdown.dynamic_bytes,
            breakdown.scope_bytes,
            patch.scope,
            history.deltas().first().unwrap().retained_bytes(),
        );
        run.release(lease).unwrap();
        drop(history);
        gpu.handles().wait(None).unwrap();
        assert_eq!(
            (
                gpu.ledger().snapshot().active,
                gpu.ledger().snapshot().reserved
            ),
            (0, 0)
        );
        assert_eq!(
            (
                gpu.asset_store().cpu_ledger().snapshot().active,
                gpu.asset_store().cpu_ledger().snapshot().reserved,
            ),
            (0, 0)
        );
    }
    assert_eq!(patch_sizes[0], patch_sizes[1]);
}

// Use the production command implementation and the same registered Metal device
// as the other scenarios in this binary. Only the test owns per-version snapshots.
struct Audit<'a> {
    h: EditCommandHistory,
    run: &'a Run,
    gpu: &'a Gpu,
    lease: EditLease,
    frame: EditFrame,
    baseline: EditCommandState,
    versions: BTreeMap<u64, Vec<u8>>,
}

impl<'a> Audit<'a> {
    fn new(run: &'a Run, gpu: &'a Gpu, lease: EditLease, frame: EditFrame) -> Self {
        let h = EditCommandHistory::bind(run, lease, &frame, gpu, target()).unwrap();
        let mut audit = Self {
            baseline: h.state().clone(),
            h,
            run,
            gpu,
            lease,
            frame,
            versions: BTreeMap::new(),
        };
        audit.check();
        audit
    }

    fn check(&mut self) {
        let h = &self.h;
        let records = h.records();
        assert_eq!(records.len(), h.deltas().len());
        assert_eq!(h.current_version(), h.valid_versions()[h.cursor()]);
        assert_eq!(
            h.selection().selected_ids(NODE).as_ref(),
            Some(&h.state().selected)
        );
        let bytes = canonical_state(h, self.run, self.gpu);
        let expected = self
            .versions
            .entry(h.current_version())
            .or_insert_with(|| bytes.clone());
        assert_eq!(fnv1a(&bytes), fnv1a(expected));
        assert_eq!(&bytes, expected);

        let mut state = self.baseline.clone();
        let mut version = 0;
        // Audit the redo suffix too. Rebuild words independently from stable IDs.
        for i in 0..=records.len() {
            let scene = state
                .modifiers
                .clone()
                .evaluate(self.run.points().unwrap())
                .unwrap();
            let mut words = vec![0_u32; scene.ids().len().div_ceil(32)];
            for (row, id) in scene.ids().iter().enumerate() {
                if state.selected.contains(id) {
                    words[row / 32] |= 1 << (row % 32);
                }
            }
            let replay = state_bytes(&state, self.run, &words);
            assert_eq!(replay, self.versions[&version]);
            if i == h.cursor() {
                assert_eq!(version, h.current_version());
                assert_eq!(replay, bytes);
            }
            let Some(record) = records.get(i) else { break };
            let delta = &h.deltas()[i];
            assert_eq!(delta.target, target());
            assert_eq!(record.payload_bytes, delta.encoded_len());
            assert_eq!(delta.before_stack_version, state.modifiers.stack_version());
            assert!(record.version > version);
            version = record.version;
            replay_spatial_delta(&mut state, delta, true).unwrap();
        }
    }

    fn edit(&mut self, change: ModifierAdjustment) {
        self.h
            .execute_modifier(self.run, self.lease, &self.frame, self.gpu, change)
            .unwrap();
        self.check();
    }
    fn tx(&mut self, modifier: u64, x: f32, selected: u64, merge_key: Option<u64>) {
        let adjustment = TransformAdjustment {
            modifier: ModifierId(modifier),
            selected: vec![StablePointId(selected)],
            merge_key,
            ..transform(target(), x)
        };
        self.h
            .execute_transform(self.run, self.lease, &self.frame, self.gpu, adjustment)
            .unwrap();
        self.check();
    }
    fn undo(&mut self) {
        assert!(
            self.h
                .undo(self.run, self.lease, &self.frame, self.gpu, target())
                .unwrap()
        );
        self.check();
    }
    fn round_trip(&mut self, case: &str, versions: &[u64]) {
        assert_eq!(self.h.valid_versions(), versions);
        let before = self.h.records();
        let deltas = self.h.deltas().to_vec();
        let top = canonical_state(&self.h, self.run, self.gpu);
        for &version in versions.iter().rev().skip(1) {
            self.undo();
            assert_eq!(self.h.current_version(), version);
        }
        for &version in &versions[1..] {
            assert!(
                self.h
                    .redo(self.run, self.lease, &self.frame, self.gpu, target())
                    .unwrap()
            );
            assert_eq!(self.h.current_version(), version);
            self.check();
        }
        assert_eq!(before, self.h.records());
        assert_eq!(deltas, self.h.deltas());
        assert_eq!(top, canonical_state(&self.h, self.run, self.gpu));
        let last = deltas.last().unwrap();
        let sizes: Vec<_> = before
            .iter()
            .zip(&deltas)
            .map(|(r, d)| (r.payload_bytes, d.encoded_len()))
            .collect();
        let hashes: Vec<_> = versions.iter().map(|v| fnv1a(&self.versions[v])).collect();
        eprintln!(
            "R2 case={case} versions={versions:?} record_delta_bytes={sizes:?} hashes={hashes:x?} selected={:?} nodes={:?} stack={} scope={:?} mask_removed={:?} roundtrip_and_replay=PASS",
            self.h.state().selected,
            self.h.state().modifiers.nodes(),
            self.h.state().modifiers.stack_enabled(),
            last.scope,
            last.mask.removed_ids
        );
    }
}

fn adversarial_replay(gpu: &Gpu) {
    use pensieve_editor::{EditCommandError, ModifierError, ScopeDelta};
    let target = target();
    let ids = |values: &[u64]| ModifierScope::ids(values.iter().copied().map(StablePointId));
    let add = |id, value, scope, merge_key| ModifierAdjustment::Add {
        target,
        node: ModifierNode {
            id: ModifierId(id),
            modifier: value,
            enabled: true,
            scope,
        },
        merge_key,
    };
    let scope = |id, scope, merge_key| ModifierAdjustment::SetScope {
        target,
        modifier: ModifierId(id),
        scope,
        merge_key,
    };
    for case in [
        "1a",
        "1b",
        "1c",
        "2a",
        "2b",
        "2c",
        "2d",
        "3a",
        "3b",
        "evaluation",
    ] {
        let mut run = start();
        let (lease, frame) = lock(&mut run);
        let mut a = Audit::new(&run, gpu, lease, frame);
        match case {
            "1a" | "1b" | "1c" => {
                match case {
                    "1a" => {
                        a.tx(1, 1., 1, Some(0x160));
                        a.tx(1, 2., 2, Some(0x200));
                    }
                    "1b" => {
                        a.edit(add(2, Modifier::Hide, ids(&[1]), None));
                        a.edit(scope(2, ids(&[1, 2]), None));
                    }
                    _ => a.tx(1, 1., 1, Some(1)),
                }
                let dead = a.h.current_version();
                a.undo();
                assert_eq!(a.h.redo_len(), 1);
                match case {
                    "1a" => a.tx(1, 5., 3, Some(0x160)),
                    "1b" => a.edit(scope(2, ids(&[1, 3]), None)),
                    _ => a.tx(1, 9., 9, Some(1)),
                }
                let last = a.h.deltas().last().unwrap();
                if case == "1b" {
                    assert_eq!(
                        last.scope,
                        ScopeDelta::Ids {
                            added: vec![StablePointId(3)],
                            removed: vec![]
                        }
                    );
                    assert_eq!(last.mask.removed_ids, [StablePointId(3)]);
                    assert_eq!(a.h.state().modifiers.nodes()[0].scope, ids(&[1, 3]));
                } else {
                    let (id, x) = if case == "1a" { (3, 5.) } else { (9, 9.) };
                    assert_eq!(last.selection.added_ids, [StablePointId(id)]);
                    assert_eq!(a.h.state().selected, BTreeSet::from([StablePointId(id)]));
                    assert_eq!(last.transform.as_ref().unwrap().after.translation[0], x);
                }
                assert_eq!(a.h.redo_len(), 0);
                assert!(a.h.seek(&run, lease, &a.frame, gpu, target, dead).is_err());
                a.check();
                a.round_trip(case, if case == "1c" { &[0, 2] } else { &[0, 1, 3] });
            }
            "2a" => {
                let boxed =
                    CropVolume::boxed(Transform::default(), [5.; 3], CropKeep::KeepInside).unwrap();
                let sphere =
                    CropVolume::sphere(Transform::default(), 1.5, CropKeep::KeepOutside).unwrap();
                a.edit(add(10, Modifier::Crop(boxed), ModifierScope::All, Some(42)));
                a.edit(ModifierAdjustment::Update {
                    target,
                    modifier: ModifierId(10),
                    value: Modifier::Crop(sphere),
                    merge_key: Some(42),
                });
                assert_eq!(
                    a.h.state().modifiers.nodes()[0].modifier,
                    Modifier::Crop(sphere)
                );
                a.round_trip(case, &[0, 1, 2]);
            }
            "2b" | "2c" | "2d" => {
                let group = match case {
                    "2b" => 42,
                    "2c" => {
                        a.edit(add(10, Modifier::Hide, ModifierScope::All, None));
                        99
                    }
                    _ => 55,
                };
                a.h.begin_transaction(&run, lease, &a.frame, target, group)
                    .unwrap();
                match case {
                    "2b" => {
                        a.edit(add(
                            10,
                            Modifier::Transform(transform(target, 1.).transform),
                            ModifierScope::All,
                            None,
                        ));
                        a.tx(10, 5., 1, None);
                        assert_eq!(
                            a.h.state().modifiers.nodes()[0].modifier,
                            Modifier::Transform(transform(target, 5.).transform)
                        );
                        assert_eq!(a.h.state().selected, BTreeSet::from([StablePointId(1)]));
                    }
                    "2c" => {
                        a.edit(ModifierAdjustment::SetEnabled {
                            target,
                            modifier: ModifierId(10),
                            enabled: false,
                            merge_key: None,
                        });
                        assert!(!a.h.state().modifiers.nodes()[0].enabled);
                        a.edit(ModifierAdjustment::Remove {
                            target,
                            modifier: ModifierId(10),
                            merge_key: None,
                        });
                        assert!(a.h.state().modifiers.nodes().is_empty());
                    }
                    _ => {
                        a.edit(add(0, Modifier::Hide, ModifierScope::All, None));
                        a.edit(ModifierAdjustment::SetStackEnabled {
                            target,
                            enabled: false,
                            merge_key: None,
                        });
                        assert_eq!(a.h.deltas()[0].modifier, Some(ModifierId(0)));
                        assert_eq!(a.h.deltas()[1].modifier, None);
                        assert!(!a.h.state().modifiers.stack_enabled());
                        assert_eq!(a.h.state().modifiers.nodes()[0].id, ModifierId(0));
                    }
                }
                a.h.end_transaction(&run, lease, &a.frame, target).unwrap();
                a.round_trip(
                    case,
                    if case == "2c" {
                        &[0, 1, 2, 3]
                    } else {
                        &[0, 1, 2]
                    },
                );
            }
            "3a" | "3b" => {
                let (id, key, first, middle, last) = if case == "3a" {
                    (
                        20,
                        Some(77),
                        ModifierScope::All,
                        ids(&[1, 2]),
                        ids(&[1, 2, 3]),
                    )
                } else {
                    (
                        21,
                        Some(88),
                        ids(&[1, 2]),
                        ids(&[1, 2, 3]),
                        ModifierScope::All,
                    )
                };
                a.edit(add(id, Modifier::Hide, first.clone(), None));
                a.edit(scope(id, middle, key));
                a.edit(scope(id, last.clone(), key));
                let delta = &a.h.deltas()[1];
                assert_eq!(delta.scope, ScopeDelta::between(Some(&first), Some(&last)));
                assert_eq!(a.h.state().modifiers.nodes()[0].scope, last);
                let changed = if case == "3a" {
                    &delta.mask.added_ids
                } else {
                    &delta.mask.removed_ids
                };
                let expected: Vec<_> = (if case == "3a" { 4..=16 } else { 3..=16 })
                    .map(StablePointId)
                    .collect();
                assert_eq!(changed, &expected);
                for positions in [&delta.mask.before_positions, &delta.mask.after_positions] {
                    assert_eq!(
                        positions,
                        &expected
                            .iter()
                            .map(|&id| (id, id.0 as usize - 1))
                            .collect::<Vec<_>>()
                    );
                }
                a.round_trip(case, &[0, 1, 3]);
            }
            _ => {
                // Each scale is valid. The seventh cumulative scale overflows f32.
                for i in 1..=7 {
                    let mut step = transform(target, 0.);
                    step.modifier = ModifierId(i);
                    step.transform.scale = [1e6; 3];
                    let calls = gpu.ledger().snapshot().create_calls;
                    let result = a.h.execute_transform(&run, lease, &a.frame, gpu, step);
                    if i == 7 {
                        assert!(matches!(
                            result,
                            Err(EditCommandError::Modifier(ModifierError::EvaluationFailed))
                        ));
                        assert_eq!(calls, gpu.ledger().snapshot().create_calls);
                        assert_eq!(a.h.current_version(), 6);
                        eprintln!("R2 evaluation error={result:?} delta_creates=0");
                    } else {
                        result.unwrap();
                    }
                    a.check();
                }
            }
        }
        drop(a);
        run.release(lease).unwrap();
    }
    gpu.handles().wait(None).unwrap();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    let device = gpu.ledger().snapshot();
    let ledger = [device.active, device.reserved, host.active, host.reserved];
    assert_eq!(ledger, [0; 4]);
    eprintln!("R2 adversarial cases=9 gpu_host={ledger:?}");
}
