#![cfg(target_os = "macos")]

use pensieve_application::{
    TrainingConfig,
    editing::{EditKind, EditScheduler},
};
use pensieve_editor::{
    outlier::{NeighborhoodStat, OutlierQuery, select_cpu},
    selection::{Operation, SelectionSet},
};
use pensieve_engine::{PackedGaussians, editing::TrainingRows};
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::EvaluatedScene;
use pensieve_scene::modifiers::{
    CropKeep, CropVolume, Modifier, ModifierEvaluator, ModifierId, ModifierNode, ModifierScope,
    Transform,
};
use pensieve_scene::{AssetId, AssetPoints, Mask, PointRef, SceneNodeId, StablePointId};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

type Run = EditScheduler<(), (), ()>;
const ASSET: AssetId = AssetId(150);
const NODE_A: SceneNodeId = SceneNodeId(0x150a);
const NODE_B: SceneNodeId = SceneNodeId(0x150b);

fn model(count: usize) -> PackedGaussians {
    let mut transforms = Vec::with_capacity(count * 10);
    let mut sh = Vec::with_capacity(count * 3);
    for row in 0..count {
        let x = match row {
            0 => 0.,
            1 => 0.5,
            2 => 1.,
            _ => row as f32 * 2.,
        };
        transforms.extend([x, 0., 0., 1., 0., 0., 0., 0., 0., 0.]);
        sh.extend([0.; 3]);
    }
    PackedGaussians::from_parts(count, 1, transforms, sh, vec![0.; count]).unwrap()
}

fn model_at(xs: &[f32]) -> PackedGaussians {
    let mut transforms = Vec::with_capacity(xs.len() * 10);
    let mut sh = Vec::with_capacity(xs.len() * 3);
    for &x in xs {
        transforms.extend([x, 0., 0., 1., 0., 0., 0., 0., 0., 0.]);
        sh.extend([0.; 3]);
    }
    PackedGaussians::from_parts(xs.len(), 1, transforms, sh, vec![0.; xs.len()]).unwrap()
}

fn packed_bytes(parameters: &PackedGaussians) -> Vec<u8> {
    parameters
        .transforms()
        .iter()
        .chain(parameters.sh())
        .chain(parameters.opacity_logits())
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn evaluated_model_with_last_cluster_point(count: usize) -> PackedGaussians {
    let mut transforms = Vec::with_capacity(count * 10);
    let mut sh = Vec::with_capacity(count * 3);
    for row in 0..count {
        let x = if row + 1 == count {
            0.25
        } else {
            match row {
                0 => 0.,
                1 => 0.5,
                2 => 1.,
                _ => row as f32 * 2.,
            }
        };
        transforms.extend([x, 0., 0., 1., 0., 0., 0., 0., 0., 0.]);
        sh.extend([0.; 3]);
    }
    PackedGaussians::from_parts(count, 1, transforms, sh, vec![0.; count]).unwrap()
}

fn run(count: usize, hidden_row: Option<usize>) -> Run {
    let mut points = AssetPoints::fresh(ASSET, model(count)).unwrap();
    if let Some(row) = hidden_row {
        let version = points.version();
        let point = points.point_at(version, row).unwrap();
        points.set_mask(point, Mask::Visibility, false).unwrap();
    }
    EditScheduler::start(
        TrainingConfig {
            max_steps: 10,
            ..Default::default()
        },
        points,
        TrainingRows {
            optimizer_generation: 0,
            statistics_generation: 0,
            rows: vec![Default::default(); count],
        },
    )
    .unwrap()
}

fn run_at(xs: &[f32], hidden_row: Option<usize>) -> Run {
    let mut points = AssetPoints::fresh(ASSET, model_at(xs)).unwrap();
    if let Some(row) = hidden_row {
        let version = points.version();
        let point = points.point_at(version, row).unwrap();
        points.set_mask(point, Mask::Visibility, false).unwrap();
    }
    EditScheduler::start(
        TrainingConfig {
            max_steps: 10,
            ..Default::default()
        },
        points,
        TrainingRows {
            optimizer_generation: 0,
            statistics_generation: 0,
            rows: vec![Default::default(); xs.len()],
        },
    )
    .unwrap()
}

static GPU: OnceLock<Mutex<Gpu>> = OnceLock::new();

fn gpu() -> MutexGuard<'static, Gpu> {
    GPU.get_or_init(|| {
        let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
        let handles = pollster::block_on(source.open()).unwrap();
        assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
        Mutex::new(Gpu::register(handles).unwrap())
    })
    .lock()
    .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn lock(
    run: &mut Run,
) -> (
    pensieve_application::editing::EditLease,
    pensieve_application::editing::EditFrame,
) {
    let request = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(request).unwrap();
    let lease = run.acquire(request).unwrap();
    (lease, run.preview().unwrap())
}

fn reference_stats(points: &[f32], visible: &[bool], radius: f64) -> Vec<NeighborhoodStat> {
    let mut stats = Vec::new();
    for row in 0..points.len() {
        if !visible[row] {
            continue;
        }
        let mut count = 0;
        for other in 0..points.len() {
            if row != other
                && visible[other]
                && (f64::from(points[row]) - f64::from(points[other])).abs() <= radius
            {
                count += 1;
            }
        }
        stats.push(NeighborhoodStat {
            id: StablePointId(row as u64 + 1),
            neighbor_count: count,
        });
    }
    stats
}

fn reference_3d(
    parameters: &PackedGaussians,
    visible: &[bool],
    ids: &[StablePointId],
    radius: f64,
    min_neighbors: u32,
) -> (Vec<u32>, Vec<NeighborhoodStat>) {
    let mut words = vec![0; parameters.len().div_ceil(32)];
    let mut stats = Vec::new();
    for row in 0..parameters.len() {
        if !visible[row] {
            continue;
        }
        let a = &parameters.transforms()[row * 10..row * 10 + 3];
        let mut count = 0;
        for (other, &other_visible) in visible.iter().enumerate().take(parameters.len()) {
            if row == other || !other_visible {
                continue;
            }
            let b = &parameters.transforms()[other * 10..other * 10 + 3];
            let dx = f64::from(a[0]) - f64::from(b[0]);
            let dy = f64::from(a[1]) - f64::from(b[1]);
            let dz = f64::from(a[2]) - f64::from(b[2]);
            if dx.mul_add(dx, dy.mul_add(dy, dz * dz)) <= radius * radius {
                count += 1;
            }
        }
        stats.push(NeighborhoodStat {
            id: ids[row],
            neighbor_count: count,
        });
        if count < min_neighbors {
            words[row / 32] |= 1 << (row % 32);
        }
    }
    stats.sort_unstable_by_key(|stat| stat.id);
    if let Some(last) = words.last_mut() {
        *last &= u32::MAX >> ((32 - parameters.len() % 32) % 32);
    }
    (words, stats)
}

fn assert_reference(
    label: &str,
    result: &pensieve_editor::outlier::OutlierSelection,
    parameters: &PackedGaussians,
    visible: &[bool],
    ids: &[StablePointId],
    query: OutlierQuery,
) {
    let (expected_words, expected_stats) = reference_3d(
        parameters,
        visible,
        ids,
        f64::from(query.radius),
        query.min_neighbors as u32,
    );
    let actual_ids: Vec<_> = result
        .stats()
        .iter()
        .filter(|stat| stat.neighbor_count < query.min_neighbors as u32)
        .map(|stat| stat.id)
        .collect();
    let expected_ids: Vec<_> = expected_stats
        .iter()
        .filter(|stat| stat.neighbor_count < query.min_neighbors as u32)
        .map(|stat| stat.id)
        .collect();
    let mismatches = result
        .stats()
        .iter()
        .zip(expected_stats.iter())
        .filter(|(actual, expected)| actual != expected)
        .count()
        + usize::from(result.words() != expected_words);
    eprintln!(
        "outlier_id_check label={label} rows={} radius={} min_neighbors={} visible={} stats={:?} expected_stats={:?} hits={:?} expected_hits={:?} mismatches={mismatches}",
        parameters.len(),
        query.radius,
        query.min_neighbors,
        visible.iter().filter(|&&v| v).count(),
        result.stats(),
        expected_stats,
        actual_ids,
        expected_ids,
    );
    assert_eq!(result.words(), expected_words, "{label} bitmap mismatch");
    assert_eq!(
        result.stats(),
        expected_stats,
        "{label} stable-ID stats mismatch"
    );
}

fn evaluate(
    points: &AssetPoints,
    nodes: impl IntoIterator<Item = ModifierNode>,
) -> Arc<EvaluatedScene> {
    let mut evaluator = ModifierEvaluator::new(points);
    for node in nodes {
        evaluator.add(node).unwrap();
    }
    Arc::new(evaluator.evaluate(points).unwrap())
}

fn visible_for(source: &pensieve_application::picking::LockedInstance<'_>) -> Vec<bool> {
    let input = source.input();
    (0..input.points.parameters().len())
        .map(|row| {
            input.points.masks().get(Mask::Visibility, row) == Ok(true)
                && source.evaluated().is_none_or(|scene| scene.is_visible(row))
        })
        .collect()
}

fn ids_for(source: &pensieve_application::picking::LockedInstance<'_>) -> Vec<StablePointId> {
    let input = source.input();
    (0..input.points.parameters().len())
        .map(|row| input.points.point_at(input.version, row).unwrap().id)
        .collect()
}

#[test]
fn outlier_selection_metal_replays_and_combines_real_bitmaps() {
    let gpu = gpu();
    let mut run = run(4097, Some(3));
    let original_version = run.points().unwrap().version();
    let original_transforms: Vec<_> = run
        .points()
        .unwrap()
        .parameters()
        .transforms()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let original_sh: Vec<_> = run
        .points()
        .unwrap()
        .parameters()
        .sh()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let original_opacity: Vec<_> = run
        .points()
        .unwrap()
        .parameters()
        .opacity_logits()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let (lease, frame) = lock(&mut run);
    let source_a = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let snapshot = run.points().unwrap().snapshot_at(original_version).unwrap();
    let evaluated = EvaluatedScene::new(
        Arc::new(snapshot),
        1,
        Some(Arc::new(evaluated_model_with_last_cluster_point(4097))),
    )
    .unwrap();
    let source_b = run
        .pick_instance(lease, &frame, NODE_B)
        .unwrap()
        .with_evaluated(Arc::new(evaluated))
        .unwrap();
    let mut set = SelectionSet::default();
    set.replace_ids(&gpu, &source_a, []).unwrap();
    set.replace_ids(&gpu, &source_b, []).unwrap();

    let query = OutlierQuery::new(1., 1.);
    let result = set
        .apply_outlier_select(&gpu, &source_a, query, Operation::Replace)
        .unwrap();
    assert_eq!(result.rows(), 4097);
    assert_eq!(
        result.replay(),
        set.outlier_selection(NODE_A).unwrap().replay()
    );
    assert_eq!(result.words(), set.read_words(&gpu, NODE_A).unwrap());
    assert_eq!(result.words().last().copied().unwrap() & !1, 0);
    assert_eq!(result.stats().len(), 4096);
    assert_eq!(result.stats()[0].neighbor_count, 2);
    assert_eq!(result.stats()[1].neighbor_count, 2);
    assert_eq!(result.stats()[2].neighbor_count, 2);
    assert_eq!(result.stats()[3].neighbor_count, 0);

    set.replace_ids(&gpu, &source_a, [StablePointId(5)])
        .unwrap();
    let empty = set
        .apply_outlier_select(&gpu, &source_a, OutlierQuery::new(1., 0.), Operation::Union)
        .unwrap();
    assert_eq!(empty.count(), 0);
    let mut expected_one = vec![0; 129];
    expected_one[0] = 1 << 4;
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), expected_one);
    set.apply_outlier_select(
        &gpu,
        &source_a,
        OutlierQuery::new(1., 0.),
        Operation::Subtract,
    )
    .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), expected_one);
    set.apply_outlier_select(
        &gpu,
        &source_a,
        OutlierQuery::new(1., 0.),
        Operation::Intersect,
    )
    .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), vec![0; 129]);
    set.apply_outlier_select(
        &gpu,
        &source_a,
        OutlierQuery::new(1., 0.),
        Operation::Replace,
    )
    .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), vec![0; 129]);
    set.replace_ids(&gpu, &source_a, [StablePointId(5)])
        .unwrap();
    set.apply_outlier_select(&gpu, &source_a, query, Operation::Union)
        .unwrap();
    let mut union_expected = result.words().to_vec();
    union_expected[0] |= 1 << 4;
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), union_expected);
    set.replace_ids(&gpu, &source_a, [StablePointId(5)])
        .unwrap();
    set.apply_outlier_select(&gpu, &source_a, query, Operation::Subtract)
        .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), vec![0; 129]);
    let selected_ids = result
        .stats()
        .iter()
        .filter(|stat| stat.neighbor_count < 1)
        .map(|stat| stat.id)
        .collect::<Vec<_>>();
    set.replace_ids(&gpu, &source_a, selected_ids).unwrap();
    set.apply_outlier_select(&gpu, &source_a, query, Operation::Intersect)
        .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), result.words());
    set.clear(&gpu, &source_a).unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), vec![0; 129]);

    let peer = set
        .apply_outlier_select(
            &gpu,
            &source_b,
            OutlierQuery::new(0.5, 1.),
            Operation::Replace,
        )
        .unwrap();
    assert!(peer.count() > 0);
    assert_eq!(
        peer.stats()
            .iter()
            .find(|stat| stat.id == StablePointId(4097))
            .unwrap()
            .neighbor_count,
        2
    );
    let before_words = set.read_words(&gpu, NODE_B).unwrap();
    assert_eq!(before_words, peer.words());
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), vec![0; 129]);
    let before_ledger = gpu.ledger().snapshot();
    assert!(
        set.apply_outlier_select(
            &gpu,
            &source_b,
            OutlierQuery::new(f32::NAN, 1.),
            Operation::Replace,
        )
        .is_err()
    );
    assert_eq!(
        gpu.ledger().snapshot().create_calls,
        before_ledger.create_calls
    );
    assert_eq!(set.read_words(&gpu, NODE_B).unwrap(), before_words);

    let points = run.points().unwrap().parameters();
    let mut visible = vec![true; points.len()];
    visible[3] = false;
    let ids: Vec<_> = (1..=points.len() as u64).map(StablePointId).collect();
    let cpu = select_cpu(points, &visible, &ids, query).unwrap();
    assert_eq!(cpu.words(), result.words());
    let x: Vec<_> = (0..points.len())
        .map(|row| points.transforms()[row * 10])
        .collect();
    assert_eq!(result.stats(), reference_stats(&x, &visible, 1.));
    let after = run.points().unwrap();
    assert_eq!(after.version(), original_version);
    assert_eq!(
        after
            .parameters()
            .transforms()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        original_transforms
    );
    assert_eq!(
        after
            .parameters()
            .sh()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        original_sh
    );
    assert_eq!(
        after
            .parameters()
            .opacity_logits()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        original_opacity
    );
    drop((set, source_a, source_b));
    drop(run);
    gpu.handles().wait(None).unwrap();
    let ledger = gpu.ledger().snapshot();
    eprintln!(
        "outlier_metal hits={} rows={} tail={:#010x} stats={} create_calls={} active={} reserved={}",
        result.count(),
        result.rows(),
        result.words().last().copied().unwrap(),
        result.stats().len(),
        ledger.create_calls,
        ledger.active,
        ledger.reserved
    );
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
}

#[test]
fn outlier_selection_matches_independent_ids_through_real_modifiers() {
    let mut gpu = gpu();
    let xs = [0., 0.5, 0.9, 3., -3., -10.];
    let query = OutlierQuery::new(1., 2.);
    let mut run = run_at(&xs, None);
    let (scenarios, original_bytes) = {
        let points = run.points().unwrap();
        let translated = {
            let mut node =
                ModifierNode::new(ModifierId(1), Modifier::translate([0.2, 0., 0.]).unwrap());
            node.scope = ModifierScope::ids([StablePointId(3)]);
            evaluate(points, [node])
        };
        let mut crop_stack = ModifierEvaluator::new(points);
        crop_stack
            .add(ModifierNode::new(
                ModifierId(2),
                Modifier::Crop(
                    CropVolume::boxed(Transform::default(), [0.75, 10., 10.], CropKeep::KeepInside)
                        .unwrap(),
                ),
            ))
            .unwrap();
        let crop_on = Arc::new(crop_stack.evaluate(points).unwrap());
        crop_stack.set_enabled(ModifierId(2), false).unwrap();
        let crop_off = Arc::new(crop_stack.evaluate(points).unwrap());
        let mut hide_stack = ModifierEvaluator::new(points);
        let mut hide = ModifierNode::new(ModifierId(3), Modifier::hide());
        hide.scope = ModifierScope::ids([StablePointId(3)]);
        hide_stack.add(hide).unwrap();
        let hide_on = Arc::new(hide_stack.evaluate(points).unwrap());
        hide_stack.set_enabled(ModifierId(3), false).unwrap();
        let hide_off = Arc::new(hide_stack.evaluate(points).unwrap());
        let mut delete_stack = ModifierEvaluator::new(points);
        let mut delete = ModifierNode::new(ModifierId(4), Modifier::logical_delete());
        delete.scope = ModifierScope::ids([StablePointId(3)]);
        delete_stack.add(delete).unwrap();
        let delete_on = Arc::new(delete_stack.evaluate(points).unwrap());
        delete_stack.set_enabled(ModifierId(4), false).unwrap();
        let delete_off = Arc::new(delete_stack.evaluate(points).unwrap());
        let source_bytes = packed_bytes(points.parameters());
        (
            vec![
                ("source", None),
                ("evaluated-translate", Some(translated)),
                ("crop-on", Some(crop_on)),
                ("crop-off", Some(crop_off)),
                ("hide-on", Some(hide_on)),
                ("hide-off", Some(hide_off)),
                ("logical-delete-on", Some(delete_on)),
                ("logical-delete-off", Some(delete_off)),
            ],
            source_bytes,
        )
    };
    let gpu_asset = gpu.upload_asset(ASSET, &original_bytes).unwrap();
    gpu.handles().wait(Some(gpu_asset)).unwrap();
    let resident_before = gpu.read_asset_bytes(ASSET).unwrap();
    assert_eq!(resident_before, original_bytes);
    eprintln!(
        "gpu_source_readback phase=before bytes={} differences=0",
        resident_before.len()
    );
    let (lease, frame) = lock(&mut run);
    let mut set = SelectionSet::default();
    for (label, evaluated) in scenarios {
        let source = run.pick_instance(lease, &frame, NODE_A).unwrap();
        let source = match evaluated {
            Some(scene) => source.with_evaluated(scene).unwrap(),
            None => source,
        };
        let input = source.input();
        let parameters = source
            .evaluated()
            .map_or_else(|| input.points.parameters(), EvaluatedScene::parameters);
        let visible = visible_for(&source);
        let ids = ids_for(&source);
        set.replace_ids(&gpu, &source, []).unwrap();
        let result = set
            .apply_outlier_select(&gpu, &source, query, Operation::Replace)
            .unwrap();
        assert_reference(label, &result, parameters, &visible, &ids, query);
        assert_eq!(result.replay().radius_bits, query.radius.to_bits());
        assert_eq!(
            result.replay().min_neighbors_bits,
            query.min_neighbors.to_bits()
        );
    }

    let source = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let first = set
        .apply_outlier_select(&gpu, &source, query, Operation::Replace)
        .unwrap();
    let changed_query = OutlierQuery::new(0.5, 2.);
    let changed = set
        .apply_outlier_select(&gpu, &source, changed_query, Operation::Replace)
        .unwrap();
    assert_ne!(changed.words(), first.words());
    let restored = set
        .apply_outlier_select(&gpu, &source, query, Operation::Replace)
        .unwrap();
    assert_eq!(restored.replay(), first.replay());
    assert_eq!(restored.stats(), first.stats());
    eprintln!(
        "outlier_replay_restore rows={} changed_hits={} restored_hits={} stats={} mismatches=0",
        restored.rows(),
        changed.count(),
        restored.count(),
        restored.stats().len()
    );
    drop(source);
    drop(set);
    run.release(lease).unwrap();

    let mut masked_run = run_at(&xs, Some(2));
    let (masked_lease, masked_frame) = lock(&mut masked_run);
    let masked_source = masked_run
        .pick_instance(masked_lease, &masked_frame, NODE_A)
        .unwrap();
    let masked_input = masked_source.input();
    let masked_parameters = masked_input.points.parameters();
    let masked_visible = visible_for(&masked_source);
    let masked_ids = ids_for(&masked_source);
    let mut masked_set = SelectionSet::default();
    masked_set.replace_ids(&gpu, &masked_source, []).unwrap();
    let masked_result = masked_set
        .apply_outlier_select(&gpu, &masked_source, query, Operation::Replace)
        .unwrap();
    assert_reference(
        "raw-visibility-hidden",
        &masked_result,
        masked_parameters,
        &masked_visible,
        &masked_ids,
        query,
    );
    eprintln!(
        "outlier_raw_mask rows={} visible={} hidden_id=3 hits={} mismatches=0",
        masked_result.rows(),
        masked_visible.iter().filter(|&&visible| visible).count(),
        masked_result.count()
    );
    drop(masked_source);
    drop(masked_set);
    masked_run.release(masked_lease).unwrap();
    let resident_after = gpu.read_asset_bytes(ASSET).unwrap();
    let differences = resident_before
        .iter()
        .zip(&resident_after)
        .filter(|(before, after)| before != after)
        .count()
        + resident_before.len().abs_diff(resident_after.len());
    eprintln!(
        "gpu_source_readback phase=after bytes={} differences={differences}",
        resident_after.len()
    );
    assert_eq!(differences, 0);
    gpu.release_asset(ASSET).unwrap();
    gpu.handles().wait(None).unwrap();
    gpu.collect_assets();
    let ledger = gpu.ledger().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
}

#[test]
fn outlier_selection_rejects_invalid_and_stale_requests_before_gpu_publish() {
    let gpu = gpu();
    let mut run = run_at(&[0., 0.5, 0.9, 3.], None);
    let (lease, frame) = lock(&mut run);
    let source = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let mut set = SelectionSet::default();
    set.replace_ids(&gpu, &source, [StablePointId(1)]).unwrap();
    let before_words = set.read_words(&gpu, NODE_A).unwrap();
    let before_stats = set.outlier_stats(NODE_A).map(<[_]>::to_vec);
    for query in [
        OutlierQuery::new(0., 1.),
        OutlierQuery::new(-1., 1.),
        OutlierQuery::new(f32::NAN, 1.),
        OutlierQuery::new(f32::INFINITY, 1.),
        OutlierQuery::new(f32::NEG_INFINITY, 1.),
        OutlierQuery::new(1., -1.),
        OutlierQuery::new(1., f32::NAN),
        OutlierQuery::new(1., f32::INFINITY),
        OutlierQuery::new(1., 1.5),
    ] {
        let before_attempt = gpu.ledger().snapshot();
        let error = set
            .apply_outlier_select(&gpu, &source, query, Operation::Replace)
            .unwrap_err();
        eprintln!("outlier_reject query={query:?} error={error}");
        assert!(error.to_string().contains("outlier selection rejected"));
        assert_eq!(
            gpu.ledger().snapshot().create_calls,
            before_attempt.create_calls
        );
        assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), before_words);
        assert_eq!(set.outlier_stats(NODE_A).map(<[_]>::to_vec), before_stats);
    }
    drop(source);
    run.release(lease).unwrap();

    let expired_before = gpu.ledger().snapshot();
    let expired_error = match run.pick_instance(lease, &frame, NODE_A) {
        Ok(_) => panic!("expired lease unexpectedly accepted"),
        Err(error) => error,
    };
    assert!(expired_error.to_string().contains("StaleLease"));
    assert_eq!(
        gpu.ledger().snapshot().create_calls,
        expired_before.create_calls
    );
    eprintln!("outlier_reject expired_lease error={expired_error} delta_creates=0");

    let request = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(request).unwrap();
    let new_lease = run.acquire(request).unwrap();
    let new_frame = run.preview().unwrap();
    let stale = run.pick_instance(new_lease, &new_frame, NODE_A).unwrap();
    let stale_error = set
        .apply_outlier_select(&gpu, &stale, OutlierQuery::new(1., 1.), Operation::Replace)
        .unwrap_err();
    assert!(stale_error.to_string().contains("StaleFrame"));
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), before_words);
    assert_eq!(set.outlier_stats(NODE_A).map(<[_]>::to_vec), before_stats);
    eprintln!("outlier_reject stale_frame error={stale_error} delta_creates=0");
    drop(stale);
    let wrong_instance = run.pick_instance(new_lease, &new_frame, NODE_B).unwrap();
    let wrong_instance_before = gpu.ledger().snapshot();
    let wrong_instance_error = set
        .apply_outlier_select(
            &gpu,
            &wrong_instance,
            OutlierQuery::new(1., 1.),
            Operation::Replace,
        )
        .unwrap_err();
    assert!(wrong_instance_error.to_string().contains("StaleFrame"));
    assert_eq!(
        gpu.ledger().snapshot().create_calls,
        wrong_instance_before.create_calls
    );
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), before_words);
    assert_eq!(set.outlier_stats(NODE_A).map(<[_]>::to_vec), before_stats);
    eprintln!("outlier_reject wrong_instance error={wrong_instance_error} delta_creates=0");
    drop(wrong_instance);
    run.release(new_lease).unwrap();

    let delete_request = run.request_edit(EditKind::Delete).unwrap();
    run.confirm_pause(delete_request).unwrap();
    let delete_lease = run.acquire(delete_request).unwrap();
    let delete_frame = run.preview().unwrap();
    let delete_version = run.points().unwrap().version();
    let deleted = run.points().unwrap().point_at(delete_version, 0).unwrap();
    let deleted_ref = PointRef {
        version: delete_version,
        id: deleted.id,
    };
    run.commit(
        delete_lease,
        &delete_frame,
        &[deleted_ref],
        &pensieve_core::Cancellation::default(),
    )
    .unwrap();
    run.release(delete_lease).unwrap();
    let topology_request = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(topology_request).unwrap();
    let topology_lease = run.acquire(topology_request).unwrap();
    let topology_frame = run.preview().unwrap();
    let topology_source = run
        .pick_instance(topology_lease, &topology_frame, NODE_A)
        .unwrap();
    let topology_before = gpu.ledger().snapshot();
    let topology_error = set
        .apply_outlier_select(
            &gpu,
            &topology_source,
            OutlierQuery::new(1., 1.),
            Operation::Replace,
        )
        .unwrap_err();
    assert!(topology_error.to_string().contains("StaleFrame"));
    assert_eq!(
        gpu.ledger().snapshot().create_calls,
        topology_before.create_calls
    );
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), before_words);
    eprintln!("outlier_reject topology_change error={topology_error} delta_creates=0");
    drop(topology_source);
    run.release(topology_lease).unwrap();

    let mut other_run = run_at(&[0., 0.5, 0.9, 3.], None);
    let (other_lease, other_frame) = lock(&mut other_run);
    let other_source = other_run
        .pick_instance(other_lease, &other_frame, NODE_A)
        .unwrap();
    let wrong_scene = {
        let changed = AssetPoints::fresh(AssetId(999), model_at(&[0., 0.5, 0.9, 3.])).unwrap();
        let snapshot = changed.snapshot_at(changed.version()).unwrap();
        Arc::new(EvaluatedScene::new(Arc::new(snapshot), 1, None).unwrap())
    };
    let wrong_error = match other_source.with_evaluated(wrong_scene) {
        Ok(_) => panic!("wrong asset scene unexpectedly accepted"),
        Err(error) => error,
    };
    assert!(wrong_error.to_string().contains("StaleFrame"));
    eprintln!("outlier_reject wrong_asset error={wrong_error} delta_creates=0");
    drop(set);
    other_run.release(other_lease).unwrap();
    let ledger = gpu.ledger().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
}

#[path = "outlier_select_metal/focused.rs"]
mod focused;
