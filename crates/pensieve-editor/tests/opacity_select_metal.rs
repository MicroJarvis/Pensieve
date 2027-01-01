#![cfg(target_os = "macos")]

use pensieve_application::{
    TrainingConfig,
    editing::{EditError, EditFrame, EditKind, EditLease, EditScheduler},
    picking::LockedInstance,
};
use pensieve_editor::{
    CropKeep, CropVolume, Modifier, ModifierEvaluator, ModifierId, ModifierNode, ModifierScope,
    Transform,
    selection::{Operation, SelectionSet},
};
use pensieve_engine::{
    PackedGaussians,
    editing::{TrainingRow, TrainingRows},
};
use pensieve_gpu::{
    Budget, Gpu, OpacitySelectError, OpacitySelectQuery as Query, Source,
    opacity_select::select_cpu,
};
use pensieve_scene::{AssetId, AssetPoints, EditMasks, EvaluatedScene, Mask, SceneNodeId};
use std::sync::Arc;

type Run = EditScheduler<(), (), ()>;
const ASSET: AssetId = AssetId(149);
const NODE_A: SceneNodeId = SceneNodeId(0x1_0000_0001);
const NODE_B: SceneNodeId = SceneNodeId(0x2_0000_0001);

fn model(logits: &[f32]) -> PackedGaussians {
    let mut transforms = Vec::with_capacity(logits.len() * 10);
    for row in 0..logits.len() {
        transforms.extend([row as f32, 0., 1., 1., 0., 0., 0., 0., 0., 0.]);
    }
    PackedGaussians::from_parts(
        logits.len(),
        1,
        transforms,
        vec![0.; logits.len() * 3],
        logits.to_vec(),
    )
    .unwrap()
}

fn start(points: AssetPoints) -> Run {
    let n = points.parameters().len();
    Run::start(
        TrainingConfig {
            max_steps: 10,
            ..Default::default()
        },
        points,
        TrainingRows {
            rows: vec![TrainingRow::default(); n],
            optimizer_generation: 0,
            statistics_generation: 0,
        },
    )
    .unwrap()
}

fn lock(run: &mut Run) -> (EditLease, EditFrame) {
    let request = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(request).unwrap();
    let lease = run.acquire(request).unwrap();
    (lease, run.preview().unwrap())
}

// Compare every ID, every bitmap word (including tail padding), and an
// independent expectation. The returned hit mask precedes the set operation.
fn assert_selection(set: &SelectionSet, gpu: &Gpu, source: &LockedInstance<'_>, expected: &[u32]) {
    let input = source.input();
    let ids = set.selected(source).unwrap();
    let mut packed = vec![0u32; input.points.parameters().len().div_ceil(32)];
    for row in 0..input.points.parameters().len() {
        let id = input.points.point_at(input.version, row).unwrap().id;
        if ids.contains(&id) {
            packed[row / 32] |= 1 << (row % 32);
        }
    }
    assert_eq!(
        packed
            .iter()
            .map(|v| v.count_ones() as usize)
            .sum::<usize>(),
        ids.len()
    );
    assert_eq!(packed, expected);
    assert_eq!(set.read_words(gpu, input.node).unwrap(), packed);
}

fn operations(gpu: &Gpu) {
    // Overlapping hits, 128 full words and one live tail bit.
    let logits: Vec<_> = (0..4097)
        .map(|i| [-2.1972246, 0., 2.1972246, 20.][i % 4])
        .collect();
    let mut run = start(AssetPoints::fresh(ASSET, model(&logits)).unwrap());
    let (lease, frame) = lock(&mut run);
    let a = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let b = run.pick_instance(lease, &frame, NODE_B).unwrap();
    let mut set = SelectionSet::default();
    set.sync(gpu, &a).unwrap();
    set.sync(gpu, &b).unwrap();
    let words = |nibble: u32| {
        let mut values = vec![nibble * 0x1111_1111; 128];
        values.push(nibble & 1);
        values
    };
    let seed = Query::new(-0., 0.5);
    let hit = Query::new(0.5, 0.9);
    let miss = Query::new(0.3, 0.4);
    let peer = words(8);
    set.apply_opacity_select(gpu, &b, Query::new(1., 1.), Operation::Replace)
        .unwrap();
    assert_selection(&set, gpu, &b, &peer);
    let visible = vec![true; logits.len()];
    for (op, nonempty, empty) in [
        (Operation::Replace, 6, 0),
        (Operation::Union, 7, 3),
        (Operation::Subtract, 1, 3),
        (Operation::Intersect, 2, 0),
        (Operation::Clear, 0, 0),
    ] {
        for (query, expected) in [(hit, nonempty), (miss, empty)] {
            let reference = select_cpu(a.input().points.parameters(), &visible, query).unwrap();
            assert_eq!(reference.words(), words(if query == hit { 6 } else { 0 }));
            let mut replayed = query;
            for _ in 0..2 {
                set.apply_opacity_select(gpu, &a, seed, Operation::Replace)
                    .unwrap();
                assert_selection(&set, gpu, &a, &words(3));
                let hits = set.apply_opacity_select(gpu, &a, replayed, op).unwrap();
                assert_eq!(hits, reference);
                let record = hits.replay();
                replayed = Query::new(
                    f32::from_bits(record.min_bits),
                    f32::from_bits(record.max_bits),
                );
                assert_selection(&set, gpu, &a, &words(expected));
                assert_selection(&set, gpu, &b, &peer);
            }
            eprintln!(
                "operation={op:?} hits={} rows=4097 words=129 replay=2 diff=0 peer_diff=0",
                reference.count()
            );
        }
    }
}

fn visibility(gpu: &Gpu) {
    let mut masks = EditMasks::new(8).unwrap();
    masks.set(Mask::Visibility, 0, false).unwrap();
    let points = AssetPoints::new(ASSET, model(&[0.; 8]), masks, 1 << 40).unwrap();
    let mut run = start(points);
    let (lease, frame) = lock(&mut run);
    let base = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let points = base.input().points;
    let mut set = SelectionSet::default();
    set.sync(gpu, &base).unwrap();
    let mut check = |source: &LockedInstance<'_>, expected| {
        let result = set
            .apply_opacity_select(gpu, source, Query::new(0.5, 0.5), Operation::Replace)
            .unwrap();
        assert_eq!(result.words(), [expected]);
        assert_selection(&set, gpu, source, &[expected]);
    };
    check(&base, 0xfe);
    // Row 0 is originally hidden, 2 hide-only, 3 delete-only, 4 both,
    // 5 stays visible, 6 crop+hide+delete, 7 crop-only.
    for (flags, expected) in [(1, 0x3e), (2, 0xaa), (4, 0xa6), (6, 0xa2), (7, 0x22)] {
        let mut evaluator = ModifierEvaluator::new(points);
        if flags & 1 != 0 {
            evaluator
                .add(ModifierNode::new(
                    ModifierId(1),
                    Modifier::Crop(
                        CropVolume::boxed(Transform::default(), [5.5; 3], CropKeep::KeepInside)
                            .unwrap(),
                    ),
                ))
                .unwrap();
        }
        for (bit, modifier, rows) in [
            (2, Modifier::Hide, [2, 4, 6]),
            (4, Modifier::LogicalDelete, [3, 4, 6]),
        ] {
            if flags & bit != 0 {
                let id = ModifierId(bit);
                evaluator.add(ModifierNode::new(id, modifier)).unwrap();
                let ids = rows.map(|row| points.point_at(points.version(), row).unwrap().id);
                evaluator.set_scope(id, ModifierScope::ids(ids)).unwrap();
            }
        }
        let scene = Arc::new(evaluator.evaluate(points).unwrap());
        let locked = run
            .pick_instance(lease, &frame, NODE_A)
            .unwrap()
            .with_evaluated(scene)
            .unwrap();
        check(&locked, expected);
        eprintln!("visibility flags={flags} selected={expected:08b} diff=0");
    }
    let evaluated = EvaluatedScene::new(
        Arc::new(points.snapshot_at(points.version()).unwrap()),
        1,
        Some(Arc::new(model(&[0., 1., 1., 1., 1., 0., 1., 1.]))),
    )
    .unwrap();
    let locked = base.with_evaluated(Arc::new(evaluated)).unwrap();
    check(&locked, 1 << 5);
}

type Failure = Box<dyn std::error::Error + Send + Sync>;

// Readback allocates staging. Measure creates only between the two readbacks.
fn rejected<E: std::error::Error + PartialEq + Send + Sync + 'static>(
    gpu: &Gpu,
    set: &mut SelectionSet,
    case: &str,
    expected: E,
    attempt: impl FnOnce(&mut SelectionSet) -> Result<(), Failure>,
) {
    let words = set.read_words(gpu, NODE_A).unwrap();
    assert!(words.iter().any(|w| *w != 0));
    let (frame, ids) = set.published(NODE_A).unwrap();
    let before = (frame.clone(), ids.clone());
    let ledger = gpu.ledger().snapshot();
    let error = attempt(set).unwrap_err();
    let after = gpu.ledger().snapshot();
    assert_eq!(
        error.downcast_ref::<E>(),
        Some(&expected),
        "{case}: {error}"
    );
    assert_eq!(after, ledger, "{case}");
    assert_eq!(set.published(NODE_A), Some((&before.0, &before.1)));
    assert_eq!(set.read_words(gpu, NODE_A).unwrap(), words);
    eprintln!(
        "{case} {error} delta_creates={} selection_diff=0",
        after.create_calls - ledger.create_calls
    );
}

fn replace(set: &mut SelectionSet, gpu: &Gpu, source: &LockedInstance<'_>) -> Result<(), Failure> {
    set.apply_opacity_select(gpu, source, Query::new(0.5, 0.5), Operation::Replace)?;
    Ok(())
}

fn seeded(gpu: &Gpu, source: &LockedInstance<'_>) -> SelectionSet {
    let mut set = SelectionSet::default();
    set.sync(gpu, source).unwrap();
    set.apply_opacity_select(gpu, source, Query::new(1., 1.), Operation::Replace)
        .unwrap();
    assert_selection(&set, gpu, source, &[4]);
    set
}

fn rejection_matrix(gpu: &Gpu) {
    let fresh = |id| AssetPoints::fresh(id, model(&[-20., 0., 20.])).unwrap();
    let mut run = start(fresh(ASSET));
    let (lease, frame) = lock(&mut run);
    let a = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let mut set = seeded(gpu, &a);
    for (min, max) in [(-0.1, 1.), (0., 1.1), (0.6, 0.5)].into_iter().chain(
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .into_iter()
            .flat_map(|bad| [(bad, 1.), (0., bad), (bad, bad)]),
    ) {
        rejected(
            gpu,
            &mut set,
            &format!("interval [{min},{max}]"),
            OpacitySelectError::InvalidInterval,
            |set| {
                set.apply_opacity_select(gpu, &a, Query::new(min, max), Operation::Clear)?;
                Ok(())
            },
        );
    }
    let b = run.pick_instance(lease, &frame, NODE_B).unwrap();
    rejected(
        gpu,
        &mut set,
        "unbound instance",
        EditError::StaleFrame,
        |set| replace(set, gpu, &b),
    );
    assert!(set.published(NODE_B).is_none());
    for (name, asset) in [
        ("wrong asset", AssetId(150)),
        ("foreign scheduler same asset", ASSET),
    ] {
        let mut other = start(fresh(asset));
        let (foreign, preview) = lock(&mut other);
        let other_source = other.pick_instance(foreign, &preview, NODE_A).unwrap();
        rejected(gpu, &mut set, name, EditError::StaleFrame, |set| {
            replace(set, gpu, &other_source)
        });
        rejected(
            gpu,
            &mut set,
            "foreign lease",
            EditError::StaleLease,
            |set| {
                let locked = run.pick_instance(foreign, &preview, NODE_A)?;
                replace(set, gpu, &locked)
            },
        );
    }
    // LockedInstance can only be constructed by the scheduler. Validate forged
    // or expired credentials there, before an apply call could obtain a borrow.
    let mut forged = frame.clone();
    forged.snapshot.session_id += 1;
    let mut asset = frame.clone();
    asset.snapshot.point_version.asset = AssetId(150);
    let mut data = frame.clone();
    data.snapshot.point_version.data += 1;
    let mut topology = frame.clone();
    topology.snapshot.point_version.topology += 1;
    let mut digest = frame.clone();
    digest.snapshot.parameter_digest.clear();
    for (name, bad) in [
        ("wrong document/session", forged),
        ("frame asset", asset),
        ("frame data", data),
        ("frame topology", topology),
        ("frame digest", digest),
    ] {
        rejected(gpu, &mut set, name, EditError::SnapshotChanged, |set| {
            let locked = run.pick_instance(lease, &bad, NODE_A)?;
            replace(set, gpu, &locked)
        });
    }
    for (name, other) in [
        ("evaluated asset", fresh(AssetId(151))),
        (
            "evaluated same version different bytes",
            AssetPoints::fresh(ASSET, model(&[-20., -0., 20.])).unwrap(),
        ),
    ] {
        let scene = Arc::new(ModifierEvaluator::new(&other).evaluate(&other).unwrap());
        rejected(gpu, &mut set, name, EditError::StaleFrame, |set| {
            let locked = run
                .pick_instance(lease, &frame, NODE_A)?
                .with_evaluated(scene)?;
            replace(set, gpu, &locked)
        });
    }
    // Save a real evaluated snapshot before advancing this asset's data
    // or topology. Both new runs retain the same selected final row.
    for (change, topology_changed) in [
        ("stale evaluated data", false),
        ("stale evaluated topology", true),
    ] {
        let mut points = fresh(ASSET);
        let old = Arc::new(ModifierEvaluator::new(&points).evaluate(&points).unwrap());
        if !topology_changed {
            points
                .replace_parameters(points.version(), model(&[-19., 0., 20.]))
                .unwrap();
        } else {
            points.swap(points.version(), 0, 1).unwrap();
        }
        let mut updated = start(points);
        let (token, preview) = lock(&mut updated);
        let current = updated.pick_instance(token, &preview, NODE_A).unwrap();
        let mut selection = seeded(gpu, &current);
        rejected(gpu, &mut selection, change, EditError::StaleFrame, |set| {
            let locked = current.with_evaluated(old)?;
            replace(set, gpu, &locked)
        });
    }
    let next = run.preview().unwrap();
    rejected(
        gpu,
        &mut set,
        "stale preview",
        EditError::StaleFrame,
        |set| {
            let locked = run.pick_instance(lease, &frame, NODE_A)?;
            replace(set, gpu, &locked)
        },
    );
    let latest = run.pick_instance(lease, &next, NODE_A).unwrap();
    rejected(
        gpu,
        &mut set,
        "unsynced preview",
        EditError::StaleFrame,
        |set| replace(set, gpu, &latest),
    );
    run.release(lease).unwrap();
    rejected(
        gpu,
        &mut set,
        "released lease",
        EditError::StaleLease,
        |set| {
            let locked = run.pick_instance(lease, &next, NODE_A)?;
            replace(set, gpu, &locked)
        },
    );
}

fn publication(gpu: &Gpu) {
    let store = gpu.asset_store();
    let publish = || {
        let mut upload = store.begin(ASSET, 3, 1, 3).unwrap();
        upload.write(&model(&[-20., 0., 20.]), || {}).unwrap();
        upload.finish().unwrap().publish().unwrap();
    };
    publish();
    let mut run = Run::published(store.get(ASSET).unwrap()).unwrap();
    let (lease, frame) = lock(&mut run);
    let locked = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let mut set = seeded(gpu, &locked);
    gpu.release_asset(ASSET).unwrap();
    assert!(store.get(ASSET).is_none());
    rejected(
        gpu,
        &mut set,
        "released asset",
        EditError::StaleFrame,
        |set| replace(set, gpu, &locked),
    );
    publish();
    rejected(
        gpu,
        &mut set,
        "republished same ID",
        EditError::SnapshotChanged,
        |set| replace(set, gpu, &locked),
    );
    gpu.release_asset(ASSET).unwrap();
}

fn storage_limit(gpu: &Gpu) {
    let limits = gpu.handles().device().limits();
    let rows = limits.max_compute_workgroups_per_dimension as usize * 64 + 1;
    assert!(rows as u64 * 4 <= limits.max_storage_buffer_binding_size);
    // A published immutable host hashes the large snapshot only once.
    // Batches bound temporary memory independently of the device limit.
    let store = gpu.asset_store();
    let batch = 65536;
    let mut upload = store.begin(ASSET, rows, 1, batch).unwrap();
    let block = model(&vec![0.; batch]);
    for _ in 0..rows / batch {
        upload.write(&block, || {}).unwrap();
    }
    if !rows.is_multiple_of(batch) {
        upload
            .write(&model(&vec![0.; rows % batch]), || {})
            .unwrap();
    }
    upload.finish().unwrap().publish().unwrap();
    let mut run = Run::published(store.get(ASSET).unwrap()).unwrap();
    let (lease, frame) = lock(&mut run);
    let locked = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let mut set = SelectionSet::default();
    set.sync(gpu, &locked).unwrap();
    let last = locked
        .input()
        .points
        .point_at(locked.input().version, rows - 1)
        .unwrap();
    set.apply(gpu, &locked, Operation::Replace, &[last])
        .unwrap();
    rejected(
        gpu,
        &mut set,
        &format!(
            "rows={rows} groups={} limit={}",
            rows.div_ceil(64),
            limits.max_compute_workgroups_per_dimension
        ),
        OpacitySelectError::StorageLimit,
        |set| replace(set, gpu, &locked),
    );
    gpu.release_asset(ASSET).unwrap();
}

#[test]
fn opacity_select_editor_metal_operations_visibility_and_rejection() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
    let gpu = Gpu::register_with_budget(handles, Budget::Custom(256 << 20)).unwrap();
    operations(&gpu);
    visibility(&gpu);
    rejection_matrix(&gpu);
    publication(&gpu);
    storage_limit(&gpu);
    gpu.handles().wait(None).unwrap();
    drop(gpu);
    let ledger = Gpu::global_ledger().unwrap().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
    eprintln!("editor released {ledger:?}");
}
