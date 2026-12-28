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
use pensieve_scene::{AssetId, AssetPoints, Mask, SceneNodeId, StablePointId};
use std::sync::Arc;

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

fn gpu() -> Gpu {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
    Gpu::register(handles).unwrap()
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

    let empty = set
        .apply_outlier_select(&gpu, &source_a, OutlierQuery::new(1., 0.), Operation::Union)
        .unwrap();
    assert_eq!(empty.count(), 0);
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), result.words());
    set.apply_outlier_select(&gpu, &source_a, query, Operation::Subtract)
        .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), vec![0; 129]);
    set.apply_outlier_select(&gpu, &source_a, query, Operation::Intersect)
        .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), vec![0; 129]);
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
