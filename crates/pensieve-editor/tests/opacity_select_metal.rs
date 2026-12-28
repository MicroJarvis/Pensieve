#![cfg(target_os = "macos")]

use pensieve_application::{
    TrainingConfig,
    editing::{EditFrame, EditKind, EditLease, EditScheduler},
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
use pensieve_gpu::{Gpu, OpacitySelectQuery, Source};
use pensieve_scene::{AssetId, AssetPoints, EditMasks, Mask, SceneNodeId};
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
    let request = run.request_edit(EditKind::Delete).unwrap();
    run.confirm_pause(request).unwrap();
    let lease = run.acquire(request).unwrap();
    (lease, run.preview().unwrap())
}

fn assert_words_ids(
    set: &SelectionSet,
    gpu: &Gpu,
    source: &pensieve_application::picking::LockedInstance<'_>,
    node: SceneNodeId,
) {
    let words = set.read_words(gpu, node).unwrap();
    let ids = set.selected(source).unwrap();
    let points = source.input().points;
    for row in 0..points.parameters().len() {
        let id = points.point_at(source.input().version, row).unwrap().id;
        let gpu_bit = words[row / 32] & (1 << (row % 32)) != 0;
        assert_eq!(gpu_bit, ids.contains(&id), "row {row} CPU/GPU mismatch");
    }
}

#[test]
fn opacity_select_editor_metal_operations_visibility_and_rejection() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    let gpu = Gpu::register(handles).unwrap();

    let points = AssetPoints::fresh(ASSET, model(&[-2.1972246, 0., 2.1972246, 20.])).unwrap();
    let mut run = start(points);
    let (lease, frame) = lock(&mut run);
    let a = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let b = run.pick_instance(lease, &frame, NODE_B).unwrap();
    let mut set = SelectionSet::default();
    set.sync(&gpu, &a).unwrap();
    set.sync(&gpu, &b).unwrap();

    let middle = OpacitySelectQuery::new(0.5, 0.5);
    let middle_result = set
        .apply_opacity_select(&gpu, &a, middle, Operation::Replace)
        .unwrap();
    assert_eq!(middle_result.words(), [0b0010]);
    assert_words_ids(&set, &gpu, &a, NODE_A);

    set.apply_opacity_select(
        &gpu,
        &a,
        OpacitySelectQuery::new(0.9, 1.0),
        Operation::Union,
    )
    .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), [0b1110]);
    set.apply_opacity_select(
        &gpu,
        &a,
        OpacitySelectQuery::new(0.5, 0.5),
        Operation::Subtract,
    )
    .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), [0b1100]);
    set.apply_opacity_select(
        &gpu,
        &a,
        OpacitySelectQuery::new(0.9, 1.0),
        Operation::Intersect,
    )
    .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), [0b1100]);
    set.apply_opacity_select(
        &gpu,
        &a,
        OpacitySelectQuery::new(0.0, 1.0),
        Operation::Clear,
    )
    .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), [0]);

    set.apply_opacity_select(
        &gpu,
        &b,
        OpacitySelectQuery::new(0.0, 0.2),
        Operation::Replace,
    )
    .unwrap();
    assert_eq!(set.read_words(&gpu, NODE_B).unwrap(), [1]);
    assert_words_ids(&set, &gpu, &b, NODE_B);
    assert_eq!(set.read_words(&gpu, NODE_A).unwrap(), [0]);

    let prior_words = set.read_words(&gpu, NODE_B).unwrap();
    let prior_ids = set.selected_ids(NODE_B).unwrap();
    let prior_ledger = gpu.ledger().snapshot();
    assert!(
        set.apply_opacity_select(
            &gpu,
            &b,
            OpacitySelectQuery::new(f32::NAN, 1.0),
            Operation::Replace,
        )
        .is_err()
    );
    assert_eq!(set.selected_ids(NODE_B).unwrap(), prior_ids);
    assert_eq!(gpu.ledger().snapshot(), prior_ledger);
    assert_eq!(prior_words, [1]);

    let mut masks = EditMasks::new(5).unwrap();
    masks.set(Mask::Visibility, 0, false).unwrap();
    let gated_points = AssetPoints::new(AssetId(150), model(&[0.; 5]), masks, 1 << 40).unwrap();
    let mut gated_run = start(gated_points);
    let (gated_lease, gated_frame) = lock(&mut gated_run);
    let gated = gated_run
        .pick_instance(gated_lease, &gated_frame, NODE_A)
        .unwrap();
    let mut evaluator = ModifierEvaluator::new(gated.input().points);
    evaluator
        .add(ModifierNode::new(
            ModifierId(1),
            Modifier::Crop(
                CropVolume::boxed(Transform::default(), [1.5; 3], CropKeep::KeepInside).unwrap(),
            ),
        ))
        .unwrap();
    evaluator
        .add(ModifierNode::new(ModifierId(2), Modifier::Hide))
        .unwrap();
    evaluator
        .set_scope(
            ModifierId(2),
            ModifierScope::ids([gated
                .input()
                .points
                .point_at(gated.input().version, 2)
                .unwrap()
                .id]),
        )
        .unwrap();
    evaluator
        .add(ModifierNode::new(ModifierId(3), Modifier::LogicalDelete))
        .unwrap();
    evaluator
        .set_scope(
            ModifierId(3),
            ModifierScope::ids([gated
                .input()
                .points
                .point_at(gated.input().version, 3)
                .unwrap()
                .id]),
        )
        .unwrap();
    let evaluated = Arc::new(evaluator.evaluate(gated.input().points).unwrap());
    let gated = gated.with_evaluated(evaluated).unwrap();
    let mut gated_set = SelectionSet::default();
    gated_set.sync(&gpu, &gated).unwrap();
    let result = gated_set
        .apply_opacity_select(
            &gpu,
            &gated,
            OpacitySelectQuery::new(0.5, 0.5),
            Operation::Replace,
        )
        .unwrap();
    assert_eq!(result.words(), [1 << 1]);
    assert_words_ids(&gated_set, &gpu, &gated, NODE_A);

    let stale_points = AssetPoints::fresh(AssetId(151), model(&[0.; 5])).unwrap();
    let stale_scene = Arc::new(
        ModifierEvaluator::new(&stale_points)
            .evaluate(&stale_points)
            .unwrap(),
    );
    assert!(
        gated_run
            .pick_instance(gated_lease, &gated_frame, NODE_A)
            .unwrap()
            .with_evaluated(stale_scene)
            .is_err()
    );

    drop(gated_set);
    drop(set);
    drop(gpu);
    let ledger = pensieve_gpu::Gpu::global_ledger().unwrap().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
}
