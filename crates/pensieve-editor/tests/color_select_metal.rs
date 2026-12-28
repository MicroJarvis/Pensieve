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
use pensieve_gpu::{
    ColorSelectQuery, ColorSpace, Gpu, ShEvaluation, Source,
    color_select::{select_cpu, select_gpu},
};
use pensieve_scene::{AssetId, AssetPoints, EditMasks, Mask, SceneNodeId};
use std::sync::Arc;

type Run = EditScheduler<(), (), ()>;
const ASSET: AssetId = AssetId(148);
const NODE_A: SceneNodeId = SceneNodeId(0x1_0000_0001);
const NODE_B: SceneNodeId = SceneNodeId(0x2_0000_0001);
const SH_C0: f32 = 0.282_094_8;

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

fn dc_model(colors: &[f32]) -> PackedGaussians {
    let mut transforms = Vec::with_capacity(colors.len() * 10);
    let mut sh = vec![0.; colors.len() * 3];
    for (row, &red) in colors.iter().enumerate() {
        transforms.extend([row as f32, 0., 1., 1., 0., 0., 0., -2., -2., -2.]);
        sh[row * 3] = (red - 0.5) / SH_C0;
    }
    PackedGaussians::from_parts(colors.len(), 1, transforms, sh, vec![0.; colors.len()]).unwrap()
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
        assert_eq!(
            gpu_bit,
            ids.contains(&id),
            "row {row} CPU/GPU selection mismatch"
        );
    }
    assert_eq!(
        words.iter().map(|word| word.count_ones()).sum::<u32>() as usize,
        ids.len()
    );
    if let Some(last) = words.last() {
        assert_eq!(last >> (points.parameters().len() % 32), 0);
    }
}

fn q(red: f32, threshold: f32) -> ColorSelectQuery {
    ColorSelectQuery::new(
        [red, 0.5, 0.5],
        threshold,
        ColorSpace::LinearRgb,
        ShEvaluation::DcOnly,
        [0.; 3],
    )
}

fn selection_set_color_operations_empty_hits_and_multi_instance_isolation(gpu: &Gpu) {
    let points = AssetPoints::fresh(ASSET, dc_model(&[0.1, 0.4, 0.7, 0.9])).unwrap();
    let mut run = start(points);
    let (lease, frame) = lock(&mut run);
    let a = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let b = run.pick_instance(lease, &frame, NODE_B).unwrap();
    let mut set = SelectionSet::default();
    set.sync(gpu, &a).unwrap();
    set.sync(gpu, &b).unwrap();

    set.apply_color_select(gpu, &b, q(0.9, 0.01), Operation::Replace)
        .unwrap();
    set.apply_color_select(gpu, &a, q(0.1, 0.01), Operation::Replace)
        .unwrap();
    assert_words_ids(&set, gpu, &a, NODE_A);
    assert_words_ids(&set, gpu, &b, NODE_B);

    set.apply_color_select(gpu, &a, q(0.4, 0.01), Operation::Union)
        .unwrap();
    assert_eq!(set.read_words(gpu, NODE_A).unwrap(), [0b0011]);
    assert_words_ids(&set, gpu, &a, NODE_A);

    let prior = set.read_words(gpu, NODE_A).unwrap();
    set.apply_color_select(gpu, &a, q(0., 0.01), Operation::Union)
        .unwrap();
    assert_eq!(set.read_words(gpu, NODE_A).unwrap(), prior);
    assert_words_ids(&set, gpu, &a, NODE_A);

    set.apply_color_select(gpu, &a, q(0.4, 0.01), Operation::Subtract)
        .unwrap();
    assert_eq!(set.read_words(gpu, NODE_A).unwrap(), [1]);
    assert_words_ids(&set, gpu, &a, NODE_A);

    set.apply_color_select(gpu, &a, q(0.1, 0.01), Operation::Intersect)
        .unwrap();
    assert_eq!(set.read_words(gpu, NODE_A).unwrap(), [1]);
    assert_words_ids(&set, gpu, &a, NODE_A);

    set.apply_color_select(gpu, &a, q(0., 0.01), Operation::Intersect)
        .unwrap();
    assert_eq!(set.read_words(gpu, NODE_A).unwrap(), [0]);
    assert_words_ids(&set, gpu, &a, NODE_A);

    set.apply_color_select(gpu, &a, q(0.7, 0.01), Operation::Replace)
        .unwrap();
    set.apply_color_select(gpu, &a, q(0.7, 0.01), Operation::Clear)
        .unwrap();
    assert_eq!(set.read_words(gpu, NODE_A).unwrap(), [0]);
    assert_words_ids(&set, gpu, &a, NODE_A);
    assert_eq!(set.read_words(gpu, NODE_B).unwrap(), [0b1000]);
    assert_words_ids(&set, gpu, &b, NODE_B);
}

fn color_select_cpu_gpu_boundaries_nonfinite_and_all_modes_match(gpu: &Gpu) {
    let boundaries = dc_model(&[0.5, 0.5001, 0.5005]);
    let visible = vec![true; 3];
    let small = q(0.5, 0.0001);
    assert_eq!(
        select_cpu(&boundaries, &visible, small).unwrap().words(),
        [0b011]
    );
    assert_eq!(
        select_gpu(gpu, &boundaries, &visible, small)
            .unwrap()
            .words(),
        [0b011]
    );

    for space in [ColorSpace::LinearRgb, ColorSpace::Srgb] {
        for sh in [
            ShEvaluation::DcOnly,
            ShEvaluation::Degree0,
            ShEvaluation::Degree1,
            ShEvaluation::Degree2,
            ShEvaluation::Degree3,
        ] {
            let mut transforms = Vec::new();
            let mut coeffs = Vec::new();
            for row in 0..64 {
                transforms.extend([
                    row as f32 * 0.2,
                    (row as f32 * 0.11).sin(),
                    1. + (row % 5) as f32,
                    1.,
                    0.,
                    0.,
                    0.,
                    -2.,
                    -2.,
                    -2.,
                ]);
                for index in 0..16 {
                    for channel in 0..3 {
                        coeffs.push(((row * 17 + index * 11 + channel * 3) % 19) as f32 * 0.01);
                    }
                }
            }
            let model =
                PackedGaussians::from_parts(64, 16, transforms, coeffs, vec![0.; 64]).unwrap();
            let visible = vec![true; model.len()];
            let query = ColorSelectQuery::new([0.5, 0.5, 0.5], 0., space, sh, [0.; 3]);
            let cpu = select_cpu(&model, &visible, query).unwrap();
            let gpu_result = select_gpu(gpu, &model, &visible, query).unwrap();
            assert_eq!(gpu_result.words(), cpu.words(), "space={space:?} sh={sh:?}");
        }
    }

    let mut transforms = vec![0.; 30];
    transforms[0] = 1.0e20;
    let mut coeffs = vec![0.; 9];
    coeffs[0] = 3.0e38;
    coeffs[3] = f32::NAN;
    coeffs[6] = f32::INFINITY;
    let model = PackedGaussians::from_parts(3, 1, transforms, coeffs, vec![0.; 3]).unwrap();
    let query = ColorSelectQuery::new(
        [0., 0.5, 0.5],
        0.001,
        ColorSpace::LinearRgb,
        ShEvaluation::DcOnly,
        [0.; 3],
    );
    let cpu = select_cpu(&model, &[true; 3], query).unwrap();
    let gpu_result = select_gpu(gpu, &model, &[true; 3], query).unwrap();
    assert_eq!(gpu_result.words(), cpu.words());

    let white = dc_model(&[1.]);
    let white_query = q(1., 0.);
    assert_eq!(
        select_cpu(&white, &[true], white_query).unwrap().words(),
        [1]
    );
    assert_eq!(
        select_gpu(gpu, &white, &[true], white_query)
            .unwrap()
            .words(),
        [1]
    );
}

fn color_select_visibility_modifiers_and_stale_evaluated_scene_are_gated(gpu: &Gpu) {
    let mut transforms = Vec::new();
    for row in 0..5 {
        let x = if row == 1 { 10. } else { 0. };
        transforms.extend([x, 0., 1., 1., 0., 0., 0., -2., -2., -2.]);
    }
    let mut sh = vec![0.; 5 * 4 * 3];
    for row in 0..5 {
        sh[row * 12 + 6] = 0.4 / 0.488_602_5;
    }
    let mut masks = EditMasks::new(5).unwrap();
    masks.set(Mask::Visibility, 0, false).unwrap();
    let points = AssetPoints::new(
        ASSET,
        PackedGaussians::from_parts(5, 4, transforms, sh, vec![0.; 5]).unwrap(),
        masks,
        1 << 40,
    )
    .unwrap();
    let mut run = start(points);
    let (lease, frame) = lock(&mut run);
    let base = run.pick_instance(lease, &frame, NODE_A).unwrap();
    let input = base.input().points;
    let row2 = input.point_at(input.version(), 2).unwrap().id;
    let row3 = input.point_at(input.version(), 3).unwrap().id;
    let mut evaluator = ModifierEvaluator::new(input);
    evaluator
        .add(ModifierNode::new(
            ModifierId(1),
            Modifier::Crop(
                CropVolume::boxed(Transform::default(), [5.; 3], CropKeep::KeepInside).unwrap(),
            ),
        ))
        .unwrap();
    evaluator
        .add(ModifierNode::new(ModifierId(2), Modifier::Hide))
        .unwrap();
    evaluator
        .set_scope(ModifierId(2), ModifierScope::ids([row2]))
        .unwrap();
    evaluator
        .add(ModifierNode::new(ModifierId(3), Modifier::LogicalDelete))
        .unwrap();
    evaluator
        .set_scope(ModifierId(3), ModifierScope::ids([row3]))
        .unwrap();
    evaluator
        .add(ModifierNode::new(
            ModifierId(4),
            Modifier::Transform(Transform {
                translation: [0., 0., -2.],
                ..Default::default()
            }),
        ))
        .unwrap();
    let evaluated = Arc::new(evaluator.evaluate(input).unwrap());
    let evaluated_source = run
        .pick_instance(lease, &frame, NODE_A)
        .unwrap()
        .with_evaluated(evaluated)
        .unwrap();
    let mut set = SelectionSet::default();
    set.sync(gpu, &base).unwrap();
    let plus = ColorSelectQuery::new(
        [0.9, 0.5, 0.5],
        0.05,
        ColorSpace::LinearRgb,
        ShEvaluation::Degree1,
        [0.; 3],
    );
    let minus = ColorSelectQuery::new(
        [0.1, 0.5, 0.5],
        0.05,
        ColorSpace::LinearRgb,
        ShEvaluation::Degree1,
        [0.; 3],
    );
    assert_eq!(
        set.apply_color_select(gpu, &evaluated_source, plus, Operation::Replace)
            .unwrap()
            .words(),
        [0]
    );
    assert_eq!(
        set.apply_color_select(gpu, &evaluated_source, minus, Operation::Replace)
            .unwrap()
            .words(),
        [1 << 4]
    );
    assert_eq!(
        set.selected(&evaluated_source).unwrap().len(),
        1,
        "only the transformed visible row remains selected"
    );
    assert_words_ids(&set, gpu, &evaluated_source, NODE_A);

    let stale_points = AssetPoints::fresh(AssetId(999), dc_model(&[0.5; 5])).unwrap();
    let stale_scene = Arc::new(
        ModifierEvaluator::new(&stale_points)
            .evaluate(&stale_points)
            .unwrap(),
    );
    assert!(
        run.pick_instance(lease, &frame, NODE_A)
            .unwrap()
            .with_evaluated(stale_scene)
            .is_err()
    );
    assert!(!set.selected(&evaluated_source).unwrap().contains(&row2));
    assert!(!set.selected(&evaluated_source).unwrap().contains(&row3));
}

#[test]
fn color_select_metal() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    let gpu = Gpu::register(handles).unwrap();
    selection_set_color_operations_empty_hits_and_multi_instance_isolation(&gpu);
    color_select_cpu_gpu_boundaries_nonfinite_and_all_modes_match(&gpu);
    color_select_visibility_modifiers_and_stale_evaluated_scene_are_gated(&gpu);
    gpu.handles().wait(None).unwrap();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    assert_eq!((host.active, host.reserved), (0, 0));
    drop(gpu);
    let ledger = Gpu::global_ledger().unwrap().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
    eprintln!("editor GPU active=0 reserved=0 host_active=0 host_reserved=0");
}
