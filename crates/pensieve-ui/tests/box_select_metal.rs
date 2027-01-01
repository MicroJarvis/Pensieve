#![cfg(target_os = "macos")]

#[path = "support/readback.rs"]
mod readback;
#[path = "support/selection.rs"]
#[allow(dead_code)]
mod support;

use pensieve_application::{
    TrainingConfig,
    editing::{EditKind, EditScheduler},
    picking::LockedInstance,
};
use pensieve_brush::BrushViewer;
use pensieve_editor::{
    CropKeep, CropVolume, Modifier, ModifierEvaluator, ModifierId, ModifierNode, ModifierScope,
    Operation, SelectionSet, Transform,
};
use pensieve_engine::{
    PackedGaussians,
    editing::{TrainingRow, TrainingRows},
};
use pensieve_gpu::{
    BoxSelectQuery as Query, Gpu,
    box_select::{select_cpu, select_gpu},
};
use pensieve_scene::{
    AssetId, AssetPoints, EditMasks, InstanceState, LocalTransform, Mask, NodeKind, Project,
    SceneId, SceneNode, StablePointId,
};
use pensieve_ui::selection::ClickAction;
use pensieve_viewport::ModelRequest;
use std::sync::Arc;
use support::{A, ASSET, B, Harness};

fn model(rows: &[[f32; 3]]) -> PackedGaussians {
    let transforms = rows
        .iter()
        .flat_map(|&[x, y, z]| [x, y, z, 1., 0., 0., 0., -4., -4., -4.])
        .collect();
    PackedGaussians::from_parts(
        rows.len(),
        1,
        transforms,
        vec![0.25; 3 * rows.len()],
        vec![2.; rows.len()],
    )
    .unwrap()
}

fn query(corner_a: [f32; 3], corner_b: [f32; 3]) -> Query {
    Query { corner_a, corner_b }
}
fn cube(r: f32) -> Query {
    query([-r; 3], [r; 3])
}
fn reverse(mut q: Query, mask: u8) -> Query {
    for i in 0..3 {
        if mask & (1 << i) != 0 {
            std::mem::swap(&mut q.corner_a[i], &mut q.corner_b[i]);
        }
    }
    q
}

fn state(rotation: [f32; 4], scale: [f32; 3], translation: [f32; 3]) -> InstanceState {
    InstanceState {
        local: LocalTransform::from_trs(translation, rotation, scale).unwrap(),
        ..Default::default()
    }
}

// Independently multiply the stored affine columns. Input rows for stacked
// cases come from the analytic transforms below, never from the evaluator.
fn reference(rows: &[[f32; 3]], visible: &[bool], s: InstanceState, q: Query) -> Vec<u32> {
    let m = s.local.matrix().to_cols_array().map(f64::from);
    let mut bits = vec![0; rows.len().div_ceil(32)];
    for (i, p) in rows.iter().enumerate() {
        let [x, y, z] = p.map(f64::from);
        if visible[i]
            && s.visible
            && s.opacity > 0
            && (0..3).all(|a| {
                let w = x * m[a] + y * m[a + 4] + z * m[a + 8] + m[a + 12];
                (f64::from(q.corner_a[a])..=f64::from(q.corner_b[a])).contains(&w)
            })
        {
            bits[i / 32] |= 1 << (i % 32);
        }
    }
    bits
}

fn samples(r: f32) -> Vec<[f32; 3]> {
    // Interior, six faces, twelve edges and eight vertices, then one ULP
    // beyond each face. MAX.next_up() also exercises infinity rejection.
    let mut rows = Vec::new();
    for x in [-r, 0., r] {
        for y in [-r, 0., r] {
            for z in [-r, 0., r] {
                rows.push([x, y, z]);
            }
        }
    }
    for axis in 0..3 {
        for v in [r.next_up(), (-r).next_down()] {
            let mut p = [0.; 3];
            p[axis] = v;
            rows.push(p);
        }
    }
    rows
}

fn numerics(gpu: &Gpu) {
    let mut compared = 0;
    let mut check = |rows: &[[f32; 3]], s: InstanceState, q: Query, known: &[u32]| {
        let points = model(rows);
        let visible = vec![true; rows.len()];
        let expected = reference(rows, &visible, s, q);
        if !known.is_empty() {
            assert_eq!(expected, known);
        }
        for mask in 0..8 {
            let input = reverse(q, mask);
            let cpu = select_cpu(&points, &visible, s, input).unwrap();
            let device = select_gpu(gpu, &points, &visible, s, input).unwrap();
            assert_eq!(cpu.query, q);
            assert_eq!(cpu.words(), expected);
            assert_eq!(cpu, device);
            compared += rows.len();
        }
    };
    let id = InstanceState::default();
    for mask in 0..8 {
        let signed = reverse(query([-0.; 3], [0.; 3]), mask);
        let points = model(&[[-0.; 3]]);
        let gpu_result = select_gpu(gpu, &points, &[true], id, signed).unwrap();
        let cpu = select_cpu(&points, &[true], id, signed).unwrap();
        for result in [gpu_result, cpu] {
            assert_eq!(result.query.corner_a.map(f32::to_bits), [0; 3]);
            assert_eq!(result.query.corner_b.map(f32::to_bits), [0; 3]);
            assert_eq!(result.words(), [1]);
        }
    }
    check(&[], id, cube(1.), &[]);
    check(
        &[[0.; 3]],
        InstanceState {
            visible: false,
            ..id
        },
        cube(1.),
        &[0],
    );
    check(
        &[[0.; 3]],
        InstanceState { opacity: 0, ..id },
        cube(1.),
        &[0],
    );
    let tiny = f32::from_bits(1);
    for r in [tiny, f32::MIN_POSITIVE, 1e-30, 1., 1e30, f32::MAX] {
        check(&samples(r), id, cube(r), &[(1 << 27) - 1, 0]);
    }
    for zero_axes in 1..8 {
        let extent = std::array::from_fn(|i| if zero_axes & (1 << i) != 0 { 0. } else { 1. });
        check(&samples(1.), id, query(extent.map(|x| -x), extent), &[]);
    }
    let mut invalid = vec![[0.; 3]];
    for i in 0..3 {
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut row = [0.; 3];
            row[i] = x;
            invalid.push(row);
        }
    }
    check(&invalid, id, cube(f32::MAX), &[1]);
    let unit = [0., 0., 0., 1.];
    check(
        &[[tiny; 3], [0.; 3], [-tiny; 3]],
        state(unit, [tiny; 3], [0.; 3]),
        cube(0.),
        &[2],
    );
    check(
        &[[2.; 3], [1.; 3], [-1.; 3]],
        state(unit, [f32::MAX; 3], [0.; 3]),
        cube(f32::MAX),
        &[6],
    );
    // A residual of -2^-46 survives the product and cancellation. Rounding
    // the intermediate product to f32 would turn this miss into a hit.
    let step = 2f32.powi(-23);
    check(
        &[[1. - step, 0., 0.]],
        state(unit, [1. + step, 1., 1.], [-1., 0., 0.]),
        cube(0.),
        &[0],
    );
    check(
        &[[1. - step, 0., 0.]],
        state(unit, [1. + step, 1., 1.], [0.; 3]),
        query([1., 0., 0.], [1., 0., 0.]),
        &[0],
    );
    check(
        &[[f32::MAX, tiny, 1.], [f32::MAX, tiny.next_up(), 1.]],
        id,
        query([f32::MAX, tiny, 1.], [f32::MAX, tiny, 1.]),
        &[1],
    );
    let grid: Vec<_> = (0..4097)
        .map(|i| {
            [
                (i % 17) as f32 / 8. - 1.,
                (i % 23) as f32 / 11. - 1.,
                (i % 31) as f32 / 15. - 1.,
            ]
        })
        .collect();
    let rotated = state(
        [1., -2., 3., 4.],
        [0.375, 2.75, -1.125],
        [-0.125, 1.75, 0.375],
    );
    for r in [0.5, 1.25, 2., 3.75, 6.] {
        check(&grid, rotated, cube(r), &[]);
    }
    println!("independent_f64_rows={compared} permutations=8 GPU_CPU_f64_differences=0");
}

#[test]
fn world_box() {
    let raw = model(&[
        [0., 0., 2.],
        [0.5, 0., 2.],
        [0.5f32.next_up(), 0., 2.],
        [1., 0., 2.],
    ]);
    let mut h = Harness::new(&raw);
    BrushViewer::check_parameters(&h.gpu, ASSET).unwrap();
    numerics(&h.gpu);
    stack(&h);
    nested_boundaries(&h);
    wrong_lease(&h.gpu);
    pixels(&mut h);
    box_inputs(&mut h);
    operations(&mut h);
    scene_route(&mut h);
    rejection(h, &raw);
}

fn verify(set: &SelectionSet, gpu: &Gpu, lock: &LockedInstance<'_>, expected: u32) {
    let ids = set.selected(lock).unwrap();
    let input = lock.input();
    let mut word = 0;
    for row in 0..input.points.parameters().len() {
        if ids.contains(&input.points.point_at(input.version, row).unwrap().id) {
            word |= 1 << row;
        }
    }
    assert_eq!(word, expected);
    assert_eq!(ids.len(), expected.count_ones() as usize);
    assert_eq!(set.read_words(gpu, input.node).unwrap(), [expected]);
}

fn stack(h: &Harness) {
    let gpu = &h.gpu;
    let id = AssetId(147);
    let rows = [0., 4., 0., 0., 1.5, 0., 0.25, 0.25f32.next_up(), 0.5].map(|x| [x, 0., 2.]);
    let raw = model(&rows);
    let store = h.brush.assets(gpu);
    let mut upload = store.begin(id, rows.len(), 1, rows.len()).unwrap();
    upload.write(&raw, || {}).unwrap();
    let mut masks = EditMasks::new(rows.len()).unwrap();
    masks.set(Mask::Visibility, 0, false).unwrap();
    let version = upload.finish_with_masks(masks).unwrap().publish().unwrap();
    let host = store.get(id).unwrap();
    let points = host.points();
    let before = points.snapshot_at(version).unwrap();
    BrushViewer::check_parameters(gpu, id).unwrap();
    let volume = CropVolume::boxed(Transform::default(), [4.; 3], CropKeep::KeepInside).unwrap();
    let mut run = EditScheduler::<(), (), ()>::published(host.clone()).unwrap();
    let pause = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(pause).unwrap();
    let lease = run.acquire(pause).unwrap();
    let frame = run.preview().unwrap();
    let final_rows = rows.map(|[x, y, z]| [2. * x, 2. * y, z]);
    let sa = state([0.5; 4], [-2., 0.5, 4.], [-8., 0., 0.]);
    let sb = state([1., -2., 3., 4.], [0.5, 1.25, -0.5], [0.125, -0.25, 0.75]);
    let mut set = SelectionSet::default();
    let mut expected = [0; 2];
    for filters in [0, 1, 2, 4, 8, 15] {
        let mut evaluator = ModifierEvaluator::new(points);
        transforms(&mut evaluator);
        for (i, modifier) in [
            Modifier::Crop(volume),
            Modifier::Hide,
            Modifier::LogicalDelete,
            Modifier::noise_removal(0.6, 1.).unwrap(),
        ]
        .into_iter()
        .enumerate()
        {
            if filters & (1 << i) == 0 {
                continue;
            }
            let mut node = ModifierNode::new(ModifierId(i as u64 + 3), modifier);
            if i > 0 {
                node.scope = ModifierScope::ids([StablePointId(i as u64 + 2)]);
            }
            evaluator.add(node).unwrap();
        }
        let scene = Arc::new(evaluator.evaluate(points).unwrap());
        let visible = std::array::from_fn::<_, 9, _>(|i| i > 0 && (filters & (1 << (i - 1)) == 0));
        for (i, expected_visible) in visible.iter().enumerate() {
            assert_eq!(scene.is_visible(i), *expected_visible);
        }
        let lock = |node| {
            run.pick_instance(lease, &frame, node)
                .unwrap()
                .with_evaluated(scene.clone())
                .unwrap()
        };
        let (a, b) = (lock(A), lock(B));
        set.sync(gpu, &a).unwrap();
        set.sync(gpu, &b).unwrap();
        for (which, r) in [(1, 100.), (0, 1.), (0, 0.), (1, 1.), (0, 100.), (1, 100.)] {
            let s = [sa, sb][which];
            let q = cube(r);
            let oracle = reference(&final_rows, &visible, s, q);
            let cpu = select_cpu(scene.parameters(), &visible, s, q).unwrap();
            let hits = set
                .apply_box_select(gpu, [&a, &b][which], s, q, Operation::Replace)
                .unwrap();
            assert_eq!(hits, cpu);
            assert_eq!(hits.words(), oracle);
            expected[which] = oracle[0];
            verify(&set, gpu, &a, expected[0]);
            verify(&set, gpu, &b, expected[1]);
        }
        println!(
            "source hidden + filter bits={filters} (Crop Hide LogicalDelete NoiseRemoval) 2 instances mask={expected:?} peer_ids_bitmap_f64_diff=0"
        );
    }
    assert_eq!(expected, [480; 2]);
    let other = AssetPoints::fresh(id, raw.clone()).unwrap();
    let wrong = Arc::new(ModifierEvaluator::new(&other).evaluate(&other).unwrap());
    assert!(
        run.pick_instance(lease, &frame, A)
            .unwrap()
            .with_evaluated(wrong)
            .is_err()
    );
    let latest = run.preview().unwrap();
    assert!(run.pick_instance(lease, &frame, A).is_err());
    let current = run.pick_instance(lease, &latest, A).unwrap();
    let creates = gpu.ledger().snapshot().create_calls;
    assert!(
        set.apply_box_select(gpu, &current, sa, cube(0.), Operation::Replace)
            .is_err()
    );
    assert_eq!(gpu.ledger().snapshot().create_calls, creates);
    run.release(lease).unwrap();
    assert!(run.pick_instance(lease, &latest, A).is_err());
    assert_eq!(set.read_words(gpu, A).unwrap(), [480]);
    assert_eq!(set.read_words(gpu, B).unwrap(), [480]);
    for node in [A, B] {
        assert_eq!(
            set.published(node).unwrap().1,
            &(6..=9).map(StablePointId).collect()
        );
    }
    assert!(before.matches(points));
    BrushViewer::check_parameters(gpu, id).unwrap();
    println!(
        "foreign evaluation, stale frame and released lease rejected; source snapshot and resident Transform/SH/Opacity bytes=360/108/36 differences=0"
    );
    gpu.release_asset(id).unwrap();
}

fn wrong_lease(gpu: &Gpu) {
    let points = AssetPoints::fresh(AssetId(147), model(&[[0.; 3], [1.; 3]])).unwrap();
    let mut run = EditScheduler::<(), (), ()>::start(
        TrainingConfig::default(),
        points,
        TrainingRows {
            rows: vec![TrainingRow::default(); 2],
            optimizer_generation: 0,
            statistics_generation: 0,
        },
    )
    .unwrap();
    let pause = run.request_edit(EditKind::Delete).unwrap();
    run.confirm_pause(pause).unwrap();
    let lease = run.acquire(pause).unwrap();
    let frame = run.preview().unwrap();
    let a = run.pick_instance(lease, &frame, A).unwrap();
    let mut set = SelectionSet::default();
    set.sync(gpu, &a).unwrap();
    set.replace_ids(gpu, &a, [StablePointId(2)]).unwrap();
    let before = gpu.ledger().snapshot().create_calls;
    assert!(
        set.apply_box_select(gpu, &a, Default::default(), cube(0.), Operation::Replace)
            .is_err()
    );
    assert_eq!(gpu.ledger().snapshot().create_calls, before);
    verify(&set, gpu, &a, 2);
    println!("Delete lease refused creates=0 bitmap_diff=0");
}

fn capture(h: &mut Harness) -> Vec<[u8; 4]> {
    let image = h.ready().1;
    readback::rgba(&h.gpu, &image)
}
fn diff(a: &[[u8; 4]], b: &[[u8; 4]]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}
// Two cyclic rotations with different scales compose to (2x,2y,z).
fn transforms(evaluator: &mut ModifierEvaluator) {
    for (i, scale) in [[0.5, 4., 2.], [0.5, 4., 0.5]].into_iter().enumerate() {
        evaluator
            .add(ModifierNode::new(
                ModifierId(i as u64 + 1),
                Modifier::Transform(Transform {
                    rotation_xyzw: if i == 0 {
                        [0.5; 4]
                    } else {
                        [-0.5, -0.5, -0.5, 0.5]
                    },
                    scale,
                    ..Default::default()
                }),
            ))
            .unwrap();
    }
}

fn nested_boundaries(h: &Harness) {
    let gpu = &h.gpu;
    let rows = samples(1.);
    let raw = model(&rows);
    let id = AssetId(148);
    let mut upload = h
        .brush
        .assets(gpu)
        .begin(id, rows.len(), 1, rows.len())
        .unwrap();
    upload.write(&raw, || {}).unwrap();
    upload.finish_at(0).unwrap().publish().unwrap();
    let host = gpu.asset_store().get(id).unwrap();
    let mut evaluator = ModifierEvaluator::new(host.points());
    transforms(&mut evaluator);
    let scene = Arc::new(evaluator.evaluate(host.points()).unwrap());
    let final_rows: Vec<_> = rows.iter().map(|[x, y, z]| [2. * x, 2. * y, *z]).collect();
    for (i, p) in final_rows.iter().enumerate() {
        assert_eq!(&scene.parameters().transforms()[10 * i..10 * i + 3], p);
    }
    let mut run = EditScheduler::<(), (), ()>::published(host.clone()).unwrap();
    let pause = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(pause).unwrap();
    let lease = run.acquire(pause).unwrap();
    let frame = run.preview().unwrap();
    let lock = run
        .pick_instance(lease, &frame, A)
        .unwrap()
        .with_evaluated(scene.clone())
        .unwrap();
    let mut set = SelectionSet::default();
    set.sync(gpu, &lock).unwrap();
    let s = state([0.5; 4], [-0.5, 0.5, 1.], [0.; 3]);
    let visible = vec![true; rows.len()];
    for q in [
        cube(1.),
        query([0., -1., -1.], [0., 1., 1.]),
        query([0., 0., -1.], [0., 0., 1.]),
        cube(0.),
    ] {
        let expected = reference(&final_rows, &visible, s, q);
        if q == cube(1.) {
            assert_eq!(expected, [(1 << 27) - 1, 0]);
        }
        for mask in 0..8 {
            let input = reverse(q, mask);
            let cpu = select_cpu(scene.parameters(), &visible, s, input).unwrap();
            let hits = set
                .apply_box_select(gpu, &lock, s, input, Operation::Replace)
                .unwrap();
            assert_eq!(cpu, hits);
            assert_eq!(hits.query, q);
            assert_eq!(hits.words(), expected);
            assert_eq!(set.read_words(gpu, A).unwrap(), expected);
            let ids = set.selected(&lock).unwrap();
            for i in 0..rows.len() {
                assert_eq!(
                    ids.contains(&StablePointId(i as u64 + 1)),
                    expected[i / 32] & (1 << (i % 32)) != 0
                );
            }
        }
    }
    BrushViewer::check_parameters(gpu, id).unwrap();
    gpu.release_asset(id).unwrap();
    println!(
        "nested 2 transforms + instance boundary/flat/line/point rows=1056 permutations=8 IDs_CPU_GPU_reference_diff=0"
    );
}

fn key(k: egui::Key) -> Vec<egui::Event> {
    [true, false]
        .map(|pressed| egui::Event::Key {
            key: k,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: Default::default(),
        })
        .to_vec()
}
fn exit_box(h: &mut Harness, action: &str) {
    match action {
        "Escape" => {
            h.draw(key(egui::Key::Escape)).unwrap();
        }
        "Secondary" => {
            let pos = h.pos(40., 40.);
            let button = |pressed| egui::Event::PointerButton {
                pos,
                pressed,
                button: egui::PointerButton::Secondary,
                modifiers: Default::default(),
            };
            h.draw(vec![
                egui::Event::PointerMoved(pos),
                button(true),
                button(false),
            ])
            .unwrap();
        }
        "Lock" => {
            h.tool.set_locked(true);
        }
        _ => h.control(action),
    }
}
fn pixels(h: &mut Harness) {
    let base = capture(h);
    let q = query([-0.5, -0.5, 1.5], [0.5, 0.5, 2.5]);
    h.control("Box");
    h.tool.set_box(q).unwrap();
    assert_eq!(base, capture(h));
    h.control("Wireframe");
    let on = capture(h);
    assert!(diff(&on, &base) > 100);
    h.tool
        .set_box(query([0.25, -0.5, 1.5], [0.75, 0.5, 2.25]))
        .unwrap();
    let moved = capture(h);
    assert!(diff(&moved, &base) > 100 && diff(&moved, &on) > 100);
    assert!(h.tool.set_box(cube(f32::NAN)).is_err());
    assert_eq!(moved, capture(h));
    for flat in [
        query([0., 0., 1.], [0., 1., 2.]),
        query([0., 0., 1.], [0., 0., 2.]),
        cube(0.),
    ] {
        h.tool.set_box(flat).unwrap();
        assert_eq!(base, capture(h));
    }
    h.tool.set_box(q).unwrap();
    assert_eq!(on, capture(h));
    h.control("Wireframe");
    assert_eq!(base, capture(h));
    for action in ["Cancel", "Escape", "Secondary", "Click", "Sphere", "Lock"] {
        h.control("Box");
        h.control("Wireframe");
        assert_eq!(on, capture(h));
        exit_box(h, action);
        assert_eq!(base, capture(h));
        h.tool.set_locked(false);
    }
    println!(
        "frame_pixels={} on={} moved={} off/Cancel/Escape/right-click/Click/Sphere/lock/flat_diff=0",
        base.len(),
        diff(&base, &on),
        diff(&on, &moved)
    );

    let host = h.gpu.asset_store().get(ASSET).unwrap();
    let mut evaluator = ModifierEvaluator::new(host.points());
    let crop = CropVolume::boxed(
        Transform {
            translation: [0.5, 0., 2.],
            ..Default::default()
        },
        [0.875, 0.375, 0.375],
        CropKeep::KeepInside,
    )
    .unwrap();
    evaluator
        .add(ModifierNode::new(ModifierId(1), Modifier::Crop(crop)))
        .unwrap();
    let scene = Arc::new(evaluator.evaluate(host.points()).unwrap());
    let mut project = Project::new(SceneId(147));
    project.add_asset(ASSET, "box").unwrap();
    project
        .add_node(
            A,
            SceneNode {
                name: "A".into(),
                parent: None,
                kind: NodeKind::Instance(ASSET),
            },
        )
        .unwrap();
    let request = ModelRequest::from_scene(&project, A, h.size)
        .unwrap()
        .with_evaluated(scene)
        .unwrap();
    h.request = Some(request.clone());
    let plain = capture(h);
    h.request = Some(request.with_crop_overlay(true));
    let crop = capture(h);
    let original = diff(&crop, &plain);
    assert!(original > 20);
    h.control("Wireframe");
    let both = capture(h);
    assert!(diff(&both, &crop) > 20);
    for (i, pixel) in crop.iter().enumerate() {
        if *pixel != plain[i] {
            assert_eq!(*pixel, both[i]);
        }
    }
    println!(
        "Crop pixels={original} added Box pixels={} lost=0",
        diff(&both, &crop)
    );
    h.control("Wireframe");
    assert_eq!(crop, capture(h));
    h.request = None;
    assert_eq!(base, capture(h));
}

fn apply(h: &mut Harness, q: Query) -> pensieve_ui::selection::ClickRecord {
    h.tool.set_box(q).unwrap();
    apply_current(h, q)
}

fn apply_current(h: &mut Harness, q: Query) -> pensieve_ui::selection::ClickRecord {
    // Controls run before show publishes the newly completed frame.
    h.ready();
    let pos = support::label(&h.ready().0, "Apply box");
    let frame = h.tool.selection().published(h.node).unwrap().0.clone();
    for _ in 0..3 {
        h.draw(support::click(pos)).unwrap();
        if h.tool
            .last_record()
            .is_some_and(|record| record.frame == frame)
        {
            break;
        }
        h.ready();
    }
    let record = h.tool.last_record().unwrap().clone();
    assert_eq!(record.frame, frame);
    assert!(matches!(record.action,ClickAction::Box{query,..} if query==q));
    record
}

fn reject_degenerate_apply(h: &mut Harness, q: Query) {
    h.tool.set_box(q).unwrap();
    let pos = support::label(&h.ready().0, "Apply box");
    let prior = h.tool.last_record().cloned();
    let history = h.tool.can_undo();
    h.draw(support::click(pos)).unwrap();
    assert_eq!(h.tool.last_record(), prior.as_ref());
    assert_eq!(h.tool.can_undo(), history);
}

// Keep the preview stable while typing. Every event drives the real
// controls and show(), with an actual completed frame required throughout.
fn edit(h: &mut Harness, events: Vec<egui::Event>) -> egui::FullOutput {
    let (output, image) = h.draw(events).unwrap();
    let frame = image.unwrap_or_else(|| h.ready().1);
    let pixels = readback::rgba(&h.gpu, &frame);
    assert!(pixels.iter().any(|p| *p != pixels[0]), "blank edit frame");
    output
}
fn box_inputs(h: &mut Harness) {
    use egui::{Event, Key, vec2};
    let seed = query([0.1, 0.2, 1.5], [0.4, 0.6, 2.5]);
    let camera = apply(h, seed).camera;
    let request = ModelRequest::from_camera(ASSET, camera);
    assert!(
        request
            .clone()
            .with_box_tool(true, Some(cube(f32::NAN)))
            .is_err()
    );
    let wire = request.with_box_tool(true, Some(reverse(seed, 5))).unwrap();
    let lines = wire.guide_lines(camera);
    assert_eq!(lines.len(), 24);
    assert!(lines.iter().flatten().all(|x| x.is_finite()));
    println!("guide_lines edges={} finite=true", lines.len() / 2);
    for (field, label) in ["0.10", "0.20", "1.50", "0.40", "0.60", "2.50"]
        .into_iter()
        .enumerate()
    {
        let axis = field % 3;
        for submit in [true, false] {
            for text in [
                "nan",
                "inf",
                "-inf",
                "1e40",
                "not-a-number",
                if field < 3 { "4.25" } else { "-1.25" },
            ] {
                h.tool.set_box(seed).unwrap();
                let pos = support::label(&h.ready().0, label);
                edit(h, support::click(pos));
                edit(h, vec![]);
                let editing = edit(h, vec![Event::Text(text.into())]);
                support::label(&editing, text);
                let finish = if submit {
                    key(Key::Enter)
                } else {
                    support::click(egui::pos2(900., 500.))
                };
                edit(h, finish);
                edit(h, vec![]);
                let mut expected = seed;
                if text == "4.25" {
                    expected.corner_a[axis] = seed.corner_b[axis];
                    expected.corner_b[axis] = 4.25;
                }
                if text == "-1.25" {
                    expected.corner_b[axis] = seed.corner_a[axis];
                    expected.corner_a[axis] = -1.25;
                }
                apply_current(h, expected);
                println!("BOX_UI field={field} enter={submit} text={text} show=ok");
            }
        }
        h.tool.set_box(seed).unwrap();
        let start = support::label(&h.ready().0, label);
        let delta = if field < 3 { 200. } else { -200. };
        let end = start + vec2(delta, 0.);
        edit(
            h,
            vec![Event::PointerMoved(start), support::button(start, true)],
        );
        edit(h, vec![Event::PointerMoved(start + vec2(delta * 0.75, 0.))]);
        edit(h, vec![Event::PointerMoved(end)]);
        edit(h, vec![support::button(end, false)]);
        let mut expected = seed;
        if field < 3 {
            expected.corner_a[axis] = seed.corner_b[axis];
            expected.corner_b[axis] = [2.1, 2.2, 3.5][axis];
        } else {
            expected.corner_b[axis] = seed.corner_a[axis];
            expected.corner_a[axis] = [-1.6, -1.4, 0.5][axis];
        }
        apply_current(h, expected);
        println!("BOX_UI drag field={field} delta_pt={delta} show=ok");
    }
    for action in ["Cancel", "Escape", "Secondary"] {
        h.tool.set_box(seed).unwrap();
        let pos = support::label(&h.ready().0, "0.10");
        edit(h, support::click(pos));
        edit(h, vec![]);
        edit(h, vec![Event::Text("1e40".into())]);
        exit_box(h, action);
        support::label(&h.ready().0, "Through");
        h.control("Box");
        apply_current(h, seed);
        let image = capture(h);
        assert!(image.iter().any(|p| *p != image[0]));
        println!("BOX_UI cancel={action} reenter=ok");
    }
}

fn operations(h: &mut Harness) {
    let seed = query([0., -1., 1.], [0.5, 1., 3.]);
    let overlap = query([0.5, -1., 1.], [1., 1., 3.]);
    let empty = query([10.; 3], [10.; 3]);
    for (label, op, hit, miss) in [
        ("Replace", Operation::Replace, 14, 0),
        ("Add", Operation::Union, 15, 3),
        ("Subtract", Operation::Subtract, 1, 3),
        ("Intersect", Operation::Intersect, 2, 0),
        ("Toggle", Operation::Toggle, 13, 3),
    ] {
        for (q, bits) in [(overlap, hit), (empty, miss)] {
            h.control("Replace");
            apply(h, seed);
            h.verify(&[1, 2]);
            h.control(label);
            if q == empty {
                reject_degenerate_apply(h, q);
                h.assert_ids(A, &[1, 2]);
                println!("tool={label} empty=true rejected=degenerate creates=0");
                continue;
            }
            let record = apply(h, q);
            assert!(matches!(record.action,ClickAction::Box{operation,..} if operation==op));
            let ids: Vec<_> = (1..=4).filter(|i| bits & (1 << (i - 1)) != 0).collect();
            h.assert_ids(A, &ids);
            let mut reset = record.clone();
            reset.action = ClickAction::Box {
                query: seed,
                state: Default::default(),
                operation: Operation::Replace,
            };
            for _ in 0..2 {
                h.tool.replay(&h.gpu, &h.brush, &reset).unwrap();
                h.assert_ids(A, &[1, 2]);
                h.tool.replay(&h.gpu, &h.brush, &record).unwrap();
                h.assert_ids(A, &ids);
            }
            println!(
                "tool={label} empty={} replay=2 ids={ids:?} bitmap_diff=0",
                q == empty
            );
        }
    }
}

fn scene_route(h: &mut Harness) {
    h.control("Replace");
    let mut project = Project::new(SceneId(147));
    project.add_asset(ASSET, "box").unwrap();
    project
        .add_node(
            A,
            SceneNode {
                name: "A".into(),
                parent: None,
                kind: NodeKind::Instance(ASSET),
            },
        )
        .unwrap();
    let s = state([0.5; 4], [-2., 0.5, 4.], [2., 1., 0.]);
    project.set_instance(A, s).unwrap();
    let host = h.gpu.asset_store().get(ASSET).unwrap();
    let mut evaluator = ModifierEvaluator::new(host.points());
    transforms(&mut evaluator);
    evaluator
        .add(ModifierNode::new(
            ModifierId(3),
            Modifier::translate([0.5, 0., 0.]).unwrap(),
        ))
        .unwrap();
    let scene = Arc::new(evaluator.evaluate(host.points()).unwrap());
    h.request = Some(
        ModelRequest::from_scene(&project, A, h.size)
            .unwrap()
            .with_evaluated(scene)
            .unwrap(),
    );
    let q = query([9.5, -2., -0.5], [10.5, 0., 0.5]);
    let r = apply(h, q);
    assert!(matches!(r.action,ClickAction::Box{state,..} if state==s));
    h.assert_ids(A, &[1, 2]);
    for mask in 0..8 {
        let mut reversed = r.clone();
        if let ClickAction::Box { ref mut query, .. } = reversed.action {
            *query = reverse(q, mask);
        }
        h.tool.replay(&h.gpu, &h.brush, &reversed).unwrap();
        h.assert_ids(A, &[1, 2]);
        assert_eq!(h.tool.last_record(), Some(&r));
    }
    println!(
        "structured replay permutations=8 nested transforms=3 mirrored IDs=[1,2] record_diff=0"
    );
    h.request = None;
    h.ready();
    h.reject(&r, "old evaluated preview");
}

fn rejection(mut h: Harness, raw: &PackedGaussians) {
    let valid = apply(&mut h, query([-0.01, -0.01, 1.99], [0.01, 0.01, 2.01]));
    h.assert_ids(A, &[1]);
    let ClickAction::Box { query: q, .. } = valid.action else {
        panic!()
    };
    for c in [q.corner_a, q.corner_b] {
        assert!(c.iter().all(|value| value.is_finite()));
    }
    h.tool.set_locked(true);
    h.reject(&valid, "locked");
    h.tool.set_locked(false);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for index in 0..6 {
            let mut bad = valid.clone();
            if let ClickAction::Box { ref mut query, .. } = bad.action {
                [&mut query.corner_a, &mut query.corner_b][index / 3][index % 3] = value;
                assert!(h.tool.set_box(*query).is_err());
                assert!(select_cpu(raw, &[true; 4], Default::default(), *query).is_err());
                let before = h.gpu.ledger().snapshot().create_calls;
                assert!(select_gpu(&h.gpu, raw, &[true; 4], Default::default(), *query).is_err());
                assert_eq!(before, h.gpu.ledger().snapshot().create_calls);
            }
            h.reject(&bad, "illegal corner");
            assert_eq!(h.tool.last_record(), Some(&valid));
        }
    }
    let mut bad = valid.clone();
    bad.instance = B;
    h.reject(&bad, "foreign instance");
    bad = valid.clone();
    bad.frame.snapshot.point_version.data += 1;
    h.reject(&bad, "foreign snapshot");
    bad = valid.clone();
    if let ClickAction::Box { ref mut state, .. } = bad.action {
        state.opacity = 0;
    }
    h.reject(&bad, "state mismatch");
    bad = valid.clone();
    if let ClickAction::Box {
        ref mut operation, ..
    } = bad.action
    {
        *operation = Operation::Clear;
    }
    h.reject(&bad, "clear as box");
    h.ready();
    h.reject(&valid, "stale frame");
    h.tool.suspend();
    h.reject(&valid, "expired lease");
    let current = apply(&mut h, query([0., -1., 1.], [0.5, 1., 3.]));
    h.assert_ids(A, &[1, 2]);
    let host = h.gpu.asset_store().get(ASSET).unwrap();
    let p = host.points().parameters();
    for (a, b) in [
        (p.transforms(), raw.transforms()),
        (p.sh(), raw.sh()),
        (p.opacity_logits(), raw.opacity_logits()),
    ] {
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    BrushViewer::check_parameters(&h.gpu, ASSET).unwrap();
    println!("UI resident Transform/SH/Opacity bytes=160/48/16 differences=0");
    drop(host);
    h.gpu.handles().wait(None).unwrap();
    h.gpu.release_asset(ASSET).unwrap();
    h.reject(&current, "retired asset");
    let mut replacement = h
        .brush
        .assets(&h.gpu)
        .begin(ASSET, raw.len(), 1, raw.len())
        .unwrap();
    replacement.write(raw, || {}).unwrap();
    replacement.finish_at(7).unwrap().publish().unwrap();
    h.reject(&current, "replaced asset, identical version and bytes");
    h.gpu.handles().wait(None).unwrap();
    h.gpu.release_asset(ASSET).unwrap();
    drop(h.tool);
    h.gpu.handles().wait(None).unwrap();
    let host = h.gpu.asset_store().cpu_ledger().snapshot();
    let gpu = h.gpu.ledger().snapshot();
    assert_eq!(
        (host.active, host.reserved, gpu.active, gpu.reserved),
        (0, 0, 0, 0)
    );
    println!(
        "Host active=0 reserved=0 GPU active=0 reserved=0 creates={}",
        gpu.create_calls
    );
}
