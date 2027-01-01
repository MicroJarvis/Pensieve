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
    Gpu, SphereSelectQuery as Query,
    sphere_select::{select_cpu, select_gpu},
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

fn query(center: [f32; 3], radius: f32) -> Query {
    Query { center, radius }
}

fn state(rotation: [f32; 4], scale: [f32; 3], translation: [f32; 3]) -> InstanceState {
    InstanceState {
        local: LocalTransform::from_trs(translation, rotation, scale).unwrap(),
        ..Default::default()
    }
}

// Independent scalar column-vector multiply. The stored f32 matrix is the
// scene contract. Do not call the production world or distance routines.
fn reference(rows: &[[f32; 3]], visible: &[bool], s: InstanceState, q: Query) -> Vec<u32> {
    let m = s.local.matrix().to_cols_array().map(f64::from);
    let mut words = vec![0; rows.len().div_ceil(32)];
    for (i, p) in rows.iter().enumerate() {
        let [x, y, z] = p.map(f64::from);
        let d2 = (0..3)
            .map(|a| {
                let w = x * m[a] + y * m[a + 4] + z * m[a + 8] + m[a + 12];
                (w - f64::from(q.center[a])).powi(2)
            })
            .sum::<f64>();
        if visible[i] && s.visible && s.opacity > 0 && d2 <= f64::from(q.radius).powi(2) {
            words[i / 32] |= 1 << (i % 32);
        }
    }
    words
}

fn numerics(gpu: &Gpu) {
    let mut compared = 0;
    let mut check = |rows: &[[f32; 3]], s: InstanceState, q: Query, known: Option<u32>| {
        let points = model(rows);
        let visible = vec![true; rows.len()];
        let expected = reference(rows, &visible, s, q);
        if let Some(bits) = known {
            assert_eq!(expected, [bits], "{q:?}");
        }
        let cpu = select_cpu(&points, &visible, s, q).unwrap();
        let gpu = select_gpu(gpu, &points, &visible, s, q).unwrap();
        assert_eq!(cpu.words(), expected);
        assert_eq!(gpu, cpu);
        compared += rows.len();
    };
    let id = InstanceState::default();
    check(&[], id, query([0.; 3], 1.), None);
    for hidden in [
        InstanceState {
            visible: false,
            ..id
        },
        InstanceState { opacity: 0, ..id },
    ] {
        check(&[[0.; 3]], hidden, query([0.; 3], 1.), Some(0));
    }
    let tiny = f32::from_bits(1);
    for radius in [tiny, f32::MIN_POSITIVE, 1e-30, 1., 1e30, f32::MAX] {
        let rows = [
            [0.; 3],
            [radius.next_down(), 0., 0.],
            [radius, 0., 0.],
            [-radius, 0., 0.],
            [radius, radius, 0.],
        ];
        check(&rows, id, query([0.; 3], radius), Some(15));
        if radius != f32::MAX {
            check(
                &[[radius.next_up(), 0., 0.]],
                id,
                query([0.; 3], radius),
                Some(0),
            );
        }
    }
    check(
        &[[f32::MAX, 0., 0.], [0.; 3], [-f32::MAX, 0., 0.]],
        id,
        query([f32::MAX, 0., 0.], f32::MAX),
        Some(3),
    );
    check(
        &[[0.; 3], [-0.; 3], [tiny, 0., 0.]],
        id,
        query([-0.; 3], -0.),
        Some(3),
    );
    check(
        &[[tiny, 0., 0.], [0.; 3]],
        state([0., 0., 0., 1.], [tiny, 1., 1.], [0.; 3]),
        query([0.; 3], 0.),
        Some(2),
    );
    check(
        &[[f32::MAX, 0., 0.], [1., 0., 0.]],
        state([0., 0., 0., 1.], [f32::MAX, 1., 1.], [0.; 3]),
        query([0.; 3], f32::MAX),
        Some(2),
    );
    // Exactly representable cyclic permutation, mirror and translated 3-4-5.
    let a = state([0.5; 4], [-2., 0.5, 4.], [2., -4., 1.]);
    let p = [
        [0.; 3],
        [1.5, 8., 0.],
        [1.5f32.next_up(), 8., 0.],
        [1.5, 8f32.next_down(), 0.],
        [0., 0., 1.5],
    ];
    check(&p, a, query([2., -4., 1.], 5.), Some(11));
    check(&p, a, query([2., -4., 1.], 0.), Some(1));
    let grid: Vec<_> = (0..4097)
        .map(|i| {
            [
                (i % 17) as f32 / 8. - 1.,
                (i % 23) as f32 / 11. - 1.,
                (i % 31) as f32 / 15. - 1.,
            ]
        })
        .collect();
    for s in [
        a,
        state(
            [1., -2., 3., 4.],
            [0.375, 2.75, -1.125],
            [-0.125, 1.75, 0.375],
        ),
    ] {
        for r in [0.5, 1.25, 2., 3.75, 6.] {
            check(&grid, s, query([1., -0.25, 0.5], r), None);
        }
    }
    println!("independent_f64_rows={compared} GPU_CPU_f64_differences=0");
    // Naive double subtraction or squaring rounds these strict misses onto
    // the boundary. The second nonzero term proves the exact answer.
    let rows = model(&[[1., tiny, 0.], [-tiny, 0., 0.], [1., 0., 0.]]);
    for (q, expected) in [(query([0.; 3], 1.), 6), (query([1., 0., 0.], 1.), 5)] {
        let cpu = select_cpu(&rows, &[true; 3], id, q).unwrap();
        assert_eq!(cpu.words(), [expected]);
        assert_eq!(select_gpu(gpu, &rows, &[true; 3], id, q).unwrap(), cpu);
    }
    println!("exact mixed-exponent checks=6 differences=0");
}

#[test]
fn world_sphere() {
    let raw = model(&[
        [0., 0., 2.],
        [0.5, 0., 2.],
        [0.5f32.next_up(), 0., 2.],
        [1., 0., 2.],
    ]);
    let mut h = Harness::new(&raw);
    numerics(&h.gpu);
    stack(&h);
    wrong_lease(&h.gpu);
    pixels(&mut h);
    sphere_inputs(&mut h);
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
    let id = AssetId(146);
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
    let mut evaluator = ModifierEvaluator::new(points);
    let transform = Transform {
        translation: [0., 1., 0.],
        scale: [2., 1., 1.],
        ..Default::default()
    };
    let volume = CropVolume::boxed(Transform::default(), [4.; 3], CropKeep::KeepInside).unwrap();
    for (i, modifier) in [
        Modifier::Transform(transform),
        Modifier::Crop(volume),
        Modifier::Hide,
        Modifier::LogicalDelete,
        Modifier::noise_removal(0.6, 1.).unwrap(),
    ]
    .into_iter()
    .enumerate()
    {
        let mut node = ModifierNode::new(ModifierId(i as u64 + 1), modifier);
        if matches!(i, 2 | 3) {
            node.scope = ModifierScope::ids([StablePointId(i as u64 + 1)]);
        }
        evaluator.add(node).unwrap();
    }
    let scene = Arc::new(evaluator.evaluate(points).unwrap());
    let visible = std::array::from_fn::<_, 9, _>(|i| i >= 5);
    let final_rows = rows.map(|[x, _, z]| [2. * x, 1., z]);
    for (i, p) in final_rows.iter().enumerate() {
        assert_eq!(scene.is_visible(i), visible[i]);
        if visible[i] {
            assert_eq!(&scene.parameters().transforms()[10 * i..10 * i + 3], p);
        }
    }
    let mut run = EditScheduler::<(), (), ()>::published(host.clone()).unwrap();
    let pause = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(pause).unwrap();
    let lease = run.acquire(pause).unwrap();
    let frame = run.preview().unwrap();
    let lock = |node| {
        run.pick_instance(lease, &frame, node)
            .unwrap()
            .with_evaluated(scene.clone())
            .unwrap()
    };
    let (a, b) = (lock(A), lock(B));
    let mut set = SelectionSet::default();
    set.sync(gpu, &a).unwrap();
    set.sync(gpu, &b).unwrap();
    let sa = state([0.5; 4], [-2., 0.5, 4.], [-8., 0., -0.5]);
    let sb = state([1., -2., 3., 4.], [0.5, 1.25, -0.5], [0.; 3]);
    let mut expected = [0; 2];
    for (which, r, bits) in [
        (1, 100., 480),
        (0, 1., 96),
        (0, 0., 32),
        (1, 1., 0),
        (0, 100., 480),
        (1, 100., 480),
    ] {
        let s = [sa, sb][which];
        let q = query([0.; 3], r);
        let reference = reference(&final_rows, &visible, s, q);
        assert_eq!(reference, [bits]);
        let cpu = select_cpu(scene.parameters(), &visible, s, q).unwrap();
        let hits = set
            .apply_sphere_select(gpu, [&a, &b][which], s, q, Operation::Replace)
            .unwrap();
        assert_eq!(hits, cpu);
        assert_eq!(hits.words(), reference);
        expected[which] = bits;
        verify(&set, gpu, &a, expected[0]);
        verify(&set, gpu, &b, expected[1]);
        println!(
            "stack Transform Crop Hide LogicalDelete NoiseRemoval instance={which} radius={r} rows=9 mask={bits:#x} peer_ids_bitmap_f64_diff=0"
        );
    }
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
        set.apply_sphere_select(gpu, &current, sa, query([0.; 3], 0.), Operation::Replace)
            .is_err()
    );
    assert_eq!(gpu.ledger().snapshot().create_calls, creates);
    run.release(lease).unwrap();
    assert!(run.pick_instance(lease, &latest, A).is_err());
    assert_eq!(set.read_words(gpu, A).unwrap(), [480]);
    assert_eq!(set.read_words(gpu, B).unwrap(), [480]);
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
        set.apply_sphere_select(
            gpu,
            &a,
            Default::default(),
            query([0.; 3], 0.),
            Operation::Replace
        )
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
fn pixels(h: &mut Harness) {
    let base = capture(h);
    h.control("Sphere");
    h.tool.set_sphere(query([0., 0., 2.], 0.5)).unwrap();
    assert_eq!(base, capture(h));
    h.control("Wireframe");
    let on = capture(h);
    assert!(diff(&on, &base) > 100);
    h.tool.set_sphere(query([0.75, 0., 2.], 0.25)).unwrap();
    let moved = capture(h);
    assert!(diff(&moved, &base) > 50 && diff(&moved, &on) > 100);
    h.tool.set_sphere(query([0.75, 0., 2.], 0.)).unwrap();
    let zero = capture(h);
    assert!((1..=18).contains(&diff(&zero, &base)));
    h.control("Wireframe");
    assert_eq!(base, capture(h));
    h.tool.set_sphere(query([0., 0., 2.], 0.5)).unwrap();
    for action in ["Cancel", "Click"] {
        h.control("Sphere");
        h.control("Wireframe");
        assert_eq!(on, capture(h));
        h.control(action);
        assert_eq!(base, capture(h));
    }
    h.control("Sphere");
    h.control("Wireframe");
    assert_eq!(on, capture(h));
    h.draw(vec![egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Default::default(),
    }])
    .unwrap();
    assert_eq!(base, capture(h));
    println!(
        "frame_pixels={} on={} update={} moved_vs_base={} zero_cross={} off=0 Cancel=0 switch=0 Escape=0",
        base.len(),
        diff(&on, &base),
        diff(&on, &moved),
        diff(&moved, &base),
        diff(&zero, &base)
    );
    h.control("Sphere");
}

fn apply(h: &mut Harness, q: Query) -> pensieve_ui::selection::ClickRecord {
    h.tool.set_sphere(q).unwrap();
    apply_current(h, q)
}

fn apply_current(h: &mut Harness, q: Query) -> pensieve_ui::selection::ClickRecord {
    // Controls run before show publishes the newly completed frame.
    h.ready();
    let pos = support::label(&h.ready().0, "Apply sphere");
    let frame = h.tool.selection().published(h.node).unwrap().0.clone();
    h.draw(support::click(pos)).unwrap();
    let record = h.tool.last_record().unwrap().clone();
    assert_eq!(record.frame, frame);
    assert!(matches!(record.action,ClickAction::Sphere{query,..} if query==q));
    record
}

// Each draw runs the real toolbar and show(). Any error, including a
// single invalid drag or focus-loss frame, fails before the next event.
fn sphere_inputs(h: &mut Harness) {
    use egui::{Event, Key, PointerButton, vec2};

    let key = |key, pressed| Event::Key {
        key,
        physical_key: None,
        pressed,
        repeat: false,
        modifiers: Default::default(),
    };
    let initial = query([0., 0., 2.], 0.3);
    h.tool.set_sphere(initial).unwrap();
    let start = support::label(&h.ready().0, "0.30");
    let end = start - vec2(100., 0.);
    h.draw(vec![
        Event::PointerMoved(start),
        support::button(start, true),
    ])
    .unwrap();
    h.draw(vec![Event::PointerMoved(end)]).unwrap();
    h.draw(vec![support::button(end, false)]).unwrap();
    let zero = query(initial.center, 1e-4);
    apply_current(h, zero);
    h.verify(&[1]);
    println!("SPHERE_UI drag=0.30 delta_pt=-100 radius=0.0001 show=ok");
    for exit in ["Cancel", "Escape", "Secondary"] {
        match exit {
            "Cancel" => h.control("Cancel"),
            "Escape" => {
                h.draw(vec![key(Key::Escape, true), key(Key::Escape, false)])
                    .unwrap();
            }
            _ => {
                let pos = h.pos(40., 40.);
                let button = |pressed| Event::PointerButton {
                    pos,
                    pressed,
                    button: PointerButton::Secondary,
                    modifiers: Default::default(),
                };
                h.draw(vec![Event::PointerMoved(pos), button(true), button(false)])
                    .unwrap();
            }
        }
        support::label(&h.ready().0, "Through");
        h.control("Sphere");
        apply_current(h, zero);
        h.verify(&[1]);
        println!("SPHERE_UI exit={exit} reenter=ok drag_radius=0 show=ok");
    }

    // Distinct displayed values identify the four DragValues. Check the
    // actual committed query without setting it again after the edit.
    let seed = query([0.1, 0.2, 2.], 0.3);
    for (field, label) in ["0.10", "0.20", "2.00", "0.30"].into_iter().enumerate() {
        for text in ["-1.25", "NaN", "+Inf", "-Inf"] {
            h.tool.set_sphere(seed).unwrap();
            let pos = support::label(&h.ready().0, label);
            h.draw(support::click(pos)).unwrap();
            h.draw(vec![]).unwrap();
            let (editing, _) = h.draw(vec![Event::Text(text.into())]).unwrap();
            support::label(&editing, text);
            h.draw(vec![key(Key::Enter, true), key(Key::Enter, false)])
                .unwrap();
            let mut expected = seed;
            if text == "-1.25" {
                if field == 3 {
                    expected.radius = 1e-4;
                } else {
                    expected.center[field] = -1.25;
                }
            }
            apply_current(h, expected);
            println!("SPHERE_UI field={field} input={text} result={expected:?} show=ok");
        }
    }
}

fn operations(h: &mut Harness) {
    let seed = query([0., 0., 2.], 0.5);
    let overlap = query([1., 0., 2.], 0.5);
    let empty = query([10., 0., 2.], 0.);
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
            let record = apply(h, q);
            assert!(matches!(record.action,ClickAction::Sphere{operation,..} if operation==op));
            let ids: Vec<_> = (1..=4).filter(|i| bits & (1 << (i - 1)) != 0).collect();
            h.assert_ids(A, &ids);
            let mut reset = record.clone();
            reset.action = ClickAction::Sphere {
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
    let mut project = Project::new(SceneId(146));
    project.add_asset(ASSET, "sphere").unwrap();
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
    evaluator
        .add(ModifierNode::new(
            ModifierId(1),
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
    h.tool.set_sphere(query([10., 0., 0.], 0.25)).unwrap();
    let base = capture(h);
    h.control("Wireframe");
    let changed = diff(&base, &capture(h));
    assert!(changed > 20);
    h.control("Wireframe");
    assert_eq!(base, capture(h));
    println!("evaluated mirrored preview wire pixels={changed} off=0");
    let r = apply(h, query([10., 0., 0.], 0.));
    assert!(matches!(r.action,ClickAction::Sphere{state,..} if state==s));
    h.assert_ids(A, &[1]);
    h.tool.replay(&h.gpu, &h.brush, &r).unwrap();
    h.assert_ids(A, &[1]);
    h.request = None;
    h.ready();
    h.reject(&r, "old evaluated preview");
}

fn rejection(mut h: Harness, raw: &PackedGaussians) {
    let valid = apply(&mut h, query([-0., -0., 2.], -0.));
    h.assert_ids(A, &[1]);
    let ClickAction::Sphere { query: q, .. } = valid.action else {
        panic!()
    };
    assert_eq!(q.center.map(f32::to_bits), [0, 0, 2f32.to_bits()]);
    assert_eq!(q.radius.to_bits(), 0);
    h.tool.set_locked(true);
    h.reject(&valid, "locked");
    h.tool.set_locked(false);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.] {
        let mut bad = valid.clone();
        if let ClickAction::Sphere { ref mut query, .. } = bad.action {
            query.radius = value;
        }
        h.reject(&bad, "illegal radius");
        if !value.is_finite() {
            for axis in 0..3 {
                let mut bad = valid.clone();
                if let ClickAction::Sphere { ref mut query, .. } = bad.action {
                    query.center[axis] = value;
                }
                h.reject(&bad, "illegal center");
            }
        }
    }
    let mut bad = valid.clone();
    bad.instance = B;
    h.reject(&bad, "foreign instance");
    bad = valid.clone();
    bad.frame.snapshot.point_version.data += 1;
    h.reject(&bad, "foreign snapshot");
    bad = valid.clone();
    if let ClickAction::Sphere { ref mut state, .. } = bad.action {
        state.opacity = 0;
    }
    h.reject(&bad, "state mismatch");
    bad = valid.clone();
    if let ClickAction::Sphere {
        ref mut operation, ..
    } = bad.action
    {
        *operation = Operation::Clear;
    }
    h.reject(&bad, "clear as sphere");
    h.ready();
    h.reject(&valid, "stale frame");
    h.tool.suspend();
    h.reject(&valid, "expired lease");
    let current = apply(&mut h, query([0., 0., 2.], 0.5));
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
