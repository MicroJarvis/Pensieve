use super::*;
use crate::EditMasks;

fn cloud(xyz: &[[f32; 3]], masks: EditMasks) -> AssetPoints {
    let n = xyz.len();
    let rows = xyz
        .iter()
        .flat_map(|&[x, y, z]| [x, y, z, 1., 0., 0., 0., -3., -3., -3.])
        .collect();
    let model = PackedGaussians::from_parts(n, 1, rows, vec![0.25; 3 * n], vec![-0.; n]).unwrap();
    AssetPoints::new(AssetId(155), model, masks, 100).unwrap()
}

fn noise(radius: f32, threshold: f32) -> Modifier {
    Modifier::noise_removal(radius, threshold).unwrap()
}

fn visible(scene: &EvaluatedScene) -> Vec<u64> {
    scene
        .ids()
        .iter()
        .enumerate()
        .filter_map(|(i, id)| scene.is_visible(i).then_some(id.0))
        .collect()
}

// All pairs in the supplied, hand-evaluated input. Never read the output
// coordinates, index, visibility, scope or counts to decide the expectation.
fn oracle(
    xyz: &[[f32; 3]],
    input: &[bool],
    scope: &[bool],
    ids: &[StablePointId],
    radius: f32,
    min: u32,
) -> Vec<u64> {
    let mut result = Vec::new();
    for (i, a) in xyz.iter().enumerate() {
        if !input[i] {
            continue;
        }
        let mut count = 0;
        for (j, b) in xyz.iter().enumerate() {
            if input[j] && ids[i] != ids[j] {
                let d2 = (0..3)
                    .map(|k| (f64::from(a[k]) - f64::from(b[k])).powi(2))
                    .sum::<f64>();
                count += u32::from(d2 <= f64::from(radius).powi(2));
            }
        }
        if !scope[i] || count >= min {
            result.push(ids[i].0)
        }
    }
    result
}

#[test]
fn rounded_boundaries_and_saturated_cells() {
    let tiny = f32::from_bits(1);
    for axis in 0..3 {
        for sign in [1., -1.] {
            for (a, b, radius, min, keep) in [
                (-tiny, 1., 1., 1, true),
                (-5.551115e-17, 1., 1., 1, true),
                (-(f64::EPSILON as f32), 1., 1., 1, false),
                (0., 1f32.next_up(), 1., 1, false),
                (-1., 0., 1., 1, true),
                (-tiny, f32::MAX, f32::MAX, 1, true),
                (0., tiny, tiny, 1, true),
                (1., 1., tiny, 1, true),
                (1., 1., tiny, 2, false),
            ] {
                let xyz = [a, b].map(|v| {
                    let mut p = [0.; 3];
                    p[axis] = v * sign;
                    p
                });
                let p = cloud(&xyz, EditMasks::new(2).unwrap());
                let mut s = ModifierEvaluator::new(&p);
                s.add(ModifierNode::new(A, noise(radius, min as f32)))
                    .unwrap();
                let scene = evaluate(&mut s, &p, 0, 1);
                let expected = oracle(&xyz, &[true; 2], &[true; 2], scene.ids(), radius, min);
                assert_eq!(expected.len(), if keep { 2 } else { 0 });
                assert_eq!(visible(&scene), expected, "{xyz:?} r={radius} min={min}");
                eprintln!(
                    "axis={axis} sign={sign} a={a:e} b={b:e} radius={radius:e} min={min} visible={expected:?}"
                );
            }
        }
    }
}

#[test]
fn composed_input_scope_and_suffix_recomputation() {
    // 101..104 dense, 105..107 chain, 108..109 coincident. The last
    // four pairs each lose exactly one member upstream.
    let xs = [
        0., 0.125, 0.25, 0.375, 2., 2.5, 3., 5., 5., 7., 8., 8.25, 10., 10.25, 12., 12.25, 14.,
        14.25,
    ];
    let xyz = xs.map(|x| [2. * x, 0., 0.]);
    let mut masks = EditMasks::new(xs.len()).unwrap();
    masks.set(Mask::Visibility, 11, false).unwrap();
    let selected = std::array::from_fn::<_, 18, _>(|i| i % 2 == 0);
    for (i, on) in selected.iter().enumerate() {
        masks.set(Mask::Selection, i, *on).unwrap();
    }
    let p = cloud(&xs.map(|x| [x, 0., 0.]), masks);
    let mut s = ModifierEvaluator::new(&p);
    s.add(ModifierNode::new(
        A,
        Modifier::Transform(Transform {
            scale: [2.; 3],
            ..Default::default()
        }),
    ))
    .unwrap();
    let crop = CropVolume::sphere(
        Transform {
            translation: [20.5, 0., 0.],
            ..Default::default()
        },
        0.1,
        CropKeep::KeepOutside,
    )
    .unwrap();
    s.add(ModifierNode::new(B, Modifier::Crop(crop))).unwrap();
    for (id, modifier, row_id) in [
        (C, Modifier::Hide, 116),
        (ModifierId(4), Modifier::LogicalDelete, 118),
    ] {
        let mut node = ModifierNode::new(id, modifier);
        node.scope = ModifierScope::ids([StablePointId(row_id)]);
        s.add(node).unwrap();
    }
    let upstream = evaluate(&mut s, &p, 0, 4);
    let input = std::array::from_fn::<_, 18, _>(|i| !matches!(i, 11 | 13 | 15 | 17));
    for (i, keep) in input.iter().enumerate() {
        assert_eq!(upstream.is_visible(i), *keep)
    }
    let clean = ModifierId(5);
    s.add(ModifierNode::new(clean, noise(1., 0.))).unwrap();
    let mut tail = ModifierNode::new(ModifierId(6), Modifier::translate([0., 1., 0.]).unwrap());
    tail.scope = ModifierScope::Mask(ModifierMask::Visibility);
    s.add(tail).unwrap();
    let original = evaluate(&mut s, &p, 4, 2);
    assert_eq!(visible(&original), visible(&upstream));
    let all = [true; 18];
    for (radius, min, scope, affected) in [
        (1., 1, ModifierScope::All, all),
        (1., 2, ModifierScope::All, all),
        (1., 5, ModifierScope::All, all),
        (0.5, 1, ModifierScope::All, all),
        (
            1.,
            1,
            ModifierScope::Mask(ModifierMask::Selection),
            selected,
        ),
        (
            1.,
            2,
            ModifierScope::ids([StablePointId(106), StablePointId(110)]),
            std::array::from_fn(|i| matches!(i, 5 | 9)),
        ),
        (1., 1, ModifierScope::Mask(ModifierMask::Visibility), input),
        (1., 0, ModifierScope::All, all),
    ] {
        let cache = s.cache.clone();
        let before = s.stack_version();
        let changed = s.nodes()[4].scope != scope;
        s.set_scope(clean, scope).unwrap();
        s.set_modifier(clean, noise(radius, min as f32)).unwrap();
        assert_eq!(s.stack_version(), before + 1 + u64::from(changed));
        assert_eq!(s.cache.len(), 4);
        let result = evaluate(&mut s, &p, 4, 2);
        for (i, old) in cache.iter().enumerate() {
            assert_eq!(
                Arc::ptr_eq(old.as_ref().unwrap(), s.cache[i].as_ref().unwrap()),
                i < 4
            );
        }
        let expected = oracle(&xyz, &input, &affected, upstream.ids(), radius, min);
        assert_eq!(visible(&result), expected);
        for (i, id) in upstream.ids().iter().enumerate() {
            assert_eq!(
                result.parameters().transforms()[10 * i + 1],
                if expected.contains(&id.0) { 1. } else { 0. }
            );
        }
        eprintln!(
            "version={} r={radius} min={min} scope={:?} visible={expected:?} prefix_shared=4 suffix_replaced=2",
            s.stack_version(),
            s.nodes()[4].scope
        );
    }
    // Removing endpoints within this node must not cascade into the middle.
    s.set_modifier(clean, noise(1., 2.)).unwrap();
    let first = evaluate(&mut s, &p, 4, 2);
    assert_eq!(visible(&first), [101, 102, 103, 104, 106]);
    s.add(ModifierNode::new(ModifierId(7), noise(1., 1.)))
        .unwrap();
    assert_eq!(visible(&evaluate(&mut s, &p, 6, 1)), [101, 102, 103, 104]);
    s.set_enabled(clean, false).unwrap();
    let second = evaluate(&mut s, &p, 4, 3);
    assert_eq!(
        visible(&second),
        [101, 102, 103, 104, 105, 106, 107, 108, 109]
    );
    s.remove(ModifierId(7)).unwrap();
    assert_eq!(visible(&evaluate(&mut s, &p, 6, 0)), visible(&upstream));
    s.clear().unwrap();
    let cleared = evaluate(&mut s, &p, 0, 0);
    assert!(cleared.is_bypassed());
    assert_eq!(visible(&cleared).len(), 17);
    assert!(!cleared.is_visible(11));
}

#[test]
fn invalid_edits_preserve_every_prefix_and_publication() {
    let p = cloud(&[[0.; 3], [0.; 3], [9.; 3]], EditMasks::new(3).unwrap());
    let mut s = ModifierEvaluator::new(&p);
    s.add(translate(A)).unwrap();
    s.add(ModifierNode::new(B, noise(1., 1.))).unwrap();
    s.add(translate(C)).unwrap();
    let baseline = evaluate(&mut s, &p, 0, 3);
    let old = s.clone();
    let check = |s: &mut ModifierEvaluator| {
        assert_eq!(s.nodes(), old.nodes());
        assert_eq!(s.stack_version(), old.stack_version());
        assert_eq!(s.cache.len(), old.cache.len());
        let scene = evaluate(s, &p, 3, 0);
        assert_eq!(visible(&scene), [101, 102]);
        assert_eq!(scene.parameter_bytes(), baseline.parameter_bytes());
        assert!(Arc::ptr_eq(
            scene.visibility.as_ref().unwrap(),
            baseline.visibility.as_ref().unwrap()
        ));
        for (x, y) in s.cache.iter().zip(&old.cache) {
            assert!(Arc::ptr_eq(x.as_ref().unwrap(), y.as_ref().unwrap()));
        }
    };
    for (r, min) in [
        (0., 1.),
        (-1., 1.),
        (f32::NAN, 1.),
        (f32::INFINITY, 1.),
        (f32::NEG_INFINITY, 1.),
        (1., -1.),
        (1., f32::NAN),
        (1., f32::INFINITY),
        (1., f32::NEG_INFINITY),
        (1., 1.5),
        (1., 4294967296.),
        (1., f32::MAX),
    ] {
        let bad = Modifier::NoiseRemoval(OutlierQuery::new(r, min));
        let error = Modifier::noise_removal(r, min).unwrap_err();
        assert_eq!(s.set_modifier(B, bad.clone()), Err(error.clone()));
        check(&mut s);
        assert_eq!(
            s.add(ModifierNode::new(ModifierId(4), bad)),
            Err(error.clone())
        );
        check(&mut s);
        eprintln!(
            "reject r={r:?} min={} {error:?} add/edit unchanged version=3 visible=[101,102] shared=3",
            f64::from(min)
        );
    }
    let mut bad = ModifierNode::new(ModifierId(4), noise(1., 1.));
    bad.scope = ModifierScope::ids([StablePointId(101), StablePointId(999)]);
    let error = Err(UnknownPoint(StablePointId(999)));
    assert_eq!(s.set_scope(B, bad.scope.clone()), error);
    check(&mut s);
    assert_eq!(s.add(bad), error);
    check(&mut s);
    eprintln!("reject unknown ID 999 add/edit unchanged version=3 visible=[101,102] shared=3");
    let wire = serde_json::to_string(&s.nodes()[1]).unwrap();
    assert_eq!(
        serde_json::from_str::<ModifierNode>(&wire).unwrap(),
        s.nodes()[1]
    );
    let max = noise(1., 4_294_967_296f32.next_down());
    assert_eq!(
        serde_json::from_str::<Modifier>(&serde_json::to_string(&max).unwrap()).unwrap(),
        max
    );
    for q in [
        r#"{"radius":0,"min_neighbors":2}"#,
        r#"{"radius":1,"min_neighbors":4294967296}"#,
        r#"{"radius":1,"min_neighbors":0.5}"#,
        r#"{"radius":1,"min_neighbors":1.000000001}"#,
    ] {
        assert!(serde_json::from_str::<OutlierQuery>(q).is_err());
    }
}

#[test]
fn permuted_ids_across_bitmap_words_match_all_pairs() {
    // Multiple cells in every dimension, including diagonal neighbors
    // across the origin. Keep one out of three rows outside the write scope.
    let xyz: Vec<_> = (-2..=2)
        .flat_map(|x| {
            (-2..=2)
                .flat_map(move |y| (-2..=2).map(move |z| [x, y, z].map(|v| v as f32 * 0.5 - 0.125)))
        })
        .collect();
    let n = xyz.len();
    let mut masks = EditMasks::new(n).unwrap();
    for i in (0..n).step_by(7) {
        masks.set(Mask::Visibility, i, false).unwrap();
    }
    let mut p = cloud(&xyz, masks);
    let order: Vec<_> = (0..n).map(|i| i * 37 % n).collect();
    p.permute(p.version(), &order).unwrap();
    let points: Vec<_> = order.iter().map(|&i| xyz[i]).collect();
    let ids: Vec<_> = order
        .iter()
        .map(|&i| StablePointId(i as u64 + 101))
        .collect();
    let input: Vec<_> = order.iter().map(|i| i % 7 != 0).collect();
    let scope: Vec<_> = order.iter().map(|i| i % 3 != 0).collect();
    let mut s = ModifierEvaluator::new(&p);
    let mut node = ModifierNode::new(A, noise(1., 0.));
    node.scope = ModifierScope::ids((0..n).filter(|&i| scope[i]).map(|i| ids[i]));
    s.add(node).unwrap();
    for (radius, min) in [(1., 0), (0.5, 4), (0.875, 15), (1., 20), (1., 120)] {
        s.set_modifier(A, noise(radius, min as f32)).unwrap();
        let scene = evaluate(&mut s, &p, 0, 1);
        assert_eq!(scene.ids(), ids);
        let expected = oracle(&points, &input, &scope, &ids, radius, min);
        assert_eq!(visible(&scene), expected);
        eprintln!(
            "permuted={n} radius={radius} min={min} visible={} mismatches=0",
            expected.len()
        );
    }
}
