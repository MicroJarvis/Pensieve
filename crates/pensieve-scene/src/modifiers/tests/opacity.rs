use super::*;
use Modifier::OpacityAdjustment as Edit;

fn model(logits: &[f32]) -> AssetPoints {
    let n = logits.len();
    let packed = PackedGaussians::from_parts(
        n,
        1,
        [1., -0., 2., 1., 0., 0., 0., -2., -2., -2.].repeat(n),
        [-0., 1., -1.].repeat(n),
        logits.to_vec(),
    )
    .unwrap();
    AssetPoints::fresh(AssetId(157), packed).unwrap()
}

// Independent logistic via tanh, and odds ratio rather than a log difference.
// Round the storage boundary after each node, including during replay.
fn visible(raw: f32) -> f64 {
    0.5 + 0.5 * (0.5 * f64::from(raw)).tanh()
}

fn reference(raw: f32, edit: OpacityAdjustment) -> (f64, f64) {
    let p = visible(raw) * f64::from(edit.scale) + f64::from(edit.offset);
    let edge = 1. / 16_777_216.;
    let target = p.clamp(edge, 1. - edge);
    (target, (target / (1. - target)).ln())
}

#[test]
fn finite_logits_boundaries_order_and_replay() {
    let input = [
        f32::MIN,
        -100.,
        -20.,
        -16.,
        -4.25,
        -0.25,
        -f32::MIN_POSITIVE,
        -0.,
        0.,
        f32::from_bits(1),
        0.125,
        1.5,
        7.,
        16.,
        20.,
        100.,
        f32::MAX,
    ];
    let p = model(&input);
    let mut s = ModifierEvaluator::new(&p);
    let edit = |scale, offset| OpacityAdjustment::new(scale, offset).unwrap();
    for zero in [0., -0.] {
        let identity = edit(1., zero);
        assert!(identity.is_identity());
        s.add(ModifierNode::new(A, Edit(identity))).unwrap();
        assert!(evaluate(&mut s, &p, 0, 1).is_bypassed());
        s.clear().unwrap();
    }
    let mut max_opacity = 0f64;
    let mut max_logit = 0f64;
    let mut check = |scene: &EvaluatedScene, edits: &[OpacityAdjustment]| {
        let params = scene.parameters();
        let mut expected = p.parameters().clone();
        for (i, (&source, &raw)) in input.iter().zip(params.opacity_logits()).enumerate() {
            let mut last = source;
            let mut target = (visible(source), f64::from(source));
            for &change in edits {
                target = reference(last, change);
                last = target.1 as f32;
            }
            assert!(raw.is_finite() && (0.0..=1.0).contains(&visible(raw)));
            let err = (visible(raw) - target.0).abs();
            let log_err = (f64::from(raw) - target.1).abs();
            assert!(
                err <= 2e-8 && log_err <= 1e-6,
                "{edits:?} row={i} raw={raw} target={target:?}"
            );
            max_opacity = max_opacity.max(err);
            max_logit = max_logit.max(log_err);
            expected.opacity_logits_mut()[i] = raw;
        }
        assert_eq!(scene.parameter_bytes(), bytes(&expected));
    };
    s.add(ModifierNode::new(A, Edit(OpacityAdjustment::default())))
        .unwrap();
    for (scale, offset) in [
        (0., 0.),
        (-0., 0.375),
        (0., 1.),
        (8., -1.),
        (8., 0.),
        (1., -1.),
        (1., 1.),
        (1f32.next_up(), 0.),
        (1., f32::from_bits(1)),
        (0.625, 0.12),
        (1.25, -0.13),
    ] {
        let change = edit(scale, offset);
        assert!(!change.is_identity());
        s.set_modifier(A, Edit(change)).unwrap();
        check(&evaluate(&mut s, &p, 0, 1), &[change]);
    }
    let first = edit(1.75, 0.125);
    let second = edit(0.5, -0.125);
    s.set_modifier(A, Edit(first)).unwrap();
    let prefix = evaluate(&mut s, &p, 0, 1);
    check(&prefix, &[first]);
    let arc = s.cache[0].clone().unwrap();
    s.add(ModifierNode::new(B, Edit(second))).unwrap();
    let ab = evaluate(&mut s, &p, 1, 1);
    check(&ab, &[first, second]);
    assert!(Arc::ptr_eq(&arc, s.cache[0].as_ref().unwrap()));
    s.reorder(B, 0).unwrap();
    let ba = evaluate(&mut s, &p, 0, 2);
    check(&ba, &[second, first]);
    assert_ne!(ab.parameter_bytes(), ba.parameter_bytes());
    let wire = serde_json::to_vec(s.nodes()).unwrap();
    let mut replay = ModifierEvaluator::new(&p);
    for node in serde_json::from_slice::<Vec<ModifierNode>>(&wire).unwrap() {
        replay.add(node).unwrap();
    }
    assert_eq!(
        evaluate(&mut replay, &p, 0, 2).parameter_bytes(),
        ba.parameter_bytes()
    );
    eprintln!(
        "#157 rows={} max_abs_opacity={max_opacity:e} max_abs_logit={max_logit:e} finite=true replay=exact",
        input.len()
    );
}

#[test]
fn scopes_follow_stable_ids_and_incoming_visibility() {
    let mut p = model(&[-0., 20., f32::MIN]);
    let selected = p.point_at(p.version(), 1).unwrap();
    p.set_mask(selected, Mask::Selection, true).unwrap();
    let mut s = ModifierEvaluator::new(&p);
    let mut node = ModifierNode::new(A, Edit(OpacityAdjustment::new(0., 0.5).unwrap()));
    node.scope = ModifierScope::Mask(ModifierMask::Selection);
    s.add(node).unwrap();
    let mut expected = p.parameters().clone();
    expected.opacity_logits_mut()[1] = 0.;
    assert_eq!(
        evaluate(&mut s, &p, 0, 1).parameter_bytes(),
        bytes(&expected)
    );
    s.set_scope(A, ModifierScope::ids([selected.id])).unwrap();
    p.swap(p.version(), 1, 2).unwrap();
    expected.swap(1, 2).unwrap();
    assert_eq!(
        evaluate(&mut s, &p, 0, 1).parameter_bytes(),
        bytes(&expected)
    );
    let mut hide = ModifierNode::new(B, Modifier::Hide);
    hide.scope = ModifierScope::ids([StablePointId(1), StablePointId(3)]);
    s.add(hide).unwrap();
    s.reorder(B, 0).unwrap();
    s.set_scope(A, ModifierScope::Mask(ModifierMask::Visibility))
        .unwrap();
    let filtered = evaluate(&mut s, &p, 0, 2);
    assert_eq!(filtered.parameter_bytes(), bytes(&expected));
    assert_eq!(filtered.visibility().unwrap(), [false, false, true]);
    let cached = s.cache.clone();
    s.add(ModifierNode::new(C, Edit(OpacityAdjustment::default())))
        .unwrap();
    let same = evaluate(&mut s, &p, 2, 1);
    assert!(std::ptr::eq(filtered.parameters(), same.parameters()));
    s.set_modifier(C, Edit(OpacityAdjustment::new(1., 1.).unwrap()))
        .unwrap();
    let bright = evaluate(&mut s, &p, 2, 1);
    assert_ne!(bright.parameter_bytes(), filtered.parameter_bytes());
    assert_eq!(bright.visibility(), filtered.visibility());
    for (old, new) in cached.iter().zip(&s.cache) {
        assert!(Arc::ptr_eq(old.as_ref().unwrap(), new.as_ref().unwrap()));
    }
}

#[test]
fn invalid_adds_and_edits_preserve_publication_and_cache() {
    let mut p = model(&[-0., 1., 2.]);
    let retired = p.point_at(p.version(), 2).unwrap().id;
    p.compact(p.version(), &[0, 1]).unwrap();
    let mut s = ModifierEvaluator::from_snapshot(p.snapshot_at(p.version()).unwrap());
    s.add(translate(A)).unwrap();
    s.add(ModifierNode::new(B, Modifier::LogicalDelete))
        .unwrap();
    let valid = Edit(OpacityAdjustment::new(0.5, 0.1).unwrap());
    s.add(ModifierNode::new(C, valid.clone())).unwrap();
    let published = evaluate(&mut s, &p, 0, 3);
    let old = s.clone();
    let check = |s: &mut ModifierEvaluator| {
        assert_eq!(s.nodes(), old.nodes());
        assert_eq!(s.stack_version(), published.stack_version());
        assert!(Arc::ptr_eq(&s.source, &old.source));
        assert_eq!(s.cache.len(), old.cache.len());
        for (a, b) in s.cache.iter().zip(&old.cache) {
            assert!(Arc::ptr_eq(a.as_ref().unwrap(), b.as_ref().unwrap()));
        }
        let result = evaluate(s, &p, 3, 0);
        assert!(std::ptr::eq(result.parameters(), published.parameters()));
        assert_eq!(result.parameter_bytes(), published.parameter_bytes());
        assert!(Arc::ptr_eq(
            result.visibility.as_ref().unwrap(),
            published.visibility.as_ref().unwrap()
        ));
    };
    let id = ModifierId(9);
    for (scale, offset) in [
        (f32::NAN, f32::NAN),
        (f32::INFINITY, f32::INFINITY),
        (f32::NEG_INFINITY, f32::NEG_INFINITY),
        (-f32::from_bits(1), (-1f32).next_down()),
        (8f32.next_up(), 1f32.next_up()),
    ] {
        for (scale, offset) in [(scale, 0.), (1., offset)] {
            assert_eq!(
                OpacityAdjustment::new(scale, offset),
                Err(InvalidOpacityAdjustment)
            );
            let bad = Edit(OpacityAdjustment { scale, offset });
            assert_eq!(
                s.add(ModifierNode::new(id, bad.clone())),
                Err(InvalidOpacityAdjustment)
            );
            check(&mut s);
            assert_eq!(s.set_modifier(C, bad), Err(InvalidOpacityAdjustment));
            check(&mut s);
        }
    }
    for missing in [retired, StablePointId(999)] {
        let mut node = ModifierNode::new(id, valid.clone());
        node.scope = ModifierScope::ids([StablePointId(1), missing]);
        assert_eq!(s.add(node.clone()), Err(UnknownPoint(missing)));
        check(&mut s);
        assert_eq!(s.set_scope(C, node.scope), Err(UnknownPoint(missing)));
        check(&mut s);
    }
    assert_eq!(
        s.add(ModifierNode::new(C, valid.clone())),
        Err(DuplicateId(C))
    );
    check(&mut s);
    assert_eq!(s.set_modifier(id, valid), Err(UnknownModifier(id)));
    check(&mut s);
    assert_eq!(s.reorder(C, 3), Err(InvalidIndex(3)));
    check(&mut s);
    for json in [
        r#"{"scale":-1,"offset":0}"#,
        r#"{"scale":1,"offset":2}"#,
        r#"{"scale":1,"offset":0,"other":1}"#,
    ] {
        assert!(serde_json::from_str::<OpacityAdjustment>(json).is_err());
    }
    let mut newer = model(&[-0., 1., 2.]);
    newer.compact(newer.version(), &[0, 1]).unwrap();
    newer.swap(newer.version(), 0, 1).unwrap();
    assert!(matches!(s.evaluate(&newer), Err(SourceChanged { .. })));
    check(&mut s);
}

#[test]
fn invalid_scoped_logit_aborts_candidate() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let p = model(&[-0., invalid]);
        let mut s = ModifierEvaluator::new(&p);
        s.add(translate(A)).unwrap();
        let original = evaluate(&mut s, &p, 0, 1);
        let prefix = s.cache[0].clone().unwrap();
        s.add(ModifierNode::new(
            B,
            Edit(OpacityAdjustment::new(0., 1.).unwrap()),
        ))
        .unwrap();
        assert_eq!(s.evaluate(&p).unwrap_err(), InvalidGaussian);
        assert_eq!(s.cache.len(), 1);
        assert!(Arc::ptr_eq(&prefix, s.cache[0].as_ref().unwrap()));
        s.set_scope(B, ModifierScope::ids([StablePointId(1)]))
            .unwrap();
        let scoped = evaluate(&mut s, &p, 1, 1);
        assert_eq!(
            scoped.parameters().opacity_logits()[1].to_bits(),
            invalid.to_bits()
        );
        s.set_enabled(B, false).unwrap();
        assert!(std::ptr::eq(
            evaluate(&mut s, &p, 1, 1).parameters(),
            original.parameters()
        ));
    }
}

#[test]
fn editing_after_geometry_visibility_and_color_reuses_every_prefix_arc() {
    let p = model(&[-0., 1., -1., 2., -2.]);
    let mut s = ModifierEvaluator::new(&p);
    let pose = Transform {
        translation: [1., 0., 0.],
        ..Default::default()
    };
    let crop = CropVolume::sphere(
        Transform {
            translation: [2., 0., 2.],
            ..Default::default()
        },
        0.5,
        CropKeep::KeepOutside,
    )
    .unwrap();
    for (i, action) in [
        Modifier::Transform(pose),
        Modifier::Crop(crop),
        Modifier::Hide,
        Modifier::LogicalDelete,
        Modifier::noise_removal(0.1, 2.).unwrap(),
        Modifier::ColorCorrection(ColorCorrection::new([0.75; 3], 0., 1., 1.).unwrap()),
    ]
    .into_iter()
    .enumerate()
    {
        let mut node = ModifierNode::new(ModifierId(i as u64), action);
        if (1..=4).contains(&i) {
            node.scope = ModifierScope::ids([StablePointId(i as u64)]);
        }
        s.add(node).unwrap();
    }
    let filtered = evaluate(&mut s, &p, 0, 6);
    assert_eq!(
        filtered.visibility().unwrap(),
        [false, false, false, false, true]
    );
    let prefix = s.cache.clone();
    let id = ModifierId(6);
    s.add(ModifierNode::new(
        id,
        Edit(OpacityAdjustment::new(0., 1.).unwrap()),
    ))
    .unwrap();
    let all = evaluate(&mut s, &p, 6, 1);
    assert_eq!(all.visibility(), filtered.visibility());
    s.set_scope(id, ModifierScope::Mask(ModifierMask::Visibility))
        .unwrap();
    s.set_modifier(id, Edit(OpacityAdjustment::new(0., 0.5).unwrap()))
        .unwrap();
    let local = evaluate(&mut s, &p, 6, 1);
    let mut expected = filtered.parameters().clone();
    expected.opacity_logits_mut()[4] = 0.;
    assert_eq!(local.parameter_bytes(), bytes(&expected));
    assert!(Arc::ptr_eq(
        local.visibility.as_ref().unwrap(),
        filtered.visibility.as_ref().unwrap()
    ));
    for (old, new) in prefix.iter().zip(&s.cache) {
        assert!(Arc::ptr_eq(old.as_ref().unwrap(), new.as_ref().unwrap()));
    }
}
