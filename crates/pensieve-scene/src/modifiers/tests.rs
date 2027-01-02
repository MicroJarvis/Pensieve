use super::*;
use crate::AssetId;
use ModifierError::*;

fn points() -> AssetPoints {
    let p = PackedGaussians::from_parts(
        2,
        1,
        vec![
            1., -0., 3., 1., 0., 0., 0., -1., -2., -3., -2., 5., 4., 0., 1., 0., 0., -4., -5., -6.,
        ],
        vec![1., -0., 3., 4., 5., 6.],
        vec![-0., -2.],
    )
    .unwrap();
    AssetPoints::fresh(AssetId(151), p).unwrap()
}
fn bytes(p: &PackedGaussians) -> Vec<u8> {
    let (t, s, o) = p.clone().into_parts();
    t.into_iter()
        .chain(s)
        .chain(o)
        .flat_map(f32::to_ne_bytes)
        .collect()
}
const A: ModifierId = ModifierId(1);
const B: ModifierId = ModifierId(2);
const C: ModifierId = ModifierId(3);
const OFFSET: [f32; 3] = [1., -2., 4.];
const SCALE: [f32; 3] = [2., 4., 0.5];
fn translate(id: ModifierId) -> ModifierNode {
    ModifierNode::new(id, Modifier::translate(OFFSET).unwrap())
}
fn stack(p: &AssetPoints) -> ModifierEvaluator {
    let mut s = ModifierEvaluator::new(p);
    s.add(translate(A)).unwrap();
    s.add(ModifierNode::new(B, Modifier::scale(SCALE).unwrap()))
        .unwrap();
    s
}

#[test]
fn repeated_generation_reuses_prefix_and_exposes_revision_identity() {
    let p = points();
    let mut stack = stack(&p);
    let first = stack.evaluate(&p).unwrap();
    let first_revision = stack.revision_identity();
    assert_eq!(stack.evaluation_counts(), (1, 0));
    let second = stack.evaluate(&p).unwrap();
    assert_eq!(stack.evaluation_counts(), (2, 1));
    assert_eq!(first.generation(), second.generation());
    assert_eq!(first.revision_identity(), second.revision_identity());
    assert_eq!(first_revision, second.revision_identity());
    assert_eq!(stack.cache_stats().recomputed_nodes, 0);
    assert_eq!(stack.cache_stats().reused_nodes, 2);
    stack
        .set_modifier(A, Modifier::translate([2., 0., 0.]).unwrap())
        .unwrap();
    let changed = stack.evaluate(&p).unwrap();
    assert_ne!(changed.revision_identity(), first_revision);
    assert_eq!(stack.evaluation_counts(), (3, 1));
    assert_eq!(stack.cache_stats().recomputed_nodes, 2);
}

// Check the live and history copies around every successful evaluation.
fn evaluate(
    s: &mut ModifierEvaluator,
    p: &AssetPoints,
    reused: usize,
    computed: usize,
) -> EvaluatedScene {
    let original = p.snapshot_at(p.version()).unwrap();
    let raw = bytes(&original.parameters);
    let result = s.evaluate(p).unwrap();
    assert!(original.matches(p));
    assert_eq!(bytes(p.parameters()), raw);
    assert_eq!(
        bytes(&p.snapshot_at(original.version).unwrap().parameters),
        raw
    );
    assert_eq!(result.ids(), original.ids());
    assert_eq!(result.source_version(), original.version);
    assert_eq!(result.snapshot_version(), original.version);
    assert_eq!(result.stack_version(), s.stack_version());
    assert_eq!(
        s.cache_stats(),
        CacheStats {
            reused_nodes: reused,
            recomputed_nodes: computed,
            invalidated_from: (computed != 0).then_some(reused)
        }
    );
    if result.is_bypassed() {
        assert_eq!(result.parameter_bytes(), raw);
    }
    result
}

#[test]
fn noncommuting_orders_match_independent_row_formulas() {
    let p = points();
    let original = p.snapshot_at(p.version()).unwrap();
    let mut s = stack(&p);
    let ab = evaluate(&mut s, &p, 0, 2);
    s.reorder_at(1, 0).unwrap();
    let ba = evaluate(&mut s, &p, 0, 2);
    let mut expected_ab = original.parameters.clone();
    let mut expected_ba = original.parameters.clone();
    for (i, row) in original
        .parameters
        .transforms()
        .as_chunks::<10>()
        .0
        .iter()
        .enumerate()
    {
        for c in 0..3 {
            let j = i * 10 + c;
            expected_ab.transforms_mut()[j] = (row[c] + OFFSET[c]) * SCALE[c];
            expected_ba.transforms_mut()[j] = row[c] * SCALE[c] + OFFSET[c];
            let log_scale = row[7 + c] + SCALE[c].ln();
            expected_ab.transforms_mut()[j + 7] = log_scale;
            expected_ba.transforms_mut()[j + 7] = log_scale;
        }
    }
    assert_eq!(ab.parameter_bytes(), bytes(&expected_ab));
    assert_eq!(ba.parameter_bytes(), bytes(&expected_ba));
    assert_ne!(ab.parameter_bytes(), ba.parameter_bytes());
    assert!(original.matches(&p));
}

#[test]
fn suffix_invalidation_and_shared_prefix() {
    let p = points();
    let mut s = stack(&p);
    evaluate(&mut s, &p, 0, 2);
    let first = s.cache[0].clone().unwrap();
    s.add(translate(C)).unwrap();
    evaluate(&mut s, &p, 2, 1);
    s.set_modifier(B, Modifier::scale([3.; 3]).unwrap())
        .unwrap();
    let changed = evaluate(&mut s, &p, 1, 2);
    assert_eq!(changed.parameters().transforms()[0], 7.);
    s.set_scope(B, ModifierScope::ids([StablePointId(2)]))
        .unwrap();
    assert_eq!(evaluate(&mut s, &p, 1, 2).parameters().transforms()[0], 3.);
    s.reorder_at(1, 2).unwrap();
    evaluate(&mut s, &p, 1, 2);
    s.reorder(B, 1).unwrap();
    evaluate(&mut s, &p, 1, 2);
    s.set_enabled_at(1, false).unwrap();
    evaluate(&mut s, &p, 1, 2);
    assert!(Arc::ptr_eq(&first, s.cache[1].as_ref().unwrap()));
    s.remove(B).unwrap();
    evaluate(&mut s, &p, 1, 1);
    assert!(Arc::ptr_eq(&first, s.cache[0].as_ref().unwrap()));
    evaluate(&mut s, &p, 2, 0);
}

#[test]
fn empty_stack_global_switch_individual_bypass_and_clear_are_bit_exact() {
    let p = points();
    let original = p.snapshot_at(p.version()).unwrap();
    let mut s = ModifierEvaluator::new(&p);
    assert!(evaluate(&mut s, &p, 0, 0).is_bypassed());
    s.add(translate(A)).unwrap();
    s.add(translate(B)).unwrap();
    s.set_enabled(A, false).unwrap();
    let nodes = s.nodes().to_vec();
    let active = evaluate(&mut s, &p, 0, 2);
    assert_ne!(active.parameter_bytes(), bytes(p.parameters()));
    s.set_stack_enabled(false).unwrap();
    assert!(evaluate(&mut s, &p, 0, 0).is_bypassed());
    s.set_stack_enabled(true).unwrap();
    assert_eq!(s.nodes(), nodes);
    assert_eq!(
        evaluate(&mut s, &p, 2, 0).parameter_bytes(),
        active.parameter_bytes()
    );
    s.set_enabled(B, false).unwrap();
    assert!(evaluate(&mut s, &p, 1, 1).is_bypassed());
    s.set_enabled(A, true).unwrap();
    assert!(!evaluate(&mut s, &p, 0, 2).is_bypassed());
    s.clear().unwrap();
    assert!(evaluate(&mut s, &p, 0, 0).is_bypassed());
    assert!(original.matches(&p));
}

#[test]
fn live_evaluation_automatically_rebuilds_but_edit_locks_reject_advances() {
    let mut p = points();
    let mut live = stack(&p);
    let old = evaluate(&mut live, &p, 0, 2);
    let original = p.snapshot_at(p.version()).unwrap();
    let mut pinned = ModifierEvaluator::from_snapshot(original.clone());
    pinned.add(translate(A)).unwrap();
    evaluate(&mut pinned, &p, 0, 1);
    let mut modified = original.clone();
    modified.parameters.transforms_mut()[1] = 0.; // same numeric value, different bits
    assert_eq!(
        ModifierEvaluator::from_snapshot(modified)
            .evaluate(&p)
            .unwrap_err(),
        InvalidSnapshot
    );
    let mut next = original.parameters.clone();
    next.transforms_mut()[0] = 11.;
    p.replace_parameters(p.version(), next).unwrap();
    let updated = evaluate(&mut live, &p, 0, 2);
    assert_eq!(updated.parameters().transforms()[0], 24.);
    assert_eq!(updated.stack_version(), old.stack_version());
    assert!(!old.matches_source(&p));
    assert_eq!(
        bytes(&p.snapshot_at(original.version).unwrap().parameters),
        bytes(&original.parameters)
    );
    assert!(matches!(pinned.evaluate(&p), Err(SourceChanged { .. })));
    assert!(matches!(
        live.evaluate(&points()),
        Err(SourceChanged { .. })
    ));
    let other = AssetPoints::fresh(AssetId(999), original.parameters).unwrap();
    assert!(matches!(live.evaluate(&other), Err(SourceChanged { .. })));
    assert_eq!(
        evaluate(&mut live, &p, 2, 0).parameter_bytes(),
        updated.parameter_bytes()
    );
    eprintln!(
        "live auto advance {:?} -> {:?} reused=0 recomputed=2 x=24 stale/locked/wrong-asset=rejected",
        old.source_version(),
        updated.source_version()
    );
}

#[test]
fn masks_and_stable_ids_follow_rows_and_retirement_invalidates_all() {
    let mut p = points();
    let point = p.point_at(p.version(), 0).unwrap();
    let mut s = ModifierEvaluator::new(&p);
    s.add(translate(A)).unwrap();
    s.set_scope(A, ModifierScope::Mask(ModifierMask::Selection))
        .unwrap();
    assert_eq!(
        evaluate(&mut s, &p, 0, 1).parameter_bytes(),
        bytes(p.parameters())
    );
    p.set_mask(point, Mask::Selection, true).unwrap();
    let mut expected = p.parameters().clone();
    expected.transforms_mut()[..3].copy_from_slice(&[2., -2., 7.]);
    assert_eq!(
        evaluate(&mut s, &p, 0, 1).parameter_bytes(),
        bytes(&expected)
    );
    s.set_scope(A, ModifierScope::ids([point.id])).unwrap();
    assert_eq!(
        evaluate(&mut s, &p, 0, 1).parameter_bytes(),
        bytes(&expected)
    );
    p.swap(p.version(), 0, 1).unwrap();
    expected.swap(0, 1).unwrap();
    assert_eq!(
        evaluate(&mut s, &p, 0, 1).parameter_bytes(),
        bytes(&expected)
    );
    s.add(translate(B)).unwrap();
    s.reorder(B, 0).unwrap();
    let before = evaluate(&mut s, &p, 0, 2);
    p.compact(p.version(), &[0]).unwrap();
    let snapshot = p.snapshot_at(p.version()).unwrap();
    assert_eq!(s.evaluate(&p).unwrap_err(), UnknownPoint(point.id));
    assert!(!before.matches_source(&p));
    assert!(s.cache.is_empty());
    assert_eq!(s.source_version(), p.version());
    assert!(snapshot.matches(&p));
    s.set_scope(A, ModifierScope::All).unwrap();
    assert_eq!(evaluate(&mut s, &p, 0, 2).parameters().transforms()[0], 0.);
}

#[test]
fn invalid_indices_ids_and_deserialized_parameters_leave_cache_intact() {
    let p = points();
    let mut s = stack(&p);
    s.set_scope(B, ModifierScope::ids([StablePointId(1)]))
        .unwrap();
    let before = evaluate(&mut s, &p, 0, 2);
    let encoded = serde_json::to_vec(s.nodes()).unwrap();
    let nodes: Vec<ModifierNode> = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(s.nodes(), nodes);
    let bad: Modifier = serde_json::from_str(r#"{"Scale":{"factor":[1,0,1]}}"#).unwrap();
    assert_eq!(s.set_modifier(B, bad.clone()), Err(InvalidScale));
    assert_eq!(s.add(ModifierNode::new(C, bad)), Err(InvalidScale));
    assert_eq!(Modifier::translate([f32::NAN; 3]), Err(NonFiniteParameter));
    for v in [-1., 0., f32::INFINITY, f32::NAN, 1_000_001.] {
        assert_eq!(Modifier::scale([v; 3]), Err(InvalidScale));
    }
    assert_eq!(s.add(translate(A)), Err(DuplicateId(A)));
    assert_eq!(s.set_enabled_at(2, true), Err(InvalidIndex(2)));
    assert_eq!(s.reorder_at(2, 0), Err(InvalidIndex(2)));
    assert_eq!(s.reorder_at(0, 2), Err(InvalidIndex(2)));
    assert_eq!(s.set_enabled(C, false), Err(UnknownModifier(C)));
    assert_eq!(s.reorder(C, 0), Err(UnknownModifier(C)));
    assert_eq!(s.remove(C), Err(UnknownModifier(C)));
    for id in [StablePointId(0), StablePointId(999)] {
        assert_eq!(
            s.set_scope(A, ModifierScope::ids([id])),
            Err(UnknownPoint(id))
        );
    }
    assert_eq!(s.nodes(), nodes);
    assert_eq!(s.stack_version(), before.stack_version());
    assert_eq!(
        evaluate(&mut s, &p, 2, 0).parameter_bytes(),
        before.parameter_bytes()
    );
}

#[test]
fn failed_suffix_does_not_publish_partial_outputs() {
    let p = points();
    let original = p.snapshot_at(p.version()).unwrap();
    let mut s = ModifierEvaluator::new(&p);
    s.add(translate(A)).unwrap();
    evaluate(&mut s, &p, 0, 1);
    s.add(ModifierNode::new(
        B,
        Modifier::translate([f32::MAX; 3]).unwrap(),
    ))
    .unwrap();
    s.add(ModifierNode::new(C, Modifier::scale(SCALE).unwrap()))
        .unwrap();
    assert_eq!(s.evaluate(&p).unwrap_err(), EvaluationFailed);
    assert_eq!(s.cache.len(), 1);
    assert!(original.matches(&p));
    s.set_enabled(C, false).unwrap();
    evaluate(&mut s, &p, 1, 2);
}

#[test]
fn empty_asset_supports_evaluation_and_rejects_nonempty_scope() {
    let p = AssetPoints::fresh(
        AssetId(152),
        PackedGaussians::from_parts(0, 1, vec![], vec![], vec![]).unwrap(),
    )
    .unwrap();
    let mut s = stack(&p);
    assert!(evaluate(&mut s, &p, 0, 2).is_empty());
    let id = StablePointId(1);
    assert_eq!(
        s.set_scope(A, ModifierScope::ids([id])),
        Err(UnknownPoint(id))
    );
    s.clear().unwrap();
    assert!(evaluate(&mut s, &p, 0, 0).is_empty());
}

mod crop;
mod transform;

#[test]
fn hide_and_logical_delete_are_distinct_visibility_nodes_with_stable_scopes() {
    let mut p = points();
    let original = p.snapshot_at(p.version()).unwrap();
    let raw = bytes(&original.parameters);
    let ids = original.ids().to_vec();
    p.set_mask(p.point_at(p.version(), 1).unwrap(), Mask::Selection, true)
        .unwrap();

    let mut stack = ModifierEvaluator::new(&p);
    stack.add(ModifierNode::new(A, Modifier::hide())).unwrap();
    stack.set_scope(A, ModifierScope::ids([ids[0]])).unwrap();
    stack
        .add(ModifierNode::new(B, Modifier::logical_delete()))
        .unwrap();
    stack
        .set_scope(B, ModifierScope::Mask(ModifierMask::Selection))
        .unwrap();

    let hidden = evaluate(&mut stack, &p, 0, 2);
    assert_eq!(hidden.visibility(), Some(&[false, false][..]));
    assert_eq!(hidden.ids(), ids);
    assert_eq!(hidden.parameter_bytes(), raw);
    assert_eq!(hidden.parameters().len(), p.parameters().len());
    assert_eq!(
        serde_json::from_slice::<Vec<ModifierNode>>(&serde_json::to_vec(stack.nodes()).unwrap())
            .unwrap(),
        stack.nodes()
    );

    stack.set_enabled(A, false).unwrap();
    let delete_only = evaluate(&mut stack, &p, 0, 2);
    assert_eq!(delete_only.visibility(), Some(&[true, false][..]));
    stack.set_enabled(A, true).unwrap();
    assert_eq!(
        evaluate(&mut stack, &p, 0, 2).visibility(),
        Some(&[false, false][..])
    );

    stack.remove(B).unwrap();
    let hide_only = evaluate(&mut stack, &p, 1, 0);
    assert_eq!(hide_only.visibility(), Some(&[false, true][..]));
    stack.clear().unwrap();
    let restored = evaluate(&mut stack, &p, 0, 0);
    assert!(restored.is_bypassed());
    assert_eq!(restored.parameter_bytes(), raw);
    assert_eq!(restored.ids(), ids);

    stack
        .add(ModifierNode::new(A, Modifier::logical_delete()))
        .unwrap();
    stack.set_scope(A, ModifierScope::ids([ids[1]])).unwrap();
    p.swap(p.version(), 0, 1).unwrap();
    let reordered = evaluate(&mut stack, &p, 0, 1);
    assert_eq!(reordered.ids(), [ids[1], ids[0]]);
    assert_eq!(reordered.visibility(), Some(&[false, true][..]));
    assert_eq!(reordered.parameter_bytes(), bytes(p.parameters()));
}

#[test]
fn hide_scope_rejects_unknown_ids_atomically_and_preserves_cache() {
    let p = points();
    let mut stack = ModifierEvaluator::new(&p);
    stack.add(ModifierNode::new(A, Modifier::Hide)).unwrap();
    let previous = evaluate(&mut stack, &p, 0, 1);
    let cache = stack.cache[0].clone().unwrap();
    let version = stack.stack_version();
    let unknown = StablePointId(999);
    assert_eq!(
        stack.set_scope(A, ModifierScope::ids([unknown])),
        Err(ModifierError::UnknownPoint(unknown))
    );
    assert_eq!(stack.stack_version(), version);
    assert_eq!(stack.nodes()[0].modifier, Modifier::Hide);
    assert!(std::sync::Arc::ptr_eq(
        &cache,
        stack.cache[0].as_ref().unwrap()
    ));
    let current = evaluate(&mut stack, &p, 1, 0);
    assert_eq!(current.visibility(), previous.visibility());
    assert_eq!(current.parameter_bytes(), previous.parameter_bytes());
}

#[test]
fn hide_delete_large_overlapping_ids_preserve_locked_publication() {
    const N: usize = 65_537;
    let model =
        PackedGaussians::from_parts(N, 1, vec![0.; N * 10], vec![0.; N * 3], vec![1.; N]).unwrap();
    let mut p = AssetPoints::new(
        AssetId(154),
        model,
        crate::EditMasks::new(N).unwrap(),
        u32::MAX.into(),
    )
    .unwrap();
    let snapshot = p.snapshot_at(p.version()).unwrap();
    let mut stack = ModifierEvaluator::from_snapshot(snapshot.clone());
    for (id, modifier, stride) in [(A, Modifier::Hide, 2), (B, Modifier::LogicalDelete, 3)] {
        let mut node = ModifierNode::new(id, modifier);
        node.scope = ModifierScope::ids(snapshot.ids().iter().copied().step_by(stride));
        stack.add(node).unwrap();
    }
    let published = evaluate(&mut stack, &p, 0, 2);
    let cached = stack.cache.clone();
    let unchanged = |current: &ModifierEvaluator| {
        assert_eq!(current.source_version(), snapshot.version);
        assert_eq!(current.stack_version(), published.stack_version());
        assert_eq!(current.cache.len(), cached.len());
        for (a, b) in current.cache.iter().zip(&cached) {
            assert!(Arc::ptr_eq(a.as_ref().unwrap(), b.as_ref().unwrap()));
        }
    };
    let retired = StablePointId(u32::MAX.into());
    assert_eq!(
        stack.set_scope(B, ModifierScope::ids([snapshot.ids()[N - 1], retired])),
        Err(UnknownPoint(retired))
    );
    unchanged(&stack);
    stack.set_enabled(A, false).unwrap();
    let restored = evaluate(&mut stack, &p, 0, 2);
    for row in 0..N {
        assert_eq!(published.is_visible(row), row % 2 != 0 && row % 3 != 0);
        assert_eq!(restored.is_visible(row), row % 3 != 0);
    }
    assert_eq!(published.parameter_bytes(), bytes(p.parameters()));
    let cache = stack.cache.clone();
    p.swap(p.version(), 0, N - 1).unwrap();
    assert_eq!(
        stack.evaluate(&p).unwrap_err(),
        SourceChanged {
            expected: snapshot.version,
            actual: p.version()
        }
    );
    assert_eq!(stack.stack_version(), restored.stack_version());
    assert_eq!(stack.source_version(), snapshot.version);
    assert!(Arc::ptr_eq(
        stack.cache[1].as_ref().unwrap(),
        cache[1].as_ref().unwrap()
    ));
    assert_eq!(restored.ids(), snapshot.ids());
}

mod color;
mod noise_removal;
mod opacity;

#[test]
fn default_order_is_stable_and_explicit() {
    let p = points();
    let mut s = ModifierEvaluator::new(&p);
    for (id, op) in [
        (
            7,
            Modifier::OpacityAdjustment(OpacityAdjustment::new(0.8, 0.).unwrap()),
        ),
        (
            6,
            Modifier::ColorCorrection(ColorCorrection::new([0.9; 3], 0., 1., 1.).unwrap()),
        ),
        (5, Modifier::noise_removal(0.2, 1.).unwrap()),
        (4, Modifier::LogicalDelete),
        (3, Modifier::Hide),
        (
            2,
            Modifier::Crop(
                CropVolume::sphere(Default::default(), 1., CropKeep::KeepInside).unwrap(),
            ),
        ),
        (9, Modifier::Transform(Default::default())),
        (8, Modifier::Transform(Default::default())),
        (1, Modifier::translate(OFFSET).unwrap()),
    ] {
        s.add(ModifierNode::new(ModifierId(id), op)).unwrap();
    }
    let before = s.evaluate(&p).unwrap();
    s.sort_default().unwrap();
    assert_eq!(
        s.nodes().iter().map(|n| n.id.0).collect::<Vec<_>>(),
        [9, 8, 1, 2, 4, 3, 5, 6, 7]
    );
    assert!(s.validate_result(&p, &before).is_err());
    let sorted = s.evaluate(&p).unwrap();
    assert_eq!(s.cache_stats().recomputed_nodes, 9);
    s.sort_default().unwrap();
    s.validate_result(&p, &sorted).unwrap();
}

#[test]
fn user_reorder_survives_evaluation_and_default_sort_keeps_equal_stages() {
    let p = points();
    let mut s = stack(&p);
    s.add(ModifierNode::new(C, Modifier::Hide)).unwrap();
    s.sort_default().unwrap();
    s.reorder(B, 0).unwrap();
    s.reorder(C, 0).unwrap();
    s.evaluate(&p).unwrap();
    assert_eq!(
        s.nodes().iter().map(|n| n.id).collect::<Vec<_>>(),
        [C, B, A]
    );
    s.sort_default().unwrap();
    assert_eq!(
        s.nodes().iter().map(|n| n.id).collect::<Vec<_>>(),
        [B, A, C]
    );
}
