use super::*;
use crate::EditMasks;

fn correction(c: ColorCorrection) -> Modifier {
    Modifier::ColorCorrection(c)
}

#[test]
fn replay_scopes_and_neutral_controls_cover_every_layout() {
    let identity = ColorCorrection::default();
    assert!(identity.is_identity());
    let balanced = ColorCorrection::new([0.5; 3], 0.25, 1., 2.).unwrap();
    assert!(balanced.is_identity());
    assert!(
        !ColorCorrection {
            bias: 0.25f32.next_up(),
            ..balanced
        }
        .is_identity()
    );
    let gray = ColorCorrection::new([1.; 3], 0.125, 0., 1.).unwrap();
    assert!(!gray.is_identity());
    for k in [1, 4, 9, 16, 25] {
        let mut masks = EditMasks::new(3).unwrap();
        masks.set(Mask::Selection, 1, true).unwrap();
        let sh = (0..9 * k)
            .map(|i| if i % 3 == 1 { -0. } else { i as f32 / 16. })
            .collect();
        let model = PackedGaussians::from_parts(3, k, vec![0.; 30], sh, vec![0.; 3]).unwrap();
        let p = AssetPoints::new(AssetId(156), model, masks, 42).unwrap();
        let mut stack = ModifierEvaluator::new(&p);
        stack
            .add(ModifierNode::new(A, correction(identity)))
            .unwrap();
        assert!(evaluate(&mut stack, &p, 0, 1).is_bypassed());
        stack.set_modifier(A, correction(gray)).unwrap();
        stack
            .set_scope(A, ModifierScope::Mask(ModifierMask::Selection))
            .unwrap();
        let selected = evaluate(&mut stack, &p, 0, 1);
        let before = p.parameters().sh().as_chunks::<3>().0;
        for (i, actual) in selected
            .parameters()
            .sh()
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
        {
            if (k..2 * k).contains(&i) {
                let [r, g, b] = before[i].map(f64::from);
                let dc_bias = if i == k {
                    0.125 / 0.28209479177387814
                } else {
                    0.
                };
                let expected = 0.2126 * r + 0.7152 * g + 0.0722 * b + dc_bias;
                assert!(
                    actual
                        .iter()
                        .all(|&x| (f64::from(x) - expected).abs() < 1e-6)
                );
            } else {
                assert_eq!(actual.map(f32::to_bits), before[i].map(f32::to_bits));
            }
        }
        let mut hide = ModifierNode::new(B, Modifier::Hide);
        hide.scope = ModifierScope::ids([StablePointId(43), StablePointId(45)]);
        stack.add(hide).unwrap();
        stack.reorder(B, 0).unwrap();
        stack
            .set_scope(A, ModifierScope::Mask(ModifierMask::Visibility))
            .unwrap();
        stack
            .add(ModifierNode::new(C, correction(identity)))
            .unwrap();
        let scoped = evaluate(&mut stack, &p, 0, 3);
        assert_eq!(scoped.parameter_bytes(), selected.parameter_bytes());
        assert_eq!(scoped.visibility().unwrap(), [false, true, false]);
        let prefix = stack.cache[1].as_ref().unwrap();
        assert!(std::ptr::eq(
            prefix.parameters.as_deref().unwrap(),
            scoped.parameters()
        ));
        let nodes: Vec<ModifierNode> =
            serde_json::from_str(&serde_json::to_string(stack.nodes()).unwrap()).unwrap();
        let mut replay = ModifierEvaluator::new(&p);
        for node in nodes {
            replay.add(node).unwrap();
        }
        let repeated = evaluate(&mut replay, &p, 0, 3);
        assert_eq!(repeated.parameter_bytes(), scoped.parameter_bytes());
        assert_eq!(repeated.visibility(), scoped.visibility());
        stack
            .set_modifier(
                A,
                correction(ColorCorrection {
                    contrast: 0.,
                    ..gray
                }),
            )
            .unwrap();
        let flat = evaluate(&mut stack, &p, 1, 2);
        assert!(
            flat.parameters().sh()[3 * k..6 * k]
                .iter()
                .all(|&v| v == 0.)
        );
    }
}

#[test]
fn rejected_edits_preserve_version_output_and_all_arcs() {
    let p = points();
    let mut stack = ModifierEvaluator::new(&p);
    stack.add(translate(A)).unwrap();
    let mut hide = ModifierNode::new(B, Modifier::Hide);
    hide.scope = ModifierScope::ids([StablePointId(2)]);
    stack.add(hide).unwrap();
    let c = ColorCorrection::new([0., 1., 8.], -1., 8., 8.).unwrap();
    stack.add(ModifierNode::new(C, correction(c))).unwrap();
    let published = evaluate(&mut stack, &p, 0, 3);
    let old = stack.clone();
    let check = |s: &mut ModifierEvaluator| {
        assert_eq!(s.nodes(), old.nodes());
        assert_eq!(s.stack_version(), published.stack_version());
        let result = evaluate(s, &p, 3, 0);
        assert!(std::ptr::eq(result.parameters(), published.parameters()));
        assert_eq!(result.parameter_bytes(), published.parameter_bytes());
        assert!(Arc::ptr_eq(
            result.visibility.as_ref().unwrap(),
            published.visibility.as_ref().unwrap()
        ));
        for (a, b) in s.cache.iter().zip(&old.cache) {
            assert!(Arc::ptr_eq(a.as_ref().unwrap(), b.as_ref().unwrap()));
        }
    };
    let id = ModifierId(9);
    for (x, bias) in [
        (f32::NAN, f32::NAN),
        (f32::INFINITY, f32::INFINITY),
        (f32::NEG_INFINITY, f32::NEG_INFINITY),
        (-f32::EPSILON, -1f32.next_up()),
        (8f32.next_up(), 1f32.next_up()),
    ] {
        for bad in [
            ColorCorrection {
                gain: [x, 1., 1.],
                ..c
            },
            ColorCorrection {
                gain: [1., x, 1.],
                ..c
            },
            ColorCorrection {
                gain: [1., 1., x],
                ..c
            },
            ColorCorrection { saturation: x, ..c },
            ColorCorrection { contrast: x, ..c },
            ColorCorrection { bias, ..c },
        ] {
            assert_eq!(bad.validate(), Err(InvalidColorCorrection));
            assert_eq!(
                stack.add(ModifierNode::new(id, correction(bad))),
                Err(InvalidColorCorrection)
            );
            check(&mut stack);
            assert_eq!(
                stack.set_modifier(C, correction(bad)),
                Err(InvalidColorCorrection)
            );
            check(&mut stack);
        }
    }
    let mut node = ModifierNode::new(id, correction(c));
    node.scope = ModifierScope::ids([StablePointId(99)]);
    assert_eq!(
        stack.add(node.clone()),
        Err(UnknownPoint(StablePointId(99)))
    );
    check(&mut stack);
    assert_eq!(
        stack.set_scope(C, node.scope),
        Err(UnknownPoint(StablePointId(99)))
    );
    check(&mut stack);
    assert_eq!(
        stack.add(ModifierNode::new(C, correction(c))),
        Err(DuplicateId(C))
    );
    check(&mut stack);
    assert_eq!(
        stack.set_modifier(id, correction(c)),
        Err(UnknownModifier(id))
    );
    check(&mut stack);
    assert_eq!(stack.reorder(C, 3), Err(InvalidIndex(3)));
    check(&mut stack);
    for json in [
        r#"{"gain":[1,1,1],"bias":1.1,"saturation":1,"contrast":1}"#,
        r#"{"gain":[1,1,1],"bias":0,"saturation":1,"contrast":1,"extra":0}"#,
    ] {
        assert!(serde_json::from_str::<ColorCorrection>(json).is_err());
    }
}

#[test]
fn overflow_does_not_publish_partial_rows_or_cache() {
    let mut model = points().parameters().clone();
    model.sh_mut()[5] = f32::MAX;
    let p = AssetPoints::fresh(AssetId(156), model).unwrap();
    let mut stack = ModifierEvaluator::new(&p);
    stack.add(translate(A)).unwrap();
    let first = evaluate(&mut stack, &p, 0, 1);
    stack
        .add(ModifierNode::new(
            B,
            correction(ColorCorrection {
                gain: [2.; 3],
                ..Default::default()
            }),
        ))
        .unwrap();
    assert_eq!(stack.evaluate(&p).unwrap_err(), EvaluationFailed);
    assert_eq!(stack.cache.len(), 1);
    stack.set_enabled(B, false).unwrap();
    let next = evaluate(&mut stack, &p, 1, 1);
    assert!(std::ptr::eq(first.parameters(), next.parameters()));
}
