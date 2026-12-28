use super::*;
use glam::DQuat;

fn points() -> AssetPoints {
    let parameters = PackedGaussians::from_parts(
        5,
        1,
        [
            -2., 0., 0., 1., 0., 0., 0., -2., -2., -2., // 1
            -0.5, 0., 0., 1., 0., 0., 0., -2., -2., -2., // 2
            0., 0., 0., 1., 0., 0., 0., -2., -2., -2., // 3
            0.5, 0., 0., 1., 0., 0., 0., -2., -2., -2., // 4
            2., 0., 0., 1., 0., 0., 0., -2., -2., -2., // 5
        ]
        .to_vec(),
        vec![0.; 15],
        vec![0.; 5],
    )
    .unwrap();
    AssetPoints::fresh(AssetId(153), parameters).unwrap()
}

fn ids(scene: &EvaluatedScene) -> Vec<StablePointId> {
    scene
        .ids()
        .iter()
        .enumerate()
        .filter_map(|(row, id)| scene.is_visible(row).then_some(*id))
        .collect()
}

#[test]
fn crop_transform_order_has_distinct_stable_id_sets() {
    let points = points();
    let crop = CropVolume::boxed(Transform::default(), [0.75; 3], CropKeep::KeepInside).unwrap();
    let shift = Transform {
        translation: [1., 0., 0.],
        ..Default::default()
    };
    let mut s = ModifierEvaluator::new(&points);
    s.add(ModifierNode::new(A, Modifier::Crop(crop))).unwrap();
    s.add(ModifierNode::new(B, Modifier::Transform(shift)))
        .unwrap();
    let a = evaluate(&mut s, &points, 0, 2);
    s.reorder(B, 0).unwrap();
    let b = evaluate(&mut s, &points, 0, 2);
    // Scalar reference, no TRS, quaternion or crop helpers.
    for (result, offset) in [(&a, 0.), (&b, 1.)] {
        let mut expected = Vec::new();
        for (row, xyz) in points
            .parameters()
            .transforms()
            .as_chunks::<10>()
            .0
            .iter()
            .enumerate()
        {
            let x = f64::from(xyz[0]) + offset;
            let visible =
                (-0.75..=0.75).contains(&x) && xyz[1].abs() <= 0.75 && xyz[2].abs() <= 0.75;
            assert_eq!(result.is_visible(row), visible);
            if visible {
                expected.push(points.point_at(points.version(), row).unwrap().id);
            }
            assert_eq!(
                &result.parameters().transforms()[row * 10..row * 10 + 3],
                &[xyz[0] + 1., xyz[1], xyz[2]]
            );
        }
        assert_eq!(ids(result), expected);
    }
    s.set_enabled(A, false).unwrap();
    assert_eq!(ids(&evaluate(&mut s, &points, 1, 1)).len(), 5);
    s.set_enabled(A, true).unwrap();
    assert_eq!(ids(&evaluate(&mut s, &points, 1, 1)), ids(&b));
    s.set_modifier(
        A,
        Modifier::Crop(CropVolume {
            keep: CropKeep::KeepOutside,
            ..crop
        }),
    )
    .unwrap();
    let outside = evaluate(&mut s, &points, 1, 1);
    for row in 0..5 {
        assert_ne!(outside.is_visible(row), b.is_visible(row));
    }
    s.set_enabled(B, false).unwrap();
    assert_eq!(
        evaluate(&mut s, &points, 0, 2).parameter_bytes(),
        bytes(points.parameters())
    );
    assert_eq!(
        ids(&a),
        [StablePointId(2), StablePointId(3), StablePointId(4)]
    );
    assert_eq!(ids(&b), [StablePointId(2)]);
    assert_ne!(ids(&a), ids(&b));
    assert_eq!(a.ids(), b.ids());
    assert_eq!(points.parameters().len(), 5);
}

#[test]
fn crop_keep_modes_are_complements_with_inclusive_tolerance() {
    let points = points();
    let inside = CropVolume::boxed(Transform::default(), [0.5; 3], CropKeep::KeepInside).unwrap();
    let outside = CropVolume::boxed(Transform::default(), [0.5; 3], CropKeep::KeepOutside).unwrap();
    for row in points.parameters().transforms().as_chunks::<10>().0 {
        let p = glam::DVec3::new(row[0] as f64, row[1] as f64, row[2] as f64);
        assert_ne!(inside.keeps(p), outside.keeps(p));
    }
    assert!(inside.keeps(glam::DVec3::new(0.5, 0., 0.)));
    assert!(inside.keeps(glam::DVec3::new(0.5 + 1e-10, 0., 0.)));
    assert!(!inside.keeps(glam::DVec3::new(0.5001, 0., 0.)));
}

#[test]
fn rotated_box_sphere_scope_and_invalid_values_are_atomic() {
    let points = points();
    let rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4);
    let rotated = CropVolume::boxed(
        Transform {
            rotation_xyzw: rotation.as_quat().to_array(),
            ..Default::default()
        },
        [0.5, 2., 0.5],
        CropKeep::KeepInside,
    )
    .unwrap();
    let sphere = CropVolume::sphere(Transform::default(), 0.75, CropKeep::KeepInside).unwrap();
    let mut stack = ModifierEvaluator::new(&points);
    stack
        .add(ModifierNode::new(ModifierId(1), Modifier::Crop(rotated)))
        .unwrap();
    stack
        .add(ModifierNode::new(ModifierId(2), Modifier::Crop(sphere)))
        .unwrap();
    stack
        .set_scope(ModifierId(2), ModifierScope::ids([StablePointId(3)]))
        .unwrap();
    let result = stack.evaluate(&points).unwrap();
    assert_eq!(stack.cache_stats().recomputed_nodes, 2);
    assert!(result.has_visibility());
    assert_eq!(result.ids().len(), points.parameters().len());
    assert_eq!(points.parameters().len(), 5);
    for (shape, error) in [
        (
            CropShape::Box {
                half_extents: [0., 1., 1.],
            },
            ModifierError::InvalidVolume,
        ),
        (
            CropShape::Sphere { radius: -1. },
            ModifierError::InvalidVolume,
        ),
        (
            CropShape::Sphere { radius: f32::NAN },
            ModifierError::InvalidVolume,
        ),
    ] {
        assert_eq!(
            stack.set_modifier(
                ModifierId(1),
                Modifier::Crop(CropVolume {
                    transform: Transform::default(),
                    shape,
                    keep: CropKeep::KeepInside,
                })
            ),
            Err(error)
        );
    }
    assert_eq!(stack.stack_version(), result.stack_version());
    assert_eq!(stack.nodes()[0].modifier, Modifier::Crop(rotated));
    stack
        .set_modifier(
            ModifierId(2),
            Modifier::Crop(
                CropVolume::sphere(Transform::default(), 0.5, CropKeep::KeepOutside).unwrap(),
            ),
        )
        .unwrap();
    stack.evaluate(&points).unwrap();
    assert_eq!(stack.cache_stats().reused_nodes, 1);
    assert_eq!(stack.cache_stats().recomputed_nodes, 1);
}

#[test]
fn rotated_scaled_boundary_and_linear_tolerance() {
    let h = std::f32::consts::FRAC_1_SQRT_2;
    let pose = Transform {
        translation: [1., 2., 3.],
        rotation_xyzw: [0., 0., h, h],
        scale: [2., 0.5, 1.],
    };
    for radius in [1e-6_f32, 0.5, 2.] {
        for shape in [
            CropShape::Sphere { radius },
            CropShape::Box {
                half_extents: [radius, 1e6, 0.25],
            },
        ] {
            let inside = CropVolume {
                transform: pose,
                shape,
                keep: CropKeep::KeepInside,
            };
            let outside = CropVolume {
                keep: CropKeep::KeepOutside,
                ..inside
            };
            let r = f64::from(radius);
            for (distance, keep) in [(0., true), (0.5e-9, true), (2e-9, false)] {
                let x = r + distance * r.max(1.);
                // Local X becomes +Y after a quarter turn, with scale two.
                for sign in [-1., 1.] {
                    let world = DVec3::new(1., 2. + sign * 2. * x, 3.);
                    assert_eq!(inside.keeps(world), keep);
                    assert_eq!(outside.keeps(world), !keep);
                }
            }
        }
    }
}

#[test]
fn scopes_intersect_source_and_current_masks_without_touching_peers() {
    let mut p = points();
    for (row, mask, value) in [
        (2, Mask::Visibility, false),
        (0, Mask::Selection, true),
        (1, Mask::Selection, true),
    ] {
        p.set_mask(p.point_at(p.version(), row).unwrap(), mask, value)
            .unwrap();
    }
    let mut peer = ModifierEvaluator::new(&p);
    let original = evaluate(&mut peer, &p, 0, 0);
    assert!(!original.is_visible(5));
    assert_eq!(
        ids(&original).iter().map(|id| id.0).collect::<Vec<_>>(),
        [1, 2, 4, 5]
    );
    let mut s = ModifierEvaluator::new(&p);
    let crop = Modifier::Crop(
        CropVolume::sphere(Transform::default(), 0.75, CropKeep::KeepInside).unwrap(),
    );
    s.add(ModifierNode::new(A, crop.clone())).unwrap();
    s.set_scope(A, ModifierScope::Mask(ModifierMask::Selection))
        .unwrap();
    let selected = evaluate(&mut s, &p, 0, 1);
    assert_eq!(
        selected.visibility().unwrap(),
        [false, true, false, true, true]
    );
    s.add(ModifierNode::new(B, crop)).unwrap();
    s.set_scope(B, ModifierScope::ids([StablePointId(5)]))
        .unwrap();
    s.add(translate(C)).unwrap();
    s.set_scope(C, ModifierScope::Mask(ModifierMask::Visibility))
        .unwrap();
    let result = evaluate(&mut s, &p, 1, 2);
    assert_eq!(
        result.visibility().unwrap(),
        [false, true, false, true, false]
    );
    assert_eq!(
        result
            .parameters()
            .transforms()
            .as_chunks::<10>()
            .0
            .iter()
            .map(|r| r[0])
            .collect::<Vec<_>>(),
        [-2., 0.5, 0., 1.5, 2.]
    );
    assert_eq!(ids(&evaluate(&mut peer, &p, 0, 0)), ids(&original));
    assert_eq!(selected.parameter_bytes(), original.parameter_bytes());
}

#[test]
fn invalid_edits_preserve_cache_and_publication() {
    let p = points();
    let mut s = ModifierEvaluator::new(&p);
    let volume = CropVolume::sphere(Transform::default(), 0.5, CropKeep::KeepOutside).unwrap();
    s.add(ModifierNode::new(A, Modifier::Crop(volume))).unwrap();
    let previous = evaluate(&mut s, &p, 0, 1);
    let cache = s.cache[0].clone().unwrap();
    let value = serde_json::to_value(volume).unwrap();
    assert_eq!(
        serde_json::from_value::<CropVolume>(value.clone()).unwrap(),
        volume
    );
    for path in [
        "/shape/Sphere/radius",
        "/transform/scale/2",
        "/transform/rotation_xyzw/3",
    ] {
        let mut bad = value.clone();
        *bad.pointer_mut(path).unwrap() = 0.into();
        assert!(serde_json::from_value::<CropVolume>(bad).is_err());
    }
    let mut bad = value;
    bad["extra"] = 1.into();
    assert!(serde_json::from_value::<CropVolume>(bad).is_err());
    for v in [
        0.,
        -1.,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-8,
        1e8,
    ] {
        let mut invalid = vec![
            CropVolume {
                shape: CropShape::Sphere { radius: v },
                ..volume
            },
            CropVolume {
                shape: CropShape::Box {
                    half_extents: [1., v, 2.],
                },
                ..volume
            },
            CropVolume {
                transform: Transform {
                    scale: [1., v, 1.],
                    ..Default::default()
                },
                ..volume
            },
            CropVolume {
                transform: Transform {
                    rotation_xyzw: [v; 4],
                    ..Default::default()
                },
                ..volume
            },
        ];
        if !v.is_finite() {
            invalid.push(CropVolume {
                transform: Transform {
                    translation: [0., 0., v],
                    ..Default::default()
                },
                ..volume
            });
        }
        for bad in invalid {
            assert!(s.set_modifier(A, Modifier::Crop(bad)).is_err());
            assert!(s.add(ModifierNode::new(B, Modifier::Crop(bad))).is_err());
            assert_eq!(s.stack_version(), previous.stack_version());
            assert!(Arc::ptr_eq(&cache, s.cache[0].as_ref().unwrap()));
            assert_eq!(s.nodes()[0].modifier, Modifier::Crop(volume));
            let current = evaluate(&mut s, &p, 1, 0);
            assert_eq!(current.visibility(), previous.visibility());
            assert_eq!(current.parameter_bytes(), previous.parameter_bytes());
        }
    }
}

#[test]
fn empty_asset_all_cut_and_nonfinite_centers() {
    let empty = AssetPoints::fresh(
        AssetId(153),
        PackedGaussians::from_parts(0, 1, vec![], vec![], vec![]).unwrap(),
    )
    .unwrap();
    for mut p in [empty, points()] {
        let mut s = ModifierEvaluator::new(&p);
        let volume = CropVolume::sphere(Transform::default(), 10., CropKeep::KeepOutside).unwrap();
        s.add(ModifierNode::new(A, Modifier::Crop(volume))).unwrap();
        let result = evaluate(&mut s, &p, 0, 1);
        assert!(ids(&result).is_empty());
        assert_eq!(result.parameter_bytes(), bytes(p.parameters()));
        if result.is_empty() {
            continue;
        }
        for bad in [f32::INFINITY, f32::NAN] {
            let mut data = p.parameters().clone();
            data.transforms_mut()[10] = bad;
            p.replace_parameters(p.version(), data).unwrap();
            assert_eq!(s.evaluate(&p).unwrap_err(), InvalidGaussian);
            assert!(s.cache.is_empty());
            assert!(ids(&result).is_empty());
        }
    }
}
