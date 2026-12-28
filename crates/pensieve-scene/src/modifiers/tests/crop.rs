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
    let mut crop_then_shift = ModifierEvaluator::new(&points);
    crop_then_shift
        .add(ModifierNode::new(ModifierId(1), Modifier::Crop(crop)))
        .unwrap();
    crop_then_shift
        .add(ModifierNode::new(ModifierId(2), Modifier::Transform(shift)))
        .unwrap();
    let mut shift_then_crop = ModifierEvaluator::new(&points);
    shift_then_crop
        .add(ModifierNode::new(ModifierId(1), Modifier::Transform(shift)))
        .unwrap();
    shift_then_crop
        .add(ModifierNode::new(ModifierId(2), Modifier::Crop(crop)))
        .unwrap();
    let a = crop_then_shift.evaluate(&points).unwrap();
    let b = shift_then_crop.evaluate(&points).unwrap();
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
