use super::*;
use pensieve_engine::PackedGaussians;
use pensieve_scene::AssetId;
use pensieve_scene::modifiers::ModifierNode;

const ID: ModifierId = ModifierId(152);
fn setup(log: f32) -> (AssetPoints, ModifierEvaluator) {
    let parameters = PackedGaussians::from_parts(
        1,
        1,
        vec![1., 2., 3., 1., 0., 0., 0., log, log, log],
        vec![0.; 3],
        vec![0.],
    )
    .unwrap();
    let points = AssetPoints::fresh(AssetId(152), parameters).unwrap();
    let mut stack = ModifierEvaluator::new(&points);
    stack
        .add(ModifierNode::new(
            ID,
            Modifier::Transform(Transform::default()),
        ))
        .unwrap();
    (points, stack)
}

fn ray(at: DVec3) -> Ray {
    let origin = DVec3::new(4., 5., 6.);
    Ray {
        origin,
        direction: (at - origin).normalize(),
    }
}

#[test]
fn all_axes_and_rings() {
    for (axis, n, u, v) in [
        (Axis::X, DVec3::X, DVec3::Y, DVec3::Z),
        (Axis::Y, DVec3::Y, DVec3::Z, DVec3::X),
        (Axis::Z, DVec3::Z, DVec3::X, DVec3::Y),
    ] {
        let (points, mut stack) = setup(0.);
        let handle = Handle::Rotate(axis);
        assert_eq!(
            handle.geometry(Transform::default(), 2.).unwrap(),
            Geometry::Ring {
                center: DVec3::ZERO,
                normal: n,
                radius: 2.
            }
        );
        let result = Drag::begin(&mut stack, ID, handle, 2., ray(u * 2.))
            .unwrap()
            .update(&points, ray(v * 2.))
            .unwrap();
        let p = DVec3::new(1., 2., 3.);
        let expected = n * p.dot(n) + n.cross(p);
        let actual = glam::Vec3::from_slice(result.parameters().transforms()).as_dvec3();
        assert!(expected.abs_diff_eq(actual, 1e-6));
        let (points, mut stack) = setup(0.);
        let handle = Handle::Translate(axis);
        assert_eq!(
            handle.geometry(Transform::default(), 2.).unwrap(),
            Geometry::Segment {
                origin: DVec3::ZERO,
                tip: n * 2.
            }
        );
        let mut drag = Drag::begin(&mut stack, ID, handle, 2., ray(n)).unwrap();
        drag.update(&points, ray(n * 2.)).unwrap();
        let result = drag.update(&points, ray(n * 3.)).unwrap();
        assert_eq!(
            &result.parameters().transforms()[..3],
            &(p + n * 2.).as_vec3().to_array()
        );
        let result = Drag::begin(&mut stack, ID, Handle::Scale(axis), 1., ray(n * 3.))
            .unwrap()
            .update(&points, ray(n * 4.))
            .unwrap();
        assert_eq!(
            &result.parameters().transforms()[..3],
            &(p + n * (2. + p.dot(n))).as_vec3().to_array()
        );
        eprintln!(
            "axis={axis:?} ring=+90deg translation=2 scale=2 version={}",
            result.stack_version()
        );
    }
}

#[test]
fn failed_drags_preserve_last_publication_and_recover() {
    let (points, mut stack) = setup(88.);
    let before = stack.evaluate(&points).unwrap();
    let handle = Handle::UniformScale;
    let n = (DVec3::X + DVec3::Y).normalize();
    assert!(matches!(
        Drag::begin(&mut stack, ID, handle, 1., ray(DVec3::ZERO)),
        Err(DragError::AmbiguousRay)
    ));
    let mut drag = Drag::begin(&mut stack, ID, handle, 1., ray(n)).unwrap();
    for (at, error) in [
        (-n, ModifierError::InvalidScale),
        (n * 3., ModifierError::EvaluationFailed),
    ] {
        assert_eq!(
            drag.update(&points, ray(at)).unwrap_err(),
            DragError::Modifier(error)
        );
        assert_eq!(drag.stack.stack_version(), before.stack_version());
        assert_eq!(
            drag.stack.evaluate(&points).unwrap().parameter_bytes(),
            before.parameter_bytes()
        );
        assert_eq!(drag.stack.cache_stats().reused_nodes, 1);
        assert!(before.matches_source(&points));
    }
    assert_eq!(
        drag.update(&points, ray(DVec3::NAN)).unwrap_err(),
        DragError::AmbiguousRay
    );
    let result = drag.update(&points, ray(n * 0.5)).unwrap();
    assert_eq!(result.stack_version(), before.stack_version() + 1);
    assert_eq!(&result.parameters().transforms()[..3], &[0.5, 1., 1.5]);
}

#[test]
fn local_translation_snaps_in_local_basis() {
    let (points, mut stack) = setup(0.);
    let rotated = Transform {
        rotation_xyzw: [
            0.,
            0.,
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ],
        ..Default::default()
    };
    stack
        .set_modifier(ID, Modifier::Transform(rotated))
        .unwrap();
    let mut drag = Drag::begin_in_space(
        &mut stack,
        ID,
        Handle::Translate(Axis::X),
        1.,
        ray(DVec3::Y),
        GizmoSpace::Local,
    )
    .unwrap()
    .with_snap(0.5)
    .unwrap();
    let scene = drag.update(&points, ray(DVec3::Y * 1.26)).unwrap();
    let transforms = scene.parameters().transforms();
    let translation = DVec3::new(
        f64::from(transforms[0]),
        f64::from(transforms[1]),
        f64::from(transforms[2]),
    );
    assert!(translation.abs_diff_eq(DVec3::new(-2., 1.5, 3.), 1e-5));
}
