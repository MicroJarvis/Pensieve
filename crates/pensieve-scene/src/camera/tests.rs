use super::*;
use crate::{GraphError, NodeKind, ObjectId, Project, SceneId, SceneNode, SceneNodeId};

const SIZE: UVec2 = UVec2::new(800, 600);

#[test]
fn model_names_and_arity_are_strict() {
    for name in [
        "",
        "mystery",
        "FOV",
        "FULL_OPENCV",
        "OPENCV_FISHEYE",
        "RADIAL",
        "SIMPLE_RADIAL",
        "THIN_PRISM_FISHEYE",
    ] {
        assert_eq!(
            Intrinsics::from_colmap(SIZE, name, &[1.0; 8]),
            Err(CameraError::UnsupportedCamera(name.into()))
        );
    }
    for name in ["UNKNOWN", "FISHEYE", "FULL_OPENCV", "RADIAL", "KB4"] {
        assert_eq!(
            Distortion::from_named(name, &[]),
            Err(CameraError::UnsupportedDistortion(name.into()))
        );
    }
    for (name, expected) in [("SIMPLE_PINHOLE", 3), ("PINHOLE", 4), ("OPENCV", 8)] {
        for actual in [expected - 1, expected + 1] {
            assert_eq!(
                Intrinsics::from_colmap(SIZE, name, &vec![1.0; actual]),
                Err(CameraError::ParameterCount { expected, actual })
            );
        }
    }
    assert_eq!(Distortion::from_named("NONE", &[]), Ok(Distortion::None));
    assert_eq!(
        Distortion::from_named("NONE", &[0.0]),
        Err(CameraError::ParameterCount {
            expected: 0,
            actual: 1
        })
    );
    assert_eq!(
        Distortion::from_named("OPENCV", &[0.0; 5]),
        Err(CameraError::ParameterCount {
            expected: 4,
            actual: 5
        })
    );
}

#[test]
fn reject_bad_calibration_and_extrinsics() {
    use CameraError::*;
    for size in [UVec2::ZERO, UVec2::X, UVec2::Y] {
        assert_eq!(
            Intrinsics::from_colmap(size, "PINHOLE", &[1.0; 4]),
            Err(Resolution)
        );
    }
    for f in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for focal in [DVec2::new(f, 1.0), DVec2::new(1.0, f)] {
            assert_eq!(
                Intrinsics::new(SIZE, focal, DVec2::ZERO, Distortion::None),
                Err(FocalLength)
            );
        }
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for i in 0..4 {
            let mut coefficients = [0.0; 4];
            coefficients[i] = bad;
            assert_eq!(
                Distortion::from_named("OPENCV", &coefficients),
                Err(DistortionCoefficients)
            );
            assert_eq!(Pose::from_colmap(coefficients, DVec3::ZERO), Err(Rotation));
        }
        assert_eq!(
            Intrinsics::from_colmap(SIZE, "OPENCV", &[1.0, 1.0, 0.0, 0.0, bad, 0.0, 0.0, 0.0]),
            Err(DistortionCoefficients)
        );
        assert_eq!(
            Intrinsics::from_colmap(SIZE, "PINHOLE", &[1.0, 1.0, bad, 0.0]),
            Err(PrincipalPoint)
        );
        assert_eq!(
            Pose::new(DQuat::IDENTITY, DVec3::splat(bad)),
            Err(Translation)
        );
    }
    assert_eq!(Pose::from_colmap([0.0; 4], DVec3::ZERO), Err(Rotation));
}

#[test]
fn calibration_is_bound_to_live_camera_nodes_only() {
    let mut project = Project::new(SceneId(1));
    let id = SceneNodeId(2);
    let camera = Camera {
        intrinsics: Intrinsics::from_colmap(SIZE, "SIMPLE_PINHOLE", &[500.0, 400.0, 300.0])
            .unwrap(),
        pose: Pose::from_colmap([2.0, 0.0, 0.0, 0.0], DVec3::ZERO).unwrap(),
        clip: ClipPlanes::new(0.1, 10.0).unwrap(),
    };
    let node = |kind| SceneNode {
        name: "path".into(),
        parent: None,
        kind,
    };
    assert_eq!(
        project.set_camera(id, camera),
        Err(GraphError::Missing(ObjectId::Node(id)))
    );
    project.add_node(id, node(NodeKind::Group)).unwrap();
    assert_eq!(
        project.set_camera(id, camera),
        Err(GraphError::ExpectedCamera(id))
    );
    project.remove_node(id).unwrap();
    project.add_node(id, node(NodeKind::Camera)).unwrap();
    project.set_camera(id, camera).unwrap();
    assert_eq!(project.camera(id), Ok(Some(&camera)));
    project.remove_node(id).unwrap();
    project.add_node(id, node(NodeKind::Camera)).unwrap();
    assert_eq!(project.camera(id), Ok(None));
}

#[test]
fn clip_planes_and_pixel_centers() {
    for (near, far) in [
        (-1.0, 1.0),
        (0.0, 1.0),
        (1.0, 1.0),
        (2.0, 1.0),
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
        (1.0, f64::NAN),
    ] {
        assert_eq!(ClipPlanes::new(near, far), Err(CameraError::ClipPlanes));
    }
    let k = Intrinsics::from_colmap(SIZE, "SIMPLE_PINHOLE", &[500.0, 400.0, 300.0]).unwrap();
    assert_eq!(k.pixel_center(UVec2::ZERO), Ok(DVec2::splat(0.5)));
    assert_eq!(
        k.pixel_center(SIZE - UVec2::ONE),
        Ok(DVec2::new(799.5, 599.5))
    );
    assert_eq!(
        k.pixel_center(UVec2::new(800, 0)),
        Err(CameraError::PixelIndex)
    );
    assert_eq!(k.screen_ndc(DVec2::ZERO), DVec2::new(-1.0, 1.0));
    assert_eq!(k.screen_ndc(SIZE.as_dvec2()), DVec2::new(1.0, -1.0));
}
