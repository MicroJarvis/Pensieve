use pensieve_scene::camera::{Camera, ClipPlanes, Intrinsics, Pose};
use pensieve_viewport::{OrthographicProjection, ProjectionMode, picking::PickQuery};

fn camera() -> Camera {
    Camera {
        pose: Pose::from_colmap([1., 0., 0., 0.], [0., 0., -4.].into()).unwrap(),
        intrinsics: Intrinsics::from_colmap(
            [1600, 900].into(),
            "PINHOLE",
            &[900., 900., 800., 450.],
        )
        .unwrap(),
        clip: ClipPlanes::new(0.1, 100.).unwrap(),
    }
}

#[test]
fn orthographic_pick_query_preserves_projection_mode() {
    let camera = camera();
    let projection = OrthographicProjection::from_camera_with_fov(camera, 4., 45_f64.to_radians());
    let query = PickQuery::new_with_projection(
        camera,
        [799, 449],
        [2, 2],
        4,
        ProjectionMode::Orthographic,
        Some(projection),
    )
    .unwrap();
    assert_eq!(query.projection(), ProjectionMode::Orthographic);
    assert_eq!(query.orthographic(), Some(projection));
}

#[test]
fn orthographic_half_height_falls_back_for_invalid_fov() {
    let camera = camera();
    let projection = OrthographicProjection::from_camera_with_fov(camera, 4., f64::NAN);
    let expected =
        OrthographicProjection::half_height_for(4., OrthographicProjection::DEFAULT_FOV_Y);
    assert_eq!(projection.half_height(), expected);
}
