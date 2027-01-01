use super::*;
use ProjectionError::*;
use glam::{DMat3, DQuat, UVec2};
use pensieve_scene::camera::{ClipPlanes, Intrinsics, Pose};

fn view(lens: Distortion) -> Frustum {
    Frustum(Camera {
        intrinsics: Intrinsics::new(
            UVec2::new(1024, 512),
            DVec2::new(512.0, 256.0),
            DVec2::new(384.0, 256.0),
            lens,
        )
        .unwrap(),
        pose: Pose::new(DQuat::IDENTITY, DVec3::ZERO).unwrap(),
        clip: ClipPlanes::new(1.0, 4.0).unwrap(),
    })
}

#[test]
fn axis_endpoints_are_six_finite_signed_directions() {
    let view = Navigation::default();
    let endpoints = view.axis_endpoints();
    assert_eq!(endpoints.len(), 6);
    for endpoint in endpoints {
        assert!(endpoint.into_iter().all(f32::is_finite));
    }
    for pair in endpoints.as_chunks::<2>().0 {
        assert!((pair[0][0] + pair[1][0]).abs() < 1e-6);
        assert!((pair[0][1] + pair[1][1]).abs() < 1e-6);
        assert!((pair[0][2] + pair[1][2]).abs() < 1e-6);
    }
}

#[test]
fn axial_clipping_precedes_perspective_divide() {
    let view = view(Distortion::None);
    for (z, error) in [
        (-4.0, BehindCamera),
        (0.0, BehindCamera),
        (1.0_f64.next_down(), BeforeNear),
        (4.0_f64.next_up(), BeyondFar),
    ] {
        let world = DVec3::new(0.0, 0.0, z);
        assert_eq!(view.project(world), Err(error));
        assert_eq!(view.unproject(DVec2::ONE, z), Err(error));
        assert!(!view.contains(world));
    }
    for (z, expected) in [(1.0, 0.0), (2.0, 2.0 / 3.0), (4.0, 1.0)] {
        let point = view.project(DVec3::Z * z).unwrap();
        assert_eq!(point.ndc, DVec3::new(-0.25, 0.0, expected));
        assert_eq!(point.pixel, view.0.intrinsics.center());
    }
}

#[test]
fn rotated_clip_planes_include_exact_points_and_unprojected_pixels() {
    let intrinsics = Intrinsics::from_colmap(
        UVec2::new(1280, 900),
        "PINHOLE",
        &[815., 997., 605.25, 463.75],
    )
    .unwrap();
    let clip = ClipPlanes::new(0.125, 128.).unwrap();
    for (q, t, world, z) in [
        (
            [1., 0., 1., 0.],
            [0.25, -0.5, -2.],
            [-2.125, 0.5, -0.25],
            0.125,
        ),
        ([1., 2., -2., 4.], [0., 0., -22.], [120., -72., 54.], 128.),
    ] {
        let pose = Pose::from_colmap(q, DVec3::from_array(t)).unwrap();
        let view = Frustum(Camera {
            intrinsics,
            pose,
            clip,
        });
        let point = DVec3::from_array(world);
        let projection = view.project(point).unwrap();
        assert!(view.contains(point));
        assert_eq!(projection.camera.z, z);
        assert!(projection.pixel.distance(intrinsics.center()) < 1e-8);
        for (depth, ndc) in [(0.125, 0.0), (128., 1.0)] {
            for pixel in [intrinsics.center(), DVec2::new(1120.5, 211.5)] {
                let lifted = view.unproject(pixel, depth).unwrap();
                assert!(view.contains(lifted));
                let result = view.project(lifted).unwrap();
                assert_eq!(result.camera.z, depth);
                assert_eq!(result.ndc.z, ndc);
                assert!(result.pixel.distance(pixel) < 1e-8);
            }
        }
        for (depth, expected) in [
            (-1., BehindCamera),
            (0.125 - 1e-10, BeforeNear),
            (128. + 1e-10, BeyondFar),
        ] {
            let outside = pose.camera_to_world().transform_point3(DVec3::Z * depth);
            assert_eq!(view.project(outside), Err(expected));
            assert!(!view.contains(outside));
        }
    }
}

#[test]
fn depth_uses_camera_axes_after_pose() {
    let mut view = view(Distortion::None);
    // Cyclic permutation R(x,y,z)=(z,x,y), t=(0,-1,-2).
    view.0.pose = Pose::from_colmap([0.5; 4], DVec3::new(0.0, -1.0, -2.0)).unwrap();
    for (y, error) in [(1.0, BehindCamera), (2.5, BeforeNear), (7.0, BeyondFar)] {
        assert_eq!(view.project(DVec3::new(1.0, y, 1.0)), Err(error));
    }
    let ray = view.ray(view.0.intrinsics.center()).unwrap();
    assert_eq!(ray.origin, DVec3::new(1.0, 2.0, 0.0));
    assert_eq!(ray.direction, DVec3::Y);
    let near = view.unproject(view.0.intrinsics.center(), 1.0).unwrap();
    assert_eq!(view.project(near).unwrap().camera, DVec3::Z);
}

#[test]
fn half_open_edges_and_post_distortion_bounds() {
    let pin = view(Distortion::None);
    let top_left = DVec3::new(-0.75, -1.0, 1.0);
    let p = pin.project(top_left).unwrap();
    assert_eq!(p.pixel, DVec2::ZERO);
    assert_eq!(p.normalized, top_left.truncate());
    assert!(pin.contains(DVec3::new(1.249999, 0.999999, 1.0)));
    for (x, y) in [(-0.750001, 0.0), (1.25, 0.0), (0.0, -1.000001), (0.0, 1.0)] {
        let world = DVec3::new(x, y, 1.0);
        assert_eq!(pin.project(world), Err(OutsideImage));
        assert!(!pin.contains(world));
    }
    for (u, v) in [(-0.1, 1.0), (1024.0, 0.0), (0.0, -0.1), (0.0, 512.0)] {
        let pixel = DVec2::new(u, v);
        assert_eq!(pin.ray(pixel), Err(OutsideImage));
        assert_eq!(pin.unproject(pixel, 1.0), Err(OutsideImage));
    }
    let radial = |k1| {
        view(Distortion::OpenCv {
            k1,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        })
    };
    assert!(radial(-0.1).contains(DVec3::new(1.26, 0.0, 1.0)));
    assert_eq!(
        radial(0.1).project(DVec3::new(1.22, 0.0, 1.0)),
        Err(OutsideImage)
    );
    let folded = radial(-1.0);
    assert_eq!(folded.project(DVec3::new(1.0, 0.0, 1.0)), Err(OutsideLens));
    assert_eq!(
        folded.ray(DVec2::new(900.0, 256.0)),
        Err(InverseDidNotConverge)
    );
}

#[test]
fn reject_nonfinite_and_overflow() {
    let view = view(Distortion::None);
    for n in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(view.project(DVec3::new(n, 0.0, 1.0)), Err(NonFinite));
        assert_eq!(view.ray(DVec2::new(0.0, n)), Err(NonFinite));
        assert_eq!(view.unproject(DVec2::ZERO, n), Err(NonFinite));
    }
    assert_eq!(view.project(DVec3::new(f64::MAX, 0.0, 1.0)), Err(NonFinite));
}

#[test]
fn corners_and_interior_round_trip_at_multiple_depths() {
    let mut view = view(Distortion::OpenCv {
        k1: -0.06,
        k2: 0.02,
        p1: 0.001,
        p2: -0.002,
    });
    view.0.pose = Pose::new(DQuat::from_rotation_x(0.63), DVec3::new(-3.0, 2.0, 5.0)).unwrap();
    let mut maximum = 0.0_f64;
    for x in 0..=16 {
        for y in 0..=8 {
            let pixel = DVec2::new(0.5 + 1023.0 * x as f64 / 16.0, 0.5 + 511.0 * y as f64 / 8.0);
            let ray = view.ray(pixel).unwrap();
            for depth in [1.1, 2.0, 3.9] {
                let point = view.unproject(pixel, depth).unwrap();
                assert!(ray.direction.distance((point - ray.origin).normalize()) < 1e-10);
                let projected = view.project(point).unwrap();
                let error = projected.pixel.distance(pixel);
                println!(
                    "grid={x},{y} z={depth} expected={pixel:?} pixel={:?} error_px={error:e}",
                    projected.pixel
                );
                assert!(error < 1e-8);
                maximum = maximum.max(error);
            }
        }
    }
    println!("459 distorted grid round trips max_px={maximum:e}");
}

#[test]
fn orthographic_projection_has_parallel_rays_and_constant_jacobian() {
    let view = view(Distortion::None);
    let ortho = OrthographicProjection::new(view.0, 2.0);
    let a = ortho.project_point(DVec3::new(-1.0, 0.5, 1.5)).unwrap();
    let b = ortho.project_point(DVec3::new(-1.0, 0.5, 3.5)).unwrap();
    assert_eq!(a, b);
    let r0 = ortho.ray(DVec2::new(128.0, 128.0)).unwrap();
    let r1 = ortho.ray(DVec2::new(900.0, 400.0)).unwrap();
    assert_eq!(r0.direction, r1.direction);
    assert_eq!(ortho.jacobian()[0][2], 0.0);
    assert_eq!(ortho.jacobian()[1][2], 0.0);
}

#[test]
fn projection_mode_defaults_to_perspective_and_has_distinct_orthographic_variant() {
    assert_eq!(ProjectionMode::default(), ProjectionMode::Perspective);
    assert_ne!(ProjectionMode::Perspective, ProjectionMode::Orthographic);
}

#[test]
fn orthographic_matrix_maps_camera_axes_and_preserves_focus_scale() {
    let camera = view(Distortion::None).0;
    let distance = 2.75;
    let fov_y = 0.9;
    let ortho = OrthographicProjection::from_camera_with_fov(camera, distance, fov_y);
    let expected = distance * (fov_y * 0.5).tan();
    assert!((ortho.half_height() - expected).abs() < 1e-14);
    let matrix = ortho.matrix();
    let center = matrix.transform_point3(DVec3::Z * distance);
    assert!(center.x.abs() < 1e-12 && center.y.abs() < 1e-12);
    let one_pixel = ortho.unproject(DVec2::new(512.5, 256.5), distance).unwrap();
    let next_pixel = ortho.unproject(DVec2::new(513.5, 256.5), distance).unwrap();
    let jacobian = ortho.jacobian();
    assert!((next_pixel.x - one_pixel.x - 1.0 / jacobian[0][0]).abs() < 1e-12);
    assert!((jacobian[0][2], jacobian[1][2]) == (0.0, 0.0));
}

#[test]
fn orthographic_invalid_fov_and_focus_are_finite() {
    let ortho = OrthographicProjection::from_camera(view(Distortion::None).0, f64::NAN);
    assert!(ortho.half_height().is_finite() && ortho.half_height() > 0.0);
    assert!(ortho.matrix().is_finite());
    for fov in [
        0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        1.0e-300,
        1.0e300,
        std::f64::consts::PI,
    ] {
        let fallback =
            OrthographicProjection::from_camera_with_fov(view(Distortion::None).0, 2.0, fov);
        assert_eq!(
            fallback.half_height(),
            2.0 * (std::f64::consts::FRAC_PI_8).tan()
        );
        assert!(fallback.matrix().is_finite());
    }
    for (input, expected) in [
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (-1.0, 0.05),
        (0.0, 0.05),
        (0.01, 0.05),
        (500.0, 500.0),
        (501.0, 500.0),
        (1.0e300, 500.0),
    ] {
        assert_eq!(OrthographicProjection::sanitize_distance(input), expected);
        assert!(OrthographicProjection::half_height_for(input, f64::NAN).is_finite());
    }
}

#[test]
fn orthographic_signed_y_matrix_project_and_perspective_agree() {
    let camera = view(Distortion::None).0;
    let ortho = OrthographicProjection::new(camera, 2.0);
    let perspective = Frustum(camera);
    let center = camera.intrinsics.size().as_dvec2() * 0.5;
    let samples = [
        DVec3::new(-0.25, -0.5, 2.0),
        DVec3::new(0.25, 0.5, 2.0),
        DVec3::new(0.1, -0.2, 3.5),
    ];
    for world in samples {
        let projected = ortho.project(world).unwrap();
        let matrix_ndc = ortho.matrix().transform_point3(world);
        for (actual, expected) in projected
            .ndc
            .to_array()
            .into_iter()
            .zip(matrix_ndc.to_array())
        {
            assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
        }
        assert!(projected.ndc.y == -world.y / ortho.half_height());
        assert_eq!(projected.pixel.x, center.x + world.x * 128.0);
        assert_eq!(projected.pixel.y, center.y + world.y * 128.0);
        let perspective_pixel = perspective.project(world).unwrap().pixel;
        assert_eq!(
            (projected.pixel.y - center.y).signum(),
            (perspective_pixel.y - center.y).signum()
        );
    }
    let positive = ortho.project(DVec3::new(0.0, 0.25, 2.0)).unwrap();
    let negative = ortho.project(DVec3::new(0.0, -0.25, 2.0)).unwrap();
    assert!(positive.pixel.y > center.y);
    assert!(negative.pixel.y < center.y);
}

#[test]
fn orthographic_rejects_nonpositive_depth_and_keeps_unbounded_centers() {
    let ortho = OrthographicProjection::new(view(Distortion::None).0, 2.0);
    assert_eq!(
        ortho.project_unbounded(DVec3::new(0.0, 0.0, 0.0)),
        Err(BehindCamera)
    );
    assert_eq!(
        ortho.project_unbounded(DVec3::new(0.0, 0.0, -1.0)),
        Err(BehindCamera)
    );
    let outside = ortho.project_unbounded(DVec3::new(4.5, 0.0, 2.0)).unwrap();
    assert!(outside.pixel.x > f64::from(ortho.size()[0]));
    assert_eq!(ortho.project(DVec3::new(4.5, 0.0, 2.0)), Err(OutsideImage));
    let ray0 = ortho.ray(DVec2::new(64.0, 64.0)).unwrap();
    let ray1 = ortho.ray(DVec2::new(900.0, 400.0)).unwrap();
    assert_eq!(ray0.direction, ray1.direction);
    let jacobian = ortho.jacobian();
    assert!(jacobian[0][0] > 0.0 && jacobian[1][1] > 0.0);
    assert_eq!(jacobian[0][1], 0.0);
    assert_eq!(jacobian[0][2], 0.0);
    assert_eq!(jacobian[1][0], 0.0);
    assert_eq!(jacobian[1][2], 0.0);
}

#[test]
fn authored_fov_y_thirty_preserves_focus_plane_pixel_scale() {
    let size = UVec2::new(800, 600);
    let fov_y = 30.0_f64.to_radians();
    let focal_y = f64::from(size.y) / (2.0 * (fov_y * 0.5).tan());
    let camera = Camera {
        intrinsics: Intrinsics::new(
            size,
            DVec2::new(500.0, focal_y),
            size.as_dvec2() * 0.5,
            Distortion::None,
        )
        .unwrap(),
        pose: Pose::new(DQuat::IDENTITY, DVec3::ZERO).unwrap(),
        clip: ClipPlanes::new(0.5, 20.0).unwrap(),
    };
    let distance = 4.0;
    let ortho = OrthographicProjection::from_camera(camera, distance);
    let expected_half_height = distance * (fov_y * 0.5).tan();
    assert!((ortho.half_height() - expected_half_height).abs() < 1e-12);
    let a = ortho.project(DVec3::new(0.0, 0.0, distance)).unwrap();
    let b = ortho.project(DVec3::new(0.0, 1.0, distance)).unwrap();
    assert!((b.pixel.y - a.pixel.y - focal_y / distance).abs() < 1e-12);
    assert!((a.pixel - size.as_dvec2() * 0.5).length() < 1e-12);
}

fn projected_covariance(
    ortho: OrthographicProjection,
    view_rotation: DMat3,
    gaussian_rotation: DQuat,
    scales: DVec3,
) -> glam::DMat2 {
    let basis = DMat3::from_quat(gaussian_rotation) * DMat3::from_diagonal(scales);
    let covariance = view_rotation * basis * basis.transpose() * view_rotation.transpose();
    let jacobian = ortho.jacobian();
    let row0 = DVec3::from_array(jacobian[0]);
    let row1 = DVec3::from_array(jacobian[1]);
    glam::DMat2::from_cols(
        DVec2::new(row0.dot(covariance * row0), row0.dot(covariance * row1)),
        DVec2::new(row1.dot(covariance * row0), row1.dot(covariance * row1)),
    )
}

#[test]
fn orthographic_gaussian_covariance_keeps_principal_angle_and_yaw_shape() {
    let camera = view(Distortion::None).0;
    let ortho = OrthographicProjection::new(camera, 2.0);
    let rotation = DQuat::from_rotation_z(35.0_f64.to_radians());
    let covariance =
        projected_covariance(ortho, DMat3::IDENTITY, rotation, DVec3::new(0.5, 0.1, 0.1));
    let angle = 0.5 * (2.0 * covariance.x_axis.y).atan2(covariance.x_axis.x - covariance.y_axis.y);
    assert!((angle - 35.0_f64.to_radians()).abs() < 1e-12);

    let yaw = DQuat::from_rotation_y(-45.0_f64.to_radians());
    let yaw_covariance = projected_covariance(
        ortho,
        DMat3::from_quat(yaw),
        DQuat::IDENTITY,
        DVec3::new(0.5, 0.1, 0.1),
    );
    let pixels_per_world = ortho.jacobian()[0][0];
    let expected_x = pixels_per_world.powi(2) * (0.5_f64.powi(2) + 0.1_f64.powi(2)) * 0.5;
    let expected_y = pixels_per_world.powi(2) * 0.1_f64.powi(2);
    assert!((yaw_covariance.x_axis.x - expected_x).abs() < 1e-12);
    assert!((yaw_covariance.y_axis.y - expected_y).abs() < 1e-12);
    assert!(yaw_covariance.x_axis.x > yaw_covariance.y_axis.y);
}

#[test]
fn guide_lines_are_independent_clipped_and_share_display_projection() {
    let mut nav = Navigation::default();
    nav.orbit(0.49, -0.37);
    nav.pan(0.06, 0.04);
    let camera = nav.camera([900, 600], None).unwrap();
    let view = Frustum(camera);
    let ortho = nav.orthographic_projection(camera, None, false);
    for projection in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
        let expected = |p| {
            match projection {
                ProjectionMode::Perspective => view.project(p),
                ProjectionMode::Orthographic => ortho.project(p),
            }
            .unwrap()
            .ndc
            .truncate()
        };
        let all = view.guide_lines(projection, true, true);
        assert!(all[0].len() > 12);
        for (i, axis) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
            let [[a, b]] = all[i + 1][..] else {
                panic!("missing axis {i}")
            };
            let [a, b] = [a, b].map(|p| DVec2::from_array(p.map(f64::from)));
            for point in [DVec3::ZERO, axis * 0.45] {
                let p = expected(point);
                assert!((p - a).perp_dot(b - a).abs() < 1e-6);
                assert!((p - a).dot(p - b) <= 0.);
            }
        }
        for grid in [false, true] {
            for axes in [false, true] {
                let lines = view.guide_lines(projection, grid, axes);
                assert_eq!(!lines[0].is_empty(), grid);
                assert!(lines[1..].iter().all(|v| v.len() == usize::from(axes)));
                assert!(
                    lines
                        .iter()
                        .flatten()
                        .flatten()
                        .flatten()
                        .all(|v| v.abs() <= 1.)
                );
            }
        }
    }
}
