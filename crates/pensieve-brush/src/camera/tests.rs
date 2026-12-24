use super::*;
use glam::{DVec2, DVec3};
use pensieve_viewport::Frustum;
use serde_json::{Value, from_value};

fn fixture(case: &Value) -> Camera {
    let size = UVec2::from_array(from_value(case["size"].clone()).unwrap());
    let params: Vec<f64> = from_value(case["params"].clone()).unwrap();
    Camera {
        intrinsics: Intrinsics::from_colmap(size, case["model"].as_str().unwrap(), &params)
            .unwrap(),
        pose: Pose::from_colmap(
            from_value(case["q"].clone()).unwrap(),
            DVec3::from_array(from_value(case["t"].clone()).unwrap()),
        )
        .unwrap(),
        clip: ClipPlanes::new(0.125, 128.0).unwrap(),
    }
}

fn cases() -> Vec<Value> {
    serde_json::from_str(include_str!("reference.json")).unwrap()
}

#[test]
fn reference_projection() {
    let mut maximum = [0.0_f64; 3];
    let mut count = 0;
    for case in cases() {
        let camera = fixture(&case);
        let view = Frustum(camera);
        let mapped = RenderCamera::try_from(camera).unwrap();
        let recovered = mapped.to_scene().unwrap();
        assert_eq!(camera.clip, recovered.clip);
        assert_eq!(camera.intrinsics.size(), recovered.intrinsics.size());
        for (i, s) in case["samples"].as_array().unwrap().iter().enumerate() {
            let world = DVec3::from_array(from_value(s["world"].clone()).unwrap());
            let expected = DVec2::from_array(from_value(s["pixel"].clone()).unwrap());
            let z = s["depth"].as_f64().unwrap();
            let point = view.project(world).unwrap();
            assert!((point.camera.z - z).abs() < 1e-12);
            let lifted = view.unproject(expected, z).unwrap();
            assert!(lifted.distance(world) < 1e-8);
            let ray = view.ray(expected).unwrap();
            assert!(ray.direction.is_normalized());
            assert!(ray.direction.distance((world - ray.origin).normalize()) < 1e-9);
            let round_trip = view.project(lifted).unwrap().pixel;
            let brush = Frustum(recovered).project(world).unwrap().pixel;
            let errors = [
                point.pixel.distance(expected),
                round_trip.distance(expected),
                brush.distance(expected),
            ];
            println!(
                "camera={} i={i} reference={expected:?} viewport={:?} reprojection={round_trip:?} recovered={brush:?} errors_px={errors:?}",
                case["name"], point.pixel
            );
            for (max, error) in maximum.iter_mut().zip(errors) {
                assert!(error <= 0.5);
                *max = max.max(error);
            }
            count += 1;
        }
    }
    assert_eq!(count, 31);
    println!("count={count} max_px(viewport,reprojection,recovered)={maximum:?}");
}

#[test]
fn reject_near_field_cancellation_before_rendering() {
    for case in cases()
        .iter()
        .filter(|case| case["name"].as_str().unwrap().starts_with("near_"))
    {
        let mut camera = fixture(case);
        for (q, t, world) in [
            (
                [1., 2., 2., 0.],
                [4., 4., 4.],
                [-2.2890625, -5.7109375, 2.994140625],
            ),
            ([1., 2., 3., 4.], [-3., 2., 3.], [-4.29, -1.612, 0.484]),
        ] {
            camera.pose = Pose::from_colmap(q, DVec3::from_array(t)).unwrap();
            let reference = Frustum(camera).project(DVec3::from_array(world)).unwrap();
            assert!(reference.pixel.distance(camera.intrinsics.center()) < 1e-8);
            assert_eq!(
                RenderCamera::try_from(camera).err(),
                Some(CameraConversionError::ViewPrecisionLoss)
            );
            // The very same transform is usable at larger depths.
            let distant = Camera {
                clip: ClipPlanes::new(10., 128.).unwrap(),
                ..camera
            };
            assert!(RenderCamera::try_from(distant).is_ok());
        }
    }
}

#[test]
fn unsupported_and_lossy_mappings() {
    use CameraConversionError::*;
    let mut scene = fixture(&cases()[0]);
    let mut mapped = RenderCamera::try_from(scene).unwrap();
    mapped.raw.camera_model = CameraModel::KannalaBrandt4(Default::default());
    assert_eq!(mapped.to_scene(), Err(UnsupportedModel));
    mapped.raw.camera_model = CameraModel::ThinPrismFisheye(Default::default());
    assert_eq!(mapped.to_scene(), Err(UnsupportedModel));
    mapped.raw.camera_model = CameraModel::RadialTangential8(RadialTangential8Params {
        k3: 0.01,
        ..Default::default()
    });
    assert_eq!(mapped.to_scene(), Err(UnsupportedCoefficients));
    mapped.raw.camera_model = CameraModel::Pinhole;
    mapped.raw.fov_x = f64::NAN;
    assert_eq!(mapped.to_scene(), Err(InvalidFieldOfView));
    let k = scene.intrinsics;
    for k1 in [1e50, 1e-70, 2.0] {
        scene.intrinsics = Intrinsics::new(
            k.size(),
            k.focal(),
            k.center(),
            Distortion::OpenCv {
                k1,
                k2: 0.0,
                p1: 0.0,
                p2: 0.0,
            },
        )
        .unwrap();
        assert_eq!(RenderCamera::try_from(scene).err(), Some(PrecisionLoss));
    }
    scene.intrinsics = k;
    scene.pose = Pose::new(glam::DQuat::IDENTITY, DVec3::splat(1e50)).unwrap();
    assert_eq!(RenderCamera::try_from(scene).err(), Some(InvalidPose));
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use brush_cube::{Vec3A, create_tensor_from_slice};
    use brush_render::kernels::camera_model::{pinhole::PinholeParams, project};
    use cubecl::prelude::*;
    use pensieve_gpu::{Gpu, Source};

    #[cube(launch)]
    fn project_sample(
        values: &mut Tensor<f32>,
        params: PinholeParams,
        #[comptime] model: CameraModel,
    ) {
        let point = Vec3A::new(values[0], values[1], values[2]);
        let (u, v) = project(point, params, model);
        values[0] = u;
        values[1] = v;
    }

    #[test]
    fn upstream_projection() {
        let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
        let (device, ()) = crate::compute::with_scalar(&gpu, |_| Ok(())).unwrap();
        let client = device.client();
        let mut maximum = [0.0_f64; 2];
        let mut count = 0;
        for case in cases() {
            let camera = fixture(&case);
            let mapped = RenderCamera::try_from(camera).unwrap();
            let raw = mapped.raw;
            let params = raw.build_pinhole_params(mapped.size);
            println!("case={} raw={raw:?} pinhole={params:?}", case["name"]);
            for (i, s) in case["samples"].as_array().unwrap().iter().enumerate() {
                let world = DVec3::from_array(from_value(s["world"].clone()).unwrap());
                let expected = DVec2::from_array(from_value(s["pixel"].clone()).unwrap());
                let pixel = Frustum(camera).project(world).unwrap().pixel;
                let xyz = raw
                    .world_to_local()
                    .transform_point3(world.as_vec3())
                    .to_array();
                let pending = gpu.ledger().reserve(size_of_val(&xyz) as u64).unwrap();
                let dtype = serde_json::from_str(r#""F32""#).unwrap();
                let tensor = create_tensor_from_slice(&xyz, &device, dtype);
                let _allocation = pending.commit();
                project_sample::launch(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(1),
                    tensor.clone().into_tensor_arg(),
                    params.to_launch_object(),
                    raw.camera_model,
                );
                let bytes = client.read_one(tensor.handle).unwrap();
                let xy: &[u8] = bytes.as_ref();
                let u = f32::from_ne_bytes(xy[..4].try_into().unwrap());
                let v = f32::from_ne_bytes(xy[4..8].try_into().unwrap());
                let actual = DVec2::new(u.into(), v.into());
                let errors = [actual.distance(expected), actual.distance(pixel)];
                println!(
                    "metal={} i={i} xyz={xyz:?} pixel={actual:?} errors_px={errors:?}",
                    case["name"]
                );
                for (max, error) in maximum.iter_mut().zip(errors) {
                    assert!(error <= 0.5);
                    *max = max.max(error);
                }
                count += 1;
            }
        }
        assert_eq!(count, 31);
        println!("count={count} max_px(metal-reference,metal-viewport)={maximum:?}");
    }
}
