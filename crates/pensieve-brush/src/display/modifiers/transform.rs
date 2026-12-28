use super::*;
use pensieve_editor::Transform;
use pensieve_scene::EvaluatedScene;
use pensieve_viewport::{
    Frustum,
    gizmo::{Axis, Drag, Handle},
};

const NODE: ModifierId = ModifierId(152);

fn drag(
    stack: &mut ModifierEvaluator,
    points: &AssetPoints,
    camera: Camera,
    step: usize,
) -> EvaluatedScene {
    // At Z=0 one scene unit spans 25 physical pixels. The pivot moves
    // by 12.5 pixels in the first drag. Remaining handles start there.
    let (handle, start, end, scale) = match step {
        1 => (
            Handle::Translate(Axis::X),
            [89.5, 48.5],
            [102., 48.5],
            [1.; 3],
        ),
        2 => (Handle::UniformScale, [92., 63.5], [95., 66.5], [1.2; 3]),
        3 => (
            Handle::Scale(Axis::X),
            [102., 48.5],
            [114.5, 48.5],
            [1.8, 1.2, 1.2],
        ),
        4 => (
            Handle::Rotate(Axis::Z),
            [102., 48.5],
            [77., 73.5],
            [1.8, 1.2, 1.2],
        ),
        _ => unreachable!(),
    };
    let ray = |pixel| Frustum(camera).ray(DVec2::from_array(pixel)).unwrap();
    let result = Drag::begin(stack, NODE, handle, 1., ray(start))
        .unwrap()
        .update(points, ray(end))
        .unwrap();
    let Modifier::Transform(value) = stack.nodes()[0].modifier else {
        panic!("missing transform")
    };
    let h = std::f32::consts::FRAC_1_SQRT_2;
    let q = if step == 4 {
        [0., 0., h, h]
    } else {
        [0., 0., 0., 1.]
    };
    let error = value
        .translation
        .into_iter()
        .chain(value.scale)
        .chain(value.rotation_xyzw)
        .zip([0.5, 0., 0.].into_iter().chain(scale).chain(q))
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max);
    eprintln!(
        "drag={handle:?} pixels={start:?}->{end:?} expected_translation=[0.5,0,0] scale={scale:?} xyzw={q:?} measured={value:?} max_abs={error} tolerance=1e-6"
    );
    assert!(error < 1e-6);
    for (input, output) in points
        .parameters()
        .transforms()
        .as_chunks::<10>()
        .0
        .iter()
        .zip(result.parameters().transforms().as_chunks::<10>().0)
    {
        let [x, y, z] = std::array::from_fn(|i| input[i] * scale[i]);
        let expected = if step == 4 {
            [0.5 - y, x, z]
        } else {
            [0.5 + x, y, z]
        };
        for i in 0..3 {
            assert!((expected[i] - output[i]).abs() < 1e-6);
        }
    }
    result
}

#[test]
fn gizmo_metal() {
    if std::env::var_os("PENSIEVE_TRANSFORM_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "display::modifiers::transform::gizmo_metal",
                "--nocapture",
            ])
            .env("PENSIEVE_TRANSFORM_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let (h, ui, gpu) = setup();
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    let store = brush.assets(&gpu);
    let assets = [AssetId(152), AssetId(153)];
    let mut packed = PackedGaussians::from_parts(
        2,
        1,
        vec![
            -0.5, -0., 0.25, 0.8, 0.2, 0.4, 0.4, -2.4, -2., -3., 0.4, 0.2, 1., 0.5, -0.5, 0.5, 0.5,
            -2., -2.4, -2.8,
        ],
        vec![1.5, -1., -1., -1., 1.5, -1.],
        vec![2., 2.],
    )
    .unwrap();
    let raw = assets.map(|asset| {
        if asset == assets[1] {
            packed.transforms_mut()[1] = -0.5;
        }
        let mut upload = store.begin(asset, 2, 1, 2).unwrap();
        upload.write(&packed, || {}).unwrap();
        upload.finish_at(7).unwrap().publish().unwrap();
        let data = bytes(&packed);
        capture(&format!("source-{}.bin", asset.0), &data);
        data
    });
    let hosts = assets.map(|asset| store.get(asset).unwrap());
    let points = hosts.each_ref().map(|host| host.points());
    let original = points.map(|p| p.snapshot_at(p.version()).unwrap());
    let mut stacks = [points[0], points[0], points[1]].map(ModifierEvaluator::new);
    let size = uvec2(129, 97);
    let camera = Camera {
        intrinsics: Intrinsics::new(
            size,
            DVec2::splat(100.),
            DVec2::new(64.5, 48.5),
            Distortion::None,
        )
        .unwrap(),
        pose: Pose::new(DQuat::IDENTITY, DVec3::new(0., 0., 4.)).unwrap(),
        clip: ClipPlanes::new(0.1, 20.).unwrap(),
    };
    eprintln!(
        "transform Metal camera={camera:?} size={size:?} axes=off format={VIEWPORT_FORMAT:?}"
    );
    let mut frames = DoubleBuffer::default();
    let mut baseline = [None, None, None];
    let mut previous = Vec::new();
    let mut enabled = None;
    let mut id = 0;
    for (step, state) in [
        "unmounted",
        "translate",
        "uniform",
        "axis",
        "rotate",
        "disabled",
        "reenabled",
        "cleared",
    ]
    .into_iter()
    .enumerate()
    {
        let a = &mut stacks[0];
        match step {
            1 => a
                .add(ModifierNode::new(
                    NODE,
                    Modifier::Transform(Transform::default()),
                ))
                .unwrap(),
            5 => a.set_stack_enabled(false).unwrap(),
            6 => a.set_stack_enabled(true).unwrap(),
            7 => a.clear().unwrap(),
            _ => (),
        }
        for (i, label) in ["A", "B-shared", "B-independent"].into_iter().enumerate() {
            let k = usize::from(i == 2);
            let source = points[k];
            let stack = &mut stacks[i];
            let active = i == 0 && matches!(step, 1..=4 | 6);
            let mut request = ModelRequest::from_camera(assets[k], camera);
            let version = if i == 0 && step > 0 {
                step as u64 + 1
            } else {
                0
            };
            if step > 0 {
                let scene = if i == 0 && step <= 4 {
                    drag(stack, source, camera, step)
                } else {
                    stack.evaluate(source).unwrap()
                };
                assert_eq!(scene.stack_version(), version);
                assert_eq!(scene.source_version(), original[k].version);
                assert_eq!(scene.ids(), original[k].ids());
                assert_eq!(scene.is_bypassed(), !active);
                request = request.with_evaluated(scene.into()).unwrap();
            }
            let parameters = request
                .evaluated()
                .map_or_else(|| raw[k].clone(), |s| s.parameter_bytes());
            assert_eq!(parameters != raw[k], active);
            let name = format!("{label}-{state}");
            capture(&format!("{name}.bin"), &parameters);
            id += 1;
            let submission = brush.render(&gpu, &mut frames, id, request).unwrap();
            h.wait(Some(submission)).unwrap();
            let frame = frames.take(Some(id)).unwrap();
            assert_eq!(frame.id(), id);
            let screen = Screen::buffered(&h, &frame, &name, size);
            let (_, index) = pensieve_ui::sample_viewport(frame, &ui, |renderer, image| {
                screen.encode(&h, renderer, image)
            });
            h.wait(Some(index)).unwrap();
            let pixels = screen.pixels(&h);
            assert_eq!(pixels.len(), (size.x * size.y) as usize);
            capture(&format!("{name}.rgba"), pixels.as_flattened());
            let nonblack = pixels.iter().filter(|p| p[..3] != [0; 3]).count();
            assert!(nonblack > 0 && nonblack < pixels.len());
            let reference = baseline[i].get_or_insert_with(|| pixels.clone());
            let changed = pixels
                .iter()
                .zip(reference.iter())
                .filter(|(p, q)| p != q)
                .count();
            assert_eq!(changed > 0, active);
            if i == 0 {
                assert_ne!(pixels, previous);
                previous = pixels.clone();
                if matches!(step, 4 | 6) {
                    assert_eq!(enabled.get_or_insert_with(|| pixels.clone()), &pixels);
                }
            }
            for j in 0..2 {
                BrushViewer::check_parameters(&gpu, assets[j]).unwrap();
                assert!(original[j].matches(store.get(assets[j]).unwrap().points()));
                assert_eq!(bytes(points[j].parameters()), raw[j]);
                assert_eq!(bytes(&original[j].parameters), raw[j]);
            }
            eprintln!(
                "transform state={name} frame={id} stack={version} source={:?} pixels={} nonblack={nonblack} changed={changed} tolerance=0 source_bytes={} snapshot=exact host=exact resident_gpu=exact",
                original[k].version,
                pixels.len(),
                raw[k].len()
            );
        }
    }
    assert_eq!(baseline[0], baseline[1]);
    assert_ne!(baseline[0], baseline[2]);
    frames.close();
    drop((frames, preview, hosts));
    finish(&h);
    for asset in assets {
        gpu.release_asset(asset).unwrap();
    }
    check_release(&gpu);
    eprintln!("transform Metal PASS frames={id}");
}
