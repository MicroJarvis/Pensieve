use super::*;
use pensieve_editor::{CropKeep, CropVolume, Transform};
use pensieve_scene::SceneNodeId;
use pensieve_viewport::picking::{PickInstance, PickQuery, PickingMode, select};

#[test]
fn crop_volume_viewport() {
    if std::env::var_os("PENSIEVE_CROP_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "display::modifiers::crop::crop_volume_viewport",
                "--nocapture",
            ])
            .env("PENSIEVE_CROP_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let (h, ui, gpu) = setup();
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    let asset = AssetId(153);
    let packed = PackedGaussians::from_parts(
        2,
        1,
        vec![
            -0.45, 0., 3., 1., 0., 0., 0., -2.4, -2.4, -2.4, 0.45, 0., 3., 1., 0., 0., 0., -2.4,
            -2.4, -2.4,
        ],
        vec![1.5, -1., -1., -1., 1.5, -1.],
        vec![2., 2.],
    )
    .unwrap();
    let raw = bytes(&packed);
    let store = brush.assets(&gpu);
    let mut upload = store.begin(asset, 2, 1, 2).unwrap();
    upload.write(&packed, || {}).unwrap();
    let version = upload.finish_at(7).unwrap().publish().unwrap();
    let host = store.get(asset).unwrap();
    let points = host.points();
    let camera = Camera {
        intrinsics: Intrinsics::new(
            uvec2(129, 97),
            DVec2::splat(100.),
            DVec2::new(64.5, 48.5),
            Distortion::None,
        )
        .unwrap(),
        pose: Pose::new(DQuat::IDENTITY, DVec3::ZERO).unwrap(),
        clip: ClipPlanes::new(0.1, 20.).unwrap(),
    };
    let base = ModelRequest::from_camera(asset, camera);
    let source = points.snapshot_at(version).unwrap();
    let mut stack = ModifierEvaluator::new(points);
    let mut peer = ModifierEvaluator::new(points);
    let shift = ModifierNode::new(
        ModifierId(1),
        Modifier::Transform(Transform {
            translation: [0.9, 0., 0.],
            ..Default::default()
        }),
    );
    let pose = |x| Transform {
        translation: [x, 0., 3.],
        rotation_xyzw: DQuat::from_rotation_z(0.7).as_quat().to_array(),
        ..Default::default()
    };
    let volume = CropVolume::boxed(pose(0.45), [0.22, 0.36, 0.25], CropKeep::KeepInside).unwrap();
    let crop = ModifierId(2);
    let node = ModifierNode::new(crop, Modifier::Crop(volume));
    let sphere =
        |x| Modifier::Crop(CropVolume::sphere(pose(x), 0.29, CropKeep::KeepInside).unwrap());
    let mut frames = DoubleBuffer::default();
    let mut frame_id = 0;
    let mut render = |request: ModelRequest| {
        frame_id += 1;
        let submission = brush.render(&gpu, &mut frames, frame_id, request).unwrap();
        h.wait(Some(submission)).unwrap();
        let frame = frames.take(Some(frame_id)).unwrap();
        assert_eq!(frame.id(), frame_id);
        let screen = Screen::buffered(&h, &frame, "crop", uvec2(129, 97));
        let (_, index) = pensieve_ui::sample_viewport(frame, &ui, |renderer, image| {
            screen.encode(&h, renderer, image)
        });
        h.wait(Some(index)).unwrap();
        let pixels = screen.pixels(&h);
        assert_eq!(pixels.len(), 129 * 97);
        BrushViewer::check_parameters(&gpu, asset).unwrap();
        assert!(source.matches(store.get(asset).unwrap().points()));
        assert_eq!(points.version(), version);
        assert_eq!(points.parameters().len(), 2);
        assert_eq!(bytes(points.parameters()), raw);
        assert_eq!(bytes(&source.parameters), raw);
        assert_eq!(bytes(&points.snapshot_at(version).unwrap().parameters), raw);
        pixels
    };
    let baseline = render(base.clone());
    let nonblack = |pixels: &[[u8; 4]]| pixels.iter().filter(|p| p[..3] != [0; 3]).count();
    assert!(nonblack(&baseline) > 0);
    let mut translated = None;
    let mut translated_bytes = None;
    let mut last_overlay = None;
    let mut picks = 0;
    // The independent pinhole reference gives x = 49,79 before translation,
    // 79,109 after translation. All footprints fit within 15 px of their centers.
    for (state, moved, expected) in [
        ("transform", true, [true, true]),
        ("crop-transform", true, [false, true]),
        ("transform-crop", true, [true, false]),
        ("outside", true, [false, true]),
        ("disabled", true, [true, true]),
        ("removed", true, [true, true]),
        ("box", false, [false, true]),
        ("sphere", false, [false, true]),
        ("moved-sphere", false, [true, false]),
        ("empty", false, [false, false]),
        ("stack-off", false, [true, true]),
        ("stack-on", false, [false, false]),
        ("cleared", false, [true, true]),
    ] {
        match state {
            "transform" => stack.add(shift.clone()).unwrap(),
            "crop-transform" => {
                stack.add(node.clone()).unwrap();
                stack.reorder(crop, 0).unwrap();
            }
            "transform-crop" => stack.reorder(crop, 1).unwrap(),
            "outside" => stack
                .set_modifier(
                    crop,
                    Modifier::Crop(CropVolume {
                        keep: CropKeep::KeepOutside,
                        ..volume
                    }),
                )
                .unwrap(),
            "disabled" => stack.set_enabled(crop, false).unwrap(),
            "removed" => {
                stack.remove(crop).unwrap();
            }
            "box" => {
                stack.clear().unwrap();
                stack.add(node.clone()).unwrap();
            }
            "sphere" => stack.set_modifier(crop, sphere(0.45)).unwrap(),
            "moved-sphere" => stack.set_modifier(crop, sphere(-0.45)).unwrap(),
            "empty" => stack.set_modifier(crop, sphere(0.)).unwrap(),
            "stack-off" => stack.set_stack_enabled(false).unwrap(),
            "stack-on" => stack.set_stack_enabled(true).unwrap(),
            "cleared" => stack.clear().unwrap(),
            _ => unreachable!(),
        }
        for (label, scene, mask, shifted, node) in [
            (
                "A",
                stack.evaluate(points).unwrap(),
                expected,
                moved,
                SceneNodeId(1),
            ),
            (
                "B",
                peer.evaluate(points).unwrap(),
                [true, true],
                false,
                SceneNodeId(2),
            ),
        ] {
            assert_eq!(scene.ids(), source.ids());
            assert_eq!(scene.source_version(), version);
            assert_eq!([scene.is_visible(0), scene.is_visible(1)], mask);
            let params = scene.parameter_bytes();
            let request = base.clone().with_evaluated(scene.into()).unwrap();
            let pixels = render(request.clone());
            let reference = if shifted {
                assert_ne!(params, raw);
                assert_eq!(
                    translated_bytes.get_or_insert_with(|| params.clone()),
                    &params
                );
                translated.get_or_insert_with(|| pixels.clone())
            } else {
                assert_eq!(params, raw);
                &baseline
            };
            let split = if shifted { 94 } else { 64 };
            let black = baseline[0];
            for (i, pixel) in pixels.iter().enumerate() {
                let keep = mask[usize::from(i % 129 >= split)];
                assert_eq!(
                    *pixel,
                    if keep { reference[i] } else { black },
                    "{state} {label} pixel {i}"
                );
            }
            let input = PickInstance {
                node,
                version,
                points,
            };
            let mut hits = Vec::new();
            for x in [49, 79, 109] {
                let query = PickQuery::new(camera, [x, 48], [1, 1], 2).unwrap();
                let picked = brush
                    .pick_evaluated(
                        &gpu,
                        query,
                        &[(input, request.evaluated().map(|s| s.as_ref()))],
                    )
                    .unwrap();
                let wanted: Vec<_> = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(row, &keep)| {
                        (keep && x == 49 + 30 * (row as u32 + u32::from(shifted)))
                            .then_some(source.ids()[row])
                    })
                    .collect();
                for mode in [
                    PickingMode::Through,
                    PickingMode::VisibleOnly,
                    PickingMode::Dominant,
                ] {
                    let result = select(&picked, mode);
                    assert!(
                        result
                            .points
                            .iter()
                            .all(|p| p.instance == node && p.asset == asset)
                    );
                    assert_eq!(
                        result
                            .points
                            .iter()
                            .map(|p| p.stable_id)
                            .collect::<Vec<_>>(),
                        wanted
                    );
                }
                assert_eq!(pixels[48 * 129 + x as usize] != black, !wanted.is_empty());
                hits.extend(wanted);
                picks += 1;
            }
            let mut guide_pixels = 0;
            if label == "A"
                && matches!(
                    state,
                    "box" | "sphere" | "moved-sphere" | "empty" | "stack-off" | "cleared"
                )
            {
                let overlay = render(request.with_crop_overlay(true));
                guide_pixels = overlay.iter().zip(&pixels).filter(|(p, q)| p != q).count();
                assert_eq!(guide_pixels > 0, mask != [true, true]);
                if guide_pixels > 0 {
                    assert_eq!(
                        overlay.iter().filter(|p| p[..3] == [0, 255, 255]).count(),
                        guide_pixels
                    );
                    assert_ne!(last_overlay.as_ref(), Some(&overlay));
                    last_overlay = Some(overlay);
                }
            }
            eprintln!(
                "crop state={state} instance={label} hits={hits:?} nonblack={} guide_pixels={guide_pixels} pixels=12513 tolerance=0 parameters={} source=exact snapshot=exact resident_gpu=exact",
                nonblack(&pixels),
                params.len()
            );
        }
    }
    frames.close();
    drop(frames);
    drop(preview);
    drop(host);
    finish(&h);
    gpu.release_asset(asset).unwrap();
    check_release(&gpu);
    assert!(store.get(asset).is_none());
    let ledger = gpu.ledger().snapshot();
    eprintln!("crop ledger={ledger:?}");
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
    eprintln!(
        "crop Metal PASS device={} source={version:?} points=2 raw_bytes={} baseline_nonzero={} frames={frame_id} picks={picks} active=0 reserved=0",
        h.adapter().get_info().name,
        raw.len(),
        nonblack(&baseline)
    );
}
