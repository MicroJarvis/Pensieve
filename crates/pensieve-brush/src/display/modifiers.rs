//! Compare the actual egui attachment, including alpha, at a fixed authored pose.
use super::*;
use crate::BrushViewer;
use glam::{DQuat, DVec2, DVec3};
use pensieve_editor::{Modifier, ModifierEvaluator, ModifierId, ModifierNode, Transform};
use pensieve_engine::PackedGaussians;
use pensieve_scene::{
    AssetId, AssetPoints,
    camera::{Camera, ClipPlanes, Distortion, Intrinsics, Pose},
    modifiers::{CropKeep, CropVolume},
};
use pensieve_viewport::{DoubleBuffer, ModelRequest};

fn bytes(p: &PackedGaussians) -> Vec<u8> {
    [p.transforms(), p.sh(), p.opacity_logits()]
        .map(brush_cube::bytemuck::cast_slice)
        .concat()
}

fn capture(name: &str, data: &[u8]) {
    if let Some(dir) = std::env::var_os("PENSIEVE_MODIFIER_CAPTURE") {
        std::fs::write(std::path::Path::new(&dir).join(name), data).unwrap();
    }
}

#[test]
fn evaluated_viewport() {
    // GPU registration and tracing are process-wide.
    if std::env::var_os("PENSIEVE_MODIFIER_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "display::modifiers::evaluated_viewport",
                "--nocapture",
            ])
            .env("PENSIEVE_MODIFIER_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let (h, ui, gpu) = setup();
    let (brush, _preview) = BrushViewer::attach(&gpu).unwrap();
    let asset = AssetId(151);
    let packed = PackedGaussians::from_parts(
        2,
        1,
        vec![
            -0.5, -0., 3., 1., 0., 0., 0., -2.4, -2.4, -2.4, 0.4, 0.2, 4., 1., 0., 0., 0., -2.4,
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
    let original = points.snapshot_at(version).unwrap();
    let mut stack = ModifierEvaluator::new(points);
    let size = uvec2(129, 97);
    let camera = Camera {
        intrinsics: Intrinsics::new(
            size,
            DVec2::splat(100.),
            DVec2::new(64.5, 48.5),
            Distortion::None,
        )
        .unwrap(),
        pose: Pose::new(DQuat::IDENTITY, DVec3::ZERO).unwrap(),
        clip: ClipPlanes::new(0.1, 20.).unwrap(),
    };
    let base = ModelRequest::from_camera(asset, camera);
    let mut frames = DoubleBuffer::default();
    let mut baseline = None;
    let mut shifted = None;
    eprintln!(
        "modifier Metal camera={camera:?} axes=off dithering=false format={VIEWPORT_FORMAT:?} offset=[0.75,0,0] ids={:?} source={version:?}",
        original.ids()
    );
    for (id, state, active) in [
        (1, "unmounted", false),
        (2, "enabled", true),
        (3, "disabled", false),
        (4, "reenabled", true),
        (5, "cleared", false),
    ] {
        match id {
            1 => (),
            2 => stack
                .add(ModifierNode::new(
                    ModifierId(1),
                    Modifier::translate([0.75, 0., 0.]).unwrap(),
                ))
                .unwrap(),
            3 => stack.set_stack_enabled(false).unwrap(),
            4 => stack.set_stack_enabled(true).unwrap(),
            5 => stack.clear().unwrap(),
            _ => unreachable!(),
        }
        let request = if id == 1 {
            base.clone()
        } else {
            let scene = stack.evaluate(points).unwrap();
            assert_eq!(scene.source_version(), version);
            assert_eq!(scene.snapshot_version(), version);
            assert_eq!(scene.stack_version(), id - 1);
            assert_eq!(scene.ids(), original.ids());
            assert_eq!(scene.is_bypassed(), !active);
            base.clone().with_evaluated(scene.into()).unwrap()
        };
        let parameters = request
            .evaluated()
            .map_or_else(|| raw.clone(), |s| s.parameter_bytes());
        assert_eq!(parameters != raw, active);
        capture(&format!("{state}.bin"), &parameters);
        let submission = brush.render(&gpu, &mut frames, id, request).unwrap();
        h.wait(Some(submission)).unwrap();
        assert_eq!(frames.ready(), Some(id));
        let frame = frames.take(Some(id)).unwrap();
        assert_eq!(frame.id(), id);
        let screen = Screen::buffered(&h, &frame, state, size);
        let (_, index) = pensieve_ui::sample_viewport(frame, &ui, |renderer, image| {
            screen.encode(&h, renderer, image)
        });
        h.wait(Some(index)).unwrap();
        let pixels = screen.pixels(&h);
        assert_eq!(pixels.len(), (size.x * size.y) as usize);
        capture(&format!("{state}.rgba"), pixels.as_flattened());
        let nonblack = pixels.iter().filter(|p| p[..3] != [0; 3]).count();
        assert!(nonblack > 0 && nonblack < pixels.len());
        let reference = baseline.get_or_insert_with(|| pixels.clone());
        let changed = pixels
            .iter()
            .zip(reference.iter())
            .filter(|(p, q)| p != q)
            .count();
        let worst: [u8; 4] = std::array::from_fn(|c| {
            pixels
                .iter()
                .zip(reference.iter())
                .map(|(p, q)| p[c].abs_diff(q[c]))
                .max()
                .unwrap()
        });
        assert_eq!(changed > 0, active);
        if active {
            assert_eq!(&pixels, shifted.get_or_insert_with(|| pixels.clone()));
        }
        // Read back the resident tensors before rendering any subsequent request.
        BrushViewer::check_parameters(&gpu, asset).unwrap();
        assert!(original.matches(store.get(asset).unwrap().points()));
        assert_eq!(points.version(), version);
        assert_eq!(bytes(points.parameters()), raw);
        assert_eq!(bytes(&original.parameters), raw);
        eprintln!(
            "modifier state={state} frame={id} stack={} pixels={} nonblack={nonblack} changed={changed} max_abs={worst:?} tolerance=0 source_bytes={} snapshot=exact host=exact resident_gpu=exact",
            stack.stack_version(),
            pixels.len(),
            raw.len()
        );
    }
    let old = AssetPoints::fresh(asset, packed).unwrap();
    let stale = ModifierEvaluator::new(&old).evaluate(&old).unwrap();
    let request = base.with_evaluated(stale.into()).unwrap();
    let err = brush.render(&gpu, &mut frames, 6, request).unwrap_err();
    assert_eq!(err.to_string(), "evaluated scene source is stale");
    assert!(frames.ready().is_none());
    frames.close();
    finish(&h);
    eprintln!("modifier Metal PASS stale=rejected");
}

#[test]
fn crop_volume_viewport() {
    if std::env::var_os("PENSIEVE_CROP_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "display::modifiers::crop_volume_viewport",
                "--nocapture",
            ])
            .env("PENSIEVE_CROP_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let (h, ui, gpu) = setup();
    let (brush, _preview) = BrushViewer::attach(&gpu).unwrap();
    let asset = AssetId(153);
    let packed = PackedGaussians::from_parts(
        2,
        1,
        vec![
            -0.55, 0., 3., 1., 0., 0., 0., -2.4, -2.4, -2.4, 0.55, 0., 3., 1., 0., 0., 0., -2.4,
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
    let mut stack = ModifierEvaluator::new(points);
    let inside =
        CropVolume::boxed(Transform::default(), [0.2, 1., 1.], CropKeep::KeepInside).unwrap();
    stack
        .add(ModifierNode::new(ModifierId(1), Modifier::Crop(inside)))
        .unwrap();
    let scene = stack.evaluate(points).unwrap();
    assert_eq!(scene.visibility(), Some(&[false, false][..]));
    assert_eq!(scene.ids().len(), points.parameters().len());
    let mut frames = DoubleBuffer::default();
    let render = |id: u64, request: ModelRequest, frames: &mut DoubleBuffer| {
        let submission = brush.render(&gpu, frames, id, request).unwrap();
        h.wait(Some(submission)).unwrap();
        let frame = frames.take(Some(id)).unwrap();
        let screen = Screen::buffered(&h, &frame, "crop", uvec2(129, 97));
        let (_, index) = pensieve_ui::sample_viewport(frame, &ui, |renderer, image| {
            screen.encode(&h, renderer, image)
        });
        h.wait(Some(index)).unwrap();
        screen.pixels(&h)
    };
    let baseline = render(1, base.clone(), &mut frames);
    let cropped = render(
        2,
        base.clone().with_evaluated(scene.into()).unwrap(),
        &mut frames,
    );
    assert!(baseline.iter().any(|p| p[..3] != [0; 3]));
    assert!(cropped.iter().all(|p| p[..3] == [0; 3]));
    let moved_volume = CropVolume::boxed(
        Transform {
            translation: [-0.55, 0., 3.],
            ..Default::default()
        },
        [0.2, 1., 1.],
        CropKeep::KeepInside,
    )
    .unwrap();
    assert!(moved_volume.keeps(glam::DVec3::new(-0.55, 0., 3.)));
    assert!(!moved_volume.keeps(glam::DVec3::new(0.55, 0., 3.)));
    stack
        .set_modifier(ModifierId(1), Modifier::Crop(moved_volume))
        .unwrap();
    let moved = stack.evaluate(points).unwrap();
    assert_eq!(moved.visibility(), Some(&[true, false][..]));
    let shifted = render(3, base.with_evaluated(moved.into()).unwrap(), &mut frames);
    assert!(shifted.iter().any(|p| p[..3] != [0; 3]));
    assert!(shifted.iter().any(|p| p[..3] == [0; 3]));
    BrushViewer::check_parameters(&gpu, asset).unwrap();
    assert_eq!(bytes(points.parameters()), raw);
    assert_eq!(points.version(), version);
    frames.close();
    finish(&h);
    eprintln!(
        "crop Metal PASS source={version:?} raw_bytes={} baseline_nonzero={} cropped_nonzero={} shifted_nonzero={}",
        raw.len(),
        baseline.iter().filter(|p| p[..3] != [0; 3]).count(),
        cropped.iter().filter(|p| p[..3] != [0; 3]).count(),
        shifted.iter().filter(|p| p[..3] != [0; 3]).count()
    );
}

mod transform;
