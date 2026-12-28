//! One device registration. Compare the actual 256 x 192 RGBA attachment.
#![cfg(target_os = "macos")]
#[path = "support/delivery.rs"]
mod fixture;
#[path = "support/readback.rs"]
mod readback;
#[path = "support/modifier.rs"]
mod support;
use fixture::*;
use pensieve_application::editing::{EditKind, EditScheduler};
use pensieve_brush::BrushViewer;
use pensieve_editor::{
    Modifier, ModifierEvaluator, ModifierId, ModifierNode, OpacitySelectQuery, Operation,
    SelectionSet, delivery::*,
};
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::SceneNodeId;
use pensieve_viewport::{DoubleBuffer, ModelRequest};
use std::sync::Arc;
use support::{bytes, camera, highlights};

fn exercise(gpu: &Gpu, brush: &BrushViewer) {
    let raw = model();
    let store = brush.assets(gpu);
    let mut upload = store.begin(SOURCE, 8, 9, 8).unwrap();
    upload.write(&raw, || {}).unwrap();
    let version = upload.finish_at(23).unwrap().publish().unwrap();
    let host = store.get(SOURCE).unwrap();
    let p = host.points();
    let snapshot = p.snapshot_at(version).unwrap();
    let source_exact = || {
        assert!(snapshot.matches(p));
        assert_eq!(p.parameters().len(), 8);
        assert_eq!(bytes(p.parameters()), bytes(&raw));
        assert_eq!(bytes(&snapshot.parameters), bytes(&raw));
        BrushViewer::check_parameters(gpu, SOURCE).unwrap();
    };
    source_exact();
    let mut run = EditScheduler::<(), (), ()>::published(host.clone()).unwrap();
    let edit = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(edit).unwrap();
    let lease = run.acquire(edit).unwrap();
    let frame = run.preview().unwrap();
    let lock = |node| run.pick_instance(lease, &frame, node).unwrap();
    let b = SceneNodeId(2);
    let mut selection = SelectionSet::default();
    let peer = || Arc::new(ModifierEvaluator::new(p).evaluate(p).unwrap());
    let locked_b = lock(b).with_evaluated(peer()).unwrap();
    selection.sync(gpu, &locked_b).unwrap();
    selection
        .apply_opacity_select(
            gpu,
            &locked_b,
            OpacitySelectQuery::new(0.5, 0.5),
            Operation::Replace,
        )
        .unwrap();
    let words = selection.read_words(gpu, b).unwrap();
    assert_eq!(words, [1]);
    let overlay = highlights(gpu, &selection, &locked_b);
    assert!(overlay.iter().any(|&v| v != 0));
    let mut frames = DoubleBuffer::default();
    let mut sequence = 0;
    let mut render = |request: ModelRequest| {
        sequence += 1;
        let index = brush
            .render(gpu, &mut frames, sequence, request.clone())
            .unwrap();
        gpu.handles().wait(Some(index)).unwrap();
        let rgba = readback::rgba(gpu, &frames.take(Some(sequence)).unwrap());
        assert_eq!(rgba.len(), support::WIDTH * support::HEIGHT);
        assert!(rgba.iter().any(|v| v[0] > 40));
        source_exact();
        let rgb = brush.export_rgb(gpu, request).unwrap();
        assert!(rgba.iter().flat_map(|p| p[..3].iter()).eq(&rgb));
        source_exact();
        rgba
    };
    let request = |id| ModelRequest::from_camera(id, camera());
    let baseline = render(request(SOURCE).with_evaluated(peer()).unwrap());
    let (stack, scene) = evaluate(p);
    let scene = Arc::new(scene);
    let locked_a = lock(SceneNodeId(1)).with_evaluated(scene.clone()).unwrap();
    assert!(std::ptr::eq(
        locked_a.input().points,
        locked_b.input().points
    ));
    let online = render(request(SOURCE).with_evaluated(scene.clone()).unwrap());
    assert!(online != baseline);
    let dir = Scratch::new();
    let token = Cancellation::default();
    let mut stale = stack.clone();
    stale.set_stack_enabled(false).unwrap();
    let mut empty = stack.clone();
    empty
        .add(ModifierNode::new(ModifierId(8), Modifier::Hide))
        .unwrap();
    let hidden = Arc::new(empty.evaluate(p).unwrap());
    let empty_a = lock(SceneNodeId(1)).with_evaluated(hidden).unwrap();
    for (format, id) in OUTPUTS {
        let path = dir.0.join(id.0.to_string());
        assert!(deliver_locked(gpu, &locked_a, &stale, format, &path, &token).is_err());
        assert!(deliver_locked(gpu, &empty_a, &empty, format, &path, &token).is_err());
        assert!(
            deliver_locked(
                gpu,
                &locked_a,
                &stack,
                format,
                &path.join("missing"),
                &token
            )
            .is_err()
        );
        assert!(!path.exists());
        source_exact();
        let receipt = deliver_locked(gpu, &locked_a, &stack, format, &path, &token).unwrap();
        source_exact();
        assert!(deliver_locked(gpu, &locked_a, &stack, format, &path, &token).is_err());
        let (asset, meta) = reopen(&path, id).unwrap();
        assert_eq!(receipt, meta);
        verify(&scene, &stack, format, [1, 3, 5, 7], &asset, &meta);
        let mut upload = store.begin(id, 4, 9, 4).unwrap();
        upload.write(asset.parameters(), || {}).unwrap();
        assert_eq!(upload.finish().unwrap().publish().unwrap(), asset.version());
        let pixels = render(request(id));
        let diff = pixels.iter().zip(&online).filter(|(a, b)| a != b).count();
        let max = pixels
            .iter()
            .flatten()
            .zip(online.iter().flatten())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        let bound = match format {
            Format::SogV2 | Format::SogV3 => 1,
            _ => 0,
        };
        eprintln!(
            "#158 {format:?} RGBA changed={diff}/{} max={max} bound={bound}",
            pixels.len()
        );
        assert!(max <= bound);
        BrushViewer::check_parameters(gpu, id).unwrap();
        gpu.release_asset(id).unwrap();
        let current_b = peer();
        assert_eq!(current_b.parameter_bytes(), bytes(&raw));
        assert_eq!(current_b.ids(), snapshot.ids());
        assert!(current_b.all_visible());
        assert!(render(request(SOURCE).with_evaluated(current_b).unwrap()) == baseline);
        assert_eq!(selection.read_words(gpu, b).unwrap(), words);
        assert!(highlights(gpu, &selection, &locked_b) == overlay);
        assert!(render(request(SOURCE).with_evaluated(scene.clone()).unwrap()) == online);
        source_exact();
        eprintln!(
            "#158 {format:?} host/snapshot/IDs/resident transform+SH+opacity byte differences=0 B evaluation/RGBA/selection/overlay differences=0"
        );
    }
    frames.close();
    run.release(lease).unwrap();
}

#[test]
fn bake_deliver_metal() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    exercise(&gpu, &brush);
    gpu.release_asset(SOURCE).unwrap();
    gpu.handles().wait(None).unwrap();
    let device = gpu.ledger().snapshot();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    assert_eq!(
        (device.active, device.reserved, host.active, host.reserved),
        (0, 0, 0, 0)
    );
    eprintln!(
        "#158 Metal PASS device={} GPU active={} reserved={} Host active={} reserved={}",
        info.name, device.active, device.reserved, host.active, host.reserved
    );
}
