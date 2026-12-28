//! #157. One real Metal registration, no window or swapchain.
#![cfg(target_os = "macos")]

#[path = "support/readback.rs"]
mod readback;
#[path = "support/modifier.rs"]
mod support;

use pensieve_application::editing::{EditKind, EditScheduler};
use pensieve_brush::BrushViewer;
use pensieve_editor::{
    ColorCorrection, CropKeep, CropVolume, Modifier, ModifierEvaluator, ModifierId, ModifierNode,
    ModifierScope, OpacityAdjustment, OpacitySelectQuery, Operation, SelectionSet, Transform,
};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::{AssetId, AssetPoints, EvaluatedScene, SceneNodeId, StablePointId};
use pensieve_viewport::{DoubleBuffer, ModelRequest};
use std::sync::Arc;
use support::{HEIGHT, WIDTH, bytes, camera, highlights};

const ASSET: AssetId = AssetId(157);
const A: SceneNodeId = SceneNodeId(1);
const B: SceneNodeId = SceneNodeId(2);
const NODE: ModifierId = ModifierId(7);
const CENTER: usize = 96 * WIDTH + 128;

// Red in front of blue on the same ray. Green is an untouched control.
// Each of the last four rows is suppressed by a different visibility node.
const X: [f32; 7] = [0., 0., 1., -1.5, -1., -0.5, 1.5];
const RGB: [[f64; 3]; 7] = [
    [1., 0., 0.],
    [0., 0., 1.],
    [0., 1., 0.],
    [1.; 3],
    [1.; 3],
    [1.; 3],
    [1.; 3],
];
fn model() -> PackedGaussians {
    let transforms = X
        .into_iter()
        .enumerate()
        .flat_map(|(i, x)| {
            let z = if i == 1 { 4. } else { 2. };
            [x, 0., z, 1., 0., 0., 0., -3.5, -3.5, -3.5]
        })
        .collect();
    let sh = RGB
        .into_iter()
        .flatten()
        .map(|c| ((c - 0.5) * (4. * std::f64::consts::PI).sqrt()) as f32)
        .collect();
    PackedGaussians::from_parts(
        7,
        1,
        transforms,
        sh,
        vec![-0., 3f32.ln(), 4f32.ln(), -2., -2., -2., -2.],
    )
    .unwrap()
}

// Scalar pinhole projection and back-to-front source-over on black.
// All centers lie on y=0, so the blurred covariance is diagonal.
// Use authored opacity targets, independent of both the evaluator and GPU.
fn reference(front: f64, combined: bool) -> Vec<[u8; 3]> {
    let mut out = vec![[0.; 3]; WIDTH * HEIGHT];
    for row in [1, 0, 2, 3, 4, 5, 6] {
        if combined && row >= 3 {
            continue;
        }
        let opacity = match row {
            0 => front,
            1 => 0.75,
            2 => 0.8,
            _ => 1. / (1. + 2f64.exp()),
        };
        let z = if row == 1 { 4. } else { 2. };
        let u = f64::from(X[row]) / z;
        let variance = (128. * (-3.5f64).exp() / z).powi(2);
        let vx = variance * (1. + u * u) + 0.3;
        let vy = variance + 0.3;
        let cx = (128. + 128. * u) as usize;
        for y in 86..=106 {
            for x in cx - 10..=cx + 10 {
                let sigma =
                    0.5 * ((x as f64 - cx as f64).powi(2) / vx + (y as f64 - 96.).powi(2) / vy);
                let alpha = (opacity * (-sigma).exp()).min(0.999);
                if alpha < 1. / 255. {
                    continue;
                }
                for (dst, mut c) in out[y * WIDTH + x].iter_mut().zip(RGB[row]) {
                    if combined {
                        c *= 0.75;
                    }
                    *dst = c * alpha + *dst * (1. - alpha);
                }
            }
        }
    }
    out.into_iter()
        .map(|p| p.map(|v| (255. * v).round() as u8))
        .collect()
}

fn adjustment(scale: f32, offset: f32) -> Modifier {
    Modifier::OpacityAdjustment(OpacityAdjustment::new(scale, offset).unwrap())
}

fn compose(stack: &mut ModifierEvaluator, scope: ModifierScope) {
    // Uniform scaling preserves the projected centers and footprint.
    let transform = Transform {
        scale: [2.; 3],
        ..Default::default()
    };
    let crop = CropVolume::sphere(
        Transform {
            translation: [-3., 0., 4.],
            ..Default::default()
        },
        0.1,
        CropKeep::KeepOutside,
    )
    .unwrap();
    for (id, modifier, target) in [
        (1, Modifier::Transform(transform), None),
        (2, Modifier::Crop(crop), None),
        (3, Modifier::Hide, Some(5)),
        (4, Modifier::LogicalDelete, Some(6)),
        (5, Modifier::noise_removal(0.1, 1.).unwrap(), Some(7)),
        (
            6,
            Modifier::ColorCorrection(ColorCorrection::new([0.75; 3], 0., 1., 1.).unwrap()),
            None,
        ),
    ] {
        let mut node = ModifierNode::new(ModifierId(id), modifier);
        if let Some(point) = target {
            node.scope = ModifierScope::ids([StablePointId(point)]);
        }
        stack.add(node).unwrap();
    }
    let mut node = ModifierNode::new(NODE, adjustment(0., 0.875));
    node.scope = scope;
    stack.add(node).unwrap();
}

fn exercise(gpu: &Gpu, brush: &BrushViewer) {
    let raw = model();
    let store = brush.assets(gpu);
    let mut upload = store.begin(ASSET, raw.len(), 1, raw.len()).unwrap();
    upload.write(&raw, || {}).unwrap();
    let version = upload.finish_at(7).unwrap().publish().unwrap();
    let host = store.get(ASSET).unwrap();
    let points = host.points();
    let snapshot = points.snapshot_at(version).unwrap();
    let verify_source = || {
        assert!(snapshot.matches(points));
        assert_eq!(bytes(&snapshot.parameters), bytes(&raw));
        assert_eq!(bytes(points.parameters()), bytes(&raw));
        BrushViewer::check_parameters(gpu, ASSET).unwrap();
    };
    verify_source();
    let mut run = EditScheduler::<(), (), ()>::published(host.clone()).unwrap();
    let edit = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(edit).unwrap();
    let lease = run.acquire(edit).unwrap();
    let frame = run.preview().unwrap();
    let lock = |node| run.pick_instance(lease, &frame, node).unwrap();
    let mut selection = SelectionSet::default();
    for (node, opacity, words) in [(A, 0.5, 1), (B, 0.8, 4)] {
        let source = lock(node);
        selection.sync(gpu, &source).unwrap();
        selection
            .apply_opacity_select(
                gpu,
                &source,
                OpacitySelectQuery::new(opacity, opacity),
                Operation::Replace,
            )
            .unwrap();
        assert_eq!(selection.read_words(gpu, node).unwrap(), [words]);
    }
    let scope = selection.modifier_scope(&lock(A)).unwrap();
    assert_eq!(scope, ModifierScope::ids([StablePointId(1)]));
    let markers_a = highlights(gpu, &selection, &lock(A));
    let markers_b = highlights(gpu, &selection, &lock(B));
    for (markers, selected, other) in [
        (markers_a, CENTER, CENTER + 64),
        (markers_b, CENTER + 64, CENTER),
    ] {
        assert_ne!(markers[4 * selected + 3], 0);
        assert_eq!(markers[4 * other + 3], 0);
    }

    let base = ModelRequest::from_camera(ASSET, camera());
    let mut frames = DoubleBuffer::default();
    let mut sequence = 0;
    let mut render = |request: ModelRequest| {
        sequence += 1;
        let index = brush
            .render(gpu, &mut frames, sequence, request.clone())
            .unwrap();
        gpu.handles().wait(Some(index)).unwrap();
        assert_eq!(frames.ready(), Some(sequence));
        let frame = frames.take(Some(sequence)).unwrap();
        let rgba = readback::rgba(gpu, &frame);
        verify_source();
        let rgb = brush.export_rgb(gpu, request).unwrap();
        assert_eq!(rgba.len(), WIDTH * HEIGHT);
        assert!(rgba.iter().flat_map(|p| p[..3].iter()).eq(&rgb));
        verify_source();
        rgba
    };
    let baseline = render(base.clone());
    assert!(baseline[CENTER + 64][1] > 190);
    let peer = Arc::new(ModifierEvaluator::new(points).evaluate(points).unwrap());
    let mut check = |label: &str, scene: EvaluatedScene, front: f64, combined: bool| {
        let scene = Arc::new(scene);
        let a = lock(A).with_evaluated(scene.clone()).unwrap();
        let b = lock(B).with_evaluated(peer.clone()).unwrap();
        assert!(std::ptr::eq(a.input().points, b.input().points));
        assert_eq!(peer.parameter_bytes(), bytes(&raw));
        assert_eq!(scene.source_version(), version);
        assert_eq!(scene.ids(), snapshot.ids());
        let restore = front == 0.5 && !combined;
        assert_eq!(scene.is_bypassed(), restore);
        let mut expected = raw.clone();
        for (i, &logit) in scene.parameters().opacity_logits().iter().enumerate() {
            let opacity = 1. / (1. + (-f64::from(logit)).exp());
            assert!(logit.is_finite() && (0.0..=1.0).contains(&opacity));
            assert_eq!(scene.is_visible(i), !combined || i < 3);
            if !restore && (i == 0 || (combined && i >= 3)) {
                assert!((opacity - front).abs() < 2e-8);
                expected.opacity_logits_mut()[i] = logit;
            } else {
                assert_eq!(logit.to_bits(), raw.opacity_logits()[i].to_bits());
            }
        }
        if !combined {
            assert_eq!(scene.parameter_bytes(), bytes(&expected));
        }
        let pixels = render(base.clone().with_evaluated(scene.clone()).unwrap());
        let want = reference(front, combined);
        let mut max = 0;
        let mut changed = 0;
        // Union of old and new front footprints at the 1/255 cutoff.
        let variance = (64. * (-3.5f64).exp()).powi(2) + 0.3;
        let radius_sq = 2. * variance * (255. * front.max(0.5)).ln();
        for (i, (pixel, target)) in pixels.iter().zip(&want).enumerate() {
            for (&channel, &value) in pixel.iter().zip(target) {
                max = max.max(channel.abs_diff(value));
            }
            if pixel != &baseline[i] {
                changed += 1;
                if !combined {
                    let r2 = (i % WIDTH).abs_diff(128).pow(2) + (i / WIDTH).abs_diff(96).pow(2);
                    assert!(r2 as f64 <= radius_sq, "unselected pixel changed at {i}");
                }
            }
        }
        eprintln!(
            "#157 state={label} front={front} center={:?} reference={:?} rgb_max_error={max} changed={changed} restored={restore}",
            &pixels[CENTER][..3],
            want[CENTER]
        );
        assert!(max <= 1);
        assert_eq!(changed == 0, restore);
        if !combined {
            eprintln!("#157 {label} outside_front_diff=0");
        }
        if restore {
            eprintln!("#157 {label} restored_logit_bit_diff=0 restored_rgba_diff=0");
        }
        if !combined && !restore {
            assert_eq!(pixels[CENTER][0] > baseline[CENTER][0], front > 0.5);
            assert_eq!(pixels[CENTER][2] > baseline[CENTER][2], front < 0.5);
        }
        assert!(render(base.clone().with_evaluated(peer.clone()).unwrap()) == baseline);
        eprintln!(
            "#157 {label} preview_export_diff=0 peer_diff=0 unselected_logit_diff=0 snapshot_host_diff=0 resident_transform_sh_opacity_diff=0"
        );
        (scene, pixels)
    };
    let mut stack = ModifierEvaluator::from_snapshot(snapshot.clone());
    check("baseline", stack.evaluate(points).unwrap(), 0.5, false);
    let mut node = ModifierNode::new(NODE, adjustment(0.5, 0.));
    node.scope = scope;
    stack.add(node).unwrap();
    check("lower", stack.evaluate(points).unwrap(), 0.25, false);
    let edge = 1. / 16_777_216.;
    for (label, scale, offset, front) in [
        ("raise", 1., 0.25, 0.75),
        ("near-zero", 1., -1., edge),
        ("near-one", 8., 0., 1. - edge),
    ] {
        stack.set_modifier(NODE, adjustment(scale, offset)).unwrap();
        check(label, stack.evaluate(points).unwrap(), front, false);
    }
    stack.set_modifier(NODE, adjustment(1., 0.375)).unwrap();
    let (active, edited) = check("active", stack.evaluate(points).unwrap(), 0.875, false);
    let invalid = Modifier::OpacityAdjustment(OpacityAdjustment {
        scale: f32::NAN,
        offset: 0.,
    });
    assert!(stack.set_modifier(NODE, invalid).is_err());
    assert!(stack.add(stack.nodes()[0].clone()).is_err());
    assert!(
        stack
            .set_scope(NODE, ModifierScope::ids([StablePointId(99)]))
            .is_err()
    );
    let (unchanged, rejected) = check("rejected", stack.evaluate(points).unwrap(), 0.875, false);
    assert_eq!(unchanged.stack_version(), active.stack_version());
    assert!(std::ptr::eq(unchanged.parameters(), active.parameters()));
    assert!(rejected == edited);
    let current = lock(A).with_evaluated(active.clone()).unwrap();
    selection
        .apply_opacity_select(
            gpu,
            &current,
            OpacitySelectQuery::new(0.875, 0.875),
            Operation::Replace,
        )
        .unwrap();
    assert_eq!(selection.read_words(gpu, A).unwrap(), [1]);
    assert_eq!(selection.read_words(gpu, B).unwrap(), [4]);
    for label in ["identity", "disable", "remove", "stack-off", "clear"] {
        let mut copy = stack.clone();
        match label {
            "identity" => copy.set_modifier(NODE, adjustment(1., -0.)).unwrap(),
            "disable" => copy.set_enabled(NODE, false).unwrap(),
            "remove" => {
                copy.remove(NODE).unwrap();
            }
            "stack-off" => copy.set_stack_enabled(false).unwrap(),
            "clear" => copy.clear().unwrap(),
            _ => unreachable!(),
        }
        check(label, copy.evaluate(points).unwrap(), 0.5, false);
        let (again, replayed) = check(
            "original-active",
            stack.evaluate(points).unwrap(),
            0.875,
            false,
        );
        assert!(std::ptr::eq(active.parameters(), again.parameters()));
        assert!(replayed == edited);
    }

    selection
        .apply_opacity_select(
            gpu,
            &lock(A),
            OpacitySelectQuery::new(0., 0.5),
            Operation::Replace,
        )
        .unwrap();
    let frozen = selection.modifier_scope(&lock(A)).unwrap();
    assert_eq!(
        frozen,
        ModifierScope::ids([1, 4, 5, 6, 7].map(StablePointId))
    );
    let mut combined = ModifierEvaluator::new(points);
    compose(&mut combined, frozen);
    let (last, filtered) = check("combined", combined.evaluate(points).unwrap(), 0.875, true);
    let visible = lock(A).with_evaluated(last.clone()).unwrap();
    selection
        .apply_opacity_select(
            gpu,
            &visible,
            OpacitySelectQuery::new(0.875, 0.875),
            Operation::Replace,
        )
        .unwrap();
    assert_eq!(selection.read_words(gpu, A).unwrap(), [1]);
    assert_eq!(selection.read_words(gpu, B).unwrap(), [4]);
    combined.reorder(NODE, 1).unwrap();
    let (early, reordered) = check(
        "combined-reorder",
        combined.evaluate(points).unwrap(),
        0.875,
        true,
    );
    assert_eq!(combined.cache_stats().reused_nodes, 1);
    assert_eq!(last.parameter_bytes(), early.parameter_bytes());
    assert!(reordered == filtered);

    let old = AssetPoints::fresh(ASSET, raw.clone()).unwrap();
    let mut stale_stack = ModifierEvaluator::new(&old);
    stale_stack.add(stack.nodes()[0].clone()).unwrap();
    let stale = Arc::new(stale_stack.evaluate(&old).unwrap());
    assert!(stale.source_version().data < version.data);
    assert!(lock(A).with_evaluated(stale.clone()).is_err());
    let request = base.clone().with_evaluated(stale).unwrap();
    let err = brush
        .render(gpu, &mut frames, sequence + 1, request.clone())
        .unwrap_err();
    assert_eq!(err.to_string(), "evaluated scene source is stale");
    assert!(frames.ready().is_none());
    assert_eq!(
        brush.export_rgb(gpu, request).unwrap_err().to_string(),
        err.to_string()
    );
    verify_source();
    frames.close();
    run.release(lease).unwrap();
}

#[test]
fn opacity_adjustment_metal() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    exercise(&gpu, &brush);
    gpu.release_asset(ASSET).unwrap();
    gpu.handles().wait(None).unwrap();
    assert!(gpu.asset_store().get(ASSET).is_none());
    let device = gpu.ledger().snapshot();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    assert_eq!(
        (device.active, device.reserved, host.active, host.reserved),
        (0, 0, 0, 0)
    );
    eprintln!(
        "#157 Metal PASS device={} stale=rejected GPU active={} reserved={} Host active={} reserved={}",
        info.name, device.active, device.reserved, host.active, host.reserved
    );
}
