//! #155. One device registration and one immutable source for both instances.
#![cfg(target_os = "macos")]

#[path = "support/modifier.rs"]
mod support;
use pensieve_application::{
    editing::{EditError, EditKind, EditScheduler},
    picking::{EditPicks, LockedInstance, pick},
};
use pensieve_brush::BrushViewer;
use pensieve_editor::{
    Modifier, ModifierEvaluator, ModifierId, ModifierNode, ModifierScope, Operation, SelectionSet,
};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::{AssetId, EditMasks, Mask, PointRef, SceneNodeId, StablePointId};
use pensieve_viewport::{
    ModelRequest,
    picking::{PickPoint, PickQuery, PickingMode, select},
};
use std::sync::Arc;
use support::{HEIGHT, WIDTH, bytes, camera, highlights};

const ASSET: AssetId = AssetId(155);
const A: SceneNodeId = SceneNodeId(0x1_0000_0001);
const B: SceneNodeId = SceneNodeId(0x2_0000_0001);
const CLEAN: ModifierId = ModifierId(1);
// In this camera 64 pixels = 1 scene unit. A square with three neighbors
// per corner at r=.75, a pair, three isolated points and a source-hidden row.
const PIXELS: [[u32; 2]; 10] = [
    [96, 80],
    [128, 80],
    [96, 112],
    [128, 112],
    [200, 40],
    [224, 40],
    [32, 40],
    [32, 144],
    [208, 144],
    [208, 168],
];
const N: usize = PIXELS.len();
const ORIGINAL: usize = N - 1;

fn model(n: usize) -> PackedGaussians {
    let mut rows = Vec::new();
    let mut sh = Vec::new();
    let mut opacity = Vec::new();
    for (i, &[px, py]) in PIXELS[..n].iter().enumerate() {
        let x = (px as f32 - 128.) / 64.;
        let y = (py as f32 - 96.) / 64.;
        rows.extend([x, y, 2., 1., 0., 0., 0., -3.5, -3.5, -3.5]);
        sh.extend([0.1 * i as f32, -0.5, 1.]);
        opacity.push(1. + (i % 4) as f32 * 0.25);
    }
    PackedGaussians::from_parts(n, 1, rows, sh, opacity).unwrap()
}

// Physically shorter uploads, without modifiers, masks or evaluation.
fn reference(gpu: &Gpu, brush: &BrushViewer, n: usize) -> Vec<u8> {
    let id = AssetId(200 + n as u64);
    let mut upload = brush.assets(gpu).begin(id, n, 1, n).unwrap();
    upload.write(&model(n), || {}).unwrap();
    upload.finish().unwrap().publish().unwrap();
    let rgb = brush
        .export_rgb(gpu, ModelRequest::from_camera(id, camera()))
        .unwrap();
    gpu.release_asset(id).unwrap();
    rgb
}

fn query(pixel: [u32; 2]) -> PickQuery {
    PickQuery::new(camera(), pixel, [1, 1], 4).unwrap()
}

fn check_picks(gpu: &Gpu, brush: &BrushViewer, locked: &LockedInstance<'_>, count: usize) {
    let sources = std::slice::from_ref(locked);
    let mut hits = Vec::new();
    for (row, &pixel) in PIXELS.iter().enumerate() {
        let q = query(pixel);
        let result = pick(brush, gpu, q, sources)
            .unwrap()
            .accept(q, sources)
            .unwrap();
        let expected = (row < count).then_some(PickPoint {
            asset: ASSET,
            instance: locked.input().node,
            stable_id: StablePointId(row as u64 + 1),
        });
        for mode in [
            PickingMode::Through,
            PickingMode::VisibleOnly,
            PickingMode::Dominant,
        ] {
            let found = select(&result, mode);
            assert_eq!(found.points, expected.as_slice(), "{pixel:?} {mode:?}");
        }
        if let Some(hit) = expected {
            hits.push(hit.stable_id.0)
        }
    }
    eprintln!("centers={N} Through=VisibleOnly=Dominant={hits:?}");
}

fn diff(a: &[u8], b: &[u8], channels: usize) -> usize {
    assert_eq!(a.len(), WIDTH * HEIGHT * channels);
    assert_eq!(b.len(), a.len());
    a.chunks_exact(channels)
        .zip(b.chunks_exact(channels))
        .filter(|(x, y)| x != y)
        .count()
}

fn check_overlay(
    gpu: &Gpu,
    set: &SelectionSet,
    locked: &LockedInstance<'_>,
    selected: &[u64],
    baseline: &[u8],
    count: usize,
) {
    let node = locked.input().node;
    let bits = selected.iter().fold(0u32, |w, id| w | (1 << (id - 1)));
    assert_eq!(set.read_words(gpu, node).unwrap(), [bits]);
    assert_eq!(
        set.selected(locked).unwrap(),
        &selected.iter().copied().map(StablePointId).collect()
    );
    let overlay = highlights(gpu, set, locked);
    let mut expected = baseline.to_vec();
    for (row, &[x, y]) in PIXELS.iter().enumerate() {
        let center = y as usize * WIDTH + x as usize;
        let marked = selected.contains(&(row as u64 + 1));
        assert_eq!(baseline[4 * center + 3] != 0, marked && row < ORIGINAL);
        assert_eq!(overlay[4 * center + 3] != 0, marked && row < count);
        // Markers have a four-pixel radius. Their boxes do not overlap.
        if row >= count {
            for j in center / WIDTH - 5..=center / WIDTH + 5 {
                let i = j * WIDTH + x as usize;
                expected[4 * (i - 5)..4 * (i + 6)].fill(0);
            }
        }
    }
    let delta = diff(&overlay, &expected, 4);
    eprintln!(
        "selection={bits:#x} overlay_diff={delta} overlay_changed={}",
        diff(&overlay, baseline, 4)
    );
    assert_eq!(delta, 0);
}

fn exercise(gpu: &Gpu, brush: &BrushViewer) {
    let store = brush.assets(gpu);
    let raw = model(N);
    let mut pending = store.begin(ASSET, N, 1, N).unwrap();
    pending.write(&raw, || {}).unwrap();
    let mut masks = EditMasks::new(N).unwrap();
    masks.set(Mask::Visibility, N - 1, false).unwrap();
    let version = pending
        .finish_with_masks(masks.clone())
        .unwrap()
        .publish()
        .unwrap();
    let host = store.get(ASSET).unwrap();
    let points = host.points();
    let source = points.snapshot_at(version).unwrap();
    let ids: Vec<_> = (1..=N as u64).map(StablePointId).collect();
    let mut run = EditScheduler::<(), (), ()>::published(host.clone()).unwrap();
    let request = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(request).unwrap();
    let lease = run.acquire(request).unwrap();
    let frame = run.preview().unwrap();
    let lock = |node| run.pick_instance(lease, &frame, node).unwrap();
    let mut selection = SelectionSet::default();
    let chosen: &[u64] = &[1, 5, 7, 8, 9, 10];
    let peer: &[u64] = &[2, 6];
    for (node, selected) in [(A, chosen), (B, peer)] {
        let locked = lock(node);
        selection.sync(gpu, &locked).unwrap();
        let refs: Vec<_> = selected
            .iter()
            .map(|&id| PointRef {
                version,
                id: StablePointId(id),
            })
            .collect();
        selection
            .apply(gpu, &locked, Operation::Replace, &refs)
            .unwrap();
    }
    let overlay = highlights(gpu, &selection, &lock(A));
    let peer_overlay = highlights(gpu, &selection, &lock(B));
    assert_ne!(overlay, peer_overlay);
    let base = ModelRequest::from_camera(ASSET, camera());
    let original = brush.export_rgb(gpu, base.clone()).unwrap();
    let background = brush.export_rgb(gpu, base.clone().cleared()).unwrap();
    let body = reference(gpu, brush, 4);
    let pair = reference(gpu, brush, 6);
    let blocked = reference(gpu, brush, 7);
    assert_eq!(original, reference(gpu, brush, ORIGINAL));
    let mut stack = ModifierEvaluator::from_snapshot(source.clone());
    let control = Arc::new(ModifierEvaluator::new(points).evaluate(points).unwrap());
    let mut delayed: Option<EditPicks> = None;
    let mut stale = 0;
    let noise = |r, min| Modifier::noise_removal(r, min).unwrap();
    let clean = ModifierNode::new(CLEAN, noise(0.75, 2.));
    let mut previous_version = 0;
    for (state, count) in [
        ("original", ORIGINAL),
        ("clean", 4),
        ("lower", 6),
        ("short-radius", 0),
        ("restore-radius", 4),
        ("disable", ORIGINAL),
        ("enable", 4),
        ("remove", ORIGINAL),
        ("blocked", 7),
        ("combined", 4),
        ("noise-off", 7),
        ("noise-on", 4),
        ("stack-off", ORIGINAL),
        ("stack-on", 4),
        ("clear", ORIGINAL),
    ] {
        match state {
            "original" => (),
            "clean" | "combined" => stack.add(clean.clone()).unwrap(),
            "lower" => stack.set_modifier(CLEAN, noise(0.75, 1.)).unwrap(),
            "short-radius" => stack.set_modifier(CLEAN, noise(0.25, 1.)).unwrap(),
            "restore-radius" => stack.set_modifier(CLEAN, clean.modifier.clone()).unwrap(),
            "disable" | "noise-off" => stack.set_enabled(CLEAN, false).unwrap(),
            "enable" | "noise-on" => stack.set_enabled(CLEAN, true).unwrap(),
            "remove" => assert_eq!(stack.remove(CLEAN).unwrap(), clean),
            "blocked" => {
                for (id, modifier) in [(8, Modifier::Hide), (9, Modifier::LogicalDelete)] {
                    let mut node = ModifierNode::new(ModifierId(id), modifier);
                    node.scope = ModifierScope::ids([StablePointId(id)]);
                    stack.add(node).unwrap();
                }
            }
            "stack-off" => stack.set_stack_enabled(false).unwrap(),
            "stack-on" => stack.set_stack_enabled(true).unwrap(),
            "clear" => stack.clear().unwrap(),
            _ => unreachable!(),
        }
        let edited = Arc::new(stack.evaluate(points).unwrap());
        for (node, scene, n, selected, markers) in [
            (A, edited, count, chosen, &overlay),
            (B, control.clone(), ORIGINAL, peer, &peer_overlay),
        ] {
            let locked = lock(node).with_evaluated(scene.clone()).unwrap();
            assert!(std::ptr::eq(locked.input().points, points));
            assert_eq!(scene.source_version(), version);
            assert_eq!(scene.ids(), ids);
            assert_eq!(scene.parameter_bytes(), bytes(&raw));
            for row in 0..N {
                assert_eq!(scene.is_visible(row), row < n)
            }
            let rgb = brush
                .export_rgb(gpu, base.clone().with_evaluated(scene.clone()).unwrap())
                .unwrap();
            let expected = match n {
                0 => &background,
                4 => &body,
                6 => &pair,
                7 => &blocked,
                ORIGINAL => &original,
                _ => unreachable!(),
            };
            let delta = diff(&rgb, expected, 3);
            let changed = diff(&rgb, &original, 3);
            eprintln!(
                "state={state} node={node:?} stack={} n={n} pixels={} rgb_diff={delta} changed={changed}",
                scene.stack_version(),
                WIDTH * HEIGHT
            );
            assert_eq!(delta, 0);
            assert_eq!(changed > 0, n != ORIGINAL);
            for (row, &[x, y]) in PIXELS.iter().enumerate() {
                let i = 3 * (y as usize * WIDTH + x as usize);
                assert_eq!(rgb[i..i + 3] != background[i..i + 3], row < n);
            }
            check_overlay(gpu, &selection, &locked, selected, markers, n);
            check_picks(gpu, brush, &locked, n);
            if node == A {
                let q = query(PIXELS[6]);
                let current = std::slice::from_ref(&locked);
                if let Some(prior) = delayed.take() {
                    assert!(scene.stack_version() > previous_version);
                    assert!(matches!(
                        prior.accept(q, current),
                        Err(EditError::StaleFrame)
                    ));
                    eprintln!("StaleFrame rejected version={previous_version}");
                    stale += 1;
                }
                previous_version = scene.stack_version();
                delayed = Some(pick(brush, gpu, q, current).unwrap());
            }
            assert_eq!(points.parameters().len(), N);
            assert_eq!(points.masks(), &masks);
            assert_eq!(source.ids(), ids);
            assert!(source.matches(store.get(ASSET).unwrap().points()));
            assert_eq!(bytes(points.parameters()), bytes(&raw));
            BrushViewer::check_parameters(gpu, ASSET).unwrap();
            eprintln!(
                "source={version:?} ids=1..={N} transforms={} sh={} opacity={} host_diff=0 gpu_diff=0",
                N * 40,
                N * 12,
                N * 4
            );
        }
    }
    assert_eq!(stale, 14);
    run.release(lease).unwrap();
}

#[test]
fn noise_removal_metal() {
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
        "#155 Metal PASS device={} active={} reserved={} host_active={} host_reserved={}",
        info.name, device.active, device.reserved, host.active, host.reserved
    );
}
