//! #154. Compare the same immutable asset in two instances against independently
//! uploaded, unmasked reference grids. No window, training loop or saved image.
#![cfg(target_os = "macos")]

use pensieve_application::{
    editing::{EditError, EditKind, EditScheduler},
    picking::{EditPicks, LockedInstance, pick},
};
use pensieve_brush::BrushViewer;
use pensieve_editor::{
    CacheStats, CropKeep, CropVolume, Modifier, ModifierError, ModifierEvaluator, ModifierId,
    ModifierNode, ModifierScope, Transform,
    selection::{Operation, SelectionSet},
};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{AssetError, Gpu, Source};
use pensieve_scene::{
    AssetId, EditMasks, Mask, PointError, PointRef, SceneNodeId, StablePointId,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_viewport::{
    ModelRequest, NativeImage,
    picking::{PickPoint, PickQuery, PickingMode, select},
};
use std::sync::Arc;

const ASSET: AssetId = AssetId(154);
const A: SceneNodeId = SceneNodeId(0x1_0000_0001);
const B: SceneNodeId = SceneNodeId(0x2_0000_0001);
const SHIFT: ModifierId = ModifierId(1);
const CROP: ModifierId = ModifierId(2);
const SKY: ModifierId = ModifierId(3);
const GROUND: ModifierId = ModifierId(4);
const WIDTH: usize = 256;
const HEIGHT: usize = 192;
const N: usize = 12 + 4096;
const SELECTED: [u64; 8] = [1, 3, 4, 5, 6, 9, 10, 12];
const ORIGINAL: &[u64] = &[1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12];

fn camera() -> Camera {
    Camera {
        pose: Pose::from_colmap([1., 0., 0., 0.], [0.; 3].into()).unwrap(),
        clip: ClipPlanes::new(0.1, 10.).unwrap(),
        intrinsics: Intrinsics::from_colmap(
            [WIDTH as u32, HEIGHT as u32].into(),
            "PINHOLE",
            &[128., 128., 128.5, 96.5],
        )
        .unwrap(),
    }
}

// Twelve isolated 64 x 64 cells. The remaining rows span 128 more bitmap
// words beyond the far plane, so the full visibility oracle also tests IDs
// that cannot be inferred from the image or from the pick result.
fn grid(count: usize, dx: f32) -> PackedGaussians {
    let mut rows = Vec::new();
    let mut sh = Vec::new();
    let mut opacity = Vec::new();
    for i in 0..count {
        let [x, y, z] = if i < 12 {
            [(i % 4) as f32 - 1.625, (i / 4) as f32 - 1., 2.]
        } else {
            [0., 0., 20.]
        };
        rows.extend([x + dx, y, z, 1., 0., 0., 0., -3.5, -3.5, -3.5]);
        sh.extend([0.1 * (i % 12) as f32, -0.5, 1.]);
        opacity.push(1. + (i % 4) as f32 * 0.25);
    }
    PackedGaussians::from_parts(count, 1, rows, sh, opacity).unwrap()
}

fn bytes(model: &PackedGaussians) -> Vec<u8> {
    model
        .transforms()
        .iter()
        .chain(model.sh())
        .chain(model.opacity_logits())
        .flat_map(|v| v.to_ne_bytes())
        .collect()
}

fn reference(gpu: &Gpu, brush: &BrushViewer, id: AssetId, dx: f32) -> Vec<u8> {
    let store = brush.assets(gpu);
    let mut upload = store.begin(id, 12, 1, 12).unwrap();
    upload.write(&grid(12, dx), || {}).unwrap();
    upload.finish().unwrap().publish().unwrap();
    let rgb = brush
        .export_rgb(gpu, ModelRequest::from_camera(id, camera()))
        .unwrap();
    gpu.release_asset(id).unwrap();
    rgb
}

// Only the #141 overlay is drawn. A fresh texture has transparent black
// contents, so an unselected visible center must stay transparent.
fn highlights(gpu: &Gpu, set: &SelectionSet, locked: &LockedInstance<'_>) -> Vec<u8> {
    let image = NativeImage::export(gpu, WIDTH as u32, HEIGHT as u32).unwrap();
    let markers = set
        .render(gpu, &image, camera(), &[(locked, Default::default())], true)
        .unwrap();
    let h = gpu.handles();
    let buffer = gpu
        .create_buffer(&wgpu::BufferDescriptor {
            label: Some("#154 highlights"),
            size: (WIDTH * HEIGHT * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
        .unwrap();
    let raw = buffer.resource();
    let mut copy = h.device().create_command_encoder(&Default::default());
    let texture = image.view().texture();
    copy.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: raw,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((WIDTH * 4) as u32),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    let sub = h.queue().submit([markers, copy.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    raw.map_async(wgpu::MapMode::Read, .., move |r| tx.send(r).unwrap());
    h.wait(Some(sub)).unwrap();
    rx.try_recv().unwrap().unwrap();
    let bytes = raw.get_mapped_range(..).unwrap().to_vec();
    raw.unmap();
    bytes
}

fn query(id: u64, moved: bool) -> PickQuery {
    let i = id as u32 - 1;
    let x = 24 + 64 * (i % 4) + 8 * u32::from(moved);
    let y = 32 + 64 * (i / 4);
    PickQuery::new(camera(), [x, y], [1, 1], 4).unwrap()
}

fn check_picks(
    gpu: &Gpu,
    brush: &BrushViewer,
    locked: &LockedInstance<'_>,
    visible: &[u64],
    moved: bool,
) {
    let sources = std::slice::from_ref(locked);
    for id in 1..=12 {
        let q = query(id, moved);
        let result = pick(brush, gpu, q, sources)
            .unwrap()
            .accept(q, sources)
            .unwrap();
        let expected = visible.contains(&id).then_some(PickPoint {
            asset: ASSET,
            instance: locked.input().node,
            stable_id: StablePointId(id),
        });
        for mode in [
            PickingMode::Through,
            PickingMode::VisibleOnly,
            PickingMode::Dominant,
        ] {
            assert_eq!(
                select(&result, mode).points,
                expected.as_slice(),
                "{id} {mode:?}"
            );
        }
    }
}

struct Reference {
    rgb: [Vec<u8>; 2],
    original: Vec<u8>,
    overlay: Vec<u8>,
}

impl Reference {
    fn compare(&self, rgb: &[u8], overlay: &[u8], visible: &[u64], moved: bool) {
        let shift = usize::from(moved);
        let rendered = &self.rgb[shift];
        assert_eq!(rgb.len(), WIDTH * HEIGHT * 3);
        assert_eq!(overlay.len(), WIDTH * HEIGHT * 4);
        let mut removed = 0;
        let mut retained = 0;
        let mut highlighted = 0;
        for i in 0..WIDTH * HEIGHT {
            let x = i % WIDTH;
            let y = i / WIDTH;
            let id = (1 + x / 64 + 4 * (y / 64)) as u64;
            let keep = visible.contains(&id);
            let sample = &rendered[3 * i..3 * i + 3];
            if x % 64 == 24 + 8 * shift && y % 64 == 32 {
                assert_ne!(sample, [0; 3], "empty reference cell {id}");
            }
            if sample != [0; 3] {
                if keep {
                    retained += 1;
                } else {
                    removed += 1;
                }
            }
            assert_eq!(
                &rgb[3 * i..3 * i + 3],
                if keep { sample } else { &[0; 3] },
                "RGB ({x},{y})"
            );
            // Translate the observed unmodified ID 5 marker to every expected
            // selected cell. Do not use the evaluated visibility or bitmap.
            let marker = if keep && SELECTED.contains(&id) && x % 64 >= 8 * shift {
                let j = (64 + y % 64) * WIDTH + x % 64 - 8 * shift;
                &self.overlay[4 * j..4 * j + 4]
            } else {
                &[0; 4]
            };
            assert_eq!(&overlay[4 * i..4 * i + 4], marker, "highlight ({x},{y})");
            highlighted += usize::from(marker[3] != 0);
        }
        assert!(removed > 0 && retained > 0 && highlighted > 0);
        if !moved && visible == ORIGINAL {
            assert_eq!(rgb, self.original);
            assert_eq!(overlay, self.overlay);
        }
        eprintln!(
            "pixels=49152 removed_to_black={removed} retained={retained} highlighted={highlighted} rgb_diff=0 overlay_diff=0"
        );
    }
}

fn scopes(
    gpu: &Gpu,
    a: &LockedInstance<'_>,
    b: &LockedInstance<'_>,
) -> (SelectionSet, ModifierNode, ModifierNode) {
    let version = a.input().version;
    let mut selection = SelectionSet::default();
    selection.sync(gpu, a).unwrap();
    selection.sync(gpu, b).unwrap();
    let point = |id| PointRef {
        version,
        id: StablePointId(id),
    };
    let sky_ids: Vec<_> = [1, 2, 3, 4, 6]
        .into_iter()
        .chain((14..=N as u64).step_by(2))
        .map(point)
        .collect();
    selection
        .apply(gpu, a, Operation::Replace, &sky_ids)
        .unwrap();
    let sky_words = selection.read_words(gpu, A).unwrap();
    for row in 0..N {
        let selected = if row < 12 {
            matches!(row, 0..=3 | 5)
        } else {
            row % 2 == 1
        };
        assert_eq!((sky_words[row / 32] >> (row % 32)) & 1, u32::from(selected));
    }
    let mut sky = ModifierNode::new(SKY, Modifier::LogicalDelete);
    sky.scope = ModifierScope::ids(selection.selected(a).unwrap().iter().copied());
    let mut ground = ModifierNode::new(GROUND, Modifier::Hide);
    ground.scope = ModifierScope::ids(
        [3, 6, 9, 10, 11, 12]
            .into_iter()
            .chain((15..=N as u64).step_by(3))
            .map(StablePointId),
    );
    // A captured selection scope is independent of the live selection. Its
    // hidden bits must survive until their last blocker is removed.
    selection
        .apply(gpu, a, Operation::Replace, &SELECTED.map(point))
        .unwrap();
    selection
        .apply(gpu, b, Operation::Replace, &[point(7)])
        .unwrap();
    eprintln!(
        "sky={} ground={}",
        sky_ids.len(),
        6 + (15..=N).step_by(3).count()
    );
    (selection, sky, ground)
}

fn spatial_nodes() -> (ModifierNode, ModifierNode) {
    let shift = ModifierNode::new(
        SHIFT,
        Modifier::Transform(Transform {
            translation: [0.125, 0., 0.],
            ..Default::default()
        }),
    );
    // Only the translated right column is inside this narrow box.
    let crop = ModifierNode::new(
        CROP,
        Modifier::Crop(
            CropVolume::boxed(
                Transform {
                    translation: [1.5, 0., 2.],
                    ..Default::default()
                },
                [0.0625, 2., 1.],
                CropKeep::KeepOutside,
            )
            .unwrap(),
        ),
    );
    (shift, crop)
}

fn exercise(gpu: &Gpu, brush: &BrushViewer) {
    let store = brush.assets(gpu);
    let raw = grid(N, 0.);
    let upload = || {
        let mut pending = store.begin(ASSET, N, 1, N).unwrap();
        pending.write(&raw, || {}).unwrap();
        pending
    };
    assert!(matches!(
        upload().finish_with_masks(EditMasks::new(N - 1).unwrap()),
        Err(AssetError::Points(PointError::LengthMismatch))
    ));
    assert!(store.get(ASSET).is_none());
    let mut masks = EditMasks::new(N).unwrap();
    masks.set(Mask::Visibility, 5, false).unwrap();
    masks.set(Mask::Selection, 5, true).unwrap();
    let version = upload()
        .finish_with_masks(masks.clone())
        .unwrap()
        .publish()
        .unwrap();
    let host = store.get(ASSET).unwrap();
    let points = host.points();
    let source = points.snapshot_at(version).unwrap();
    assert_eq!(source.masks(), &masks);
    let ids: Vec<_> = (1..=N as u64).map(StablePointId).collect();
    assert_eq!(source.ids(), ids);
    let parameters = [bytes(&raw), bytes(&grid(N, 0.125))];
    let mut run = EditScheduler::<(), (), ()>::published(host.clone()).unwrap();
    let request = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(request).unwrap();
    let lease = run.acquire(request).unwrap();
    let frame = run.preview().unwrap();
    let lock = |node| run.pick_instance(lease, &frame, node).unwrap();
    let a = lock(A);
    let b = lock(B);
    let (selection, sky, ground) = scopes(gpu, &a, &b);
    let baseline = ModelRequest::from_camera(ASSET, camera());
    let reference = Reference {
        rgb: [
            reference(gpu, brush, AssetId(155), 0.),
            reference(gpu, brush, AssetId(156), 0.125),
        ],
        original: brush.export_rgb(gpu, baseline.clone()).unwrap(),
        overlay: highlights(gpu, &selection, &a),
    };
    let peer_overlay = highlights(gpu, &selection, &b);
    assert_ne!(peer_overlay, reference.overlay);
    assert_ne!(peer_overlay[4 * (96 * WIDTH + 152) + 3], 0);
    assert_ne!(reference.original, reference.rgb[0]);
    let mut stack = ModifierEvaluator::from_snapshot(source.clone());
    let mut peer = ModifierEvaluator::new(points);
    let (shift, crop) = spatial_nodes();
    let mut previous: Option<(u64, EditPicks)> = None;
    let mut stale = 0;
    eprintln!(
        "source={version:?} points={N} original_hidden=6 bytes=[{},{},{}]",
        N * 40,
        N * 12,
        N * 4
    );
    // Hand-enumerated IDs for the calibrated grid. The two booleans specify
    // the independent even-ID / multiple-of-three oracle for the far rows.
    for (state, visible, moved, sky_on, ground_on, reused, computed) in [
        ("original", ORIGINAL, false, false, false, 0, 0),
        ("combined", &[5, 7], true, true, true, 0, 4),
        ("invalid", &[5, 7], true, true, true, 4, 0),
        ("sky-off", &[1, 2, 5, 7], true, false, true, 2, 2),
        ("sky-on", &[5, 7], true, true, true, 2, 2),
        (
            "ground-removed",
            &[5, 7, 9, 10, 11],
            true,
            true,
            false,
            3,
            0,
        ),
        ("ground-back", &[5, 7], true, true, true, 3, 1),
        ("crop-first", &[5, 7, 8], true, true, true, 0, 4),
        ("shift-first", &[5, 7], true, true, true, 0, 4),
        ("stack-off", ORIGINAL, false, false, false, 0, 0),
        ("stack-on", &[5, 7], true, true, true, 4, 0),
        ("cleared", ORIGINAL, false, false, false, 0, 0),
    ] {
        match state {
            "original" => (),
            "combined" => {
                for node in [&shift, &crop, &sky, &ground] {
                    stack.add(node.clone()).unwrap();
                }
            }
            "invalid" => {
                let old = (
                    stack.stack_version(),
                    stack.nodes().to_vec(),
                    stack.cache_stats(),
                );
                let unknown = StablePointId(N as u64 + 1);
                assert_eq!(
                    stack.set_scope(SKY, ModifierScope::ids([ids[0], unknown])),
                    Err(ModifierError::UnknownPoint(unknown))
                );
                assert_eq!(
                    stack.add(ground.clone()),
                    Err(ModifierError::DuplicateId(GROUND))
                );
                assert_eq!(
                    stack.reorder(GROUND, 4),
                    Err(ModifierError::InvalidIndex(4))
                );
                assert_eq!(
                    old,
                    (
                        stack.stack_version(),
                        stack.nodes().to_vec(),
                        stack.cache_stats()
                    )
                );
            }
            "sky-off" => stack.set_enabled(SKY, false).unwrap(),
            "sky-on" => stack.set_enabled(SKY, true).unwrap(),
            "ground-removed" => assert_eq!(stack.remove(GROUND).unwrap(), ground),
            "ground-back" => stack.add(ground.clone()).unwrap(),
            "crop-first" => stack.reorder(CROP, 0).unwrap(),
            "shift-first" => stack.reorder(SHIFT, 0).unwrap(),
            "stack-off" => stack.set_stack_enabled(false).unwrap(),
            "stack-on" => stack.set_stack_enabled(true).unwrap(),
            "cleared" => stack.clear().unwrap(),
            _ => unreachable!(),
        }
        let scene = stack.evaluate(points).unwrap();
        assert_eq!(
            stack.cache_stats(),
            CacheStats {
                reused_nodes: reused,
                recomputed_nodes: computed,
                invalidated_from: (computed != 0).then_some(reused)
            }
        );
        eprintln!(
            "state={state} version={} reused={reused} recomputed={computed}",
            scene.stack_version()
        );
        for (node, evaluated, expected, shifted) in [
            (A, scene, visible, moved),
            (B, peer.evaluate(points).unwrap(), ORIGINAL, false),
        ] {
            let scene = Arc::new(evaluated);
            assert_eq!(scene.source_version(), version);
            assert_eq!(scene.ids(), ids);
            assert_eq!(scene.parameter_bytes(), parameters[usize::from(shifted)]);
            let mut count = 0;
            for (row, &StablePointId(id)) in ids.iter().enumerate() {
                let keep = if row < 12 {
                    expected.contains(&id)
                } else {
                    node == B || !((sky_on && id % 2 == 0) || (ground_on && id % 3 == 0))
                };
                assert_eq!(scene.is_visible(row), keep, "{state} {node:?} {id}");
                count += usize::from(keep);
            }
            let locked = lock(node).with_evaluated(scene.clone()).unwrap();
            assert!(std::ptr::eq(locked.input().points, points));
            let rgb = brush
                .export_rgb(gpu, baseline.clone().with_evaluated(scene.clone()).unwrap())
                .unwrap();
            let overlay = highlights(gpu, &selection, &locked);
            let mut words = vec![0; N.div_ceil(32)];
            let selected = if node == A { &SELECTED[..] } else { &[7][..] };
            for &id in selected {
                words[0] |= 1 << (id - 1);
            }
            assert_eq!(selection.read_words(gpu, node).unwrap(), words);
            assert_eq!(
                selection.selected(&locked).unwrap(),
                &selected.iter().copied().map(StablePointId).collect()
            );
            if node == A {
                reference.compare(&rgb, &overlay, expected, shifted);
                let q = query(1, false);
                let current = std::slice::from_ref(&locked);
                if let Some((old_version, delayed)) = previous.take()
                    && old_version != scene.stack_version()
                {
                    assert!(matches!(
                        delayed.accept(q, current),
                        Err(EditError::StaleFrame)
                    ));
                    stale += 1;
                }
                previous = Some((scene.stack_version(), pick(brush, gpu, q, current).unwrap()));
            } else {
                assert_eq!(rgb, reference.original);
                assert_eq!(overlay, peer_overlay);
            }
            check_picks(gpu, brush, &locked, expected, shifted);
            assert_eq!(points.parameters().len(), N);
            assert!(source.matches(store.get(ASSET).unwrap().points()));
            assert!(points.snapshot_at(version).unwrap().matches(points));
            assert_eq!(bytes(points.parameters()), parameters[0]);
            BrushViewer::check_parameters(gpu, ASSET).unwrap();
            eprintln!(
                "{node:?} visible={count} Through=VisibleOnly=Dominant={expected:?} centers=12 source=exact snapshot=exact gpu_segments=3 diff=0"
            );
        }
    }
    assert_eq!(stale, 10);
    eprintln!("same_snapshot_stale_rejected={stale}");
    run.release(lease).unwrap();
}

#[test]
fn hide_delete_restore_metal() {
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
    let ledger = gpu.ledger().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
    eprintln!(
        "#154 Metal PASS device={} active=0 reserved=0 peak_active={}",
        info.name, ledger.peak_active
    );
}
