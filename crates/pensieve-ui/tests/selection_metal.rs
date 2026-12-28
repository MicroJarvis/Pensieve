#![cfg(target_os = "macos")]
use pensieve_application::{
    TrainingConfig,
    editing::{EditFrame, EditKind, EditLease, EditScheduler},
    picking::{LockedInstance, pick},
};
use pensieve_brush::BrushViewer;
use pensieve_editor::selection::{Operation::*, SelectionSet};
use pensieve_engine::{
    PackedGaussians,
    editing::{Optimized, TrainingRow, TrainingRows},
    refinement::{Model, Operation, Refinement, Version},
};
use pensieve_gpu::{Gpu, Source, selection::Bitmap};
use pensieve_scene::{
    AssetId, AssetPoints, InstanceState, LocalTransform, PointRef, SceneNodeId, StablePointId,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_ui::selection::SelectionPanel;
use pensieve_viewport::{NativeImage, picking::PickQuery};
use std::collections::BTreeSet;

type Run = EditScheduler<(), (), ()>;
const ASSET: AssetId = AssetId(141);
const A: SceneNodeId = SceneNodeId(0x1_0000_0001);
const B: SceneNodeId = SceneNodeId(0x2_0000_0001);

fn model(n: usize) -> PackedGaussians {
    let rows = (0..n)
        .flat_map(|i| [i as f32 * 0.2, 0., 2., 1., 0., 0., 0., -4., -4., -4.])
        .collect();
    PackedGaussians::from_parts(n, 1, rows, vec![0.; n * 3], vec![1.; n]).unwrap()
}

fn start(asset: AssetId, n: usize) -> Run {
    Run::start(
        TrainingConfig {
            max_steps: 10,
            ..Default::default()
        },
        AssetPoints::fresh(asset, model(n)).unwrap(),
        TrainingRows {
            rows: vec![TrainingRow::default(); n],
            optimizer_generation: 0,
            statistics_generation: 0,
        },
    )
    .unwrap()
}
fn lock(run: &mut Run) -> (EditLease, EditFrame) {
    let req = run.request_edit(EditKind::Delete).unwrap();
    run.confirm_pause(req).unwrap();
    let lease = run.acquire(req).unwrap();
    (lease, run.preview().unwrap())
}
fn point(source: &LockedInstance<'_>, row: usize) -> PointRef {
    let s = source.input();
    s.points.point_at(s.version, row).unwrap()
}

fn boundaries(gpu: &Gpu, n: usize) {
    let mut run = start(ASSET, n);
    let (lease, frame) = lock(&mut run);
    let a = run.pick_instance(lease, &frame, A).unwrap();
    let b = run.pick_instance(lease, &frame, B).unwrap();
    let mut set = SelectionSet::default();
    set.sync(gpu, &a).unwrap();
    set.sync(gpu, &b).unwrap();
    let bytes = 4 * n.div_ceil(32) as u64;
    assert_eq!(gpu.ledger().snapshot().active, 2 * bytes);
    set.apply(gpu, &a, Replace, &[point(&a, 31), point(&a, n - 1)])
        .unwrap();
    let mut invalid = point(&a, 0);
    invalid.version.data += 1;
    unchanged(gpu, &mut set, "multiword-stale", |s| {
        s.apply(gpu, &a, Subtract, &[invalid])
    });
    set.apply(gpu, &b, Replace, &[point(&b, 32)]).unwrap();
    let mut reference = BTreeSet::new();
    for (op, rows) in [
        (Replace, vec![0, 31, 32, 33, 63, 64, 65, n - 1, 0]),
        (Union, vec![1, 30, 31, 34, 62, 65, n - 1]),
        (Intersect, vec![0, 1, 2, 31, 32, 33, 63, 64, 65, n - 1]),
        (Subtract, vec![1, 31, 33, 62, 64]),
        (Toggle, vec![0, 0, 31, 32, 63, 64, n - 1]),
        (Clear, vec![]),
    ] {
        let refs: Vec<_> = rows.iter().map(|&i| point(&a, i)).collect();
        set.apply(gpu, &a, op, &refs).unwrap();
        match op {
            Replace => reference = rows.into_iter().collect(),
            Union => reference.extend(rows),
            Intersect => reference.retain(|r| rows.contains(r)),
            Subtract => reference.retain(|r| !rows.contains(r)),
            Toggle => reference = &reference ^ &rows.into_iter().collect(),
            Clear => reference.clear(),
        }
        let words = set.read_words(gpu, A).unwrap();
        let mut expected = vec![0u32; n.div_ceil(32)];
        for &row in &reference {
            expected[row / 32] |= 1 << (row % 32);
        }
        assert_eq!(words, expected);
        for row in 0..words.len() * 32 {
            assert_eq!(
                (words[row / 32] >> (row % 32)) & 1,
                u32::from(reference.contains(&row))
            );
        }
        assert_eq!(words.last().unwrap() >> (n % 32), 0);
        assert_eq!(
            words.iter().map(|w| w.count_ones()).sum::<u32>() as usize,
            reference.len()
        );
        assert_eq!(
            set.selected(&a).unwrap(),
            &reference
                .iter()
                .map(|i| StablePointId(*i as u64 + 1))
                .collect()
        );
        assert_eq!(set.total_count(), reference.len() + 1);
        let mut other = vec![0; n.div_ceil(32)];
        other[1] = 1;
        assert_eq!(set.read_words(gpu, B).unwrap(), other);
        assert_eq!(gpu.ledger().snapshot().active, 2 * bytes);
        eprintln!(
            "N={n} op={op:?} words={words:08x?} count={} tail=0 B=unchanged",
            reference.len()
        );
    }
    // Poison padding explicitly to exercise WGSL's tail mask.
    let full = Bitmap::combine(
        gpu,
        n as u32,
        None,
        Replace,
        &vec![u32::MAX; n.div_ceil(32)],
    )
    .unwrap();
    assert_eq!(full.count(), n as u32);
    assert_eq!(full.read_words(gpu).unwrap().last(), Some(&7));
}

fn camera() -> Camera {
    Camera {
        pose: Pose::from_colmap([1., 0., 0., 0.], [0.; 3].into()).unwrap(),
        clip: ClipPlanes::new(0.1, 10.).unwrap(),
        intrinsics: Intrinsics::from_colmap(
            [256, 128].into(),
            "PINHOLE",
            &[128., 128., 64.5, 64.5],
        )
        .unwrap(),
    }
}
fn draw(
    gpu: &Gpu,
    base: &SelectionSet,
    overlay: &SelectionSet,
    sources: &[LockedInstance<'_>],
) -> Vec<u8> {
    let image = NativeImage::export(gpu, 256, 128).unwrap();
    let right = InstanceState {
        local: LocalTransform::from_trs([2., 0., 0.], [0., 0., 0., 1.], [1.; 3]).unwrap(),
        ..Default::default()
    };
    let layers = [(&sources[0], Default::default()), (&sources[1], right)];
    let cmd = base.render(gpu, &image, camera(), &layers, false).unwrap();
    let markers = overlay
        .render(gpu, &image, camera(), &layers, true)
        .unwrap();
    let h = gpu.handles();
    let buffer = gpu
        .create_buffer(&wgpu::BufferDescriptor {
            label: Some("selection test RGBA"),
            size: 256 * 128 * 4,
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
                bytes_per_row: Some(1024),
                rows_per_image: Some(128),
            },
        },
        texture.size(),
    );
    let sub = h.queue().submit([cmd, markers, copy.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    raw.map_async(wgpu::MapMode::Read, .., move |r| tx.send(r).unwrap());
    h.wait(Some(sub)).unwrap();
    rx.try_recv().unwrap().unwrap();
    let bytes = raw.get_mapped_range(..).unwrap().to_vec();
    raw.unmap();
    bytes
}

fn pixels(gpu: &Gpu, viewer: &BrushViewer) {
    let mut run = start(ASSET, 3);
    let (lease, frame) = lock(&mut run);
    let sources = [A, B].map(|n| run.pick_instance(lease, &frame, n).unwrap());
    let mut set = SelectionSet::default();
    let mut base = SelectionSet::default();
    for s in &sources {
        set.sync(gpu, s).unwrap();
        base.sync(gpu, s).unwrap();
    }
    let before = draw(gpu, &base, &set, &sources);
    for x in [64, 192] {
        assert_ne!(before[4 * (256 * 64 + x) + 3], 0);
    }
    let query = PickQuery::new(camera(), [64, 64], [1, 1], 4).unwrap();
    let mut panel = SelectionPanel::default();
    // Admit A's entire dispatch, then fail while staging B. Neither may publish.
    let picks = pick(viewer, gpu, query, &sources).unwrap();
    unchanged(gpu, &mut set, "budget-batch", |s| {
        let ledger = gpu.ledger();
        let _guard = ledger
            .reserve(ledger.budget().bytes() - ledger.snapshot().active - 24)
            .unwrap();
        panel.accept(gpu, s, &sources, query, picks)
    });
    assert_eq!(set.read_words(gpu, B).unwrap(), [0]);
    let picks = pick(viewer, gpu, query, &sources).unwrap();
    panel.accept(gpu, &mut set, &sources, query, picks).unwrap();
    assert_eq!(set.read_words(gpu, A).unwrap(), [1]);
    assert_eq!(set.read_words(gpu, B).unwrap(), [0]);
    let after = draw(gpu, &base, &set, &sources);
    let mut diff = [0; 2];
    for (i, (a, b)) in before
        .as_chunks::<4>()
        .0
        .iter()
        .zip(after.as_chunks::<4>().0)
        .enumerate()
    {
        if a != b {
            diff[i % 256 / 128] += 1;
        }
    }
    assert!(diff[0] > 0);
    assert_eq!(diff[1], 0);
    // A cropped selection remains selected but contributes no highlight.
    {
        use pensieve_editor::{
            CropKeep, CropVolume, Modifier, ModifierEvaluator, ModifierId, ModifierNode,
            ModifierScope, Transform,
        };
        let points = sources[0].input().points;
        let mut stack = ModifierEvaluator::new(points);
        let crop = CropVolume::sphere(Transform::default(), 0.5, CropKeep::KeepInside).unwrap();
        stack
            .add(ModifierNode::new(ModifierId(153), Modifier::Crop(crop)))
            .unwrap();
        let cropped = [
            run.pick_instance(lease, &frame, A)
                .unwrap()
                .with_evaluated(stack.evaluate(points).unwrap().into())
                .unwrap(),
            run.pick_instance(lease, &frame, B).unwrap(),
        ];
        let hidden = draw(gpu, &base, &set, &cropped);
        for (i, rgba) in hidden.as_chunks::<4>().0.iter().enumerate() {
            if i % 256 < 128 {
                assert_eq!(rgba[3], 0);
            } else {
                assert_eq!(rgba, &after.as_chunks::<4>().0[i]);
            }
        }
        assert_eq!(set.read_words(gpu, A).unwrap(), [1]);
        assert_eq!(draw(gpu, &base, &set, &sources), after);

        // Hide keeps the selection bit published while suppressing the same
        // point from the highlight pass.
        let mut hide_stack = ModifierEvaluator::new(points);
        hide_stack
            .add(ModifierNode::new(ModifierId(154), Modifier::Hide))
            .unwrap();
        hide_stack
            .set_scope(ModifierId(154), ModifierScope::All)
            .unwrap();
        let hidden = [
            run.pick_instance(lease, &frame, A)
                .unwrap()
                .with_evaluated(hide_stack.evaluate(points).unwrap().into())
                .unwrap(),
            run.pick_instance(lease, &frame, B).unwrap(),
        ];
        let hidden_highlight = draw(gpu, &base, &set, &hidden);
        for (i, rgba) in hidden_highlight.as_chunks::<4>().0.iter().enumerate() {
            if i % 256 < 128 {
                assert_eq!(rgba[3], 0);
            } else {
                assert_eq!(rgba, &after.as_chunks::<4>().0[i]);
            }
        }
        assert_eq!(set.read_words(gpu, A).unwrap(), [1]);
    }
    // Drive Clear through the same egui panel that accepted the real pick.
    let ctx = egui::Context::default();
    let mut show = |events| {
        ctx.run_ui(
            egui::RawInput {
                events,
                ..Default::default()
            },
            |ui| panel.show(ui, gpu, &mut set, &sources[0]).unwrap(),
        )
    };
    let mut output = show(vec![]);
    output.textures_delta.clear();
    let pos = output
        .shapes
        .iter()
        .find_map(|s| match &s.shape {
            egui::Shape::Text(t) if t.galley.text() == "Clear" => {
                Some(t.visual_bounding_rect().center())
            }
            _ => None,
        })
        .unwrap();
    let button = |pressed| egui::Event::PointerButton {
        pos,
        pressed,
        button: egui::PointerButton::Primary,
        modifiers: Default::default(),
    };
    show(vec![
        egui::Event::PointerMoved(pos),
        button(true),
        button(false),
    ])
    .textures_delta
    .clear();
    assert_eq!(set.total_count(), 0);
    assert_eq!(before, draw(gpu, &base, &set, &sources));
    eprintln!("pixels=32768 A={} B={} restored=0", diff[0], diff[1]);
}

fn refine(run: &mut Run) {
    run.request_training().unwrap();
    let work = run.dispatch_boundary().unwrap();
    run.prepare_step(&work, |_, points, state| {
        let parameters = points.parameters().clone();
        let version = Version {
            asset: ASSET.0,
            topology: 0,
            data: 1,
        };
        let before = Model {
            version,
            parameters: parameters.clone(),
            ids: vec![1, 2, 3],
            last_issued: 3,
        };
        // Prune 2, split 3 and move its first child into the old selected slot of 2.
        let next = model(4);
        let order = [1, 2, 0, 3];
        let after = Model {
            version: Version {
                data: 5,
                topology: 3,
                ..version
            },
            parameters: next.gather(&order).unwrap(),
            ids: vec![3, 4, 1, 5],
            last_issued: 5,
        };
        let refinement = Refinement::capture(
            before,
            Operation {
                kept: &[0, 2],
                parents: &[2, 2],
                parameters: &next,
                order: &order,
            },
            after,
        )
        .unwrap();
        Ok(Optimized {
            parameters,
            rows: state.rows.clone(),
            refinement: Some(Box::new(move || Ok(refinement))),
        })
    })
    .unwrap();
    run.finish_step(&work).unwrap();
}

type Failure = Box<dyn std::error::Error + Send + Sync>;
fn unchanged(
    gpu: &Gpu,
    set: &mut SelectionSet,
    label: &str,
    try_edit: impl FnOnce(&mut SelectionSet) -> Result<(), Failure>,
) {
    let snapshot = |s: &SelectionSet| {
        let (frame, ids) = s.published(A).unwrap();
        (
            frame.clone(),
            ids.clone(),
            s.total_count(),
            s.read_words(gpu, A).unwrap(),
        )
    };
    let before = snapshot(set);
    let ledger = gpu.ledger().snapshot();
    let error = try_edit(set).unwrap_err();
    let after = gpu.ledger().snapshot();
    assert_eq!(
        (after.active, after.reserved),
        (ledger.active, ledger.reserved)
    );
    let expected_creates = match label {
        "budget-batch" => 7,
        "budget" => 2,
        _ => 0,
    };
    assert_eq!(after.create_calls - ledger.create_calls, expected_creates);
    assert_eq!(before, snapshot(set));
    eprintln!(
        "rejected={label} bytes_unchanged={} count={} error={error}",
        before.3.len() * 4,
        before.2
    );
}

fn negatives(gpu: &Gpu, viewer: &BrushViewer) {
    let mut run = start(ASSET, 3);
    let (lease, frame) = lock(&mut run);
    let a = run.pick_instance(lease, &frame, A).unwrap();
    let mut set = SelectionSet::default();
    set.sync(gpu, &a).unwrap();
    let old = point(&a, 1);
    set.apply(gpu, &a, Replace, &[old, point(&a, 2)]).unwrap();
    assert_eq!(set.read_words(gpu, A).unwrap(), [6]);
    for (label, change) in [
        (
            "data",
            (|p: &mut PointRef| p.version.data += 1) as fn(&mut PointRef),
        ),
        ("topology", |p| p.version.topology += 1),
        ("asset", |p| p.version.asset.0 += 1),
        ("unknown", |p| p.id = StablePointId(99)),
    ] {
        let mut invalid = old;
        change(&mut invalid);
        unchanged(gpu, &mut set, label, |s| {
            s.apply(gpu, &a, Union, &[point(&a, 0), invalid])
        });
    }
    for asset in [AssetId(142), ASSET] {
        let mut other = start(asset, 3);
        let (l, f) = lock(&mut other);
        let wrong = other.pick_instance(l, &f, A).unwrap();
        let label = if asset == ASSET {
            "foreign-session"
        } else {
            "foreign-asset"
        };
        unchanged(gpu, &mut set, label, |s| s.sync(gpu, &wrong));
        unchanged(gpu, &mut set, "foreign-clear", |s| s.clear(gpu, &wrong));
        unchanged(gpu, &mut set, "foreign-apply", |s| {
            s.apply(gpu, &wrong, Replace, &[])
        });
    }
    let mut invalid = frame.clone();
    invalid.snapshot.id_digest[0] ^= 1;
    unchanged(gpu, &mut set, "snapshot", |s| {
        s.sync(gpu, &run.pick_instance(lease, &invalid, A)?)
    });
    unchanged(gpu, &mut set, "instance", |s| {
        s.clear(gpu, &run.pick_instance(lease, &frame, B)?)
    });
    unchanged(gpu, &mut set, "budget", |s| {
        // Allow allocation of the operand and candidate, fail on count storage.
        let ledger = gpu.ledger();
        let _guard = ledger
            .reserve(ledger.budget().bytes() - ledger.snapshot().active - 16)
            .unwrap();
        s.clear(gpu, &a)
    });
    let q = PickQuery::new(camera(), [64, 64], [1, 1], 4).unwrap();
    let panel = SelectionPanel::default();
    let submit = || pick(viewer, gpu, q, std::slice::from_ref(&a)).unwrap();
    let switched = submit();
    let expired = submit();
    let advanced = submit();
    unchanged(gpu, &mut set, "pick-instance", |s| {
        panel.accept(gpu, s, &[run.pick_instance(lease, &frame, B)?], q, switched)
    });
    let newer = run.preview().unwrap();
    unchanged(gpu, &mut set, "superseded", |s| {
        s.sync(gpu, &run.pick_instance(lease, &frame, A)?)
    });
    unchanged(gpu, &mut set, "new-preview", |s| {
        s.clear(gpu, &run.pick_instance(lease, &newer, A)?)
    });
    run.release(lease).unwrap();
    unchanged(gpu, &mut set, "expired-sync", |s| {
        s.sync(gpu, &run.pick_instance(lease, &newer, A)?)
    });
    unchanged(gpu, &mut set, "expired-clear", |s| {
        s.clear(gpu, &run.pick_instance(lease, &newer, A)?)
    });
    unchanged(gpu, &mut set, "expired-apply", |s| {
        s.apply(gpu, &run.pick_instance(lease, &newer, A)?, Subtract, &[old])
    });
    let (next, latest) = lock(&mut run);
    assert_eq!(latest.snapshot, frame.snapshot);
    let locked = run.pick_instance(next, &latest, A).unwrap();
    unchanged(gpu, &mut set, "lease-generation", |s| s.clear(gpu, &locked));
    unchanged(gpu, &mut set, "revoked", |s| {
        s.sync(gpu, &run.pick_instance(lease, &latest, A)?)
    });
    set.sync(gpu, &locked).unwrap();
    unchanged(gpu, &mut set, "expired-pick", |s| {
        panel.accept(gpu, s, &[locked], q, expired)
    });
    run.release(next).unwrap();
    refine(&mut run);
    let (current, preview) = lock(&mut run);
    let live = run.pick_instance(current, &preview, A).unwrap();
    assert_eq!(live.input().points.parameters().len(), 4);
    unchanged(gpu, &mut set, "advanced-apply", |s| {
        s.apply(gpu, &live, Replace, &[point(&live, 0)])
    });
    unchanged(gpu, &mut set, "advanced-clear", |s| s.clear(gpu, &live));
    unchanged(gpu, &mut set, "advanced-sync", |s| {
        s.sync(gpu, &run.pick_instance(current, &latest, A)?)
    });
    set.sync(gpu, &live).unwrap();
    assert_eq!(set.read_words(gpu, A).unwrap(), [1]);
    assert_eq!(
        set.selected(&live).unwrap(),
        &BTreeSet::from([StablePointId(3)])
    );
    assert_eq!(point(&live, 1).id, StablePointId(4));
    unchanged(gpu, &mut set, "advanced-pick", |s| {
        panel.accept(gpu, s, std::slice::from_ref(&live), q, advanced)
    });
    unchanged(gpu, &mut set, "old-ref", |s| {
        s.apply(gpu, &live, Union, &[old])
    });
    unchanged(gpu, &mut set, "retired", |s| {
        s.apply(
            gpu,
            &live,
            Intersect,
            &[PointRef {
                version: live.input().version,
                ..old
            }],
        )
    });
    eprintln!("refinement rows=[3,4,1,5] selected=[3] words=[1] retired=2 reused=4");
}

#[test]
fn headless_metal_selection_bitmap() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
    assert_eq!(
        gpu.handles().adapter().get_info().backend,
        wgpu::Backend::Metal
    );
    for n in [67, 131] {
        boundaries(&gpu, n);
    }
    let (viewer, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    pixels(&gpu, &viewer);
    negatives(&gpu, &viewer);
    gpu.handles().wait(None).unwrap();
    let ledger = gpu.ledger().snapshot();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    assert_eq!((host.active, host.reserved), (0, 0));
    eprintln!("host_active=0 host_reserved=0");
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
    eprintln!(
        "ledger active=0 reserved=0 peak_active={} creates={}",
        ledger.peak_active, ledger.create_calls
    );
}
