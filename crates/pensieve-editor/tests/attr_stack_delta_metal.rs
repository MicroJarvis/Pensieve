//! #161. One Metal registration, real editor entry, real Brush render/readback.
#![cfg(target_os = "macos")]

use ModifierAdjustment as Edit;
use pensieve_application::{
    TrainingConfig,
    editing::{EditFrame, EditKind, EditLease, EditScheduler},
};
use pensieve_brush::BrushViewer;
use pensieve_editor::*;
use pensieve_engine::{
    PackedGaussians,
    editing::{TrainingRow, TrainingRows},
};
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::{AssetId, AssetPoints, SceneNodeId, StablePointId};

type Run = EditScheduler<(), (), ()>;
const TARGET: EditCommandTarget = EditCommandTarget {
    document_id: 161,
    asset: AssetId(161),
    instance: SceneNodeId(1),
};

fn model(n: usize) -> PackedGaussians {
    let mut transforms = Vec::with_capacity(n * 10);
    let mut sh = vec![0.; n * 48];
    for i in 0..n {
        transforms.extend([
            (i % 4) as f32 - 1.5,
            ((i / 4) % 2) as f32 - 0.5,
            2.,
            1.,
            0.,
            0.,
            0.,
            -3.,
            -3.,
            -3.,
        ]);
        if i % 2 == 0 || n == 8 {
            sh[i * 48..i * 48 + 3].copy_from_slice(&[0.05 + i as f32 * 1e-7, -0.35, 0.22]);
            sh[i * 48 + 47] = 0.15;
        }
    }
    PackedGaussians::from_parts(n, 16, transforms, sh, vec![0.75; n]).unwrap()
}

fn run_with(points: AssetPoints) -> Run {
    let n = points.parameters().len();
    Run::start(
        TrainingConfig {
            max_steps: 10,
            ..Default::default()
        },
        points,
        TrainingRows {
            optimizer_generation: 0,
            statistics_generation: 0,
            rows: vec![TrainingRow::default(); n],
        },
    )
    .unwrap()
}

fn lock(run: &mut Run) -> (EditLease, EditFrame) {
    let request = run
        .request_edit(if run.is_published().unwrap() {
            EditKind::Select
        } else {
            EditKind::Delete
        })
        .unwrap();
    run.confirm_pause(request).unwrap();
    (run.acquire(request).unwrap(), run.preview().unwrap())
}

fn color(bias: f32) -> Modifier {
    Modifier::ColorCorrection(ColorCorrection {
        bias,
        ..Default::default()
    })
}
fn opacity(scale: f32) -> Modifier {
    Modifier::OpacityAdjustment(OpacityAdjustment::new(scale, 0.).unwrap())
}
fn ids(values: &[u64]) -> ModifierScope {
    ModifierScope::ids(values.iter().copied().map(StablePointId))
}
fn add(id: u64, modifier: Modifier, scope: ModifierScope) -> Edit {
    Edit::Add {
        target: TARGET,
        node: ModifierNode {
            id: ModifierId(id),
            modifier,
            scope,
            enabled: true,
        },
        merge_key: None,
    }
}
fn update(id: u64, value: Modifier, merge_key: Option<u64>) -> Edit {
    Edit::Update {
        target: TARGET,
        modifier: ModifierId(id),
        value,
        merge_key,
    }
}
fn scope(id: u64, scope: ModifierScope, merge_key: Option<u64>) -> Edit {
    Edit::SetScope {
        target: TARGET,
        modifier: ModifierId(id),
        scope,
        merge_key,
    }
}
fn reorder(id: u64, index: usize) -> Edit {
    Edit::Reorder {
        target: TARGET,
        modifier: ModifierId(id),
        index,
        merge_key: None,
    }
}
fn enabled(id: u64, enabled: bool) -> Edit {
    Edit::SetEnabled {
        target: TARGET,
        modifier: ModifierId(id),
        enabled,
        merge_key: Some(42),
    }
}
fn stack(enabled: bool) -> Edit {
    Edit::SetStackEnabled {
        target: TARGET,
        enabled,
        merge_key: Some(42),
    }
}
fn sort() -> Edit {
    Edit::SortDefault {
        target: TARGET,
        merge_key: None,
    }
}

fn audit(h: &EditCommandHistory) {
    let records = h.records();
    assert_eq!(records.len(), h.deltas().len());
    assert_eq!(records.len(), h.command_deltas().count());
    for ((record, delta), command) in records.iter().zip(h.deltas()).zip(h.command_deltas()) {
        assert_eq!(delta, command);
        assert_eq!(delta.to_bytes(), command.to_bytes());
        assert_eq!(record.payload_bytes, delta.to_bytes().len());
    }
    assert_eq!(
        h.delta_bytes(),
        records.iter().map(|r| r.payload_bytes).sum::<usize>()
    );
    assert_eq!(h.valid_versions()[h.cursor()], h.current_version());
}

fn million(gpu: &Gpu, brush: &BrushViewer) {
    const N: usize = 1_000_000;
    let store = brush.assets(gpu);
    let raw = model(N);
    let mut upload = store.begin(TARGET.asset, N, 16, N).unwrap();
    upload.write(&raw, || {}).unwrap();
    upload.finish().unwrap().publish().unwrap();
    let mut run = Run::published(store.get(TARGET.asset).unwrap()).unwrap();
    let (lease, frame) = lock(&mut run);
    let mut h = EditCommandHistory::bind(&run, lease, &frame, gpu, TARGET).unwrap();
    let bytes = [raw.transforms(), raw.sh(), raw.opacity_logits()].map(size_of_val);
    assert_eq!(bytes, [40_000_000, 192_000_000, 4_000_000]);
    assert_eq!(raw.sh_count(), 16);
    let source = h.state().modifiers.source_identity();
    let words = h.selection().read_words(gpu, TARGET.instance).unwrap();
    assert_eq!(size_of_val(words.as_slice()), 125000);
    eprintln!(
        "million n={N} f32 fields={bytes:?} total={} selection_device_readback={} storage_empty={:?}",
        bytes.iter().sum::<usize>(),
        words.len() * 4,
        h.storage()
    );
    let check_source = || {
        let host = run.points().unwrap().parameters();
        for (a, b) in [
            (host.transforms(), raw.transforms()),
            (host.sh(), raw.sh()),
            (host.opacity_logits(), raw.opacity_logits()),
        ] {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()) && a.len() == b.len());
        }
        BrushViewer::check_parameters(gpu, TARGET.asset).unwrap();
    };
    check_source();
    let contrast = Modifier::ColorCorrection(ColorCorrection {
        contrast: 0.5,
        ..Default::default()
    });
    for (case, edit) in [
        ("color-add", add(0, color(0.), ModifierScope::All)),
        ("color-param", update(0, color(0.1), None)),
        ("color-reset", update(0, color(0.), None)),
        ("bitmap", update(0, contrast, None)),
        ("color-localize", scope(0, ids(&[1]), None)),
        ("color-local", update(0, color(0.2), None)),
        ("color-scope", scope(0, ids(&[1, 3]), None)),
        ("opacity-add", add(1, opacity(1.), ModifierScope::All)),
        ("opacity-param", update(1, opacity(0.5), None)),
        ("opacity-localize", scope(1, ids(&[1]), None)),
        ("opacity-local", update(1, opacity(0.), None)),
        ("opacity-scope", scope(1, ids(&[1, 3]), None)),
        (
            "third",
            add(
                2,
                Modifier::ColorCorrection(ColorCorrection {
                    gain: [0.5; 3],
                    ..Default::default()
                }),
                ids(&[1]),
            ),
        ),
        ("swap", reorder(1, 0)),
        ("reorder", reorder(2, 0)),
        ("sort", sort()),
        ("node", enabled(0, false)),
        ("stack", stack(false)),
    ] {
        let old = h.storage();
        h.execute_modifier(&run, lease, &frame, gpu, edit).unwrap();
        audit(&h);
        let d = h.deltas().last().unwrap();
        let changes = d.attributes();
        let one = ChangedIds::Sparse(vec![StablePointId(1)]);
        let three = ChangedIds::Sparse(vec![StablePointId(3)]);
        match case {
            "bitmap" => {
                let hit = &changes.unwrap().color;
                let ChangedIds::Bitmap { first, bits } = hit else {
                    panic!("missing bitmap")
                };
                assert_eq!(*first, StablePointId(1));
                assert_eq!(bits.len(), 125000);
                assert!(bits.iter().all(|b| *b == 0x55));
                let mut encoded = Vec::new();
                hit.encode(&mut encoded);
                assert_eq!(encoded.len(), 125017);
                eprintln!(
                    "bitmap changed=500000 net={} capacity={} header=17 encoded={}",
                    bits.len(),
                    bits.capacity(),
                    encoded.len()
                );
            }
            "color-param" => assert_eq!(changes.unwrap().color, ChangedIds::All),
            "opacity-localize" => assert_eq!(
                changes.unwrap().opacity,
                ChangedIds::AllExcept(vec![StablePointId(1)])
            ),
            "opacity-param" => assert_eq!(changes.unwrap().opacity, ChangedIds::All),
            "color-local" => assert_eq!(changes.unwrap().color, one),
            "opacity-local" => assert_eq!(changes.unwrap().opacity, one),
            "color-scope" => assert_eq!(changes.unwrap().color, three),
            "opacity-scope" => assert_eq!(changes.unwrap().opacity, three),
            "node" | "stack" | "swap" | "reorder" | "sort" => {
                assert!(d.before.is_none() && d.after.is_none() && changes.is_none())
            }
            _ => {}
        }
        if matches!(case, "swap" | "reorder" | "sort") {
            assert!(h.state().modifiers.stack_enabled());
            let order = h
                .state()
                .modifiers
                .nodes()
                .iter()
                .map(|n| n.id.0)
                .collect::<Vec<_>>();
            assert_eq!(
                order,
                match case {
                    "swap" => [1, 0, 2],
                    "reorder" => [2, 1, 0],
                    _ => [2, 0, 1],
                }
            );
        }
        assert_eq!(h.state().modifiers.source_identity(), source);
        let b = h.storage();
        let delta = b.capacity_bytes() - old.capacity_bytes();
        let tree = b.trees_estimate - old.trees_estimate;
        assert!(delta + tree < 300_000 && b.capacity_bytes() + b.trees_estimate < 1_000_000);
        eprintln!(
            "size case={case} wire={} fixed={} dynamic={} tree={} history_increment={delta} tree_increment={tree} capacity={} total_tree={} storage={b:?}",
            d.encoded_len(),
            size_of_val(d),
            d.retained_breakdown().dynamic_bytes,
            d.retained_breakdown().scope_bytes,
            b.capacity_bytes(),
            b.trees_estimate
        );
    }
    check_source();
    eprintln!("million host_slices=3 device_read_one=3 diff=0");
    run.release(lease).unwrap();
}

#[test]
fn attr_stack_delta_metal() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    eprintln!("Metal device={}", info.name);
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    boundaries(&gpu);
    faults(&gpu);
    permutations(&gpu);
    for test in [versions, million] {
        test(&gpu, &brush);
        gpu.release_asset(TARGET.asset).unwrap();
        gpu.handles().wait(None).unwrap();
        assert!(gpu.asset_store().get(TARGET.asset).is_none());
        let host = gpu.asset_store().cpu_ledger().snapshot();
        let device = gpu.ledger().snapshot();
        let ledger = [host.active, host.reserved, device.active, device.reserved];
        assert_eq!(ledger, [0; 4]);
        eprintln!("release host_gpu={ledger:?}");
    }
}

use pensieve_scene::{
    EvaluatedScene,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_viewport::ModelRequest;
use std::{collections::BTreeMap, sync::Arc};

fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}

type Attributes = BTreeMap<StablePointId, (Vec<u32>, u32, bool)>;
fn attributes(scene: &EvaluatedScene) -> Attributes {
    scene
        .ids()
        .iter()
        .enumerate()
        .map(|(row, &id)| {
            let p = scene.parameters().point(row).unwrap();
            (
                id,
                (
                    p.sh.iter().flatten().map(|x| x.to_bits()).collect(),
                    p.opacity_logit.to_bits(),
                    scene.is_visible(row),
                ),
            )
        })
        .collect()
}
#[derive(PartialEq)]
struct Version {
    nodes: Vec<ModifierNode>,
    enabled: bool,
    revision: u64,
    cpu: Vec<u8>,
    local: Attributes,
    rgb: Vec<u8>,
    hashes: [u64; 2],
}

fn render(
    gpu: &Gpu,
    brush: &BrushViewer,
    points: &AssetPoints,
    state: &EditCommandState,
) -> Version {
    let m = &state.modifiers;
    let scene = m.clone().evaluate(points).unwrap();
    let camera = Camera {
        pose: Pose::from_colmap([1., 0., 0., 0.], [0.; 3].into()).unwrap(),
        clip: ClipPlanes::new(0.1, 10.).unwrap(),
        intrinsics: Intrinsics::from_colmap(
            [256, 192].into(),
            "PINHOLE",
            &[128., 128., 128.5, 96.5],
        )
        .unwrap(),
    };
    let cpu = scene.parameter_bytes();
    let local = attributes(&scene);
    let request = ModelRequest::from_camera(TARGET.asset, camera)
        .with_evaluated(Arc::new(scene))
        .unwrap();
    let rgb = brush.export_rgb(gpu, request).unwrap();
    assert_eq!(rgb.len(), 256 * 192 * 3);
    let hashes = [hash(&cpu), hash(&rgb)];
    BrushViewer::check_parameters(gpu, TARGET.asset).unwrap();
    Version {
        nodes: m.nodes().to_vec(),
        enabled: m.stack_enabled(),
        revision: m.stack_version(),
        cpu,
        local,
        rgb,
        hashes,
    }
}

// This oracle mutates plain nodes without touching history or the evaluator.
fn expected(edit: &Edit, nodes: &mut Vec<ModifierNode>, on: &mut bool) {
    let index = |id: &ModifierId| nodes.iter().position(|n| n.id == *id).unwrap();
    match edit {
        Edit::Add { node, .. } => nodes.push(node.clone()),
        Edit::Remove { modifier, .. } => {
            nodes.remove(index(modifier));
        }
        Edit::Update {
            modifier, value, ..
        } => {
            let i = index(modifier);
            nodes[i].modifier = value.clone();
        }
        Edit::SetScope {
            modifier, scope, ..
        } => {
            let i = index(modifier);
            nodes[i].scope = scope.clone();
        }
        Edit::SetEnabled {
            modifier, enabled, ..
        } => {
            let i = index(modifier);
            nodes[i].enabled = *enabled;
        }
        Edit::SetStackEnabled { enabled, .. } => *on = *enabled,
        Edit::Reorder {
            modifier,
            index: to,
            ..
        } => {
            let node = nodes.remove(index(modifier));
            nodes.insert(*to, node);
        }
        Edit::SortDefault { .. } => nodes.sort_by_key(|node| match node.modifier {
            Modifier::Crop(_) => 1,
            Modifier::Hide | Modifier::LogicalDelete => 2,
            Modifier::NoiseRemoval(_) => 3,
            Modifier::ColorCorrection(_) => 4,
            Modifier::OpacityAdjustment(_) => 5,
            _ => 0,
        }),
    }
}

fn check_changes(h: &EditCommandHistory, points: &AssetPoints, old: &Version, new: &Version) {
    let d = h.deltas().last().unwrap();
    if let Some(changes) = d.attributes() {
        let mut hits = 0;
        for (&id, (sh, logit, _)) in &old.local {
            assert_eq!(changes.color.contains(id), *sh != new.local[&id].0);
            assert_eq!(changes.opacity.contains(id), *logit != new.local[&id].1);
            hits += usize::from(*sh != new.local[&id].0 || *logit != new.local[&id].1);
        }
        let mut seen = 0;
        d.visit_original_attributes(h.state(), points, |id, sh, logit| {
            seen += 1;
            if let Some(sh) = sh {
                assert_eq!(
                    old.local[&id].0,
                    sh.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
            if let Some(logit) = logit {
                assert_eq!(old.local[&id].1, logit.to_bits());
            }
        })
        .unwrap();
        assert_eq!(seen, hits);
    }
}

fn versions(gpu: &Gpu, brush: &BrushViewer) {
    let store = brush.assets(gpu);
    let raw = model(8);
    let mut upload = store.begin(TARGET.asset, 8, 16, 8).unwrap();
    upload.write(&raw, || {}).unwrap();
    upload.finish().unwrap().publish().unwrap();
    let mut run = Run::published(store.get(TARGET.asset).unwrap()).unwrap();
    let (lease, frame) = lock(&mut run);
    let points = run.points().unwrap();
    let mut h = EditCommandHistory::bind(&run, lease, &frame, gpu, TARGET).unwrap();
    let peer_target = EditCommandTarget {
        instance: SceneNodeId(2),
        ..TARGET
    };
    let mut peer = EditCommandHistory::bind(&run, lease, &frame, gpu, peer_target).unwrap();
    let mut peer_edit = add(0, color(-0.22), ids(&[5]));
    if let Edit::Add { target, .. } = &mut peer_edit {
        *target = peer_target;
    }
    peer.execute_modifier(&run, lease, &frame, gpu, peer_edit)
        .unwrap();
    let capture = |state: &EditCommandState| {
        let actual = render(gpu, brush, points, state);
        let source = points.parameters();
        for (a, b) in [
            (source.transforms(), raw.transforms()),
            (source.sh(), raw.sh()),
            (source.opacity_logits(), raw.opacity_logits()),
        ] {
            assert!(
                a.iter()
                    .map(|x| x.to_bits())
                    .eq(b.iter().map(|x| x.to_bits()))
            );
        }
        actual
    };
    let other = capture(peer.state());
    let mut baseline = vec![capture(h.state())];
    assert_ne!(other.hashes, baseline[0].hashes);
    let mut nodes = Vec::new();
    let mut on = true;
    let gain = Modifier::ColorCorrection(ColorCorrection {
        gain: [0.45, 0.7, 0.55],
        ..Default::default()
    });
    let offset = Modifier::OpacityAdjustment(OpacityAdjustment::new(1., 0.25).unwrap());
    let visibility = ModifierScope::Mask(ModifierMask::Visibility);
    let all = ModifierScope::All;
    let mut edits = vec![
        add(0, color(0.12), ids(&[1, 3])),
        update(0, color(0.24), Some(1)),
        update(0, color(0.18), Some(1)),
        scope(0, ids(&[1, 3, 5]), Some(2)),
        scope(0, all.clone(), Some(2)),
        scope(0, ids(&[1, 3]), Some(2)),
        scope(0, ids(&[1, 3, 6]), Some(2)),
        add(1, gain, all.clone()),
        reorder(1, 0),
        add(2, opacity(0.65), ids(&[1, 4])),
        update(2, opacity(0.), Some(4)),
        update(2, opacity(0.45), Some(4)),
        scope(2, all.clone(), Some(5)),
        scope(2, ids(&[1, 2, 4]), Some(5)),
        add(3, offset, all.clone()),
        reorder(3, 0),
        enabled(0, false),
        stack(false),
        enabled(0, true),
        stack(true),
        scope(0, visibility, None),
        add(4, Modifier::Hide, ids(&[8])),
        add(
            6,
            Modifier::Crop(
                CropVolume::sphere(
                    Transform {
                        translation: [-1.5, -0.5, 2.],
                        ..Default::default()
                    },
                    0.08,
                    CropKeep::KeepOutside,
                )
                .unwrap(),
            ),
            all.clone(),
        ),
        add(
            5,
            Modifier::Translate {
                offset: [0.15, 0., 0.],
            },
            all.clone(),
        ),
        add(7, Modifier::noise_removal(0.15, 0.).unwrap(), all),
        sort(),
        Edit::Remove {
            target: TARGET,
            modifier: ModifierId(0),
            merge_key: None,
        },
    ];
    for (index, edit) in edits.drain(..).enumerate() {
        expected(&edit, &mut nodes, &mut on);
        let v = h.execute_modifier(&run, lease, &frame, gpu, edit).unwrap();
        audit(&h);
        let now = capture(h.state());
        assert_eq!(now.nodes, nodes);
        assert_eq!(now.enabled, on);
        assert_eq!(now.revision, v);
        if index == 0 {
            for (id, (sh, _, _)) in &now.local {
                let x = f32::from_bits(baseline[0].local[id].0[0]);
                let bias = if [1, 3].contains(&id.0) { 0.12 } else { 0. };
                assert!((f32::from_bits(sh[0]) - x - bias / 0.2820948).abs() < 1e-6);
            }
        }
        if index == 9 {
            let x = f32::from_bits(now.local[&StablePointId(1)].1);
            let p = 1. / (1. + (-x).exp());
            assert!((p - 0.65 / (1. + (-0.75_f32).exp())).abs() < 1e-6);
            assert_eq!(now.local[&StablePointId(2)].1, 0.75_f32.to_bits());
        }
        let prev = baseline.last().unwrap();
        let changed = prev
            .rgb
            .iter()
            .zip(&now.rgb)
            .filter(|(a, b)| a != b)
            .count();
        if [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 25, 26,
        ]
        .contains(&index)
        {
            assert!(changed > 0, "missing appearance change {index}");
        }
        if index == 17 || index == 18 {
            assert!(now.rgb == baseline[0].rgb);
        }
        if index == 25 {
            assert_eq!(
                nodes.iter().map(|n| n.id.0).collect::<Vec<_>>(),
                [5, 6, 4, 7, 1, 0, 3, 2]
            );
        }
        eprintln!(
            "forward v={v} cursor={} hash={:016x}/{:016x} rgb_diff={changed} order={:?}",
            h.cursor(),
            now.hashes[0],
            now.hashes[1],
            nodes.iter().map(|n| n.id.0).collect::<Vec<_>>()
        );
        baseline.truncate(h.cursor());
        check_changes(&h, points, baseline.last().unwrap(), &now);
        baseline.push(now);
        assert!(capture(peer.state()) == other);
    }
    let sweep = |h: &mut EditCommandHistory, baseline: &[Version]| {
        let versions = h.valid_versions();
        let check = |h: &EditCommandHistory, state: &EditCommandState, i: usize| {
            audit(h);
            let actual = capture(state);
            assert_eq!(actual.hashes, baseline[i].hashes);
            assert!(actual == baseline[i], "mismatch at {}", versions[i]);
        };
        let top = versions.len() - 1;
        assert_eq!(top + 1, baseline.len());
        for _ in 0..2 {
            for i in (0..top).rev() {
                assert!(h.undo(&run, lease, &frame, gpu, TARGET).unwrap());
                assert_eq!(h.current_version(), versions[i]);
                check(h, h.state(), i);
            }
            for (i, &v) in versions.iter().enumerate().skip(1) {
                assert!(h.redo(&run, lease, &frame, gpu, TARGET).unwrap());
                assert_eq!(h.current_version(), v);
                check(h, h.state(), i);
            }
        }
        for i in [0, top - 1, 2, top, 1, top / 2, 0, top] {
            h.seek(&run, lease, &frame, gpu, TARGET, versions[i])
                .unwrap();
            assert_eq!(h.current_version(), versions[i]);
            check(h, h.state(), i);
        }
        let mut offline = h.state().clone();
        for (i, d) in h.deltas().iter().enumerate().rev() {
            replay_spatial_delta(&mut offline, d, false).unwrap();
            check(h, &offline, i);
        }
        for (i, d) in h.deltas().iter().enumerate() {
            replay_spatial_delta(&mut offline, d, true).unwrap();
            check(h, &offline, i + 1);
        }
        assert!(capture(peer.state()) == other);
        eprintln!(
            "sweep versions={versions:?} undo_redo=2 seeks=8 replay=both checks={} cpu_rgb_hash_diff=0 peer_diff=0 host_device_diff=0",
            6 * top + 8
        );
    };
    sweep(&mut h, &baseline);
    for count in [1, 5] {
        let split = h.cursor() - count;
        let dead = h.valid_versions()[split + 1..].to_vec();
        if count == 1 {
            h.undo(&run, lease, &frame, gpu, TARGET).unwrap();
        } else {
            h.seek(&run, lease, &frame, gpu, TARGET, h.valid_versions()[split])
                .unwrap();
        }
        assert!(capture(h.state()) == baseline[split]);
        let v = h
            .execute_modifier(
                &run,
                lease,
                &frame,
                gpu,
                update(1, color(0.04 * count as f32), None),
            )
            .unwrap();
        assert_eq!(h.redo_len(), 0);
        for stale in dead {
            assert!(stale < v && h.seek(&run, lease, &frame, gpu, TARGET, stale).is_err());
        }
        baseline.truncate(split + 1);
        let now = capture(h.state());
        assert!(now.rgb != baseline[split].rgb);
        check_changes(&h, points, &baseline[split], &now);
        eprintln!(
            "branch pruned={count} v={v} hash={:016x}/{:016x}",
            now.hashes[0], now.hashes[1]
        );
        baseline.push(now);
        sweep(&mut h, &baseline);
    }
    run.release(lease).unwrap();
}

fn permutations(gpu: &Gpu) {
    let orders = [[2, 0, 7, 4, 5, 3, 6, 1], [7, 6, 5, 4, 3, 2, 1, 0]];
    let edits = [
        add(0, color(0.21), ids(&[1])),
        add(1, opacity(0.), ids(&[3])),
        scope(0, ids(&[1, 7]), None),
        scope(1, ids(&[3, 5]), None),
        update(0, color(-0.1), None),
    ];
    let mut reference = Vec::new();
    let mut records = Vec::new();
    for (pass, order) in orders.into_iter().enumerate() {
        let mut points = AssetPoints::fresh(TARGET.asset, model(8)).unwrap();
        points.permute(points.version(), &order).unwrap();
        let mut run = run_with(points);
        let (lease, frame) = lock(&mut run);
        let points = run.points().unwrap();
        let mut h = EditCommandHistory::bind(&run, lease, &frame, gpu, TARGET).unwrap();
        let eval = |s: &EditCommandState| s.modifiers.clone().evaluate(points).unwrap();
        let initial = eval(h.state());
        let mut offline = h.state().clone();
        let mut states = vec![attributes(&initial)];
        for e in &edits {
            h.execute_modifier(&run, lease, &frame, gpu, e.clone())
                .unwrap();
            let now = eval(h.state());
            states.push(attributes(&now));
            for (id, stale, channel) in [(1, 0, 0), (3, 2, 1)] {
                if states.len() == channel + 2 {
                    let row = now.ids().iter().position(|x| x.0 == id).unwrap();
                    assert_ne!(row, stale);
                    let value = |s: &EvaluatedScene, r| {
                        let p = s.parameters().point(r).unwrap();
                        if channel == 0 {
                            p.sh[0][0].to_bits()
                        } else {
                            p.opacity_logit.to_bits()
                        }
                    };
                    assert_ne!(value(&now, row), value(&initial, row));
                    assert_eq!(value(&now, stale), value(&initial, stale));
                    let mut wrong = states[0].clone();
                    let actual = StablePointId(id);
                    let mistaken = now.ids()[stale];
                    wrong.insert(mistaken, states.last().unwrap()[&actual].clone());
                    assert_ne!(wrong, *states.last().unwrap());
                    eprintln!(
                        "permutation pass={pass} id={id} row={row} stale={stale} wrong_row_detected=true"
                    );
                }
            }
        }
        audit(&h);
        if pass == 0 {
            records = h.deltas().to_vec();
            reference = states;
        } else {
            assert_eq!(states, reference);
            assert_eq!(h.deltas(), records);
        }
        for (i, delta) in records.iter().enumerate() {
            replay_spatial_delta(&mut offline, delta, true).unwrap();
            assert_eq!(attributes(&eval(&offline)), reference[i + 1]);
        }
        for (i, d) in records.iter().enumerate().rev() {
            replay_spatial_delta(&mut offline, d, false).unwrap();
            h.undo(&run, lease, &frame, gpu, TARGET).unwrap();
            for state in [&offline, h.state()] {
                assert_eq!(attributes(&eval(state)), reference[i]);
            }
        }
        for want in &reference[1..] {
            assert!(h.redo(&run, lease, &frame, gpu, TARGET).unwrap());
            assert_eq!(attributes(&eval(h.state())), *want);
        }
        run.release(lease).unwrap();
        let old = checkpoint(&h, gpu);
        assert!(h.undo(&run, lease, &frame, gpu, TARGET).is_err());
        assert_eq!(old, checkpoint(&h, gpu));
    }
}

fn checkpoint(h: &EditCommandHistory, gpu: &Gpu) -> String {
    audit(h);
    let s = h.state();
    format!(
        "{:?}",
        (
            (
                s.modifiers.nodes(),
                s.modifiers.stack_enabled(),
                s.modifiers.stack_version(),
                s.modifiers.source_identity(),
                &s.selected,
                s.application_mode
            ),
            (
                h.records(),
                h.valid_versions(),
                h.current_version(),
                h.next_version(),
                h.generation(),
                h.transaction_group(),
                h.cursor(),
                h.redo_len()
            ),
            h.deltas()
                .iter()
                .map(SpatialDelta::to_bytes)
                .collect::<Vec<_>>(),
            h.storage(),
            h.selection().read_words(gpu, TARGET.instance).unwrap(),
        )
    )
}

fn reject(
    h: &mut EditCommandHistory,
    gpu: &Gpu,
    run: &Run,
    lease: EditLease,
    frame: &EditFrame,
    target: EditCommandTarget,
    label: &str,
) {
    let old = checkpoint(h, gpu);
    let calls = gpu.ledger().snapshot().create_calls;
    assert!(
        h.execute_modifier(
            run,
            lease,
            frame,
            gpu,
            Edit::SetStackEnabled {
                target,
                enabled: false,
                merge_key: None
            }
        )
        .is_err()
    );
    assert!(h.undo(run, lease, frame, gpu, target).is_err());
    assert!(h.redo(run, lease, frame, gpu, target).is_err());
    assert!(h.seek(run, lease, frame, gpu, target, 0).is_err());
    assert!(h.begin_transaction(run, lease, frame, target, 1).is_err());
    assert!(h.end_transaction(run, lease, frame, target).is_err());
    assert_eq!(calls, gpu.ledger().snapshot().create_calls);
    assert_eq!(old, checkpoint(h, gpu));
    eprintln!("binding={label} operations=6 delta_creates=0 unchanged=true");
}

fn faults(gpu: &Gpu) {
    let mut p = model(8);
    p.sh_mut()[0] = f32::MAX;
    let mut run = run_with(AssetPoints::fresh(TARGET.asset, p).unwrap());
    let (lease, frame) = lock(&mut run);
    let mut h = EditCommandHistory::bind(&run, lease, &frame, gpu, TARGET).unwrap();
    let change = |h: &mut EditCommandHistory, e| h.execute_modifier(&run, lease, &frame, gpu, e);
    let gain = |g| {
        Modifier::ColorCorrection(ColorCorrection {
            gain: [g; 3],
            ..Default::default()
        })
    };
    let key = Some(7);
    let eval_failure = |h: &mut EditCommandHistory, e| {
        let before = checkpoint(h, gpu);
        let calls = gpu.ledger().snapshot().create_calls;
        assert!(matches!(
            change(h, e),
            Err(EditCommandError::Modifier(ModifierError::EvaluationFailed))
        ));
        assert_eq!(calls, gpu.ledger().snapshot().create_calls);
        assert_eq!(before, checkpoint(h, gpu));
    };
    eval_failure(&mut h, add(0, gain(8.), ids(&[1])));
    change(&mut h, add(0, color(0.), ids(&[1]))).unwrap();
    h.begin_transaction(&run, lease, &frame, TARGET, 42)
        .unwrap();
    change(&mut h, update(0, gain(0.5), key)).unwrap();
    eval_failure(&mut h, update(0, gain(8.), key));
    change(&mut h, update(0, gain(0.25), key)).unwrap();
    assert_eq!(h.valid_versions(), [0, 1, 3]);
    h.end_transaction(&run, lease, &frame, TARGET).unwrap();
    eprintln!("evaluation add+merge rejected delta_creates=0 unchanged=true retry=true");
    for action in ["execute", "merge", "undo", "redo", "back", "forward"] {
        let perform = |h: &mut EditCommandHistory| match action {
            "execute" => change(h, update(0, gain(0.5), key)).map(|_| ()),
            "merge" => change(h, update(0, gain(0.125), key)).map(|_| ()),
            "undo" => h
                .undo(&run, lease, &frame, gpu, TARGET)
                .map(|ok| assert!(ok)),
            "redo" => h
                .redo(&run, lease, &frame, gpu, TARGET)
                .map(|ok| assert!(ok)),
            "back" => h.seek(&run, lease, &frame, gpu, TARGET, 0),
            _ => h.seek(&run, lease, &frame, gpu, TARGET, 5),
        };
        let before = checkpoint(&h, gpu);
        let ledger = gpu.ledger();
        let usage = ledger.snapshot();
        let guard = ledger
            .reserve(ledger.budget().bytes() - usage.active - usage.reserved)
            .unwrap();
        assert!(matches!(
            perform(&mut h),
            Err(EditCommandError::Selection(_))
        ));
        drop(guard);
        assert_eq!(before, checkpoint(&h, gpu));
        perform(&mut h).unwrap();
        assert_ne!(before, checkpoint(&h, gpu));
        eprintln!(
            "fault={action} unchanged=true retry=true version={}",
            h.current_version()
        );
    }
    assert_eq!(h.valid_versions(), [0, 1, 3, 5]);
    for (target, label) in [
        (
            EditCommandTarget {
                document_id: 162,
                ..TARGET
            },
            "document",
        ),
        (
            EditCommandTarget {
                asset: AssetId(7),
                ..TARGET
            },
            "asset",
        ),
        (
            EditCommandTarget {
                instance: SceneNodeId(2),
                ..TARGET
            },
            "instance",
        ),
    ] {
        reject(&mut h, gpu, &run, lease, &frame, target, label);
    }
    let mut other = run_with(AssetPoints::fresh(TARGET.asset, model(8)).unwrap());
    let (foreign, f) = lock(&mut other);
    reject(&mut h, gpu, &other, foreign, &f, TARGET, "session");
    other.release(foreign).unwrap();
    let refreshed = run.preview().unwrap();
    reject(&mut h, gpu, &run, lease, &frame, TARGET, "stale-frame");
    run.release(lease).unwrap();
    reject(&mut h, gpu, &run, lease, &refreshed, TARGET, "released");
    run.request_training().unwrap();
    let work = run.dispatch_boundary().unwrap();
    run.prepare_step(&work, |_, _, rows| {
        Ok(pensieve_engine::editing::Optimized {
            parameters: model(8),
            rows: rows.rows.clone(),
            refinement: None,
        })
    })
    .unwrap();
    run.finish_step(&work).unwrap();
    let (next, new_frame) = lock(&mut run);
    assert_ne!(
        new_frame.snapshot.point_version.data,
        frame.snapshot.point_version.data
    );
    assert_eq!(
        new_frame.snapshot.point_version.topology,
        frame.snapshot.point_version.topology
    );
    reject(&mut h, gpu, &run, next, &new_frame, TARGET, "data");
    let mut h = EditCommandHistory::bind(&run, next, &new_frame, gpu, TARGET).unwrap();
    h.execute_modifier(&run, next, &new_frame, gpu, add(0, opacity(0.2), ids(&[1])))
        .unwrap();
    let points = run.points().unwrap();
    let deleted = points.point_at(points.version(), 0).unwrap();
    run.commit(
        next,
        &new_frame,
        &[deleted],
        &pensieve_core::Cancellation::default(),
    )
    .unwrap();
    run.release(next).unwrap();
    let (new, last) = lock(&mut run);
    assert_ne!(
        new_frame.snapshot.point_version.topology,
        last.snapshot.point_version.topology
    );
    reject(&mut h, gpu, &run, new, &last, TARGET, "topology");
    run.release(new).unwrap();
}

// Use identical interaction keys across unrelated commands. Explicit groups
// also permit keyless coalescing, but never erase the operation or node.
fn boundaries(gpu: &Gpu) {
    let mut run = run_with(AssetPoints::fresh(TARGET.asset, model(8)).unwrap());
    let (lease, frame) = lock(&mut run);
    let mut h = EditCommandHistory::bind(&run, lease, &frame, gpu, TARGET).unwrap();
    let key = Some(42);
    let change = |h: &mut EditCommandHistory, e| {
        h.execute_modifier(&run, lease, &frame, gpu, e).unwrap();
        audit(h);
    };
    change(&mut h, add(0, color(0.1), ids(&[1, 3])));
    change(&mut h, add(1, opacity(0.4), ids(&[1, 2])));
    for (i, edit) in [
        update(0, color(0.2), key),
        update(1, opacity(0.5), key),
        update(1, color(0.15), key),
        update(1, color(0.2), key),
        scope(1, ids(&[3]), key),
        enabled(0, false),
        stack(false),
        enabled(0, true),
        stack(true),
    ]
    .into_iter()
    .enumerate()
    {
        change(&mut h, edit);
        assert_eq!(h.cursor(), 3 + i);
    }
    let base = h.cursor();
    for edit in [
        scope(0, ModifierScope::All, key),
        scope(0, ids(&[1, 3, 4]), key),
        scope(0, ModifierScope::Mask(ModifierMask::Visibility), key),
        scope(0, ids(&[1, 3]), key),
    ] {
        change(&mut h, edit);
    }
    assert_eq!(h.cursor(), base + 1);
    let d = h.deltas().last().unwrap();
    let ScopeDelta::Attributes { patch, changes } = &d.scope else {
        panic!()
    };
    assert_eq!(**patch, ScopeDelta::Same);
    assert_eq!(changes.color, ChangedIds::Sparse(vec![]));
    h.begin_transaction(&run, lease, &frame, TARGET, 9).unwrap();
    for index in [0, 1, 0] {
        change(
            &mut h,
            Edit::Reorder {
                target: TARGET,
                modifier: ModifierId(1),
                index,
                merge_key: None,
            },
        );
    }
    assert_eq!(h.cursor(), base + 2);
    let last = h.deltas().last().unwrap();
    assert_eq!((last.before_index, last.after_index), (Some(1), Some(0)));
    change(&mut h, update(1, color(0.7), None));
    change(&mut h, update(1, color(0.2), None));
    assert_eq!(h.cursor(), base + 3);
    let last = h.deltas().last().unwrap();
    assert_eq!(last.before, last.after);
    assert_eq!(last.attributes().unwrap().color, ChangedIds::Sparse(vec![]));
    h.end_transaction(&run, lease, &frame, TARGET).unwrap();
    change(&mut h, update(1, color(0.6), key));
    h.end_transaction(&run, lease, &frame, TARGET).unwrap();
    change(&mut h, update(1, color(0.1), key));
    assert_eq!(h.cursor(), base + 5);
    let tip = h.current_version();
    let mut offline = h.state().clone();
    let compare = |state: &EditCommandState, h: &EditCommandHistory| {
        let eval = |s: &EditCommandState| {
            attributes(&s.modifiers.clone().evaluate(run.points().unwrap()).unwrap())
        };
        assert_eq!(state.modifiers.nodes(), h.state().modifiers.nodes());
        assert_eq!(eval(state), eval(h.state()));
    };
    let deltas = h.deltas().to_vec();
    for d in deltas.iter().rev() {
        replay_spatial_delta(&mut offline, d, false).unwrap();
        h.undo(&run, lease, &frame, gpu, TARGET).unwrap();
        compare(&offline, &h);
    }
    assert!(h.state().modifiers.nodes().is_empty());
    for d in &deltas {
        replay_spatial_delta(&mut offline, d, true).unwrap();
        h.redo(&run, lease, &frame, gpu, TARGET).unwrap();
        compare(&offline, &h);
    }
    assert_eq!(tip, h.current_version());
    eprintln!(
        "boundaries versions={:?} mixed_scope_cancelled=true transactions=true",
        h.valid_versions()
    );
    run.release(lease).unwrap();
}
