//! One Metal registration for the live editor, scene renderer and catalog.
#![cfg(target_os = "macos")]
use pensieve_application::{
    editing::{EditFrame, EditKind, EditLease, EditScheduler},
    viewer::{MergeTarget, Origin, Viewer},
};
use pensieve_brush::BrushViewer;
use pensieve_editor::*;
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{Gpu, Holders, Source};
use pensieve_scene::{
    AssetId, EditMasks, EvaluatedScene, InstanceState, LocalTransform, Mask, PointVersion,
    SceneNodeId, SourcePoint, StablePointId,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_viewport::{DoubleBuffer, picking::PickQuery};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, sync::Arc};

#[path = "../../pensieve-ui/tests/support/readback.rs"]
mod readback;

const SIZE: [u32; 2] = [240, 160];
const DEST: AssetId = AssetId(30);
type Session = EditScheduler<(), (), ()>;

fn camera() -> Camera {
    Camera {
        pose: Pose::new(Default::default(), Default::default()).unwrap(),
        clip: ClipPlanes::new(0.5, 10.).unwrap(),
        intrinsics: Intrinsics::from_colmap(SIZE.into(), "PINHOLE", &[160., 160., 120.5, 80.5])
            .unwrap(),
    }
}

fn publish(
    v: &mut Viewer,
    b: &BrushViewer,
    id: u64,
    n: usize,
    k: usize,
) -> (SceneNodeId, PointVersion) {
    let mut t = vec![];
    let mut sh = vec![];
    for row in 0..n {
        let i = row % 8;
        t.extend([
            0.14 * i as f32,
            0.08 * (i % 3) as f32,
            [3., 4., 2., 3.][i % 4],
            0.96,
            0.,
            0.,
            0.28,
            -1.7,
            -2.2,
            -2.4,
        ]);
        sh.extend(if k == 1 {
            [1.5, -0.8, -1.]
        } else {
            [-1., -0.8, 1.5]
        });
        for _ in 1..k {
            sh.extend([0.13, -0.04, 0.08]);
        }
    }
    let p = PackedGaussians::from_parts(n, k, t, sh, vec![1.2; n]).unwrap();
    let mut masks = EditMasks::new(n).unwrap();
    if n == 8 {
        masks.set(Mask::Visibility, 7, false).unwrap();
    }
    let mut upload = b.assets(v.gpu()).begin(AssetId(id), n, k, n).unwrap();
    upload.write(&p, || {}).unwrap();
    let version = upload.finish_with_masks(masks).unwrap().publish().unwrap();
    v.import(version, "source".into()).unwrap();
    (v.selected().unwrap(), version)
}

struct Edit {
    run: Session,
    lease: EditLease,
    frame: EditFrame,
    history: EditCommandHistory,
    scene: Arc<EvaluatedScene>,
    expected: MergeTarget,
}

impl Edit {
    fn new(v: &Viewer, id: SceneNodeId, changes: Vec<ModifierNode>) -> Self {
        let expected = v.merge_target(id).unwrap();
        let version = v.target(id).unwrap().expected;
        let mut run = Session::published(v.resolve(version).unwrap()).unwrap();
        let req = run.request_edit(EditKind::Select).unwrap();
        run.confirm_pause(req).unwrap();
        let lease = run.acquire(req).unwrap();
        let frame = run.preview().unwrap();
        let target = EditCommandTarget {
            document_id: 166,
            asset: version.asset,
            instance: id,
        };
        let mut history = EditCommandHistory::bind(&run, lease, &frame, v.gpu(), target).unwrap();
        for node in changes {
            history
                .execute_modifier(
                    &run,
                    lease,
                    &frame,
                    v.gpu(),
                    ModifierAdjustment::Add {
                        target,
                        node,
                        merge_key: None,
                    },
                )
                .unwrap();
        }
        let scene = Arc::new(
            history
                .state()
                .modifiers
                .clone()
                .evaluate(run.points().unwrap())
                .unwrap(),
        );
        Self {
            run,
            lease,
            frame,
            history,
            scene,
            expected,
        }
    }
    fn input(&self) -> MergeInput<'_> {
        self.history
            .merge_input(
                &self.run,
                self.lease,
                &self.frame,
                self.expected,
                self.scene.clone(),
            )
            .unwrap()
    }
}

fn digest(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn state(v: &Viewer) -> String {
    digest(format!(
        "{:?} {:?} {:?}",
        v.project(),
        v.selected(),
        v.preview()
    ))
}
fn balance(v: &Viewer) -> [u64; 4] {
    let g = v.gpu();
    g.handles().wait(None).unwrap();
    let h = g.asset_store().cpu_ledger().snapshot();
    let d = g.ledger().snapshot();
    [h.active, h.reserved, d.active, d.reserved]
}
fn allocations(v: &Viewer) -> [u64; 2] {
    [
        v.gpu().asset_store().source_allocations(),
        BrushViewer::source_allocations(),
    ]
}
fn audit(v: &Viewer, ver: PointVersion) -> String {
    let host = v.resolve(ver).unwrap();
    let p = host.points().parameters();
    let fields = [p.transforms(), p.sh(), p.opacity_logits()];
    let mut device = vec![];
    BrushViewer::inspect_parameters(v.gpu(), ver.asset, |label, offset, bytes| {
        let expected: Vec<_> = fields[device.len()]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(expected, bytes);
        device.push((label, offset, bytes.len(), digest(bytes)));
    })
    .unwrap();
    assert_eq!(device.len(), 3);
    let hash = digest(format!(
        "{:p} {:?} {device:?}",
        Arc::as_ptr(&host),
        fields.map(|f| f.as_ptr())
    ));
    println!(
        "AUDIT asset={} host={:p} planes={device:?} hash={hash} status={:?} allocations={:?}",
        ver.asset.0,
        Arc::as_ptr(&host),
        v.gpu().asset_status(ver.asset).unwrap(),
        allocations(v)
    );
    hash
}

fn frame(v: &Viewer, b: &BrushViewer, edits: &[Edit]) -> Vec<u8> {
    let mut request = v.viewport_request(SIZE).unwrap().with_camera(camera());
    assert!(request.instances().is_some());
    for edit in edits {
        request = request
            .with_instance_evaluated(edit.history.target().instance, edit.scene.clone())
            .unwrap();
    }
    let mut frames = DoubleBuffer::default();
    assert_eq!(
        b.render_selection(v.gpu(), &mut frames, 1, request.clone())
            .unwrap(),
        camera()
    );
    v.gpu().handles().wait(None).unwrap();
    let image = frames.take(Some(1)).unwrap();
    let rgba = readback::rgba(v.gpu(), &image);
    drop(image);
    frames.close();
    assert!(rgba.iter().filter(|p| p[3] > 0).count() > 1000);
    let hits = b
        .pick_scene(
            v.gpu(),
            &request,
            PickQuery::new(camera(), [120, 80], [1, 1], 24).unwrap(),
        )
        .unwrap();
    let ids = &hits.pixels[0];
    assert!(ids.len() >= 3);
    let sources = ids
        .iter()
        .map(|hit| {
            let id = hit.id;
            let host = v.gpu().asset_store().get(id.asset).unwrap();
            let key = match host.merge_map() {
                Some(map) => map.source(id.stable_id).unwrap(),
                None => SourcePoint {
                    instance: id.instance,
                    asset: id.asset,
                    stable: id.stable_id,
                },
            };
            (id.depth, key.instance, key.stable)
        })
        .collect::<Vec<_>>();
    assert!(sources.windows(2).all(|w| w[0] < w[1]));
    assert!(
        sources
            .windows(2)
            .any(|w| w[0].0 == w[1].0 && w[0].1 != w[1].1)
    );
    println!("CENTER hits={} ties ordered {sources:?}", ids.len());
    rgba.into_flattened()
}

fn compare(phase: &str, before: &[u8], after: &[u8], tolerance: u8) {
    assert_eq!(before.len(), after.len());
    let diff = before
        .as_chunks::<4>()
        .0
        .iter()
        .zip(after.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    let max = before
        .iter()
        .zip(after)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    println!(
        "FRAME {phase} pixels={} diff={diff} max={max} sha256={}",
        after.len() / 4,
        digest(after)
    );
    assert!(max <= tolerance);
    if tolerance == 0 {
        assert_eq!(diff, 0);
    }
}

fn fingerprint(v: &Viewer, h: &MergeHistory) -> String {
    let ledger = balance(v);
    let catalog: Vec<_> = v
        .versions()
        .iter()
        .map(|(&id, r)| {
            (
                r.version,
                &r.origin,
                r.parent_version,
                v.gpu().asset_status(id),
                v.gpu().asset_holders(id),
            )
        })
        .collect();
    digest(format!(
        "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
        (
            state(v),
            v.rows()
                .iter()
                .map(|row| (row.id, row.visible, row.effective))
                .collect::<Vec<_>>()
        ),
        catalog,
        h.digest(),
        h.cursor(),
        h.next_version(),
        h.storage(),
        ledger,
        allocations(v),
        v.gpu().asset_status(DEST)
    ))
}
fn reject(
    v: &mut Viewer,
    b: &BrushViewer,
    h: &mut MergeHistory,
    case: &str,
    inputs: &[MergeInput<'_>],
) {
    let before = fingerprint(v, h);
    let err = h.execute(v, b, DEST, inputs).unwrap_err();
    assert_eq!(before, fingerprint(v, h));
    println!(
        "REJECT {case} reason={err} before=after={before} cursor={}",
        h.cursor()
    );
}

fn negatives(v: &mut Viewer, b: &BrushViewer, h: &mut MergeHistory, edits: &[Edit]) {
    let a = &edits[0];
    let c = &edits[1];
    let id = a.history.target().instance;
    reject(v, b, h, "none", &[]);
    reject(v, b, h, "one", &[a.input()]);
    reject(v, b, h, "duplicate", &[a.input(), a.input()]);
    let dead = v
        .instantiate(v.target(id).unwrap().expected, SceneNodeId(1))
        .unwrap();
    let deleted = Edit::new(v, dead, vec![]);
    v.remove(dead).unwrap();
    reject(v, b, h, "deleted", &[a.input(), deleted.input()]);
    let mut unknown = a.input();
    unknown.locked = a
        .run
        .pick_instance(a.lease, &a.frame, SceneNodeId(900))
        .unwrap();
    reject(v, b, h, "unknown", &[unknown, c.input()]);
    let empty: Vec<_> = edits
        .iter()
        .map(|e| {
            Edit::new(
                v,
                e.history.target().instance,
                vec![ModifierNode::new(ModifierId(1), Modifier::Hide)],
            )
        })
        .collect();
    reject(
        v,
        b,
        h,
        "filtered",
        &empty.iter().map(Edit::input).collect::<Vec<_>>(),
    );
    let before = fingerprint(v, h);
    let bad = |lease, f| {
        a.history
            .merge_input(&a.run, lease, f, a.expected, a.scene.clone())
            .is_err()
    };
    assert!(bad(c.lease, &a.frame));
    let mut altered = a.frame.clone();
    altered.snapshot.point_version.data += 1;
    assert!(bad(a.lease, &altered));
    assert_eq!(before, fingerprint(v, h));
    println!("REJECT wrong-lease snapshot before=after={before}");
    let mut stale = a.input();
    stale.stack = &empty[0].history.state().modifiers;
    reject(v, b, h, "stale-stack", &[stale, c.input()]);
    let old = *v.project().unwrap().instance(id).unwrap();
    v.set_position(v.target(id).unwrap(), [3., 2., 1.]).unwrap();
    reject(v, b, h, "stale-transform", &[a.input(), c.input()]);
    v.set_instance(v.target(id).unwrap(), old).unwrap();
    let parent = v.project().unwrap().nodes()[&id].parent.unwrap();
    v.set_node_visible(parent, false).unwrap();
    reject(v, b, h, "hidden-group", &[a.input(), c.input()]);
    v.set_node_visible(parent, true).unwrap();
    let ledger = v.gpu().asset_store().cpu_ledger().clone();
    let held = ledger
        .reserve(ledger.budget().bytes() - ledger.snapshot().active)
        .unwrap();
    reject(v, b, h, "host-budget", &[a.input(), c.input()]);
    drop(held);
    let busy = v.share_gpu();
    reject(v, b, h, "busy", &[a.input(), c.input()]);
    drop(busy);
}

fn check_map(v: &Viewer, ver: PointVersion, sources: &[SceneNodeId], n: usize) -> String {
    let host = v.resolve(ver).unwrap();
    let map = host.merge_map().unwrap();
    let count = n * sources.len();
    assert_eq!(map.count(), count);
    let mut unique = BTreeSet::new();
    for (row, &id) in host.points().history()[0].ids().iter().enumerate() {
        let src = map.source(id).unwrap();
        assert_eq!(src.instance, sources[row / n]);
        assert_eq!(src.stable, StablePointId((row % n + 1) as u64));
        assert_eq!(map.merged(src), Some(id));
        assert!(unique.insert(id) && id.0 > u32::MAX as u64);
    }
    assert_eq!(unique.len(), count);
    assert!(map.source(StablePointId(1)).is_none());
    assert!(
        map.merged(SourcePoint {
            instance: sources[0],
            asset: DEST,
            stable: StablePointId(1)
        })
        .is_none()
    );
    let hash = digest(format!("{map:?}"));
    println!(
        "MAP asset={} nodes={} unique={} forward={count} reverse={count} hash={hash}",
        ver.asset.0,
        sources.len(),
        unique.len()
    );
    hash
}

fn scene(v: &mut Viewer, b: &BrushViewer) {
    let (a, va) = publish(v, b, 10, 8, 1);
    v.add_group().unwrap();
    let outer = v.selected().unwrap();
    v.add_group().unwrap();
    let inner = v.selected().unwrap();
    v.reparent(a, inner).unwrap();
    let sibling = v.instantiate(va, outer).unwrap();
    let (c, vc) = publish(v, b, 20, 8, 4);
    let d = v.instantiate(va, inner).unwrap();
    v.select(c).unwrap();
    for (id, x, s, tint, opacity) in [
        (a, -0.08, 1.1, [255; 3], 255),
        (c, 0., -1.2, [240, 185, 255], 201),
        (d, 0.15, 0.7, [255; 3], 240),
        (sibling, 0.04, 1., [120, 255, 190], 220),
    ] {
        v.set_instance(
            v.target(id).unwrap(),
            InstanceState {
                local: LocalTransform::from_trs([x, 0., 0.], [0., 0., 0.3, 0.95], [s, 0.8, 1.])
                    .unwrap(),
                tint,
                opacity,
                visible: true,
            },
        )
        .unwrap();
    }
    let ids = [a, c, d];
    let edits = ids.map(|node| {
        let mut hide = ModifierNode::new(ModifierId(4), Modifier::Hide);
        hide.scope = ModifierScope::ids([StablePointId(7)]);
        Edit::new(
            v,
            node,
            vec![
                ModifierNode::new(
                    ModifierId(1),
                    Modifier::translate([0., if node == a { 0.04 } else { -0.04 }, 0.]).unwrap(),
                ),
                ModifierNode::new(
                    ModifierId(2),
                    Modifier::ColorCorrection(
                        ColorCorrection::new([0.8, 1., 0.9], 0., 1., 1.).unwrap(),
                    ),
                ),
                ModifierNode::new(
                    ModifierId(3),
                    Modifier::OpacityAdjustment(OpacityAdjustment::new(0.9, 0.).unwrap()),
                ),
                hide,
            ],
        )
    });
    let mut h = MergeHistory::new(v);
    negatives(v, b, &mut h, &edits);
    let original = v.project().unwrap().clone();
    let prior = state(v);
    let src = [va, vc].map(|ver| audit(v, ver));
    let initial_sets = allocations(v);
    let before = frame(v, b, &edits);
    compare("before", &before, &before, 0);
    let ver = h
        .execute(
            v,
            b,
            DEST,
            &edits.iter().rev().map(Edit::input).collect::<Vec<_>>(),
        )
        .unwrap();
    assert_eq!(h.cursor(), 1);
    assert!(matches!(&v.versions()[&DEST].origin, Origin::Merge{sources} if sources==&[va,vc]));
    let merged = v.selected().unwrap();
    let now = v.project().unwrap();
    assert_eq!(now.nodes().len(), original.nodes().len() - 2);
    for (&id, node) in original.nodes() {
        if ids.contains(&id) {
            assert!(!now.nodes().contains_key(&id));
        } else {
            assert_eq!(&now.nodes()[&id], node);
        }
    }
    assert_eq!(now.instance(sibling), original.instance(sibling));
    assert_eq!(v.gpu().asset_status(va.asset).unwrap().references, 1);
    assert_eq!(now.instance(merged).unwrap(), &InstanceState::default());
    let map_hash = check_map(v, ver, &ids, 6);
    {
        let host = v.resolve(ver).unwrap();
        let map = host.merge_map().unwrap();
        for e in &edits {
            let target = e.history.target();
            for i in 1..=8 {
                assert_eq!(
                    map.merged(SourcePoint {
                        instance: target.instance,
                        asset: target.asset,
                        stable: StablePointId(i)
                    })
                    .is_some(),
                    i <= 6
                );
            }
        }
    }
    let result = state(v);
    let after = frame(v, b, &[]);
    compare("merge", &before, &after, 1);
    assert_eq!([va, vc].map(|ver| audit(v, ver)), src);
    let resident = audit(v, ver);
    let sets = allocations(v);
    assert_eq!(sets, [initial_sets[0] + 1, initial_sets[1] + 3]);
    let live = balance(v);
    println!("STATE before={prior} after={result} node={merged:?} version={ver:?} live={live:?}");
    for round in 1..=3 {
        if round == 1 {
            v.set_node_visible(outer, false).unwrap();
            let saved = fingerprint(v, &h);
            assert!(h.undo(v).is_err());
            assert_eq!(saved, fingerprint(v, &h));
            println!(
                "REJECT divergent-undo before=after={saved} cursor={}",
                h.cursor()
            );
            v.set_node_visible(outer, true).unwrap();
        }
        assert!(h.undo(v).unwrap());
        assert_eq!(state(v), prior);
        assert_eq!(v.project().unwrap(), &original);
        assert_eq!(v.gpu().asset_status(va.asset).unwrap().references, 3);
        for node in [a, d, sibling] {
            assert_eq!(audit(v, v.target(node).unwrap().expected), src[0]);
        }
        assert_eq!(audit(v, vc), src[1]);
        compare(&format!("undo{round}"), &before, &frame(v, b, &edits), 0);
        if round == 1 {
            reject(
                v,
                b,
                &mut h,
                "duplicate-destination",
                &[edits[0].input(), edits[1].input()],
            );
            let saved = fingerprint(v, &h);
            let stale = [edits[0].input(), edits[1].input()];
            let err = h.execute(v, b, AssetId(31), &stale).unwrap_err();
            assert!(err.to_string().contains("stale"));
            assert!(v.gpu().asset_status(AssetId(31)).is_err());
            assert_eq!(saved, fingerprint(v, &h));
            println!(
                "REJECT stale-after-undo reason={err} before=after={saved} cursor={}",
                h.cursor()
            );
            let id = ids[0];
            let old = *v.project().unwrap().instance(id).unwrap();
            v.set_position(v.target(id).unwrap(), [5., 0., 0.]).unwrap();
            let saved = fingerprint(v, &h);
            assert!(h.redo(v).is_err());
            assert_eq!(saved, fingerprint(v, &h));
            println!(
                "REJECT divergent-redo before=after={saved} history={:x?}",
                h.digest()
            );
            v.set_instance(v.target(id).unwrap(), old).unwrap();
        }
        assert!(h.redo(v).unwrap());
        assert_eq!(state(v), result);
        assert_eq!(v.target(merged).unwrap().expected, ver);
        assert_eq!(check_map(v, ver, &ids, 6), map_hash);
        assert_eq!(audit(v, ver), resident);
        compare(&format!("redo{round}"), &after, &frame(v, b, &[]), 0);
        assert_eq!(allocations(v), sets);
        assert_eq!(balance(v), live);
    }
    drop(edits);
    drop(h);
    v.remove(merged).unwrap();
    v.remove(sibling).unwrap();
    v.collect().unwrap();
    assert_eq!(balance(v), [0; 4]);
}

fn only(v: &mut Viewer, ver: PointVersion, phase: &str) {
    let gpu = v.gpu();
    assert_eq!(gpu.asset_status(ver.asset).unwrap().references, 0);
    let holders = gpu.asset_holders(ver.asset).unwrap();
    assert_eq!(
        holders,
        Holders {
            snapshots: 0,
            histories: 1,
            lineages: 0
        }
    );
    assert_eq!(Arc::strong_count(&v.resolve(ver).unwrap()), 2);
    assert_eq!(v.collect().unwrap(), 0);
    println!(
        "GC {phase} asset={} scene_refs=0 {holders:?} gc=0",
        ver.asset.0
    );
}

fn scale(v: &mut Viewer, b: &BrushViewer, base: u64, n: usize, nodes: usize) -> MergeStorage {
    let (a, va) = publish(v, b, base, n, 1);
    let (c, vc) = publish(v, b, base + 1, n, 1);
    let mut ids = vec![a, c];
    for _ in 2..nodes {
        ids.push(v.instantiate(va, SceneNodeId(2)).unwrap());
    }
    let single = base == 100;
    let reference = single.then(|| frame(v, b, &[]));
    let prior = state(v);
    let original = [va, vc].map(|ver| audit(v, ver));
    let mut h = MergeHistory::new(v);
    let merge = |v: &mut Viewer, h: &mut MergeHistory, dest| {
        let edits = ids
            .iter()
            .map(|&id| Edit::new(v, id, vec![]))
            .collect::<Vec<_>>();
        h.execute(
            v,
            b,
            AssetId(dest),
            &edits.iter().map(Edit::input).collect::<Vec<_>>(),
        )
        .unwrap()
    };
    let empty = h.storage().bytes();
    let ver = merge(v, &mut h, base + 2);
    let merged = state(v);
    let storage = h.storage();
    assert_eq!(h.records().len(), 1);
    assert_eq!(h.records()[0].payload_bytes, storage.nested);
    println!(
        "BYTES nodes={nodes} points={} nested={} entries={} command={} label={} record={} spare={} increment={} map={} parameters={}",
        n * nodes,
        storage.nested,
        storage.entries,
        storage.commands,
        storage.labels,
        storage.bytes() - storage.spare,
        storage.spare,
        storage.bytes() - empty,
        v.resolve(ver).unwrap().merge_map().unwrap().storage_bytes(),
        v.gpu().asset_status(ver.asset).unwrap().bytes
    );
    let hash = check_map(v, ver, &ids, n);
    let resident = audit(v, ver);
    if let Some(reference) = &reference {
        compare("solo-merge", reference, &frame(v, b, &[]), 0);
    }
    let end = v.resolve(ver).unwrap().points().last_issued();
    for source in [va, vc] {
        only(v, source, "undo-only");
    }
    assert!(h.undo(v).unwrap());
    assert_eq!(prior, state(v));
    assert_eq!([va, vc].map(|s| audit(v, s)), original);
    if let Some(reference) = &reference {
        compare("solo-undo", reference, &frame(v, b, &[]), 0);
    }
    only(v, ver, "redo-only");
    let sets = allocations(v);
    assert!(h.redo(v).unwrap());
    assert_eq!(state(v), merged);
    if let Some(reference) = &reference {
        compare("solo-redo", reference, &frame(v, b, &[]), 0);
    }
    assert_eq!(resident, audit(v, ver));
    assert_eq!(hash, check_map(v, ver, &ids, n));
    assert_eq!(allocations(v), sets);
    assert!(h.undo(v).unwrap());
    let replacement = merge(v, &mut h, base + 3);
    assert!(!h.redo(v).unwrap());
    assert_eq!(v.gpu().asset_holders(ver.asset).unwrap().total(), 0);
    assert_eq!(v.collect().unwrap(), 1);
    assert!(v.resolve(ver).is_err());
    assert!(v.resolve(replacement).unwrap().points().history()[0].ids()[0].0 > end);
    drop(h);
    assert_eq!(v.collect().unwrap(), 2);
    v.remove(v.selected().unwrap()).unwrap();
    assert_eq!(v.collect().unwrap(), 0);
    assert_eq!(balance(v), [0; 4]);
    println!("RECLAIM pruned=1 released=2 final={:?}", balance(v));
    storage
}

#[test]
fn merge_models_undo_metal() {
    let adapter = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(adapter.open()).unwrap()).unwrap();
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    println!("DEVICE {} {:?}", info.name, info.backend);
    let (b, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let mut v = Viewer::new(gpu);
    scene(&mut v, &b);
    let small = scale(&mut v, &b, 100, 4, 3);
    assert_eq!(small, scale(&mut v, &b, 110, 16384, 3));
    let wide = scale(&mut v, &b, 120, 4, 6);
    assert!(wide.bytes() > small.bytes());
    drop(b);
    assert_eq!(balance(&v), [0; 4]);
    println!("FINAL host_active=0 host_reserved=0 gpu_active=0 gpu_reserved=0");
}
