//! One registration, real PLY publication, Brush readback and sealed retraining.
#![cfg(target_os = "macos")]
use pensieve_application::{
    editing::{EditFrame, EditKind, EditLease, EditScheduler},
    loading::Load,
    retrain::{Destination, RunStore},
    viewer::Viewer,
};
use pensieve_brush::{BrushPly, BrushViewer};
use pensieve_editor::{
    EditCommandHistory, EditCommandTarget, ModifierId, Transform, TransformAdjustment,
};
use pensieve_gpu::{AssetError, Gpu, Holders};
use pensieve_scene::{AssetId, InstanceState, NodeKind, PointVersion, SceneNodeId, TrainingRunId};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
pub use wgpu;
#[path = "../../../tests/tool_mode/mod.rs"]
mod fixture;

type Session = EditScheduler<(), (), ()>;

fn file(dir: &Path, folder: &str, red: f32) -> PathBuf {
    let folder = dir.join(folder);
    std::fs::create_dir(&folder).unwrap();
    let path = folder.join("tree.ply");
    let mut header = "ply\nformat binary_little_endian 1.0\nelement vertex 4\n".to_owned();
    for field in
        "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 opacity f_dc_0 f_dc_1 f_dc_2"
            .split_whitespace()
    {
        header.push_str(&format!("property float {field}\n"));
    }
    let mut bytes = (header + "end_header\n").into_bytes();
    for x in [-0.5, -0.2, 0.2, 0.5] {
        for v in [
            x,
            x * x,
            0.,
            1.,
            0.,
            0.,
            0.,
            -2.,
            -2.,
            -2.,
            red,
            red,
            0.,
            -red,
        ] {
            bytes.extend(v.to_le_bytes());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    path
}
fn load(v: &mut Viewer, b: &BrushViewer, id: u64, path: &Path) -> (SceneNodeId, PointVersion) {
    let version = Load::start(
        b.assets(v.gpu()),
        AssetId(id),
        path.into(),
        BrushPly,
        Duration::ZERO,
    )
    .unwrap()
    .wait()
    .unwrap();
    v.import(version, path.file_name().unwrap().to_str().unwrap().into())
        .unwrap();
    (v.selected().unwrap(), version)
}

#[derive(PartialEq, Eq, Debug)]
struct Source {
    host: usize,
    planes: [usize; 3],
    device: Vec<(u64, u64, usize, String)>,
}

fn audit(v: &Viewer, version: PointVersion, phase: &str) -> Source {
    let gpu = v.gpu();
    let h = v.resolve(version).unwrap();
    let p = h.points().parameters();
    let prior = h.points().history()[0].parameters();
    let fields = [p.transforms(), p.sh(), p.opacity_logits()];
    let planes = fields.map(|f| f.as_ptr() as usize);
    assert_eq!(
        planes,
        [prior.transforms(), prior.sh(), prior.opacity_logits()].map(|f| f.as_ptr() as usize)
    );
    let mut device = vec![];
    BrushViewer::inspect_parameters(gpu, version.asset, |label, offset, bytes| {
        let expected: Vec<_> = fields[device.len()]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(expected, bytes);
        device.push((
            label,
            offset,
            bytes.len(),
            format!("{:x}", Sha256::digest(bytes)),
        ));
    })
    .unwrap();
    assert_eq!(device.len(), 3);
    let source = Source {
        host: Arc::as_ptr(&h) as usize,
        planes,
        device,
    };
    let status = gpu.asset_status(version.asset).unwrap();
    assert_eq!(
        status.bytes,
        fields
            .iter()
            .map(|f| std::mem::size_of_val(*f) as u64)
            .sum::<u64>()
    );
    println!(
        "AUDIT phase={phase} version={version:?} {source:?} {status:?} holders={:?} host_sets={} gpu_slices={} active={:?}",
        gpu.asset_holders(version.asset).unwrap(),
        gpu.asset_store().source_allocations(),
        BrushViewer::source_allocations(),
        balance(gpu)
    );
    source
}
fn balance(gpu: &Gpu) -> [u64; 2] {
    gpu.handles().wait(None).unwrap();
    let h = gpu.asset_store().cpu_ledger().snapshot();
    let g = gpu.ledger().snapshot();
    assert_eq!([h.reserved, g.reserved], [0; 2]);
    [h.active, g.active]
}

fn held(v: &mut Viewer, ver: PointVersion, source: &Source, phase: &str, counts: [usize; 3]) {
    let id = ver.asset;
    let [snapshots, histories, lineages] = counts;
    assert_eq!(v.gpu().asset_status(id).unwrap().references, 0);
    assert_eq!(
        v.gpu().asset_holders(id).unwrap(),
        Holders {
            snapshots,
            histories,
            lineages
        }
    );
    assert!(matches!(v.gpu().release_asset(id),Err(AssetError::Referenced(a)) if a==id));
    assert_eq!(v.collect().unwrap(), 0);
    assert_eq!(&audit(v, ver, phase), source);
    assert_eq!(Arc::strong_count(&v.resolve(ver).unwrap()), 2 + snapshots);
}
fn released(v: &mut Viewer, ver: PointVersion) {
    let before = balance(v.gpu());
    assert_eq!(v.collect().unwrap(), 1);
    assert_eq!(v.collect().unwrap(), 0);
    let after = balance(v.gpu());
    assert!(before[0] > after[0] && before[1] > after[1]);
    assert!(v.resolve(ver).is_err());
    assert!(matches!(
        v.gpu().asset_status(ver.asset),
        Err(AssetError::Missing(_))
    ));
    println!("RECLAIM {ver:?} host_gpu={before:?}->{after:?} repeat=0");
}
fn lock(run: &mut Session) -> (EditLease, EditFrame) {
    let req = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(req).unwrap();
    (run.acquire(req).unwrap(), run.preview().unwrap())
}
fn history(
    gpu: &Gpu,
    run: &Session,
    l: EditLease,
    f: &EditFrame,
    node: SceneNodeId,
) -> EditCommandHistory {
    let target = EditCommandTarget {
        document_id: 164,
        asset: f.snapshot.point_version.asset,
        instance: node,
    };
    let mut h = EditCommandHistory::bind(run, l, f, gpu, target).unwrap();
    h.execute_transform(
        run,
        l,
        f,
        gpu,
        TransformAdjustment {
            target,
            modifier: ModifierId(1),
            transform: Transform {
                translation: [0.1, 0., 0.],
                ..Default::default()
            },
            selected: vec![],
            merge_key: None,
        },
    )
    .unwrap();
    assert_eq!(h.undo_len(), 1);
    h
}

fn instances(v: &mut Viewer, b: &BrushViewer) {
    let root = tempfile::tempdir().unwrap();
    let a = file(root.path(), "a", 1.);
    let other = file(root.path(), "b", -1.);
    let (node, ver) = load(v, b, 1, &a);
    let source = audit(v, ver, "one");
    let target = v.target(node).unwrap();
    let before = balance(v.gpu());
    let store = v.gpu().asset_store();
    let allocations = (
        store.source_allocations(),
        BrushViewer::source_allocations(),
    );
    assert_eq!(allocations, (1, 3));
    v.add_group().unwrap();
    let outer = v.selected().unwrap();
    v.add_group().unwrap();
    let inner = v.selected().unwrap();
    let mut peers = vec![];
    for i in 1..20 {
        let peer = v
            .instantiate(ver, if i % 2 == 0 { inner } else { outer })
            .unwrap();
        v.set_position(v.target(peer).unwrap(), [i as f32, 0., 0.])
            .unwrap();
        v.set_node_visible(peer, i % 3 != 0).unwrap();
        peers.push(peer);
    }
    v.reparent(node, inner).unwrap();
    v.set_transform(
        target,
        Transform {
            scale: [2., 1., 1.],
            ..Default::default()
        },
    )
    .unwrap();
    v.set_position(target, [0.3, 0., 0.]).unwrap();
    assert_eq!(
        v.project()
            .unwrap()
            .instance(node)
            .unwrap()
            .local
            .matrix()
            .x_axis
            .x,
        2.
    );
    v.set_node_visible(node, false).unwrap();
    for (i, &peer) in (1..).zip(&peers) {
        let scene = v.project().unwrap();
        let state = scene.instance(peer).unwrap();
        assert_eq!(state.local.matrix().w_axis.x, i as f32);
        assert_eq!(state.visible, i % 3 != 0);
        assert_eq!(
            scene.nodes()[&peer].parent,
            Some(if i % 2 == 0 { inner } else { outer })
        );
        assert_eq!(v.target(peer).unwrap().expected, ver);
        assert_eq!(Arc::as_ptr(&v.resolve(ver).unwrap()) as usize, source.host);
    }
    assert_eq!(v.gpu().asset_status(ver.asset).unwrap().references, 20);
    assert_eq!(source, audit(v, ver, "twenty"));
    assert_eq!(balance(v.gpu()), before);
    assert_eq!(
        allocations,
        (
            store.source_allocations(),
            BrushViewer::source_allocations()
        )
    );
    println!(
        "SHARED instances=1->20 allocations={allocations:?} active={before:?} state_bytes_each={} overrides=independent",
        size_of::<InstanceState>()
    );
    v.select(node).unwrap();
    v.set_node_visible(node, true).unwrap();
    let rgb = b
        .export_rgb(v.gpu(), v.request([128, 96]).unwrap())
        .unwrap();
    let (other_node, second) = load(v, b, 2, &other);
    let second_source = audit(v, second, "same-name");
    assert_ne!(source.device[1].3, second_source.device[1].3);
    assert_ne!(
        rgb,
        b.export_rgb(v.gpu(), v.request([128, 96]).unwrap())
            .unwrap()
    );
    assert_eq!(
        v.project().unwrap().assets()[&ver.asset],
        v.project().unwrap().assets()[&second.asset]
    );
    v.select(node).unwrap();
    assert_eq!(v.selected_asset().unwrap().version, ver);
    v.replace(target, second).unwrap();
    v.replace(v.target(node).unwrap(), ver).unwrap();
    assert!(v.replace(target, second).is_err());
    let target = v.target(node).unwrap();
    let foreign = pensieve_editor::ModifierEvaluator::new(v.resolve(second).unwrap().points());
    assert!(v.bake(b, target, AssetId(3), foreign).is_err());
    assert!(v.gpu().asset_status(AssetId(3)).is_err());
    let mut session = Session::published(v.resolve(ver).unwrap()).unwrap();
    let (l, f) = lock(&mut session);
    let mut h = history(v.gpu(), &session, l, &f, node);
    let saved = v.project().unwrap().clone();
    let busy = v.share_gpu();
    assert!(
        v.bake(b, target, AssetId(3), h.state().modifiers.clone())
            .is_err()
    );
    assert!(v.remove(node).is_err());
    drop(busy);
    assert!(v.remove(outer).is_err());
    assert!(v.reparent(outer, inner).is_err());
    assert!(v.set_position(target, [f32::NAN; 3]).is_err());
    assert!(v.instantiate(ver, node).is_err());
    let mut invalid = target;
    invalid.node = outer;
    assert!(v.replace(invalid, second).is_err());
    invalid.node = SceneNodeId(u64::MAX);
    assert!(v.replace(invalid, second).is_err());
    assert!(
        v.replace(target, PointVersion { data: 77, ..second })
            .is_err()
    );
    assert!(
        v.reimport(b, target, AssetId(3), root.path().join("missing"))
            .is_err()
    );
    assert!(
        v.bake(b, target, second.asset, h.state().modifiers.clone())
            .is_err()
    );
    assert_eq!(v.project().unwrap(), &saved);
    assert_eq!(v.versions().len(), 2);
    assert_eq!(v.selected(), Some(node));
    assert_eq!(
        rgb,
        b.export_rgb(v.gpu(), v.request([128, 96]).unwrap())
            .unwrap()
    );
    let baked = v
        .bake(b, target, AssetId(3), h.state().modifiers.clone())
        .unwrap();
    assert_ne!(source.device[0].3, audit(v, baked, "baked").device[0].3);
    assert!(v.replace(target, second).is_err());
    let current = v.target(node).unwrap();
    let newest = v.reimport(b, current, AssetId(4), other).unwrap();
    assert_eq!(
        audit(v, newest, "reimport").device[1].3,
        second_source.device[1].3
    );
    assert!(v.resolve(baked).is_err());
    assert_eq!(v.versions()[&newest.asset].parent_version, Some(baked));
    assert_eq!(v.versions()[&baked.asset].parent_version, Some(ver));
    assert_eq!(v.target(node).unwrap().expected, newest);
    for (&id, n) in saved.nodes() {
        let now = v.project().unwrap();
        if id != node {
            assert_eq!(n, &now.nodes()[&id])
        }
        assert_eq!(n.parent, now.nodes()[&id].parent);
        if matches!(n.kind, NodeKind::Instance(_)) {
            assert_eq!(now.instance(id), saved.instance(id))
        }
    }
    println!("CHAIN {newest:?} <- {baked:?} <- {ver:?} untouched_peers=19 baked_evicted=true");
    for id in peers {
        v.remove(id).unwrap();
    }
    held(v, ver, &source, "snapshot+history", [1, 1, 0]);
    assert!(h.undo(&session, l, &f, v.gpu(), h.target()).unwrap());
    session.release(l).unwrap();
    assert!(session.validate_result(l, &f).is_err());
    assert_eq!(h.redo_len(), 1);
    assert_eq!(v.gpu().asset_holders(ver.asset).unwrap().snapshots, 0);
    assert!(v.gpu().release_asset(ver.asset).is_err());
    let (l, f) = lock(&mut session);
    h.relock(&session, l, &f, v.gpu()).unwrap();
    assert!(h.redo(&session, l, &f, v.gpu(), h.target()).unwrap());
    assert!(h.undo(&session, l, &f, v.gpu(), h.target()).unwrap());
    session.release(l).unwrap();
    drop(session);
    held(v, ver, &source, "redo-only", [0, 1, 0]);
    drop(h);
    released(v, ver);

    let mut session = Session::published(v.resolve(second).unwrap()).unwrap();
    let (l, f) = lock(&mut session);
    let h = history(v.gpu(), &session, l, &f, other_node);
    session.release(l).unwrap();
    drop(session);
    v.replace(v.target(other_node).unwrap(), newest).unwrap();
    held(v, second, &second_source, "undo-only", [0, 1, 0]);
    drop(h);
    released(v, second);
    let last = audit(v, newest, "before-snapshot");
    let mut session = Session::published(v.resolve(newest).unwrap()).unwrap();
    let (l, f) = lock(&mut session);
    v.remove(node).unwrap();
    v.remove(other_node).unwrap();
    held(v, newest, &last, "snapshot-only", [1, 0, 0]);
    session.validate_result(l, &f).unwrap();
    session
        .pick_instance(l, &f, node)
        .unwrap()
        .validate_publication(v.gpu())
        .unwrap();
    session.release(l).unwrap();
    drop(session);
    released(v, newest);
    assert_eq!(balance(v.gpu()), [0; 2]);
}

fn lineage(v: &mut Viewer, b: &BrushViewer) {
    let dir = tempfile::tempdir().unwrap();
    fixture::seed(dir.path(), v.gpu(), b);
    let src = TrainingRunId(10);
    let branch = TrainingRunId(20);
    let id = AssetId(100);
    let ver = {
        let store = RunStore::open(dir.path(), v.gpu(), b).unwrap();
        let run = store.restore(src, 1).unwrap();
        let state = run.trainer().checkpoint().unwrap();
        let p = &state.model;
        let mut upload = b
            .assets(v.gpu())
            .begin(id, p.len(), p.sh_count(), p.len())
            .unwrap();
        upload.write(p, || {}).unwrap();
        upload.finish_at(1).unwrap().publish().unwrap()
    };
    v.import(ver, "step 1".into()).unwrap();
    let node = v.selected().unwrap();
    let source = audit(v, ver, "checkpoint");
    let lineage = {
        let store = RunStore::open(dir.path(), v.gpu(), b).unwrap();
        let run = store.restore(src, 1).unwrap();
        let mut edit = run.edit().unwrap();
        let (l, f) = edit.lock().unwrap();
        let history = history(v.gpu(), edit.scheduler(), l, &f, node);
        let dest = Destination {
            run: branch,
            asset: AssetId(200),
            schedule: run.record().schedule(),
        };
        let child = edit
            .branch(src, l, &f, &history, dest, &Default::default())
            .unwrap();
        assert_eq!(
            v.gpu().asset_holders(id).unwrap(),
            Holders {
                snapshots: 1,
                histories: 1,
                lineages: 1
            }
        );
        drop(child);
        assert_eq!(v.gpu().asset_holders(id).unwrap().lineages, 0);
        let restored = store.restore(branch, 0).unwrap();
        let source = restored.into_lineage_source().unwrap();
        assert_eq!(source.baseline(), &store.verify_baseline(branch).unwrap());
        source
    };
    let mut session = Session::published(v.resolve(ver).unwrap()).unwrap();
    let (l, f) = lock(&mut session);
    let h = history(v.gpu(), &session, l, &f, node);
    v.remove(node).unwrap();
    held(v, ver, &source, "all", [1, 1, 1]);
    drop(h);
    held(v, ver, &source, "snapshot+lineage", [1, 0, 1]);
    session.release(l).unwrap();
    drop(session);
    held(v, ver, &source, "lineage-only", [0, 0, 1]);
    assert_eq!(lineage.baseline().version, ver);
    drop(lineage);
    released(v, ver);
    let store = RunStore::open(dir.path(), v.gpu(), b).unwrap();
    assert_eq!(store.verify_baseline(branch).unwrap().version, ver);
}

#[test]
fn asset_version_refs_metal() {
    let (gpu, b) = fixture::start();
    let mut v = Viewer::new(Arc::try_unwrap(gpu).ok().unwrap());
    instances(&mut v, &b);
    lineage(&mut v, &b);
    let gpu = v.share_gpu();
    drop(v);
    fixture::release(gpu, b);
}
