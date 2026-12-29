//! A real lease and merge command, one headless Metal registration.
#![cfg(target_os = "macos")]
use pensieve_application::{
    TrainingConfig,
    editing::{EditFrame, EditKind, EditLease, EditScheduler},
    retrain::{Destination, RunStore},
    viewer::Viewer,
};
use pensieve_brush::BrushViewer;
use pensieve_core::{Cancellation, TrainingRunId};
use pensieve_editor::{document::*, *};
use pensieve_engine::{PackedGaussians, retrain::Schedule};
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::{AssetId, AssetPoints, PointVersion, SceneNodeId, StablePointId};
use std::{fs, sync::Arc};

fn model() -> PackedGaussians {
    PackedGaussians::from_parts(
        4,
        1,
        [0.1, 0.25, 2., 1., 0., 0., 0., -2., -2., -2.].repeat(4),
        [0.4, 0.1, 0.3].repeat(4),
        vec![0.25; 4],
    )
    .unwrap()
}

type Scheduler = EditScheduler<(), (), ()>;
fn lock(v: &Viewer, version: PointVersion) -> (Scheduler, EditLease, EditFrame) {
    let mut run = Scheduler::published(v.resolve(version).unwrap()).unwrap();
    let req = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(req).unwrap();
    let lease = run.acquire(req).unwrap();
    let frame = run.preview().unwrap();
    (run, lease, frame)
}
fn points(v: &Viewer, version: PointVersion) -> Arc<AssetPoints> {
    Arc::new(
        AssetPoints::restore(
            v.resolve(version)
                .unwrap()
                .points()
                .snapshot_at(version)
                .unwrap(),
        )
        .unwrap(),
    )
}
fn compare(v: &Viewer, d: &Document) {
    let graph = v.project().unwrap();
    assert_eq!(d.live().graph().nodes(), graph.nodes());
    assert_eq!(d.live().scene().selected, v.selected().map(|i| i.0));
    assert_eq!(d.live().scene().preview, v.preview().map(|i| i.0));
    for n in &d.live().scene().nodes {
        if let Some(i) = n.instance() {
            let id = SceneNodeId(n.id);
            assert_eq!(d.live().graph().instance(id), graph.instance(id));
            assert_eq!(v.target(id).unwrap().expected, i.version);
            assert!(
                d.points(i.version).unwrap().history()[0]
                    .matches(v.resolve(i.version).unwrap().points())
            );
        }
    }
}

// Optional cross-binary handoff for the project test. The fixture's tiny
// model planes travel separately from the production command stream.
fn handoff(name: &str, value: impl serde::Serialize) {
    if let Some(path) = std::env::var_os("PENSIEVE_SCENE_WRITE") {
        let file = fs::File::create_new(std::path::PathBuf::from(path).join(name)).unwrap();
        serde_json::to_writer(file, &value).unwrap();
    }
}

fn planes(p: &AssetPoints) -> (PointVersion, u64, &[f32], &[f32], &[f32]) {
    let m = p.parameters();
    (
        p.version(),
        p.last_issued(),
        m.transforms(),
        m.sh(),
        m.opacity_logits(),
    )
}

fn merge(v: &mut Viewer, b: &BrushViewer) {
    let mut upload = b.assets(v.gpu()).begin(AssetId(17), 4, 1, 4).unwrap();
    upload.write(&model(), || {}).unwrap();
    let version = upload.finish().unwrap().publish().unwrap();
    v.import(version, "source".into()).unwrap();
    let a = v.selected().unwrap();
    let c = v.instantiate(version, SceneNodeId(2)).unwrap();
    let node = |id: SceneNodeId| {
        Node::new(
            id.0,
            Some(2),
            "source",
            Kind::Instance(Instance::new(version)),
        )
    };
    let scene = Scene {
        id: 17,
        nodes: vec![
            Node::new(1, None, "Models", Kind::Group),
            Node::new(2, Some(1), "Imports", Kind::Group),
            node(a),
            node(c),
        ],
        selected: Some(c.0),
        preview: Some(c.0),
        ..Default::default()
    };
    let mut doc = Document::new(scene, [points(v, version)]).unwrap();
    compare(v, &doc);
    let (run, lease, frame) = lock(v, version);
    let mut h = doc.bind(a.0, &run, lease, &frame, v.gpu()).unwrap();
    let target = h.target();
    let mut staged = SelectionSet::default();
    staged
        .replace_ids(
            v.gpu(),
            &run.pick_instance(lease, &frame, a).unwrap(),
            [StablePointId(2)],
        )
        .unwrap();
    h.execute_selection(&run, lease, &frame, v.gpu(), &staged)
        .unwrap();
    for x in [0.1, 0.2] {
        h.execute_transform(
            &run,
            lease,
            &frame,
            v.gpu(),
            TransformAdjustment {
                target,
                modifier: ModifierId(1),
                transform: Transform {
                    translation: [x, 0., 0.],
                    ..Default::default()
                },
                selected: vec![StablePointId(2)],
                merge_key: Some(1),
            },
        )
        .unwrap();
    }
    let mut hide = ModifierNode::new(ModifierId(2), Modifier::Hide);
    hide.scope = ModifierScope::ids([StablePointId(1)]);
    for node in [
        hide,
        ModifierNode::new(
            ModifierId(3),
            Modifier::OpacityAdjustment(OpacityAdjustment::new(0.5, 0.).unwrap()),
        ),
    ] {
        h.execute_modifier(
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
    h.execute_modifier(
        &run,
        lease,
        &frame,
        v.gpu(),
        ModifierAdjustment::Reorder {
            target,
            modifier: ModifierId(3),
            index: 0,
            merge_key: None,
        },
    )
    .unwrap();
    assert!(h.undo(&run, lease, &frame, v.gpu(), target).unwrap());
    doc.record(&h).unwrap();
    assert_eq!(doc.history().cursor, h.cursor());
    assert!(h.redo(&run, lease, &frame, v.gpu(), target).unwrap());
    assert!(doc.redo().unwrap());
    let expected = h
        .state()
        .modifiers
        .clone()
        .evaluate(run.points().unwrap())
        .unwrap();
    assert_eq!(
        expected.parameter_bytes(),
        doc.evaluate(a.0).unwrap().parameter_bytes()
    );
    let (second, l2, f2) = lock(v, version);
    let h2 = doc.bind(c.0, &second, l2, &f2, v.gpu()).unwrap();
    let mut merges = MergeHistory::new(v);
    let inputs = [
        h.merge_input(
            &run,
            lease,
            &frame,
            v.merge_target(a).unwrap(),
            Arc::new(expected),
        )
        .unwrap(),
        h2.merge_input(
            &second,
            l2,
            &f2,
            v.merge_target(c).unwrap(),
            Arc::new(
                h2.state()
                    .modifiers
                    .clone()
                    .evaluate(second.points().unwrap())
                    .unwrap(),
            ),
        )
        .unwrap(),
    ];
    let dest = merges.execute(v, b, AssetId(18), &inputs).unwrap();
    doc.record_merge(v).unwrap();
    compare(v, &doc);
    let bytes = serde_json::to_vec(&(doc.root(), doc.history())).unwrap();
    handoff("commands.json", (doc.root(), doc.history()));
    handoff(
        "models.json",
        [
            planes(doc.points(version).unwrap()),
            planes(doc.points(dest).unwrap()),
        ],
    );
    let bytes = if let Some(path) = std::env::var_os("PENSIEVE_SCENE_READ") {
        let disk = fs::read(std::path::PathBuf::from(path).join("restored.json")).unwrap();
        assert_eq!(disk, bytes);
        println!("DISK_TO_METAL restored_bytes={} differences=0", disk.len());
        disk
    } else {
        bytes
    };
    drop((doc, h, h2, run, second, staged));
    let (root, timeline) = serde_json::from_slice(&bytes).unwrap();
    let mut restored =
        Document::restore(root, timeline, [points(v, version), points(v, dest)]).unwrap();
    let count = restored.live().merge_map(dest).unwrap().count();
    assert_eq!(count, 7);
    for _ in 0..3 {
        assert!(merges.undo(v).unwrap() && restored.undo().unwrap());
        compare(v, &restored);
        assert_eq!(restored.references()[&dest].instances, 0);
        assert_eq!(restored.collect(), 0);
        assert_eq!(v.collect().unwrap(), 0);
        assert!(merges.redo(v).unwrap() && restored.redo().unwrap());
        compare(v, &restored);
    }
    assert!(merges.undo(v).unwrap() && restored.undo().unwrap());
    let (run, lease, frame) = lock(v, version);
    let mut continued = restored.bind(a.0, &run, lease, &frame, v.gpu()).unwrap();
    let bits = continued.selection().read_words(v.gpu(), a).unwrap();
    assert_eq!(bits, [2]);
    assert_eq!(continued.undo_len(), 5);
    let before = restored.evaluate(a.0).unwrap().parameter_bytes();
    for _ in 0..5 {
        assert!(
            continued
                .undo(&run, lease, &frame, v.gpu(), target)
                .unwrap()
        );
    }
    assert_eq!(continued.selection().read_words(v.gpu(), a).unwrap(), [0]);
    for _ in 0..5 {
        assert!(
            continued
                .redo(&run, lease, &frame, v.gpu(), target)
                .unwrap()
        );
    }
    assert_eq!(continued.selection().read_words(v.gpu(), a).unwrap(), bits);
    assert_eq!(
        continued
            .state()
            .modifiers
            .clone()
            .evaluate(run.points().unwrap())
            .unwrap()
            .parameter_bytes(),
        before
    );
    println!("REBOUND undo=5 redo=5 selection=0/2 parameters=exact");
    continued
        .execute_modifier(
            &run,
            lease,
            &frame,
            v.gpu(),
            ModifierAdjustment::SetStackEnabled {
                target,
                enabled: false,
                merge_key: None,
            },
        )
        .unwrap();
    restored.record(&continued).unwrap();
    assert_eq!(restored.history().branch, 1);
    assert_eq!(restored.references()[&dest].history, 1);
    assert!(restored.evaluate(a.0).unwrap().is_bypassed());
    println!(
        "METAL selection={bits:?} merge_rows={count} undo_redo_cycles=3 history={} branches={:?} holders={:?}",
        bytes.len(),
        restored.history().tips,
        v.gpu().asset_holders(dest.asset).unwrap()
    );
    drop((continued, run, restored, merges));
    assert_eq!(v.collect().unwrap(), 1);
    v.remove(a).unwrap();
    v.remove(c).unwrap();
}

// Keep the camera and masked pixels in sync with the #128 synthetic base view.
const SAMPLE_ID: u8 = 41;

struct Batch(Vec<u8>);
impl pensieve_engine::HostBatch<pensieve_scene::camera::Camera> for Batch {
    fn camera(&self) -> pensieve_scene::camera::Camera {
        use pensieve_scene::camera::*;
        Camera {
            intrinsics: Intrinsics::from_colmap([32, 32].into(), "PINHOLE", &[29., 31., 16., 16.])
                .unwrap(),
            pose: Pose::new(
                Default::default(),
                [f64::from(SAMPLE_ID) / 1024., 0., 0.].into(),
            )
            .unwrap(),
            clip: ClipPlanes::new(0.1, 10.).unwrap(),
        }
    }
    fn rgba(&self) -> &[u8] {
        &self.0
    }
    fn masked(&self) -> bool {
        true
    }
    fn has_alpha(&self) -> bool {
        true
    }
}

fn retrain(gpu: &Gpu, b: &BrushViewer) {
    let path = std::env::temp_dir().join(format!("pensieve-170-run-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let dest = |id| Destination {
        run: TrainingRunId(id),
        asset: AssetId(id * 10),
        schedule: Schedule {
            initial: TrainingConfig::default().rates,
            position_end: 1e-6,
            steps: 8,
        },
    };
    {
        let store = RunStore::open(&path, gpu, b).unwrap();
        let mut source = store.create(dest(10), model()).unwrap();
        let mut pixels = Vec::with_capacity(32 * 32 * 4);
        for y in 0..32 {
            for x in 0..32 {
                let alpha = if x + y / 4 >= 19 { 255 } else { 0 };
                pixels.extend([SAMPLE_ID, 2 * x + y, y + 9, alpha]);
            }
        }
        let report = source
            .step(
                pensieve_engine::TrainingSample(SAMPLE_ID.into()),
                &Batch(pixels),
            )
            .unwrap();
        assert_eq!(report.step, 1);
        assert!(report.visible > 0);
        source.save().unwrap();
        let mut edit = source.edit().unwrap();
        let (lease, frame) = edit.lock().unwrap();
        let target = EditCommandTarget {
            document_id: 170,
            instance: SceneNodeId(3),
            asset: dest(10).asset,
        };
        let mut h = EditCommandHistory::bind(edit.scheduler(), lease, &frame, gpu, target).unwrap();
        h.execute_modifier(
            edit.scheduler(),
            lease,
            &frame,
            gpu,
            ModifierAdjustment::Add {
                target,
                node: ModifierNode::new(ModifierId(5), Modifier::translate([0.1, 0., 0.]).unwrap()),
                merge_key: None,
            },
        )
        .unwrap();
        let branch = edit
            .branch(
                dest(10).run,
                lease,
                &frame,
                &h,
                dest(20),
                &Cancellation::default(),
            )
            .unwrap();
        let (baseline, lineage) = branch_lineage(&store, dest(20).run).unwrap();
        handoff("lineage.json", (&baseline, &lineage));
        handoff(
            "checkpoint.json",
            planes(edit.scheduler().points().unwrap()),
        );
        assert_eq!(baseline.source_run, 10);
        assert_eq!(branch.record().lineage.as_ref(), Some(&lineage));
        assert_eq!(lineage.history_cursor, h.cursor());
        println!(
            "RETRAIN run=20 parent={} source={:?} mapping={:?}",
            baseline.source_run, baseline.version, lineage.source_rows
        );
    }
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn scene_history_metal() {
    let adapter = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(adapter.open()).unwrap()).unwrap();
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    println!("DEVICE {} {:?}", info.name, info.backend);
    let (b, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let mut viewer = Viewer::new(gpu);
    merge(&mut viewer, &b);
    retrain(viewer.gpu(), &b);
    drop(b);
    let gpu = viewer.gpu();
    gpu.handles().wait(None).unwrap();
    let h = gpu.asset_store().cpu_ledger().snapshot();
    let d = gpu.ledger().snapshot();
    assert_eq!([h.active, h.reserved, d.active, d.reserved], [0; 4]);
    println!("FINAL host_active=0 host_reserved=0 gpu_active=0 gpu_reserved=0");
}
