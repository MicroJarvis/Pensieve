#![cfg(target_os = "macos")]

//! Release Metal coverage for the G6 merge lineage transaction and the T11
//! photo checkpoint fence. Every case uses the production GPU, upload, edit,
//! checkpoint and ledger paths.

use eframe::wgpu;
use pensieve_application::{
    TrainingConfig,
    editing::{EditFrame, EditKind, EditLease, EditScheduler},
    pipeline::metal_photo_fixture,
    viewer::{MergeHistory, MergeInput, MergeTarget, Origin, Viewer},
};
use pensieve_brush::BrushViewer;
use pensieve_editor::document::{Kind, Node, Scene};
use pensieve_editor::{EditCommandHistory, EditCommandTarget};
use pensieve_engine::{PackedGaussians, checkpoint::*, retrain::Schedule};
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::modifiers::{Modifier, ModifierId, ModifierNode, ModifierScope};
use pensieve_scene::{AssetId, AssetPoints, PointVersion, SceneNodeId, StablePointId};
use pollster::block_on;
use std::sync::Arc;

struct LockedEdit {
    run: EditScheduler<(), (), ()>,
    lease: EditLease,
    frame: EditFrame,
    history: EditCommandHistory,
    scene: Arc<pensieve_scene::EvaluatedScene>,
    expected: MergeTarget,
}

impl LockedEdit {
    fn new(viewer: &Viewer, node: SceneNodeId) -> Self {
        let expected = viewer.merge_target(node).unwrap();
        let version = viewer.target(node).unwrap().expected;
        let mut run = EditScheduler::published(viewer.resolve(version).unwrap()).unwrap();
        let request = run.request_edit(EditKind::Select).unwrap();
        run.confirm_pause(request).unwrap();
        let lease = run.acquire(request).unwrap();
        let frame = run.preview().unwrap();
        let history = EditCommandHistory::bind(
            &run,
            lease,
            &frame,
            viewer.gpu(),
            EditCommandTarget {
                document_id: 239,
                asset: version.asset,
                instance: node,
            },
        )
        .unwrap();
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

fn model(seed: f32, points: usize) -> PackedGaussians {
    let mut transforms = Vec::with_capacity(points * 10);
    let mut sh = Vec::with_capacity(points * 3);
    for row in 0..points {
        let x = seed + row as f32 * 0.16;
        transforms.extend([
            x,
            0.,
            2. + row as f32 * 0.05,
            1.,
            0.,
            0.,
            0.,
            -1.8,
            -2.1,
            -2.3,
        ]);
        sh.extend([0.2 + seed, -0.1, 0.4]);
    }
    PackedGaussians::from_parts(points, 1, transforms, sh, vec![0.3; points]).unwrap()
}

fn publish(
    viewer: &mut Viewer,
    brush: &BrushViewer,
    id: u64,
    seed: f32,
    points: usize,
) -> (SceneNodeId, PointVersion) {
    let mut upload = brush
        .assets(viewer.gpu())
        .begin(AssetId(id), points, 1, points)
        .unwrap();
    upload.write(&model(seed, points), || {}).unwrap();
    let version = upload.finish().unwrap().publish().unwrap();
    viewer.import(version, format!("source-{id}")).unwrap();
    (viewer.selected().unwrap(), version)
}

fn ledger(gpu: &Gpu) -> [u64; 4] {
    gpu.handles().wait(None).unwrap();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    let device = gpu.ledger().snapshot();
    [host.active, host.reserved, device.active, device.reserved]
}

fn g6_merge_case(viewer: &mut Viewer, brush: &BrushViewer, base: u64, points: usize) {
    let (left, left_version) = publish(viewer, brush, base, 0.01, points);
    let (right, right_version) = publish(viewer, brush, base + 1, 0.03, points);
    viewer.select(left).unwrap();
    let edits = [
        LockedEdit::new(viewer, left),
        LockedEdit::new(viewer, right),
    ];
    let mut history = MergeHistory::new(viewer);
    let merged_version = {
        let inputs = [edits[0].input(), edits[1].input()];
        history
            .execute(viewer, brush, AssetId(base + 2), &inputs)
            .unwrap()
    };
    let merged_node = viewer.selected().unwrap();
    assert_eq!(history.cursor(), 1);
    assert_eq!(
        viewer.asset_lineage(merged_version).unwrap(),
        vec![left_version, right_version]
    );
    assert!(matches!(
        &viewer.versions()[&merged_version.asset].origin,
        Origin::Merge { sources } if sources == &vec![left_version, right_version]
    ));
    assert_eq!(viewer.project().unwrap().nodes().len(), 3);

    assert!(history.undo(viewer).unwrap());
    assert!(viewer.project().unwrap().nodes().contains_key(&left));
    assert!(viewer.project().unwrap().nodes().contains_key(&right));
    assert!(!viewer.project().unwrap().nodes().contains_key(&merged_node));
    assert!(history.redo(viewer).unwrap());
    assert_eq!(viewer.target(merged_node).unwrap().expected, merged_version);
    assert!(!viewer.project().unwrap().nodes().contains_key(&left));
    assert!(!viewer.project().unwrap().nodes().contains_key(&right));

    let now = ledger(viewer.gpu());
    println!(
        "G6 replacement case points={points} source=({}, {}) merged={} host.active={} host.reserved={} gpu.active={} gpu.reserved={}",
        left_version.asset.0,
        right_version.asset.0,
        merged_version.asset.0,
        now[0],
        now[1],
        now[2],
        now[3]
    );
    assert!(now[0] > 0 && now[2] > 0);

    assert!(history.undo(viewer).unwrap());
    drop(edits);
    drop(history);
    viewer.remove(left).unwrap();
    viewer.remove(right).unwrap();
    viewer.collect().unwrap();
    assert_eq!(ledger(viewer.gpu()), [0; 4]);
}

fn replacement_report_case() {
    let old = Arc::new(AssetPoints::fresh(AssetId(710), model(0.1, 3)).unwrap());
    let replacement = Arc::new(AssetPoints::fresh(AssetId(711), model(0.2, 3)).unwrap());
    let old_version = old.version();
    let replacement_version = replacement.version();
    let scene = Scene {
        id: 710,
        nodes: vec![
            Node::new(1, None, "Models", Kind::Group),
            Node::new(2, Some(1), "Instances", Kind::Group),
            Node::new(
                3,
                Some(2),
                "photo",
                Kind::Instance(pensieve_editor::document::Instance::new(old_version)),
            ),
        ],
        selected: Some(3),
        preview: Some(3),
        ..Default::default()
    };
    let mut document =
        pensieve_editor::document::Document::new(scene, [old, replacement.clone()]).unwrap();
    document
        .modify(pensieve_editor::ModifierAdjustment::Add {
            target: document.target(3).unwrap(),
            node: ModifierNode::new(ModifierId(1), Modifier::Hide),
            merge_key: None,
        })
        .unwrap();
    let mut local = ModifierNode::new(ModifierId(2), Modifier::Hide);
    local.scope = ModifierScope::ids([StablePointId(1)]);
    document
        .modify(pensieve_editor::ModifierAdjustment::Add {
            target: document.target(3).unwrap(),
            node: local,
            merge_key: None,
        })
        .unwrap();
    document
        .select(3, [StablePointId(1)].into_iter().collect())
        .unwrap();
    let mut changed = document.live().scene().clone();
    let node = changed.nodes.iter_mut().find(|node| node.id == 3).unwrap();
    node.kind = Kind::Instance(pensieve_editor::document::Instance::new(
        replacement_version,
    ));
    let report = document.sync_scene_report(changed, [replacement]).unwrap();
    assert_eq!(report.replaced_nodes, 1);
    assert_eq!(report.preserved_global_modifiers, 1);
    assert_eq!(report.cleared_modifiers, 1);
    assert_eq!(report.cleared_selection, 1);
    let editor = document.live().editor(3).unwrap();
    assert_eq!(editor.modifiers.nodes().len(), 1);
    assert!(matches!(
        editor.modifiers.nodes()[0].scope,
        ModifierScope::All
    ));
    assert!(editor.selected.is_empty());
    assert_eq!(document.instance_version(3).unwrap(), replacement_version);
    document.evaluate(3).unwrap();
    println!(
        "G6 replace preserved_global=1 cleared_local=1 cleared_selection=1 old_version={old_version:?} new_version={replacement_version:?}"
    );
}

fn t11_photo_case(gpu: &Gpu, brush: &BrushViewer) {
    let (_fixture_root, model, views, binding) = metal_photo_fixture(16).unwrap();
    let config = TrainingConfig::default();
    let schedule = Schedule {
        initial: config.rates,
        position_end: config.rates.position,
        steps: 3,
    };
    let mut trainer = brush.photo_trainer(binding.run, model.into()).unwrap();
    let mut boundary = trainer
        .step_boundary(gpu, binding, &views, schedule)
        .unwrap();
    let first_sample = boundary.begin_step().unwrap();
    let first_report = boundary.finish_step().unwrap();
    boundary.flush().unwrap();
    let first = boundary.capture().unwrap();
    assert_eq!(first_sample.0, views[0].id().0);
    assert_eq!(first_report.step, 1);
    assert_eq!(first.manifest.cursor, 1);

    let locked = boundary.lock_snapshot().unwrap();
    boundary.verify_snapshot(&locked).unwrap();
    assert_eq!(locked.manifest.ids, first.manifest.ids);
    assert_eq!(locked.manifest.adam_count, locked.manifest.step);
    assert!(
        locked
            .adam
            .first
            .iter()
            .flat_map(|p| &p.values)
            .any(|v| *v != 0.)
    );
    assert_eq!(locked.manifest.cursor, u64::from(locked.manifest.step));

    let mut bad_ids = locked.clone();
    bad_ids.manifest.ids.swap(0, 1);
    assert_eq!(boundary.verify_snapshot(&bad_ids), Err(Rejection::Identity));
    let mut bad_adam = locked.clone();
    bad_adam.adam.first[0].values[0] += 1.;
    assert_eq!(
        boundary.verify_snapshot(&bad_adam),
        Err(Rejection::OutOfSync)
    );

    let current = gpu.ledger().snapshot();
    let available = gpu
        .ledger()
        .budget()
        .bytes()
        .saturating_sub(current.active.saturating_add(current.reserved));
    let held = gpu
        .ledger()
        .reserve_kind(pensieve_gpu::AllocationKind::Reservation, available)
        .unwrap();
    assert!(matches!(boundary.lock_snapshot(), Err(Rejection::Budget)));
    drop(held);
    let resumed_sample = boundary.begin_step().unwrap();
    assert_eq!(resumed_sample.0, views[1].id().0);
    let resumed_report = boundary.finish_step().unwrap();
    boundary.flush().unwrap();
    assert_eq!(resumed_report.step, 2);
    let resumed = boundary.lock_snapshot().unwrap();
    assert_eq!(resumed.manifest.ids, locked.manifest.ids);
    assert_eq!(resumed.manifest.cursor, 2);
    println!(
        "T11 photo valid_step={} locked_step={} resumed_step={} sample={} adam_updates={} host.active={} host.reserved={} gpu.active={} gpu.reserved={}",
        first_report.step,
        locked.manifest.step,
        resumed.manifest.step,
        resumed_sample.0,
        resumed.manifest.adam_count,
        ledger(gpu)[0],
        ledger(gpu)[1],
        ledger(gpu)[2],
        ledger(gpu)[3]
    );
}

#[test]
fn phase2_g6_t11_metal_real_transactions_and_photo_lock() {
    let adapter = block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(block_on(adapter.open()).unwrap()).unwrap();
    assert_eq!(
        gpu.handles().adapter().get_info().backend,
        wgpu::Backend::Metal
    );
    let (brush, startup) = BrushViewer::attach(&gpu).unwrap();
    drop(startup);
    let mut viewer = Viewer::new(gpu);
    for (base, points) in [(800, 2), (810, 3), (820, 4), (830, 5)] {
        g6_merge_case(&mut viewer, &brush, base, points);
    }
    replacement_report_case();
    t11_photo_case(viewer.gpu(), &brush);
    drop(brush);
    viewer.gpu().handles().wait(None).unwrap();
    assert_eq!(ledger(viewer.gpu()), [0; 4]);
    println!(
        "PASS phase2_g6_t11_metal replacement_cases=4 host.active=0 host.reserved=0 gpu.active=0 gpu.reserved=0"
    );
}
