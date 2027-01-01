#![cfg(target_os = "macos")]
#![allow(dead_code)]

//! Release Metal coverage for the G6 merge lineage transaction and the T11
//! photo checkpoint fence. Every case uses the production GPU, upload, edit,
//! checkpoint and ledger paths.

#[path = "../src/app.rs"]
mod app;

use app::{Studio, setup};
use eframe::egui_wgpu;
use eframe::{App, wgpu};
use pensieve_application::{
    TrainingConfig, editing::EditScheduler, pipeline::metal_photo_fixture, viewer::Origin,
};
use pensieve_brush::BrushViewer;
use pensieve_editor::document::{Kind, Node, Scene};
use pensieve_engine::{PackedGaussians, checkpoint::*, retrain::Schedule};
use pensieve_gpu::Gpu;
use pensieve_scene::modifiers::{Modifier, ModifierId, ModifierNode, ModifierScope};
use pensieve_scene::{AssetId, AssetPoints, StablePointId};
use pollster::block_on;
use std::sync::Arc;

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

fn ledger(gpu: &Gpu) -> [u64; 4] {
    gpu.handles().wait(None).unwrap();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    let device = gpu.ledger().snapshot();
    [host.active, host.reserved, device.active, device.reserved]
}

struct StudioHarness {
    owner: pensieve_gpu::Handles,
    studio: Studio,
    frame: eframe::Frame,
}

impl StudioHarness {
    fn new() -> Self {
        let source = block_on(pensieve_gpu::Source::request(wgpu::Backends::METAL)).unwrap();
        let owner = block_on(source.open()).unwrap();
        let config = egui_wgpu::WgpuConfiguration {
            wgpu_setup: setup(&owner),
            ..Default::default()
        };
        let state = block_on(egui_wgpu::RenderState::create(
            &config,
            owner.instance(),
            None,
            Default::default(),
        ))
        .unwrap();
        let mut studio = Studio::new(owner.clone(), state.renderer.clone()).unwrap();
        studio.test_prepare_harness();
        let mut frame = eframe::Frame::_new_kittest();
        frame.wgpu_render_state = Some(state);
        Self {
            owner,
            studio,
            frame,
        }
    }

    fn draw(&mut self) {
        let ctx = eframe::egui::Context::default();
        let input = eframe::egui::RawInput {
            screen_rect: Some(eframe::egui::Rect::from_min_size(
                eframe::egui::Pos2::ZERO,
                eframe::egui::vec2(960., 640.),
            )),
            ..Default::default()
        };
        let _ = ctx.run_ui(input, |ctx| self.studio.ui(ctx, &mut self.frame));
    }

    fn finish(self) {
        let Self {
            owner,
            studio,
            frame,
        } = self;
        drop(studio);
        drop(frame);
        owner.wait(None).unwrap();
        let host = pensieve_gpu::Gpu::global_cpu_ledger().unwrap().snapshot();
        let gpu = pensieve_gpu::Gpu::global_ledger().unwrap().snapshot();
        println!(
            "Studio teardown host.active={} host.reserved={} gpu.active={} gpu.reserved={}",
            host.active, host.reserved, gpu.active, gpu.reserved
        );
        assert_eq!(
            (host.active, host.reserved, gpu.active, gpu.reserved),
            (0, 0, 0, 0)
        );
    }
}

fn g6_merge_case(studio: &mut Studio, base: u64, points: usize) {
    let (left, left_version) = studio
        .test_publish_asset(AssetId(base), 0.01, points)
        .unwrap();
    let (right, right_original) = studio
        .test_publish_asset(AssetId(base + 1), 0.03, points)
        .unwrap();
    let (replacement_node, replacement_version) = studio
        .test_publish_asset(AssetId(base + 2), 0.05, points)
        .unwrap();
    studio.test_select_nodes(&[right]);
    let target = studio.viewer.target(right).unwrap();
    assert!(studio.viewer.resolve(replacement_version).is_ok());
    studio.test_add_local_replace_state(right).unwrap();
    assert_eq!(studio.test_editor_replace_state(right), (2, 1));
    assert!(studio.test_request_replace(target, replacement_version));
    assert_eq!(
        studio.viewer.target(right).unwrap().expected,
        right_original
    );
    studio
        .test_confirm_replace(target, replacement_version)
        .unwrap();
    assert!(studio.test_error_is_none());
    assert_eq!(
        studio.viewer.target(right).unwrap().expected,
        replacement_version
    );
    assert_eq!(studio.test_editor_replace_state(right), (1, 0));
    assert!(studio.test_notice().is_some());
    assert!(studio.test_editor_viewer_nodes_match());
    studio.test_shell_undo();
    assert!(studio.test_error_is_none());
    assert_eq!(
        studio.viewer.target(right).unwrap().expected,
        right_original
    );
    assert!(studio.test_editor_viewer_nodes_match());
    studio.test_shell_redo();
    assert!(studio.test_error_is_none());
    assert_eq!(
        studio.viewer.target(right).unwrap().expected,
        replacement_version
    );
    assert!(studio.test_editor_viewer_nodes_match());
    let right_version = replacement_version;
    studio.test_select_nodes(&[left, right]);
    let merged_version = studio.test_merge_selected().unwrap();
    assert!(studio.test_error_is_none());
    assert!(studio.test_editor_viewer_nodes_match());
    let merged_node = studio.viewer.selected().unwrap();
    assert_eq!(
        studio.viewer.asset_lineage(merged_version).unwrap(),
        vec![left_version, right_version]
    );
    assert!(matches!(
        &studio.viewer.versions()[&merged_version.asset].origin,
        Origin::Merge { sources } if sources == &vec![left_version, right_version]
    ));
    assert_eq!(studio.viewer.project().unwrap().nodes().len(), 4);
    let panel_text = studio.test_asset_panel_texts();
    let lineage = format!("#{}", left_version.asset.0);
    assert!(panel_text.iter().any(|text| text.contains(&lineage)));

    studio.test_shell_undo();
    assert!(studio.test_error_is_none());
    assert!(studio.test_editor_viewer_nodes_match());
    assert!(studio.viewer.project().unwrap().nodes().contains_key(&left));
    assert!(
        studio
            .viewer
            .project()
            .unwrap()
            .nodes()
            .contains_key(&right)
    );
    assert!(
        !studio
            .viewer
            .project()
            .unwrap()
            .nodes()
            .contains_key(&merged_node)
    );
    studio.test_shell_redo();
    assert!(studio.test_error_is_none());
    assert!(studio.test_editor_viewer_nodes_match());
    assert_eq!(
        studio.viewer.target(merged_node).unwrap().expected,
        merged_version
    );
    assert!(!studio.viewer.project().unwrap().nodes().contains_key(&left));
    assert!(
        !studio
            .viewer
            .project()
            .unwrap()
            .nodes()
            .contains_key(&right)
    );

    let now = ledger(studio.viewer.gpu());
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

    studio.test_shell_undo();
    studio.test_remove_nodes(&[left, right, replacement_node, merged_node]);
    studio.test_reset_merge_history();
    studio.viewer.collect().unwrap();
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
    let edit_view =
        EditScheduler::<(), (), ()>::checkpoint_view_from_photo_snapshot(config, &locked, None)
            .unwrap();
    assert_eq!(edit_view.session().completed_steps(), locked.manifest.step);
    assert_eq!(
        edit_view.points().unwrap().last_issued(),
        locked.manifest.last_issued
    );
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
    let mut harness = StudioHarness::new();
    let studio = &mut harness.studio;
    assert_eq!(
        studio.viewer.gpu().handles().adapter().get_info().backend,
        wgpu::Backend::Metal
    );
    let baseline = ledger(studio.viewer.gpu());
    for (base, points) in [(800, 2), (810, 3), (820, 4), (830, 5)] {
        g6_merge_case(studio, base, points);
        let drained = ledger(studio.viewer.gpu());
        assert_eq!(drained, baseline);
        println!(
            "G6 replacement case drained host.active={} host.reserved={} gpu.active={} gpu.reserved={} baseline={baseline:?}",
            drained[0], drained[1], drained[2], drained[3]
        );
    }
    replacement_report_case();
    t11_photo_case(studio.viewer.gpu(), studio.test_brush());
    harness.finish();
    println!(
        "PASS phase2_g6_t11_metal replacement_cases=4 host.active=0 host.reserved=0 gpu.active=0 gpu.reserved=0"
    );
}
