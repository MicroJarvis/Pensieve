#![cfg(target_os = "macos")]

//! Release Metal coverage for the Phase 2 K4/K5/K6 pack. The contract cases
//! exercise the production scene evaluator, document history and delivery
//! publisher. The shell case boots the default darkroom through Native<Studio>
//! and checks the inspector and export entry points on the real Metal path.

#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

use eframe::egui::{Event, Key};
use pensieve_editor::document::{Document, Instance, Kind, Node, Scene};
use pensieve_editor::{ModifierAdjustment, ModifierNode, ModifierScope};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::Gpu;
use pensieve_scene::modifiers::{
    ColorCorrection, Modifier, ModifierEvaluator, ModifierId, OpacityAdjustment, OutlierQuery,
};
use pensieve_scene::{AssetId, AssetPoints};
use pensieve_ui::commands::{Command, Focus, Mode};
use pensieve_ui::i18n::{self, Language};
use pensieve_ui::selection::SelectionTool;
use std::path::{Path, PathBuf};

fn model() -> PackedGaussians {
    PackedGaussians::from_parts(
        4,
        4,
        vec![
            -0.75, -0.25, 2., 1., 0., 0., 0., -4., -4., -4., -0.25, 0.25, 2., 1., 0., 0., 0., -4.,
            -4., -4., 0.25, -0.25, 2., 1., 0., 0., 0., -4., -4., -4., 0.75, 0.25, 2., 1., 0., 0.,
            0., -4., -4., -4.,
        ],
        vec![0.25; 4 * 4 * 3],
        vec![0.; 4],
    )
    .unwrap()
}
fn write_model(root: &Path) -> PathBuf {
    let path = root.join("phase2-k4-k5-k6.ply");
    let mut bytes = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex 4\n{}end_header\n",
        [
            "x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3", "scale_0", "scale_1", "scale_2",
            "opacity", "f_dc_0", "f_dc_1", "f_dc_2",
        ]
        .into_iter()
        .map(|field| format!("property float {field}\n"))
        .collect::<String>()
    )
    .into_bytes();
    for x in [-0.75_f32, -0.25, 0.25, 0.75] {
        let values = [x, 0., 2., 1., 0., 0., 0., -4., -4., -4., 0., 1., 0., 0.];
        for value in values {
            bytes.extend(value.to_le_bytes());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    path
}

fn select_all(desktop: &mut app::Desktop) {
    desktop
        .native
        .app
        .phase2_execute_command(Command::Rectangle);
    for _ in 0..3 {
        desktop.draw(vec![]);
    }
    let rect = desktop.native.app.sampled.unwrap().0;
    desktop.drag(
        rect.left_top() + eframe::egui::vec2(8., 8.),
        rect.right_bottom() - eframe::egui::vec2(8., 8.),
    );
    for _ in 0..3 {
        desktop.draw(vec![]);
    }
    assert!(!desktop.has("Task failed"));
    assert!(desktop.native.app.phase2_error().is_none());
}

fn assert_healthy(desktop: &app::Desktop) {
    assert!(
        !desktop.has("Task failed"),
        "task failure labels: {:?}",
        desktop.labels
    );
    assert!(desktop.native.app.phase2_error().is_none());
}

#[test]
fn phase2_k4_k5_k6_modifier_history_delivery_contract() {
    let points = std::sync::Arc::new(AssetPoints::fresh(AssetId(253), model()).unwrap());
    let ids = points.snapshot_at(points.version()).unwrap().ids;
    let mut stack = ModifierEvaluator::new(&points);

    let color_id = ModifierId(4);
    let opacity_id = ModifierId(5);
    let noise_id = ModifierId(6);
    let hide_id = ModifierId(7);
    let delete_id = ModifierId(8);
    stack
        .add(ModifierNode::new(
            color_id,
            Modifier::ColorCorrection(
                ColorCorrection::new([1.1, 0.9, 1.2], 0.25, 1.4, 1.3).unwrap(),
            ),
        ))
        .unwrap();
    stack
        .add(ModifierNode::new(
            opacity_id,
            Modifier::OpacityAdjustment(OpacityAdjustment::new(0.5, 0.1).unwrap()),
        ))
        .unwrap();
    let mut noise = ModifierNode::new(noise_id, Modifier::NoiseRemoval(OutlierQuery::new(1., 1.)));
    noise.scope = ModifierScope::ids([ids[0], ids[1]]);
    stack.add(noise).unwrap();
    let mut hide = ModifierNode::new(hide_id, Modifier::Hide);
    hide.scope = ModifierScope::ids([ids[1]]);
    stack.add(hide).unwrap();
    let mut delete = ModifierNode::new(delete_id, Modifier::LogicalDelete);
    delete.scope = ModifierScope::ids([ids[2]]);
    stack.add(delete).unwrap();

    let evaluated = stack.evaluate(&points).unwrap();
    let proxy = ColorCorrection::default()
        .with_ev_temperature(2., -0.5)
        .unwrap();
    assert!(proxy.gain.iter().all(|gain| (0.0..=8.0).contains(gain)));
    for ev in [2.5, 3.0] {
        for temperature in [-1.0, -0.5, 0.0, 0.5, 1.0] {
            let corrected = ColorCorrection::default()
                .with_ev_temperature(ev, temperature)
                .unwrap();
            assert!(corrected.validate().is_ok());
            assert!(corrected.gain.iter().all(|gain| (0.0..=8.0).contains(gain)));
        }
    }
    assert!(
        ColorCorrection::default()
            .with_ev_temperature(ColorCorrection::ev_max_for_temperature(0.5), 0.5)
            .is_ok()
    );
    let clamped = ColorCorrection::default()
        .with_ev_temperature(ColorCorrection::ev_max_for_temperature(0.5) + 0.1, 0.5)
        .unwrap();
    assert!(clamped.validate().is_ok());
    assert_eq!(
        ColorCorrection::default()
            .with_ev_temperature(ColorCorrection::EV_MIN, 0.2)
            .unwrap()
            .gain,
        [0.0; 3]
    );
    assert!(!evaluated.visibility().unwrap()[2]);
    assert!(evaluated.logical_deleted().unwrap()[2]);
    assert!(evaluated.visibility().unwrap()[3]);
    assert_eq!(evaluated.parameters().len(), points.parameters().len());

    let mut scoped_stack = ModifierEvaluator::new(&points);
    let mut scoped_color = ModifierNode::new(
        ModifierId(20),
        Modifier::ColorCorrection(ColorCorrection::new([0.5; 3], 0.25, 1.5, 1.25).unwrap()),
    );
    scoped_color.scope = ModifierScope::ids([ids[0]]);
    scoped_stack.add(scoped_color).unwrap();
    let mut scoped_opacity = ModifierNode::new(
        ModifierId(21),
        Modifier::OpacityAdjustment(OpacityAdjustment::new(0.5, 0.1).unwrap()),
    );
    scoped_opacity.scope = ModifierScope::ids([ids[1]]);
    scoped_stack.add(scoped_opacity).unwrap();
    let scoped = scoped_stack.evaluate(&points).unwrap();
    assert_ne!(
        scoped.parameters().sh()[0..4],
        points.parameters().sh()[0..4]
    );
    assert_eq!(
        scoped.parameters().sh()[3 * 4..6 * 4],
        points.parameters().sh()[3 * 4..6 * 4]
    );
    assert_ne!(
        scoped.parameters().opacity_logits()[1],
        points.parameters().opacity_logits()[1]
    );
    assert_eq!(
        scoped.parameters().opacity_logits()[0],
        points.parameters().opacity_logits()[0]
    );

    let mut global_stack = ModifierEvaluator::new(&points);
    global_stack
        .add(ModifierNode::new(
            ModifierId(22),
            Modifier::OpacityAdjustment(OpacityAdjustment::new(0.5, 0.1).unwrap()),
        ))
        .unwrap();
    let global = global_stack.evaluate(&points).unwrap();
    assert!(
        global
            .parameters()
            .opacity_logits()
            .iter()
            .zip(points.parameters().opacity_logits())
            .all(|(actual, source)| actual != source)
    );
    let global_before_remove = global.parameter_bytes();
    global_stack.remove(ModifierId(22)).unwrap();
    let restored_global = global_stack.evaluate(&points).unwrap();
    assert_eq!(
        restored_global.parameters().transforms(),
        points.parameters().transforms()
    );
    assert_eq!(restored_global.parameters().sh(), points.parameters().sh());
    assert_eq!(
        restored_global.parameters().opacity_logits(),
        points.parameters().opacity_logits()
    );
    assert_ne!(global_before_remove, restored_global.parameter_bytes());

    let outside_before = points.parameters().sh()[3 * 4..6 * 4].to_vec();
    assert_ne!(evaluated.parameters().sh()[3 * 4..6 * 4], outside_before);
    stack.set_enabled(color_id, false).unwrap();
    let disabled = stack.evaluate(&points).unwrap();
    assert_eq!(
        disabled.parameters().sh()[3 * 4..6 * 4],
        points.parameters().sh()[3 * 4..6 * 4]
    );
    stack.set_enabled(color_id, true).unwrap();
    stack.reorder(delete_id, 0).unwrap();
    let reordered = stack.evaluate(&points).unwrap();

    let wire = serde_json::to_vec(stack.nodes()).unwrap();
    let mut replay = ModifierEvaluator::new(&points);
    for node in serde_json::from_slice::<Vec<ModifierNode>>(&wire).unwrap() {
        replay.add(node).unwrap();
    }
    let replayed = replay.evaluate(&points).unwrap();
    let replay_color = replay
        .nodes()
        .iter()
        .find_map(|node| match &node.modifier {
            Modifier::ColorCorrection(color) => Some(color),
            _ => None,
        })
        .expect("replayed color node");
    assert_eq!(replay_color.bias, 0.25);
    let replay_opacity = replay
        .nodes()
        .iter()
        .find_map(|node| match &node.modifier {
            Modifier::OpacityAdjustment(opacity) => Some(opacity),
            _ => None,
        })
        .expect("replayed opacity node");
    assert_eq!(replay_opacity.offset, 0.1);
    assert_eq!(replayed.parameter_bytes(), reordered.parameter_bytes());
    assert_eq!(replayed.visibility(), reordered.visibility());
    assert_eq!(replayed.logical_deleted(), reordered.logical_deleted());

    let mut restored_stack = stack.clone();
    restored_stack.remove(hide_id).unwrap();
    let restored_hide = restored_stack.evaluate(&points).unwrap();
    assert!(restored_hide.visibility().unwrap()[1]);
    assert!(
        restored_stack
            .nodes()
            .iter()
            .any(|node| node.id == color_id)
    );
    assert!(
        restored_stack
            .nodes()
            .iter()
            .any(|node| node.id == opacity_id)
    );
    assert!(
        restored_stack
            .nodes()
            .iter()
            .any(|node| node.id == noise_id)
    );
    assert!(
        restored_stack
            .nodes()
            .iter()
            .any(|node| node.id == delete_id)
    );
    restored_stack.remove(delete_id).unwrap();
    let restored_delete = restored_stack.evaluate(&points).unwrap();
    assert!(restored_delete.visibility().unwrap()[2]);
    assert!(restored_delete.logical_deleted().is_none());

    let scene = Scene {
        id: 253,
        nodes: vec![Node::new(
            1,
            None,
            "Model",
            Kind::Instance(Instance::new(points.version())),
        )],
        selected: Some(1),
        preview: Some(1),
        ..Default::default()
    };
    let mut document = Document::new(scene, [points.clone()]).unwrap();
    let target = document.target(1).unwrap();
    document
        .modify(ModifierAdjustment::Add {
            target,
            node: ModifierNode::new(
                color_id,
                Modifier::ColorCorrection(ColorCorrection::default()),
            ),
            merge_key: None,
        })
        .unwrap();
    let cursor = document.history().cursor;
    assert!(document.undo().unwrap());
    assert_eq!(document.history().cursor, cursor.saturating_sub(1));
    assert!(document.redo().unwrap());
    assert_eq!(document.history().cursor, cursor);
    document.checkout(0, 0).unwrap();
    let history = document.history().clone();
    let restored = Document::restore_checked(
        document.root().clone(),
        history,
        [points.clone()],
        |_, _| Ok(()),
    )
    .unwrap();
    assert_eq!(restored.history().cursor, 0);
    assert_eq!(cursor, 1);

    let output = tempfile::tempdir().unwrap();
    let preserve_destination = output.path().join("bake-preserve");
    let compact_destination = output.path().join("bake-compact");
    let preserve_meta = pensieve_application::delivery::deliver(
        &replay_source(),
        &replay,
        &replayed,
        pensieve_application::delivery::Format::Bake {
            asset: 999,
            mode: pensieve_application::delivery::BakeMode::PreserveMask,
        },
        &preserve_destination,
        &Default::default(),
    )
    .unwrap();
    let compact_meta = pensieve_application::delivery::deliver(
        &replay_source(),
        &replay,
        &replayed,
        pensieve_application::delivery::Format::Bake {
            asset: 1000,
            mode: pensieve_application::delivery::BakeMode::CompactLogicalDeleted,
        },
        &compact_destination,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(preserve_meta.source_stable_ids.len(), 4);
    assert_eq!(compact_meta.source_stable_ids.len(), 2);
    assert_ne!(
        std::fs::metadata(preserve_destination.join("gaussians.f32"))
            .unwrap()
            .len(),
        std::fs::metadata(compact_destination.join("gaussians.f32"))
            .unwrap()
            .len()
    );
    let (preserve_points, preserve_reopened) =
        pensieve_application::delivery::reopen(&preserve_destination, AssetId(999)).unwrap();
    let (compact_points, compact_reopened) =
        pensieve_application::delivery::reopen(&compact_destination, AssetId(1000)).unwrap();
    assert_eq!(preserve_points.parameters().len(), 4);
    assert_eq!(compact_points.parameters().len(), 2);
    assert_eq!(preserve_reopened.source, preserve_meta.source);
    assert_eq!(compact_reopened.source, compact_meta.source);
    assert_eq!(
        preserve_reopened.source_stable_ids,
        preserve_meta.source_stable_ids
    );
    assert_eq!(
        compact_reopened.source_stable_ids,
        compact_meta.source_stable_ids
    );
}

fn replay_source() -> AssetPoints {
    AssetPoints::fresh(AssetId(253), model()).unwrap()
}

#[test]
fn phase2_k4_k5_k6_studio_default_darkroom_offscreen_metal() {
    if std::env::var_os("PENSIEVE_PHASE2_STUDIO_METAL_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "phase2_k4_k5_k6_studio_default_darkroom_offscreen_metal",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("PENSIEVE_PHASE2_STUDIO_METAL_CHILD", "1")
            .output()
            .unwrap();
        println!("{}", String::from_utf8_lossy(&result.stdout));
        eprintln!("{}", String::from_utf8_lossy(&result.stderr));
        assert!(result.status.success());
        return;
    }
    app::top_metal_frames(|desktop, root| {
        desktop.drop_model(write_model(root));
        for _ in 0..8 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        let scene_row = desktop
            .labels
            .iter()
            .rev()
            .find(|(label, _)| label.starts_with("#3  phase2-k4-k5-k6.ply"))
            .map(|(_, position)| *position)
            .expect("imported model scene row");
        desktop.click(scene_row);
        desktop.draw(vec![]);
        assert_healthy(desktop);
        assert_eq!(
            desktop.native.app.input.as_ref().unwrap().context.focus,
            Focus::Tree
        );
        let node = desktop.native.app.phase2_active_node().unwrap();
        assert!(desktop.native.app.viewer.eye_visible(node));
        desktop.press(Key::V, false);
        assert_healthy(desktop);
        assert!(!desktop.native.app.viewer.eye_visible(node));
        let restore_visibility = i18n::text("scene.restore_all_visibility", Language::En).unwrap();
        desktop.label(restore_visibility);
        desktop.click(desktop.label(restore_visibility));
        desktop.draw(vec![]);
        assert_healthy(desktop);
        assert!(desktop.native.app.viewer.eye_visible(node));

        select_all(desktop);
        desktop.click(desktop.label("Edit"));
        for _ in 0..5 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        desktop.draw(vec![Event::PointerMoved(eframe::egui::pos2(1250., 800.))]);
        assert_healthy(desktop);
        desktop.draw(vec![Event::PointerMoved(eframe::egui::pos2(1250., 800.))]);
        for _ in 0..8 {
            desktop.draw(vec![Event::MouseWheel {
                unit: eframe::egui::MouseWheelUnit::Point,
                delta: eframe::egui::vec2(0., -640.),
                phase: eframe::egui::TouchPhase::Move,
                modifiers: eframe::egui::Modifiers::NONE,
            }]);
            assert_healthy(desktop);
        }
        desktop.draw(vec![]);
        assert_healthy(desktop);
        for label in ["Color correction", "Opacity adjustment", "Noise removal"] {
            for _ in 0..4 {
                desktop.draw(vec![Event::MouseWheel {
                    unit: eframe::egui::MouseWheelUnit::Point,
                    delta: eframe::egui::vec2(0., -640.),
                    phase: eframe::egui::TouchPhase::Move,
                    modifiers: eframe::egui::Modifiers::NONE,
                }]);
                assert_healthy(desktop);
            }
            let position = desktop
                .labels
                .iter()
                .rev()
                .find(|(current, _)| current == label)
                .map(|(_, position)| *position)
                .unwrap_or_else(|| panic!("missing modifier entry {label}"));
            desktop.click(position);
            assert_healthy(desktop);
            for _ in 0..3 {
                desktop.draw(vec![]);
                assert_healthy(desktop);
            }
        }
        assert!(matches!(
            desktop
                .native
                .app
                .phase2_modifier_value(node, pensieve_scene::modifiers::ModifierId(1)),
            Some(pensieve_scene::modifiers::Modifier::ColorCorrection(_))
        ));
        assert!(matches!(
            desktop
                .native
                .app
                .phase2_modifier_value(node, pensieve_scene::modifiers::ModifierId(2)),
            Some(pensieve_scene::modifiers::Modifier::OpacityAdjustment(_))
        ));
        assert!(matches!(
            desktop
                .native
                .app
                .phase2_modifier_value(node, pensieve_scene::modifiers::ModifierId(3)),
            Some(pensieve_scene::modifiers::Modifier::NoiseRemoval(_))
        ));
        assert!(desktop.has(i18n::text("edit.quick_color", Language::En).unwrap()));
        desktop
            .native
            .app
            .phase2_set_editor_selection(
                node,
                std::iter::once(pensieve_scene::StablePointId(1)).collect(),
            )
            .expect("select hide target");
        desktop.native.app.phase2_execute_command(Command::Hide);
        desktop
            .native
            .app
            .phase2_set_editor_selection(
                node,
                std::iter::once(pensieve_scene::StablePointId(2)).collect(),
            )
            .expect("select delete target");
        desktop.native.app.phase2_execute_command(Command::Delete);
        for _ in 0..4 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        desktop.draw(vec![Event::PointerMoved(eframe::egui::pos2(1250., 800.))]);
        for _ in 0..12 {
            desktop.draw(vec![Event::MouseWheel {
                unit: eframe::egui::MouseWheelUnit::Point,
                delta: eframe::egui::vec2(0., -640.),
                phase: eframe::egui::TouchPhase::Move,
                modifiers: eframe::egui::Modifiers::NONE,
            }]);
            assert_healthy(desktop);
        }
        assert!(desktop.has(i18n::text("edit.modifier_restore_visibility", Language::En).unwrap()));
        let nodes_before_restore = desktop.native.app.phase2_modifier_nodes(node);
        let visibility_before_restore = nodes_before_restore
            .iter()
            .filter(|entry| matches!(entry.modifier, Modifier::Hide | Modifier::LogicalDelete))
            .count();
        assert_eq!(visibility_before_restore, 2);
        let restore_id = nodes_before_restore
            .iter()
            .find(|entry| matches!(entry.modifier, Modifier::Hide | Modifier::LogicalDelete))
            .map(|entry| entry.id)
            .expect("visibility modifier to restore");
        let card_label = format!("#{}", restore_id.0);
        let card_index = desktop
            .labels
            .iter()
            .position(|(label, _)| label == &card_label)
            .expect("visibility modifier card");
        let restore_position = desktop
            .labels
            .iter()
            .skip(card_index + 1)
            .find(|(label, position)| {
                label == i18n::text("edit.modifier_restore_visibility", Language::En).unwrap()
                    && position.y >= desktop.labels[card_index].1.y
            })
            .map(|(_, position)| *position)
            .expect("visibility restore control");
        desktop.click(restore_position);
        for _ in 0..4 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        let nodes_after_restore = desktop.native.app.phase2_modifier_nodes(node);
        assert!(
            nodes_after_restore
                .iter()
                .filter(|entry| matches!(entry.modifier, Modifier::Hide | Modifier::LogicalDelete))
                .count()
                <= visibility_before_restore
        );
        assert!(
            nodes_after_restore
                .iter()
                .any(|entry| matches!(entry.modifier, Modifier::ColorCorrection(_)))
        );
        assert!(i18n::text("edit.quick_color", Language::En).is_some());
        desktop.click(desktop.label(i18n::text("edit.modifier_bake", Language::En).unwrap()));
        desktop.draw(vec![]);
        for _ in 0..2 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        assert!(desktop.has(i18n::text("export.preserve_mask", Language::En).unwrap()));
        assert!(desktop.has(i18n::text("export.compact_deleted", Language::En).unwrap()));
        desktop.click(desktop.label(i18n::text("export.compact_deleted", Language::En).unwrap()));
        desktop.click(desktop.label(i18n::text("edit.modifier_bake", Language::En).unwrap()));
        desktop.press(Key::Escape, false);
        desktop.draw(vec![]);
        assert_healthy(desktop);

        for key in [
            "edit.modifier_ev",
            "edit.modifier_temperature",
            "edit.modifier_bias",
            "edit.modifier_contrast",
            "edit.modifier_saturation",
            "edit.modifier_opacity_scale",
            "edit.modifier_offset",
            "scene.restore_all_visibility",
            "scene.select_points_before_delete",
            "edit.quick_color",
            "edit.modifier_restore_visibility",
        ] {
            assert!(
                i18n::text(key, Language::En).is_some(),
                "missing i18n key {key}"
            );
            assert!(
                i18n::text(key, Language::Zh).is_some(),
                "missing i18n key {key}"
            );
        }
        desktop.click(desktop.label("Clean"));
        desktop.draw(vec![]);
        if desktop.native.app.input.as_ref().unwrap().context.mode != Mode::Clean {
            desktop.click(desktop.label("Clean"));
        }
        for _ in 0..3 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        desktop.press(Key::C, false);
        assert_healthy(desktop);
        assert_eq!(
            desktop.native.app.input.as_ref().unwrap().context.mode,
            Mode::Clean
        );
        assert_eq!(
            desktop.native.app.phase2_selection_tool(),
            SelectionTool::Color
        );
        desktop.press(Key::Escape, false);
        assert_healthy(desktop);
        desktop.click(desktop.label("Edit"));
        for _ in 0..3 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        desktop.native.app.input.as_mut().unwrap().context.read_only = true;
        desktop.press(Key::Delete, false);
        assert_healthy(desktop);
        assert_eq!(
            desktop.native.app.test_notice(),
            Some(i18n::text("scene.edit_read_only", Language::En).unwrap())
        );
        desktop.native.app.input.as_mut().unwrap().context.read_only = false;
        desktop.press(Key::Delete, false);
        assert_healthy(desktop);
        assert_eq!(
            desktop.native.app.test_notice(),
            Some(i18n::text("scene.select_points_before_delete", Language::En).unwrap())
        );
        desktop.click(desktop.label("Scene"));
        for _ in 0..2 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        desktop.click(desktop.label("Export"));
        for _ in 0..2 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        desktop.label("Preserve mask");
        desktop.label("Compact export and strip logically deleted points");
        desktop.label("Logical-delete output mode");
        desktop.press(Key::Escape, false);
        desktop.draw(vec![Event::PointerMoved(eframe::egui::pos2(1250., 500.))]);
        assert_healthy(desktop);
        desktop
            .native
            .app
            .viewer
            .gpu()
            .handles()
            .wait(None)
            .unwrap();
    });
    let host = Gpu::global_cpu_ledger().unwrap().snapshot();
    let gpu = Gpu::global_ledger().unwrap().snapshot();
    assert_eq!(
        (host.active, host.reserved, gpu.active, gpu.reserved),
        (0, 0, 0, 0),
        "Host/GPU four-ledger did not drain"
    );
}
