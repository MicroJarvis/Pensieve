#![cfg(target_os = "macos")]

//! Release Metal coverage for the Phase 2 K4/K5/K6 pack. The contract cases
//! exercise the production scene evaluator, document history and delivery
//! publisher. The shell case boots the default darkroom through Native<Studio>
//! and checks the inspector and export entry points on the real Metal path.

#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

use eframe::egui::{Event, Id, Key, Modifiers};
use pensieve_editor::document::{Document, Instance, Kind, Node, Scene};
use pensieve_editor::{ModifierAdjustment, ModifierNode, ModifierScope};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::Gpu;
use pensieve_io::sog;
use pensieve_scene::modifiers::{
    ColorCorrection, Modifier, ModifierEvaluator, ModifierId, OpacityAdjustment, OutlierQuery,
};
use pensieve_scene::{AssetId, AssetPoints};
use pensieve_ui::commands::{Command, Focus, Mode};
use pensieve_ui::i18n::{self, Language};
use pensieve_ui::selection::SelectionTool;
use pensieve_ui::theme;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn settle(desktop: &mut app::Desktop) {
    desktop.draw(vec![]);
    desktop.draw(vec![]);
}

fn press_with_modifiers(desktop: &mut app::Desktop, key: Key, modifiers: Modifiers) {
    desktop.draw(
        [true, false]
            .map(|pressed| Event::Key {
                key,
                physical_key: Some(key),
                pressed,
                repeat: false,
                modifiers,
            })
            .to_vec(),
    );
}

fn wait_for_export(desktop: &mut app::Desktop) {
    let start = Instant::now();
    while desktop.native.app.export_active() {
        assert!(start.elapsed() < Duration::from_secs(45));
        desktop.draw(vec![]);
        assert_healthy(desktop);
    }
    settle(desktop);
    assert_healthy(desktop);
}

fn set_export_path(desktop: &mut app::Desktop, path: &Path) {
    let edit = desktop
        .ctx
        .read_response(Id::new("export.path"))
        .unwrap()
        .rect;
    desktop.click(edit.center());
    desktop.draw(vec![Event::Text(path.display().to_string())]);
    settle(desktop);
    assert_eq!(
        Path::new(&desktop.native.app.export.as_ref().unwrap().draft.path),
        path
    );
}

fn export_sog_v3(desktop: &mut app::Desktop, path: &Path, preserve_mask: bool) {
    desktop.click(desktop.label("Export"));
    settle(desktop);
    assert!(desktop.has("Export 3DGS model"));
    let mode = if preserve_mask {
        i18n::text("export.preserve_mask", Language::En).unwrap()
    } else {
        i18n::text("export.compact_deleted", Language::En).unwrap()
    };
    desktop.click(desktop.label(mode));
    set_export_path(desktop, path);
    desktop.click(desktop.label("Start export"));
    wait_for_export(desktop);
    assert!(path.is_file(), "export must write {}", path.display());
}

fn packed_parameter_bytes(model: &PackedGaussians) -> Vec<u8> {
    model
        .transforms()
        .iter()
        .chain(model.sh())
        .chain(model.opacity_logits())
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn assert_packed_close(actual: &PackedGaussians, expected: &PackedGaussians) {
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.sh_count(), expected.sh_count());
    for (actual, expected) in actual
        .transforms()
        .iter()
        .chain(actual.sh())
        .chain(actual.opacity_logits())
        .zip(
            expected
                .transforms()
                .iter()
                .chain(expected.sh())
                .chain(expected.opacity_logits()),
        )
    {
        assert!((actual - expected).abs() <= 1e-2, "{actual} != {expected}");
    }
}

fn modifier_number_position(desktop: &app::Desktop, field: &str) -> eframe::egui::Pos2 {
    let field_index = desktop
        .labels
        .iter()
        .rposition(|(label, _)| label == field)
        .unwrap_or_else(|| {
            panic!(
                "missing modifier field {field}; labels={:?}",
                desktop.labels
            )
        });
    let field_position = desktop.labels[field_index].1;
    desktop
        .labels
        .iter()
        .skip(field_index + 1)
        .find(|(label, position)| {
            label.parse::<f32>().is_ok()
                && position.y > field_position.y
                && position.y < field_position.y + 36.
                && (position.x - field_position.x).abs() < 80.
        })
        .map(|(_, position)| *position)
        .unwrap_or_else(|| panic!("missing numeric control for {field}"))
}

fn reveal_modifier_field(desktop: &mut app::Desktop, field: &str) {
    for direction in [640., -640.] {
        for _ in 0..12 {
            if desktop.labels.iter().any(|(label, _)| label == field) {
                return;
            }
            desktop.draw(vec![Event::PointerMoved(eframe::egui::pos2(1250., 800.))]);
            desktop.draw(vec![Event::MouseWheel {
                unit: eframe::egui::MouseWheelUnit::Point,
                delta: eframe::egui::vec2(0., direction),
                phase: eframe::egui::TouchPhase::Move,
                modifiers: eframe::egui::Modifiers::NONE,
            }]);
            assert_healthy(desktop);
        }
    }
    panic!(
        "missing modifier field {field}; labels={:?}",
        desktop.labels
    );
}

fn reveal_label(desktop: &mut app::Desktop, label: &str) {
    for direction in [640., -640.] {
        for _ in 0..12 {
            if desktop.has(label) {
                return;
            }
            desktop.draw(vec![Event::PointerMoved(eframe::egui::pos2(1250., 800.))]);
            desktop.draw(vec![Event::MouseWheel {
                unit: eframe::egui::MouseWheelUnit::Point,
                delta: eframe::egui::vec2(0., direction),
                phase: eframe::egui::TouchPhase::Move,
                modifiers: eframe::egui::Modifiers::NONE,
            }]);
            assert_healthy(desktop);
        }
    }
    panic!("missing label {label}; labels={:?}", desktop.labels);
}

fn edit_modifier_number(desktop: &mut app::Desktop, field: &str, value: &str) {
    reveal_modifier_field(desktop, field);
    let position = modifier_number_position(desktop, field) + eframe::egui::vec2(-25., -12.);
    desktop.click(position);
    desktop.draw(vec![]);
    desktop.draw(vec![Event::Text(value.to_owned())]);
    desktop.draw(vec![
        Event::Key {
            key: Key::Enter,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: eframe::egui::Modifiers::NONE,
        },
        Event::Key {
            key: Key::Enter,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers: eframe::egui::Modifiers::NONE,
        },
    ]);
    for _ in 0..4 {
        desktop.draw(vec![]);
        assert_healthy(desktop);
    }
}

fn sampled_parameter_bytes(desktop: &app::Desktop) -> Vec<u8> {
    desktop
        .native
        .app
        .sampled_request
        .as_ref()
        .and_then(|request| request.evaluated())
        .map(|scene| scene.parameter_bytes())
        .expect("displayed evaluated frame")
}

fn last_label_position(desktop: &app::Desktop, label: &str) -> eframe::egui::Pos2 {
    desktop
        .labels
        .iter()
        .rfind(|(current, _)| current == label)
        .map(|(_, position)| *position)
        .unwrap_or_else(|| panic!("missing label {label}"))
}

fn card_control_position(desktop: &app::Desktop, card: &str, control: &str) -> eframe::egui::Pos2 {
    let card_index = desktop
        .labels
        .iter()
        .position(|(label, _)| label == card)
        .unwrap_or_else(|| panic!("missing modifier card {card}"));
    let card_y = desktop.labels[card_index].1.y;
    desktop
        .labels
        .iter()
        .skip(card_index + 1)
        .find(|(label, position)| label == control && position.y >= card_y)
        .map(|(_, position)| *position)
        .unwrap_or_else(|| panic!("missing modifier control {control} for {card}"))
}

fn replay_document_root(points: std::sync::Arc<AssetPoints>, nodes: &[ModifierNode]) -> Vec<u8> {
    let version = points.version();
    let scene = Scene {
        id: version.asset.0,
        nodes: vec![Node::new(
            1,
            None,
            "Model",
            Kind::Instance(Instance::new(version)),
        )],
        selected: Some(1),
        preview: Some(1),
        ..Default::default()
    };
    let mut document = Document::new(scene, [points.clone()]).unwrap();
    let target = document.target(1).unwrap();
    for node in nodes {
        document
            .modify(ModifierAdjustment::Add {
                target,
                node: node.clone(),
                merge_key: None,
            })
            .unwrap();
    }
    let history = document.history().clone();
    let mut restored =
        Document::restore_checked(document.root().clone(), history, [points], |_, _| Ok(()))
            .unwrap();
    restored.evaluate(1).unwrap().parameter_bytes()
}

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

fn write_sh4_sog(root: &Path) -> PathBuf {
    let path = root.join("phase2-k4-k5-k6-sh4.sog");
    let model = PackedGaussians::from_parts(
        1,
        25,
        vec![0., 0., 2., 1., 0., 0., 0., -4., -4., -4.],
        vec![0.1; 25 * 3],
        vec![0.],
    )
    .unwrap();
    std::fs::write(&path, sog::encode(&model, Default::default()).unwrap()).unwrap();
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
        let model_path = write_model(root);
        let recovery_source = root.join("phase2-k4-k5-k6-budget.ply");
        std::fs::copy(&model_path, &recovery_source).unwrap();
        desktop.native.app.test_arm_real_budget_load();
        desktop.draw(vec![]);
        assert_eq!(
            desktop.native.app.viewer.gpu().ledger().budget(),
            pensieve_gpu::Budget::Custom(pensieve_gpu::Budget::STARTUP_BYTES)
        );
        desktop
            .native
            .app
            .test_queue_real_budget_load(recovery_source.clone());
        for _ in 0..120 {
            desktop.draw(vec![]);
            if desktop.has("Import budget recovery") {
                break;
            }
        }
        assert!(desktop.has("Import budget recovery"));
        assert!(desktop.has("Retry import") && desktop.has("Close"));
        desktop.click(desktop.label("Pro 8G"));
        for _ in 0..12 {
            desktop.draw(vec![]);
            if desktop.native.app.viewer.gpu().ledger().budget() == pensieve_gpu::Budget::Pro {
                break;
            }
        }
        assert_eq!(
            desktop.native.app.viewer.gpu().ledger().budget(),
            pensieve_gpu::Budget::Pro
        );
        desktop.click(desktop.label("Retry import"));
        for _ in 0..180 {
            desktop.draw(vec![]);
            if desktop
                .native
                .app
                .viewer
                .asset_cards()
                .iter()
                .any(|card| card.name == "phase2-k4-k5-k6-budget.ply" && card.points == 4)
            {
                break;
            }
        }
        assert!(
            desktop
                .native
                .app
                .viewer
                .asset_cards()
                .iter()
                .any(|card| { card.name == "phase2-k4-k5-k6-budget.ply" && card.points == 4 })
        );
        desktop.native.app.test_detach_selected_for_reclaim();
        desktop.drop_model(model_path);
        for _ in 0..8 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        let scene_row = desktop
            .labels
            .iter()
            .rev()
            .find(|(label, _)| label.starts_with('#') && label.contains("phase2-k4-k5-k6.ply"))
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
        let source_version = desktop.native.app.viewer.target(node).unwrap().expected;
        let hidden_duplicate = desktop
            .native
            .app
            .viewer
            .instantiate(source_version, pensieve_application::viewer::SCENE_ROOT)
            .unwrap();
        desktop
            .native
            .app
            .viewer
            .set_view_visibility(hidden_duplicate, false)
            .unwrap();
        desktop.native.app.viewer.select(node).unwrap();
        desktop.draw(vec![]);
        assert_healthy(desktop);
        assert!(!desktop.native.app.viewer.eye_visible(hidden_duplicate));
        let hidden_filtered_sources = desktop.native.app.export_sources();
        assert_eq!(hidden_filtered_sources.scene.points, 4);
        assert_eq!(hidden_filtered_sources.current.points, 4);
        assert_eq!(hidden_filtered_sources.selected.points, 4);
        desktop.press(Key::V, false);
        assert_healthy(desktop);
        assert!(!desktop.native.app.viewer.eye_visible(node));
        let restore_visibility = i18n::text("scene.restore_all_visibility", Language::En).unwrap();
        desktop.click(desktop.label(restore_visibility));
        desktop.draw(vec![]);
        assert_healthy(desktop);
        assert!(desktop.native.app.viewer.eye_visible(node));
        desktop
            .native
            .app
            .viewer
            .set_view_visibility(hidden_duplicate, false)
            .unwrap();
        desktop.draw(vec![]);
        assert!(!desktop.native.app.viewer.eye_visible(hidden_duplicate));
        let source_parameters = desktop
            .native
            .app
            .viewer
            .resolve(source_version)
            .unwrap()
            .points()
            .parameters()
            .clone();
        let source_parameter_bytes = packed_parameter_bytes(&source_parameters);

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
        let (restore_id, restore_modifier) = nodes_before_restore
            .iter()
            .find_map(|entry| {
                matches!(entry.modifier, Modifier::Hide)
                    .then_some((entry.id, entry.modifier.clone()))
            })
            .expect("visibility modifier to restore");
        let survivor = nodes_before_restore
            .iter()
            .find(|entry| {
                entry.id != restore_id
                    && matches!(entry.modifier, Modifier::Hide | Modifier::LogicalDelete)
            })
            .map(|entry| (entry.id, entry.modifier.clone()))
            .expect("second visibility modifier");
        let card_label = format!("#{}", restore_id.0);
        let card_index = desktop
            .labels
            .iter()
            .rposition(|(label, _)| label == &card_label)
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
        let restore_position = restore_position + eframe::egui::vec2(-70., -12.);
        desktop.click(restore_position);
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        let restore_clicked =
            desktop.native.app.phase2_modifier_nodes(node).len() < nodes_before_restore.len();
        assert!(
            restore_clicked,
            "restore visibility control must remove its target"
        );
        for _ in 0..4 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        let nodes_after_restore = desktop.native.app.phase2_modifier_nodes(node);
        let visibility_after_restore = nodes_after_restore
            .iter()
            .filter(|entry| matches!(entry.modifier, Modifier::Hide | Modifier::LogicalDelete))
            .count();
        assert_eq!(visibility_after_restore, 1);
        assert!(
            !nodes_after_restore
                .iter()
                .any(|entry| entry.id == restore_id)
        );
        assert_eq!(nodes_before_restore.len() - nodes_after_restore.len(), 1);
        assert!(nodes_after_restore.iter().any(|entry| {
            entry.id == survivor.0 && entry.modifier == survivor.1 && entry.id != restore_id
        }));
        assert!(matches!(restore_modifier, Modifier::Hide));
        assert!(
            nodes_after_restore
                .iter()
                .any(|entry| matches!(entry.modifier, Modifier::ColorCorrection(_)))
        );
        let displayed_before_k4 = sampled_parameter_bytes(desktop);
        let color_before_k4 = desktop
            .native
            .app
            .phase2_modifier_value(node, pensieve_scene::modifiers::ModifierId(1))
            .expect("color correction before K4 edit");
        let history_before_k4 = desktop
            .native
            .app
            .phase2_editor_history_cursor()
            .expect("K4 history cursor");
        edit_modifier_number(
            desktop,
            &i18n::text("edit.modifier_ev", Language::En).unwrap(),
            "1.25",
        );
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(history_before_k4 + 1)
        );
        assert_ne!(
            desktop
                .native
                .app
                .phase2_modifier_value(node, pensieve_scene::modifiers::ModifierId(1)),
            Some(color_before_k4.clone())
        );
        let displayed_after_ev = sampled_parameter_bytes(desktop);
        assert_ne!(displayed_after_ev, displayed_before_k4);
        let history_after_ev = desktop.native.app.phase2_editor_history_cursor().unwrap();
        edit_modifier_number(
            desktop,
            &i18n::text("edit.modifier_temperature", Language::En).unwrap(),
            "-0.50",
        );
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(history_after_ev + 1)
        );
        let displayed_after_temperature = sampled_parameter_bytes(desktop);
        assert_ne!(displayed_after_temperature, displayed_after_ev);
        let opacity_before_k4 = desktop
            .native
            .app
            .phase2_modifier_value(node, pensieve_scene::modifiers::ModifierId(2))
            .expect("opacity adjustment before K4 edit");
        let history_after_temperature = desktop.native.app.phase2_editor_history_cursor().unwrap();
        edit_modifier_number(
            desktop,
            &i18n::text("edit.modifier_opacity_scale", Language::En).unwrap(),
            "0.50",
        );
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(history_after_temperature + 1)
        );
        assert_ne!(
            desktop
                .native
                .app
                .phase2_modifier_value(node, pensieve_scene::modifiers::ModifierId(2)),
            Some(opacity_before_k4.clone())
        );
        let displayed_after_opacity = sampled_parameter_bytes(desktop);
        assert_ne!(displayed_after_opacity, displayed_after_temperature);
        let esc_history = desktop.native.app.phase2_editor_history_cursor().unwrap();
        let esc_value = desktop
            .native
            .app
            .phase2_modifier_value(node, pensieve_scene::modifiers::ModifierId(1))
            .expect("color correction before Esc");
        let esc_frame = sampled_parameter_bytes(desktop);
        let bias_position = modifier_number_position(
            desktop,
            &i18n::text("edit.modifier_bias", Language::En).unwrap(),
        ) + eframe::egui::vec2(-25., -12.);
        desktop.draw(vec![Event::PointerMoved(bias_position)]);
        desktop.draw(vec![Event::PointerButton {
            pos: bias_position,
            pressed: true,
            button: eframe::egui::PointerButton::Primary,
            modifiers: eframe::egui::Modifiers::NONE,
        }]);
        desktop.draw(vec![Event::PointerButton {
            pos: bias_position,
            pressed: false,
            button: eframe::egui::PointerButton::Primary,
            modifiers: eframe::egui::Modifiers::NONE,
        }]);
        desktop.draw(vec![Event::Text("0.75".into())]);
        desktop.press(Key::Escape, false);
        for _ in 0..4 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(esc_history)
        );
        assert_eq!(
            desktop
                .native
                .app
                .phase2_modifier_value(node, pensieve_scene::modifiers::ModifierId(1)),
            Some(esc_value)
        );
        assert_eq!(sampled_parameter_bytes(desktop), esc_frame);
        assert!(i18n::text("edit.quick_color", Language::En).is_some());
        desktop
            .native
            .app
            .phase2_set_editor_selection(node, std::collections::BTreeSet::new())
            .expect("clear selection for global K5 modifier");
        for _ in 0..6 {
            desktop.draw(vec![Event::MouseWheel {
                unit: eframe::egui::MouseWheelUnit::Point,
                delta: eframe::egui::vec2(0., -640.),
                phase: eframe::egui::TouchPhase::Move,
                modifiers: eframe::egui::Modifiers::NONE,
            }]);
            assert_healthy(desktop);
        }
        let opacity_label = i18n::text("edit.modifier_opacity", Language::En).unwrap();
        desktop.click(last_label_position(desktop, opacity_label));
        for _ in 0..4 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        let nodes_after_global_add = desktop.native.app.phase2_modifier_nodes(node);
        let global_opacity = nodes_after_global_add
            .iter()
            .filter(|entry| {
                entry.id != pensieve_scene::modifiers::ModifierId(2)
                    && matches!(entry.modifier, Modifier::OpacityAdjustment(_))
            })
            .max_by_key(|entry| entry.id)
            .expect("global opacity modifier");
        assert_eq!(global_opacity.scope, ModifierScope::All);
        let global_id = global_opacity.id;
        edit_modifier_number(
            desktop,
            &i18n::text("edit.modifier_opacity_scale", Language::En).unwrap(),
            "0.25",
        );
        let bytes_before_reorder = sampled_parameter_bytes(desktop);
        let order_before_reorder = desktop
            .native
            .app
            .phase2_modifier_nodes(node)
            .into_iter()
            .map(|entry| entry.id)
            .collect::<Vec<_>>();
        let mut moved = false;
        for _ in 0..nodes_after_global_add.len() {
            let current = desktop.native.app.phase2_modifier_nodes(node);
            let new_index = current
                .iter()
                .position(|entry| entry.id == global_id)
                .expect("global modifier order");
            let old_index = current
                .iter()
                .position(|entry| entry.id == pensieve_scene::modifiers::ModifierId(2))
                .expect("existing opacity order");
            if new_index <= old_index {
                break;
            }
            let move_up = card_control_position(
                desktop,
                &format!("#{}", global_id.0),
                &i18n::text("edit.modifier_up", Language::En).unwrap(),
            );
            desktop.draw(vec![Event::PointerMoved(move_up)]);
            desktop.draw(vec![Event::PointerButton {
                pos: move_up,
                pressed: true,
                button: eframe::egui::PointerButton::Primary,
                modifiers: eframe::egui::Modifiers::NONE,
            }]);
            desktop.draw(vec![Event::PointerButton {
                pos: move_up,
                pressed: false,
                button: eframe::egui::PointerButton::Primary,
                modifiers: eframe::egui::Modifiers::NONE,
            }]);
            for _ in 0..3 {
                desktop.draw(vec![]);
                assert_healthy(desktop);
            }
            let changed_order = desktop
                .native
                .app
                .phase2_modifier_nodes(node)
                .iter()
                .map(|entry| entry.id)
                .collect::<Vec<_>>()
                != current.iter().map(|entry| entry.id).collect::<Vec<_>>();
            if changed_order {
                moved = true;
                break;
            }
        }
        assert!(moved, "global modifier must move through the live UI");
        assert!(desktop.native.app.phase2_sampled_has_evaluated());
        let bytes_after_reorder = sampled_parameter_bytes(desktop);
        let order_after_reorder = desktop
            .native
            .app
            .phase2_modifier_nodes(node)
            .into_iter()
            .map(|entry| entry.id)
            .collect::<Vec<_>>();
        assert_ne!(order_after_reorder, order_before_reorder);
        assert_eq!(bytes_after_reorder, bytes_before_reorder);
        let replay_target = desktop.native.app.viewer.target(node).unwrap();
        let replay_host = desktop
            .native
            .app
            .viewer
            .resolve(replay_target.expected)
            .unwrap();
        let replay_points = std::sync::Arc::new(
            AssetPoints::fresh(
                replay_target.expected.asset,
                replay_host.points().parameters().clone(),
            )
            .unwrap(),
        );
        let replay_nodes = desktop.native.app.phase2_modifier_nodes(node);
        assert_eq!(
            bytes_after_reorder,
            replay_document_root(replay_points, &replay_nodes),
            "Document::root replay must match the displayed reordered stack"
        );
        let preserve_export = root.join("phase2-k4-k5-k6-preserve.sog");
        let compact_export = root.join("phase2-k4-k5-k6-compact.sog");
        export_sog_v3(desktop, &preserve_export, true);
        let preserve_model = sog::read(&preserve_export).unwrap().model;
        assert_eq!(preserve_model.len(), 4);
        export_sog_v3(desktop, &compact_export, false);
        let compact_model = sog::read(&compact_export).unwrap().model;
        assert_eq!(compact_model.len(), 3);
        assert_ne!(
            packed_parameter_bytes(&preserve_model),
            packed_parameter_bytes(&compact_model)
        );
        let stack_enabled = i18n::text("edit.modifier_stack_enabled", Language::En).unwrap();
        reveal_label(desktop, stack_enabled);
        desktop.click(last_label_position(desktop, stack_enabled));
        for _ in 0..5 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        assert_eq!(sampled_parameter_bytes(desktop), source_parameter_bytes);
        let disabled_export = root.join("phase2-k4-k5-k6-disabled.sog");
        export_sog_v3(desktop, &disabled_export, false);
        let disabled_model = sog::read(&disabled_export).unwrap().model;
        assert_eq!(disabled_model.len(), 4);
        assert_packed_close(&disabled_model, &source_parameters);
        reveal_label(desktop, stack_enabled);
        desktop.click(last_label_position(desktop, stack_enabled));
        for _ in 0..5 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        assert_ne!(sampled_parameter_bytes(desktop), source_parameter_bytes);
        desktop.click(desktop.label("Export"));
        settle(desktop);
        desktop.click(desktop.label(i18n::text("export.compact_deleted", Language::En).unwrap()));
        set_export_path(desktop, &compact_export);
        desktop.click(desktop.label("Start export"));
        settle(desktop);
        assert!(desktop.has("Confirm target overwrite"));
        assert!(desktop.has("Confirm overwrite"));
        desktop.click(desktop.label("Confirm overwrite"));
        wait_for_export(desktop);
        assert!(compact_export.is_file());
        let bake_label = i18n::text("edit.modifier_bake", Language::En).unwrap();
        reveal_label(desktop, bake_label);
        desktop.click(last_label_position(desktop, bake_label));
        settle(desktop);
        let preserve_mode = i18n::text("export.preserve_mask", Language::En).unwrap();
        let compact_mode = i18n::text("export.compact_deleted", Language::En).unwrap();
        assert!(desktop.has(preserve_mode));
        assert!(desktop.has(compact_mode));
        let pre_bake_source = desktop.native.app.viewer.target(node).unwrap().expected;
        let pre_bake_nodes = desktop.native.app.phase2_modifier_nodes(node);
        let pre_bake_frame = desktop
            .native
            .app
            .sampled_request
            .as_ref()
            .and_then(|request| request.evaluated())
            .expect("pre-bake evaluated frame");
        assert_eq!(pre_bake_frame.ids().len(), 4);
        assert_eq!(
            pre_bake_frame
                .logical_deleted()
                .expect("logical delete mask")
                .iter()
                .filter(|deleted| **deleted)
                .count(),
            1
        );
        desktop.click(last_label_position(desktop, preserve_mode));
        desktop.click(last_label_position(desktop, bake_label));
        for _ in 0..8 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        let preserve_version = desktop.native.app.viewer.target(node).unwrap().expected;
        assert_ne!(preserve_version, pre_bake_source);
        let preserve_host = desktop.native.app.viewer.resolve(preserve_version).unwrap();
        let preserve_points = preserve_host.points();
        assert_eq!(preserve_points.parameters().len(), 4);
        assert!(
            preserve_points
                .masks()
                .get(pensieve_scene::Mask::Visibility, 0)
                .unwrap()
        );
        assert!(desktop.native.app.phase2_modifier_nodes(node).is_empty());
        assert_eq!(
            desktop
                .native
                .app
                .viewer
                .asset_lineage(preserve_version)
                .unwrap(),
            vec![pre_bake_source]
        );
        assert!(matches!(
            desktop
                .native
                .app
                .viewer
                .versions()
                .get(&preserve_version.asset)
                .unwrap()
                .origin,
            pensieve_application::viewer::Origin::Bake { .. }
        ));
        let after_preserve_cursor = desktop.native.app.scene_bridge.cursor();
        assert!(after_preserve_cursor > 0);

        desktop.press(Key::Z, true);
        for _ in 0..6 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        assert_eq!(
            desktop.native.app.viewer.target(node).unwrap().expected,
            pre_bake_source
        );
        assert_eq!(
            desktop.native.app.phase2_modifier_nodes(node),
            pre_bake_nodes
        );
        assert!(desktop.native.app.scene_bridge.redo_len() > 0);
        press_with_modifiers(desktop, Key::Z, Modifiers::COMMAND | Modifiers::SHIFT);
        for _ in 0..6 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        assert_eq!(
            desktop.native.app.viewer.target(node).unwrap().expected,
            preserve_version
        );
        assert!(desktop.native.app.phase2_modifier_nodes(node).is_empty());
        assert_eq!(
            desktop.native.app.scene_bridge.cursor(),
            after_preserve_cursor
        );

        desktop.press(Key::Z, true);
        for _ in 0..6 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        assert_eq!(
            desktop.native.app.viewer.target(node).unwrap().expected,
            pre_bake_source
        );
        assert_eq!(
            desktop.native.app.phase2_modifier_nodes(node),
            pre_bake_nodes
        );
        reveal_label(desktop, bake_label);
        desktop.click(last_label_position(desktop, bake_label));
        settle(desktop);
        assert!(desktop.has(preserve_mode) && desktop.has(compact_mode));
        desktop.click(last_label_position(desktop, compact_mode));
        desktop.click(last_label_position(desktop, bake_label));
        for _ in 0..8 {
            desktop.draw(vec![]);
            assert_healthy(desktop);
        }
        let compact_version = desktop.native.app.viewer.target(node).unwrap().expected;
        assert_ne!(compact_version, pre_bake_source);
        assert_ne!(compact_version, preserve_version);
        assert_eq!(
            desktop
                .native
                .app
                .viewer
                .resolve(compact_version)
                .unwrap()
                .points()
                .parameters()
                .len(),
            3
        );
        assert!(desktop.native.app.phase2_modifier_nodes(node).is_empty());
        assert_eq!(
            desktop
                .native
                .app
                .viewer
                .asset_lineage(compact_version)
                .unwrap(),
            vec![pre_bake_source]
        );
        assert!(matches!(
            desktop
                .native
                .app
                .viewer
                .versions()
                .get(&compact_version.asset)
                .unwrap()
                .origin,
            pensieve_application::viewer::Origin::Bake { .. }
        ));

        let sh4_path = write_sh4_sog(root);
        desktop.drop_model(sh4_path);
        let sh4_row = desktop
            .labels
            .iter()
            .rev()
            .find(|(label, _)| label.contains("phase2-k4-k5-k6-sh4.sog"))
            .map(|(_, position)| *position)
            .expect("SH4 scene row");
        desktop.click(sh4_row);
        settle(desktop);
        assert_eq!(
            desktop.native.app.viewer.selected_asset().unwrap().sh_count,
            25
        );
        desktop.click(desktop.label("Export"));
        settle(desktop);
        let sog_v2 = "SOG v2   .sog\nLegacy engines · Up to SH3";
        desktop.click(desktop.label(sog_v2));
        settle(desktop);
        let sh4_notice = i18n::text("export.v2_sh4", Language::En).unwrap();
        assert!(desktop.has(sh4_notice));
        assert_eq!(desktop.colors(sh4_notice)[0].1, theme::DANGER);
        desktop.press(Key::Escape, false);
        settle(desktop);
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
        desktop.press(Key::Escape, false);
        desktop.draw(vec![Event::PointerMoved(eframe::egui::pos2(1250., 500.))]);
        assert_healthy(desktop);
        desktop
            .native
            .app
            .test_trigger_budget_recovery(recovery_source.clone(), true);
        desktop.draw(vec![]);
        desktop.draw(vec![]);
        assert!(desktop.has("Import budget recovery"));
        desktop.click(desktop.label("Retry import"));
        let retry = desktop.native.app.test_budget_recovery_snapshot().unwrap();
        assert!(retry.0 && retry.1 && retry.2 == 1 && retry.3);
        desktop.click(last_label_position(desktop, "Close"));
        for _ in 0..3 {
            desktop.draw(vec![]);
        }
        assert!(
            desktop
                .native
                .app
                .test_budget_recovery_snapshot()
                .is_none_or(|snapshot| !snapshot.0)
        );
        desktop
            .native
            .app
            .test_trigger_budget_recovery(recovery_source, true);
        desktop.draw(vec![]);
        desktop.draw(vec![]);
        assert!(desktop.has("Import budget recovery"));
        assert!(desktop.has("Retry import") && desktop.has("Close"));
        desktop.click(last_label_position(desktop, "Close"));
        for _ in 0..3 {
            desktop.draw(vec![]);
        }
        assert!(
            desktop
                .native
                .app
                .test_budget_recovery_snapshot()
                .is_none_or(|snapshot| !snapshot.0)
        );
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
