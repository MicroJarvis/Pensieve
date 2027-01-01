#![cfg(target_os = "macos")]

//! Release Metal coverage for the Phase 2 spatial and color selection pack.
//! The first test uses the real ClickViewport fixture, while the second boots
//! the default Studio shell through the same offscreen Metal harness used by
//! the production tests.

#[allow(dead_code)]
mod support {
    use eframe::{egui, wgpu};
    include!("../../../crates/pensieve-ui/tests/support/selection.rs");
}

use eframe::egui::{self, Event, Key, Modifiers};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{BoxSelectQuery, SphereSelectQuery};
use pensieve_scene::InstanceState;
use pensieve_ui::{
    commands::Command,
    i18n::Language,
    selection::{ClickAction, SelectionPanel},
};
use support::{Harness, button};

#[cfg(target_os = "macos")]
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

fn model() -> PackedGaussians {
    let rows = [
        [-0.5_f32, 0., 2.],
        [0.0, 0., 2.],
        [0.5, 0., 2.],
        [0., 0.5, 2.],
    ];
    let transforms = rows
        .into_iter()
        .flat_map(|[x, y, z]| [x, y, z, 1., 0., 0., 0., -4., -4., -4.])
        .collect();
    PackedGaussians::from_parts(4, 1, transforms, vec![0.25; 12], vec![2.; 4]).unwrap()
}

fn direct_world_query_commit_and_cancel() {
    let mut h = Harness::new(&model());
    h.tool.set_language(Language::Zh);
    let (output, _) = h.ready();
    assert!(output.shapes.iter().any(|shape| {
        matches!(&shape.shape, egui::Shape::Text(text) if text.galley.text() == "球体")
    }));
    h.tool.set_language(Language::En);

    h.control("Sphere");
    h.tool
        .set_sphere(SphereSelectQuery {
            center: [0.; 3],
            radius: 0.75,
        })
        .unwrap();
    h.ready();
    let record_before = h.tool.last_record().cloned();
    let center = h.pos(64.5, 64.5);
    h.draw(vec![
        Event::PointerMoved(center),
        button(center, true),
        Event::PointerMoved(center + egui::vec2(8., 0.)),
        button(center + egui::vec2(8., 0.), false),
    ])
    .unwrap();
    h.draw(vec![Event::Key {
        key: Key::Escape,
        physical_key: Some(Key::Escape),
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    }])
    .unwrap();
    assert_eq!(h.tool.last_record().cloned(), record_before);

    h.tool
        .set_box(BoxSelectQuery {
            corner_a: [-1.; 3],
            corner_b: [1.; 3],
        })
        .unwrap();
    h.control("Box");
    h.ready();
    h.draw(vec![Event::Key {
        key: Key::Enter,
        physical_key: Some(Key::Enter),
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    }])
    .unwrap();
    h.ready();
    assert!(matches!(
        h.tool.last_record().map(|record| &record.action),
        Some(ClickAction::Box { state, .. }) if *state == InstanceState::default()
    ));
    assert!(h.tool.can_undo());
    h.finish();
}

#[test]
fn phase2_j4_j5_j6_color_sample_contract() {
    let mut panel = SelectionPanel::default();
    assert!(panel.set_color_from_rgba([255, 128, 0, 255]).is_ok());
    assert!(panel.set_color_from_rgba([0, 0, 0, 0]).is_err());
    assert!(panel.take_sample_error().is_some());
}

#[test]
fn phase2_j4_j5_j6_selection_offscreen_metal() {
    direct_world_query_commit_and_cancel();
}

#[test]
fn phase2_j4_j5_j6_studio_offscreen_metal() {
    if std::env::var_os("PENSIEVE_PHASE2_STUDIO_METAL_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "phase2_j4_j5_j6_studio_offscreen_metal",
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
        use pensieve_studio::input::Action;
        desktop.scene_fixture(root);
        desktop.native.app.mark_scene_saved();
        desktop.draw(vec![]);
        assert!(!desktop.native.app.exit_dirty());
        let send_key = |desktop: &mut app::Desktop, key: Key| {
            desktop.draw(vec![Event::Key {
                key,
                physical_key: Some(key),
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }]);
            desktop.draw(vec![Event::Key {
                key,
                physical_key: Some(key),
                pressed: false,
                repeat: false,
                modifiers: Modifiers::NONE,
            }]);
        };
        for (key, command) in [
            (Key::U, Command::Sphere),
            (Key::P, Command::Box),
            (Key::C, Command::Color),
        ] {
            send_key(desktop, key);
            assert!(
                desktop
                    .native
                    .app
                    .input
                    .as_ref()
                    .unwrap()
                    .deliveries
                    .iter()
                    .any(|delivery| matches!(
                        delivery.action,
                        Some(Action::Command(ref intent)) if intent.command == command
                    ))
            );
        }
    });
}
