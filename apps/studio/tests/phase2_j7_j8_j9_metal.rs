#![cfg(target_os = "macos")]

//! Release Metal closeout coverage for J7, J8 and J9. The first test drives
//! the same offscreen ClickViewport used by Studio's darkroom shell. The
//! second boots the actual Studio shell and verifies the default Clean route.

#[allow(dead_code)]
mod support {
    use eframe::{egui, wgpu};
    include!("../../../crates/pensieve-ui/tests/support/selection.rs");
}

use eframe::egui::{Event, Key, Modifiers};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::opacity_select::{OpacitySelectQuery, select_cpu};
use pensieve_studio::input::Action;
use pensieve_ui::{commands::Mode, selection::ClickAction};
use std::{thread::sleep, time::Duration};
use support::{Harness, label};

#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

fn model() -> PackedGaussians {
    let logits = [f32::NEG_INFINITY, -2.1972246, 0., f32::INFINITY];
    let transforms = (0..logits.len())
        .flat_map(|row| [row as f32 * 0.5, 0., 2., 1., 0., 0., 0., -4., -4., -4.])
        .collect();
    PackedGaussians::from_parts(4, 1, transforms, vec![0.; 12], logits.to_vec()).unwrap()
}

fn click_label(h: &mut Harness, text: &str) {
    let pos = label(&h.ready().0, text);
    h.draw(support::click(pos)).unwrap();
}

#[test]
fn phase2_j7_j8_j9_selection_contract_offscreen_metal() {
    let parameters = model();
    let visible = [true; 4];
    let cpu = select_cpu(&parameters, &visible, OpacitySelectQuery::new(0.5, 0.5)).unwrap();
    assert_eq!(cpu.count(), 1);
    assert_eq!(cpu.words(), &[1 << 2]);

    let mut h = Harness::new(&parameters);
    h.control("Opacity");
    h.tool.set_opacity_range(0.5, 0.5);
    h.ready();
    sleep(Duration::from_millis(100));
    click_label(&mut h, "Apply selection");
    for _ in 0..8 {
        sleep(Duration::from_millis(10));
        h.ready();
        if h.tool.last_record().is_some() {
            break;
        }
    }
    assert!(matches!(
        h.tool.last_record().map(|record| &record.action),
        Some(ClickAction::Opacity { query, .. }) if query == &OpacitySelectQuery::new(0.5, 0.5)
    ));
    h.assert_ids(support::A, &[3]);

    h.control("Outlier");
    h.tool.set_outlier_query(0.1, 1);
    click_label(&mut h, "Apply selection");
    for _ in 0..20 {
        sleep(Duration::from_millis(10));
        h.ready();
        if matches!(
            h.tool.last_record().map(|record| &record.action),
            Some(ClickAction::Outlier { .. })
        ) {
            break;
        }
    }
    assert!(matches!(
        h.tool.last_record().map(|record| &record.action),
        Some(ClickAction::Outlier { .. })
    ));
    h.assert_ids(support::A, &[1, 2, 3, 4]);

    let before = h.tool.selected_ids(support::A);
    h.tool.toggle_isolate();
    assert_eq!(h.tool.selected_ids(support::A), before);
    h.tool.invert_selection(&h.gpu, support::A).unwrap();
    assert!(h.tool.can_undo());
    h.tool.undo_selection(&h.gpu, support::A).unwrap();
    assert_eq!(h.tool.selected_ids(support::A), before);
    h.finish();
}

#[test]
fn phase2_j7_j8_j9_studio_default_darkroom_offscreen_metal() {
    if std::env::var_os("PENSIEVE_PHASE2_STUDIO_METAL_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "phase2_j7_j8_j9_studio_default_darkroom_offscreen_metal",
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
        desktop.scene_fixture(root);
        desktop.native.app.mark_scene_saved();
        assert!(!desktop.native.app.exit_dirty());
        desktop.draw(
            [
                Event::Key {
                    key: Key::Num2,
                    physical_key: Some(Key::Num2),
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
                Event::Key {
                    key: Key::Num2,
                    physical_key: Some(Key::Num2),
                    pressed: false,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
            ]
            .to_vec(),
        );
        for _ in 0..6 {
            desktop.draw(vec![]);
        }
        assert_eq!(
            desktop.native.app.input.as_ref().unwrap().context.mode,
            Mode::Clean
        );
        assert!(
            desktop
                .native
                .app
                .input
                .as_ref()
                .unwrap()
                .deliveries
                .iter()
                .all(|delivery| !matches!(delivery.action, Some(Action::Disabled(..))))
        );
    });
}
