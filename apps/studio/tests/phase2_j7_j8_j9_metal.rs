#![cfg(target_os = "macos")]

//! Release Metal closeout coverage through the default darkroom Studio shell.
//! The test deliberately uses the production Native<Studio> offscreen frame
//! path, including shell dispatch, selection widgets, GPU presentation, and
//! modal confirmation handling.

use eframe::egui::{Event, Key, Modifiers};
use pensieve_ui::{
    commands::{Command, Mode},
    i18n::{self, Language},
    selection::ClickAction,
};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    thread::sleep,
    time::Duration,
};

#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

fn write_model(root: &Path) -> PathBuf {
    let path = root.join("phase2-j7-j8-j9.ply");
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
    let rows: [[f32; 4]; 4] = [
        [-0.75, -0.25, 2.0, -4.0],
        [-0.25, 0.25, 2.0, -2.1972246],
        [0.25, -0.25, 2.0, 0.0],
        [0.75, 0.25, 2.0, 4.0],
    ];
    for [x, y, z, opacity] in rows {
        for value in [
            x, y, z, 1.0, 0.0, 0.0, 0.0, -4.0, -4.0, -4.0, opacity, 1.0, 0.0, 0.0,
        ] {
            bytes.extend(value.to_le_bytes());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    path
}

fn settle(desktop: &mut app::Desktop) {
    for _ in 0..8 {
        desktop.draw(vec![]);
    }
}

fn key(desktop: &mut app::Desktop, key: Key, command: bool) {
    desktop.draw(
        [true, false]
            .map(|pressed| Event::Key {
                key,
                physical_key: Some(key),
                pressed,
                repeat: false,
                modifiers: if command {
                    Modifiers::COMMAND
                } else {
                    Modifiers::NONE
                },
            })
            .to_vec(),
    );
}

fn select_all(desktop: &mut app::Desktop) {
    desktop
        .native
        .app
        .phase2_execute_command(Command::Rectangle);
    settle(desktop);
    let rect = desktop.native.app.sampled.unwrap().0;
    desktop.drag(
        rect.left_top() + eframe::egui::vec2(8., 8.),
        rect.right_bottom() - eframe::egui::vec2(8., 8.),
    );
    settle(desktop);
}

fn selected(desktop: &app::Desktop) -> BTreeSet<pensieve_scene::StablePointId> {
    desktop
        .native
        .app
        .phase2_selection_snapshot()
        .map(|(_, ids, _, _, _)| ids)
        .unwrap_or_default()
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
        let model = write_model(root);
        desktop.drop_model(model);
        settle(desktop);
        assert!(desktop.native.app.viewer.preview().is_some());
        desktop.native.app.mark_scene_saved();
        assert!(!desktop.native.app.exit_dirty());

        key(desktop, Key::Num2, false);
        settle(desktop);
        assert_eq!(
            desktop.native.app.input.as_ref().unwrap().context.mode,
            Mode::Clean
        );

        // J7. A changed opacity range leaves the candidate preview empty for
        // 80 ms, then computes once on the default shell's presented frame.
        desktop.native.app.phase2_execute_command(Command::Opacity);
        settle(desktop);
        desktop.native.app.phase2_set_opacity_range(0.5, 0.5);
        desktop.draw(vec![]);
        assert!(desktop.native.app.phase2_preview_ids().unwrap().is_empty());
        sleep(Duration::from_millis(100));
        desktop.draw(vec![]);
        assert_eq!(
            desktop.native.app.phase2_preview_ids().unwrap(),
            [pensieve_scene::StablePointId(3)].into_iter().collect()
        );
        desktop.native.app.phase2_apply_opacity();
        desktop.draw(vec![]);
        settle(desktop);
        assert!(matches!(
            desktop
                .native
                .app
                .phase2_last_record()
                .map(|record| record.action),
            Some(ClickAction::Opacity { .. })
        ));
        assert_eq!(
            selected(desktop),
            [pensieve_scene::StablePointId(3)].into_iter().collect()
        );
        assert!(!desktop.native.app.exit_dirty());

        let old_selection = selected(desktop);
        desktop.native.app.phase2_set_opacity_range(1.0, 1.0);
        desktop.draw(vec![]);
        assert!(desktop.native.app.phase2_preview_ids().unwrap().is_empty());
        sleep(Duration::from_millis(100));
        desktop.draw(vec![]);
        assert!(desktop.native.app.phase2_preview_ids().unwrap().is_empty());

        desktop.native.app.phase2_set_opacity_range(0.0, 1.0);
        desktop.draw(vec![]);
        assert!(desktop.native.app.phase2_preview_ids().unwrap().is_empty());
        sleep(Duration::from_millis(100));
        desktop.draw(vec![]);
        assert_eq!(desktop.native.app.phase2_preview_ids().unwrap().len(), 4);
        desktop.native.app.phase2_apply_opacity();
        desktop.draw(vec![]);
        settle(desktop);
        let all = selected(desktop);
        assert_eq!(all.len(), 4);
        assert!(all.is_superset(&old_selection));

        // Selection-only history is clean and remains GPU-backed through
        // invert, undo, and redo.
        desktop.native.app.phase2_execute_command(Command::Invert);
        settle(desktop);
        assert!(selected(desktop).is_empty());
        desktop.native.app.phase2_execute_command(Command::Undo);
        settle(desktop);
        assert_eq!(selected(desktop), all);
        desktop.native.app.phase2_execute_command(Command::Redo);
        settle(desktop);
        assert!(selected(desktop).is_empty());
        assert!(!desktop.native.app.exit_dirty());

        // J8. The running/cancel controls are bilingual, Escape cancels the
        // worker, and an empty result keeps the old selection.
        select_all(desktop);
        let old_selection = selected(desktop);
        assert_eq!(old_selection.len(), 4);
        desktop.native.app.phase2_execute_command(Command::Outlier);
        settle(desktop);
        desktop.native.app.phase2_set_outlier_query(0.0001, 100);
        desktop.native.app.phase2_trigger_special_apply();
        desktop.draw(vec![]);
        desktop.language(Language::Zh);
        desktop.draw(vec![]);
        assert!(i18n::text("selection.outlier_running", Language::Zh).is_some());
        assert!(i18n::text("selection.outlier_cancel", Language::Zh).is_some());
        let cancel_label = i18n::text("selection.outlier_cancel", Language::Zh).unwrap();
        if desktop.has(cancel_label) {
            desktop.click(desktop.label(cancel_label));
        }
        settle(desktop);
        assert_eq!(selected(desktop), old_selection);
        desktop.native.app.phase2_trigger_special_apply();
        desktop.draw(vec![]);
        desktop.native.app.phase2_set_outlier_query(0.0002, 100);
        desktop.draw(vec![]);
        if desktop.has(cancel_label) {
            key(desktop, Key::Escape, false);
        }
        settle(desktop);
        assert_eq!(selected(desktop), old_selection);
        desktop.language(Language::En);
        settle(desktop);
        assert!(i18n::text("selection.outlier_empty", Language::En).is_some());
        assert!(i18n::text("selection.outlier_empty", Language::Zh).is_some());

        // J9. Isolate is a view transaction. It survives selection clearing,
        // and I can leave it with zero selected points without dirtying the
        // document.
        desktop.native.app.phase2_execute_command(Command::Isolate);
        settle(desktop);
        assert!(desktop.native.app.phase2_selection_snapshot().unwrap().2);
        key(desktop, Key::Escape, false);
        settle(desktop);
        assert!(selected(desktop).is_empty());
        assert!(desktop.native.app.phase2_selection_snapshot().unwrap().2);
        desktop.native.app.phase2_execute_command(Command::Undo);
        settle(desktop);
        assert_eq!(selected(desktop), all);
        desktop.native.app.phase2_execute_command(Command::Redo);
        settle(desktop);
        assert!(selected(desktop).is_empty());
        desktop.native.app.phase2_execute_command(Command::Isolate);
        settle(desktop);
        assert!(!desktop.native.app.phase2_selection_snapshot().unwrap().2);
        assert!(!desktop.native.app.exit_dirty());

        // Hide and logical delete clear the live GPU selection as one editor
        // transaction. Undo restores both the modifier and the old selection.
        key(desktop, Key::Escape, false);
        settle(desktop);
        assert!(selected(desktop).is_empty());
        desktop.native.app.phase2_execute_command(Command::Opacity);
        settle(desktop);
        desktop.native.app.phase2_set_opacity_range(0.5, 0.5);
        sleep(Duration::from_millis(100));
        desktop.draw(vec![]);
        desktop.native.app.phase2_apply_opacity();
        desktop.draw(vec![]);
        settle(desktop);
        let before_hide = selected(desktop);
        assert_eq!(before_hide.len(), 1, "selection before hide");
        desktop.native.app.phase2_execute_command(Command::Hide);
        settle(desktop);
        assert!(selected(desktop).is_empty());
        desktop.native.app.phase2_execute_command(Command::Undo);
        settle(desktop);
        assert_eq!(selected(desktop), before_hide);
        desktop.native.app.phase2_execute_command(Command::Redo);
        settle(desktop);
        assert!(selected(desktop).is_empty());
        key(desktop, Key::Escape, false);
        settle(desktop);
        select_all(desktop);
        assert!(selected(desktop).len() >= 3, "visible points after hide");

        // DLG-18 uses the production confirmation modal. Cancel keeps the
        // selection and document unchanged, while confirmation performs the
        // all-visible-points operation and a document undo restores it.
        assert!(i18n::text("selection.delete_all_title", Language::En).is_some());
        assert!(i18n::text("selection.delete_all_title", Language::Zh).is_some());
        assert!(i18n::text("selection.delete_all_cancel", Language::En).is_some());
        assert!(i18n::text("selection.delete_all_confirm", Language::Zh).is_some());
        assert!(!desktop.has("Task failed"));
        let visible_after_hide: BTreeSet<_> = all.difference(&before_hide).copied().collect();
        desktop
            .native
            .app
            .phase2_restore_selection(visible_after_hide.clone());
        settle(desktop);
        let before_delete_all = selected(desktop);
        assert_eq!(before_delete_all, visible_after_hide);
        let dirty_before_confirmation = desktop.native.app.exit_dirty();
        key(desktop, Key::Delete, false);
        desktop.draw(vec![]);
        assert!(desktop.has("Delete all"));
        assert!(desktop.has("Confirm deleting all points"));
        desktop.click(desktop.label("Cancel"));
        settle(desktop);
        assert_eq!(selected(desktop), before_delete_all);
        assert_eq!(desktop.native.app.exit_dirty(), dirty_before_confirmation);

        let stale_selection = selected(desktop);
        desktop.native.app.phase2_reject_stale_delete_confirmation();
        settle(desktop);
        assert_eq!(selected(desktop), stale_selection);
        assert_eq!(
            desktop.native.app.phase2_warning(),
            Some("selection.confirm_stale")
        );
        assert!(!desktop.has("Delete all"));
        desktop.click(desktop.label("Close"));
        settle(desktop);

        desktop
            .native
            .app
            .phase2_restore_selection(visible_after_hide.clone());
        settle(desktop);
        assert_eq!(selected(desktop), before_delete_all);
        key(desktop, Key::Delete, false);
        desktop.click(desktop.label("Delete all"));
        settle(desktop);
        assert!(selected(desktop).is_empty());
        desktop.native.app.phase2_execute_command(Command::Undo);
        settle(desktop);
        assert_eq!(selected(desktop), before_delete_all);
    });
}
