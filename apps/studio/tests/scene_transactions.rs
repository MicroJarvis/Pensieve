//! C4 scene transactions through native Metal frames.

#[cfg(target_os = "macos")]
use app::scene_bridge;
#[cfg(not(target_os = "macos"))]
#[path = "../src/scene_bridge.rs"]
#[allow(dead_code)]
mod scene_bridge;

#[test]
fn scene_bridge_reports_non_destructive_injected_failure() {
    assert_eq!(
        scene_bridge::SceneBridgeError::InjectedFailure.to_string(),
        "scene transaction publish was rejected"
    );
}

#[test]
fn c4_scene_actions_and_catalog_are_bilingual() {
    use pensieve_ui::{i18n, scene};

    i18n::validate_catalog().unwrap();
    for key in [
        "scene.rename_invalid",
        "scene.rename_protected",
        "scene.drag_ghost",
        "scene.menu.import_model_hint",
    ] {
        assert!(
            i18n::text(key, i18n::Language::Zh).is_some(),
            "missing zh {key}"
        );
        assert!(
            i18n::text(key, i18n::Language::En).is_some(),
            "missing en {key}"
        );
    }
    assert!(scene::menu_enabled(
        scene::MenuAction::ImportModel,
        false,
        false
    ));
    assert!(!scene::menu_enabled(
        scene::MenuAction::ImportModel,
        true,
        false
    ));
}

#[cfg(target_os = "macos")]
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

#[cfg(target_os = "macos")]
#[test]
fn c4_native_scene_transactions() {
    use eframe::egui::{Event, Key, Modifiers, PointerButton, vec2};
    use pensieve_application::viewer::{AssetId, SceneNodeId};
    use pensieve_studio::dialogs::Outcome;
    use pensieve_ui::commands::Focus;
    use pensieve_ui::i18n::{self, Language};
    let button = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    let redo = || {
        [true, false]
            .map(|pressed| Event::Key {
                key: Key::Z,
                physical_key: Some(Key::Z),
                pressed,
                repeat: false,
                modifiers: Modifiers::COMMAND | Modifiers::SHIFT,
            })
            .to_vec()
    };
    let state = |s: &app::Studio| {
        (
            s.viewer.scene_state().unwrap(),
            s.scene_bridge.cursor(),
            s.scene_bridge.redo_len(),
            s.exit_dirty(),
        )
    };
    let ledger = |s: &app::Studio| {
        let host = s.assets.cpu_ledger().snapshot();
        let gpu = s.viewer.gpu().ledger().snapshot();
        (host.active, host.reserved, gpu.active, gpu.reserved)
    };
    let mut ledgers = None;
    app::top_metal_frames(|d, root| {
        d.scene_fixture(root);
        d.draw(vec![]);
        let file = root.join("shell.ply");
        let bytes = std::fs::read(&file).unwrap();
        let model = "#3  shell.ply";
        let asset = AssetId(1);
        ledgers = Some((
            d.native.app.assets.cpu_ledger().clone(),
            d.native.app.viewer.gpu().ledger().clone(),
        ));
        assert_eq!(d.native.app.scene_bridge.cursor(), 1);
        d.press(Key::Z, true);
        d.draw(vec![]);
        assert_eq!(d.native.app.scene_bridge.cursor(), 0);
        assert_eq!(
            d.native
                .app
                .viewer
                .gpu()
                .asset_holders(asset)
                .unwrap()
                .histories,
            1
        );
        d.draw(redo());
        d.draw(vec![]);
        d.label(model);
        assert_eq!(
            d.native
                .app
                .viewer
                .gpu()
                .asset_holders(asset)
                .unwrap()
                .histories,
            0
        );
        d.native.app.mark_scene_saved();
        let clean = state(&d.native.app);
        assert!(!clean.3);
        d.native.app.test_picker = Some((Outcome::Cancelled, vec![]));
        d.click(d.label("+ Import"));
        d.draw(vec![]);
        d.draw(vec![]);
        let filter = &d.native.app.test_picker.as_ref().unwrap().1;
        for ext in ["ply", "sog", "pensieve", "png", "jpg", "mp4", "mov"] {
            assert!(filter.iter().any(|e| e == ext));
        }
        assert_eq!(state(&d.native.app), clean);
        d.open_menu(d.label(model));
        d.choose("Import model");
        d.draw(vec![]);
        assert_eq!(state(&d.native.app), clean);
        println!(
            "C4 picker {filter:?} cancelled without mutation",
            filter = d.native.app.test_picker.as_ref().unwrap().1
        );
        d.click(d.label("+ New group"));
        d.draw(vec![]);
        d.draw(vec![]);
        assert_eq!(d.native.app.scene_draft(), Some("Group 1"));
        assert_eq!(d.native.app.scene_bridge.cursor(), 2);
        d.draw(vec![Event::Text("Branch".into())]);
        assert_eq!(d.native.app.scene_draft(), Some("Branch"));
        d.snapshot("c4-rename");
        d.press(Key::Enter, false);
        d.draw(vec![]);
        let group = "#4  Branch";
        d.label(group);
        assert_eq!(d.native.app.scene_bridge.cursor(), 3);
        assert!(d.native.app.exit_dirty());
        let saved = state(&d.native.app);
        d.press(Key::F2, false);
        d.draw(vec![]);
        assert_eq!(d.native.app.scene_draft(), Some("Branch"));
        d.draw(vec![Event::Text("draft".into())]);
        d.press(Key::Delete, false);
        d.press(Key::Z, true);
        d.press(Key::Escape, false);
        d.draw(vec![]);
        assert_eq!(state(&d.native.app), saved);
        for (language, value) in [
            (Language::Zh, "  ".into()),
            (Language::En, "界".repeat(129)),
        ] {
            d.language(language);
            d.press(Key::Enter, false);
            d.draw(vec![]);
            d.draw(vec![]);
            assert!(d.native.app.scene_draft().is_some());
            d.draw(vec![Event::Text(value)]);
            d.press(Key::Enter, false);
            d.draw(vec![]);
            assert_eq!(
                d.native.app.notice.as_deref(),
                i18n::text("scene.rename_invalid", language)
            );
            assert_eq!(state(&d.native.app), saved);
            d.press(Key::Escape, false);
            d.draw(vec![]);
        }
        d.open_menu(d.label(group));
        d.choose("Rename");
        d.draw(vec![]);
        d.draw(vec![Event::Text("Forest".into())]);
        d.click(d.label(model));
        assert_eq!(
            d.native.app.input.as_ref().unwrap().context.focus,
            Focus::Tree
        );
        d.draw(vec![]);
        d.draw(vec![]);
        let group = "#4  Forest";
        d.label(group);
        assert_eq!(d.native.app.scene_bridge.cursor(), 4);
        d.double_click(d.label(group));
        d.draw(vec![]);
        assert_eq!(d.native.app.scene_draft(), Some("Forest"));
        d.press(Key::Escape, false);
        d.draw(vec![]);
        println!(
            "C4 rename double-click, Enter, F2, menu, select-all, blur, L1, bilingual rejection"
        );
        let source = d.label(model);
        let target = d.label(group);
        let before = state(&d.native.app);
        d.drag(d.label("#1  Models"), target);
        d.draw(vec![]);
        assert_eq!(state(&d.native.app), before);
        d.native.app.input.as_mut().unwrap().context.read_only = true;
        d.drag(source, target);
        d.draw(vec![]);
        d.native.app.input.as_mut().unwrap().context.read_only = false;
        assert_eq!(state(&d.native.app), before);
        for escape in [true, false] {
            d.draw(vec![Event::PointerMoved(source), button(source, true)]);
            d.draw(vec![Event::PointerMoved(target)]);
            if escape {
                d.press(Key::Escape, false);
            } else {
                d.draw(vec![Event::PointerMoved(target + vec2(450., 0.))]);
            }
            d.draw(vec![Event::PointerMoved(target), button(target, false)]);
            d.draw(vec![]);
            assert_eq!(state(&d.native.app), before);
        }
        d.draw(vec![Event::PointerMoved(source), button(source, true)]);
        d.draw(vec![Event::PointerMoved(source + vec2(4., 0.))]);
        assert!(!d.has("Move: shell.ply"));
        d.draw(vec![Event::PointerMoved(target)]);
        d.label("Move: shell.ply");
        d.snapshot("c4-drag");
        d.draw(vec![button(target, false)]);
        d.draw(vec![]);
        assert_eq!(
            d.native.app.viewer.project().unwrap().nodes()[&SceneNodeId(3)].parent,
            Some(SceneNodeId(4))
        );
        let moved = state(&d.native.app);
        assert_eq!(moved.1, 5);
        d.drag(d.label(group), d.label(model));
        d.draw(vec![]);
        assert_eq!(state(&d.native.app), moved);
        d.press(Key::Z, true);
        d.draw(vec![]);
        assert_eq!(state(&d.native.app).0, before.0);
        d.draw(redo());
        d.draw(vec![]);
        assert_eq!(state(&d.native.app), moved);
        d.open_menu(d.label(group));
        d.choose("Delete  ·  Del");
        d.draw(vec![]);
        assert_eq!(d.native.app.scene_bridge.cursor(), 6);
        assert_eq!(d.native.app.viewer.project().unwrap().nodes().len(), 2);
        assert!(
            d.native
                .app
                .viewer
                .project()
                .unwrap()
                .assets()
                .contains_key(&asset)
        );
        assert_eq!(std::fs::read(&file).unwrap(), bytes);
        assert_eq!(
            d.native
                .app
                .viewer
                .gpu()
                .asset_holders(asset)
                .unwrap()
                .histories,
            1
        );
        d.press(Key::Z, true);
        d.draw(vec![]);
        assert_eq!(state(&d.native.app).0, moved.0);
        assert_eq!(
            d.native
                .app
                .viewer
                .gpu()
                .asset_holders(asset)
                .unwrap()
                .histories,
            0
        );
        println!(
            "C4 tree legal, root, cycle, read-only, Esc, outside, subtree delete and last reference undo"
        );
        d.native.app.mark_scene_saved();
        let stable = state(&d.native.app);
        let balance = ledger(&d.native.app);
        d.native.app.scene_bridge.fail_next_publish_for_tests();
        d.draw(redo());
        assert_eq!(
            d.native.app.notice.as_deref(),
            Some("scene transaction publish was rejected")
        );
        assert_eq!(state(&d.native.app), stable);
        assert_eq!(ledger(&d.native.app), balance);
        for undo in [true, false] {
            d.native.app.notice = None;
            d.draw(vec![]);
            d.native.app.scene_bridge.fail_next_publish_for_tests();
            if undo {
                d.press(Key::Z, true);
            } else {
                d.click(d.label("+ New group"));
            }
            d.draw(vec![]);
            assert_eq!(
                d.native.app.notice.as_deref(),
                Some("scene transaction publish was rejected")
            );
            assert_eq!(state(&d.native.app), stable);
            assert_eq!(ledger(&d.native.app), balance);
        }
        d.native.app.notice = None;
        d.draw(vec![]);
        // The dialog completion goes through the production job queue and loader.
        d.native.app.test_picker = Some((Outcome::Selected(file.clone()), vec![]));
        d.click(d.label("+ Import"));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while d.native.app.viewer.versions().len() != 2 {
            assert!(std::time::Instant::now() < deadline);
            d.draw(vec![]);
        }
        d.draw(vec![]);
        assert_eq!(d.native.app.scene_bridge.cursor(), 6);
        assert_eq!(d.native.app.scene_bridge.redo_len(), 0);
        for id in [asset, AssetId(2)] {
            assert_eq!(
                d.native
                    .app
                    .viewer
                    .gpu()
                    .asset_status(id)
                    .unwrap()
                    .references,
                1
            );
            assert_eq!(
                d.native.app.viewer.gpu().asset_holders(id).unwrap().total(),
                0
            );
        }
        let second = "#5  shell.ply";
        let start = d.label(second);
        let end = d.label(model) - vec2(0., 4.);
        d.draw(vec![Event::PointerMoved(start), button(start, true)]);
        d.draw(vec![Event::PointerMoved(end)]);
        d.snapshot("c4-reorder");
        d.draw(vec![button(end, false)]);
        d.draw(vec![]);
        assert_eq!(d.native.app.scene_bridge.cursor(), 7);
        assert!(d.label(second).y < d.label(model).y);
        d.press(Key::Z, true);
        d.draw(vec![]);
        assert!(d.label(second).y > d.label(model).y);
        d.draw(redo());
        d.draw(vec![]);
        assert!(d.label(second).y < d.label(model).y);
        // Both children inherit visibility without losing their own local flags.
        d.click(eframe::egui::pos2(50., d.label(group).y));
        d.draw(vec![]);
        assert!(
            d.native
                .app
                .viewer
                .rows()
                .iter()
                .filter(|r| matches!(r.id.0, 3 | 5))
                .all(|r| r.visible && !r.effective)
        );
        assert!(
            d.native
                .app
                .viewer
                .request([64, 64])
                .unwrap()
                .asset()
                .is_none()
        );
        d.press(Key::Z, true);
        d.draw(vec![]);
        assert!(
            d.native
                .app
                .viewer
                .rows()
                .iter()
                .filter(|r| matches!(r.id.0, 3 | 5))
                .all(|r| r.visible && !r.effective)
        );
        assert_eq!(d.native.app.scene_bridge.cursor(), 6);
        d.native.app.viewer.restore_all_view_visibility();
        d.draw(vec![]);
        assert!(d.native.app.viewer.rows().iter().all(|r| r.effective));
        d.native.app.mark_scene_saved();
        let stable = state(&d.native.app);
        let balance = ledger(&d.native.app);
        for upload in [false, true] {
            let gpu = d.native.app.viewer.gpu().ledger().clone();
            let reserved = if upload {
                let available =
                    gpu.budget().bytes() - gpu.snapshot().active - gpu.snapshot().reserved;
                Some(gpu.reserve(available).unwrap())
            } else {
                d.native.app.scene_bridge.fail_next_publish_for_tests();
                None
            };
            d.click(d.label("+ Import"));
            while if upload {
                !d.has("Import budget recovery")
            } else {
                !d.has("Task failed")
            } {
                assert!(std::time::Instant::now() < deadline);
                d.draw(vec![]);
            }
            if upload {
                assert!(!d.has("View reason"), "budget failure belongs to DLG-07");
            }
            drop(reserved);
            d.draw(vec![]);
            d.snapshot(if upload {
                "c4-upload-failed"
            } else {
                "c4-bind-failed"
            });
            d.click(d.label("Close"));
            d.draw(vec![]);
            d.draw(vec![]);
            assert_eq!(
                d.native
                    .app
                    .load
                    .as_ref()
                    .unwrap()
                    .progress()
                    .result
                    .unwrap()
                    .is_err(),
                upload
            );
            assert_eq!(state(&d.native.app), stable);
            assert_eq!(d.native.app.viewer.versions().len(), 2);
            assert_eq!(ledger(&d.native.app), balance);
            println!(
                "C4 GPU upload={upload} atomic import rejection, clean, ledger={balance:?} cursor={}",
                stable.1
            );
        }
        for name in ["frame.JPG", "clip.MOV"] {
            d.native.app.test_picker = Some((Outcome::Selected(root.join(name)), vec![]));
            d.click(d.label("+ Import"));
            d.draw(vec![]);
            d.draw(vec![]);
            d.draw(vec![]);
            d.click(d.label("Close"));
            d.draw(vec![]);
            d.draw(vec![]);
            d.label("+ Import");
            assert_eq!(state(&d.native.app), stable);
        }
        d.native.app.test_picker = Some((Outcome::Selected(root.join("bad.unsupported")), vec![]));
        d.click(d.label("+ Import"));
        d.draw(vec![]);
        d.draw(vec![]);
        assert!(
            d.native
                .app
                .notice
                .as_deref()
                .unwrap()
                .contains("DROP_UNSUPPORTED_FORMAT")
        );
        assert_eq!(state(&d.native.app), stable);
        println!("C4 native training entry for photo and video, unsupported input rejected");
        // Keep a populated redo branch and a clean save point across rejected edits.
        d.native.app.notice = None;
        d.draw(vec![]);
        d.click(d.label(group));
        d.draw(vec![]);
        let saved = state(&d.native.app);
        assert!(!saved.3 && saved.2 > 0);
        d.press(Key::F2, false);
        d.draw(vec![]);
        d.draw(vec![Event::Text("ShouldNotCommit".into())]);
        assert_eq!(d.native.app.scene_draft(), Some("ShouldNotCommit"));
        d.native.app.scene_bridge.fail_next_publish_for_tests();
        d.press(Key::Enter, false);
        for frame in 0..=8 {
            if frame > 0 {
                d.draw(vec![]);
            }
            assert_eq!(state(&d.native.app), saved, "rejected rename frame {frame}");
            assert_eq!(
                d.native.app.notice.as_deref(),
                Some("scene transaction publish was rejected")
            );
            assert_eq!(
                d.native.app.scene_draft(),
                None,
                "rejected rename frame {frame}"
            );
        }
        d.label(group);
        d.snapshot("r2-rejected-rename");
        println!(
            "R2 rename rejected, 8 idle frames clean, name={group}, cursor={}, redo={}",
            saved.1, saved.2
        );

        // The inspector modifies the preview instance, including when a group is selected.
        d.native.app.notice = None;
        d.draw(vec![]);
        assert_eq!(d.native.app.viewer.visible(), Some(true));
        d.click(d.label("Visible"));
        d.draw(vec![]);
        let hidden = state(&d.native.app);
        assert_eq!(d.native.app.viewer.visible(), Some(false));
        assert_eq!(hidden, saved);
        assert!(d.native.app.viewer.has_view_overrides());
        d.press(Key::Z, true);
        d.draw(vec![]);
        assert_eq!(d.native.app.scene_bridge.cursor(), saved.1 - 1);
        d.draw(redo());
        d.draw(vec![]);
        assert_eq!(d.native.app.scene_bridge.cursor(), saved.1);
        println!("R2 inspector Visible uses view visibility without history and Cmd+Z still runs");
        let cursor = d.native.app.scene_bridge.cursor();
        let dirty = d.native.app.exit_dirty();
        assert_eq!(d.native.app.viewer.visible(), Some(true));
        d.press(Key::V, false);
        d.draw(vec![]);
        assert_eq!(d.native.app.viewer.visible(), Some(false));
        assert_eq!(d.native.app.scene_bridge.cursor(), cursor);
        assert_eq!(d.native.app.exit_dirty(), dirty);
        d.native.app.input.as_mut().unwrap().context.read_only = true;
        d.press(Key::V, false);
        d.draw(vec![]);
        assert_eq!(d.native.app.viewer.visible(), Some(true));
        assert_eq!(d.native.app.scene_bridge.cursor(), cursor);
        assert_eq!(d.native.app.exit_dirty(), dirty);
        d.native.app.input.as_mut().unwrap().context.read_only = false;
        d.native.app.viewer.restore_all_view_visibility();
        d.native.app.viewer.toggle_solo(SceneNodeId(4)).unwrap();
        assert!(
            d.native
                .app
                .viewer
                .rows()
                .iter()
                .find(|row| row.id == SceneNodeId(3))
                .is_some_and(|row| row.effective)
        );
        d.native.app.viewer.toggle_solo(SceneNodeId(5)).unwrap();
        assert!(
            d.native
                .app
                .viewer
                .rows()
                .iter()
                .find(|row| row.id == SceneNodeId(5))
                .is_some_and(|row| row.effective)
        );
        d.native.app.viewer.toggle_solo(SceneNodeId(5)).unwrap();
        d.native
            .app
            .viewer
            .set_view_visibility(SceneNodeId(4), false)
            .unwrap();
        d.native
            .app
            .viewer
            .set_view_visibility(SceneNodeId(3), true)
            .unwrap();
        assert!(
            d.native
                .app
                .viewer
                .rows()
                .iter()
                .find(|row| row.id == SceneNodeId(3))
                .is_some_and(|row| row.visible && !row.effective)
        );
        d.native.app.viewer.restore_all_view_visibility();
        // The root has no parent for either insertion edge. Inspect the frame's
        // actual paint stroke and make sure the menu still opens after release.
        for (dy, capture) in [(-10., "r2-root-top"), (10., "r2-root-bottom")] {
            let start = d.label(model);
            let root = d.label("#1  Models");
            let edge = root + vec2(0., dy);
            let before = state(&d.native.app);
            d.draw(vec![Event::PointerMoved(start), button(start, true)]);
            d.draw(vec![Event::PointerMoved(edge)]);
            d.label("Move: shell.ply");
            assert!(
                d.lines.iter().any(|([a, b], stroke)| {
                    stroke.color == eframe::egui::Color32::from_rgb(239, 68, 68)
                        && stroke.width == 2.
                        && a.y == b.y
                        && a.x < edge.x
                        && edge.x < b.x
                        && (a.y - edge.y).abs() < 5.
                }),
                "{capture} missing 2px forbidden stroke"
            );
            d.snapshot(capture);
            d.draw(vec![button(edge, false)]);
            d.draw(vec![]);
            assert_eq!(state(&d.native.app), before);
            d.open_menu(d.label("#1  Models"));
            d.item("Focus");
            d.press(Key::Escape, false);
            d.draw(vec![]);
            println!("R2 {capture} #EF4444 2px, no commit, context menu available");
        }

        for language in [Language::En, Language::Zh] {
            d.language(language);
            let tr = |key| i18n::text(key, language).unwrap();
            let hint = tr("project.readonly_hint");
            let need_models = tr("scene.menu.merge_hint");
            d.click(d.label(model));
            d.draw(vec![]);
            d.open_menu(d.label(model));
            d.dwell(d.item(tr("scene.menu.merge_selected")));
            assert!(d.has(need_models) && !d.has(hint));
            d.press(Key::Escape, false);
            d.draw(vec![]);
            d.native.app.input.as_mut().unwrap().context.read_only = true;
            d.draw(vec![]);
            for key in ["scene.add_group", "scene.import"] {
                d.dwell(d.label(tr(key)));
                assert!(d.has(hint), "{language:?} {key}");
            }
            d.snapshot(&format!("r2-{language:?}-footer"));
            d.open_menu(d.label(model));
            for key in [
                "scene.menu.new_group",
                "scene.menu.duplicate",
                "scene.menu.rename",
                "scene.menu.import_model",
                "scene.menu.delete",
                "scene.menu.merge_selected",
            ] {
                d.dwell(d.item(tr(key)));
                assert!(d.has(hint) && !d.has(need_models), "{language:?} {key}");
            }
            d.snapshot(&format!("r2-{language:?}-menu"));
            d.press(Key::Escape, false);
            d.draw(vec![]);
            d.open_menu(eframe::egui::pos2(20., 580.));
            for key in ["scene.menu.new_group", "scene.menu.import_model"] {
                d.dwell(d.item(tr(key)));
                assert!(d.has(hint), "blank {language:?} {key}");
            }
            d.press(Key::Escape, false);
            d.draw(vec![]);
            d.click(d.label(model));
            d.click_with(d.label(second), Modifiers::COMMAND);
            for read_only in [true, false] {
                d.native.app.input.as_mut().unwrap().context.read_only = read_only;
                d.draw(vec![]);
                d.open_menu(d.label(model));
                d.dwell(d.item(tr("scene.menu.merge_selected")));
                assert_eq!(d.has(hint), read_only);
                assert!(!d.has(need_models));
                d.press(Key::Escape, false);
                d.draw(vec![]);
            }
            println!(
                "R2 {language:?} footer, blank and node menus, Delete and Merge priority verified"
            );
        }
        d.language(Language::En);
        d.click(d.label(group));
        d.draw(vec![]);
        let before = state(&d.native.app);
        d.press(Key::F2, false);
        d.draw(vec![]);
        d.draw(vec![Event::Text("   ".into())]);
        d.press(Key::Enter, false);
        d.draw(vec![]);
        d.draw(vec![]);
        assert_eq!(d.native.app.scene_draft(), Some("   "));
        assert_eq!(state(&d.native.app), before);
        d.draw(vec![Event::Text("Group 2".into())]);
        d.press(Key::Enter, false);
        d.draw(vec![]);
        d.label("#4  Group 2");
        assert_eq!(d.native.app.scene_bridge.cursor(), before.1 + 1);
        d.click(d.label("+ New group"));
        d.draw(vec![]);
        assert_eq!(d.native.app.scene_draft(), Some("Group 3"));
        assert_eq!(d.native.app.scene_bridge.cursor(), before.1 + 2);
        d.snapshot("r2-group-number");
        println!("R2 invalid draft corrected to Group 2, next draft Group 3");
    });
    let (host, gpu) = ledgers.unwrap();
    let host = host.snapshot();
    let gpu = gpu.snapshot();
    assert_eq!(
        (host.active, host.reserved, gpu.active, gpu.reserved),
        (0, 0, 0, 0)
    );
    println!("C4 drained host={host:?} gpu={gpu:?}");
}
