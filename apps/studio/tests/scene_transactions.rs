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
            while !d.has("Task failed") {
                assert!(std::time::Instant::now() < deadline);
                d.draw(vec![]);
            }
            if upload {
                d.label(i18n::text("scene.vram_warning", Language::En).unwrap());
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
