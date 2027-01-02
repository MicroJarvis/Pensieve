//! Drive actual Native<Studio> frames. Only filesystem fixtures bypass UI input.
#![cfg(target_os = "macos")]
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

#[test]
fn menu_and_capsule_native_metal() {
    use eframe::egui::{Key, Popup};
    use pensieve_project::Project;
    pensieve_ui::i18n::validate_catalog().unwrap();
    app::top_metal_frames(|d, root| {
        let blue = [59, 130, 246];
        let green = [34, 197, 94];
        let amber = [245, 158, 11];
        assert!(d.dots.is_empty());
        d.label("Open file…");
        d.top_item("ZH");
        d.draw(vec![]);
        d.label("打开文件…");
        d.main_menu();
        for (label, key) in [
            ("保存工程", "project.missing_save"),
            ("另存为", "project.missing_copy"),
            ("工程属性", "project.missing_info"),
        ] {
            d.check_reason(label, key);
        }
        d.click(d.label("EN"));
        d.draw(vec![]);
        d.main_menu();
        for (label, key) in [
            ("Save Project", "project.missing_save"),
            ("Save As", "project.missing_copy"),
            ("Project Properties", "project.missing_info"),
        ] {
            d.check_reason(label, key);
        }
        d.press(Key::Escape, false);
        assert!(!Popup::is_any_open(&d.ctx));
        d.main_menu();
        for (key, expected) in [
            (Key::ArrowDown, "New Project"),
            (Key::ArrowDown, "Open Project"),
            (Key::ArrowDown, "Return to Welcome"),
            (Key::ArrowDown, "Import model"),
            (Key::ArrowUp, "Return to Welcome"),
            (Key::ArrowUp, "Open Project"),
            (Key::ArrowUp, "New Project"),
            (Key::ArrowUp, "Scene diagnostics"),
            (Key::ArrowDown, "New Project"),
        ] {
            d.navigate(key, expected);
        }
        d.press(Key::Enter, false);
        d.draw(vec![]);
        d.status("Unsaved", amber);
        d.capsule("Untitled project");
        d.label("Local project, not saved to disk yet");
        assert!(!d.has("Copy Path"));
        d.press(Key::Escape, false);
        d.top_item("Return to Welcome");
        d.draw(vec![]);
        d.click(d.label("Discard and leave"));
        d.draw(vec![]);
        assert!(d.dots.is_empty());
        d.scene_fixture(root);
        d.status("Unsaved", amber);
        d.dwell(d.label("shell.ply"));
        d.label(root.join("shell.ply").to_str().unwrap());
        d.top_item("Project Properties");
        d.label("Copy Path");
        d.press(Key::Escape, false);
        d.preferences_and_gestures(&root.join("ui.json"));
        let path = root.join("project 01.pensieve");
        d.press(Key::S, true);
        d.enter_path(&path, "Save Project");
        d.status("Saving…", blue);
        d.press(Key::S, true);
        d.wait_save();
        d.status("Saved", green);
        let disk = Project::open_read_only(&path).unwrap();
        assert_eq!(disk.gaussian_versions().unwrap().len(), 1);
        d.capsule("project 01");
        d.label(path.to_str().unwrap());
        d.click(d.label("Copy Path"));
        assert_eq!(d.copied.as_deref(), path.to_str());
        println!("CopyText full path {:?}", d.copied);
        d.draw(vec![]);
        d.click(d.label("Visible"));
        d.draw(vec![]);
        d.status("Saved", green);
        // C5: view visibility is presentation state and must not dirty or
        // rewrite the document. Toggling it back leaves the persisted scene
        // intact.
        d.click(d.label("Visible"));
        d.draw(vec![]);
        d.status("Saved", green);
        let view_scene = Project::open_read_only(&path)
            .unwrap()
            .load_scene()
            .unwrap()
            .unwrap();
        d.status("Saved", green);
        assert!(
            view_scene
                .document
                .live()
                .scene()
                .nodes
                .last()
                .unwrap()
                .visible
        );
        assert_eq!(
            Project::open_read_only(&path).unwrap().metadata().revision,
            disk.metadata().revision
        );
        println!("C5 view visibility toggles remain clean and leave the persisted scene intact");

        // TOP-02: real scene edits remain dirty while an earlier frozen scene
        // is being saved. View visibility alone cannot stand in for a document
        // mutation in this concurrency check.
        let initial_nodes = view_scene.document.live().scene().nodes.len();
        d.click(d.label("+ New group"));
        d.draw(vec![]);
        d.press(Key::Escape, false);
        d.draw(vec![]);
        d.status("Unsaved", amber);
        assert_eq!(
            d.native.app.viewer.project().unwrap().nodes().len(),
            initial_nodes + 1
        );
        let first_cursor = d.native.app.scene_bridge.cursor();
        d.press(Key::S, true);
        d.status("Saving…", blue);
        d.native
            .app
            .scene_bridge
            .new_group(&mut d.native.app.viewer)
            .unwrap();
        assert_eq!(d.native.app.scene_bridge.cursor(), first_cursor + 1);
        assert_eq!(
            d.native.app.viewer.project().unwrap().nodes().len(),
            initial_nodes + 2
        );
        d.wait_save();
        d.status("Unsaved", amber);
        let prior = Project::open_read_only(&path)
            .unwrap()
            .load_scene()
            .unwrap()
            .unwrap();
        assert_eq!(prior.document.live().scene().nodes.len(), initial_nodes + 1);
        d.press(Key::S, true);
        d.status("Saving…", blue);
        d.wait_save();
        d.status("Saved", green);
        let final_scene = Project::open_read_only(&path)
            .unwrap()
            .load_scene()
            .unwrap()
            .unwrap();
        assert_eq!(
            final_scene.document.live().scene().nodes.len(),
            initial_nodes + 2
        );
        assert!(
            Project::open_read_only(&path).unwrap().metadata().revision > disk.metadata().revision
        );
        println!("TOP-02 frozen scene saved first group, newer group stayed dirty until next save");
        d.save_as_shortcut();
        d.enter_path(&path, "Save Project");
        d.label("Confirm overwrite");
        d.click(d.label("Overwrite"));
        d.wait_save();
        d.status("Saved", green);
        d.no_debug();
        d.press(Key::Escape, false);
        d.draw(vec![]);
        d.top_item("Save As");
        d.enter_path(&root.join("recovered.pensieve"), "Save Project");
        d.wait_save();
        d.status("Saved", green);
        let locked = root.join("locked.pensieve");
        let writer = Project::create(&locked, "fixture", "Locked file").unwrap();
        d.top_item("Open Project");
        d.enter_path(&locked, "Open");
        d.draw(vec![]);
        d.label("Project is in use");
        d.click(d.label("Pinned read-only generation"));
        d.draw(vec![]);
        d.label("Locked file");
        d.status("Read-only", blue);
        d.press(Key::S, true);
        d.status("Read-only", blue);
        d.top_item("ZH");
        d.draw(vec![]);
        d.status("只读", blue);
        d.main_menu();
        d.check_reason("保存工程", "project.readonly_hint");
        d.click(d.label("EN"));
        d.draw(vec![]);
        d.main_menu();
        d.check_reason("Save Project", "project.readonly_hint");
        d.click(d.label("Save As"));
        let copy = root.join("writable.pensieve");
        d.enter_path(&copy, "Save Project");
        d.wait_save();
        d.status("Saved", green);
        assert_eq!(writer.metadata().revision, 0);
        assert!(Project::open_read_only(copy).is_ok());
    });
}
