#![cfg(any(target_os = "macos", target_os = "linux"))]
use eframe::egui::{self, Event, Shape};
use pensieve_application::save_generation::{RecoveryBackend, Source};
use pensieve_project::{Project, Stage};
use pensieve_ui::project::Desktop;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
};

fn binary() -> &'static Path {
    // This test lives in Studio so it can drive the actual panel without
    // introducing any CLI -> UI dependency. Ask Cargo for the real executable.
    static CLI: OnceLock<PathBuf> = OnceLock::new();
    CLI.get_or_init(|| {
        let mut cmd = Command::new(env!("CARGO"));
        cmd.args([
            "build",
            "--locked",
            "--workspace",
            "--bin",
            "pensieve-cli",
            "--message-format=json",
        ]);
        if !cfg!(debug_assertions) {
            cmd.arg("--release");
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stderr),
            String::from_utf8_lossy(&output.stdout)
        );
        let binary = String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .find_map(|v| v["executable"].as_str().map(PathBuf::from))
            .unwrap();
        println!("CLI {}", binary.display());
        binary
    })
}

fn cli(root: &Path, command: &str, args: &[&str], code: i32) -> Value {
    let result = Command::new(binary())
        .args(["project", command])
        .arg(root)
        .args(args)
        .output()
        .unwrap();
    let out = String::from_utf8(result.stdout).unwrap();
    println!(
        "CLI {command} {args:?} exit={:?} {out}",
        result.status.code()
    );
    assert_eq!(
        result.status.code(),
        Some(code),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(out.lines().count(), 1);
    serde_json::from_str(&out).unwrap()
}

fn copies() -> (tempfile::TempDir, PathBuf, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let a = tmp.path().join("a.pensieve");
    let b = tmp.path().join("b.pensieve");
    let mut editor = Project::create(&a, "test", "flat")
        .unwrap()
        .into_editor()
        .unwrap();
    for i in 1..=4 {
        use pensieve_editor::document::{Document, Kind, Node, Scene};
        let scene = Scene {
            id: 7,
            nodes: vec![Node::new(1, None, format!("group {i}"), Kind::Group)],
            ..Default::default()
        };
        *editor.session_mut().edit().0 = Document::new(scene, []).unwrap();
        editor
            .session_mut()
            .rename(&format!("version {i}"))
            .unwrap();
        editor.session_mut().edit().1.stage = if i == 1 { Stage::Edit } else { Stage::Deliver };
        editor
            .request(if i == 1 { Source::Manual } else { Source::Auto })
            .unwrap();
        editor.wait().unwrap();
    }
    drop(editor);
    fn copy_tree(src: &Path, dst: &Path) {
        fs::create_dir(dst).unwrap();
        for f in fs::read_dir(src).unwrap() {
            let f = f.unwrap();
            let to = dst.join(f.file_name());
            if f.file_type().unwrap().is_dir() {
                copy_tree(&f.path(), &to);
            } else {
                fs::copy(f.path(), to).unwrap();
            }
        }
    }
    copy_tree(&a, &b);
    copy_tree(
        &a.with_extension("pensieve.generations"),
        &b.with_extension("pensieve.generations"),
    );
    (tmp, a, b)
}

fn inventory(path: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut todo = vec![path.to_path_buf()];
    let mut map = BTreeMap::new();
    while let Some(p) = todo.pop() {
        if p.is_dir() {
            todo.extend(fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
            map.insert(p, vec![]);
        } else {
            map.insert(p.clone(), fs::read(p).unwrap());
        }
    }
    map
}

fn cold(root: &Path) -> Value {
    let (p, ws) = Project::open_workspace_read_only(root).unwrap();
    let ws = ws.unwrap();
    json!({"metadata":p.metadata(),"workflow":ws.workflow,"history":ws.document.history(),"scene":ws.document.live().scene()})
}

struct Screen {
    desktop: Desktop<Project>,
    ctx: egui::Context,
    time: f64,
    visible: bool,
}
impl Screen {
    fn new(path: &Path) -> Self {
        Self {
            desktop: Desktop::startup(path),
            ctx: Default::default(),
            time: 1.,
            visible: true,
        }
    }
    fn frame(&mut self, events: Vec<Event>) -> BTreeMap<String, egui::Pos2> {
        self.time += 0.016;
        let mut out = self.ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1250., 1000.),
                )),
                time: Some(self.time),
                events,
                ..Default::default()
            },
            |ui| self.visible = self.desktop.show(ui),
        );
        out.textures_delta.clear();
        out.shapes
            .iter()
            .filter_map(|s| match &s.shape {
                Shape::Text(t) => Some((
                    t.galley.text().to_owned(),
                    t.visual_bounding_rect().center(),
                )),
                _ => None,
            })
            .collect()
    }
    fn click(&mut self, label: &str) {
        let labels = self.frame(vec![]);
        let pos = *labels
            .get(label)
            .unwrap_or_else(|| panic!("missing {label} in {labels:?}"));
        let button = |pressed| Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        self.frame(vec![Event::PointerMoved(pos), button(true), button(false)]);
    }
}

fn damage(root: &Path, n: i64) {
    fs::write(
        root.with_extension("pensieve.generations")
            .join(format!("{n}.pensieve/scenes/main.json")),
        b"bad",
    )
    .unwrap();
}
fn compare(screen: &Screen, other: &Path, code: i32) -> Value {
    let report = screen.desktop.report().unwrap();
    let result = cli(other, "check", &[], code);
    assert_eq!(result["candidates"], json!(report.candidates));
    assert_eq!(result["diagnostics"], json!(report.diagnostics));
    assert_eq!(result["read_only"], report.read_only());
    println!("UI {}", json!(report));
    result
}

#[test]
fn cli_and_desktop_cold_read_equivalent_versions() {
    for (id, damaged) in [(4, false), (1, false), (1, true)] {
        let (tmp, a, b) = copies();
        if damaged {
            damage(&a, 4);
            damage(&b, 4);
        }
        let original = inventory(tmp.path());
        let mut screen = Screen::new(&a);
        let report = compare(&screen, &b, if damaged { 2 } else { 0 });
        let rows = report["candidates"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["generation"], 4);
        assert_eq!(rows[0]["source"], "auto");
        assert_eq!(rows[0]["healthy"], !damaged);
        assert_eq!(rows[1]["generation"], 1);
        assert_eq!(rows[1]["source"], "manual");
        assert!(rows.iter().all(|c| c["unix_ms"].as_u64().unwrap() > 0));
        let labels = screen.frame(vec![]);
        assert!(
            labels
                .keys()
                .any(|s| s.contains("Manual") && s.contains("UTC") && s.contains("#1"))
        );
        assert_eq!(labels.contains_key("Open current"), !damaged);
        screen.click("Inspect read-only");
        assert!(screen.frame(vec![]).contains_key("Read-only diagnostics"));
        screen.click("Back");
        screen.click("Cancel");
        assert!(!screen.visible);
        cli(&b, "recover", &["--generation", "2"], 4);
        cli(&b, "recover", &[], 1);
        if damaged {
            cli(&b, "recover", &["--generation", "4"], 4);
        }
        assert_eq!(inventory(tmp.path()), original);
        let mut screen = Screen::new(&a);
        screen.click(if id == 4 {
            "Open current"
        } else {
            "Recover previous"
        });
        assert!(screen.frame(vec![]).contains_key("Close project"));
        screen.click("Close project");
        assert!(!screen.visible);
        drop(screen);
        let recovered = cli(&b, "recover", &["--generation", &id.to_string()], 0);
        assert_eq!(recovered["recovered"], id);
        let left = cold(&a);
        let right = cold(&b);
        assert_eq!(left, right);
        assert_eq!(left["metadata"]["revision"], id);
        assert_eq!(left["scene"]["nodes"][0]["name"], format!("group {id}"));
        assert_eq!(left["metadata"]["name"], format!("version {id}"));
        assert_eq!(
            left["workflow"]["stage"],
            if id == 4 { "Deliver" } else { "Edit" }
        );
        println!("cold_equal damaged={damaged} selected={id} {left}");
    }
}

#[test]
fn double_damage_and_stale_ui_never_write() {
    let (tmp, a, b) = copies();
    let mut stale = Screen::new(&a);
    let mut editor = Project::open(&a).unwrap().into_editor().unwrap();
    editor.session_mut().rename("later").unwrap();
    editor.close().unwrap();
    drop(editor);
    let initial = inventory(tmp.path());
    stale.click("Recover previous");
    assert!(stale.frame(vec![]).keys().any(|s| s.contains("changed")));
    assert_eq!(inventory(tmp.path()), initial);
    damage(&a, 5);
    damage(&a, 1);
    damage(&b, 4);
    damage(&b, 1);
    let original = inventory(tmp.path());
    for path in [&a, &b] {
        let mut screen = Screen::new(path);
        let report = compare(&screen, path, 3);
        assert_eq!(report["read_only"], true);
        let labels = screen.frame(vec![]);
        assert!(!labels.contains_key("Open current") && !labels.contains_key("Recover previous"));
        screen.click("Inspect read-only");
        cli(path, "recover", &["--generation", "1"], 4);
    }
    assert_eq!(inventory(tmp.path()), original);
    println!("stale_unchanged=true double_damage_unchanged=true");
}

#[test]
fn desktop_timer_manual_and_close() {
    let (_tmp, a, _b) = copies();
    let mut screen = Screen::new(&a);
    screen.click("Open current");
    screen.click("version 4");
    screen.frame(vec![Event::Text("x".into())]);
    assert!(screen.frame(vec![]).contains_key("Unsaved"));
    screen.time += 31.;
    let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !screen.frame(vec![]).contains_key("Saved") {
        assert!(std::time::Instant::now() < until);
        std::thread::yield_now();
    }
    assert_eq!(cli(&a, "check", &[], 0)["candidates"][0]["source"], "auto");
    assert_eq!(cold(&a)["metadata"]["revision"], 5);
    screen.click("Save Project");
    while !screen.frame(vec![]).contains_key("Saved") {
        assert!(std::time::Instant::now() < until);
        std::thread::yield_now();
    }
    assert_eq!(
        cli(&a, "check", &[], 0)["candidates"][0]["source"],
        "manual"
    );
    let name = cold(&a)["metadata"]["name"].as_str().unwrap().to_owned();
    screen.click(&name);
    screen.frame(vec![Event::Text("y".into())]);
    screen.click("Close project");
    drop(screen);
    let result = cli(&a, "check", &[], 0);
    assert_eq!(result["candidates"][0]["source"], "close");
    assert_eq!(result["candidates"][1]["source"], "manual");
    assert_eq!(cold(&a)["metadata"]["revision"], 7);
}

#[test]
fn legacy_and_unpublished_receipts_are_not_misidentified() {
    use pensieve_editor::document::{Document, Scene};
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("legacy.pensieve");
    let flat = Project::create(&path, "flat", "Original").unwrap();
    drop(flat);
    let report = compare(&Screen::new(&path), &path, 0);
    assert!(report["candidates"][0]["unix_ms"].is_null());
    let mut session = Project::open(&path)
        .unwrap()
        .into_save_session(
            Document::new(Scene::default(), []).unwrap(),
            Default::default(),
        )
        .unwrap();
    session.start(1, |_| true).unwrap();
    let receipt = session.finish().unwrap();
    session.publish(&receipt).unwrap();
    session.rename("never published").unwrap();
    session.start(1, |_| true).unwrap();
    session.finish().unwrap();
    drop(session);
    let original = inventory(tmp.path());
    let report = compare(&Screen::new(&path), &path, 0);
    assert_eq!(report["candidates"][0]["generation"], 1);
    assert!(report["candidates"][0]["source"].is_null());
    cli(&path, "recover", &["--generation", "2"], 4);
    assert_eq!(original, inventory(tmp.path()));
    println!("legacy_flat=true legacy_unstamped=true unpublished_rejected=true");
}

#[test]
fn failed_native_close_keeps_editor_and_retries() {
    let (_tmp, root, _other) = copies();
    let mut screen = Screen::new(&root);
    screen.click("Open current");
    screen.click("version 4");
    screen.frame(vec![Event::Text("z".into())]);
    let manifest = root.join("project.json");
    let original = manifest.metadata().unwrap().permissions();
    let mut locked = original.clone();
    locked.set_readonly(true);
    fs::set_permissions(&manifest, locked).unwrap();
    let close = |screen: &mut Screen| {
        let mut raw = egui::RawInput::default();
        raw.viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .events
            .push(egui::ViewportEvent::Close);
        let mut output = screen
            .ctx
            .run_ui(raw, |ui| screen.visible = screen.desktop.show(ui));
        output.textures_delta.clear();
        output.viewport_output[&egui::ViewportId::ROOT]
            .commands
            .iter()
            .any(|cmd| matches!(cmd, egui::ViewportCommand::CancelClose))
    };
    assert!(close(&mut screen));
    assert!(screen.visible);
    assert_eq!(cold(&root)["metadata"]["revision"], 4);
    fs::set_permissions(manifest, original).unwrap();
    assert!(!close(&mut screen));
    assert!(!screen.visible);
    drop(screen);
    assert!(
        cold(&root)["metadata"]["name"]
            .as_str()
            .unwrap()
            .contains('z')
    );
    println!("native_close_blocked=true dirty_retry=true");
}
