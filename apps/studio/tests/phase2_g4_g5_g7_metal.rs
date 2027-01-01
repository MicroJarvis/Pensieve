#![cfg(target_os = "macos")]

//! Release Metal regression for the Phase 2 combined editing pack.
//! History inspection and failed seeks use the same worker-backed Studio
//! session that the nine-tool replay drives.

#[path = "../../../tests/tool_mode/mod.rs"]
mod fixture;

use eframe::wgpu;
use fixture::{SCRIPT, release, seed, start};
use pensieve_editor::workspace::{Action, Script};
use pensieve_editor::{Modifier, workspace::Scope};
use serde_json::{Value, json};

#[test]
fn phase2_g4_g5_g7_history_and_atomic_metal() {
    let (gpu, brush) = start();
    let root = tempfile::tempdir().unwrap();
    seed(root.path(), &gpu, &brush);
    let mut config: Value = serde_json::from_slice(SCRIPT).unwrap();
    config["commands"] = json!([]);
    let mut desktop = pensieve_studio::editor::Desktop::open_sync(
        gpu.clone(),
        brush.clone(),
        root.path(),
        &serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();

    desktop.submit(Action::Pause).unwrap();
    desktop.submit(Action::Lock).unwrap();
    let before = desktop.state().clone();
    assert_eq!(before["phase"], "Locked");
    assert_eq!(before["history"]["cursor"], 0);
    assert_eq!(before["history"]["branch"]["undo"], 0);
    assert!(before["history"]["bytes"].as_u64().is_some());

    let error = desktop.submit(Action::Seek { version: 99 }).unwrap_err();
    assert!(error.contains("unknown") || error.contains("version"));
    assert_eq!(desktop.state(), &before);

    desktop
        .submit(Action::Add {
            id: 1,
            value: Modifier::Hide,
            scope: Scope::All,
        })
        .unwrap();
    let edited = desktop.state().clone();
    assert_eq!(edited["history"]["cursor"], 1);
    assert_eq!(edited["history"]["branch"]["undo"], 1);
    assert_eq!(edited["history"]["records"][0]["version"], 1);
    assert!(edited["history"]["bytes"].as_u64().unwrap() > 0);

    desktop.submit(Action::Seek { version: 0 }).unwrap();
    assert_eq!(desktop.state()["history"]["current"], 0);
    assert_eq!(desktop.state()["history"]["branch"]["redo"], 1);
    drop(desktop);
    let script = Script::parse(SCRIPT).unwrap();
    let report = pensieve_editor::workspace::replay(&gpu, &brush, root.path(), &script).unwrap();
    assert_eq!(report["status"], "ok");
    assert_eq!(
        report["steps"].as_array().unwrap().len(),
        script.commands.len()
    );
    assert!(report["steps"].as_array().unwrap().iter().all(|step| {
        step["state_sha256"].as_str().is_some()
            && step["parameters_sha256"].as_str().is_some()
            && step["visible"].is_array()
    }));
    release(gpu, brush);
}
