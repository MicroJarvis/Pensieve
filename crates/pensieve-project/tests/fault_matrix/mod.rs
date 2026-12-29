//! #175. Run with cargo test -p pensieve-project --lib fault_matrix -- --nocapture.
//! Each row has its own filesystem, writer process and subsequent cold reader.
//! The reference save is completed separately, before any fault is armed.
use super::{Pointer, PublishStep, SaveSession, Source};
use crate::{Project, ProjectError, save_generation::Startup};
use pensieve_application::save_generation::{Coordinator, RecoveryBackend};
use rusqlite::{Connection, OpenFlags};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs, io,
    path::{Path, PathBuf},
    process::{self, Command},
    sync::{Arc, OnceLock},
};

#[allow(dead_code)]
mod fixture {
    use crate as pensieve_project;
    include!("../support/scene.rs");
}
mod audit;
mod inject;
use audit::{bytes, closure, digest, read};
pub(super) use inject::cut;

const TEST: &str = "save_generation::publication::fault_matrix::interruptions";
const EXIT: i32 = 75;
const ENTRY: &str = "work.pensieve";
const PROOF: &str = ".pensieve-confirmed";

fn generations(root: &Path) -> PathBuf {
    root.with_extension("pensieve.generations")
}

fn generation(root: &Path, id: i64) -> PathBuf {
    generations(root).join(format!("{id}.pensieve"))
}

fn save(editor: &mut Coordinator<SaveSession>, name: &str, source: Source) {
    editor.session_mut().rename(name).unwrap();
    editor.request(source).unwrap();
    editor.wait().unwrap();
    assert!(!editor.is_dirty());
}

fn seed(root: &Path) {
    let (p, doc, workflow, _) = fixture::unsaved_fixture(root);
    let mut editor = Coordinator::new(p.into_save_session(doc, workflow).unwrap(), true, None);
    save(&mut editor, "stable", Source::Manual);
    save(&mut editor, "auto-2", Source::Auto);
    assert_eq!(editor.published_count(), 2);
}

// Never hardlink between cases. Real hardlinks inside the next freeze are
// created only by the production writer.
fn copy(from: &Path, to: &Path) {
    fs::create_dir(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let dest = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy(&entry.path(), &dest);
        } else {
            fs::copy(entry.path(), dest).unwrap();
        }
    }
}

fn child(root: &Path, role: &str, point: &str, fault: &str) -> Value {
    let child = Command::new(env::current_exe().unwrap())
        .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
        .env("P175_CHILD", role)
        .env("P175_ROOT", root.canonicalize().unwrap())
        .env("P175_POINT", point)
        .env("P175_FAULT", fault)
        .stdout(process::Stdio::piped())
        .stderr(process::Stdio::piped())
        .spawn()
        .unwrap();
    let pid = child.id();
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    let exit = out.status.code();
    let expect = if role == "writer" && fault == "exit" {
        EXIT
    } else {
        0
    };
    assert_eq!(
        exit,
        Some(expect),
        "{role} {point} {fault} {stdout} {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rows: Vec<Value> = stdout
        .lines()
        .filter_map(|line| line.split_once("OBS175 "))
        .map(|(_, data)| serde_json::from_str(data).unwrap())
        .collect();
    assert!(!rows.is_empty() && rows.iter().all(|v| v["pid"] == pid));
    json!({"pid":pid, "exit":exit, "observations":rows})
}

fn emit(value: Value) {
    println!("OBS175 {}", json!({"pid":process::id(), "data":value}));
}

fn last(result: &Value) -> &Value {
    &result["observations"].as_array().unwrap().last().unwrap()["data"]
}

fn check_row(base: &Path, reference: &[Value], point: &str, fault: &str, phase: &str) {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("case");
    copy(base, &target);
    let root = target.join(ENTRY);
    let manual = bytes(&generation(&root, 1));
    let old_pointer = read(root.join("project.json"));
    let writer = child(&root, "writer", point, fault);
    let hit = &writer["observations"][0]["data"];
    assert_eq!(hit["point"], point, "missed injection");
    assert_eq!(hit["fault"], fault);
    if point == "SceneCommit" {
        let snapshot = &writer["observations"][1]["data"];
        assert_eq!(snapshot["scene"], reference[2]["scene"]);
        assert_eq!(snapshot["history"], reference[2]["history"]);
    }
    let negative = env::var("P175_NEGATIVE").unwrap_or_default();
    if negative == "rollback" {
        assert_eq!(phase, "confirmed");
        for name in ["project.json", PROOF] {
            fs::copy(base.join(ENTRY).join(name), root.join(name)).unwrap();
        }
    }
    if negative == "mixed" {
        assert_ne!(
            read(generation(&root, 2).join(fixture::HISTORY)),
            read(generation(&root, 3).join(fixture::HISTORY))
        );
        fs::copy(
            generation(&root, 2).join(fixture::HISTORY),
            generation(&root, 3).join(fixture::HISTORY),
        )
        .unwrap();
    }
    let reader = child(&root, "reader", point, fault);
    assert_ne!(writer["pid"], reader["pid"]);
    assert_eq!(manual, bytes(&generation(&root, 1)), "stable bytes changed");
    let first = &reader["observations"][0]["data"];
    let expected = match (phase, fault) {
        (_, "double") => "read_only",
        (_, "damage") => "fallback",
        ("pre", _) => "2",
        _ => "3",
    };
    assert_eq!(
        first["visible"], expected,
        "visibility violation at {point} {fault}: {}",
        first["diagnosis"]
    );
    let proof_expected = match phase {
        "confirmed" => true,
        "replaced" => point == "ConfirmRootSync",
        _ => fault != "exit" || !matches!(point, "WitnessRemovalSync" | "AtomicRename"),
    };
    assert_eq!(first["disk"]["proof"].is_string(), proof_expected);
    if expected != "read_only" {
        let refused = !proof_expected
            || (fault == "exit" && matches!(point, ".live-Write" | ".writing-Write"))
            || (fault == "damage" && point != "pointer")
            || (fault == "tamper" && point == "Validate");
        assert_eq!(
            last(&reader)["collection"]["refused"].is_string(),
            refused,
            "unexpected GC at {point} {fault} {}",
            last(&reader)["collection"]
        );
    }
    if phase == "pre" {
        assert_eq!(read(root.join("project.json")), old_pointer);
    }
    if expected != "read_only" {
        let index = match expected {
            "2" => 1,
            "3" => 2,
            _ => 0,
        };
        assert_eq!(
            first["closure"], reference[index],
            "snapshot mismatch at {point}"
        );
        if expected == "fallback" {
            assert_eq!(last(&reader)["recovered"], reference[0]);
        } else {
            assert_eq!(first["previous"], reference[0]);
        }
    }
    println!(
        "P175 {}",
        json!({"point":point,"fault":fault,"phase":phase,"expected":expected,
        "writer":writer, "reader":reader, "manual_sha256":digest(&manual)})
    );
}

#[test]
fn interruptions() {
    if let Ok(role) = env::var("P175_CHILD") {
        let root = PathBuf::from(env::var_os("P175_ROOT").unwrap());
        match role.as_str() {
            "writer" => inject::write(&root),
            "reader" => audit::cold(&root),
            _ => panic!("unknown role"),
        }
        return;
    }
    let base = tempfile::tempdir().unwrap();
    let root = base.path().join(ENTRY);
    seed(&root);
    let gold = tempfile::tempdir().unwrap();
    let branch = gold.path().join("reference");
    copy(base.path(), &branch);
    let next = branch.join(ENTRY);
    let trace = child(&next, "writer", "control", "trace");
    let reference: Vec<_> = (1..=3).map(|id| closure(&generation(&next, id))).collect();
    println!("REF175 {}", json!({"trace":trace,"snapshots":reference}));
    let negative = env::var("P175_NEGATIVE").unwrap_or_default();
    match negative.as_str() {
        "" => (),
        "rollback" | "mixed" => {
            return check_row(base.path(), &reference, "Returned", "exit", "confirmed");
        }
        "miss" => return check_row(base.path(), &reference, "Nonexistent", "exit", "pre"),
        _ => panic!("unknown negative"),
    }
    let mut cases = vec![];
    let mut run = |point: &str, fault: &'static str, phase: &'static str| {
        cases.push((point.to_owned(), fault, phase));
    };
    for (point, fault) in [
        ("LiveCommit", "deferred_fk"),
        ("WalCheckpoint", "busy"),
        ("SceneCommit", "busy"),
    ] {
        run(point, fault, "pre");
    }
    run("Validate", "tamper", "pre");
    run("Replace", "tamper", "pre");
    let mut phase = "pre";
    let mut seen = BTreeSet::new();
    for event in trace["observations"].as_array().unwrap() {
        let step = &event["data"];
        let point = step["point"].as_str().unwrap();
        assert!(seen.insert(point));
        match point {
            "RootSync" => phase = "replaced",
            "Returned" => phase = "confirmed",
            _ => (),
        }
        run(point, "exit", phase);
        if step["io"] == true {
            run(point, "ENOSPC", phase);
            run(point, "EACCES", phase);
        }
    }
    for required in [
        "Frozen",
        "Catalog",
        "Link",
        "Backup",
        "Chunk1",
        "Asset",
        "Run",
        "Scene",
        "Prepared",
        "Validate",
        "PointerSync",
        "Replace",
        "AtomicRename",
        "RootSync",
        "ConfirmRootSync",
        "Returned",
    ] {
        assert!(seen.contains(required), "missing control step {required}");
    }
    for point in [
        "payload", "manifest", "chunk", "history", "scene", "pointer", "sqlite", "metrics", "index",
    ] {
        run(point, "damage", "confirmed");
    }
    run("pointer+proof", "double", "confirmed");
    assert_eq!(cases.len(), 255);
    // Each case still serializes writer -> cold reader. Bound independent
    // fixtures to four at a time, including in the full workspace suite.
    std::thread::scope(|scope| {
        for group in cases.chunks(cases.len().div_ceil(4)) {
            let (base, reference) = (base.path(), &reference);
            scope.spawn(move || {
                for (point, fault, phase) in group {
                    check_row(base, reference, point, fault, phase);
                }
            });
        }
    });
}
