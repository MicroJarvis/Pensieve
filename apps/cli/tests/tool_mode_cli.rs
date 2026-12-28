//! Real CLI processes against a byte-identical, separate copy of the Studio project.
#![cfg(target_os = "macos")]
#[path = "../../../tests/tool_mode/mod.rs"]
mod fixture;
use ::wgpu;
use fixture::*;
use pensieve_application::{delivery, retrain::RunStore};
use pensieve_core::{AssetId, TrainingRunId};
use pensieve_studio::editor::replay;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};
const CLI: &str = env!("CARGO_BIN_EXE_pensieve-cli");
fn tree(root: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(root).unwrap() {
        let entry = entry.unwrap();
        let key = PathBuf::from(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            files.insert(key.clone(), None);
            for (p, v) in tree(&entry.path()) {
                files.insert(key.join(p), v);
            }
        } else {
            files.insert(key, Some(fs::read(entry.path()).unwrap()));
        }
    }
    files
}
fn save(name: &str, bytes: &[u8]) {
    if let Some(path) = std::env::var_os("PENSIEVE_WIRING_EVIDENCE") {
        let path = PathBuf::from(path);
        fs::create_dir_all(&path).unwrap();
        fs::create_dir_all(path.join(name).parent().unwrap()).unwrap();
        fs::write(path.join(name), bytes).unwrap();
    }
}
fn project(src: &Path, root: &Path) {
    fs::create_dir(root).unwrap();
    for (key, value) in tree(src) {
        if let Some(bytes) = value {
            fs::write(root.join(key), bytes).unwrap();
        } else {
            fs::create_dir(root.join(key)).unwrap();
        }
    }
    assert_eq!(tree(src), tree(root));
}
fn invoke(root: &Path, path: &Path, expected: i32, tag: &str) -> Value {
    println!(
        "SPAWN {CLI} edit {} --script {} case={tag}",
        root.display(),
        path.display()
    );
    let output = Command::new(CLI)
        .arg("edit")
        .arg(root)
        .arg("--script")
        .arg(path)
        .output()
        .unwrap();
    save(&format!("{tag}.cli.json"), &output.stdout);
    save(&format!("{tag}.stderr"), &output.stderr);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let v: Value =
        serde_json::from_slice(&output.stdout).unwrap_or_else(|e| panic!("{e} {stderr}"));
    assert_eq!(
        output.status.code(),
        Some(expected),
        "{} {} {stderr}",
        v["index"],
        v["message"]
    );
    assert!(stderr.contains("backend: Metal"));
    assert!(
        stderr.contains("edit release host active=0 reserved=0 gpu active=0 reserved=0"),
        "{stderr}"
    );
    v
}
fn expected(rows: &[Value]) {
    let ids = json!([
        [1],
        [5],
        [1, 5],
        [1, 2, 3, 4],
        [2, 3, 4, 5],
        [1, 2, 3, 4, 5],
        [1, 2, 3, 4],
        [2, 3, 4, 5],
        [1, 2, 3, 4, 5],
        [1, 2],
        [2, 5],
        [1, 2, 5],
        [1],
        [1, 2, 4],
        [1, 2, 4],
        [2, 4],
        [1, 3, 5],
        [1]
    ]);
    for (i, want) in ids.as_array().unwrap().iter().enumerate() {
        assert_eq!(rows[3 + i]["selected"], *want);
    }
    assert_eq!(
        rows[35]["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["id"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [2, 3, 4, 5, 6, 1, 7]
    );
    for (a, b) in [
        (35, 37),
        (36, 38),
        (3, 40),
        (35, 41),
        (41, 43),
        (42, 44),
        (44, 47),
    ] {
        for key in [
            "nodes",
            "selected",
            "visible",
            "enabled",
            "version",
            "stack_version",
            "parameters_sha256",
        ] {
            assert_eq!(rows[a][key], rows[b][key], "{a} {b} {key}");
        }
    }
    assert_eq!(rows[42]["selected"], json!([3, 4, 5]));
    assert_eq!(rows[32]["visible"], json!([1, 2, 3, 4, 5]));
    for row in &rows[48..52] {
        assert_eq!(row["delivery"]["source_stable_ids"], json!([3, 4, 5]));
    }
    let branch = &rows[52]["branch"];
    let record = &branch["record"];
    let seal = &branch["seal"];
    let lineage = &record["lineage"];
    assert_eq!(record["run"], 20);
    assert_eq!(record["asset"], 300);
    assert_eq!(record["points"], 3);
    assert_eq!(branch["step"], 0);
    assert_eq!(branch["shapes"], json!([[3, 10], [3, 4, 3], [3]]));
    assert_eq!(branch["statistics"], json!([[3], [3], [3]]));
    assert_eq!(branch["adam"], false);
    assert_eq!(branch["initial"], rows[48]["baked"]);
    assert_eq!(
        branch["initial"]["transforms"].as_array().unwrap().len(),
        30
    );
    assert_eq!(seal["checkpoint_sha256"], rows[0]["checkpoint_sha256"]);
    assert_eq!(seal["source_run"], 10);
    assert_eq!(seal["step"], 1);
    assert_eq!(seal["parameter_sha256"], rows[47]["snapshot"]["parameters"]);
    assert_eq!(seal["version"], rows[47]["source"]);
    assert_eq!(lineage["history_sha256"], rows[47]["history_sha256"]);
    assert_eq!(lineage["history_version"], 35);
    assert_eq!(lineage["source_rows"], json!([2, 3, 4]));
}
#[test]
fn dual_entry_replay_and_atomic_refusals() {
    let (gpu, brush) = start();
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().join("source");
    fs::create_dir(&base).unwrap();
    seed(&base, &gpu, &brush);
    let studio = tmp.path().join("studio");
    let cli = tmp.path().join("cli");
    let path = tmp.path().join("script.json");
    for root in [&studio, &cli] {
        project(&base, root);
    }
    for (key, bytes) in tree(&base) {
        if let Some(bytes) = bytes {
            save(&format!("source/{}", key.display()), &bytes);
        }
    }
    fs::write(&path, SCRIPT).unwrap();
    save("script.json", SCRIPT);
    let raw =
        serde_json::to_vec(&replay(gpu.clone(), brush.clone(), &studio, SCRIPT).unwrap()).unwrap();
    save("full.studio.json", &raw);
    let a: Value = serde_json::from_slice(&raw).unwrap();
    let b = invoke(&cli, &path, 0, "full");
    let original: Value = serde_json::from_slice(SCRIPT).unwrap();
    let actions = original["commands"].as_array().unwrap();
    let rows = a["steps"].as_array().unwrap();
    assert_eq!(rows.len(), actions.len());
    assert_eq!(b["steps"].as_array().unwrap().len(), rows.len());
    expected(rows);
    let mut table = String::from(
        "index\taction\tselected\tvisible\tnodes\tversion\thistory_sha256\tstate_sha256\tdelivery\tbranch\tequal\n",
    );
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(*row, b["steps"][i], "step {i}");
        if i >= 2 {
            let bits = row["selected"]
                .as_array()
                .unwrap()
                .iter()
                .fold(0u32, |bits, id| bits | (1 << (id.as_u64().unwrap() - 1)));
            assert_eq!(row["selection_words"], json!([bits]));
        }
        table.push_str(&format!(
            "{i}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\ttrue\n",
            actions[i],
            row["selected"],
            row["visible"],
            row["nodes"],
            row["version"],
            row["history_sha256"],
            row["state_sha256"],
            row["delivery"],
            row["branch"]
        ));
    }
    save("steps.tsv", table.as_bytes());
    assert_eq!(a, b);
    assert_eq!(a["final"], rows[53]);
    assert_eq!(tree(&studio), tree(&cli));
    for root in [&studio, &cli] {
        assert_eq!(tree(&root.join("run-10")), tree(&base.join("run-10")));
        let store = RunStore::open(root, &gpu, &brush).unwrap();
        assert_eq!(
            store.verify_baseline(TrainingRunId(20)).unwrap().source_run,
            10
        );
        assert_eq!(
            store
                .resume_baseline(TrainingRunId(20))
                .unwrap()
                .trainer()
                .completed(),
            1
        );
        for name in ["bake", "ply", "v2", "v3"] {
            let (model, meta) = delivery::reopen(&root.join(name), AssetId(200)).unwrap();
            assert_eq!(model.parameters().len(), 3);
            assert_eq!(meta.source_stable_ids.len(), 3);
        }
        for v in [2, 3] {
            let sog = pensieve_io::sog::read(&root.join(format!("v{v}/model.sog"))).unwrap();
            assert_eq!(sog.version.number(), v);
            assert_eq!(sog.count, 3);
        }
    }
    println!(
        "MATCH {} steps, 5 -> 3, run 10@1 -> 20@0, sealed",
        rows.len()
    );
    let mut refusals = String::from("case\taction\treason\tstate_equal\ttree_equal\n");
    for (mode, reason) in [
        ("running", "training running"),
        ("unlocked", "no locked edit snapshot"),
        ("collision", ""),
    ] {
        let left = tmp.path().join(format!("studio-{mode}"));
        let right = tmp.path().join(format!("cli-{mode}"));
        for root in [&left, &right] {
            project(if mode == "collision" { &studio } else { &base }, root);
        }
        let before = tree(&left);
        let negative = if mode == "collision" {
            vec![48, 49, 50, 51, 52]
        } else {
            vec![
                3, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 34, 35, 36, 37, 38, 40, 48, 49, 50,
                51, 52,
            ]
        };
        for i in negative {
            let mut script = original.clone();
            let mut cmds = vec![
                json!("Pause"),
                json!("Lock"),
                actions[20].clone(),
                actions[21].clone(),
                actions[27].clone(),
                actions[23].clone(),
                json!("Undo"),
            ];
            if mode != "collision" {
                cmds.push(json!("Return"));
                if mode == "unlocked" {
                    cmds.push(json!("Pause"));
                }
            }
            let index = cmds.len();
            let mut command = actions[i].clone();
            if command.get("Add").is_some() {
                command["Add"]["id"] = json!(8);
            }
            if i == 36 {
                command = json!({"Remove":{"id":1}});
            }
            if i == 30 {
                command = json!({"Enable":{"id":1,"enabled":false}});
            }
            cmds.push(command.clone());
            script["commands"] = Value::Array(cmds);
            let bytes = serde_json::to_vec(&script).unwrap();
            let tag = format!("{mode}-{i}");
            fs::write(&path, &bytes).unwrap();
            save(&format!("{tag}.script.json"), &bytes);
            let raw =
                serde_json::to_vec(&replay(gpu.clone(), brush.clone(), &left, &bytes).unwrap())
                    .unwrap();
            save(&format!("{tag}.studio.json"), &raw);
            let a: Value = serde_json::from_slice(&raw).unwrap();
            let b = invoke(&right, &path, 1, &tag);
            assert_eq!(a, b);
            assert_eq!(a["index"], index);
            let message = a["message"].as_str().unwrap();
            if mode == "collision" {
                assert!(message.contains("collision") || message.contains("existing delivery"));
            }
            assert!(message.contains(reason) && !message.is_empty(), "{message}");
            let prior = &a["steps"][index - 1];
            assert_eq!(prior["selected"], json!([1]));
            assert_eq!(prior["version"], 3);
            assert_eq!(prior["nodes"].as_array().unwrap().len(), 2);
            assert_eq!(prior["versions"].as_array().unwrap().last().unwrap(), 4);
            assert_eq!(prior, &a["final"]);
            assert_eq!(before, tree(&left));
            assert_eq!(before, tree(&right));
            refusals.push_str(&format!("{tag}\t{command}\t{message}\ttrue\ttrue\n"));
        }
    }
    println!("ATOMIC {} cases per entry", refusals.lines().count() - 1);
    save("refusals.tsv", refusals.as_bytes());
    release(gpu, brush);
}
