//! Opt-in `train-native-owner` CLI adapter over the application bridge.
//!
//! Historical `train` semantics are unchanged. GPU tests follow
//! `SPIRULA_REQUIRE_RENDER_GPU` skip policy.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn spirula_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_spirula"))
}

fn tiny_colmap() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap")
}

fn run(args: &[&str], budget: Duration) -> Output {
    let mut child = Command::new(spirula_bin())
        .args(args)
        .env("SPIRULA_ERROR_CODES", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn spirula");
    let deadline = Instant::now() + budget;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return child.wait_with_output().expect("output"),
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(None) | Err(_) => {
                let _ = child.kill();
                return child.wait_with_output().expect("killed output");
            }
        }
    }
}

fn json_event_name(line: &str) -> Option<&str> {
    let key = "\"event\":\"";
    let start = line.find(key)? + key.len();
    let end = line[start..].find('"')? + start;
    Some(&line[start..end])
}

#[test]
fn malformed_dataset_and_zero_steps_reject_with_bounded_output() {
    let missing = run(
        &[
            "train-native-owner",
            "--dataset",
            "/no/such/colmap/dataset",
            "--steps",
            "2",
        ],
        Duration::from_secs(30),
    );
    assert_ne!(missing.status.code(), Some(0));
    let err = String::from_utf8_lossy(&missing.stderr);
    assert_eq!(err.lines().filter(|l| l.starts_with("error:")).count(), 1);
    let stdout = String::from_utf8_lossy(&missing.stdout);
    assert!(
        stdout.len() < 8 * 1024,
        "failed path must keep stdout bounded, got {} bytes",
        stdout.len()
    );
    assert!(
        !stdout
            .lines()
            .any(|l| l.contains("\"event\":\"StepCommitted\"")),
        "must not emit StepCommitted on missing dataset: {stdout}"
    );

    let usage = run(
        &[
            "train-native-owner",
            "--dataset",
            tiny_colmap().to_str().unwrap(),
            "--steps",
            "0",
        ],
        Duration::from_secs(5),
    );
    assert_eq!(usage.status.code(), Some(2));
    let err = String::from_utf8_lossy(&usage.stderr);
    assert_eq!(err.lines().filter(|l| l.starts_with("error:")).count(), 1);
    assert!(String::from_utf8_lossy(&usage.stdout).is_empty());
}

#[test]
fn help_and_capabilities_list_opt_in_without_claiming_default_train() {
    let help = run(&["help"], Duration::from_secs(5));
    assert_eq!(help.status.code(), Some(0));
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("train-native-owner"));
    assert!(
        help_out.contains("Unavailable") && help_out.contains("train"),
        "help must keep historical train unavailable: {help_out}"
    );

    let caps = run(&["capabilities"], Duration::from_secs(5));
    assert_eq!(caps.status.code(), Some(0));
    let caps_out = String::from_utf8_lossy(&caps.stdout);
    assert!(caps_out.contains("train-native-owner"));
    assert!(caps_out.contains("unavailable: train"));
}

#[test]
fn tiny_colmap_two_gpu_steps_emit_started_commits_and_finished() {
    let dataset = tiny_colmap();
    assert!(
        Path::new(&dataset).is_dir(),
        "fixture missing: {}",
        dataset.display()
    );
    let out = run(
        &[
            "train-native-owner",
            "--dataset",
            dataset.to_str().unwrap(),
            "--steps",
            "2",
            "--seed",
            "42",
        ],
        Duration::from_secs(180),
    );
    match out.status.code() {
        Some(0) => {}
        Some(code) => {
            if std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_some() {
                panic!(
                    "required GPU run failed code={code} stderr={} stdout={}",
                    String::from_utf8_lossy(&out.stderr),
                    String::from_utf8_lossy(&out.stdout)
                );
            }
            // Adapter/GPU unavailable: skip without claiming success.
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(
                err.contains("error:"),
                "non-required GPU failure must still report one error line: {err}"
            );
            return;
        }
        None => panic!("process killed: {:?}", out.status),
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let events: Vec<&str> = stdout.lines().filter_map(json_event_name).collect();
    assert!(
        events.first() == Some(&"Started"),
        "first event must be Started: {events:?}\n{stdout}"
    );
    let commits: Vec<_> = events.iter().filter(|e| **e == "StepCommitted").collect();
    assert_eq!(
        commits.len(),
        2,
        "expected exactly 2 StepCommitted: {events:?}"
    );
    let terminals: Vec<_> = events
        .iter()
        .copied()
        .filter(|e| *e == "Finished" || *e == "Cancelled" || *e == "Failed")
        .collect();
    assert_eq!(terminals, ["Finished"], "exactly one Finished: {events:?}");
    assert_eq!(
        events.last().copied(),
        Some("Finished"),
        "terminal must be last: {events:?}"
    );
    assert!(
        !events.iter().any(|e| *e == "Failed" || *e == "Cancelled"),
        "success path must not emit Failed/Cancelled: {events:?}"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.lines().any(|l| l.starts_with("error:")),
        "success must not print stderr error: {stderr}"
    );
}
