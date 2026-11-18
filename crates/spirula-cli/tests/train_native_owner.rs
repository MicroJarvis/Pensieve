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
fn help_and_capabilities_list_opt_in_without_claiming_default_medium() {
    let help = run(&["help"], Duration::from_secs(5));
    assert_eq!(help.status.code(), Some(0));
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("train-native-owner"));
    assert!(help_out.contains("--eval-mode"));
    assert!(help_out.contains("--eval-interval"));
    assert!(
        help_out.contains("spirula train --dataset"),
        "help must list configured train: {help_out}"
    );
    assert!(
        !help_out.to_lowercase().contains("default medium is ready"),
        "help must not claim default-medium native train is ready: {help_out}"
    );

    let caps = run(&["capabilities"], Duration::from_secs(5));
    assert_eq!(caps.status.code(), Some(0));
    let caps_out = String::from_utf8_lossy(&caps.stdout);
    assert!(caps_out.contains("train-native-owner"));
    assert!(caps_out.contains("train"));
    assert!(!caps_out.contains("unavailable: train"));
    assert!(caps_out.contains("--eval-mode") || caps_out.contains("eval-mode"));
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

struct TwoViewDataset(std::path::PathBuf);
impl TwoViewDataset {
    fn new() -> Self {
        let unique = format!(
            "spirula-cli-heldout-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        std::fs::create_dir(&root).unwrap();
        std::fs::create_dir(root.join("images")).unwrap();
        for file in ["cameras.txt", "points3D.txt"] {
            std::fs::copy(tiny_colmap().join(file), root.join(file)).unwrap();
        }
        // The loader emits lexicographically sorted filenames, not COLMAP ID order.
        for file in ["a-train.png", "z-held.png"] {
            std::fs::copy(
                tiny_colmap().join("images/tiny.png"),
                root.join("images").join(file),
            )
            .unwrap();
        }
        std::fs::write(
            root.join("images.txt"),
            "1 1 0 0 0 0 0 0 1 a-train.png\n\n2 1 0 0 0 0.02 0 0 1 z-held.png\n\n",
        )
        .unwrap();
        Self(root)
    }
}
impl Drop for TwoViewDataset {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn requested_heldout_endpoint_emits_metric_before_single_finished() {
    let ds = TwoViewDataset::new();
    let out = run(
        &[
            "train-native-owner",
            "--dataset",
            ds.0.to_str().unwrap(),
            "--steps",
            "2",
            "--eval-index",
            "1",
        ],
        Duration::from_secs(180),
    );
    if out.status.code() != Some(0) {
        assert!(
            std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("every event must be valid JSON"))
        .collect();
    assert_eq!(lines.len(), 5, "{stdout}");
    assert_eq!(lines[0]["event"], "Started");
    assert_eq!(lines[3]["event"], "Evaluated");
    assert_eq!(lines[4]["event"], "Finished");
    for line in &lines[1..3] {
        assert_eq!(line["event"], "StepCommitted");
        assert_eq!(line["frame_index"], 0, "held-out frame must not be trained");
    }
    let metric = &lines[3];
    assert_eq!(metric["logical_step"], 2);
    assert_eq!(metric["steps_committed"], 2);
    assert_eq!(metric["frame_index"], 1);
    assert_eq!(metric["image_id"], 2);
    assert_eq!(metric["frame_id"], "z-held.png");
    assert!(metric["psnr"].as_f64().is_some_and(f64::is_finite));
    for field in ["prepared_digest", "plan_digest", "model_digest"] {
        let digest = metric[field].as_str().unwrap();
        assert_eq!(digest.len(), 64);
        assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()));
    }
    assert_eq!(metric["prepared_digest"], lines[0]["prepared_digest"]);
    assert_eq!(metric["plan_digest"], lines[0]["plan_digest"]);
    assert!(metric["training_elapsed_ms"].as_u64().is_some());
    assert!(metric["eval_elapsed_ms"].as_u64().is_some());
    assert_eq!(metric["intrinsics"].as_array().unwrap().len(), 4);
    assert_eq!(metric["rotation_column_major"].as_array().unwrap().len(), 9);
    assert_eq!(metric["translation"].as_array().unwrap().len(), 3);
    assert!(!stdout.contains("\"event\":\"Failed\""));
}

#[test]
fn eval_flag_usage_and_single_frame_refusal_do_not_silently_skip_requested_eval() {
    for tail in [
        vec!["--eval-index"],
        vec!["--eval-index", "abc"],
        vec!["--eval-index", "1", "--eval-index", "2"],
        vec!["--eval-mode", "interval", "--eval-index", "1"],
        vec!["--eval-interval", "8"],
        vec!["--eval-mode", "all", "--eval-interval", "8"],
        vec!["--eval-mode", "nope"],
    ] {
        let mut args = vec!["train-native-owner", "--dataset", "unused", "--steps", "2"];
        args.extend(tail.iter().copied());
        let out = run(&args, Duration::from_secs(5));
        assert_eq!(out.status.code(), Some(2), "{tail:?}");
    }
    let out = run(
        &[
            "train-native-owner",
            "--dataset",
            tiny_colmap().to_str().unwrap(),
            "--steps",
            "2",
            "--eval-index",
            "0",
        ],
        Duration::from_secs(10),
    );
    assert_eq!(out.status.code(), Some(1));
    assert!(!String::from_utf8_lossy(&out.stdout).contains("StepCommitted"));
    assert_eq!(
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .filter(|l| l.starts_with("error:"))
            .count(),
        1
    );
}

#[test]
fn interval_eval_mode_is_accepted_by_parser_and_help() {
    let help = run(&["help"], Duration::from_secs(5));
    assert!(String::from_utf8_lossy(&help.stdout).contains("--eval-interval"));
    let usage = run(
        &[
            "train-native-owner",
            "--dataset",
            "/no/such/dataset",
            "--steps",
            "1",
            "--eval-mode",
            "interval",
            "--eval-interval",
            "8",
        ],
        Duration::from_secs(10),
    );
    let err = String::from_utf8_lossy(&usage.stderr);
    assert!(
        !err.contains("unknown train-native-owner flag"),
        "interval flags must parse: {err}"
    );
    assert_ne!(
        usage.status.code(),
        Some(2),
        "missing dataset is runtime, not usage"
    );
}
