//! CLI train delegates PNG encode/publish to application (no spirula-io edge).
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "spirula-train-png-{}-{}-{}-{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(cwd: &Path, args: &[&str], budget: Duration) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_spirula"))
        .current_dir(cwd)
        .args(args)
        .env("SPIRULA_ERROR_CODES", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + budget;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return child.wait_with_output().expect("output"),
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Ok(None) | Err(_) => {
                let _ = child.kill();
                return child.wait_with_output().expect("killed output");
            }
        }
    }
}

#[test]
fn train_missing_dataset_fails_without_creating_output() {
    let dir = TempDir::new("missing");
    let output = dir.0.join("out.png");
    let out = run(
        &dir.0,
        &[
            "train",
            "--dataset",
            "does-not-exist",
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--out",
            "out.png",
        ],
        Duration::from_secs(30),
    );
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(err.lines().filter(|l| l.starts_with("error:")).count(), 1);
    assert!(!output.exists(), "failed train must not publish a PNG");
    assert!(
        !dir.0
            .read_dir()
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().contains(".spirula-tmp.")),
        "failed train must not leave temp siblings"
    );
}

#[test]
fn train_tiny_dataset_publishes_opaque_rgb_png_via_application() {
    let dataset =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    let dir = TempDir::new("gpu");
    let output = dir.0.join("result.png");
    let out = run(
        &dir.0,
        &[
            "train",
            "--dataset",
            dataset.to_str().unwrap(),
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--out",
            "result.png",
        ],
        Duration::from_secs(120),
    );
    match out.status.code() {
        Some(0) => {
            let png = fs::read(&output).unwrap();
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
            assert_eq!((png[24], png[25]), (8, 2), "opaque RGB8 PNG required");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains("trained step=") && stdout.contains("output="),
                "stdout={stdout}"
            );
            assert!(
                stdout.contains("result.png") || stdout.contains(output.to_string_lossy().as_ref()),
                "stdout should name output path: {stdout}"
            );
        }
        Some(1) => assert!(
            std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
            "required GPU train PNG failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        other => panic!(
            "unexpected exit {other:?}: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
    }
}
