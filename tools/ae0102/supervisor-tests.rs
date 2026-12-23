use super::*;
use std::panic::catch_unwind;
use std::time::{Duration, Instant};

fn simulated_claim(work: &Path, side: &str) {
    let pid = process::id();
    let message = serde_json::to_vec(&ticket(work, side, pid)).unwrap();
    accept(work, side, pid, pid, &message);
}

pub(crate) fn start_fixture(work: &Path) {
    begin(work);
    for side in ["cpp", "rust"] {
        fs::rename(
            work.join("samples").join(side),
            work.join("attempt").join(side),
        )
        .unwrap();
    }
    simulated_claim(work, "cpp");
}

pub(crate) fn complete_fixture(work: &Path) {
    complete_with(work, |_, _| {});
}

pub(crate) fn complete_with(work: &Path, mutate: impl Fn(&Path, bool)) {
    for side in ["cpp", "rust"] {
        if side == "rust" {
            simulated_claim(work, side);
            crate::tests::export_fixture(work);
            mutate(work, false);
        }
        validate(work, &format!("finish-{side}"), 1);
        create(
            &work.join(format!("attempt/{side}.exit")),
            &serde_json::to_vec(&json!({"pid":process::id(),"code":0,"signal":null})).unwrap(),
        );
        if side == "rust" {
            mutate(work, true);
        }
        validate(work, if side == "cpp" { "cpp" } else { "verify-pair" }, 1);
        publish(
            &work.join(format!("attempt/complete-{side}.json")),
            &completion(work, side),
        );
    }
}

pub(crate) fn install_receipts(work: &Path) {
    for name in ["entry.status", "resource.status"] {
        create(&work.join(name), b"0\n");
    }
    create(&work.join("entry-results.log"), b"fixture entry results");
    for name in ["build/release", "build/build/release"] {
        fs::create_dir_all(work.join(name)).unwrap();
        create(&work.join(name).join("spirula"), name.as_bytes());
    }
    create(
        &work.join("review.sha256"),
        manifest(work, REVIEW).as_bytes(),
    );
    create(
        &work.join("release-artifact-summary.sha256"),
        manifest(work, RELEASE).as_bytes(),
    );
}

fn setup() -> spirula_io::TempHarness {
    let tmp = spirula_io::TempHarness::new().unwrap();
    let work = &tmp.path().canonicalize().unwrap();
    fs::create_dir(work.join("build")).unwrap();
    for name in ["cpu.sha256", "build/build.sha256", "build/step-validator"] {
        create(&work.join(name), name.as_bytes());
    }
    for side in ["cpp", "rust"] {
        create(&work.join(format!("build/capture-{side}")), side.as_bytes());
        create(&work.join(format!("build/{side}.source")), side.as_bytes());
        fs::create_dir_all(work.join("interface").join(side)).unwrap();
        create(&work.join(format!("interface/{side}/{side}.rgb")), b"rgb");
    }
    create(&work.join("interface/input-mapping.json"), b"{}");
    create(&work.join("interface/rust/rust.bin"), b"simulated");
    install_receipts(work);
    tmp
}

#[test]
fn receipts_reject_cross_batch_and_post_seal_replacement() {
    let tmp = setup();
    let work = tmp.path().canonicalize().unwrap();
    let other = setup();
    let hash = digest(&work.join("cpu.sha256"));
    check_receipts(&work, &hash);
    assert!(catch_unwind(|| check_receipts(&work, "different")).is_err());
    for name in ["review.sha256", "release-artifact-summary.sha256"] {
        let path = work.join(name);
        let saved = bytes(&path);
        fs::copy(other.path().join(name), &path).unwrap();
        assert!(catch_unwind(|| begin(&work)).is_err());
        assert!(!work.join("attempt").exists());
        fs::write(path, saved).unwrap();
    }
    let run = begin(&work);
    for name in [
        "cpu.sha256",
        "review.sha256",
        "entry.status",
        "resource.status",
        "release-artifact-summary.sha256",
    ] {
        let path = work.join(name);
        let saved = bytes(&path);
        fs::remove_file(&path).unwrap();
        assert!(catch_unwind(|| check_receipts(&work, &hash)).is_err());
        std::os::unix::fs::symlink(other.path().join(name), &path).unwrap();
        assert!(catch_unwind(|| simulated_claim(&work, "cpp")).is_err());
        fs::remove_file(&path).unwrap();
        fs::write(&path, b"1\n").unwrap();
        assert!(catch_unwind(|| simulated_claim(&work, "cpp")).is_err());
        assert!(!work.join("attempt/cpp.claim").exists());
        fs::write(path, saved).unwrap();
        assert_eq!(read_run(&work), run);
    }
}

fn wait_for(path: &Path) {
    let start = Instant::now();
    while !path.exists() {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "timeout {path:?}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn missing_unsigned_review_receipt_does_not_block_claim() {
    let tmp = setup();
    let work = tmp.path().canonicalize().unwrap();
    fs::remove_file(work.join("review.sha256")).unwrap();
    let run = begin(&work);
    assert!(run["binding"].get("review").is_none());
}

// Explicit subprocess entry, excluded from discovery runs. It only invokes
// the CPU readback double and has no route to either production executable.
#[test]
#[ignore]
fn probe() {
    let work = std::env::current_dir().unwrap();
    let attempt = work.join("attempt");
    let side = std::env::var("TEST_SIDE").unwrap();
    let fault = std::env::var("TEST_FAULT").unwrap();
    let image = std::env::current_exe().unwrap().canonicalize().unwrap();
    let pid = process::id();
    let parent = parent_of(pid, &image);
    parent_of(parent, &image);
    let mut message = Vec::new();
    std::io::stdin().read_to_end(&mut message).unwrap();
    accept(&work, &side, pid, parent, &message);
    create(&attempt.join(format!("{side}.started")), b"once");
    if side == "cpp" {
        let status = Command::new(Path::new(env!("R7_BUILD")).join("readback-test"))
            .arg(&fault)
            .status()
            .unwrap();
        if !status.success() {
            process::exit(status.code().unwrap_or(2));
        }
    }
    publish(
        &attempt.join(format!("finish-{side}.json")),
        &json!({"sample":side}),
    );
    if side == "rust" && fault == "rust-exit" {
        process::exit(7);
    }
    if side == "cpp" {
        match fault.as_str() {
            "exit" => process::exit(7),
            "signal" => {
                Command::new("/bin/kill")
                    .args(["-KILL", &pid.to_string()])
                    .status()
                    .unwrap();
                panic!("signal failed");
            }
            "slow" => wait_for(&attempt.join("release")),
            "bad-seal" => fs::write(attempt.join("finish-cpp.json"), b"{}").unwrap(),
            _ => (),
        }
    }
}

fn simulate(work: &Path, fault: &str) {
    serial(
        work,
        |side| {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.current_dir(work)
                .args([
                    "--ignored",
                    "--exact",
                    "supervisor::tests::probe",
                    "--nocapture",
                ])
                .env("TEST_SIDE", side)
                .env("TEST_FAULT", fault);
            cmd
        },
        |side| {
            assert_eq!(
                object(&bytes(&work.join(format!("attempt/finish-{side}.json")))),
                json!({"sample":side})
            );
        },
    );
}

fn require_stopped(work: &Path) {
    let attempt = work.join("attempt");
    assert!(attempt.join("cpp.claim").is_file());
    for name in [
        "complete-cpp.json",
        "rust.claim",
        "rust.started",
        "rust.log",
        "complete-rust.json",
    ] {
        assert!(!attempt.join(name).exists(), "unexpected {name}");
    }
    assert!(catch_unwind(|| begin(work)).is_err());
}

#[test]
fn wrong_parent_pid_and_bad_grant_cannot_claim() {
    let tmp = setup();
    let work = tmp.path().canonicalize().unwrap();
    begin(&work);
    let pid = process::id();
    let grant = serde_json::to_vec(&ticket(&work, "cpp", pid)).unwrap();
    for (child, parent, message) in [
        (pid + 1, pid, grant.as_slice()),
        (pid, pid + 1, grant.as_slice()),
        (pid, pid, b"{}".as_slice()),
    ] {
        assert!(catch_unwind(|| accept(&work, "cpp", child, parent, message)).is_err());
        assert!(!work.join("attempt/cpp.claim").exists());
    }
}

#[test]
fn readback_failures_stop_before_seal() {
    for fault in [
        "loss.rgb",
        "loss.ssim",
        "S1.optimizer.age",
        "S1.optimizer.means.packed",
        "S1.optimizer.means.bounds",
        "S1.features_sh.packed",
        "S1.features_sh.bounds",
        "cpp.S1.means",
        "partial",
        "terminal",
    ] {
        let tmp = setup();
        let work = tmp.path().canonicalize().unwrap();
        assert!(catch_unwind(|| simulate(&work, fault)).is_err());
        require_stopped(&work);
        assert_eq!(object(&bytes(&work.join("attempt/cpp.exit")))["code"], 1);
        assert!(!work.join("attempt/finish-cpp.json").exists());
        let log = fs::read_to_string(work.join("attempt/cpp.log")).unwrap();
        let error = match fault {
            "partial" => "cpp.S1.means: partial D2H".to_owned(),
            "terminal" => "S1.before_seal: late backend error".to_owned(),
            field => format!("{field}: first D2H error"),
        };
        assert!(log.contains(&error), "{log}");
    }
}

#[test]
fn nonzero_signal_and_invalid_seal_block_rust() {
    let tmp = setup();
    let work = tmp.path().canonicalize().unwrap();
    assert!(catch_unwind(|| simulate(&work, "rust-exit")).is_err());
    assert_eq!(object(&bytes(&work.join("attempt/rust.exit")))["code"], 7);
    assert!(work.join("attempt/finish-rust.json").is_file());
    assert!(!work.join("attempt/complete-rust.json").exists());
    for fault in ["exit", "signal", "bad-seal"] {
        let tmp = setup();
        let work = tmp.path().canonicalize().unwrap();
        assert!(catch_unwind(|| simulate(&work, fault)).is_err());
        assert!(work.join("attempt/finish-cpp.json").exists());
        let exit = object(&bytes(&work.join("attempt/cpp.exit")));
        match fault {
            "exit" => assert_eq!(exit["code"], 7),
            "signal" => assert_eq!(exit["signal"], 9),
            _ => assert_eq!(exit["code"], 0),
        }
        require_stopped(&work);
    }
}

#[test]
fn slow_exit_excludes_early_rust_and_concurrent_attempts() {
    let tmp = setup();
    let work = tmp.path().canonicalize().unwrap();
    let attempt = work.join("attempt");
    std::thread::scope(|scope| {
        let handle = scope.spawn(|| simulate(&work, "slow"));
        wait_for(&attempt.join("finish-cpp.json"));
        assert!(catch_unwind(|| simulate(&work, "zero")).is_err());
        assert!(catch_unwind(|| simulated_claim(&work, "rust")).is_err());
        require_stopped(&work);
        create(&attempt.join("release"), b"exit now");
        handle.join().unwrap();
    });
    check_completion(&work, "rust");
    for side in ["cpp", "rust"] {
        assert!(attempt.join(format!("{side}.started")).is_file());
        assert!(catch_unwind(|| simulated_claim(&work, side)).is_err());
    }
    assert!(catch_unwind(|| simulate(&work, "zero")).is_err());
}

#[test]
fn valid_zero_and_completion_binding() {
    let tmp = setup();
    let work = tmp.path().canonicalize().unwrap();
    simulate(&work, "zero");
    check_completion(&work, "rust");
    let other = setup();
    let other = other.path().canonicalize().unwrap();
    simulate(&other, "zero");
    for name in [
        "attempt/run.json",
        "attempt/finish-cpp.json",
        "attempt/complete-cpp.json",
        "attempt/cpp.claim",
        "attempt/cpp.exit",
        "cpu.sha256",
        "review.sha256",
    ] {
        let path = work.join(name);
        let saved = bytes(&path);
        fs::remove_file(&path).unwrap();
        assert!(catch_unwind(|| ticket(&work, "rust", 99)).is_err());
        fs::write(&path, b"{}").unwrap();
        assert!(catch_unwind(|| ticket(&work, "rust", 99)).is_err());
        if name == "attempt/complete-cpp.json" {
            fs::copy(other.join(name), &path).unwrap();
            assert!(catch_unwind(|| ticket(&work, "rust", 99)).is_err());
        }
        fs::write(path, saved).unwrap();
    }
    check_completion(&work, "rust");
}
