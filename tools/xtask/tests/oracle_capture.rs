//! Public command failure semantics; these tests never invoke Python/C++.
use spirula_io::temp_harness::TempHarness;
use std::fs;
use std::process::Command;

#[test]
fn existing_destination_is_rejected_before_build_or_reference_execution() {
    let temp = TempHarness::new().unwrap();
    let out = temp.path().join("existing capture with spaces");
    fs::create_dir(&out).unwrap();
    fs::write(out.join("sentinel"), b"original").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_spirula-xtask"))
        .args(["oracle-capture", "--build"])
        .arg(temp.path().join("missing build"))
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("destination already exists"));
    assert_eq!(fs::read(out.join("sentinel")).unwrap(), b"original");
    assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 1);
}

#[test]
fn missing_receipt_and_incomplete_capture_are_rejected_without_publication() {
    let temp = TempHarness::new().unwrap();
    let build = temp.path().join("unadmitted build");
    fs::create_dir(&build).unwrap();
    let out = temp.path().join("capture");
    let output = Command::new(env!("CARGO_BIN_EXE_spirula-xtask"))
        .args(["oracle-capture", "--build"])
        .arg(&build)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(!out.exists());
    let output = Command::new(env!("CARGO_BIN_EXE_spirula-xtask"))
        .args(["oracle-check", "--capture"])
        .arg(&build)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert_eq!(fs::read_dir(&build).unwrap().count(), 0);
}

#[test]
fn invalid_cli_arguments_do_not_start_capture() {
    for arguments in [
        vec!["oracle-capture", "--out"],
        vec!["oracle-check", "--build", "missing"],
        vec!["oracle-capture", "--out", "a", "--out", "b"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_spirula-xtask"))
            .args(arguments)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
}
