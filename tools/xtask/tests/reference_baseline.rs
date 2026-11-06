//! The executable gate must fail closed, rather than downgrade bad reference
//! identities to a warning or run a full workspace/GPU gate afterward.
use spirula_io::temp_harness::TempHarness;
use std::fs;
use std::process::Command;

#[test]
fn explicitly_missing_reference_fails_baseline_and_verify_before_cargo_gates() {
    let temp = TempHarness::new().unwrap();
    let missing = temp.path().join("missing reference with spaces");
    for command in ["baseline", "verify"] {
        let out = Command::new(env!("CARGO_BIN_EXE_spirula-xtask"))
            .arg(command)
            .env("SPIRULA_REFERENCE_REPO", &missing)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{command} must fail");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("reference root unavailable"), "{stderr}");
        assert!(!stdout.contains("verify: ok"));
        assert!(!stdout.contains("== check =="));
        assert!(!stdout.contains("== test =="));
        assert!(!missing.exists());
    }
}

#[test]
fn existing_wrong_checkout_and_bare_repository_are_not_skipped() {
    let temp = TempHarness::new().unwrap();
    for bare in [false, true] {
        let repo = temp
            .path()
            .join(if bare { "bare" } else { "wrong checkout" });
        fs::create_dir(&repo).unwrap();
        let mut init = Command::new("git");
        init.arg("-C").arg(&repo).args(["init", "-q"]);
        if bare {
            init.arg("--bare");
        }
        assert!(init.status().unwrap().success());
        let out = Command::new(env!("CARGO_BIN_EXE_spirula-xtask"))
            .arg("verify")
            .env("SPIRULA_REFERENCE_REPO", &repo)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("reference identity failed"));
        assert!(!String::from_utf8_lossy(&out.stdout).contains("== test =="));
    }
}

#[test]
fn baseline_rejects_git_environment_redirect_instead_of_certifying_another_repo() {
    let temp = TempHarness::new().unwrap();
    let fake = temp.path().join("not a repo");
    fs::create_dir(&fake).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_spirula-xtask"))
        .args(["baseline", "--repo"])
        .arg(&fake)
        .env("GIT_DIR", spirula_xtask::workspace_root().join(".git"))
        .env("GIT_WORK_TREE", spirula_xtask::workspace_root())
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("checkout root"));
}
