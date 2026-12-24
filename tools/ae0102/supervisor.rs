//! The sole process allowed to issue a first-step handoff. The attempt
//! directory is a permanent exclusive claim, even after an interrupted run.
use super::{bytes, create, digest, object, validate};
use serde_json::{Value, json};
use std::fs;
use std::io::{Read, Write};
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{self, Command, Stdio};

#[cfg(test)]
#[path = "supervisor-tests.rs"]
pub(super) mod tests;

pub(super) fn publish(path: &Path, value: &Value) {
    let pending = path.with_extension("pending");
    create(&pending, &serde_json::to_vec_pretty(value).unwrap());
    // Atomic, same-directory, no replacement even if two requests race.
    fs::hard_link(&pending, path).unwrap();
    fs::remove_file(pending).unwrap();
}

// Only absence is optional. A dangling link, directory or inaccessible receipt
// must never silently turn into an unsigned/missing one.
fn present(path: &Path) -> bool {
    match path.symlink_metadata() {
        Ok(meta) => {
            assert!(meta.is_file(), "invalid receipt {}", path.display());
            true
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => panic!("{}: {e}", path.display()),
    }
}

fn manifest(work: &Path, names: &[&str]) -> String {
    names
        .iter()
        .map(|name| {
            let file = work.join(name);
            assert!(present(&file));
            format!("{}  {}\n", digest(&file), file.display())
        })
        .collect()
}

const REVIEW: &[&str] = &["cpu.sha256", "entry.status", "entry-results.log"];
// The optional pre-device summary must describe *this* pair. A post-run
// archive checksum can pass shasum -c while naming another directory entirely.
const RELEASE: &[&str] = &[
    "cpu.sha256",
    "build/build.sha256",
    "build/cpp.source",
    "build/rust.source",
    "build/release/spirula",
    "build/build/release/spirula",
    "entry.status",
    "resource.status",
];

fn binding(work: &Path) -> Value {
    let build = work.join("build");
    assert!(present(&work.join("cpu.sha256")));
    let mut binding = json!({
        "work":work, "cpu":digest(&work.join("cpu.sha256")),
        "build":digest(&build.join("build.sha256")),
        "mapping":digest(&work.join("interface/input-mapping.json")),
        "initial":digest(&work.join("interface/rust/rust.bin")),
        "validator":digest(&build.join("step-validator")),
        "entry":spirula_io::sha256_hex(include_bytes!("first-step.sh")),
    });
    for (name, key) in [
        ("entry.status", "entry_status"),
        ("resource.status", "resource_status"),
    ] {
        let path = work.join(name);
        if present(&path) {
            let data = bytes(&path);
            assert_eq!(data, b"0\n", "failed {name}");
            binding[key] = json!(spirula_io::sha256_hex(&data));
        }
    }
    for (name, key, files) in [
        ("review.sha256", "review", REVIEW),
        (
            "release-artifact-summary.sha256",
            "release_artifact_summary",
            RELEASE,
        ),
    ] {
        let path = work.join(name);
        if present(&path) {
            let data = bytes(&path);
            assert_eq!(data, manifest(work, files).as_bytes(), "stale {name}");
            binding[key] = json!(spirula_io::sha256_hex(&data));
        }
    }
    for side in ["cpp", "rust"] {
        binding[side] = json!({
            "source":fs::read_to_string(build.join(format!("{side}.source"))).unwrap().trim(),
            "producer":digest(&build.join(format!("capture-{side}"))),
            "rgb":digest(&work.join(format!("interface/{side}/{side}.rgb"))),
        });
    }
    assert_eq!(binding["cpp"]["rgb"], binding["rust"]["rgb"]);
    binding
}

pub(super) fn check_receipts(work: &Path, checked_cpu: &str) {
    let current = if work.join("attempt").try_exists().unwrap() {
        read_run(work)["binding"].clone()
    } else {
        binding(work)
    };
    assert_eq!(
        current["cpu"], checked_cpu,
        "CPU receipt replaced after verification"
    );
}

fn begin(work: &Path) -> Value {
    let inputs = binding(work);
    let attempt = work.join("attempt");
    fs::create_dir(&attempt).expect("R7 attempt already claimed or unavailable");
    let mut nonce = [0; 32];
    fs::File::open("/dev/urandom")
        .unwrap()
        .read_exact(&mut nonce)
        .unwrap();
    let run =
        json!({"id":spirula_io::sha256_hex(&nonce), "supervisor":process::id(), "binding":inputs});
    publish(&attempt.join("run.json"), &run);
    run
}

pub(super) fn read_run(work: &Path) -> Value {
    let run = object(&bytes(&work.join("attempt/run.json")));
    assert_eq!(run["binding"], binding(work));
    assert_eq!(run["id"].as_str().unwrap().len(), 64);
    assert!(run["supervisor"].as_u64().unwrap() > 1);
    run
}

fn ticket(work: &Path, side: &str, pid: u32) -> Value {
    let attempt = work.join("attempt");
    let mut value = json!({"side":side,"pid":pid,"run_sha256":digest(&attempt.join("run.json"))});
    if side == "rust" {
        check_completion(work, "cpp");
        value["cpp_completion_sha256"] = json!(digest(&attempt.join("complete-cpp.json")));
    }
    value
}

pub(super) fn claim(work: &Path, side: &str) -> Value {
    let path = work.join(format!("attempt/{side}.claim"));
    let claim = object(&bytes(&path));
    assert_eq!(bytes(&path), serde_json::to_vec(&claim).unwrap());
    let pid = u32::try_from(claim["pid"].as_u64().unwrap()).unwrap();
    assert!(pid > 1);
    assert_eq!(claim, ticket(work, side, pid));
    claim
}

fn completion(work: &Path, side: &str) -> Value {
    let attempt = work.join("attempt");
    let seal = attempt.join(format!("finish-{side}.json"));
    let claim = claim(work, side);
    let exit = json!({"pid":claim["pid"],"code":0,"signal":null});
    assert_eq!(
        bytes(&attempt.join(format!("{side}.exit"))),
        serde_json::to_vec(&exit).unwrap()
    );
    json!({"run":read_run(work), "claim":claim, "exit":exit,
        "seal_sha256":digest(&seal), "artifacts":object(&bytes(&seal))})
}

pub(super) fn check_completion(work: &Path, side: &str) {
    let path = work.join(format!("attempt/complete-{side}.json"));
    assert_eq!(
        bytes(&path),
        serde_json::to_vec_pretty(&completion(work, side)).unwrap()
    );
}

// The shell gate execs admission in place. Check both live parent images
// against the canonical executable paths before accepting the inherited pipe.
fn parent_of(pid: u32, image: &Path) -> u32 {
    let mut path = [0u8; 4096];
    let mut info = std::mem::MaybeUninit::<libc::proc_bsdinfo>::uninit();
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as i32;
    // SAFETY: libproc writes only into the two sized local buffers. The
    // fixed-layout result is used only on a complete successful read.
    unsafe {
        let n = libc::proc_pidpath(pid as i32, path.as_mut_ptr().cast(), path.len() as u32);
        assert!(n > 0);
        assert_eq!(&path[..n as usize], image.as_os_str().as_encoded_bytes());
        assert_eq!(
            libc::proc_pidinfo(
                pid as i32,
                libc::PROC_PIDTBSDINFO,
                0,
                info.as_mut_ptr().cast(),
                size
            ),
            size
        );
        info.assume_init().pbi_ppid
    }
}

fn accept(work: &Path, side: &str, probe: u32, supervisor: u32, message: &[u8]) {
    let run = read_run(work);
    assert_eq!(run["supervisor"], supervisor);
    let expected = ticket(work, side, probe);
    assert_eq!(message, serde_json::to_vec(&expected).unwrap());
    create(&work.join(format!("attempt/{side}.claim")), message);
}

pub(super) fn admit(work: &Path, side: &str) {
    check_receipts(work, &std::env::var("R7_CHECKED_CPU").unwrap());
    let build = work.join("build");
    let child = parent_of(process::id(), &build.join("step-validator"));
    let parent = parent_of(child, &build.join(format!("capture-{side}")));
    parent_of(parent, &build.join("step-validator"));
    if side == "rust" {
        validate(work, "cpp", 136029);
        check_completion(work, "cpp");
    }
    let mut message = Vec::new();
    std::io::stdin()
        .take(1024)
        .read_to_end(&mut message)
        .unwrap();
    accept(work, side, child, parent, &message);
}

fn serial(work: &Path, mut command: impl FnMut(&str) -> Command, verify: impl Fn(&str)) {
    let run = begin(work);
    let attempt = work.join("attempt");
    let mut cpp_completion = Value::Null;
    for side in ["cpp", "rust"] {
        assert_eq!(read_run(work), run);
        if side == "rust" {
            check_completion(work, "cpp");
            assert_eq!(completion(work, "cpp"), cpp_completion);
        }
        let log = fs::File::create_new(attempt.join(format!("{side}.log"))).unwrap();
        let mut child = command(side)
            .stdin(Stdio::piped())
            .stdout(log.try_clone().unwrap())
            .stderr(log)
            .spawn()
            .unwrap();
        let mut grant = json!({"side":side,"pid":child.id(),
            "run_sha256":spirula_io::sha256_hex(&serde_json::to_vec_pretty(&run).unwrap())});
        if side == "rust" {
            grant["cpp_completion_sha256"] = json!(spirula_io::sha256_hex(
                &serde_json::to_vec_pretty(&cpp_completion).unwrap()
            ));
        }
        let sent = child
            .stdin
            .take()
            .unwrap()
            .write_all(&serde_json::to_vec(&grant).unwrap());
        let status = child.wait().unwrap();
        let exit = json!({"pid":child.id(),"code":status.code(),"signal":status.signal()});
        create(
            &attempt.join(format!("{side}.exit")),
            &serde_json::to_vec(&exit).unwrap(),
        );
        assert_eq!(status.code(), Some(0), "{side} terminated: {status}");
        sent.unwrap();
        assert_eq!(claim(work, side), grant);
        let verified = completion(work, side);
        assert_eq!(verified["run"], run);
        verify(side);
        assert_eq!(completion(work, side), verified);
        publish(&attempt.join(format!("complete-{side}.json")), &verified);
        if side == "cpp" {
            cpp_completion = verified;
        }
    }
}

pub(super) fn supervise(work: &Path, map: &Value) {
    let inputs = binding(work);
    assert!(inputs["entry_status"].is_string() && inputs["resource_status"].is_string());
    assert!(inputs["release_artifact_summary"].is_string());
    serial(
        work,
        |side| {
            let mut cmd = Command::new(work.join(format!("build/capture-{side}")));
            cmd.env_clear()
                .env("HOME", "/Users/tfjiang")
                .env("PATH", "/usr/bin:/bin")
                .env("LC_ALL", "C")
                .arg("--capture")
                .arg(map["probe_inputs"][side][0].as_str().unwrap())
                .arg(map["dataset_realpath"].as_str().unwrap())
                .arg(work.join("attempt").join(side));
            cmd
        },
        |side| {
            let mode = if side == "cpp" { "cpp" } else { "verify-pair" };
            validate(work, mode, 136029);
        },
    );
    check_completion(work, "rust");
}
