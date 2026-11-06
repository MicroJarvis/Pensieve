//! S00 offline capture. The normal Rust gate never executes C++ or Python.
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const SCHEMA: &str = "spirula.oracle_capture.v1";
const RECEIPT_LIMIT: u64 = 16 << 20;
const RAW_LIMIT: u64 = 8 << 20;
const LOG_LIMIT: u64 = 1 << 20;
const REPORT_LIMIT: u64 = 64 << 10;
const MANIFEST_LIMIT: u64 = 256 << 10;
const FILES: [(&str, u64); 7] = [
    ("build-receipt.json", RECEIPT_LIMIT),
    ("admission-before.json", REPORT_LIMIT),
    ("admission-before.stderr", LOG_LIMIT),
    ("raw.json", RAW_LIMIT),
    ("observer.stderr", LOG_LIMIT),
    ("admission-after.json", REPORT_LIMIT),
    ("admission-after.stderr", LOG_LIMIT),
];
static SEQ: AtomicU64 = AtomicU64::new(0);

fn err(error: impl std::fmt::Display) -> String {
    error.to_string()
}
fn regular(path: &Path) -> Result<(), String> {
    let meta = fs::symlink_metadata(path).map_err(err)?;
    if !meta.is_file() || path.canonicalize().map_err(err)? != path {
        return Err(format!(
            "not a regular canonical file (links refused): {}",
            path.display()
        ));
    }
    Ok(())
}
fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    regular(path)?;
    if fs::metadata(path).map_err(err)?.len() > limit {
        return Err(format!("file exceeds budget: {}", path.display()));
    }
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(err)?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(err)?;
    if bytes.len() as u64 > limit {
        return Err("file grew beyond budget".into());
    }
    Ok(bytes)
}
fn json_file(path: &Path, limit: u64) -> Result<Value, String> {
    serde_json::from_slice(&read_bounded(path, limit)?).map_err(err)
}
fn hash_file(path: &Path, limit: u64) -> Result<Value, String> {
    regular(path)?;
    let before = fs::metadata(path).map_err(err)?;
    if before.len() > limit {
        return Err("file exceeds hash budget".into());
    }
    let mut input = File::open(path).map_err(err)?;
    let mut hash = Sha256::new();
    let mut bytes = 0u64;
    let mut block = [0u8; 65536];
    loop {
        let count = input.read(&mut block).map_err(err)?;
        if count == 0 {
            break;
        }
        bytes = bytes
            .checked_add(count as u64)
            .ok_or("hash byte overflow")?;
        if bytes > limit {
            return Err("file grew beyond hash budget".into());
        }
        hash.update(&block[..count]);
    }
    let after = fs::metadata(path).map_err(err)?;
    if bytes != before.len()
        || bytes != after.len()
        || before.modified().map_err(err)? != after.modified().map_err(err)?
    {
        return Err("file changed while hashing".into());
    }
    Ok(json!({"bytes":bytes,"sha256":format!("{:x}", hash.finalize())}))
}
fn exclusive(path: &Path) -> Result<File, String> {
    OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(err)
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = exclusive(path)?;
    file.write_all(bytes).map_err(err)?;
    file.sync_all().map_err(err)
}
fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let mut bytes = serde_json::to_vec_pretty(value).map_err(err)?;
    bytes.push(b'\n');
    write_new(path, &bytes)
}
fn destination(out: &Path) -> Result<PathBuf, String> {
    let name = out
        .file_name()
        .ok_or("destination requires a normal final component")?;
    if !matches!(
        Path::new(name).components().next(),
        Some(Component::Normal(_))
    ) {
        return Err("invalid destination name".into());
    }
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let absolute = std::env::current_dir().map_err(err)?.join(parent);
    // macOS /tmp and /var are system aliases. Normalize only these root
    // prefixes; a caller-controlled symlink parent is still refused.
    let canonical = absolute.canonicalize().map_err(err)?;
    let mut walk = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::ParentDir => return Err("destination parent must not contain '..'".into()),
            Component::CurDir => continue,
            _ => walk.push(component),
        }
        if fs::symlink_metadata(&walk)
            .map_err(err)?
            .file_type()
            .is_symlink()
            && walk != Path::new("/tmp")
            && walk != Path::new("/var")
        {
            return Err("destination parent contains a symlink".into());
        }
    }
    let out = canonical.join(name);
    match fs::symlink_metadata(&out) {
        Ok(_) => Err("destination already exists (refusing overwrite)".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(out),
        Err(e) => Err(err(e)),
    }
}
fn staging(parent: &Path) -> Result<PathBuf, String> {
    for _ in 0..64 {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(err)?
            .as_nanos();
        let path = parent.join(format!(
            ".spirula-oracle-{}-{nanos}-{id}",
            std::process::id()
        ));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(err(e)),
        }
    }
    Err("could not exclusively create capture staging".into())
}

#[derive(Debug)]
struct Plan {
    root: PathBuf,
    receipt: Vec<u8>,
    binary: PathBuf,
    binary_identity: Value,
    raw_identity: Value,
}
fn plan(root: &Path) -> Result<Plan, String> {
    let root = root.canonicalize().map_err(err)?;
    let receipt = read_bounded(&root.join("receipt.json"), RECEIPT_LIMIT)?;
    let data: Value = serde_json::from_slice(&receipt).map_err(err)?;
    if data["schema"] != "spirula.reference_build.v1"
        || data["root"] != root.to_string_lossy().as_ref()
        || data["observer"] != "observer"
        || data["source_identity"]["commit"] != crate::reference::REFERENCE_COMMIT
    {
        return Err("build receipt schema/root/observer/pin mismatch".into());
    }
    let binary = root.join("observer");
    let binary_identity = data["inventory"]["observer"].clone();
    if hash_file(&binary, 2 << 30)? != binary_identity {
        return Err("observer binary differs from build receipt".into());
    }
    let raw_identity = data["inventory"]["capture.json"].clone();
    if hash_file(&root.join("capture.json"), RAW_LIMIT)? != raw_identity {
        return Err("build raw capture differs from receipt".into());
    }
    Ok(Plan {
        root,
        receipt,
        binary,
        binary_identity,
        raw_identity,
    })
}

/// Capture only the fixed, fully admitted production host observer. On failure,
/// the error names a private staging directory retaining bounded raw output.
/// The supplied cancellation flag is cooperative and checked while pipes drain.
pub fn capture_reference(
    build: &Path,
    out: &Path,
    canceled: &AtomicBool,
) -> Result<PathBuf, String> {
    let out = destination(out)?;
    let plan = plan(build)?;
    if out.starts_with(&plan.root)
        || plan.root.starts_with(&out)
        || out.starts_with(crate::workspace_root())
    {
        return Err("capture destination must be external to build and Rust workspace".into());
    }
    capture(&plan, &out, canceled, admission, |_| Ok(()))
}

fn admission(plan: &Plan, stage: &Path, label: &str, canceled: &AtomicBool) -> Result<(), String> {
    let mut command = Command::new("python3");
    command
        .args(["-I", "-B"])
        .arg(crate::workspace_root().join("tools/s00-oracle/reference_build.py"))
        .arg("check")
        .arg("--root")
        .arg(&plan.root)
        .arg("--binary")
        .arg(&plan.binary);
    run_bounded(
        &mut command,
        stage,
        &format!("{label}.json"),
        &format!("{label}.stderr"),
        REPORT_LIMIT,
        LOG_LIMIT,
        Duration::from_secs(180),
        canceled,
    )?;
    let report = json_file(&stage.join(format!("{label}.json")), REPORT_LIMIT)?;
    if report["schema"] != "spirula.reference_build.v1" || report["status"] != "verified" {
        return Err("build checker did not verify receipt".into());
    }
    if read_bounded(&plan.root.join("receipt.json"), RECEIPT_LIMIT)? != plan.receipt {
        return Err("build receipt changed during admission/capture".into());
    }
    if hash_file(&plan.binary, 2 << 30)? != plan.binary_identity {
        return Err("observer binary changed during capture".into());
    }
    Ok(())
}

fn capture(
    plan: &Plan,
    out: &Path,
    canceled: &AtomicBool,
    admit: impl Fn(&Plan, &Path, &str, &AtomicBool) -> Result<(), String>,
    before_publish: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<PathBuf, String> {
    let parent = out.parent().ok_or("destination lacks parent")?;
    let stage = staging(parent)?;
    let result = (|| {
        write_new(&stage.join("build-receipt.json"), &plan.receipt)?;
        admit(plan, &stage, "admission-before", canceled)?;
        let mut command = Command::new(&plan.binary);
        command.current_dir(&plan.root);
        run_bounded(
            &mut command,
            &stage,
            "raw.json",
            "observer.stderr",
            RAW_LIMIT,
            LOG_LIMIT,
            Duration::from_secs(30),
            canceled,
        )?;
        if hash_file(&stage.join("raw.json"), RAW_LIMIT)? != plan.raw_identity {
            return Err(
                "observer raw output differs from admitted build capture (truncated/changed)"
                    .into(),
            );
        }
        validate_raw(&stage.join("raw.json"))?;
        admit(plan, &stage, "admission-after", canceled)?;
        let mut files = serde_json::Map::new();
        for (name, limit) in FILES {
            files.insert(name.into(), hash_file(&stage.join(name), limit)?);
        }
        let checker = crate::workspace_root().join("tools/s00-oracle/reference_build.py");
        let checker_identity = hash_file(&checker, LOG_LIMIT)?;
        write_json(
            &stage.join("manifest.json"),
            &json!({
                "schema":SCHEMA, "scope":"host_step_config", "reference_commit":crate::reference::REFERENCE_COMMIT,
                "observer":plan.binary, "observer_identity":plan.binary_identity,
                "build_root":plan.root, "checker_identity":checker_identity,
                "files":files, "stdout_limit":RAW_LIMIT, "stderr_limit":LOG_LIMIT,
                "observer_timeout_seconds":30, "admission_timeout_seconds":180,
                "status":"complete", "cases":27
            }),
        )?;
        check_capture(&stage)?;
        before_publish(&stage)?;
        if canceled.load(Ordering::Relaxed) {
            return Err("capture canceled before publication".into());
        }
        // Recheck after any pre-publish work. Nothing may appear inside stage.
        check_capture(&stage)?;
        publish(&stage, out)?;
        Ok(out.to_path_buf())
    })();
    result.map_err(|e: String| {
        format!(
            "{e}; unpublished raw evidence retained at {}",
            stage.display()
        )
    })
}

fn validate_raw(path: &Path) -> Result<(), String> {
    let raw = json_file(path, RAW_LIMIT)?;
    if raw["cases"].as_array().is_none_or(|a| a.len() != 27) {
        return Err("raw step-config capture must contain 27 cases".into());
    }
    Ok(())
}

/// Check the complete immutable capture; no reference executable is launched.
/// This artifact manifest describes files, not S00.3 typed training tensors.
pub fn check_capture(root: &Path) -> Result<Value, String> {
    let root = root.canonicalize().map_err(err)?;
    let manifest = json_file(&root.join("manifest.json"), MANIFEST_LIMIT)?;
    if manifest["schema"] != SCHEMA
        || manifest["scope"] != "host_step_config"
        || manifest["status"] != "complete"
        || manifest["cases"] != 27
        || manifest["reference_commit"] != crate::reference::REFERENCE_COMMIT
    {
        return Err("capture manifest schema/scope/pin/status mismatch".into());
    }
    let files = manifest["files"]
        .as_object()
        .ok_or("missing capture file inventory")?;
    if files.len() != FILES.len() {
        return Err("capture inventory length mismatch".into());
    }
    let expected: BTreeSet<_> = FILES
        .iter()
        .map(|(name, _)| (*name).to_owned())
        .chain(["manifest.json".to_owned()])
        .collect();
    let actual: BTreeSet<_> = fs::read_dir(&root)
        .map_err(err)?
        .map(|e| {
            e.map(|e| e.file_name().to_string_lossy().into_owned())
                .map_err(err)
        })
        .collect::<Result<_, _>>()?;
    if actual != expected {
        return Err("capture has missing or extra entries".into());
    }
    for (name, limit) in FILES {
        if hash_file(&root.join(name), limit)? != files[name] {
            return Err(format!("capture byte length/hash mismatch: {name}"));
        }
    }
    let receipt = json_file(&root.join("build-receipt.json"), RECEIPT_LIMIT)?;
    if receipt["schema"] != "spirula.reference_build.v1"
        || receipt["source_identity"]["commit"] != crate::reference::REFERENCE_COMMIT
        || receipt["inventory"]["observer"] != manifest["observer_identity"]
        || receipt["inventory"]["capture.json"] != files["raw.json"]
    {
        return Err("capture raw/binary identity differs from retained build receipt".into());
    }
    for name in ["admission-before.json", "admission-after.json"] {
        let report = json_file(&root.join(name), REPORT_LIMIT)?;
        if report["schema"] != "spirula.reference_build.v1" || report["status"] != "verified" {
            return Err("missing verified build admission report".into());
        }
    }
    validate_raw(&root.join("raw.json"))?;
    Ok(manifest)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn publish(stage: &Path, out: &Path) -> Result<(), String> {
    use rustix::fs::{Mode, OFlags, open};
    let parent = out.parent().ok_or("missing destination parent")?;
    if stage.parent() != Some(parent)
        || fs::symlink_metadata(stage)
            .map_err(err)?
            .file_type()
            .is_symlink()
    {
        return Err("staging and destination must be siblings without links".into());
    }
    // Files were synced by exclusive writers; sync the complete directory
    // before a single no-replace rename. No fallible work follows commit.
    File::open(stage).map_err(err)?.sync_all().map_err(err)?;
    let dirfd = open(
        parent,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC | OFlags::NOFOLLOW,
        Mode::empty(),
    )
    .map_err(err)?;
    crate::publication::rename_no_replace(
        &dirfd,
        stage.file_name().ok_or("missing stage name")?,
        out.file_name().ok_or("missing destination name")?,
    )
    .map_err(|e| format!("no-replace capture publication failed (destination preserved): {e}"))
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn publish(_: &Path, _: &Path) -> Result<(), String> {
    Err("capture publication unsupported (requires macOS/Linux NOREPLACE)".into())
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn run_bounded(
    command: &mut Command,
    stage: &Path,
    stdout: &str,
    stderr: &str,
    stdout_limit: u64,
    stderr_limit: u64,
    timeout: Duration,
    canceled: &AtomicBool,
) -> Result<(), String> {
    use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
    use std::os::unix::process::CommandExt;
    if canceled.load(Ordering::Relaxed) {
        return Err("capture process canceled before spawn".into());
    }
    let mut out = exclusive(&stage.join(stdout))?;
    let mut log = exclusive(&stage.join(stderr))?;
    // Ambient loader/config overlays must not change the selected observer.
    for (key, _) in std::env::vars_os() {
        let name = key.to_string_lossy();
        if name.starts_with("GIT_")
            || name.starts_with("DYLD_")
            || name.starts_with("LD_")
            || name.starts_with("PYTHON")
        {
            command.env_remove(key);
        }
    }
    let mut child = command
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(err)?;
    let result = (|| {
        let mut stdout = child.stdout.take().ok_or("missing child stdout")?;
        let mut stderr = child.stderr.take().ok_or("missing child stderr")?;
        fcntl_setfl(
            &stdout,
            fcntl_getfl(&stdout).map_err(err)? | OFlags::NONBLOCK,
        )
        .map_err(err)?;
        fcntl_setfl(
            &stderr,
            fcntl_getfl(&stderr).map_err(err)? | OFlags::NONBLOCK,
        )
        .map_err(err)?;
        let (mut out_bytes, mut log_bytes, mut out_done, mut log_done) = (0, 0, false, false);
        let started = Instant::now();
        loop {
            if canceled.load(Ordering::Relaxed) {
                return Err("capture process canceled".into());
            }
            if started.elapsed() >= timeout {
                return Err("capture process timed out".into());
            }
            if !out_done {
                out_done = drain(&mut stdout, &mut out, &mut out_bytes, stdout_limit)?;
            }
            if !log_done {
                log_done = drain(&mut stderr, &mut log, &mut log_bytes, stderr_limit)?;
            }
            if let Some(status) = child.try_wait().map_err(err)?
                && out_done
                && log_done
            {
                if !status.success() {
                    return Err(format!("capture process failed ({status})"));
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        out.sync_all().map_err(err)?;
        log.sync_all().map_err(err)?;
        Ok(())
    })();
    if result.is_err() {
        if let Some(pid) = rustix::process::Pid::from_raw(child.id() as i32) {
            let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
        }
        let _ = child.kill();
    }
    let _ = child.wait();
    result
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
#[allow(clippy::too_many_arguments)]
fn run_bounded(
    _: &mut Command,
    _: &Path,
    _: &str,
    _: &str,
    _: u64,
    _: u64,
    _: Duration,
    _: &AtomicBool,
) -> Result<(), String> {
    Err("bounded oracle process capture unsupported on this host".into())
}
fn drain(
    input: &mut impl Read,
    output: &mut impl Write,
    count: &mut u64,
    limit: u64,
) -> Result<bool, String> {
    let mut block = [0u8; 65536];
    match input.read(&mut block) {
        Ok(0) => Ok(true),
        Ok(n) => {
            let next = count.checked_add(n as u64).ok_or("capture byte overflow")?;
            if next > limit {
                return Err("capture stream exceeds budget".into());
            }
            output.write_all(&block[..n]).map_err(err)?;
            *count = next;
            Ok(false)
        }
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
            ) =>
        {
            Ok(false)
        }
        Err(e) => Err(err(e)),
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod tests {
    use super::*;
    use spirula_io::temp_harness::TempHarness;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::sync::{Arc, Barrier};

    fn fixture(script: &str) -> (TempHarness, Plan, PathBuf) {
        let temp = TempHarness::new().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let root = base.join("build bundle with spaces");
        fs::create_dir(&root).unwrap();
        let raw = serde_json::to_vec(&json!({"cases":vec![json!({"name":"fixture"});27]})).unwrap();
        fs::write(root.join("capture.json"), &raw).unwrap();
        let binary = root.join("observer");
        let body = script.replace("<RAW>", std::str::from_utf8(&raw).unwrap());
        fs::write(&binary, format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
        let binary_identity = hash_file(&binary, LOG_LIMIT).unwrap();
        let raw_identity = hash_file(&root.join("capture.json"), RAW_LIMIT).unwrap();
        let receipt = serde_json::to_vec(&json!({"schema":"spirula.reference_build.v1",
            "root":root, "observer":"observer", "source_identity":{"commit":crate::reference::REFERENCE_COMMIT},
            "inventory":{"observer":binary_identity,"capture.json":raw_identity}})).unwrap();
        fs::write(root.join("receipt.json"), &receipt).unwrap();
        let out = base.join("capture out with spaces");
        (
            temp,
            Plan {
                root,
                receipt,
                binary,
                binary_identity,
                raw_identity,
            },
            out,
        )
    }
    fn admit(_: &Plan, stage: &Path, label: &str, _: &AtomicBool) -> Result<(), String> {
        write_json(
            &stage.join(format!("{label}.json")),
            &json!({"schema":"spirula.reference_build.v1","status":"verified"}),
        )?;
        write_new(&stage.join(format!("{label}.stderr")), b"")
    }
    fn retained(base: &Path) -> PathBuf {
        fs::read_dir(base)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(".spirula-oracle-")
            })
            .unwrap()
    }
    #[test]
    fn capture_publishes_complete_sibling_and_strict_checker_rejects_tampering() {
        let (_temp, plan, out) = fixture("printf '%s' '<RAW>'");
        assert_eq!(
            capture(&plan, &out, &AtomicBool::new(false), admit, |_| Ok(())).unwrap(),
            out
        );
        check_capture(&out).unwrap();
        assert!(!fs::read_dir(out.parent().unwrap()).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".spirula-oracle-")
        }));
        let raw = fs::read(out.join("raw.json")).unwrap();
        fs::write(out.join("raw.json"), b"{}").unwrap();
        assert!(check_capture(&out).unwrap_err().contains("hash mismatch"));
        fs::write(out.join("raw.json"), raw).unwrap();
        fs::write(out.join("extra"), b"extra").unwrap();
        assert!(check_capture(&out).unwrap_err().contains("extra entries"));
        fs::remove_file(out.join("extra")).unwrap();
        let manifest_path = out.join("manifest.json");
        let original = fs::read(&manifest_path).unwrap();
        let mut manifest: Value = serde_json::from_slice(&original).unwrap();
        manifest["files"] = json!({});
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(check_capture(&out).is_err());
        fs::write(manifest_path, original).unwrap();
        check_capture(&out).unwrap();
    }
    #[test]
    fn preexisting_and_dangling_destination_and_link_parent_are_refused() {
        let (_temp, plan, out) = fixture("printf '%s' '<RAW>'");
        fs::create_dir(&out).unwrap();
        fs::write(out.join("sentinel"), b"keep").unwrap();
        assert!(destination(&out).unwrap_err().contains("already exists"));
        assert_eq!(fs::read(out.join("sentinel")).unwrap(), b"keep");
        let dangling = out.parent().unwrap().join("dangling");
        symlink("missing", &dangling).unwrap();
        assert!(destination(&dangling).is_err());
        let alias = out.parent().unwrap().join("alias");
        symlink(&plan.root, &alias).unwrap();
        assert!(
            destination(&alias.join("capture"))
                .unwrap_err()
                .contains("symlink")
        );
    }
    #[test]
    fn destination_created_at_commit_is_preserved_and_staging_not_nested() {
        let (_temp, plan, out) = fixture("printf '%s' '<RAW>'");
        let error = capture(&plan, &out, &AtomicBool::new(false), admit, |stage| {
            assert_eq!(stage.parent(), out.parent());
            assert!(!out.exists());
            fs::create_dir(&out).map_err(err)?;
            fs::write(out.join("sentinel"), b"other publisher").map_err(err)
        })
        .unwrap_err();
        assert!(error.contains("no-replace"));
        assert_eq!(fs::read(out.join("sentinel")).unwrap(), b"other publisher");
        assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
        check_capture(&retained(out.parent().unwrap())).unwrap();
    }
    #[test]
    fn concurrent_publish_has_one_complete_winner_without_overwrite() {
        let (_temp, plan, out) = fixture("printf '%s' '<RAW>'");
        let barrier = Arc::new(Barrier::new(2));
        std::thread::scope(|scope| {
            let run = || {
                capture(&plan, &out, &AtomicBool::new(false), admit, |_| {
                    barrier.wait();
                    Ok(())
                })
            };
            let first = scope.spawn(run);
            let second = scope.spawn(run);
            let first = first.join().unwrap();
            let second = second.join().unwrap();
            assert_ne!(first.is_ok(), second.is_ok());
        });
        check_capture(&out).unwrap();
        check_capture(&retained(out.parent().unwrap())).unwrap();
    }
    #[test]
    fn truncated_failed_and_oversized_observer_never_publish_and_keep_raw() {
        for (script, needle) in [
            ("printf '{'", "truncated/changed"),
            (
                "printf 'partial'; printf 'error' >&2; exit 7",
                "process failed",
            ),
            ("head -c 9000000 /dev/zero", "exceeds budget"),
        ] {
            let (_temp, plan, out) = fixture(script);
            let error =
                capture(&plan, &out, &AtomicBool::new(false), admit, |_| Ok(())).unwrap_err();
            assert!(error.contains(needle), "{error}");
            assert!(!out.exists());
            let stage = retained(out.parent().unwrap());
            assert!(stage.join("raw.json").is_file());
            assert!(fs::metadata(stage.join("raw.json")).unwrap().len() <= RAW_LIMIT);
            assert!(!stage.join("manifest.json").exists());
        }
    }
    #[test]
    fn canceled_failed_admission_or_publish_hook_leaves_no_destination() {
        let (_temp, plan, out) = fixture("printf '%s' '<RAW>'");
        let flag = AtomicBool::new(false);
        let error = capture(&plan, &out, &flag, admit, |_| {
            flag.store(true, Ordering::Relaxed);
            Ok(())
        })
        .unwrap_err();
        assert!(error.contains("canceled"));
        assert!(!out.exists());
        let other = out.with_file_name("failed admission");
        let error = capture(
            &plan,
            &other,
            &AtomicBool::new(false),
            |_, _, _, _| Err("bad build".into()),
            |_| Ok(()),
        )
        .unwrap_err();
        assert!(error.contains("bad build"));
        assert!(!other.exists());
    }
    #[test]
    fn staged_symlink_or_changed_bytes_fail_before_publication() {
        for link in [true, false] {
            let (_temp, plan, out) = fixture("printf '%s' '<RAW>'");
            let error = capture(&plan, &out, &AtomicBool::new(false), admit, |stage| {
                if link {
                    fs::remove_file(stage.join("raw.json")).map_err(err)?;
                    symlink(plan.root.join("capture.json"), stage.join("raw.json")).map_err(err)
                } else {
                    fs::write(stage.join("raw.json"), b"{}").map_err(err)
                }
            })
            .unwrap_err();
            assert!(
                error.contains(if link {
                    "links refused"
                } else {
                    "hash mismatch"
                }),
                "{error}"
            );
            assert!(!out.exists());
        }
    }
    #[test]
    fn bounded_runner_times_out_cancels_and_bounds_both_streams() {
        for (script, out_limit, log_limit, timeout, expected) in [
            (
                "exec sleep 5",
                1024,
                1024,
                Duration::from_millis(30),
                "timed out",
            ),
            (
                "head -c 5000 /dev/zero >&2",
                1024,
                1024,
                Duration::from_secs(1),
                "exceeds budget",
            ),
        ] {
            let temp = TempHarness::new().unwrap();
            let stage = temp.path().canonicalize().unwrap();
            let mut command = Command::new("sh");
            command.args(["-c", script]);
            let start = Instant::now();
            let error = run_bounded(
                &mut command,
                &stage,
                "out",
                "err",
                out_limit,
                log_limit,
                timeout,
                &AtomicBool::new(false),
            )
            .unwrap_err();
            assert!(error.contains(expected));
            assert!(start.elapsed() < Duration::from_secs(2));
        }
        let temp = TempHarness::new().unwrap();
        let mut command = Command::new("does-not-exist");
        let error = run_bounded(
            &mut command,
            temp.path(),
            "out",
            "err",
            10,
            10,
            Duration::from_secs(1),
            &AtomicBool::new(true),
        )
        .unwrap_err();
        assert!(error.contains("before spawn"));
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    }
    #[test]
    fn in_flight_cancel_reaps_process_group_and_preserves_raw_prefix() {
        let temp = TempHarness::new().unwrap();
        let stage = temp.path().canonicalize().unwrap();
        let flag = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                // Output existence is the deterministic evidence that spawning
                // has begun; wait for the actual byte, not an arbitrary delay.
                let started = Instant::now();
                while fs::read(stage.join("out")).unwrap_or_default().is_empty() {
                    assert!(started.elapsed() < Duration::from_secs(2));
                    std::thread::sleep(Duration::from_millis(2));
                }
                flag.store(true, Ordering::Relaxed);
            });
            let mut command = Command::new("sh");
            command.args(["-c", "printf started; sleep 5 & wait"]);
            let start = Instant::now();
            let error = run_bounded(
                &mut command,
                &stage,
                "out",
                "err",
                1024,
                1024,
                Duration::from_secs(3),
                &flag,
            )
            .unwrap_err();
            assert!(error.contains("canceled"));
            assert!(start.elapsed() < Duration::from_secs(2));
        });
        assert_eq!(fs::read(stage.join("out")).unwrap(), b"started");
    }
    #[test]
    fn write_failure_hash_budget_and_exclusive_files_fail_without_overwriting() {
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("injected disk full"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        assert!(
            drain(&mut &b"payload"[..], &mut Broken, &mut 0, 100)
                .unwrap_err()
                .contains("disk full")
        );
        let temp = TempHarness::new().unwrap();
        let file = temp.path().canonicalize().unwrap().join("output");
        write_new(&file, b"keep").unwrap();
        assert!(write_new(&file, b"replace").is_err());
        assert_eq!(fs::read(&file).unwrap(), b"keep");
        assert!(hash_file(&file, 3).unwrap_err().contains("budget"));
    }
}
