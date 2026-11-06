//! Source identity gate. This is deliberately not a build/binary receipt.
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{Value, json};

pub const REFERENCE_COMMIT: &str = "9a24f09927944a795e7ba1bd8243a625bf419479";
pub const REFERENCE_ORIGIN: &str = "https://github.com/harry7557558/spirula-studio.git";
const MAX_GIT_OUTPUT: u64 = 8 << 20;
const MAX_SOURCE_BYTES: u64 = 512 << 20;
const MAX_FILE_BYTES: u64 = 128 << 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceSourceIdentity {
    pub root: PathBuf,
    pub git_dir: PathBuf,
    pub commit: String,
    pub tree: String,
    pub origin: String,
    pub tracked_files: usize,
    pub tracked_bytes: u64,
}
impl ReferenceSourceIdentity {
    pub fn to_json(&self) -> Value {
        json!({"schema":"spirula.reference_source.v1", "scope":"source_only",
            "root":self.root, "git_dir":self.git_dir, "commit":self.commit,
            "tree":self.tree, "origin":self.origin, "tracked_files":self.tracked_files,
            "tracked_bytes":self.tracked_bytes,
            "verification":"index equals pinned tree; every tracked regular file raw Git blob hash and executable mode checked; untracked files excluded"})
    }
}

fn git(root: &Path, args: &[&str]) -> Result<Vec<u8>, String> {
    let mut cmd = Command::new("git");
    cmd.args(["--no-replace-objects", "--literal-pathspecs", "-C"])
        .arg(root)
        .args(args)
        .env("GIT_OPTIONAL_LOCKS", "0");
    // A caller's Git session must not redirect validation to a different index,
    // object database, repository or configuration overlay.
    for key in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_PARAMETERS",
    ] {
        cmd.env_remove(key);
    }
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("reference git {}: {e}", args[0]))?;
    let mut bytes = Vec::new();
    let read = child
        .stdout
        .take()
        .expect("piped stdout")
        .take(MAX_GIT_OUTPUT + 1)
        .read_to_end(&mut bytes);
    if read.is_err() || bytes.len() as u64 > MAX_GIT_OUTPUT {
        let _ = child.kill();
        let _ = child.wait();
        return Err("reference git output exceeds bound or could not be read".into());
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("reference git {} failed ({status})", args[0]));
    }
    Ok(bytes)
}
fn git_text(root: &Path, args: &[&str]) -> Result<String, String> {
    String::from_utf8(git(root, args)?)
        .map(|s| s.trim_end_matches('\n').to_owned())
        .map_err(|_| "reference Git metadata is not UTF-8".into())
}

fn origin_matches(root: &Path, expected: &str) -> Result<bool, String> {
    let raw = git(
        root,
        &[
            "config",
            "--local",
            "--null",
            "--get-all",
            "remote.origin.url",
        ],
    )?;
    Ok(raw.len() == expected.len() + 1
        && raw.last() == Some(&0)
        && &raw[..expected.len()] == expected.as_bytes())
}

#[derive(Debug, PartialEq, Eq)]
struct Entry {
    mode: String,
    oid: String,
    bytes: u64,
}
fn tree_entries(raw: &[u8]) -> Result<BTreeMap<String, Entry>, String> {
    let text = std::str::from_utf8(raw).map_err(|_| "non-UTF8 tracked reference path")?;
    let mut entries = BTreeMap::new();
    for row in text.split_terminator('\0') {
        let (meta, name) = row
            .split_once('\t')
            .ok_or("invalid reference tree record")?;
        let parts: Vec<_> = meta.split_whitespace().collect();
        let path = Path::new(name);
        if parts.len() != 4
            || parts[1] != "blob"
            || !matches!(parts[0], "100644" | "100755")
            || name.is_empty()
            || path
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err("reference tree contains unsupported mode/path".into());
        }
        let bytes = parts[3].parse::<u64>().map_err(|_| "invalid blob length")?;
        if bytes > MAX_FILE_BYTES {
            return Err("reference blob exceeds file budget".into());
        }
        let entry = Entry {
            mode: parts[0].into(),
            oid: parts[2].into(),
            bytes,
        };
        if entries.insert(name.to_owned(), entry).is_some() {
            return Err("duplicate reference tree path".into());
        }
    }
    if entries.is_empty() {
        return Err("empty reference tree".into());
    }
    Ok(entries)
}

/// Validate a canonical checkout root, including a linked Git worktree.
/// No source/index/config is written and no reference executable is run.
pub fn check_reference_source(root: &Path) -> Result<ReferenceSourceIdentity, String> {
    check_expected(root, REFERENCE_COMMIT, REFERENCE_ORIGIN)
}
fn check_expected(
    root: &Path,
    commit: &str,
    origin: &str,
) -> Result<ReferenceSourceIdentity, String> {
    let root = root
        .canonicalize()
        .map_err(|e| format!("reference root unavailable: {e}"))?;
    if !root.join(".git").exists() {
        return Err("reference must be a checkout root with .git metadata".into());
    }
    if git_text(&root, &["rev-parse", "--is-inside-work-tree"])? != "true" {
        return Err("reference is not a non-bare worktree".into());
    }
    let top = PathBuf::from(git_text(&root, &["rev-parse", "--show-toplevel"])?)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if top != root {
        return Err("reference must identify the worktree root, not a nested path".into());
    }
    if git_text(&root, &["rev-parse", "HEAD"])? != commit {
        return Err("reference HEAD differs from pinned commit".into());
    }
    if !origin_matches(&root, origin)? {
        return Err("reference origin is missing, ambiguous or differs from the pinned URL".into());
    }
    let tree = git_text(&root, &["rev-parse", "HEAD^{tree}"])?;
    let entries = tree_entries(&git(
        &root,
        &["ls-tree", "-r", "-l", "-z", "--full-tree", "HEAD"],
    )?)?;
    let total = entries.values().try_fold(0u64, |n, e| {
        n.checked_add(e.bytes).ok_or("reference tree byte overflow")
    })?;
    if total > MAX_SOURCE_BYTES {
        return Err("reference tree exceeds source budget".into());
    }
    let raw = git(&root, &["ls-files", "--stage", "-z"])?;
    let index = std::str::from_utf8(&raw).map_err(|_| "non-UTF8 reference index")?;
    let mut remaining: BTreeMap<_, _> = entries.iter().collect();
    for row in index.split_terminator('\0') {
        let (meta, name) = row
            .split_once('\t')
            .ok_or("invalid reference index record")?;
        let fields: Vec<_> = meta.split_whitespace().collect();
        let e = remaining
            .remove(&name.to_owned())
            .ok_or("reference index adds or duplicates a path")?;
        if fields.len() != 3 || fields[0] != e.mode || fields[1] != e.oid || fields[2] != "0" {
            return Err("reference index differs from pinned tree".into());
        }
    }
    if !remaining.is_empty() {
        return Err("reference index omits pinned paths".into());
    }
    // Bounded argv chunks avoid newline path parsing and OS command-length caps.
    let names: Vec<_> = entries.keys().collect();
    for chunk in names.chunks(32) {
        let mut args = vec!["hash-object", "--no-filters", "--"];
        for name in chunk {
            let file = root.join(name);
            let meta = fs::symlink_metadata(&file)
                .map_err(|e| format!("reference tracked file {name}: {e}"))?;
            if !meta.is_file()
                || file.canonicalize().map_err(|e| e.to_string())? != file
                || meta.len() != entries[*name].bytes
            {
                return Err(format!(
                    "reference tracked file {name} is missing, linked, changed or outside root"
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if (meta.permissions().mode() & 0o100 != 0) != (entries[*name].mode == "100755") {
                    return Err(format!("reference executable mode differs: {name}"));
                }
            }
            args.push(name);
        }
        let hashes = git_text(&root, &args)?;
        let hashes: Vec<_> = hashes.lines().collect();
        if hashes.len() != chunk.len() {
            return Err("reference blob hash result count mismatch".into());
        }
        for (name, hash) in chunk.iter().zip(hashes) {
            if hash != entries[*name].oid {
                return Err(format!("reference tracked bytes differ from pin: {name}"));
            }
        }
    }
    // Reject staged/HEAD/origin movement during the bounded scan. Capturers also
    // recheck after their run; this is a point-in-time check, not a tree lock.
    if git_text(&root, &["rev-parse", "HEAD"])? != commit
        || !origin_matches(&root, origin)?
        || git(&root, &["ls-files", "--stage", "-z"])? != raw
    {
        return Err("reference identity changed during scan".into());
    }
    let git_dir = PathBuf::from(git_text(&root, &["rev-parse", "--absolute-git-dir"])?)
        .canonicalize()
        .map_err(|e| format!("reference gitdir unavailable: {e}"))?;
    Ok(ReferenceSourceIdentity {
        root,
        git_dir,
        commit: commit.into(),
        tree,
        origin: origin.into(),
        tracked_files: entries.len(),
        tracked_bytes: total,
    })
}

/// An absent default checkout is an explicit development skip. A supplied path,
/// or an existing default path, must validate; errors cannot become a skip.
pub fn check_available_reference(
    root: &Path,
    supplied: Option<&Path>,
) -> Result<Option<ReferenceSourceIdentity>, String> {
    if let Some(path) = supplied {
        return check_reference_source(path).map(Some);
    }
    let mut candidate = None;
    for base in root.ancestors().take(5) {
        let path = base.join("spirula-studio");
        if fs::symlink_metadata(&path).is_ok() {
            candidate = Some(path);
            break;
        }
    }
    match candidate {
        Some(path) => check_reference_source(&path).map(Some),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_io::temp_harness::TempHarness;

    fn run(root: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .arg("-C")
            .arg(root)
            .args(args)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env(
                "GIT_CONFIG_GLOBAL",
                if cfg!(windows) { "NUL" } else { "/dev/null" },
            )
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap().trim().into()
    }
    fn fixture() -> (TempHarness, PathBuf, String) {
        let temp = TempHarness::new().unwrap();
        let repo = temp.path().join("repository with spaces");
        fs::create_dir(&repo).unwrap();
        run(&repo, &["init", "-q"]);
        run(&repo, &["config", "user.email", "fixture@example.invalid"]);
        run(&repo, &["config", "user.name", "fixture"]);
        run(&repo, &["remote", "add", "origin", REFERENCE_ORIGIN]);
        fs::write(repo.join("source with spaces.cpp"), b"int value = 1;\n").unwrap();
        fs::write(repo.join("second.h"), b"#pragma once\n").unwrap();
        run(&repo, &["add", "--all"]);
        run(&repo, &["commit", "-qm", "source fixture"]);
        let commit = run(&repo, &["rev-parse", "HEAD"]);
        (temp, repo, commit)
    }
    fn check(repo: &Path, commit: &str) -> Result<ReferenceSourceIdentity, String> {
        check_expected(repo, commit, REFERENCE_ORIGIN)
    }

    #[test]
    fn ordinary_checkout_and_linked_worktree_bind_same_tree_and_bytes() {
        let (tmp, repo, pin) = fixture();
        let normal = check(&repo, &pin).unwrap();
        let worktree = tmp.path().join("linked worktree with spaces");
        run(
            &repo,
            &[
                "worktree",
                "add",
                "--detach",
                worktree.to_str().unwrap(),
                &pin,
            ],
        );
        assert!(worktree.join(".git").is_file());
        let linked = check(&worktree, &pin).unwrap();
        assert_eq!(normal.tree, linked.tree);
        assert_eq!(normal.tracked_bytes, linked.tracked_bytes);
        assert_eq!(normal.tracked_files, 2);
        assert_ne!(normal.git_dir, linked.git_dir);
        fs::write(worktree.join("untracked build log"), b"not pinned source").unwrap();
        assert_eq!(linked, check(&worktree, &pin).unwrap());
        #[cfg(unix)]
        {
            let alias = tmp.path().join("root alias");
            std::os::unix::fs::symlink(&worktree, &alias).unwrap();
            assert_eq!(linked, check(&alias, &pin).unwrap());
        }
    }
    #[test]
    fn wrong_root_pin_missing_or_ambiguous_origin_and_dirty_index_are_rejected() {
        let (_tmp, repo, pin) = fixture();
        assert!(check(&repo.join("no path"), &pin).is_err());
        assert!(
            check(&repo, "0000000000000000000000000000000000000000")
                .unwrap_err()
                .contains("HEAD")
        );
        let nested = repo.join("nested");
        fs::create_dir(&nested).unwrap();
        assert!(check(&nested, &pin).is_err());
        run(
            &repo,
            &[
                "remote",
                "set-url",
                "origin",
                "https://example.invalid/wrong",
            ],
        );
        assert!(check(&repo, &pin).unwrap_err().contains("origin"));
        run(
            &repo,
            &[
                "remote",
                "set-url",
                "origin",
                &format!("{REFERENCE_ORIGIN}\n"),
            ],
        );
        assert!(check(&repo, &pin).is_err());
        run(&repo, &["remote", "remove", "origin"]);
        assert!(check(&repo, &pin).is_err());
        run(&repo, &["remote", "add", "origin", REFERENCE_ORIGIN]);
        run(
            &repo,
            &["config", "--add", "remote.origin.url", REFERENCE_ORIGIN],
        );
        assert!(check(&repo, &pin).unwrap_err().contains("origin"));
        run(&repo, &["config", "--unset-all", "remote.origin.url"]);
        run(&repo, &["config", "remote.origin.url", REFERENCE_ORIGIN]);
        fs::write(repo.join("source with spaces.cpp"), b"int value = 2;\n").unwrap();
        assert!(check(&repo, &pin).unwrap_err().contains("tracked bytes"));
        run(&repo, &["add", "--all"]);
        assert!(check(&repo, &pin).unwrap_err().contains("index"));
    }
    #[test]
    fn status_hidden_assume_unchanged_and_skip_worktree_cannot_hide_byte_changes() {
        for flag in ["--assume-unchanged", "--skip-worktree"] {
            let (_tmp, repo, pin) = fixture();
            run(&repo, &["update-index", flag, "source with spaces.cpp"]);
            fs::write(repo.join("source with spaces.cpp"), b"int value = 2;\n").unwrap();
            assert_eq!(
                run(&repo, &["status", "--porcelain", "--untracked-files=no"]),
                ""
            );
            assert!(check(&repo, &pin).unwrap_err().contains("tracked bytes"));
        }
    }
    #[cfg(unix)]
    #[test]
    fn tracked_symlinks_and_executable_mode_drift_are_rejected_without_writes() {
        use std::os::unix::{fs::PermissionsExt, fs::symlink};
        let (temp, repo, pin) = fixture();
        let file = repo.join("source with spaces.cpp");
        let outside = temp.path().join("outside.cpp");
        fs::copy(&file, &outside).unwrap();
        fs::remove_file(&file).unwrap();
        symlink(&outside, &file).unwrap();
        assert!(check(&repo, &pin).unwrap_err().contains("linked"));
        fs::remove_file(&file).unwrap();
        fs::copy(&outside, &file).unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(check(&repo, &pin).unwrap_err().contains("mode"));
        // Git's executable mode is S_IXUSR, not any of the three execute bits.
        run(&repo, &["add", "--all"]);
        run(&repo, &["commit", "-qm", "executable source"]);
        let executable_pin = run(&repo, &["rev-parse", "HEAD"]);
        assert!(check(&repo, &executable_pin).is_ok());
        fs::set_permissions(&file, fs::Permissions::from_mode(0o645)).unwrap();
        assert!(check(&repo, &executable_pin).unwrap_err().contains("mode"));
    }
    #[test]
    fn absent_default_can_skip_but_explicit_missing_or_existing_bad_checkout_cannot() {
        let temp = TempHarness::new().unwrap();
        let deep = temp.path().join("a/b/c/d/e/f");
        fs::create_dir_all(&deep).unwrap();
        assert!(check_available_reference(&deep, None).unwrap().is_none());
        assert!(
            check_available_reference(temp.path(), Some(&temp.path().join("missing"))).is_err()
        );
        fs::create_dir(deep.join("spirula-studio")).unwrap();
        assert!(check_available_reference(&deep, None).is_err());
    }
}
