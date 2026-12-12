//! Workspace policy checks for P1-F06: lint inheritance, target-architecture
//! dependency edges, declared feature combinations, and CLI dependency shape.
//!
//! These checks inspect real Cargo metadata and manifests. They do not invent
//! target triples or claim Windows/cross builds ran. They do not AST-scan CLI
//! sources for “business logic”; CLI limits are dependency boundaries plus a
//! documented skeleton placeholder.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

use crate::gate::{ensure_compile_steps_pin_host, workspace_gate_steps};

/// Summary of the workspace policy check.
#[derive(Debug, Clone)]
pub struct PolicyReport {
    pub members: usize,
    pub path_edges: usize,
    pub optional_features: usize,
    pub feature_combinations: Vec<String>,
    /// `rustc -vV` host triple (may be a Windows host).
    pub rustc_host: String,
    /// Targets the gate pins with `--target` on check/test/clippy.
    pub targets_checked: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DepKind {
    Normal,
    Dev,
    Build,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DepRef {
    /// Cargo package name (identity), not the import rename.
    name: String,
    rename: Option<String>,
    kind: DepKind,
    is_path: bool,
}

/// Target-architecture allowed **workspace** path edges.
///
/// Unused edges are fine (skeleton crates). `spirula-application` is allowed
/// when P1-F07 adds it; edges are validated, not banned.
fn allowed_workspace_deps(crate_name: &str) -> Option<&'static [&'static str]> {
    Some(match crate_name {
        "spirula-core" => &[],
        "spirula-io" => &["spirula-core"],
        "spirula-gpu" => &["spirula-core"],
        "spirula-render" => &["spirula-core", "spirula-gpu"],
        // Architecture text: train calls render and GPU through explicit
        // interfaces; diagram is train → render → gpu.
        "spirula-train" => &[
            "spirula-core",
            "spirula-io",
            "spirula-render",
            "spirula-gpu",
        ],
        // AD-P6-F07-01: narrow presentation edge to spirula-gpu (not wgpu*).
        // P4-F06: application → spirula-render for headless preview facade.
        "spirula-application" => &[
            "spirula-core",
            "spirula-io",
            "spirula-train",
            "spirula-gpu",
            "spirula-render",
        ],
        "spirula-ui" => &["spirula-core", "spirula-application"],
        "spirula-cli" => &["spirula-core", "spirula-application"],
        // Tooling only; not a runtime layer.
        "spirula-xtask" => &["spirula-io", "spirula-core"],
        _ => return None,
    })
}

/// Crates that must not take a GPU runtime package directly (any kind, any alias).
fn forbids_direct_gpu(crate_name: &str) -> bool {
    matches!(
        crate_name,
        "spirula-core"
            | "spirula-io"
            | "spirula-ui"
            | "spirula-cli"
            | "spirula-application"
            | "spirula-xtask"
    )
}

/// Package identity for a direct GPU stack crate. Renames do not change this.
fn is_direct_gpu_package(name: &str) -> bool {
    name == "wgpu" || name.starts_with("wgpu-")
}

/// External crates that `spirula-core` must never take (normal/dev/build).
fn core_forbidden_external(name: &str) -> bool {
    matches!(
        name,
        "wgpu"
            | "slint"
            | "ash"
            | "metal"
            | "glow"
            | "glutin"
            | "winit"
            | "tokio"
            | "async-std"
            | "nix"
            | "windows"
            | "winapi"
            | "objc"
            | "objc2"
            | "cocoa"
            | "gtk"
            | "tao"
    ) || name.starts_with("wgpu-")
        || name.starts_with("slint-")
}

/// Workspace crates UI must not depend on directly (use application instead).
fn ui_forbidden_workspace(name: &str) -> bool {
    matches!(
        name,
        "spirula-gpu" | "spirula-io" | "spirula-train" | "spirula-render"
    )
}

/// Fixed host gate steps plus policy conclusions about feature coverage.
pub fn check_workspace_policy(root: &Path) -> Result<PolicyReport, String> {
    let root = root
        .canonicalize()
        .map_err(|error| format!("{}: {error}", root.display()))?;
    let metadata = cargo_metadata(&root)?;
    let packages = workspace_packages(&metadata)?;
    check_unsafe_default(&root)?;
    let package_names: BTreeSet<String> = packages.iter().map(|(name, _)| name.clone()).collect();

    let mut path_edges = 0;
    let mut optional_features = BTreeSet::new();

    for (name, pkg) in &packages {
        let manifest_path = pkg
            .get("manifest_path")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{name}: missing manifest_path in cargo metadata"))?;
        ensure_workspace_lints(Path::new(manifest_path), name)?;
        let member_root = Path::new(manifest_path)
            .parent()
            .ok_or_else(|| format!("{name}: manifest has no parent directory"))?
            .canonicalize()
            .map_err(|error| format!("{name}: could not resolve member directory: {error}"))?;
        check_unsafe_tree(&root, &member_root)?;

        let deps = collect_deps(pkg);
        path_edges += deps.iter().filter(|dep| dep.is_path).count();
        validate_member_dependencies(name, &deps, &package_names)?;

        for feature in optional_feature_names(pkg) {
            optional_features.insert(format!("{name}/{feature}"));
        }
    }

    let combinations = feature_combinations(optional_features.len());
    let rustc_host = rustc_host_triple()?;
    // Pin the host on compile steps instead of re-parsing Cargo's config merge
    // rules (incomplete discovery was rejected in review).
    let steps = workspace_gate_steps(&rustc_host);
    ensure_compile_steps_pin_host(&steps, &rustc_host)?;
    check_gate_covers_features(&combinations, &steps)?;

    Ok(PolicyReport {
        members: packages.len(),
        path_edges,
        optional_features: optional_features.len(),
        feature_combinations: combinations,
        targets_checked: vec![rustc_host.clone()],
        rustc_host,
    })
}

fn check_unsafe_default(root: &Path) -> Result<(), String> {
    let manifest = fs::read_to_string(root.join("Cargo.toml"))
        .map_err(|error| format!("could not read workspace manifest: {error}"))?;
    let denied = manifest
        .lines()
        .map(str::trim)
        .skip_while(|line| *line != "[workspace.lints.rust]")
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .any(|line| {
            line.split_once('=').is_some_and(|(key, value)| {
                key.trim() == "unsafe_code" && value.trim() == "\"deny\""
            })
        });
    if !denied {
        return Err("workspace.lints.rust must deny unsafe_code".to_owned());
    }
    Ok(())
}

fn check_unsafe_tree(root: &Path, directory: &Path) -> Result<(), String> {
    let entries =
        fs::read_dir(directory).map_err(|error| format!("{}: {error}", directory.display()))?;
    for entry in entries {
        let entry = entry.map_err(|error| format!("{}: {error}", directory.display()))?;
        let kind = entry
            .file_type()
            .map_err(|error| format!("{}: {error}", entry.path().display()))?;
        let path = entry.path();
        if kind.is_dir()
            && !matches!(
                entry.file_name().to_str(),
                Some("target" | ".git" | "artifacts")
            )
        {
            check_unsafe_tree(root, &path)?;
        } else if kind.is_file() && path.extension().is_some_and(|extension| extension == "rs") {
            let relative = path
                .strip_prefix(root)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            let source = fs::read_to_string(&path)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            check_unsafe_source(&relative.to_string_lossy().replace('\\', "/"), &source)?;
        }
    }
    Ok(())
}

fn check_unsafe_source(path: &str, source: &str) -> Result<(), String> {
    let (production_limit, test_limit) = match path {
        "crates/spirula-io/src/atomic.rs" | "crates/spirula-cli/src/signals.rs" => (2, 0),
        "crates/spirula-cli/src/present.rs" => (2, 1),
        "crates/spirula-application/src/disk_log.rs" => (0, 1),
        "crates/spirula-cli/tests/cli_subprocess.rs" => (0, 2),
        "crates/spirula-cli/tests/p4_f06_review.rs" => (0, 1),
        _ => (0, 0),
    };
    let lines: Vec<_> = source.lines().collect();
    let tokens = rust_policy_tokens(source);
    let unit_tests = unit_test_range(&lines, &tokens);
    let mut blocks = [0, 0];
    let mut exemptions = [0, 0];
    for (line, token) in tokens
        .into_iter()
        .filter(|(_, token)| matches!(*token, "unsafe" | "unsafe_code"))
    {
        let test_only = path.contains("/tests/")
            || unit_tests
                .as_ref()
                .is_some_and(|range| range.contains(&line));
        let scope = usize::from(test_only);
        let allowed = [production_limit, test_limit][scope];
        if token == "unsafe" {
            blocks[scope] += 1;
            if blocks[scope] > allowed {
                return Err(format!(
                    "{path}:{}: unsafe exceeds its audited scope",
                    line + 1
                ));
            }
            let documented = lines[..line]
                .iter()
                .rev()
                .map(|line| line.trim())
                .take_while(|line| line.starts_with("//"))
                .any(|line| {
                    line.strip_prefix("// SAFETY:")
                        .is_some_and(|note| !note.trim().is_empty())
                });
            if !documented {
                return Err(format!(
                    "{path}:{}: unsafe needs an adjacent // SAFETY: explanation",
                    line + 1
                ));
            }
        } else {
            let attribute = lines[line].trim();
            let attribute = attribute
                .split_once("//")
                .map_or(attribute, |(code, _)| code.trim_end());
            match attribute {
                "#![forbid(unsafe_code)]" => continue,
                "#[allow(unsafe_code)]" if exemptions[scope] < allowed => exemptions[scope] += 1,
                _ => {
                    return Err(format!(
                        "{path}:{}: unapproved unsafe_code attribute",
                        line + 1
                    ));
                }
            }
        }
    }
    if blocks != exemptions {
        return Err(format!(
            "{path}: each unsafe site needs one scoped lint exemption"
        ));
    }
    Ok(())
}

fn unit_test_range(lines: &[&str], tokens: &[(usize, &str)]) -> Option<std::ops::Range<usize>> {
    let start = tokens.windows(4).find_map(|window| {
        let [
            (cfg, "cfg"),
            (test, "test"),
            (module, "mod"),
            (name, "tests"),
        ] = window
        else {
            return None;
        };
        (*test == *cfg
            && *module == *cfg + 1
            && *name == *module
            && lines[*cfg] == "#[cfg(test)]"
            && lines[*module] == "mod tests {")
            .then_some(*module + 1)
    })?;
    let end = lines[start..].iter().position(|line| *line == "}")?;
    Some(start..start + end)
}

fn rust_policy_tokens(mut source: &str) -> Vec<(usize, &str)> {
    let mut line = 0;
    let mut sites = Vec::new();
    while let Some(first) = source.chars().next() {
        let bytes = if source.starts_with("//") {
            source.find('\n').unwrap_or(source.len())
        } else if source.starts_with("/*") {
            block_comment_bytes(source)
        } else if let Some(bytes) = raw_literal_bytes(source) {
            bytes
        } else if first == '"' {
            quoted_bytes(source)
        } else if let Some(bytes) = char_literal_bytes(source) {
            bytes
        } else if first == '_' || first.is_alphabetic() {
            let end = source
                .find(|ch: char| ch != '_' && !ch.is_alphanumeric())
                .unwrap_or(source.len());
            let token = &source[..end];
            if matches!(
                token,
                "unsafe" | "unsafe_code" | "cfg" | "test" | "mod" | "tests"
            ) {
                sites.push((line, token));
            }
            end
        } else {
            first.len_utf8()
        };
        line += source.as_bytes()[..bytes]
            .iter()
            .filter(|&&byte| byte == b'\n')
            .count();
        source = &source[bytes..];
    }
    sites
}

fn block_comment_bytes(source: &str) -> usize {
    let mut nesting = 1;
    let mut offset = 2;
    while let Some(marker) = source[offset..].find(['/', '*']) {
        offset += marker;
        if source[offset..].starts_with("/*") {
            nesting += 1;
            offset += 2;
        } else if source[offset..].starts_with("*/") {
            nesting -= 1;
            offset += 2;
            if nesting == 0 {
                return offset;
            }
        } else {
            offset += 1;
        }
    }
    source.len()
}

fn raw_literal_bytes(source: &str) -> Option<usize> {
    let body = source
        .strip_prefix('r')
        .or_else(|| source.strip_prefix("br"))
        .or_else(|| source.strip_prefix("cr"))?;
    let hashes = body.bytes().take_while(|&byte| byte == b'#').count();
    let content = body[hashes..].strip_prefix('"')?;
    let delimiter = format!("\"{}", &body[..hashes]);
    Some(content.find(&delimiter).map_or(source.len(), |end| {
        source.len() - content.len() + end + delimiter.len()
    }))
}

fn quoted_bytes(source: &str) -> usize {
    let mut escaped = false;
    for (offset, ch) in source.char_indices().skip(1) {
        if !escaped && ch == '"' {
            return offset + 1;
        }
        escaped = !escaped && ch == '\\';
    }
    source.len()
}

fn char_literal_bytes(source: &str) -> Option<usize> {
    let body = source.strip_prefix('\'')?;
    let first = body.chars().next()?;
    if first == '\\' {
        let escaped = body[1..].chars().next()?.len_utf8();
        return body[1 + escaped..].find('\'').map(|end| 3 + escaped + end);
    }
    body[first.len_utf8()..]
        .starts_with('\'')
        .then_some(first.len_utf8() + 2)
}

fn validate_member_dependencies(
    crate_name: &str,
    deps: &[DepRef],
    members: &BTreeSet<String>,
) -> Result<(), String> {
    let allowed = allowed_workspace_deps(crate_name).ok_or_else(|| {
        format!("workspace member `{crate_name}` has no architecture allowlist entry")
    })?;
    let allowed_set: BTreeSet<&str> = allowed.iter().copied().collect();

    for dep in deps {
        let label = dep_label(dep);
        if forbids_direct_gpu(crate_name) && is_direct_gpu_package(&dep.name) {
            return Err(format!(
                "{crate_name} must not depend on direct GPU package {label}; wgpu stays in spirula-gpu"
            ));
        }

        if dep.is_path {
            // Path deps are local packages: must be known workspace members and
            // on the allowlist. Aliases (`rename`) do not change package identity.
            if !dep.name.starts_with("spirula-") {
                return Err(format!(
                    "{crate_name}: path dependency {label} is not a spirula-* workspace crate"
                ));
            }
            if !members.contains(&dep.name) {
                return Err(format!(
                    "{crate_name}: path dependency {label} is not a workspace member"
                ));
            }
            if crate_name == "spirula-ui" && ui_forbidden_workspace(&dep.name) {
                return Err(format!(
                    "spirula-ui must not depend on `{}` directly ({}); route through spirula-application",
                    dep.name,
                    kind_name(dep.kind)
                ));
            }
            if !allowed_set.contains(dep.name.as_str()) {
                return Err(format!(
                    "architecture boundary violation: `{crate_name}` → `{}` ({}) is not an allowed edge",
                    dep.name,
                    kind_name(dep.kind)
                ));
            }
        } else {
            // External / registry / git deps.
            if crate_name == "spirula-core" && core_forbidden_external(&dep.name) {
                return Err(format!(
                    "spirula-core must not depend on {label}; domain layer stays free of GPU/UI/OS runtimes"
                ));
            }
            // Non-path spirula-* should not appear as registry deps in this repo.
            if dep.name.starts_with("spirula-") {
                return Err(format!(
                    "{crate_name}: spirula-* dependency {label} must be a path workspace member"
                ));
            }
        }
    }
    Ok(())
}

fn dep_label(dep: &DepRef) -> String {
    match &dep.rename {
        Some(rename) => format!(
            "`{}` (package `{}`, {})",
            rename,
            dep.name,
            kind_name(dep.kind)
        ),
        None => format!("`{}` ({})", dep.name, kind_name(dep.kind)),
    }
}

fn kind_name(kind: DepKind) -> &'static str {
    match kind {
        DepKind::Normal => "normal",
        DepKind::Dev => "dev",
        DepKind::Build => "build",
    }
}

fn cargo_metadata(root: &Path) -> Result<Value, String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let output = Command::new(cargo)
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(root)
        .output()
        .map_err(|error| format!("could not run cargo metadata: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    serde_json::from_slice(&output.stdout).map_err(|error| format!("cargo metadata JSON: {error}"))
}

fn workspace_packages(metadata: &Value) -> Result<Vec<(String, Value)>, String> {
    let members = metadata
        .get("workspace_members")
        .and_then(Value::as_array)
        .ok_or_else(|| "cargo metadata missing workspace_members".to_owned())?;
    let packages = metadata
        .get("packages")
        .and_then(Value::as_array)
        .ok_or_else(|| "cargo metadata missing packages".to_owned())?;

    let member_ids: BTreeSet<&str> = members.iter().filter_map(Value::as_str).collect();
    let mut out = Vec::new();
    for pkg in packages {
        let id = pkg
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| "package missing id".to_owned())?;
        if !member_ids.contains(id) {
            continue;
        }
        let name = pkg
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("package {id} missing name"))?
            .to_owned();
        out.push((name, pkg.clone()));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    if out.is_empty() {
        return Err("cargo metadata returned no workspace packages".to_owned());
    }
    Ok(out)
}

fn collect_deps(pkg: &Value) -> Vec<DepRef> {
    let mut deps = Vec::new();
    let Some(list) = pkg.get("dependencies").and_then(Value::as_array) else {
        return deps;
    };
    for dep in list {
        let Some(name) = dep.get("name").and_then(Value::as_str) else {
            continue;
        };
        let kind = match dep.get("kind").and_then(Value::as_str) {
            Some("dev") => DepKind::Dev,
            Some("build") => DepKind::Build,
            _ => DepKind::Normal,
        };
        let rename = dep.get("rename").and_then(Value::as_str).map(str::to_owned);
        // Path members have `source: null`. Registry/git deps have a source URL.
        // Prefer an explicit `path` field when cargo metadata provides one.
        let is_path = dep.get("path").and_then(Value::as_str).is_some()
            || dep.get("source").is_some_and(Value::is_null);
        deps.push(DepRef {
            name: name.to_owned(),
            rename,
            kind,
            is_path,
        });
    }
    deps
}

fn optional_feature_names(pkg: &Value) -> Vec<String> {
    let Some(features) = pkg.get("features").and_then(Value::as_object) else {
        return Vec::new();
    };
    features
        .keys()
        .filter(|name| name.as_str() != "default")
        .cloned()
        .collect()
}

/// Declared meaningful combinations only — never invent `--no-default-features`
/// or placeholder feature names.
fn feature_combinations(optional_count: usize) -> Vec<String> {
    let mut combos = vec!["default".to_owned()];
    if optional_count > 0 {
        combos.push("all-features".to_owned());
    }
    combos
}

fn cargo_gate_covers(steps: &[crate::gate::GateStep], name_prefix: &str, flag: &str) -> bool {
    steps.iter().any(|step| {
        step.program == "cargo"
            && step.name.starts_with(name_prefix)
            && step.args.iter().any(|arg| arg == flag)
    })
}

fn check_gate_covers_features(
    combinations: &[String],
    steps: &[crate::gate::GateStep],
) -> Result<(), String> {
    if !combinations.iter().any(|name| name == "all-features") {
        return Ok(());
    }

    if !cargo_gate_covers(steps, "clippy", "--all-features") {
        return Err(
            "optional crate features are declared, but no clippy gate covers --all-features"
                .to_owned(),
        );
    }
    if !cargo_gate_covers(steps, "check", "--all-features") {
        return Err(
            "optional crate features are declared, but no check gate covers --all-features"
                .to_owned(),
        );
    }
    if !cargo_gate_covers(steps, "test", "--all-features") {
        return Err(
            "optional crate features are declared, but no test gate covers --all-features"
                .to_owned(),
        );
    }
    Ok(())
}

fn ensure_workspace_lints(manifest_path: &Path, package: &str) -> Result<(), String> {
    let text = fs::read_to_string(manifest_path)
        .map_err(|error| format!("reading {}: {error}", manifest_path.display()))?;
    if !manifest_inherits_workspace_lints(&text) {
        return Err(format!(
            "{package}: Cargo.toml must inherit workspace lints with `[lints]` / `workspace = true`"
        ));
    }
    Ok(())
}

fn manifest_inherits_workspace_lints(text: &str) -> bool {
    let mut in_lints = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_lints = trimmed == "[lints]";
            continue;
        }
        if in_lints && trimmed == "workspace = true" {
            return true;
        }
    }
    false
}

/// Resolve the rustc host triple used to pin the cargo gate.
pub fn rustc_host_triple() -> Result<String, String> {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned());
    let output = Command::new(rustc)
        .args(["-vV"])
        .output()
        .map_err(|error| format!("could not run rustc -vV: {error}"))?;
    if !output.status.success() {
        return Err("rustc -vV failed".to_owned());
    }
    parse_rustc_host(&String::from_utf8_lossy(&output.stdout))
        .ok_or_else(|| "rustc -vV did not report host".to_owned())
}

fn parse_rustc_host(verbose: &str) -> Option<String> {
    for line in verbose.lines() {
        if let Some(triple) = line.strip_prefix("host: ") {
            let triple = triple.trim();
            if !triple.is_empty() {
                return Some(triple.to_owned());
            }
        }
    }
    None
}

/// Target allowlist table for docs/tests.
pub fn allowed_edge_table() -> BTreeMap<&'static str, &'static [&'static str]> {
    [
        "spirula-core",
        "spirula-io",
        "spirula-gpu",
        "spirula-render",
        "spirula-train",
        "spirula-application",
        "spirula-ui",
        "spirula-cli",
        "spirula-xtask",
    ]
    .into_iter()
    .map(|name| (name, allowed_workspace_deps(name).expect("allowlisted")))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsafe_policy_enforces_scope_and_adjacent_explanation() {
        let test_site = r#"
    #[allow(unsafe_code)]
    fn fifo() {
        // SAFETY: The pathname is a live CString.
        unsafe { libc::mkfifo(path.as_ptr(), 0o600) };
    }
"#;
        let production = "crates/spirula-cli/src/signals.rs";
        let unit_tests = "crates/spirula-application/src/disk_log.rs";
        assert!(check_unsafe_source(production, test_site).is_ok());
        assert!(
            check_unsafe_source(unit_tests, test_site)
                .unwrap_err()
                .contains("unapproved unsafe_code")
        );
        let wrapped = format!("#[cfg(test)]\nmod tests {{{test_site}}}\n");
        assert!(check_unsafe_source(unit_tests, &wrapped).is_ok());
        let escaped = format!("{wrapped}{test_site}");
        assert!(
            check_unsafe_source(unit_tests, &escaped)
                .unwrap_err()
                .contains("unapproved unsafe_code")
        );
        let undocumented = test_site.replace("// SAFETY:", "//");
        assert!(
            check_unsafe_source(production, &undocumented)
                .unwrap_err()
                .contains("adjacent // SAFETY:")
        );
        let broad = test_site.replace("#[allow(unsafe_code)]", "#![allow(unsafe_code)]");
        assert!(
            check_unsafe_source(production, &broad)
                .unwrap_err()
                .contains("unapproved unsafe_code")
        );
        let relocated = test_site.replace("#[allow(unsafe_code)]\n", "");
        assert!(
            check_unsafe_source("crates/spirula-train/src/unreviewed.rs", &relocated)
                .unwrap_err()
                .contains("unsafe exceeds its audited scope")
        );
    }

    #[test]
    fn unsafe_policy_ignores_text_and_nested_comments() {
        let source = r##"
        /* outer /* unsafe {} */ allow(unsafe_code) */
        const RAW: &str = r#" unsafe rust "quoted" #[allow(unsafe_code)] "#;
        const BYTES: &[u8] = br#" unsafe "#;
        const TEXT: &str = "literal \"unsafe\"";
        const QUOTE: char = '"';
        const APOSTROPHE: char = '\'';
        fn choose<'a>(input: &'a str) -> &'a str { input }
        // unsafe extern "C" {}
        "##;
        assert!(check_unsafe_source("crates/spirula-core/src/example.rs", source).is_ok());
    }

    fn members(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    fn path_dep(name: &str, kind: DepKind) -> DepRef {
        DepRef {
            name: name.to_owned(),
            rename: None,
            kind,
            is_path: true,
        }
    }

    fn path_dep_renamed(package: &str, rename: &str, kind: DepKind) -> DepRef {
        DepRef {
            name: package.to_owned(),
            rename: Some(rename.to_owned()),
            kind,
            is_path: true,
        }
    }

    fn external_dep(name: &str, kind: DepKind) -> DepRef {
        DepRef {
            name: name.to_owned(),
            rename: None,
            kind,
            is_path: false,
        }
    }

    #[test]
    fn lint_inheritance_parser_accepts_workspace_table() {
        assert!(manifest_inherits_workspace_lints(
            "[package]\nname = \"x\"\n\n[lints]\nworkspace = true\n"
        ));
        assert!(!manifest_inherits_workspace_lints(
            "[package]\nname = \"x\"\n\n[lints.rust]\nunsafe_code = \"deny\"\n"
        ));
    }

    #[test]
    fn target_allowlist_matches_architecture() {
        let table = allowed_edge_table();
        assert!(table["spirula-core"].is_empty());
        assert_eq!(table["spirula-io"], &["spirula-core"]);
        assert_eq!(table["spirula-gpu"], &["spirula-core"]);
        assert_eq!(table["spirula-render"], &["spirula-core", "spirula-gpu"]);
        assert!(table["spirula-train"].contains(&"spirula-io"));
        assert!(table["spirula-train"].contains(&"spirula-gpu"));
        assert_eq!(
            table["spirula-ui"],
            &["spirula-core", "spirula-application"]
        );
        assert_eq!(
            table["spirula-cli"],
            &["spirula-core", "spirula-application"]
        );
        assert!(table.contains_key("spirula-application"));
        assert!(
            table["spirula-application"].contains(&"spirula-gpu"),
            "AD-P6-F07-01: application→gpu presentation edge"
        );
        assert!(
            !table["spirula-ui"].contains(&"spirula-gpu"),
            "UI must not depend on spirula-gpu"
        );
    }

    #[test]
    fn mutated_metadata_rejects_forbidden_edges() {
        let workspace = members(&[
            "spirula-core",
            "spirula-io",
            "spirula-gpu",
            "spirula-render",
            "spirula-train",
            "spirula-ui",
            "spirula-cli",
            "spirula-application",
        ]);

        assert!(
            validate_member_dependencies(
                "spirula-gpu",
                &[path_dep("spirula-core", DepKind::Normal)],
                &workspace
            )
            .is_ok()
        );
        assert!(
            validate_member_dependencies(
                "spirula-render",
                &[
                    path_dep("spirula-core", DepKind::Normal),
                    path_dep("spirula-gpu", DepKind::Normal),
                ],
                &workspace
            )
            .is_ok()
        );
        assert!(
            validate_member_dependencies(
                "spirula-train",
                &[
                    path_dep("spirula-core", DepKind::Normal),
                    path_dep("spirula-io", DepKind::Normal),
                    path_dep("spirula-render", DepKind::Normal),
                    path_dep("spirula-gpu", DepKind::Normal),
                ],
                &workspace
            )
            .is_ok()
        );
        assert!(
            validate_member_dependencies(
                "spirula-cli",
                &[
                    path_dep("spirula-core", DepKind::Normal),
                    path_dep("spirula-application", DepKind::Normal),
                ],
                &workspace
            )
            .is_ok()
        );

        let core_wgpu = validate_member_dependencies(
            "spirula-core",
            &[external_dep("wgpu", DepKind::Normal)],
            &workspace,
        );
        assert!(core_wgpu.is_err(), "{core_wgpu:?}");

        let core_wgpu_dev = validate_member_dependencies(
            "spirula-core",
            &[external_dep("wgpu", DepKind::Dev)],
            &workspace,
        );
        assert!(core_wgpu_dev.is_err(), "{core_wgpu_dev:?}");

        let ui_io = validate_member_dependencies(
            "spirula-ui",
            &[path_dep("spirula-io", DepKind::Normal)],
            &workspace,
        );
        assert!(ui_io.is_err(), "{ui_io:?}");

        let ui_train_dev = validate_member_dependencies(
            "spirula-ui",
            &[path_dep("spirula-train", DepKind::Dev)],
            &workspace,
        );
        assert!(ui_train_dev.is_err(), "{ui_train_dev:?}");

        let arbitrary_path = validate_member_dependencies(
            "spirula-io",
            &[path_dep("local-helper", DepKind::Normal)],
            &workspace,
        );
        assert!(arbitrary_path.is_err(), "{arbitrary_path:?}");

        let aliased_gpu = validate_member_dependencies(
            "spirula-cli",
            &[path_dep_renamed(
                "spirula-gpu",
                "harmless_alias",
                DepKind::Normal,
            )],
            &workspace,
        );
        assert!(aliased_gpu.is_err(), "{aliased_gpu:?}");

        let ui_wgpu = validate_member_dependencies(
            "spirula-ui",
            &[external_dep("wgpu", DepKind::Normal)],
            &workspace,
        );
        assert!(ui_wgpu.is_err(), "{ui_wgpu:?}");

        // AD-P6-F07-01: application → spirula-gpu allowed; direct wgpu still forbidden.
        assert!(
            validate_member_dependencies(
                "spirula-application",
                &[
                    path_dep("spirula-core", DepKind::Normal),
                    path_dep("spirula-gpu", DepKind::Normal),
                ],
                &workspace,
            )
            .is_ok()
        );
        let app_wgpu = validate_member_dependencies(
            "spirula-application",
            &[
                path_dep("spirula-core", DepKind::Normal),
                external_dep("wgpu", DepKind::Normal),
            ],
            &workspace,
        );
        assert!(app_wgpu.is_err(), "{app_wgpu:?}");
        let ui_gpu = validate_member_dependencies(
            "spirula-ui",
            &[
                path_dep("spirula-core", DepKind::Normal),
                path_dep("spirula-application", DepKind::Normal),
                path_dep("spirula-gpu", DepKind::Normal),
            ],
            &workspace,
        );
        assert!(ui_gpu.is_err(), "{ui_gpu:?}");

        let cli_aliased_wgpu = validate_member_dependencies(
            "spirula-cli",
            &[DepRef {
                name: "wgpu".to_owned(),
                rename: Some("gfx".to_owned()),
                kind: DepKind::Normal,
                is_path: false,
            }],
            &workspace,
        );
        assert!(cli_aliased_wgpu.is_err(), "{cli_aliased_wgpu:?}");

        let io_wgpu_dev = validate_member_dependencies(
            "spirula-io",
            &[external_dep("wgpu-core", DepKind::Dev)],
            &workspace,
        );
        assert!(io_wgpu_dev.is_err(), "{io_wgpu_dev:?}");

        assert!(
            validate_member_dependencies(
                "spirula-gpu",
                &[external_dep("wgpu", DepKind::Normal)],
                &workspace
            )
            .is_ok()
        );

        let missing_member = validate_member_dependencies(
            "spirula-ui",
            &[path_dep("spirula-application", DepKind::Normal)],
            &members(&["spirula-ui", "spirula-core"]),
        );
        assert!(missing_member.is_err(), "{missing_member:?}");
    }

    #[test]
    fn collect_deps_keeps_non_spirula_path_entries() {
        let pkg = serde_json::json!({
            "dependencies": [
                {
                    "name": "local-helper",
                    "source": null,
                    "kind": null,
                    "rename": null
                },
                {
                    "name": "spirula-gpu",
                    "source": null,
                    "kind": "dev",
                    "rename": "gfx"
                },
                {
                    "name": "serde",
                    "source": "registry+https://github.com/rust-lang/crates.io-index",
                    "kind": null,
                    "rename": null
                }
            ]
        });
        let deps = collect_deps(&pkg);
        assert_eq!(deps.len(), 3);
        assert!(
            deps.iter()
                .any(|dep| dep.name == "local-helper" && dep.is_path)
        );
        assert!(deps.iter().any(|dep| {
            dep.name == "spirula-gpu"
                && dep.rename.as_deref() == Some("gfx")
                && dep.kind == DepKind::Dev
                && dep.is_path
        }));
        assert!(deps.iter().any(|dep| dep.name == "serde" && !dep.is_path));
    }

    #[test]
    fn feature_combinations_stay_declared_only() {
        assert_eq!(feature_combinations(0), vec!["default".to_owned()]);
        assert_eq!(
            feature_combinations(2),
            vec!["default".to_owned(), "all-features".to_owned()]
        );
    }

    #[test]
    fn gate_requires_check_and_test_for_all_features() {
        let host = "aarch64-apple-darwin";
        let steps = workspace_gate_steps(host);
        assert!(check_gate_covers_features(&["default".to_owned()], &steps).is_ok());
        let err =
            check_gate_covers_features(&["default".to_owned(), "all-features".to_owned()], &steps);
        assert!(err.is_err(), "{err:?}");
        let message = err.unwrap_err();
        assert!(
            message.contains("check") || message.contains("test"),
            "{message}"
        );
    }

    #[test]
    fn parse_rustc_host_accepts_windows_and_unix_hosts() {
        assert_eq!(
            parse_rustc_host("host: x86_64-pc-windows-msvc\n").as_deref(),
            Some("x86_64-pc-windows-msvc")
        );
        assert_eq!(
            parse_rustc_host("host: aarch64-apple-darwin\n").as_deref(),
            Some("aarch64-apple-darwin")
        );
    }
}
