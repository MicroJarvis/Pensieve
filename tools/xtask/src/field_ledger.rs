//! Offline S00.4 source inventory. AST/source spans are evidence of specific
//! host reads, not proof of runtime branch coverage or supported Rust execution.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path};

const PIN: &str = crate::reference::REFERENCE_COMMIT;
const JSON_CAP: u64 = 4 << 20;
const ROOT: &str = "oracle/field-ledger-v1";

#[derive(Debug)]
pub struct FieldLedgerReport {
    pub fields: usize,
    pub reference_reads: usize,
    pub controls: usize,
    pub rust_source_reads: usize,
}

fn fail(message: &str) -> String {
    format!("field ledger: {message}")
}
fn read(path: &Path) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| fail(&format!("{}: {e}", path.display())))?;
    let meta = file.metadata().map_err(|e| fail(&e.to_string()))?;
    if !meta.is_file() || meta.len() > JSON_CAP {
        return Err(fail("source/JSON exceeds budget"));
    }
    let mut bytes = Vec::new();
    file.take(JSON_CAP + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| fail(&e.to_string()))?;
    if bytes.len() as u64 > JSON_CAP {
        return Err(fail("file grew beyond budget"));
    }
    Ok(bytes)
}
fn json(path: &Path) -> Result<Value, String> {
    serde_json::from_slice(&read(path)?).map_err(|e| fail(&e.to_string()))
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value, String> {
    v.get(key).ok_or_else(|| fail(&format!("missing {key}")))
}
fn string<'a>(v: &'a Value, key: &str) -> Result<&'a str, String> {
    field(v, key)?
        .as_str()
        .ok_or_else(|| fail(&format!("{key} must be string")))
}
fn array<'a>(v: &'a Value, key: &str) -> Result<&'a Vec<Value>, String> {
    field(v, key)?
        .as_array()
        .ok_or_else(|| fail(&format!("{key} must be array")))
}
fn number(v: &Value, key: &str) -> Result<usize, String> {
    usize::try_from(
        field(v, key)?
            .as_u64()
            .ok_or_else(|| fail("expected unsigned integer"))?,
    )
    .map_err(|_| fail("host index overflow"))
}
fn expect(v: &Value, key: &str, expected: &str) -> Result<(), String> {
    if string(v, key)? != expected {
        return Err(fail(&format!("wrong {key}")));
    }
    Ok(())
}
fn relative(path: &str) -> Result<(), String> {
    if path.is_empty()
        || path.contains(['\\', ':'])
        || path
            .split('/')
            .any(|s| s.is_empty() || s == "." || s == "..")
        || Path::new(path)
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(fail("source path must be relative"));
    }
    Ok(())
}
fn strings(v: &[Value]) -> Result<Vec<&str>, String> {
    v.iter()
        .map(|v| v.as_str().ok_or_else(|| fail("expected string array")))
        .collect()
}
fn stage(function: &str) -> &'static str {
    match function {
        "train_apply_preset" => "preset-expansion",
        "train_resolve_macros" => "macro-expansion",
        "spirula::train_config_unsupported" | "TrainerSession::check_config" => "admission",
        "train_config_from_json"
        | "train_config_json_pairs"
        | "set_config_field"
        | "print_help" => "codec-cli-registration",
        f if f.starts_with("ckpt::") => "resume-merge",
        _ => "host-behavior",
    }
}
fn span<'a>(v: &Value, sources: &'a BTreeMap<String, String>) -> Result<&'a str, String> {
    let source = sources
        .get(string(v, "path")?)
        .ok_or_else(|| fail("unknown source span path"))?;
    let begin = number(v, "begin")?;
    let end = number(v, "end")?;
    let text = source
        .get(begin..end)
        .ok_or_else(|| fail("invalid source span/UTF8 boundary"))?;
    let actual_line = source[..begin].bytes().filter(|b| *b == b'\n').count() + 1;
    if number(v, "line")? != actual_line {
        return Err(fail("source span line mismatch"));
    }
    if let Some(recorded) = v.get("text")
        && recorded.as_str() != Some(text)
    {
        return Err(fail("source span text mismatch"));
    }
    Ok(text)
}

pub fn check_field_ledger(root: &Path, fixtures: &Path) -> Result<FieldLedgerReport, String> {
    let ast_bytes = read(&fixtures.join(ROOT).join("reference-ast.json"))?;
    let ast: Value = serde_json::from_slice(&ast_bytes).map_err(|e| fail(&e.to_string()))?;
    let ledger = json(&fixtures.join(ROOT).join("ledger.json"))?;
    expect(&ast, "schema", "spirula.train-config-ast.v1")?;
    expect(&ast, "profile", "production-headless-vulkan-host-ast")?;
    expect(&ledger, "schema", "spirula.train-config-field-ledger.v1")?;
    for v in [&ast, &ledger] {
        expect(v, "reference_commit", PIN)?;
        if number(v, "version")? != 1 {
            return Err(fail("unsupported version"));
        }
    }
    expect(&ledger, "reference_ast_sha256", &hash(&ast_bytes))?;
    let license = read(&fixtures.join(ROOT).join("REFERENCE-LICENSE.txt"))?;
    if hash(&license) != string(&ast["license"], "sha256")?
        || license != string(&ast["license"], "text")?.as_bytes()
    {
        return Err(fail("reference attribution/license mismatch"));
    }
    for (v, key, path) in [
        (
            &ast["provenance"],
            "scanner",
            "tools/s00-oracle/field_ledger.py",
        ),
        (
            &ledger,
            "repackager_sha256",
            "tools/s00-oracle/repackage_field_ledger.py",
        ),
        (
            &ledger,
            "groups_sha256",
            "tools/s00-oracle/field-ledger-groups.json",
        ),
    ] {
        let expected = if key == "scanner" {
            string(field(v, key)?, "sha256")?
        } else {
            string(v, key)?
        };
        if expected != hash(&read(&root.join(path))?) {
            return Err(fail("generator/group hash mismatch"));
        }
    }
    let mut sources = BTreeMap::new();
    let raw_sources = field(&ast, "sources")?
        .as_object()
        .ok_or_else(|| fail("source snapshots must be object"))?;
    if raw_sources.len() != 6 {
        return Err(fail("missing source snapshot"));
    }
    for (path, record) in raw_sources {
        relative(path)?;
        let text = string(record, "text")?;
        if text.len() != number(record, "bytes")?
            || hash(text.as_bytes()) != string(record, "sha256")?
        {
            return Err(fail("source snapshot size/hash mismatch"));
        }
        sources.insert(path.clone(), text.to_owned());
    }
    let catalog = json(&fixtures.join("config/catalog.json"))?;
    let catalog = array(&catalog, "fields")?;
    let names = catalog
        .iter()
        .map(|f| string(f, "name"))
        .collect::<Result<Vec<_>, _>>()?;
    if names.len() != 251 || strings(array(&ast, "declarations")?)? != names {
        return Err(fail("AST/catalog declarations differ"));
    }
    let units = strings(array(&ast, "translation_units")?)?;
    if units
        != [
            "src/app/TrainerCore.cpp",
            "src/app/cli/main.cpp",
            "src/checkpoint/Resume.cpp",
            "src/checkpoint/SplatMerge.cpp",
        ]
    {
        return Err(fail("wrong translation-unit inventory"));
    }
    let mut controls = BTreeMap::new();
    for control in array(&ast, "controls")? {
        let id = string(control, "id")?;
        if controls.insert(id, control).is_some() {
            return Err(fail("duplicate control id"));
        }
        let text = span(control, &sources)?;
        if hash(text.as_bytes()) != string(control, "source_sha256")?
            || !text.starts_with(string(control, "header")?)
        {
            return Err(fail("control source/hash mismatch"));
        }
        if !matches!(
            string(control, "kind")?,
            "IfStmt"
                | "ForStmt"
                | "WhileStmt"
                | "DoStmt"
                | "SwitchStmt"
                | "ConditionalOperator"
                | "CXXForRangeStmt"
        ) {
            return Err(fail("unknown AST control kind"));
        }
    }
    let mut references = BTreeMap::new();
    let mut used_controls = BTreeSet::new();
    for r in array(&ast, "references")? {
        let id = string(r, "id")?;
        if references.insert(id, r).is_some() {
            return Err(fail("duplicate reference id"));
        }
        if !names.contains(&string(r, "field")?) {
            return Err(fail("unknown TrainConfig field reference"));
        }
        let function = string(r, "function")?;
        if function.is_empty() || function.contains('/') {
            return Err(fail("unqualified or machine-specific function"));
        }
        span(field(r, "expression")?, &sources)?;
        if let Some(parent) = r.get("parent") {
            span(parent, &sources)?;
        }
        if array(r, "translation_units")?.is_empty()
            || strings(array(r, "translation_units")?)?
                .iter()
                .any(|u| !units.contains(u))
        {
            return Err(fail("unknown/missing reference translation unit"));
        }
        for condition in array(r, "conditions")? {
            let id = string(condition, "control")?;
            let control = controls
                .get(id)
                .ok_or_else(|| fail("unknown control reference"))?;
            if number(condition, "child_ordinal")? > 16 {
                return Err(fail("invalid AST child ordinal"));
            }
            if control["path"] != r["expression"]["path"] {
                return Err(fail("control and reference source mismatch"));
            }
            used_controls.insert(id);
        }
    }
    if used_controls.len() != controls.len() {
        return Err(fail("unreferenced AST control"));
    }
    let group_doc = json(&root.join("tools/s00-oracle/field-ledger-groups.json"))?;
    let mut groups = BTreeMap::new();
    let mut assignments = BTreeSet::new();
    for group in array(&group_doc, "groups")? {
        let id = string(group, "id")?;
        if groups.insert(id, group).is_some() {
            return Err(fail("duplicate target group"));
        }
        let target = string(group, "target")?;
        relative(target)?;
        if !root.join(target).is_file() || string(group, "contract")?.len() < 20 {
            return Err(fail("target contract/path missing"));
        }
        for name in strings(array(group, "fields")?)? {
            if !names.contains(&name) || !assignments.insert(name) {
                return Err(fail("unknown/duplicate target field"));
            }
        }
    }
    if assignments.len() != names.len() {
        return Err(fail("missing planned target assignment"));
    }
    let mut rust_sources = BTreeMap::new();
    for (path, record) in field(&ledger, "rust_sources")?
        .as_object()
        .ok_or_else(|| fail("Rust sources missing"))?
    {
        relative(path)?;
        let bytes = read(&root.join(path))?;
        if hash(&bytes) != string(record, "sha256")? {
            return Err(fail("Rust source evidence is stale"));
        }
        let text = String::from_utf8(bytes).map_err(|e| fail(&e.to_string()))?;
        let end = number(record, "production_end")?;
        if !text.is_char_boundary(end) {
            return Err(fail("bad Rust production boundary"));
        }
        rust_sources.insert(path.as_str(), (text, end));
    }
    let mut rust_refs = BTreeMap::new();
    for r in array(&ledger, "rust_source_reads")? {
        let id = string(r, "id")?;
        if rust_refs.insert(id, r).is_some() {
            return Err(fail("duplicate Rust read id"));
        }
        let path = string(r, "path")?;
        let (source, end) = rust_sources
            .get(path)
            .ok_or_else(|| fail("unknown Rust source read"))?;
        let line = number(r, "line")?;
        if line == 0
            || source.lines().nth(line - 1) != Some(string(r, "text")?)
            || source[..*end].lines().count() < line
        {
            return Err(fail("Rust source span mismatch/test-only read"));
        }
        let name = string(r, "field")?;
        let normalized = string(r, "text")?;
        if !names.contains(&name)
            || !["config.", "c."].iter().any(|base| {
                normalized
                    .match_indices(&format!("{base}{name}"))
                    .any(|(start, token)| {
                        normalized
                            .as_bytes()
                            .get(start + token.len())
                            .is_none_or(|next| !next.is_ascii_alphanumeric() && *next != b'_')
                    })
            })
        {
            return Err(fail("Rust source read lacks recorded field"));
        }
        relative(string(r, "evidence")?)?;
        if !root.join(string(r, "evidence")?).is_file()
            || string(r, "function")?.is_empty()
            || string(r, "profile")?.is_empty()
        {
            return Err(fail("Rust source read profile/evidence missing"));
        }
    }
    let rows = array(&ledger, "fields")?;
    if rows.len() != names.len() {
        return Err(fail("missing/extra field ledger row"));
    }
    let mut used_references = BTreeSet::new();
    let mut used_rust = BTreeSet::new();
    let mut qualities = BTreeMap::new();
    for quality in ["default", "low", "medium", "high", "ultra"] {
        qualities.insert(
            quality,
            json(&fixtures.join(format!("oracle/seed-config-step-v1/quality/{quality}.json")))?,
        );
    }
    for (index, row) in rows.iter().enumerate() {
        let name = string(row, "field")?;
        if name != names[index] {
            return Err(fail("field ledger order/identity mismatch"));
        }
        let decl = field(row, "declaration")?;
        let source = sources
            .get("src/config/TrainConfig.h")
            .ok_or_else(|| fail("config source missing"))?;
        if source
            .lines()
            .nth(number(decl, "line")?.saturating_sub(1))
            .map(str::trim)
            != Some(string(decl, "text")?)
            || !string(decl, "text")?.contains(&format!(", {name},"))
        {
            return Err(fail("macro declaration mismatch"));
        }
        for (dk, ck) in [
            ("section", "section"),
            ("tier", "tier"),
            ("choices", "choices"),
        ] {
            if decl[dk] != catalog[index][ck] {
                return Err(fail("macro/catalog metadata mismatch"));
            }
        }
        if row["default_json"] != catalog[index]["default_json"] {
            return Err(fail("default observation mismatch"));
        }
        for (quality, config) in &qualities {
            if row["qualities"][*quality] != config[name] {
                return Err(fail("named quality observation mismatch"));
            }
        }
        let preset_cases = array(row, "observed_preset_cases")?;
        if preset_cases.len() != 16
            || preset_cases
                .iter()
                .enumerate()
                .any(|(i, v)| v.as_u64() != Some(i as u64))
        {
            return Err(fail("missing/misordered preset observation index"));
        }
        let stages = field(row, "references")?
            .as_object()
            .ok_or_else(|| fail("reference stages missing"))?;
        if stages.len() != 6 {
            return Err(fail("reference stage inventory mismatch"));
        }
        for expected in [
            "preset-expansion",
            "macro-expansion",
            "codec-cli-registration",
            "admission",
            "resume-merge",
            "host-behavior",
        ] {
            let ids = stages
                .get(expected)
                .and_then(Value::as_array)
                .ok_or_else(|| fail("missing stage"))?;
            for id in strings(ids)? {
                let r = references
                    .get(id)
                    .ok_or_else(|| fail("unknown reference id"))?;
                if !used_references.insert(id)
                    || r["field"] != name
                    || stage(string(r, "function")?) != expected
                {
                    return Err(fail("duplicate/misclassified field reference"));
                }
            }
        }
        let target = field(row, "planned_owner")?;
        let g = groups
            .get(string(target, "group")?)
            .ok_or_else(|| fail("unknown target group"))?;
        if !strings(array(g, "fields")?)?.contains(&name)
            || target["slice"] != g["slice"]
            || target["target"] != g["target"]
            || target["contract"] != g["contract"]
        {
            return Err(fail("planned target assignment mismatch"));
        }
        for id in strings(array(row, "rust_source_reads")?)? {
            let r = rust_refs
                .get(id)
                .ok_or_else(|| fail("unknown Rust read id"))?;
            if !used_rust.insert(id) || r["field"] != name {
                return Err(fail("duplicate/misassigned Rust read"));
            }
        }
        let no_host = array(field(row, "references")?, "host-behavior")?.is_empty();
        expect(
            row,
            "audit",
            if no_host {
                "no-direct-host-read-in-profile"
            } else {
                "source-indexed-runtime-coverage-open"
            },
        )?;
        if string(row, "gap")?.len() < 30 {
            return Err(fail("field audit must retain coverage gap"));
        }
    }
    if used_references.len() != references.len() || used_rust.len() != rust_refs.len() {
        return Err(fail("unassigned reference/Rust source read"));
    }
    Ok(FieldLedgerReport {
        fields: rows.len(),
        reference_reads: references.len(),
        controls: controls.len(),
        rust_source_reads: rust_refs.len(),
    })
}

/// When a validated local pin is present, independently compare the recorded
/// source snapshots with its actual bytes. An absent reference stays optional.
pub fn check_reference_snapshots(fixtures: &Path, reference: &Path) -> Result<(), String> {
    let ast = json(&fixtures.join(ROOT).join("reference-ast.json"))?;
    for (path, record) in field(&ast, "sources")?
        .as_object()
        .ok_or_else(|| fail("missing source snapshots"))?
    {
        relative(path)?;
        let bytes = read(&reference.join(path))?;
        if hash(&bytes) != string(record, "sha256")? {
            return Err(fail("AST snapshot differs from validated reference source"));
        }
    }
    Ok(())
}
