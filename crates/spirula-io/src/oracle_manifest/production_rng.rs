//! Actual production DataManager state, checked against the existing uniform
//! sampler. This is observation admission, not a checkpoint or full RNG gate.
use super::{
    PIN, Result, array, bad, bounded_read, exact_keys, expect, field, integer, safe_path,
    strict_json, string,
};
use crate::hash::sha256_hex;
use crate::{ColmapLoadConfig, NativeUniformSchedule, SamplerState, load_colmap_dataset};
use serde_json::Value;
use spirula_core::CancelToken;
use std::path::Path;

const CAP: u64 = 512 << 10;
pub const SOURCES: [&str; 6] = [
    "tools/native-production-rng-golden/observer.cpp",
    "tools/native-production-rng-golden/data_manager.cpp",
    "tools/native-production-rng-golden/build.py",
    "tools/native-production-rng-golden/repackage.py",
    "tools/native-production-stage-golden/observer.cpp",
    "tools/native-production-stage-golden/build.py",
];
#[derive(Debug)]
pub struct ProductionRngReport {
    pub runs: usize,
    pub snapshots: usize,
    pub continuation_outputs: usize,
}
fn hash(value: &Value, key: &str) -> Result<()> {
    let s = string(value, key)?;
    if s.len() != 64
        || !s
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(bad("invalid production RNG SHA-256"));
    }
    Ok(())
}
fn identity(value: &Value, cap: u64) -> Result<()> {
    exact_keys(value, &["bytes", "sha256"])?;
    hash(value, "sha256")?;
    if integer(value, "bytes")? == 0 || integer(value, "bytes")? > cap {
        return Err(bad("production RNG evidence byte budget"));
    }
    Ok(())
}
fn indices(value: &Value, key: &str) -> Result<Vec<usize>> {
    let rows = array(value, key)?;
    if rows.len() != 4 {
        return Err(bad("production RNG frame/group count"));
    }
    let result = rows
        .iter()
        .map(|v| {
            v.as_u64()
                .filter(|n| *n < 4)
                .map(|n| n as usize)
                .ok_or_else(|| bad("production RNG frame index"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut sorted = result.clone();
    sorted.sort_unstable();
    if sorted != [0, 1, 2, 3] {
        return Err(bad("production RNG index permutation"));
    }
    Ok(result)
}
fn decimal(raw: &str) -> Result<u64> {
    let value = raw
        .parse::<u64>()
        .map_err(|_| bad("invalid production RNG u64 state"))?;
    if raw != value.to_string() {
        return Err(bad("noncanonical production RNG decimal"));
    }
    Ok(value)
}
fn state(
    value: &Value,
    seed: u64,
    issued: usize,
    sampler: &NativeUniformSchedule,
    view: &SamplerState,
) -> Result<()> {
    exact_keys(
        value,
        &[
            "seed",
            "cache_mode",
            "train_batch_size",
            "deficit_sampling",
            "first_step",
            "issued",
            "schedule_cursor",
            "last_divisor",
            "rng_state",
            "peek",
            "train_indices",
            "val_indices",
            "groups",
            "schedule",
        ],
    )?;
    for (key, expected) in [
        ("seed", seed),
        ("cache_mode", 0),
        ("train_batch_size", 1),
        ("first_step", 0),
        ("issued", issued as u64),
        ("schedule_cursor", view.cursor as u64),
        ("last_divisor", 1),
    ] {
        if integer(value, key)? != expected {
            return Err(bad(format!("production RNG state scalar mismatch: {key}")));
        }
    }
    if value["deficit_sampling"] != false
        || value["val_indices"] != serde_json::json!([])
        || indices(value, "train_indices")? != [0, 1, 2, 3]
    {
        return Err(bad(
            "production RNG CPU/uniform/no-validation profile mismatch",
        ));
    }
    let groups = array(value, "groups")?;
    if groups.len() != 1 {
        return Err(bad("production RNG group count"));
    }
    let group = &groups[0];
    exact_keys(
        group,
        &[
            "width",
            "height",
            "model",
            "distortion",
            "redistort",
            "K",
            "cursor",
            "indices",
        ],
    )?;
    for (key, n) in [
        ("width", 8),
        ("height", 8),
        ("model", 0),
        ("distortion", 0),
        ("K", 1),
        ("cursor", 0),
    ] {
        if integer(group, key)? != n {
            return Err(bad("production RNG group geometry mismatch"));
        }
    }
    if group["redistort"] != false {
        return Err(bad("production RNG warped group"));
    }
    let grouped = indices(group, "indices")?;
    let rows = array(value, "schedule")?;
    if rows.len() != 4 {
        return Err(bad("production RNG schedule count"));
    }
    let mut schedule = Vec::new();
    for row in rows {
        let subs = row
            .as_array()
            .filter(|r| r.len() == 1)
            .ok_or_else(|| bad("production RNG sub-batch count"))?;
        let sub = &subs[0];
        exact_keys(sub, &["group", "divisor", "picks"])?;
        if integer(sub, "group")? != 0 || integer(sub, "divisor")? != 1 {
            return Err(bad("production RNG schedule group/divisor"));
        }
        let picks = array(sub, "picks")?;
        if picks.len() != 1 {
            return Err(bad("production RNG batch width"));
        }
        schedule.push(
            picks[0]
                .as_u64()
                .filter(|n| *n < 4)
                .ok_or_else(|| bad("production RNG scheduled frame"))? as usize,
        );
    }
    if schedule != view.frame_indices {
        return Err(bad("production RNG schedule differs from Rust"));
    }
    let raw = string(value, "rng_state")?;
    let words = raw.split(' ').map(decimal).collect::<Result<Vec<_>>>()?;
    let words: [u64; 312] = words
        .try_into()
        .map_err(|_| bad("production RNG requires 312 state words"))?;
    if words.iter().all(|v| *v == 0) {
        return Err(bad("zero production RNG state"));
    }
    let preview = array(value, "peek")?;
    if preview.len() != 8 {
        return Err(bad("production RNG preview count"));
    }
    let preview = preview
        .iter()
        .map(|v| {
            decimal(
                v.as_str()
                    .ok_or_else(|| bad("production RNG preview must be decimal string"))?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    sampler
        .verify_production_rng(&grouped, &words, &preview.try_into().expect("8 previews"))
        .map_err(|e| bad(e.to_string()))
}

/// Read the independent RNG fixture, bind its data to the admitted stage input,
/// and replay the existing CPU/uniform/B1 sampler through all 36 boundaries.
/// Callers may lower but cannot raise the 512 KiB hard cap. No native tool runs.
pub fn check_production_rng(fixture_root: &Path, max_bytes: u64) -> Result<ProductionRngReport> {
    if max_bytes > CAP {
        return Err(bad("production RNG budget exceeds hard cap"));
    }
    let root = std::fs::canonicalize(fixture_root).map_err(|e| bad(e.to_string()))?;
    let raw = bounded_read(
        &safe_path(&root, "oracle/production-rng-v1.json")?,
        max_bytes,
    )?;
    let value = strict_json(&raw)?;
    exact_keys(
        &value,
        &[
            "schema",
            "version",
            "reference_commit",
            "profile",
            "stage_manifest_sha256",
            "sources",
            "origins",
            "runs",
        ],
    )?;
    expect(&value, "schema", "spirula.production-rng.v1")?;
    expect(&value, "reference_commit", PIN)?;
    expect(
        &value,
        "profile",
        "TrainerSession-3dgs-FP32-nonfused-CPU-B1-growth",
    )?;
    if integer(&value, "version")? != 1 {
        return Err(bad("production RNG version"));
    }
    let sources = field(&value, "sources")?;
    exact_keys(sources, &SOURCES)?;
    for path in SOURCES {
        identity(field(sources, path)?, 1 << 20)?;
    }
    let origins = field(&value, "origins")?;
    exact_keys(
        origins,
        &["build_evidence_sha256", "base_receipt", "access_control"],
    )?;
    hash(origins, "build_evidence_sha256")?;
    let control = field(origins, "access_control")?;
    exact_keys(control, &["normal", "access"])?;
    identity(field(control, "normal")?, 4 << 20)?;
    identity(field(control, "access")?, 4 << 20)?;
    if control["normal"] != control["access"] {
        return Err(bad("production RNG access-control object differs"));
    }

    identity(field(origins, "base_receipt")?, 4 << 20)?;
    let stage_path = safe_path(&root, "oracle/production-stage-v1/manifest.json")?;
    let stage_raw = bounded_read(&stage_path, CAP)?;
    if string(&value, "stage_manifest_sha256")? != sha256_hex(&stage_raw) {
        return Err(bad("production RNG stage manifest identity mismatch"));
    }
    let stage = super::production::ProductionBundle::open(
        stage_path.parent().expect("stage root"),
        super::production::ProductionBudget::default(),
    )?;
    let config = ColmapLoadConfig {
        recon_dir: Some(".".into()),
        train_split_fraction: 1.0,
        apply_scene: false,
        ..ColmapLoadConfig::default()
    };
    let input_file = safe_path(&root, "oracle/production-stage-v1/input/cameras.txt")?;
    let input = input_file.parent().expect("input root");
    let dataset = load_colmap_dataset(input, &config, None).map_err(|e| bad(e.to_string()))?;
    if dataset.frames.len() != 4
        || dataset.split.train != [0, 1, 2, 3]
        || !dataset.split.validation.is_empty()
    {
        return Err(bad("production RNG input dataset mismatch"));
    }
    let runs = array(&value, "runs")?;
    if runs.len() != 3 {
        return Err(bad("production RNG run count"));
    }
    let mut repeated = Vec::new();
    for (run_index, run) in runs.iter().enumerate() {
        exact_keys(
            run,
            &[
                "id",
                "seed",
                "setup",
                "raw_capture_sha256",
                "frames",
                "snapshots",
            ],
        )?;
        expect(run, "id", ["seed42-a", "seed42-b", "seed7"][run_index])?;
        let seed = if run_index < 2 { 42 } else { 7 };
        if integer(run, "seed")? != seed {
            return Err(bad("production RNG run seed"));
        }
        hash(run, "raw_capture_sha256")?;
        let setup = field(run, "setup")?;
        exact_keys(
            setup,
            &[
                "seed_before",
                "seed_after",
                "cache_mode",
                "train_batch_size",
            ],
        )?;
        if setup
            != &serde_json::json!({"seed_before":0,"seed_after":seed,"cache_mode":0,"train_batch_size":1})
        {
            return Err(bad("production RNG seed forwarding mismatch"));
        }
        let frames = array(run, "frames")?;
        if frames.len() != 6 {
            return Err(bad("production RNG consumed trace count"));
        }
        for (frame, record) in frames.iter().zip(
            stage.runs()[run_index]
                .records
                .iter()
                .filter(|r| r.stage == "committed"),
        ) {
            let slot = i32::from_le_bytes(
                stage
                    .bytes(&record.tensors[0])?
                    .try_into()
                    .expect("one frame slot"),
            );
            if frame.as_i64() != Some(i64::from(slot)) {
                return Err(bad("production RNG consumed frame identity"));
            }
        }
        let snapshots = array(run, "snapshots")?;
        if snapshots.len() != 12 {
            return Err(bad("missing production RNG boundary"));
        }
        let cancel = CancelToken::new();
        let (mut sampler, mut view) =
            NativeUniformSchedule::from_dataset(&dataset, seed, 1 << 20, &cancel)
                .map_err(|e| bad(e.to_string()))?;
        let mut states = Vec::new();
        for (ordinal, snapshot) in snapshots.iter().enumerate() {
            exact_keys(snapshot, &["raw", "record"])?;
            identity(field(snapshot, "raw")?, 16 << 10)?;
            let text = string(snapshot, "record")?;
            if text.len() as u64 != integer(&snapshot["raw"], "bytes")?
                || sha256_hex(text.as_bytes()) != string(&snapshot["raw"], "sha256")?
            {
                return Err(bad("production RNG raw observation identity"));
            }
            let observation = strict_json(text.as_bytes())?;
            exact_keys(&observation, &["boundary", "step", "state"])?;
            let step = ordinal / 2;
            if integer(&observation, "step")? != step as u64
                || string(&observation, "boundary")?
                    != if ordinal % 2 == 0 { "before" } else { "after" }
            {
                return Err(bad("production RNG boundary order"));
            }
            if ordinal % 2 == 1 {
                if view.remaining() == 0 {
                    (sampler, view) = sampler
                        .prepare_next_epoch(1 << 20, &cancel)
                        .map_err(|e| bad(e.to_string()))?;
                }
                if view.advance().map(|v| v as u64) != frames[step].as_u64() {
                    return Err(bad("production RNG actual consumption differs from Rust"));
                }
            }
            let observed = field(&observation, "state")?;
            state(observed, seed, step + ordinal % 2, &sampler, &view)?;
            if ordinal > 0 && ordinal % 2 == 0 && states.last() != Some(observed) {
                return Err(bad("production RNG state changed between managed steps"));
            }
            states.push(observed.clone());
        }
        repeated.push(states);
    }
    if repeated[0] != repeated[1] || repeated[0] == repeated[2] {
        return Err(bad(
            "production RNG same-seed/different-seed state control mismatch",
        ));
    }
    Ok(ProductionRngReport {
        runs: 3,
        snapshots: 36,
        continuation_outputs: 36 * 624,
    })
}
