//! Strict original sampling observations. Numeric hash/log replay belongs to
//! train; this reader checks provenance, corpus coverage and the captured sort.
use super::{
    PIN, Result, array, bad, bounded_read, exact_keys, expect, field, integer, safe_path,
    strict_json, string,
};
use crate::hash::sha256_hex;
use serde_json::Value;
use std::path::Path;

pub const SOURCES: [&str; 6] = [
    "tools/native-refinement-sampling-golden/observer.cpp",
    "tools/native-refinement-sampling-golden/backend.cpp",
    "tools/native-refinement-sampling-golden/build.py",
    "tools/native-refinement-sampling-golden/repackage.py",
    "tools/native-production-stage-golden/observer.cpp",
    "tools/native-production-stage-golden/build.py",
];

#[derive(Debug)]
pub struct SamplingObservation {
    pub name: String,
    pub step: i64,
    pub seed: u32,
    pub count: u32,
    pub weights: Vec<[f32; 2]>,
    pub mask: Option<Vec<i32>>,
    pub keys: Vec<u32>,
    pub order: Vec<u32>,
    pub selected: Vec<u32>,
    pub eligible: u32,
}
#[derive(Debug)]
pub struct SamplingRun {
    pub id: String,
    pub sampler_seed: u64,
    pub observations: Vec<SamplingObservation>,
}

fn digest(raw: &str) -> Result<()> {
    if raw.len() != 64
        || !raw
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(bad("invalid sampling digest"));
    }
    Ok(())
}
fn identity(v: &Value, cap: u64) -> Result<()> {
    exact_keys(v, &["bytes", "sha256"])?;
    digest(string(v, "sha256")?)?;
    if integer(v, "bytes")? == 0 || integer(v, "bytes")? > cap {
        return Err(bad("sampling identity budget"));
    }
    Ok(())
}
fn words(v: &Value, key: &str, n: usize) -> Result<Vec<u32>> {
    let a = array(v, key)?;
    if a.len() != n {
        return Err(bad(format!("sampling array shape: {key}")));
    }
    a.iter()
        .map(|v| {
            v.as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| bad("sampling u32 word"))
        })
        .collect()
}
fn record(v: &Value, index: usize) -> Result<SamplingObservation> {
    exact_keys(
        v,
        &[
            "kind",
            "name",
            "step",
            "source_count",
            "sample_count",
            "seed",
            "transformed_weights",
            "split_opacity_k_bits",
            "weights_bits",
            "mask",
            "keys_before",
            "indices_before",
            "keys_after",
            "indices_after",
            "selected",
            "eligible",
        ],
    )?;
    let (name, n, count, seed, step) = match index {
        0 => ("las-add", 4, 1, 5, 2),
        1 => ("las-add", 5, 1, 9, 4),
        2 => ("zeros", 4, 4, 5, -1),
        3 => ("mask-short-eligible", 8, 5, 5, -1),
        4 => ("seed-zero", 4, 2, 0, -1),
        5 => ("block-257", 257, 13, 0x8000_0001, -1),
        6 => ("block-513", 513, 17, u32::MAX, -1),
        _ => return Err(bad("sampling record ordinal")),
    };
    expect(v, "name", name)?;
    expect(v, "kind", if index < 2 { "growth" } else { "operator" })?;
    if v["step"].as_i64() != Some(step)
        || integer(v, "source_count")? != n as u64
        || integer(v, "sample_count")? != count as u64
        || integer(v, "seed")? != u64::from(seed)
        || v["transformed_weights"] != false
    {
        return Err(bad("sampling record profile"));
    }
    let split = f32::from_bits(
        integer(v, "split_opacity_k_bits")?
            .try_into()
            .map_err(|_| bad("sampling split bits"))?,
    );
    if split.to_bits() != [1056964720, 1056964832, 0, 0, 0, 0, 0][index] {
        return Err(bad("sampling split opacity"));
    }
    let bits = words(v, "weights_bits", n * 2)?;
    let weights = bits
        .as_chunks::<2>()
        .0
        .iter()
        .map(|w| [f32::from_bits(w[0]), f32::from_bits(w[1])])
        .collect::<Vec<_>>();
    if weights
        .iter()
        .any(|w| !w.iter().all(|v| v.is_finite()) || w[0] < 0.0)
    {
        return Err(bad("sampling weights finite/nonnegative"));
    }
    let mask = if index == 3 || index == 6 {
        let m = words(v, "mask", n)?;
        if m.iter().enumerate().any(|(i, &m)| m != (i % 2) as u32) {
            return Err(bad("sampling mask corpus"));
        }
        Some(m.into_iter().map(|v| v as i32).collect::<Vec<_>>())
    } else {
        if !v["mask"].is_null() {
            return Err(bad("unexpected sampling mask"));
        }
        None
    };
    if index >= 2 {
        for (i, w) in weights.iter().enumerate() {
            let expected = if index == 2 {
                0.0
            } else {
                (1 + i % 7) as f32 * 0.125
            };
            if w[0].to_bits() != expected.to_bits()
                || w[1].to_bits() != ((i + 1) as f32 * 0.25).to_bits()
            {
                return Err(bad("sampling operator weights corpus"));
            }
        }
    }
    let keys = words(v, "keys_before", n)?;
    let ids = words(v, "indices_before", n)?;
    if ids.iter().enumerate().any(|(i, &v)| v != i as u32) {
        return Err(bad("sampling pre-sort iota"));
    }
    let after = words(v, "keys_after", n)?;
    let order = words(v, "indices_after", n)?;
    let mut expected = (0..n as u32).collect::<Vec<_>>();
    expected.sort_unstable_by_key(|&i| (keys[i as usize], i));
    if expected != order
        || order
            .iter()
            .enumerate()
            .any(|(i, &j)| after[i] != keys[j as usize])
    {
        return Err(bad("sampling captured stable sort"));
    }
    let selected = words(v, "selected", count)?;
    if selected != order[..count] {
        return Err(bad("sampling selected prefix"));
    }
    let eligible = words(v, "eligible", 1)?[0];
    let mut actual_eligible = 0;
    for (i, &key) in keys.iter().enumerate() {
        let bits = key
            ^ if key >> 31 != 0 {
                0x8000_0000
            } else {
                u32::MAX
            };
        let value = f32::from_bits(bits);
        if value.is_nan()
            || value.is_infinite() && !(index == 4 && i == 0 && value == f32::INFINITY)
        {
            return Err(bad("sampling nonfinite key outside seed-zero probe"));
        }
        actual_eligible += u32::from(value < 0.0);
    }
    if eligible != actual_eligible {
        return Err(bad("sampling eligible count"));
    }
    Ok(SamplingObservation {
        name: name.into(),
        step,
        seed,
        count: count as u32,
        weights,
        mask,
        keys,
        order,
        selected,
        eligible,
    })
}

/// Hard cap 256 KiB, three processes, two real growth draws and five original
/// operator probes per process. Does not reconstruct native random math here.
pub fn read_refinement_sampling(root: &Path, max_bytes: u64) -> Result<Vec<SamplingRun>> {
    if max_bytes > 256 << 10 {
        return Err(bad("sampling budget exceeds hard cap"));
    }
    let root = std::fs::canonicalize(root).map_err(|e| bad(e.to_string()))?;
    let raw = bounded_read(
        &safe_path(&root, "oracle/refinement-sampling-v1.json")?,
        max_bytes,
    )?;
    let v = strict_json(&raw)?;
    exact_keys(
        &v,
        &[
            "schema",
            "version",
            "reference_commit",
            "stage_manifest_sha256",
            "sources",
            "origins",
            "runs",
        ],
    )?;
    expect(&v, "schema", "spirula.refinement-sampling.v1")?;
    expect(&v, "reference_commit", PIN)?;
    if integer(&v, "version")? != 1 {
        return Err(bad("sampling version"));
    }
    let sources = field(&v, "sources")?;
    exact_keys(sources, &SOURCES)?;
    for s in SOURCES {
        identity(field(sources, s)?, 1 << 20)?;
    }
    let origins = field(&v, "origins")?;
    exact_keys(
        origins,
        &["build_evidence_sha256", "base_receipt", "control"],
    )?;
    digest(string(origins, "build_evidence_sha256")?)?;
    identity(field(origins, "base_receipt")?, 4 << 20)?;
    identity(field(origins, "control")?, 4 << 20)?;
    let stage = safe_path(&root, "oracle/production-stage-v1/manifest.json")?;
    if string(&v, "stage_manifest_sha256")? != sha256_hex(&bounded_read(&stage, 512 << 10)?) {
        return Err(bad("sampling stage identity"));
    }
    let stage_bundle = super::production::ProductionBundle::open(
        stage.parent().expect("stage root"),
        super::production::ProductionBudget::default(),
    )?;
    let runs = array(&v, "runs")?;
    if runs.len() != 3 {
        return Err(bad("sampling run count"));
    }
    let mut result = Vec::new();
    for (i, run) in runs.iter().enumerate() {
        exact_keys(
            run,
            &[
                "id",
                "seed",
                "setup",
                "raw",
                "record",
                "capture_sha256",
                "frames",
                "valid_counts",
            ],
        )?;
        let id = ["seed42-a", "seed42-b", "seed7"][i];
        let seed = if i < 2 { 42 } else { 7 };
        expect(run, "id", id)?;
        if integer(run, "seed")? != seed {
            return Err(bad("sampling run seed"));
        }
        digest(string(run, "capture_sha256")?)?;
        let frames = words(run, "frames", 6)?;
        let counts = words(run, "valid_counts", 6)?;
        for (step, record) in stage_bundle.runs()[i]
            .records
            .iter()
            .filter(|r| r.stage == "committed")
            .enumerate()
        {
            let frame = i32::from_le_bytes(
                stage_bundle
                    .bytes(&record.tensors[0])?
                    .try_into()
                    .expect("one frame"),
            );
            if frame < 0
                || frames[step] != frame as u32
                || u64::from(counts[step]) != record.valid_count
            {
                return Err(bad("sampling production frame/count trace"));
            }
        }
        if run["setup"]
            != serde_json::json!({"seed_before":0,"seed_after":seed,"cache_mode":0,"train_batch_size":1})
        {
            return Err(bad("sampling setup seam"));
        }
        identity(field(run, "raw")?, 64 << 10)?;
        let text = string(run, "record")?;
        if text.len() as u64 != integer(&run["raw"], "bytes")?
            || sha256_hex(text.as_bytes()) != string(&run["raw"], "sha256")?
        {
            return Err(bad("sampling raw identity"));
        }
        let capture = strict_json(text.as_bytes())?;
        exact_keys(&capture, &["schema", "sampler_seed", "records"])?;
        expect(&capture, "schema", "spirula.refinement-sampling.raw.v1")?;
        if integer(&capture, "sampler_seed")? != seed {
            return Err(bad("sampling raw seed"));
        }
        let records = array(&capture, "records")?;
        if records.len() != 7 {
            return Err(bad("sampling missing draw/probe"));
        }
        let observations = records
            .iter()
            .enumerate()
            .map(|(i, v)| record(v, i))
            .collect::<Result<Vec<_>>>()?;
        result.push(SamplingRun {
            id: id.into(),
            sampler_seed: seed,
            observations,
        });
    }
    Ok(result)
}
