//! Bind the admitted production observation to the checked-in offline tools.
use serde_json::Value;
use spirula_io::hash::sha256_hex;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

/// `fixture_root` may be outside the workspace via SPIRULA_FIXTURES.
/// The IO checker separately validates all production metadata and payloads.
pub fn check_sources(workspace: &Path, fixture_root: &Path) -> Result<(), String> {
    let manifest_path = fixture_root.join("oracle/production-stage-v1/manifest.json");
    let manifest: Value = serde_json::from_slice(&bounded_read(&manifest_path, 512 << 10)?)
        .map_err(|e| e.to_string())?;
    for (file, key) in [
        ("observer.cpp", "observer_sha256"),
        ("build.py", "builder_sha256"),
        ("repackage.py", "repackager_sha256"),
    ] {
        let relative = format!("tools/native-production-stage-golden/{file}");
        let bytes = source_bytes(workspace, &relative)?;
        if manifest["origins"][key].as_str() != Some(sha256_hex(&bytes).as_str()) {
            return Err(format!(
                "production observer source identity mismatch: {relative}"
            ));
        }
    }
    Ok(())
}

/// Bind every reused and new RNG observer source independently of fixture root.
pub fn check_rng_sources(workspace: &Path, fixture_root: &Path) -> Result<(), String> {
    let path = fixture_root.join("oracle/production-rng-v1.json");
    let value: Value =
        serde_json::from_slice(&bounded_read(&path, 512 << 10)?).map_err(|e| e.to_string())?;
    for relative in spirula_io::oracle_manifest::production_rng::SOURCES {
        let bytes = source_bytes(workspace, relative)?;
        let expected = &value["sources"][relative];
        if expected["bytes"].as_u64() != Some(bytes.len() as u64)
            || expected["sha256"].as_str() != Some(sha256_hex(&bytes).as_str())
        {
            return Err(format!(
                "production RNG source identity mismatch: {relative}"
            ));
        }
    }
    Ok(())
}
fn source_bytes(workspace: &Path, relative: &str) -> Result<Vec<u8>, String> {
    let mut path = workspace.to_path_buf();
    for part in relative.split('/') {
        path.push(part);
        if fs::symlink_metadata(&path)
            .map_err(|e| e.to_string())?
            .is_symlink()
        {
            return Err(format!("linked production observer source: {relative}"));
        }
    }
    bounded_read(&path, 4 << 20)
}

/// Bind the original sampling interposer and every reused stage tool.
pub fn check_sampling_sources(workspace: &Path, fixture_root: &Path) -> Result<(), String> {
    let path = fixture_root.join("oracle/refinement-sampling-v1.json");
    let value: Value =
        serde_json::from_slice(&bounded_read(&path, 256 << 10)?).map_err(|e| e.to_string())?;
    for relative in spirula_io::oracle_manifest::refinement_sampling::SOURCES {
        let bytes = source_bytes(workspace, relative)?;
        let expected = &value["sources"][relative];
        if expected["bytes"].as_u64() != Some(bytes.len() as u64)
            || expected["sha256"].as_str() != Some(sha256_hex(&bytes).as_str())
        {
            return Err(format!(
                "refinement sampling source identity mismatch: {relative}"
            ));
        }
    }
    Ok(())
}

fn bounded_read(path: &Path, cap: u64) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > cap {
        return Err("production source-binding file budget".into());
    }
    let mut bytes = Vec::new();
    file.take(cap + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > cap {
        return Err("production source-binding file grew beyond budget".into());
    }
    Ok(bytes)
}
