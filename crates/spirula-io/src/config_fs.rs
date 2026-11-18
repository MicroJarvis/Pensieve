//! Filesystem load, save, and migration for training config documents.
//!
//! Document text rules stay in `spirula-core` / `docs/phase-1/config.md`.
//! Publish rules are in `docs/phase-1/atomic.md`. This module finishes the
//! P1-F02 filesystem contract with atomic replace and an explicit migration
//! backup. The reference still writes `config.json` directly
//! (`TrainerCore.cpp:759-768`).

use std::fs;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use spirula_core::{
    CancelToken, ContextKey, DomainError, ErrorCode, LoadedTrainConfig,
    train_config_document_parse_bound_bytes,
};

use crate::atomic::{PublishOptions, PublishOutcome, acquire_publish_lease};

/// Read and parse a config document from disk.
///
/// Invalid UTF-8 is `SP-FMT-002` with `path`. Other parse failures also carry
/// `path` when the core error did not already set it.
pub fn load_train_config(path: &Path) -> Result<LoadedTrainConfig, DomainError> {
    load_train_config_budgeted(path, u64::MAX)
}

/// Same as [`load_train_config`] but rejects when the on-disk byte length alone
/// exceeds `memory_budget_bytes` before allocating the file buffer.
pub fn load_train_config_budgeted(
    path: &Path,
    memory_budget_bytes: u64,
) -> Result<LoadedTrainConfig, DomainError> {
    load_train_config_budgeted_cancel(path, memory_budget_bytes, &CancelToken::new())
}

/// Bounded cancellable load: metadata and capped growth-checked read, then
/// [`LoadedTrainConfig::parse_budgeted`] on the retained buffer.
pub fn load_train_config_budgeted_cancel(
    path: &Path,
    budget: u64,
    cancel: &CancelToken,
) -> Result<LoadedTrainConfig, DomainError> {
    cancel.check()?;
    let mut file = File::open(path).map_err(|error| map_read(path, error))?;
    let len = file
        .metadata()
        .map_err(|error| map_read(path, error))?
        .len();
    let bytes = read_config_snapshot(&mut file, path, len, budget, cancel)?;
    let text = std::str::from_utf8(&bytes).map_err(|error| {
        DomainError::try_new(ErrorCode::MalformedRecord, "config text is not UTF-8")
            .expect("message")
            .with_context(ContextKey::Path, path.display().to_string())
            .expect("path")
            .with_context(ContextKey::Field, "config")
            .expect("field")
            .with_source(error)
    })?;
    let parse_need = train_config_document_parse_bound_bytes(text, cancel)?;
    let total = (bytes.capacity() as u64)
        .checked_add(parse_need)
        .ok_or_else(|| file_budget_error(path, u64::MAX, budget))?;
    if total > budget {
        return Err(file_budget_error(path, total, budget));
    }
    let parse_budget = budget
        .checked_sub(bytes.capacity() as u64)
        .ok_or_else(|| file_budget_error(path, total, budget))?;
    cancel.check()?;
    LoadedTrainConfig::parse_budgeted(text, parse_budget, cancel)
        .map_err(|error| attach_path(error, path))
}

fn read_config_snapshot(
    file: &mut File,
    path: &Path,
    len: u64,
    budget: u64,
    cancel: &CancelToken,
) -> Result<Vec<u8>, DomainError> {
    if len > budget {
        return Err(file_budget_error(path, len, budget));
    }
    let mut bytes = Vec::new();
    let length = usize::try_from(len).map_err(|_| file_capacity_error(path, len, budget))?;
    bytes
        .try_reserve_exact(length)
        .map_err(|_| file_capacity_error(path, len, budget))?;
    if bytes.capacity() != length {
        return Err(file_capacity_error(path, bytes.capacity() as u64, budget));
    }
    let mut buf = [0u8; 4096];
    let mut remain = len;
    while remain > 0 {
        cancel.check()?;
        let chunk = remain.min(buf.len() as u64) as usize;
        let read = file
            .read(&mut buf[..chunk])
            .map_err(|error| map_read(path, error))?;
        if read == 0 {
            return Err(DomainError::try_new(
                ErrorCode::MalformedRecord,
                "config file truncated during read".to_owned(),
            )
            .expect("message")
            .with_context(ContextKey::Path, path.display().to_string())
            .expect("path")
            .with_context(ContextKey::Field, "config")
            .expect("field"));
        }
        let next_len = bytes
            .len()
            .checked_add(read)
            .ok_or_else(|| file_budget_error(path, u64::MAX, budget))?;
        if (next_len as u64) > budget {
            return Err(file_budget_error(path, next_len as u64, budget));
        }
        if next_len > bytes.capacity() {
            return Err(file_capacity_error(path, next_len as u64, budget));
        }
        bytes.extend_from_slice(&buf[..read]);
        remain = remain
            .checked_sub(read as u64)
            .ok_or_else(|| file_budget_error(path, u64::MAX, budget))?;
    }
    if bytes.len() as u64 != len {
        return Err(file_budget_error(path, bytes.len() as u64, budget));
    }
    cancel.check()?;
    if file
        .read(&mut buf[..1])
        .map_err(|error| map_read(path, error))?
        != 0
    {
        return Err(DomainError::try_new(
            ErrorCode::MalformedRecord,
            "config file grew during read",
        )
        .expect("message")
        .with_context(ContextKey::Path, path.display().to_string())
        .expect("path")
        .with_context(ContextKey::Field, "config")
        .expect("field"));
    }
    cancel.check()?;
    Ok(bytes)
}

fn file_budget_error(path: &Path, need: u64, budget: u64) -> DomainError {
    DomainError::try_new(
        ErrorCode::ValueOutOfRange,
        format!("config file {need} bytes exceeds host remainder {budget}"),
    )
    .expect("message")
    .with_context(ContextKey::Path, path.display().to_string())
    .expect("path")
    .with_context(ContextKey::Field, "config")
    .expect("field")
}

fn file_capacity_error(path: &Path, capacity: u64, budget: u64) -> DomainError {
    DomainError::try_new(
        ErrorCode::ValueOutOfRange,
        format!("config file buffer capacity {capacity} exceeds host remainder {budget}"),
    )
    .expect("message")
    .with_context(ContextKey::Path, path.display().to_string())
    .expect("path")
    .with_context(ContextKey::Field, "config")
    .expect("field")
}

/// Atomically rewrite `path` with preserved-document JSON.
///
/// Holds the destination lease across the disk snapshot check and publish so
/// a concurrent rewrite cannot slip between them.
pub fn save_train_config(
    path: &Path,
    loaded: &LoadedTrainConfig,
    options: PublishOptions<'_>,
) -> Result<PublishOutcome, DomainError> {
    let lease = acquire_publish_lease(path)?;
    ensure_loaded_matches_disk(lease.destination(), loaded)?;
    let text = loaded.to_preserved_json()?;
    lease.publish_bytes_validated(text.as_bytes(), options, validate_config_bytes)
}

/// Promote a loaded document to the current form and atomically replace `path`.
///
/// Under the destination lease, plus a separate backup lease for the no-clobber
/// backup publish (never re-locks the same destination):
/// 1. Require `loaded.source_text()` to match the live file (`SP-SESS-001`).
/// 2. Build and validate the migrated document before any backup write.
/// 3. Create `{path}.bak` under its own lease with atomic no-clobber
///    (`hard_link`); an existing backup is left untouched.
/// 4. Publish the migrated document to `path`.
pub fn migrate_train_config(
    path: &Path,
    loaded: &LoadedTrainConfig,
    options: PublishOptions<'_>,
) -> Result<PublishOutcome, DomainError> {
    let lease = acquire_publish_lease(path)?;
    let original = ensure_loaded_matches_disk(lease.destination(), loaded)?;
    let migrated = loaded.to_current_json()?;
    validate_config_bytes(migrated.as_bytes())?;

    let backup = backup_path(lease.destination());
    {
        // Separate destination → separate lock file. Acquire while holding the
        // config lease so snapshot/backup/publish stay one transaction; never
        // call acquire on `path` again here (would deadlock with ourselves).
        let backup_lease = acquire_publish_lease(&backup)?;
        backup_lease.publish_bytes_if_absent(&original, options)?;
    }

    lease.publish_bytes_validated(migrated.as_bytes(), options, validate_config_bytes)
}

fn ensure_loaded_matches_disk(
    path: &Path,
    loaded: &LoadedTrainConfig,
) -> Result<Vec<u8>, DomainError> {
    let disk = fs::read(path).map_err(|error| map_read(path, error))?;
    if disk.as_slice() != loaded.source_text().as_bytes() {
        return Err(DomainError::try_new(
            ErrorCode::InvalidState,
            "loaded config snapshot does not match the file on disk",
        )
        .expect("message")
        .with_context(ContextKey::Path, path.display().to_string())
        .expect("path")
        .with_context(ContextKey::Expected, "loaded.source_text()")
        .expect("expected")
        .with_context(ContextKey::Actual, "disk contents changed")
        .expect("actual"));
    }
    Ok(disk)
}

fn backup_path(path: &Path) -> PathBuf {
    let mut backup = path.as_os_str().to_owned();
    backup.push(".bak");
    PathBuf::from(backup)
}

fn map_read(path: &Path, error: std::io::Error) -> DomainError {
    let code = match error.kind() {
        std::io::ErrorKind::NotFound => ErrorCode::NotFound,
        std::io::ErrorKind::PermissionDenied => ErrorCode::PermissionDenied,
        _ => ErrorCode::ReadFailed,
    };
    DomainError::try_new(code, error.to_string())
        .expect("message")
        .with_context(ContextKey::Path, path.display().to_string())
        .expect("path")
        .with_source(error)
}

fn attach_path(error: DomainError, path: &Path) -> DomainError {
    if error.context_value(ContextKey::Path).is_some() {
        return error;
    }
    error
        .with_context(ContextKey::Path, path.display().to_string())
        .expect("path context was absent")
}

fn validate_config_bytes(bytes: &[u8]) -> Result<(), DomainError> {
    let text = std::str::from_utf8(bytes).map_err(|error| {
        DomainError::try_new(ErrorCode::MalformedRecord, "config text is not UTF-8")
            .expect("message")
            .with_context(ContextKey::Field, "config")
            .expect("field")
            .with_source(error)
    })?;
    let loaded = LoadedTrainConfig::parse(text)?;
    loaded.config.validate()?;
    Ok(())
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn snapshot_rejects_growth_after_captured_metadata() {
        use std::io::Write;
        let temp = crate::TempHarness::new().unwrap();
        let path = temp.path().join("config.json");
        fs::write(&path, b"{}").unwrap();
        let mut file = File::open(&path).unwrap();
        let length = file.metadata().unwrap().len();
        let mut append = fs::OpenOptions::new().append(true).open(&path).unwrap();
        append.write_all(b" ").unwrap();
        append.flush().unwrap();
        let error = read_config_snapshot(&mut file, &path, length, u64::MAX, &CancelToken::new())
            .unwrap_err();
        assert_eq!(error.code(), ErrorCode::MalformedRecord);
        assert!(error.message().contains("grew"));
    }
}
