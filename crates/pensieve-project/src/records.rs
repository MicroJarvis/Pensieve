//! A record directory is its own catalog entry. Only that directory (or the
//! first runs/ directory) changes at publication, with the project lock held.
use crate::{FORMAT_VERSION, Project, ProjectError, Result, storage};
use serde::{Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
};

pub(super) const DATASETS: &str = "datasets";
pub(super) const RUNS: &str = "training/runs";

pub(super) fn check_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > 255
        || !id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
    {
        return Err(ProjectError::Invalid("invalid record id"));
    }
    Ok(())
}

fn directory(path: &Path) -> Result<bool> {
    match path.symlink_metadata() {
        Ok(m) if m.is_dir() => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
        _ => Err(ProjectError::Invalid("expected real record directory")),
    }
}

pub(super) fn file_bytes(path: &Path) -> Result<Vec<u8>> {
    if !path.symlink_metadata()?.is_file() {
        return Err(ProjectError::Invalid("expected regular record file"));
    }
    Ok(fs::read(path)?)
}

pub(super) fn hash_file(path: &Path) -> Result<[u8; 32]> {
    if !path.symlink_metadata()?.is_file() {
        return Err(ProjectError::Invalid("expected regular file"));
    }
    let mut digest = Sha256::new();
    io::copy(&mut File::open(path)?, &mut digest)?;
    Ok(digest.finalize().into())
}

pub(super) fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    serde_json::from_slice(bytes).map_err(|_| ProjectError::Invalid("invalid record JSON"))
}

pub(super) fn write_json(path: &Path, value: &impl Serialize) -> Result<Vec<u8>> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|_| ProjectError::Invalid("cannot encode record"))?;
    let mut file = File::create_new(path)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(bytes)
}

impl Project {
    pub(super) fn record_ids(&self, catalog: &str) -> Result<Vec<String>> {
        self.revalidate()?;
        let dir = self.root.join(catalog);
        let mut ids = Vec::new();
        if directory(&dir)? {
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                if entry.file_type()?.is_file() {
                    continue;
                }
                let id = entry
                    .file_name()
                    .into_string()
                    .map_err(|_| ProjectError::Invalid("invalid record name"))?;
                check_id(&id)?;
                directory(&entry.path())?;
                ids.push(id);
            }
        }
        ids.sort();
        Ok(ids)
    }

    pub(super) fn record(&self, catalog: &str, id: &str) -> Result<PathBuf> {
        check_id(id)?;
        let dir = self.root.join(catalog);
        let path = dir.join(id);
        if !directory(&dir)? || !directory(&path)? {
            return Err(ProjectError::Invalid("missing record"));
        }
        Ok(path)
    }

    pub(super) fn save_record(
        &mut self,
        catalog: &str,
        id: &str,
        files: &[&str],
        prepare: impl FnOnce(&Self, Option<&Path>, &Path) -> Result<()>,
    ) -> Result<()> {
        let _guard = self.guard_legacy_write()?;
        if self.metadata.format_version != FORMAT_VERSION {
            return Err(ProjectError::Invalid("migrate before editing"));
        }
        check_id(id)?;
        let parent = self.root.join(catalog);
        let first = !directory(&parent)?;
        let target = parent.join(id);
        let replace = !first && directory(&target)?;
        let stage = storage::stage(&self.root)?;
        let dir = if first {
            let dir = stage.path().join(id);
            fs::create_dir(&dir)?;
            dir
        } else {
            stage.path().to_owned()
        };
        if replace {
            // Keep extensions (e.g. checkpoints) without following links.
            storage::copy_tree(&target, &dir)?;
            for file in files {
                fs::remove_file(dir.join(file))?;
            }
        }
        prepare(self, replace.then_some(target.as_path()), &dir)?;
        File::open(&dir)?.sync_all()?;
        if first {
            File::open(stage.path())?.sync_all()?;
        }
        self.revalidate()?;
        if directory(&parent)? == first {
            return Err(ProjectError::Changed);
        }
        let dest = if first { parent } else { target };
        storage::publish(stage.path(), &dest, replace)?;
        if let Err(e) = storage::sync_parent(&dest) {
            if replace {
                let _previous = stage.keep();
            }
            return Err(e);
        }
        Ok(())
    }
}
