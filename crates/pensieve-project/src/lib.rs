//! Versioned .pensieve directories. See docs/project-format.md for the disk contract.
//! A Project owns the exclusive writer lock until dropped. Opening never migrates.

mod datasets;
mod scene;
pub use scene::{Retrain, Stage, Workflow, Workspace};
mod gaussian;
mod records;
mod runs;
pub use datasets::{
    Dataset, DatasetIndex, FileReference, ImageReference, MediaKind, MediaProblem, MissingMedia,
    Sampling,
};
pub use gaussian::{AssetIndex, AssetLineage, AssetSource, Chunk, GaussianAsset};
pub use runs::{Evaluation, Metric, Run, RunConfig};
mod index;
mod storage;

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const FORMAT_VERSION: u64 = 2;
const DIRECTORIES: [&str; 7] = [
    "datasets", "assets", "scenes", "training", "history", "cache", "exports",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    pub format_version: u64,
    pub project_id: String,
    pub name: String,
    pub revision: i64,
}

#[derive(Debug)]
pub enum ProjectError {
    Busy,
    Overlap,
    UnsupportedVersion(u64),
    VersionMismatch {
        json: u64,
        database: u64,
    },
    Invalid(&'static str),
    Changed,
    Io(io::Error),
    /// The new directory is already visible, but its durability is uncertain.
    PublishedSyncFailed(io::Error),
}

impl std::fmt::Display for ProjectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy => write!(f, "project already has a writer"),
            Self::Overlap => write!(f, "overlapping project directories"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported project format version {v}"),
            Self::VersionMismatch { json, database } => write!(
                f,
                "project.json version {json} differs from project.db version {database}"
            ),
            Self::Invalid(reason) => write!(f, "invalid project: {reason}"),
            Self::Changed => write!(f, "project changed since open"),
            Self::Io(error) => error.fmt(f),
            Self::PublishedSyncFailed(error) => {
                write!(f, "published but directory sync failed: {error}")
            }
        }
    }
}

impl std::error::Error for ProjectError {}

impl From<io::Error> for ProjectError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

type Result<T> = std::result::Result<T, ProjectError>;

#[derive(Debug)]
pub struct Project {
    root: storage::Root,
    lock: File,
    metadata: Metadata,
}

impl Project {
    /// Create a new empty project. Existing paths are never replaced.
    pub fn create(path: impl AsRef<Path>, project_id: &str, name: &str) -> Result<Self> {
        let root = storage::destination(path.as_ref())?;
        let metadata = Metadata {
            format_version: FORMAT_VERSION,
            project_id: project_id.to_owned(),
            name: name.to_owned(),
            revision: 0,
        };
        metadata.validate()?;
        let stage = storage::stage(&root)?;
        for dir in DIRECTORIES {
            let path = stage.path().join(dir);
            fs::create_dir(&path)?;
            File::open(path)?.sync_all()?;
        }
        index::write(stage.path(), &metadata, index::Change::Create)?;
        Self::publish_new(root, stage, metadata)
    }

    fn publish_new(
        root: storage::Root,
        stage: tempfile::TempDir,
        metadata: Metadata,
    ) -> Result<Self> {
        let lock = storage::seal(stage.path(), &metadata)?;
        root.verify_ancestors()?;
        storage::publish(stage.path(), &root, false)?;
        storage::sync_parent(&root)?;
        Ok(Self {
            root,
            lock,
            metadata,
        })
    }

    /// Open either supported version. Version 1 permits only restore and migration.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_workspace(path).map(|(project, _)| project)
    }

    /// Open and return the validated editor in one pass. Empty and legacy
    /// projects have no scene. An indexed but incomplete scene is an error.
    pub fn open_workspace(path: impl AsRef<Path>) -> Result<(Self, Option<Workspace>)> {
        let root = storage::root(path.as_ref())?;
        let lock = storage::lock(&root)?;
        storage::check_descendants(&root)?;
        let metadata = index::read(&root)?;
        let project = Self {
            root,
            lock,
            metadata,
        };
        let workspace = if project.metadata.format_version == FORMAT_VERSION {
            project.load_scene()?
        } else {
            None
        };
        Ok((project, workspace))
    }

    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    fn revalidate(&self) -> Result<()> {
        self.root.verify_ancestors()?;
        storage::verify_lock(&self.root, &self.lock)?;
        storage::check_descendants(&self.root)?;
        if index::read(&self.root)? != self.metadata {
            return Err(ProjectError::Changed);
        }
        Ok(())
    }

    /// Restore a complete backup under a fresh path, retaining its original version.
    pub fn restore(backup: impl AsRef<Path>, destination: impl AsRef<Path>) -> Result<Self> {
        let root = storage::destination(destination.as_ref())?;
        let source = Self::open(backup)?;
        let stage = storage::stage(&root)?;
        storage::copy_tree(&source.root, stage.path())?;
        source.revalidate()?;
        Self::publish_new(root, stage, source.metadata)
    }

    /// Upgrade v1 once. Returns the retained sibling backup, or None for v2.
    pub fn migrate(&mut self) -> Result<Option<PathBuf>> {
        self.revalidate()?;
        if self.metadata.format_version == FORMAT_VERSION {
            return Ok(None);
        }
        let backup = storage::backup(&self.root, &self.metadata)?;
        let mut next = self.metadata.clone();
        next.format_version = FORMAT_VERSION;
        self.replace(next, index::Change::Migrate)?;
        Ok(Some(backup))
    }

    /// Update both representations of the name and increment the revision.
    pub fn rename(&mut self, name: &str) -> Result<()> {
        self.require_writable()?;
        if self.metadata.format_version != FORMAT_VERSION {
            return Err(ProjectError::Invalid("migrate before editing"));
        }
        let mut next = self.metadata.clone();
        next.name = name.to_owned();
        next.revision = next
            .revision
            .checked_add(1)
            .ok_or(ProjectError::Invalid("revision overflow"))?;
        next.validate()?;
        self.replace(next, index::Change::Rename)
    }

    fn replace(&mut self, next: Metadata, change: index::Change) -> Result<()> {
        let stage = storage::stage(&self.root)?;
        storage::copy_tree(&self.root, stage.path())?;
        index::write(stage.path(), &next, change)?;
        self.exchange(stage, next)
    }

    fn exchange(&mut self, stage: tempfile::TempDir, next: Metadata) -> Result<()> {
        let lock = storage::seal(stage.path(), &next)?;
        self.revalidate()?;
        // Both inodes are locked across the single publication point.
        #[cfg(test)]
        if tests::PROBE_EXCHANGE.take() {
            tests::probe_exchange(&self.root, stage.path());
        }
        storage::publish(stage.path(), &self.root, true)?;
        self.lock = lock;
        self.metadata = next;
        if let Err(error) = storage::sync_parent(&self.root) {
            // Don't remove the old tree until the exchange is durable.
            let _previous_tree = stage.keep();
            return Err(error);
        }
        Ok(())
    }
}

impl Metadata {
    fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() || self.project_id.trim().is_empty() || self.revision < 0 {
            return Err(ProjectError::Invalid("invalid project metadata"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

pub mod save_generation;
