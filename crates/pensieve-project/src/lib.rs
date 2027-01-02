//! Versioned .pensieve directories. See docs/project-format.md for the disk contract.
//! Writer handles own the exclusive project lock. Opening never migrates.

pub mod checkpoint;
mod datasets;
mod scene;
pub use scene::{Retrain, Stage, Workflow, Workspace};
mod gaussian;
mod records;
mod runs;
pub use datasets::{
    Dataset, DatasetIndex, DatasetReconnect, FileReference, ImageReference, MediaKind,
    MediaProblem, MissingMedia, Sampling,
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
    entry: Option<Box<save_generation::Entry>>,
    reader: Option<(File, Vec<u8>)>,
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

    /// Populate a new flat project privately. A rejected import cannot leave
    /// an empty or partial destination that blocks a corrected retry.
    pub fn create_populated(
        path: &Path,
        project_id: &str,
        name: &str,
        import: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<Self> {
        let dest = storage::destination(path)?;
        let stage = tempfile::tempdir_in(dest.parent().unwrap())?;
        let mut p = Self::create(stage.path().join("import.pensieve"), project_id, name)?;
        import(&mut p)?;
        p.require_writable()?;
        dest.verify_ancestors()?;
        storage::publish(&p.root, &dest, false)?;
        storage::sync_parent(&dest)?;
        p.root = dest;
        Ok(p)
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
            entry: None,
            reader: None,
        })
    }

    /// Open either supported version. Version 1 permits only restore and migration.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_workspace(path).map(|(project, _)| project)
    }

    /// Open and return the validated editor in one pass. Empty and legacy
    /// projects have no scene. An indexed but incomplete scene is an error.
    pub fn open_workspace(path: impl AsRef<Path>) -> Result<(Self, Option<Workspace>)> {
        save_generation::open(path.as_ref(), false)
    }

    /// Pin one snapshot without taking the writer lock, even during publication.
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_workspace_read_only(path).map(|(p, _)| p)
    }

    /// As open_workspace, but the returned handle cannot edit or start a save.
    pub fn open_workspace_read_only(path: impl AsRef<Path>) -> Result<(Self, Option<Workspace>)> {
        save_generation::open(path.as_ref(), true)
    }

    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    fn revalidate(&self) -> Result<()> {
        self.verify_anchor()?;
        self.root.verify_ancestors()?;
        storage::verify_lock(&self.root, &self.lock)?;
        storage::check_descendants(&self.root)?;
        // A reader of the initial flat layout can outlive the first switch.
        // Its manifest descriptor still names the old inode.
        let actual = if let Some((_, bytes)) = &self.reader {
            index::read_manifest(&self.root, bytes)?
        } else {
            index::read(&self.root)?
        };
        if actual != self.metadata {
            return Err(ProjectError::Changed);
        }
        Ok(())
    }

    /// Restore a complete backup under a fresh path, retaining its original version.
    pub fn restore(backup: impl AsRef<Path>, destination: impl AsRef<Path>) -> Result<Self> {
        let root = storage::destination(destination.as_ref())?;
        // A live Studio writer may still hold the source project lease while a
        // Save As copy is being assembled.  The copy only reads and validates
        // the source tree, so a read-only pin is the correct lock boundary.
        let source = Self::open_read_only(backup)?;
        let stage = storage::stage(&root)?;
        storage::copy_tree(&source.root, stage.path())?;
        save_generation::flatten_restored_database(&stage.path().join("project.db"))?;
        source.revalidate()?;
        Self::publish_new(root, stage, source.metadata)
    }

    /// Atomically exchange a fully written sibling with an existing project.
    /// The old tree remains at `staged` until the parent directory is durable,
    /// so a failed directory sync leaves recovery data available.
    pub fn replace_staged(staged: impl AsRef<Path>, destination: impl AsRef<Path>) -> Result<()> {
        let staged = storage::root(staged.as_ref())?;
        let destination = storage::root(destination.as_ref())?;
        if staged.parent() != destination.parent() {
            return Err(ProjectError::Overlap);
        }
        let existing = match destination.symlink_metadata() {
            Ok(_) => match Self::open(&*destination) {
                Ok(project) => Some(project),
                Err(error) => {
                    let _ = fs::remove_dir_all(&*staged);
                    return Err(error);
                }
            },
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => {
                let _ = fs::remove_dir_all(&*staged);
                return Err(error.into());
            }
        };
        if let Err(error) = staged.verify_ancestors() {
            let _ = fs::remove_dir_all(&*staged);
            return Err(error);
        }
        if let Err(error) = destination.verify_ancestors() {
            let _ = fs::remove_dir_all(&*staged);
            return Err(error);
        }
        if let Err(error) = storage::publish(&staged, &destination, existing.is_some()) {
            let _ = fs::remove_dir_all(&*staged);
            return Err(error);
        }
        // Keep the exchanged tree available to recovery when the parent
        // directory cannot be made durable.  The caller may retry after
        // resolving the storage fault, and the old tree is no longer a
        // separately named inode after EXCHANGE.
        storage::sync_parent(&destination)?;
        let had_existing = existing.is_some();
        drop(existing);
        if had_existing {
            fs::remove_dir_all(&*staged)?;
        }
        Ok(())
    }

    /// Compute the same SHA-256 identity used by dataset media references.
    /// Keeping this boundary in the project crate avoids a second hashing
    /// implementation in Studio while retaining the existing dependency set.
    pub fn media_sha256(path: impl AsRef<Path>) -> Result<[u8; 32]> {
        records::hash_file(path.as_ref())
    }

    /// Upgrade v1 once. Returns the retained sibling backup, or None for v2.
    pub fn migrate(&mut self) -> Result<Option<PathBuf>> {
        self.revalidate()?;
        if self.metadata.format_version == FORMAT_VERSION {
            return Ok(None);
        }
        self.require_writable()?;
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
        let _guard = self.guard_legacy_write()?;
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
