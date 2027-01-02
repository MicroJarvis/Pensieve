//! Freeze an immutable sibling generation, then explicitly publish its receipt.
mod disk;
mod lineage;
mod publication;

pub use publication::{Collection, Diagnosis, Fallback, PublishStep, Startup};
pub(crate) use publication::{Entry, open};

use crate::{
    AssetIndex, AssetLineage, FORMAT_VERSION, Metadata, Project,
    ProjectError::{self, Invalid},
    Result, Run, Workflow, gaussian,
    index::{self, sqlite},
};
use pensieve_editor::document::Document;
use pensieve_scene::{AssetPoints, PointVersion};
use rusqlite::{Connection, DatabaseName, OpenFlags};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

pub use disk::verify;

/// Turn a sealed generation snapshot into a clean v2 container. Save As copies
/// immutable data, but the destination must start without the generation seal
/// so its next Studio save can create a new writer namespace.
pub(crate) fn flatten_restored_database(path: &Path) -> Result<()> {
    let connection = Connection::open(path).map_err(sqlite)?;
    connection
        .execute_batch(
            "DROP TABLE IF EXISTS generation_files;
             PRAGMA journal_mode=DELETE;",
        )
        .map_err(sqlite)?;
    connection.close().map_err(|(_, error)| sqlite(error))?;
    fs::File::open(path)?.sync_all()?;
    Ok(())
}

/// Cumulative physical work, reported from the writer thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    pub generation: i64,
    /// A catalog file, block, metadata record or final scene transaction.
    pub completed_units: usize,
    pub linked_blocks: usize,
    pub new_blocks: usize,
    pub new_block_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generation {
    pub path: PathBuf,
    pub database_sha256: [u8; 32],
    pub progress: Progress,
    pub revision: u64,
}

#[derive(Clone)]
struct Asset {
    points: Arc<AssetPoints>,
    index: Arc<AssetIndex>,
}

struct Job {
    cancel: Arc<AtomicBool>,
    worker: JoinHandle<Result<(Generation, disk::Catalog)>>,
    assets: usize,
}

struct Frozen {
    lineage: Option<Arc<tempfile::TempDir>>,
    checkpoint: Option<Arc<crate::checkpoint::Checkpoint>>,
    directory: fs::File,
    base: Arc<disk::Catalog>,
    root: PathBuf,
    metadata: Metadata,
    revision: u64,
    reader: Connection,
    document: Arc<Document>,
    workflow: Workflow,
    assets: Vec<Asset>,
    runs: BTreeMap<String, Arc<Run>>,
}

/// One owner of the editor, the locked published root and the live WAL writer.
/// The writer is independent of the read-only, rollback-mode published index.
pub struct SaveSession {
    lineage: Option<Arc<tempfile::TempDir>>,
    pub(crate) checkpoint: Option<Arc<crate::checkpoint::Checkpoint>>,
    published: Project,
    directory: fs::File,
    pending: Option<Generation>,
    uncertain: bool,
    base: Arc<disk::Catalog>,
    root: PathBuf,
    metadata: Metadata,
    writer: Connection,
    live: tempfile::TempDir,
    document: Arc<Document>,
    workflow: Workflow,
    assets: Vec<Asset>,
    runs: BTreeMap<String, (u64, Arc<Run>)>,
    revision: u64,
    saved: Option<u64>,
    job: Option<Job>,
}

impl Project {
    /// The supplied editor may already contain unsaved edits.
    pub fn into_save_session(self, document: Document, workflow: Workflow) -> Result<SaveSession> {
        self.revalidate()?;
        if self.metadata.format_version != FORMAT_VERSION {
            return Err(Invalid("migrate before saving"));
        }
        if self.reader.is_some() {
            return Err(Invalid("read-only project"));
        }
        let anchor = self.anchor();
        let root = anchor.with_extension("pensieve.generations");
        match fs::create_dir(&root) {
            Ok(()) => (),
            Err(e)
                if e.kind() == std::io::ErrorKind::AlreadyExists
                    && root.symlink_metadata()?.is_dir() => {}
            Err(e) => return Err(e.into()),
        }
        let directory = publication::directory(&root, anchor)?;
        let mut metadata = self.metadata.clone();
        metadata.revision = self.high_water();
        for entry in fs::read_dir(&root)? {
            let entry = entry?;
            let name = entry.file_name();
            if let Some(id) = Path::new(&name)
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| s.parse::<i64>().ok())
                && id > metadata.revision
                && name.to_str() == Some(&format!("{id}.pensieve"))
                && entry.file_type()?.is_dir()
                && index::read(&entry.path())
                    .is_ok_and(|m| m.revision == id && m.project_id == metadata.project_id)
            {
                metadata.revision = metadata.revision.max(id);
            }
        }
        let live = publication::stage(&root, ".live-", &metadata.project_id)?;
        let db = live.path().join("project.db");
        index::standalone(&self.root, "project.db")?
            .backup(DatabaseName::Main, &db, None)
            .map_err(sqlite)?;
        let writer = Connection::open(&db).map_err(sqlite)?;
        disk::prepare_live(&writer)?;
        Ok(SaveSession {
            lineage: None,
            checkpoint: None,
            base: Arc::new(disk::Catalog::pin(&self)?),
            published: self,
            directory,
            pending: None,
            uncertain: false,
            root,
            metadata,
            writer,
            live,
            document: Arc::new(document),
            workflow,
            assets: vec![],
            runs: BTreeMap::new(),
            revision: 0,
            saved: None,
            job: None,
        })
    }
}

impl SaveSession {
    pub fn document(&self) -> &Document {
        &self.document
    }
    pub fn workflow(&self) -> &Workflow {
        &self.workflow
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn is_dirty(&self) -> bool {
        self.saved != Some(self.revision)
    }
    pub fn dirty_assets(&self) -> impl Iterator<Item = &AssetIndex> {
        self.assets.iter().map(|a| a.index.as_ref())
    }
    pub fn dirty_runs(&self) -> impl Iterator<Item = &Run> {
        self.runs.values().map(|(_, r)| r.as_ref())
    }

    /// For operational diagnostics only. Never copy or mutate this working file.
    pub fn live_database(&self) -> PathBuf {
        self.live.path().join("project.db")
    }

    /// A mutable lease counts as a revision, even when undo/redo returns to the same cursor.
    pub fn edit(&mut self) -> (&mut Document, &mut Workflow) {
        self.revision += 1;
        (Arc::make_mut(&mut self.document), &mut self.workflow)
    }

    /// Commit a foreground metadata edit without modifying the published project.
    pub fn rename(&mut self, name: &str) -> Result<()> {
        let mut next = self.metadata.clone();
        next.name = name.into();
        next.validate()?;
        self.writer
            .execute("UPDATE project SET name=?1 WHERE singleton=1", [name])
            .map_err(sqlite)?;
        self.metadata = next;
        self.revision += 1;
        Ok(())
    }

    /// Queue immutable versions in dependency order. Never infer a dirty block
    /// from an asset-wide data counter or trust a caller-supplied list of rows.
    pub fn queue_asset(
        &mut self,
        points: Arc<AssetPoints>,
        lineage: AssetLineage,
        chunk_size: usize,
    ) -> Result<()> {
        let version = points.version();
        let previous = self
            .assets
            .iter()
            .map(|a| a.index.version)
            .chain(self.base.assets.keys().copied())
            .filter(|v| v.asset == version.asset)
            .max_by_key(|v| v.data);
        if previous.is_some_and(|v| v.data >= version.data)
            || lineage.parent_version.filter(|v| v.asset == version.asset) != previous
        {
            return Err(Invalid("stale or missing Gaussian predecessor"));
        }
        let parent = lineage
            .parent_version
            .map(|v: PointVersion| {
                self.assets
                    .iter()
                    .find(|a| a.index.version == v)
                    .map(|a| a.index.as_ref())
                    .or_else(|| self.base.assets.get(&v))
                    .ok_or(Invalid("missing Gaussian parent"))
            })
            .transpose()?;
        let index = gaussian::plan(&points, lineage, chunk_size, parent, |_, _| Ok(()))?;
        self.assets.push(Asset {
            points,
            index: Arc::new(index),
        });
        self.revision += 1;
        Ok(())
    }

    /// Snapshot replacement; #168 validates configuration, origin and series on staging.
    pub fn queue_run(&mut self, run: Run) {
        self.revision += 1;
        self.runs
            .insert(run.config.run_id.clone(), (self.revision, Arc::new(run)));
    }

    /// Freeze synchronously. The observer runs between batches on a new thread.
    /// Returning false requests cancellation. Only finish acknowledges a successful save.
    pub fn start(
        &mut self,
        batch: usize,
        observer: impl FnMut(Progress) -> bool + Send + 'static,
    ) -> Result<i64> {
        if self.job.is_some() {
            return Err(ProjectError::Busy);
        }
        self.check_destination()?;
        if batch == 0 {
            return Err(Invalid("zero save batch"));
        }
        // Untrusted directory names cannot raise the allocation watermark.
        // Still skip *any* occupied destination, including dangling links.
        let mut id = self.metadata.revision;
        loop {
            id = id.checked_add(1).ok_or(Invalid("generation overflow"))?;
            match self.root.join(format!("{id}.pensieve")).symlink_metadata() {
                Ok(_) => continue,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
                Err(e) => return Err(e.into()),
            }
        }
        let tx = self.writer.transaction().map_err(sqlite)?;
        tx.execute("UPDATE project SET revision=?1 WHERE singleton=1", [id])
            .map_err(sqlite)?;
        tx.commit().map_err(sqlite)?;
        self.metadata.revision = id;
        let reader =
            Connection::open_with_flags(self.live_database(), OpenFlags::SQLITE_OPEN_READ_ONLY)
                .map_err(sqlite)?;
        // BEGIN alone is deferred. This read pins the WAL end mark before returning control.
        reader.execute_batch("BEGIN").map_err(sqlite)?;
        let row = reader
            .query_row(
                "SELECT revision,name FROM project WHERE singleton=1",
                [],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)),
            )
            .map_err(sqlite)?;
        if row != (id, self.metadata.name.clone()) {
            return Err(ProjectError::Changed);
        }
        let frozen = Frozen {
            lineage: self.lineage.clone(),
            checkpoint: self.checkpoint.clone(),
            directory: self.directory.try_clone()?,
            base: self.base.clone(),
            root: self.root.clone(),
            metadata: self.metadata.clone(),
            revision: self.revision,
            reader,
            document: self.document.clone(),
            workflow: self.workflow.clone(),
            assets: self.assets.clone(),
            runs: self
                .runs
                .iter()
                .map(|(k, (_, v))| (k.clone(), v.clone()))
                .collect(),
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let token = cancel.clone();
        let worker = thread::Builder::new()
            .name(format!("save-{id}"))
            .spawn(move || frozen.write(batch, observer, token))?;
        self.job = Some(Job {
            worker,
            cancel,
            assets: self.assets.len(),
        });
        Ok(id)
    }

    pub fn cancel(&self) {
        if let Some(job) = &self.job {
            job.cancel.store(true, Ordering::Release);
        }
    }

    pub fn is_finished(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.worker.is_finished())
    }

    pub fn finish(&mut self) -> Result<Generation> {
        let job = self.job.take().ok_or(Invalid("no save in flight"))?;
        let (generation, base) = job
            .worker
            .join()
            .map_err(|_| Invalid("save worker panicked"))??;
        // Only the frozen prefix is acknowledged. A later edit can change the
        // same block or replace the same run while the disk writer is paused.
        self.lineage = None;
        self.checkpoint = None;
        self.assets.drain(..job.assets);
        self.runs
            .retain(|_, (revision, _)| *revision > generation.revision);
        self.saved = Some(generation.revision);
        self.base = Arc::new(base);
        self.pending = Some(generation.clone());
        Ok(generation)
    }
}

impl Drop for SaveSession {
    fn drop(&mut self) {
        self.cancel();
        if let Some(job) = self.job.take() {
            let _ = job.worker.join();
        }
    }
}
