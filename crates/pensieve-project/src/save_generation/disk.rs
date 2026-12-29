use super::*;
use crate::{Workspace, records, storage};
use rusqlite::OptionalExtension;
use std::{collections::BTreeSet, fs::File};

const FILES: &str =
    "CREATE TABLE generation_files(path TEXT PRIMARY KEY NOT NULL, sha256 BLOB NOT NULL)";

pub(super) fn sealed(db: &Connection) -> Result<bool> {
    let schema: Option<String> = db
        .query_row(
            "SELECT sql FROM sqlite_master WHERE name='generation_files' COLLATE NOCASE",
            [],
            |r| r.get(0),
        )
        .optional()
        .map_err(sqlite)?;
    match schema.as_deref() {
        None => Ok(false),
        Some(FILES) => Ok(true),
        _ => Err(Invalid("generation index schema")),
    }
}

impl Project {
    // A completed generation can be the source of a new session but cannot
    // be modified through the older per-record publication APIs.
    pub(crate) fn require_writable(&self) -> Result<()> {
        self.revalidate()?;
        if self.reader.is_some() || self.entry.is_some() || self.retained_legacy() {
            return Err(Invalid("read-only project"));
        }
        if sealed(&index::standalone(&self.root, "project.db")?)? {
            return Err(Invalid("sealed generation"));
        }
        Ok(())
    }
}

pub(super) fn prepare_live(db: &Connection) -> Result<()> {
    if sealed(db)? {
        db.execute("DROP TABLE generation_files", [])
            .map_err(sqlite)?;
    }
    db.execute_batch(
        "PRAGMA journal_mode=WAL;
        PRAGMA wal_autocheckpoint=0;
        DROP TABLE IF EXISTS scene_snapshot;",
    )
    .map_err(sqlite)
}

type Inventory = BTreeMap<String, [u8; 32]>;

fn inventory(root: &Path) -> Result<Inventory> {
    let mut files = Inventory::new();
    let mut pending = vec![root.to_owned()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let kind = entry.file_type()?;
            if kind.is_dir() {
                pending.push(path);
                continue;
            }
            if !kind.is_file() {
                return Err(Invalid("unsafe generation entry"));
            }
            let name = path
                .strip_prefix(root)
                .unwrap()
                .to_str()
                .ok_or(Invalid("generation file name"))?;
            // #171 only shares immutable Gaussian payloads. In particular,
            // SQLite and manifests must never alias a writable external file.
            #[cfg(unix)]
            if !(name.starts_with("assets/gaussian-") && name.ends_with(".bin"))
                && std::os::unix::fs::MetadataExt::nlink(&entry.metadata()?) != 1
            {
                return Err(Invalid("shared generation record"));
            }
            if name != "project.db" && name != "project.db-journal" {
                files.insert(name.to_owned(), records::hash_file(&path)?);
            }
        }
    }
    Ok(files)
}

fn index_files(root: &Path, tx: &Connection) -> Result<()> {
    tx.execute(FILES, []).map_err(sqlite)?;
    let mut insert = tx
        .prepare("INSERT INTO generation_files VALUES(?1,?2)")
        .map_err(sqlite)?;
    for (name, hash) in inventory(root)? {
        insert
            .execute(rusqlite::params![name, hash])
            .map_err(sqlite)?;
    }
    Ok(())
}

fn indexed(db: &Connection) -> Result<Inventory> {
    let files = db
        .prepare("SELECT path,sha256 FROM generation_files")
        .map_err(sqlite)?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .map_err(sqlite)?
        .collect::<rusqlite::Result<Inventory>>()
        .map_err(sqlite)?;
    Ok(files)
}

pub(super) fn diagnose(root: &Path, digest: [u8; 32]) -> Result<()> {
    let db = integrity(root, "project.db")
        .map_err(|e| std::io::Error::other(format!("project.db: {e}")))?;
    if records::hash_file(&root.join("project.db"))? != digest {
        return Err(Invalid("project.db digest"));
    }
    let actual = inventory(root)?;
    for (name, expected) in indexed(&db)? {
        if actual.get(&name) != Some(&expected) {
            let problem = if actual.contains_key(&name) {
                "digest"
            } else {
                "missing"
            };
            return Err(std::io::Error::other(format!("{name}: {problem}")).into());
        }
    }
    Ok(())
}

// Also used for stale-choice detection, where project.db may be absent.
// Include directory names: even an empty extension directory is user data.
pub(super) fn tree_digest(root: &Path) -> Result<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let mut files = inventory(root)?;
    for name in ["project.db", "project.db-journal"] {
        let path = root.join(name);
        if path.try_exists()? {
            files.insert(name.to_owned(), records::hash_file(&path)?);
        }
    }
    let mut dirs = BTreeSet::new();
    let mut todo = vec![root.to_owned()];
    while let Some(dir) = todo.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                let path = entry.path();
                dirs.insert(path.strip_prefix(root).unwrap().to_owned());
                todo.push(path);
            }
        }
    }
    Ok(
        Sha256::digest(serde_json::to_vec(&(dirs, files)).map_err(|_| Invalid("tree inventory"))?)
            .into(),
    )
}

pub(super) fn check_flat(p: &Project) -> Result<()> {
    integrity(&p.root, "project.db")?;
    for id in p.run_ids()? {
        integrity(&p.record(records::RUNS, &id)?, "metrics.db")?;
    }
    Catalog::pin(p)?;
    for v in p.gaussian_versions()? {
        p.gaussian_asset(v)?;
    }
    Ok(())
}

fn integrity(root: &Path, name: &str) -> Result<Connection> {
    let db = index::standalone(root, name)?;
    let result: String = db
        .query_row("PRAGMA integrity_check", [], |r| r.get(0))
        .map_err(sqlite)?;
    if result != "ok" {
        return Err(Invalid("generation integrity"));
    }
    Ok(db)
}

/// Use the receipt's digest, even when verifying an isolated copy at a different path.
/// All database connections in this path are read-only.
pub fn verify(path: impl AsRef<Path>, database_sha256: [u8; 32]) -> Result<Workspace> {
    let (project, workspace) = Project::open_workspace_read_only(path)?;
    check(&project, database_sha256)?;
    workspace.ok_or(Invalid("missing generation scene"))
}

pub(super) fn check(project: &Project, expected: [u8; 32]) -> Result<Catalog> {
    let root = &project.root;
    if records::hash_file(&root.join("project.db"))? != expected {
        return Err(Invalid("generation database digest"));
    }
    let db = integrity(root, "project.db")?;
    if !sealed(&db)? {
        return Err(Invalid("missing generation index"));
    }
    let files = indexed(&db)?;
    if files != inventory(root)? {
        return Err(Invalid("generation file inventory"));
    }

    for id in project.run_ids()? {
        integrity(&project.record(records::RUNS, &id)?, "metrics.db")?;
    }
    let mut blocks = BTreeSet::new();
    for v in project.gaussian_versions()? {
        for chunk in project.gaussian_asset(v)?.index.chunks {
            blocks.insert(format!(
                "assets/{}/{}",
                gaussian::name(chunk.owner),
                chunk.file
            ));
        }
    }
    let actual = files
        .into_keys()
        .filter(|s| s.starts_with("assets/") && s.ends_with(".bin"))
        .collect();
    if blocks != actual {
        return Err(Invalid("generation block closure"));
    }
    Catalog::pin(project)
}

// Resolve the source exactly once under its writer lock. Later I/O can only
// consume files in this inventory. #169 already seals block bytes in each manifest.
pub(super) struct Catalog {
    root: PathBuf,
    pub(super) assets: BTreeMap<PointVersion, AssetIndex>,
    records: Inventory,
}
impl Catalog {
    pub(super) fn pin(p: &Project) -> Result<Self> {
        let mut records = Inventory::new();
        let mut remember = |dir: &str, names: &[&str]| -> Result<()> {
            for name in names {
                let key = format!("{dir}/{name}");
                records.insert(key.clone(), records::hash_file(&p.root.join(key))?);
            }
            Ok(())
        };
        for id in p.dataset_ids()? {
            p.dataset(&id)?;
            remember(
                &format!("datasets/{id}"),
                &["dataset.json", "cameras.bin", "images.bin", "points3D.bin"],
            )?;
        }
        for id in p.run_ids()? {
            p.run(&id)?;
            remember(
                &format!("training/runs/{id}"),
                &["config.json", "metrics.db"],
            )?;
        }
        let mut assets = BTreeMap::new();
        for v in p.gaussian_versions()? {
            assets.insert(v, gaussian::manifest(&p.root, v)?);
            remember(
                &format!("assets/{}", gaussian::name(v)),
                &["manifest.json", "manifest.sha256"],
            )?;
        }
        crate::checkpoint::pin(p, &mut records)?;
        lineage::pin(p, &mut records)?;
        Ok(Self {
            root: p.root.to_owned(),
            assets,
            records,
        })
    }
}

struct Batches<F> {
    batch: usize,
    progress: Progress,
    observer: F,
    cancel: Arc<AtomicBool>,
}

impl<F: FnMut(Progress) -> bool> Batches<F> {
    fn poll(&self) -> Result<()> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(Invalid("save cancelled"));
        }
        Ok(())
    }

    fn report(&mut self) -> Result<()> {
        if !(self.observer)(self.progress) {
            return Err(Invalid("save cancelled"));
        }
        self.poll()
    }

    fn advance(&mut self) -> Result<()> {
        self.progress.completed_units += 1;
        if self.progress.completed_units.is_multiple_of(self.batch) {
            self.report()?;
        }
        self.poll()
    }

    // Only #169 payloads are shared. No subsequent writer opens one for mutation.
    fn copy_catalog(&mut self, base: &Catalog, root: &Path) -> Result<()> {
        for dir in ["assets", "training", "datasets", "scenes", "history"] {
            fs::create_dir(root.join(dir))?;
        }
        let mut dirs = BTreeSet::new();
        for (name, expected) in &base.records {
            self.poll()?;
            let from = base.root.join(name);
            let to = root.join(name);
            let dir = to.parent().unwrap();
            if dirs.insert(dir.to_owned()) {
                fs::create_dir_all(dir)?;
            }
            if !from.symlink_metadata()?.is_file() {
                return Err(Invalid("unsafe record"));
            }
            let mut output = File::create_new(&to)?;
            std::io::copy(&mut File::open(from)?, &mut output)?;
            if records::hash_file(&to)? != *expected {
                return Err(ProjectError::Changed);
            }
            output.sync_all()?;
            self.advance()?;
        }
        for (v, index) in &base.assets {
            let dir = Path::new("assets").join(gaussian::name(*v));
            for i in &index.dirty_chunks {
                self.poll()?;
                let name = dir.join(&index.chunks[*i].file);
                fs::hard_link(base.root.join(&name), root.join(name))?;
                self.progress.linked_blocks += 1;
                self.advance()?;
            }
        }
        for dir in dirs {
            File::open(dir)?.sync_all()?;
        }
        for dir in ["assets", "training/runs", "training", "datasets"] {
            let dir = root.join(dir);
            if dir.try_exists()? {
                File::open(dir)?.sync_all()?;
            }
        }
        Ok(())
    }
}

impl Frozen {
    pub(super) fn write(
        self,
        batch: usize,
        observer: impl FnMut(Progress) -> bool,
        cancel: Arc<AtomicBool>,
    ) -> Result<(Generation, Catalog)> {
        let id = self.metadata.revision;
        let mut batches = Batches {
            batch,
            observer,
            cancel,
            progress: Progress {
                generation: id,
                ..Default::default()
            },
        };
        batches.poll()?;
        storage::verify_lock(&self.root, &self.directory)?;
        let stage = publication::stage(&self.root, ".writing-", &self.metadata.project_id)?;
        let staging = publication::directory(stage.path(), &self.root)?;
        let path = stage.path().join("snapshot.pensieve");
        let root = storage::destination(&path)?;
        fs::create_dir(&path)?;
        let lock = storage::lock(&root)?;
        batches.copy_catalog(&self.base, &root)?;
        // No fresh source connection here. A later commit may already be in the WAL.
        let scratch = stage.path().join("backup.db");
        File::create_new(&scratch)?;
        self.reader
            .backup(DatabaseName::Main, &scratch, None)
            .map_err(sqlite)?;
        drop(self.reader);
        let conn = Connection::open(&scratch).map_err(sqlite)?;
        let mode: String = conn
            .query_row("PRAGMA journal_mode=DELETE", [], |r| r.get(0))
            .map_err(sqlite)?;
        if mode != "delete" {
            return Err(Invalid("backup journal mode"));
        }
        conn.close().map_err(|(_, e)| sqlite(e))?;
        // Some VFS implementations retain empty sidecars after the mode
        // change. Only the closed rollback-mode output enters the generation.
        let db = root.join("project.db");
        fs::rename(scratch, &db)?;
        records::write_json(&root.join("project.json"), &self.metadata)?;
        batches.advance()?;
        let mut project = Project {
            root,
            lock,
            metadata: self.metadata,
            reader: None,
            entry: None,
        };
        project.revalidate()?;
        for asset in self.assets {
            let index = &asset.index;
            let written = project.write_asset(
                &asset.points,
                index.lineage.clone(),
                index.chunk_size,
                |bytes| {
                    batches.progress.new_blocks += 1;
                    batches.progress.new_block_bytes += bytes;
                    batches.advance()
                },
            )?;
            if written != **index {
                return Err(ProjectError::Changed);
            }
            batches.advance()?;
        }
        let mut runs = self.runs;
        while !runs.is_empty() {
            let id = runs
                .iter()
                .find(|(_, run)| {
                    run.config
                        .parent_run
                        .as_ref()
                        .is_none_or(|parent| !runs.contains_key(parent))
                })
                .map(|(key, _)| key.clone())
                .ok_or(Invalid("cyclic run lineage"))?;
            let run = runs.remove(&id).unwrap();
            project.save_run(&run)?;
            batches.advance()?;
        }
        project.revalidate()?;
        #[cfg(unix)]
        if std::os::unix::fs::MetadataExt::nlink(&db.symlink_metadata()?) != 1 {
            return Err(Invalid("shared working database"));
        }
        if let Some(store) = self.lineage {
            let dest = path.join("training/lineage");
            fs::create_dir(&dest)?;
            storage::copy_tree(store.path(), &dest)?;
            batches.advance()?;
        }
        if let Some(checkpoint) = self.checkpoint {
            checkpoint.write(&project, || batches.advance())?;
        }
        project.stage_scene(&path, &self.document, &self.workflow, |tx| {
            index_files(&path, tx)
        })?;
        let database_sha256 = records::hash_file(&db)?;
        let mut base = check(&project, database_sha256)?;
        project.lock.sync_all()?;
        // The final scene/history/index transaction is one indivisible unit.
        batches.progress.completed_units += 1;
        batches.report()?;
        let dest = self.root.join(format!("{id}.pensieve"));
        storage::verify_lock(&self.root, &self.directory)?;
        storage::verify_lock(stage.path(), &staging)?;
        project.revalidate()?;
        storage::publish(&path, &dest, false)?;
        base.root = dest.clone();
        Ok((
            Generation {
                path: dest,
                database_sha256,
                progress: batches.progress,
                revision: self.revision,
            },
            base,
        ))
    }
}
