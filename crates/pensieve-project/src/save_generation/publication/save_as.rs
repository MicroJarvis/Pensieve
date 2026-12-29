//! Publish a self-contained folder in one no-replace rename. Only copy the
//! chosen generation, never live WALs, abandoned stages or retired versions.
use super::*;
use std::path::PathBuf;

impl Project {
    /// The project ID is part of checkpoint identity. Keep it, but give the
    /// copy its own anchor, generation namespace, media and physical blocks.
    pub fn save_as(&self, destination: &Path) -> Result<PathBuf> {
        self.verify_entry()?;
        let entry = self
            .entry
            .as_ref()
            .ok_or(Invalid("save a generation first"))?;
        if self.reader.is_some() || entry.pointer.current.generation == 0 {
            return Err(Invalid("expected a writable published generation"));
        }
        let dest = storage::container(destination)?;
        if dest.starts_with(entry.anchor.with_extension("pensieve.generations"))
            || dest
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("pensieve"))
        {
            return Err(ProjectError::Overlap);
        }
        let stage = tempfile::Builder::new()
            .prefix(".save-as-")
            .tempdir_in(dest.parent().unwrap())?;
        let anchor = stage.path().join("project.pensieve");
        let dir = anchor.with_extension("pensieve.generations");
        fs::create_dir(&anchor)?;
        fs::create_dir(&dir)?;
        let mut target = entry.pointer.current.clone();
        let generation = dir.join(format!("{}.pensieve", target.generation));
        fs::create_dir(&generation)?;
        storage::copy_tree(&self.root, &generation)?;
        let project_id = &self.metadata.project_id;
        snapshot(&dir, &target, project_id, true)?;
        let db = generation.join("project.db");
        let mut conn = rusqlite::Connection::open(&db).map_err(index::sqlite)?;
        let tx = conn.transaction().map_err(index::sqlite)?;
        if tx
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE type='trigger'",
                [],
                |r| r.get::<_, i64>(0),
            )
            .map_err(index::sqlite)?
            != 0
        {
            return Err(Invalid("unexpected generation trigger"));
        }
        for id in self.dataset_ids()? {
            let data = self.dataset(&id)?;
            data.reconstruction()?;
            let mut dataset = data.index().clone();
            let media = stage.path().join("media").join(&id);
            for r in &dataset.references {
                for f in std::iter::once(&r.image).chain(&r.mask) {
                    let to = media.join(&f.relative);
                    fs::create_dir_all(to.parent().unwrap())?;
                    let from = dataset.root.join(&f.relative).canonicalize()?;
                    if !from.starts_with(&dataset.root) {
                        return Err(Invalid("media outside dataset root"));
                    }
                    io::copy(&mut File::open(from)?, &mut File::create_new(&to)?)?;
                    if records::hash_file(&to)? != f.sha256 {
                        return Err(ProjectError::Changed);
                    }
                }
            }
            dataset.root = dest.join("media").join(&id);
            let key = format!("datasets/{id}/dataset.json");
            let path = generation.join(&key);
            fs::remove_file(&path)?;
            records::write_json(&path, &dataset)?;
            if tx
                .execute(
                    "UPDATE generation_files SET sha256=?1 WHERE path=?2",
                    rusqlite::params![records::hash_file(&path)?, key],
                )
                .map_err(index::sqlite)?
                != 1
            {
                return Err(ProjectError::Changed);
            }
        }
        tx.commit().map_err(index::sqlite)?;
        conn.close().map_err(|(_, e)| index::sqlite(e))?;
        target.database_sha256 = records::hash_file(&db)?;
        let mut pointer = Pointer {
            publication: 2,
            project_id: project_id.clone(),
            previous: None,
            recovery: Some(Lineage {
                high_water: target.generation,
                legacy: None,
                retired: vec![],
                current_save: entry.pointer.recovery.as_ref().and_then(|r| r.current_save),
                previous_save: None,
            }),
            current: target,
            checksum: [0; 32],
        };
        pointer.checksum = pointer.checksum()?;
        File::create_new(anchor.join(MANIFEST))?.write_all(&encode(&pointer)?)?;
        File::create_new(anchor.join(recovery::CONFIRMED))?
            .write_all(&recovery::evidence(&pointer)?)?;
        Project::open_read_only(&anchor)?;
        let volume = File::open(&anchor)?;
        preflight(&anchor, &volume, &File::open(&dir)?, &mut |_, _| Ok(()))?;
        sync_tree(stage.path(), &volume, &mut |_, _| Ok(()))?;
        self.verify_entry()?;
        dest.verify_ancestors()?;
        storage::publish(stage.path(), &dest, false)?;
        storage::sync_parent(&dest)?;
        Ok(dest.join("project.pensieve"))
    }
}

impl Project {
    /// Commit a completed pair of PLY/SOG files outside the project.
    pub fn publish_exports(&self, stage: tempfile::TempDir, path: &Path) -> Result<()> {
        let dest = storage::container(path)?;
        if dest.starts_with(self.anchor().with_extension("pensieve.generations")) {
            return Err(ProjectError::Overlap);
        }
        dest.verify_ancestors()?;
        storage::publish(stage.path(), &dest, false)?;
        storage::sync_parent(&dest)
    }
}
