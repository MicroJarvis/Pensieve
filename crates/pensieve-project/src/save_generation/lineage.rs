//! The #162 store is constructed privately. Once published it is read only,
//! copied by the normal catalog writer and covered by generation_files.
use super::*;
use crate::records;

pub(crate) fn valid(path: &Path, file: bool) -> bool {
    let mut parts = path.iter().map(|p| p.to_str().unwrap_or_default());
    let Some(run) = parts.next() else {
        return !file;
    };
    let number = |s: &str| s.parse::<u64>().is_ok_and(|n| n > 0 && n.to_string() == s);
    if !run.strip_prefix("run-").is_some_and(number) {
        return false;
    }
    match (parts.next(), parts.next(), parts.next()) {
        (None, None, None) | (Some("bake"), None, None) => !file,
        (Some("bake"), Some("gaussians.f32" | "provenance.json"), None)
        | (Some("run.json" | "run.sha256" | "asset.f32" | "baseline.json"), None, None) => file,
        (Some(name), None, None) => {
            file && name
                .strip_prefix("step-")
                .and_then(|s| s.strip_suffix(".bin"))
                .is_some_and(number)
        }
        _ => false,
    }
}

pub(super) fn pin(project: &Project, files: &mut BTreeMap<String, [u8; 32]>) -> Result<()> {
    let root = project.root.join("training/lineage");
    if !root.try_exists()? {
        return Ok(());
    }
    let mut pending = vec![root.clone()];
    while let Some(path) = pending.pop() {
        let meta = path.symlink_metadata()?;
        if !valid(path.strip_prefix(&root).unwrap(), meta.is_file()) {
            return Err(Invalid("unexpected lineage entry"));
        }
        if meta.is_dir() {
            for item in fs::read_dir(path)? {
                pending.push(item?.path());
            }
        } else {
            let name = path
                .strip_prefix(&*project.root)
                .unwrap()
                .to_str()
                .ok_or(Invalid("lineage path"))?;
            files.insert(name.into(), records::hash_file(&path)?);
        }
    }
    Ok(())
}
impl Project {
    /// For verified RunStore reads only. Keep this project pinned throughout.
    pub fn lineage_directory(&self) -> Result<PathBuf> {
        self.revalidate()?;
        let root = self.root.join("training/lineage");
        if self.entry.is_none() || !root.symlink_metadata()?.is_dir() {
            return Err(Invalid("missing sealed lineage"));
        }
        Ok(root)
    }
}
impl SaveSession {
    /// Publish a new branch with its private store in the same generation.
    pub fn queue_lineage(&mut self, store: tempfile::TempDir) -> Result<()> {
        if self.lineage.is_some() || self.job.is_some() || self.workflow.retrain.is_none() {
            return Err(Invalid("unexpected branch"));
        }
        self.lineage = Some(Arc::new(store));
        self.revision += 1;
        Ok(())
    }
}
