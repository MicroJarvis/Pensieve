//! Plan under the anchor lock. Never unlink from a sealed generation. Readers
//! take a shared manifest lock before using a generation, including flat copies.
use super::*;
use crate::gaussian;
use recovery::{CONFIRMED, identity, regular};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Collection {
    pub generations: usize,
    pub stages: usize,
    pub pointers: usize,
    pub loose_blocks: usize,
    pub retained_blocks: usize,
    pub protected_versions: usize,
}

pub(super) fn stage_seal(path: &Path, id: &str) -> Result<[u8; 32]> {
    let owner = (
        id,
        path.file_name().unwrap().to_str(),
        identity(&path.symlink_metadata()?),
        identity(&path.parent().unwrap().symlink_metadata()?),
    );
    Ok(Sha256::digest(serde_json::to_vec(&owner).map_err(|_| Invalid("stage identity"))?).into())
}

fn name(path: &Path) -> Result<&str> {
    path.file_name()
        .and_then(|s| s.to_str())
        .ok_or(Invalid("unsafe collection name"))
}

fn children(root: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = fs::read_dir(root)?
        .map(|e| e.map(|v| v.path()))
        .collect::<io::Result<Vec<_>>>()?;
    paths.sort();
    Ok(paths)
}

pub(super) fn interrupted(root: &Path, dir: &Path, id: &str) -> Result<Vec<PathBuf>> {
    let mut found = vec![];
    for path in children(dir)? {
        let key = name(&path)?;
        if key.starts_with(".writing-") || key.starts_with(".live-") {
            directory(&path, root)?;
            let marker = path.join(".owner");
            regular(&marker)?.ok_or(Invalid("unowned stage"))?;
            if records::file_bytes(&marker)? != stage_seal(&path, id)? {
                return Err(Invalid("foreign stage"));
            }
            found.push(path);
        }
    }
    for path in children(root)? {
        let key = name(&path)?;
        if key.starts_with(".pointer-") {
            let m = regular(&path)?.ok_or(ProjectError::Changed)?;
            if key != recovery::pending_name(&m, id) {
                return Err(Invalid("unowned temporary pointer"));
            }
            found.push(path);
        }
    }
    Ok(found)
}

#[derive(PartialEq, Eq)]
struct Item {
    identity: (u64, u64),
    links: u64,
    digest: Option<[u8; 32]>,
}

type Tree = BTreeMap<PathBuf, Item>;

fn inspect(root: &Path, dir: &Path, volume: &File) -> Result<Tree> {
    let mut result = Tree::new();
    let mut aliases = BTreeMap::new();
    let mut todo = vec![root.to_owned(), dir.to_owned()];
    while let Some(path) = todo.pop() {
        let m = path.symlink_metadata()?;
        if !m.is_dir() && !m.is_file() {
            return Err(Invalid("unsafe collection object"));
        }
        if m.permissions().readonly() {
            return Err(io::Error::from(io::ErrorKind::PermissionDenied).into());
        }
        let file = File::open(&path)?;
        same_volume(volume, &file)?;
        let key = identity(&m);
        if key != identity(&file.metadata()?) {
            return Err(ProjectError::Changed);
        }
        let mut item = Item {
            identity: key,
            links: 1,
            digest: None,
        };
        if m.is_dir() {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            rustix::fs::access(&path, rustix::fs::Access::WRITE_OK).map_err(io::Error::from)?;
            todo.extend(children(&path)?);
        } else {
            #[cfg(unix)]
            {
                item.links = std::os::unix::fs::MetadataExt::nlink(&m);
            }
            if item.links > 1 {
                let parent = path.parent().unwrap();
                if !name(parent)?.starts_with("gaussian-")
                    || !parent.parent().unwrap().ends_with("assets")
                    || block_number(name(&path)?).is_none()
                {
                    return Err(Invalid("unsafe hardlink"));
                }
                let suffix = path.strip_prefix(parent.parent().unwrap()).unwrap();
                let entry = aliases
                    .entry(key)
                    .or_insert((suffix.to_owned(), item.links, 0));
                if suffix != entry.0 {
                    return Err(Invalid("cross-block alias"));
                }
                entry.2 += 1;
            }
            item.digest = Some(records::hash_file(&path)?);
        }
        result.insert(path, item);
    }
    if aliases.values().any(|(_, links, count)| links != count) {
        return Err(Invalid("external block link"));
    }
    Ok(result)
}

fn block_number(n: &str) -> Option<usize> {
    let i = n.strip_suffix(".bin")?.parse::<usize>().ok()?;
    (format!("{i}.bin") == n).then_some(i)
}

fn check_stage(path: &Path, tree: &Tree) -> Result<()> {
    let live = name(path)?.starts_with(".live-");
    for (file, item) in tree
        .iter()
        .filter(|(p, _)| p.starts_with(path) && *p != path)
    {
        let relative = file.strip_prefix(path).unwrap();
        let leaf = name(file)?;
        let parts = relative.components().count();
        if let Ok(tail) = relative.strip_prefix("snapshot.pensieve/training/lineage") {
            if live || !crate::save_generation::lineage::valid(tail, item.digest.is_some()) {
                return Err(Invalid("unknown lineage stage contents"));
            }
            continue;
        }
        if let Some(valid) = crate::checkpoint::stage_entry(relative, item.digest.is_some()) {
            if live || !valid {
                return Err(Invalid("unknown checkpoint stage contents"));
            }
            continue;
        }
        let valid = if parts == 1 {
            match leaf {
                ".owner" => item.digest.is_some(),
                "project.db" | "project.db-wal" | "project.db-shm" | "project.db-journal" => {
                    live && item.digest.is_some()
                }
                "backup.db" | "backup.db-wal" | "backup.db-shm" | "backup.db-journal" => {
                    !live && item.digest.is_some()
                }
                "snapshot.pensieve" => !live && item.digest.is_none(),
                _ => !live && leaf.starts_with(".pensieve-stage-") && item.digest.is_none(),
            }
        } else if item.digest.is_some() {
            matches!(
                leaf,
                "project.db"
                    | "project.db-journal"
                    | "project.json"
                    | "main.json"
                    | "commands.json"
                    | "manifest.json"
                    | "manifest.sha256"
                    | "dataset.json"
                    | "cameras.bin"
                    | "images.bin"
                    | "points3D.bin"
                    | "config.json"
                    | "metrics.db"
                    | "metrics.db-journal"
            ) || block_number(leaf).is_some()
        } else {
            parts <= 4
                && (matches!(
                    leaf,
                    "assets" | "training" | "runs" | "datasets" | "scenes" | "history"
                ) || (matches!(
                    file.parent()
                        .and_then(Path::file_name)
                        .and_then(|s| s.to_str()),
                    Some("assets" | "runs" | "datasets")
                ) && records::check_id(leaf).is_ok())
                    || file.parent().is_some_and(|p| {
                        name(p).is_ok_and(|s| s.starts_with(".pensieve-stage-"))
                            && records::check_id(leaf).is_ok()
                    }))
        };
        if !valid {
            return Err(Invalid("unknown stage contents"));
        }
    }
    Ok(())
}

#[derive(Default)]
struct Roots {
    blocks: BTreeSet<PathBuf>,
    versions: BTreeSet<pensieve_scene::PointVersion>,
    manifests: BTreeMap<String, crate::AssetIndex>,
    count: usize,
}

impl Roots {
    fn mark(&mut self, p: &Project, ws: Option<&Workspace>) -> Result<()> {
        // mount() walks all tips, both sides of the cursor, merge sources,
        // retrain baselines and their transitive lineage. Inventory is also
        // a root: a sealed library version can be absent from every scene.
        if let Some(ws) = ws {
            self.versions.extend(&ws.protected);
        }
        self.versions
            .extend(crate::checkpoint::initial_versions(p)?);
        let mut paths = BTreeSet::new();
        for v in p.gaussian_versions()? {
            let index = gaussian::manifest(&p.root, v)?;
            for c in &index.chunks {
                paths.insert(PathBuf::from(gaussian::name(c.owner)).join(&c.file));
            }
            self.manifests.insert(gaussian::name(v), index);
        }
        self.count += paths.len();
        self.blocks.extend(paths);
        Ok(())
    }

    // The pre-publication flat assets can outlive the switch. Never remove
    // an indexed block, even one not used by current or previous scenes.
    fn loose(&self, root: &Path, tree: &Tree) -> Result<Vec<PathBuf>> {
        let mut loose = vec![];
        let assets = root.join("assets");
        if !tree.contains_key(&assets) {
            return Ok(loose);
        }
        for dir in children(&assets)? {
            let Some(index) = self.manifests.get(name(&dir)?) else {
                continue;
            };
            if gaussian::manifest(root, index.version)? != *index {
                return Err(Invalid("flat asset differs"));
            }
            for path in children(&dir)? {
                let leaf = name(&path)?;
                if matches!(leaf, "manifest.json" | "manifest.sha256") {
                    continue;
                }
                let n = block_number(leaf).ok_or(Invalid("unknown flat asset file"))?;
                if n < index.chunks.len()
                    || self.blocks.contains(path.strip_prefix(&assets).unwrap())
                {
                    continue;
                }
                if tree
                    .get(&path)
                    .is_none_or(|i| i.links != 1 || i.digest.is_none())
                {
                    return Err(Invalid("shared orphan"));
                }
                gaussian::validate_loose(&path, index, n)?;
                loose.push(path);
            }
        }
        Ok(loose)
    }
}

fn tomb(path: &Path, key: (u64, u64), id: &str) -> PathBuf {
    path.with_file_name(format!(
        ".purge-{:x}",
        Sha256::digest(format!("{key:?}:{id}"))
    ))
}

// Remove only names approved in the locked inventory. An unexpected new
// child prevents rmdir; it is never picked up by a recursive delete.
fn purge(plan: &Tree, from: &Path, detached: &Path) -> Result<()> {
    for (original, item) in plan.iter().rev().filter(|(p, _)| p.starts_with(from)) {
        let path = if original == from {
            detached.to_owned()
        } else {
            detached.join(original.strip_prefix(from).unwrap())
        };
        let meta = path.symlink_metadata()?;
        if identity(&meta) != item.identity {
            return Err(ProjectError::Changed);
        }
        if let Some(digest) = item.digest {
            if !meta.is_file() || records::hash_file(&path)? != digest {
                return Err(ProjectError::Changed);
            }
            fs::remove_file(path)?;
        } else {
            fs::remove_dir(path)?;
        }
    }
    Ok(())
}

impl Project {
    /// Acquire the same exclusive writer lease as a normal editing session.
    pub fn collect_garbage(path: impl AsRef<Path>) -> Result<Collection> {
        let path = path.as_ref();
        if path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(Invalid("collection path traversal"));
        }
        let project = Project::open(path)?;
        let entry = project
            .entry
            .as_ref()
            .ok_or(Invalid("collection requires a publication"))?;
        let p = &entry.pointer;
        let root = &*entry.anchor;
        let dir = root.with_extension("pensieve.generations");
        let held = directory(&dir, root)?;
        if entry.previous_error.is_some() {
            return Err(Invalid("damaged predecessor"));
        }
        let prior = p
            .previous
            .as_ref()
            .ok_or(Invalid("collection requires a retained predecessor"))?;
        if root.canonicalize()? != root || dir.canonicalize()? != dir {
            return Err(Invalid("aliased collection path"));
        }
        let tree = inspect(root, &dir, &entry.lock)?;
        if p.recovery.is_some()
            && records::file_bytes(&root.join(CONFIRMED))? != recovery::evidence(p)?
        {
            return Err(Invalid("unconfirmed publication"));
        }
        let mut roots = Roots::default();
        let mut keep = BTreeSet::new();
        for target in [&p.as_target(), prior] {
            let (selected, ws) = recovery::resolve(&dir, p, target, true)?;
            keep.insert(selected.root.to_owned());
            roots.mark(&selected, ws.as_ref())?;
        }
        let mut result = Collection {
            retained_blocks: roots.count,
            protected_versions: roots.versions.len(),
            ..Default::default()
        };
        let mut files = roots.loose(root, &tree)?;
        result.loose_blocks = files.len();
        let mut dirs = vec![];
        for path in interrupted(root, &dir, &p.project_id)? {
            if path.starts_with(root) {
                files.push(path);
                result.pointers += 1;
            } else {
                check_stage(&path, &tree)?;
                dirs.push(path);
                result.stages += 1;
            }
        }
        for path in children(&dir)? {
            if keep.contains(&path) || dirs.contains(&path) {
                continue;
            }
            let key = name(&path)?;
            let item = tree.get(&path).ok_or(ProjectError::Changed)?;
            if item.digest.is_some() {
                return Err(Invalid("unknown generation file"));
            }
            if path == tomb(&path, item.identity, &p.project_id) {
                dirs.push(path);
                continue;
            }
            if legacy_name(key) {
                if p.recovery
                    .as_ref()
                    .and_then(|r| r.legacy.as_ref())
                    .is_none_or(|(s, _)| s != key)
                {
                    return Err(Invalid("unowned legacy directory"));
                }
                recovery::resolve(&dir, p, &Previous::Legacy(key.into()), true)?;
            } else {
                let n = key
                    .strip_suffix(".pensieve")
                    .and_then(|s| s.parse::<i64>().ok())
                    .filter(|n| *n > 0 && format!("{n}.pensieve") == key)
                    .ok_or(Invalid("invalid generation name"))?;
                let known = p
                    .recovery
                    .as_ref()
                    .and_then(|r| r.retired.iter().find(|t| t.generation == n));
                if let Some(t) = known {
                    snapshot(&dir, t, &p.project_id, true)?;
                } else {
                    // An independent freeze, including a #172 orphan, has no
                    // retirement proof. Validate and leave it alone.
                    let t = Target {
                        generation: n,
                        database_sha256: records::hash_file(&path.join("project.db"))?,
                    };
                    snapshot(&dir, &t, &p.project_id, true)?;
                    continue;
                }
            }
            dirs.push(path);
            result.generations += 1;
        }
        let mut guards = vec![];
        for path in &dirs {
            let guard = storage::lock(path)?;
            guard.sync_all()?;
            guards.push(guard);
        }
        // #172 readers already pin the manifest, independently of writer
        // leases. Hold both locks until all approved removals are complete.
        for path in &dirs {
            let manifest = path.join(MANIFEST);
            if tree.contains_key(&manifest) {
                let guard = File::open(manifest)?;
                guard.try_lock().map_err(lock_error)?;
                guards.push(guard);
            }
        }
        for path in &files {
            let guard = File::open(path)?;
            guard.try_lock().map_err(lock_error)?;
            guards.push(guard);
        }
        entry.lock.sync_all()?;
        held.sync_all()?;
        project.verify_entry()?;
        storage::verify_lock(&dir, &held)?;
        if inspect(root, &dir, &entry.lock)? != tree {
            return Err(ProjectError::Changed);
        }
        for (path, guard) in dirs.iter().zip(&guards) {
            storage::verify_lock(path, guard)?;
            let detached = tomb(path, identity(&guard.metadata()?), &p.project_id);
            if *path != detached {
                storage::publish(path, &detached, false)?;
                held.sync_all()?;
            }
            storage::verify_lock(&detached, guard)?;
            purge(&tree, path, &detached)?;
            held.sync_all()?;
        }
        for path in files {
            if identity(&path.symlink_metadata()?) != tree[&path].identity {
                return Err(ProjectError::Changed);
            }
            fs::remove_file(&path)?;
            File::open(path.parent().unwrap())?.sync_all()?;
        }
        Ok(result)
    }
}
