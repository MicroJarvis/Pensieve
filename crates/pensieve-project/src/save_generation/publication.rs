//! One reader resolution and one writer commit point. Only the anchor is
//! mutable. All lookups after resolution are relative to the pinned tree.
use super::{Generation, SaveSession, disk};
use crate::{
    Project,
    ProjectError::{self, Invalid},
    Result, Workspace, index, records, storage,
};
use pensieve_application::save_generation::{Source, Stamp};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::Path,
};

// The extra boundaries exist only in the unit-test executable. No runtime
// environment switch, observer API change or production error path.
macro_rules! fault_point {
    ($step:expr, $path:expr) => {
        #[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
        fault_matrix::cut($step, $path)?;
    };
}

mod adapter;
mod collection;
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
#[path = "../../tests/fault_matrix/mod.rs"]
mod fault_matrix;
mod recovery;
pub use collection::Collection;
pub use recovery::{Diagnosis, Fallback, Startup};
const MANIFEST: &str = "project.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Target {
    generation: i64,
    database_sha256: [u8; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
enum Previous {
    Legacy(String),
    Snapshot(Target),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Pointer {
    publication: u8,
    project_id: String,
    current: Target,
    previous: Option<Previous>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recovery: Option<Lineage>,
    checksum: [u8; 32],
}

// Only former publication targets can become collection candidates. The
// original flat copy has no generation_files of its own, so bind its whole tree.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Lineage {
    high_water: i64,
    legacy: Option<(String, [u8; 32])>,
    retired: Vec<Target>,
    // Optional so existing v2 checksum inputs and canonical bytes stay identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    current_save: Option<Stamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    previous_save: Option<Stamp>,
}

fn legacy_name(name: &str) -> bool {
    name.strip_prefix("legacy-")
        .and_then(|s| s.strip_suffix(".pensieve"))
        .is_some_and(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_alphanumeric()))
}

impl Pointer {
    fn parse(bytes: &[u8]) -> Result<Self> {
        let p: Self = records::decode(bytes).map_err(|_| Invalid("invalid publication pointer"))?;
        let id = p.current.generation;
        let valid = match (p.publication, &p.recovery) {
            (1, None) => id > 0 && p.previous.is_some(),
            (2, Some(r)) => {
                (r.current_save.is_none() || id > 0)
                    && (r.previous_save.is_none()
                        || matches!(p.previous, Some(Previous::Snapshot(_))))
                    && r.high_water >= id
                    && r.high_water > 0
                    && r.legacy.as_ref().is_none_or(|(s, _)| legacy_name(s))
                    && (id > 0
                        || (id == 0
                            && p.previous.is_none()
                            && r.legacy
                                .as_ref()
                                .is_some_and(|(_, d)| *d == p.current.database_sha256)))
                    && r.retired
                        .iter()
                        .all(|t| t.generation > 0 && t.generation < id)
                    && r.retired
                        .windows(2)
                        .all(|w| w[0].generation < w[1].generation)
            }
            _ => false,
        };
        let prior = match &p.previous {
            Some(Previous::Snapshot(old)) => {
                old.generation > 0
                    && old.generation < id
                    && p.recovery.as_ref().is_none_or(|r| {
                        r.retired.iter().all(|t| {
                            t.generation < old.generation
                                || (r.previous_save.is_some_and(|s| s.source == Source::Manual)
                                    && t.generation > old.generation)
                        })
                    })
            }
            Some(Previous::Legacy(name)) => {
                legacy_name(name)
                    && p.recovery
                        .as_ref()
                        .is_none_or(|r| r.legacy.as_ref().is_some_and(|(n, _)| n == name))
            }
            None => true,
        };
        if !valid
            || !prior
            || p.project_id.trim().is_empty()
            || p.checksum()? != p.checksum
            || encode(&p)? != bytes
        {
            return Err(Invalid("invalid publication pointer"));
        }
        Ok(p)
    }

    fn as_target(&self) -> Previous {
        if self.current.generation == 0 {
            Previous::Legacy(
                self.recovery
                    .as_ref()
                    .unwrap()
                    .legacy
                    .as_ref()
                    .unwrap()
                    .0
                    .clone(),
            )
        } else {
            Previous::Snapshot(self.current.clone())
        }
    }

    fn checksum(&self) -> Result<[u8; 32]> {
        let fields = (
            self.publication,
            &self.project_id,
            &self.current,
            &self.previous,
        );
        let bytes = if let Some(extra) = &self.recovery {
            serde_json::to_vec(&(fields, extra))
        } else {
            serde_json::to_vec(&fields)
        }
        .map_err(|_| Invalid("publication encoding"))?;
        Ok(Sha256::digest(bytes).into())
    }
}

#[derive(Debug)]
pub(crate) struct Entry {
    anchor: storage::Root,
    lock: File,
    pointer: Pointer,
    previous_error: Option<ProjectError>,
}

fn encode(pointer: &Pointer) -> Result<Vec<u8>> {
    serde_json::to_vec(pointer).map_err(|_| Invalid("publication encoding"))
}

fn manifest(root: &Path, reader: bool) -> Result<(File, Vec<u8>)> {
    let path = root.join(MANIFEST);
    if !path.symlink_metadata()?.is_file() {
        return Err(Invalid("unsafe project manifest"));
    }
    let mut file = File::open(&path)?;
    if reader {
        file.try_lock_shared().map_err(lock_error)?;
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok((file, bytes))
}

fn lock_error(e: fs::TryLockError) -> ProjectError {
    match e {
        fs::TryLockError::WouldBlock => ProjectError::Busy,
        fs::TryLockError::Error(e) => e.into(),
    }
}

impl Project {
    // Flat writers can exchange the tree or individual records. Readers
    // share the manifest lock. Pointer replacement never modifies that inode.
    pub(crate) fn guard_legacy_write(&self) -> Result<File> {
        self.require_writable()?;
        let guard = File::open(self.root.join(MANIFEST))?;
        guard.try_lock().map_err(lock_error)?;
        Ok(guard)
    }

    /// A good current generation stays usable even if its predecessor is lost.
    pub fn previous_error(&self) -> Option<&ProjectError> {
        self.entry.as_ref()?.previous_error.as_ref()
    }

    pub(super) fn high_water(&self) -> i64 {
        self.entry
            .as_ref()
            .and_then(|e| e.pointer.recovery.as_ref())
            .map_or(self.metadata.revision, |r| r.high_water)
    }

    pub(super) fn anchor(&self) -> &storage::Root {
        self.entry.as_ref().map_or(&self.root, |e| &e.anchor)
    }

    pub(super) fn retained_legacy(&self) -> bool {
        self.root
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|n| {
                n.to_string_lossy()
                    .to_ascii_lowercase()
                    .ends_with(".pensieve.generations")
            })
            && self.root.file_name().is_some_and(|n| {
                n.to_string_lossy()
                    .to_ascii_lowercase()
                    .starts_with("legacy-")
            })
    }

    pub(crate) fn verify_anchor(&self) -> Result<()> {
        if let Some(entry) = &self.entry {
            entry.anchor.verify_ancestors()?;
            storage::verify_lock(&entry.anchor, &entry.lock)?;
        }
        Ok(())
    }

    fn verify_entry(&self) -> Result<()> {
        self.revalidate()?;
        if let Some(entry) = &self.entry
            && records::file_bytes(&entry.anchor.join(MANIFEST))? != encode(&entry.pointer)?
        {
            return Err(ProjectError::Changed);
        }
        Ok(())
    }
}

pub(crate) fn open(path: &Path, reader: bool) -> Result<(Project, Option<Workspace>)> {
    let root = storage::root(path)?;
    let lock = if reader {
        if !root.symlink_metadata()?.is_dir() {
            return Err(Invalid("expected real directory"));
        }
        let file = File::open(&*root)?;
        storage::verify_lock(&root, &file)?;
        file
    } else {
        storage::lock(&root)?
    };
    let (file, bytes) = manifest(&root, reader)?;
    if serde_json::from_slice::<Pointer>(&bytes).is_ok() {
        let pointer = Pointer::parse(&bytes)?;
        let dir = root.with_extension("pensieve.generations");
        let held = directory(&dir, &root)?;
        let (mut project, ws) = recovery::resolve(&dir, &pointer, &pointer.as_target(), reader)?;
        let previous_error = pointer
            .previous
            .as_ref()
            .and_then(|old| recovery::resolve(&dir, &pointer, old, true).err());
        storage::verify_lock(&dir, &held)?;
        root.verify_ancestors()?;
        storage::verify_lock(&root, &lock)?;
        project.entry = Some(Box::new(Entry {
            anchor: root,
            lock,
            pointer,
            previous_error,
        }));
        return Ok((project, ws));
    }
    // Don't reinterpret a damaged pointer replaced by stale flat JSON.
    // A concurrent reader can still be holding the original manifest inode.
    if root.join(recovery::CONFIRMED).try_exists()?
        && recovery::identity(&file.metadata()?)
            == recovery::identity(&root.join(MANIFEST).symlink_metadata()?)
    {
        return Err(Invalid("expected publication pointer"));
    }
    // Only an independently valid #167 pair can be opened as a flat project.
    let metadata = index::read_manifest(&root, &bytes)?;
    let project = Project {
        root,
        lock,
        metadata,
        entry: None,
        reader: reader.then_some((file, bytes)),
    };
    let ws = if project.metadata.format_version == crate::FORMAT_VERSION {
        project.load_scene()?
    } else {
        None
    };
    project.revalidate()?;
    Ok((project, ws))
}

// Deliberately non-recursive. A generation cannot redirect to another tree.
fn snapshot(
    dir: &Path,
    target: &Target,
    project_id: &str,
    reader: bool,
) -> Result<(Project, Workspace)> {
    let path = dir.join(format!("{}.pensieve", target.generation));
    let root = storage::root(&path)?;
    if *root != path || !root.symlink_metadata()?.is_dir() {
        return Err(Invalid("unsafe generation root"));
    }
    let lock = directory(&root, dir)?;
    let (file, bytes) = manifest(&root, reader)?;
    let metadata = index::read_manifest(&root, &bytes)?;
    if metadata.revision != target.generation || metadata.project_id != project_id {
        return Err(Invalid("generation identity"));
    }
    let project = Project {
        root,
        lock,
        metadata,
        entry: None,
        reader: reader.then_some((file, bytes)),
    };
    let ws = project
        .load_scene()?
        .ok_or(Invalid("missing generation scene"))?;
    disk::check(&project, target.database_sha256)?;
    project.revalidate()?;
    Ok((project, ws))
}

pub(super) fn directory(path: &Path, anchor: &Path) -> Result<File> {
    if !path.symlink_metadata()?.is_dir() {
        return Err(Invalid("unsafe generation directory"));
    }
    let dir = File::open(path)?;
    storage::verify_lock(path, &dir)?;
    same_volume(&File::open(anchor)?, &dir)?;
    Ok(dir)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn same_volume(a: &File, b: &File) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let volume = |f: &File| {
        rustix::fs::fstatvfs(f)
            .map(|v| v.f_fsid)
            .map_err(io::Error::from)
    };
    if a.metadata()?.dev() != b.metadata()?.dev() || volume(a)? != volume(b)? {
        return Err(io::Error::from(io::ErrorKind::CrossesDevices).into());
    }
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn same_volume(_: &File, _: &File) -> Result<()> {
    Err(io::Error::from(io::ErrorKind::Unsupported).into())
}

/// Synchronous checkpoints immediately before each operation. An observer
/// may interrupt before Replace. RootSync is already past the commit point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublishStep {
    Prepared,
    Volume,
    ProbeReplace,
    ProbeSync,
    Validate,
    FileSync,
    DirectorySync,
    PointerWrite,
    PointerSync,
    Replace,
    RootSync,
}

type Observer<'a> = dyn FnMut(PublishStep, &Path) -> io::Result<()> + 'a;

fn preflight(
    root: &Path,
    anchor: &File,
    directory: &File,
    observe: &mut Observer<'_>,
) -> Result<()> {
    observe(PublishStep::Volume, root)?;
    same_volume(anchor, directory)?;
    let entry = root.join(MANIFEST);
    if let Some(m) = recovery::regular(&entry)? {
        if m.permissions().readonly() {
            return Err(io::Error::from(io::ErrorKind::PermissionDenied).into());
        }
        same_volume(anchor, &File::open(entry)?)?;
    }
    same_volume(anchor, &File::open(root.parent().unwrap())?)?;
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let info = rustix::fs::fstatfs(anchor).map_err(io::Error::from)?;
        #[cfg(target_os = "macos")]
        let supported = info.f_fstypename.starts_with(&[97, 112, 102, 115, 0]); // APFS
        #[cfg(target_os = "linux")]
        let supported = matches!(info.f_type as u32, 0xef53 | 0x58465342 | 0x9123683e); // ext, XFS, Btrfs
        if !supported {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "unsupported publication filesystem",
            )
            .into());
        }
    }
    if root.symlink_metadata()?.permissions().readonly() {
        return Err(io::Error::from(io::ErrorKind::PermissionDenied).into());
    }
    observe(PublishStep::ProbeReplace, root)?;
    let a = tempfile::NamedTempFile::new_in(root)?;
    let b = tempfile::NamedTempFile::new_in(root)?;
    fs::rename(a.path(), b.path())?;
    drop((a, b));
    observe(PublishStep::ProbeSync, root)?;
    anchor.sync_all()?;
    fault_point!("ProbeDirectorySync", root);
    directory.sync_all()?;
    Ok(())
}

fn sync_tree(root: &Path, volume: &File, observe: &mut Observer<'_>) -> Result<()> {
    let mut dirs = vec![root.to_owned()];
    let mut i = 0;
    while i < dirs.len() {
        for entry in fs::read_dir(&dirs[i])? {
            let entry = entry?;
            let path = entry.path();
            let kind = entry.file_type()?;
            if kind.is_dir() {
                dirs.push(path);
            } else if kind.is_file() {
                observe(PublishStep::FileSync, &path)?;
                let file = File::open(&path)?;
                same_volume(volume, &file)?;
                file.sync_all()?;
            } else {
                return Err(Invalid("unsafe generation entry"));
            }
        }
        i += 1;
    }
    for dir in dirs.iter().rev() {
        observe(PublishStep::DirectorySync, dir)?;
        directory(dir, root)?.sync_all()?;
    }
    Ok(())
}

impl SaveSession {
    pub(super) fn check_destination(&self) -> Result<()> {
        if self.uncertain {
            return Err(Invalid("reopen after uncertain publication"));
        }
        self.published.verify_entry()?;
        storage::verify_lock(&self.root, &self.directory)?;
        Ok(())
    }

    /// Publish only the most recent successful freeze from this session.
    pub fn publish(&mut self, receipt: &Generation) -> Result<()> {
        self.publish_with(receipt, |_, _| Ok(()))
    }

    /// Checkpoints are synchronous. Return Interrupted to cancel. Once
    /// Replace succeeds even an observer failure means PublishedSyncFailed.
    pub fn publish_with(
        &mut self,
        receipt: &Generation,
        observe: impl FnMut(PublishStep, &Path) -> io::Result<()>,
    ) -> Result<()> {
        self.publish_stamped(receipt, None, observe)
    }

    pub fn publish_stamped(
        &mut self,
        receipt: &Generation,
        stamp: Option<Stamp>,
        mut observe: impl FnMut(PublishStep, &Path) -> io::Result<()>,
    ) -> Result<()> {
        if self.job.is_some() {
            return Err(ProjectError::Busy);
        }
        self.check_destination()?;
        if self.pending.as_ref() != Some(receipt)
            || receipt.progress.generation <= self.published.metadata.revision
        {
            return Err(Invalid("stale or foreign generation"));
        }
        let anchor = self.published.anchor();
        let lock = self
            .published
            .entry
            .as_ref()
            .map_or(&self.published.lock, |e| &e.lock);
        let final_lock = lock.try_clone()?;
        let entry = anchor.join(MANIFEST);
        let expected = records::file_bytes(&entry)?;
        observe(PublishStep::Prepared, &receipt.path)?;
        preflight(anchor, lock, &self.directory, &mut observe)?;
        let target = Target {
            generation: receipt.progress.generation,
            database_sha256: receipt.database_sha256,
        };
        let project_id = self.published.metadata.project_id.clone();
        observe(PublishStep::Validate, &receipt.path)?;
        let (next, _) = snapshot(&self.root, &target, &project_id, false)?;
        same_volume(lock, &next.lock)?;
        let mut legacy = None;
        let mut lineage = self
            .published
            .entry
            .as_ref()
            .and_then(|e| e.pointer.recovery.clone())
            .unwrap_or(Lineage {
                high_water: 0,
                legacy: None,
                retired: vec![],
                current_save: None,
                previous_save: None,
            });
        lineage.high_water = target.generation;
        lineage.retired.retain(|t| {
            self.root
                .join(format!("{}.pensieve", t.generation))
                .symlink_metadata()
                .is_ok()
        });
        let previous = if let Some(e) = &self.published.entry {
            recovery::resolve(&self.root, &e.pointer, &e.pointer.as_target(), true)?;
            // Keep the last stable version in the normal #173 protected slot.
            // Only the superseded automatic/close snapshot becomes collectible.
            let pin = lineage
                .current_save
                .is_some_and(|s| s.source != Source::Manual)
                && lineage
                    .previous_save
                    .is_some_and(|s| s.source == Source::Manual)
                && e.previous_error.is_none();
            if pin {
                lineage.retired.push(e.pointer.current.clone());
            } else if let Some(Previous::Snapshot(old)) = &e.pointer.previous
                && e.previous_error.is_none()
            {
                lineage.retired.push(old.clone());
            }
            if let Some(Previous::Legacy(name)) = &e.pointer.previous {
                if e.previous_error.is_some() {
                    lineage.legacy = None;
                } else if e.pointer.publication == 1 {
                    let (old, _) = recovery::resolve(
                        &self.root,
                        &e.pointer,
                        e.pointer.previous.as_ref().unwrap(),
                        true,
                    )?;
                    lineage.legacy = Some((name.clone(), disk::tree_digest(&old.root)?));
                }
            }
            if pin {
                e.pointer
                    .previous
                    .clone()
                    .ok_or(Invalid("missing stable version"))?
            } else {
                lineage.previous_save = lineage.current_save;
                e.pointer.as_target()
            }
        } else {
            if self.published.retained_legacy()
                || disk::sealed(&index::standalone(anchor, "project.db")?)?
            {
                return Err(Invalid("cannot redirect a retained generation"));
            }
            // Keep an independently openable copy of the original flat tree.
            let backup = tempfile::Builder::new()
                .prefix("legacy-")
                .suffix(".pensieve")
                .tempdir_in(&self.root)?;
            storage::copy_tree(anchor, backup.path())?;
            let old = Project::open_read_only(backup.path())?;
            if old.metadata != self.published.metadata {
                return Err(ProjectError::Changed);
            }
            disk::check_flat(&old)?;
            let name = backup
                .path()
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .to_owned();
            lineage.legacy = Some((name.clone(), disk::tree_digest(backup.path())?));
            legacy = Some(backup);
            Previous::Legacy(name)
        };
        lineage.current_save = stamp;
        lineage.retired.sort_unstable_by_key(|t| t.generation);
        let mut pointer = Pointer {
            publication: 2,
            project_id,
            current: target,
            previous: Some(previous),
            recovery: Some(lineage),
            checksum: [0; 32],
        };
        pointer.checksum = pointer.checksum()?;
        Pointer::parse(&encode(&pointer)?)?;
        sync_tree(&next.root, lock, &mut observe)?;
        for dir in [self.root.as_path(), self.root.parent().unwrap()] {
            observe(PublishStep::DirectorySync, dir)?;
            self.check_destination()?;
            directory(dir, anchor)?.sync_all()?;
        }
        recovery::replace(
            anchor,
            lock,
            &pointer,
            Some(&expected),
            &mut observe,
            || {
                self.check_destination()?;
                next.revalidate()?;
                disk::check(&next, receipt.database_sha256)?;
                recovery::resolve(
                    &self.root,
                    &pointer,
                    pointer.previous.as_ref().unwrap(),
                    true,
                )?;
                Ok(())
            },
        )?;
        // Commit point. Never roll back, retry, or discard the old tree.
        self.uncertain = true;
        if let Some(backup) = legacy {
            let _ = backup.keep();
        }
        self.pending = None;
        let previous = std::mem::replace(&mut self.published, next);
        let (anchor, lock) = match previous.entry {
            Some(e) => (e.anchor, e.lock),
            None => (previous.root, previous.lock),
        };
        self.published.entry = Some(Box::new(Entry {
            anchor,
            lock,
            pointer,
            previous_error: None,
        }));
        observe(PublishStep::RootSync, self.published.anchor())
            .and_then(|()| final_lock.sync_all())
            .map_err(ProjectError::PublishedSyncFailed)?;
        recovery::confirm(
            self.published.anchor(),
            &final_lock,
            &self.published.entry.as_ref().unwrap().pointer,
        )?;
        self.uncertain = false;
        Ok(())
    }
}

pub(super) fn stage(root: &Path, kind: &str, id: &str) -> Result<tempfile::TempDir> {
    fault_point!(&format!("{kind}Create"), root);
    let stage = tempfile::Builder::new().prefix(kind).tempdir_in(root)?;
    let seal = collection::stage_seal(stage.path(), id)?;
    let mut file = File::create_new(stage.path().join(".owner"))?;
    fault_point!(&format!("{kind}Write"), stage.path());
    file.write_all(&seal)?;
    fault_point!(&format!("{kind}FileSync"), stage.path());
    file.sync_all()?;
    fault_point!(&format!("{kind}DirectorySync"), stage.path());
    File::open(stage.path())?.sync_all()?;
    Ok(stage)
}

mod save_as;
