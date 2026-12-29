//! A confirmed copy is evidence for a *choice*, never a second publication point.
use super::*;
use crate::Metadata;
use std::path::PathBuf;

pub(super) const CONFIRMED: &str = ".pensieve-confirmed";

// Domain-separate post-commit evidence from a pointer awaiting rename.
pub(super) fn evidence(p: &Pointer) -> Result<Vec<u8>> {
    let mut bytes = b"PENSIEVE-CONFIRMED-1\n".to_vec();
    bytes.extend(encode(p)?);
    bytes.extend(Sha256::digest(&bytes));
    Ok(bytes)
}

fn proof(bytes: &[u8]) -> Result<Pointer> {
    let body = bytes
        .strip_prefix(b"PENSIEVE-CONFIRMED-1\n")
        .and_then(|b| b.get(..b.len().checked_sub(32)?))
        .ok_or(Invalid("invalid publication evidence"))?;
    let pointer = Pointer::parse(body)?;
    if pointer.publication != 2 || evidence(&pointer)? != bytes {
        return Err(Invalid("invalid publication evidence"));
    }
    Ok(pointer)
}

#[derive(Debug, PartialEq, Eq)]
pub struct Diagnosis {
    pub current: String,
    pub previous: String,
}

#[derive(Debug)]
pub enum Startup {
    Ready {
        current: Metadata,
        previous: Option<Metadata>,
        previous_error: Option<String>,
        /// Discovery only. A writer may acquire the lock after inspection.
        interrupted: Result<Vec<PathBuf>>,
    },
    Fallback(Box<Fallback>),
    ReadOnly(Diagnosis),
}

#[derive(Debug, PartialEq, Eq)]
pub struct Fallback {
    pub reason: String,
    pub candidate: Metadata,
    pub path: PathBuf,
    root: PathBuf,
    pointer: Pointer,
    pub(super) healthy_current: Option<Metadata>,
    entry: Option<Vec<u8>>,
    confirmed: Option<Vec<u8>>,
    identities: Vec<(u64, u64)>,
    damaged: Option<[u8; 32]>,
    candidate_digest: [u8; 32],
}

pub(super) fn identity(m: &fs::Metadata) -> (u64, u64) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        (m.dev(), m.ino())
    }
    #[cfg(not(unix))]
    {
        let _ = m;
        (0, 0)
    }
}

pub(super) fn regular(path: &Path) -> Result<Option<fs::Metadata>> {
    match path.symlink_metadata() {
        Ok(m) if m.is_file() => {
            #[cfg(unix)]
            if std::os::unix::fs::MetadataExt::nlink(&m) != 1 {
                return Err(Invalid("aliased publication file"));
            }
            Ok(Some(m))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
        _ => Err(Invalid("unsafe publication file")),
    }
}

fn optional(path: &Path) -> Result<Option<Vec<u8>>> {
    regular(path)?
        .map(|_| records::file_bytes(path))
        .transpose()
}

pub(super) fn resolve(
    dir: &Path,
    p: &Pointer,
    target: &Previous,
    reader: bool,
) -> Result<(Project, Option<Workspace>)> {
    match target {
        Previous::Snapshot(t) => {
            snapshot(dir, t, &p.project_id, reader).map(|(pr, ws)| (pr, Some(ws)))
        }
        Previous::Legacy(name) => {
            let path = dir.join(name);
            let root = storage::root(&path)?;
            let lock = directory(&root, dir)?;
            let (file, bytes) = manifest(&root, reader)?;
            let metadata = index::read_manifest(&root, &bytes)?;
            if metadata.project_id != p.project_id
                || metadata.format_version != crate::FORMAT_VERSION
                || (p.current.generation > 0 && metadata.revision >= p.current.generation)
                || disk::sealed(&index::standalone(&root, "project.db")?)?
            {
                return Err(Invalid("legacy generation identity"));
            }
            let project = Project {
                root,
                lock,
                metadata,
                entry: None,
                reader: reader.then_some((file, bytes)),
            };
            let ws = project.load_scene()?;
            disk::check_flat(&project)?;
            let hash = disk::tree_digest(&project.root)?;
            if let Some(r) = &p.recovery
                && r.legacy.as_ref() != Some(&(name.clone(), hash))
            {
                return Err(Invalid("legacy inventory digest"));
            }
            project.revalidate()?;
            Ok((project, ws))
        }
    }
}

fn reason(dir: &Path, t: &Previous, error: &ProjectError) -> String {
    if let Previous::Snapshot(t) = t {
        let root = dir.join(format!("{}.pensieve", t.generation));
        if root.symlink_metadata().is_ok_and(|m| m.is_dir())
            && let Err(e) = disk::diagnose(&root, t.database_sha256)
        {
            return format!("generation {}: {e} ({error})", t.generation);
        }
    }
    format!("{t:?}: {error}")
}

impl Project {
    /// Inspect without creating locks, journals, caches, stages or repairs.
    pub fn startup(path: impl AsRef<Path>) -> Result<Startup> {
        Self::diagnose(path.as_ref(), false, &mut None)
    }

    // An explicit user selection can also roll back a healthy current
    // version. Bind that choice to the same evidence as a damaged current.
    pub(super) fn diagnose(
        path: &Path,
        offer_previous: bool,
        observed: &mut Option<Pointer>,
    ) -> Result<Startup> {
        if path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(Invalid("startup path traversal"));
        }
        let root = storage::root(path)?;
        let anchor = directory(&root, &root)?;
        if root.canonicalize()? != *root {
            return Err(Invalid("aliased project root"));
        }
        let entry = optional(&root.join(MANIFEST))?;
        let confirmed = optional(&root.join(CONFIRMED))?;
        let parsed = entry
            .as_deref()
            .ok_or(Invalid("missing project.json"))
            .and_then(Pointer::parse);
        let readonly = |current: String, previous: String| {
            Ok(Startup::ReadOnly(Diagnosis { current, previous }))
        };
        let (p, entry_error) = match parsed {
            Ok(p) => (p, None),
            Err(e) => {
                if confirmed.is_none() {
                    return match Project::open_read_only(&*root).and_then(|p| {
                        if p.metadata.format_version == crate::FORMAT_VERSION {
                            disk::check_flat(&p)?;
                        }
                        Ok(p)
                    }) {
                        Ok(p) => Ok(Startup::Ready {
                            current: p.metadata,
                            previous: None,
                            previous_error: None,
                            interrupted: Ok(vec![]),
                        }),
                        Err(f) => readonly(format!("{e}: {f}"), "no confirmed publication".into()),
                    };
                }
                let Ok(proof) = proof(confirmed.as_ref().unwrap()) else {
                    return readonly(e.to_string(), "invalid publication evidence".into());
                };
                (proof, Some(format!("project.json: {e}")))
            }
        };
        *observed = Some(p.clone());
        let dir = root.with_extension("pensieve.generations");
        let held = match directory(&dir, &root) {
            Ok(f) => f,
            Err(e) => return readonly(e.to_string(), "generation container unavailable".into()),
        };
        if dir.canonicalize()? != dir {
            return Err(Invalid("aliased generation container"));
        }
        let current = resolve(&dir, &p, &p.as_target(), true);
        let previous = p.previous.as_ref().map(|t| resolve(&dir, &p, t, true));
        storage::verify_lock(&root, &anchor)?;
        storage::verify_lock(&dir, &held)?;
        root.verify_ancestors()?;
        let mut healthy_current = None;
        let why = match (entry_error, current) {
            (None, Ok((cur, _)))
                if offer_previous
                    && matches!(previous, Some(Ok(_)))
                    && (confirmed.is_none() || confirmed.as_ref() == Some(&evidence(&p)?)) =>
            {
                healthy_current = Some(cur.metadata);
                "explicit rollback".to_owned()
            }
            (None, Ok((cur, _))) => {
                let (old, err) = match previous {
                    Some(Ok((old, _))) => (Some(old.metadata), None),
                    Some(Err(e)) => (None, Some(reason(&dir, p.previous.as_ref().unwrap(), &e))),
                    None => (None, None),
                };
                let interrupted = if err.is_some() {
                    Err(Invalid("damaged predecessor"))
                } else {
                    anchor
                        .try_lock_shared()
                        .map_err(lock_error)
                        .and_then(|_| collection::interrupted(&root, &dir, &p.project_id))
                };
                return Ok(Startup::Ready {
                    current: cur.metadata,
                    previous: old,
                    previous_error: err,
                    interrupted,
                });
            }
            (Some(e), _) => e,
            (_, Err(e)) => reason(&dir, &p.as_target(), &e),
        };
        let old = match previous {
            Some(Ok((old, _))) => old,
            Some(Err(e)) => return readonly(why, reason(&dir, p.previous.as_ref().unwrap(), &e)),
            None => return readonly(why, "no retained predecessor".into()),
        };
        if let Some(c) = &confirmed
            && evidence(&p)? != *c
        {
            return readonly(why, "conflicting publication evidence".into());
        }
        let damaged = dir.join(format!("{}.pensieve", p.current.generation));
        let mut identities = vec![
            identity(&anchor.metadata()?),
            identity(&held.metadata()?),
            identity(&old.lock.metadata()?),
        ];
        for path in [root.join(MANIFEST), root.join(CONFIRMED), damaged.clone()] {
            if let Ok(m) = path.symlink_metadata() {
                identities.push(identity(&m));
            }
        }
        let damaged = match damaged.symlink_metadata() {
            Ok(m) if m.is_dir() => Some(disk::tree_digest(&damaged)?),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
            _ => return Err(Invalid("unsafe damaged generation")),
        };
        Ok(Startup::Fallback(Box::new(Fallback {
            reason: why,
            candidate_digest: disk::tree_digest(&old.root)?,
            candidate: old.metadata,
            path: old.root.to_owned(),
            root: root.to_owned(),
            pointer: p,
            healthy_current,
            entry,
            confirmed,
            identities,
            damaged,
        })))
    }
}

impl Fallback {
    fn validate(&self) -> Result<()> {
        let now = Project::diagnose(&self.root, self.healthy_current.is_some(), &mut None)?;
        if matches!(now, Startup::Fallback(v) if *v == *self) {
            Ok(())
        } else {
            Err(ProjectError::Changed)
        }
    }

    /// Explicit consent. A stale choice never promotes an earlier observation.
    pub fn apply(&self) -> Result<()> {
        let root = storage::root(&self.root)?;
        let lock = storage::lock(&root)?;
        self.validate()?;
        let dir = root.with_extension("pensieve.generations");
        let held = directory(&dir, &root)?;
        let old = self
            .pointer
            .previous
            .as_ref()
            .ok_or(Invalid("no predecessor"))?;
        let (project, _) = resolve(&dir, &self.pointer, old, true)?;
        let mut lineage = self.pointer.recovery.clone().unwrap_or(Lineage {
            high_water: self.pointer.current.generation,
            legacy: None,
            retired: vec![],
            current_save: None,
            previous_save: None,
        });
        let current = match old {
            Previous::Snapshot(t) => t.clone(),
            Previous::Legacy(name) => {
                let digest = disk::tree_digest(&project.root)?;
                lineage.legacy = Some((name.clone(), digest));
                Target {
                    generation: 0,
                    database_sha256: digest,
                }
            }
        };
        lineage.current_save = lineage.previous_save.take();
        lineage
            .retired
            .retain(|t| t.generation < current.generation);
        let mut next = Pointer {
            publication: 2,
            project_id: self.pointer.project_id.clone(),
            current,
            previous: None,
            recovery: Some(lineage),
            checksum: [0; 32],
        };
        next.checksum = next.checksum()?;
        Pointer::parse(&encode(&next)?)?;
        let mut observe = |_: PublishStep, _: &Path| Ok(());
        preflight(&root, &lock, &held, &mut observe)?;
        sync_tree(&project.root, &lock, &mut observe)?;
        held.sync_all()?;
        directory(dir.parent().unwrap(), &root)?.sync_all()?;
        replace(
            &root,
            &lock,
            &next,
            self.entry.as_deref(),
            &mut observe,
            || {
                root.verify_ancestors()?;
                storage::verify_lock(&dir, &held)?;
                self.validate()
            },
        )?;
        lock.sync_all().map_err(ProjectError::PublishedSyncFailed)?;
        confirm(&root, &lock, &next)
    }
}

pub(super) fn pending_name(m: &fs::Metadata, id: &str) -> String {
    format!(
        ".pointer-{:x}",
        Sha256::digest(format!("{:?}:{id}", identity(m)))
    )
}

// Both normal saves and explicit rollback pass here. The confirmation is
// invalidated before rename so even a crash cannot leave a stale fallback.
pub(super) fn replace(
    root: &Path,
    lock: &File,
    pointer: &Pointer,
    expected: Option<&[u8]>,
    observe: &mut Observer<'_>,
    validate: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let entry = root.join(MANIFEST);
    let bytes = encode(pointer)?;
    fault_point!("PointerCreate", root);
    let raw = tempfile::NamedTempFile::new_in(root)?;
    let path = root.join(pending_name(
        &raw.as_file().metadata()?,
        &pointer.project_id,
    ));
    let file = raw.persist_noclobber(&path).map_err(|e| e.error)?;
    let mut temp =
        tempfile::NamedTempFile::from_parts(file, tempfile::TempPath::try_from_path(path)?);
    if let Some(m) = regular(&entry)? {
        temp.as_file().set_permissions(m.permissions())?;
    }
    same_volume(lock, temp.as_file())?;
    observe(PublishStep::PointerWrite, temp.path())?;
    temp.write_all(&bytes)?;
    observe(PublishStep::PointerSync, temp.path())?;
    temp.as_file().sync_all()?;
    observe(PublishStep::Replace, &entry)?;
    validate()?;
    storage::verify_lock(root, lock)?;
    let actual = regular(temp.path())?.ok_or(ProjectError::Changed)?;
    if identity(&actual) != identity(&temp.as_file().metadata()?)
        || records::file_bytes(temp.path())? != bytes
        || optional(&entry)?.as_deref() != expected
    {
        return Err(ProjectError::Changed);
    }
    let witness = root.join(CONFIRMED);
    let prior = optional(&witness)?.as_deref().map(proof).transpose()?;
    if let Some(p) = &prior {
        if p.project_id != pointer.project_id {
            return Err(Invalid("foreign publication evidence"));
        }
        fault_point!("WitnessRemove", &witness);
        fs::remove_file(witness)?;
    }
    let commit = || -> Result<()> {
        if prior.is_some() {
            fault_point!("WitnessRemovalSync", root);
            lock.sync_all()?;
        }
        if expected.is_none() {
            storage::publish(temp.path(), &entry, false)?;
        } else {
            fault_point!("AtomicRename", &entry);
            fs::rename(temp.path(), &entry)?;
        }
        Ok(())
    };
    let result = commit();
    if result.is_err()
        && let Some(p) = prior
    {
        // Best effort only. An absent witness fails closed on the next boot.
        let _ = confirm(root, lock, &p);
    }
    result
}

pub(super) fn confirm(root: &Path, lock: &File, p: &Pointer) -> Result<()> {
    let bytes = evidence(p)?;
    let write = || -> io::Result<()> {
        fault_point!("ConfirmCreate", root);
        let mut t = tempfile::NamedTempFile::new_in(root)?;
        fault_point!("ConfirmWrite", t.path());
        t.write_all(&bytes)?;
        fault_point!("ConfirmFileSync", t.path());
        t.as_file().sync_all()?;
        fault_point!("ConfirmPersist", t.path());
        t.persist_noclobber(root.join(CONFIRMED))
            .map_err(|e| e.error)?;
        fault_point!("ConfirmRootSync", root);
        lock.sync_all()
    };
    write().map_err(ProjectError::PublishedSyncFailed)
}
