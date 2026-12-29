//! Same-filesystem staging, advisory directory locks and atomic publication.

use super::{Metadata, ProjectError, Result, index};
use std::fs::{self, File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

fn parent(path: &Path) -> &Path {
    path.parent().expect("validated project path")
}

/// Every writer holds shared locks up to the filesystem root. These are
/// compatible for siblings, but conflict with an enclosing writer's exclusive
/// directory lock even when the leaf being created doesn't exist yet.
#[derive(Debug)]
pub(super) struct Root {
    path: PathBuf,
    ancestors: Vec<File>,
}

impl std::ops::Deref for Root {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.path
    }
}

impl Root {
    pub(super) fn verify_ancestors(&self) -> Result<()> {
        for (dir, held) in parent(self).ancestors().zip(&self.ancestors) {
            verify_lock(dir, held)?;
            reject_project(dir)?;
        }
        Ok(())
    }
}

// Look for the on-disk pair even under an unrelated name. A directory with
// a reserved name also remains off limits while its contents are incomplete.
fn reject_project(dir: &Path) -> Result<()> {
    if reserved_root(dir)?
        || dir
            .file_name()
            .is_some_and(|name| name.as_encoded_bytes().starts_with(b".pensieve-stage-"))
        || (dir.join("project.json").try_exists()? && dir.join("project.db").try_exists()?)
    {
        return Err(ProjectError::Overlap);
    }
    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn reserved_root(dir: &Path) -> Result<bool> {
    let Some(ext) = dir.extension() else {
        return Ok(false);
    };
    if ext.eq_ignore_ascii_case("pensieve") {
        return Ok(true);
    }
    // Ask the filesystem about non-ASCII spellings, including empty or
    // incomplete roots. A different sibling with the same stem is harmless.
    match dir.with_extension("pensieve").symlink_metadata() {
        Ok(alias) => Ok(same_directory(&alias, &dir.symlink_metadata()?)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn reserved_root(_: &Path) -> Result<bool> {
    Err(io::Error::from(io::ErrorKind::Unsupported).into())
}

pub(super) fn check_descendants(root: &Path) -> Result<()> {
    let mut pending = vec![root.to_owned()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                let path = entry.path();
                reject_project(&path)?;
                pending.push(path);
            }
        }
    }
    Ok(())
}

pub(super) fn root(path: &Path) -> Result<Root> {
    if path.extension().is_none_or(|ext| ext != "pensieve") {
        return Err(ProjectError::Invalid("expected a .pensieve directory"));
    }
    container(path)
}

pub(super) fn container(path: &Path) -> Result<Root> {
    if path.file_name().is_none() {
        return Err(ProjectError::Overlap);
    }
    let base = parent(path);
    let absolute = if base.as_os_str().is_empty() {
        std::env::current_dir()?
    } else {
        base.canonicalize()?
    };
    // Do not silently canonicalize a user-controlled alias to a second
    // publication namespace. macOS exposes the system temp roots as links.
    for component in std::path::absolute(if base.as_os_str().is_empty() {
        Path::new(".")
    } else {
        base
    })?
    .ancestors()
    {
        #[cfg(target_os = "macos")]
        if matches!(component.to_str(), Some("/var" | "/tmp" | "/etc"))
            && component.canonicalize()?
                == Path::new("/private").join(component.file_name().unwrap())
        {
            continue;
        }
        if component.symlink_metadata()?.is_symlink() {
            return Err(ProjectError::Invalid("symlink in project path"));
        }
    }
    let mut ancestors = Vec::new();
    for dir in absolute.ancestors() {
        let file = File::open(dir)?;
        file.try_lock_shared().map_err(|error| match error {
            TryLockError::WouldBlock => ProjectError::Overlap,
            TryLockError::Error(e) => ProjectError::Io(e),
        })?;
        ancestors.push(file);
    }
    let root = Root {
        path: absolute.join(path.file_name().expect("file name checked")),
        ancestors,
    };
    root.verify_ancestors()?;
    Ok(root)
}

pub(super) fn destination(path: &Path) -> Result<Root> {
    let path = root(path)?;
    match path.symlink_metadata() {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(path),
        Err(e) => Err(e.into()),
        Ok(_) => {
            // Report future formats even through create/restore. Never repair an existing path.
            super::Project::open(&*path)?;
            Err(io::Error::from(io::ErrorKind::AlreadyExists).into())
        }
    }
}

pub(super) fn lock(path: &Path) -> Result<File> {
    if !fs::symlink_metadata(path)?.is_dir() {
        return Err(ProjectError::Invalid("expected real directory"));
    }
    let file = File::open(path)?;
    file.try_lock().map_err(|error| match error {
        TryLockError::WouldBlock => ProjectError::Busy,
        TryLockError::Error(e) => ProjectError::Io(e),
    })?;
    verify_lock(path, &file)?;
    Ok(file)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn same_directory(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    a.is_dir() && b.is_dir() && (a.dev(), a.ino()) == (b.dev(), b.ino())
}

// An opener may have obtained the old directory descriptor just before a swap.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn verify_lock(path: &Path, lock: &File) -> Result<()> {
    if !same_directory(&path.symlink_metadata()?, &lock.metadata()?) {
        return Err(ProjectError::Changed);
    }
    Ok(())
}

pub(super) fn stage(root: &Path) -> Result<TempDir> {
    Ok(tempfile::Builder::new()
        .prefix(".pensieve-stage-")
        .tempdir_in(parent(root))?)
}

pub(super) fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let target = to.join(entry.file_name());
        if kind.is_dir() {
            reject_project(&entry.path())?;
            fs::create_dir(&target)?;
            copy_tree(&entry.path(), &target)?;
        } else if kind.is_file() {
            let size = entry.metadata()?.len();
            if fs::copy(entry.path(), &target)? != size {
                return Err(ProjectError::Changed);
            }
            File::open(target)?.sync_all()?;
        } else {
            return Err(ProjectError::Invalid("symlink or special file in project"));
        }
    }
    File::open(to)?.sync_all()?;
    Ok(())
}

pub(super) fn seal(path: &Path, expected: &Metadata) -> Result<File> {
    let held = lock(path)?;
    check_descendants(path)?;
    if index::read(path)? != *expected {
        return Err(ProjectError::Invalid("staged metadata differs"));
    }
    held.sync_all()?;
    Ok(held)
}

pub(super) fn backup(root: &Root, metadata: &Metadata) -> Result<PathBuf> {
    let copy = stage(root)?;
    copy_tree(root, copy.path())?;
    let _lock = seal(copy.path(), metadata)?;
    let token = copy.path().file_name().unwrap().to_string_lossy();
    let path = parent(root).join(format!(
        "{}.v1-backup.pensieve",
        token.trim_start_matches('.')
    ));
    root.verify_ancestors()?;
    publish(copy.path(), &path, false)?;
    File::open(parent(root))?.sync_all()?;
    Ok(path)
}

pub(super) fn sync_parent(root: &Path) -> Result<()> {
    #[cfg(test)]
    if super::tests::FAIL_PARENT_SYNC.take() {
        return Err(ProjectError::PublishedSyncFailed(io::Error::other(
            "injected after exchange",
        )));
    }
    File::open(parent(root))
        .and_then(|dir| dir.sync_all())
        .map_err(ProjectError::PublishedSyncFailed)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn publish(stage: &Path, root: &Path, replace: bool) -> Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    let flags = if replace {
        RenameFlags::EXCHANGE
    } else {
        RenameFlags::NOREPLACE
    };
    renameat_with(CWD, stage, CWD, root, flags).map_err(io::Error::from)?;
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(super) fn verify_lock(_: &Path, _: &File) -> Result<()> {
    Err(io::Error::from(io::ErrorKind::Unsupported).into())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(super) fn publish(_: &Path, _: &Path, _: bool) -> Result<()> {
    Err(io::Error::from(io::ErrorKind::Unsupported).into())
}
