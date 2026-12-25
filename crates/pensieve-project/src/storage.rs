//! Same-filesystem staging, advisory directory locks and atomic publication.

use super::{Metadata, ProjectError, Result, index};
use std::fs::{self, File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

fn parent(path: &Path) -> &Path {
    path.parent().expect("validated project path")
}

pub(super) fn root(path: &Path) -> Result<PathBuf> {
    if path.extension().is_none_or(|ext| ext != "pensieve") {
        return Err(ProjectError::Invalid("expected a .pensieve directory"));
    }
    let base = parent(path);
    let absolute = if base.as_os_str().is_empty() {
        std::env::current_dir()?
    } else {
        base.canonicalize()?
    };
    // A nested root would permit a second, independent writer to the same tree.
    if absolute.ancestors().any(|dir| {
        dir.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pensieve"))
    }) {
        return Err(ProjectError::Invalid("nested project root"));
    }
    Ok(absolute.join(path.file_name().expect("extension checked")))
}

pub(super) fn destination(path: &Path) -> Result<PathBuf> {
    let path = root(path)?;
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(path),
        Err(e) => Err(e.into()),
        Ok(_) => {
            // Report future formats even through create/restore. Never repair an existing path.
            super::Project::open(&path)?;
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

// An opener may have obtained the old directory descriptor just before a swap.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn verify_lock(path: &Path, lock: &File) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let disk = fs::symlink_metadata(path)?;
    let held = lock.metadata()?;
    if (disk.dev(), disk.ino()) != (held.dev(), held.ino()) {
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
    if index::read(path)? != *expected {
        return Err(ProjectError::Invalid("staged metadata differs"));
    }
    held.sync_all()?;
    Ok(held)
}

pub(super) fn backup(root: &Path, metadata: &Metadata) -> Result<PathBuf> {
    let copy = stage(root)?;
    copy_tree(root, copy.path())?;
    let _lock = seal(copy.path(), metadata)?;
    let token = copy.path().file_name().unwrap().to_string_lossy();
    let path = parent(root).join(format!(
        "{}.v1-backup.pensieve",
        token.trim_start_matches('.')
    ));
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
