//! Shared no-replace rename primitive. Callers own validation and cleanup.

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn rename_no_replace(
    parent: &rustix::fd::OwnedFd,
    staging: &std::ffi::OsStr,
    out: &std::ffi::OsStr,
) -> rustix::io::Result<()> {
    rustix::fs::renameat_with(
        parent,
        staging,
        parent,
        out,
        rustix::fs::RenameFlags::NOREPLACE,
    )
}
