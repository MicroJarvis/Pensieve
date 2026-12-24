//! Contracts shared by desktop and headless jobs.

mod cancellation;
mod error;

pub use cancellation::Cancellation;
pub use error::{Error, ErrorCode};

use std::path::PathBuf;

/// Base directory for relative project paths, supplied by the caller.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Config {
    pub project_root: PathBuf,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            project_root: PathBuf::from("."),
        }
    }
}
