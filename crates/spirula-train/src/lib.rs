//! Training orchestration, optimization, densification, evaluation, and resume.

mod plan;
pub use plan::*;
mod strategy;
pub use strategy::{apply_preset, expand_train_config, resolve_macros};
mod optimization;
pub use optimization::*;
mod checkpoint;
pub use checkpoint::*;

mod worker;
pub use worker::*;
