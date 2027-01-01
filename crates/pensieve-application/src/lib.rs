//! Application services, sessions and background jobs.

use pensieve_core::{Cancellation, Config, Error};

pub mod dataset;
pub mod export;
pub mod external;
pub mod headless;
pub mod loading;
pub mod offline_eval;
pub mod picking;
pub mod scheduling;
pub mod training_session;

pub use training_session::editing;
pub use training_session::{
    ConfigError, ConfigPatch, EngineWorker, RunOperation, RunState, SessionError, StepOutcome,
    StepRecord, TaskHandle, TrainingConfig, TrainingFailure, TrainingSession, TrainingWorker,
    TunableField,
};

/// Check before dispatch and pass the same token to the job for cooperative checks.
/// A late request cannot overwrite a completed result or a job's original error.
pub fn run_job<T>(
    config: &Config,
    cancellation: &Cancellation,
    job: impl FnOnce(&Config, &Cancellation) -> Result<T, Error>,
) -> Result<T, Error> {
    cancellation
        .check()
        .and_then(|()| job(config, cancellation))
        .map_err(|error| error.context("running application job"))
}

pub mod viewer;

pub mod delivery;
pub mod handoff;
pub mod pipeline;
pub mod retrain;

pub mod save_generation;
