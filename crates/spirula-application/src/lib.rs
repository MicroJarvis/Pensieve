//! Unique logical application/session owner for Spirula Studio.
//!
//! P1-F07 owns command admission, cancel/control, recoverable control
//! history, bounded progress/log/notify fanout, and a fake worker that
//! exercises lifecycle contracts. P1-F09 adds an optional rotated disk
//! diagnostics sink owned here (not in CLI). Session state is serialized
//! under one owner mutex (not a single exclusive writer thread). Binding
//! decisions: `docs/phase-1/application.md`, `docs/phase-1/cli.md`.

mod bound;
mod command;
mod configured_native_train;
mod dataset_ops;
mod disk_log;
mod event;
mod history;
mod ids;
mod image_ops;
mod limits;
mod native_owner_bridge;
mod native_owner_presentation;
mod native_owner_session_model;
mod native_train_artifacts;
mod notify;
mod presentation;
mod preview_ops;
mod session;
mod state;
mod training_presentation;
mod worker;

pub use command::{Command, CommandPayload, SubmitOutcome};
pub use configured_native_train::{
    ConfiguredNativeTrainReport, ConfiguredNativeTrainRequest, run_configured_native_train,
};
pub use disk_log::{
    DiskLogConfig, DiskLogCounters, DiskLogHandle, DiskLogLimits, validate_file_stem,
};
pub use event::{
    CommandResult, CursorError, DropCounters, Event, EventCursor, EventEnvelope, LogLevel,
    ReplayOutcome, RunOutcome, Snapshot,
};
pub use ids::{CommandId, RunId, SessionId};
pub use image_ops::{NormalizedMask, OrientedRgb, PrepareMaskArgs};
pub use limits::SessionLimits;
pub use native_owner_bridge::{
    NATIVE_OWNER_BRIDGE_CONTRACT, NativeGpuStepWork, NativeOwnerBridgeEvent, NativeOwnerBridgeMode,
    NativeOwnerBridgeReport, NativeOwnerBridgeRequest, NativeOwnerBridgeTerminal,
    NativeOwnerDatasetOptions, preflight_native_owner_bridge, run_native_owner_bridge,
    run_native_owner_bridge_from_dataset, run_native_owner_bridge_from_dataset_with_eval,
    run_native_owner_bridge_from_dataset_with_options, run_native_owner_bridge_with_eval,
};
pub use native_owner_presentation::{
    NativeOwnerPresentation, NativeOwnerRunConfig, NativeOwnerRunPhase, NativeOwnerRunSnapshot,
};
pub use native_owner_session_model::{
    NATIVE_OWNER_UI_SESSION_MODEL_CONTRACT, NativeOwnerHostConfig, NativeOwnerSessionModel,
    NativeOwnerSessionView,
};
pub use native_train_artifacts::{HeldOutEvaluation, HeldOutViewMetrics};
pub use notify::{SubscribeError, Subscription};
pub use presentation::{
    DeliveredFrame, PresentationOwner, PresentationStats, PresentationStatus,
    produce_presentation_frame_once,
};
pub use preview_ops::PreviewSummary;
pub use session::{ApplicationService, NATIVE_OWNER_SESSION_CMD_CONTRACT, SubscribeHandoffError};
pub use state::SessionState;
pub use training_presentation::{
    TrainingPngSummary, admit_train_plan, produce_training_frame_from_checkpoint,
    produce_training_frame_once, produce_training_frame_with_checkpoint,
    produce_training_png_from_checkpoint, produce_training_png_with_checkpoint,
    publish_training_frame_png, train_capability_from_context,
};
pub use worker::{DatasetLoadOk, FakeWorkerBehavior, ImagePrepareOk, StallGate, WorkerEvent};
