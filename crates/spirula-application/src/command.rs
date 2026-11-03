//! Command payloads admitted by the P1-F07 session owner.

use crate::bound::check_label;
use crate::ids::CommandId;
use crate::limits::SessionLimits;
use spirula_core::{ContextKey, DomainError, ErrorCode};

/// Caller-facing command before admission assigns an id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Command {
    pub payload: CommandPayload,
}

impl Command {
    pub fn new(payload: CommandPayload) -> Self {
        Self { payload }
    }
}

/// Session command surface. Probe* stay fake; P3-F02/P3-F03 paths are real IO.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommandPayload {
    /// Fake dataset load. `label` is a non-empty probe tag, not a path read.
    ProbeLoad {
        label: String,
    },
    /// Fake multi-step work. Does not claim training capability.
    ProbeRun {
        steps: u64,
    },
    /// Real COLMAP dataset load via `spirula-io` (P3-F03). Idle|Ready|Failed.
    LoadDataset {
        path: String,
        /// Empty → auto-detect reconstruction dir.
        recon_dir: String,
        eval_mode: String,
        /// `train` | `eval` | `all`.
        split: String,
    },
    /// Real PNG/JPEG orient bake via `spirula-io` (P3-F02). Idle|Ready only.
    PrepareOrientedImage {
        path: String,
        /// `None` → read JPEG EXIF (non-JPEG → identity).
        orientation: Option<u8>,
        turns_only: bool,
    },
    /// Real mask normalize via `spirula-io` (P3-F02). Idle|Ready only.
    PrepareNormalizedMask {
        path: String,
        dst_w: u32,
        dst_h: u32,
        orientation: u8,
        turns_only: bool,
        flip: bool,
        /// `false` → NonZero file mask; `true` → AlphaThreshold128.
        alpha: bool,
        /// `mask_boundary_offset` as milli-fraction (`frac = milli / 1000`).
        boundary_offset_milli: i32,
    },
    /// Real headless GPU preview via render facade + atomic PNG (P4-F06).
    /// Idle|Ready only. Paths are bounded strings — no image payload in history.
    Preview {
        request_path: String,
        output_path: String,
    },
    /// Opt-in native owner run via [`crate::NativeOwnerPresentation`]
    /// (`native-owner-session-cmd-v1`). Idle|Ready only. Paths stay application-
    /// owned strings — Slint never receives `PathBuf` / GPU / prepared types.
    NativeOwnerStart {
        dataset_path: String,
        max_steps: u64,
        seed: u64,
        session_tag: String,
    },
    /// Cooperative stop of an in-flight [`Self::NativeOwnerStart`].
    NativeOwnerStop,
    Pause,
    Resume,
    Stop {
        save: bool,
    },
    Shutdown,
    /// Clear `Failed` back to `Idle`.
    Reset,
}

impl CommandPayload {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::ProbeLoad { .. } => "probe_load",
            Self::ProbeRun { .. } => "probe_run",
            Self::LoadDataset { .. } => "load_dataset",
            Self::PrepareOrientedImage { .. } => "prepare_oriented_image",
            Self::PrepareNormalizedMask { .. } => "prepare_normalized_mask",
            Self::Preview { .. } => "preview",
            Self::NativeOwnerStart { .. } => "native_owner_start",
            Self::NativeOwnerStop => "native_owner_stop",
            Self::Pause => "pause",
            Self::Resume => "resume",
            Self::Stop { .. } => "stop",
            Self::Shutdown => "shutdown",
            Self::Reset => "reset",
        }
    }

    pub(crate) fn is_stop(&self) -> bool {
        matches!(self, Self::Stop { .. })
    }

    pub(crate) fn is_shutdown(&self) -> bool {
        matches!(self, Self::Shutdown)
    }

    pub(crate) fn is_native_owner_stop(&self) -> bool {
        matches!(self, Self::NativeOwnerStop)
    }

    pub(crate) fn is_mutating_probe(&self) -> bool {
        matches!(
            self,
            Self::ProbeLoad { .. }
                | Self::ProbeRun { .. }
                | Self::LoadDataset { .. }
                | Self::PrepareOrientedImage { .. }
                | Self::PrepareNormalizedMask { .. }
                | Self::Preview { .. }
                | Self::NativeOwnerStart { .. }
        )
    }

    pub(crate) fn validate(&self, limits: &SessionLimits) -> Result<(), DomainError> {
        match self {
            Self::ProbeLoad { label } => check_label(label, limits),
            Self::ProbeRun { steps } => {
                if *steps == 0 {
                    return Err(DomainError::try_new(
                        ErrorCode::ValueOutOfRange,
                        "probe run steps must be > 0",
                    )
                    .expect("message")
                    .with_context(ContextKey::Field, "steps")
                    .expect("field")
                    .with_context(ContextKey::Expected, "> 0")
                    .expect("expected")
                    .with_context(ContextKey::Actual, "0")
                    .expect("actual"));
                }
                Ok(())
            }
            Self::LoadDataset {
                path,
                recon_dir,
                eval_mode,
                split,
            } => {
                crate::bound::check_image_path(path)?;
                crate::bound::check_recon_dir(recon_dir)?;
                crate::bound::check_load_dataset_enum("eval_mode", eval_mode)?;
                crate::bound::check_load_dataset_enum("split", split)?;
                match eval_mode.as_str() {
                    "all" | "fraction" | "interval" | "filename" => {}
                    _ => {
                        return Err(DomainError::try_new(
                            ErrorCode::InvalidArgument,
                            "unknown eval_mode (expected all|fraction|interval|filename)",
                        )
                        .expect("message")
                        .with_context(ContextKey::Field, "eval_mode")
                        .expect("field"));
                    }
                }
                match split.as_str() {
                    "train" | "eval" | "all" => {}
                    _ => {
                        return Err(DomainError::try_new(
                            ErrorCode::InvalidArgument,
                            "unknown split (expected train|eval|all)",
                        )
                        .expect("message")
                        .with_context(ContextKey::Field, "split")
                        .expect("field"));
                    }
                }
                let _ = limits;
                Ok(())
            }
            Self::PrepareOrientedImage {
                path, orientation, ..
            } => {
                crate::bound::check_image_path(path)?;
                if let Some(o) = orientation {
                    spirula_io::ExifOrientation::from_u8(*o).map(|_| ())?;
                }
                Ok(())
            }
            Self::PrepareNormalizedMask {
                path,
                dst_w,
                dst_h,
                orientation,
                ..
            } => {
                crate::bound::check_image_path(path)?;
                spirula_io::ExifOrientation::from_u8(*orientation).map(|_| ())?;
                spirula_io::ensure_pixel_budget(*dst_w, *dst_h)?;
                Ok(())
            }
            Self::Preview {
                request_path,
                output_path,
            } => {
                crate::bound::check_image_path(request_path)?;
                crate::bound::check_image_path(output_path)?;
                Ok(())
            }
            Self::NativeOwnerStart {
                dataset_path,
                max_steps,
                session_tag,
                ..
            } => {
                crate::bound::check_image_path(dataset_path)?;
                check_label(session_tag, limits)?;
                if *max_steps == 0 {
                    return Err(DomainError::try_new(
                        ErrorCode::ValueOutOfRange,
                        "native owner max_steps must be > 0",
                    )
                    .expect("message")
                    .with_context(ContextKey::Field, "max_steps")
                    .expect("field")
                    .with_context(ContextKey::Expected, "> 0")
                    .expect("expected")
                    .with_context(ContextKey::Actual, "0")
                    .expect("actual"));
                }
                Ok(())
            }
            Self::NativeOwnerStop => Ok(()),
            _ => Ok(()),
        }
    }

    /// Approximate retained size for history byte accounting.
    pub(crate) fn approx_bytes(&self) -> usize {
        match self {
            Self::ProbeLoad { label } => 16 + label.len(),
            Self::ProbeRun { .. } => 16,
            Self::LoadDataset {
                path,
                recon_dir,
                eval_mode,
                split,
            } => 32 + path.len() + recon_dir.len() + eval_mode.len() + split.len(),
            Self::PrepareOrientedImage { path, .. } => 24 + path.len(),
            Self::PrepareNormalizedMask { path, .. } => 40 + path.len(),
            Self::Preview {
                request_path,
                output_path,
            } => 32 + request_path.len() + output_path.len(),
            Self::NativeOwnerStart {
                dataset_path,
                session_tag,
                ..
            } => 40 + dataset_path.len() + session_tag.len(),
            Self::NativeOwnerStop => 12,
            Self::Stop { .. } => 12,
            Self::Pause | Self::Resume | Self::Shutdown | Self::Reset => 8,
        }
    }
}

/// Immediate admission result. Callers never block on work.
#[derive(Debug)]
pub enum SubmitOutcome {
    Accepted { id: CommandId },
    Rejected { error: DomainError },
}
