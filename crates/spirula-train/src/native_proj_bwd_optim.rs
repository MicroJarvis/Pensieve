//! FT6 / S11.2: fused projection-bwd+optim execution variant.
//!
//! Reference pin `9a24f09927944a795e7ba1bd8243a625bf419479`:
//! - `TrainerCore.cpp:629` copies `use_fused_proj_bwd_optim` into step config.
//! - `EngineTrainStep.cpp:154–159` arms the fused flag and disables block-wise
//!   grad quantization when fused (FPBO already avoids fp32 world grads).
//! - `EngineLoss.cpp:24–49,307–311`: fused skips world-grad buffers for 3dgs
//!   and stashes screen-space `v_splats_s` instead of running
//!   `projection_*_backward`.
//! - `EngineOptim.cpp:342–552`: fused calls
//!   `engine_fused_proj_bwd_optim_step` (FPBO kernel); non-fused runs
//!   projection bwd then `fused_optim_3dgs_geometry` / Adam.
//! - `EngineDataManager.cpp:109–155` may rewrite fused/split_batch at step
//!   time when both are on; Rust keeps the requested flags truthful and does
//!   not silently flip them.
//!
//! By default accept requested `fused=true` and
//! execute the explicit split path (projection VJP, then optimizer). For
//! working FP32 3dgs that path is the mathematical equivalent of FPBO when
//! world grads are materialized; it is not a silent config rewrite and does
//! not claim bit-identical FPBO kernel output.

use spirula_core::TrainConfig;

/// Stable id for the Rust-executed projection-bwd+optim implementation.
pub const EXPLICIT_SPLIT_PROJ_BWD_OPTIM: &str = "explicit-split-projection-bwd-optim";

/// Requested fused flag vs the implementation that actually runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjBwdOptimExecutionReport {
    /// Effective `TrainConfig.use_fused_proj_bwd_optim` (never rewritten).
    pub requested_fused: bool,
    /// Implementation id actually used for projection VJP + Adam.
    pub executed: &'static str,
}

impl ProjBwdOptimExecutionReport {
    pub fn requested_label(self) -> &'static str {
        if self.requested_fused {
            "fused"
        } else {
            "split"
        }
    }

    pub fn difference_note(self) -> &'static str {
        if self.requested_fused {
            "requested fused=true (reference FPBO); executed explicit split projection-bwd then optim"
        } else {
            "requested fused=false; executed explicit split projection-bwd then optim"
        }
    }
}

/// Resolve the executed projection-bwd+optim implementation for an admitted
/// working-FP32 owner config. Does not admit quantization or rewrite flags.
pub fn resolve_proj_bwd_optim_execution(config: &TrainConfig) -> ProjBwdOptimExecutionReport {
    ProjBwdOptimExecutionReport {
        requested_fused: config.use_fused_proj_bwd_optim,
        // Admission and Started precede the first resident slot. A warm step
        // can only select an experiment during a diagnostic capture.
        executed: EXPLICIT_SPLIT_PROJ_BWD_OPTIM,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c10_q1_start_is_split_before_resident_admission() {
        let report = resolve_proj_bwd_optim_execution(&TrainConfig {
            quantization_level: 1,
            use_fused_proj_bwd_optim: true,
            ..Default::default()
        });
        assert!(report.requested_fused);
        assert_eq!(report.executed, EXPLICIT_SPLIT_PROJ_BWD_OPTIM);
        assert!(!report.difference_note().contains("timing"));
    }

    #[test]
    fn fused_request_keeps_flag_and_reports_explicit_split() {
        let cfg = TrainConfig {
            use_fused_proj_bwd_optim: true,
            quantization_level: 0,
            ..Default::default()
        };
        let report = resolve_proj_bwd_optim_execution(&cfg);
        assert!(report.requested_fused);
        assert_eq!(report.requested_label(), "fused");
        assert_eq!(report.executed, EXPLICIT_SPLIT_PROJ_BWD_OPTIM);
        assert!(cfg.use_fused_proj_bwd_optim);
        assert!(report.difference_note().contains("fused=true"));
    }

    #[test]
    fn split_request_reports_same_execution_id() {
        let cfg = TrainConfig {
            use_fused_proj_bwd_optim: false,
            ..Default::default()
        };
        let report = resolve_proj_bwd_optim_execution(&cfg);
        assert!(!report.requested_fused);
        assert_eq!(report.requested_label(), "split");
        assert_eq!(report.executed, EXPLICIT_SPLIT_PROJ_BWD_OPTIM);
    }
}
