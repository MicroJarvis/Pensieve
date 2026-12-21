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
//! The level-1 B1 resident path keeps screen cotangents and runs projection VJP
//! plus Adam in one native update dispatch. FP32 and unsupported owners keep
//! the explicit split path. The requested config remains unchanged in either
//! case.

use spirula_core::TrainConfig;

/// Stable id for the Rust-executed projection-bwd+optim implementation.
pub const EXPLICIT_SPLIT_PROJ_BWD_OPTIM: &str = "explicit-split-projection-bwd-optim";
pub const FUSED_PROJ_BWD_OPTIM: &str = "fused-projection-bwd-optim";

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
            "requested fused=true (reference FPBO); executed resident fused projection-bwd plus optim"
        } else {
            "requested fused=false; executed explicit split projection-bwd then optim"
        }
    }
}

/// Resolve the production projection-bwd+optim implementation for an admitted
/// owner config. Level-1 fused B1 uses the resident fused dispatch.
pub fn resolve_proj_bwd_optim_execution(config: &TrainConfig) -> ProjBwdOptimExecutionReport {
    ProjBwdOptimExecutionReport {
        requested_fused: config.use_fused_proj_bwd_optim,
        executed: if config.quantization_level == 1 && config.use_fused_proj_bwd_optim {
            FUSED_PROJ_BWD_OPTIM
        } else {
            EXPLICIT_SPLIT_PROJ_BWD_OPTIM
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn level1_fused_request_selects_resident_fpbo_execution() {
        let cfg = TrainConfig {
            use_fused_proj_bwd_optim: true,
            quantization_level: 1,
            ..Default::default()
        };
        let report = resolve_proj_bwd_optim_execution(&cfg);
        assert!(report.requested_fused);
        assert_eq!(report.executed, FUSED_PROJ_BWD_OPTIM);
    }
}
