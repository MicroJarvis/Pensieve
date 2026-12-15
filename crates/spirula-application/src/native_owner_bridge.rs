//! Opt-in application/session bridge for bounded [`NativeModelOwnerStep`] runs.
//!
//! Owns run lifecycle and typed progress/terminal events. `spirula-train`
//! owns model/loss/update. Does not replace the historical
//! [`spirula_train::TrainingWorker`] path or create a second session state
//! machine — callers (CLI/UI) feed terminal outcomes into the existing
//! application owner. Path-based entry
//! [`run_native_owner_bridge_from_dataset`] keeps IO/GPU behind this crate.
use std::path::{Path, PathBuf};
use std::time::Instant;

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext, GpuWorkCounters};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_dataset_budgeted};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeFixedViewEval, NativeModelOwnerBudgets,
    NativeModelOwnerStepResult, NativeTrainingWorker, NativeTrainingWorkerBackend,
    ProjBwdOptimExecutionReport, ResidentFallbackReason, TrainPlan, TrainPlanRequest,
    configured_native_refinement_active, preflight_native_training_worker,
    resolve_proj_bwd_optim_execution, resolve_train_plan,
};

use crate::native_train_artifacts::{
    HeldOutEvaluation, NativeTrainArtifacts, emit_gpu_stage_timing, eval_storage_error, model_hex,
};

/// Versioned bridge contract (not a TrainPlan schema).
///
/// v5 adds truthful fused requested vs executed projection-bwd+optim fields on
/// [`NativeOwnerBridgeEvent::Started`] (FT6 / S11.2).
pub const NATIVE_OWNER_BRIDGE_CONTRACT: &str = "native-owner-session-bridge-v5";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeGpuStepWork {
    pub transfers: GpuWorkCounters,
    pub pipeline_hits: u64,
    pub pipeline_misses: u64,
    pub pipeline_build_ns: u64,
    pub retained_optimizer_device_bytes: u64,
}

impl NativeGpuStepWork {
    fn json(self) -> String {
        let GpuWorkCounters {
            upload_bytes,
            readback_bytes,
            submissions,
            waits,
            readback_maps,
        } = self.transfers;
        format!(
            "{{\"upload_bytes\":{upload_bytes},\"readback_bytes\":{readback_bytes},\"submissions\":{submissions},\"waits\":{waits},\"readback_maps\":{readback_maps},\"pipeline_hits\":{},\"pipeline_misses\":{},\"pipeline_build_ns\":{},\"retained_optimizer_device_bytes\":{}}}",
            self.pipeline_hits,
            self.pipeline_misses,
            self.pipeline_build_ns,
            self.retained_optimizer_device_bytes
        )
    }
}

#[cfg(test)]
thread_local! {
    static EVAL_FAULT: std::cell::Cell<u8> = const {std::cell::Cell::new(0)};
    static EVAL_PENDING_BEFORE_SETTLE: std::cell::Cell<u64> = const {std::cell::Cell::new(0)};
    static EVAL_PENDING_AFTER_SETTLE: std::cell::Cell<u64> = const {std::cell::Cell::new(0)};
}

pub(crate) fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("native owner bridge error")
        .with_context(ContextKey::Field, field)
        .expect("native owner bridge field")
}

/// Execution backend for one bridge run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeOwnerBridgeMode {
    /// Real GPU path through the application-owned context open.
    Gpu,
    /// Host/CPU algebra path for synthetic lifecycle tests (optional device bias omitted).
    Cpu,
}

/// Already-admitted inputs for an opt-in native owner run.
#[derive(Clone, Debug)]
pub struct NativeOwnerBridgeRequest {
    pub plan: TrainPlan,
    pub prepared: PreparedDataset,
    pub config: TrainConfig,
    /// Positive and at most `plan.resolved.iterations`.
    pub max_steps: u64,
    pub budgets: NativeModelOwnerBudgets,
    pub loader: BoundedLoaderConfig,
}

/// Typed bridge events. Progress is emitted only after owner commit.
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "Inline metrics keep transcript slots fallibly preallocated without a separate Box allocation"
)]
pub enum NativeOwnerBridgeEvent {
    Started {
        contract: &'static str,
        plan_digest: String,
        prepared_digest: String,
        max_steps: u64,
        mode: NativeOwnerBridgeMode,
        /// Effective `use_fused_proj_bwd_optim` label (`fused` / `split`).
        proj_bwd_optim_requested: &'static str,
        /// Implementation actually run (explicit split path for FT6 FP32).
        proj_bwd_optim_executed: &'static str,
        /// Short difference note when requested fused uses split execution.
        proj_bwd_optim_note: &'static str,
    },
    StepCommitted {
        step_index: u64,
        frame_index: usize,
        frame_indices: Vec<usize>,
        epoch: u64,
        cursor: usize,
        loss: f64,
        splats: u64,
        active_sh: i32,
        elapsed_ms: u64,
        gpu_work: Option<NativeGpuStepWork>,
        /// Additive reason why a GPU step used the staged owner path.
        resident_fallback_reason: Option<ResidentFallbackReason>,
    },
    /// One requested held-out view at the actual final committed endpoint.
    /// No image payload is retained. This remains a restricted diagnostic.
    Evaluated {
        result: NativeFixedViewEval,
        training_elapsed_ms: u64,
        eval_elapsed_ms: u64,
    },
    HeldOutEvaluated {
        evaluation: HeldOutEvaluation,
    },
    ArtifactSaved {
        steps_committed: u64,
        model_identity: spirula_render::NativeModelIdentity,
        path: PathBuf,
        save_elapsed_ms: u64,
    },
    Failed {
        after_steps: u64,
        error: DomainError,
    },
    Cancelled {
        after_steps: u64,
    },
    Finished {
        steps_committed: u64,
        elapsed_ms: u64,
    },
    /// Setup-host admission only (formal configured route). Emitted after the
    /// final setup admission that includes measured plan/config payload, and
    /// before model allocation / Started. Not a full lifecycle contract.
    SetupAdmitted {
        setup_peak_bytes: u64,
        allowed_host_bytes: u64,
        allowed_device_bytes: u64,
        prepared_input_bytes: u64,
        plan_config_bytes: u64,
        /// Formal outer effective_config clone retained across the bridge.
        outer_config_bytes: u64,
        model_initialization_peak_bytes: u64,
        model_retained_bytes: u64,
        optimizer_retained_bytes: u64,
        lifecycle_retained_bytes: u64,
        sampler_peak_bytes: u64,
        trace_sink_bytes: u64,
        /// Level-1 packed retained between steps (0 for quantization_level=0).
        level1_packed_retained_bytes: u64,
        /// Candidate packed allocation staged beside live packed (0 for q0).
        level1_packed_candidate_bytes: u64,
        /// Peak for live packed + candidate + tile staging (excludes FP32 owners).
        level1_packed_peak_bytes: u64,
        /// Physical-capacity FP32 model/optimizer buffers still retained for split update.
        fp32_full_capacity_buffers_retained: bool,
        /// User `cap_max` retained in the effective config / digest.
        logical_cap_max: u64,
        /// Physical model/optimizer/packed row count after growth-disabled q1 fit.
        allocated_capacity: u64,
        /// True when q1 + refine_every=0 sized physical rows to initialized count.
        growth_disabled_q1_physical_fit: bool,
    },
}

impl NativeOwnerBridgeEvent {
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Failed { .. } | Self::Cancelled { .. } | Self::Finished { .. }
        )
    }

    /// Stable JSON line. Serialization allocations are outside the run payload
    /// budget; no prediction/GT pixels enter these events.
    pub fn json_line(&self) -> String {
        match self {
            Self::Started {
                contract,
                plan_digest,
                prepared_digest,
                max_steps,
                mode,
                proj_bwd_optim_requested,
                proj_bwd_optim_executed,
                proj_bwd_optim_note,
            } => format!(
                "{{\"event\":\"Started\",\"contract\":\"{}\",\"plan_digest\":\"{}\",\"prepared_digest\":\"{}\",\"max_steps\":{},\"mode\":\"{}\",\"proj_bwd_optim_requested\":\"{}\",\"proj_bwd_optim_executed\":\"{}\",\"proj_bwd_optim_note\":\"{}\"}}\n",
                json_escape(contract),
                json_escape(plan_digest),
                json_escape(prepared_digest),
                max_steps,
                match mode {
                    NativeOwnerBridgeMode::Gpu => "Gpu",
                    NativeOwnerBridgeMode::Cpu => "Cpu",
                },
                json_escape(proj_bwd_optim_requested),
                json_escape(proj_bwd_optim_executed),
                json_escape(proj_bwd_optim_note),
            ),
            Self::StepCommitted {
                step_index,
                frame_index,
                frame_indices,
                epoch,
                cursor,
                loss,
                splats,
                active_sh,
                elapsed_ms,
                gpu_work,
                resident_fallback_reason,
            } => format!(
                "{{\"event\":\"StepCommitted\",\"step_index\":{step_index},\"frame_index\":{frame_index},\"frame_indices\":{frame_indices:?},\"epoch\":{epoch},\"cursor\":{cursor},\"loss\":{},\"splats\":{splats},\"active_sh\":{active_sh},\"elapsed_ms\":{elapsed_ms},\"gpu_work\":{},\"resident_fallback_reason\":{}}}\n",
                json_number(*loss),
                gpu_work.map_or_else(|| "null".into(), NativeGpuStepWork::json),
                resident_fallback_reason.map_or_else(
                    || "null".into(),
                    |reason| format!("\"{}\"", reason.as_str())
                ),
            ),
            Self::Failed { after_steps, error } => format!(
                "{{\"event\":\"Failed\",\"after_steps\":{after_steps},\"code\":\"{}\",\"message\":\"{}\"}}\n",
                json_escape(error.code().as_str()),
                json_escape(error.message())
            ),
            Self::HeldOutEvaluated { evaluation } => evaluation.json_line(),
            Self::ArtifactSaved {
                steps_committed,
                model_identity,
                path,
                save_elapsed_ms,
            } => format!(
                "{{\"event\":\"ArtifactSaved\",\"kind\":\"model-ply\",\"steps_committed\":{steps_committed},\"model_digest\":\"{}\",\"path\":\"{}\",\"save_elapsed_ms\":{save_elapsed_ms}}}\n",
                model_hex(*model_identity),
                json_escape(&path.to_string_lossy())
            ),
            Self::Evaluated {
                result,
                training_elapsed_ms,
                eval_elapsed_ms,
            } => {
                let model: String = result
                    .model_identity
                    .as_bytes()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                let frame_name = result
                    .metrics
                    .per_image
                    .first()
                    .map_or("", |m| m.frame_id.as_str());
                let psnr = if result.metrics.scene_psnr.is_positive_infinity() {
                    "\"+Infinity\"".into()
                } else {
                    json_number(result.metrics.scene_psnr.as_f64())
                };
                let [fx, fy, cx, cy] = result.camera.intrinsics();
                let rotation = result.camera.pose().rotation();
                let translation = result.camera.pose().translation();
                format!(
                    "{{\"event\":\"Evaluated\",\"diagnostic\":\"native-fixed-view-v1\",\"prepared_digest\":\"{}\",\"plan_digest\":\"{}\",\"model_digest\":\"{model}\",\"logical_step\":{},\"steps_committed\":{},\"frame_index\":{},\"image_id\":{},\"frame_id\":\"{}\",\"sh_degree\":{},\"width\":{},\"height\":{},\"intrinsics\":[{fx},{fy},{cx},{cy}],\"rotation_column_major\":{:?},\"translation\":{:?},\"psnr\":{psnr},\"training_elapsed_ms\":{training_elapsed_ms},\"eval_elapsed_ms\":{eval_elapsed_ms},\"host_peak_bound_bytes\":{},\"gpu_peak_bound_bytes\":{}}}\n",
                    json_escape(&result.prepared_digest),
                    json_escape(&result.plan_digest),
                    result.logical_step,
                    result.committed_trace_steps,
                    result.frame_index,
                    result.image_id,
                    json_escape(frame_name),
                    result.sh_degree,
                    result.camera.width(),
                    result.camera.height(),
                    rotation.as_slice(),
                    translation.as_slice(),
                    result.host_peak_bound_bytes,
                    result.gpu_peak_bound_bytes
                )
            }
            Self::Cancelled { after_steps } => {
                format!("{{\"event\":\"Cancelled\",\"after_steps\":{after_steps}}}\n")
            }
            Self::Finished {
                steps_committed,
                elapsed_ms,
            } => format!(
                "{{\"event\":\"Finished\",\"steps_committed\":{steps_committed},\"elapsed_ms\":{elapsed_ms}}}\n"
            ),
            Self::SetupAdmitted {
                setup_peak_bytes,
                allowed_host_bytes,
                allowed_device_bytes,
                prepared_input_bytes,
                plan_config_bytes,
                outer_config_bytes,
                model_initialization_peak_bytes,
                model_retained_bytes,
                optimizer_retained_bytes,
                lifecycle_retained_bytes,
                sampler_peak_bytes,
                trace_sink_bytes,
                level1_packed_retained_bytes,
                level1_packed_candidate_bytes,
                level1_packed_peak_bytes,
                fp32_full_capacity_buffers_retained,
                logical_cap_max,
                allocated_capacity,
                growth_disabled_q1_physical_fit,
            } => format!(
                "{{\"event\":\"SetupAdmitted\",\"setup_peak_bytes\":{setup_peak_bytes},\"allowed_host_bytes\":{allowed_host_bytes},\"allowed_device_bytes\":{allowed_device_bytes},\"prepared_input_bytes\":{prepared_input_bytes},\"plan_config_bytes\":{plan_config_bytes},\"outer_config_bytes\":{outer_config_bytes},\"model_initialization_peak_bytes\":{model_initialization_peak_bytes},\"model_retained_bytes\":{model_retained_bytes},\"optimizer_retained_bytes\":{optimizer_retained_bytes},\"lifecycle_retained_bytes\":{lifecycle_retained_bytes},\"sampler_peak_bytes\":{sampler_peak_bytes},\"trace_sink_bytes\":{trace_sink_bytes},\"level1_packed_retained_bytes\":{level1_packed_retained_bytes},\"level1_packed_candidate_bytes\":{level1_packed_candidate_bytes},\"level1_packed_peak_bytes\":{level1_packed_peak_bytes},\"fp32_full_capacity_buffers_retained\":{fp32_full_capacity_buffers_retained},\"logical_cap_max\":{logical_cap_max},\"allocated_capacity\":{allocated_capacity},\"growth_disabled_q1_physical_fit\":{growth_disabled_q1_physical_fit}}}\n"
            ),
        }
    }
}

/// Application-owned terminal for the run. Session maps this into its owner.
#[derive(Debug)]
pub enum NativeOwnerBridgeTerminal {
    Finished {
        steps_committed: u64,
    },
    Cancelled {
        steps_committed: u64,
    },
    Failed {
        steps_committed: u64,
        error: DomainError,
    },
}

#[derive(Debug)]
pub struct NativeOwnerBridgeReport {
    pub contract: &'static str,
    pub terminal: NativeOwnerBridgeTerminal,
    pub events: Vec<NativeOwnerBridgeEvent>,
}

/// Preflight request bounds without constructing the owner or opening GPU.
pub fn preflight_native_owner_bridge(
    request: &NativeOwnerBridgeRequest,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    preflight_native_training_worker(
        &request.plan,
        &request.prepared,
        &request.config,
        &request.budgets,
        request.max_steps,
        cancel,
    )
}

/// Run a bounded opt-in native owner loop. Emits typed events; progress only
/// after owner commit. Returns a terminal owned by the application caller.
pub fn run_native_owner_bridge(
    request: NativeOwnerBridgeRequest,
    mode: NativeOwnerBridgeMode,
    cancel: &CancelToken,
    on_event: impl FnMut(&NativeOwnerBridgeEvent),
) -> Result<NativeOwnerBridgeReport, DomainError> {
    run_bridge_inner(request, mode, None, None, cancel, on_event)
}

/// Same owner loop, with one explicit held-out diagnostic before Finished.
/// Unsupported eval config/split/budget rejects before the first training step.
pub fn run_native_owner_bridge_with_eval(
    request: NativeOwnerBridgeRequest,
    mode: NativeOwnerBridgeMode,
    eval_index: usize,
    cancel: &CancelToken,
    on_event: impl FnMut(&NativeOwnerBridgeEvent),
) -> Result<NativeOwnerBridgeReport, DomainError> {
    run_bridge_inner(request, mode, Some(eval_index), None, cancel, on_event)
}

pub(crate) fn run_native_owner_bridge_with_artifacts(
    request: NativeOwnerBridgeRequest,
    mode: NativeOwnerBridgeMode,
    diagnostic_eval_index: Option<usize>,
    output_directory: &Path,
    cancel: &CancelToken,
    on_event: impl FnMut(&NativeOwnerBridgeEvent),
) -> Result<NativeOwnerBridgeReport, DomainError> {
    run_bridge_inner(
        request,
        mode,
        diagnostic_eval_index,
        Some(output_directory),
        cancel,
        on_event,
    )
}

fn run_bridge_inner(
    mut request: NativeOwnerBridgeRequest,
    mode: NativeOwnerBridgeMode,
    eval_index: Option<usize>,
    output_directory: Option<&Path>,
    cancel: &CancelToken,
    mut on_event: impl FnMut(&NativeOwnerBridgeEvent),
) -> Result<NativeOwnerBridgeReport, DomainError> {
    preflight_native_owner_bridge(&request, cancel)?;
    let started = Instant::now();
    let mut artifacts =
        output_directory.map(|directory| NativeTrainArtifacts::new(directory, &request.config));
    let dataset = request.prepared.dataset();
    let common_eval = artifacts.is_some() && eval_index.is_none() && !dataset.split.eval.is_empty();
    let saves = artifacts
        .as_ref()
        .map_or(0, |artifacts| artifacts.save_count(request.max_steps));
    let refinement_configured = configured_native_refinement_active(&request.config);
    let refinement_config = request.config.clone();
    let artifact_bytes = if let Some(artifacts) = artifacts.as_ref() {
        artifacts
            .retained_path_bound()
            .checked_mul(saves.checked_add(1).ok_or_else(eval_storage_error)?)
            .and_then(|paths| paths.checked_add(if saves > 0 { 16 * 1024 } else { 0 }))
            .ok_or_else(eval_storage_error)?
    } else {
        0
    };
    // Bound transcript retention before starting, rather than growing a Vec
    // throughout an arbitrarily long run. Borrowed dataset and callbacks/JSON
    // have their existing separate ownership boundaries.
    let count = usize::try_from(request.max_steps)
        .ok()
        .and_then(|n| n.checked_add(3))
        .and_then(|n| n.checked_add(usize::try_from(saves).ok()?))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "events",
                "event count overflow",
            )
        })?;
    let prepared_input_bytes = request.prepared.retained_owned_payload_bytes(cancel)?;
    if prepared_input_bytes > request.budgets.max_host_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "prepared_input_bytes",
            format!(
                "prepared input {prepared_input_bytes} exceeds host budget {}",
                request.budgets.max_host_bytes
            ),
        ));
    }
    let plan_config_bytes = spirula_train::native_owner_plan_config_payload_bytes(
        &request.plan,
        &request.config,
        &request.prepared.identity().digest,
        cancel,
    )?;
    let host_after_input = request.budgets.max_host_bytes - prepared_input_bytes;
    let batch_host = host_after_input
        .checked_sub(plan_config_bytes)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "plan_config_bytes",
                format!(
                    "plan/config/digest payload {plan_config_bytes} exceeds host remainder \
                 {host_after_input} after prepared input {prepared_input_bytes}"
                ),
            )
        })?;
    let batch = spirula_train::resolve_native_train_batch_size(
        request.prepared.dataset(),
        &request.config,
        batch_host,
        cancel,
    )?
    .min(request.prepared.dataset().split.train.len());
    let source_bytes = usize::try_from(request.max_steps)
        .ok()
        .and_then(|n| n.checked_mul(batch))
        .and_then(|n| n.checked_mul(std::mem::size_of::<usize>()))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "events",
                "batch source transcript overflow",
            )
        })?;
    let event_bytes = count
        .checked_mul(std::mem::size_of::<NativeOwnerBridgeEvent>())
        .and_then(|n| n.checked_add(source_bytes))
        .and_then(|n| n.checked_add(request.plan.digest.len()))
        .and_then(|n| n.checked_add(request.prepared.identity().digest.len()))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "events",
                "event payload overflow",
            )
        })? as u64;
    let event_bytes = event_bytes
        .checked_add(artifact_bytes)
        .ok_or_else(eval_storage_error)?;
    request.budgets.max_host_bytes = request
        .budgets
        .max_host_bytes
        .checked_sub(event_bytes)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "events",
                "transcript exceeds run host budget",
            )
        })?;
    let mut events = Vec::new();
    events.try_reserve_exact(count).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "events",
            "event transcript reserve failed",
        )
    })?;
    if events.capacity() != count {
        return Err(err(
            ErrorCode::AllocationFailed,
            "events",
            "actual event capacity exceeds admitted bound",
        ));
    }
    let mut emit = |event: NativeOwnerBridgeEvent| {
        on_event(&event);
        events.push(event);
    };

    let copy_identity = |value: &str| -> Result<String, DomainError> {
        let mut out = String::new();
        out.try_reserve_exact(value.len()).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "events",
                "started identity reserve failed",
            )
        })?;
        if out.capacity() != value.len() {
            return Err(err(
                ErrorCode::AllocationFailed,
                "events",
                "started identity exceeds bound",
            ));
        }
        out.push_str(value);
        Ok(out)
    };
    let proj_bwd = resolve_proj_bwd_optim_execution(&request.config);
    let quantization = request.config.quantization_level;
    let diagnostic_timing = artifacts.is_some()
        && std::env::var("SPIRULA_GPU_STAGE_TIMING").is_ok_and(|value| value == "1");
    emit(started_event(
        copy_identity(&request.plan.digest)?,
        copy_identity(&request.prepared.identity().digest)?,
        request.max_steps,
        mode,
        proj_bwd,
    ));

    let mut worker = match NativeTrainingWorker::try_new(
        request.plan,
        request.config,
        request.prepared,
        request.loader,
        request.budgets,
        request.max_steps,
        cancel,
    ) {
        Ok(worker) => worker,
        Err(error) if error.code() == ErrorCode::Canceled => {
            emit(NativeOwnerBridgeEvent::Cancelled { after_steps: 0 });
            return Ok(NativeOwnerBridgeReport {
                contract: NATIVE_OWNER_BRIDGE_CONTRACT,
                terminal: NativeOwnerBridgeTerminal::Cancelled { steps_committed: 0 },
                events,
            });
        }
        Err(error) => {
            emit(NativeOwnerBridgeEvent::Failed {
                after_steps: 0,
                error: error.without_source(),
            });
            return Ok(NativeOwnerBridgeReport {
                contract: NATIVE_OWNER_BRIDGE_CONTRACT,
                terminal: NativeOwnerBridgeTerminal::Failed {
                    steps_committed: 0,
                    error,
                },
                events,
            });
        }
    };

    // Refinement is part of the default worker lifecycle when the configured
    // score/reduction path is supported. Diagnostic bridge tests may exercise
    // older unsupported score combinations, so leave those paths unchanged.
    // Active refinement includes positive MCMC noise even with refine_every=0;
    // the same owner admission must apply so noise is not silently dropped.
    if refinement_configured {
        match spirula_train::admit_configured_native_refinement_batch(&refinement_config, 1) {
            Ok(()) => worker.enable_configured_refinement()?,
            Err(_error) if output_directory.is_none() => {}
            Err(error) => return Err(error),
        }
    }

    let eval_indices: &[usize] = if common_eval {
        &worker.owner().dataset().split.eval
    } else {
        eval_index.as_slice()
    };
    let admission = (|| {
        let budget = match artifacts.as_ref().filter(|_| common_eval) {
            Some(artifacts) => {
                artifacts
                    .admit_eval_result(worker.owner(), request.budgets, cancel)?
                    .view_budget
            }
            None => request.budgets,
        };
        eval_indices.iter().try_for_each(|&index| {
            let owner = worker.owner();
            let bounds = if common_eval {
                owner.common_view_bounds(index, cancel)
            } else {
                owner.fixed_view_bounds(index, cancel)
            }?;
            if bounds.host_peak_bytes > budget.max_host_bytes
                || (mode == NativeOwnerBridgeMode::Gpu
                    && bounds.gpu_peak_bytes > budget.max_gpu_bytes)
            {
                Err(err(
                    ErrorCode::AllocationFailed,
                    "eval_bytes",
                    format!(
                        "initial owner eval bound exceeds run budget \
                         (host_peak={} gpu_peak={} max_host={} max_gpu={} \
                         loader_payload={} operation_host={})",
                        bounds.host_peak_bytes,
                        bounds.gpu_peak_bytes,
                        budget.max_host_bytes,
                        budget.max_gpu_bytes,
                        bounds.loader_payload_bytes,
                        bounds.operation_host_bytes,
                    ),
                ))
            } else {
                Ok(())
            }
        })
    })()
    .and_then(|()| {
        if saves > 0 {
            let layout = worker.owner().model().layout();
            // Capacity is an upper bound when staged refinement is active;
            // noise-only runs do not grow merely because this bound is used.
            let max_saved_rows = if refinement_configured {
                layout.capacity()
            } else {
                layout.count()
            };
            spirula_io::native_splat_ply_file_bytes(max_saved_rows, layout.basis())?;
        }
        if (saves > 0 || common_eval)
            && let Some(artifacts) = artifacts.as_mut()
        {
            artifacts.ensure_directory(cancel)?;
        }
        Ok(())
    });
    if let Err(error) = admission {
        let terminal = if error.code() == ErrorCode::Canceled {
            emit(NativeOwnerBridgeEvent::Cancelled { after_steps: 0 });
            NativeOwnerBridgeTerminal::Cancelled { steps_committed: 0 }
        } else {
            emit(NativeOwnerBridgeEvent::Failed {
                after_steps: 0,
                error: error.without_source(),
            });
            NativeOwnerBridgeTerminal::Failed {
                steps_committed: 0,
                error,
            }
        };
        return Ok(NativeOwnerBridgeReport {
            contract: NATIVE_OWNER_BRIDGE_CONTRACT,
            terminal,
            events,
        });
    }

    let mut ctx = match mode {
        NativeOwnerBridgeMode::Gpu => {
            let mut capabilities = CapabilityRequest::diagnose_default();
            if artifacts.is_some() && !diagnostic_timing {
                capabilities
                    .optional_features
                    .retain(|id| *id != spirula_gpu::CapabilityId::TimestampQuery);
            }
            match GpuContext::open(&capabilities) {
                Ok(ctx) => {
                    if ctx.resource_accounting().current_bytes != 0 {
                        let error = err(
                            ErrorCode::InvalidState,
                            "device_bytes",
                            "GPU context must start the bridge at zero accounted bytes",
                        );
                        emit(NativeOwnerBridgeEvent::Failed {
                            after_steps: 0,
                            error: error.without_source(),
                        });
                        return Ok(NativeOwnerBridgeReport {
                            contract: NATIVE_OWNER_BRIDGE_CONTRACT,
                            terminal: NativeOwnerBridgeTerminal::Failed {
                                steps_committed: 0,
                                error,
                            },
                            events,
                        });
                    }
                    Some(ctx)
                }
                Err(open_err) => {
                    let error = err(
                        ErrorCode::NoAdapter,
                        "gpu",
                        format!("GPU open failed for native owner bridge: {open_err:?}"),
                    );
                    emit(NativeOwnerBridgeEvent::Failed {
                        after_steps: 0,
                        error: error.without_source(),
                    });
                    return Ok(NativeOwnerBridgeReport {
                        contract: NATIVE_OWNER_BRIDGE_CONTRACT,
                        terminal: NativeOwnerBridgeTerminal::Failed {
                            steps_committed: 0,
                            error,
                        },
                        events,
                    });
                }
            }
        }
        NativeOwnerBridgeMode::Cpu => None,
    };

    if artifacts.is_some() && mode == NativeOwnerBridgeMode::Gpu {
        if std::env::var_os("SPIRULA_RESIDENT_DENSE_PUBLICATION").is_some_and(|value| value == "1")
        {
            worker.enable_gpu_optimizer_residency();
        } else {
            worker.enable_device_only_optimizer_residency();
            worker.enable_device_only_scores();
        }
    }
    let worker_backend = match mode {
        NativeOwnerBridgeMode::Gpu => NativeTrainingWorkerBackend::Gpu,
        NativeOwnerBridgeMode::Cpu => NativeTrainingWorkerBackend::Cpu,
    };

    if diagnostic_timing && let Some(ctx) = ctx.as_mut() {
        ctx.set_diagnostic_capacity(1024);
    }
    let mut periodic_save_ms = 0_u64;
    let terminal = loop {
        if worker.run_complete() {
            let steps_committed = worker.committed_steps();
            let training_elapsed_ms = elapsed_ms(started).saturating_sub(periodic_save_ms);
            let save_final = artifacts
                .as_ref()
                .is_some_and(|artifacts| artifacts.save_due(steps_committed, true));
            if (save_final || common_eval || eval_index.is_some())
                && worker.retained_optimizer_device_bytes() != 0
                && let Some(ctx) = ctx.as_mut()
                && let Err(error) = worker.materialize_gpu_optimizer(ctx, cancel)
            {
                break artifact_error_terminal(error, steps_committed, &mut emit);
            }
            if let Some(artifacts) = artifacts.as_mut() {
                let endpoint = (|| {
                    cancel.check()?;
                    if save_final {
                        emit(artifacts.save(worker.owner(), cancel)?);
                    }
                    cancel.check()?;
                    if common_eval {
                        emit(artifacts.evaluate(
                            worker.owner(),
                            ctx.as_mut(),
                            request.budgets,
                            training_elapsed_ms,
                            cancel,
                        )?);
                    }
                    cancel.check()
                })();
                if let Err(error) = endpoint {
                    break artifact_error_terminal(error, steps_committed, &mut emit);
                }
            }
            if let Some(index) = eval_index {
                let eval_started = Instant::now();
                #[cfg(test)]
                if let Some(ctx) = ctx.as_mut() {
                    match EVAL_FAULT.with(|f| f.replace(0)) {
                        1 => ctx.inject_next_submit_error(),
                        2 => ctx.inject_next_scope_error(
                            spirula_gpu::ScopeErrorInject::OutOfMemory {
                                requested_bytes: Some(4),
                                current_bytes: Some(0),
                                budget_bytes: Some(3),
                            },
                        ),
                        3 => ctx.inject_next_wait_timeout(),
                        _ => {}
                    }
                }
                let result = match ctx.as_mut() {
                    Some(ctx) => {
                        worker
                            .owner()
                            .evaluate_fixed_view_gpu(ctx, index, request.budgets, cancel)
                    }
                    None => worker
                        .owner()
                        .evaluate_fixed_view_cpu(index, request.budgets, cancel),
                };
                match result {
                    Ok(result) => {
                        emit(NativeOwnerBridgeEvent::Evaluated {
                            result,
                            training_elapsed_ms,
                            eval_elapsed_ms: elapsed_ms(eval_started),
                        });
                        if cancel.is_cancelled() {
                            emit(NativeOwnerBridgeEvent::Cancelled {
                                after_steps: steps_committed,
                            });
                            break NativeOwnerBridgeTerminal::Cancelled { steps_committed };
                        }
                    }
                    Err(error) if error.code() == ErrorCode::Canceled => {
                        emit(NativeOwnerBridgeEvent::Cancelled {
                            after_steps: steps_committed,
                        });
                        break NativeOwnerBridgeTerminal::Cancelled { steps_committed };
                    }
                    Err(error) => {
                        emit(NativeOwnerBridgeEvent::Failed {
                            after_steps: steps_committed,
                            error: error.without_source(),
                        });
                        break NativeOwnerBridgeTerminal::Failed {
                            steps_committed,
                            error,
                        };
                    }
                }
            }
            let finished = NativeOwnerBridgeEvent::Finished {
                steps_committed,
                elapsed_ms: elapsed_ms(started),
            };
            emit(finished);
            break NativeOwnerBridgeTerminal::Finished { steps_committed };
        }
        if let Err(error) = cancel.check() {
            let steps_committed = worker.committed_steps();
            let cancelled = NativeOwnerBridgeEvent::Cancelled {
                after_steps: steps_committed,
            };
            emit(cancelled);
            let _ = error;
            break NativeOwnerBridgeTerminal::Cancelled { steps_committed };
        }

        let step_started = Instant::now();
        let step_offset_ns = diagnostic_timing.then(|| (step_started - started).as_nanos());
        let schedule = diagnostic_timing
            .then(|| worker.owner().peek_next_training_schedule(cancel).ok())
            .flatten();
        let before = ctx
            .as_ref()
            .map(|ctx| (ctx.work_counters(), ctx.pipeline_cache_stats()));
        let setup_start = Instant::now();
        let capture_started = artifacts.is_some()
            && ctx
                .as_mut()
                .is_some_and(|ctx| match ctx.start_stage_timing() {
                    Ok(()) => true,
                    Err(error) => {
                        eprintln!("gpu-stage-timing unavailable: {}", error.message());
                        false
                    }
                });
        let setup_ns = setup_start.elapsed().as_nanos();
        let result = worker.execute_step(worker_backend, ctx.as_mut(), None, cancel);

        match result {
            Ok(step) => {
                let steps_committed = worker.committed_steps();
                let splats = worker.owner().model().layout().count() as u64;
                let gpu_work = ctx.as_ref().zip(before).map(|(ctx, (work, pipeline))| {
                    let after = ctx.pipeline_cache_stats();
                    NativeGpuStepWork {
                        transfers: ctx.work_counters().since(work),
                        pipeline_hits: after.hits.saturating_sub(pipeline.hits),
                        pipeline_misses: after.misses.saturating_sub(pipeline.misses),
                        pipeline_build_ns: after
                            .successful_build_ns
                            .saturating_sub(pipeline.successful_build_ns),
                        retained_optimizer_device_bytes: worker.retained_optimizer_device_bytes(),
                    }
                });
                let growth = step.refinement.added != 0 || step.refinement.relocated != 0;
                let committed_loss = step.loss_value;
                emit(step_committed_event(
                    steps_committed,
                    step,
                    splats,
                    step_started,
                    gpu_work,
                    worker.resident_fallback_reason(),
                ));
                if capture_started && let Some(ctx) = ctx.as_mut() {
                    if diagnostic_timing {
                        let (noise, refine_due) =
                            schedule.map_or(("unavailable", "unavailable"), |s| {
                                (
                                    if s.noise.enabled { "true" } else { "false" },
                                    if s.refinement.grows { "true" } else { "false" },
                                )
                            });
                        let offset = step_offset_ns.expect("timing enabled");
                        eprintln!(
                            "gpu-stage-timing step={steps_committed} start_offset_ns={offset} capture_setup_ns={setup_ns} noise={noise} refine_due={refine_due} growth={growth} splats={splats}"
                        );

                        eprintln!(
                            "gpu-stage-timing step={steps_committed} host_model_bytes={} host_optimizer_bytes={}",
                            worker.owner().model().retained_host_bytes(),
                            worker.owner().lifecycle().optimizer().retained_host_bytes(),
                        );
                    }
                    emit_gpu_stage_timing(
                        ctx,
                        steps_committed,
                        crate::native_train_artifacts::StepPath {
                            committed_loss,
                            probe: diagnostic_timing,
                            requested: proj_bwd.requested_label(),
                            quantization,
                            optimizer: worker.retained_optimizer_device_bytes(),
                            target: worker.retained_target_device_bytes(),
                            fallback: worker.resident_fallback_reason().map(|r| r.as_str()),
                        },
                    );
                }
                if let Some(ctx) = ctx.as_ref()
                    && ctx.resource_accounting().active_bytes()
                        != worker.retained_optimizer_device_bytes()
                            + worker.retained_target_device_bytes()
                {
                    let error = err(
                        ErrorCode::Internal,
                        "device_bytes",
                        "unexpected GPU resources retained after committed owner step",
                    );
                    emit(NativeOwnerBridgeEvent::Failed {
                        after_steps: steps_committed,
                        error: error.without_source(),
                    });
                    break NativeOwnerBridgeTerminal::Failed {
                        steps_committed,
                        error,
                    };
                }
                if !worker.run_complete()
                    && let Some(artifacts) = artifacts.as_mut()
                    && artifacts.save_due(steps_committed, false)
                {
                    let save_started = Instant::now();
                    let saved = (|| {
                        if let Some(ctx) = ctx.as_mut() {
                            worker.materialize_gpu_optimizer(ctx, cancel)?;
                        }
                        artifacts.save(worker.owner(), cancel)
                    })();
                    match saved {
                        Ok(event) => emit(event),
                        Err(error) => {
                            break artifact_error_terminal(error, steps_committed, &mut emit);
                        }
                    }
                    periodic_save_ms = periodic_save_ms.saturating_add(elapsed_ms(save_started));
                }
            }
            Err(error) if error.code() == ErrorCode::Canceled => {
                let steps_committed = worker.committed_steps();
                emit(NativeOwnerBridgeEvent::Cancelled {
                    after_steps: steps_committed,
                });
                break NativeOwnerBridgeTerminal::Cancelled { steps_committed };
            }
            Err(error) => {
                let steps_committed = worker.committed_steps();
                emit(NativeOwnerBridgeEvent::Failed {
                    after_steps: steps_committed,
                    error: error.without_source(),
                });
                break NativeOwnerBridgeTerminal::Failed {
                    steps_committed,
                    error,
                };
            }
        }
    };

    drop(worker);
    if let Some(ctx) = ctx.as_mut() {
        ctx.trim_training_buffers();
        // Accepted timeout/cancel may retain submitted resources. They must be
        // settled before dropping this owned context; preserve the original
        // terminal error instead of panicking on an expected failure path.
        #[cfg(test)]
        EVAL_PENDING_BEFORE_SETTLE.with(|cell| cell.set(ctx.resource_accounting().current_bytes));
        if ctx.resource_accounting().current_bytes != 0 {
            let _ = ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)));
        }
        #[cfg(test)]
        EVAL_PENDING_AFTER_SETTLE.with(|cell| cell.set(ctx.resource_accounting().current_bytes));
    }
    drop(ctx);

    debug_assert_eq!(
        events.iter().filter(|e| e.is_terminal()).count(),
        1,
        "bridge must emit exactly one terminal event"
    );

    Ok(NativeOwnerBridgeReport {
        contract: NATIVE_OWNER_BRIDGE_CONTRACT,
        terminal,
        events,
    })
}

fn started_event(
    plan_digest: String,
    prepared_digest: String,
    max_steps: u64,
    mode: NativeOwnerBridgeMode,
    proj_bwd: ProjBwdOptimExecutionReport,
) -> NativeOwnerBridgeEvent {
    NativeOwnerBridgeEvent::Started {
        contract: NATIVE_OWNER_BRIDGE_CONTRACT,
        plan_digest,
        prepared_digest,
        max_steps,
        mode,
        proj_bwd_optim_requested: proj_bwd.requested_label(),
        proj_bwd_optim_executed: proj_bwd.executed,
        proj_bwd_optim_note: proj_bwd.difference_note(),
    }
}

fn step_committed_event(
    step_index: u64,
    step: NativeModelOwnerStepResult,
    splats: u64,
    step_started: Instant,
    gpu_work: Option<NativeGpuStepWork>,
    resident_fallback_reason: Option<ResidentFallbackReason>,
) -> NativeOwnerBridgeEvent {
    NativeOwnerBridgeEvent::StepCommitted {
        step_index,
        frame_index: step.frame_index,
        frame_indices: step.frame_indices,
        epoch: step.sampler_epoch,
        cursor: step.sampler_cursor,
        loss: step.loss_value,
        splats,
        active_sh: step.active_sh,
        elapsed_ms: elapsed_ms(step_started),
        gpu_work,
        resident_fallback_reason,
    }
}

fn artifact_error_terminal(
    error: DomainError,
    steps_committed: u64,
    emit: &mut impl FnMut(NativeOwnerBridgeEvent),
) -> NativeOwnerBridgeTerminal {
    if error.code() == ErrorCode::Canceled {
        emit(NativeOwnerBridgeEvent::Cancelled {
            after_steps: steps_committed,
        });
        NativeOwnerBridgeTerminal::Cancelled { steps_committed }
    } else {
        emit(NativeOwnerBridgeEvent::Failed {
            after_steps: steps_committed,
            error: error.without_source(),
        });
        NativeOwnerBridgeTerminal::Failed {
            steps_committed,
            error,
        }
    }
}

pub(crate) fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

pub(crate) fn json_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn json_number(value: f64) -> String {
    // Keep a compact stable form; avoid NaN/Inf JSON tokens.
    if value.is_finite() {
        format!("{value}")
    } else {
        "null".into()
    }
}

/// Loader/split options for the path-based native-owner entry.
///
/// Two mutually exclusive families:
/// - [`Self::eval_index`]: single-frame diagnostic hold-out (historical).
/// - [`Self::eval_mode`] / [`Self::eval_interval`]: IO-owned COLMAP split
///   (`interval` / `fraction` / `filename` / `all`), applied before prepare.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeOwnerDatasetOptions {
    pub eval_index: Option<usize>,
    pub eval_mode: Option<String>,
    pub eval_interval: Option<i32>,
}

impl NativeOwnerDatasetOptions {
    pub fn validate(&self) -> Result<(), DomainError> {
        let has_index = self.eval_index.is_some();
        let has_mode = self.eval_mode.is_some();
        let has_interval = self.eval_interval.is_some();
        if has_index && (has_mode || has_interval) {
            return Err(err(
                ErrorCode::InvalidArgument,
                "eval",
                "cannot combine --eval-index with --eval-mode/--eval-interval",
            ));
        }
        if let Some(mode) = &self.eval_mode {
            match mode.as_str() {
                "all" | "fraction" | "interval" | "filename" => {}
                _ => {
                    return Err(err(
                        ErrorCode::InvalidArgument,
                        "eval_mode",
                        "unknown eval_mode (expected all|fraction|interval|filename)",
                    ));
                }
            }
        }
        if has_interval {
            let mode = self.eval_mode.as_deref().unwrap_or("");
            if mode != "interval" {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "eval_interval",
                    "--eval-interval requires --eval-mode interval",
                ));
            }
            let interval = self.eval_interval.expect("checked");
            if interval <= 0 {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "eval_interval",
                    "eval_interval must be positive",
                ));
            }
        }
        Ok(())
    }
}

/// Opt-in path-based entry for CLI/UI: load COLMAP → prepare → admit plan →
/// run the GPU bridge. Does not replace the historical training worker.
pub fn run_native_owner_bridge_from_dataset(
    dataset_path: &Path,
    max_steps: u64,
    seed: u64,
    cancel: &CancelToken,
    on_event: impl FnMut(&NativeOwnerBridgeEvent),
) -> Result<NativeOwnerBridgeReport, DomainError> {
    run_native_owner_bridge_from_dataset_with_options(
        dataset_path,
        max_steps,
        seed,
        NativeOwnerDatasetOptions::default(),
        cancel,
        on_event,
    )
}

/// Explicit hold-out: selected frame is removed from train BEFORE preparation
/// and plan admission. Diagnostic pipeline choices are explicit in its config.
pub fn run_native_owner_bridge_from_dataset_with_eval(
    dataset_path: &Path,
    max_steps: u64,
    seed: u64,
    eval_index: usize,
    cancel: &CancelToken,
    on_event: impl FnMut(&NativeOwnerBridgeEvent),
) -> Result<NativeOwnerBridgeReport, DomainError> {
    run_native_owner_bridge_from_dataset_with_options(
        dataset_path,
        max_steps,
        seed,
        NativeOwnerDatasetOptions {
            eval_index: Some(eval_index),
            ..Default::default()
        },
        cancel,
        on_event,
    )
}

/// Diagnostic path: start from [`ColmapLoadConfig::default`], overlay eval
/// options, then prepare. Preserves historical train-native-owner defaults
/// (including `scene_center=none`).
pub(crate) fn prepare_native_owner_dataset(
    dataset_path: &Path,
    options: &NativeOwnerDatasetOptions,
    cancel: &CancelToken,
) -> Result<(PreparedDataset, Option<usize>), DomainError> {
    options.validate()?;
    let mut load_cfg = ColmapLoadConfig::default();
    if let Some(mode) = &options.eval_mode {
        load_cfg.eval_mode = mode.clone();
        if mode != "all" {
            load_cfg.split = "all".into();
        }
    }
    if let Some(interval) = options.eval_interval {
        load_cfg.eval_interval = interval;
    }
    prepare_native_owner_dataset_with_load(dataset_path, load_cfg, options.eval_index, cancel)
}

/// Shared prepare seam: load with an explicit [`ColmapLoadConfig`], optional
/// diagnostic eval-index hold-out, then [`PreparedDataset::prepare`]. Split /
/// scene / image paths are fixed before identity.
pub(crate) fn prepare_native_owner_dataset_with_load(
    dataset_path: &Path,
    load_cfg: ColmapLoadConfig,
    eval_index: Option<usize>,
    cancel: &CancelToken,
) -> Result<(PreparedDataset, Option<usize>), DomainError> {
    prepare_native_owner_dataset_with_load_budgeted(
        dataset_path,
        load_cfg,
        eval_index,
        None,
        cancel,
        u64::MAX,
    )
}

/// Same as [`prepare_native_owner_dataset_with_load`] with an explicit shared
/// host payload budget for COLMAP load peaks and prepared FrameContent/scratch.
pub(crate) fn prepare_native_owner_dataset_with_load_budgeted(
    dataset_path: &Path,
    load_cfg: ColmapLoadConfig,
    eval_index: Option<usize>,
    training_config: Option<&TrainConfig>,
    cancel: &CancelToken,
    memory_budget_bytes: u64,
) -> Result<(PreparedDataset, Option<usize>), DomainError> {
    cancel.check()?;
    let mut loaded =
        load_dataset_budgeted(dataset_path, &load_cfg, Some(cancel), memory_budget_bytes)?;
    drop(load_cfg);
    if let Some(index) = eval_index {
        if index >= loaded.frames.len() || loaded.frames.len() < 2 {
            return Err(err(
                ErrorCode::InvalidArgument,
                "eval_index",
                "endpoint eval requires an existing index and at least two posed frames",
            ));
        }
        loaded.split.train.retain(|i| *i != index);
        loaded.split.validation.retain(|i| *i != index);
        loaded.split.eval.clear();
        loaded.split.eval.push(index);
        if loaded.split.train.is_empty() {
            return Err(err(
                ErrorCode::InvalidArgument,
                "eval_index",
                "holding out this frame leaves no training frames",
            ));
        }
    }
    if let Some(config) = training_config {
        if let Some(scale) = config.relative_scale {
            loaded = loaded.with_training_relative_scale(scale, cancel)?;
        }
        if !config.auto_scale_poses {
            loaded.reset_pose_normalization();
        }
        let point_count = loaded.points.num();
        let needs_random_cloud = match config.random_init.as_str() {
            "always" => true,
            "auto" => point_count == 0,
            "never" if point_count == 0 => {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "random_init",
                    "random_init=never requires an input point cloud",
                ));
            }
            "never" => false,
            other => {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "random_init",
                    format!("unknown random_init '{other}'"),
                ));
            }
        };
        if needs_random_cloud {
            let live_input = loaded.retained_owned_payload_bytes(cancel)?;
            let cloud_allowance = memory_budget_bytes.checked_sub(live_input).ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "random_seed_bytes",
                    "no host budget remains after parsed input",
                )
            })?;
            loaded.points =
                spirula_io::random_seed_cloud(&loaded, config, cloud_allowance, cancel)?;
            loaded.summary.num_points = loaded.points.num() as u64;
        }
    }
    cancel.check()?;
    let prepared = PreparedDataset::prepare_budgeted(loaded, cancel, memory_budget_bytes)?;
    cancel.check()?;
    Ok((prepared, eval_index))
}

/// Path-based entry with shared COLMAP eval split and/or diagnostic eval-index.
pub fn run_native_owner_bridge_from_dataset_with_options(
    dataset_path: &Path,
    max_steps: u64,
    seed: u64,
    options: NativeOwnerDatasetOptions,
    cancel: &CancelToken,
    on_event: impl FnMut(&NativeOwnerBridgeEvent),
) -> Result<NativeOwnerBridgeReport, DomainError> {
    cancel.check()?;
    if max_steps == 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "max_steps",
            "max_steps must be positive",
        ));
    }

    let (prepared, eval_index) = prepare_native_owner_dataset(dataset_path, &options, cancel)?;

    let mut config = native_owner_cli_config(max_steps);
    if eval_index.is_some() {
        config.use_ppisp = false;
        config.use_bilateral_grid = false;
        config.use_bilateral_grid_for_geometry = false;
        config.load_masks = false;
        config.load_depths = false;
        config.load_normals = false;
        config.warp_spherical_to_pinhole = false;
        config.exif_orientation = "none".into();
        config.image_color_gamut = "Rec.709".into();
        config.image_color_is_linear = Some(false);
    }
    let summary = dataset_summary_from_prepared(&prepared);
    let context = GpuContext::open(&CapabilityRequest::diagnose_default()).map_err(|e| {
        err(
            ErrorCode::NoAdapter,
            "gpu",
            format!("GPU open failed during native owner plan admission: {e:?}"),
        )
    })?;
    cancel.check()?;
    let report = context.report().ok_or_else(|| {
        err(
            ErrorCode::NoAdapter,
            "gpu",
            "GPU context has no device capability report",
        )
    })?;
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    if gpu.is_synthetic_host_test() {
        return Err(err(
            ErrorCode::NoAdapter,
            "gpu",
            "synthetic host_test capability is not admitted for native owner CLI",
        ));
    }
    let mut plan_request = TrainPlanRequest::new(config.clone(), summary, Some(gpu));
    plan_request = plan_request.with_production_gpu_guard();
    let plan = resolve_train_plan(&plan_request)?;
    drop(context);

    let request = NativeOwnerBridgeRequest {
        plan,
        prepared,
        config,
        max_steps,
        budgets: NativeModelOwnerBudgets::default(),
        loader: BoundedLoaderConfig {
            seed,
            ..Default::default()
        },
    };
    run_bridge_inner(
        request,
        NativeOwnerBridgeMode::Gpu,
        eval_index,
        None,
        cancel,
        on_event,
    )
}

/// Bounded TrainConfig admitted by the native owner for CLI short runs.
fn native_owner_cli_config(max_steps: u64) -> TrainConfig {
    let iterations = i32::try_from(max_steps.max(1)).unwrap_or(i32::MAX);
    TrainConfig {
        num_iterations: iterations,
        max_steps: Some(iterations),
        sh_degree: 1,
        sb_lobes: 0,
        cap_max: 32,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: true,
        quantization_level: 0,
        use_fused_proj_bwd_optim: false,
        use_per_splat_bias_correction: true,
        split_batch: false,
        progressive_resolution: false,
        progressive_splat_budget: false,
        scale_init: Some(0.3),
        ..Default::default()
    }
}

pub(crate) fn dataset_summary_from_prepared(prepared: &PreparedDataset) -> DatasetSummary {
    let dataset = prepared.dataset();
    DatasetSummary {
        dataset_id: prepared.identity().digest.clone(),
        train_images: dataset.split.train.len() as u64,
        eval_images: dataset.split.eval.len() as u64,
        validation_images: dataset.split.validation.len() as u64,
        point_count: prepared.seed_source_count() as u64,
        max_width: dataset.frames.iter().map(|f| f.width).max().unwrap_or(0),
        max_height: dataset.frames.iter().map(|f| f.height).max().unwrap_or(0),
    }
}

#[cfg(test)]
#[path = "native_endpoint_eval_tests.rs"]
mod endpoint_eval_tests;

#[cfg(test)]
#[path = "native_owner_prepare_tests.rs"]
mod prepare_tests;
