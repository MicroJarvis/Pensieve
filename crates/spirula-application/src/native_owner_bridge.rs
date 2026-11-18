//! Opt-in application/session bridge for bounded [`NativeModelOwnerStep`] runs.
//!
//! Owns run lifecycle and typed progress/terminal events. `spirula-train`
//! owns model/loss/update. Does not replace the historical
//! [`spirula_train::TrainingWorker`] path or create a second session state
//! machine — callers (CLI/UI) feed terminal outcomes into the existing
//! application owner. Path-based entry
//! [`run_native_owner_bridge_from_dataset`] keeps IO/GPU behind this crate.
use std::path::Path;
use std::time::Instant;

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_dataset_budgeted};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeFixedViewEval, NativeModelOwnerBudgets,
    NativeModelOwnerStep, NativeModelOwnerStepResult, TrainPlan, TrainPlanRequest,
    admit_plan_digest_verify, resolve_train_plan,
};

/// Versioned bridge contract (not a TrainPlan schema).
pub const NATIVE_OWNER_BRIDGE_CONTRACT: &str = "native-owner-session-bridge-v4";

#[cfg(test)]
thread_local! {
    static EVAL_FAULT: std::cell::Cell<u8> = const {std::cell::Cell::new(0)};
    static EVAL_PENDING_BEFORE_SETTLE: std::cell::Cell<u64> = const {std::cell::Cell::new(0)};
    static EVAL_PENDING_AFTER_SETTLE: std::cell::Cell<u64> = const {std::cell::Cell::new(0)};
}

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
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
    },
    /// One requested held-out view at the actual final committed endpoint.
    /// No image payload is retained. This remains a restricted diagnostic.
    Evaluated {
        result: NativeFixedViewEval,
        training_elapsed_ms: u64,
        eval_elapsed_ms: u64,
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
            } => format!(
                "{{\"event\":\"Started\",\"contract\":\"{}\",\"plan_digest\":\"{}\",\"prepared_digest\":\"{}\",\"max_steps\":{},\"mode\":\"{}\"}}\n",
                json_escape(contract),
                json_escape(plan_digest),
                json_escape(prepared_digest),
                max_steps,
                match mode {
                    NativeOwnerBridgeMode::Gpu => "Gpu",
                    NativeOwnerBridgeMode::Cpu => "Cpu",
                }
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
            } => format!(
                "{{\"event\":\"StepCommitted\",\"step_index\":{step_index},\"frame_index\":{frame_index},\"frame_indices\":{frame_indices:?},\"epoch\":{epoch},\"cursor\":{cursor},\"loss\":{},\"splats\":{splats},\"active_sh\":{active_sh},\"elapsed_ms\":{elapsed_ms}}}\n",
                json_number(*loss)
            ),
            Self::Failed { after_steps, error } => format!(
                "{{\"event\":\"Failed\",\"after_steps\":{after_steps},\"code\":\"{}\",\"message\":\"{}\"}}\n",
                json_escape(error.code().as_str()),
                json_escape(error.message())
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
            } => format!(
                "{{\"event\":\"SetupAdmitted\",\"setup_peak_bytes\":{setup_peak_bytes},\"allowed_host_bytes\":{allowed_host_bytes},\"allowed_device_bytes\":{allowed_device_bytes},\"prepared_input_bytes\":{prepared_input_bytes},\"plan_config_bytes\":{plan_config_bytes},\"outer_config_bytes\":{outer_config_bytes},\"model_initialization_peak_bytes\":{model_initialization_peak_bytes},\"model_retained_bytes\":{model_retained_bytes},\"optimizer_retained_bytes\":{optimizer_retained_bytes},\"lifecycle_retained_bytes\":{lifecycle_retained_bytes},\"sampler_peak_bytes\":{sampler_peak_bytes},\"trace_sink_bytes\":{trace_sink_bytes}}}\n"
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
    cancel.check()?;
    if request.max_steps == 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "max_steps",
            "max_steps must be positive",
        ));
    }
    if request.max_steps > request.plan.resolved.iterations {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "max_steps",
            "max_steps exceeds admitted plan iterations",
        ));
    }
    let prepared_meta = request.prepared.retained_owned_payload_bytes(cancel)?;
    let after_input = request
        .budgets
        .max_host_bytes
        .checked_sub(prepared_meta)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "prepared_input_bytes",
                format!(
                    "prepared input {prepared_meta} exceeds host budget {}",
                    request.budgets.max_host_bytes
                ),
            )
        })?;
    let plan_config = spirula_train::native_owner_plan_config_payload_bytes(
        &request.plan,
        &request.config,
        &request.prepared.identity().digest,
        cancel,
    )?;
    let digest_budget = after_input.checked_sub(plan_config).ok_or_else(|| err(
        ErrorCode::AllocationFailed, "plan_config_bytes",
        format!("plan/config/digest payload {plan_config} exceeds host remainder {after_input} after prepared input {prepared_meta}"),
    ))?;
    admit_plan_digest_verify(&request.plan, digest_budget, cancel)?;
    if request.plan.dataset.dataset_id != request.prepared.identity().digest {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "dataset_id",
            "prepared content differs from the training plan",
        ));
    }
    if request.config.primitive != request.plan.resolved.primitive {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "primitive",
            "TrainConfig primitive differs from resolved plan",
        ));
    }
    if request.budgets.max_host_bytes < 128 || request.budgets.max_gpu_bytes == 0 {
        return Err(err(
            ErrorCode::AllocationFailed,
            "budgets",
            "host/device budgets too small for native owner bridge",
        ));
    }
    Ok(())
}

/// Run a bounded opt-in native owner loop. Emits typed events; progress only
/// after owner commit. Returns a terminal owned by the application caller.
pub fn run_native_owner_bridge(
    request: NativeOwnerBridgeRequest,
    mode: NativeOwnerBridgeMode,
    cancel: &CancelToken,
    on_event: impl FnMut(&NativeOwnerBridgeEvent),
) -> Result<NativeOwnerBridgeReport, DomainError> {
    run_bridge_inner(request, mode, None, cancel, on_event)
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
    run_bridge_inner(request, mode, Some(eval_index), cancel, on_event)
}

fn run_bridge_inner(
    mut request: NativeOwnerBridgeRequest,
    mode: NativeOwnerBridgeMode,
    eval_index: Option<usize>,
    cancel: &CancelToken,
    mut on_event: impl FnMut(&NativeOwnerBridgeEvent),
) -> Result<NativeOwnerBridgeReport, DomainError> {
    preflight_native_owner_bridge(&request, cancel)?;
    let started = Instant::now();
    // Bound transcript retention before starting, rather than growing a Vec
    // throughout an arbitrarily long run. Borrowed dataset and callbacks/JSON
    // have their existing separate ownership boundaries.
    let count = usize::try_from(request.max_steps)
        .ok()
        .and_then(|n| n.checked_add(3))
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
    emit(NativeOwnerBridgeEvent::Started {
        contract: NATIVE_OWNER_BRIDGE_CONTRACT,
        plan_digest: copy_identity(&request.plan.digest)?,
        prepared_digest: copy_identity(&request.prepared.identity().digest)?,
        max_steps: request.max_steps,
        mode,
    });

    let mut owner = match NativeModelOwnerStep::try_new(
        request.plan,
        request.config,
        request.prepared,
        request.loader,
        request.budgets,
        cancel,
    ) {
        Ok(owner) => owner,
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

    if let Some(index) = eval_index {
        let admission = owner.fixed_view_bounds(index, cancel).and_then(|bounds| {
            if bounds.host_peak_bytes > request.budgets.max_host_bytes
                || (mode == NativeOwnerBridgeMode::Gpu
                    && bounds.gpu_peak_bytes > request.budgets.max_gpu_bytes)
            {
                Err(err(
                    ErrorCode::AllocationFailed,
                    "eval_bytes",
                    "initial owner eval bound exceeds run budget",
                ))
            } else {
                Ok(())
            }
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
    }

    let mut ctx = match mode {
        NativeOwnerBridgeMode::Gpu => {
            match GpuContext::open(&CapabilityRequest::diagnose_default()) {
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

    let mut steps_committed = 0_u64;
    let terminal = loop {
        if steps_committed == request.max_steps {
            if let Some(index) = eval_index {
                let training_elapsed_ms = elapsed_ms(started);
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
                    Some(ctx) => owner.evaluate_fixed_view_gpu(ctx, index, request.budgets, cancel),
                    None => owner.evaluate_fixed_view_cpu(index, request.budgets, cancel),
                };
                match result {
                    Ok(result) => {
                        emit(NativeOwnerBridgeEvent::Evaluated {
                            result,
                            training_elapsed_ms,
                            eval_elapsed_ms: elapsed_ms(eval_started),
                        });
                        // A consumer can request stop while processing metrics.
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
        // Cooperative stop at step boundary before starting the next owner step.
        if let Err(error) = cancel.check() {
            let cancelled = NativeOwnerBridgeEvent::Cancelled {
                after_steps: steps_committed,
            };
            emit(cancelled);
            let _ = error;
            break NativeOwnerBridgeTerminal::Cancelled { steps_committed };
        }

        let step_started = Instant::now();
        let result = match mode {
            NativeOwnerBridgeMode::Gpu => {
                let ctx = ctx.as_mut().expect("gpu mode opens context");
                owner.execute_gpu(ctx, cancel)
            }
            NativeOwnerBridgeMode::Cpu => owner.execute_cpu(None, cancel),
        };

        match result {
            Ok(step) => {
                if let Some(ctx) = ctx.as_ref()
                    && ctx.resource_accounting().current_bytes != 0
                {
                    let error = err(
                        ErrorCode::Internal,
                        "device_bytes",
                        "GPU resources retained after committed owner step",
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
                steps_committed = steps_committed.saturating_add(1);
                let splats = owner.model().layout().count() as u64;
                emit(step_committed_event(
                    steps_committed,
                    step,
                    splats,
                    step_started,
                ));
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
    };

    if let Some(ctx) = ctx.as_mut() {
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
    drop(owner);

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

fn step_committed_event(
    step_index: u64,
    step: NativeModelOwnerStepResult,
    splats: u64,
    step_started: Instant,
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
    }
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn json_escape(raw: &str) -> String {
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
        point_count: dataset.points.num() as u64,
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
