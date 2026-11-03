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
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeModelOwnerBudgets, NativeModelOwnerStep,
    NativeModelOwnerStepResult, TrainPlan, TrainPlanRequest, resolve_train_plan,
};

/// Versioned bridge contract (not a TrainPlan schema).
pub const NATIVE_OWNER_BRIDGE_CONTRACT: &str = "native-owner-session-bridge-v1";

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
        epoch: u64,
        cursor: usize,
        loss: f64,
        splats: u64,
        active_sh: i32,
        elapsed_ms: u64,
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
}

impl NativeOwnerBridgeEvent {
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Failed { .. } | Self::Cancelled { .. } | Self::Finished { .. }
        )
    }

    /// Stable machine-readable JSON line for CLI/UI adapters (no PSNR/checkpoint).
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
                epoch,
                cursor,
                loss,
                splats,
                active_sh,
                elapsed_ms,
            } => format!(
                "{{\"event\":\"StepCommitted\",\"step_index\":{step_index},\"frame_index\":{frame_index},\"epoch\":{epoch},\"cursor\":{cursor},\"loss\":{},\"splats\":{splats},\"active_sh\":{active_sh},\"elapsed_ms\":{elapsed_ms}}}\n",
                json_number(*loss)
            ),
            Self::Failed { after_steps, error } => format!(
                "{{\"event\":\"Failed\",\"after_steps\":{after_steps},\"code\":\"{}\",\"message\":\"{}\"}}\n",
                json_escape(error.code().as_str()),
                json_escape(error.message())
            ),
            Self::Cancelled { after_steps } => {
                format!("{{\"event\":\"Cancelled\",\"after_steps\":{after_steps}}}\n")
            }
            Self::Finished {
                steps_committed,
                elapsed_ms,
            } => format!(
                "{{\"event\":\"Finished\",\"steps_committed\":{steps_committed},\"elapsed_ms\":{elapsed_ms}}}\n"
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
    request.plan.verify_digest()?;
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
    mut on_event: impl FnMut(&NativeOwnerBridgeEvent),
) -> Result<NativeOwnerBridgeReport, DomainError> {
    preflight_native_owner_bridge(&request, cancel)?;
    let started = Instant::now();
    let mut events = Vec::new();
    let mut emit = |event: NativeOwnerBridgeEvent| {
        on_event(&event);
        events.push(event);
    };

    emit(NativeOwnerBridgeEvent::Started {
        contract: NATIVE_OWNER_BRIDGE_CONTRACT,
        plan_digest: request.plan.digest.clone(),
        prepared_digest: request.prepared.identity().digest.clone(),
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
                    &step,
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

    if let Some(ctx) = ctx.as_ref() {
        debug_assert_eq!(ctx.resource_accounting().current_bytes, 0);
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
    step: &NativeModelOwnerStepResult,
    splats: u64,
    step_started: Instant,
) -> NativeOwnerBridgeEvent {
    NativeOwnerBridgeEvent::StepCommitted {
        step_index,
        frame_index: step.frame_index,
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

/// Opt-in path-based entry for CLI/UI: load COLMAP → prepare → admit plan →
/// run the GPU bridge. Does not replace the historical training worker.
pub fn run_native_owner_bridge_from_dataset(
    dataset_path: &Path,
    max_steps: u64,
    seed: u64,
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
    let loaded = load_colmap_dataset(dataset_path, &ColmapLoadConfig::default(), Some(cancel))?;
    cancel.check()?;
    let prepared = PreparedDataset::prepare(loaded, cancel)?;
    cancel.check()?;

    let config = native_owner_cli_config(max_steps);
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
    run_native_owner_bridge(request, NativeOwnerBridgeMode::Gpu, cancel, on_event)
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

fn dataset_summary_from_prepared(prepared: &PreparedDataset) -> DatasetSummary {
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
