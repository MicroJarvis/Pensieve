//! Opt-in application/session bridge for bounded [`NativeModelOwnerStep`] runs.
//!
//! Owns run lifecycle and typed progress/terminal events. `spirula-train`
//! owns model/loss/update. Does not replace the historical
//! [`spirula_train::TrainingWorker`] path or create a second session state
//! machine — callers (future CLI/UI) feed terminal outcomes into the existing
//! application owner.
use std::time::Instant;

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{BoundedLoaderConfig, PreparedDataset};
use spirula_train::{
    NativeModelOwnerBudgets, NativeModelOwnerStep, NativeModelOwnerStepResult, TrainPlan,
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
