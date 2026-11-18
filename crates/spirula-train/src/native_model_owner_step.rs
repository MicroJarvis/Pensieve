//! Narrow application-facing native model-owner training-step adapter.
//!
//! Owns [`ReferenceSplatModel`] + [`NativeFp32StepLifecycle`] and runs one
//! prepared RGB views through forward → RGB loss → backward → lifecycle
//! pre-step update. Opt-in [`SamplerTraceBoundary`] records issue/complete/
//! consume/commit; the default [`crate::TrainingWorker`] path is unchanged.
use crate::{
    BoundedSamplerTraceSink, CompletionPolicy, NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
    NativeDefaultLossFingerprint, NativeDefaultLossWeights, NativeDeviceBias,
    NativeFp32StepLifecycle, NativeOwnerSetupBounds, NativeTrainingSchedule, NativeUpdateBudget,
    ReferenceModelLayout, ReferenceSplatModel, SamplerScheduleAdmit, SamplerTraceBoundary,
    TrainPlan, admit_native_progressive_splat_budget, native_default_loss_cpu,
    native_default_loss_gpu, native_default_loss_host_peak, native_owner_plan_config_payload_bytes,
    resolve_admitted_native_split_batch_training_update,
    resolve_admitted_native_training_update_with_lifecycle, resolve_native_default_loss_weights,
};
use sha2::{Digest, Sha256};
use spirula_core::{
    CameraModel, CameraPose, CancelToken, ContextKey, DomainError, ErrorCode, Mat3,
    OpenCvDistortion, PinholeCamera, TrainConfig,
};
use spirula_gpu::GpuContext;
use spirula_io::{
    BoundedDatasetLoader, BoundedLoaderConfig, LoadedRgbFrame, NativeUniformSchedule,
    ParsedDataset, PreparedDataset, SamplerState,
};
use spirula_render::{NativeRenderOptions, NativeRenderRequest, NativeRenderer, RenderThresholds};

/// Versioned contract label for this adapter (not a TrainPlan schema).
pub const NATIVE_MODEL_OWNER_STEP_CONTRACT: &str = "native-model-owner-step-v4";

fn plan_config_sha256(config_json: &str) -> [u8; 32] {
    Sha256::digest(config_json.as_bytes()).into()
}

/// Read-only single held-out view from a committed owner. No training work or
/// sampler consumption. This is a diagnostic endpoint, not full strategy eval.
#[derive(Debug)]
pub struct NativeFixedViewEval {
    pub metrics: crate::NativeEvalMetrics,
    pub model_identity: spirula_render::NativeModelIdentity,
    pub logical_step: i32,
    pub committed_trace_steps: u64,
    pub frame_index: usize,
    pub image_id: i32,
    pub camera: PinholeCamera,
    pub sh_degree: i32,
    pub prepared_digest: String,
    pub plan_digest: String,
    pub host_peak_bound_bytes: u64,
    pub gpu_peak_bound_bytes: u64,
    /// Payload retained by the returned metrics and copied identity strings.
    pub retained_host_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct NativeFixedViewBounds {
    pub host_peak_bytes: u64,
    pub gpu_peak_bytes: u64,
    pub loader_payload_bytes: u64,
    pub max_pixels: u64,
    operation_host_bytes: u64,
}

/// Generation-bound, **unconditioned** raster diagnostic. Only a successful
/// owner step constructs this value. Scores cover full capacity; padding is zero.
/// It is not the processed score consumed by production refinement.
///
/// Split-batch folds DeviceF32 Max/Sum/Avg across **all** consumed frames on the
/// pre-update model. A per-view pixel map is never a batch aggregate: at most the
/// final view's map is retained, addressed by [`NativeRawRasterScore::map_source_frame`].
#[derive(Debug)]
pub struct NativeRawRasterScore {
    scores: Vec<f32>,
    mode: spirula_render::DensifyAccumMode,
    source_model: spirula_render::NativeModelIdentity,
    source_logical_step: i32,
    /// First consumed dataset frame ID (B1-compatible / progress accessors).
    frame_index: usize,
    /// Ordered ALL consumed dataset frame IDs for this publication.
    frame_indices: Vec<usize>,
    /// Dataset frame that produced the retained raw pixel map, if any.
    map_source_frame: Option<usize>,
    active_sh: i32,
}

impl NativeRawRasterScore {
    pub fn scores(&self) -> &[f32] {
        &self.scores
    }
    pub fn mode(&self) -> spirula_render::DensifyAccumMode {
        self.mode
    }
    /// Identity of the model before this step's update, not the updated model.
    pub fn source_model(&self) -> spirula_render::NativeModelIdentity {
        self.source_model
    }
    /// Zero-based step whose forward/loss produced these scores.
    pub fn source_logical_step(&self) -> i32 {
        self.source_logical_step
    }
    pub fn frame_index(&self) -> usize {
        self.frame_index
    }
    pub fn frame_indices(&self) -> &[usize] {
        &self.frame_indices
    }
    /// Which consumed frame's raw pixel map was retained (not a batch aggregate).
    pub fn map_source_frame(&self) -> Option<usize> {
        self.map_source_frame
    }
    pub fn active_sh(&self) -> i32 {
        self.active_sh
    }
    /// Owned heap payload; inline metadata lives in the owner, outside this ledger.
    pub fn retained_host_bytes(&self) -> u64 {
        let scores = self.scores.capacity() * std::mem::size_of::<f32>();
        let ids = self.frame_indices.capacity() * std::mem::size_of::<usize>();
        (scores + ids) as u64
    }
}

fn unbound_score_error() -> DomainError {
    err(
        ErrorCode::UnimplementedOption,
        "raster_score_identity",
        "unbound score publication is disabled; execute a native owner step to publish its exact forward/loss diagnostic",
    )
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
enum TestLossFault {
    InvalidWeight,
    Cancel,
    /// Injected on the GPU context immediately before loss (after forward).
    GpuSubmit,
    GpuOom,
    GpuTimeout,
}

#[cfg(test)]
fn loss_weights_with_test_fault(
    fault: &mut Option<TestLossFault>,
    mut weights: NativeDefaultLossWeights,
    cancel: &CancelToken,
) -> NativeDefaultLossWeights {
    match *fault {
        Some(TestLossFault::InvalidWeight) => {
            *fault = None;
            weights.ssim_lambda = f32::NAN;
        }
        Some(TestLossFault::Cancel) => {
            *fault = None;
            cancel.request(spirula_core::CancelReason::User);
        }
        // GPU injects stay until apply_loss_gpu_fault sees the live context.
        Some(TestLossFault::GpuSubmit | TestLossFault::GpuOom | TestLossFault::GpuTimeout)
        | None => {}
    }
    weights
}

#[cfg(test)]
fn apply_loss_gpu_fault(fault: &mut Option<TestLossFault>, ctx: &mut GpuContext) {
    match *fault {
        Some(TestLossFault::GpuSubmit) => {
            *fault = None;
            ctx.inject_next_submit_error();
        }
        Some(TestLossFault::GpuOom) => {
            *fault = None;
            ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
                requested_bytes: Some(4096),
                current_bytes: Some(0),
                budget_bytes: Some(4095),
            });
        }
        Some(TestLossFault::GpuTimeout) => {
            *fault = None;
            ctx.inject_next_wait_timeout();
        }
        Some(TestLossFault::InvalidWeight | TestLossFault::Cancel) | None => {}
    }
}

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("owner step error")
        .with_context(ContextKey::Field, field)
        .expect("owner step field")
}

/// Host/device ceilings for one adapter step, excluding caller-owned OS RSS.
#[derive(Clone, Copy, Debug)]
pub struct NativeModelOwnerBudgets {
    pub max_host_bytes: u64,
    pub max_gpu_bytes: u64,
}

impl Default for NativeModelOwnerBudgets {
    fn default() -> Self {
        Self {
            max_host_bytes: 512 << 20,
            max_gpu_bytes: 512 << 20,
        }
    }
}

/// Result of one successfully committed native owner step.
#[derive(Clone, Debug)]
pub struct NativeModelOwnerStepResult {
    pub contract: &'static str,
    pub loss_value: f64,
    /// First view, retained for compatibility. All sources are in `frame_indices`.
    pub frame_index: usize,
    pub frame_indices: Vec<usize>,
    pub sampler_cursor: usize,
    pub sampler_epoch: u64,
    pub lifecycle_logical_step: i32,
    pub committed_trace_steps: u64,
    pub active_sh: i32,
    /// Resolved densify/score identity for this commit (`auto` already expanded).
    pub raw_score_mode: crate::NativeDensifyLossMapMode,
    /// Whether a raw (unprocessed) score map was published this commit.
    pub raw_score_published: bool,
}

/// Application-facing owner: prepared identity + plan + model + lifecycle +
/// opt-in sampler trace. Not a second session state machine.
pub struct NativeModelOwnerStep {
    plan: TrainPlan,
    config: TrainConfig,
    prepared_digest: String,
    /// Immutable prepared dataset/content payload counted once (shared Arcs).
    prepared_input_bytes: u64,
    /// Retained plan + config + prepared-digest typed payload counted once.
    plan_config_bytes: u64,
    loader: BoundedDatasetLoader,
    model: ReferenceSplatModel,
    lifecycle: NativeFp32StepLifecycle,
    sampler: SamplerState,
    native_sampler: NativeUniformSchedule,
    trace: SamplerTraceBoundary,
    sink: BoundedSamplerTraceSink,
    budgets: NativeModelOwnerBudgets,
    thresholds: RenderThresholds,
    loss_weights: NativeDefaultLossWeights,
    loss_fingerprint: NativeDefaultLossFingerprint,
    /// SHA-256 of admitted `plan.config` text; detects public-field mutation
    /// without reparsing nested JSON on the hot path.
    plan_config_content_digest: [u8; 32],
    /// Distinct from sink: issue/complete/consume typed workspace for batch.
    trace_workspace_bytes: u64,
    /// Last committed raw densify/score map (unprocessed; power/normalize not applied).
    published_raw_score_map: Option<Vec<f32>>,
    published_raw_score: crate::ResolvedRawScoreMap,
    /// Last consumed per-source densify accum_weight (from raster score seam).
    published_raster_score: Option<NativeRawRasterScore>,
    /// cfg(test)-only: plain blur0 ablation that intentionally diverges from
    /// plan.config. Never compiled into production builds.
    #[cfg(test)]
    loss_ablation_active: bool,
    #[cfg(test)]
    next_loss_fault: Option<TestLossFault>,
    #[cfg(test)]
    next_score_fault: Option<TestLossFault>,
    #[cfg(test)]
    batch_loss_fault: Option<(usize, TestLossFault)>,
    #[cfg(test)]
    next_update_fault: Option<TestLossFault>,
    train_frame_scale: f32,
    /// Optional one-shot sink used only for the next commit admission (tests).
    next_commit_admit_sink: Option<BoundedSamplerTraceSink>,
    // A single synchronous eval reader per owner keeps the one-pinned-image
    // budget honest. This is an operation guard, not an application state machine.
    fixed_view_guard: std::sync::Mutex<()>,
}

impl NativeModelOwnerStep {
    /// Allocation-free shape/model bound, including existing owner payload and
    /// loader cache/decode/pinned bytes. No model snapshot or image allocation.
    pub fn fixed_view_bounds(
        &self,
        frame_index: usize,
        cancel: &CancelToken,
    ) -> Result<NativeFixedViewBounds, DomainError> {
        cancel.check()?;
        admit_fixed_view_config(&self.config)?;
        if self.plan.dataset.dataset_id != self.prepared_digest {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "dataset_id",
                "prepared identity differs from plan",
            ));
        }
        let dataset = self.dataset();
        let mut held_out = false;
        let mut in_train = false;
        for (i, &index) in dataset
            .split
            .eval
            .iter()
            .chain(&dataset.split.train)
            .enumerate()
        {
            if i.is_multiple_of(1024) {
                cancel.check()?;
            }
            if index == frame_index {
                if i < dataset.split.eval.len() {
                    held_out = true;
                } else {
                    in_train = true;
                }
            }
        }
        if !held_out || in_train {
            return Err(err(
                ErrorCode::InvalidArgument,
                "eval_index",
                "fixed-view index must belong exclusively to held-out eval split",
            ));
        }
        let frame = dataset.frames.get(frame_index).ok_or_else(|| {
            err(
                ErrorCode::InvalidArgument,
                "eval_index",
                "held-out index out of range",
            )
        })?;
        if frame.name.is_empty() || frame_index > u32::MAX as usize {
            return Err(err(
                ErrorCode::InvalidArgument,
                "frame_id",
                "invalid held-out frame identity",
            ));
        }
        let camera = camera_from_meta(frame)?;
        if frame.dist_coeffs.iter().any(|v| *v != 0.0) || frame.redistort.source_model != -1 {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "eval_camera",
                "fixed-view diagnostic requires undistorted pinhole metadata",
            ));
        }
        let layout = self.model.layout();
        let request = NativeRenderRequest::try_new(
            camera,
            self.model.tensors(),
            layout.count(),
            layout.basis().activate_sh(self.config.sh_degree),
            layout.color_space(),
            self.thresholds,
            cancel,
        )?;
        let bounds = spirula_render::NativeRenderBounds::for_request(
            &request,
            NativeRenderOptions::default(),
        )?;
        let overflow = || {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "fixed-view byte bound overflow",
            )
        };
        let pixels = u64::from(frame.width)
            .checked_mul(u64::from(frame.height))
            .ok_or_else(overflow)?;
        let floats = pixels.checked_mul(24).ok_or_else(overflow)?; // pred + GT
        let metrics = crate::native_eval_metrics::preflight_host_peak(1, frame.name.len() as u64)?;
        let identity = self
            .prepared_digest
            .len()
            .checked_add(self.plan.digest.len())
            .ok_or_else(overflow)? as u64;
        let retained = bounds
            .retained_host_bound_bytes
            .checked_add(floats)
            .and_then(|n| n.checked_add(metrics))
            .and_then(|n| n.checked_add(identity))
            .ok_or_else(overflow)?;
        let operation_host_bytes = bounds.forward_host_peak_bytes.max(retained);
        let loader_payload_bytes = self.loader.indexed_payload_bound_bytes()?;
        let host_peak_bytes = self
            .retained_step_owner_bytes()?
            .checked_add(loader_payload_bytes)
            .and_then(|n| n.checked_add(operation_host_bytes))
            .ok_or_else(overflow)?;
        cancel.check()?;
        Ok(NativeFixedViewBounds {
            host_peak_bytes,
            gpu_peak_bytes: bounds.gpu_peak_bytes,
            loader_payload_bytes,
            max_pixels: pixels,
            operation_host_bytes,
        })
    }

    pub fn evaluate_fixed_view_cpu(
        &self,
        frame_index: usize,
        budget: NativeModelOwnerBudgets,
        cancel: &CancelToken,
    ) -> Result<NativeFixedViewEval, DomainError> {
        self.evaluate_fixed_view(None, frame_index, budget, cancel)
    }

    pub fn evaluate_fixed_view_gpu(
        &self,
        ctx: &mut GpuContext,
        frame_index: usize,
        budget: NativeModelOwnerBudgets,
        cancel: &CancelToken,
    ) -> Result<NativeFixedViewEval, DomainError> {
        self.evaluate_fixed_view(Some(ctx), frame_index, budget, cancel)
    }

    fn evaluate_fixed_view(
        &self,
        ctx: Option<&mut GpuContext>,
        frame_index: usize,
        budget: NativeModelOwnerBudgets,
        cancel: &CancelToken,
    ) -> Result<NativeFixedViewEval, DomainError> {
        let _reader = self.fixed_view_guard.try_lock().map_err(|_| {
            err(
                ErrorCode::InvalidState,
                "eval_reader",
                "another fixed-view reader is active or the operation guard is poisoned",
            )
        })?;
        let budget = NativeModelOwnerBudgets {
            max_host_bytes: budget.max_host_bytes.min(self.budgets.max_host_bytes),
            max_gpu_bytes: budget.max_gpu_bytes.min(self.budgets.max_gpu_bytes),
        };
        let bounds = self.fixed_view_bounds(frame_index, cancel)?;
        if bounds.host_peak_bytes > budget.max_host_bytes
            || (ctx.is_some() && bounds.gpu_peak_bytes > budget.max_gpu_bytes)
        {
            return Err(err(
                ErrorCode::AllocationFailed,
                "eval_bytes",
                "fixed-view host/GPU budget rejected before decode/dispatch",
            ));
        }
        if ctx
            .as_ref()
            .is_some_and(|c| c.resource_accounting().current_bytes != 0)
        {
            return Err(err(
                ErrorCode::InvalidState,
                "device_bytes",
                "eval context must have zero live accounted payload",
            ));
        }
        let meta = &self.dataset().frames[frame_index];
        let frame = self
            .loader
            .read_indexed(frame_index, bounds.max_pixels * 3, Some(cancel))?;
        if !frame.is_native_rgb8() {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "image_type",
                "fixed-view metric admits verified native RGB8 only; alpha/gray/HDR conversion is unsupported",
            ));
        }
        let camera = camera_from_meta(meta)?;
        let layout = self.model.layout();
        let request = NativeRenderRequest::try_new(
            camera,
            self.model.tensors(),
            layout.count(),
            layout.basis().activate_sh(self.config.sh_degree),
            layout.color_space(),
            self.thresholds,
            cancel,
        )?;
        let options = NativeRenderOptions {
            max_host_bytes: bounds.operation_host_bytes,
            // CPU reference has no device allocation; its existing renderer
            // contract still checks a hypothetical GPU shape bound.
            max_gpu_bytes: if ctx.is_some() {
                budget.max_gpu_bytes
            } else {
                bounds.gpu_peak_bytes
            },
            ..Default::default()
        };
        let forward = match ctx {
            Some(ctx) => NativeRenderer::forward_gpu(ctx, &request, options, cancel)?,
            None => NativeRenderer::forward_cpu(&request, options, cancel)?,
        };
        let FixedViewPixels { prediction, target } = fixed_view_pixels(
            &forward.image().pixels,
            frame.rgb(),
            bounds.max_pixels as usize,
            &mut || cancel.check(),
        )?;
        let pixels_bytes = ((prediction.capacity() + target.capacity()) * 12) as u64;
        let metric_budget = bounds
            .operation_host_bytes
            .checked_sub(forward.retained_host_bytes())
            .and_then(|n| n.checked_sub(pixels_bytes))
            .and_then(|n| {
                n.checked_sub((self.prepared_digest.len() + self.plan.digest.len()) as u64)
            })
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "actual evaluation storage exceeds admitted bound",
                )
            })?;
        let metrics = crate::evaluate_native_psnr(
            &[crate::NativeEvalImage {
                frame_index: frame_index as u32,
                frame_id: &meta.name,
                width: meta.width,
                height: meta.height,
                prediction: &prediction,
                target: &target,
            }],
            crate::NativeEvalBudget {
                max_images: 1,
                max_pixels: bounds.max_pixels,
                max_host_bytes: metric_budget,
            },
            cancel,
        )?;
        let model_identity = spirula_render::NativeModelIdentity::for_model(
            self.model.tensors(),
            layout.count(),
            layout.basis(),
            layout.color_space(),
            cancel,
        )?;
        let prepared_digest = fallible_identity(&self.prepared_digest)?;
        let plan_digest = fallible_identity(&self.plan.digest)?;
        let retained_host_bytes = metrics.retained_host_bytes
            + prepared_digest.capacity() as u64
            + plan_digest.capacity() as u64;
        cancel.check()?;
        Ok(NativeFixedViewEval {
            metrics,
            model_identity,
            logical_step: self.lifecycle.logical_step(),
            committed_trace_steps: self.trace.committed_step(),
            frame_index,
            image_id: meta.image_id,
            camera,
            sh_degree: self.config.sh_degree,
            prepared_digest,
            plan_digest,
            host_peak_bound_bytes: bounds.host_peak_bytes,
            gpu_peak_bound_bytes: bounds.gpu_peak_bytes,
            retained_host_bytes,
        })
    }

    /// Bind prepared content, effective config/plan digest, seed-initialized
    /// model and a fresh lifecycle owner. Rejects unsupported modes up front.
    pub fn try_new(
        plan: TrainPlan,
        config: TrainConfig,
        prepared: PreparedDataset,
        loader: BoundedLoaderConfig,
        budgets: NativeModelOwnerBudgets,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        admit_config(&config)?;
        let prepared_input_bytes = prepared.retained_owned_payload_bytes(cancel)?;
        let plan_meta = native_owner_plan_config_payload_bytes(
            &plan,
            &config,
            &prepared.identity().digest,
            cancel,
        )?;
        let remainder = budgets
            .max_host_bytes
            .checked_sub(prepared_input_bytes)
            .and_then(|v| v.checked_sub(plan_meta))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "plan_transient_bytes",
                    format!(
                        "prepared input {prepared_input_bytes} + plan/config/digest live {plan_meta} exceeds host budget {}",
                        budgets.max_host_bytes
                    ),
                )
            })?;
        let digest_need = plan.digest_verify_scratch_bytes(cancel)?;
        let validation_need =
            crate::plan_transient::plan_loaded_validation_scratch_bytes(&plan, cancel)?;
        let integrity = digest_need.checked_add(validation_need).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "integrity scratch overflow",
            )
        })?;
        if integrity > remainder {
            return Err(err(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                format!(
                    "plan integrity scratch {integrity} (digest {digest_need} + validation {validation_need}) exceeds host remainder {remainder}"
                ),
            ));
        }
        crate::admit_plan_digest_verify(&plan, remainder, cancel)?;
        let after_digest = remainder.checked_sub(digest_need).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "digest scratch underflow",
            )
        })?;
        let plan_loaded = crate::admit_plan_loaded_validation(&plan, after_digest, cancel)?;
        let plan_loss = resolve_native_default_loss_weights(&plan_loaded.config)?;
        let loss_weights = resolve_native_default_loss_weights(&config)?;
        if plan_loss.fingerprint() != loss_weights.fingerprint() {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "loss_fingerprint",
                "supplied TrainConfig loss coefficients differ from admitted plan.config",
            ));
        }
        let loss_fingerprint = loss_weights.fingerprint();
        let plan_config_content_digest = plan_config_sha256(&plan.config);
        if plan.dataset.dataset_id != prepared.identity().digest {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "dataset_id",
                "prepared content differs from the training plan",
            ));
        }
        if config.primitive != plan.resolved.primitive {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "primitive",
                "TrainConfig primitive differs from resolved plan",
            ));
        }
        validate_posed_dataset(prepared.dataset())?;
        if config.split_batch != plan_loaded.config.split_batch
            || config.view_sampling != plan_loaded.config.view_sampling
            || config.max_batch_per_epoch != plan_loaded.config.max_batch_per_epoch
            || config.min_renders_per_refine.to_bits()
                != plan_loaded.config.min_renders_per_refine.to_bits()
        {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "sampler_config",
                "sampler config differs from admitted plan",
            ));
        }
        // Initialization, schedule and update all consume this effective config.
        // Loss/sampler fingerprints alone cannot bind those consumers to the
        // signed plan. Reuse the complete, bit-aware config catalog comparison;
        // callers must supply the already materialized plan.config values.
        if !config.same_values(&plan_loaded.config) {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "plan.config",
                "supplied effective TrainConfig differs from admitted plan.config",
            ));
        }
        drop(plan_loaded);
        // Native setup policy uses prepared seed points and original input
        // cameras; expansion precedes initialization and sampler allocation.
        let prepared_input_bytes = prepared.retained_owned_payload_bytes(cancel)?;
        let prepared_digest = prepared.identity().digest.clone();
        let plan_config_bytes = crate::native_owner_plan_config_payload_bytes(
            &plan,
            &config,
            &prepared_digest,
            cancel,
        )?;
        let live_meta = prepared_input_bytes
            .checked_add(plan_config_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "plan_config_bytes",
                    "prepared input + plan/config payload overflow",
                )
            })?;
        let host_after_input = budgets
            .max_host_bytes
            .checked_sub(live_meta)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "plan_config_bytes",
                    format!(
                        "prepared input {prepared_input_bytes} + plan/config {plan_config_bytes} \
                     exceeds host budget {}",
                        budgets.max_host_bytes
                    ),
                )
            })?;
        let count = prepared.dataset().split.train.len();
        let batch = crate::resolve_native_train_batch_size(
            prepared.dataset(),
            &config,
            host_after_input,
            cancel,
        )?;
        if config.view_sampling != "uniform" {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "sampler_config",
                "native owner admits uniform scheduling only",
            ));
        }
        if batch > 1 && !config.split_batch {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "split_batch",
                "multi-view owner requires split_batch=true",
            ));
        }
        if batch > 1 && loss_weights.raw_score.enabled {
            // Raw LossFull + Max/Sum/Avg DeviceF32 fold only. Other RAW densify
            // maps (e.g. SSIM_CS), learned ratio, and refinement remain unsupported.
            if loss_weights.raw_score.densify_mode != crate::NativeDensifyLossMapMode::LossFull
                || config.densify_learned_score
            {
                return Err(err(
                    ErrorCode::UnimplementedOption,
                    "densify_loss_map",
                    "split-batch score fold admits only LossFull raw maps (not SSIM/learned)",
                ));
            }
            let _ = native_raw_accum_mode(&config)?;
        }
        if loader.seed == 0 {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "sampler_seed",
                "native issue profile needs an explicit nonzero seed and bounded train count",
            ));
        }
        for &index in &prepared.dataset().split.train {
            let frame = &prepared.dataset().frames[index];
            loss_weights.validate_for_shape(frame.width, frame.height)?;
        }
        let layout = ReferenceModelLayout::for_points(prepared.dataset().points.num(), &config)?;
        let setup = NativeOwnerSetupBounds::for_layout(
            layout,
            count,
            batch,
            NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
        )?
        .with_prepared_input(prepared_input_bytes)?
        .with_plan_config_bytes(plan_config_bytes)?;
        setup.admit(budgets.max_host_bytes)?;
        cancel.check()?;
        let initialized = crate::native_production_initialize(
            &plan,
            &config,
            &prepared,
            host_after_input,
            cancel,
        )?;
        let model = initialized.into_model();
        let life_budget = host_after_input
            .checked_sub(model.retained_host_bytes())
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "lifecycle_bytes",
                    "no lifecycle budget remains after prepared input, plan/config, and model retention",
                )
            })?;
        let lifecycle = NativeFp32StepLifecycle::fresh(&model, life_budget, cancel)?;
        let seed = loader.seed;
        let lifecycle_bytes = lifecycle.retained_host_bytes()?;
        let base = live_meta
            .checked_add(model.retained_host_bytes())
            .and_then(|v| v.checked_add(lifecycle_bytes))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "sampler_bytes",
                    "owner payload overflow",
                )
            })?;
        let sampler_budget = budgets.max_host_bytes.checked_sub(base).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "sampler_bytes",
                "no sampler budget remains",
            )
        })?;
        let (native_sampler, sampler) = NativeUniformSchedule::from_dataset_with_batch(
            prepared.dataset(),
            seed,
            batch,
            sampler_budget,
            cancel,
        )?;
        let sampler_bound = NativeUniformSchedule::host_peak_bound_for_batch(count, batch)?;
        let trace_workspace_bytes = SamplerTraceBoundary::batch_workspace_bound_bytes(batch)?;
        let loader_meta =
            BoundedDatasetLoader::constructor_metadata_bound_bytes(prepared.dataset(), &loader)?;
        let after_sampler = base
            .checked_add(sampler_bound)
            .and_then(|v| v.checked_add(trace_workspace_bytes))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "trace_workspace",
                    "sampler+trace workspace overflow",
                )
            })?;
        let loader_meta_budget = budgets
            .max_host_bytes
            .checked_sub(after_sampler)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "loader_bytes",
                    format!("no host remainder for loader metadata after owners {after_sampler}"),
                )
            })?;
        if loader_meta > loader_meta_budget {
            return Err(err(
                ErrorCode::AllocationFailed,
                "loader_bytes",
                format!(
                    "loader metadata bound {loader_meta} exceeds host remainder {loader_meta_budget}"
                ),
            ));
        }
        let loader = BoundedDatasetLoader::new_prepared_budgeted(prepared, loader, loader_meta)?;
        let trace = SamplerTraceBoundary::new(SamplerScheduleAdmit {
            completion: CompletionPolicy::IssueOrdered,
            train_batch_size: batch,
            divisor: 1,
            deficit_sampling: false,
            has_resolution_stages: false,
        })?;
        const TRACE_EVENT_CEILING: u64 = 4 << 20;
        let sink_remainder = budgets
            .max_host_bytes
            .checked_sub(after_sampler)
            .and_then(|v| v.checked_sub(loader_meta))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "trace_bytes",
                    format!(
                        "no host remainder for trace sink after owners {after_sampler} and loader metadata {loader_meta}"
                    ),
                )
            })?;
        if sink_remainder < setup.trace_sink_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "trace_bytes",
                format!(
                    "trace empty ring {} exceeds host remainder {sink_remainder}",
                    setup.trace_sink_bytes
                ),
            ));
        }
        let sink_event_ceiling = sink_remainder.min(TRACE_EVENT_CEILING);
        let sink = BoundedSamplerTraceSink::try_new(
            NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
            sink_event_ceiling,
        )?;
        setup.validate_constructed(
            &model,
            lifecycle.retained_host_bytes()?,
            sampler_bound,
            sink.retained_host_bytes(),
            cancel,
        )?;
        Ok(Self {
            plan,
            config,
            prepared_digest,
            prepared_input_bytes,
            plan_config_bytes,
            loader,
            model,
            lifecycle,
            sampler,
            native_sampler,
            trace,
            sink,
            budgets,
            thresholds: RenderThresholds {
                alpha_cutoff: 1.0 / 255.0,
                ..Default::default()
            },
            loss_weights,
            loss_fingerprint,
            plan_config_content_digest,
            trace_workspace_bytes,
            published_raw_score_map: None,
            published_raw_score: loss_weights.raw_score,
            published_raster_score: None,
            #[cfg(test)]
            loss_ablation_active: false,
            #[cfg(test)]
            next_loss_fault: None,
            #[cfg(test)]
            next_score_fault: None,
            #[cfg(test)]
            batch_loss_fault: None,
            #[cfg(test)]
            next_update_fault: None,
            train_frame_scale: 1.0,
            next_commit_admit_sink: None,
            fixed_view_guard: std::sync::Mutex::new(()),
        })
    }

    /// Immutable prepared dataset/content payload retained for this owner run.
    pub fn prepared_input_bytes(&self) -> u64 {
        self.prepared_input_bytes
    }

    /// Retained plan + config + prepared-digest typed payload for this owner run.
    pub fn plan_config_bytes(&self) -> u64 {
        self.plan_config_bytes
    }

    /// Readonly schedule for the current lifecycle step (no allocations).
    pub fn peek_next_training_schedule(
        &self,
        cancel: &CancelToken,
    ) -> Result<NativeTrainingSchedule, DomainError> {
        self.consume_training_schedule(1, cancel)
            .map(|(schedule, _)| schedule)
    }

    /// Readonly view of the last committed raw densify/score map.
    /// Unprocessed (EngineLoss power/normalize/clip not applied). `None` when
    /// mode is none or no successful commit has published a map yet.
    pub fn published_raw_score_map(&self) -> Option<&[f32]> {
        self.published_raw_score_map.as_deref()
    }

    pub fn published_raw_score(&self) -> crate::ResolvedRawScoreMap {
        self.published_raw_score
    }

    /// Readonly view of the last consumed per-source raster densify scores.
    pub fn published_raster_score(&self) -> Option<&[f32]> {
        self.published_raster_score
            .as_ref()
            .map(|score| score.scores())
    }

    pub fn published_raster_score_mode(&self) -> Option<spirula_render::DensifyAccumMode> {
        self.published_raster_score
            .as_ref()
            .map(|score| score.mode())
    }

    /// Historical unbound interface. A saved state alone cannot prove which
    /// model/frame/step produced the owner map. Use automatic step publication.
    #[deprecated(note = "unbound states reject; execute_cpu publishes bound raw raster scores")]
    pub fn consume_published_raw_raster_score_cpu(
        &mut self,
        _state: &spirula_render::TrainingForwardState,
        _mode: spirula_render::DensifyAccumMode,
        _options: spirula_render::RasterScoreOptions,
        cancel: &CancelToken,
    ) -> Result<&[f32], DomainError> {
        cancel.check()?;
        Err(unbound_score_error())
    }

    /// Historical diagnostics may use CpuRasterScore directly, but cannot
    /// replace the owner's generation-bound score publication.
    #[deprecated(note = "use CpuRasterScore directly for arbitrary diagnostic maps")]
    pub fn consume_diagnostic_raster_score_cpu(
        &mut self,
        _state: &spirula_render::TrainingForwardState,
        _score_map: &[f32],
        _mode: spirula_render::DensifyAccumMode,
        _label: impl Into<String>,
        _options: spirula_render::RasterScoreOptions,
        cancel: &CancelToken,
    ) -> Result<&[f32], DomainError> {
        cancel.check()?;
        Err(unbound_score_error())
    }

    /// Historical unbound GPU interface. No dispatch or publication occurs.
    #[deprecated(note = "unbound states reject; execute_gpu publishes bound raw raster scores")]
    pub fn consume_published_raw_raster_score_gpu(
        &mut self,
        _ctx: &mut GpuContext,
        _request: &spirula_render::RenderRequest,
        _state: &spirula_render::TrainingForwardState,
        _mode: spirula_render::DensifyAccumMode,
        _options: spirula_render::GpuRasterScoreOptions,
        cancel: &CancelToken,
    ) -> Result<&[f32], DomainError> {
        cancel.check()?;
        Err(unbound_score_error())
    }

    /// Raw diagnostic from this commit's actual pre-update forward/loss.
    /// Conditioning and refinement consumption remain separate, unimplemented gates.
    pub fn published_raw_raster_score(&self) -> Option<&NativeRawRasterScore> {
        self.published_raster_score.as_ref()
    }

    pub fn contract(&self) -> &'static str {
        NATIVE_MODEL_OWNER_STEP_CONTRACT
    }
    pub fn plan(&self) -> &TrainPlan {
        &self.plan
    }
    pub fn prepared_digest(&self) -> &str {
        &self.prepared_digest
    }
    pub fn model(&self) -> &ReferenceSplatModel {
        &self.model
    }
    pub fn lifecycle(&self) -> &NativeFp32StepLifecycle {
        &self.lifecycle
    }
    /// Read-only epoch view for loader/trace. Its legacy JSON alone cannot
    /// restore the native MT19937-64/group state; native checkpoint is pending.
    pub fn sampler(&self) -> &SamplerState {
        &self.sampler
    }
    pub fn committed_trace_steps(&self) -> u64 {
        self.trace.committed_step()
    }
    pub fn dataset(&self) -> &ParsedDataset {
        self.loader.dataset()
    }

    pub fn loss_weights(&self) -> NativeDefaultLossWeights {
        self.loss_weights
    }

    fn ensure_loss_fingerprint(&self) -> Result<(), DomainError> {
        #[cfg(test)]
        if self.loss_ablation_active {
            if self.loss_weights.fingerprint() != self.loss_fingerprint {
                return Err(err(
                    ErrorCode::IntegrityMismatch,
                    "loss_fingerprint",
                    "injected ablation loss weights diverged from their fingerprint",
                ));
            }
            return Ok(());
        }
        let live = resolve_native_default_loss_weights(&self.config)?;
        if live.fingerprint() != self.loss_fingerprint {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "loss_fingerprint",
                "effective loss coefficients differ from the admitted owner fingerprint",
            ));
        }
        if plan_config_sha256(&self.plan.config) != self.plan_config_content_digest {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "plan.config",
                "admitted plan.config text mutated after owner construction",
            ));
        }
        Ok(())
    }

    /// One GPU step. Sampler cursor / lifecycle ages advance only after update
    /// publication. Failure leaves owners and trace commit cursor unchanged.
    pub fn execute_gpu(
        &mut self,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<NativeModelOwnerStepResult, DomainError> {
        self.execute_inner(Some(ctx), None, cancel)
    }

    /// CPU algebra for the same step. When `bias` is provided it must come from
    /// [`NativeFp32StepLifecycle::capture_device_bias_for_next`]; this does not
    /// claim pure-host Metal bit identity.
    pub fn execute_cpu(
        &mut self,
        bias: Option<&NativeDeviceBias>,
        cancel: &CancelToken,
    ) -> Result<NativeModelOwnerStepResult, DomainError> {
        self.execute_inner(None, bias, cancel)
    }

    /// Capture device pow bias for the next lifecycle ages (CPU numerical path).
    pub fn capture_next_device_bias(
        &self,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<NativeDeviceBias, DomainError> {
        self.lifecycle.capture_device_bias_for_next(
            ctx,
            self.model.layout().count(),
            NativeUpdateBudget {
                max_host_bytes: self.budgets.max_host_bytes,
                max_gpu_bytes: self.budgets.max_gpu_bytes,
            },
            cancel,
        )
    }

    // The last committed map remains live through staging of the next step.
    fn retained_step_owner_bytes(&self) -> Result<u64, DomainError> {
        let lifecycle_bytes = self.lifecycle.retained_host_bytes()?;
        let sampler_bytes = self.native_sampler.workspace_bound()?;
        self.prepared_input_bytes
            .checked_add(self.plan_config_bytes)
            .and_then(|v| v.checked_add(self.model.retained_host_bytes()))
            .and_then(|v| v.checked_add(lifecycle_bytes))
            .and_then(|v| v.checked_add(self.sink.retained_host_bytes()))
            .and_then(|v| v.checked_add(sampler_bytes))
            .and_then(|v| v.checked_add(self.trace_workspace_bytes))
            .and_then(|v| {
                let score = self
                    .published_raw_score_map
                    .as_ref()
                    .map_or(0, |m| m.capacity() as u64);
                v.checked_add(score.checked_mul(4)?)
            })
            .and_then(|v| {
                v.checked_add(
                    self.published_raster_score
                        .as_ref()
                        .map_or(0, |s| s.retained_host_bytes()),
                )
            })
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "live owner bytes overflow",
                )
            })
    }

    fn execute_inner(
        &mut self,
        mut ctx: Option<&mut GpuContext>,
        bias: Option<&NativeDeviceBias>,
        cancel: &CancelToken,
    ) -> Result<NativeModelOwnerStepResult, DomainError> {
        cancel.check()?;
        if self.plan.dataset.dataset_id != self.prepared_digest {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "dataset_id",
                "prepared identity drifted from plan",
            ));
        }
        let retained = self.retained_step_owner_bytes()?;
        let loader_bound = self.loader.indexed_payload_bound_bytes()?;
        let _host_after_loader = self
            .budgets
            .max_host_bytes
            .checked_sub(retained)
            .and_then(|v| v.checked_sub(loader_bound))
            .filter(|v| *v > 0)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    format!(
                        "live owners {retained} + loader overlap {loader_bound} leave no step host budget under {}",
                        self.budgets.max_host_bytes
                    ),
                )
            })?;
        if self.native_sampler.batch_size() > 1 {
            return self.execute_split_batch(ctx, bias, cancel);
        }
        let sampler_snapshot = NativeUniformSchedule::clone_epoch_view(&self.sampler, cancel)?;
        let mut next_native_sampler = None;

        if self.sampler.remaining() == 0 {
            if self.sampler.epoch == u64::MAX {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "epoch",
                    "sampler epoch overflow",
                ));
            }
            // Speculative epoch roll for issue/load; restored on any pre-publish
            // failure so cursor/indices stay unchanged until publication.
            let (next, view) = self
                .native_sampler
                .prepare_next_epoch(self.budgets.max_host_bytes, cancel)?;
            next_native_sampler = Some(next);
            self.sampler = view;
        }

        let issued = match self.trace.issue(&self.sampler, &mut self.sink, cancel) {
            Ok(ids) => ids,
            Err(e) => {
                self.sampler = sampler_snapshot;
                return Err(e);
            }
        };
        let frame_id = issued[0];

        let frame = match self.load_issued_frame(frame_id, cancel) {
            Ok(frame) => frame,
            Err(e) => {
                let _ = self.trace.abort(format!("load: {e}"), &mut self.sink);
                self.sampler = sampler_snapshot;
                return Err(e);
            }
        };
        if let Err(e) = self.trace.complete(frame_id, &mut self.sink, cancel) {
            let _ = self.trace.abort(format!("complete: {e}"), &mut self.sink);
            self.sampler = sampler_snapshot;
            return Err(e);
        }
        if let Err(e) = self.trace.consume(frame_id, &mut self.sink, cancel) {
            let _ = self.trace.abort(format!("consume: {e}"), &mut self.sink);
            self.sampler = sampler_snapshot;
            return Err(e);
        }

        // Sink-admit the commit event before any model/lifecycle publication.
        // OOM / oversized / cancel here must not start the update. After a
        // successful update, publish is infallible (no sink I/O, no cancel).
        let admit_err = {
            let sink = self
                .next_commit_admit_sink
                .as_mut()
                .unwrap_or(&mut self.sink);
            self.trace
                .admit_commit_success(&self.sampler, sink, cancel)
                .err()
        };
        self.next_commit_admit_sink = None;
        if let Some(e) = admit_err {
            let _ = self
                .trace
                .abort(format!("admit commit: {e}"), &mut self.sink);
            self.sampler = sampler_snapshot;
            return Err(e);
        }

        let run = match self.run_native_step(ctx.as_deref_mut(), bias, &frame, cancel) {
            Ok(v) => v,
            Err(e) => {
                let _ = self.trace.retract_commit_admit(&mut self.sink);
                let _ = self.trace.abort(format!("step: {e}"), &mut self.sink);
                self.sampler = sampler_snapshot;
                return Err(e);
            }
        };

        let _committed = self.trace.publish_commit_success(&mut self.sampler);
        if let Some(next) = next_native_sampler {
            self.native_sampler = next;
        }
        // Publish raw score only after successful commit; failures leave prior map.
        self.published_raw_score = run.raw_score;
        if run.raw_score.enabled {
            self.published_raw_score_map = run.raw_score_map;
        } else {
            self.published_raw_score_map = None;
        }
        // Every successful commit replaces the old derived publication, including
        // enabled->enabled and enabled->none. Failed steps never reach this point.
        self.published_raster_score = run.raster_score;
        debug_assert!(
            ctx.as_ref()
                .is_none_or(|c| c.resource_accounting().current_bytes == 0)
        );
        Ok(NativeModelOwnerStepResult {
            contract: NATIVE_MODEL_OWNER_STEP_CONTRACT,
            loss_value: run.loss,
            frame_index: frame_id,
            frame_indices: issued,
            sampler_cursor: self.sampler.cursor,
            sampler_epoch: self.sampler.epoch,
            lifecycle_logical_step: self.lifecycle.logical_step(),
            committed_trace_steps: self.trace.committed_step(),
            active_sh: run.active_sh,
            raw_score_mode: run.raw_score.densify_mode,
            raw_score_published: self.published_raw_score_map.is_some(),
        })
    }

    fn execute_split_batch(
        &mut self,
        mut ctx: Option<&mut GpuContext>,
        bias: Option<&NativeDeviceBias>,
        cancel: &CancelToken,
    ) -> Result<NativeModelOwnerStepResult, DomainError> {
        // Stream one decoded image at a time. Reserve loader/cache overlap and
        // batch/trace metadata before epoch staging or image/adjoint allocation.
        let host_left = self
            .budgets
            .max_host_bytes
            .checked_sub(self.retained_step_owner_bytes()?)
            .and_then(|v| v.checked_sub(self.loader.indexed_payload_bound_bytes().ok()?))
            .and_then(|v| {
                v.checked_sub((self.native_sampler.batch_size() as u64).checked_mul(512)?)
            })
            .filter(|v| *v > 0)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "batch_host_bytes",
                    "no bounded split-batch workspace remains",
                )
            })?;
        // Admit score mode/bounds BEFORE any speculative epoch roll so exhausted
        // epochs cannot leave sampler mutated when fold preflight fails.
        let score_fold = self.loss_weights.raw_score.enabled;
        let score_mode = if score_fold {
            Some(native_raw_accum_mode(&self.config)?)
        } else {
            None
        };
        let source_count = self.model.layout().count();
        let capacity = self.model.layout().capacity();
        // Staged/nonresident DeviceF32 fold: live lanes + helper scratch overlap +
        // capacity publication pad + ID list + one map. Old publication bytes are
        // already inside retained_step_owner_bytes().
        let fold_bytes = if score_fold {
            let lanes = if matches!(score_mode, Some(spirula_render::DensifyAccumMode::Avg)) {
                2usize
            } else {
                1
            };
            let train = &self.dataset().split.train;
            let max_pixels = train
                .iter()
                .enumerate()
                .try_fold(0_u64, |largest, (j, &i)| {
                    if j.is_multiple_of(256) {
                        cancel.check()?;
                    }
                    let frame = &self.dataset().frames[i];
                    Ok::<_, DomainError>(
                        largest.max(u64::from(frame.width) * u64::from(frame.height)),
                    )
                })?;
            let map_bytes = max_pixels.checked_mul(4).ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "batch_score_bytes",
                    "raw map bound overflow",
                )
            })?;
            let live = (source_count.checked_mul(4 * lanes).ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "batch_score_bytes",
                    "score lane bound overflow",
                )
            })?) as u64;
            // accumulate_device_f32_frame / finalize_avg_f32 allocate matching scratch.
            let scratch = live
                .checked_add(
                    if matches!(score_mode, Some(spirula_render::DensifyAccumMode::Avg)) {
                        (source_count as u64).checked_mul(4).ok_or_else(|| {
                            err(
                                ErrorCode::AllocationFailed,
                                "batch_score_bytes",
                                "finalize scratch bound overflow",
                            )
                        })?
                    } else {
                        0
                    },
                )
                .ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "batch_score_bytes",
                        "score scratch bound overflow",
                    )
                })?;
            let publication = (capacity.checked_mul(4).ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "batch_score_bytes",
                    "publication pad bound overflow",
                )
            })?) as u64;
            live.checked_add(scratch)
                .and_then(|v| v.checked_add(publication))
                .and_then(|v| v.checked_add(map_bytes))
                .and_then(|v| {
                    v.checked_add(
                        (self.native_sampler.batch_size() as u64)
                            .checked_mul(std::mem::size_of::<usize>() as u64)?,
                    )
                })
                .ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "batch_score_bytes",
                        "score staging bound overflow",
                    )
                })?
        } else {
            0
        };
        let host_left = host_left.checked_sub(fold_bytes).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "batch_host_bytes",
                "no score-fold workspace remains before allocation",
            )
        })?;
        let snapshot = NativeUniformSchedule::clone_epoch_view(&self.sampler, cancel)?;
        let next = if self.sampler.remaining() == 0 {
            let (next, view) = self
                .native_sampler
                .prepare_next_epoch(self.budgets.max_host_bytes, cancel)?;
            self.sampler = view;
            Some(next)
        } else {
            None
        };
        let run = (|| {
            let schedule = next.as_ref().unwrap_or(&self.native_sampler);
            let count = schedule.next_batch_count(self.sampler.cursor)?;
            let issued = self
                .trace
                .issue_count(&self.sampler, count, &mut self.sink, cancel)?;
            let mut batch: Option<crate::NativeSplitBatchGradients> = None;
            let mut active_sh = 0;
            let mut fold_num = if score_fold {
                let mut v = Vec::new();
                v.try_reserve_exact(source_count).map_err(|_| {
                    err(
                        ErrorCode::AllocationFailed,
                        "score_fold",
                        "DeviceF32 num lane reserve failed",
                    )
                })?;
                v.resize(source_count, 0.0_f32);
                Some(v)
            } else {
                None
            };
            let mut fold_den = if matches!(score_mode, Some(spirula_render::DensifyAccumMode::Avg))
            {
                let mut v = Vec::new();
                v.try_reserve_exact(source_count).map_err(|_| {
                    err(
                        ErrorCode::AllocationFailed,
                        "score_fold",
                        "DeviceF32 den lane reserve failed",
                    )
                })?;
                v.resize(source_count, 0.0_f32);
                Some(v)
            } else {
                None
            };
            let mut last_map: Option<Vec<f32>> = None;
            let mut map_source_frame: Option<usize> = None;
            let mut fold_mode = None;
            for (view_index, &id) in issued.iter().enumerate() {
                #[cfg(not(test))]
                let _ = view_index;
                let live = batch.as_ref().map_or(0, |b| b.retained_host_bytes())
                    + last_map.as_ref().map_or(0, |m| (m.capacity() * 4) as u64);
                let remaining = host_left.checked_sub(live).ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "batch_host_bytes",
                        "accumulated adjoints exhaust batch workspace",
                    )
                })?;
                let frame = self.load_issued_frame(id, cancel)?;
                self.trace.complete(id, &mut self.sink, cancel)?;
                self.trace.consume(id, &mut self.sink, cancel)?;
                #[cfg(test)]
                if self
                    .batch_loss_fault
                    .is_some_and(|(index, _)| index == view_index)
                {
                    self.next_loss_fault = self.batch_loss_fault.take().map(|(_, fault)| fault);
                }
                let stage = self.differentiate_native_frame(
                    ctx.as_deref_mut(),
                    &frame,
                    remaining,
                    false,
                    cancel,
                )?;
                active_sh = stage.active_sh;
                // Keep at most the final raw pixel map; never B full-resolution maps.
                if let Some(map) = stage.raw_score_map {
                    last_map = Some(map);
                    map_source_frame = Some(id);
                }
                if let (Some(num), Some(frame_out)) =
                    (fold_num.as_mut(), stage.raster_score_frame.as_ref())
                {
                    cancel.check()?;
                    let mut empty_den = [];
                    let den = fold_den.as_deref_mut().unwrap_or(&mut empty_den);
                    // Staged/nonresident DeviceF32 fold (not ReferenceF64).
                    let scratch = (num.len() as u64)
                        .checked_mul(if den.is_empty() { 4 } else { 8 })
                        .ok_or_else(|| {
                            err(
                                ErrorCode::AllocationFailed,
                                "score_fold",
                                "DeviceF32 fold scratch overflow",
                            )
                        })?;
                    spirula_render::CpuRasterScore::accumulate_device_f32_frame(
                        num, den, frame_out, cancel, scratch,
                    )?;
                    fold_mode = Some(frame_out.mode);
                }
                if let Some(batch) = &mut batch {
                    batch.accumulate(stage.grad, stage.radii, stage.loss, cancel)?;
                } else {
                    batch = Some(crate::NativeSplitBatchGradients::from_frame(
                        stage.grad,
                        stage.radii,
                        stage.loss,
                        cancel,
                    )?);
                }
            }
            let batch =
                batch.ok_or_else(|| err(ErrorCode::InvalidState, "batch", "empty split batch"))?;
            let loss = batch.mean_loss();
            let scale = batch.grad_scale();
            let (mut grad, radii) = batch.into_parts();
            let (_, mut update) = self.consume_training_schedule(issued.len(), cancel)?;
            update.zero_grad = true;
            update.grad_scale = scale;
            let score_live = fold_num.as_ref().map_or(0, |v| (v.capacity() * 4) as u64)
                + fold_den.as_ref().map_or(0, |v| (v.capacity() * 4) as u64)
                + last_map.as_ref().map_or(0, |m| (m.capacity() * 4) as u64);
            let budget = NativeUpdateBudget {
                // Update preflight accounts its gradient packs. The caller's
                // input gradient and radius vectors remain live as well.
                max_host_bytes: host_left
                    .checked_sub(
                        crate::native_gradient_bytes(&grad)
                            + (radii.capacity() * 4) as u64
                            + score_live,
                    )
                    .ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "batch_host_bytes",
                            "no final update workspace",
                        )
                    })?,
                max_gpu_bytes: self.budgets.max_gpu_bytes,
            };
            // All fallible score staging (finalize/pad/IDs/digest/cancel) completes
            // before commit admit, lifecycle update, and trace publish.
            let source_logical_step = self.lifecycle.logical_step();
            let source_model = if score_fold {
                let layout = self.model.layout();
                Some(spirula_render::NativeModelIdentity::for_model(
                    self.model.tensors(),
                    layout.count(),
                    layout.basis(),
                    layout.color_space(),
                    cancel,
                )?)
            } else {
                None
            };
            let published_score = if let (Some(mut num), Some(mode), Some(source_model)) =
                (fold_num, fold_mode, source_model)
            {
                if mode == spirula_render::DensifyAccumMode::Avg {
                    let den = fold_den.as_ref().ok_or_else(|| {
                        err(
                            ErrorCode::InvalidState,
                            "avg_lanes",
                            "Avg fold missing denominator lanes",
                        )
                    })?;
                    let scratch = (num.len() as u64).checked_mul(4).ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "avg_finalize",
                            "finalize scratch overflow",
                        )
                    })?;
                    spirula_render::CpuRasterScore::finalize_avg_f32(
                        &mut num, den, cancel, scratch,
                    )?;
                }
                let scores = pad_capacity_scores(&num, capacity, cancel)?;
                let mut frame_indices = Vec::new();
                frame_indices.try_reserve_exact(issued.len()).map_err(|_| {
                    err(
                        ErrorCode::AllocationFailed,
                        "frame_indices",
                        "batch score frame ID reserve failed",
                    )
                })?;
                if frame_indices.capacity() != issued.len() {
                    return Err(err(
                        ErrorCode::AllocationFailed,
                        "frame_indices",
                        "actual frame ID capacity exceeds preflight bound",
                    ));
                }
                for chunk in issued.chunks(256) {
                    cancel.check()?;
                    frame_indices.extend_from_slice(chunk);
                }
                Some(NativeRawRasterScore {
                    scores,
                    mode,
                    source_model,
                    source_logical_step,
                    frame_index: issued[0],
                    frame_indices,
                    map_source_frame,
                    active_sh,
                })
            } else {
                None
            };
            let sink = self
                .next_commit_admit_sink
                .as_mut()
                .unwrap_or(&mut self.sink);
            let admit = self.trace.admit_commit_success(&self.sampler, sink, cancel);
            self.next_commit_admit_sink = None;
            admit?;
            if let Some(ctx) = ctx.as_deref_mut() {
                #[cfg(test)]
                {
                    let _ = loss_weights_with_test_fault(
                        &mut self.next_update_fault,
                        self.loss_weights,
                        cancel,
                    );
                    apply_loss_gpu_fault(&mut self.next_update_fault, ctx);
                }
                self.lifecycle.update_gpu(
                    ctx,
                    &mut self.model,
                    &mut grad,
                    &radii,
                    update,
                    budget,
                    cancel,
                )?;
            } else {
                self.lifecycle.update_cpu(
                    &mut self.model,
                    &mut grad,
                    &radii,
                    update,
                    budget,
                    cancel,
                    bias,
                )?;
            }
            // No fallible work or cancellation after model publication.
            self.trace.publish_commit_success(&mut self.sampler);
            Ok((issued, loss, active_sh, last_map, published_score))
        })();
        let (issued, loss, active_sh, last_map, published_score) = match run {
            Ok(v) => v,
            Err(e) => {
                let _ = self.trace.retract_commit_admit(&mut self.sink);
                let _ = self
                    .trace
                    .abort(format!("split batch: {e}"), &mut self.sink);
                self.sampler = snapshot;
                return Err(e);
            }
        };
        if let Some(next) = next {
            self.native_sampler = next;
        }
        // Publish only after successful model/lifecycle/sampler transaction.
        self.published_raw_score = self.loss_weights.raw_score;
        if self.loss_weights.raw_score.enabled {
            self.published_raw_score_map = last_map;
            self.published_raster_score = published_score;
        } else {
            self.published_raw_score_map = None;
            self.published_raster_score = None;
        }
        Ok(NativeModelOwnerStepResult {
            contract: NATIVE_MODEL_OWNER_STEP_CONTRACT,
            loss_value: loss,
            frame_index: issued[0],
            frame_indices: issued,
            sampler_cursor: self.sampler.cursor,
            sampler_epoch: self.sampler.epoch,
            lifecycle_logical_step: self.lifecycle.logical_step(),
            committed_trace_steps: self.trace.committed_step(),
            active_sh,
            raw_score_mode: self.loss_weights.raw_score.densify_mode,
            raw_score_published: self.published_raw_score_map.is_some(),
        })
    }

    /// One-shot sink used only for the next commit admission. Lets tests inject
    /// OOM/oversized failures after issue/complete/consume without starving
    /// those earlier events.
    pub fn inject_next_commit_admit_sink(&mut self, sink: BoundedSamplerTraceSink) {
        self.next_commit_admit_sink = Some(sink);
    }

    fn load_issued_frame(
        &self,
        frame_id: usize,
        cancel: &CancelToken,
    ) -> Result<LoadedRgbFrame, DomainError> {
        let mut probe = NativeUniformSchedule::clone_epoch_view(&self.sampler, cancel)?;
        // Probe only the current issued range; the live cursor commits once.
        probe.cursor = self.sampler.frame_indices[self.sampler.cursor..]
            .iter()
            .position(|&id| id == frame_id)
            .map(|offset| self.sampler.cursor + offset)
            .ok_or_else(|| {
                err(
                    ErrorCode::IntegrityMismatch,
                    "frame_index",
                    "issued frame outside remaining epoch",
                )
            })?;
        let batch = self.loader.next_batch(&mut probe, 1, Some(cancel))?;
        let frame = batch.into_iter().next().ok_or_else(|| {
            err(
                ErrorCode::InvalidState,
                "frame",
                "loader returned empty batch for issued frame",
            )
        })?;
        if frame.frame_index != frame_id {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "frame_index",
                "loaded frame diverged from issued sampler index",
            ));
        }
        Ok(frame)
    }

    fn consume_training_schedule(
        &self,
        count: usize,
        cancel: &CancelToken,
    ) -> Result<(NativeTrainingSchedule, crate::NativeFp32UpdateConfig), DomainError> {
        if self.config.split_batch {
            resolve_admitted_native_split_batch_training_update(
                &self.config,
                &self.model,
                self.train_frame_scale,
                &self.lifecycle,
                count,
                cancel,
            )
        } else {
            resolve_admitted_native_training_update_with_lifecycle(
                &self.config,
                &self.model,
                self.train_frame_scale,
                &self.lifecycle,
                cancel,
            )
        }
    }

    /// Post-decode B1 graph live loader charge: quiescent cache + container
    /// metadata capacities plus the owned [`LoadedRgbFrame`] RGB and path
    /// capacities. Requires exclusive sync load (no prefetch); rejects if
    /// decode work is still outstanding.
    fn graph_stage_loader_live_bytes(&self, frame: &LoadedRgbFrame) -> Result<u64, DomainError> {
        let cache = self.loader.quiescent_retained_payload_bytes()?;
        let owned = frame.retained_owned_payload_bytes();
        cache.checked_add(owned).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "loader_bytes",
                format!("quiescent loader live {cache} + owned frame {owned} overflow"),
            )
        })
    }

    fn run_native_step(
        &mut self,
        mut ctx: Option<&mut GpuContext>,
        bias: Option<&NativeDeviceBias>,
        frame: &LoadedRgbFrame,
        cancel: &CancelToken,
    ) -> Result<StepOutputs, DomainError> {
        cancel.check()?;
        let retained = self.retained_step_owner_bytes()?;
        let loader_live = self.graph_stage_loader_live_bytes(frame)?;
        let host_left = self
            .budgets
            .max_host_bytes
            .checked_sub(retained)
            .and_then(|v| v.checked_sub(loader_live))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    format!(
                        "owners {retained} + quiescent loader live {loader_live} \
                         (cache+owned frame) exhaust host budget {}",
                        self.budgets.max_host_bytes
                    ),
                )
            })?;
        let mut stage =
            self.differentiate_native_frame(ctx.as_deref_mut(), frame, host_left, true, cancel)?;
        let (_, mut update) = self.consume_training_schedule(1, cancel)?;
        update.zero_grad = true;
        let budget = NativeUpdateBudget {
            max_host_bytes: stage.update_host,
            max_gpu_bytes: self.budgets.max_gpu_bytes,
        };
        if let Some(ctx) = ctx {
            self.lifecycle.update_gpu(
                ctx,
                &mut self.model,
                &mut stage.grad,
                &stage.radii,
                update,
                budget,
                cancel,
            )?;
        } else {
            self.lifecycle.update_cpu(
                &mut self.model,
                &mut stage.grad,
                &stage.radii,
                update,
                budget,
                cancel,
                bias,
            )?;
        }
        Ok(StepOutputs {
            loss: stage.loss,
            active_sh: stage.active_sh,
            raw_score_map: stage.raw_score_map,
            raw_score: stage.raw_score,
            raster_score: stage.raster_score,
        })
    }
    fn loss_stage_host_left_after_cache_reclaim(
        &self,
        allow_loader_cache_reclaim: bool,
        loss_live: u64,
        frame: &LoadedRgbFrame,
        host_left: &mut u64,
        cancel: &CancelToken,
    ) -> Result<u64, DomainError> {
        cancel.check()?;
        let loss_peak =
            native_default_loss_host_peak(frame.width, frame.height, self.loss_weights)?;
        let required = loss_live.checked_add(loss_peak).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "loss required host overflow",
            )
        })?;
        if required > *host_left && allow_loader_cache_reclaim {
            let deficit = required - *host_left;
            let cache_bytes = self.loader.metrics().cache_bytes;
            if deficit <= cache_bytes {
                let retained = cache_bytes - deficit;
                let released = self
                    .loader
                    .trim_quiescent_cache_to_retained_payload(retained, Some(cancel))?;
                *host_left = host_left.checked_add(released).ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "host_bytes",
                        "cache reclaim credit overflow",
                    )
                })?;
            }
        }
        host_left.checked_sub(loss_live).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "forward/target leave no RGB loss host budget",
            )
        })
    }

    fn differentiate_native_frame(
        &mut self,
        ctx: Option<&mut GpuContext>,
        frame: &LoadedRgbFrame,
        mut host_left: u64,
        allow_loader_cache_reclaim: bool,
        cancel: &CancelToken,
    ) -> Result<FrameAdjoints, DomainError> {
        cancel.check()?;
        #[cfg(test)]
        let mut score_fault = self.next_score_fault.take();
        self.loss_weights
            .validate_for_shape(frame.width, frame.height)?;
        let camera = camera_from_frame(self.loader.dataset(), frame)?;
        let schedule = self.peek_next_training_schedule(cancel)?;
        let step_schedule = schedule.step;

        let layout = self.model.layout();
        let active_basis = layout.basis().activate_sh(step_schedule.active_sh);
        let color_space = layout.color_space();
        let count = layout.count();
        let capacity = layout.capacity();

        let radii_bytes = (capacity as u64).checked_mul(4).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "radii size overflow",
            )
        })?;
        let copies = (frame.rgb.len() as u64)
            .checked_mul(8)
            .and_then(|n| n.checked_add(radii_bytes))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "target/render copy size overflow",
                )
            })?;
        let render_host = host_left.checked_sub(copies).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "target/render/radii copies exceed frame workspace",
            )
        })?;
        let mut options = NativeRenderOptions::default();
        options.max_host_bytes = options.max_host_bytes.min(render_host);
        options.max_gpu_bytes = options.max_gpu_bytes.min(self.budgets.max_gpu_bytes);
        options.forward.composite.max_host_bytes =
            options.forward.composite.max_host_bytes.min(render_host);
        options.forward.composite.max_gpu_bytes = options
            .forward
            .composite
            .max_gpu_bytes
            .min(self.budgets.max_gpu_bytes);

        // Admit the graph before allocating either full-resolution float copy.
        let request = NativeRenderRequest::try_new(
            camera,
            self.model.tensors(),
            count,
            active_basis,
            color_space,
            self.thresholds,
            cancel,
        )?;
        let bounds = spirula_render::NativeRenderBounds::for_request(&request, options)?;
        if bounds.forward_host_peak_bytes > options.max_host_bytes
            || (ctx.is_some() && bounds.gpu_peak_bytes > options.max_gpu_bytes)
        {
            return Err(err(
                ErrorCode::AllocationFailed,
                "frame_bytes",
                "native frame graph exceeds remaining host/device budget before float copies",
            ));
        }
        let target = rgb8_to_f32(&frame.rgb, cancel)?;
        let (loss_value, grad, radii, update_host, raw_map, raw_score, raster) =
            if let Some(ctx) = ctx {
                if ctx.resource_accounting().current_bytes != 0 {
                    return Err(err(
                        ErrorCode::InvalidState,
                        "device_bytes",
                        "GPU context must start the owner step at zero accounted bytes",
                    ));
                }
                device_remainder(ctx, self.budgets.max_gpu_bytes)?;
                let (loss_value, grad, radii, update_host, raw_map, raw_score, raster) = {
                    let request = NativeRenderRequest::try_new(
                        camera,
                        self.model.tensors(),
                        count,
                        active_basis,
                        color_space,
                        self.thresholds,
                        cancel,
                    )?;
                    let forward = NativeRenderer::forward_gpu(ctx, &request, options, cancel)?;
                    let rgb = frame_render_rgb(&forward, cancel)?;
                    let loss_live = rgb
                        .capacity()
                        .checked_add(target.len())
                        .and_then(|n| n.checked_mul(12))
                        .and_then(|n| u64::try_from(n).ok())
                        .and_then(|n| forward.retained_host_bytes().checked_add(n))
                        .ok_or_else(|| {
                            err(
                                ErrorCode::AllocationFailed,
                                "host_bytes",
                                "loss live payload overflow",
                            )
                        })?;
                    let loss_host = self.loss_stage_host_left_after_cache_reclaim(
                        allow_loader_cache_reclaim,
                        loss_live,
                        frame,
                        &mut host_left,
                        cancel,
                    )?;
                    self.ensure_loss_fingerprint()?;
                    let weights = self.loss_weights;
                    #[cfg(test)]
                    let weights =
                        loss_weights_with_test_fault(&mut self.next_loss_fault, weights, cancel);
                    #[cfg(test)]
                    apply_loss_gpu_fault(&mut self.next_loss_fault, ctx);
                    let loss = native_default_loss_gpu(
                        ctx,
                        frame.width,
                        frame.height,
                        &rgb,
                        &target,
                        None,
                        weights,
                        loss_host,
                        self.budgets.max_gpu_bytes,
                        cancel,
                    )?;
                    require_finite_loss(loss.value)?;
                    #[cfg(test)]
                    {
                        if matches!(score_fault, Some(TestLossFault::Cancel)) {
                            cancel.request(spirula_core::CancelReason::User);
                            score_fault = None;
                        }
                        apply_loss_gpu_fault(&mut score_fault, ctx);
                    }
                    let raster = self.reduce_step_raw_score(
                        Some(ctx),
                        &request,
                        &forward,
                        &loss,
                        frame,
                        step_schedule.active_sh,
                        host_left
                            .checked_sub(loss_live + loss.retained_host_bytes)
                            .ok_or_else(|| {
                                err(
                                    ErrorCode::AllocationFailed,
                                    "host_bytes",
                                    "no raw raster score staging budget",
                                )
                            })?,
                        cancel,
                    )?;
                    let score_bytes = raster.as_ref().map_or(0, |(s, out)| {
                        s.retained_host_bytes() + out.retained_host_bytes
                    });
                    let backward_host = host_left
                        .checked_sub(
                            loss.retained_host_bytes
                                + ((rgb.capacity() + target.len()) * 12) as u64
                                + score_bytes
                                + radii_bytes,
                        )
                        .ok_or_else(|| {
                            err(
                                ErrorCode::AllocationFailed,
                                "host_bytes",
                                "no backward staging budget",
                            )
                        })?;
                    let grad = NativeRenderer::backward_gpu(
                        ctx,
                        &request,
                        &forward,
                        &loss.gradients,
                        NativeRenderOptions {
                            max_host_bytes: backward_host,
                            ..options
                        },
                        cancel,
                    )?;
                    let mut radii = Vec::new();
                    radii.try_reserve_exact(capacity).map_err(|_| {
                        err(
                            ErrorCode::AllocationFailed,
                            "radii",
                            "native radii reserve failed",
                        )
                    })?;
                    if radii.capacity() != capacity {
                        return Err(err(
                            ErrorCode::AllocationFailed,
                            "radii",
                            "actual radii capacity exceeds admitted bound",
                        ));
                    }
                    for (i, radius) in forward.normalized_radii().enumerate() {
                        if i.is_multiple_of(256) {
                            cancel.check()?;
                        }
                        radii.push(radius);
                    }
                    require_full_capacity_radii(radii.len(), capacity)?;
                    let live = forward.retained_host_bytes()
                        + loss.retained_host_bytes
                        + (radii.capacity() * 4 + rgb.capacity() * 12 + target.len() * 12) as u64
                        + score_bytes;
                    let update_host = host_left.checked_sub(live).ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "host_bytes",
                            "live forward/loss leave no update host budget",
                        )
                    })?;
                    (
                        loss.value,
                        grad,
                        radii,
                        update_host,
                        loss.raw_score_map,
                        loss.raw_score,
                        raster,
                    )
                };
                (
                    loss_value,
                    grad,
                    radii,
                    update_host,
                    raw_map,
                    raw_score,
                    raster,
                )
            } else {
                let (loss_value, grad, radii, update_host, raw_map, raw_score, raster) = {
                    let request = NativeRenderRequest::try_new(
                        camera,
                        self.model.tensors(),
                        count,
                        active_basis,
                        color_space,
                        self.thresholds,
                        cancel,
                    )?;
                    let forward = NativeRenderer::forward_cpu(&request, options, cancel)?;
                    let rgb = frame_render_rgb(&forward, cancel)?;
                    let loss_live = rgb
                        .capacity()
                        .checked_add(target.len())
                        .and_then(|n| n.checked_mul(12))
                        .and_then(|n| u64::try_from(n).ok())
                        .and_then(|n| forward.retained_host_bytes().checked_add(n))
                        .ok_or_else(|| {
                            err(
                                ErrorCode::AllocationFailed,
                                "host_bytes",
                                "loss live payload overflow",
                            )
                        })?;
                    let loss_host = self.loss_stage_host_left_after_cache_reclaim(
                        allow_loader_cache_reclaim,
                        loss_live,
                        frame,
                        &mut host_left,
                        cancel,
                    )?;
                    self.ensure_loss_fingerprint()?;
                    let weights = self.loss_weights;
                    #[cfg(test)]
                    let weights =
                        loss_weights_with_test_fault(&mut self.next_loss_fault, weights, cancel);
                    let loss = native_default_loss_cpu(
                        frame.width,
                        frame.height,
                        &rgb,
                        &target,
                        None,
                        weights,
                        loss_host,
                        self.budgets.max_gpu_bytes,
                        cancel,
                    )?;
                    require_finite_loss(loss.value)?;
                    let raster = self.reduce_step_raw_score(
                        None,
                        &request,
                        &forward,
                        &loss,
                        frame,
                        step_schedule.active_sh,
                        host_left
                            .checked_sub(loss_live + loss.retained_host_bytes)
                            .ok_or_else(|| {
                                err(
                                    ErrorCode::AllocationFailed,
                                    "host_bytes",
                                    "no raw raster score staging budget",
                                )
                            })?,
                        cancel,
                    )?;
                    let score_bytes = raster.as_ref().map_or(0, |(s, out)| {
                        s.retained_host_bytes() + out.retained_host_bytes
                    });
                    let backward_host = host_left
                        .checked_sub(
                            loss.retained_host_bytes
                                + ((rgb.capacity() + target.len()) * 12) as u64
                                + score_bytes
                                + radii_bytes,
                        )
                        .ok_or_else(|| {
                            err(
                                ErrorCode::AllocationFailed,
                                "host_bytes",
                                "no backward staging budget",
                            )
                        })?;
                    let grad = NativeRenderer::backward_cpu(
                        &request,
                        &forward,
                        &loss.gradients,
                        NativeRenderOptions {
                            max_host_bytes: backward_host,
                            ..options
                        },
                        cancel,
                    )?;
                    let mut radii = Vec::new();
                    radii.try_reserve_exact(capacity).map_err(|_| {
                        err(
                            ErrorCode::AllocationFailed,
                            "radii",
                            "native radii reserve failed",
                        )
                    })?;
                    if radii.capacity() != capacity {
                        return Err(err(
                            ErrorCode::AllocationFailed,
                            "radii",
                            "actual radii capacity exceeds admitted bound",
                        ));
                    }
                    for (i, radius) in forward.normalized_radii().enumerate() {
                        if i.is_multiple_of(256) {
                            cancel.check()?;
                        }
                        radii.push(radius);
                    }
                    require_full_capacity_radii(radii.len(), capacity)?;
                    let live = forward.retained_host_bytes()
                        + loss.retained_host_bytes
                        + (radii.capacity() * 4 + rgb.capacity() * 12 + target.len() * 12) as u64
                        + score_bytes;
                    let update_host = host_left.checked_sub(live).ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "host_bytes",
                            "live forward/loss leave no update host budget",
                        )
                    })?;
                    (
                        loss.value,
                        grad,
                        radii,
                        update_host,
                        loss.raw_score_map,
                        loss.raw_score,
                        raster,
                    )
                };
                (
                    loss_value,
                    grad,
                    radii,
                    update_host,
                    raw_map,
                    raw_score,
                    raster,
                )
            };
        let (raster_score, raster_score_frame) = match raster {
            Some((score, frame_out)) => (Some(score), Some(frame_out)),
            None => (None, None),
        };
        Ok(FrameAdjoints {
            grad,
            radii,
            update_host,
            loss: loss_value,
            active_sh: step_schedule.active_sh,
            raw_score_map: raw_map,
            raw_score,
            raster_score,
            raster_score_frame,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn reduce_step_raw_score(
        &self,
        ctx: Option<&mut GpuContext>,
        request: &NativeRenderRequest<'_>,
        forward: &spirula_render::NativeForwardState,
        loss: &crate::NativeDefaultLossOutput,
        frame: &LoadedRgbFrame,
        active_sh: i32,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Option<(NativeRawRasterScore, spirula_render::RasterScoreOutput)>, DomainError>
    {
        cancel.check()?;
        let Some(map) = &loss.raw_score_map else {
            return Ok(None);
        };
        let mode = native_raw_accum_mode(&self.config)?;
        let capacity = self.model.layout().capacity();
        let publication_bytes = capacity.checked_mul(4).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "raw raster publication overflow",
            )
        })? as u64;
        let scratch_host = max_host_bytes
            .checked_sub(publication_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "raw raster publication exceeds remaining budget",
                )
            })?;
        let options = NativeRenderOptions {
            max_host_bytes: scratch_host,
            max_gpu_bytes: self.budgets.max_gpu_bytes,
            ..Default::default()
        };
        let identity = spirula_render::ScoreMapIdentity::PublishedRaw;
        let out = match ctx {
            Some(ctx) => NativeRenderer::raster_score_gpu(
                ctx, request, forward, map, mode, identity, options, cancel,
            )?,
            None => NativeRenderer::raster_score_cpu(
                request, forward, map, mode, identity, options, cancel,
            )?,
        };
        let scores = checked_raw_scores(
            &out,
            self.model.layout().count(),
            capacity,
            publication_bytes,
            cancel,
        )?;
        let layout = self.model.layout();
        let source_model = spirula_render::NativeModelIdentity::for_model(
            self.model.tensors(),
            layout.count(),
            layout.basis(),
            layout.color_space(),
            cancel,
        )?;
        cancel.check()?;
        let mut frame_indices = Vec::new();
        frame_indices.try_reserve_exact(1).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "frame_indices",
                "raw raster frame ID reserve failed",
            )
        })?;
        frame_indices.push(frame.frame_index);
        Ok(Some((
            NativeRawRasterScore {
                scores,
                mode,
                source_model,
                source_logical_step: self.lifecycle.logical_step(),
                frame_index: frame.frame_index,
                frame_indices,
                map_source_frame: Some(frame.frame_index),
                active_sh,
            },
            out,
        )))
    }
}

struct FrameAdjoints {
    grad: spirula_render::NativeModelGradients,
    radii: Vec<f32>,
    update_host: u64,
    loss: f64,
    active_sh: i32,
    raw_score_map: Option<Vec<f32>>,
    raw_score: crate::ResolvedRawScoreMap,
    raster_score: Option<NativeRawRasterScore>,
    /// DeviceF32 frame retained for split-batch planar Max/Sum/Avg fold only.
    raster_score_frame: Option<spirula_render::RasterScoreOutput>,
}

struct StepOutputs {
    loss: f64,
    active_sh: i32,
    raw_score_map: Option<Vec<f32>>,
    raw_score: crate::ResolvedRawScoreMap,
    raster_score: Option<NativeRawRasterScore>,
}

fn native_raw_accum_mode(
    config: &TrainConfig,
) -> Result<spirula_render::DensifyAccumMode, DomainError> {
    // TrainerCore.cpp forces weighted-mean accumulation for learned scores.
    // This diagnostic uses the same selector but does not implement its ratio map.
    if config.densify_learned_score {
        return Ok(spirula_render::DensifyAccumMode::Avg);
    }
    match config.densify_accum_mode.as_str() {
        "max" => Ok(spirula_render::DensifyAccumMode::Max),
        "sum" => Ok(spirula_render::DensifyAccumMode::Sum),
        "avg" => Ok(spirula_render::DensifyAccumMode::Avg),
        _ => Err(err(
            ErrorCode::UnimplementedOption,
            "densify_accum_mode",
            "raw raster diagnostic requires max, sum or avg",
        )),
    }
}

/// Pad folded DeviceF32 scores from live source count to model capacity (inactive = 0).
fn pad_capacity_scores(
    folded: &[f32],
    capacity: usize,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    cancel.check()?;
    if folded.len() > capacity {
        return Err(err(
            ErrorCode::InvalidArgument,
            "raster_score",
            "folded score count exceeds model capacity",
        ));
    }
    let mut scores = Vec::new();
    scores.try_reserve_exact(capacity).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "raster_score",
            "capacity score pad reserve failed",
        )
    })?;
    if scores.capacity() != capacity {
        return Err(err(
            ErrorCode::AllocationFailed,
            "raster_score",
            "actual score capacity exceeds admitted bound",
        ));
    }
    for chunk in folded.chunks(256) {
        cancel.check()?;
        scores.extend_from_slice(chunk);
    }
    while scores.len() < capacity {
        cancel.check()?;
        let end = scores.len().saturating_add(256).min(capacity);
        scores.resize(end, 0.0);
    }
    cancel.check()?;
    Ok(scores)
}

fn checked_raw_scores(
    out: &spirula_render::RasterScoreOutput,
    count: usize,
    capacity: usize,
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    cancel.check()?;
    out.validate(count)?;
    if count > capacity
        || capacity
            .checked_mul(4)
            .is_none_or(|v| v as u64 > max_host_bytes)
    {
        return Err(err(
            ErrorCode::AllocationFailed,
            "host_bytes",
            "raw raster vector exceeds publication budget",
        ));
    }
    let mut scores = Vec::new();
    scores.try_reserve_exact(capacity).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "raster_score",
            "raw raster vector reserve failed",
        )
    })?;
    if scores.capacity() as u64 * 4 > max_host_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "host_bytes",
            "actual raw raster capacity exceeds publication budget",
        ));
    }
    for i in 0..capacity {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        let score = if i < count {
            out.scores[i].accum_weight as f32
        } else {
            0.0
        };
        if !score.is_finite() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "raster_score",
                "raw raster score cannot be represented as finite f32",
            ));
        }
        scores.push(score);
    }
    cancel.check()?;
    Ok(scores)
}

fn admit_fixed_view_config(config: &TrainConfig) -> Result<(), DomainError> {
    let spaces = spirula_core::TrainingColorSpaces::resolve(config)?;
    let rgb = spirula_core::WorkingColorSpace {
        gamut: spirula_core::ColorGamut::Rec709,
        linear: false,
        transfer: spirula_core::ColorTransfer::Srgb,
    };
    if spaces.image != rgb
        || spaces.splat != rgb
        || config.image_color_gamut != "Rec.709"
        || config.image_color_is_linear != Some(false)
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "eval_color",
            "fixed-view evaluation requires explicit image Rec.709/nonlinear declarations and equal sRGB splat colors; file-metadata inference is unsupported",
        ));
    }
    if config.use_ppisp
        || config.use_bilateral_grid
        || config.use_bilateral_grid_for_geometry
        || config.background_mode != "color"
        || config.background_color != [0.0; 3]
        || config.background_match_luminance
        || config.load_masks
        || config.load_depths
        || config.load_normals
        || config.warp_to_pinhole
        || config.warp_spherical_to_pinhole
        || config.deblur_training_images
        || config.exif_orientation != "none"
        || !matches!(config.train_resolution_divisor, 0.0 | 1.0)
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "eval_pipeline",
            "fixed-view diagnostic requires explicit no appearance/auxiliary/warp/rescale and black constant background",
        ));
    }
    Ok(())
}

#[derive(Debug)]
struct FixedViewPixels {
    prediction: Vec<[f32; 3]>,
    target: Vec<[f32; 3]>,
}

fn fixed_view_pixels(
    pixels: &[spirula_render::CompositePixel],
    rgb: &[u8],
    count: usize,
    check: &mut impl FnMut() -> Result<(), DomainError>,
) -> Result<FixedViewPixels, DomainError> {
    check()?;
    if pixels.len() != count || count.checked_mul(3) != Some(rgb.len()) {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "eval_shape",
            "render/GT do not match verified frame shape",
        ));
    }
    let mut prediction = fallible_rgb_vec(count)?;
    let mut target = fallible_rgb_vec(count)?;
    for (i, (pixel, rgb)) in pixels.iter().zip(rgb.as_chunks::<3>().0.iter()).enumerate() {
        if i.is_multiple_of(1024) {
            check()?;
        }
        prediction.push(clamp_eval_prediction(pixel.rgb)?);
        target.push([
            f32::from(rgb[0]) / 255.0,
            f32::from(rgb[1]) / 255.0,
            f32::from(rgb[2]) / 255.0,
        ]);
    }
    check()?;
    Ok(FixedViewPixels { prediction, target })
}

fn fallible_rgb_vec(pixels: usize) -> Result<Vec<[f32; 3]>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact(pixels).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "eval_rgb",
            "eval float reserve failed",
        )
    })?;
    if out.capacity() != pixels {
        return Err(err(
            ErrorCode::AllocationFailed,
            "eval_rgb",
            "actual float capacity exceeds admitted bound",
        ));
    }
    Ok(out)
}

fn fallible_identity(value: &str) -> Result<String, DomainError> {
    let mut out = String::new();
    out.try_reserve_exact(value.len()).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "eval_identity",
            "identity reserve failed",
        )
    })?;
    if out.capacity() != value.len() {
        return Err(err(
            ErrorCode::AllocationFailed,
            "eval_identity",
            "actual identity capacity exceeds admitted bound",
        ));
    }
    out.push_str(value);
    Ok(out)
}

fn clamp_eval_prediction(rgb: [f64; 3]) -> Result<[f32; 3], DomainError> {
    if rgb
        .iter()
        .any(|v| !v.is_finite() || !(*v as f32).is_finite())
    {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "eval_prediction",
            "nonfinite prediction rejected before clamp",
        ));
    }
    Ok(rgb.map(|v| (v as f32).clamp(0.0, 1.0)))
}

/// Allocation-free native owner config admission (same guards as `try_new`).
///
/// Formal entry calls this before dataset prepare / GPU open / model allocation
/// so unsupported default-medium fields reject without expensive work.
pub fn admit_native_model_owner_config(config: &TrainConfig) -> Result<(), DomainError> {
    admit_config(config)
}

fn admit_config(config: &TrainConfig) -> Result<(), DomainError> {
    crate::reference_admission::validate_reference_training_options(config)?;
    native_raw_accum_mode(config)?;
    if config.primitive != "3dgs" {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "primitive",
            "native model owner admits only primitive=3dgs",
        ));
    }
    // Reject unsupported loss modes before any work; resolver is the source of
    // coefficients once admission succeeds.
    resolve_native_default_loss_weights(config)?;
    if config.quantization_level != 0 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "quantization_level",
            "native model owner rejects quantized optim in this slice",
        ));
    }
    if config.use_fused_proj_bwd_optim {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "use_fused_proj_bwd_optim",
            "native model owner rejects fused proj-bwd-optim in this slice",
        ));
    }
    admit_native_progressive_splat_budget(config)?;
    if !config.use_per_splat_bias_correction {
        return Err(err(
            ErrorCode::InvalidArgument,
            "use_per_splat_bias_correction",
            "lifecycle owner requires per-splat bias correction",
        ));
    }
    Ok(())
}

fn validate_posed_dataset(dataset: &ParsedDataset) -> Result<(), DomainError> {
    if dataset.frames.is_empty() || dataset.split.train.is_empty() {
        return Err(err(
            ErrorCode::InvalidArgument,
            "dataset",
            "prepared dataset needs posed train frames",
        ));
    }
    if dataset.points.num() == 0 {
        return Err(err(
            ErrorCode::InvalidArgument,
            "points",
            "prepared dataset has no seed points",
        ));
    }
    for (index, frame) in dataset.frames.iter().enumerate() {
        if frame.model != CameraModel::Pinhole {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "camera",
                format!("frame {index}: native owner admits pinhole only"),
            ));
        }
        if frame.intrins.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(err(
                ErrorCode::InvalidArgument,
                "intrinsics",
                format!("frame {index}: missing or non-positive intrinsics"),
            ));
        }
        if frame.c2w.iter().any(|v| !v.is_finite()) {
            return Err(err(
                ErrorCode::InvalidArgument,
                "pose",
                format!("frame {index}: non-finite camera pose"),
            ));
        }
        // Raw unposed sequences typically carry identity / zero translation with
        // zero rotation scale; require a usable rotation column norm.
        let col0 = (frame.c2w[0] * frame.c2w[0]
            + frame.c2w[4] * frame.c2w[4]
            + frame.c2w[8] * frame.c2w[8])
            .sqrt();
        if col0 < 1e-6 {
            return Err(err(
                ErrorCode::InvalidArgument,
                "pose",
                format!("frame {index}: unposed/degenerate camera pose rejected"),
            ));
        }
    }
    Ok(())
}

fn camera_from_frame(
    dataset: &ParsedDataset,
    frame: &LoadedRgbFrame,
) -> Result<PinholeCamera, DomainError> {
    let meta = dataset.frames.get(frame.frame_index).ok_or_else(|| {
        err(
            ErrorCode::InvalidArgument,
            "frame",
            "frame index is out of range",
        )
    })?;
    if meta.image_id != frame.image_id || meta.width != frame.width || meta.height != frame.height {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "frame",
            "loaded RGB frame metadata diverges from prepared dataset",
        ));
    }
    if meta.model != CameraModel::Pinhole {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "camera",
            "native owner admits pinhole only",
        ));
    }
    camera_from_meta(meta)
}

fn camera_from_meta(meta: &spirula_io::colmap::LoadedFrame) -> Result<PinholeCamera, DomainError> {
    let c = meta.c2w;
    if c.iter().any(|v| !v.is_finite()) || meta.intrins.iter().any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(err(
            ErrorCode::InvalidArgument,
            "camera",
            "missing pose or intrinsics",
        ));
    }
    let rotation = Mat3::from_row_slice(&[c[0], c[1], c[2], c[4], c[5], c[6], c[8], c[9], c[10]]);
    let translation = spirula_core::Vec3::new(c[3], c[7], c[11]);
    PinholeCamera::try_new(
        meta.width,
        meta.height,
        f64::from(meta.intrins[0]),
        f64::from(meta.intrins[1]),
        f64::from(meta.intrins[2]),
        f64::from(meta.intrins[3]),
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0)?,
        CameraPose::try_new(rotation, translation)?,
    )
}

fn rgb8_to_f32(rgb: &[u8], cancel: &CancelToken) -> Result<Vec<[f32; 3]>, DomainError> {
    cancel.check()?;
    if !rgb.len().is_multiple_of(3) {
        return Err(err(
            ErrorCode::InvalidArgument,
            "image",
            "RGB8 payload length must be a multiple of 3",
        ));
    }
    let mut out = fallible_rgb_vec(rgb.len() / 3)?;
    for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
        if i.is_multiple_of(1024) {
            cancel.check()?;
        }
        out.push([
            f32::from(p[0]) / 255.,
            f32::from(p[1]) / 255.,
            f32::from(p[2]) / 255.,
        ]);
    }
    cancel.check()?;
    Ok(out)
}

fn frame_render_rgb(
    forward: &spirula_render::NativeForwardState,
    cancel: &CancelToken,
) -> Result<Vec<[f32; 3]>, DomainError> {
    cancel.check()?;
    let mut rgb = fallible_rgb_vec(forward.image().pixels.len())?;
    for (i, pixel) in forward.image().pixels.iter().enumerate() {
        if i.is_multiple_of(1024) {
            cancel.check()?;
        }
        let value = pixel.rgb.map(|v| v as f32);
        if value.iter().any(|v| !v.is_finite()) {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "render_rgb",
                "nonfinite f32 rendered RGB",
            ));
        }
        rgb.push(value);
    }
    cancel.check()?;
    Ok(rgb)
}

fn device_remainder(context: &GpuContext, budget: u64) -> Result<u64, DomainError> {
    budget
        .checked_sub(context.resource_accounting().current_bytes)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "device_bytes",
                "live GPU resources exhaust owner device budget",
            )
        })
}

fn require_finite_loss(value: f64) -> Result<(), DomainError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(err(
            ErrorCode::InvalidState,
            "loss",
            "nonfinite RGB loss rejected before update publication",
        ))
    }
}

fn require_full_capacity_radii(len: usize, capacity: usize) -> Result<(), DomainError> {
    if len == capacity {
        Ok(())
    } else {
        Err(err(
            ErrorCode::IntegrityMismatch,
            "radii",
            "forward radii must cover full model capacity",
        ))
    }
}

#[cfg(test)]
mod ablation_tests {
    use super::*;
    use crate::{
        DatasetSummary, GpuCapabilitySnapshot, TrainPlanRequest,
        resolve_native_default_loss_weights, resolve_train_plan,
    };
    use spirula_core::CancelToken;
    use spirula_gpu::{CapabilityRequest, GpuContext};
    use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, load_colmap_dataset};
    use std::path::PathBuf;

    impl NativeModelOwnerStep {
        /// Internal unit-test helper only (cfg(test)). Never exported.
        fn inject_ablation_loss_weights_for_test(&mut self, weights: NativeDefaultLossWeights) {
            self.loss_weights = weights;
            self.loss_fingerprint = weights.fingerprint();
            self.loss_ablation_active = true;
        }
    }

    fn owner_config() -> TrainConfig {
        TrainConfig {
            num_iterations: 4,
            max_steps: Some(4),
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

    fn dataset() -> spirula_io::ParsedDataset {
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap()
    }

    fn plan_for(
        prepared: &PreparedDataset,
        config: TrainConfig,
        gpu: GpuCapabilitySnapshot,
    ) -> crate::TrainPlan {
        let dataset = prepared.dataset();
        let mut request = TrainPlanRequest::new(
            config,
            DatasetSummary {
                dataset_id: prepared.identity().digest.clone(),
                train_images: dataset.split.train.len() as u64,
                eval_images: dataset.split.eval.len() as u64,
                validation_images: dataset.split.validation.len() as u64,
                point_count: dataset.points.num() as u64,
                max_width: dataset.frames.iter().map(|f| f.width).max().unwrap(),
                max_height: dataset.frames.iter().map(|f| f.height).max().unwrap(),
            },
            Some(gpu.clone()),
        );
        if !gpu.is_synthetic_host_test() {
            request = request.with_production_gpu_guard();
        }
        resolve_train_plan(&request).unwrap()
    }

    #[test]
    fn default_progressive_splat_budget_inactive_admits_and_full_cap() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let mut config = owner_config();
        config.progressive_splat_budget = true;
        config.progressive_splat_budget_schedule = "not:a:valid:schedule".into();
        let owner = NativeModelOwnerStep::try_new(
            plan_for(
                &prepared,
                config.clone(),
                GpuCapabilitySnapshot::host_test(),
            ),
            config.clone(),
            prepared,
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            Default::default(),
            &cancel,
        )
        .unwrap();
        let schedule = owner.peek_next_training_schedule(&cancel).unwrap();
        assert!(!schedule.progressive_budget_active);
        assert_eq!(schedule.growth_cap, i64::from(config.cap_max));
    }

    #[test]
    fn training_schedule_consumed_only_after_successful_update() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let config = owner_config();
        let mut owner = NativeModelOwnerStep::try_new(
            plan_for(
                &prepared,
                config.clone(),
                GpuCapabilitySnapshot::host_test(),
            ),
            config,
            prepared,
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            Default::default(),
            &cancel,
        )
        .unwrap();
        assert_eq!(
            owner
                .peek_next_training_schedule(&cancel)
                .unwrap()
                .step
                .logical_step,
            0
        );
        owner.execute_cpu(None, &cancel).unwrap();
        assert_eq!(
            owner
                .peek_next_training_schedule(&cancel)
                .unwrap()
                .step
                .logical_step,
            1
        );
        let life = owner.lifecycle().logical_step();
        owner.next_loss_fault = Some(TestLossFault::InvalidWeight);
        assert!(owner.execute_cpu(None, &cancel).is_err());
        assert_eq!(owner.lifecycle.logical_step(), life);
        assert_eq!(
            owner
                .peek_next_training_schedule(&cancel)
                .unwrap()
                .step
                .logical_step,
            1
        );
        owner.next_loss_fault = None;
        owner.execute_cpu(None, &cancel).unwrap();
        assert_eq!(
            owner
                .peek_next_training_schedule(&cancel)
                .unwrap()
                .step
                .logical_step,
            2
        );
    }

    #[test]
    fn blur0_ablation_two_gpu_steps_differ_from_default_internally() {
        // Plain SSIM (blur_tolerance=0, λ>0) is not an admitted plan identity;
        // exercise it only through the cfg(test) helper, never a public bypass.
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU unavailable: {error:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let report = ctx.report().unwrap();
        let gpu = GpuCapabilitySnapshot::from_device_report(report);
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let config = owner_config();
        let mk = || {
            NativeModelOwnerStep::try_new(
                plan_for(&prepared, config.clone(), gpu.clone()),
                config.clone(),
                prepared.clone(),
                BoundedLoaderConfig {
                    seed: 42,
                    ..Default::default()
                },
                NativeModelOwnerBudgets::default(),
                &cancel,
            )
            .unwrap()
        };
        let mut default_owner = mk();
        let mut blur0_owner = mk();
        let layout_n = default_owner.model().layout().count();
        let start: Vec<f32> = default_owner.model().tensors().means[..layout_n]
            .iter()
            .flat_map(|v| [v.x, v.y, v.z])
            .collect();
        let mut blur0 = resolve_native_default_loss_weights(&config).unwrap();
        blur0.blur_tolerance = 0.0;
        blur0_owner.inject_ablation_loss_weights_for_test(blur0);
        assert_eq!(blur0_owner.loss_weights().blur_tolerance, 0.0);
        assert!((blur0_owner.loss_weights().ssim_lambda - 0.2).abs() < 1e-6);
        let d1 = default_owner.execute_gpu(&mut ctx, &cancel).unwrap();
        let b1 = blur0_owner.execute_gpu(&mut ctx, &cancel).unwrap();
        assert!(
            (d1.loss_value - b1.loss_value).abs() > 1e-8,
            "blur0 vs BT default first-step losses must differ: {} vs {}",
            d1.loss_value,
            b1.loss_value
        );
        let d2 = default_owner.execute_gpu(&mut ctx, &cancel).unwrap();
        let b2 = blur0_owner.execute_gpu(&mut ctx, &cancel).unwrap();
        assert_eq!(d2.committed_trace_steps, 2);
        assert_eq!(b2.committed_trace_steps, 2);
        let def: Vec<f32> = default_owner.model().tensors().means[..layout_n]
            .iter()
            .flat_map(|v| [v.x, v.y, v.z])
            .collect();
        let plain: Vec<f32> = blur0_owner.model().tensors().means[..layout_n]
            .iter()
            .flat_map(|v| [v.x, v.y, v.z])
            .collect();
        let n_mom = layout_n * (14 + default_owner.model().layout().basis().row_floats());
        let def_m1 = default_owner.lifecycle().optimizer().first()[..n_mom].to_vec();
        let plain_m1 = blur0_owner.lifecycle().optimizer().first()[..n_mom].to_vec();
        assert!(def != start && plain != start);
        assert!(
            def != plain || def_m1 != plain_m1,
            "blur0 must differ from BT default on means or Adam m1 after 2 GPU steps"
        );
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        eprintln!(
            "cfg(test) blur0 ablation: loss_d1={:.6} loss_b1={:.6} means_differ={} m1_differ={}",
            d1.loss_value,
            b1.loss_value,
            def != plain,
            def_m1 != plain_m1
        );
    }

    #[test]
    fn post_forward_loss_failure_and_cancel_preserve_full_owner_then_retry() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU: {e:?}"
                );
                return;
            }
        };
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let prepared = PreparedDataset::prepare(dataset(), &CancelToken::new()).unwrap();
        // Multiscale config (API levels=2) so the loss stage is the new pyramid path.
        let faults = [
            TestLossFault::InvalidWeight,
            TestLossFault::Cancel,
            TestLossFault::GpuSubmit,
            TestLossFault::GpuOom,
            TestLossFault::GpuTimeout,
        ];
        for fault in faults {
            let mut config = owner_config();
            config.loss_scale_min_pixels = 0;
            config.num_loss_scales = 1; // API 2 levels
            let mut owner = NativeModelOwnerStep::try_new(
                plan_for(&prepared, config.clone(), gpu.clone()),
                config,
                prepared.clone(),
                BoundedLoaderConfig {
                    seed: 42,
                    ..Default::default()
                },
                Default::default(),
                &CancelToken::new(),
            )
            .unwrap();
            assert_eq!(owner.loss_weights().num_loss_scales, 2);
            owner.execute_gpu(&mut ctx, &CancelToken::new()).unwrap();
            let model = format!("{:?}", owner.model());
            let lifecycle = owner.lifecycle().owner_fingerprint();
            let sampler = owner.sampler().clone();
            let weights = owner.loss_weights();
            let committed = owner.committed_trace_steps();
            let ages: Vec<_> = owner.lifecycle().steps().to_vec();
            let expected = match fault {
                TestLossFault::InvalidWeight => ErrorCode::ValueOutOfRange,
                TestLossFault::Cancel => ErrorCode::Canceled,
                TestLossFault::GpuSubmit => ErrorCode::SubmitFailed,
                TestLossFault::GpuOom => ErrorCode::AllocationFailed,
                TestLossFault::GpuTimeout => ErrorCode::SubmitFailed,
            };
            owner.next_loss_fault = Some(fault);
            let error = owner
                .execute_gpu(&mut ctx, &CancelToken::new())
                .unwrap_err();
            assert_eq!(error.code(), expected, "fault={fault:?}");
            assert!(
                owner.next_loss_fault.is_none(),
                "must reach actual post-forward multiscale loss boundary"
            );
            assert_eq!(format!("{:?}", owner.model()), model);
            assert_eq!(owner.lifecycle().owner_fingerprint(), lifecycle);
            assert_eq!(owner.sampler(), &sampler);
            assert_eq!(owner.loss_weights(), weights);
            assert_eq!(owner.committed_trace_steps(), committed);
            assert_eq!(owner.lifecycle().steps(), ages.as_slice());
            if matches!(fault, TestLossFault::GpuTimeout) {
                ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
                    .unwrap();
            }
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
            let retry = owner.execute_gpu(&mut ctx, &CancelToken::new()).unwrap();
            assert_eq!(retry.committed_trace_steps, committed + 1);
            assert_eq!(retry.lifecycle_logical_step, 2);
        }
    }
    #[test]
    fn committed_score_is_budgeted_before_later_steps_and_survives_rejection() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{e:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let mut config = owner_config();
        config.densify_loss_map_mode = "ssim_cs".into();
        let mut owner = NativeModelOwnerStep::try_new(
            plan_for(&prepared, config.clone(), gpu),
            config,
            prepared,
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            NativeModelOwnerBudgets::default(),
            &cancel,
        )
        .unwrap();
        let original_budget = owner.budgets.max_host_bytes;
        owner.execute_gpu(&mut ctx, &cancel).unwrap();
        for _ in 0..2 {
            let map = owner.published_raw_score_map().unwrap().to_vec();
            let map_bytes = owner.published_raw_score_map.as_ref().unwrap().capacity() as u64 * 4;
            let base = owner.prepared_input_bytes()
                + owner.plan_config_bytes()
                + owner.model.retained_host_bytes()
                + owner.lifecycle.retained_host_bytes().unwrap()
                + owner.sink.retained_host_bytes()
                + NativeUniformSchedule::host_peak_bound(owner.sampler.frame_indices.len())
                    .unwrap()
                + owner.trace_workspace_bytes;
            let raster = owner.published_raw_raster_score().unwrap();
            let raster_bytes = raster.retained_host_bytes();
            let raster_values = raster.scores().to_vec();
            let source_model = raster.source_model();
            assert_eq!(
                owner.retained_step_owner_bytes().unwrap(),
                base + map_bytes + raster_bytes
            );
            let life = owner.lifecycle.owner_fingerprint();
            let cursor = owner.sampler.cursor;
            owner.budgets.max_host_bytes = base + map_bytes + raster_bytes - 1;
            let before = ctx.resource_accounting();
            let e = owner.execute_gpu(&mut ctx, &cancel).unwrap_err();
            assert_eq!(e.code(), ErrorCode::AllocationFailed);
            assert_eq!(
                ctx.resource_accounting().allocated_bytes,
                before.allocated_bytes
            );
            assert_eq!(owner.lifecycle.owner_fingerprint(), life);
            assert_eq!(owner.sampler.cursor, cursor);
            assert_eq!(owner.published_raw_score_map().unwrap(), map);
            assert_eq!(owner.published_raster_score().unwrap(), raster_values);
            assert_eq!(
                owner.published_raw_raster_score().unwrap().source_model(),
                source_model
            );
            owner.budgets.max_host_bytes = original_budget;
            let token = CancelToken::new();
            token.request(spirula_core::CancelReason::User);
            assert!(owner.execute_gpu(&mut ctx, &token).is_err());
            assert_eq!(owner.published_raw_score_map().unwrap(), map);
            assert_eq!(owner.published_raster_score().unwrap(), raster_values);
            owner.execute_gpu(&mut ctx, &cancel).unwrap();
        }
    }

    #[test]
    fn real_step_scores_bind_pre_update_model_frame_step_and_replace_on_next_commit() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{e:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        for mode in ["max", "sum", "avg"] {
            let mut config = owner_config();
            config.densify_accum_mode = mode.into();
            config.densify_loss_map_mode = "ssim_cs".into();
            let make = || {
                let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
                NativeModelOwnerStep::try_new(
                    plan_for(&prepared, config.clone(), gpu.clone()),
                    config.clone(),
                    prepared,
                    BoundedLoaderConfig {
                        seed: 42,
                        ..Default::default()
                    },
                    NativeModelOwnerBudgets::default(),
                    &cancel,
                )
                .unwrap()
            };
            let mut device_owner = make();
            let mut cpu_owner = make();
            let identity = |owner: &NativeModelOwnerStep| {
                let layout = owner.model.layout();
                spirula_render::NativeModelIdentity::for_model(
                    owner.model.tensors(),
                    layout.count(),
                    layout.basis(),
                    layout.color_space(),
                    &cancel,
                )
                .unwrap()
            };
            let before = identity(&device_owner);
            assert_eq!(identity(&cpu_owner), before);
            let bias = cpu_owner
                .capture_next_device_bias(&mut ctx, &cancel)
                .unwrap();
            cpu_owner.execute_cpu(Some(&bias), &cancel).unwrap();
            let first = device_owner.execute_gpu(&mut ctx, &cancel).unwrap();
            let first_scores = device_owner.published_raw_raster_score().unwrap();
            assert_eq!(first_scores.source_model(), before);
            assert_ne!(identity(&device_owner), before);
            assert_eq!(first_scores.source_logical_step(), 0);
            assert_eq!(first_scores.frame_index(), first.frame_index);
            assert_eq!(first_scores.active_sh(), first.active_sh);
            assert_eq!(first_scores.mode().as_str(), mode);
            let count = device_owner.model.layout().count();
            assert_eq!(
                first_scores.scores().len(),
                device_owner.model.layout().capacity()
            );
            assert!(first_scores.scores()[..count].iter().any(|x| *x > 0.0));
            assert!(
                first_scores.scores()[count..]
                    .iter()
                    .all(|x| x.to_bits() == 0)
            );
            let mut max_error = 0.0_f32;
            for (a, b) in first_scores
                .scores()
                .iter()
                .zip(cpu_owner.published_raster_score().unwrap())
            {
                max_error = max_error.max((a - b).abs());
                assert!((a - b).abs() <= 2e-5, "{mode}: {a} vs {b}");
            }
            eprintln!("bound raw raster {mode}: CPU/GPU maxabs={max_error}");
            let second_source = identity(&device_owner);
            let second = device_owner.execute_gpu(&mut ctx, &cancel).unwrap();
            let second_scores = device_owner.published_raw_raster_score().unwrap();
            assert_eq!(second_scores.source_model(), second_source);
            assert_ne!(second_scores.source_model(), before);
            assert_eq!(second_scores.source_logical_step(), 1);
            assert_eq!(second_scores.frame_index(), second.frame_index);
            // Exercise invalidation without adding a production hot-config path.
            let mut none_config = config.clone();
            none_config.densify_loss_map_mode = "none".into();
            device_owner.inject_ablation_loss_weights_for_test(
                resolve_native_default_loss_weights(&none_config).unwrap(),
            );
            device_owner.execute_gpu(&mut ctx, &cancel).unwrap();
            assert!(device_owner.published_raw_score_map().is_none());
            assert!(device_owner.published_raw_raster_score().is_none());
            assert!(device_owner.published_raster_score_mode().is_none());
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }

    #[test]
    fn b1_graph_stage_charges_quiescent_cache_plus_owned_frame() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let config = owner_config();
        let mut owner = NativeModelOwnerStep::try_new(
            plan_for(
                &prepared,
                config.clone(),
                GpuCapabilitySnapshot::host_test(),
            ),
            config,
            prepared,
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            NativeModelOwnerBudgets::default(),
            &cancel,
        )
        .unwrap();
        let frame_id = owner.sampler.frame_indices[owner.sampler.cursor];
        let frame = owner.load_issued_frame(frame_id, &cancel).unwrap();
        let indexed = owner.loader.indexed_payload_bound_bytes().unwrap();
        let cache = owner.loader.quiescent_retained_payload_bytes().unwrap();
        let meta = owner.loader.predecode_metadata_bound_bytes().unwrap();
        assert_eq!(cache, owner.loader.metrics().cache_bytes + meta);
        assert_eq!(owner.loader.metrics().in_flight_bytes, 0);
        assert_eq!(owner.loader.metrics().queue_count, 0);
        let staged = owner.graph_stage_loader_live_bytes(&frame).unwrap();
        assert_eq!(staged, cache + frame.retained_owned_payload_bytes());
        assert!(
            indexed > staged,
            "decode envelope {indexed} must exceed post-decode live {staged}"
        );
        assert!(frame.retained_rgb_bytes() >= frame.rgb.len() as u64);
        let ok = owner.execute_cpu(None, &cancel).unwrap();
        assert_eq!(ok.committed_trace_steps, 1);
        if let Ok(mut ctx) = GpuContext::open(&CapabilityRequest::diagnose_default()) {
            let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
            let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
            let config = owner_config();
            let mut gpu_owner = NativeModelOwnerStep::try_new(
                plan_for(&prepared, config.clone(), gpu),
                config,
                prepared,
                BoundedLoaderConfig {
                    seed: 42,
                    ..Default::default()
                },
                NativeModelOwnerBudgets::default(),
                &cancel,
            )
            .unwrap();
            let frame_id = gpu_owner.sampler.frame_indices[gpu_owner.sampler.cursor];
            let frame = gpu_owner.load_issued_frame(frame_id, &cancel).unwrap();
            let staged = gpu_owner.graph_stage_loader_live_bytes(&frame).unwrap();
            let indexed = gpu_owner.loader.indexed_payload_bound_bytes().unwrap();
            assert!(indexed > staged);
            gpu_owner.execute_gpu(&mut ctx, &cancel).unwrap();
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        } else {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable for staged loader graph smoke"
            );
        }
    }

    #[test]
    fn b1_loss_stage_credit_tracks_only_released_cache() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let config = owner_config();
        let owner = NativeModelOwnerStep::try_new(
            plan_for(
                &prepared,
                config.clone(),
                GpuCapabilitySnapshot::host_test(),
            ),
            config,
            prepared,
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            NativeModelOwnerBudgets::default(),
            &cancel,
        )
        .unwrap();
        let sampler = owner.sampler.clone();
        let mut warm = owner.sampler.clone();
        let frame = owner.loader.next(&mut warm, Some(&cancel)).unwrap();
        let before = owner.loader.metrics().cache_bytes;
        assert!(before > 0);
        let live_copies = frame.retained_rgb_bytes() * 8;
        let loss_peak =
            native_default_loss_host_peak(frame.width, frame.height, owner.loss_weights).unwrap();
        let mut host_left = live_copies + loss_peak - 1;
        let initial = host_left;
        assert_eq!(
            owner
                .loss_stage_host_left_after_cache_reclaim(
                    false,
                    live_copies,
                    &frame,
                    &mut host_left,
                    &cancel,
                )
                .unwrap(),
            loss_peak - 1
        );
        assert_eq!(owner.loader.metrics().cache_bytes, before);
        let loss_budget = owner
            .loss_stage_host_left_after_cache_reclaim(
                true,
                live_copies,
                &frame,
                &mut host_left,
                &cancel,
            )
            .unwrap();
        let released = before - owner.loader.metrics().cache_bytes;
        assert!(released > 0);
        assert_eq!(host_left - initial, released);
        assert!(loss_budget >= loss_peak);
        assert_eq!(
            frame.rgb.len(),
            frame.width as usize * frame.height as usize * 3
        );
        assert_eq!(owner.sampler, sampler);
    }

    #[test]
    fn b1_loader_overlap_rejects_before_decode_or_epoch_mutation() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let config = owner_config();
        assert!(!config.split_batch);
        let mut owner = NativeModelOwnerStep::try_new(
            plan_for(
                &prepared,
                config.clone(),
                GpuCapabilitySnapshot::host_test(),
            ),
            config,
            prepared,
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            NativeModelOwnerBudgets::default(),
            &cancel,
        )
        .unwrap();
        let life = owner.lifecycle.owner_fingerprint();
        let sampler = owner.sampler.clone();
        let commit = owner.trace.committed_step();
        let model = spirula_render::NativeModelIdentity::for_model(
            owner.model.tensors(),
            owner.model.layout().count(),
            owner.model.layout().basis(),
            owner.model.layout().color_space(),
            &cancel,
        )
        .unwrap();
        assert_eq!(owner.loader.metrics().cache_entries, 0);
        assert!(owner.prepared_input_bytes() > 0);
        assert!(owner.plan_config_bytes() > 0);
        let retained = owner.retained_step_owner_bytes().unwrap();
        assert!(
            retained
                >= owner.prepared_input_bytes()
                    + owner.plan_config_bytes()
                    + owner.model.retained_host_bytes()
        );
        let loader = owner.loader.indexed_payload_bound_bytes().unwrap();
        let original = owner.budgets.max_host_bytes;
        owner.budgets.max_host_bytes = retained + loader;
        let err = match owner.execute_cpu(None, &cancel) {
            Ok(_) => panic!("retained+loader with no step remainder must reject"),
            Err(e) => e,
        };
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert!(
            err.message().contains("loader overlap"),
            "{}",
            err.message()
        );
        assert_eq!(owner.loader.metrics().cache_entries, 0);
        assert_eq!(owner.lifecycle.owner_fingerprint(), life);
        assert_eq!(owner.sampler, sampler);
        assert_eq!(owner.trace.committed_step(), commit);
        let after = spirula_render::NativeModelIdentity::for_model(
            owner.model.tensors(),
            owner.model.layout().count(),
            owner.model.layout().basis(),
            owner.model.layout().color_space(),
            &cancel,
        )
        .unwrap();
        assert_eq!(after, model);
        owner.budgets.max_host_bytes = original;
        let ok = owner.execute_cpu(None, &cancel).unwrap();
        assert_eq!(ok.committed_trace_steps, commit + 1);
        assert_eq!(owner.lifecycle.logical_step(), life.logical_step + 1);
        if let Ok(mut ctx) = GpuContext::open(&CapabilityRequest::diagnose_default()) {
            let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
            let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
            let config = owner_config();
            let mut gpu_owner = NativeModelOwnerStep::try_new(
                plan_for(&prepared, config.clone(), gpu),
                config,
                prepared,
                BoundedLoaderConfig {
                    seed: 42,
                    ..Default::default()
                },
                NativeModelOwnerBudgets::default(),
                &cancel,
            )
            .unwrap();
            let retained = gpu_owner.retained_step_owner_bytes().unwrap();
            let loader = gpu_owner.loader.indexed_payload_bound_bytes().unwrap();
            let life = gpu_owner.lifecycle.owner_fingerprint();
            let sampler = gpu_owner.sampler.clone();
            gpu_owner.budgets.max_host_bytes = retained + loader;
            assert_eq!(
                gpu_owner.execute_gpu(&mut ctx, &cancel).unwrap_err().code(),
                ErrorCode::AllocationFailed
            );
            assert_eq!(gpu_owner.loader.metrics().cache_entries, 0);
            assert_eq!(gpu_owner.lifecycle.owner_fingerprint(), life);
            assert_eq!(gpu_owner.sampler, sampler);
            gpu_owner.budgets.max_host_bytes = NativeModelOwnerBudgets::default().max_host_bytes;
            gpu_owner.execute_gpu(&mut ctx, &cancel).unwrap();
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        } else {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU unavailable for B1 loader-overlap smoke"
            );
        }
    }

    #[test]
    fn b1_exhausted_epoch_loader_overlap_keeps_sampler() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let config = owner_config();
        let mut owner = NativeModelOwnerStep::try_new(
            plan_for(
                &prepared,
                config.clone(),
                GpuCapabilitySnapshot::host_test(),
            ),
            config,
            prepared,
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            NativeModelOwnerBudgets::default(),
            &cancel,
        )
        .unwrap();
        while owner.sampler.remaining() > 0 {
            owner.execute_cpu(None, &cancel).unwrap();
        }
        let life = owner.lifecycle.owner_fingerprint();
        let sampler = owner.sampler.clone();
        let commit = owner.trace.committed_step();
        let cache_before = owner.loader.metrics().cache_entries;
        assert_eq!(owner.sampler.remaining(), 0);
        let retained = owner.retained_step_owner_bytes().unwrap();
        let loader = owner.loader.indexed_payload_bound_bytes().unwrap();
        let original = owner.budgets.max_host_bytes;
        owner.budgets.max_host_bytes = retained + loader;
        let err = match owner.execute_cpu(None, &cancel) {
            Ok(_) => panic!("exhausted-epoch loader overlap must reject before roll"),
            Err(e) => e,
        };
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert_eq!(owner.sampler, sampler);
        assert_eq!(owner.lifecycle.owner_fingerprint(), life);
        assert_eq!(owner.trace.committed_step(), commit);
        assert_eq!(owner.loader.metrics().cache_entries, cache_before);
        owner.budgets.max_host_bytes = original;
        let ok = owner.execute_cpu(None, &cancel).unwrap();
        assert!(ok.sampler_epoch > sampler.epoch || ok.sampler_cursor > 0);
        assert_eq!(ok.committed_trace_steps, commit + 1);
    }

    #[test]
    #[allow(deprecated)]
    fn unbound_legacy_inputs_cannot_replace_real_step_publication() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let config = owner_config();
        let mut owner = NativeModelOwnerStep::try_new(
            plan_for(
                &prepared,
                config.clone(),
                GpuCapabilitySnapshot::host_test(),
            ),
            config,
            prepared,
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            Default::default(),
            &cancel,
        )
        .unwrap();
        let frame = owner
            .load_issued_frame(owner.sampler.peek().unwrap(), &cancel)
            .unwrap();
        let camera = camera_from_frame(owner.dataset(), &frame).unwrap();
        let layout = owner.model.layout();
        let request = NativeRenderRequest::try_new(
            camera,
            owner.model.tensors(),
            layout.count(),
            layout.basis().activate_sh(0),
            layout.color_space(),
            owner.thresholds,
            &cancel,
        )
        .unwrap();
        let forward = NativeRenderer::forward_cpu(&request, Default::default(), &cancel).unwrap();
        owner.execute_cpu(None, &cancel).unwrap();
        let publication = owner.published_raster_score().unwrap().to_vec();
        let model = owner.published_raw_raster_score().unwrap().source_model();
        let options = spirula_render::RasterScoreOptions::default();
        assert_eq!(
            owner
                .consume_published_raw_raster_score_cpu(
                    forward.forward(),
                    spirula_render::DensifyAccumMode::Sum,
                    options,
                    &cancel
                )
                .unwrap_err()
                .code(),
            ErrorCode::UnimplementedOption
        );
        let map = vec![1.0; (frame.width * frame.height) as usize];
        assert_eq!(
            owner
                .consume_diagnostic_raster_score_cpu(
                    forward.forward(),
                    &map,
                    spirula_render::DensifyAccumMode::Max,
                    "arbitrary-same-shape",
                    options,
                    &cancel
                )
                .unwrap_err()
                .code(),
            ErrorCode::UnimplementedOption
        );
        assert_eq!(owner.published_raster_score().unwrap(), publication);
        assert_eq!(
            owner.published_raw_raster_score().unwrap().source_model(),
            model
        );
    }

    #[test]
    fn raw_publication_conversion_rejects_f32_overflow_budget_and_cancel() {
        use spirula_render::{
            DensifyAccumMode, RASTER_SCORE_CONTRACT_VERSION, RasterScoreOutput, ScoreArithmetic,
            ScoreMapIdentity, SourceRasterScore,
        };
        let mut out = RasterScoreOutput {
            contract_version: RASTER_SCORE_CONTRACT_VERSION,
            mode: DensifyAccumMode::Sum,
            identity: ScoreMapIdentity::PublishedRaw,
            arithmetic: ScoreArithmetic::DeviceF32,
            width: 1,
            height: 1,
            scores: vec![SourceRasterScore {
                source_index: 0,
                accum_weight: f64::MAX,
                max_weight: 0.5,
                contributing_pixels: 1,
            }],
            avg_num: vec![],
            avg_den: vec![],
            processed_pixels: 1,
            processed_layers: 1,
            cutoff_skipped_layers: 0,
            early_out_pixels: 0,
            retained_host_bytes: 1024,
            host_peak_bound_bytes: 2048,
        };
        out.validate(1).unwrap(); // Finite f64 is legal at this diagnostic boundary.
        assert_eq!(
            checked_raw_scores(&out, 1, 8, 32, &CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange
        );
        out.scores[0].accum_weight = 1.25;
        assert_eq!(
            checked_raw_scores(&out, 1, 8, 31, &CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
        let cancel = CancelToken::new();
        cancel.request(spirula_core::CancelReason::User);
        assert_eq!(
            checked_raw_scores(&out, 1, 8, 32, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );
        let scores = checked_raw_scores(&out, 1, 8, 32, &CancelToken::new()).unwrap();
        assert_eq!(scores, [1.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let mut config = owner_config();
        config.densify_accum_mode = "none".into();
        assert_eq!(
            native_raw_accum_mode(&config).unwrap_err().code(),
            ErrorCode::UnimplementedOption
        );
        config.densify_learned_score = true;
        assert_eq!(
            native_raw_accum_mode(&config).unwrap(),
            DensifyAccumMode::Avg
        );
    }

    #[test]
    fn score_stage_gpu_failure_cancel_and_timeout_keep_both_publications_then_retry() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{e:?}"
                );
                return;
            }
        };
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        for fault in [
            TestLossFault::GpuSubmit,
            TestLossFault::GpuOom,
            TestLossFault::GpuTimeout,
            TestLossFault::Cancel,
        ] {
            let cancel = CancelToken::new();
            let config = owner_config();
            let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
            let mut owner = NativeModelOwnerStep::try_new(
                plan_for(&prepared, config.clone(), gpu.clone()),
                config,
                prepared,
                BoundedLoaderConfig {
                    seed: 42,
                    ..Default::default()
                },
                Default::default(),
                &cancel,
            )
            .unwrap();
            owner.execute_gpu(&mut ctx, &cancel).unwrap();
            let raw = owner.published_raw_score_map().unwrap().to_vec();
            let raster = owner.published_raster_score().unwrap().to_vec();
            let source = owner.published_raw_raster_score().unwrap().source_model();
            let model = format!("{:?}", owner.model());
            let life = owner.lifecycle.owner_fingerprint();
            let sampler = owner.sampler.clone();
            let commit = owner.trace.committed_step();
            owner.next_score_fault = Some(fault);
            let error = owner.execute_gpu(&mut ctx, &cancel).unwrap_err();
            let expected = match fault {
                TestLossFault::GpuSubmit | TestLossFault::GpuTimeout => ErrorCode::SubmitFailed,
                TestLossFault::GpuOom => ErrorCode::AllocationFailed,
                TestLossFault::Cancel => ErrorCode::Canceled,
                TestLossFault::InvalidWeight => unreachable!(),
            };
            assert_eq!(error.code(), expected, "{fault:?}");
            assert_eq!(owner.published_raw_score_map().unwrap(), raw);
            assert_eq!(owner.published_raster_score().unwrap(), raster);
            assert_eq!(
                owner.published_raw_raster_score().unwrap().source_model(),
                source
            );
            assert_eq!(format!("{:?}", owner.model()), model);
            assert_eq!(owner.lifecycle.owner_fingerprint(), life);
            assert_eq!(owner.sampler, sampler);
            assert_eq!(owner.trace.committed_step(), commit);
            ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
                .unwrap();
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
            let result = owner.execute_gpu(&mut ctx, &CancelToken::new()).unwrap();
            assert_eq!(result.committed_trace_steps, commit + 1);
            assert_eq!(
                owner
                    .published_raw_raster_score()
                    .unwrap()
                    .source_logical_step(),
                1
            );
        }
    }
    #[test]
    fn split_batch_second_view_failures_and_preflight_never_publish_partial_updates() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{e:?}"
                );
                return;
            }
        };
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        for fault in [
            TestLossFault::GpuSubmit,
            TestLossFault::GpuOom,
            TestLossFault::GpuTimeout,
            TestLossFault::Cancel,
        ] {
            let token = CancelToken::new();
            let mut ds = dataset();
            let source = ds.frames[0].clone();
            ds.frames = (0..5)
                .map(|i| {
                    let mut f = source.clone();
                    f.name = format!("batch{i}.png");
                    f.image_id = i;
                    f
                })
                .collect();
            ds.split.train = (0..5).rev().collect();
            ds.split.eval.clear();
            ds.split.validation.clear();
            let prepared = PreparedDataset::prepare(ds, &token).unwrap();
            let mut config = owner_config();
            config.split_batch = true;
            config.max_batch_per_epoch = 3;
            config.densify_loss_map_mode = "none".into();
            let mut owner = NativeModelOwnerStep::try_new(
                plan_for(&prepared, config.clone(), gpu.clone()),
                config,
                prepared,
                BoundedLoaderConfig {
                    seed: 42,
                    ..Default::default()
                },
                Default::default(),
                &token,
            )
            .unwrap();
            let before = owner.lifecycle.owner_fingerprint();
            let sampler = owner.sampler.clone();
            let digest = spirula_render::NativeModelIdentity::for_model(
                owner.model.tensors(),
                owner.model.layout().count(),
                owner.model.layout().basis(),
                owner.model.layout().color_space(),
                &token,
            )
            .unwrap();
            let original_budget = owner.budgets.max_host_bytes;
            owner.budgets.max_host_bytes = owner.retained_step_owner_bytes().unwrap()
                + owner.loader.indexed_payload_bound_bytes().unwrap()
                + 512 * 2
                - 1;
            assert_eq!(
                owner.execute_gpu(&mut ctx, &token).unwrap_err().code(),
                ErrorCode::AllocationFailed
            );
            assert_eq!(owner.sampler, sampler);
            assert_eq!(owner.lifecycle.owner_fingerprint(), before);
            owner.budgets.max_host_bytes = original_budget;
            let frame = owner
                .load_issued_frame(owner.sampler.frame_indices[0], &token)
                .unwrap();
            let allocated = ctx.resource_accounting().allocated_bytes;
            assert_eq!(
                owner
                    .differentiate_native_frame(Some(&mut ctx), &frame, 1, false, &token)
                    .err()
                    .expect("float-copy preflight")
                    .code(),
                ErrorCode::AllocationFailed
            );
            assert_eq!(ctx.resource_accounting().allocated_bytes, allocated);
            assert_eq!(owner.lifecycle.owner_fingerprint(), before);
            drop(frame);
            // First native batch for N5/B2 contains two views in the fixed oracle.
            owner.batch_loss_fault = Some((1, fault));
            let error = owner.execute_gpu(&mut ctx, &token).unwrap_err();
            let expected = match fault {
                TestLossFault::GpuSubmit => ErrorCode::SubmitFailed,
                TestLossFault::GpuOom => ErrorCode::AllocationFailed,
                TestLossFault::GpuTimeout => ErrorCode::SubmitFailed,
                TestLossFault::Cancel => ErrorCode::Canceled,
                _ => unreachable!(),
            };
            assert_eq!(error.code(), expected);
            assert_eq!(owner.lifecycle.owner_fingerprint(), before);
            assert_eq!(owner.sampler, sampler);
            assert_eq!(owner.trace.committed_step(), 0);
            assert_eq!(
                spirula_render::NativeModelIdentity::for_model(
                    owner.model.tensors(),
                    owner.model.layout().count(),
                    owner.model.layout().basis(),
                    owner.model.layout().color_space(),
                    &CancelToken::new()
                )
                .unwrap(),
                digest
            );
            ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
                .unwrap();
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
            let result = owner.execute_gpu(&mut ctx, &CancelToken::new()).unwrap();
            assert_eq!(result.frame_indices.len(), 2);
            assert_eq!(result.committed_trace_steps, 1);
            assert!(owner.lifecycle.steps().iter().all(|&age| age == 1));
        }
    }

    fn heterogeneous_owner(
        gpu: GpuCapabilitySnapshot,
        score: &str,
    ) -> (
        spirula_io::TempHarness,
        NativeModelOwnerStep,
        serde_json::Value,
    ) {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-optim/native-heterogeneous-schedule.json"
        ))
        .unwrap();
        let case = fixture["capture"]["cases"][4].clone(); // N11/B4, four shape groups
        let files = spirula_io::TempHarness::new().unwrap();
        let mut ds = dataset();
        let original = ds.frames[0].clone();
        ds.frames = case["widths"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let mut frame = original.clone();
                frame.image_id = i as i32;
                frame.width = v.as_u64().unwrap() as u32;
                // One height per distinct width preserves the oracle's group
                // order/cardinalities while exercising both size axes.
                frame.height = match frame.width {
                    8 => 6,
                    9 => 8,
                    10 => 12,
                    _ => 16,
                };
                frame.name = format!("heterogeneous-{i}.png");
                frame.path = files.child(&frame.name).unwrap();
                frame.intrins = [
                    12.0,
                    12.0,
                    frame.width as f32 / 2.0,
                    frame.height as f32 / 2.0,
                ];
                frame.c2w = [
                    1.0,
                    0.0,
                    0.0,
                    i as f64 * 0.01,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                ];
                let rgb: Vec<_> = (0..frame.width as usize * frame.height as usize * 3)
                    .map(|j| ((j * 13 + i * 41 + 77) % 251) as u8)
                    .collect();
                std::fs::write(
                    &frame.path,
                    spirula_io::encode_preview_png_rgb8(frame.width, frame.height, &rgb, 1 << 20)
                        .unwrap(),
                )
                .unwrap();
                frame
            })
            .collect();
        ds.split.train = (0..ds.frames.len()).rev().collect();
        ds.split.eval.clear();
        ds.split.validation.clear();
        ds.points.points.truncate(3);
        for (i, p) in ds.points.points.iter_mut().enumerate() {
            p.xyz = [
                (i as f64 - 1.0) * 0.15,
                0.02 * i as f64,
                -2.0 - i as f64 * 0.1,
            ];
        }
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(ds, &cancel).unwrap();
        let mut config = owner_config();
        config.split_batch = true;
        config.max_batch_per_epoch = 3;
        config.num_iterations = 30;
        config.max_steps = Some(30);
        config.densify_loss_map_mode = if score == "none" { "none" } else { "loss_full" }.into();
        config.densify_accum_mode = if score == "none" { "max" } else { score }.into();
        config.densify_learned_score = false;
        config.ssim_lambda = 0.0;
        config.l1_weight = 0.0;
        config.l2_weight = 1.0;
        let owner = NativeModelOwnerStep::try_new(
            plan_for(&prepared, config.clone(), gpu),
            config,
            prepared,
            BoundedLoaderConfig {
                seed: case["seed"].as_str().unwrap().parse().unwrap(),
                ..Default::default()
            },
            Default::default(),
            &cancel,
        )
        .unwrap();
        (files, owner, case)
    }

    #[test]
    fn heterogeneous_loader_failure_preserves_prior_publication_then_retries() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{e:?}"
                );
                return;
            }
        };
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let (_files, mut owner, _) = heterogeneous_owner(gpu, "avg");
        owner.execute_gpu(&mut ctx, &CancelToken::new()).unwrap();
        let model = format!("{:?}", owner.model);
        let life = owner.lifecycle.owner_fingerprint();
        let sampler = owner.sampler.clone();
        let map = owner.published_raw_score_map.clone();
        let score = format!("{:?}", owner.published_raster_score);
        // Original second step [1,2,0] + [3]; fail loading the second shape.
        let path = owner.dataset().frames[3].path.clone();
        let original = std::fs::read(&path).unwrap();
        std::fs::write(&path, [0u8; 12]).unwrap();
        assert_eq!(
            owner
                .execute_gpu(&mut ctx, &CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::IntegrityMismatch
        );
        assert_eq!(format!("{:?}", owner.model), model);
        assert_eq!(owner.lifecycle.owner_fingerprint(), life);
        assert_eq!(owner.sampler, sampler);
        assert_eq!(owner.published_raw_score_map, map);
        assert_eq!(format!("{:?}", owner.published_raster_score), score);
        assert_eq!(owner.trace.committed_step(), 1);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        std::fs::write(&path, original).unwrap();
        for fault in [
            TestLossFault::GpuSubmit,
            TestLossFault::GpuOom,
            TestLossFault::GpuTimeout,
            TestLossFault::Cancel,
        ] {
            owner.next_update_fault = Some(fault);
            let error = owner
                .execute_gpu(&mut ctx, &CancelToken::new())
                .unwrap_err();
            assert_eq!(
                error.code(),
                match fault {
                    TestLossFault::GpuOom => ErrorCode::AllocationFailed,
                    TestLossFault::Cancel => ErrorCode::Canceled,
                    _ => ErrorCode::SubmitFailed,
                }
            );
            assert_eq!(format!("{:?}", owner.model), model);
            assert_eq!(owner.lifecycle.owner_fingerprint(), life);
            assert_eq!(owner.sampler, sampler);
            assert_eq!(owner.published_raw_score_map, map);
            assert_eq!(format!("{:?}", owner.published_raster_score), score);
            assert_eq!(owner.trace.committed_step(), 1);
            ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
                .unwrap();
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
        let result = owner.execute_gpu(&mut ctx, &CancelToken::new()).unwrap();
        assert_eq!(result.frame_indices, [1, 2, 0, 3]);
        assert_eq!(result.committed_trace_steps, 2);
    }

    #[test]
    fn heterogeneous_gpu_loss_uses_each_actual_shape_for_automatic_scales() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{e:?}"
                );
                return;
            }
        };
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let cancel = CancelToken::new();
        let (_files, base, case) = heterogeneous_owner(gpu.clone(), "none");
        let prepared = PreparedDataset::prepare(base.dataset().clone(), &cancel).unwrap();
        let mut config = base.config.clone();
        drop(base);
        config.l1_weight = 1.0;
        config.l2_weight = 0.0;
        config.ssim_lambda = 0.2;
        config.num_loss_scales = 0;
        config.loss_scale_min_pixels = 8;
        let mk = || {
            NativeModelOwnerStep::try_new(
                plan_for(&prepared, config.clone(), gpu.clone()),
                config.clone(),
                prepared.clone(),
                BoundedLoaderConfig {
                    seed: case["seed"].as_str().unwrap().parse().unwrap(),
                    ..Default::default()
                },
                Default::default(),
                &cancel,
            )
            .unwrap()
        };
        let mut cpu = mk();
        let mut owner = mk();
        let levels: std::collections::BTreeSet<_> = owner
            .dataset()
            .frames
            .iter()
            .map(|f| crate::effective_loss_scales(1, 8, f.width, f.height))
            .collect();
        assert_eq!(levels, std::collections::BTreeSet::from([1, 2]));
        let expected = cpu.execute_cpu(None, &cancel).unwrap();
        let actual = owner.execute_gpu(&mut ctx, &cancel).unwrap();
        assert_eq!(actual.frame_indices, expected.frame_indices);
        assert!((actual.loss_value - expected.loss_value).abs() <= 2e-5);
        let next = owner.execute_gpu(&mut ctx, &cancel).unwrap();
        assert_eq!(next.frame_indices, [1, 2, 0, 3]);
        assert!(next.loss_value.is_finite());
        assert_eq!(owner.lifecycle.logical_step(), 2);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }

    #[test]
    fn heterogeneous_cpu_score_modes_do_not_change_batch_updates() {
        let (_files, mut baseline, case) =
            heterogeneous_owner(GpuCapabilitySnapshot::host_test(), "none");
        let mut scored: Vec<_> = ["max", "sum", "avg"]
            .into_iter()
            .map(|mode| heterogeneous_owner(GpuCapabilitySnapshot::host_test(), mode))
            .collect();
        for steps in case["epochs"].as_array().unwrap() {
            for _ in steps.as_array().unwrap() {
                let expected = baseline.execute_cpu(None, &CancelToken::new()).unwrap();
                for (_, owner, _) in &mut scored {
                    let actual = owner.execute_cpu(None, &CancelToken::new()).unwrap();
                    assert_eq!(actual.frame_indices, expected.frame_indices);
                    assert_eq!(actual.loss_value, expected.loss_value);
                    assert_eq!(
                        format!("{:?}", owner.model),
                        format!("{:?}", baseline.model)
                    );
                    assert_eq!(
                        owner.lifecycle.owner_fingerprint(),
                        baseline.lifecycle.owner_fingerprint()
                    );
                    assert_eq!(owner.sampler, baseline.sampler);
                }
            }
        }
    }

    #[test]
    fn heterogeneous_gpu_owner_matches_original_schedule_and_retries_second_shape() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{e:?}"
                );
                return;
            }
        };
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        for mode in ["none", "max", "sum", "avg"] {
            let (_files, mut owner, case) = heterogeneous_owner(gpu.clone(), mode);
            let initial = owner.lifecycle.owner_fingerprint();
            let mut commits = 0;
            let mut mixed = 0;
            let mut peak = 0;
            for (epoch, steps) in case["epochs"].as_array().unwrap().iter().enumerate() {
                for step in steps.as_array().unwrap() {
                    let subs = step.as_array().unwrap();
                    let ids: Vec<_> = subs
                        .iter()
                        .flat_map(|s| {
                            s.as_array()
                                .unwrap()
                                .iter()
                                .map(|v| v.as_u64().unwrap() as usize)
                        })
                        .collect();
                    if subs.len() > 1 {
                        mixed += 1;
                        // Fail on the first view of the SECOND shape fragment;
                        // previous shape's forward/loss/VJP has completed.
                        let boundary = subs[0].as_array().unwrap().len();
                        for fault in [
                            TestLossFault::GpuSubmit,
                            TestLossFault::GpuOom,
                            TestLossFault::GpuTimeout,
                            TestLossFault::Cancel,
                        ] {
                            let sampler = owner.sampler.clone();
                            let life = owner.lifecycle.owner_fingerprint();
                            let model = format!("{:?}", owner.model);
                            let published = format!("{:?}", owner.published_raster_score);
                            let map = owner.published_raw_score_map.clone();
                            let trace = owner.trace.committed_step();
                            owner.batch_loss_fault = Some((boundary, fault));
                            let error = owner
                                .execute_gpu(&mut ctx, &CancelToken::new())
                                .unwrap_err();
                            assert_eq!(
                                error.code(),
                                match fault {
                                    TestLossFault::GpuOom => ErrorCode::AllocationFailed,
                                    TestLossFault::Cancel => ErrorCode::Canceled,
                                    _ => ErrorCode::SubmitFailed,
                                }
                            );
                            assert_eq!(owner.sampler, sampler);
                            assert_eq!(owner.lifecycle.owner_fingerprint(), life);
                            assert_eq!(format!("{:?}", owner.model), model);
                            assert_eq!(format!("{:?}", owner.published_raster_score), published);
                            assert_eq!(owner.published_raw_score_map, map);
                            assert_eq!(owner.trace.committed_step(), trace);
                            ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
                                .unwrap();
                            assert_eq!(ctx.resource_accounting().current_bytes, 0);
                        }
                    }
                    let result = owner.execute_gpu(&mut ctx, &CancelToken::new()).unwrap();
                    commits += 1;
                    assert_eq!(result.frame_indices, ids);
                    assert_eq!(result.sampler_epoch, epoch as u64);
                    assert_eq!(result.committed_trace_steps, commits);
                    assert_eq!(owner.lifecycle.logical_step(), commits as i32);
                    assert!(owner.lifecycle.steps().iter().all(|s| *s == commits as i32));
                    if mode != "none" {
                        let score = owner.published_raw_raster_score().unwrap();
                        assert_eq!(score.frame_indices(), ids);
                        let last = *ids.last().unwrap();
                        assert_eq!(score.map_source_frame(), Some(last));
                        assert_eq!(
                            owner.published_raw_score_map().unwrap().len(),
                            owner.dataset().frames[last].width as usize
                                * owner.dataset().frames[last].height as usize
                        );
                    }
                    peak = peak.max(ctx.resource_accounting().peak_bytes);
                    assert_eq!(ctx.resource_accounting().current_bytes, 0);
                }
            }
            assert!(mixed >= 3);
            assert_ne!(owner.lifecycle.owner_fingerprint().first, initial.first);
            eprintln!(
                "heterogeneous mode={mode}, commits={commits}, mixed={mixed}, GPU peak={peak}"
            );
        }
    }

    fn split_score_dataset(n: usize) -> spirula_io::ParsedDataset {
        let mut ds = dataset();
        let source = ds.frames[0].clone();
        ds.frames = (0..n)
            .map(|i| {
                let mut f = source.clone();
                f.name = format!("score{i}.png");
                f.image_id = i as i32;
                f
            })
            .collect();
        ds.split.train = (0..n).rev().collect();
        ds.split.eval.clear();
        ds.split.validation.clear();
        ds
    }

    #[test]
    fn render_floor_batch_is_consumed_and_unsupported_unsplit_fails_before_seed() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(split_score_dataset(7), &cancel).unwrap();
        let make = |cap, split| {
            let mut config = owner_config();
            config.max_batch_per_epoch = 1000;
            config.min_renders_per_refine = 20.0;
            config.refine_every = 1;
            config.max_train_batch_size = cap;
            config.split_batch = split;
            config.densify_loss_map_mode = "none".into();
            NativeModelOwnerStep::try_new(
                plan_for(
                    &prepared,
                    config.clone(),
                    GpuCapabilitySnapshot::host_test(),
                ),
                config,
                prepared.clone(),
                BoundedLoaderConfig {
                    seed: 42,
                    ..Default::default()
                },
                Default::default(),
                &cancel,
            )
        };
        assert!(matches!(make(3, false), Err(e) if e.code()==ErrorCode::UnimplementedOption));
        // An unlimited cap does not enable the reference's expansion branch.
        let mut unexpanded = make(-1, false).unwrap();
        assert_eq!(unexpanded.native_sampler.batch_size(), 1);
        assert_eq!(
            unexpanded
                .execute_cpu(None, &cancel)
                .unwrap()
                .frame_indices
                .len(),
            1
        );
        let mut expanded = make(3, true).unwrap();
        assert_eq!(expanded.native_sampler.batch_size(), 3);
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-optim/native-batch-schedule.json"
        ))
        .unwrap();
        let case = golden["capture"]["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["n"] == 7 && c["batch"] == 3)
            .unwrap();
        for (i, ids) in case["steps"].as_array().unwrap().iter().enumerate() {
            let result = expanded.execute_cpu(None, &cancel).unwrap();
            let expected: Vec<_> = ids
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(result.frame_indices, expected);
            assert_eq!(result.lifecycle_logical_step, i as i32 + 1);
            assert_eq!(result.committed_trace_steps, i as u64 + 1);
        }
        let mut above_n = make(20, true).unwrap();
        assert!(above_n.native_sampler.batch_size() > 7);
        assert_eq!(
            above_n
                .execute_cpu(None, &cancel)
                .unwrap()
                .frame_indices
                .len(),
            7
        );
    }

    #[test]
    fn render_floor_cpu_matches_explicit_batch_and_gpu_retries_without_extra_age() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(c) => c,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{e:?}"
                );
                return;
            }
        };
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let cancel = CancelToken::new();
        let mut ds = split_score_dataset(7);
        for (i, frame) in ds.frames.iter_mut().enumerate() {
            frame.c2w[3] += i as f64 * 0.07;
        }
        let prepared = PreparedDataset::prepare(ds, &cancel).unwrap();
        let make = |floor| {
            let mut config = owner_config();
            config.split_batch = true;
            config.max_batch_per_epoch = if floor { 1000 } else { 2 }; // 7/2 rounds to B4.
            config.min_renders_per_refine = if floor { 20.0 } else { 0.0 };
            config.refine_every = 1;
            config.max_train_batch_size = 4;
            config.densify_loss_map_mode = "none".into();
            NativeModelOwnerStep::try_new(
                plan_for(&prepared, config.clone(), gpu.clone()),
                config,
                prepared.clone(),
                BoundedLoaderConfig {
                    seed: 42,
                    ..Default::default()
                },
                Default::default(),
                &cancel,
            )
            .unwrap()
        };
        let mut cpu_floor = make(true);
        let mut cpu_explicit = make(false);
        let mut expected_ids = Vec::new();
        for _ in 0..6 {
            let actual = cpu_floor.execute_cpu(None, &cancel).unwrap();
            let expected = cpu_explicit.execute_cpu(None, &cancel).unwrap();
            assert_eq!(actual.frame_indices, expected.frame_indices);
            expected_ids.push(actual.frame_indices);
            assert_eq!(actual.loss_value, expected.loss_value);
            assert_eq!(
                format!("{:?}", cpu_floor.model),
                format!("{:?}", cpu_explicit.model)
            );
            assert_eq!(
                cpu_floor.lifecycle.owner_fingerprint(),
                cpu_explicit.lifecycle.owner_fingerprint()
            );
        }
        let mut floor = make(true);
        let reference_sampler = make(false);
        assert_eq!(floor.native_sampler, reference_sampler.native_sampler);
        assert_eq!(floor.native_sampler.batch_size(), 4);
        let initial = floor.lifecycle.owner_fingerprint();
        for i in 0..6 {
            for fault in [
                TestLossFault::GpuSubmit,
                TestLossFault::GpuOom,
                TestLossFault::GpuTimeout,
                TestLossFault::Cancel,
            ] {
                let old = floor.lifecycle.owner_fingerprint();
                let model = format!("{:?}", floor.model);
                let sampler = floor.sampler.clone();
                floor.batch_loss_fault = Some((1, fault));
                assert!(floor.execute_gpu(&mut ctx, &CancelToken::new()).is_err());
                assert_eq!(floor.lifecycle.owner_fingerprint(), old);
                assert_eq!(floor.sampler, sampler);
                assert_eq!(format!("{:?}", floor.model), model);
                ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
                    .unwrap();
                assert_eq!(ctx.resource_accounting().current_bytes, 0);
            }
            let got = floor.execute_gpu(&mut ctx, &cancel).unwrap();
            assert_eq!(got.frame_indices, expected_ids[i as usize]);
            assert_eq!(got.sampler_epoch, (i / 2) as u64);
            assert!(got.loss_value.is_finite());
            assert_eq!(got.committed_trace_steps, i as u64 + 1);
            assert_eq!(got.lifecycle_logical_step, i + 1);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
        assert_ne!(floor.lifecycle.owner_fingerprint().first, initial.first);
        eprintln!(
            "render-floor GPU: 6 commits/3 epochs, 24 faults/retries, peak={} B",
            ctx.resource_accounting().peak_bytes
        );
    }

    #[test]
    fn split_batch_raw_score_collection_does_not_change_cpu_update() {
        let gpu = GpuCapabilitySnapshot::host_test();
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(split_score_dataset(4), &cancel).unwrap();

        let make = |score_mode: &str| {
            let mut config = owner_config();
            config.split_batch = true;
            config.max_batch_per_epoch = 2;
            config.densify_loss_map_mode = score_mode.to_owned();
            config.densify_accum_mode = "max".into();
            NativeModelOwnerStep::try_new(
                plan_for(&prepared, config.clone(), gpu.clone()),
                config,
                prepared.clone(),
                BoundedLoaderConfig {
                    seed: 42,
                    ..Default::default()
                },
                NativeModelOwnerBudgets::default(),
                &cancel,
            )
            .unwrap()
        };
        let mut score_none = make("none");
        let mut score_enabled = make("loss_full");

        let model_rows = |owner: &NativeModelOwnerStep| {
            let tensors = owner.model().tensors();
            let sh_per_splat = tensors.features_sh.len() / tensors.means.len();
            (0..tensors.means.len())
                .flat_map(|i| {
                    tensors.means[i]
                        .iter()
                        .chain(&tensors.quats_wxyz[i])
                        .chain(tensors.scales_log[i].iter())
                        .chain(std::iter::once(&tensors.opacities_logit[i]))
                        .chain(tensors.features_dc[i].iter())
                        .chain(&tensors.features_sh[i * sh_per_splat..(i + 1) * sh_per_splat])
                        .copied()
                })
                .collect::<Vec<_>>()
        };
        let same = |left: &[f32], right: &[f32], what: &str| {
            assert_eq!(left.len(), right.len(), "{what} length");
            for (i, (&a, &b)) in left.iter().zip(right).enumerate() {
                let tolerance = 2e-5 + 3e-5 * b.abs();
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance,
                    "{what}[{i}] differs with score collection enabled: {a} vs {b}, tolerance {tolerance}"
                );
            }
        };

        assert_eq!(model_rows(&score_none), model_rows(&score_enabled));
        let none_step = score_none.execute_cpu(None, &cancel).unwrap();
        let scored_step = score_enabled.execute_cpu(None, &cancel).unwrap();
        assert_eq!(none_step.frame_indices, scored_step.frame_indices);
        assert_eq!(none_step.lifecycle_logical_step, 1);
        assert_eq!(scored_step.lifecycle_logical_step, 1);
        assert!(!none_step.raw_score_published);
        assert!(scored_step.raw_score_published);
        assert_eq!(
            none_step.loss_value.to_bits(),
            scored_step.loss_value.to_bits()
        );

        same(
            &model_rows(&score_none),
            &model_rows(&score_enabled),
            "model parameters",
        );
        same(
            score_none.lifecycle().optimizer().first(),
            score_enabled.lifecycle().optimizer().first(),
            "first moments",
        );
        same(
            score_none.lifecycle().optimizer().second(),
            score_enabled.lifecycle().optimizer().second(),
            "second moments",
        );
        assert_eq!(
            score_none.lifecycle().steps(),
            score_enabled.lifecycle().steps(),
            "per-splat ages"
        );
        assert_eq!(score_none.sampler(), score_enabled.sampler());
    }

    #[test]
    fn split_batch_rejects_unadmitted_raw_ssim_score_maps() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(split_score_dataset(5), &cancel).unwrap();
        let mut config = owner_config();
        config.split_batch = true;
        config.max_batch_per_epoch = 3;
        // SSIM_CS is an unadmitted RAW densify map in this slice, not conditioning.
        config.densify_loss_map_mode = "ssim_cs".into();
        config.densify_accum_mode = "avg".into();
        let err = match NativeModelOwnerStep::try_new(
            plan_for(
                &prepared,
                config.clone(),
                GpuCapabilitySnapshot::host_test(),
            ),
            config,
            prepared,
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            Default::default(),
            &cancel,
        ) {
            Ok(_) => panic!("unadmitted raw SSIM split-batch score must be rejected"),
            Err(e) => e,
        };
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
    }

    #[test]
    fn exhausted_epoch_score_preflight_keeps_sampler_and_prior_publication() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{e:?}"
                );
                return;
            }
        };
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let cancel = CancelToken::new();
        // N2/B2: one batch exhausts the epoch; next call must epoch-roll.
        let prepared = PreparedDataset::prepare(split_score_dataset(2), &cancel).unwrap();
        let mut config = owner_config();
        config.split_batch = true;
        config.max_batch_per_epoch = 1;
        config.densify_loss_map_mode = "loss_full".into();
        config.densify_accum_mode = "avg".into();
        let mut owner = NativeModelOwnerStep::try_new(
            plan_for(&prepared, config.clone(), gpu),
            config,
            prepared,
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            Default::default(),
            &cancel,
        )
        .unwrap();
        let first = owner.execute_gpu(&mut ctx, &cancel).unwrap();
        assert_eq!(first.frame_indices.len(), 2);
        assert_eq!(owner.sampler.remaining(), 0);
        let prior_map = owner.published_raw_score_map().unwrap().to_vec();
        let prior_score = owner.published_raster_score().unwrap().to_vec();
        let prior_id = owner.published_raw_raster_score().unwrap().source_model();
        let prior_step = owner
            .published_raw_raster_score()
            .unwrap()
            .source_logical_step();
        let life = owner.lifecycle.owner_fingerprint();
        let sampler = owner.sampler.clone();
        let digest = spirula_render::NativeModelIdentity::for_model(
            owner.model.tensors(),
            owner.model.layout().count(),
            owner.model.layout().basis(),
            owner.model.layout().color_space(),
            &cancel,
        )
        .unwrap();
        let commit = owner.trace.committed_step();
        // Starve score-fold workspace while prior publication remains live.
        let fold_need = {
            let capacity = owner.model.layout().capacity() as u64;
            let map = (prior_map.capacity() as u64) * 4;
            capacity * 8 + map + 2 * std::mem::size_of::<usize>() as u64
        };
        owner.budgets.max_host_bytes = owner.retained_step_owner_bytes().unwrap()
            + owner.loader.indexed_payload_bound_bytes().unwrap()
            + 512 * 2
            + fold_need
            - 1;
        let err = owner.execute_gpu(&mut ctx, &cancel).unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert_eq!(owner.sampler, sampler);
        assert_eq!(owner.sampler.remaining(), 0);
        assert_eq!(owner.lifecycle.owner_fingerprint(), life);
        assert_eq!(owner.trace.committed_step(), commit);
        assert_eq!(owner.published_raw_score_map().unwrap(), prior_map);
        assert_eq!(owner.published_raster_score().unwrap(), prior_score);
        assert_eq!(
            owner.published_raw_raster_score().unwrap().source_model(),
            prior_id
        );
        assert_eq!(
            owner
                .published_raw_raster_score()
                .unwrap()
                .source_logical_step(),
            prior_step
        );
        assert_eq!(
            spirula_render::NativeModelIdentity::for_model(
                owner.model.tensors(),
                owner.model.layout().count(),
                owner.model.layout().basis(),
                owner.model.layout().color_space(),
                &CancelToken::new()
            )
            .unwrap(),
            digest
        );
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }

    #[test]
    fn split_batch_raw_score_fold_cpu_gpu_bind_sources_and_survive_second_view_cancel() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{e:?}"
                );
                return;
            }
        };
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        for mode in ["max", "sum", "avg"] {
            let cancel = CancelToken::new();
            // N4 / max_batch_per_epoch=2 → B2 with no single-view tail, so the
            // second-view cancel inject always hits a multi-view batch.
            let prepared = PreparedDataset::prepare(split_score_dataset(4), &cancel).unwrap();
            let mut config = owner_config();
            config.split_batch = true;
            config.max_batch_per_epoch = 2;
            config.densify_loss_map_mode = "loss_full".into();
            config.densify_accum_mode = mode.into();
            let make = || {
                NativeModelOwnerStep::try_new(
                    plan_for(&prepared, config.clone(), gpu.clone()),
                    config.clone(),
                    prepared.clone(),
                    BoundedLoaderConfig {
                        seed: 42,
                        ..Default::default()
                    },
                    Default::default(),
                    &cancel,
                )
                .unwrap()
            };
            let mut gpu_owner = make();
            let mut cpu_owner = make();
            let before = spirula_render::NativeModelIdentity::for_model(
                gpu_owner.model.tensors(),
                gpu_owner.model.layout().count(),
                gpu_owner.model.layout().basis(),
                gpu_owner.model.layout().color_space(),
                &cancel,
            )
            .unwrap();
            let bias = cpu_owner
                .capture_next_device_bias(&mut ctx, &cancel)
                .unwrap();
            let cpu = cpu_owner.execute_cpu(Some(&bias), &cancel).unwrap();
            let gpu_step = gpu_owner.execute_gpu(&mut ctx, &cancel).unwrap();
            assert_eq!(gpu_step.frame_indices, cpu.frame_indices);
            assert!(gpu_step.frame_indices.len() >= 2);
            let published = gpu_owner.published_raw_raster_score().unwrap();
            assert_eq!(published.source_model(), before);
            assert_eq!(published.source_logical_step(), 0);
            assert_eq!(published.frame_index(), gpu_step.frame_indices[0]);
            assert_eq!(published.frame_indices(), gpu_step.frame_indices.as_slice());
            assert_eq!(
                published.map_source_frame(),
                Some(*gpu_step.frame_indices.last().unwrap())
            );
            assert_eq!(published.mode().as_str(), mode);
            let count = gpu_owner.model.layout().count();
            assert!(published.scores()[..count].iter().any(|v| *v > 0.0));
            assert!(published.scores()[count..].iter().all(|v| v.to_bits() == 0));
            let mut max_err = 0.0_f32;
            for (a, b) in published
                .scores()
                .iter()
                .zip(cpu_owner.published_raster_score().unwrap())
            {
                let err = (a - b).abs();
                max_err = max_err.max(err);
                // Same continuous gate as native-split-batch golden.
                let tol = 2e-5 + 3e-5 * b.abs();
                assert!(err <= tol, "{mode}: cpu/gpu score {a} vs {b} tol={tol}");
            }
            eprintln!("split-batch raw fold {mode}: CPU/GPU maxabs={max_err}");
            assert!(gpu_owner.lifecycle.steps().iter().all(|&age| age == 1));
            // Scored publication survives second-view faults and commit-admit OOM.
            let prior = published.scores().to_vec();
            let prior_map = gpu_owner.published_raw_score_map().unwrap().to_vec();
            let prior_model = published.source_model();
            let prior_ids = published.frame_indices().to_vec();
            let prior_map_src = published.map_source_frame();
            let life = gpu_owner.lifecycle.owner_fingerprint();
            let sampler = gpu_owner.sampler.clone();
            let commit = gpu_owner.trace.committed_step();
            let digest = spirula_render::NativeModelIdentity::for_model(
                gpu_owner.model.tensors(),
                gpu_owner.model.layout().count(),
                gpu_owner.model.layout().basis(),
                gpu_owner.model.layout().color_space(),
                &CancelToken::new(),
            )
            .unwrap();
            let assert_prior = |owner: &NativeModelOwnerStep| {
                assert_eq!(owner.lifecycle.owner_fingerprint(), life);
                assert_eq!(owner.sampler, sampler);
                assert_eq!(owner.trace.committed_step(), commit);
                assert_eq!(owner.published_raster_score().unwrap(), prior);
                assert_eq!(owner.published_raw_score_map().unwrap(), prior_map);
                let score = owner.published_raw_raster_score().unwrap();
                assert_eq!(score.source_model(), prior_model);
                assert_eq!(score.frame_indices(), prior_ids.as_slice());
                assert_eq!(score.map_source_frame(), prior_map_src);
                assert_eq!(
                    spirula_render::NativeModelIdentity::for_model(
                        owner.model.tensors(),
                        owner.model.layout().count(),
                        owner.model.layout().basis(),
                        owner.model.layout().color_space(),
                        &CancelToken::new()
                    )
                    .unwrap(),
                    digest
                );
            };
            for fault in [
                TestLossFault::GpuSubmit,
                TestLossFault::GpuOom,
                TestLossFault::GpuTimeout,
                TestLossFault::Cancel,
            ] {
                let token = CancelToken::new();
                gpu_owner.batch_loss_fault = Some((1, fault));
                let err = gpu_owner.execute_gpu(&mut ctx, &token).unwrap_err();
                let expected = match fault {
                    TestLossFault::GpuSubmit | TestLossFault::GpuTimeout => ErrorCode::SubmitFailed,
                    TestLossFault::GpuOom => ErrorCode::AllocationFailed,
                    TestLossFault::Cancel => ErrorCode::Canceled,
                    TestLossFault::InvalidWeight => unreachable!(),
                };
                assert_eq!(err.code(), expected, "{mode}/{fault:?}");
                assert_prior(&gpu_owner);
                ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
                    .unwrap();
                assert_eq!(ctx.resource_accounting().current_bytes, 0);
            }
            let empty = BoundedSamplerTraceSink::empty_storage_bound_bytes(64).unwrap();
            let rejecting = BoundedSamplerTraceSink::try_new(64, empty).unwrap();
            gpu_owner.inject_next_commit_admit_sink(rejecting);
            let err = gpu_owner
                .execute_gpu(&mut ctx, &CancelToken::new())
                .unwrap_err();
            assert_eq!(err.code(), ErrorCode::AllocationFailed);
            assert_prior(&gpu_owner);
            let again = gpu_owner
                .execute_gpu(&mut ctx, &CancelToken::new())
                .unwrap();
            assert_eq!(again.committed_trace_steps, commit + 1);
            assert_eq!(
                gpu_owner
                    .published_raw_raster_score()
                    .unwrap()
                    .source_logical_step(),
                1
            );
            assert_eq!(again.frame_indices.len(), 2);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
}

#[cfg(test)]
#[path = "native_fixed_view_tests.rs"]
mod fixed_view_tests;
