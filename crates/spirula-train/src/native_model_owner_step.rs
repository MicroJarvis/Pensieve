//! Narrow application-facing native model-owner training-step adapter.
//!
//! Owns [`ReferenceSplatModel`] + [`NativeFp32StepLifecycle`] and runs one
//! prepared RGB views through forward → RGB loss → backward → lifecycle
//! pre-step update. Opt-in [`SamplerTraceBoundary`] records issue/complete/
//! consume/commit; the default [`crate::TrainingWorker`] path is unchanged.
use std::borrow::Cow;
use std::sync::Arc;
use std::time::Instant;

use crate::formal_native_admission::NativeBackgroundPattern;
use crate::gpu_appearance_forward::{AppearanceBackground, AppearanceBridge, AppearanceVjpPolicy};
use crate::native_alpha_loss::{AlphaLossWeights, AlphaPyramidInput};
use crate::native_default_loss::{
    native_default_loss_cpu_with_alpha, native_default_loss_gpu_with_alpha,
};
use crate::{
    BoundedSamplerTraceSink, CompletionPolicy, Level1QuantStorage, Level1StorageBounds,
    Level1StorageLayout, NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY, NativeDefaultLossFingerprint,
    NativeDefaultLossWeights, NativeDeviceBias, NativeFp32Optimizer, NativeFp32StepLifecycle,
    NativeImage16Budget, NativeOwnerSetupBounds, NativeTrainingSchedule, NativeUpdateBudget,
    ReferenceModelLayout, ReferenceSplatModel, SamplerScheduleAdmit, SamplerTraceBoundary,
    TrainPlan, admit_native_progressive_splat_budget, native_default_loss_host_peak,
    native_owner_plan_config_payload_bytes, resolve_admitted_native_fp32_update_with_lifecycle,
    resolve_admitted_native_split_batch_update, resolve_native_default_loss_weights,
    resolve_native_image_storage_from_config,
};
use nalgebra::{Matrix3, Vector3};
use sha2::{Digest, Sha256};
use spirula_core::{
    CameraModel, CameraPose, CancelToken, ColorGamut, ColorTransfer, ContextKey, DomainError,
    ErrorCode, Mat3, OpenCvDistortion, PinholeCamera, TrainConfig, WorkingColorSpace,
};
use spirula_gpu::GpuContext;
use spirula_io::{
    BoundedDatasetLoader, BoundedLoaderConfig, DeficitSamplingConfig, DeficitViewStat,
    LoadedRgbFrame, MaskPartition, MaskRow, NativeUniformSamplerSnapshot, NativeUniformSchedule,
    ParsedDataset, PreparedColmapMasks, PreparedDataset, SamplerState,
};
use spirula_render::{
    NativeModelGradients, NativeRenderOptions, NativeRenderRequest, NativeRenderer,
    RenderThresholds, TrainingTileMask,
};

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

/// Host-side timing and admitted resource bounds for one common held-out view.
///
/// The elapsed fields measure the application-visible evaluation stages. The
/// resource fields are preflight bounds, not allocator or driver peak samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeEvalTelemetry {
    pub io_elapsed_ns: u64,
    pub render_elapsed_ns: u64,
    pub metric_elapsed_ns: u64,
    pub host_peak_bound_bytes: u64,
    pub gpu_peak_bound_bytes: u64,
}

fn elapsed_ns(start: std::time::Instant) -> u64 {
    start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}

#[derive(Clone, Copy, Debug)]
pub struct NativeFixedViewBounds {
    pub host_peak_bytes: u64,
    pub gpu_peak_bytes: u64,
    pub loader_payload_bytes: u64,
    pub max_pixels: u64,
    pub operation_host_bytes: u64,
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

impl NativeModelOwnerBudgets {
    fn render_options(self) -> NativeRenderOptions {
        let mut options = NativeRenderOptions::default();
        let default = Self::default();
        let multiplier = (self.max_host_bytes / default.max_host_bytes)
            .min(self.max_gpu_bytes / default.max_gpu_bytes);
        let composite = &mut options.forward.composite;
        if multiplier > 1 {
            let tile_area = u64::from(composite.tile.tile_size).pow(2);
            let pairs = composite
                .max_pairs
                .saturating_mul(multiplier)
                .min(u64::from(u32::MAX) / tile_area);
            let visits = pairs * tile_area;
            composite.max_pairs = pairs;
            composite.tile.max_pairs = pairs;
            composite.sort.max_pairs = pairs;
            composite.sort.max_raster_tests = composite.sort.max_raster_tests.max(visits);
            options.backward.max_candidate_visits =
                options.backward.max_candidate_visits.max(visits);
            composite.max_host_bytes = self.max_host_bytes;
            composite.tile.max_host_bytes = self.max_host_bytes;
            composite.sort.max_host_bytes = self.max_host_bytes;
            composite.max_gpu_bytes = self.max_gpu_bytes;
            composite.tile.max_gpu_bytes = self.max_gpu_bytes;
            composite.sort.max_gpu_bytes = self.max_gpu_bytes;
            options.forward.max_state_host_bytes = self.max_host_bytes;
            options.backward.max_host_bytes = self.max_host_bytes;
            options.backward.max_gpu_bytes = self.max_gpu_bytes;
            options.max_host_bytes = self.max_host_bytes;
            options.max_gpu_bytes = self.max_gpu_bytes;
        }
        options.max_gpu_bytes = options.max_gpu_bytes.min(self.max_gpu_bytes);
        composite.max_gpu_bytes = composite.max_gpu_bytes.min(self.max_gpu_bytes);
        options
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
    pub refinement: crate::NativeRefinementReport,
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
    colmap_masks: Option<Arc<PreparedColmapMasks>>,
    model: ReferenceSplatModel,
    lifecycle: NativeFp32StepLifecycle,
    sampler: SamplerState,
    native_sampler: NativeUniformSchedule,
    deficit: Option<OwnerDeficitStats>,
    deferred_optimizer_publication: bool,
    prefer_device_only_scores: bool,
    batch_device_steps: bool,
    sampler_host_peak: u64,
    trace: SamplerTraceBoundary,
    sink: BoundedSamplerTraceSink,
    budgets: NativeModelOwnerBudgets,
    background: crate::formal_native_admission::NativeTrainingBackground,
    target_rgb: NativeRgb8Target,
    target_cache: Option<crate::native_target_cache::NativeTargetCache>,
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
    configured_refinement: bool,
    refinement_score: Option<crate::NativeRefinementScoreState>,
    /// cfg(test)-only: plain blur0 ablation that intentionally diverges from
    /// plan.config. Never compiled into production builds.
    #[cfg(test)]
    loss_ablation_active: bool,
    #[cfg(test)]
    next_loss_fault: Option<TestLossFault>,
    #[cfg(test)]
    next_appearance_fault: Option<crate::gpu_appearance_forward::TestAppearanceFault>,
    #[cfg(test)]
    q1_chain_override: Option<bool>,
    #[cfg(test)]
    fusion_override: Option<crate::gpu_native_update::Fusion>,
    #[cfg(test)]
    next_appearance_vjp: Option<(
        AppearanceVjpPolicy,
        crate::gpu_appearance_forward::TestAppearanceFault,
    )>,
    #[cfg(test)]
    next_score_fault: Option<TestLossFault>,
    #[cfg(test)]
    batch_loss_fault: Option<(usize, TestLossFault)>,
    #[cfg(test)]
    next_update_fault: Option<TestLossFault>,
    #[cfg(test)]
    cancel_next_refinement: bool,
    #[cfg(test)]
    next_refinement_host_budget: Option<u64>,
    #[cfg(test)]
    next_refinement_gpu_headroom: Option<u64>,
    #[cfg(test)]
    fail_next_refinement_rebind: bool,
    train_frame_scale: f32,
    resolution_stages: Vec<(i64, u32)>,
    growth_caps: Vec<(i64, i64)>,
    /// Optional one-shot sink used only for the next commit admission (tests).
    next_commit_admit_sink: Option<BoundedSamplerTraceSink>,
    /// Canonical level-1 fused packed SH/Adam store when `quantization_level=1`.
    /// Absent on the FP32 (q0) path. Packed bytes are authoritative after commit.
    quant_storage: Option<Level1QuantStorage>,
    // A single synchronous eval reader per owner keeps the one-pinned-image
    // budget honest. This is an operation guard, not an application state machine.
    fixed_view_guard: std::sync::Mutex<()>,
    appearance: Option<crate::NativeDefaultAppearance>,
    depth_geometry: Option<crate::NativeDepthGeometry>,
    normal_geometry: Option<crate::NativeNormalGeometry>,
}

/// In-memory FP32/B1 sampler state paired with a committed model boundary.
#[derive(Debug)]
pub struct NativeOwnerDeficitSnapshot {
    sampler: NativeUniformSamplerSnapshot,
    stats: OwnerDeficitStats,
    prepared_identity: [u8; 32],
    plan_identity: [u8; 32],
    bytes: u64,
}

impl NativeOwnerDeficitSnapshot {
    pub fn retained_host_bytes(&self) -> u64 {
        self.bytes
    }
}

#[derive(Debug)]
struct OwnerDeficitStats {
    config: DeficitSamplingConfig,
    committed: Vec<DeficitViewStat>,
    published: Vec<DeficitViewStat>,
}

impl OwnerDeficitStats {
    fn reserve_table(frames: usize) -> Result<Vec<DeficitViewStat>, DomainError> {
        let mut values = Vec::new();
        values.try_reserve_exact(frames).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "sampler_bytes",
                "deficit stats table reservation failed",
            )
        })?;
        if values.capacity() != frames {
            return Err(err(
                ErrorCode::AllocationFailed,
                "sampler_bytes",
                "deficit stats table capacity differs from its admitted size",
            ));
        }
        Ok(values)
    }

    fn snapshot(&self, cancel: &CancelToken) -> Result<Self, DomainError> {
        let copy_table = |source: &[DeficitViewStat]| {
            cancel.check()?;
            let mut values = Self::reserve_table(source.len())?;
            for chunk in source.chunks(256) {
                cancel.check()?;
                values.extend_from_slice(chunk);
            }
            Ok::<_, DomainError>(values)
        };
        Ok(Self {
            config: self.config,
            committed: copy_table(&self.committed)?,
            published: copy_table(&self.published)?,
        })
    }

    fn try_new(
        config: &TrainConfig,
        frames: usize,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let table = || {
            cancel.check()?;
            let mut values = Self::reserve_table(frames)?;
            while values.len() < frames {
                cancel.check()?;
                values.resize((values.len() + 256).min(frames), DeficitViewStat::default());
            }
            Ok(values)
        };
        Ok(Self {
            config: DeficitSamplingConfig {
                power: config.view_deficit_power,
                max_ratio: config.view_deficit_max_ratio,
            },
            committed: table()?,
            published: table()?,
        })
    }
}

#[allow(clippy::large_enum_variant)]
enum ViewEvaluation {
    Diagnostic(NativeFixedViewEval),
    Common {
        metrics: crate::NativeCommonMetrics,
        telemetry: NativeEvalTelemetry,
    },
}

impl ViewEvaluation {
    fn diagnostic(self) -> NativeFixedViewEval {
        match self {
            Self::Diagnostic(evaluation) => evaluation,
            Self::Common { .. } => unreachable!("diagnostic evaluation requested"),
        }
    }
}

use crate::{
    native_owner_refinement::{HardSizeClip, RefinementDraws},
    native_resident_window::{ResidentState, device_only_render_fallback},
};

/// Why a GPU step used the staged owner path instead of the resident window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentFallbackReason {
    RequiresMcmcNoise,
    RequiresStagedRefinement,
}

impl ResidentFallbackReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RequiresMcmcNoise => "requires_mcmc_noise",
            Self::RequiresStagedRefinement => "requires_staged_refinement",
        }
    }
}

impl NativeModelOwnerStep {
    pub(crate) fn enable_target_cache(&mut self) {
        self.target_cache = Some(Default::default());
    }

    fn target_cache_host_budget(&self) -> u64 {
        self.target_cache
            .as_ref()
            .map_or(0, |_| crate::native_target_cache::SLOT_METADATA_BYTES)
    }

    pub(crate) fn retained_target_device_bytes(&self) -> u64 {
        self.target_cache.as_ref().map_or(0, |cache| cache.bytes())
    }

    pub(crate) fn clear_target_cache(&mut self) {
        if let Some(cache) = &mut self.target_cache {
            cache.clear();
        }
    }

    pub(crate) fn discard_target_cache_on_other_device(&mut self, ctx: &GpuContext) {
        if let Some(cache) = &mut self.target_cache {
            cache.discard_other_device(ctx);
            cache.trim_to_budget(ctx, self.budgets.max_gpu_bytes);
        }
    }

    pub(crate) fn execute_resident_gpu_reusing_buffers(
        &mut self,
        state: &mut Option<ResidentState>,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<NativeModelOwnerStepResult, DomainError> {
        let limit = crate::plan_transient::training_idle_gpu_limit(self.budgets.max_gpu_bytes);
        ctx.with_training_buffer_reuse(limit, |ctx| self.execute_resident_gpu(state, ctx, cancel))
    }

    pub(crate) fn execute_resident_gpu(
        &mut self,
        state: &mut Option<ResidentState>,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<NativeModelOwnerStepResult, DomainError> {
        cancel.check()?;
        ResidentState::check_boundary(state.as_ref(), self.retained_target_device_bytes(), ctx)
            .inspect_err(|error| {
                if error.code() == ErrorCode::DeviceLost {
                    self.clear_target_cache();
                }
            })?;
        let previous = ctx.resource_accounting().budget_limit;
        ctx.set_resource_budget(Some(
            previous.unwrap_or(u64::MAX).min(self.budgets.max_gpu_bytes),
        ));
        let result = self.execute_inner(Some(ctx), None, Some(state), cancel);
        if result.is_err() {
            self.clear_target_cache();
            // A canceled load may leave a bounded decode in progress. Keep
            // its indexed error for a subsequent attempt and settle its bytes
            // before the caller can switch to another execution path.
            let _ = self.loader.wait_prefetch_idle(None);
        }
        ctx.set_resource_budget(previous);
        result
    }

    pub(crate) fn materialize_resident_gpu(
        &mut self,
        resident: &mut Option<ResidentState>,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        self.clear_target_cache();
        if let Some(state) = resident.as_ref() {
            self.loader.wait_prefetch_idle(Some(cancel))?;
            let loader_live = self.loader.quiescent_retained_payload_bytes()?;
            let mut host_left = self
                .budgets
                .max_host_bytes
                .checked_sub(self.retained_step_owner_bytes()?)
                .and_then(|remaining| remaining.checked_sub(loader_live))
                .ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "host_bytes",
                        "resident exit exceeds host budget",
                    )
                })?;
            let host_left = self.admit_host_phase_budget(
                "resident_materialization",
                0,
                state.materialization_host_bytes(&self.model),
                true,
                &mut host_left,
                cancel,
            )?;
            state.materialize(
                ctx,
                &mut self.model,
                &mut self.lifecycle,
                self.quant_storage.as_mut(),
                &mut self.refinement_score,
                self.appearance.as_mut(),
                NativeUpdateBudget {
                    max_host_bytes: host_left,
                    max_gpu_bytes: self.budgets.max_gpu_bytes,
                },
                cancel,
            )?;
        }
        *resident = None;
        Ok(())
    }

    pub(crate) fn discard_resident_host_mirror(&mut self) {
        if self.model.has_host_rows() {
            self.model.discard_host_rows();
            self.lifecycle.optimizer_mut().discard_host_moments();
        }
    }
}

impl NativeModelOwnerStep {
    /// Allocation-free shape/model bound, including existing owner payload and
    /// loader cache/decode/pinned bytes. No model snapshot or image allocation.
    pub fn fixed_view_bounds(
        &self,
        frame_index: usize,
        cancel: &CancelToken,
    ) -> Result<NativeFixedViewBounds, DomainError> {
        self.eval_view_bounds(frame_index, false, self.budgets.render_options(), cancel)
    }

    pub fn common_view_bounds(
        &self,
        frame_index: usize,
        cancel: &CancelToken,
    ) -> Result<NativeFixedViewBounds, DomainError> {
        self.eval_view_bounds(frame_index, true, self.budgets.render_options(), cancel)
    }

    /// Accounted owner and quiescent loader payload alive between evaluation views.
    pub fn common_eval_retained_host_bound_bytes(&self) -> Result<u64, DomainError> {
        self.retained_step_owner_bytes()?
            .checked_add(self.loader.quiescent_retained_payload_bytes()?)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "retained evaluation owner and loader bytes overflow",
                )
            })
    }

    fn eval_view_bounds(
        &self,
        frame_index: usize,
        common: bool,
        options: NativeRenderOptions,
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
        let bounds = spirula_render::NativeRenderBounds::for_request(&request, options)?;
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
        let frame_rgb8 = pixels.checked_mul(3).ok_or_else(overflow)?;
        let metrics = crate::native_eval_metrics::preflight_host_peak(1, frame.name.len() as u64)?;
        let common_scratch = if common {
            crate::native_common_metrics::scratch_bytes(frame.width, frame.height)?
        } else {
            0
        };
        let identity = self
            .prepared_digest
            .len()
            .checked_add(self.plan.digest.len())
            .ok_or_else(overflow)? as u64;
        let metrics_phase = bounds
            .retained_host_bound_bytes
            .checked_add(floats)
            .and_then(|n| n.checked_add(metrics))
            .and_then(|n| n.checked_add(identity))
            .and_then(|n| n.checked_add(common_scratch))
            .ok_or_else(overflow)?;
        let loader_payload_bytes = self.loader.indexed_payload_bound_bytes()?;
        // Fixed-view reads one held-out RGB8 frame. Co-reside that decode with
        // forward peak; metrics phase keeps forward retained + float pred/GT
        // without stacking the full B1 indexed cache capacity bound.
        let decode_phase = frame_rgb8
            .checked_add(bounds.forward_host_peak_bytes)
            .ok_or_else(overflow)?;
        let operation_host_bytes = decode_phase.max(metrics_phase);
        let host_peak_bytes = self
            .retained_step_owner_bytes()?
            .checked_add(operation_host_bytes)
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
        self.evaluate_fixed_view(None, frame_index, budget, false, &mut None, cancel)
            .map(ViewEvaluation::diagnostic)
    }

    pub fn evaluate_fixed_view_gpu(
        &self,
        ctx: &mut GpuContext,
        frame_index: usize,
        budget: NativeModelOwnerBudgets,
        cancel: &CancelToken,
    ) -> Result<NativeFixedViewEval, DomainError> {
        self.evaluate_fixed_view(Some(ctx), frame_index, budget, false, &mut None, cancel)
            .map(ViewEvaluation::diagnostic)
    }

    /// Common held-out metrics for a formally admitted RGB-only dataset.
    pub fn evaluate_common_view(
        &self,
        ctx: Option<&mut GpuContext>,
        frame_index: usize,
        budget: NativeModelOwnerBudgets,
        cancel: &CancelToken,
    ) -> Result<crate::NativeCommonMetrics, DomainError> {
        self.evaluate_fixed_view(ctx, frame_index, budget, true, &mut None, cancel)
            .map(|evaluation| match evaluation {
                ViewEvaluation::Common { metrics, .. } => metrics,
                ViewEvaluation::Diagnostic(_) => unreachable!("common evaluation requested"),
            })
    }

    pub fn evaluate_common_views(
        &self,
        ctx: Option<&mut GpuContext>,
        budget: NativeModelOwnerBudgets,
        cancel: &CancelToken,
        mut visit: impl FnMut(usize, crate::NativeCommonMetrics) -> Result<(), DomainError>,
    ) -> Result<(), DomainError> {
        self.evaluate_common_views_with_telemetry(ctx, budget, cancel, |frame_index, metrics, _| {
            visit(frame_index, metrics)
        })
    }

    pub fn evaluate_common_views_with_telemetry(
        &self,
        mut ctx: Option<&mut GpuContext>,
        budget: NativeModelOwnerBudgets,
        cancel: &CancelToken,
        mut visit: impl FnMut(
            usize,
            crate::NativeCommonMetrics,
            NativeEvalTelemetry,
        ) -> Result<(), DomainError>,
    ) -> Result<(), DomainError> {
        let mut cached_request = None;
        for &frame_index in &self.dataset().split.eval {
            let ViewEvaluation::Common { metrics, telemetry } = self.evaluate_fixed_view(
                ctx.as_deref_mut(),
                frame_index,
                budget,
                true,
                &mut cached_request,
                cancel,
            )?
            else {
                unreachable!("common evaluation requested");
            };
            visit(frame_index, metrics, telemetry)?;
        }
        Ok(())
    }

    fn evaluate_fixed_view<'model>(
        &'model self,
        ctx: Option<&mut GpuContext>,
        frame_index: usize,
        budget: NativeModelOwnerBudgets,
        common: bool,
        cached_request: &mut Option<NativeRenderRequest<'model>>,
        cancel: &CancelToken,
    ) -> Result<ViewEvaluation, DomainError> {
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
        let mut render_options = budget.render_options();
        let logical_step = self.lifecycle.logical_step();
        render_options.forward.composite.background = self
            .background
            .for_step((logical_step > 0).then_some(logical_step - 1), 1.0);
        let bounds = self.eval_view_bounds(frame_index, common, render_options, cancel)?;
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
        let io_started = std::time::Instant::now();
        let frame = self
            .loader
            .read_indexed(frame_index, bounds.max_pixels * 3, Some(cancel))?;
        let io_elapsed_ns = elapsed_ns(io_started);
        if !frame.is_native_rgb8() {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "image_type",
                "fixed-view metric admits verified native RGB8 only; alpha/gray/HDR conversion is unsupported",
            ));
        }
        let camera = camera_from_meta(meta)?;
        let layout = self.model.layout();
        let request = if let Some(request) = cached_request {
            request.with_camera(camera)
        } else {
            let request = NativeRenderRequest::try_new(
                camera,
                self.model.tensors(),
                layout.count(),
                layout.basis().activate_sh(self.config.sh_degree),
                layout.color_space(),
                self.thresholds,
                cancel,
            )?;
            if common {
                let request = request.with_cached_source_digest(cancel)?;
                *cached_request = Some(request);
                request
            } else {
                request
            }
        };
        let options = NativeRenderOptions {
            max_host_bytes: bounds.operation_host_bytes,
            // CPU reference has no device allocation; its existing renderer
            // contract still checks a hypothetical GPU shape bound.
            max_gpu_bytes: if ctx.is_some() {
                budget.max_gpu_bytes
            } else {
                bounds.gpu_peak_bytes
            },
            ..render_options
        };
        let prepare_pixels = |image: &spirula_render::CompositeImage| {
            fixed_view_pixels(
                &image.pixels,
                frame.rgb(),
                bounds.max_pixels as usize,
                self.target_rgb,
                self.background_pattern(
                    (logical_step > 0).then_some(logical_step - 1),
                    1.0,
                    meta.width,
                    meta.height,
                ),
                &mut || cancel.check(),
            )
        };
        let render_started = std::time::Instant::now();
        let (FixedViewPixels { prediction, target }, forward_bytes) = match ctx {
            Some(ctx) if common => {
                let forward = NativeRenderer::forward_gpu_for_training_with_retained_input(
                    ctx, &request, options, false, cancel,
                )?;
                (
                    prepare_pixels(forward.image())?,
                    forward.retained_host_bytes(),
                )
            }
            context => {
                let forward = match context {
                    Some(ctx) => NativeRenderer::forward_gpu(ctx, &request, options, cancel)?,
                    None => NativeRenderer::forward_cpu(&request, options, cancel)?,
                };
                (
                    prepare_pixels(forward.image())?,
                    forward.retained_host_bytes(),
                )
            }
        };
        let render_elapsed_ns = elapsed_ns(render_started);
        let pixels_bytes = ((prediction.capacity() + target.capacity()) * 12) as u64;
        let metric_budget = bounds
            .operation_host_bytes
            .checked_sub(forward_bytes)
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
        let image = crate::NativeEvalImage {
            frame_index: frame_index as u32,
            frame_id: &meta.name,
            width: meta.width,
            height: meta.height,
            prediction: &prediction,
            target: &target,
        };
        let metric_started = std::time::Instant::now();
        let metrics = crate::evaluate_native_psnr(
            &[image],
            crate::NativeEvalBudget {
                max_images: 1,
                max_pixels: bounds.max_pixels,
                max_host_bytes: metric_budget,
            },
            cancel,
        )?;
        if common {
            let metrics = crate::native_common_metrics::score(&image, metrics.scene_psnr, cancel)?;
            return Ok(ViewEvaluation::Common {
                metrics,
                telemetry: NativeEvalTelemetry {
                    io_elapsed_ns,
                    render_elapsed_ns,
                    metric_elapsed_ns: elapsed_ns(metric_started),
                    host_peak_bound_bytes: bounds.host_peak_bytes,
                    gpu_peak_bound_bytes: bounds.gpu_peak_bytes,
                },
            });
        }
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
        Ok(ViewEvaluation::Diagnostic(NativeFixedViewEval {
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
        }))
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
        let background = crate::formal_native_admission::resolve_native_background(&config)?;
        let target_rgb =
            NativeRgb8Target::new(spirula_core::TrainingColorSpaces::resolve(&config)?.image);
        let train_frame_scale = if config.auto_scale_poses {
            prepared.dataset().train_frame_scale
        } else {
            1.0
        };
        if !train_frame_scale.is_finite() || train_frame_scale <= 0.0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "train_frame_scale",
                "prepared train frame scale must be finite and positive",
            ));
        }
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
        if config.progressive_resolution && batch != 1 {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "progressive_resolution",
                "progressive resolution requires batch size one",
            ));
        }
        if config.loss_luminance_normalization > 0.0 && batch != 1 {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "loss_luminance_normalization",
                "loss luminance normalization requires one input view per update",
            ));
        }
        if config.overexposure_reg != 0.0 && batch != 1 {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "overexposure_reg",
                "overexposure regularization requires one input view per update",
            ));
        }
        let colmap_masks = prepared.shared_colmap_masks();
        let masked_training = colmap_masks
            .as_ref()
            .is_some_and(|masks| masks.is_active(MaskPartition::Training));
        if (masked_training || config.alpha_reg_weight != 0.0)
            && (batch != 1 || config.quantization_level != 0)
        {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "alpha_loss",
                "training masks and alpha regularization require FP32 and one view per update",
            ));
        }
        if background.is_randomized() && batch != 1 {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "background_mode",
                "randomized background requires one input view per update",
            ));
        }
        let layout = ReferenceModelLayout::for_prepared(&prepared, &config)?;
        let steps = crate::reference_admission::resolve_reference_resolution_steps(&config)?;
        let growth_caps = crate::native_training_schedule::resolve_native_growth_caps(
            &config,
            &steps,
            layout.count(),
            count as i64,
        )?;
        let resolution_stages =
            crate::native_training_schedule::resolve_native_resolution_stages(steps, count as i64)?;
        let deficit_active = match config.view_sampling.as_str() {
            "deficit" if batch == 1 && config.quantization_level == 0 => true,
            "uniform" => false,
            _ => {
                return Err(err(
                    ErrorCode::UnimplementedOption,
                    "view_sampling",
                    "native deficit sampling requires one FP32 view per update",
                ));
            }
        };
        if deficit_active
            && (!config.view_deficit_power.is_finite()
                || !config.view_deficit_max_ratio.is_finite())
        {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "view_sampling",
                "native deficit sampling parameters must be finite",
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
            for &(_, divisor) in &resolution_stages {
                loss_weights.validate_for_shape(
                    (frame.width / divisor).max(1),
                    (frame.height / divisor).max(1),
                )?;
            }
        }
        // for_points records logical cap_max separately from physical rows under
        // growth-disabled q1 (physical == initialized count; config digest unchanged).
        let mut setup = NativeOwnerSetupBounds::for_prepared(
            &prepared,
            &config,
            batch,
            NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
        )?
        .with_prepared_input(prepared_input_bytes)?
        .with_plan_config_bytes(plan_config_bytes)?;
        {
            let mut retained = 0u64;
            let mut staging = 0u64;
            if crate::appearance_enabled(&config) {
                let appearance_setup =
                    crate::native_default_appearance_setup_parts(&config, prepared.dataset())?;
                retained = retained.saturating_add(appearance_setup.retained_bytes);
                staging = staging.saturating_add(appearance_setup.step_staging_bytes);
            }
            if crate::depth_supervision_enabled(&config) {
                let depth_setup =
                    crate::native_depth_geometry_setup_parts(&config, prepared.dataset())?;
                retained = retained.saturating_add(depth_setup.retained_bytes);
                staging = staging.saturating_add(depth_setup.step_staging_bytes);
            }
            if crate::normal_supervision_enabled(&config) {
                let normal_setup =
                    crate::native_normal_geometry_setup_parts(&config, prepared.dataset())?;
                retained = retained.saturating_add(normal_setup.retained_bytes);
                staging = staging.saturating_add(normal_setup.step_staging_bytes);
            }
            if retained > 0 || staging > 0 {
                setup = setup.with_appearance_setup(retained, staging)?;
            }
        }
        setup.admit(budgets.max_host_bytes)?;
        cancel.check()?;
        let initialized = crate::native_production_initialize(
            &plan,
            &config,
            &prepared,
            host_after_input,
            cancel,
        )?;
        let mut model = initialized.into_model();
        debug_assert_eq!(model.layout(), layout);
        let quant_layout = if config.quantization_level == 1 {
            Some(Level1StorageLayout::for_model_layout(model.layout())?)
        } else {
            None
        };
        let quant_bounds = quant_layout
            .map(Level1StorageBounds::for_layout)
            .transpose()?;
        let quant_retained = quant_bounds.map(|b| b.retained_bytes).unwrap_or(0);
        // q1 retains packed SH/Adam as canonical. Lifecycle still allocates FP32
        // moment staging for the existing update kernels; that staging is bounded
        // and must fit alongside packed retained (no silent FP32-only store).
        let life_budget = host_after_input
            .checked_sub(model.retained_host_bytes())
            .and_then(|v| v.checked_sub(quant_retained))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "lifecycle_bytes",
                    format!(
                        "no lifecycle budget remains after prepared input, plan/config, model retention, and level-1 packed retained {quant_retained}"
                    ),
                )
            })?;
        let mut lifecycle = NativeFp32StepLifecycle::fresh(&model, life_budget, cancel)?;
        let quant_storage = if let Some(layout) = quant_layout {
            let mut storage = Level1QuantStorage::try_new(layout)?;
            // Initial encode: SH from model, zero Adam moments (fresh lifecycle).
            storage.commit_from_model_and_moments(
                model.tensors().features_sh,
                lifecycle.optimizer().first(),
                lifecycle.optimizer().second(),
                cancel,
            )?;
            // Re-hydrate SH so working rows match quantized endpoints, then
            // rebind optimizer identity to the quantized model before any step.
            storage.hydrate_sh_values(model.features_sh_mut(), cancel)?;
            lifecycle.rebind_optimizer_identity(&model, cancel)?;
            Some(storage)
        } else {
            None
        };
        let appearance = if crate::appearance_enabled(&config) {
            Some(crate::NativeDefaultAppearance::try_new(
                &config,
                prepared.dataset(),
                cancel,
            )?)
        } else {
            None
        };
        let depth_geometry = if crate::depth_supervision_enabled(&config) {
            Some(crate::NativeDepthGeometry::try_new(
                &config,
                prepared.dataset(),
                cancel,
            )?)
        } else {
            None
        };
        let normal_geometry = if crate::normal_supervision_enabled(&config) {
            let activity =
                spirula_io::probe_trainer_core_aux_activity(prepared.dataset(), &config, cancel)?;
            if activity.has_normal {
                Some(crate::NativeNormalGeometry::try_new(
                    &config,
                    prepared.dataset(),
                    cancel,
                )?)
            } else {
                None
            }
        } else {
            None
        };
        prepared.validate_geometry_supervision(
            depth_geometry.as_ref().map(|depth| depth.content_digest()),
            normal_geometry
                .as_ref()
                .map(|normal| normal.content_digest()),
        )?;
        let appearance_bytes = appearance.as_ref().map_or(0, |a| a.retained_host_bytes());
        let depth_bytes = depth_geometry
            .as_ref()
            .map_or(0, |d| d.retained_host_bytes());
        let normal_bytes = normal_geometry
            .as_ref()
            .map_or(0, |n| n.retained_host_bytes());
        let seed = loader.seed;
        let lifecycle_bytes = lifecycle.retained_host_bytes()?;
        let quant_bytes = quant_storage
            .as_ref()
            .map(|s| s.retained_host_bytes())
            .unwrap_or(0);
        let base = live_meta
            .checked_add(model.retained_host_bytes())
            .and_then(|v| v.checked_add(lifecycle_bytes))
            .and_then(|v| v.checked_add(quant_bytes))
            .and_then(|v| v.checked_add(appearance_bytes))
            .and_then(|v| v.checked_add(depth_bytes))
            .and_then(|v| v.checked_add(normal_bytes))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "sampler_bytes",
                    format!("owner payload overflow (model+lifecycle+level1_packed={quant_bytes})"),
                )
            })?;
        let sampler_budget = budgets.max_host_bytes.checked_sub(base).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "sampler_bytes",
                "no sampler budget remains",
            )
        })?;
        let sampler_bound = setup.sampler_peak_bytes;
        if sampler_bound > sampler_budget {
            return Err(err(
                ErrorCode::AllocationFailed,
                "sampler_bytes",
                "sampler host budget rejected before allocation",
            ));
        }
        let (native_sampler, sampler) = NativeUniformSchedule::from_dataset_with_batch(
            prepared.dataset(),
            seed,
            batch,
            sampler_budget,
            cancel,
        )?;
        let deficit = if deficit_active {
            Some(OwnerDeficitStats::try_new(
                &config,
                prepared.dataset().frames.len(),
                cancel,
            )?)
        } else {
            None
        };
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
        let trace = if deficit_active {
            SamplerTraceBoundary::new_cpu_deficit()
        } else {
            SamplerTraceBoundary::new(SamplerScheduleAdmit {
                completion: CompletionPolicy::IssueOrdered,
                train_batch_size: batch,
                divisor: 1,
                deficit_sampling: false,
                has_resolution_stages: false,
            })?
        };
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
            colmap_masks,
            model,
            lifecycle,
            sampler,
            native_sampler,
            deficit,
            deferred_optimizer_publication: false,
            prefer_device_only_scores: false,
            batch_device_steps: false,
            sampler_host_peak: sampler_bound,
            trace,
            sink,
            budgets,
            background,
            target_rgb,
            target_cache: None,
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
            configured_refinement: false,
            refinement_score: None,
            #[cfg(test)]
            loss_ablation_active: false,
            #[cfg(test)]
            next_loss_fault: None,
            #[cfg(test)]
            next_appearance_fault: None,
            #[cfg(test)]
            q1_chain_override: None,
            #[cfg(test)]
            fusion_override: None,
            #[cfg(test)]
            next_appearance_vjp: None,
            #[cfg(test)]
            next_score_fault: None,
            #[cfg(test)]
            batch_loss_fault: None,
            #[cfg(test)]
            next_update_fault: None,
            #[cfg(test)]
            cancel_next_refinement: false,
            #[cfg(test)]
            next_refinement_host_budget: None,
            #[cfg(test)]
            next_refinement_gpu_headroom: None,
            #[cfg(test)]
            fail_next_refinement_rebind: false,
            train_frame_scale,
            resolution_stages,
            growth_caps,
            next_commit_admit_sink: None,
            quant_storage,
            fixed_view_guard: std::sync::Mutex::new(()),
            appearance,
            depth_geometry,
            normal_geometry,
        })
    }

    pub(crate) fn enable_configured_refinement(&mut self) -> Result<(), DomainError> {
        crate::admit_configured_native_refinement_batch(
            &self.config,
            self.native_sampler.batch_size(),
        )?;
        if self.lifecycle.logical_step() != 0 {
            return Err(err(
                ErrorCode::InvalidState,
                "refinement",
                "configured refinement requires a fresh owner",
            ));
        }
        if self.config.max_world_size * self.train_frame_scale == 0.0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "max_world_size",
                "world-size limit rounds to zero in the training frame",
            ));
        }
        self.configured_refinement = crate::native_owner_refinement::active(&self.config);
        Ok(())
    }

    pub(crate) fn enable_deferred_optimizer_publication(&mut self) {
        self.deferred_optimizer_publication = true;
    }

    pub(crate) fn enable_device_only_scores(&mut self) {
        self.prefer_device_only_scores = true;
    }

    pub(crate) fn enable_batched_device_steps(&mut self) {
        self.batch_device_steps = true;
    }

    /// Immutable prepared dataset/content payload retained for this owner run.
    pub fn prepared_input_bytes(&self) -> u64 {
        self.prepared_input_bytes
    }

    pub fn appearance(&self) -> Option<&crate::NativeDefaultAppearance> {
        self.appearance.as_ref()
    }

    pub fn depth_geometry(&self) -> Option<&crate::NativeDepthGeometry> {
        self.depth_geometry.as_ref()
    }

    pub fn normal_geometry(&self) -> Option<&crate::NativeNormalGeometry> {
        self.normal_geometry.as_ref()
    }

    fn discard_aux_step_staging(&mut self) {
        if let Some(app) = self.appearance.as_mut() {
            app.discard_step_staging();
        }
        if let Some(depth) = self.depth_geometry.as_mut() {
            depth.discard_step_staging();
        }
        if let Some(normal) = self.normal_geometry.as_mut() {
            normal.discard_step_staging();
        }
    }

    fn prepare_aux_optim_step(&mut self, cancel: &CancelToken) -> Result<(), DomainError> {
        if let Some(app) = self.appearance.as_mut() {
            app.prepare_optim_step(cancel)?;
        }
        if let Some(depth) = self.depth_geometry.as_mut() {
            depth.prepare_optim_step(cancel)?;
        }
        if let Some(normal) = self.normal_geometry.as_mut() {
            normal.prepare_optim_step(cancel)?;
        }
        Ok(())
    }

    fn publish_aux_optim_step(&mut self) {
        if let Some(app) = self.appearance.as_mut() {
            app.publish_optim_step();
        }
        if let Some(depth) = self.depth_geometry.as_mut() {
            depth.publish_optim_step();
        }
        if let Some(normal) = self.normal_geometry.as_mut() {
            normal.publish_optim_step();
        }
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
    pub fn sampler_snapshot(
        &self,
        max_snapshot_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<NativeUniformSamplerSnapshot, DomainError> {
        if self.deficit.is_some() {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "sampler_snapshot",
                "a uniform snapshot cannot restore deficit view statistics",
            ));
        }
        self.native_sampler
            .snapshot(&self.sampler, &self.trace, max_snapshot_bytes, cancel)
    }

    /// Capture an idle deficit sampler. The budget is incremental beyond the
    /// live owner and must also fit the owner's remaining host allowance.
    pub fn deficit_sampler_snapshot(
        &self,
        max_snapshot_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<NativeOwnerDeficitSnapshot, DomainError> {
        cancel.check()?;
        let stats = self.deficit_snapshot_boundary()?;
        let _reader = self.fixed_view_guard.try_lock().map_err(|_| {
            err(
                ErrorCode::InvalidState,
                "sampler_snapshot",
                "deficit snapshot requires an idle fixed-view reader",
            )
        })?;
        let sampler_bytes = self
            .native_sampler
            .snapshot_host_bytes_for_view(&self.sampler);
        let shell_bytes = (size_of::<NativeOwnerDeficitSnapshot>()
            - size_of::<NativeUniformSamplerSnapshot>()) as u64;
        let stats_bytes = (stats.committed.len() as u64 + stats.published.len() as u64)
            * size_of::<DeficitViewStat>() as u64;
        let bytes = sampler_bytes + shell_bytes + stats_bytes;
        self.admit_deficit_snapshot_bytes(bytes, max_snapshot_bytes)?;
        let sampler =
            self.native_sampler
                .snapshot(&self.sampler, &self.trace, sampler_bytes, cancel)?;
        let stats = stats.snapshot(cancel)?;
        cancel.check()?;
        Ok(NativeOwnerDeficitSnapshot {
            sampler,
            stats,
            prepared_identity: Sha256::digest(self.prepared_digest.as_bytes()).into(),
            plan_identity: Sha256::digest(self.plan.digest.as_bytes()).into(),
            bytes,
        })
    }

    /// Consume a snapshot into a matching idle owner at the same committed
    /// model boundary. The caller supplies the corresponding model and optimizer
    /// state. The trace ring starts a new suffix at the restored event ordinals.
    pub fn restore_deficit_sampler_snapshot(
        &mut self,
        snapshot: NativeOwnerDeficitSnapshot,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        let stats = self.deficit_snapshot_boundary()?;
        let (schedule, view, trace) = snapshot.sampler.restore();
        let prepared_identity: [u8; 32] = Sha256::digest(self.prepared_digest.as_bytes()).into();
        let plan_identity: [u8; 32] = Sha256::digest(self.plan.digest.as_bytes()).into();
        if snapshot.prepared_identity != prepared_identity
            || snapshot.plan_identity != plan_identity
            || view.seed != self.sampler.seed
            || trace.admit() != self.trace.admit()
            || snapshot.stats.config != stats.config
            || snapshot.stats.committed.len() != stats.committed.len()
            || snapshot.stats.published.len() != stats.published.len()
        {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "sampler_snapshot",
                "deficit snapshot input, plan or sampler identity differs from the owner",
            ));
        }
        if trace.committed_step() != self.trace.committed_step() {
            return Err(err(
                ErrorCode::InvalidState,
                "sampler_snapshot",
                "deficit snapshot step differs from the committed owner step",
            ));
        }
        self.admit_deficit_snapshot_bytes(snapshot.bytes, u64::MAX)?;
        cancel.check()?;
        self.native_sampler = schedule;
        self.sampler = view;
        self.trace = trace;
        self.deficit = Some(snapshot.stats);
        self.sink.clear_history();
        Ok(())
    }

    fn deficit_snapshot_boundary(&self) -> Result<&OwnerDeficitStats, DomainError> {
        self.trace.require_idle()?;
        let stats = self.deficit.as_ref().ok_or_else(|| {
            err(
                ErrorCode::UnimplementedOption,
                "sampler_snapshot",
                "deficit snapshot requires a deficit sampler",
            )
        })?;
        if u64::try_from(self.lifecycle.logical_step()).ok() != Some(self.trace.committed_step()) {
            return Err(err(
                ErrorCode::InvalidState,
                "sampler_snapshot",
                "owner lifecycle and sampler trace disagree on the committed step",
            ));
        }
        Ok(stats)
    }

    fn admit_deficit_snapshot_bytes(
        &self,
        bytes: u64,
        max_snapshot_bytes: u64,
    ) -> Result<(), DomainError> {
        let loader = self.loader.quiescent_retained_payload_bytes()?;
        let depth = self
            .depth_geometry
            .as_ref()
            .map_or(0, |state| state.retained_host_bytes());
        let normal = self
            .normal_geometry
            .as_ref()
            .map_or(0, |state| state.retained_host_bytes());
        let total = self
            .retained_step_owner_bytes()?
            .checked_add(loader)
            .and_then(|live| live.checked_add(depth))
            .and_then(|live| live.checked_add(normal))
            .and_then(|live| live.checked_add(bytes));
        if bytes > max_snapshot_bytes || total.is_none_or(|live| live > self.budgets.max_host_bytes)
        {
            return Err(err(
                ErrorCode::AllocationFailed,
                "sampler_snapshot",
                "deficit snapshot exceeds the incremental or live owner host budget",
            ));
        }
        Ok(())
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
        self.execute_inner(Some(ctx), None, None, cancel)
    }

    pub(crate) fn can_execute_resident_gpu(
        &self,
        ctx: &GpuContext,
        cold: bool,
        cancel: &CancelToken,
    ) -> Result<bool, DomainError> {
        let fits_device = if let Some(quant) = &self.quant_storage {
            self.allows_level1_resident_publication()
                && ResidentState::fits_device_level1(
                    ctx,
                    &self.model,
                    quant.layout(),
                    self.budgets.max_gpu_bytes,
                    cold,
                )
        } else {
            ResidentState::fits_device(ctx, &self.model, self.budgets.max_gpu_bytes, cold)
        };
        if !fits_device
            && !cold
            && !self.model.has_host_rows()
            && self.allows_level1_resident_publication()
        {
            return Err(err(
                ErrorCode::AllocationFailed,
                "device_bytes",
                "committed resident window exceeds the available device budget",
            ));
        }
        Ok(fits_device
            && self.native_sampler.batch_size() == 1
            && (self.appearance.is_none() || self.quant_storage.is_some())
            && self.depth_geometry.is_none()
            && self.normal_geometry.is_none()
            && {
                let schedule = self.peek_next_training_schedule(cancel)?;
                !self.needs_staged_noise(schedule)
                    && (self.quant_storage.is_some() || !self.needs_staged_refinement(schedule))
                    && (self.quant_storage.is_some() || self.hard_size_clip(schedule).is_none())
            })
    }

    fn needs_staged_refinement(&self, schedule: NativeTrainingSchedule) -> bool {
        self.configured_refinement
            && ((self.config.refine_every > 0 && schedule.refinement.ongoing)
                || schedule.noise.enabled)
    }

    fn allows_level1_resident_publication(&self) -> bool {
        self.deferred_optimizer_publication
            && std::env::var_os("SPIRULA_RESIDENT_LEVEL1").is_none_or(|value| value == "1")
    }

    fn needs_staged_noise(&self, schedule: NativeTrainingSchedule) -> bool {
        schedule.noise.enabled && self.quant_storage.is_none()
    }

    pub(crate) fn resident_fallback_reason(
        &self,
        cancel: &CancelToken,
    ) -> Result<Option<ResidentFallbackReason>, DomainError> {
        let schedule = self.peek_next_training_schedule(cancel)?;
        if !self.configured_refinement {
            return Ok(None);
        }
        if schedule.noise.enabled
            && (self.needs_staged_noise(schedule) || !self.allows_level1_resident_publication())
        {
            return Ok(Some(ResidentFallbackReason::RequiresMcmcNoise));
        }
        let level1_resident =
            self.quant_storage.is_some() && self.allows_level1_resident_publication();
        if !level1_resident
            && ((self.config.refine_every > 0 && schedule.refinement.ongoing)
                || self.hard_size_clip(schedule).is_some())
        {
            return Ok(Some(ResidentFallbackReason::RequiresStagedRefinement));
        }
        Ok(None)
    }

    fn hard_size_clip(&self, schedule: NativeTrainingSchedule) -> Option<HardSizeClip> {
        if !self.configured_refinement {
            return None;
        }
        HardSizeClip::at_step(
            &self.config,
            schedule.step.logical_step,
            self.train_frame_scale,
        )
    }

    /// CPU algebra for the same step. When `bias` is provided it must come from
    /// [`NativeFp32StepLifecycle::capture_device_bias_for_next`]; this does not
    /// claim pure-host Metal bit identity.
    pub fn execute_cpu(
        &mut self,
        bias: Option<&NativeDeviceBias>,
        cancel: &CancelToken,
    ) -> Result<NativeModelOwnerStepResult, DomainError> {
        self.execute_inner(None, bias, None, cancel)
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
        let quant_bytes = self
            .quant_storage
            .as_ref()
            .map(|s| s.retained_host_bytes())
            .unwrap_or(0);
        self.prepared_input_bytes
            .checked_add(self.plan_config_bytes)
            .and_then(|v| v.checked_add(self.model.retained_host_bytes()))
            .and_then(|v| v.checked_add(lifecycle_bytes))
            .and_then(|v| v.checked_add(quant_bytes))
            .and_then(|v| v.checked_add(self.sink.retained_host_bytes()))
            .and_then(|v| v.checked_add(self.sampler_host_peak))
            .and_then(|v| v.checked_add(self.trace_workspace_bytes))
            .and_then(|v| v.checked_add(self.target_cache_host_budget()))
            .and_then(|v| {
                v.checked_add(
                    self.appearance
                        .as_ref()
                        .map_or(0, |a| a.retained_host_bytes()),
                )
            })
            .and_then(|v| {
                v.checked_add(
                    self.refinement_score
                        .as_ref()
                        .map_or(0, |score| score.retained_host_bytes()),
                )
            })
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
        mut resident: Option<&mut Option<crate::native_resident_window::ResidentState>>,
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
        if let Some(stats) = self.deficit.as_mut()
            && DeficitViewStat::publication_due(true, self.trace.committed_step())
        {
            stats.published.copy_from_slice(&stats.committed);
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
            let (next, view) = if let Some(stats) = &self.deficit {
                let (next, mut view) = self.native_sampler.prepare_next_deficit_epoch(
                    &stats.published,
                    stats.config,
                    self.sampler_host_peak,
                    cancel,
                )?;
                let step = i64::from(self.lifecycle.logical_step());
                let stage = self
                    .resolution_stages
                    .partition_point(|&(first, _)| first <= step);
                if let Some(&(first, _)) = self.resolution_stages.get(stage) {
                    view.frame_indices
                        .truncate(usize::try_from(first - step).unwrap_or(usize::MAX));
                }
                (next, view)
            } else {
                self.native_sampler
                    .prepare_next_epoch(self.sampler_host_peak, cancel)?
            };
            next_native_sampler = Some(next);
            self.sampler = view;
        }

        let divisor = self.resolution_divisor();
        let issued = match self.trace.issue_count_at_divisor(
            &self.sampler,
            1,
            divisor as i32,
            &mut self.sink,
            cancel,
        ) {
            Ok(ids) => ids,
            Err(e) => {
                self.sampler = sampler_snapshot;
                return Err(e);
            }
        };
        let frame_id = issued[0];

        let use_prefetch = resident.is_some() && self.target_cache.is_some();
        let frame = match (|| {
            if use_prefetch {
                // Current frame goes into the decode queue first. The next
                // already determined index is speculative and owns no cursor.
                let _ = self.loader.prefetch(&self.sampler, 2, Some(cancel));
            }
            let frame = self.load_issued_frame(frame_id, cancel);
            if self.target_cache.is_some() {
                self.loader.wait_prefetch_idle(Some(cancel))?;
            }
            let mut frame = frame?;
            if divisor != 1 {
                let live = self.graph_stage_loader_live_bytes(&frame)?;
                let scratch = self
                    .budgets
                    .max_host_bytes
                    .checked_sub(retained)
                    .and_then(|remaining| remaining.checked_sub(live))
                    .ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "host_bytes",
                            "no scaled RGB workspace remains",
                        )
                    })?;
                frame.downscale_training_rgb(divisor, scratch, cancel)?;
            }
            Ok(frame)
        })() {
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

        let run = match self.run_native_step(
            ctx.as_deref_mut(),
            bias,
            &frame,
            resident.as_deref_mut(),
            cancel,
        ) {
            Ok(v) => v,
            Err(e) => {
                self.discard_aux_step_staging();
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
        if let (Some(stats), Some(candidate)) = (self.deficit.as_mut(), run.deficit_view_stat) {
            stats.committed[frame_id] = candidate;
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
        if let Some(gpu) = ctx.as_mut().filter(|gpu| gpu.stage_timing_active()) {
            let draws = self.native_sampler.rng_draws();
            gpu.record_stage_work_count("sampler_draws_low", draws as u32);
            gpu.record_stage_work_count("sampler_draws_high", (draws >> 32) as u32);
            gpu.record_stage_work_count("refinement_added", run.refinement.added as u32);
            gpu.record_stage_work_count("refinement_relocated", run.refinement.relocated as u32);
            gpu.record_stage_work_count("refinement_dead", run.refinement.dead as u32);
        }
        let retained_gpu = resident.and_then(|state| state.as_ref()).map_or(
            0,
            crate::native_resident_window::ResidentState::retained_gpu_bytes,
        );
        debug_assert!(
            ctx.as_ref()
                .is_none_or(|c| c.resource_accounting().active_bytes()
                    == retained_gpu + self.retained_target_device_bytes())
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
            refinement: run.refinement,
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
            if let Some(app) = self.appearance.as_ref() {
                crate::admit_native_default_appearance_split_batch(&self.config, &issued, app)?;
            }
            self.discard_aux_step_staging();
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
                    None,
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
            // All fallible score staging (finalize/pad/IDs/cancel) completes
            // before commit admit, lifecycle update, and trace publish.
            let source_logical_step = self.lifecycle.logical_step();
            let source_model = score_fold.then(|| grad.model_identity());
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
            self.prepare_aux_optim_step(cancel)?;
            #[cfg(test)]
            {
                let _ = loss_weights_with_test_fault(
                    &mut self.next_update_fault,
                    self.loss_weights,
                    cancel,
                );
                if let Some(ctx) = ctx.as_deref_mut() {
                    apply_loss_gpu_fault(&mut self.next_update_fault, ctx);
                }
            }
            if let Some(ctx) = ctx.as_deref_mut() {
                self.hydrate_quant_for_update(cancel)?;
                self.update_lifecycle_gpu(ctx, &mut grad, &radii, update, budget, cancel)?;
            } else {
                self.hydrate_quant_for_update(cancel)?;
                self.update_lifecycle_cpu(&mut grad, &radii, update, budget, bias, cancel)?;
            }
            self.publish_aux_optim_step();
            // No fallible work or cancellation after model/quant publication.
            self.trace.publish_commit_success(&mut self.sampler);
            Ok((issued, loss, active_sh, last_map, published_score))
        })();
        let (issued, loss, active_sh, last_map, published_score) = match run {
            Ok(v) => v,
            Err(e) => {
                self.discard_aux_step_staging();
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
            refinement: crate::NativeRefinementReport::default(),
        })
    }

    /// One-shot sink used only for the next commit admission. Lets tests inject
    /// OOM/oversized failures after issue/complete/consume without starving
    /// those earlier events.
    pub fn inject_next_commit_admit_sink(&mut self, sink: BoundedSamplerTraceSink) {
        self.next_commit_admit_sink = Some(sink);
    }

    fn resolution_divisor(&self) -> u32 {
        let step = i64::from(self.lifecycle.logical_step());
        let current = self
            .resolution_stages
            .partition_point(|&(first, _)| first <= step);
        if current == 0 {
            1
        } else {
            self.resolution_stages[current - 1].1
        }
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
        let (step, update) = if self.config.split_batch {
            resolve_admitted_native_split_batch_update(
                &self.config,
                &self.model,
                self.train_frame_scale,
                &self.lifecycle,
                count,
                cancel,
            )?
        } else {
            resolve_admitted_native_fp32_update_with_lifecycle(
                &self.config,
                &self.model,
                self.train_frame_scale,
                &self.lifecycle,
                cancel,
            )?
        };
        let logical_step = i64::from(step.logical_step);
        let cap = self
            .growth_caps
            .partition_point(|&(first, _)| first <= logical_step)
            .checked_sub(1)
            .map(|index| self.growth_caps[index].1);
        let schedule = crate::native_training_schedule::enrich_model_training_schedule(
            &self.config,
            &self.model,
            self.train_frame_scale,
            step,
            cap,
        )?;
        cancel.check()?;
        Ok((schedule, update))
    }

    /// Post-decode B1 graph live loader charge: quiescent cache + container
    /// metadata capacities plus the owned [`LoadedRgbFrame`] RGB and path
    /// capacities. The owner settles queued prefetch before entering this
    /// phase or other paths that inspect and reclaim the quiescent cache.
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
        resident: Option<&mut Option<crate::native_resident_window::ResidentState>>,
        cancel: &CancelToken,
    ) -> Result<StepOutputs, DomainError> {
        cancel.check()?;
        if !resident
            .as_ref()
            .is_some_and(|s| s.as_ref().is_some_and(|s| s.appearance.is_some()))
        {
            self.discard_aux_step_staging();
        }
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
        let resident_warm = resident.as_ref().is_some_and(|state| state.is_some());
        let mut device_update = false;
        let result = (|| {
            let mut stage = self.differentiate_native_frame(
                ctx.as_deref_mut(),
                frame,
                host_left,
                true,
                resident.as_ref().and_then(|state| state.as_ref()),
                cancel,
            )?;
            let (schedule, mut update) = self.consume_training_schedule(1, cancel)?;
            update.zero_grad = true;
            let budget = NativeUpdateBudget {
                max_host_bytes: stage.update_host,
                max_gpu_bytes: self.budgets.max_gpu_bytes,
            };
            #[cfg(test)]
            let budget = {
                let mut injected = budget;
                if resident.is_some() {
                    if let Some(limit) = self.next_refinement_host_budget.take() {
                        injected.max_host_bytes = budget.max_host_bytes.min(limit);
                    } else if let Some(extra) = self.next_refinement_gpu_headroom.take() {
                        // Keep this frame's retained leases charged when isolating
                        // a generation fault from the earlier draw scratch check.
                        let gpu = ctx.as_deref().expect("resident GPU");
                        let limit = gpu.training_bytes_after_pending_wait() + extra;
                        injected.max_gpu_bytes = budget.max_gpu_bytes.min(limit);
                    }
                }
                injected
            };
            device_update = stage.pending_appearance.is_some();
            if !device_update {
                let started = Instant::now();
                self.prepare_aux_optim_step(cancel)?;
                if self.appearance.is_some()
                    && let Some(gpu) = ctx.as_deref_mut()
                {
                    gpu.record_host_stage_timing("cpu_appearance_update", started);
                }
            }
            #[cfg(test)]
            {
                let _ = loss_weights_with_test_fault(
                    &mut self.next_update_fault,
                    self.loss_weights,
                    cancel,
                );
                if let Some(ctx) = ctx.as_deref_mut() {
                    apply_loss_gpu_fault(&mut self.next_update_fault, ctx);
                }
            }
            let mut refinement = crate::NativeRefinementReport::default();
            let track_scores = self.configured_refinement
                && self.config.refine_every > 0
                && schedule.refinement.ongoing;
            let hard_clip = self.hard_size_clip(schedule);
            let level1_resident = resident.is_some() && self.quant_storage.is_some();
            let post_update = (if level1_resident {
                self.needs_staged_noise(schedule)
            } else {
                schedule.noise.enabled
            }) && self.configured_refinement
                || (!level1_resident
                    && (self.needs_staged_refinement(schedule) || hard_clip.is_some()));
            if post_update && resident.is_some() {
                return Err(err(
                    ErrorCode::InvalidState,
                    "resident_window",
                    "step requires staged refinement",
                ));
            }
            if post_update {
                use crate::native_owner_refinement::refine_candidate;
                let quant_bounds = self
                    .quant_storage
                    .as_ref()
                    .map(|storage| Level1StorageBounds::for_layout(storage.layout()))
                    .transpose()?;
                let staging_bytes = self
                    .model
                    .retained_host_bytes()
                    .checked_add(self.lifecycle.retained_host_bytes()?)
                    .and_then(|bytes| {
                        bytes.checked_add(quant_bounds.map_or(0, |bounds| bounds.retained_bytes))
                    })
                    .ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "refinement_bytes",
                            "candidate owner bytes overflow",
                        )
                    })?;
                let scratch = if track_scores {
                    (self.model.layout().capacity() as u64)
                        .checked_mul(if schedule.refinement.grows { 128 } else { 64 })
                        .and_then(|bytes| bytes.checked_add(128))
                        .ok_or_else(|| {
                            err(
                                ErrorCode::AllocationFailed,
                                "refinement_bytes",
                                "candidate score bytes overflow",
                            )
                        })?
                } else {
                    0
                };
                let refine_peak = scratch
                    .checked_add(
                        quant_bounds
                            .map(Level1StorageBounds::post_update_candidate_peak_bytes)
                            .transpose()?
                            .unwrap_or(0),
                    )
                    .ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "refinement_bytes",
                            "packed refinement peak overflow",
                        )
                    })?;
                let candidate_budget = NativeUpdateBudget {
                max_host_bytes: budget
                    .max_host_bytes
                    .checked_sub(staging_bytes)
                    .filter(|&remaining| remaining >= refine_peak)
                    .ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "refinement_bytes",
                            "candidate model/lifecycle and refinement scratch exceed step budget",
                        )
                    })?,
                ..budget
            };
                let mut model = self.model.stage_refinement(cancel)?;
                let mut lifecycle = self.lifecycle.stage_refinement(cancel)?;
                let mut quant = if let Some(storage) = self.quant_storage.as_ref() {
                    storage.hydrate_sh_values(model.features_sh_mut(), cancel)?;
                    let (first, second) = lifecycle.optimizer_mut().moments_mut();
                    storage.hydrate_adam_moments(first, second, cancel)?;
                    Some(Level1QuantStorage::try_new(storage.layout())?)
                } else {
                    None
                };
                run_owner_update(
                    &mut model,
                    &mut lifecycle,
                    ctx.as_deref_mut(),
                    bias,
                    &mut stage,
                    update,
                    candidate_budget,
                    cancel,
                    quant.as_mut(),
                )?;
                #[cfg(test)]
                if std::mem::take(&mut self.cancel_next_refinement) {
                    cancel.request(spirula_core::CancelReason::User);
                }
                if let Some(storage) = quant.as_ref().filter(|_| schedule.refinement.grows) {
                    let (first, second) = lifecycle.optimizer_mut().moments_mut();
                    storage.hydrate_adam_moments(first, second, cancel)?;
                }
                let mut score = if track_scores {
                    self.refinement_score
                        .as_ref()
                        .map(|state| state.stage(cancel))
                        .transpose()?
                } else {
                    None
                };
                refinement = refine_candidate(
                    &mut model,
                    &mut lifecycle,
                    &mut score,
                    &self.config,
                    schedule,
                    hard_clip,
                    self.dataset().split.train.len(),
                    |row| self.model.tensors().opacities_logit[row],
                    &stage.radii,
                    stage.raster_score_frame.as_ref(),
                    scratch,
                    cancel,
                )?;
                if quant.is_some() && (refinement.added > 0 || refinement.relocated > 0) {
                    let storage = Level1QuantStorage::from_model_and_moments(
                        Level1StorageLayout::for_model_layout(model.layout())?,
                        model.tensors().features_sh,
                        lifecycle.optimizer().first(),
                        lifecycle.optimizer().second(),
                        cancel,
                    )?;
                    storage.hydrate_sh_values(model.features_sh_mut(), cancel)?;
                    lifecycle.rebind_optimizer_identity(&model, cancel)?;
                    quant = Some(storage);
                }
                cancel.check()?;
                self.model = model;
                self.lifecycle = lifecycle;
                self.refinement_score = score;
                self.quant_storage = quant;
            } else {
                if !resident_warm {
                    self.hydrate_quant_for_update(cancel)?;
                }
                if let Some(resident) = resident {
                    let quant = self.quant_storage.as_ref().map(|storage| {
                        (
                            storage.layout(),
                            hard_clip,
                            if self.configured_refinement {
                                schedule.noise.amplitude
                            } else {
                                0.0
                            },
                        )
                    });
                    let steps_per_epoch = self.dataset().split.train.len();
                    let retained_target_bytes = self.retained_target_device_bytes();
                    let resident_refinement = if track_scores {
                        Some(crate::native_resident_window::ResidentRefinement {
                            config: &self.config,
                            logical_step: schedule.step.logical_step,
                            growth: stage.growth.take(),
                            steps_per_epoch,
                            render_extent: (
                                self.plan.dataset.max_width,
                                self.plan.dataset.max_height,
                            ),
                            render_options: self.budgets.render_options(),
                            projection_cutoff: self.thresholds.alpha_cutoff as f32,
                            observed_pairs: stage.device_pair_count,
                            raster: stage.raster_score_frame.as_ref(),
                            encoded_raster: stage.encoded_refinement_score.take(),
                            score: &mut self.refinement_score,
                            quant: self
                                .quant_storage
                                .as_mut()
                                .expect("admitted resident refinement requires level-1 storage"),
                            report: &mut refinement,
                            #[cfg(test)]
                            cancel_growth: schedule.refinement.grows
                                && std::mem::take(&mut self.cancel_next_refinement),
                            #[cfg(test)]
                            fail_rebind: schedule.refinement.grows
                                && std::mem::take(&mut self.fail_next_refinement_rebind),
                        })
                    } else {
                        None
                    };
                    let raster_scores = if stage
                        .queued_projection
                        .as_ref()
                        .is_some_and(|projection| projection.raster_validation().is_some())
                    {
                        let count = self.model.layout().count();
                        stage
                            .raster_score
                            .as_mut()
                            .map(|score| &mut score.scores[..count])
                    } else {
                        None
                    };
                    crate::native_resident_window::ResidentState::update(
                        resident,
                        ctx.as_deref_mut().expect("resident GPU context"),
                        retained_target_bytes,
                        &mut self.model,
                        &mut self.lifecycle,
                        &mut stage.grad,
                        stage.queued_colors.as_deref(),
                        stage.queued_projection.as_ref().map(|p| (p, stage.fusion)),
                        &stage.radii,
                        stage.device_radii.as_ref(),
                        self.deferred_optimizer_publication && self.deficit.is_none(),
                        raster_scores,
                        quant,
                        resident_refinement,
                        update,
                        budget,
                        stage
                            .deferred_loss
                            .as_ref()
                            .map(|loss| (loss, &mut stage.loss)),
                        stage.pending_appearance.as_ref().map(|pending| {
                            (pending, self.appearance.as_ref().expect("appearance"))
                        }),
                        cancel,
                    )?;
                } else if let Some(ctx) = ctx.as_deref_mut() {
                    self.update_lifecycle_gpu(
                        ctx,
                        &mut stage.grad,
                        &stage.radii,
                        update,
                        budget,
                        cancel,
                    )?;
                } else {
                    self.update_lifecycle_cpu(
                        &mut stage.grad,
                        &stage.radii,
                        update,
                        budget,
                        bias,
                        cancel,
                    )?;
                }
                if !track_scores {
                    self.refinement_score = None;
                }
            }
            Ok(StepOutputs {
                loss: stage.loss,
                active_sh: stage.active_sh,
                raw_score_map: stage.raw_score_map,
                raw_score: stage.raw_score,
                raster_score: stage.raster_score,
                refinement,
                deficit_view_stat: stage.deficit_view_stat,
            })
        })();
        if result.is_ok() {
            if !device_update {
                self.publish_aux_optim_step();
            }
        } else {
            if resident_warm && let Some(ctx) = ctx {
                ctx.abandon_unsubmitted_pending();
                let _ = ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)));
            }
            self.discard_aux_step_staging();
        }
        result
    }

    /// Pull canonical packed SH/Adam into working FP32 rows before update.
    /// Decode is deterministic from packed; cancel mid-hydrate leaves values
    /// still consistent with packed and permits retry.
    fn hydrate_quant_for_update(&mut self, cancel: &CancelToken) -> Result<(), DomainError> {
        let Some(storage) = self.quant_storage.take() else {
            return Ok(());
        };
        let result = (|| {
            storage.hydrate_sh_values(self.model.features_sh_mut(), cancel)?;
            let opt = self.lifecycle.optimizer_mut();
            let (first, second) = opt.moments_mut();
            storage.hydrate_adam_moments(first, second, cancel)
        })();
        self.quant_storage = Some(storage);
        result
    }

    fn update_lifecycle_cpu(
        &mut self,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        update: crate::NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        bias: Option<&NativeDeviceBias>,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        if let Some(storage) = self.quant_storage.as_mut() {
            self.lifecycle.update_cpu_level1(
                &mut self.model,
                grad,
                radii,
                update,
                budget,
                cancel,
                bias,
                storage,
            )?;
        } else {
            self.lifecycle.update_cpu(
                &mut self.model,
                grad,
                radii,
                update,
                budget,
                cancel,
                bias,
            )?;
        }
        Ok(())
    }

    fn update_lifecycle_gpu(
        &mut self,
        ctx: &mut GpuContext,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        update: crate::NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        if let Some(storage) = self.quant_storage.as_mut() {
            self.lifecycle.update_gpu_level1(
                ctx,
                &mut self.model,
                grad,
                radii,
                update,
                budget,
                cancel,
                storage,
            )?;
        } else {
            self.lifecycle
                .update_gpu(ctx, &mut self.model, grad, radii, update, budget, cancel)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn loss_stage_host_left_after_cache_reclaim(
        &self,
        allow_loader_cache_reclaim: bool,
        loss_live: u64,
        frame: &LoadedRgbFrame,
        has_mask: bool,
        has_alpha: bool,
        host_left: &mut u64,
        cancel: &CancelToken,
    ) -> Result<u64, DomainError> {
        let weights = self.loss_weights;
        let levels = crate::native_loss_weights::effective_loss_scales(
            weights.num_loss_scales,
            weights.loss_scale_min_pixels,
            frame.width,
            frame.height,
        );
        let loss_peak = if levels > 1 && (has_mask || has_alpha) {
            let peak = crate::native_multiscale::multiscale_host_peak_bytes(
                frame.width,
                frame.height,
                levels,
                has_mask,
                weights.blur_tolerance > 0.0,
                weights.raw_score.nms_falloff.is_some(),
            )?;
            crate::native_multiscale::with_alpha_peak(
                peak,
                frame.width,
                frame.height,
                has_alpha,
                weights.raw_score.densify_mode.base()
                    == crate::native_score_map::NativeDensifyLossMapMode::LossFull,
            )?
        } else {
            native_default_loss_host_peak(frame.width, frame.height, weights)?
        };
        self.admit_host_phase_budget(
            "host_bytes",
            loss_live,
            loss_peak,
            allow_loader_cache_reclaim,
            host_left,
            cancel,
        )
    }

    fn read_training_mask(
        &self,
        frame: &LoadedRgbFrame,
        host_left: &mut u64,
        allow_loader_cache_reclaim: bool,
        cancel: &CancelToken,
    ) -> Result<Option<Vec<bool>>, DomainError> {
        let partition = MaskPartition::Training;
        let Some(masks) = self
            .colmap_masks
            .as_ref()
            .filter(|masks| masks.is_active(partition))
        else {
            return Ok(None);
        };
        let pixels = u64::from(frame.width) * u64::from(frame.height);
        let read_peak = masks.read_peak_bytes(frame.frame_index, partition)?;
        let peak = read_peak.checked_add(pixels).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "load_masks",
                "mask decode and conversion peak overflow",
            )
        })?;
        let allowance = self.admit_host_phase_budget(
            "load_masks",
            0,
            peak,
            allow_loader_cache_reclaim,
            host_left,
            cancel,
        )?;
        let row = masks.read(frame.frame_index, partition, allowance - pixels, cancel)?;
        normalize_training_mask(row, frame.width, frame.height, cancel)
    }

    /// Ensure `live + peak` fits in the shared frame graph remainder.
    ///
    /// Only confirmed loader-cache reclaim mutates `host_left`. Stage-local
    /// peaks and live charges are not debited: callers get `host_left - live`
    /// as their budget and dead allocations must not remain reserved.
    pub(crate) fn admit_host_phase_budget(
        &self,
        field: &str,
        live: u64,
        peak: u64,
        allow_loader_cache_reclaim: bool,
        host_left: &mut u64,
        cancel: &CancelToken,
    ) -> Result<u64, DomainError> {
        cancel.check()?;
        let required = live.checked_add(peak).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                field,
                format!("{field} live+peak overflow"),
            )
        })?;
        if required > *host_left && allow_loader_cache_reclaim {
            let deficit = required - *host_left;
            let cache_bytes = self.loader.metrics().cache_bytes;
            // Reclaim only the actual quiescent cache payload needed (or all of
            // it when the deficit exceeds cache); never invent headroom.
            if cache_bytes > 0 {
                let take = deficit.min(cache_bytes);
                let retained = cache_bytes - take;
                let released = self
                    .loader
                    .trim_quiescent_cache_to_retained_payload(retained, Some(cancel))?;
                *host_left = host_left.checked_add(released).ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        field,
                        format!("{field} cache reclaim credit overflow"),
                    )
                })?;
            }
        }
        let remainder = *host_left;
        if required > remainder {
            return Err(err(
                ErrorCode::AllocationFailed,
                field,
                format!(
                    "{field} peak {peak} with live {live} exceeds frame graph host remainder {remainder}"
                ),
            ));
        }
        remainder.checked_sub(live).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                field,
                format!("{field} live {live} exceeds frame graph host remainder {remainder}"),
            )
        })
    }

    fn appearance_rgb12_bytes(pixel_slots: usize) -> Result<u64, DomainError> {
        (pixel_slots as u64).checked_mul(12).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "appearance RGB byte bound overflow",
            )
        })
    }

    /// Forward-stage co-resident payload: retained forward + raw render RGB + target.
    fn appearance_co_resident_rgb_live_bytes(
        forward_retained: u64,
        raw_rgb_cap: usize,
        target_len: usize,
    ) -> Result<u64, DomainError> {
        let rgb = Self::appearance_rgb12_bytes(raw_rgb_cap.checked_add(target_len).ok_or_else(
            || {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "appearance forward RGB live overflow",
                )
            },
        )?)?;
        forward_retained.checked_add(rgb).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "appearance forward live payload overflow",
            )
        })
    }

    /// Loss/score live host bytes. Raw render RGB and pre-grid are released before
    /// loss when appearance is active and rematerialized for VJP afterward.
    fn appearance_loss_stage_live_bytes(
        forward_retained: u64,
        loss_rgb_cap: usize,
        target_len: usize,
    ) -> Result<u64, DomainError> {
        let rgb12 = Self::appearance_rgb12_bytes(
            loss_rgb_cap.checked_add(target_len).ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "loss corrected/target overflow",
                )
            })?,
        )?;
        forward_retained.checked_add(rgb12).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "loss live payload overflow",
            )
        })
    }

    /// After loss RGB drop: forward + loss retained. Target/corrected RGB are
    /// gone; raw densify score runs after splat backward (not co-resident).
    fn appearance_vjp_stage_live_bytes(
        forward_retained: u64,
        loss_retained: u64,
    ) -> Result<u64, DomainError> {
        forward_retained.checked_add(loss_retained).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "appearance VJP live payload overflow",
            )
        })
    }

    /// Live peers beside saved forward for splat backward (FT3 total max_host).
    /// Radii and densify score are allocated after VJP, so do not debit them here.
    fn appearance_splat_backward_live_bytes(loss_retained: u64) -> Result<u64, DomainError> {
        Ok(loss_retained)
    }

    /// Scratch peak that must fit beside loss peers inside the FT3 total max_host:
    /// actual saved forward + pair-tightened scratch bound.
    fn appearance_splat_backward_scratch_peak(
        retained_forward: u64,
        scratch: u64,
    ) -> Result<u64, DomainError> {
        retained_forward.checked_add(scratch).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "appearance backward scratch peak overflow",
            )
        })
    }

    /// Update stage after forward/loss RGB end; only surviving adjoints/scores.
    fn appearance_update_live_bytes(
        model_grad_bytes: u64,
        radii_bytes: u64,
        score_bytes: u64,
        raw_map_bytes: u64,
    ) -> Result<u64, DomainError> {
        model_grad_bytes
            .checked_add(radii_bytes)
            .and_then(|v| v.checked_add(score_bytes))
            .and_then(|v| v.checked_add(raw_map_bytes))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "appearance update live payload overflow",
                )
            })
    }

    fn model_grad_host_bytes(grad: &NativeModelGradients) -> u64 {
        ((grad.means.capacity() * 3
            + grad.quats_wxyz.capacity() * 4
            + grad.scales_log.capacity() * 3
            + grad.opacities_logit.capacity()
            + grad.features_dc.capacity() * 3
            + grad.features_sh.capacity())
            * 4) as u64
    }

    fn update_pack_staging_hint_bytes(model: &ReferenceSplatModel) -> Result<u64, DomainError> {
        let cap = model.layout().capacity() as u64;
        let d = 14u64
            .checked_add(model.layout().basis().row_floats() as u64)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "update pack row overflow",
                )
            })?;
        // Matches native update additional transient: 1× pack + ages + shader pad.
        let packed = cap
            .checked_mul(4)
            .and_then(|v| v.checked_mul(4u64.checked_mul(d)?.checked_add(4)?))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "update pack staging hint overflow",
                )
            })?;
        let ages = NativeFp32Optimizer::candidate_ages_staging_bytes(model.layout().capacity())?;
        let shader = 2 * crate::native_update::WGSL.len() as u64 + 16384;
        packed
            .checked_add(ages)
            .and_then(|v| v.checked_add(shader))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "update pack+ages staging hint overflow",
                )
            })
    }

    fn background_pattern(
        &self,
        step: Option<i32>,
        exponent: f32,
        width: u32,
        height: u32,
    ) -> Option<NativeBackgroundPattern> {
        let levels = crate::native_loss_weights::effective_loss_scales(
            self.loss_weights.num_loss_scales,
            self.loss_weights.loss_scale_min_pixels,
            width,
            height,
        );
        self.background
            .pattern_for_view(step, exponent, width, levels)
    }

    #[allow(clippy::too_many_arguments)]
    fn differentiate_native_frame(
        &mut self,
        ctx: Option<&mut GpuContext>,
        frame: &LoadedRgbFrame,
        mut host_left: u64,
        allow_loader_cache_reclaim: bool,
        resident: Option<&ResidentState>,
        cancel: &CancelToken,
    ) -> Result<FrameAdjoints, DomainError> {
        cancel.check()?;
        let mut deficit_view_stat = None;
        #[cfg(test)]
        let mut score_fault = self.next_score_fault.take();
        self.loss_weights
            .validate_for_shape(frame.width, frame.height)?;
        let luma_loss = self.config.loss_luminance_normalization;
        let luma_bg = self.background.is_randomized() && self.config.background_match_luminance;
        let luminance = (luma_bg || luma_loss > 0.0)
            .then(|| sampled_frame_luminance(frame.width, &frame.rgb, self.target_rgb))
            .transpose()?
            .unwrap_or(0.0);
        let weights = if luma_loss > 0.0 {
            normalize_frame_loss_luminance(self.loss_weights, luma_loss, luminance)
        } else {
            self.loss_weights
        };
        let background_exponent = if luma_bg {
            let exposure = match self.appearance.as_ref().filter(|app| app.ppisp_enabled()) {
                Some(app) => app.exposure_log2(frame.frame_index)?,
                None => 0.0,
            };
            let target = f64::from(luminance) * (-f64::from(exposure)).exp2();
            -target.clamp(1.0 / 255.0, 1.0).log2() as f32
        } else {
            1.0
        };
        let camera = camera_from_frame(self.loader.dataset(), frame, self.resolution_divisor())?;
        let schedule = self.peek_next_training_schedule(cancel)?;
        // The same cap and split allowance drive admission and the eventual
        // device draws. Dead rows are only known after scoring the candidate.
        let growth = (self.configured_refinement && schedule.refinement.grows).then(|| {
            let layout = self.model.layout();
            RefinementDraws::new(&self.config, schedule, layout.count(), layout.capacity())
        });
        let step_schedule = schedule.step;
        let mask =
            self.read_training_mask(frame, &mut host_left, allow_loader_cache_reclaim, cancel)?;
        let mask_bytes = mask.as_ref().map_or(0, |mask| mask.capacity()) as u64;
        host_left = host_left.checked_sub(mask_bytes).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "load_masks",
                "training mask exceeds the admitted host remainder",
            )
        })?;
        let has_mask = mask.is_some();
        let alpha_weights =
            AlphaLossWeights::for_step(&self.config, step_schedule.logical_step, has_mask);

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
        let mut options = self.budgets.render_options();
        options.forward.composite.background = self
            .background
            .for_step(Some(step_schedule.logical_step), background_exponent);
        let background_pattern = self.background_pattern(
            Some(step_schedule.logical_step),
            background_exponent,
            frame.width,
            frame.height,
        );
        let tile_options = options.forward.composite.tile;
        let training_tile_mask = if alpha_weights.over == 0.0 && alpha_weights.under == 0.0 {
            mask.as_deref()
                .filter(|mask| mask.contains(&false))
                .map(|mask| {
                    TrainingTileMask::from_pixels(
                        frame.width,
                        frame.height,
                        spirula_render::TileBuildOptions {
                            max_host_bytes: tile_options.max_host_bytes.min(host_left),
                            ..tile_options
                        },
                        mask,
                        cancel,
                    )
                })
                .transpose()?
        } else {
            None
        };

        // Admit the graph before allocating either full-resolution float copy.
        let bounds = spirula_render::NativeRenderBounds::for_model_shape(
            camera.width(),
            camera.height(),
            count,
            capacity,
            layout.basis(),
            options,
        )?;
        if ctx.is_some() && bounds.gpu_peak_bytes > options.max_gpu_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "device_bytes",
                format!(
                    "native frame graph device peak {} exceeds budget {} before float copies",
                    bounds.gpu_peak_bytes, options.max_gpu_bytes
                ),
            ));
        }
        let render_host = self.admit_host_phase_budget(
            "frame_bytes",
            copies,
            bounds.forward_host_peak_bytes,
            allow_loader_cache_reclaim,
            &mut host_left,
            cancel,
        )?;
        options.max_host_bytes = options.max_host_bytes.min(render_host);
        options.forward.composite.max_host_bytes =
            options.forward.composite.max_host_bytes.min(render_host);
        let mut queued_colors = None;
        let mut queued_projection = None;
        let mut fusion = crate::gpu_native_update::Fusion::Split;
        let mut fused_raw_score = None;
        let mut device_radii = None;
        let mut deferred_loss = None;
        let mut pending_appearance = None;
        let mut encoded_refinement_score = None;
        let mut device_pair_count = None;
        let (loss_value, grad, radii, update_host, raw_map, raw_score, raster) = if let Some(ctx) =
            ctx
        {
            if ctx.resource_accounting().active_bytes()
                != resident.map_or(0, ResidentState::retained_gpu_bytes)
                    + self.retained_target_device_bytes()
            {
                return Err(err(
                    ErrorCode::InvalidState,
                    "device_bytes",
                    "GPU context has unexpected resources at owner step start",
                ));
            }
            device_remainder(ctx, self.budgets.max_gpu_bytes)?;
            let (loss_value, grad, radii, update_host, raw_map, raw_score, raster) = {
                let device_only = !self.model.has_host_rows();
                let request = if let Some(resident) = resident {
                    let rows = resident
                        .render_rows(&self.model, self.lifecycle.optimizer().model_identity())?;
                    if device_only {
                        if training_tile_mask.is_some() {
                            return Err(device_only_render_fallback(
                                "masked view requires materialized model rows",
                            ));
                        }
                        NativeRenderRequest::try_new_device_resident(
                            camera,
                            capacity,
                            active_basis,
                            color_space,
                            self.thresholds,
                            rows,
                            cancel,
                        )?
                    } else {
                        NativeRenderRequest::try_new_resident(
                            camera,
                            self.model.tensors(),
                            active_basis,
                            color_space,
                            self.thresholds,
                            rows,
                            cancel,
                        )?
                    }
                } else {
                    NativeRenderRequest::try_new(
                        camera,
                        self.model.tensors(),
                        count,
                        active_basis,
                        color_space,
                        self.thresholds,
                        cancel,
                    )?
                    .with_cached_model_identity(self.lifecycle.optimizer().model_identity())
                };
                let has_appearance = self.appearance.is_some();
                if !has_appearance {
                    ctx.record_stage_work_count("appearance_disabled", 1);
                }
                // Only the device-only worker owns the batched step and publication fence.
                let storage = resolve_native_image_storage_from_config(
                    self.config.quantization_level,
                    self.config.color_shift_reg_weight,
                )?;
                let packed_q1 = self.config.quantization_level == 1
                    && storage == crate::NativeImageStorageKind::Fp16Packed;
                let automatic_q1 = packed_q1
                    && has_appearance
                    && self.batch_device_steps
                    && self.allows_level1_resident_publication();
                let appearance_vjp_policy =
                    match std::env::var("SPIRULA_GPU_APPEARANCE_VJP").as_deref() {
                        Ok("save") => Some(AppearanceVjpPolicy::Save),
                        Ok("replay") => Some(AppearanceVjpPolicy::Replay),
                        Err(std::env::VarError::NotPresent) if automatic_q1 => {
                            Some(AppearanceVjpPolicy::Auto)
                        }
                        _ => None,
                    };
                #[cfg(test)]
                let appearance_fault = self.next_appearance_fault.take();
                #[cfg(test)]
                let requested_vjp = self.next_appearance_vjp.take();
                #[cfg(test)]
                let appearance_vjp_policy = requested_vjp
                    .map(|(policy, _)| policy)
                    .or(appearance_vjp_policy);
                let use_gpu_appearance = has_appearance
                    && (appearance_vjp_policy.is_some()
                        || std::env::var_os("SPIRULA_GPU_APPEARANCE_FORWARD")
                            .is_some_and(|value| value == "1"));
                #[cfg(test)]
                let use_gpu_appearance =
                    use_gpu_appearance || (has_appearance && appearance_fault.is_some());
                let mut appearance_background = background_pattern
                    .map_or(AppearanceBackground::Clear, AppearanceBackground::Pattern);
                let mut options = options;
                if use_gpu_appearance
                    && let spirula_render::BackgroundPolicy::Constant(rgb) =
                        options.forward.composite.background
                {
                    appearance_background =
                        AppearanceBackground::Constant(rgb.map(|value| value as f32));
                    options.forward.composite.background = spirula_render::BackgroundPolicy::Clear;
                }
                let can_use_device_loss = resident.is_some()
                    && !has_mask
                    && !alpha_weights.active()
                    && !has_appearance
                    && self.depth_geometry.is_none()
                    && self.normal_geometry.is_none()
                    && self.config.overexposure_reg == 0.0
                    && background_pattern.is_none();
                let extent = (frame.width, frame.height);
                let q1_chain_enabled = std::env::var_os("SPIRULA_GPU_Q1_CHAIN")
                    .map_or(automatic_q1, |value| value == "1");
                #[cfg(test)]
                let q1_chain_enabled = self.q1_chain_override.unwrap_or(q1_chain_enabled);
                let tracks_refinement_scores = self.configured_refinement
                    && self.config.refine_every > 0
                    && schedule.refinement.ongoing;
                let score_power = self.config.densify_loss_map_power;
                let clip_quantile = self.config.densify_loss_map_clip_quantile;
                let device_refinement_score = tracks_refinement_scores
                    && weights.raw_score.enabled
                    && !self.config.densify_loss_map_normalize
                    && !(clip_quantile > 0.0 && clip_quantile < 1.0)
                    && (score_power == 1.0 || score_power == 2.0);
                let device_appearance_loss = resident
                    .is_some_and(ResidentState::supports_deferred_raster_validation)
                    && std::env::var_os("SPIRULA_DEFER_RASTER_VALIDATION")
                        .is_none_or(|value| value == "1")
                    && packed_q1
                    && has_appearance
                    && appearance_vjp_policy.is_some()
                    && q1_chain_enabled
                    && !has_mask
                    && !alpha_weights.active()
                    && self.depth_geometry.is_none()
                    && self.normal_geometry.is_none()
                    && background_pattern.is_none()
                    && self.deficit.is_none()
                    && (!tracks_refinement_scores || device_refinement_score)
                    && training_tile_mask.is_none()
                    && crate::gpu_pixel_adjoint::supports_device_pixel_loss(extent, weights);
                let defer_image = device_appearance_loss
                    || (can_use_device_loss
                        && self.config.quantization_level == 0
                        && training_tile_mask.is_none()
                        && crate::gpu_pixel_adjoint::supports_device_pixel_loss(extent, weights));
                let batch_device_step =
                    self.batch_device_steps && device_appearance_loss && !luma_bg;
                if !batch_device_step && resident.is_some_and(|r| r.appearance.is_some()) {
                    return Err(device_only_render_fallback(
                        "appearance exit requires materialization",
                    ));
                }
                if has_appearance {
                    ctx.record_stage_work_count(
                        if device_appearance_loss {
                            "q1_device_chain"
                        } else if !q1_chain_enabled {
                            "q1_chain_disabled"
                        } else if resident.is_none() {
                            "q1_cold_or_staged"
                        } else {
                            "q1_chain_not_admitted"
                        },
                        1,
                    );
                }
                let use_rgb8 = defer_image
                    && resident.is_some()
                    && self.target_cache.is_some()
                    && crate::native_target_cache::NativeTargetCache::packed_bytes(
                        frame.rgb.len(),
                        self.target_rgb,
                    ) <= host_left;
                let mut target = if use_rgb8 {
                    Vec::new()
                } else {
                    rgb8_to_f32(&frame.rgb, self.target_rgb, cancel)?
                };
                let mut forward = if batch_device_step {
                    NativeRenderer::encode_gpu_training_forward(ctx, &request, options, cancel)
                } else if defer_image {
                    NativeRenderer::forward_gpu_for_device_loss(ctx, &request, options, cancel)
                } else {
                    NativeRenderer::forward_gpu_for_training_with_tile_mask(
                        ctx,
                        &request,
                        options,
                        training_tile_mask,
                        cancel,
                    )
                }
                .map_err(|error| {
                    if device_only
                        && !batch_device_step
                        && matches!(
                            error.code(),
                            ErrorCode::AllocationFailed | ErrorCode::NoAdapter
                        )
                    {
                        device_only_render_fallback(error.message())
                    } else {
                        error
                    }
                })?;
                device_pair_count = forward.device_pair_count();
                self.ensure_loss_fingerprint()?;
                #[cfg(test)]
                let weights =
                    loss_weights_with_test_fault(&mut self.next_loss_fault, weights, cancel);
                #[cfg(test)]
                apply_loss_gpu_fault(&mut self.next_loss_fault, ctx);
                let mut device_loss = None;
                let mut device_appearance_adjoint = None;
                let default_device_scores = self.prefer_device_only_scores
                    && self.config.quantization_level == 0
                    && !self.configured_refinement
                    && self.deficit.is_none();
                let defer_raster_validation = resident
                    .is_some_and(ResidentState::supports_deferred_raster_validation)
                    && std::env::var_os("SPIRULA_DEFER_RASTER_VALIDATION")
                        .map_or(default_device_scores || device_appearance_loss, |value| {
                            value == "1"
                        });
                let mut device_only_scores = false;
                if let Some(image) = forward.device_image() {
                    let keep_scores_on_device = device_appearance_loss
                        || (defer_raster_validation
                            && !self.configured_refinement
                            && self.deficit.is_none()
                            && std::env::var_os("SPIRULA_DEVICE_ONLY_SCORES")
                                .map_or(default_device_scores, |value| value == "1"));
                    let loss_live = Self::appearance_loss_stage_live_bytes(
                        forward.retained_host_bytes(),
                        0,
                        target.len(),
                    )?;
                    let loss_host = self.loss_stage_host_left_after_cache_reclaim(
                        allow_loader_cache_reclaim,
                        loss_live,
                        frame,
                        has_mask,
                        alpha_weights.active(),
                        &mut host_left,
                        cancel,
                    )?;
                    let render = if device_appearance_loss {
                        cancel.check()?;
                        if !batch_device_step {
                            let raster_submission = ctx.submit()?;
                            ctx.wait(raster_submission, Some(std::time::Duration::from_secs(30)))?;
                        }
                        let started = ctx.stage_timing_active().then(Instant::now);
                        let adjoint = crate::gpu_appearance_forward::device_appearance_frame(
                            ctx,
                            (
                                image,
                                appearance_background,
                                resident.and_then(|r| r.appearance.as_ref()),
                            ),
                            self.appearance.as_ref().expect("appearance"),
                            frame.frame_index,
                            (
                                appearance_vjp_policy.expect("admitted policy"),
                                self.config.overexposure_reg,
                            ),
                            (loss_host, self.budgets.max_gpu_bytes),
                            batch_device_step,
                            cancel,
                        )?;
                        if let Some(started) = started {
                            ctx.record_host_stage_timing("owner_appearance_forward", started);
                        }
                        device_appearance_adjoint = Some(adjoint);
                        device_appearance_adjoint
                            .as_ref()
                            .expect("device appearance")
                            .loss_render(extent)
                    } else {
                        crate::gpu_pixel_adjoint::LossRender::Device(image)
                    };
                    use crate::gpu_pixel_adjoint::LossTarget;
                    let divisor = self.resolution_divisor();
                    let input = if use_rgb8 {
                        LossTarget::Rgb8 {
                            frame,
                            divisor,
                            color: self.target_rgb,
                            cache: self.target_cache.as_mut().expect("admitted RGB8 cache"),
                        }
                    } else {
                        LossTarget::Host(&target)
                    };
                    device_loss = crate::gpu_pixel_adjoint::try_device_pixel_loss(
                        ctx,
                        extent,
                        render,
                        input,
                        weights,
                        !keep_scores_on_device,
                        batch_device_step
                            || (!device_appearance_loss
                                && keep_scores_on_device
                                && forward.supports_device_raster_backward(ctx)
                                && std::env::var_os("SPIRULA_DEFER_LOSS_SUMMARY")
                                    .is_some_and(|value| value == "1")),
                        loss_host,
                        self.budgets.max_gpu_bytes,
                        cancel,
                    )?;
                    device_only_scores = keep_scores_on_device && device_loss.is_some();
                }
                if device_appearance_loss && device_loss.is_none() {
                    return Err(err(
                        ErrorCode::AllocationFailed,
                        "appearance_device_loss",
                        "admitted Q1 appearance chain could not retain device raster and loss",
                    ));
                }
                let appearance_started =
                    (has_appearance && !device_appearance_loss && ctx.stage_timing_active())
                        .then(Instant::now);
                if device_loss.is_none() {
                    if use_rgb8 {
                        target = rgb8_to_f32(&frame.rgb, self.target_rgb, cancel)?;
                    }
                    forward.materialize_image(ctx, cancel)?;
                }
                let mut raw_rgb = Vec::new();
                let mut appearance_bridge_host = 0;
                if use_gpu_appearance && !device_appearance_loss {
                    let peak = self
                        .appearance
                        .as_ref()
                        .expect("appearance")
                        .layout()
                        .runtime_forward_transient_peak_bytes(
                            &self.config,
                            frame.width,
                            frame.height,
                        )?;
                    let forward_live = Self::appearance_co_resident_rgb_live_bytes(
                        forward.retained_host_bytes(),
                        0,
                        target.len(),
                    )?;
                    appearance_bridge_host = self.admit_host_phase_budget(
                        "appearance_forward_staging",
                        forward_live,
                        peak,
                        allow_loader_cache_reclaim,
                        &mut host_left,
                        cancel,
                    )?;
                }
                let gpu_corrected = if use_gpu_appearance && !device_appearance_loss {
                    crate::gpu_appearance_forward::try_appearance_frame(
                        ctx,
                        AppearanceBridge {
                            appearance: self.appearance.as_ref().expect("appearance"),
                            image: forward.image(),
                            background: appearance_background,
                            frame_index: frame.frame_index,
                            extent,
                            storage,
                            host_budget: appearance_bridge_host,
                            gpu_budget: self.budgets.max_gpu_bytes,
                            #[cfg(test)]
                            fault: appearance_fault,
                        },
                        appearance_vjp_policy.map(|policy| (policy, self.config.overexposure_reg)),
                        cancel,
                    )?
                } else {
                    None
                };
                let ran_gpu_appearance = gpu_corrected.is_some() || device_appearance_loss;
                if !ran_gpu_appearance && device_loss.is_none() {
                    raw_rgb =
                        frame_render_rgb(forward.image(), background_pattern, Vec::new(), cancel)?;
                    if use_gpu_appearance
                        && matches!(appearance_background, AppearanceBackground::Constant(_))
                    {
                        blend_appearance_background(
                            forward.image(),
                            &mut raw_rgb,
                            appearance_background,
                            cancel,
                        )?;
                    }
                    prepare_owner_render_rgb_for_loss(
                        &self.config,
                        &mut raw_rgb,
                        host_left,
                        cancel,
                    )?;
                }
                if has_appearance && !ran_gpu_appearance {
                    ctx.record_stage_work_count("cpu_appearance_forward", 1);
                    ctx.record_stage_work_count(
                        if use_gpu_appearance {
                            "appearance_not_admitted"
                        } else {
                            "appearance_gpu_disabled"
                        },
                        1,
                    );
                    let live = Self::appearance_co_resident_rgb_live_bytes(
                        forward.retained_host_bytes(),
                        raw_rgb.capacity(),
                        target.len(),
                    )?;
                    let peak = self
                        .appearance
                        .as_ref()
                        .expect("appearance")
                        .layout()
                        .runtime_forward_transient_peak_bytes(
                            &self.config,
                            frame.width,
                            frame.height,
                        )?;
                    self.admit_host_phase_budget(
                        "appearance_forward_staging",
                        live,
                        peak,
                        allow_loader_cache_reclaim,
                        &mut host_left,
                        cancel,
                    )?;
                }
                let raw_capacity = raw_rgb.capacity();
                let loss_hold = if device_appearance_loss {
                    Cow::Borrowed(&[][..])
                } else if let Some(frame) = gpu_corrected {
                    device_appearance_adjoint = frame.adjoint;
                    Cow::Owned(frame.corrected)
                } else {
                    appearance_training_forward(
                        self.appearance.as_ref(),
                        &mut raw_rgb,
                        frame,
                        cancel,
                    )?
                };
                if let Some(started) = appearance_started {
                    ctx.record_host_stage_timing("owner_appearance_forward", started);
                }
                let loss_rgb_cap = match &loss_hold {
                    Cow::Borrowed(_) => raw_capacity,
                    Cow::Owned(vec) => vec.capacity(),
                };
                let loss_live = Self::appearance_loss_stage_live_bytes(
                    forward.retained_host_bytes(),
                    loss_rgb_cap,
                    target.len(),
                )?;
                let loss_start = Instant::now();
                let (mut loss, device_pixels) = if let Some(device_loss) = device_loss {
                    deferred_loss = device_loss.deferred;
                    (device_loss.host, Some(device_loss.gradients))
                } else {
                    let loss_host = self.loss_stage_host_left_after_cache_reclaim(
                        allow_loader_cache_reclaim,
                        loss_live,
                        frame,
                        has_mask,
                        alpha_weights.active(),
                        &mut host_left,
                        cancel,
                    )?;
                    let device_loss =
                        if can_use_device_loss && forward.retains_gpu_raster_input(ctx) {
                            crate::gpu_pixel_adjoint::try_device_pixel_loss(
                                ctx,
                                extent,
                                crate::gpu_pixel_adjoint::LossRender::Host(loss_hold.as_ref()),
                                crate::gpu_pixel_adjoint::LossTarget::Host(&target),
                                weights,
                                true,
                                false,
                                loss_host,
                                self.budgets.max_gpu_bytes,
                                cancel,
                            )?
                        } else {
                            None
                        };
                    if let Some(device_loss) = device_loss {
                        (device_loss.host, Some(device_loss.gradients))
                    } else {
                        (
                            run_owner_rgb_alpha_loss(
                                Some(ctx),
                                frame,
                                loss_hold.as_ref(),
                                &target,
                                mask.as_deref(),
                                &forward.image().pixels,
                                weights,
                                alpha_weights,
                                loss_host,
                                self.budgets.max_gpu_bytes,
                                cancel,
                            )?,
                            None,
                        )
                    }
                };
                ctx.record_host_stage_timing(
                    if device_pixels.is_some() {
                        "loss_device_finish"
                    } else {
                        "loss_host_bridge"
                    },
                    loss_start,
                );
                if deferred_loss.is_none() {
                    require_finite_loss(loss.value)?;
                }
                let supervision_active = schedule.geometry_supervision_active;
                // Each geometry modality admits its own transient peak, runs loss+grid
                // VJP, then drops pre/v_ref before the next modality / score / RGB VJP.
                if let Some(peak) = self
                    .depth_geometry
                    .as_ref()
                    .map(|d| d.layout().runtime_transient_peak_bytes(&self.config))
                    .transpose()?
                {
                    let depth_live =
                        loss_live
                            .checked_add(loss.retained_host_bytes)
                            .ok_or_else(|| {
                                err(
                                    ErrorCode::AllocationFailed,
                                    "depth_geometry_staging",
                                    "depth live bytes overflow",
                                )
                            })?;
                    self.admit_host_phase_budget(
                        "depth_geometry_staging",
                        depth_live,
                        peak,
                        allow_loader_cache_reclaim,
                        &mut host_left,
                        cancel,
                    )?;
                    let depth_artifacts = apply_owner_depth_supervision(
                        self.depth_geometry.as_mut(),
                        forward.image(),
                        frame,
                        self.loader.dataset(),
                        supervision_active,
                        loss_hold.as_ref(),
                        &target,
                        self.config.loss_saturation_threshold,
                        mask.as_deref(),
                        &mut loss.gradients,
                        cancel,
                    )?;
                    loss.value += depth_artifacts.loss;
                    require_finite_loss(loss.value)?;
                    finish_owner_depth_grid_vjp(
                        self.depth_geometry.as_mut(),
                        &depth_artifacts,
                        frame,
                        cancel,
                    )?;
                }
                if let Some(peak) = self
                    .normal_geometry
                    .as_ref()
                    .map(|n| n.layout().runtime_transient_peak_bytes(&self.config))
                    .transpose()?
                {
                    let normal_live =
                        loss_live
                            .checked_add(loss.retained_host_bytes)
                            .ok_or_else(|| {
                                err(
                                    ErrorCode::AllocationFailed,
                                    "normal_geometry_staging",
                                    "normal live bytes overflow",
                                )
                            })?;
                    self.admit_host_phase_budget(
                        "normal_geometry_staging",
                        normal_live,
                        peak,
                        allow_loader_cache_reclaim,
                        &mut host_left,
                        cancel,
                    )?;
                    let normal_artifacts = apply_owner_normal_supervision(
                        self.normal_geometry.as_mut(),
                        forward.image(),
                        frame,
                        self.loader.dataset(),
                        supervision_active,
                        loss_hold.as_ref(),
                        &target,
                        self.config.loss_saturation_threshold,
                        mask.as_deref(),
                        &mut loss.gradients,
                        cancel,
                    )?;
                    loss.value += normal_artifacts.loss;
                    require_finite_loss(loss.value)?;
                    finish_owner_normal_grid_vjp(
                        self.normal_geometry.as_mut(),
                        &normal_artifacts,
                        frame,
                        cancel,
                    )?;
                }
                drop(mask);
                host_left += mask_bytes;
                let replay_pixels = match loss_hold {
                    Cow::Owned(pixels) => pixels,
                    Cow::Borrowed(_) => Vec::new(),
                };
                // Diagnostic composition map is not an adjoint input.
                let loss_map_bytes = (loss.loss_map.capacity() * 4) as u64;
                drop(std::mem::take(&mut loss.loss_map));
                loss.retained_host_bytes = loss
                    .retained_host_bytes
                    .checked_sub(loss_map_bytes)
                    .ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "host_bytes",
                            "loss map release underflow",
                        )
                    })?;
                let appearance_started =
                    (has_appearance && ctx.stage_timing_active()).then(Instant::now);
                if has_appearance && device_appearance_adjoint.is_none() {
                    ctx.record_stage_work_count("cpu_appearance_backward", 1);
                    ctx.record_stage_work_count(
                        if appearance_vjp_policy.is_some() {
                            "vjp_not_admitted"
                        } else {
                            "vjp_gpu_disabled"
                        },
                        1,
                    );
                }
                if let Some(adjoint) = device_appearance_adjoint {
                    #[cfg(test)]
                    let adjoint = {
                        let mut adjoint = adjoint;
                        adjoint.fault = requested_vjp.map(|(_, fault)| fault);
                        adjoint
                    };
                    drop(target);
                    drop(replay_pixels);
                    let vjp_live = Self::appearance_vjp_stage_live_bytes(
                        forward.retained_host_bytes(),
                        loss.retained_host_bytes,
                    )?;
                    let workspace = self.admit_host_phase_budget(
                        "appearance_device_vjp_staging",
                        vjp_live,
                        0,
                        allow_loader_cache_reclaim,
                        &mut host_left,
                        cancel,
                    )?;
                    if let Some(device_gradients) = device_pixels.as_ref() {
                        pending_appearance = adjoint.apply_device(
                            ctx,
                            self.appearance.as_mut().expect("appearance"),
                            device_gradients,
                            workspace,
                            self.budgets.max_gpu_bytes,
                            cancel,
                        )?;
                    } else {
                        adjoint.apply(
                            ctx,
                            self.appearance.as_mut().expect("appearance"),
                            &mut loss.gradients,
                            workspace,
                            self.budgets.max_gpu_bytes,
                            cancel,
                        )?;
                    }
                } else {
                    let appearance_pre = if has_appearance {
                        let peak = self
                            .appearance
                            .as_ref()
                            .expect("appearance")
                            .layout()
                            .runtime_vjp_transient_peak_bytes(
                                &self.config,
                                frame.width,
                                frame.height,
                            )?;
                        let vjp_live = Self::appearance_vjp_stage_live_bytes(
                            forward.retained_host_bytes(),
                            loss.retained_host_bytes,
                        )?;
                        self.admit_host_phase_budget(
                            "appearance_vjp_staging",
                            vjp_live,
                            peak,
                            allow_loader_cache_reclaim,
                            &mut host_left,
                            cancel,
                        )?;
                        raw_rgb = frame_render_rgb(
                            forward.image(),
                            if ran_gpu_appearance {
                                None
                            } else {
                                background_pattern
                            },
                            replay_pixels,
                            cancel,
                        )?;
                        if use_gpu_appearance
                            && !ran_gpu_appearance
                            && matches!(appearance_background, AppearanceBackground::Constant(_))
                        {
                            blend_appearance_background(
                                forward.image(),
                                &mut raw_rgb,
                                appearance_background,
                                cancel,
                            )?;
                        }
                        prepare_owner_render_rgb_for_loss(
                            &self.config,
                            &mut raw_rgb,
                            host_left,
                            cancel,
                        )?;
                        let app = self.appearance.as_ref().expect("appearance");
                        if ran_gpu_appearance {
                            blend_appearance_background(
                                forward.image(),
                                &mut raw_rgb,
                                appearance_background,
                                cancel,
                            )?;
                            appearance_gpu_bridge_replay(
                                app, &raw_rgb, frame, target, storage, cancel,
                            )?
                        } else {
                            appearance_training_replay(app, &raw_rgb, frame, target)?
                        }
                    } else {
                        drop(target);
                        Vec::new()
                    };
                    appearance_training_backward(
                        self.appearance.as_mut(),
                        &mut loss.gradients,
                        &raw_rgb,
                        &appearance_pre,
                        frame,
                        cancel,
                    )?;
                    add_overexposure_gradient(
                        &raw_rgb,
                        &mut loss.gradients,
                        self.config.overexposure_reg,
                        cancel,
                    )?;
                    apply_appearance_background_vjp(
                        appearance_background,
                        &mut loss.gradients,
                        cancel,
                    )?;
                    drop(appearance_pre);
                }
                if let Some(started) = appearance_started {
                    ctx.record_host_stage_timing("owner_appearance_backward", started);
                }
                drop(raw_rgb);
                let queue_color = resident.is_some()
                    && ResidentState::color_batch_fits(
                        ctx,
                        &self.model,
                        self.budgets.max_gpu_bytes,
                        false,
                    );
                let device_raster = queue_color
                    && self.deficit.is_none()
                    && device_pixels.is_some()
                    && ResidentState::color_batch_fits(
                        ctx,
                        &self.model,
                        self.budgets.max_gpu_bytes,
                        true,
                    );
                if device_appearance_loss && !device_raster {
                    return Err(err(
                        ErrorCode::AllocationFailed,
                        "appearance_device_raster",
                        "admitted Q1 appearance chain cannot retain the split update inputs",
                    ));
                }
                if !device_raster && let Some(pending) = deferred_loss.take() {
                    loss.value = pending.read(ctx, cancel)?;
                }
                let scratch_peak = Self::appearance_splat_backward_scratch_peak(
                    forward.retained_host_bytes(),
                    forward.backward_scratch_bound()?,
                )?;
                let refine_on_device_scores = device_appearance_loss && device_refinement_score;
                let allow_fused_score = device_raster
                    && !refine_on_device_scores
                    && (loss.raw_score_map.is_some()
                        || (device_only_scores && loss.raw_score.enabled))
                    && (!self.configured_refinement || device_appearance_loss);
                #[cfg(test)]
                let allow_fused_score = allow_fused_score && score_fault.is_none();
                let fused_score_vector_bytes = capacity as u64 * 4;
                let fused_score_host_bytes = if device_only_scores {
                    0
                } else {
                    fused_score_vector_bytes + size_of::<usize>() as u64
                };
                let fused_mode = if allow_fused_score {
                    let mode = native_raw_accum_mode(&self.config)?;
                    let scratch_host = host_left
                        .saturating_sub(loss.retained_host_bytes)
                        .saturating_sub(fused_score_host_bytes);
                    let score_gpu_bytes = count as u64 * mode.lanes() as u64 * 4;
                    let accounting = ctx.resource_accounting();
                    let gpu_limit = self
                        .budgets
                        .max_gpu_bytes
                        .min(accounting.budget_limit.unwrap_or(u64::MAX));
                    (scratch_host >= scratch_peak
                        && NativeRenderer::can_fuse_training_raw_score(
                            ctx,
                            &request,
                            &forward,
                            mode,
                            NativeRenderOptions {
                                max_host_bytes: scratch_host,
                                ..options
                            },
                        )
                        && ResidentState::color_batch_fits(
                            ctx,
                            &self.model,
                            gpu_limit.saturating_sub(score_gpu_bytes),
                            true,
                        ))
                    .then_some(mode)
                } else {
                    None
                };
                if device_appearance_loss
                    && loss.raw_score.enabled
                    && !refine_on_device_scores
                    && fused_mode.is_none()
                {
                    return Err(err(
                        ErrorCode::AllocationFailed,
                        "appearance_device_score",
                        "admitted Q1 appearance chain cannot retain device scores",
                    ));
                }
                #[allow(unused_mut)]
                let mut reduce_score =
                    |ctx: &mut GpuContext, host_left: u64, score_live: u64, identity| {
                        #[cfg(test)]
                        {
                            if matches!(score_fault, Some(TestLossFault::Cancel)) {
                                cancel.request(spirula_core::CancelReason::User);
                                score_fault = None;
                            }
                            apply_loss_gpu_fault(&mut score_fault, ctx);
                        }
                        self.reduce_step_raw_score(
                            &loss,
                            frame,
                            step_schedule.active_sh,
                            identity,
                            host_left.checked_sub(score_live).ok_or_else(|| {
                                err(
                                    ErrorCode::AllocationFailed,
                                    "host_bytes",
                                    "no raw raster score staging budget",
                                )
                            })?,
                            cancel,
                            |map, mode, identity, options| {
                                NativeRenderer::raster_score_gpu_for_training(
                                    ctx, &request, &forward, map, mode, identity, options, cancel,
                                )
                            },
                        )
                    };
                let score_bytes = |raster: &Option<StepRaster>| {
                    raster.as_ref().map_or(0, |(score, out)| {
                        score
                            .as_ref()
                            .map_or(0, NativeRawRasterScore::retained_host_bytes)
                            + out.retained_host_bytes
                    })
                };
                let early_score = if refine_on_device_scores {
                    let live = Self::appearance_splat_backward_scratch_peak(
                        forward.retained_host_bytes(),
                        loss.retained_host_bytes,
                    )?;
                    let score_host = self.admit_host_phase_budget(
                        "appearance_device_refinement_score",
                        live,
                        0,
                        allow_loader_cache_reclaim,
                        &mut host_left,
                        cancel,
                    )?;
                    let adjoints = (
                        device_pixels.as_ref().expect("device pixel adjoints"),
                        score_power == 2.0,
                    );
                    let mode = native_raw_accum_mode(&self.config)?;
                    let identity = spirula_render::ScoreMapIdentity::DiagnosticProcessed {
                        label: "configured-refinement".into(),
                    };
                    let options = NativeRenderOptions {
                        max_host_bytes: score_host,
                        ..options
                    };
                    encoded_refinement_score =
                        Some(NativeRenderer::encode_raster_score_device_adjoint(
                            ctx, &request, &forward, adjoints, mode, identity, options, cancel,
                        )?);
                    None
                } else if queue_color && fused_mode.is_none() {
                    let live = Self::appearance_splat_backward_scratch_peak(
                        forward.retained_host_bytes(),
                        loss.retained_host_bytes,
                    )?;
                    reduce_score(
                        ctx,
                        host_left,
                        live,
                        self.lifecycle.optimizer().model_identity(),
                    )?
                } else {
                    None
                };
                // FT3 total including saved forward; debit loss peers only.
                // Peak hint = actual forward + scratch bound so quiescent cache
                // can reclaim when the residual is tight.
                let splat_backward_live = Self::appearance_splat_backward_scratch_peak(
                    Self::appearance_splat_backward_live_bytes(loss.retained_host_bytes)?,
                    if fused_mode.is_some() {
                        fused_score_host_bytes
                    } else {
                        score_bytes(&early_score)
                    },
                )?;
                let backward_host = self.admit_host_phase_budget(
                    "appearance_render_backward_staging",
                    splat_backward_live,
                    scratch_peak,
                    allow_loader_cache_reclaim,
                    &mut host_left,
                    cancel,
                )?;
                let options = NativeRenderOptions {
                    max_host_bytes: backward_host,
                    ..options
                };
                let observe = |raster_rows: &[spirula_render::SourceGradient]| {
                    deficit_view_stat = self.deficit_view_stat(raster_rows, cancel)?;
                    Ok(())
                };
                let pixels = device_pixels.as_ref().map_or(
                    spirula_render::RasterPixelGradients::Host(&loss.gradients),
                    |buffer| spirula_render::RasterPixelGradients::Device {
                        buffer,
                        extent: (frame.width, frame.height),
                    },
                );
                let mut fused_scores = if fused_mode.is_some() && !device_only_scores {
                    Some(raw_score_storage(capacity, fused_score_vector_bytes)?)
                } else {
                    None
                };
                let (grad, colors) = if device_raster {
                    let requested = crate::gpu_native_update::Fusion::requested();
                    #[cfg(test)]
                    let requested = self.fusion_override.unwrap_or(requested);
                    // Only a complete single-frame backward can be consumed by this update.
                    // The resident slot remains immutable until the candidate is validated.
                    fusion = requested.admit(
                        step_schedule,
                        self.native_sampler.batch_size(),
                        // ResidentScore::encode consumes the old opacity after Adam,
                        // including non-growth steps in the scoring window.
                        !tracks_refinement_scores
                            && ctx.stage_timing_active()
                            && (ctx
                                .report()
                                .is_some_and(|r| r.enabled_features.timestamp_query)
                                || std::env::var("SPIRULA_GPU_STAGE_TIMING").as_deref() == Ok("1"))
                            && pending_appearance.is_some()
                            && device_appearance_loss
                            && defer_raster_validation
                            && forward.device_radii().is_some()
                            && ctx.supports_native_update_device_color(count as u32)
                            && layout.basis().row_floats() <= 61,
                        ctx.report()
                            .map_or(0, |r| r.device_limits.max_storage_buffers_per_shader_stage),
                    );
                    let (grad, queued) = NativeRenderer::encode_resident_update_inputs(
                        ctx,
                        &request,
                        &forward,
                        pixels,
                        options,
                        cancel,
                        fused_mode.map(|mode| {
                            (
                                mode,
                                fused_scores.as_mut().map(|scores| &mut scores[..count]),
                            )
                        }),
                        defer_raster_validation,
                        fusion.geometry(),
                    )?;
                    if device_appearance_loss && queued.projection.is_none() {
                        return Err(err(
                            ErrorCode::AllocationFailed,
                            "appearance_device_projection",
                            "admitted Q1 appearance chain did not retain device projection adjoints",
                        ));
                    }
                    queued_projection = queued.projection;
                    (grad, queued.colors)
                } else {
                    NativeRenderer::backward_gpu_with_training_pixels(
                        ctx,
                        &request,
                        &forward,
                        pixels,
                        options,
                        cancel,
                        queue_color,
                        observe,
                    )?
                };
                if queue_color {
                    queued_colors = Some(colors);
                }
                if let Some((mode, scores)) = fused_mode.zip(fused_scores) {
                    fused_raw_score = Some(self.prepare_raw_raster_publication(
                        scores,
                        mode,
                        grad.model_identity(),
                        frame.frame_index,
                        step_schedule.active_sh,
                        cancel,
                    )?);
                }
                drop(device_pixels);
                device_radii = forward.device_radii();
                let mut radii = Vec::new();
                if device_radii.is_none() {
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
                }
                let actual_radii_bytes = (radii.capacity() * 4) as u64;
                let model_grad_bytes = Self::model_grad_host_bytes(&grad);
                let score_live = forward
                    .retained_host_bytes()
                    .checked_add(loss.retained_host_bytes)
                    .and_then(|v| v.checked_add(actual_radii_bytes))
                    .and_then(|v| v.checked_add(model_grad_bytes))
                    .ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "host_bytes",
                            "post-backward live payload overflow",
                        )
                    })?;
                let raster = if queue_color {
                    early_score
                } else {
                    reduce_score(ctx, host_left, score_live, grad.model_identity())?
                };
                if fused_mode.is_some() {
                    ctx.record_stage_work_count("score_fused_raster", 1);
                }
                // Forward ends before update; only surviving adjoints/scores remain.
                let raw_map_bytes =
                    loss.raw_score_map.as_ref().map_or(0, |m| m.capacity() * 4) as u64;
                let live = Self::appearance_update_live_bytes(
                    model_grad_bytes,
                    actual_radii_bytes,
                    score_bytes(&raster)
                        + fused_raw_score
                            .as_ref()
                            .map_or(0, NativeRawRasterScore::retained_host_bytes),
                    raw_map_bytes,
                )?;
                let pack_hint = Self::update_pack_staging_hint_bytes(&self.model)?;
                let update_host = self.admit_host_phase_budget(
                    "update_staging",
                    live,
                    pack_hint,
                    allow_loader_cache_reclaim,
                    &mut host_left,
                    cancel,
                )?;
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
            let target = rgb8_to_f32(&frame.rgb, self.target_rgb, cancel)?;
            let (loss_value, grad, radii, update_host, raw_map, raw_score, raster) = {
                let request = NativeRenderRequest::try_new(
                    camera,
                    self.model.tensors(),
                    count,
                    active_basis,
                    color_space,
                    self.thresholds,
                    cancel,
                )?
                .with_cached_model_identity(self.lifecycle.optimizer().model_identity());
                let forward = NativeRenderer::forward_cpu_for_training_with_tile_mask(
                    &request,
                    options,
                    training_tile_mask,
                    cancel,
                )?;
                let mut raw_rgb =
                    frame_render_rgb(forward.image(), background_pattern, Vec::new(), cancel)?;
                prepare_owner_render_rgb_for_loss(&self.config, &mut raw_rgb, host_left, cancel)?;
                let has_appearance = self.appearance.is_some();
                if has_appearance {
                    let peak = self
                        .appearance
                        .as_ref()
                        .expect("appearance")
                        .layout()
                        .runtime_forward_transient_peak_bytes(
                            &self.config,
                            frame.width,
                            frame.height,
                        )?;
                    let forward_live = Self::appearance_co_resident_rgb_live_bytes(
                        forward.retained_host_bytes(),
                        raw_rgb.capacity(),
                        target.len(),
                    )?;
                    self.admit_host_phase_budget(
                        "appearance_forward_staging",
                        forward_live,
                        peak,
                        allow_loader_cache_reclaim,
                        &mut host_left,
                        cancel,
                    )?;
                }
                let raw_capacity = raw_rgb.capacity();
                let loss_hold = appearance_training_forward(
                    self.appearance.as_ref(),
                    &mut raw_rgb,
                    frame,
                    cancel,
                )?;
                let loss_rgb_cap = match &loss_hold {
                    Cow::Borrowed(_) => raw_capacity,
                    Cow::Owned(vec) => vec.capacity(),
                };
                let loss_live = Self::appearance_loss_stage_live_bytes(
                    forward.retained_host_bytes(),
                    loss_rgb_cap,
                    target.len(),
                )?;
                let loss_host = self.loss_stage_host_left_after_cache_reclaim(
                    allow_loader_cache_reclaim,
                    loss_live,
                    frame,
                    has_mask,
                    alpha_weights.active(),
                    &mut host_left,
                    cancel,
                )?;
                self.ensure_loss_fingerprint()?;
                #[cfg(test)]
                let weights =
                    loss_weights_with_test_fault(&mut self.next_loss_fault, weights, cancel);
                let mut loss = run_owner_rgb_alpha_loss(
                    None,
                    frame,
                    loss_hold.as_ref(),
                    &target,
                    mask.as_deref(),
                    &forward.image().pixels,
                    weights,
                    alpha_weights,
                    loss_host,
                    self.budgets.max_gpu_bytes,
                    cancel,
                )?;
                require_finite_loss(loss.value)?;
                let supervision_active = schedule.geometry_supervision_active;
                // Each geometry modality admits its own transient peak, runs loss+grid
                // VJP, then drops pre/v_ref before the next modality / score / RGB VJP.
                if let Some(peak) = self
                    .depth_geometry
                    .as_ref()
                    .map(|d| d.layout().runtime_transient_peak_bytes(&self.config))
                    .transpose()?
                {
                    let depth_live =
                        loss_live
                            .checked_add(loss.retained_host_bytes)
                            .ok_or_else(|| {
                                err(
                                    ErrorCode::AllocationFailed,
                                    "depth_geometry_staging",
                                    "depth live bytes overflow",
                                )
                            })?;
                    self.admit_host_phase_budget(
                        "depth_geometry_staging",
                        depth_live,
                        peak,
                        allow_loader_cache_reclaim,
                        &mut host_left,
                        cancel,
                    )?;
                    let depth_artifacts = apply_owner_depth_supervision(
                        self.depth_geometry.as_mut(),
                        forward.image(),
                        frame,
                        self.loader.dataset(),
                        supervision_active,
                        loss_hold.as_ref(),
                        &target,
                        self.config.loss_saturation_threshold,
                        mask.as_deref(),
                        &mut loss.gradients,
                        cancel,
                    )?;
                    loss.value += depth_artifacts.loss;
                    require_finite_loss(loss.value)?;
                    finish_owner_depth_grid_vjp(
                        self.depth_geometry.as_mut(),
                        &depth_artifacts,
                        frame,
                        cancel,
                    )?;
                }
                if let Some(peak) = self
                    .normal_geometry
                    .as_ref()
                    .map(|n| n.layout().runtime_transient_peak_bytes(&self.config))
                    .transpose()?
                {
                    let normal_live =
                        loss_live
                            .checked_add(loss.retained_host_bytes)
                            .ok_or_else(|| {
                                err(
                                    ErrorCode::AllocationFailed,
                                    "normal_geometry_staging",
                                    "normal live bytes overflow",
                                )
                            })?;
                    self.admit_host_phase_budget(
                        "normal_geometry_staging",
                        normal_live,
                        peak,
                        allow_loader_cache_reclaim,
                        &mut host_left,
                        cancel,
                    )?;
                    let normal_artifacts = apply_owner_normal_supervision(
                        self.normal_geometry.as_mut(),
                        forward.image(),
                        frame,
                        self.loader.dataset(),
                        supervision_active,
                        loss_hold.as_ref(),
                        &target,
                        self.config.loss_saturation_threshold,
                        mask.as_deref(),
                        &mut loss.gradients,
                        cancel,
                    )?;
                    loss.value += normal_artifacts.loss;
                    require_finite_loss(loss.value)?;
                    finish_owner_normal_grid_vjp(
                        self.normal_geometry.as_mut(),
                        &normal_artifacts,
                        frame,
                        cancel,
                    )?;
                }
                drop(mask);
                host_left += mask_bytes;
                let replay_pixels = match loss_hold {
                    Cow::Owned(pixels) => pixels,
                    Cow::Borrowed(_) => Vec::new(),
                };
                // Diagnostic composition map is not an adjoint input.
                let loss_map_bytes = (loss.loss_map.capacity() * 4) as u64;
                drop(std::mem::take(&mut loss.loss_map));
                loss.retained_host_bytes = loss
                    .retained_host_bytes
                    .checked_sub(loss_map_bytes)
                    .ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "host_bytes",
                            "loss map release underflow",
                        )
                    })?;
                let appearance_pre = if has_appearance {
                    let peak = self
                        .appearance
                        .as_ref()
                        .expect("appearance")
                        .layout()
                        .runtime_vjp_transient_peak_bytes(
                            &self.config,
                            frame.width,
                            frame.height,
                        )?;
                    let vjp_live = Self::appearance_vjp_stage_live_bytes(
                        forward.retained_host_bytes(),
                        loss.retained_host_bytes,
                    )?;
                    self.admit_host_phase_budget(
                        "appearance_vjp_staging",
                        vjp_live,
                        peak,
                        allow_loader_cache_reclaim,
                        &mut host_left,
                        cancel,
                    )?;
                    raw_rgb = frame_render_rgb(
                        forward.image(),
                        background_pattern,
                        replay_pixels,
                        cancel,
                    )?;
                    prepare_owner_render_rgb_for_loss(
                        &self.config,
                        &mut raw_rgb,
                        host_left,
                        cancel,
                    )?;
                    appearance_training_replay(
                        self.appearance.as_ref().expect("appearance"),
                        &raw_rgb,
                        frame,
                        target,
                    )?
                } else {
                    drop(target);
                    Vec::new()
                };
                appearance_training_backward(
                    self.appearance.as_mut(),
                    &mut loss.gradients,
                    &raw_rgb,
                    &appearance_pre,
                    frame,
                    cancel,
                )?;
                add_overexposure_gradient(
                    &raw_rgb,
                    &mut loss.gradients,
                    self.config.overexposure_reg,
                    cancel,
                )?;
                apply_background_pattern_vjp(background_pattern, &mut loss.gradients, cancel)?;
                drop(appearance_pre);
                drop(raw_rgb);
                // FT3 total including saved forward; debit loss peers only.
                let splat_backward_live =
                    Self::appearance_splat_backward_live_bytes(loss.retained_host_bytes)?;
                let scratch_peak = Self::appearance_splat_backward_scratch_peak(
                    forward.retained_host_bytes(),
                    spirula_render::tightened_backward_scratch_bound(&forward.bounds(), &forward)?,
                )?;
                let backward_host = self.admit_host_phase_budget(
                    "appearance_render_backward_staging",
                    splat_backward_live,
                    scratch_peak,
                    allow_loader_cache_reclaim,
                    &mut host_left,
                    cancel,
                )?;
                let grad = NativeRenderer::backward_cpu_with_raster_gradients(
                    &request,
                    &forward,
                    &loss.gradients,
                    NativeRenderOptions {
                        max_host_bytes: backward_host,
                        ..options
                    },
                    cancel,
                    |raster_rows| {
                        deficit_view_stat = self.deficit_view_stat(raster_rows, cancel)?;
                        Ok(())
                    },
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
                let model_grad_bytes = Self::model_grad_host_bytes(&grad);
                let score_live = forward
                    .retained_host_bytes()
                    .checked_add(loss.retained_host_bytes)
                    .and_then(|v| v.checked_add(radii_bytes))
                    .and_then(|v| v.checked_add(model_grad_bytes))
                    .ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "host_bytes",
                            "post-backward live payload overflow",
                        )
                    })?;
                // Densify score after splat VJP so its payloads are not simultaneous.
                let raster = self.reduce_step_raw_score(
                    &loss,
                    frame,
                    step_schedule.active_sh,
                    grad.model_identity(),
                    host_left.checked_sub(score_live).ok_or_else(|| {
                        err(
                            ErrorCode::AllocationFailed,
                            "host_bytes",
                            "no raw raster score staging budget",
                        )
                    })?,
                    cancel,
                    |map, mode, identity, options| {
                        NativeRenderer::raster_score_cpu(
                            &request, &forward, map, mode, identity, options, cancel,
                        )
                    },
                )?;
                let score_bytes = raster.as_ref().map_or(0, |(s, out)| {
                    s.as_ref()
                        .map_or(0, NativeRawRasterScore::retained_host_bytes)
                        + out.retained_host_bytes
                });
                // Forward ends before update; only surviving adjoints/scores remain.
                let raw_map_bytes =
                    loss.raw_score_map.as_ref().map_or(0, |m| m.capacity() * 4) as u64;
                let live = Self::appearance_update_live_bytes(
                    model_grad_bytes,
                    (radii.capacity() * 4) as u64,
                    score_bytes,
                    raw_map_bytes,
                )?;
                let pack_hint = Self::update_pack_staging_hint_bytes(&self.model)?;
                let update_host = self.admit_host_phase_budget(
                    "update_staging",
                    live,
                    pack_hint,
                    allow_loader_cache_reclaim,
                    &mut host_left,
                    cancel,
                )?;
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
            Some((score, frame_out)) => (score, Some(frame_out)),
            None => (None, None),
        };
        Ok(FrameAdjoints {
            grad,
            queued_colors,
            queued_projection,
            fusion,
            radii,
            device_radii,
            update_host,
            loss: loss_value,
            deferred_loss,
            pending_appearance,
            encoded_refinement_score,
            device_pair_count,
            growth,
            active_sh: step_schedule.active_sh,
            raw_score_map: raw_map,
            raw_score,
            raster_score: fused_raw_score.or(raster_score),
            raster_score_frame,
            deficit_view_stat,
        })
    }

    fn deficit_view_stat(
        &self,
        raster_rows: &[spirula_render::SourceGradient],
        cancel: &CancelToken,
    ) -> Result<Option<DeficitViewStat>, DomainError> {
        if self.deficit.is_none() {
            return Ok(None);
        }
        DeficitViewStat::from_raster_rows(
            self.lifecycle.optimizer().visits(),
            raster_rows
                .iter()
                .map(|row| (row.source_index as usize, row.opacity as f32)),
            cancel,
        )
        .map(Some)
    }

    #[allow(clippy::too_many_arguments)]
    fn reduce_step_raw_score(
        &self,
        loss: &crate::NativeDefaultLossOutput,
        frame: &LoadedRgbFrame,
        active_sh: i32,
        source_model: spirula_render::NativeModelIdentity,
        max_host_bytes: u64,
        cancel: &CancelToken,
        reduce: impl FnOnce(
            &[f32],
            spirula_render::DensifyAccumMode,
            spirula_render::ScoreMapIdentity,
            NativeRenderOptions,
        ) -> Result<spirula_render::RasterScoreOutput, DomainError>,
    ) -> Result<Option<StepRaster>, DomainError> {
        cancel.check()?;
        let Some(raw_map) = &loss.raw_score_map else {
            return Ok(None);
        };
        let processed = self.configured_refinement;
        if processed
            && (self.config.refine_every <= 0
                || !self.peek_next_training_schedule(cancel)?.refinement.ongoing)
        {
            return Ok(None);
        }
        let mode = native_raw_accum_mode(&self.config)?;
        let capacity = self.model.layout().capacity();
        let publication_bytes = (if processed { raw_map.len() } else { capacity })
            .checked_mul(4)
            .ok_or_else(|| {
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
            ..self.budgets.render_options()
        };
        let conditioned;
        let (map, identity) = if processed {
            conditioned = crate::native_owner_refinement::condition_map(
                raw_map,
                self.config.densify_loss_map_clip_quantile,
                self.config.densify_loss_map_normalize,
                self.config.densify_loss_map_power,
                cancel,
            )?;
            (
                conditioned.as_slice(),
                spirula_render::ScoreMapIdentity::DiagnosticProcessed {
                    label: "configured-refinement".into(),
                },
            )
        } else {
            (
                raw_map.as_slice(),
                spirula_render::ScoreMapIdentity::PublishedRaw,
            )
        };
        let out = reduce(map, mode, identity, options)?;
        if processed {
            return Ok(Some((None, out)));
        }
        let scores = checked_raw_scores(
            &out,
            self.model.layout().count(),
            capacity,
            publication_bytes,
            cancel,
        )?;
        let published = self.prepare_raw_raster_publication(
            scores,
            mode,
            source_model,
            frame.frame_index,
            active_sh,
            cancel,
        )?;
        Ok(Some((Some(published), out)))
    }

    fn prepare_raw_raster_publication(
        &self,
        scores: Vec<f32>,
        mode: spirula_render::DensifyAccumMode,
        source_model: spirula_render::NativeModelIdentity,
        frame_index: usize,
        active_sh: i32,
        cancel: &CancelToken,
    ) -> Result<NativeRawRasterScore, DomainError> {
        cancel.check()?;
        let mut frame_indices = Vec::new();
        frame_indices.try_reserve_exact(1).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "frame_indices",
                "raw raster frame ID reserve failed",
            )
        })?;
        frame_indices.push(frame_index);
        Ok(NativeRawRasterScore {
            scores,
            mode,
            source_model,
            source_logical_step: self.lifecycle.logical_step(),
            frame_index,
            frame_indices,
            map_source_frame: Some(frame_index),
            active_sh,
        })
    }
}

type StepRaster = (
    Option<NativeRawRasterScore>,
    spirula_render::RasterScoreOutput,
);

#[allow(clippy::too_many_arguments)]
fn run_owner_update(
    model: &mut ReferenceSplatModel,
    lifecycle: &mut NativeFp32StepLifecycle,
    ctx: Option<&mut GpuContext>,
    bias: Option<&NativeDeviceBias>,
    stage: &mut FrameAdjoints,
    update: crate::NativeFp32UpdateConfig,
    budget: NativeUpdateBudget,
    cancel: &CancelToken,
    quant: Option<&mut Level1QuantStorage>,
) -> Result<crate::NativeUpdateBounds, DomainError> {
    match (ctx, quant) {
        (Some(ctx), Some(storage)) => lifecycle.update_gpu_level1(
            ctx,
            model,
            &mut stage.grad,
            &stage.radii,
            update,
            budget,
            cancel,
            storage,
        ),
        (None, Some(storage)) => lifecycle.update_cpu_level1(
            model,
            &mut stage.grad,
            &stage.radii,
            update,
            budget,
            cancel,
            bias,
            storage,
        ),
        (Some(ctx), None) => lifecycle.update_gpu(
            ctx,
            model,
            &mut stage.grad,
            &stage.radii,
            update,
            budget,
            cancel,
        ),
        (None, None) => lifecycle.update_cpu(
            model,
            &mut stage.grad,
            &stage.radii,
            update,
            budget,
            cancel,
            bias,
        ),
    }
}

struct FrameAdjoints {
    grad: spirula_render::NativeModelGradients,
    queued_colors: Option<Vec<spirula_render::EncodedViewColorChunk>>,
    queued_projection: Option<spirula_render::EncodedProjectionGradients>,
    fusion: crate::gpu_native_update::Fusion,
    radii: Vec<f32>,
    device_radii: Option<spirula_render::EncodedProjectionRadii>,
    update_host: u64,
    loss: f64,
    deferred_loss: Option<crate::gpu_pixel_adjoint::DeferredPixelLoss>,
    pending_appearance: Option<crate::gpu_appearance_forward::PendingAppearance>,
    encoded_refinement_score: Option<spirula_render::EncodedRasterScore>,
    device_pair_count: Option<u32>,
    growth: Option<RefinementDraws>,
    active_sh: i32,
    raw_score_map: Option<Vec<f32>>,
    raw_score: crate::ResolvedRawScoreMap,
    raster_score: Option<NativeRawRasterScore>,
    /// DeviceF32 frame retained for split-batch planar Max/Sum/Avg fold only.
    raster_score_frame: Option<spirula_render::RasterScoreOutput>,
    deficit_view_stat: Option<DeficitViewStat>,
}

struct StepOutputs {
    loss: f64,
    active_sh: i32,
    raw_score_map: Option<Vec<f32>>,
    raw_score: crate::ResolvedRawScoreMap,
    raster_score: Option<NativeRawRasterScore>,
    refinement: crate::NativeRefinementReport,
    deficit_view_stat: Option<DeficitViewStat>,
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
    if count > capacity {
        return Err(err(
            ErrorCode::InvalidArgument,
            "raster_score",
            "active scores exceed publication capacity",
        ));
    }
    let mut scores = raw_score_storage(capacity, max_host_bytes)?;
    for (index, (score, row)) in scores.iter_mut().zip(&out.scores).enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        *score = row.accum_weight as f32;
        if !score.is_finite() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "raster_score",
                "raw raster score cannot be represented as finite f32",
            ));
        }
    }
    cancel.check()?;
    Ok(scores)
}

fn raw_score_storage(capacity: usize, max_host_bytes: u64) -> Result<Vec<f32>, DomainError> {
    if capacity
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
    scores.resize(capacity, 0.0);
    Ok(scores)
}

fn admit_fixed_view_config(config: &TrainConfig) -> Result<(), DomainError> {
    let spaces = spirula_core::TrainingColorSpaces::resolve(config)?;
    let rgb = spirula_core::WorkingColorSpace {
        gamut: spirula_core::ColorGamut::Rec709,
        linear: false,
        transfer: spirula_core::ColorTransfer::Srgb,
    };
    if spaces.splat != rgb
        || config.image_color_gamut.is_empty()
        || config.image_color_gamut == "none"
        || config.image_color_is_linear.is_none()
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "eval_color",
            "fixed-view evaluation requires explicit source image colors and nonlinear Rec.709 sRGB splats",
        ));
    }
    crate::formal_native_admission::admit_formal_background(config)?;
    if config.warp_to_pinhole
        || config.warp_spherical_to_pinhole
        || config.deblur_training_images
        || config.exif_orientation != "none"
        || !matches!(config.train_resolution_divisor, 0.0 | 1.0)
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "eval_pipeline",
            "hold-out eval rejects warp/rescale/EXIF/deblur",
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
    target_rgb: NativeRgb8Target,
    pattern: Option<NativeBackgroundPattern>,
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
        let rgb_prediction = pattern.map_or(pixel.rgb, |pattern| {
            blend_background_pattern(pixel, pattern, i).map(f64::from)
        });
        prediction.push(clamp_eval_prediction(rgb_prediction)?);
        target.push(target_rgb.decode(*rgb));
    }
    check()?;
    Ok(FixedViewPixels { prediction, target })
}

#[allow(clippy::too_many_arguments)]
fn run_owner_rgb_alpha_loss(
    ctx: Option<&mut GpuContext>,
    frame: &LoadedRgbFrame,
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    pixels: &[spirula_render::CompositePixel],
    weights: NativeDefaultLossWeights,
    alpha_weights: AlphaLossWeights,
    host_budget: u64,
    gpu_budget: u64,
    cancel: &CancelToken,
) -> Result<crate::NativeDefaultLossOutput, DomainError> {
    let (width, height) = (frame.width, frame.height);
    let alpha = alpha_weights.active().then_some(AlphaPyramidInput {
        pixels,
        weights: alpha_weights,
    });
    match ctx {
        Some(ctx) => native_default_loss_gpu_with_alpha(
            ctx,
            width,
            height,
            render,
            target,
            mask,
            weights,
            alpha,
            host_budget,
            gpu_budget,
            cancel,
        ),
        None => native_default_loss_cpu_with_alpha(
            width,
            height,
            render,
            target,
            mask,
            weights,
            alpha,
            host_budget,
            gpu_budget,
            cancel,
        ),
    }
}

fn normalize_training_mask(
    row: MaskRow,
    width: u32,
    height: u32,
    cancel: &CancelToken,
) -> Result<Option<Vec<bool>>, DomainError> {
    let count = usize::try_from(u64::from(width) * u64::from(height)).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "load_masks",
            "training mask dimensions exceed host capacity",
        )
    })?;
    let (pixels, broadcast) = match row {
        MaskRow::Disabled => return Ok(None),
        MaskRow::AllValid => (None, Some(true)),
        MaskRow::Binary {
            width: 1,
            height: 1,
            pixels,
        } if pixels.len() == 1 => (None, Some(pixels[0] != 0)),
        MaskRow::Binary {
            width: mask_width,
            height: mask_height,
            pixels,
        } if mask_width == width && mask_height == height && pixels.len() == count => {
            (Some(pixels), None)
        }
        MaskRow::Binary { .. } => {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "load_masks",
                "training mask shape differs from the loaded RGB frame",
            ));
        }
    };
    cancel.check()?;
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "load_masks",
            "cannot reserve training mask",
        )
    })?;
    if out.capacity() != count {
        return Err(err(
            ErrorCode::AllocationFailed,
            "load_masks",
            "training mask capacity exceeds the admitted bound",
        ));
    }
    if let Some(pixels) = pixels {
        for chunk in pixels.chunks(1024) {
            cancel.check()?;
            out.extend(chunk.iter().map(|&pixel| pixel != 0));
        }
    } else if let Some(keep) = broadcast {
        while out.len() < count {
            cancel.check()?;
            out.resize((count - out.len()).min(1024) + out.len(), keep);
        }
    }
    cancel.check()?;
    Ok(Some(out))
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
    AlphaLossWeights::validate_config(config)?;
    let overexposure = config.overexposure_reg;
    if !overexposure.is_finite() {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "overexposure_reg",
            "overexposure weight must be finite",
        ));
    }
    if overexposure != 0.0 && (config.quantization_level != 0 || crate::appearance_enabled(config))
    {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "overexposure_reg",
            "overexposure regularization requires FP32 without RGB PPISP or bilateral grid",
        ));
    }
    let luminance = config.loss_luminance_normalization;
    if !luminance.is_finite() || luminance > 1.0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "loss_luminance_normalization",
            "loss luminance normalization requires a finite factor at most one",
        ));
    }
    if luminance > 0.0 && config.progressive_resolution {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "loss_luminance_normalization",
            "loss luminance normalization requires fixed-resolution input",
        ));
    }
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
    // Narrow q1+B1+fused packed storage / FP16 image path; unsupported variants
    // still reject. Requested fused flag is never rewritten (FT6 reporting).
    crate::admit_level1_quant_training(config)?;
    // FT6: accept use_fused_proj_bwd_optim=true; bridge reports via
    // resolve_proj_bwd_optim_execution while owner runs explicit split.
    admit_native_progressive_splat_budget(config)?;
    if crate::appearance_enabled(config) {
        crate::admit_native_default_appearance_config(config)?;
    }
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
    divisor: u32,
) -> Result<PinholeCamera, DomainError> {
    let meta = dataset.frames.get(frame.frame_index).ok_or_else(|| {
        err(
            ErrorCode::InvalidArgument,
            "frame",
            "frame index is out of range",
        )
    })?;
    if meta.image_id != frame.image_id
        || (meta.width / divisor).max(1) != frame.width
        || (meta.height / divisor).max(1) != frame.height
    {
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
    let camera = camera_from_meta(meta)?;
    if divisor == 1 {
        return Ok(camera);
    }
    let horizontal = frame.width as f32 / meta.width as f32;
    let vertical = frame.height as f32 / meta.height as f32;
    let [fx, fy, cx, cy] = meta.intrins;
    PinholeCamera::try_new(
        frame.width,
        frame.height,
        f64::from(fx * horizontal),
        f64::from(fy * vertical),
        f64::from(cx * horizontal),
        f64::from(cy * vertical),
        camera.distortion(),
        camera.pose(),
    )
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

fn appearance_training_replay(
    app: &crate::NativeDefaultAppearance,
    raw_rgb: &[[f32; 3]],
    frame: &LoadedRgbFrame,
    mut pre: Vec<[f32; 3]>,
) -> Result<Vec<f32>, DomainError> {
    if !(app.ppisp_enabled() && app.rgb_grid_enabled()) {
        return Ok(Vec::new());
    }
    let slot = app.slot_for_frame_index(frame.frame_index)?;
    pre.copy_from_slice(raw_rgb);
    appearance_ppisp_in_place(app, slot, &mut pre);
    Ok(pre.into_flattened())
}

fn appearance_gpu_bridge_replay(
    app: &crate::NativeDefaultAppearance,
    raw_rgb: &[[f32; 3]],
    frame: &LoadedRgbFrame,
    mut pre: Vec<[f32; 3]>,
    storage: crate::NativeImageStorageKind,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    if !app.rgb_grid_enabled() {
        return Ok(Vec::new());
    }
    pre.copy_from_slice(raw_rgb);
    if app.ppisp_enabled() {
        appearance_ppisp_in_place(app, app.slot_for_frame_index(frame.frame_index)?, &mut pre);
    }
    crate::native_image16::project_render_rgb_in_place(
        storage,
        &mut pre,
        NativeImage16Budget {
            max_host_bytes: u64::MAX,
        },
        cancel,
    )?;
    Ok(pre.into_flattened())
}

fn appearance_ppisp_in_place(
    app: &crate::NativeDefaultAppearance,
    slot: usize,
    rgb: &mut [[f32; 3]],
) {
    let base = slot * 9;
    let params = app.ppisp_params[base..base + 9]
        .first_chunk::<9>()
        .expect("PPISP parameters");
    for pixel in rgb {
        *pixel = crate::fixed_appearance_vjp::apply_ppisp_no_crf_no_vig_pixel(*pixel, params);
    }
}

fn appearance_training_forward<'a>(
    appearance: Option<&crate::NativeDefaultAppearance>,
    raw_rgb: &'a mut Vec<[f32; 3]>,
    frame: &LoadedRgbFrame,
    cancel: &CancelToken,
) -> Result<Cow<'a, [[f32; 3]]>, DomainError> {
    cancel.check()?;
    let Some(app) = appearance else {
        return Ok(Cow::Borrowed(raw_rgb));
    };
    let mut pixels = std::mem::take(raw_rgb);
    if !app.ppisp_enabled() && !app.rgb_grid_enabled() {
        return Ok(Cow::Owned(pixels));
    }
    let slot = app.slot_for_frame_index(frame.frame_index)?;
    if app.ppisp_enabled() {
        appearance_ppisp_in_place(app, slot, &mut pixels);
    }
    if !app.rgb_grid_enabled() {
        return Ok(Cow::Owned(pixels));
    }
    let h = frame.height as usize;
    let w = frame.width as usize;
    let layout = app.layout();
    crate::fixed_appearance_vjp::rgb_bilagrid_ppisp_forward_in_place(
        &mut pixels,
        &app.grid,
        slot as i32,
        h,
        w,
        layout.ncam,
        layout.layers,
        layout.grid_h,
        layout.grid_w,
    );
    Ok(Cow::Owned(pixels))
}

fn appearance_training_backward(
    appearance: Option<&mut crate::NativeDefaultAppearance>,
    loss_gradients: &mut [spirula_render::PixelGradient],
    raw_rgb: &[[f32; 3]],
    pre_bilagrid: &[f32],
    frame: &LoadedRgbFrame,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    let Some(app) = appearance else {
        return Ok(());
    };
    let h = frame.height as usize;
    let w = frame.width as usize;
    if !app.ppisp_enabled() && !app.rgb_grid_enabled() {
        for gradient in loss_gradients {
            gradient.rgb = gradient.rgb.map(|value| f64::from(value as f32));
        }
        return Ok(());
    }
    let raw_flat = raw_rgb.as_flattened();
    let pre_bilagrid = if app.rgb_grid_enabled() && !app.ppisp_enabled() && pre_bilagrid.is_empty()
    {
        raw_flat
    } else {
        pre_bilagrid
    };
    let render_cotan = app.backward_training_pixel_gradients(
        loss_gradients,
        raw_flat,
        pre_bilagrid,
        frame.frame_index,
        h,
        w,
        cancel,
    )?;
    write_loss_gradients_rgb_in_place(loss_gradients, &render_cotan)
}

fn add_overexposure_gradient(
    rgb: &[[f32; 3]],
    gradients: &mut [spirula_render::PixelGradient],
    weight: f32,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    if weight == 0.0 {
        return Ok(());
    }
    if rgb.is_empty() || rgb.len() != gradients.len() {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "overexposure_reg",
            "overexposure input and RGB cotangent shapes differ",
        ));
    }
    let scale = (2.0 * f64::from(weight) / (3.0 * rgb.len() as f64)) as f32;
    if scale == 0.0 {
        return Ok(());
    }
    for (index, (pixel, gradient)) in rgb.iter().zip(gradients).enumerate() {
        if index.is_multiple_of(1024) {
            cancel.check()?;
        }
        for (&color, cotangent) in pixel.iter().zip(&mut gradient.rgb) {
            let updated = *cotangent as f32 + scale * (color.min(0.0) + (color - 1.0).max(0.0));
            if !updated.is_finite() {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "overexposure_reg",
                    "overexposure produced a nonfinite RGB cotangent",
                ));
            }
            *cotangent = f64::from(updated);
        }
    }
    cancel.check()
}

fn frame_render_expected_depth(
    image: &spirula_render::CompositeImage,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    cancel.check()?;
    let mut out = Vec::new();
    out.try_reserve_exact(image.pixels.len()).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "render_depth",
            "expected_depth reserve failed",
        )
    })?;
    for (i, pixel) in image.pixels.iter().enumerate() {
        if i.is_multiple_of(1024) {
            cancel.check()?;
        }
        let v = pixel.expected_depth as f32;
        if !v.is_finite() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "render_depth",
                "nonfinite rendered expected_depth",
            ));
        }
        out.push(v);
    }
    Ok(out)
}

struct OwnerDepthStepArtifacts {
    loss: f64,
    v_ref_depth: Vec<f32>,
    pre: Option<Vec<f32>>,
    scalar: f32,
    grid_enabled: bool,
}

#[allow(clippy::too_many_arguments)]
fn apply_owner_depth_supervision(
    depth: Option<&mut crate::NativeDepthGeometry>,
    image: &spirula_render::CompositeImage,
    frame: &LoadedRgbFrame,
    dataset: &spirula_io::colmap::ParsedDataset,
    supervision_active: bool,
    render_rgb: &[[f32; 3]],
    ref_rgb: &[[f32; 3]],
    saturation_threshold: f32,
    mask: Option<&[bool]>,
    gradients: &mut [spirula_render::PixelGradient],
    cancel: &CancelToken,
) -> Result<OwnerDepthStepArtifacts, DomainError> {
    cancel.check()?;
    let Some(depth) = depth else {
        return Ok(OwnerDepthStepArtifacts {
            loss: 0.0,
            v_ref_depth: Vec::new(),
            pre: None,
            scalar: 1.0,
            grid_enabled: false,
        });
    };
    let meta = dataset.frames.get(frame.frame_index).ok_or_else(|| {
        err(
            ErrorCode::IntegrityMismatch,
            "frame_index",
            "depth supervision frame missing from prepared dataset",
        )
    })?;
    let render_depth = frame_render_expected_depth(image, cancel)?;
    let corrected = depth.load_and_correct_gt_depth(
        frame.frame_index,
        frame.width,
        frame.height,
        meta.intrins[0],
        meta.intrins[1],
        meta.intrins[2],
        meta.intrins[3],
        cancel,
    )?;
    if corrected.post.len() != render_depth.len() {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "depth",
            "GT depth resolution must match render expected_depth",
        ));
    }
    // TrainerCore: step > supervision_warmup (zero-based logical step).
    let weight = if supervision_active {
        depth.depth_weight()
    } else {
        0.0
    };
    let out = depth.apply_masked_depth_loss(
        &render_depth,
        &corrected.post,
        weight,
        Some(render_rgb),
        Some(ref_rgb),
        saturation_threshold,
        mask,
        gradients,
    )?;
    let grid_enabled = depth.grid_enabled();
    Ok(OwnerDepthStepArtifacts {
        loss: out.loss,
        v_ref_depth: out.v_ref_depth,
        pre: if grid_enabled {
            Some(corrected.pre)
        } else {
            None
        },
        scalar: corrected.scalar,
        grid_enabled,
    })
}

fn finish_owner_depth_grid_vjp(
    depth: Option<&mut crate::NativeDepthGeometry>,
    artifacts: &OwnerDepthStepArtifacts,
    frame: &LoadedRgbFrame,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let Some(depth) = depth else {
        return Ok(());
    };
    if !artifacts.grid_enabled {
        return Ok(());
    }
    let Some(pre) = artifacts.pre.as_ref() else {
        return Ok(());
    };
    depth.backward_grid(
        &artifacts.v_ref_depth,
        pre,
        artifacts.scalar,
        frame.frame_index,
        frame.height as usize,
        frame.width as usize,
        cancel,
    )
}

struct OwnerNormalStepArtifacts {
    loss: f64,
    v_ref_normals: Vec<f32>,
    pre: Option<Vec<f32>>,
    grid_enabled: bool,
}

#[allow(clippy::too_many_arguments)]
fn apply_owner_normal_supervision(
    normal: Option<&mut crate::NativeNormalGeometry>,
    image: &spirula_render::CompositeImage,
    frame: &LoadedRgbFrame,
    dataset: &spirula_io::colmap::ParsedDataset,
    supervision_active: bool,
    render_rgb: &[[f32; 3]],
    ref_rgb: &[[f32; 3]],
    saturation_threshold: f32,
    mask: Option<&[bool]>,
    gradients: &mut [spirula_render::PixelGradient],
    cancel: &CancelToken,
) -> Result<OwnerNormalStepArtifacts, DomainError> {
    cancel.check()?;
    let Some(normal) = normal else {
        return Ok(OwnerNormalStepArtifacts {
            loss: 0.0,
            v_ref_normals: Vec::new(),
            pre: None,
            grid_enabled: false,
        });
    };
    let meta = dataset.frames.get(frame.frame_index).ok_or_else(|| {
        err(
            ErrorCode::IntegrityMismatch,
            "frame_index",
            "normal supervision frame missing from prepared dataset",
        )
    })?;
    let render_depth = frame_render_expected_depth(image, cancel)?;
    let corrected =
        normal.load_and_correct_gt_normals(frame.frame_index, frame.width, frame.height, cancel)?;
    if corrected.post.len() != render_depth.len() * 3 {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "normal",
            "GT normal resolution must match render expected_depth",
        ));
    }
    let weight = if supervision_active {
        normal.normal_weight()
    } else {
        0.0
    };
    let out = normal.apply_masked_normal_loss(
        &render_depth,
        &corrected.post,
        frame.height as usize,
        frame.width as usize,
        meta.intrins[0],
        meta.intrins[1],
        meta.intrins[2],
        meta.intrins[3],
        weight,
        Some(render_rgb),
        Some(ref_rgb),
        saturation_threshold,
        mask,
        gradients,
        cancel,
    )?;
    let grid_enabled = normal.grid_enabled();
    Ok(OwnerNormalStepArtifacts {
        loss: out.loss,
        v_ref_normals: out.v_ref_normals,
        pre: if grid_enabled {
            Some(corrected.pre)
        } else {
            None
        },
        grid_enabled,
    })
}

fn finish_owner_normal_grid_vjp(
    normal: Option<&mut crate::NativeNormalGeometry>,
    artifacts: &OwnerNormalStepArtifacts,
    frame: &LoadedRgbFrame,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let Some(normal) = normal else {
        return Ok(());
    };
    if !artifacts.grid_enabled {
        return Ok(());
    }
    let Some(pre) = artifacts.pre.as_ref() else {
        return Ok(());
    };
    normal.backward_grid(
        &artifacts.v_ref_normals,
        pre,
        frame.frame_index,
        frame.height as usize,
        frame.width as usize,
        cancel,
    )
}

fn write_loss_gradients_rgb_in_place(
    gradients: &mut [spirula_render::PixelGradient],
    flat: &[f32],
) -> Result<(), DomainError> {
    if flat.len() != gradients.len() * 3 {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "appearance_grad",
            "render cotangent length mismatch",
        ));
    }
    for (g, c) in gradients.iter_mut().zip(flat.as_chunks::<3>().0.iter()) {
        g.rgb = [c[0] as f64, c[1] as f64, c[2] as f64];
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum NativeRgb8Target {
    Display,
    Convert {
        linear: bool,
        transfer: ColorTransfer,
        to_rec709: Matrix3<f32>,
    },
}

impl NativeRgb8Target {
    pub(crate) fn new(space: WorkingColorSpace) -> Self {
        if !space.linear
            && space.gamut == ColorGamut::Rec709
            && space.transfer == ColorTransfer::Srgb
        {
            Self::Display
        } else {
            Self::Convert {
                linear: space.linear,
                transfer: space.transfer,
                to_rec709: space.gamut.to_rec709(),
            }
        }
    }

    pub(crate) fn device_header(self) -> [[u8; 4]; 16] {
        let mut words = [0u32; 16];
        if let Self::Convert {
            linear,
            transfer,
            to_rec709,
        } = self
        {
            words[0] = if linear { 2 } else { 1 };
            words[1] = match transfer {
                ColorTransfer::Srgb => 0,
                ColorTransfer::SrgbClamped => 1,
                ColorTransfer::Aces => 2,
                ColorTransfer::Filmic => 3,
                ColorTransfer::Uncharted2 => 4,
            };
            for row in 0..3 {
                for column in 0..3 {
                    words[4 + 4 * row + column] = to_rec709[(row, column)].to_bits();
                }
            }
        }
        words.map(u32::to_le_bytes)
    }

    pub(crate) fn decode(self, pixel: [u8; 3]) -> [f32; 3] {
        match self {
            Self::Display => pixel.map(|channel| f32::from(channel) / 255.0),
            conversion => conversion.apply(pixel.map(|channel| f32::from(channel) * (1.0 / 255.0))),
        }
    }

    fn apply(self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Display => rgb,
            Self::Convert {
                linear,
                transfer,
                to_rec709,
            } => {
                let working = Vector3::from(rgb);
                let working = if linear {
                    working
                } else {
                    working.map(spirula_core::srgb_to_linear)
                };
                let rec709 = to_rec709 * working;
                [rec709[0], rec709[1], rec709[2]].map(|value| transfer.encode(value))
            }
        }
    }
}

fn rgb8_to_f32(
    rgb: &[u8],
    target_rgb: NativeRgb8Target,
    cancel: &CancelToken,
) -> Result<Vec<[f32; 3]>, DomainError> {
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
        out.push(target_rgb.decode(*p));
    }
    cancel.check()?;
    Ok(out)
}

fn frame_render_rgb(
    image: &spirula_render::CompositeImage,
    pattern: Option<NativeBackgroundPattern>,
    mut rgb: Vec<[f32; 3]>,
    cancel: &CancelToken,
) -> Result<Vec<[f32; 3]>, DomainError> {
    cancel.check()?;
    if rgb.capacity() != image.pixels.len() {
        rgb = fallible_rgb_vec(image.pixels.len())?;
    }
    rgb.clear();
    for (i, pixel) in image.pixels.iter().enumerate() {
        if i.is_multiple_of(1024) {
            cancel.check()?;
        }
        let value = match pattern {
            Some(pattern) => blend_background_pattern(pixel, pattern, i),
            None => pixel.rgb.map(|value| value as f32),
        };
        rgb.push(value);
    }
    cancel.check()?;
    Ok(rgb)
}

fn blend_background_pattern(
    pixel: &spirula_render::CompositePixel,
    pattern: NativeBackgroundPattern,
    index: usize,
) -> [f32; 3] {
    let color = pattern.rgb_at(index);
    let transmittance = pixel.transmittance as f32;
    std::array::from_fn(|channel| pixel.rgb[channel] as f32 + transmittance * color[channel])
}

fn apply_background_pattern_vjp(
    pattern: Option<NativeBackgroundPattern>,
    gradients: &mut [spirula_render::PixelGradient],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    apply_appearance_background_vjp(
        pattern.map_or(AppearanceBackground::Clear, AppearanceBackground::Pattern),
        gradients,
        cancel,
    )
}

fn blend_appearance_background(
    image: &spirula_render::CompositeImage,
    rgb: &mut [[f32; 3]],
    background: AppearanceBackground,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    if matches!(background, AppearanceBackground::Clear) {
        return Ok(());
    }
    for (index, (pixel, source)) in rgb.iter_mut().zip(&image.pixels).enumerate() {
        if index.is_multiple_of(1024) {
            cancel.check()?;
        }
        let color = background.rgb_at(index);
        let transmittance = source.transmittance as f32;
        for (lane, bg) in pixel.iter_mut().zip(color) {
            *lane += transmittance * bg;
        }
    }
    cancel.check()
}

fn apply_appearance_background_vjp(
    background: AppearanceBackground,
    gradients: &mut [spirula_render::PixelGradient],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    if matches!(background, AppearanceBackground::Clear) {
        return Ok(());
    }
    for (index, gradient) in gradients.iter_mut().enumerate() {
        if index.is_multiple_of(1024) {
            cancel.check()?;
        }
        let bg = background.rgb_at(index);
        let grad = gradient.rgb.map(|value| value as f32);
        let alpha = gradient.alpha as f32 - (grad[0] * bg[0] + grad[1] * bg[1] + grad[2] * bg[2]);
        if !alpha.is_finite() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "background_mode",
                "background produced a nonfinite alpha cotangent",
            ));
        }
        gradient.alpha = f64::from(alpha);
    }
    cancel.check()
}

fn sampled_frame_luminance(
    width: u32,
    rgb: &[u8],
    target_rgb: NativeRgb8Target,
) -> Result<f32, DomainError> {
    let (pixels, trailing) = rgb.as_chunks::<3>();
    if width == 0 || pixels.is_empty() || !trailing.is_empty() {
        return Err(err(
            ErrorCode::InvalidArgument,
            "image_luminance",
            "luminance sampling requires a nonempty RGB8 image",
        ));
    }
    let row_width = width as usize;
    let mut stride = (pixels.len() / 256).max(1);
    loop {
        let mut divisor = row_width;
        let mut remainder = stride % divisor;
        while remainder != 0 {
            (divisor, remainder) = (remainder, divisor % remainder);
        }
        if divisor == 1 {
            break;
        }
        stride += 1;
    }
    let mut sum = 0.0_f64;
    let mut samples = 0_usize;
    for pixel in pixels.iter().step_by(stride) {
        let [red, green, blue] = target_rgb
            .apply(pixel.map(|channel| f32::from(channel) * (1.0 / 255.0)))
            .map(f64::from);
        sum += 0.2126 * red + 0.7152 * green + 0.0722 * blue;
        samples += 1;
    }
    Ok((sum / samples as f64) as f32)
}

fn normalize_frame_loss_luminance(
    mut weights: NativeDefaultLossWeights,
    factor: f32,
    mean: f32,
) -> NativeDefaultLossWeights {
    let scale = 1.0 - factor * (1.0 - 0.5 / mean.max(1.0 / 255.0));
    weights.rgb.rgb_l1 *= scale;
    weights.rgb.rgb_l2 *= scale;
    weights.rgb.y_l1 *= scale;
    weights.rgb.y_l2 *= scale;
    weights.rgb.u_l2 *= scale;
    weights.rgb.v_l2 *= scale;
    weights.ssim_lambda *= scale;
    weights.raw_score.map_weight =
        crate::effective_ssim_map_weight(weights.raw_score.densify_mode, weights.ssim_lambda);
    weights
}

/// Render→loss storage seam. `quantization_level=1` resolves to packed FP16
/// when appearance allows; q0 stays FP32. Projection peak is caller-accounted.
fn prepare_owner_render_rgb_for_loss(
    config: &TrainConfig,
    rgb: &mut Vec<[f32; 3]>,
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let storage = resolve_native_image_storage_from_config(
        config.quantization_level,
        config.color_shift_reg_weight,
    )?;
    crate::native_image16::project_render_rgb_in_place(
        storage,
        rgb,
        NativeImage16Budget { max_host_bytes },
        cancel,
    )
}

fn device_remainder(context: &GpuContext, budget: u64) -> Result<u64, DomainError> {
    budget
        .checked_sub(context.resource_accounting().active_bytes())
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
mod c06_replay_tests;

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

    #[test]
    fn explicit_owner_budget_expands_native_tile_capacity_and_visit_limits() {
        let default = NativeModelOwnerBudgets::default();
        assert_eq!(
            default.render_options().forward.composite.max_pairs,
            1_000_000
        );
        let asymmetric = NativeModelOwnerBudgets {
            max_host_bytes: 4 << 30,
            ..default
        };
        assert_eq!(
            asymmetric.render_options().forward.composite.max_pairs,
            1_000_000
        );
        let expanded = NativeModelOwnerBudgets {
            max_host_bytes: 4 << 30,
            max_gpu_bytes: 4 << 30,
        }
        .render_options();
        let composite = expanded.forward.composite;
        assert_eq!(composite.max_pairs, 8_000_000);
        assert_eq!(composite.tile.max_pairs, composite.max_pairs);
        assert_eq!(composite.sort.max_pairs, composite.max_pairs);
        let visits = composite.max_pairs * u64::from(composite.tile.tile_size).pow(2);
        assert_eq!(composite.sort.max_raster_tests, visits);
        assert_eq!(expanded.backward.max_candidate_visits, visits);
    }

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

    fn test_rgb_image(raw: &[[f32; 3]], width: u32, height: u32) -> spirula_render::CompositeImage {
        spirula_render::CompositeImage {
            contract_version: spirula_render::COMPOSITE_CONTRACT_VERSION,
            width,
            height,
            alpha_cutoff: 0.0,
            effective_alpha_cutoff: 0.0,
            early_out_transmittance: 0.0,
            effective_early_out: 0.0,
            background: spirula_render::BackgroundPolicy::Clear,
            pixels: raw
                .iter()
                .map(|rgb| spirula_render::CompositePixel {
                    rgb: rgb.map(f64::from),
                    ..Default::default()
                })
                .collect(),
        }
    }

    #[test]
    fn owner_c02_gpu_background_uses_unblended_half_and_replays_adjoint() {
        use crate::gpu_appearance_forward::{TestAppearanceFault, try_appearance_bridge};
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let dataset = dataset();
        let frame_index = dataset.split.train[0];
        let frame = LoadedRgbFrame {
            frame_index,
            image_id: dataset.frames[frame_index].image_id,
            width: 1,
            height: 1,
            path: Default::default(),
            rgb: Vec::new(),
        };
        let config = TrainConfig {
            quantization_level: 1,
            use_fused_proj_bwd_optim: true,
            use_ppisp: true,
            use_bilateral_grid: true,
            depth_supervision_weight: 0.0,
            normal_supervision_weight: 0.0,
            ..owner_config()
        };
        let mut app = crate::NativeDefaultAppearance::try_new(&config, &dataset, &cancel).unwrap();
        let mut reference =
            crate::NativeDefaultAppearance::try_new(&config, &dataset, &cancel).unwrap();
        let mut image = test_rgb_image(&[[0.5002; 3]], 1, 1);
        image.pixels[0].transmittance = 0.5;
        let background = AppearanceBackground::Constant([0.0004; 3]);
        let storage = crate::NativeImageStorageKind::Fp16Packed;
        let run = |ctx: &mut GpuContext, image| {
            try_appearance_bridge(
                ctx,
                AppearanceBridge {
                    appearance: &app,
                    image,
                    background,
                    frame_index,
                    extent: (1, 1),
                    storage,
                    host_budget: 64 << 20,
                    gpu_budget: 64 << 20,
                    fault: None,
                },
                &cancel,
            )
        };
        ctx.start_stage_timing().unwrap();
        assert_eq!(run(&mut ctx, &image).unwrap().unwrap(), [[0.5; 3]]);
        assert_eq!(
            ctx.finish_stage_timing().unwrap().stages["appearance_forward"].calls,
            2
        );
        let mut blended = frame_render_rgb(&image, None, Vec::new(), &cancel).unwrap();
        crate::native_image16::project_render_rgb_in_place(
            storage,
            &mut blended,
            NativeImage16Budget::default(),
            &cancel,
        )
        .unwrap();
        blend_appearance_background(&image, &mut blended, background, &cancel).unwrap();
        assert_eq!(blended, [[0.5002; 3]]);
        let pre =
            appearance_gpu_bridge_replay(&app, &blended, &frame, vec![[0.0; 3]], storage, &cancel)
                .unwrap();
        assert_eq!(pre, [0.5; 3]);
        let invalid = test_rgb_image(&[[65505.0, f32::NAN, 0.0]], 1, 1);
        let error = run(&mut ctx, &invalid).unwrap_err();
        assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
        assert!(error.message().contains("render[0].0"));
        assert!(error.message().contains("0x477fe100"));
        let upstream = [0.1f32, -0.05, 0.025];
        let mut gradients = [spirula_render::PixelGradient {
            rgb: upstream.map(f64::from),
            ..spirula_render::PixelGradient::ZERO
        }];
        appearance_training_backward(
            Some(&mut app),
            &mut gradients,
            &blended,
            &pre,
            &frame,
            &cancel,
        )
        .unwrap();
        apply_appearance_background_vjp(background, &mut gradients, &cancel).unwrap();
        let expected = reference
            .backward_training_rgb(
                &upstream,
                &[0.5002; 3],
                &[0.5; 3],
                frame_index,
                1,
                1,
                &cancel,
            )
            .unwrap();
        assert_eq!(
            gradients[0].rgb,
            expected
                .as_slice()
                .first_chunk::<3>()
                .unwrap()
                .map(f64::from)
        );
        let expected_alpha = -expected.iter().map(|value| value * 0.0004).sum::<f32>();
        assert_eq!(gradients[0].alpha, f64::from(expected_alpha));
        assert_eq!(app.staged_rgb_gradients(), reference.staged_rgb_gradients());
        app.prepare_optim_step(&cancel).unwrap();
        reference.prepare_optim_step(&cancel).unwrap();
        app.publish_optim_step();
        reference.publish_optim_step();
        assert_eq!(app.ppisp_params, reference.ppisp_params);
        assert_eq!(app.grid, reference.grid);
        assert_eq!(app.ppisp_accum, reference.ppisp_accum);
        assert_eq!(app.grid_accum, reference.grid_accum);

        let prepared = PreparedDataset::prepare(dataset, &cancel).unwrap();
        let capability = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let mut owner = NativeModelOwnerStep::try_new(
            plan_for(&prepared, config.clone(), capability),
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
        owner.background = crate::formal_native_admission::NativeTrainingBackground::Constant(
            spirula_render::BackgroundPolicy::Constant([0.2; 3]),
        );
        owner.next_appearance_fault = Some(TestAppearanceFault::Observe);
        ctx.start_stage_timing().unwrap();
        assert_eq!(
            owner
                .execute_gpu(&mut ctx, &cancel)
                .unwrap()
                .committed_trace_steps,
            1
        );
        assert_eq!(
            ctx.finish_stage_timing().unwrap().stages["appearance_forward"].calls,
            2
        );
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }

    #[test]
    fn owner_c02_gpu_faults_preserve_publication_and_reclaim_resources() {
        appearance_faults_preserve_publication_and_reclaim_resources(None);
    }

    #[test]
    fn owner_c03_replay_faults_preserve_publication_and_reclaim_resources() {
        appearance_faults_preserve_publication_and_reclaim_resources(Some(
            AppearanceVjpPolicy::Replay,
        ));
    }

    #[test]
    fn owner_c03_save_faults_preserve_publication_and_reclaim_resources() {
        appearance_faults_preserve_publication_and_reclaim_resources(Some(
            AppearanceVjpPolicy::Save,
        ));
    }

    #[test]
    fn owner_c04_q1_device_chain_consumes_device_loss_gradients() {
        assert_q1_device_chain(false);
    }

    #[test]
    fn owner_c06_batches_q1_and_keeps_failed_candidates_private() {
        assert_q1_device_chain(true);
    }

    #[test]
    fn owner_c14_rollback_after_device_update_and_reenter() {
        use crate::gpu_appearance_forward::TestAppearanceFault;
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
        let (prepared, config) = q1_fixture(&cancel);
        let capability = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let mut owner = NativeModelOwnerStep::try_new(
            plan_for(&prepared, config.clone(), capability),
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
        owner.enable_deferred_optimizer_publication();
        owner.enable_batched_device_steps();
        let mut resident = None;
        for _ in 0..2 {
            owner
                .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
                .unwrap();
        }
        let snapshot = |s: &Option<ResidentState>, ctx: &mut GpuContext| {
            s.as_ref()
                .unwrap()
                .appearance
                .as_ref()
                .unwrap()
                .snapshot(ctx, &cancel)
                .unwrap()
        };
        let prior = snapshot(&resident, &mut ctx);
        let frozen = resident.as_ref().unwrap().test_device_state(&mut ctx);
        let sampler = owner.sampler.clone();
        let draws = owner.native_sampler.rng_draws();
        let lifecycle = owner.lifecycle.owner_fingerprint();
        let retained = ctx.resource_accounting().current_bytes;
        for (fault, code) in [
            (TestAppearanceFault::Budget, ErrorCode::AllocationFailed),
            (TestAppearanceFault::Submit, ErrorCode::SubmitFailed),
            (TestAppearanceFault::Timeout, ErrorCode::SubmitFailed),
            (TestAppearanceFault::Map, ErrorCode::SubmitFailed),
            (
                TestAppearanceFault::InvalidPublication,
                ErrorCode::IntegrityMismatch,
            ),
            (
                TestAppearanceFault::InvalidGradient,
                ErrorCode::ValueOutOfRange,
            ),
            (TestAppearanceFault::CancelCandidate, ErrorCode::Canceled),
            (TestAppearanceFault::Cancel, ErrorCode::Canceled),
        ] {
            owner.next_appearance_vjp = Some((AppearanceVjpPolicy::Save, fault));
            let err = owner
                .execute_resident_gpu(&mut resident, &mut ctx, &CancelToken::new())
                .unwrap_err();
            assert_eq!(err.code(), code);
            assert_eq!(owner.committed_trace_steps(), 2);
            assert_eq!(owner.sampler, sampler);
            assert_eq!(owner.native_sampler.rng_draws(), draws);
            assert_eq!(owner.lifecycle.owner_fingerprint(), lifecycle);
            assert_eq!(ctx.retained_submission_count(), 0);
            assert_eq!(ctx.resource_accounting().current_bytes, retained);
            assert_eq!(snapshot(&resident, &mut ctx), prior);
            assert_eq!(
                resident.as_ref().unwrap().test_device_state(&mut ctx),
                frozen
            );
        }
        owner
            .materialize_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        let app = owner.appearance().unwrap();
        let packed: Vec<_> = [
            &app.ppisp_params,
            &app.grid,
            &app.ppisp_accum,
            &app.grid_accum,
        ]
        .into_iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        assert_eq!(prior, packed);
        for _ in 0..2 {
            owner
                .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
                .unwrap();
        }
        assert_ne!(snapshot(&resident, &mut ctx), prior);
        owner
            .materialize_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        assert_eq!(owner.committed_trace_steps(), 4);
    }

    fn q1_fixture(cancel: &CancelToken) -> (PreparedDataset, TrainConfig) {
        let mut parsed = dataset();
        for point in &mut parsed.points.points {
            point.xyz[2] += 2.0;
        }
        let prepared = PreparedDataset::prepare(parsed, cancel).unwrap();
        let config = TrainConfig {
            quantization_level: 1,
            use_fused_proj_bwd_optim: true,
            use_ppisp: true,
            use_bilateral_grid: true,
            use_bilateral_grid_for_geometry: false,
            load_depths: false,
            load_normals: false,
            depth_supervision_weight: 0.0,
            normal_supervision_weight: 0.0,
            refine_every: 100,
            noise_lr: 0.0,
            noise_lr_final: 0.0,
            ..owner_config()
        };
        (prepared, config)
    }

    fn replay_q1_owner(
        reference: &mut NativeModelOwnerStep,
        device: &NativeModelOwnerStep,
        packed: &[u8],
        cancel: &CancelToken,
    ) {
        reference.model = device.model.stage_refinement(cancel).unwrap();
        reference.lifecycle = device.lifecycle.stage_refinement(cancel).unwrap();
        (reference.native_sampler, reference.sampler, reference.trace) =
            device.sampler_snapshot(u64::MAX, cancel).unwrap().restore();
        reference.quant_storage = Some(
            Level1QuantStorage::from_device_packed(
                device.quant_storage.as_ref().unwrap().layout(),
                packed,
                cancel,
            )
            .unwrap(),
        );
        reference
            .refinement_score
            .clone_from(&device.refinement_score);
        assert!(device.published_raster_score.is_none());
        reference
            .published_raw_score_map
            .clone_from(&device.published_raw_score_map);
        reference.published_raw_score = device.published_raw_score;
        let source = device.appearance.as_ref().unwrap();
        let destination = reference.appearance.as_mut().unwrap();
        destination.ppisp_params.clone_from(&source.ppisp_params);
        destination.ppisp_accum.clone_from(&source.ppisp_accum);
        destination.grid.clone_from(&source.grid);
        destination.grid_accum.clone_from(&source.grid_accum);
    }

    #[test]
    fn owner_c10_fusion_matches_split() {
        use crate::gpu_appearance_forward::TestAppearanceFault;
        use crate::gpu_native_update::Fusion;
        let request = CapabilityRequest::diagnose_default();
        let mut ctx = match GpuContext::open(&request) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let (prepared, mut config) = q1_fixture(&cancel);
        // Exercise positive fusion with no pending old-slot score reader.
        config.refine_every = 0;
        for (name, policy) in [
            ("Save", AppearanceVjpPolicy::Save),
            ("Replay", AppearanceVjpPolicy::Replay),
        ] {
            let capability = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
            let make_owner = || {
                let mut owner = NativeModelOwnerStep::try_new(
                    plan_for(&prepared, config.clone(), capability.clone()),
                    config.clone(),
                    prepared.clone(),
                    BoundedLoaderConfig {
                        seed: 42,
                        ..Default::default()
                    },
                    Default::default(),
                    &cancel,
                )
                .unwrap();
                owner.enable_configured_refinement().unwrap();
                owner.enable_deferred_optimizer_publication();
                owner.q1_chain_override = Some(false);
                owner
            };
            let mut device = make_owner();
            device.enable_batched_device_steps();
            let mut device_resident = None;
            device.next_appearance_vjp = Some((policy, TestAppearanceFault::Observe));
            device
                .execute_resident_gpu(&mut device_resident, &mut ctx, &cancel)
                .unwrap();
            let frozen = device_resident
                .as_ref()
                .unwrap()
                .test_device_state(&mut ctx);
            let mut split = None;
            for mode in [Fusion::Split, Fusion::Color, Fusion::Geometry, Fusion::Both] {
                let mut reference = make_owner();
                reference.enable_batched_device_steps();
                reference.q1_chain_override = Some(true);
                reference.fusion_override = Some(mode);
                replay_q1_owner(&mut reference, &device, &frozen.1, &cancel);
                let mut reference_resident =
                    Some(device_resident.as_ref().unwrap().test_replay_slot());
                if mode == Fusion::Both {
                    let sampler = reference.sampler.clone();
                    let life = reference.lifecycle.owner_fingerprint();
                    ctx.start_stage_timing().unwrap();
                    reference.next_appearance_vjp = Some((policy, TestAppearanceFault::Submit));
                    let failure = reference
                        .execute_resident_gpu(&mut reference_resident, &mut ctx, &cancel)
                        .unwrap_err();
                    assert_eq!(failure.code(), ErrorCode::SubmitFailed);
                    ctx.finish_stage_timing().unwrap();
                    assert_eq!(reference.sampler, sampler);
                    assert_eq!(reference.lifecycle.owner_fingerprint(), life);
                    assert_eq!(
                        reference_resident
                            .as_ref()
                            .unwrap()
                            .test_device_state(&mut ctx),
                        frozen
                    );
                }
                reference.next_appearance_vjp = Some((policy, TestAppearanceFault::Observe));
                ctx.start_stage_timing().unwrap();
                let result = reference
                    .execute_resident_gpu(&mut reference_resident, &mut ctx, &cancel)
                    .unwrap();
                let timing = ctx.finish_stage_timing().unwrap();
                eprintln!("{name} {mode:?}: {:?}", timing.stages.keys());
                assert_eq!(
                    timing.stages.contains_key("projection_adam"),
                    mode.geometry()
                );
                assert_eq!(
                    timing
                        .stages
                        .contains_key("projection_backward_device_raster"),
                    !mode.geometry()
                );
                assert_eq!(timing.stages.contains_key("color_adam_pack"), mode.color());
                let (rows, packed) = reference_resident
                    .as_ref()
                    .unwrap()
                    .test_device_state(&mut ctx);
                assert_eq!(
                    device_resident
                        .as_ref()
                        .unwrap()
                        .test_device_state(&mut ctx),
                    frozen
                );
                let expected =
                    split.get_or_insert_with(|| (rows.clone(), packed.clone(), result.loss_value));
                assert_eq!(result.loss_value, expected.2);
                assert_eq!(
                    (rows.len(), packed.len()),
                    (expected.0.len(), expected.1.len())
                );
                let mut max_error = 0.0_f32;
                for (i, (a, b)) in rows
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(expected.0.as_chunks::<4>().0)
                    .enumerate()
                {
                    if i < 48 * reference.model.layout().count() && matches!(i % 48, 45 | 46) {
                        assert_eq!(a, b);
                    }
                    let diff = (f32::from_le_bytes(*a) - f32::from_le_bytes(*b)).abs();
                    assert!(a == b || diff <= 2e-5, "{mode:?} word {i} error={diff}");
                    max_error = max_error.max(diff);
                }
                eprintln!(
                    "{name} {mode:?} max row error={max_error:e} Q1 differing bytes={}",
                    packed
                        .iter()
                        .zip(&expected.1)
                        .filter(|(a, b)| a != b)
                        .count()
                );
            }
        }
    }

    fn assert_q1_device_chain(batched: bool) {
        use crate::gpu_appearance_forward::TestAppearanceFault;
        let request = CapabilityRequest::diagnose_default();
        let mut ctx = match GpuContext::open(&request) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let (prepared, config) = q1_fixture(&cancel);
        for (name, policy) in [
            ("Save", AppearanceVjpPolicy::Save),
            ("Replay", AppearanceVjpPolicy::Replay),
        ] {
            let capability = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
            let make_owner = || {
                let mut owner = NativeModelOwnerStep::try_new(
                    plan_for(&prepared, config.clone(), capability.clone()),
                    config.clone(),
                    prepared.clone(),
                    BoundedLoaderConfig {
                        seed: 42,
                        ..Default::default()
                    },
                    Default::default(),
                    &cancel,
                )
                .unwrap();
                owner.enable_configured_refinement().unwrap();
                owner.enable_deferred_optimizer_publication();
                owner.q1_chain_override = Some(false);
                owner
            };
            let mut device = make_owner();
            if batched {
                device.enable_batched_device_steps();
            }
            let mut device_resident = None;
            device.next_appearance_vjp = Some((policy, TestAppearanceFault::Observe));
            device
                .execute_resident_gpu(&mut device_resident, &mut ctx, &cancel)
                .unwrap();
            let frozen = device_resident
                .as_ref()
                .unwrap()
                .test_device_state(&mut ctx);
            let mut reference = make_owner();
            replay_q1_owner(&mut reference, &device, &frozen.1, &cancel);
            let mut reference_resident = Some(device_resident.as_ref().unwrap().test_replay_slot());
            let run = |ctx: &mut GpuContext,
                       owner: &mut NativeModelOwnerStep,
                       resident: &mut Option<ResidentState>,
                       enabled| {
                assert_eq!(resident.as_ref().unwrap().test_device_state(ctx), frozen);
                owner.q1_chain_override = Some(enabled);
                if enabled {
                    let prior = resident.as_ref().unwrap().test_device_state(ctx);
                    let retained = ctx.resource_accounting().current_bytes;
                    let sampler = owner.sampler.clone();
                    let rng = owner.native_sampler.rng_draws();
                    let budget = ctx.resource_accounting().budget_limit;
                    let lifecycle = owner.lifecycle.owner_fingerprint();
                    let appearance = owner.appearance().unwrap();
                    let ppisp = appearance.ppisp_params.clone();
                    let grid = appearance.grid.clone();
                    let ppisp_accum = appearance.ppisp_accum.clone();
                    let grid_accum = appearance.grid_accum.clone();
                    let slots = resident.as_ref().unwrap().test_published_slots();
                    let model = format!("{:?}", owner.model());
                    let mut faults = vec![
                        (TestAppearanceFault::Budget, ErrorCode::AllocationFailed),
                        (TestAppearanceFault::Cancel, ErrorCode::Canceled),
                        (TestAppearanceFault::Submit, ErrorCode::SubmitFailed),
                        (TestAppearanceFault::Timeout, ErrorCode::SubmitFailed),
                        (TestAppearanceFault::Map, ErrorCode::SubmitFailed),
                        (TestAppearanceFault::Pending, ErrorCode::InvalidState),
                    ];
                    if batched {
                        faults.push((
                            TestAppearanceFault::InvalidPublication,
                            ErrorCode::IntegrityMismatch,
                        ));
                    }
                    for (fault, code) in faults {
                        let external = if batched && matches!(fault, TestAppearanceFault::Pending) {
                            use spirula_gpu::{BufferDesc, BufferUsage, ResourceLabel};
                            let buffer = ctx
                                .create_buffer(BufferDesc {
                                    label: ResourceLabel::parse(
                                        "spirula:train:buffer:c06-external-upload",
                                    )
                                    .unwrap(),
                                    size: 4,
                                    usage: BufferUsage::STORAGE_COPY,
                                })
                                .unwrap();
                            ctx.upload_buffer(&buffer, 0, &[42, 17, 3, 9]).unwrap();
                            Some((buffer, ctx.pending_resource_counts(), ctx.work_counters()))
                        } else {
                            owner.next_appearance_vjp = Some((policy, fault));
                            None
                        };
                        let before = ctx.work_counters();
                        let error = owner
                            .execute_resident_gpu(resident, ctx, &CancelToken::new())
                            .unwrap_err();
                        let code = if external.is_some() {
                            ErrorCode::ValueOutOfRange
                        } else {
                            code
                        };
                        assert_eq!(error.code(), code, "{name} {fault:?}: {error:?}");
                        if matches!(fault, TestAppearanceFault::InvalidPublication) {
                            assert!(error.message().contains("invalid quantized fields"));
                            let work = ctx.work_counters().since(before);
                            assert_eq!(
                                (work.submissions, work.waits, work.readback_maps),
                                (2, 2, 2)
                            );
                        }
                        if let Some((buffer, counts, work)) = external {
                            assert_eq!(ctx.pending_resource_counts(), counts);
                            assert_eq!(ctx.work_counters(), work);
                            let ticket = ctx.readback_buffer(&buffer, 0, 4).unwrap();
                            let submission = ctx.submit().unwrap();
                            ctx.wait(submission, None).unwrap();
                            assert_eq!(ctx.map_readback(&ticket).unwrap(), [42, 17, 3, 9]);
                        }
                        assert_eq!(format!("{:?}", owner.model()), model);
                        assert_eq!(resident.as_ref().unwrap().test_published_slots(), slots);
                        assert_eq!(owner.committed_trace_steps(), 1);
                        assert_eq!(owner.sampler, sampler);
                        assert_eq!(owner.native_sampler.rng_draws(), rng);
                        assert_eq!(owner.lifecycle.owner_fingerprint(), lifecycle);
                        let appearance = owner.appearance().unwrap();
                        assert_eq!(appearance.ppisp_params, ppisp);
                        assert_eq!(appearance.grid, grid);
                        assert_eq!(appearance.ppisp_accum, ppisp_accum);
                        assert_eq!(appearance.grid_accum, grid_accum);
                        let pending = ctx.pending_resource_counts();
                        assert_eq!(
                            (
                                pending.commands,
                                pending.stagings,
                                pending.buffers,
                                pending.textures
                            ),
                            (0, 0, 0, 0)
                        );
                        assert_eq!(ctx.retained_submission_count(), 0);
                        assert_eq!(ctx.resource_accounting().current_bytes, retained);
                        assert_eq!(ctx.resource_accounting().budget_limit, budget);
                        assert_eq!(resident.as_ref().unwrap().test_device_state(ctx), prior);
                        eprintln!("{name} {fault:?}: {code:?}, publication preserved");
                    }
                }
                owner.next_appearance_vjp = Some((policy, TestAppearanceFault::Observe));
                let before = ctx.work_counters();
                ctx.start_stage_timing().unwrap();
                let result = owner.execute_resident_gpu(resident, ctx, &cancel).unwrap();
                let work = ctx.work_counters().since(before);
                let timing = ctx.finish_stage_timing().unwrap();
                for stage in [
                    "appearance_import_loss",
                    "appearance_export_raster",
                    "pixel_loss_compact_metrics",
                ] {
                    assert_eq!(timing.stages.contains_key(stage), enabled, "{stage}");
                }
                let rows = resident.as_ref().unwrap().test_rows(ctx);
                owner
                    .materialize_resident_gpu(resident, ctx, &cancel)
                    .unwrap();
                (result, work, rows)
            };
            let (expected, host_work, host_rows) =
                run(&mut ctx, &mut reference, &mut reference_resident, false);
            let (actual, device_work, device_rows) =
                run(&mut ctx, &mut device, &mut device_resident, true);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
            assert_eq!(actual.committed_trace_steps, 2);
            assert_eq!(actual.frame_indices, expected.frame_indices);
            assert!((actual.loss_value - expected.loss_value).abs() <= 1e-5);
            assert_eq!(device.lifecycle.steps(), reference.lifecycle.steps());
            assert_eq!(actual.refinement, expected.refinement);
            device
                .refinement_score
                .as_ref()
                .unwrap()
                .test_compare(reference.refinement_score.as_ref().unwrap());
            assert!(expected.raw_score_published);
            assert!(!actual.raw_score_published);
            let actual_appearance = device.appearance().unwrap();
            let expected_appearance = reference.appearance().unwrap();
            for (actual, expected) in [
                (
                    &actual_appearance.ppisp_params,
                    &expected_appearance.ppisp_params,
                ),
                (
                    &actual_appearance.ppisp_accum,
                    &expected_appearance.ppisp_accum,
                ),
                (&actual_appearance.grid, &expected_appearance.grid),
                (
                    &actual_appearance.grid_accum,
                    &expected_appearance.grid_accum,
                ),
            ] {
                assert_eq!(actual.len(), expected.len());
                for (&actual, &expected) in actual.iter().zip(expected) {
                    assert!((actual - expected).abs() <= 2e-5);
                }
            }
            eprintln!(
                "{name}: readback {} -> {}",
                host_work.readback_bytes, device_work.readback_bytes
            );
            assert!(device_work.readback_bytes < host_work.readback_bytes);
            if batched {
                eprintln!(
                    "{name}: submissions {} waits {} maps {}",
                    device_work.submissions, device_work.waits, device_work.readback_maps
                );
                assert_eq!(
                    (
                        device_work.submissions,
                        device_work.waits,
                        device_work.readback_maps
                    ),
                    (2, 2, 2)
                );
            }
            if batched {
                let mut owner = make_owner();
                owner.enable_batched_device_steps();
                owner.next_appearance_vjp = Some((policy, TestAppearanceFault::Observe));
                let mut resident = None;
                owner
                    .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
                    .unwrap();
                owner.q1_chain_override = Some(true);
                let prior = resident.as_ref().unwrap().test_published_slots();
                let model = format!("{:?}", owner.model());
                let lifecycle = owner.lifecycle.owner_fingerprint();
                let sampler = owner.sampler.clone();
                let rng = owner.native_sampler.rng_draws();
                let appearance = owner.appearance().unwrap();
                let params = (
                    appearance.ppisp_params.clone(),
                    appearance.ppisp_accum.clone(),
                );
                let grid = (appearance.grid.clone(), appearance.grid_accum.clone());
                let budget = ctx.resource_accounting().budget_limit;
                let before = ctx.work_counters();
                owner.next_appearance_vjp = Some((policy, TestAppearanceFault::Lost));
                let error = owner
                    .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
                    .unwrap_err();
                assert_eq!(error.code(), ErrorCode::DeviceLost);
                assert_eq!(ctx.work_counters().since(before).submissions, 1);
                assert_eq!(resident.as_ref().unwrap().test_published_slots(), prior);
                assert_eq!(format!("{:?}", owner.model()), model);
                assert_eq!(owner.lifecycle.owner_fingerprint(), lifecycle);
                assert_eq!(owner.committed_trace_steps(), 1);
                assert_eq!(owner.sampler, sampler);
                assert_eq!(owner.native_sampler.rng_draws(), rng);
                let appearance = owner.appearance().unwrap();
                assert_eq!(
                    (&appearance.ppisp_params, &appearance.ppisp_accum),
                    (&params.0, &params.1)
                );
                assert_eq!(
                    (&appearance.grid, &appearance.grid_accum),
                    (&grid.0, &grid.1)
                );
                let counts = ctx.pending_resource_counts();
                assert_eq!(
                    (
                        counts.commands,
                        counts.stagings,
                        counts.buffers,
                        counts.textures
                    ),
                    (0, 0, 0, 0)
                );
                assert_eq!(ctx.retained_submission_count(), 0);
                assert_eq!(ctx.resource_accounting().current_bytes, 0);
                assert_eq!(ctx.resource_accounting().budget_limit, budget);
                ctx.reopen(&request).unwrap();
                assert_eq!(
                    owner
                        .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
                        .unwrap_err()
                        .code(),
                    ErrorCode::DeviceLost
                );
                eprintln!(
                    "{name} Lost: no publication; lost generation reclaimed and stale slots rejected"
                );
            }
            assert_eq!(device_rows.len(), host_rows.len());
            for (index, (actual, expected)) in device_rows
                .as_chunks::<4>()
                .0
                .iter()
                .zip(host_rows.as_chunks::<4>().0)
                .enumerate()
            {
                let actual = f32::from_le_bytes(*actual);
                let expected = f32::from_le_bytes(*expected);
                assert!(
                    actual.to_bits() == expected.to_bits() || (actual - expected).abs() <= 2e-5,
                    "{name} resident word {index}: {actual} != {expected}"
                );
            }
        }
    }

    fn appearance_faults_preserve_publication_and_reclaim_resources(
        policy: Option<AppearanceVjpPolicy>,
    ) {
        use crate::gpu_appearance_forward::TestAppearanceFault;
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        for (fault, expected) in [
            (TestAppearanceFault::Budget, ErrorCode::AllocationFailed),
            (TestAppearanceFault::Cancel, ErrorCode::Canceled),
            (TestAppearanceFault::Submit, ErrorCode::SubmitFailed),
            (TestAppearanceFault::Timeout, ErrorCode::SubmitFailed),
            (TestAppearanceFault::Lost, ErrorCode::DeviceLost),
        ] {
            let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
                Ok(ctx) => ctx,
                Err(error) => {
                    assert!(
                        std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                        "{error:?}"
                    );
                    return;
                }
            };
            let config = TrainConfig {
                quantization_level: i32::from(policy.is_some()),
                use_fused_proj_bwd_optim: policy.is_some(),
                use_ppisp: true,
                use_bilateral_grid: true,
                depth_supervision_weight: 0.0,
                normal_supervision_weight: 0.0,
                ..owner_config()
            };
            let capability = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
            let mut owner = NativeModelOwnerStep::try_new(
                plan_for(&prepared, config.clone(), capability),
                config,
                prepared.clone(),
                BoundedLoaderConfig {
                    seed: 42,
                    ..Default::default()
                },
                Default::default(),
                &cancel,
            )
            .unwrap();
            let model = format!("{:?}", owner.model());
            let lifecycle = owner.lifecycle().owner_fingerprint();
            let sampler = owner.sampler().clone();
            let committed = owner.committed_trace_steps();
            if let Some(policy) = policy {
                owner.next_appearance_vjp = Some((policy, fault));
            } else {
                owner.next_appearance_fault = Some(fault);
            }
            assert_eq!(
                owner
                    .execute_gpu(&mut ctx, &CancelToken::new())
                    .unwrap_err()
                    .code(),
                expected,
                "{fault:?}"
            );
            assert!(owner.next_appearance_fault.is_none());
            assert!(owner.next_appearance_vjp.is_none());
            assert_eq!(format!("{:?}", owner.model()), model);
            assert_eq!(owner.lifecycle().owner_fingerprint(), lifecycle);
            assert_eq!(owner.sampler(), &sampler);
            assert_eq!(owner.committed_trace_steps(), committed);
            let pending = ctx.pending_resource_counts();
            assert_eq!(
                (
                    pending.commands,
                    pending.stagings,
                    pending.buffers,
                    pending.textures
                ),
                (0, 0, 0, 0)
            );
            if matches!(fault, TestAppearanceFault::Timeout) {
                assert!(ctx.retained_submission_count() > 0);
                assert!(ctx.resource_accounting().current_bytes > 0);
                ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
                    .unwrap();
            }
            assert_eq!(ctx.retained_submission_count(), 0);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
            if matches!(fault, TestAppearanceFault::Lost) {
                ctx = GpuContext::open(&CapabilityRequest::diagnose_default()).unwrap();
            }
            if let Some(policy) = policy {
                owner.next_appearance_vjp = Some((policy, TestAppearanceFault::Observe));
            } else {
                owner.next_appearance_fault = Some(TestAppearanceFault::Observe);
            }
            ctx.start_stage_timing().unwrap();
            assert_eq!(
                owner
                    .execute_gpu(&mut ctx, &cancel)
                    .unwrap()
                    .committed_trace_steps,
                committed + 1
            );
            let stages = ctx.finish_stage_timing().unwrap().stages;
            if policy.is_some() {
                assert_eq!(stages["appearance_backward"].calls, 4);
            }
        }
    }

    #[test]
    fn owner_rgb_seam_preserves_storage_error_order_and_budget_priority() {
        let cancel = CancelToken::new();
        let image = test_rgb_image(
            &[[0.25, 65505.0, 0.125], [f32::NAN, 0.0, f32::INFINITY]],
            2,
            1,
        );
        for (level, index, value) in [(0, "render[1].0", f32::NAN), (1, "render[0].1", 65505.0)] {
            let config = TrainConfig {
                quantization_level: level,
                color_shift_reg_weight: 0.0,
                ..owner_config()
            };
            let mut raw = frame_render_rgb(&image, None, Vec::new(), &cancel).unwrap();
            let error =
                prepare_owner_render_rgb_for_loss(&config, &mut raw, 0, &cancel).unwrap_err();
            assert_eq!(error.code(), ErrorCode::AllocationFailed);
            let error = prepare_owner_render_rgb_for_loss(&config, &mut raw, u64::MAX, &cancel)
                .unwrap_err();
            assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
            assert!(error.message().contains(index));
            assert_eq!(
                error.context_value(ContextKey::Actual),
                Some(value.to_string().as_str())
            );
            assert_eq!(raw[0], [0.25, 65505.0, 0.125]);
        }
    }

    #[test]
    fn owner_rgb_appearance_replays_fixed_inputs_and_reuses_pixel_storage() {
        let dataset = dataset();
        let frame_index = dataset.split.train[0];
        let frame = LoadedRgbFrame {
            frame_index,
            image_id: dataset.frames[frame_index].image_id,
            width: 3,
            height: 2,
            path: Default::default(),
            rgb: Vec::new(),
        };
        let expected_raw = [
            [0.103, 0.205, 0.309],
            [0.406, 0.506, 0.602],
            [0.701, 0.801, 0.902],
            [0.245, 0.365, 0.512],
            [0.370, 0.390, 0.620],
            [0.658, 0.748, 0.841],
        ];
        let upstream = [
            [0.20, -0.07, 0.15],
            [-0.12, 0.26, 0.08],
            [0.11, 0.02, -0.17],
            [0.04, -0.09, 0.02],
            [-0.13, 0.15, 0.04],
            [0.07, 0.12, -0.20],
        ];
        let cancel = CancelToken::new();
        let image = test_rgb_image(&expected_raw, frame.width, frame.height);
        for (ppisp, grid) in [(true, false), (false, true), (true, true)] {
            let config = TrainConfig {
                use_ppisp: ppisp,
                use_bilateral_grid: grid,
                use_bilateral_grid_for_geometry: false,
                ..owner_config()
            };
            let mut app =
                crate::NativeDefaultAppearance::try_new(&config, &dataset, &cancel).unwrap();
            let slot = app.slot_for_frame_index(frame_index).unwrap();
            if ppisp {
                app.ppisp_params[slot * 9] = 0.07;
            }
            if grid {
                for (index, cell) in app.grid.as_chunks_mut::<9>().0.iter_mut().enumerate() {
                    cell[0] = 0.02 + (index % 7) as f32 * 0.003;
                    cell[1] = -0.01;
                }
            }
            let mut reference =
                crate::NativeDefaultAppearance::try_new(&config, &dataset, &cancel).unwrap();
            reference.ppisp_params.copy_from_slice(&app.ppisp_params);
            reference.grid.copy_from_slice(&app.grid);
            let expected = app
                .forward_training_rgb(expected_raw.as_flattened(), frame_index, 2, 3)
                .unwrap();
            let mut raw = expected_raw.to_vec();
            let raw_pointer = raw.as_ptr();
            let output =
                appearance_training_forward(Some(&app), &mut raw, &frame, &cancel).unwrap();
            assert_eq!(output.as_flattened(), expected);
            assert_eq!(output.as_ptr(), raw_pointer);
            let recycled = output.into_owned();
            let output_pointer = recycled.as_ptr();
            let replay = frame_render_rgb(&image, None, recycled, &cancel).unwrap();
            assert_eq!(replay.as_ptr(), output_pointer);
            assert_eq!(replay, expected_raw);
            let replay_target = vec![[0.0; 3]; replay.len()];
            let target_pointer = replay_target.as_ptr().cast::<f32>();
            let pre = appearance_training_replay(&app, &replay, &frame, replay_target).unwrap();
            let reference_pre = if ppisp && grid {
                assert_eq!(pre.as_ptr(), target_pointer);
                let layout = app.layout();
                let (expected_pre, _) = crate::fixed_appearance_forward_cpu(
                    expected_raw.as_flattened(),
                    &app.ppisp_params,
                    &app.grid,
                    slot as i32,
                    slot as i32,
                    2,
                    3,
                    layout.ncam,
                    layout.layers,
                    layout.grid_h,
                    layout.grid_w,
                );
                assert_eq!(pre, expected_pre);
                expected_pre
            } else {
                assert!(pre.is_empty());
                expected_raw.as_flattened().to_vec()
            };
            let expected_cotangent = reference
                .backward_training_rgb(
                    upstream.as_flattened(),
                    expected_raw.as_flattened(),
                    &reference_pre,
                    frame_index,
                    2,
                    3,
                    &cancel,
                )
                .unwrap();
            let mut gradients = upstream.map(|rgb| spirula_render::PixelGradient {
                rgb: rgb.map(f64::from),
                ..spirula_render::PixelGradient::ZERO
            });
            appearance_training_backward(
                Some(&mut app),
                &mut gradients,
                &replay,
                &pre,
                &frame,
                &cancel,
            )
            .unwrap();
            assert!(
                gradients
                    .iter()
                    .flat_map(|gradient| gradient.rgb)
                    .eq(expected_cotangent.iter().copied().map(f64::from))
            );
            let (ppisp_grad, grid_grad) = app.staged_rgb_gradients();
            assert_eq!((ppisp_grad, grid_grad), reference.staged_rgb_gradients());
            assert_eq!(ppisp_grad.iter().any(|value| *value != 0.0), ppisp);
            assert_eq!(grid_grad.iter().any(|value| *value != 0.0), grid);
            app.prepare_optim_step(&cancel).unwrap();
            reference.prepare_optim_step(&cancel).unwrap();
            app.publish_optim_step();
            reference.publish_optim_step();
            let digest = |state: &crate::NativeDefaultAppearance| {
                let mut hash = Sha256::new();
                for value in state
                    .ppisp_params
                    .iter()
                    .chain(&state.grid)
                    .chain(&state.ppisp_accum)
                    .chain(&state.grid_accum)
                {
                    hash.update(value.to_bits().to_le_bytes());
                }
                hash.finalize()
            };
            assert_eq!(app.ppisp_params, reference.ppisp_params);
            assert_eq!(app.grid, reference.grid);
            assert_eq!(digest(&app), digest(&reference));
        }
    }

    #[test]
    fn owner_rgb_appearance_modes_commit_on_cpu_and_gpu() {
        let mut context = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(context) => context,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let gpu = GpuCapabilitySnapshot::from_device_report(context.report().unwrap());
        for (ppisp, grid) in [(true, false), (false, true), (true, true)] {
            let config = TrainConfig {
                use_ppisp: ppisp,
                use_bilateral_grid: grid,
                use_bilateral_grid_for_geometry: false,
                depth_supervision_weight: 0.0,
                normal_supervision_weight: 0.0,
                ..owner_config()
            };
            let make_owner = |capability| {
                NativeModelOwnerStep::try_new(
                    plan_for(&prepared, config.clone(), capability),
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
            let mut cpu_owner = make_owner(GpuCapabilitySnapshot::host_test());
            let mut gpu_owner = make_owner(gpu.clone());
            let cpu = cpu_owner.execute_cpu(None, &cancel).unwrap();
            let device = gpu_owner.execute_gpu(&mut context, &cancel).unwrap();
            assert_eq!(cpu.frame_indices, device.frame_indices);
            assert_eq!(cpu.committed_trace_steps, 1);
            assert_eq!(device.committed_trace_steps, 1);
            assert!(cpu.loss_value.is_finite() && device.loss_value.is_finite());
            assert_eq!(context.resource_accounting().current_bytes, 0);
        }
    }

    pub(super) fn plan_for(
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
    fn cpu_uniform_trace_matches_reference_through_rollover_and_schedule_boundaries() {
        use spirula_io::SamplerTraceEvent;

        let cancel = CancelToken::new();
        let mut parsed = dataset();
        let source = parsed.frames[0].clone();
        parsed.frames = (0..7)
            .map(|index| {
                let mut frame = source.clone();
                frame.image_id = index;
                frame.name = format!("frame{index}.png");
                frame
            })
            .collect();
        parsed.split.train = (0..7).rev().collect();
        parsed.split.eval.clear();
        parsed.split.validation.clear();
        let prepared = PreparedDataset::prepare(parsed, &cancel).unwrap();
        let initial_splats = prepared.dataset().points.num();
        let config = TrainConfig {
            num_iterations: 21,
            max_steps: Some(30_000),
            sh_degree: 3,
            sh_degree_warmup_every: 6,
            supervision_warmup: 7,
            refine_start_iter: 7,
            refine_every: 7,
            refine_stop_iter: 15,
            refine_stop_num_iter: 21,
            growth_factor: 2.0,
            max_split_fraction: 1.0,
            dead_after_epochs: 0.0,
            min_opacity: 0.0,
            use_revised_densification: true,
            use_long_axis_split: true,
            densify_loss_map_mode: "auto".into(),
            noise_lr: 0.0,
            noise_lr_final: 0.0,
            ..owner_config()
        };
        let plan = plan_for(
            &prepared,
            config.clone(),
            GpuCapabilitySnapshot::host_test(),
        );
        let mut owner = NativeModelOwnerStep::try_new(
            plan,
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
        owner.enable_configured_refinement().unwrap();
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-optim/native-uniform-schedule.json"
        ))
        .unwrap();
        let cases = fixture["capture"]["cases"].as_array().unwrap();
        let oracle = cases
            .iter()
            .find(|case| case["name"] == "seven_seed42")
            .unwrap();
        let expected = oracle["consumed"].as_array().unwrap();
        for (step, frame) in expected.iter().take(21).enumerate() {
            let schedule = owner.peek_next_training_schedule(&cancel).unwrap();
            let active_sh = (step as i32 / 6).min(3);
            assert_eq!(schedule.step.active_sh, active_sh);
            assert_eq!(schedule.step.lr_horizon, 30_000);
            assert_eq!(schedule.geometry_supervision_active, step > 7);
            assert_eq!(schedule.refinement.grows, step == 14);

            let frame_id = frame.as_u64().unwrap() as usize;
            let logical_step = step as u64;
            let epoch = logical_step / 7;
            let cursor_before = step % 7;
            let result = owner.execute_cpu(None, &cancel).unwrap();
            assert_eq!(result.active_sh, active_sh);
            assert_eq!(
                owner.model().layout().count(),
                if step < 14 {
                    initial_splats
                } else {
                    initial_splats * 2
                }
            );
            let actual: Vec<_> = owner.sink.events().skip(step * 4).collect();
            assert_eq!(
                actual,
                [
                    &SamplerTraceEvent::Issued {
                        logical_step,
                        epoch,
                        cursor_before,
                        frame_ids: vec![frame_id],
                        slot: 0,
                        divisor: 1,
                    },
                    &SamplerTraceEvent::Completed {
                        logical_step,
                        frame_id,
                        completion_seq: logical_step,
                    },
                    &SamplerTraceEvent::Consumed {
                        logical_step,
                        frame_id,
                        consume_seq: logical_step,
                    },
                    &SamplerTraceEvent::CommittedSuccess {
                        logical_step,
                        epoch,
                        cursor_after: cursor_before + 1,
                        frame_ids: vec![frame_id],
                    },
                ]
            );
        }
        assert_eq!(owner.sink.dropped(), 0);
    }

    fn deficit_dataset(cancel: &CancelToken) -> PreparedDataset {
        let mut parsed = dataset();
        let source = parsed.frames[0].clone();
        parsed.frames = (0..5)
            .map(|index| {
                let mut frame = source.clone();
                frame.image_id = index;
                frame.name = format!("deficit-{index}.png");
                frame.c2w = [
                    1.0,
                    0.0,
                    0.0,
                    0.05 * f64::from(index),
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                ];
                frame
            })
            .collect();
        parsed.split.train = vec![3, 2, 1, 0];
        parsed.split.eval = vec![4];
        parsed.split.validation.clear();
        for (index, point) in parsed.points.points.iter_mut().enumerate() {
            point.xyz = [0.05 * index as f64, 0.01, -2.0 - 0.12 * index as f64];
        }
        PreparedDataset::prepare(parsed, cancel).unwrap()
    }

    fn deficit_test_config(sampling: &str, iterations: i32) -> TrainConfig {
        TrainConfig {
            num_iterations: iterations,
            max_steps: Some(iterations),
            view_sampling: sampling.into(),
            ssim_lambda: 0.0,
            l1_weight: 0.0,
            l2_weight: 1.0,
            densify_loss_map_mode: "none".into(),
            refine_every: 0,
            ..owner_config()
        }
    }

    #[test]
    fn reference_luminance_adjusts_photometric_weights_and_raw_map() {
        let config = TrainConfig {
            densify_loss_map_mode: "ssim_cs".into(),
            ..owner_config()
        };
        let original = resolve_native_default_loss_weights(&config).unwrap();
        let pixels = [64u8; 3 * 4 * 256];
        let adjusted = normalize_frame_loss_luminance(
            original,
            0.5,
            sampled_frame_luminance(4, &pixels, NativeRgb8Target::Display).unwrap(),
        );
        let factor = 383.0_f32 / 256.0;
        assert_eq!(adjusted.rgb.rgb_l1, original.rgb.rgb_l1 * factor);
        assert_eq!(adjusted.ssim_lambda, original.ssim_lambda * factor);
        assert_eq!(adjusted.raw_score.map_weight, adjusted.ssim_lambda);
        let dark = normalize_frame_loss_luminance(
            original,
            1.0,
            sampled_frame_luminance(1, &[0; 3], NativeRgb8Target::Display).unwrap(),
        );
        assert!(dark.ssim_lambda > 1.0);
        dark.validate_for_shape(1, 1).unwrap();
    }

    #[test]
    fn overexposure_gradient_matches_reference_channels_and_keeps_other_cotangents() {
        let rgb = [[-0.5, 0.0, 1.0], [0.25, 1.5, 2.0]];
        let baseline = spirula_render::PixelGradient {
            rgb: [0.125; 3],
            alpha: 0.25,
            expected_depth: -0.5,
            median_depth: 0.0,
        };
        let mut gradients = [baseline; 2];
        let cancel = CancelToken::new();
        add_overexposure_gradient(&rgb, &mut gradients, 0.0, &cancel).unwrap();
        assert_eq!(gradients, [baseline; 2]);
        add_overexposure_gradient(&rgb, &mut gradients, 1.5, &cancel).unwrap();
        assert_eq!(
            gradients,
            [
                spirula_render::PixelGradient {
                    rgb: [-0.125, 0.125, 0.125],
                    ..baseline
                },
                spirula_render::PixelGradient {
                    rgb: [0.125, 0.375, 0.625],
                    ..baseline
                },
            ]
        );
    }

    #[test]
    fn cpu_deficit_owner_publishes_only_committed_stats_and_retries_rollover() {
        let cancel = CancelToken::new();
        let prepared = deficit_dataset(&cancel);
        let config = deficit_test_config("deficit", 105);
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

        for _ in 0..100 {
            assert_ne!(owner.execute_cpu(None, &cancel).unwrap().frame_index, 4);
        }
        let stats = owner.deficit.as_ref().unwrap();
        assert_eq!(stats.published, [DeficitViewStat::default(); 5]);
        assert!(stats.committed[..4].iter().any(|stat| stat.sum > 0.0));
        assert_eq!(stats.committed[4], DeficitViewStat::default());
        let prior_stats = stats.committed.clone();
        let prior_epoch = owner.sampler.epoch;
        let prior_cursor = owner.sampler.cursor;
        assert_eq!(owner.sampler.remaining(), 0);
        let (expected_group, expected_epoch) = owner
            .native_sampler
            .prepare_next_deficit_epoch(&prior_stats, stats.config, u64::MAX, &cancel)
            .unwrap();

        owner.next_update_fault = Some(TestLossFault::Cancel);
        let stop = CancelToken::new();
        assert!(owner.execute_cpu(None, &stop).is_err());
        let stats = owner.deficit.as_ref().unwrap();
        assert_eq!(stats.committed, prior_stats);
        assert_eq!(stats.published, prior_stats);
        assert_eq!(owner.committed_trace_steps(), 100);
        assert_eq!(owner.sampler.epoch, prior_epoch);
        assert_eq!(owner.sampler.cursor, prior_cursor);

        let last_sequence = owner
            .sink
            .events()
            .filter_map(|event| match event {
                spirula_io::SamplerTraceEvent::Consumed { consume_seq, .. } => Some(*consume_seq),
                _ => None,
            })
            .last()
            .unwrap();
        assert_eq!(last_sequence, 100);
        let saved = owner.deficit_sampler_snapshot(u64::MAX, &cancel).unwrap();
        owner
            .deficit
            .as_mut()
            .unwrap()
            .published
            .fill(DeficitViewStat::default());
        owner
            .restore_deficit_sampler_snapshot(saved, &cancel)
            .unwrap();
        assert_eq!(owner.deficit.as_ref().unwrap().published, prior_stats);

        let result = owner.execute_cpu(None, &cancel).unwrap();
        assert_eq!(result.frame_index, expected_epoch.frame_indices[0]);
        assert_eq!(owner.sampler.frame_indices, expected_epoch.frame_indices);
        assert_eq!(owner.native_sampler.rng_draws(), expected_group.rng_draws());
        assert_eq!(result.committed_trace_steps, 101);
        assert_eq!(owner.sampler.cursor, 1);
        assert_eq!(owner.deficit.as_ref().unwrap().published, prior_stats);
        assert!(owner.sampler_snapshot(u64::MAX, &cancel).is_err());
        let mut events = owner.sink.events();
        assert!(matches!(
            events.next(),
            Some(spirula_io::SamplerTraceEvent::Issued { .. })
        ));
        assert!(matches!(
            events.next(),
            Some(spirula_io::SamplerTraceEvent::Completed { completion_seq, .. })
                if *completion_seq == last_sequence + 1
        ));
        assert!(matches!(
            events.next(),
            Some(spirula_io::SamplerTraceEvent::Consumed { consume_seq, .. })
                if *consume_seq == last_sequence + 1
        ));
    }

    #[test]
    fn cpu_deficit_snapshot_rejects_busy_mismatched_and_over_budget_owners() {
        let cancel = CancelToken::new();
        let prepared = deficit_dataset(&cancel);
        let config = deficit_test_config("deficit", 10);
        let make_owner = |prepared: PreparedDataset, config: TrainConfig, seed| {
            NativeModelOwnerStep::try_new(
                plan_for(
                    &prepared,
                    config.clone(),
                    GpuCapabilitySnapshot::host_test(),
                ),
                config,
                prepared,
                BoundedLoaderConfig {
                    seed,
                    ..Default::default()
                },
                Default::default(),
                &cancel,
            )
            .unwrap()
        };
        let mut owner = make_owner(prepared.clone(), config.clone(), 42);
        let capture = |owner: &NativeModelOwnerStep| {
            owner.deficit_sampler_snapshot(u64::MAX, &cancel).unwrap()
        };
        let saved = capture(&owner);
        let bytes = saved.retained_host_bytes();
        assert_eq!(
            owner
                .deficit_sampler_snapshot(bytes - 1, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
        assert_eq!(
            owner
                .deficit_sampler_snapshot(bytes, &cancel)
                .unwrap()
                .retained_host_bytes(),
            bytes
        );
        let ceiling = owner.budgets.max_host_bytes;
        owner.budgets.max_host_bytes = owner.retained_step_owner_bytes().unwrap()
            + owner.loader.quiescent_retained_payload_bytes().unwrap()
            + bytes
            - 1;
        assert_eq!(
            owner
                .deficit_sampler_snapshot(u64::MAX, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
        assert_eq!(
            owner
                .restore_deficit_sampler_snapshot(saved, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
        owner.budgets.max_host_bytes = ceiling;
        let stop = CancelToken::new();
        stop.request(spirula_core::CancelReason::User);
        assert_eq!(
            owner
                .deficit_sampler_snapshot(bytes, &stop)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );
        assert_eq!(
            owner
                .restore_deficit_sampler_snapshot(capture(&owner), &stop)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );

        let saved = capture(&owner);
        owner
            .trace
            .issue_count_at_divisor(&owner.sampler, 1, 1, &mut owner.sink, &cancel)
            .unwrap();
        assert_eq!(
            owner
                .deficit_sampler_snapshot(bytes, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidState
        );
        assert_eq!(
            owner
                .restore_deficit_sampler_snapshot(saved, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidState
        );
        assert_eq!(owner.sink.events().count(), 1);
        owner.trace.abort("test", &mut owner.sink).unwrap();

        let mut different = prepared.dataset().clone();
        different.split.train.reverse();
        let different = PreparedDataset::prepare(different, &cancel).unwrap();
        let mut other_config = config.clone();
        other_config.max_steps = Some(9);
        for mut target in [
            make_owner(different, config.clone(), 42),
            make_owner(prepared.clone(), other_config, 42),
            make_owner(prepared, config, 43),
        ] {
            let expected_view = target.sampler.clone();
            assert_eq!(
                target
                    .restore_deficit_sampler_snapshot(capture(&owner), &cancel)
                    .unwrap_err()
                    .code(),
                ErrorCode::IntegrityMismatch
            );
            assert_eq!(target.sampler.frame_indices, expected_view.frame_indices);
            assert_eq!(target.sampler.cursor, expected_view.cursor);
            assert_eq!(target.committed_trace_steps(), 0);
        }

        let saved = capture(&owner);
        owner.execute_cpu(None, &cancel).unwrap();
        let events = owner.sink.to_vec();
        assert_eq!(
            owner
                .restore_deficit_sampler_snapshot(saved, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidState
        );
        assert_eq!(owner.sampler.cursor, 1);
        assert_eq!(owner.sink.to_vec(), events);
    }

    #[test]
    fn gpu_deficit_stats_reuse_readback_and_do_not_change_the_initial_epoch() {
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
        let prepared = deficit_dataset(&cancel);
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let make_owner = |sampling| {
            let config = deficit_test_config(sampling, 2);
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
        let mut uniform = make_owner("uniform");
        let mut deficit = make_owner("deficit");
        for step in 0..2 {
            let prior = ctx.work_counters();
            let expected = uniform.execute_gpu(&mut ctx, &cancel).unwrap();
            let expected_work = ctx.work_counters().since(prior);
            let prior = ctx.work_counters();
            let measured = deficit.execute_gpu(&mut ctx, &cancel).unwrap();
            assert_eq!(ctx.work_counters().since(prior), expected_work);
            assert_eq!(measured.frame_indices, expected.frame_indices);
            let stats = deficit.deficit.as_ref().unwrap();
            let observed = stats.committed[measured.frame_index];
            assert!(observed.count > 0);
            if step == 0 {
                assert_eq!(observed.sum, 0.0);
            } else {
                assert!(observed.sum > 0.0);
            }
        }
    }

    #[test]
    fn cpu_progressive_deficit_cuts_a_shuffled_epoch_at_the_resolution_boundary() {
        let cancel = CancelToken::new();
        let prepared = deficit_dataset(&cancel);
        let config = TrainConfig {
            progressive_resolution: true,
            progressive_resolution_schedule: "0:2, 8:1".into(),
            use_ppisp: false,
            use_bilateral_grid: false,
            use_bilateral_grid_for_geometry: false,
            load_depths: false,
            load_normals: false,
            ..deficit_test_config("deficit", 16)
        };
        let at_rollover = || {
            let mut owner = NativeModelOwnerStep::try_new(
                plan_for(
                    &prepared,
                    config.clone(),
                    GpuCapabilitySnapshot::host_test(),
                ),
                config.clone(),
                prepared.clone(),
                BoundedLoaderConfig {
                    seed: 2,
                    ..Default::default()
                },
                Default::default(),
                &cancel,
            )
            .unwrap();
            for _ in 0..4 {
                owner.execute_cpu(None, &cancel).unwrap();
            }
            let stats = owner.deficit.as_mut().unwrap();
            for (stat, sum) in stats.published[..4].iter_mut().zip([0.0, 1.0, 4.0, 64.0]) {
                *stat = DeficitViewStat { sum, count: 1 };
            }
            let prior_rng_draws = owner.native_sampler.rng_draws();
            owner.next_update_fault = Some(TestLossFault::Cancel);
            let stop = CancelToken::new();
            assert!(owner.execute_cpu(None, &stop).is_err());
            assert_eq!(owner.committed_trace_steps(), 4);
            assert_eq!(owner.native_sampler.rng_draws(), prior_rng_draws);
            owner
        };
        let mut owner = at_rollover();
        let mut resumed = at_rollover();
        let stats = owner.deficit.as_ref().unwrap();
        let (expected_sampler, expected_view) = owner
            .native_sampler
            .prepare_next_deficit_epoch(&stats.published, stats.config, u64::MAX, &cancel)
            .unwrap();
        assert!(expected_view.frame_indices.len() > 4);
        let (old_schedule, old_view, _) = resumed
            .native_sampler
            .snapshot(&resumed.sampler, &resumed.trace, u64::MAX, &cancel)
            .unwrap()
            .restore();
        let first = expected_view.frame_indices[0];
        assert_eq!(owner.execute_cpu(None, &cancel).unwrap().frame_index, first);
        assert_eq!(
            resumed.execute_cpu(None, &cancel).unwrap().frame_index,
            first
        );
        assert_eq!(
            owner.sampler.frame_indices,
            expected_view.frame_indices[..4]
        );
        assert_eq!(owner.sampler.cursor, 1);
        assert_eq!(owner.native_sampler, expected_sampler);

        let saved = owner.deficit_sampler_snapshot(u64::MAX, &cancel).unwrap();
        let suffix_start = owner.sink.events().count();
        resumed.next_update_fault = Some(TestLossFault::Cancel);
        let stop = CancelToken::new();
        assert!(resumed.execute_cpu(None, &stop).is_err());
        resumed.native_sampler = old_schedule;
        resumed.sampler = old_view;
        let stats = resumed.deficit.as_mut().unwrap();
        stats.committed.fill(DeficitViewStat::default());
        stats.published.fill(DeficitViewStat::default());
        resumed
            .restore_deficit_sampler_snapshot(saved, &cancel)
            .unwrap();
        assert!(resumed.sink.is_empty());
        assert_eq!(resumed.sampler, owner.sampler);
        assert_eq!(resumed.native_sampler, owner.native_sampler);
        assert_eq!(
            resumed.deficit.as_ref().unwrap().committed,
            owner.deficit.as_ref().unwrap().committed
        );
        assert_eq!(
            resumed.deficit.as_ref().unwrap().published,
            owner.deficit.as_ref().unwrap().published
        );

        for &expected in &expected_view.frame_indices[1..4] {
            assert_eq!(owner.resolution_divisor(), 2);
            assert_eq!(
                owner.execute_cpu(None, &cancel).unwrap().frame_index,
                expected
            );
            assert_eq!(
                resumed.execute_cpu(None, &cancel).unwrap().frame_index,
                expected
            );
        }
        assert_eq!(owner.sampler.remaining(), 0);
        assert_eq!(owner.resolution_divisor(), 1);
        assert_eq!(resumed.resolution_divisor(), 1);
        let stats = owner.deficit.as_ref().unwrap();
        let (_, next_view) = expected_sampler
            .prepare_next_deficit_epoch(&stats.published, stats.config, u64::MAX, &cancel)
            .unwrap();
        let result = owner.execute_cpu(None, &cancel).unwrap();
        assert_eq!(result.frame_index, next_view.frame_indices[0]);
        assert_eq!(
            resumed.execute_cpu(None, &cancel).unwrap().frame_index,
            result.frame_index
        );
        assert_eq!(owner.sampler.epoch, next_view.epoch);
        assert_eq!(owner.sampler.frame_indices, next_view.frame_indices);
        for _ in 9..16 {
            let expected = owner.execute_cpu(None, &cancel).unwrap();
            let actual = resumed.execute_cpu(None, &cancel).unwrap();
            assert_eq!(actual.frame_index, expected.frame_index);
        }
        assert!(owner.sampler.epoch > next_view.epoch);
        assert_eq!(resumed.sampler, owner.sampler);
        assert_eq!(resumed.native_sampler, owner.native_sampler);
        assert!(
            owner
                .sink
                .events()
                .skip(suffix_start)
                .eq(resumed.sink.events())
        );
        assert!(owner.sink.events().any(|event| matches!(
            event,
            spirula_io::SamplerTraceEvent::Issued {
                logical_step: 8,
                divisor: 1,
                ..
            }
        )));
    }

    #[test]
    fn progressive_resolution_owner_commits_scaled_then_full_rgb() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let frames_per_epoch = prepared.dataset().split.train.len();
        let config = TrainConfig {
            progressive_resolution: true,
            progressive_splat_budget: true,
            progressive_resolution_schedule: format!("0:2, {frames_per_epoch}:1"),
            num_iterations: (2 * frames_per_epoch) as i32,
            max_train_batch_size: 1,
            use_ppisp: false,
            use_bilateral_grid: false,
            use_bilateral_grid_for_geometry: false,
            load_depths: false,
            load_normals: false,
            densify_loss_map_mode: "auto".into(),
            ..owner_config()
        };
        let plan = plan_for(
            &prepared,
            config.clone(),
            GpuCapabilitySnapshot::host_test(),
        );
        let mut owner = NativeModelOwnerStep::try_new(
            plan,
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
        let seeded = owner.model.layout().count();
        let full_cap = owner.model.layout().capacity();
        let first_cap = ((seeded * full_cap) as f64).sqrt().round() as i64;
        for step in 0..(2 * frames_per_epoch) {
            let divisor = if step < frames_per_epoch { 2 } else { 1 };
            let schedule = owner.peek_next_training_schedule(&cancel).unwrap();
            assert!(schedule.progressive_budget_active);
            assert_eq!(
                schedule.growth_cap,
                if divisor == 2 {
                    first_cap
                } else {
                    full_cap as i64
                }
            );
            if step == frames_per_epoch {
                let canceled = CancelToken::new();
                canceled.request(spirula_core::CancelReason::User);
                assert_eq!(
                    owner.execute_cpu(None, &canceled).unwrap_err().code(),
                    ErrorCode::Canceled
                );
                assert_eq!(owner.committed_trace_steps(), step as u64);
            }
            let result = owner.execute_cpu(None, &cancel).unwrap();
            let frame = &owner.dataset().frames[result.frame_index];
            assert_eq!(
                owner.published_raw_score_map().unwrap().len(),
                ((frame.width / divisor).max(1) * (frame.height / divisor).max(1)) as usize
            );
            assert!(owner.sink.events().any(|event| matches!(
                event,
                spirula_io::SamplerTraceEvent::Issued { logical_step, divisor: issued, .. }
                if *logical_step == step as u64 && *issued == divisor as i32
            )));
        }
    }

    #[test]
    fn progressive_growth_cap_below_seed_preserves_rows_and_releases_growth_at_switch() {
        let cancel = CancelToken::new();
        let mut parsed = dataset();
        let source = parsed.frames[0].clone();
        parsed.frames = (0..2)
            .map(|index| {
                let mut frame = source.clone();
                frame.image_id = index;
                frame.name = format!("frame{index}.png");
                frame
            })
            .collect();
        parsed.split.train = vec![0, 1];
        parsed.split.validation.clear();
        parsed.split.eval.clear();
        let prepared = PreparedDataset::prepare(parsed, &cancel).unwrap();
        let initial = prepared.dataset().points.num();
        let config = TrainConfig {
            progressive_resolution: true,
            progressive_resolution_schedule: "0:2, 2:1".into(),
            progressive_splat_budget: true,
            progressive_splat_budget_schedule: "0:1, 2:100%".into(),
            max_train_batch_size: 1,
            cap_max: (2 * initial) as i32,
            refine_every: 1,
            refine_start_iter: 0,
            refine_stop_iter: 4,
            refine_stop_num_iter: 4,
            growth_factor: 2.0,
            max_split_fraction: 1.0,
            dead_after_epochs: 0.0,
            dead_criterion: "either".into(),
            min_opacity: 0.0,
            use_revised_densification: true,
            use_long_axis_split: true,
            use_ppisp: false,
            use_bilateral_grid: false,
            use_bilateral_grid_for_geometry: false,
            load_depths: false,
            load_normals: false,
            densify_loss_map_mode: "auto".into(),
            ..owner_config()
        };
        let plan = plan_for(
            &prepared,
            config.clone(),
            GpuCapabilitySnapshot::host_test(),
        );
        let mut owner = NativeModelOwnerStep::try_new(
            plan,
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
        owner.enable_configured_refinement().unwrap();
        for expected in [initial, initial, initial * 2] {
            owner.execute_cpu(None, &cancel).unwrap();
            assert_eq!(owner.model().layout().count(), expected);
        }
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
    fn appearance_cancel_after_prepare_preserves_optim_state_then_retry() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let mut config = owner_config();
        config.use_ppisp = true;
        config.use_bilateral_grid = true;
        config.depth_supervision_weight = 0.0;
        config.normal_supervision_weight = 0.0;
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
        let app = owner.appearance().expect("RGB appearance owner");
        assert!(app.ppisp_enabled() && app.rgb_grid_enabled());
        owner.execute_cpu(None, &cancel).unwrap();
        let snap = owner.appearance().unwrap();
        let ppisp_params = snap.ppisp_params.clone();
        let ppisp_accum = snap.ppisp_accum.clone();
        let grid = snap.grid.clone();
        let grid_accum = snap.grid_accum.clone();
        let life = owner.lifecycle().owner_fingerprint();
        let sampler = owner.sampler().clone();
        let committed = owner.committed_trace_steps();
        let logical = owner.lifecycle().logical_step();
        owner.next_update_fault = Some(TestLossFault::Cancel);
        let err = owner.execute_cpu(None, &CancelToken::new()).unwrap_err();
        assert_eq!(err.code(), ErrorCode::Canceled);
        let after = owner.appearance().unwrap();
        assert_eq!(after.ppisp_params, ppisp_params);
        assert_eq!(after.ppisp_accum, ppisp_accum);
        assert_eq!(after.grid, grid);
        assert_eq!(after.grid_accum, grid_accum);
        assert_eq!(owner.lifecycle().owner_fingerprint(), life);
        assert_eq!(owner.sampler(), &sampler);
        assert_eq!(owner.committed_trace_steps(), committed);
        owner.next_update_fault = None;
        let ok = owner.execute_cpu(None, &CancelToken::new()).unwrap();
        assert_eq!(ok.committed_trace_steps, committed + 1);
        assert_eq!(ok.lifecycle_logical_step, logical + 1);
        assert_ne!(owner.lifecycle().owner_fingerprint(), life);
    }

    #[test]
    fn appearance_frame_workspace_rejects_tight_budget_then_retry() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let mut config = owner_config();
        config.use_ppisp = true;
        config.use_bilateral_grid = true;
        config.depth_supervision_weight = 0.0;
        config.normal_supervision_weight = 0.0;
        let mut owner = NativeModelOwnerStep::try_new(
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
        let app = owner.appearance().expect("appearance owner");
        let retained = owner.retained_step_owner_bytes().unwrap();
        let frame_id = owner.sampler.frame_indices[owner.sampler.cursor];
        let frame = owner.load_issued_frame(frame_id, &cancel).unwrap();
        let loader_live = owner.graph_stage_loader_live_bytes(&frame).unwrap();
        let peak = app
            .layout()
            .runtime_forward_transient_peak_bytes(&config, frame.width, frame.height)
            .unwrap();
        assert!(peak > 0);
        let life = owner.lifecycle().owner_fingerprint();
        let params = app.ppisp_params.clone();
        let mut host_left = peak - 1;
        let err = owner
            .admit_host_phase_budget(
                "appearance_forward_staging",
                0,
                peak,
                false,
                &mut host_left,
                &cancel,
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert!(
            err.message().contains("appearance_forward_staging peak"),
            "{}",
            err.message()
        );
        assert_eq!(host_left, peak - 1);
        assert_eq!(owner.lifecycle().owner_fingerprint(), life);
        assert_eq!(owner.appearance().unwrap().ppisp_params, params);
        owner
            .differentiate_native_frame(None, &frame, 1 << 30, true, None, &cancel)
            .expect("appearance frame workspace retry with generous host_left");
        let _ = (retained, loader_live);
    }

    #[test]
    fn geometry_modality_peaks_handoff_without_co_retaining_pre_vref() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let mut geom = owner_config();
        geom.use_bilateral_grid_for_geometry = true;
        geom.use_adagrad_bilagrid_optim = true;
        geom.bilagrid_shape_geometry = [8, 8, 4];
        geom.load_depths = true;
        geom.load_normals = true;
        geom.depth_supervision_weight = 0.1;
        geom.normal_supervision_weight = 0.01;
        let pixels = 64u64 * 48;
        let depth_peak = crate::depth_runtime_transient_peak_bytes(&geom, pixels, 4096).unwrap();
        let normal_peak = crate::normal_runtime_transient_peak_bytes(&geom, pixels, 4096).unwrap();
        let render_plane = pixels * 4;
        assert!(depth_peak >= render_plane);
        assert!(normal_peak >= render_plane);
        let loss_live =
            NativeModelOwnerStep::appearance_loss_stage_live_bytes(0, 64 * 48, 64 * 48).unwrap();
        let live = loss_live + 64 * 48 * 12;
        let sequential = live + depth_peak.max(normal_peak);
        assert!(live + depth_peak + normal_peak > sequential);
        let mut config = owner_config();
        config.use_ppisp = true;
        config.use_bilateral_grid = true;
        config.depth_supervision_weight = 0.0;
        config.normal_supervision_weight = 0.0;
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
            Default::default(),
            &cancel,
        )
        .unwrap();
        let mut host_left = sequential;
        let before = host_left;
        owner
            .admit_host_phase_budget(
                "depth_geometry_staging",
                live,
                depth_peak,
                false,
                &mut host_left,
                &cancel,
            )
            .expect("depth modality peak admits alone");
        assert_eq!(host_left, before);
        owner
            .admit_host_phase_budget(
                "normal_geometry_staging",
                live,
                normal_peak,
                false,
                &mut host_left,
                &cancel,
            )
            .expect("normal modality peak reuses remainder after depth temps drop");
        assert_eq!(host_left, before);
        let mut poisoned = sequential.checked_sub(1).unwrap();
        let err = owner
            .admit_host_phase_budget(
                "depth_geometry_staging",
                live,
                depth_peak.max(normal_peak),
                false,
                &mut poisoned,
                &cancel,
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
    }

    #[test]
    fn appearance_stage_boundary_does_not_retain_forward_scratch_debit() {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let mut config = owner_config();
        config.use_ppisp = true;
        config.use_bilateral_grid = true;
        config.depth_supervision_weight = 0.0;
        config.normal_supervision_weight = 0.0;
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
        let app = owner.appearance().expect("appearance owner");
        let frame_id = owner.sampler.frame_indices[owner.sampler.cursor];
        let frame = owner.load_issued_frame(frame_id, &cancel).unwrap();
        let forward_peak = app
            .layout()
            .runtime_forward_transient_peak_bytes(&config, frame.width, frame.height)
            .unwrap();
        let loss_peak =
            native_default_loss_host_peak(frame.width, frame.height, owner.loss_weights).unwrap();
        let pixels = (frame.width as usize)
            .checked_mul(frame.height as usize)
            .unwrap();
        let loss_live =
            NativeModelOwnerStep::appearance_loss_stage_live_bytes(0, pixels, pixels).unwrap();
        // Fits each phase alone, but not if forward scratch stayed debited into loss.
        let mut host_left = loss_live + loss_peak;
        assert!(forward_peak > 0);
        assert!(host_left < loss_live + loss_peak + forward_peak);
        let before = host_left;
        let forward_budget = owner
            .admit_host_phase_budget(
                "appearance_forward_staging",
                0,
                forward_peak,
                false,
                &mut host_left,
                &cancel,
            )
            .expect("forward scratch must admit against shared remainder");
        assert_eq!(forward_budget, before);
        assert_eq!(
            host_left, before,
            "forward peak must not permanently debit host_left"
        );
        let loss_budget = owner
            .admit_host_phase_budget(
                "host_bytes",
                loss_live,
                loss_peak,
                false,
                &mut host_left,
                &cancel,
            )
            .expect("loss must reuse host_left after forward temps are gone");
        assert_eq!(loss_budget, loss_peak);
        assert_eq!(host_left, before);
        let mut poisoned = before.checked_sub(forward_peak).unwrap();
        let err = owner
            .admit_host_phase_budget(
                "host_bytes",
                loss_live,
                loss_peak,
                false,
                &mut poisoned,
                &cancel,
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert!(
            err.message().contains("host_bytes peak"),
            "{}",
            err.message()
        );
    }

    #[test]
    fn configured_refinement_cpu_growth_commits_atomically_and_retries() {
        assert_configured_refinement_growth(0);
    }

    #[test]
    fn configured_refinement_q1_preserves_packed_state_on_cancel_and_grows_on_retry() {
        assert_configured_refinement_growth(1);
    }

    #[test]
    fn c07_late_noise_executes_on_warm_q1_rows() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let config = TrainConfig {
            num_iterations: 30_000,
            max_steps: Some(30_000),
            quantization_level: 1,
            use_fused_proj_bwd_optim: true,
            use_ppisp: false,
            use_bilateral_grid: false,
            use_revised_densification: true,
            use_long_axis_split: true,
            refine_every: 0,
            noise_lr: 160.0,
            noise_lr_final: 1.6,
            ..owner_config()
        };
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
        owner.enable_configured_refinement().unwrap();
        owner.enable_deferred_optimizer_publication();
        let cap = owner.model.layout().capacity();
        let dimension = 14 + owner.model.layout().basis().row_floats();
        owner.lifecycle = NativeFp32StepLifecycle::from_imported(
            &owner.model,
            vec![0.0; cap * dimension],
            vec![0.0; cap * dimension],
            vec![10_000; cap],
            vec![0; cap],
            vec![0.0; cap],
            10_000,
            u64::MAX,
            &cancel,
        )
        .unwrap();
        let mut resident = None;
        let first = owner
            .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        assert_eq!(first.lifecycle_logical_step, 10_001);
        owner.discard_resident_host_mirror();
        let schedule = owner.peek_next_training_schedule(&cancel).unwrap();
        assert_eq!(schedule.step.logical_step, 10_001);
        assert!(schedule.noise.enabled && !schedule.refinement.grows);
        assert_eq!(owner.resident_fallback_reason(&cancel).unwrap(), None);
        assert!(
            owner
                .can_execute_resident_gpu(&ctx, false, &cancel)
                .unwrap()
        );
        let second = owner
            .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        assert_eq!(second.lifecycle_logical_step, 10_002);
        assert!(owner.lifecycle.optimizer().first().is_empty());
        assert!(resident.as_ref().unwrap().retained_gpu_bytes() > 0);
        owner
            .materialize_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }

    #[test]
    fn gpu_resident_refinement_rebinds_twice_across_q1_blocks() {
        assert_gpu_resident_refinement_rebinds_twice(false, None);
    }

    #[test]
    fn gpu_device_only_refinement_rebinds_twice_and_materializes() {
        assert_gpu_resident_refinement_rebinds_twice(true, None);
    }

    #[test]
    fn c04_conditioned_device_scores_rebind_growth_across_q1_blocks() {
        for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
            assert_gpu_resident_refinement_rebinds_twice(true, Some(policy));
        }
    }

    fn assert_gpu_resident_refinement_rebinds_twice(
        discard_host_mirror: bool,
        appearance_vjp: Option<AppearanceVjpPolicy>,
    ) {
        check_refinement_rebind(discard_host_mirror, appearance_vjp, false);
    }

    #[test]
    fn c10_score_reader_keeps_batched_growth_on_split() {
        for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
            check_refinement_rebind(true, Some(policy), true);
        }
    }

    fn refinement_fixture(
        ctx: &GpuContext,
        appearance_vjp: Option<AppearanceVjpPolicy>,
    ) -> (
        TrainConfig,
        impl Fn(&TrainConfig) -> NativeModelOwnerStep + use<>,
    ) {
        let cancel = CancelToken::new();
        let mut parsed = dataset();
        let template = parsed.points.points[0].clone();
        parsed.points.points = (0..255_i32)
            .map(|index| {
                let mut point = template.clone();
                point.point3d_id = index as u64 + 1;
                point.xyz[0] += (f64::from(index % 17) - 8.0) * 0.02;
                point.xyz[1] += (f64::from(index / 17) - 7.0) * 0.02;
                point.xyz[2] += 2.0;
                point.track.clear();
                point
            })
            .collect();
        let prepared = PreparedDataset::prepare(parsed, &cancel).unwrap();
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let config = TrainConfig {
            num_iterations: 12,
            max_steps: Some(12),
            cap_max: 269,
            max_screen_size: 0.003,
            max_screen_size_clip_hardness: 1.0,
            min_init_fraction: 0.0,
            refine_every: 2,
            refine_start_iter: 0,
            refine_stop_iter: 8,
            refine_stop_num_iter: 4,
            growth_factor: 1.03,
            max_split_fraction: 1.0,
            dead_after_epochs: 0.0,
            dead_criterion: "opacity".into(),
            min_opacity: 0.0,
            quantization_level: 1,
            use_fused_proj_bwd_optim: true,
            use_ppisp: appearance_vjp.is_some(),
            use_bilateral_grid: appearance_vjp.is_some(),
            use_bilateral_grid_for_geometry: false,
            use_revised_densification: true,
            use_long_axis_split: true,
            densify_oversize_split_fraction: 0.5,
            densify_loss_map_mode: "auto".into(),
            densify_loss_map_normalize: appearance_vjp.is_none(),
            densify_loss_map_clip_quantile: if appearance_vjp.is_some() { 1.0 } else { 0.5 },
            noise_lr: 0.0,
            noise_lr_final: 0.0,
            ..owner_config()
        };
        let make_owner = move |config: &TrainConfig| {
            let mut owner = NativeModelOwnerStep::try_new(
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
            .unwrap();
            owner.enable_configured_refinement().unwrap();
            owner.model.refinement_geometry().1[0].fill(-42.0);
            owner
                .lifecycle
                .rebind_optimizer_identity(&owner.model, &cancel)
                .unwrap();
            owner
        };
        (config, make_owner)
    }

    #[test]
    fn c15_zero_noise_at_capacity_checks_relocation_before_updates() {
        use crate::{NativeTrainingWorker, NativeTrainingWorkerBackend};

        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                return;
            }
        };
        let (mut config, make_owner) = refinement_fixture(&ctx, Some(AppearanceVjpPolicy::Save));
        config.cap_max = 255;
        let cancel = CancelToken::new();
        // Both cases use zero opacity cutoff. The fixture's -42 log scale
        // alone makes one row dead. A healthy row needs only count and reset.
        for force_dead in [true, false] {
            let mut owner = make_owner(&config);
            if !force_dead {
                owner.model.refinement_geometry().1[0].fill(-3.0);
                owner
                    .lifecycle
                    .rebind_optimizer_identity(&owner.model, &cancel)
                    .unwrap();
            }
            owner.enable_deferred_optimizer_publication();
            owner.enable_batched_device_steps();
            owner.enable_device_only_scores();
            owner.enable_target_cache();
            let mut state = None;
            for _ in 0..2 {
                owner
                    .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &cancel)
                    .unwrap();
                owner.discard_resident_host_mirror();
            }
            let old = state.as_ref().unwrap().test_replay_slot();
            let frozen = old.test_device_state(&mut ctx);
            let score = old.test_score_snapshot(&mut ctx);
            let appearance = old.appearance.as_ref().unwrap();
            let planes = appearance.snapshot(&mut ctx, &cancel).unwrap();
            let sampler = owner.sampler.clone();
            let draws = owner.native_sampler.rng_draws();
            let layout = owner.model.layout();
            let dimension = 14 + layout.basis().row_floats();
            // This injected post-wait limit isolates the early rejection. The
            // tiny fixture's pending raster batch itself exceeds two slots.
            owner.next_refinement_gpu_headroom =
                force_dead.then_some((layout.count() * (5 * dimension + 6) * 4) as u64);
            let mut worker = NativeTrainingWorker::with_test_resident(owner, state);
            worker.enable_device_only_optimizer_residency();
            let step = |worker: &mut NativeTrainingWorker, ctx: &mut GpuContext| {
                worker.execute_step(NativeTrainingWorkerBackend::Gpu, Some(ctx), None, &cancel)
            };
            ctx.start_stage_timing().unwrap();
            let attempt = step(&mut worker, &mut ctx);
            let trace = ctx.finish_stage_timing().unwrap();
            let result = if force_dead {
                let error = attempt.unwrap_err();
                assert!(crate::native_resident_window::is_refinement_budget_error(
                    &error
                ));
                assert!(error.message().contains("resident refined slots"));
                assert_eq!(trace.work_counts["step_submissions"], 1);
                assert!(!trace.stages.contains_key("appearance_update"));
                assert!(!trace.work_counts.contains_key("relocation_seed"));
                assert_eq!(worker.committed_steps(), 2);
                assert_eq!(worker.owner().sampler, sampler);
                assert_eq!(worker.owner().native_sampler.rng_draws(), draws);
                assert_eq!(ctx.retained_submission_count(), 0);
                assert_eq!(ctx.pending_resource_counts().commands, 0);
                assert_eq!(old.test_device_state(&mut ctx), frozen);
                assert_eq!(old.test_score_snapshot(&mut ctx), score);
                assert_eq!(appearance.snapshot(&mut ctx, &cancel).unwrap(), planes);
                drop(old);
                step(&mut worker, &mut ctx).unwrap()
            } else {
                assert!(trace.work_counts["growth_draw_peak_words"] > 0);
                assert!(!trace.work_counts.contains_key("growth_rebind_peak_words"));
                assert!(!trace.work_counts.contains_key("refinement_new_words"));
                attempt.unwrap()
            };
            assert_eq!(result.refinement.added, 0);
            assert_eq!(result.refinement.relocated, usize::from(force_dead));
            assert_eq!(worker.committed_steps(), 3);
            assert_eq!(worker.resident_fallback_reason(), None);
        }
    }

    #[test]
    fn c15_all_dead_draws_without_relocation_and_rebinds_for_noise_or_append() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) if std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none() => {
                eprintln!("GPU unavailable: {error:?}");
                return;
            }
            Err(error) => panic!("GPU unavailable: {error:?}"),
        };
        let (base, make_owner) = refinement_fixture(&ctx, Some(AppearanceVjpPolicy::Save));
        let cancel = CancelToken::new();
        for (criterion, cutoff, world, noise, cap, fraction) in [
            ("opacity", 1.0, f32::INFINITY, 0.0, 255, 0.1),
            ("either", 1.0, f32::INFINITY, 0.0, 255, 0.1),
            ("max_weight", 1.0, f32::INFINITY, 0.0, 255, 0.75),
            ("max_weight", 1.0, f32::INFINITY, 1.0, 255, 0.1),
            ("max_weight", 1.0, f32::INFINITY, 0.0, 269, 1.0),
            ("opacity", 0.0, 1e-22, 0.0, 255, 0.1),
            ("opacity", 1.0, f32::INFINITY, 1.0, 255, 0.1),
            ("opacity", 1.0, f32::INFINITY, 0.0, 269, 0.1),
            ("opacity", 1.0, f32::INFINITY, 0.0, 269, 1.0),
        ] {
            let config = TrainConfig {
                dead_criterion: criterion.into(),
                min_opacity: cutoff,
                max_world_size: world,
                noise_lr: noise,
                noise_lr_final: noise,
                cap_max: cap,
                max_split_fraction: fraction,
                ..base.clone()
            };
            let mut owner = make_owner(&config);
            owner.enable_deferred_optimizer_publication();
            owner.enable_batched_device_steps();
            owner.enable_device_only_scores();
            owner.enable_target_cache();
            let mut state = None;
            for step in 1..=3 {
                ctx.start_stage_timing().unwrap();
                let result = owner
                    .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &cancel)
                    .unwrap();
                let trace = ctx.finish_stage_timing().unwrap();
                owner.discard_resident_host_mirror();
                if step == 3 {
                    let added = if cap == 255 { 0 } else { 7 };
                    let rebind = noise > 0.0 || added > 0;
                    assert_eq!(result.refinement.dead, 255);
                    assert_eq!(result.refinement.relocated, 0);
                    assert_eq!(result.refinement.added, added);
                    assert_eq!(trace.work_counts["relocation_seed"], 4);
                    assert_eq!(
                        trace.work_counts.contains_key("growth_rebind_peak_words"),
                        rebind
                    );
                    assert_eq!(
                        trace.work_counts.contains_key("refinement_new_words"),
                        rebind
                    );
                    assert_eq!(trace.work_counts.contains_key("append_seed"), added > 0);
                }
            }
        }
    }

    #[test]
    fn c15_invisible_upload_keeps_real_draws_and_noise_rebinds_refresh_survival() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) if std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none() => {
                eprintln!("GPU unavailable: {error:?}");
                return;
            }
            Err(error) => panic!("GPU unavailable: {error:?}"),
        };
        let (base, make_owner) = refinement_fixture(&ctx, Some(AppearanceVjpPolicy::Save));
        let cancel = CancelToken::new();
        for noise in [false, true] {
            let mut config = TrainConfig {
                cap_max: 255,
                ..base.clone()
            };
            if noise {
                config.refine_every = 1;
                config.refine_start_iter = 1;
                config.noise_lr = 1.0;
                config.noise_lr_final = 1.0;
                config.max_screen_size_clip_hardness = 1.5;
            } else {
                config.opacity_init = Some(1.0 / (1.0 + 6_f32.exp()));
                config.opacities_lr = 0.0;
                config.dead_criterion = "max_weight".into();
                config.min_opacity = 0.00247;
                config.max_batch_per_epoch = 100_000_000;
            }
            let mut owner = make_owner(&config);
            if noise {
                owner.model.refinement_geometry().1[0].fill(-35.717);
                owner
                    .lifecycle
                    .rebind_optimizer_identity(&owner.model, &cancel)
                    .unwrap();
            }
            owner.enable_deferred_optimizer_publication();
            owner.enable_batched_device_steps();
            owner.enable_device_only_scores();
            owner.enable_target_cache();
            let mut state = None;
            for step in 1..=6 {
                ctx.start_stage_timing().unwrap();
                let result = owner
                    .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &cancel)
                    .unwrap();
                let trace = ctx.finish_stage_timing().unwrap();
                owner.discard_resident_host_mirror();
                if step < 3 || (!noise && step % 2 == 0) {
                    continue;
                }
                assert_eq!(result.refinement.relocated, 0);
                assert_eq!(result.refinement.dead, usize::from(!noise));
                assert_eq!(trace.work_counts.contains_key("relocation_seed"), !noise);
                assert_eq!(
                    trace.work_counts.contains_key("growth_rebind_peak_words"),
                    noise
                );
                if noise {
                    let actual = [
                        "refinement_active_words",
                        "refinement_new_words",
                        "refinement_scratch_words",
                    ]
                    .iter()
                    .map(|&key| trace.work_counts[key])
                    .sum::<u64>();
                    assert!(trace.work_counts["growth_rebind_peak_words"] >= actual);
                    // Count and prefix each need two words for this one-block fixture.
                    let count_peak = trace.work_counts["growth_draw_peak_words"];
                    let rebind = count_peak - 4
                        + trace.work_counts["refinement_new_words"]
                        + trace.work_counts["refinement_scratch_words"];
                    assert_eq!(trace.work_counts["growth_rebind_peak_words"], rebind);
                }
            }
        }
    }

    #[test]
    fn c15_long_weight_half_life_bounds_survive_upload_reset_and_reentry() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) if std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none() => {
                eprintln!("GPU unavailable: {error:?}");
                return;
            }
            Err(error) => panic!("GPU unavailable: {error:?}"),
        };
        let (base, make_owner) = refinement_fixture(&ctx, Some(AppearanceVjpPolicy::Save));
        let cancel = CancelToken::new();
        let lr = base.opacities_lr;
        let below = 0.999_f32.next_down();
        for (half_life, save_every, criterion, threshold, opacities_lr) in [
            (20_000, 6, "max_weight", 0.999, lr),
            (1_386, 4, "max_weight", 0.999, lr),
            (20_000, 2, "either", 0.999, lr),
            (20_000, 6, "max_weight", 1.0, lr),
            (10_000, 3, "max_weight", 1.0, lr),
            (20_000, 2, "max_weight", 1.0, lr),
            (20_000, 6, "max_weight", below, 0.0),
            (20_000, 2, "max_weight", below, 0.0),
            (20_000, 4, "either", below, 0.0),
            (20_000, 3, "opacity", 0.999, 0.0),
            (20_000, 6, "max_weight", below, 0.001),
            (20_000, 2, "either", below, 1e-30),
            (20_000, 6, "opacity", 1.0_f32.next_down(), lr),
        ] {
            let config = TrainConfig {
                dead_criterion: criterion.into(),
                min_opacity: threshold,
                opacities_lr,
                max_batch_per_epoch: half_life,
                cap_max: 255,
                ..base.clone()
            };
            let mut owner = make_owner(&config);
            owner.enable_deferred_optimizer_publication();
            owner.enable_batched_device_steps();
            owner.enable_device_only_scores();
            owner.enable_target_cache();
            let mut state = None;
            for step in 1..=6 {
                let result = owner
                    .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &cancel)
                    .unwrap();
                owner.discard_resident_host_mirror();
                let published = state.as_ref().unwrap();
                let bound = published.test_weight_bound().unwrap();
                let actual = published
                    .read_score(&mut ctx, u64::MAX, &cancel)
                    .unwrap()
                    .unwrap();
                assert!(actual.max_weights().iter().all(|&weight| weight <= bound));
                assert!(bound <= 1.0, "step {step}, half-life {half_life}: {bound}");
                assert!(
                    bound <= threshold,
                    "step {step}, half-life {half_life}: {bound} > {threshold}"
                );
                if matches!(step, 3 | 5) {
                    assert_eq!(result.refinement.dead, 255);
                    assert_eq!(result.refinement.relocated, 0);
                    assert_eq!(result.refinement.added, 0);
                }
                if step < 6 && step % save_every == 0 {
                    owner
                        .materialize_resident_gpu(&mut state, &mut ctx, &cancel)
                        .unwrap();
                }
            }
        }
    }

    #[test]
    fn c15_device_only_growth_retries_only_the_complete_generation() {
        use crate::{NativeTrainingWorker, NativeTrainingWorkerBackend};

        let request = CapabilityRequest::diagnose_default();
        let mut ctx = match GpuContext::open(&request) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                return;
            }
        };
        let (mut config, make_owner) = refinement_fixture(&ctx, Some(AppearanceVjpPolicy::Save));
        config.noise_lr = 160.0;
        config.noise_lr_final = 1.6;
        let cancel = CancelToken::new();
        let mut owner = make_owner(&config);
        owner.enable_deferred_optimizer_publication();
        owner.enable_batched_device_steps();
        owner.enable_device_only_scores();
        owner.enable_target_cache();
        let mut state = None;
        for _ in 0..2 {
            owner
                .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &cancel)
                .unwrap();
            owner.discard_resident_host_mirror();
        }
        let old = state.as_ref().unwrap().test_replay_slot();
        let frozen = old.test_device_state(&mut ctx);
        let appearance = old.appearance.as_ref().unwrap();
        let planes = appearance.snapshot(&mut ctx, &cancel).unwrap();
        let score = old.test_score_snapshot(&mut ctx);
        let sampler = owner.sampler.clone();
        let draws = owner.native_sampler.rng_draws();
        let identity = owner.lifecycle.owner_fingerprint();
        let check = |owner: &NativeModelOwnerStep, ctx: &mut GpuContext| {
            assert_eq!(owner.committed_trace_steps(), 2);
            assert_eq!(owner.lifecycle.owner_fingerprint(), identity);
            assert_eq!(owner.model.layout().count(), 255);
            assert!(!owner.model.has_host_rows());
            assert_eq!(owner.sampler, sampler);
            assert_eq!(owner.native_sampler.rng_draws(), draws);
            assert_eq!(ctx.retained_submission_count(), 0);
            assert_eq!(ctx.pending_resource_counts().commands, 0);
            assert_eq!(
                ctx.resource_accounting().active_bytes(),
                old.retained_gpu_bytes()
            );
            assert_eq!(old.test_device_state(ctx), frozen);
            assert_eq!(old.test_score_snapshot(ctx), score);
            assert_eq!(appearance.snapshot(ctx, &cancel).unwrap(), planes);
        };
        owner.next_update_fault = Some(TestLossFault::GpuSubmit);
        let failure = owner
            .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &cancel)
            .unwrap_err();
        assert_eq!(failure.code(), ErrorCode::SubmitFailed);
        check(&owner, &mut ctx);
        owner.cancel_next_refinement = true;
        let failure = owner
            .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &CancelToken::new())
            .unwrap_err();
        assert_eq!(failure.code(), ErrorCode::Canceled);
        check(&owner, &mut ctx);

        owner.next_refinement_host_budget = Some(1);
        // Give the next attempt room for the draws and just one new slot.
        let layout = owner.model.layout();
        let dimension = 14 + layout.basis().row_floats();
        let one_slot = layout.count() * (5 * dimension + 6) * 4;
        owner.next_refinement_gpu_headroom = Some(one_slot as u64);
        let mut worker = NativeTrainingWorker::with_test_resident(owner, state);
        worker.enable_device_only_optimizer_residency();
        let step = |worker: &mut NativeTrainingWorker, ctx: &mut GpuContext| {
            worker.execute_step(NativeTrainingWorkerBackend::Gpu, Some(ctx), None, &cancel)
        };
        let error = step(&mut worker, &mut ctx).unwrap_err();
        assert!(crate::native_resident_window::is_refinement_budget_error(
            &error
        ));
        assert_eq!(worker.resident_fallback_reason(), None);
        check(worker.owner(), &mut ctx);
        ctx.start_stage_timing().unwrap();
        let denied = step(&mut worker, &mut ctx).unwrap_err();
        let trace = ctx.finish_stage_timing().unwrap();
        assert!(
            crate::native_resident_window::is_refinement_budget_error(&denied),
            "{denied:?}"
        );
        assert!(
            denied.message().contains("resident refined slots"),
            "{denied:?}"
        );
        assert_eq!(trace.work_counts["step_submissions"], 1);
        assert!(!trace.stages.contains_key("appearance_update"));
        assert!(!trace.work_counts.contains_key("q1_noise_rows"));
        assert!(!trace.work_counts.contains_key("relocation_seed"));
        assert_eq!(worker.resident_fallback_reason(), None);
        check(worker.owner(), &mut ctx);
        drop(old);

        let mut history = Vec::new();
        for count in [262, 262, 269] {
            ctx.start_stage_timing().unwrap();
            let result = step(&mut worker, &mut ctx).unwrap();
            let timing = ctx.finish_stage_timing().unwrap();
            assert_eq!(timing.work_counts["q1_noise_rows"], count);
            if result.refinement.added > 0 {
                let exact = [
                    "refinement_active_words",
                    "refinement_new_words",
                    "refinement_scratch_words",
                ]
                .iter()
                .map(|k| timing.work_counts[k])
                .sum::<u64>();
                assert!(timing.work_counts["growth_rebind_peak_words"] >= exact);
                assert!(timing.work_counts["growth_migration_words"] > 0);
            }
            assert!(timing.stages.contains_key("appearance_update"));
            assert!(!timing.stages.contains_key("cpu_appearance_update"));
            assert!(
                !timing
                    .work_counts
                    .contains_key("appearance_gradient_readback")
            );
            assert_eq!(worker.owner().model.layout().count() as u64, count);
            assert_eq!(worker.resident_fallback_reason(), None);
            history.push((
                result.frame_index,
                result.refinement,
                worker.owner().native_sampler.rng_draws(),
            ));
        }
        assert_eq!(history[0].1.relocated, 1);
        let sampler = worker.owner().sampler.clone();
        let generation = ctx.generation();
        ctx.inject_lost("C15 after two growth commits");
        assert_eq!(
            step(&mut worker, &mut ctx).unwrap_err().code(),
            ErrorCode::DeviceLost
        );
        ctx.reopen(&request).unwrap();
        assert_ne!(ctx.generation(), generation);
        assert_eq!(
            step(&mut worker, &mut ctx).unwrap_err().code(),
            ErrorCode::DeviceLost
        );
        assert_eq!(worker.committed_steps(), 5);
        assert_eq!(worker.owner().sampler, sampler);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);

        let mut fresh = NativeTrainingWorker::with_test_resident(make_owner(&config), None);
        fresh.enable_device_only_optimizer_residency();
        fresh.enable_device_only_scores();
        for i in 0..5 {
            let result = step(&mut fresh, &mut ctx).unwrap();
            if i >= 2 {
                assert_eq!(
                    (
                        result.frame_index,
                        result.refinement,
                        fresh.owner().native_sampler.rng_draws()
                    ),
                    history[i - 2]
                );
            }
        }
    }

    fn check_refinement_rebind(
        discard_host_mirror: bool,
        appearance_vjp: Option<AppearanceVjpPolicy>,
        request_fusion: bool,
    ) {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let (config, make_owner) = refinement_fixture(&ctx, appearance_vjp);
        let mut owner = make_owner(&config);
        let mut staged = make_owner(&config);
        let mut staged_ctx = GpuContext::open(&CapabilityRequest::diagnose_default()).unwrap();
        owner.enable_deferred_optimizer_publication();
        if request_fusion {
            owner.enable_batched_device_steps();
            owner.fusion_override = Some(crate::gpu_native_update::Fusion::Both);
        }
        let mut state: Option<ResidentState> = None;
        let mut prior_count = 255;
        let mut max_score_delta = 0.0_f32;
        for step in 0..7 {
            if step == 2 && appearance_vjp.is_none() {
                let previous = owner.lifecycle.owner_fingerprint();
                let identity = owner.lifecycle.optimizer().model_identity();
                let score = state.as_ref().unwrap().test_score_snapshot(&mut ctx);
                assert_eq!((score.1, score.2), (prior_count as u32, step as i32 - 1));
                let packed = owner
                    .quant_storage
                    .as_ref()
                    .unwrap()
                    .to_device_packed(&cancel)
                    .unwrap();
                let resources = ctx.resource_accounting().active_bytes();
                let sampler = (owner.sampler().epoch, owner.sampler().cursor);
                let device_state = state.as_ref().unwrap().test_device_state(&mut ctx);
                if discard_host_mirror {
                    owner.next_update_fault = Some(TestLossFault::GpuSubmit);
                    let failure = owner
                        .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &cancel)
                        .unwrap_err();
                    assert_eq!(failure.code(), ErrorCode::SubmitFailed);
                    assert_eq!(owner.lifecycle.owner_fingerprint(), previous);
                    assert_eq!(state.as_ref().unwrap().test_score_snapshot(&mut ctx), score);
                    assert_eq!((owner.sampler().epoch, owner.sampler().cursor), sampler);
                    assert_eq!(owner.committed_trace_steps(), step);
                    assert_eq!(ctx.resource_accounting().current_bytes, resources);
                    assert_eq!(
                        state.as_ref().unwrap().test_device_state(&mut ctx),
                        device_state
                    );
                }
                owner.next_refinement_host_budget = Some(8 << 10);
                let shortage = owner
                    .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &cancel)
                    .unwrap_err();
                assert_eq!(shortage.code(), ErrorCode::AllocationFailed);
                assert!(
                    shortage.message().contains("resident refinement requires"),
                    "{shortage}"
                );
                assert_eq!(owner.model.layout().count(), prior_count);
                assert_eq!(owner.lifecycle.owner_fingerprint(), previous);
                assert_eq!(owner.lifecycle.optimizer().model_identity(), identity);
                assert_eq!(state.as_ref().unwrap().test_score_snapshot(&mut ctx), score);
                assert_eq!((owner.sampler().epoch, owner.sampler().cursor), sampler);
                assert_eq!(owner.committed_trace_steps(), step);
                assert_eq!(
                    state.as_ref().unwrap().test_device_state(&mut ctx),
                    device_state
                );
                assert_eq!(ctx.resource_accounting().current_bytes, resources);
                owner.next_refinement_host_budget = None;
                owner.fail_next_refinement_rebind = true;
                let validation = owner
                    .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &cancel)
                    .unwrap_err();
                assert_eq!(validation.code(), ErrorCode::IntegrityMismatch);
                assert_eq!(
                    state.as_ref().unwrap().test_device_state(&mut ctx),
                    device_state
                );
                assert_eq!(owner.lifecycle.optimizer().model_identity(), identity);
                assert_eq!(state.as_ref().unwrap().test_score_snapshot(&mut ctx), score);
                assert_eq!((owner.sampler().epoch, owner.sampler().cursor), sampler);
                assert_eq!(owner.committed_trace_steps(), step);
                owner.cancel_next_refinement = true;
                let failure = owner
                    .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &CancelToken::new())
                    .unwrap_err();
                assert_eq!(failure.code(), ErrorCode::Canceled);
                assert_eq!(
                    state.as_ref().unwrap().test_device_state(&mut ctx),
                    device_state
                );
                assert_eq!(owner.lifecycle.owner_fingerprint(), previous);
                assert_eq!(owner.lifecycle.optimizer().model_identity(), identity);
                assert_eq!(state.as_ref().unwrap().test_score_snapshot(&mut ctx), score);
                assert_eq!(
                    owner
                        .quant_storage
                        .as_ref()
                        .unwrap()
                        .to_device_packed(&cancel)
                        .unwrap(),
                    packed
                );
                assert_eq!(ctx.resource_accounting().current_bytes, resources);
                assert_eq!((owner.sampler().epoch, owner.sampler().cursor), sampler);
                assert_eq!(owner.committed_trace_steps(), step);
            }
            if step == 6 {
                assert!(
                    owner
                        .peek_next_training_schedule(&cancel)
                        .unwrap()
                        .refinement
                        .grows
                );
                let score = state
                    .as_ref()
                    .unwrap()
                    .read_score(&mut ctx, u64::MAX, &cancel)
                    .unwrap()
                    .unwrap();
                assert!(score.accum().iter().any(|&lane| lane != [0.0; 2]));
                assert!(
                    score.oversize().iter().any(|&value| value > 0.0),
                    "max radius {:?}, configured limit {}",
                    state
                        .as_ref()
                        .unwrap()
                        .test_radii(&mut ctx)
                        .into_iter()
                        .reduce(f32::max),
                    owner.config.max_screen_size
                );
            }
            if let Some(policy) = appearance_vjp {
                let vjp = Some((
                    policy,
                    crate::gpu_appearance_forward::TestAppearanceFault::Observe,
                ));
                owner.q1_chain_override = Some(true);
                staged.q1_chain_override = Some(false);
                owner.next_appearance_vjp = vjp;
                staged.next_appearance_vjp = vjp;
                ctx.start_stage_timing().unwrap();
            }
            let result = owner
                .execute_resident_gpu_reusing_buffers(&mut state, &mut ctx, &cancel)
                .unwrap();
            if appearance_vjp.is_some() {
                let timing = ctx.finish_stage_timing().unwrap();
                assert_eq!(
                    timing.stages.contains_key("appearance_export_raster"),
                    step > 0
                );
                // Scoring is ongoing even between growth boundaries.
                assert!(!timing.stages.contains_key("projection_adam"));
                assert!(!timing.stages.contains_key("color_adam_pack"));
                if step > 0 {
                    assert!(
                        timing
                            .stages
                            .contains_key("projection_backward_device_raster")
                    );
                    assert!(timing.stages.contains_key("adam_update_geometry_publish"));
                    assert!(timing.stages.contains_key("adam_update_color"));
                }
            }
            let expected = staged.execute_gpu(&mut staged_ctx, &cancel).unwrap();
            assert_eq!(result.refinement, expected.refinement, "step {step}");
            assert_eq!(result.frame_indices, expected.frame_indices);
            assert_eq!(
                (result.sampler_epoch, result.sampler_cursor),
                (expected.sampler_epoch, expected.sampler_cursor)
            );
            assert_eq!(owner.lifecycle.steps(), staged.lifecycle.steps());
            assert!(owner.refinement_score.is_none());
            let actual_score = state
                .as_ref()
                .unwrap()
                .read_score(&mut ctx, u64::MAX, &cancel)
                .unwrap()
                .unwrap();
            let expected_score = staged.refinement_score.as_ref().unwrap();
            for (actual, expected) in actual_score.accum().iter().zip(expected_score.accum()) {
                assert_eq!(actual[1], expected[1]);
                let delta = (actual[0] - expected[0]).abs();
                assert!(delta.is_finite());
                if step == 0 {
                    assert!(delta <= 2e-5, "step {step}: {actual:?} vs {expected:?}");
                }
                max_score_delta = max_score_delta.max(delta);
            }
            let count = owner.model.layout().count();
            assert_eq!(
                count,
                match step {
                    0 | 1 => 255,
                    2 | 3 => 262,
                    _ => 269,
                }
            );
            let state = state.as_ref().unwrap();
            assert_eq!(
                ctx.resource_accounting().active_bytes(),
                state.retained_gpu_bytes()
            );
            assert!(ctx.resource_accounting().idle_training_bytes > 0);
            assert_eq!(result.refinement.added, count - prior_count);
            if step == 4 || (discard_host_mirror && step == 2) {
                assert_eq!(owner.quant_storage.as_ref().unwrap().layout().count, count);
                let packed = state.test_packed(&mut ctx);
                let quant = Level1QuantStorage::from_device_packed(
                    owner.quant_storage.as_ref().unwrap().layout(),
                    &packed,
                    &cancel,
                )
                .unwrap();
                assert_eq!(quant.to_device_packed(&cancel).unwrap(), packed);
                assert_eq!(owner.model.retained_host_bytes(), 0);
                assert!(owner.lifecycle.optimizer().first().is_empty());
                assert!(owner.lifecycle.optimizer().second().is_empty());
            }
            if step == 6 {
                assert_eq!(result.refinement, crate::NativeRefinementReport::default());
                assert!(actual_score.accum().iter().all(|&lane| lane == [0.0; 2]));
                assert!(actual_score.oversize().iter().all(|&value| value == 0.0));
                assert!(actual_score.max_weights().iter().any(|&value| value > 0.0));
            }
            if result.refinement.added > 0 {
                let radii = state.test_radii(&mut ctx);
                assert!(radii[..prior_count].iter().any(|&radius| radius > 0.0));
                assert!(
                    radii[prior_count..]
                        .iter()
                        .all(|radius| radius.to_bits() == 0)
                );
                assert!(
                    owner.lifecycle.optimizer().steps()[prior_count..count]
                        .iter()
                        .all(|&age| age == 0)
                );
                assert!(
                    owner.lifecycle.optimizer().visits()[prior_count..count]
                        .iter()
                        .all(|&visits| visits == 0)
                );
                assert!(actual_score.accum().iter().all(|&score| score == [0.0; 2]));
            }
            if step == 2 {
                assert_eq!(result.refinement.relocated, 1);
                let radii = state.test_radii(&mut ctx);
                assert!(radii[0] > 0.0 && radii[0] < 1e-12);
                assert_eq!(owner.lifecycle.optimizer().steps()[0], 0);
                assert_eq!(owner.lifecycle.optimizer().visits()[0], 0);
            }
            prior_count = count;
            if discard_host_mirror {
                owner.discard_resident_host_mirror();
                assert_eq!(owner.model.retained_host_bytes(), 0);
                assert!(owner.lifecycle.optimizer().first().is_empty());
                assert!(owner.lifecycle.optimizer().second().is_empty());
            }
        }
        let packed_before_exit = discard_host_mirror.then(|| {
            ctx.trim_training_buffers();
            let host_budget = owner.budgets.max_host_bytes;
            let resident = state.as_ref().unwrap();
            let bytes = resident.test_packed(&mut ctx);
            let retained = resident.retained_gpu_bytes();
            owner.budgets.max_host_bytes = 1;
            assert!(
                owner
                    .materialize_resident_gpu(&mut state, &mut ctx, &cancel)
                    .is_err()
            );
            assert_eq!(ctx.resource_accounting().current_bytes, retained);
            assert_eq!(owner.model.retained_host_bytes(), 0);
            assert_eq!(owner.lifecycle.logical_step(), 7);
            owner.budgets.max_host_bytes = host_budget;
            bytes
        });
        ctx.trim_training_buffers();
        owner
            .materialize_resident_gpu(&mut state, &mut ctx, &cancel)
            .unwrap();
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        assert_eq!(owner.lifecycle.logical_step(), 7);
        if let Some(packed) = packed_before_exit {
            assert_eq!(
                owner.model.tensors().means.len(),
                owner.model.layout().capacity()
            );
            assert_eq!(
                owner.lifecycle.optimizer().first().len(),
                owner.model.layout().capacity() * (owner.model.layout().basis().row_floats() + 14)
            );
            assert_eq!(owner.model.layout().count(), 269);
            assert_eq!(
                owner
                    .quant_storage
                    .as_ref()
                    .unwrap()
                    .to_device_packed(&cancel)
                    .unwrap(),
                packed
            );
            return;
        }
        eprintln!("Resident vs staged Metal accumulated score max delta {max_score_delta}");

        let same_count = TrainConfig {
            cap_max: 255,
            ..config.clone()
        };
        let mut owner = make_owner(&same_count);
        let mut staged = make_owner(&same_count);
        owner.enable_deferred_optimizer_publication();
        let mut state = None;
        for step in 0..3 {
            let actual = owner
                .execute_resident_gpu(&mut state, &mut ctx, &cancel)
                .unwrap();
            let expected = staged.execute_gpu(&mut staged_ctx, &cancel).unwrap();
            assert_eq!(actual.refinement, expected.refinement);
            assert_eq!(actual.refinement.added, 0);
            assert_eq!(actual.refinement.relocated, usize::from(step == 2));
            assert_eq!(owner.model.layout().count(), 255);
            assert_eq!(owner.lifecycle.steps(), staged.lifecycle.steps());
            assert_eq!(actual.frame_indices, expected.frame_indices);
        }
        owner
            .materialize_resident_gpu(&mut state, &mut ctx, &cancel)
            .unwrap();
        if owner.allows_level1_resident_publication() {
            let noisy_config = TrainConfig {
                noise_lr: 160.0,
                noise_lr_final: 1.6,
                ..config.clone()
            };
            let mut staged = make_owner(&noisy_config);
            let mut worker =
                crate::NativeTrainingWorker::with_test_resident(make_owner(&noisy_config), None);
            worker.enable_deferred_optimizer_publication();
            for logical_step in 0..4 {
                let actual = worker
                    .execute_step(
                        crate::NativeTrainingWorkerBackend::Gpu,
                        Some(&mut ctx),
                        None,
                        &cancel,
                    )
                    .unwrap();
                let expected = staged.execute_gpu(&mut staged_ctx, &cancel).unwrap();
                assert_eq!(actual.frame_indices, expected.frame_indices);
                assert_eq!(actual.refinement, expected.refinement);
                assert_eq!(worker.owner().lifecycle.steps(), staged.lifecycle.steps());
                assert_eq!(worker.owner().sampler().cursor, staged.sampler().cursor);
                assert_eq!(worker.owner().sampler().epoch, staged.sampler().epoch);
                assert_eq!(
                    worker.owner().native_sampler.rng_draws(),
                    staged.native_sampler.rng_draws()
                );
                let growing = logical_step == 2;
                assert_eq!(worker.resident_fallback_reason(), None);
                assert!(worker.retained_optimizer_device_bytes() > 0);
                assert!(worker.owner().refinement_score.is_none());
                assert_eq!(
                    worker.owner().model.layout().count(),
                    staged.model.layout().count()
                );
                if growing {
                    assert_eq!(actual.refinement.added, 7);
                }
            }
            worker.materialize_gpu_optimizer(&mut ctx, &cancel).unwrap();
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
            assert_eq!(worker.owner().model.layout().count(), 262);
            drop(worker);

            let mut owner = make_owner(&config);
            owner.enable_deferred_optimizer_publication();
            let gpu_budget = owner.budgets.max_gpu_bytes;
            assert!(owner.can_execute_resident_gpu(&ctx, true, &cancel).unwrap());
            owner.budgets.max_gpu_bytes = 1;
            assert!(!owner.can_execute_resident_gpu(&ctx, true, &cancel).unwrap());
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
            assert_eq!(owner.lifecycle.logical_step(), 0);
            owner.budgets.max_gpu_bytes = gpu_budget;
            for _ in 0..2 {
                owner
                    .execute_resident_gpu(&mut state, &mut ctx, &cancel)
                    .unwrap();
            }
            owner.next_refinement_host_budget = Some(8 << 10);
            let mut worker = crate::NativeTrainingWorker::with_test_resident(owner, state);
            let result = worker
                .execute_step(
                    crate::NativeTrainingWorkerBackend::Gpu,
                    Some(&mut ctx),
                    None,
                    &cancel,
                )
                .unwrap();
            assert_eq!(
                worker.resident_fallback_reason(),
                Some(ResidentFallbackReason::RequiresStagedRefinement)
            );
            assert_eq!(worker.retained_optimizer_device_bytes(), 0);
            assert_eq!(worker.committed_steps(), 3);
            assert_eq!(worker.owner().model.layout().count(), 262);
            assert_eq!(result.refinement.added, 7);
        }
    }

    fn assert_configured_refinement_growth(quantization_level: i32) {
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let initial = prepared.dataset().points.num();
        let config = TrainConfig {
            cap_max: (initial * 2) as i32,
            refine_every: 1,
            refine_start_iter: 0,
            refine_stop_iter: 3,
            refine_stop_num_iter: 4,
            growth_factor: 2.0,
            max_split_fraction: 1.0,
            dead_after_epochs: 0.0,
            dead_criterion: "either".into(),
            min_opacity: 0.0,
            quantization_level,
            use_fused_proj_bwd_optim: quantization_level == 1,
            use_ppisp: false,
            use_bilateral_grid: false,
            use_bilateral_grid_for_geometry: false,
            use_revised_densification: true,
            use_long_axis_split: true,
            densify_oversize_split_fraction: 0.5,
            densify_loss_map_mode: "auto".into(),
            densify_loss_map_normalize: quantization_level == 1,
            densify_loss_map_clip_quantile: if quantization_level == 1 { 0.5 } else { 1.0 },
            noise_lr: 160.0,
            noise_lr_final: 1.6,
            ..owner_config()
        };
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
        owner.enable_configured_refinement().unwrap();
        let step = owner.execute_cpu(None, &cancel).unwrap();
        assert_eq!(step.refinement, crate::NativeRefinementReport::default());
        assert_eq!(owner.model().layout().count(), initial);
        assert!(owner.refinement_score.is_some());
        assert!(owner.published_raw_score_map().is_some());
        assert!(owner.published_raw_raster_score().is_none());
        let fingerprint = owner.lifecycle().owner_fingerprint();
        let means = owner.model().tensors().means.to_vec();
        let score = owner.refinement_score.clone();
        let packed = owner
            .quant_storage
            .as_ref()
            .map(|storage| storage.sh_adam_packed().to_vec());
        let sampler = (owner.sampler().epoch, owner.sampler().cursor);
        owner.cancel_next_refinement = true;
        let failed = owner.execute_cpu(None, &cancel).unwrap_err();
        assert_eq!(failed.code(), ErrorCode::Canceled);
        assert_eq!(owner.lifecycle().owner_fingerprint(), fingerprint);
        assert_eq!(owner.model().tensors().means, means);
        assert_eq!(owner.refinement_score, score);
        assert_eq!(
            owner
                .quant_storage
                .as_ref()
                .map(|storage| storage.sh_adam_packed()),
            packed.as_deref()
        );
        assert_eq!((owner.sampler().epoch, owner.sampler().cursor), sampler);
        assert_eq!(owner.committed_trace_steps(), 1);
        let retry = CancelToken::new();
        let step = owner.execute_cpu(None, &retry).unwrap();
        assert_eq!(step.refinement.added, initial);
        assert_eq!(step.refinement.relocated, 0);
        assert_eq!(owner.model().layout().count(), initial * 2);
        if let Some(storage) = &owner.quant_storage {
            assert_eq!(storage.layout().count, initial * 2);
            for row in initial..initial * 2 {
                assert_eq!(storage.decode_sh_adam_g1g2(row, 0).unwrap(), (0.0, 0.0));
            }
        }
        assert!(
            owner.lifecycle().steps()[initial..]
                .iter()
                .all(|age| *age == 0)
        );
        assert!(
            owner
                .refinement_score
                .as_ref()
                .unwrap()
                .accum()
                .iter()
                .all(|value| *value == [0.0; 2])
        );
        let step = owner.execute_cpu(None, &retry).unwrap();
        assert_eq!(step.refinement.added, 0);
        assert_eq!(owner.model().layout().count(), initial * 2);
        assert!(
            owner.lifecycle().steps()[initial..]
                .iter()
                .all(|age| *age >= 1)
        );
        owner.execute_cpu(None, &retry).unwrap();
        assert!(owner.refinement_score.is_none());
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
    fn gpu_level1_resident_hard_clip_with_appearance_retries_and_materializes() {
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
        let mut parsed = dataset();
        for point in &mut parsed.points.points {
            point.xyz[2] += 2.0;
        }
        let prepared = PreparedDataset::prepare(parsed, &cancel).unwrap();
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let config = TrainConfig {
            quantization_level: 1,
            use_fused_proj_bwd_optim: true,
            use_ppisp: true,
            use_bilateral_grid: true,
            use_bilateral_grid_for_geometry: false,
            load_depths: false,
            load_normals: false,
            refine_every: 0,
            noise_lr: 0.0,
            noise_lr_final: 0.0,
            max_world_size: 0.1,
            ..owner_config()
        };
        let make_owner = || {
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
        let mut staged = make_owner();
        let mut device = make_owner();
        staged.enable_configured_refinement().unwrap();
        device.enable_configured_refinement().unwrap();
        device.enable_deferred_optimizer_publication();
        let count = device.model.layout().count();
        let world_cap = (config.max_world_size * device.train_frame_scale).ln();
        assert!(
            device.model.tensors().scales_log[..count]
                .iter()
                .flat_map(|scale| scale.iter())
                .any(|&scale| scale > world_cap)
        );
        let mut resident = None;
        let first = device
            .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        let retained = ctx.resource_accounting().current_bytes;
        assert!(retained > 0);
        assert!(
            device.model.tensors().scales_log[..count]
                .iter()
                .flat_map(|scale| scale.iter())
                .all(|&scale| scale <= world_cap)
        );
        let appearance = device.appearance().unwrap();
        let ppisp = appearance.ppisp_params.clone();
        let grid = appearance.grid.clone();
        let fingerprint = device.lifecycle.owner_fingerprint();
        device.next_update_fault = Some(TestLossFault::Cancel);
        assert!(
            device
                .execute_resident_gpu(&mut resident, &mut ctx, &CancelToken::new())
                .is_err()
        );
        assert_eq!(device.committed_trace_steps(), 1);
        assert_eq!(device.lifecycle.owner_fingerprint(), fingerprint);
        assert_eq!(device.appearance().unwrap().ppisp_params, ppisp);
        assert_eq!(device.appearance().unwrap().grid, grid);
        assert_eq!(ctx.resource_accounting().current_bytes, retained);
        let second = device
            .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        device
            .materialize_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        let third = device
            .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        device
            .materialize_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        for actual in [first, second, third] {
            let expected = staged.execute_gpu(&mut ctx, &cancel).unwrap();
            assert_eq!(actual.frame_indices, expected.frame_indices);
            assert!((actual.loss_value - expected.loss_value).abs() < 1e-4);
        }
        assert_eq!(device.lifecycle.steps(), staged.lifecycle.steps());
        for (actual, expected) in device.model.tensors().scales_log[..count]
            .iter()
            .zip(&staged.model.tensors().scales_log[..count])
        {
            for (&actual, &expected) in actual.iter().zip(expected.iter()) {
                assert!(actual <= world_cap && (actual - expected).abs() <= 1e-4);
            }
        }
    }

    #[test]
    fn gpu_device_only_scores_match_host_score_update() {
        let mut host_ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                return;
            }
        };
        let mut device_ctx = GpuContext::open(&CapabilityRequest::diagnose_default()).unwrap();
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let gpu = GpuCapabilitySnapshot::from_device_report(host_ctx.report().unwrap());
        let config = TrainConfig {
            use_ppisp: false,
            use_bilateral_grid: false,
            use_bilateral_grid_for_geometry: false,
            refine_every: 0,
            ..owner_config()
        };
        let make_owner = || {
            let mut owner = NativeModelOwnerStep::try_new(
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
            .unwrap();
            let count = owner.model.layout().count();
            let (_, scales, _, _) = owner.model.refinement_geometry();
            for scale in &mut scales[..count] {
                scale.x += 0.3;
                scale.y -= 0.2;
            }
            owner
                .lifecycle
                .rebind_optimizer_identity(&owner.model, &cancel)
                .unwrap();
            owner.enable_deferred_optimizer_publication();
            owner
        };
        let mut host = make_owner();
        let mut device = make_owner();
        let mut host_state = None;
        let mut device_state = None;
        host.execute_resident_gpu(&mut host_state, &mut host_ctx, &cancel)
            .unwrap();
        device
            .execute_resident_gpu(&mut device_state, &mut device_ctx, &cancel)
            .unwrap();
        device.enable_device_only_scores();
        let prior = device_state.as_ref().unwrap().test_rows(&mut device_ctx);
        let prior_score = device.published_raw_score_map().unwrap().to_vec();
        device.next_update_fault = Some(TestLossFault::Cancel);
        let error = device
            .execute_resident_gpu(&mut device_state, &mut device_ctx, &CancelToken::new())
            .unwrap_err();
        assert_eq!(error.code(), ErrorCode::Canceled);
        assert_eq!(device.committed_trace_steps(), 1);
        assert_eq!(device.published_raw_score_map().unwrap(), prior_score);
        assert_eq!(
            device_state.as_ref().unwrap().test_rows(&mut device_ctx),
            prior
        );

        let host_before = host_ctx.work_counters();
        let device_before = device_ctx.work_counters();
        let expected = host
            .execute_resident_gpu(&mut host_state, &mut host_ctx, &cancel)
            .unwrap();
        let actual = device
            .execute_resident_gpu(&mut device_state, &mut device_ctx, &cancel)
            .unwrap();
        let host_work = host_ctx.work_counters().since(host_before);
        let device_work = device_ctx.work_counters().since(device_before);
        assert_eq!(actual.frame_indices, expected.frame_indices);
        assert!((actual.loss_value - expected.loss_value).abs() < 1e-5);
        assert!(host.published_raster_score().is_some());
        assert!(device.published_raw_score_map().is_none());
        assert!(device.published_raster_score().is_none());
        assert_eq!(device_work.submissions + 1, host_work.submissions);
        assert_eq!(device_work.waits + 1, host_work.waits);
        assert_eq!(device_work.readback_maps + 1, host_work.readback_maps);
        assert!(device_work.readback_bytes < host_work.readback_bytes);
        let host_rows = host_state.as_ref().unwrap().test_rows(&mut host_ctx);
        let device_rows = device_state.as_ref().unwrap().test_rows(&mut device_ctx);
        let (host_words, host_remainder) = host_rows.as_chunks::<4>();
        let (device_words, device_remainder) = device_rows.as_chunks::<4>();
        assert!(host_remainder.is_empty() && device_remainder.is_empty());
        assert_eq!(host_words.len(), device_words.len());
        for (index, (&expected, &actual)) in host_words.iter().zip(device_words).enumerate() {
            let expected = f32::from_le_bytes(expected);
            let actual = f32::from_le_bytes(actual);
            assert!(
                expected.to_bits() == actual.to_bits() || (expected - actual).abs() <= 2e-5,
                "word {index}: {expected} != {actual}"
            );
        }
    }

    #[test]
    fn gpu_resident_window_retries_and_resumes_staged_owner() {
        use spirula_render::{GpuViewColor, ViewColorInput, ViewColorOptions};

        let mut staged_ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU unavailable: {error:?}"
                );
                return;
            }
        };
        let mut ctx = GpuContext::open(&CapabilityRequest::diagnose_default()).unwrap();
        let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
        let cancel = CancelToken::new();
        let prepared = PreparedDataset::prepare(dataset(), &cancel).unwrap();
        let config = TrainConfig {
            use_ppisp: false,
            use_bilateral_grid: false,
            use_bilateral_grid_for_geometry: false,
            refine_every: 0,
            ..owner_config()
        };
        let make_owner = || {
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
        let mut staged = make_owner();
        let mut resumed = make_owner();
        resumed.enable_deferred_optimizer_publication();
        for owner in [&mut staged, &mut resumed] {
            let optimizer = owner.lifecycle.optimizer_mut();
            let mut ages = optimizer.steps().to_vec();
            ages[0] = 6;
            optimizer.commit_resident_identity(optimizer.model_identity(), &ages);
        }
        let mut resident = None;
        let first = resumed
            .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        let staged_first = staged.execute_gpu(&mut staged_ctx, &cancel).unwrap();
        assert_eq!(first.frame_index, staged_first.frame_index);
        let first_score = resumed.published_raster_score().unwrap().to_vec();
        let retained = ctx.resource_accounting().current_bytes;
        assert!(retained > 0);
        let model_before = format!("{:?}", resumed.model);
        let sampler_before = resumed.sampler.clone();
        let life_before = resumed.lifecycle.owner_fingerprint();
        for invalid_source in ["projection", "radius", "color"] {
            let mut probe = if resumed.sampler.remaining() == 0 {
                resumed
                    .native_sampler
                    .prepare_next_epoch(resumed.sampler_host_peak, &cancel)
                    .unwrap()
                    .1
            } else {
                resumed.sampler.clone()
            };
            let frame = resumed.loader.next(&mut probe, Some(&cancel)).unwrap();
            let host_left = resumed.budgets.max_host_bytes
                - resumed.retained_step_owner_bytes().unwrap()
                - resumed.graph_stage_loader_live_bytes(&frame).unwrap();
            let mut stage = resumed
                .differentiate_native_frame(
                    Some(&mut ctx),
                    &frame,
                    host_left,
                    true,
                    resident.as_ref(),
                    &cancel,
                )
                .unwrap();
            let projection = stage.queued_projection.as_ref().unwrap();
            assert!(stage.grad.means.is_empty());
            let count = resumed.model.layout().count();
            let identity = resumed.lifecycle.optimizer().model_identity();
            let radii = stage.device_radii.as_ref().unwrap();
            assert!(stage.radii.is_empty());
            assert!(radii.binding(&ctx, count + 1, identity).is_err());
            let (radius_buffer, radius_bytes) = radii.binding(&ctx, count, identity).unwrap();
            assert_eq!(radius_bytes, count as u64 * 4);
            assert!(projection.binding(&ctx, count + 1, identity).is_err());
            let (buffer, _) = projection.binding(&ctx, count, identity).unwrap();
            match invalid_source {
                "projection" => ctx.upload_buffer(buffer, 15 * 4, &1u32.to_le_bytes()),
                "radius" => ctx.upload_buffer(radius_buffer, 0, &f32::INFINITY.to_le_bytes()),
                _ => {
                    let color = stage.queued_colors.as_ref().unwrap().last().unwrap();
                    ctx.upload_buffer(
                        color.output(),
                        color.output_bytes() - 4,
                        &f32::INFINITY.to_le_bytes(),
                    )
                }
            }
            .unwrap();
            let (_, mut config) = resumed.consume_training_schedule(1, &cancel).unwrap();
            config.zero_grad = true;
            let before = ctx.work_counters();
            let failure = ResidentState::update(
                &mut resident,
                &mut ctx,
                0,
                &mut resumed.model,
                &mut resumed.lifecycle,
                &mut stage.grad,
                stage.queued_colors.as_deref(),
                stage.queued_projection.as_ref().map(|p| (p, stage.fusion)),
                &stage.radii,
                stage.device_radii.as_ref(),
                true,
                None,
                None,
                None,
                config,
                NativeUpdateBudget {
                    max_host_bytes: stage.update_host,
                    max_gpu_bytes: resumed.budgets.max_gpu_bytes,
                },
                None,
                None,
                &cancel,
            )
            .unwrap_err();
            assert!(
                failure
                    .to_string()
                    .contains("readback integrity mismatch at source")
            );
            let work = ctx.work_counters().since(before);
            assert_eq!(work.readback_bytes, 4);
            if !config.color_trust
                && ctx
                    .report()
                    .unwrap()
                    .device_limits
                    .max_storage_buffers_per_shader_stage
                    >= 5
            {
                let chunks = stage.queued_colors.as_ref().unwrap().len() as u64;
                assert_eq!(work.upload_bytes, 128 * (chunks + 1));
            }
        }
        assert_eq!(resumed.lifecycle.owner_fingerprint(), life_before);
        assert_eq!(ctx.resource_accounting().current_bytes, retained);
        for fault in [
            TestLossFault::Cancel,
            TestLossFault::GpuSubmit,
            TestLossFault::GpuTimeout,
        ] {
            resumed.next_update_fault = Some(fault);
            assert!(
                resumed
                    .execute_resident_gpu(&mut resident, &mut ctx, &CancelToken::new())
                    .is_err()
            );
            ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
                .unwrap();
            assert_eq!(format!("{:?}", resumed.model), model_before);
            assert_eq!(resumed.sampler, sampler_before);
            assert_eq!(resumed.lifecycle.owner_fingerprint(), life_before);
            assert_eq!(resumed.trace.committed_step(), 1);
            assert_eq!(ctx.resource_accounting().current_bytes, retained);
            assert_eq!(resumed.published_raster_score().unwrap(), first_score);
        }
        let before = ctx.work_counters();
        let staged_before = staged_ctx.work_counters();
        let second = resumed
            .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        let staged_second = staged.execute_gpu(&mut staged_ctx, &cancel).unwrap();
        assert_eq!(format!("{:?}", resumed.model), model_before);
        let resident_work = ctx.work_counters().since(before);
        let staged_work = staged_ctx.work_counters().since(staged_before);
        let layout = staged.model.layout();
        let dimension = (14 + layout.basis().row_floats()) as u64;
        let count = layout.count() as u64;
        assert!(layout.capacity() > layout.count());
        let staged_pack = layout.capacity() as u64 * (4 * dimension + 4) * 4;
        assert!(
            staged_work.upload_bytes - resident_work.upload_bytes
                >= staged_pack - count * 8 - 128 - count * (dimension - 14) * 4
        );
        assert!(
            staged_work.readback_bytes - resident_work.readback_bytes
                >= staged_pack - count * 8 + count * (31 + dimension - 14) * 4
        );
        assert_eq!(resident_work.submissions + 8, staged_work.submissions);
        assert_eq!(resident_work.waits + 8, staged_work.waits);
        assert_eq!(resident_work.readback_maps + 9, staged_work.readback_maps);
        assert_eq!(second.frame_indices, staged_second.frame_indices);
        assert!((second.loss_value - staged_second.loss_value).abs() < 1e-5);
        let published = resumed.published_raw_raster_score().unwrap();
        assert_eq!(published.source_logical_step(), 1);
        assert_eq!(published.frame_indices(), second.frame_indices);
        for (actual, expected) in published
            .scores()
            .iter()
            .zip(staged.published_raster_score().unwrap())
        {
            assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
        }
        let third = resumed
            .execute_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        let staged_third = staged.execute_gpu(&mut staged_ctx, &cancel).unwrap();
        assert_eq!(third.frame_indices, staged_third.frame_indices);
        assert!((third.loss_value - staged_third.loss_value).abs() < 1e-5);
        assert_eq!(format!("{:?}", resumed.model), model_before);
        ctx.inject_next_map_deadline();
        assert!(
            resumed
                .materialize_resident_gpu(&mut resident, &mut ctx, &cancel)
                .is_err()
        );
        assert_eq!(ctx.resource_accounting().current_bytes, retained);
        resumed
            .materialize_resident_gpu(&mut resident, &mut ctx, &cancel)
            .unwrap();
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        assert_eq!(resumed.sampler, staged.sampler);
        assert_eq!(resumed.lifecycle.steps(), staged.lifecycle.steps());
        assert_eq!(
            resumed.lifecycle.optimizer().visits(),
            staged.lifecycle.optimizer().visits(),
        );
        let fourth = resumed.execute_gpu(&mut ctx, &cancel).unwrap();
        let staged_fourth = staged.execute_gpu(&mut staged_ctx, &cancel).unwrap();
        assert_eq!(fourth.frame_indices, staged_fourth.frame_indices);
        assert!((fourth.loss_value - staged_fourth.loss_value).abs() < 1e-5);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);

        let mut staged = make_owner();
        let mut resumed = make_owner();
        let layout = staged.model.layout();
        let mut radii = vec![0.0; layout.capacity()];
        radii[..layout.count()].fill(0.125);
        let compare_state = |resumed: &NativeModelOwnerStep, staged: &NativeModelOwnerStep| {
            let actual = resumed.lifecycle.optimizer();
            let expected = staged.lifecycle.optimizer();
            assert_eq!(
                resumed.lifecycle.logical_step(),
                staged.lifecycle.logical_step()
            );
            assert_eq!(actual.steps(), expected.steps());
            assert_eq!(actual.visits(), expected.visits());
            for (field, actual, expected) in [
                ("first moments", actual.first(), expected.first()),
                ("second moments", actual.second(), expected.second()),
                ("scores", actual.scores(), expected.scores()),
                (
                    "opacities",
                    resumed.model.tensors().opacities_logit,
                    staged.model.tensors().opacities_logit,
                ),
                (
                    "SH coefficients",
                    resumed.model.tensors().features_sh,
                    staged.model.tensors().features_sh,
                ),
            ] {
                assert_eq!(actual.len(), expected.len());
                for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() <= 1e-7 + 1e-7 * expected.abs(),
                        "step {} {field}[{index}]: actual={actual}, staged={expected}",
                        resumed.lifecycle.logical_step(),
                    );
                }
            }
            let actual = resumed.model.tensors();
            let expected = staged.model.tensors();
            for (actual, expected) in [
                (actual.means, expected.means),
                (actual.scales_log, expected.scales_log),
                (actual.features_dc, expected.features_dc),
            ] {
                for (actual, expected) in actual.iter().zip(expected) {
                    assert!((actual - expected).norm() <= 1e-7);
                }
            }
            for (actual, expected) in actual.quats_wxyz.iter().zip(expected.quats_wxyz) {
                for (actual, expected) in actual.iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() <= 1e-7,
                        "step {} quaternion component: actual={actual}, staged={expected}",
                        resumed.lifecycle.logical_step(),
                    );
                }
            }
        };
        for step in 1..=3 {
            let (_, mut config) = staged.consume_training_schedule(1, &cancel).unwrap();
            config.zero_grad = true;
            let bind = |model: &ReferenceSplatModel| {
                NativeModelGradients::bind_raw(
                    model.tensors(),
                    layout.count(),
                    layout.basis(),
                    layout.color_space(),
                    staged.model.tensors(),
                    1 << 20,
                    &cancel,
                )
                .unwrap()
            };
            let mut staged_grad = bind(&staged.model);
            let mut resident_grad = bind(&resumed.model);
            let budget = NativeUpdateBudget::default();
            let mut chunks = Vec::new();
            if step == 2 {
                let stride = layout.basis().row_floats();
                let columns = vec![0.02; stride];
                let input = ViewColorInput {
                    basis: layout.basis().activate_sh(1),
                    direction: Vector3::new(0.3, -0.2, 2.0),
                    dc: Vector3::new(0.4, -0.1, 0.2),
                    row: &columns,
                    upstream: Vector3::new(0.1, 0.02, -0.04),
                };
                let options = ViewColorOptions::default();
                let (color, _) =
                    GpuViewColor::run(&mut staged_ctx, vec![Some(input)], options, &cancel)
                        .unwrap();
                staged_grad.features_dc.fill(Vector3::zeros());
                staged_grad.features_sh.fill(0.0);
                staged_grad.means[0] += color[0].direction_gradient;
                staged_grad.features_dc[0] = color[0].dc_gradient;
                staged_grad.features_sh[..stride].copy_from_slice(&color[0].row_gradient[..stride]);
                resident_grad.features_dc.clear();
                resident_grad.features_sh.clear();
                let retained = ctx.resource_accounting().current_bytes;
                assert!(ResidentState::color_batch_fits(
                    &ctx,
                    &resumed.model,
                    budget.max_gpu_bytes,
                    false,
                ));
                assert!(!ResidentState::color_batch_fits(
                    &ctx,
                    &resumed.model,
                    retained,
                    false,
                ));
                let encode = |ctx: &mut GpuContext| {
                    let mut chunks = vec![
                        GpuViewColor::encode_chunk(
                            ctx,
                            vec![Some(input)],
                            stride,
                            options,
                            &cancel,
                        )
                        .unwrap(),
                    ];
                    if layout.count() > 1 {
                        chunks.push(
                            GpuViewColor::encode_chunk(
                                ctx,
                                vec![None; layout.count() - 1],
                                stride,
                                options,
                                &cancel,
                            )
                            .unwrap(),
                        );
                    }
                    chunks
                };
                let invalid = encode(&mut ctx);
                ctx.upload_buffer(invalid[0].output(), 0, &f32::INFINITY.to_le_bytes())
                    .unwrap();
                let life_before = resumed.lifecycle.owner_fingerprint();
                let before = ctx.work_counters();
                assert!(
                    ResidentState::update(
                        &mut resident,
                        &mut ctx,
                        0,
                        &mut resumed.model,
                        &mut resumed.lifecycle,
                        &mut resident_grad,
                        Some(&invalid),
                        None,
                        &radii,
                        None,
                        true,
                        None,
                        None,
                        None,
                        config,
                        budget,
                        None,
                        None,
                        &cancel,
                    )
                    .is_err()
                );
                assert_eq!(ctx.work_counters().since(before).readback_bytes, 4);
                drop(invalid);
                assert_eq!(resumed.lifecycle.owner_fingerprint(), life_before);
                assert_eq!(resumed.lifecycle.logical_step(), 1);
                assert_eq!(ctx.resource_accounting().current_bytes, retained);
                chunks = encode(&mut ctx);
            }
            staged
                .update_lifecycle_gpu(
                    &mut staged_ctx,
                    &mut staged_grad,
                    &radii,
                    config,
                    budget,
                    &cancel,
                )
                .unwrap();
            if step <= 2 {
                let before = ctx.work_counters();
                ResidentState::update(
                    &mut resident,
                    &mut ctx,
                    0,
                    &mut resumed.model,
                    &mut resumed.lifecycle,
                    &mut resident_grad,
                    (step == 2).then_some(chunks.as_slice()),
                    None,
                    &radii,
                    None,
                    true,
                    None,
                    None,
                    None,
                    config,
                    budget,
                    None,
                    None,
                    &cancel,
                )
                .unwrap();
                if step == 2 {
                    let work = ctx.work_counters().since(before);
                    assert_eq!(
                        (work.submissions, work.waits, work.readback_maps),
                        (1, 1, 1)
                    );
                    assert_eq!(work.readback_bytes, 4);
                    assert_ne!(
                        resumed.lifecycle.optimizer().visits(),
                        staged.lifecycle.optimizer().visits(),
                    );
                    drop(chunks);
                    resumed
                        .materialize_resident_gpu(&mut resident, &mut ctx, &cancel)
                        .unwrap();
                    compare_state(&resumed, &staged);
                }
            } else {
                resumed
                    .update_lifecycle_gpu(
                        &mut ctx,
                        &mut resident_grad,
                        &radii,
                        config,
                        budget,
                        &cancel,
                    )
                    .unwrap();
                compare_state(&resumed, &staged);
            }
        }
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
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
        config.use_ppisp = false;
        config.use_bilateral_grid = false;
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
    fn backward_max_host_rejects_one_byte_below_actual_plus_additional() {
        // FT3 public max_host is total including saved forward. Internally:
        // scratch_bound = peak - retained_bound; scratch_limit = max_host - actual.
        let actual = 3_000u64;
        let retained_bound = 3_500u64;
        let peak_including_bound = 10_000u64;
        let additional = peak_including_bound - retained_bound;
        let reject = actual + additional - 1;
        let admit = actual + additional;
        assert!(
            reject.saturating_sub(actual) < additional,
            "one byte below actual+additional must fail scratch admission"
        );
        assert!(
            admit.saturating_sub(actual) >= additional,
            "exact actual+additional must cover scratch_bound"
        );
        assert!(
            actual < retained_bound,
            "live forward may be below retained bound"
        );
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
        let tight = owner
            .loss_stage_host_left_after_cache_reclaim(
                false,
                live_copies,
                &frame,
                false,
                false,
                &mut host_left,
                &cancel,
            )
            .unwrap_err();
        assert_eq!(tight.code(), ErrorCode::AllocationFailed);
        assert_eq!(host_left, initial);
        assert_eq!(owner.loader.metrics().cache_bytes, before);
        let loss_budget = owner
            .loss_stage_host_left_after_cache_reclaim(
                true,
                live_copies,
                &frame,
                false,
                false,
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
        let camera = camera_from_frame(owner.dataset(), &frame, 1).unwrap();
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
                    .differentiate_native_frame(Some(&mut ctx), &frame, 1, false, None, &token)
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
