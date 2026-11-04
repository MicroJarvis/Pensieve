//! Narrow application-facing native model-owner training-step adapter.
//!
//! Owns [`ReferenceSplatModel`] + [`NativeFp32StepLifecycle`] and runs one
//! prepared RGB frame through forward → RGB loss → backward → lifecycle
//! pre-step update. Opt-in [`SamplerTraceBoundary`] records issue/complete/
//! consume/commit; the default [`crate::TrainingWorker`] path is unchanged.
use crate::{
    BoundedSamplerTraceSink, CompletionPolicy, NativeDefaultLossFingerprint,
    NativeDefaultLossWeights, NativeDeviceBias, NativeFp32StepLifecycle, NativeUpdateBudget,
    ReferenceSplatModel, SamplerScheduleAdmit, SamplerTraceBoundary, TrainPlan,
    native_default_loss_cpu, native_default_loss_gpu,
    resolve_admitted_native_fp32_update_with_lifecycle, resolve_native_default_loss_weights,
};
use spirula_core::{
    CameraModel, CameraPose, CancelToken, ContextKey, DomainError, ErrorCode, LoadedTrainConfig,
    Mat3, OpenCvDistortion, PinholeCamera, TrainConfig,
};
use spirula_gpu::GpuContext;
use spirula_io::{
    BoundedDatasetLoader, BoundedLoaderConfig, LoadedRgbFrame, ParsedDataset, PreparedDataset,
    SamplerState,
};
use spirula_render::{NativeRenderOptions, NativeRenderRequest, NativeRenderer, RenderThresholds};

/// Versioned contract label for this adapter (not a TrainPlan schema).
pub const NATIVE_MODEL_OWNER_STEP_CONTRACT: &str = "native-model-owner-step-v1";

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
    pub frame_index: usize,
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
    loader: BoundedDatasetLoader,
    model: ReferenceSplatModel,
    lifecycle: NativeFp32StepLifecycle,
    sampler: SamplerState,
    trace: SamplerTraceBoundary,
    sink: BoundedSamplerTraceSink,
    budgets: NativeModelOwnerBudgets,
    thresholds: RenderThresholds,
    loss_weights: NativeDefaultLossWeights,
    loss_fingerprint: NativeDefaultLossFingerprint,
    /// Last committed raw densify/score map (unprocessed; power/normalize not applied).
    published_raw_score_map: Option<Vec<f32>>,
    published_raw_score: crate::ResolvedRawScoreMap,
    /// Last consumed per-source densify accum_weight (from raster score seam).
    published_raster_score: Option<Vec<f32>>,
    published_raster_score_mode: Option<spirula_render::DensifyAccumMode>,
    /// cfg(test)-only: plain blur0 ablation that intentionally diverges from
    /// plan.config. Never compiled into production builds.
    #[cfg(test)]
    loss_ablation_active: bool,
    #[cfg(test)]
    next_loss_fault: Option<TestLossFault>,
    train_frame_scale: f32,
    /// Optional one-shot sink used only for the next commit admission (tests).
    next_commit_admit_sink: Option<BoundedSamplerTraceSink>,
}

impl NativeModelOwnerStep {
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
        plan.verify_digest()?;
        crate::plan::validate_loaded_plan(&plan)?;
        // Cross-check supplied config against the admitted plan.config payload
        // before any model/lifecycle initialization. A valid plan that admits
        // default L1+.2 blur must not silently run under a mismatched L2-only
        // owner TrainConfig (or the reverse).
        let plan_loaded = LoadedTrainConfig::parse(&plan.config).map_err(|e| {
            err(
                e.code(),
                "plan.config",
                format!("admitted plan config parse failed: {e}"),
            )
        })?;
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
        for &index in &prepared.dataset().split.train {
            let frame = &prepared.dataset().frames[index];
            loss_weights.validate_for_shape(frame.width, frame.height)?;
        }
        let model_budget = budgets.max_host_bytes.saturating_sub(1 << 20).max(1 << 20);
        let model = ReferenceSplatModel::initialize(
            &prepared.dataset().points,
            &config,
            model_budget,
            cancel,
        )?;
        let life_budget = budgets
            .max_host_bytes
            .saturating_sub(model.retained_host_bytes())
            .max(64 << 10);
        let lifecycle = NativeFp32StepLifecycle::fresh(&model, life_budget, cancel)?;
        let loader = BoundedDatasetLoader::new_prepared(prepared.clone(), loader)?;
        let sampler = loader.new_sampler()?;
        let trace = SamplerTraceBoundary::new(SamplerScheduleAdmit {
            completion: CompletionPolicy::IssueOrdered,
            train_batch_size: 1,
            divisor: 1,
            deficit_sampling: false,
            has_resolution_stages: false,
        })?;
        let sink = BoundedSamplerTraceSink::try_new(256, 4 << 20)?;
        let retained = model
            .retained_host_bytes()
            .checked_add(lifecycle.retained_host_bytes()?)
            .and_then(|v| v.checked_add(sink.retained_host_bytes()))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "owner retained host bytes overflow",
                )
            })?;
        if retained >= budgets.max_host_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "model/lifecycle/trace leave no step host budget",
            ));
        }
        Ok(Self {
            plan,
            config,
            prepared_digest: prepared.identity().digest.clone(),
            loader,
            model,
            lifecycle,
            sampler,
            trace,
            sink,
            budgets,
            thresholds: RenderThresholds {
                alpha_cutoff: 1.0 / 255.0,
                ..Default::default()
            },
            loss_weights,
            loss_fingerprint,
            published_raw_score_map: None,
            published_raw_score: loss_weights.raw_score,
            published_raster_score: None,
            published_raster_score_mode: None,
            #[cfg(test)]
            loss_ablation_active: false,
            #[cfg(test)]
            next_loss_fault: None,
            train_frame_scale: 1.0,
            next_commit_admit_sink: None,
        })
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
        self.published_raster_score.as_deref()
    }

    pub fn published_raster_score_mode(&self) -> Option<spirula_render::DensifyAccumMode> {
        self.published_raster_score_mode
    }

    /// Consume the owner-published raw score map through a saved forward state
    /// into per-source densify accum_weight. Does not alter model gradients.
    /// On failure the prior raster-score publication is retained.
    pub fn consume_published_raw_raster_score_cpu(
        &mut self,
        state: &spirula_render::TrainingForwardState,
        mode: spirula_render::DensifyAccumMode,
        options: spirula_render::RasterScoreOptions,
        cancel: &CancelToken,
    ) -> Result<&[f32], DomainError> {
        cancel.check()?;
        let map = self.published_raw_score_map.as_deref().ok_or_else(|| {
            err(
                ErrorCode::InvalidState,
                "published_raw_score_map",
                "no published raw score map to consume",
            )
        })?;
        let out = spirula_render::CpuRasterScore::run(
            state,
            map,
            mode,
            spirula_render::ScoreMapIdentity::PublishedRaw,
            options,
            cancel,
        )?;
        self.publish_raster_score(mode, &out)
    }

    /// Diagnostic path: consume an explicitly labelled processed map.
    pub fn consume_diagnostic_raster_score_cpu(
        &mut self,
        state: &spirula_render::TrainingForwardState,
        score_map: &[f32],
        mode: spirula_render::DensifyAccumMode,
        label: impl Into<String>,
        options: spirula_render::RasterScoreOptions,
        cancel: &CancelToken,
    ) -> Result<&[f32], DomainError> {
        cancel.check()?;
        let out = spirula_render::CpuRasterScore::run(
            state,
            score_map,
            mode,
            spirula_render::ScoreMapIdentity::DiagnosticProcessed {
                label: label.into(),
            },
            options,
            cancel,
        )?;
        self.publish_raster_score(mode, &out)
    }

    /// GPU path for published raw map → per-source densify scores.
    /// On failure the prior raster-score publication is retained.
    pub fn consume_published_raw_raster_score_gpu(
        &mut self,
        ctx: &mut GpuContext,
        request: &spirula_render::RenderRequest,
        state: &spirula_render::TrainingForwardState,
        mode: spirula_render::DensifyAccumMode,
        options: spirula_render::GpuRasterScoreOptions,
        cancel: &CancelToken,
    ) -> Result<&[f32], DomainError> {
        cancel.check()?;
        let map = self.published_raw_score_map.as_deref().ok_or_else(|| {
            err(
                ErrorCode::InvalidState,
                "published_raw_score_map",
                "no published raw score map to consume",
            )
        })?;
        let (out, _) = spirula_render::GpuRasterScore::run_cancellable(
            ctx,
            request,
            state,
            map,
            mode,
            spirula_render::ScoreMapIdentity::PublishedRaw,
            options,
            cancel,
        )?;
        self.publish_raster_score(mode, &out)
    }

    fn publish_raster_score(
        &mut self,
        mode: spirula_render::DensifyAccumMode,
        out: &spirula_render::RasterScoreOutput,
    ) -> Result<&[f32], DomainError> {
        out.validate(out.scores.len())?;
        let scores: Vec<f32> = out.scores.iter().map(|s| s.accum_weight as f32).collect();
        self.published_raster_score = Some(scores);
        self.published_raster_score_mode = Some(mode);
        Ok(self.published_raster_score.as_deref().expect("just set"))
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
        let plan_loaded = LoadedTrainConfig::parse(&self.plan.config).map_err(|e| {
            err(
                e.code(),
                "plan.config",
                format!("admitted plan config parse failed: {e}"),
            )
        })?;
        let plan_loss = resolve_native_default_loss_weights(&plan_loaded.config)?;
        if plan_loss.fingerprint() != self.loss_fingerprint {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "loss_fingerprint",
                "owner loss fingerprint diverged from admitted plan.config",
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
        self.model
            .retained_host_bytes()
            .checked_add(self.lifecycle.retained_host_bytes()?)
            .and_then(|v| v.checked_add(self.sink.retained_host_bytes()))
            .and_then(|v| {
                let score = self
                    .published_raw_score_map
                    .as_ref()
                    .map_or(0, |m| m.capacity() as u64);
                v.checked_add(score.checked_mul(4)?)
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
        let sampler_snapshot = self.sampler.clone();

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
            self.sampler.next_epoch();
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
        // Publish raw score only after successful commit; failures leave prior map.
        self.published_raw_score = run.raw_score;
        if run.raw_score.enabled {
            self.published_raw_score_map = run.raw_score_map;
        } else {
            self.published_raw_score_map = None;
            // Raw publication cleared → invalidate derived raster scores.
            self.published_raster_score = None;
            self.published_raster_score_mode = None;
        }
        debug_assert!(
            ctx.as_ref()
                .is_none_or(|c| c.resource_accounting().current_bytes == 0)
        );
        Ok(NativeModelOwnerStepResult {
            contract: NATIVE_MODEL_OWNER_STEP_CONTRACT,
            loss_value: run.loss,
            frame_index: frame_id,
            sampler_cursor: self.sampler.cursor,
            sampler_epoch: self.sampler.epoch,
            lifecycle_logical_step: self.lifecycle.logical_step(),
            committed_trace_steps: self.trace.committed_step(),
            active_sh: run.active_sh,
            raw_score_mode: run.raw_score.densify_mode,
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
        let mut probe = self.sampler.clone();
        // Align probe cursor with live sampler so next_batch yields the issued frame.
        while probe.cursor < self.sampler.cursor {
            let _ = probe.advance();
        }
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

    fn run_native_step(
        &mut self,
        ctx: Option<&mut GpuContext>,
        bias: Option<&NativeDeviceBias>,
        frame: &LoadedRgbFrame,
        cancel: &CancelToken,
    ) -> Result<StepOutputs, DomainError> {
        cancel.check()?;
        self.loss_weights
            .validate_for_shape(frame.width, frame.height)?;
        let camera = camera_from_frame(self.loader.dataset(), frame)?;
        let (schedule, mut update) = resolve_admitted_native_fp32_update_with_lifecycle(
            &self.config,
            &self.model,
            self.train_frame_scale,
            &self.lifecycle,
            cancel,
        )?;
        update.zero_grad = true;

        let layout = self.model.layout();
        let active_basis = layout.basis().activate_sh(schedule.active_sh);
        let color_space = layout.color_space();
        let count = layout.count();
        let capacity = layout.capacity();

        let owner_live = self.retained_step_owner_bytes()?;
        let host_left = self
            .budgets
            .max_host_bytes
            .checked_sub(owner_live)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "owner retained exceeds host budget before step",
                )
            })?;
        let mut options = NativeRenderOptions::default();
        options.max_host_bytes = options.max_host_bytes.min(host_left);
        options.max_gpu_bytes = options.max_gpu_bytes.min(self.budgets.max_gpu_bytes);
        options.forward.composite.max_host_bytes =
            options.forward.composite.max_host_bytes.min(host_left);
        options.forward.composite.max_gpu_bytes = options
            .forward
            .composite
            .max_gpu_bytes
            .min(self.budgets.max_gpu_bytes);

        let target = rgb8_to_f32(&frame.rgb)?;
        let (loss_value, raw_map, raw_score) = if let Some(ctx) = ctx {
            if ctx.resource_accounting().current_bytes != 0 {
                return Err(err(
                    ErrorCode::InvalidState,
                    "device_bytes",
                    "GPU context must start the owner step at zero accounted bytes",
                ));
            }
            device_remainder(ctx, self.budgets.max_gpu_bytes)?;
            let (loss_value, mut grad, radii, update_host, raw_map, raw_score) = {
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
                let rgb: Vec<[f32; 3]> = forward
                    .image()
                    .pixels
                    .iter()
                    .map(|p| p.rgb.map(|v| v as f32))
                    .collect();
                let loss_live =
                    forward.retained_host_bytes() + ((rgb.capacity() + target.len()) * 12) as u64;
                let loss_host = host_left.checked_sub(loss_live).ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "host_bytes",
                        "forward/target leave no RGB loss host budget",
                    )
                })?;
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
                let grad = NativeRenderer::backward_gpu(
                    ctx,
                    &request,
                    &forward,
                    &loss.gradients,
                    options,
                    cancel,
                )?;
                let radii: Vec<f32> = forward.normalized_radii().collect();
                require_full_capacity_radii(radii.len(), capacity)?;
                let live = forward.retained_host_bytes()
                    + loss.retained_host_bytes
                    + (radii.capacity() * 4 + rgb.capacity() * 12 + target.len() * 12) as u64;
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
                )
            };
            self.lifecycle.update_gpu(
                ctx,
                &mut self.model,
                &mut grad,
                &radii,
                update,
                NativeUpdateBudget {
                    max_host_bytes: update_host,
                    max_gpu_bytes: self.budgets.max_gpu_bytes,
                },
                cancel,
            )?;
            (loss_value, raw_map, raw_score)
        } else {
            let (loss_value, mut grad, radii, update_host, raw_map, raw_score) = {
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
                let rgb: Vec<[f32; 3]> = forward
                    .image()
                    .pixels
                    .iter()
                    .map(|p| p.rgb.map(|v| v as f32))
                    .collect();
                let loss_live =
                    forward.retained_host_bytes() + ((rgb.capacity() + target.len()) * 12) as u64;
                let loss_host = host_left.checked_sub(loss_live).ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "host_bytes",
                        "forward/target leave no RGB loss host budget",
                    )
                })?;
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
                let grad = NativeRenderer::backward_cpu(
                    &request,
                    &forward,
                    &loss.gradients,
                    options,
                    cancel,
                )?;
                let radii: Vec<f32> = forward.normalized_radii().collect();
                require_full_capacity_radii(radii.len(), capacity)?;
                let live = forward.retained_host_bytes()
                    + loss.retained_host_bytes
                    + (radii.capacity() * 4 + rgb.capacity() * 12 + target.len() * 12) as u64;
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
                )
            };
            self.lifecycle.update_cpu(
                &mut self.model,
                &mut grad,
                &radii,
                update,
                NativeUpdateBudget {
                    max_host_bytes: update_host,
                    max_gpu_bytes: self.budgets.max_gpu_bytes,
                },
                cancel,
                bias,
            )?;
            (loss_value, raw_map, raw_score)
        };
        Ok(StepOutputs {
            loss: loss_value,
            active_sh: schedule.active_sh,
            raw_score_map: raw_map,
            raw_score,
        })
    }
}

struct StepOutputs {
    loss: f64,
    active_sh: i32,
    raw_score_map: Option<Vec<f32>>,
    raw_score: crate::ResolvedRawScoreMap,
}

fn admit_config(config: &TrainConfig) -> Result<(), DomainError> {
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
    if config.split_batch {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "split_batch",
            "native model owner rejects split_batch in this slice",
        ));
    }
    if config.progressive_resolution || config.progressive_splat_budget {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "progressive",
            "native model owner rejects progressive resolution/splat budget",
        ));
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
        frame.width,
        frame.height,
        f64::from(meta.intrins[0]),
        f64::from(meta.intrins[1]),
        f64::from(meta.intrins[2]),
        f64::from(meta.intrins[3]),
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0)?,
        CameraPose::try_new(rotation, translation)?,
    )
}

fn rgb8_to_f32(rgb: &[u8]) -> Result<Vec<[f32; 3]>, DomainError> {
    if !rgb.len().is_multiple_of(3) {
        return Err(err(
            ErrorCode::InvalidArgument,
            "image",
            "RGB8 payload length must be a multiple of 3",
        ));
    }
    Ok(rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            [
                f32::from(p[0]) / 255.0,
                f32::from(p[1]) / 255.0,
                f32::from(p[2]) / 255.0,
            ]
        })
        .collect())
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
            let base = owner.model.retained_host_bytes()
                + owner.lifecycle.retained_host_bytes().unwrap()
                + owner.sink.retained_host_bytes();
            assert_eq!(owner.retained_step_owner_bytes().unwrap(), base + map_bytes);
            let life = owner.lifecycle.owner_fingerprint();
            let cursor = owner.sampler.cursor;
            owner.budgets.max_host_bytes = base + map_bytes - 1;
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
            owner.budgets.max_host_bytes = original_budget;
            let token = CancelToken::new();
            token.request(spirula_core::CancelReason::User);
            assert!(owner.execute_gpu(&mut ctx, &token).is_err());
            assert_eq!(owner.published_raw_score_map().unwrap(), map);
            owner.execute_gpu(&mut ctx, &cancel).unwrap();
        }
    }
}
