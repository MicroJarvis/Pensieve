//! Narrow application-facing native model-owner training-step adapter.
//!
//! Owns [`ReferenceSplatModel`] + [`NativeFp32StepLifecycle`] and runs one
//! prepared RGB frame through forward → RGB loss → backward → lifecycle
//! pre-step update. Opt-in [`SamplerTraceBoundary`] records issue/complete/
//! consume/commit; the default [`crate::TrainingWorker`] path is unchanged.
use crate::{
    BoundedSamplerTraceSink, CompletionPolicy, NativeDeviceBias, NativeFp32StepLifecycle,
    NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossWeights, NativeUpdateBudget,
    ReferenceSplatModel, SamplerScheduleAdmit, SamplerTraceBoundary, TrainPlan,
    native_rgb_loss_cpu, native_rgb_loss_gpu, resolve_admitted_native_fp32_update_with_lifecycle,
};
use spirula_core::{
    CameraModel, CameraPose, CancelToken, ContextKey, DomainError, ErrorCode, Mat3,
    OpenCvDistortion, PinholeCamera, TrainConfig,
};
use spirula_gpu::GpuContext;
use spirula_io::{
    BoundedDatasetLoader, BoundedLoaderConfig, LoadedRgbFrame, ParsedDataset, PreparedDataset,
    SamplerState,
};
use spirula_render::{NativeRenderOptions, NativeRenderRequest, NativeRenderer, RenderThresholds};

/// Versioned contract label for this adapter (not a TrainPlan schema).
pub const NATIVE_MODEL_OWNER_STEP_CONTRACT: &str = "native-model-owner-step-v1";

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
    loss_weights: NativeRgbLossWeights,
    saturation_threshold: f32,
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
            loss_weights: NativeRgbLossWeights {
                rgb_l1: 0.0,
                rgb_l2: 1.0,
                y_l1: 0.0,
                y_l2: 0.0,
                u_l2: 0.0,
                v_l2: 0.0,
            },
            saturation_threshold: -1.0,
            train_frame_scale: 1.0,
            next_commit_admit_sink: None,
        })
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

        let owner_live = self
            .model
            .retained_host_bytes()
            .checked_add(self.lifecycle.retained_host_bytes()?)
            .and_then(|v| v.checked_add(self.sink.retained_host_bytes()))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "live owner bytes overflow",
                )
            })?;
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
        let loss_value = if let Some(ctx) = ctx {
            if ctx.resource_accounting().current_bytes != 0 {
                return Err(err(
                    ErrorCode::InvalidState,
                    "device_bytes",
                    "GPU context must start the owner step at zero accounted bytes",
                ));
            }
            device_remainder(ctx, self.budgets.max_gpu_bytes)?;
            let (loss_value, mut grad, radii, update_host) = {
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
                let loss = native_rgb_loss_gpu(
                    ctx,
                    NativeRgbLossInput {
                        width: frame.width,
                        height: frame.height,
                        render: &rgb,
                        target: &target,
                        mask: None,
                        weights: self.loss_weights,
                        saturation_threshold: self.saturation_threshold,
                    },
                    NativeRgbLossBudget {
                        max_host_bytes: loss_host,
                        max_gpu_bytes: self.budgets.max_gpu_bytes,
                        ..Default::default()
                    },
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
                (loss.value, grad, radii, update_host)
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
            loss_value
        } else {
            let (loss_value, mut grad, radii, update_host) = {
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
                let loss = native_rgb_loss_cpu(
                    NativeRgbLossInput {
                        width: frame.width,
                        height: frame.height,
                        render: &rgb,
                        target: &target,
                        mask: None,
                        weights: self.loss_weights,
                        saturation_threshold: self.saturation_threshold,
                    },
                    NativeRgbLossBudget {
                        max_host_bytes: loss_host,
                        max_gpu_bytes: self.budgets.max_gpu_bytes,
                        ..Default::default()
                    },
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
                (loss.value, grad, radii, update_host)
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
            loss_value
        };
        Ok(StepOutputs {
            loss: loss_value,
            active_sh: schedule.active_sh,
        })
    }
}

struct StepOutputs {
    loss: f64,
    active_sh: i32,
}

fn admit_config(config: &TrainConfig) -> Result<(), DomainError> {
    if config.primitive != "3dgs" {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "primitive",
            "native model owner admits only primitive=3dgs",
        ));
    }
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
