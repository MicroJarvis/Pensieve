//! P5-F02: image loss and a deterministic, full precision Adam update.

use crate::{
    DatasetSummary, GpuCapabilitySnapshot, StepSchedule, TrainPlan, TrainPlanRequest,
    TrainingCheckpoint, TrainingProgress, TrainingStep, TrainingStepResult, TrainingWorker,
    TrainingWorkerOptions, resolve_train_plan,
};
use spirula_core::{CameraPose, Mat3, OpenCvDistortion, SplatSet};
use spirula_core::{
    CancelToken, DomainError, ErrorCode, GaussianSplat, LoadedTrainConfig, Vec3, quat_wxyz,
    try_quat_wxyz,
};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{LoadedRgbFrame, ParsedDataset, PreparedDataset};
use spirula_render::{
    ColorSpace, CpuProjectionVjp, CpuRasterVjp, CpuTrainingForward, ProjectionVjpOptions,
    RasterVjpOptions, RenderPrimitive, RenderRequest, RenderThresholds, TrainingForwardOptions,
};
use spirula_render::{CompositeImage, ParameterGradient, ParameterVjpOutput, PixelGradient};
use spirula_render::{GpuBackward, GpuRasterVjpOptions};

fn err(code: ErrorCode, field: &str, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("optimizer error")
        .with_context(spirula_core::ContextKey::Field, field)
        .expect("field")
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossOptions {
    pub rgb_weight: f64,
    pub alpha_weight: f64,
    pub depth_weight: f64,
}
impl Default for LossOptions {
    fn default() -> Self {
        Self {
            rgb_weight: 1.0,
            alpha_weight: 0.0,
            depth_weight: 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImageLoss {
    pub value: f64,
    pub gradients: Vec<PixelGradient>,
    pub pixels: u64,
}

/// Mean squared RGB loss. Alpha/depth are optional and use the same normalized
/// mean convention; this is the admitted differentiable loss for P5-F02.
pub fn rgb_loss(
    image: &CompositeImage,
    target_rgb: &[[f64; 3]],
    options: LossOptions,
) -> Result<ImageLoss, DomainError> {
    let n = image.pixels.len();
    if target_rgb.len() != n
        || [
            options.rgb_weight,
            options.alpha_weight,
            options.depth_weight,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "loss",
            "loss inputs must be finite and match image size",
        ));
    }
    if n == 0 {
        return Err(err(
            ErrorCode::InvalidArgument,
            "image",
            "loss image is empty",
        ));
    }
    let denom = n as f64;
    let mut value = 0.0;
    let mut gradients = Vec::with_capacity(n);
    for (pixel, target) in image.pixels.iter().zip(target_rgb) {
        let mut g = PixelGradient::ZERO;
        for (i, target_value) in target.iter().enumerate() {
            let d = pixel.rgb[i] - target_value;
            value += options.rgb_weight * d * d;
            g.rgb[i] = 2.0 * options.rgb_weight * d / denom;
        }
        value += options.alpha_weight * pixel.alpha * pixel.alpha
            + options.depth_weight * pixel.expected_depth * pixel.expected_depth;
        g.alpha = 2.0 * options.alpha_weight * pixel.alpha / denom;
        g.expected_depth = 2.0 * options.depth_weight * pixel.expected_depth / denom;
        gradients.push(g);
    }
    let value = value / denom;
    if !value.is_finite()
        || gradients.iter().any(|g| {
            g.rgb
                .iter()
                .chain([g.alpha, g.expected_depth].iter())
                .any(|v| !v.is_finite())
        })
    {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "loss",
            "loss produced a non-finite value",
        ));
    }
    Ok(ImageLoss {
        value,
        gradients,
        pixels: n as u64,
    })
}

/// Resolve the production loss from the signed plan when callers keep the
/// default `LossOptions`. Explicitly injected options remain the narrow L2
/// diagnostic contract used by unit tests and legacy integrations.
fn configured_image_loss(
    plan: &TrainPlan,
    image: &CompositeImage,
    target_rgb: &[[f64; 3]],
    options: LossOptions,
    host_budget: u64,
    gpu: Option<(&mut GpuContext, u64)>,
    cancel: &CancelToken,
) -> Result<ImageLoss, DomainError> {
    cancel.check()?;
    let pixels = u64::from(image.width) * u64::from(image.height);
    if pixels == 0 || pixels != image.pixels.len() as u64 || target_rgb.len() != image.pixels.len()
    {
        return Err(err(
            ErrorCode::InvalidArgument,
            "image",
            "loss inputs must match nonempty image dimensions",
        ));
    }
    if options != LossOptions::default() {
        host_remainder(
            host_budget,
            payload_bytes::<PixelGradient>(image.pixels.len())?,
        )?;
        return rgb_loss(image, target_rgb, options);
    }
    let config = LoadedTrainConfig::parse(&plan.config)
        .map_err(|_| {
            err(
                ErrorCode::MalformedRecord,
                "config",
                "plan config is malformed",
            )
        })?
        .config;
    let weights = crate::resolve_native_default_loss_weights(&config)?;
    // Caller has already deducted its live model/request/forward/target
    // owners. Admit both staging buffers and the whole graph before conversion.
    let graph_peak = crate::native_default_loss_host_peak(image.width, image.height, weights)?;
    if let Some((context, device_budget)) = gpu.as_ref() {
        let (gpu_peak, _) =
            crate::native_default_loss_gpu_bounds(image.width, image.height, weights)?;
        let total = payload_sum(&[context.resource_accounting().current_bytes, gpu_peak])?;
        if total > *device_budget
            || context
                .resource_accounting()
                .budget_limit
                .is_some_and(|limit| total > limit)
        {
            return Err(err(
                ErrorCode::AllocationFailed,
                "device_bytes",
                "GPU loss graph plus live resources exceeds budget",
            ));
        }
    }
    let staging_bytes = payload_bytes::<[f32; 3]>(image.pixels.len())?;
    host_remainder(
        host_budget,
        payload_sum(&[staging_bytes, staging_bytes, graph_peak])?,
    )?;
    let mut render = Vec::new();
    let mut target = Vec::new();
    for buffer in [&mut render, &mut target] {
        buffer.try_reserve_exact(image.pixels.len()).map_err(|_| {
            err(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "loss staging allocation failed",
            )
        })?;
    }
    let graph_budget = host_remainder(
        host_budget,
        payload_sum(&[
            payload_bytes::<[f32; 3]>(render.capacity())?,
            payload_bytes::<[f32; 3]>(target.capacity())?,
        ])?,
    )?;
    host_remainder(graph_budget, graph_peak)?;
    for (index, (pixel, target_pixel)) in image.pixels.iter().zip(target_rgb).enumerate() {
        if index % 4096 == 0 {
            cancel.check()?;
        }
        render.push(pixel.rgb.map(|value| value as f32));
        target.push(target_pixel.map(|value| value as f32));
    }
    cancel.check()?;
    let output = match gpu {
        Some((context, device_budget)) => crate::native_default_loss_gpu(
            context,
            image.width,
            image.height,
            &render,
            &target,
            None,
            weights,
            graph_budget,
            device_budget,
            cancel,
        )?,
        None => crate::native_default_loss_cpu(
            image.width,
            image.height,
            &render,
            &target,
            None,
            weights,
            graph_budget,
            u64::MAX,
            cancel,
        )?,
    };
    Ok(ImageLoss {
        value: output.value,
        gradients: output.gradients,
        pixels: image.pixels.len() as u64,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamOptions {
    pub means_lr: f64,
    pub scales_lr: f64,
    pub rotation_lr: f64,
    pub opacity_lr: f64,
    pub dc_lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
}
impl Default for AdamOptions {
    fn default() -> Self {
        Self {
            means_lr: 1.6e-4,
            scales_lr: 5e-3,
            rotation_lr: 1e-3,
            opacity_lr: 5e-2,
            dc_lr: 2.5e-3,
            beta1: 0.9,
            beta2: 0.99,
            epsilon: 1e-8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainableSplat {
    pub mean: [f64; 3],
    pub rotation_wxyz: [f64; 4],
    pub scale_log: [f64; 3],
    pub opacity_logit: f64,
    pub dc: [f64; 3],
}
impl TrainableSplat {
    pub fn from_splat(s: GaussianSplat) -> Self {
        Self {
            mean: s.mean().into(),
            rotation_wxyz: quat_wxyz(&s.rotation()),
            scale_log: s.scale_log().into(),
            opacity_logit: s.opacity_logit(),
            dc: s.dc().into(),
        }
    }
    pub fn to_splat(&self) -> Result<GaussianSplat, DomainError> {
        GaussianSplat::try_new(
            Vec3::from(self.mean),
            try_quat_wxyz(
                self.rotation_wxyz[0],
                self.rotation_wxyz[1],
                self.rotation_wxyz[2],
                self.rotation_wxyz[3],
            )?,
            Vec3::from(self.scale_log),
            self.opacity_logit,
            Vec3::from(self.dc),
        )
    }
    pub(crate) fn finite(&self) -> bool {
        self.mean
            .iter()
            .chain(&self.rotation_wxyz)
            .chain(&self.scale_log)
            .chain(&self.dc)
            .copied()
            .chain([self.opacity_logit])
            .all(|v| v.is_finite())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdamState {
    pub step: u64,
    first: Vec<[f64; 14]>,
    second: Vec<[f64; 14]>,
}

/// CPU reference step that exercises the same forward → loss → raster VJP →
/// projection VJP → Adam chain used by the future GPU step. It is deliberately
/// small and SH0-only; the worker owns scheduling and cancellation.
pub struct CpuTrainingStep {
    pub parameters: Vec<TrainableSplat>,
    pub adam: AdamState,
    pub loss: LossOptions,
    pub adam_options: AdamOptions,
    pub thresholds: RenderThresholds,
}

/// GPU forward/backward with host Adam. Parameters are re-uploaded at the
/// next step through the existing render boundary; the persistent device model
/// buffer is owned by a later optimization slice.
pub struct GpuTrainingStep {
    pub context: GpuContext,
    pub parameters: Vec<TrainableSplat>,
    pub adam: AdamState,
    pub loss: LossOptions,
    pub adam_options: AdamOptions,
    pub thresholds: RenderThresholds,
    #[cfg(test)]
    next_loss_fault: Option<(usize, TestLossFault)>,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
enum TestLossFault {
    Cancel,
    Submit,
    OutOfMemory,
    Timeout,
}

#[derive(Clone, Debug)]
pub struct GpuTrainingRunResult {
    pub parameters: Vec<TrainableSplat>,
    pub adam: AdamState,
    pub sampler: spirula_io::SamplerState,
    pub progress: TrainingProgress,
    pub dropped_progress: u64,
    pub plan: TrainPlan,
}

/// Run a bounded real-GPU training slice over an already parsed dataset.
/// Dataset loading, plan validation and worker scheduling stay in their owner
/// crates; the returned parameters are portable and can be rendered by either
/// CLI or UI. Checkpoint persistence and densification remain later slices.
pub fn run_gpu_dataset(
    dataset: ParsedDataset,
    config: spirula_core::TrainConfig,
    steps: u64,
    batch_size: usize,
    cancel: &CancelToken,
) -> Result<GpuTrainingRunResult, DomainError> {
    if steps == 0 || steps > i32::MAX as u64 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "steps",
            "steps must fit a positive i32",
        ));
    }
    let prepared = PreparedDataset::prepare(dataset, cancel)?;
    cancel.check()?;
    let context = GpuContext::open(&CapabilityRequest::diagnose_default()).map_err(|e| {
        err(
            ErrorCode::NoAdapter,
            "gpu",
            &format!("GPU open failed: {e:?}"),
        )
    })?;
    cancel.check()?;
    let report = context.report().ok_or_else(|| {
        err(
            ErrorCode::NoAdapter,
            "gpu",
            "opened GPU context has no device capability report",
        )
    })?;
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    debug_assert!(
        !gpu.is_synthetic_host_test(),
        "production GPU path must not admit host_test"
    );
    let plan = dataset_plan(&prepared, config, steps, gpu)?;
    let dataset = prepared.dataset();
    let mut splats = Vec::with_capacity(dataset.points.num().max(1));
    for point in &dataset.points.points {
        let dc = spirula_core::Vec3::new(
            (f64::from(point.rgb[0]) / 255.0 - 0.5) / spirula_core::SH_C0,
            (f64::from(point.rgb[1]) / 255.0 - 0.5) / spirula_core::SH_C0,
            (f64::from(point.rgb[2]) / 255.0 - 0.5) / spirula_core::SH_C0,
        );
        splats.push(GaussianSplat::try_new(
            spirula_core::Vec3::new(point.xyz[0], point.xyz[1], point.xyz[2]),
            try_quat_wxyz(1.0, 0.0, 0.0, 0.0)?,
            spirula_core::Vec3::new(-1.0, -1.0, -1.0),
            -1.0,
            dc,
        )?);
    }
    if splats.is_empty() {
        return Err(err(
            ErrorCode::InvalidArgument,
            "points",
            "dataset has no seed points",
        ));
    }
    let mut worker = TrainingWorker::new_prepared(
        1,
        plan.clone(),
        prepared,
        TrainingWorkerOptions {
            batch_size,
            ..TrainingWorkerOptions::default()
        },
    )?;
    let mut step = GpuTrainingStep::new(
        context,
        splats,
        LossOptions::default(),
        AdamOptions::default(),
    )?;
    let (progress_tx, _progress_rx) = std::sync::mpsc::sync_channel(steps.min(1024) as usize + 1);
    let report = worker.run(&mut step, cancel, &progress_tx)?;
    Ok(GpuTrainingRunResult {
        parameters: step.parameters,
        adam: step.adam,
        sampler: worker.sampler().clone(),
        progress: report.final_progress,
        dropped_progress: report.dropped_progress,
        plan,
    })
}

fn dataset_plan(
    prepared: &PreparedDataset,
    mut config: spirula_core::TrainConfig,
    steps: u64,
    gpu: GpuCapabilitySnapshot,
) -> Result<TrainPlan, DomainError> {
    if steps == 0 || steps > i32::MAX as u64 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "steps",
            "steps must fit a positive i32",
        ));
    }
    config.num_iterations = steps as i32;
    if config.max_steps.is_none() {
        config.max_steps = Some(steps as i32);
    }
    let dataset = prepared.dataset();
    let max_width = dataset
        .frames
        .iter()
        .map(|f| f.width)
        .max()
        .ok_or_else(|| {
            err(
                ErrorCode::InvalidArgument,
                "dataset",
                "dataset has no frames",
            )
        })?;
    let summary = DatasetSummary {
        dataset_id: prepared.identity().digest.clone(),
        train_images: dataset.split.train.len() as u64,
        eval_images: dataset.split.eval.len() as u64,
        validation_images: dataset.split.validation.len() as u64,
        point_count: dataset.points.num() as u64,
        max_width,
        max_height: dataset.frames.iter().map(|f| f.height).max().unwrap_or(0),
    };
    resolve_train_plan(
        &TrainPlanRequest::new(config, summary, Some(gpu)).with_production_gpu_guard(),
    )
}

pub fn run_gpu_dataset_from_checkpoint(
    dataset: ParsedDataset,
    config: spirula_core::TrainConfig,
    steps: u64,
    batch_size: usize,
    checkpoint_path: &std::path::Path,
    cancel: &CancelToken,
) -> Result<GpuTrainingRunResult, DomainError> {
    let prepared = PreparedDataset::prepare(dataset, cancel)?;
    cancel.check()?;
    let context = GpuContext::open(&CapabilityRequest::diagnose_default()).map_err(|e| {
        err(
            ErrorCode::NoAdapter,
            "gpu",
            &format!("GPU open failed: {e:?}"),
        )
    })?;
    cancel.check()?;
    let report = context.report().ok_or_else(|| {
        err(
            ErrorCode::NoAdapter,
            "gpu",
            "opened GPU context has no device capability report",
        )
    })?;
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    debug_assert!(!gpu.is_synthetic_host_test());
    let plan = dataset_plan(&prepared, config, steps, gpu)?;
    let checkpoint = TrainingCheckpoint::load(checkpoint_path, &plan, cancel)?;
    let mut worker = TrainingWorker::new_prepared(
        1,
        plan.clone(),
        prepared,
        TrainingWorkerOptions {
            batch_size,
            ..TrainingWorkerOptions::default()
        },
    )?
    .resume_from_state(checkpoint.sampler.clone(), checkpoint.adam.step)?;
    let mut step = GpuTrainingStep::from_parts(context, checkpoint.parameters, checkpoint.adam)?;
    let (progress_tx, _progress_rx) = std::sync::mpsc::sync_channel(steps.min(1024) as usize + 1);
    let report = worker.run(&mut step, cancel, &progress_tx)?;
    Ok(GpuTrainingRunResult {
        parameters: step.parameters,
        adam: step.adam,
        sampler: worker.sampler().clone(),
        progress: report.final_progress,
        dropped_progress: report.dropped_progress,
        plan,
    })
}

pub fn render_gpu_parameters(
    context: &mut GpuContext,
    parameters: &[TrainableSplat],
    dataset: &ParsedDataset,
    frame_index: usize,
    cancel: &CancelToken,
) -> Result<CompositeImage, DomainError> {
    let frame = dataset.frames.get(frame_index).ok_or_else(|| {
        err(
            ErrorCode::ValueOutOfRange,
            "frame_index",
            "frame index is out of range",
        )
    })?;
    let request = gpu_request(
        parameters,
        RenderThresholds::default(),
        dataset,
        &LoadedRgbFrame {
            frame_index,
            image_id: frame.image_id,
            width: frame.width,
            height: frame.height,
            path: frame.path.clone(),
            rgb: Vec::new(),
        },
    )?;
    let (state, _) = spirula_render::GpuTrainingForward::run_cancellable(
        context,
        &request,
        TrainingForwardOptions::default(),
        cancel,
    )?;
    Ok(state.image)
}

impl GpuTrainingStep {
    pub fn new(
        context: GpuContext,
        splats: Vec<GaussianSplat>,
        loss: LossOptions,
        adam_options: AdamOptions,
    ) -> Result<Self, DomainError> {
        if splats.is_empty() {
            return Err(err(
                ErrorCode::InvalidArgument,
                "splats",
                "training scene is empty",
            ));
        }
        Ok(Self {
            context,
            parameters: splats
                .iter()
                .copied()
                .map(TrainableSplat::from_splat)
                .collect(),
            adam: AdamState::new(splats.len()),
            loss,
            adam_options,
            thresholds: RenderThresholds::default(),
            #[cfg(test)]
            next_loss_fault: None,
        })
    }

    pub fn from_parts(
        context: GpuContext,
        parameters: Vec<TrainableSplat>,
        adam: AdamState,
    ) -> Result<Self, DomainError> {
        if parameters.is_empty() || adam.first_len() != parameters.len() {
            return Err(err(
                ErrorCode::InvalidArgument,
                "checkpoint",
                "checkpoint parameters and Adam state differ",
            ));
        }
        Ok(Self {
            context,
            parameters,
            adam,
            loss: LossOptions::default(),
            adam_options: AdamOptions::default(),
            thresholds: RenderThresholds::default(),
            #[cfg(test)]
            next_loss_fault: None,
        })
    }
}

fn gpu_request(
    parameters: &[TrainableSplat],
    thresholds: RenderThresholds,
    dataset: &ParsedDataset,
    frame: &LoadedRgbFrame,
) -> Result<RenderRequest, DomainError> {
    let meta = dataset.frames.get(frame.frame_index).ok_or_else(|| {
        err(
            ErrorCode::InvalidArgument,
            "frame",
            "frame index is out of range",
        )
    })?;
    let c = meta.c2w;
    let rotation = Mat3::from_row_slice(&[c[0], c[1], c[2], c[4], c[5], c[6], c[8], c[9], c[10]]);
    let translation = spirula_core::Vec3::new(c[3], c[7], c[11]);
    let camera = spirula_core::PinholeCamera::try_new(
        frame.width,
        frame.height,
        f64::from(meta.intrins[0]),
        f64::from(meta.intrins[1]),
        f64::from(meta.intrins[2]),
        f64::from(meta.intrins[3]),
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0)?,
        CameraPose::try_new(rotation, translation)?,
    )?;
    let mut splats = Vec::with_capacity(parameters.len());
    for parameter in parameters {
        splats.push(parameter.to_splat()?);
    }
    RenderRequest::try_new(
        camera,
        SplatSet::try_from_splats(splats)?,
        RenderPrimitive::Gaussian3d,
        ColorSpace::LinearRgb,
        0,
        thresholds,
    )
}

fn payload_bytes<T>(count: usize) -> Result<u64, DomainError> {
    (count as u64)
        .checked_mul(std::mem::size_of::<T>() as u64)
        .ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "step payload overflow",
            )
        })
}

fn payload_sum(parts: &[u64]) -> Result<u64, DomainError> {
    parts.iter().try_fold(0_u64, |sum, part| {
        sum.checked_add(*part).ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "step payload overflow",
            )
        })
    })
}

fn host_remainder(budget: u64, retained: u64) -> Result<u64, DomainError> {
    budget.checked_sub(retained).ok_or_else(|| {
        err(
            ErrorCode::ValueOutOfRange,
            "host_bytes",
            "training step host payload exceeds remaining budget",
        )
    })
}

fn device_remainder(context: &GpuContext, budget: u64) -> Result<u64, DomainError> {
    budget
        .checked_sub(context.resource_accounting().current_bytes)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "device_bytes",
                "live GPU resources exhaust training device budget",
            )
        })
}

fn validate_schedule_step(expected: u64, schedule: StepSchedule) -> Result<(), DomainError> {
    if schedule.step != expected {
        return Err(err(
            ErrorCode::InvalidState,
            "step",
            "training step schedule does not match the committed optimizer step",
        ));
    }
    Ok(())
}

fn scheduled_learning_rate(step: u64, max_steps: u64, lr: f64, final_lr: Option<f64>) -> f64 {
    let Some(final_lr) = final_lr else {
        return lr;
    };
    if lr == 0.0 || final_lr == 0.0 {
        return lr;
    }
    let t = (step as f64 / max_steps.max(1) as f64).min(1.0);
    lr * (final_lr / lr).powf(t)
}

fn scheduled_adam_options(
    plan: &TrainPlan,
    schedule: StepSchedule,
    fallback: AdamOptions,
) -> Result<AdamOptions, DomainError> {
    // Callers that inject explicit AdamOptions retain the test/diagnostic
    // contract. Production constructors use Default and consume the resolved
    // TrainConfig rates carried by the immutable plan.
    if fallback != AdamOptions::default() {
        return Ok(fallback);
    }
    let config = LoadedTrainConfig::parse(&plan.config)
        .map_err(|_| {
            err(
                ErrorCode::MalformedRecord,
                "config",
                "plan config is malformed",
            )
        })?
        .config;
    Ok(AdamOptions {
        means_lr: scheduled_learning_rate(
            schedule.step,
            schedule.lr_max_steps,
            f64::from(config.means_lr),
            config.means_lr_final.map(f64::from),
        ),
        scales_lr: scheduled_learning_rate(
            schedule.step,
            schedule.lr_max_steps,
            f64::from(config.scales_lr),
            config.scales_lr_final.map(f64::from),
        ),
        rotation_lr: f64::from(config.quats_lr),
        opacity_lr: f64::from(config.opacities_lr),
        dc_lr: f64::from(config.features_dc_lr),
        ..fallback
    })
}

impl TrainingStep for GpuTrainingStep {
    fn execute(
        &mut self,
        plan: &TrainPlan,
        dataset: &ParsedDataset,
        batch: &[LoadedRgbFrame],
        schedule: StepSchedule,
        cancel: &CancelToken,
    ) -> Result<TrainingStepResult, DomainError> {
        cancel.check()?;
        validate_schedule_step(self.adam.step, schedule)?;
        if batch.is_empty() {
            return Err(err(
                ErrorCode::InvalidArgument,
                "batch",
                "training batch is empty",
            ));
        }
        let host_budget = schedule.kernel_host_byte_budget.min(plan.budget.host_bytes);
        let persistent = payload_sum(&[
            payload_bytes::<TrainableSplat>(self.parameters.capacity())?,
            self.adam.retained_host_bytes(),
        ])?;
        let summed_bytes = payload_bytes::<ParameterGradient>(self.parameters.len())?;
        let base_host = payload_sum(&[persistent, summed_bytes, 256])?;
        host_remainder(host_budget, base_host)?;
        device_remainder(&self.context, plan.budget.device_bytes)?;
        let mut total_loss = 0.0;
        let mut summed = vec![
            ParameterGradient {
                source_index: 0,
                mean: [0.0; 3],
                rotation_wxyz: [0.0; 4],
                scale_log: [0.0; 3],
                opacity_logit: 0.0,
                dc: [0.0; 3]
            };
            self.parameters.len()
        ];
        for frame in batch {
            cancel.check()?;
            let pixels = u64::from(frame.width)
                .checked_mul(u64::from(frame.height))
                .ok_or_else(|| err(ErrorCode::ValueOutOfRange, "image", "pixel count overflow"))?;
            if pixels.checked_mul(3) != Some(frame.rgb.len() as u64) {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "image",
                    "RGB8 payload must match frame dimensions",
                ));
            }
            let request_bytes = payload_bytes::<GaussianSplat>(self.parameters.len())?;
            let frame_host = payload_sum(&[base_host, request_bytes])?;
            let forward_budget = host_remainder(host_budget, frame_host)?;
            let request = gpu_request(&self.parameters, self.thresholds, dataset, frame)?;
            let mut forward_options = TrainingForwardOptions::default();
            forward_options.composite.max_host_bytes =
                forward_options.composite.max_host_bytes.min(forward_budget);
            forward_options.max_state_host_bytes =
                forward_options.max_state_host_bytes.min(forward_budget);
            forward_options.composite.max_gpu_bytes = forward_options
                .composite
                .max_gpu_bytes
                .min(device_remainder(&self.context, plan.budget.device_bytes)?);
            let (forward, _) = spirula_render::GpuTrainingForward::run_cancellable(
                &mut self.context,
                &request,
                forward_options,
                cancel,
            )?;
            let frame_host = payload_sum(&[frame_host, forward.retained_host_bytes])?;
            let pixel_count = usize::try_from(pixels).map_err(|_| {
                err(
                    ErrorCode::ValueOutOfRange,
                    "image",
                    "pixel count exceeds host range",
                )
            })?;
            let loss_peak = payload_sum(&[
                frame_host,
                payload_bytes::<[f64; 3]>(pixel_count)?,
                payload_bytes::<PixelGradient>(pixel_count)?,
            ])?;
            host_remainder(host_budget, loss_peak)?;
            let target = frame
                .rgb
                .as_chunks::<3>()
                .0
                .iter()
                .map(|rgb| {
                    [
                        f64::from(rgb[0]) / 255.0,
                        f64::from(rgb[1]) / 255.0,
                        f64::from(rgb[2]) / 255.0,
                    ]
                })
                .collect::<Vec<_>>();
            #[cfg(test)]
            {
                let fault = if plan.uses_gpu_loss() {
                    match self.next_loss_fault.as_mut() {
                        Some((0, _)) => self.next_loss_fault.take().map(|(_, fault)| fault),
                        Some((remaining, _)) => {
                            *remaining -= 1;
                            None
                        }
                        None => None,
                    }
                } else {
                    None
                };
                match fault {
                    Some(TestLossFault::Cancel) => {
                        cancel.request(spirula_core::CancelReason::User);
                    }
                    Some(TestLossFault::Submit) => self.context.inject_next_submit_error(),
                    Some(TestLossFault::OutOfMemory) => self.context.inject_next_scope_error(
                        spirula_gpu::ScopeErrorInject::OutOfMemory {
                            requested_bytes: None,
                            current_bytes: None,
                            budget_bytes: None,
                        },
                    ),
                    Some(TestLossFault::Timeout) => self.context.inject_next_wait_timeout(),
                    None => {}
                }
            }
            let image_loss = configured_image_loss(
                plan,
                &forward.image,
                &target,
                self.loss,
                host_remainder(
                    host_budget,
                    payload_sum(&[frame_host, payload_bytes::<[f64; 3]>(target.capacity())?])?,
                )?,
                plan.uses_gpu_loss()
                    .then_some((&mut self.context, plan.budget.device_bytes)),
                cancel,
            )?;
            drop(target);
            total_loss += image_loss.value;
            let backward_host = host_remainder(
                host_budget,
                payload_sum(&[
                    frame_host,
                    payload_bytes::<PixelGradient>(image_loss.gradients.capacity())?,
                ])?,
            )?;
            let backward_options = GpuRasterVjpOptions {
                max_host_bytes: GpuRasterVjpOptions::default()
                    .max_host_bytes
                    .min(backward_host),
                max_gpu_bytes: GpuRasterVjpOptions::default()
                    .max_gpu_bytes
                    .min(device_remainder(&self.context, plan.budget.device_bytes)?),
                ..GpuRasterVjpOptions::default()
            };
            let backward = GpuBackward::run(
                &mut self.context,
                &request,
                &forward,
                &image_loss.gradients,
                backward_options,
                cancel,
            )?;
            for (sum, gradient) in summed.iter_mut().zip(backward.parameters.gradients) {
                sum.mean
                    .iter_mut()
                    .zip(gradient.mean)
                    .for_each(|(a, b)| *a += b);
                sum.rotation_wxyz
                    .iter_mut()
                    .zip(gradient.rotation_wxyz)
                    .for_each(|(a, b)| *a += b);
                sum.scale_log
                    .iter_mut()
                    .zip(gradient.scale_log)
                    .for_each(|(a, b)| *a += b);
                sum.opacity_logit += gradient.opacity_logit;
                sum.dc
                    .iter_mut()
                    .zip(gradient.dc)
                    .for_each(|(a, b)| *a += b);
            }
        }
        let inv = 1.0 / batch.len() as f64;
        for (index, g) in summed.iter_mut().enumerate() {
            g.source_index = index as u32;
            g.mean.iter_mut().for_each(|v| *v *= inv);
            g.rotation_wxyz.iter_mut().for_each(|v| *v *= inv);
            g.scale_log.iter_mut().for_each(|v| *v *= inv);
            g.opacity_logit *= inv;
            g.dc.iter_mut().for_each(|v| *v *= inv);
        }
        if !(total_loss * inv).is_finite() {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "loss",
                "batch loss is non-finite",
            ));
        }
        // Adam stages candidate parameters and two candidate moment arrays;
        // all per-frame forward/loss/backward allocations have been dropped.
        host_remainder(
            host_budget,
            payload_sum(&[
                base_host,
                payload_bytes::<TrainableSplat>(self.parameters.len())?,
                payload_bytes::<[f64; 14]>(self.parameters.len())?,
                payload_bytes::<[f64; 14]>(self.parameters.len())?,
            ])?,
        )?;
        let retained_host_bytes =
            payload_sum(&[payload_bytes::<ParameterGradient>(summed.capacity())?, 256])?;
        let gradients = ParameterVjpOutput {
            contract_version: spirula_render::PARAMETER_VJP_CONTRACT_VERSION,
            gradients: summed,
            retained_host_bytes,
            host_peak_bound_bytes: retained_host_bytes,
        };
        gradients.validate(self.parameters.len())?;
        let adam_options = scheduled_adam_options(plan, schedule, self.adam_options)?;
        self.adam
            .update(&mut self.parameters, &gradients, adam_options, cancel)?;
        Ok(TrainingStepResult {
            loss: total_loss * inv,
            splats: self.parameters.len() as u64,
        })
    }
}

impl CpuTrainingStep {
    pub fn new(
        splats: Vec<GaussianSplat>,
        loss: LossOptions,
        adam_options: AdamOptions,
    ) -> Result<Self, DomainError> {
        if splats.is_empty() {
            return Err(err(
                ErrorCode::InvalidArgument,
                "splats",
                "training scene is empty",
            ));
        }
        Ok(Self {
            parameters: splats
                .iter()
                .copied()
                .map(TrainableSplat::from_splat)
                .collect(),
            adam: AdamState::new(splats.len()),
            loss,
            adam_options,
            thresholds: RenderThresholds::default(),
        })
    }
    fn request(
        &self,
        dataset: &ParsedDataset,
        frame: &LoadedRgbFrame,
    ) -> Result<RenderRequest, DomainError> {
        let meta = dataset.frames.get(frame.frame_index).ok_or_else(|| {
            err(
                ErrorCode::InvalidArgument,
                "frame",
                "frame index is out of range",
            )
        })?;
        let c = meta.c2w;
        let rotation =
            Mat3::from_row_slice(&[c[0], c[1], c[2], c[4], c[5], c[6], c[8], c[9], c[10]]);
        let translation = spirula_core::Vec3::new(c[3], c[7], c[11]);
        let camera = spirula_core::PinholeCamera::try_new(
            frame.width,
            frame.height,
            f64::from(meta.intrins[0]),
            f64::from(meta.intrins[1]),
            f64::from(meta.intrins[2]),
            f64::from(meta.intrins[3]),
            OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0)?,
            CameraPose::try_new(rotation, translation)?,
        )?;
        let splats: Vec<_> = self
            .parameters
            .iter()
            .map(TrainableSplat::to_splat)
            .collect::<Result<_, _>>()?;
        RenderRequest::try_new(
            camera,
            SplatSet::try_from_splats(splats)?,
            RenderPrimitive::Gaussian3d,
            ColorSpace::LinearRgb,
            0,
            self.thresholds,
        )
    }
}

impl TrainingStep for CpuTrainingStep {
    fn execute(
        &mut self,
        plan: &TrainPlan,
        dataset: &ParsedDataset,
        batch: &[LoadedRgbFrame],
        schedule: StepSchedule,
        cancel: &CancelToken,
    ) -> Result<TrainingStepResult, DomainError> {
        cancel.check()?;
        validate_schedule_step(self.adam.step, schedule)?;
        if batch.is_empty() {
            return Err(err(
                ErrorCode::InvalidArgument,
                "batch",
                "training batch is empty",
            ));
        }
        let host_budget = schedule.kernel_host_byte_budget.min(plan.budget.host_bytes);
        let base_host = payload_sum(&[
            payload_bytes::<TrainableSplat>(self.parameters.capacity())?,
            self.adam.retained_host_bytes(),
            payload_bytes::<ParameterGradient>(self.parameters.len())?,
            256,
        ])?;
        host_remainder(host_budget, base_host)?;
        let mut total_loss = 0.0;
        let mut summed = vec![
            ParameterGradient {
                source_index: 0,
                mean: [0.0; 3],
                rotation_wxyz: [0.0; 4],
                scale_log: [0.0; 3],
                opacity_logit: 0.0,
                dc: [0.0; 3]
            };
            self.parameters.len()
        ];
        for frame in batch {
            cancel.check()?;
            let pixels = u64::from(frame.width) * u64::from(frame.height);
            if pixels.checked_mul(3) != Some(frame.rgb.len() as u64) {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "image",
                    "RGB8 payload must match frame dimensions",
                ));
            }
            let frame_host = payload_sum(&[
                base_host,
                payload_bytes::<GaussianSplat>(self.parameters.len())?,
            ])?;
            let forward_budget = host_remainder(host_budget, frame_host)?;
            let request = self.request(dataset, frame)?;
            let forward = CpuTrainingForward::run(
                &request,
                TrainingForwardOptions {
                    state_policy: spirula_render::ForwardStatePolicy::Save,
                    max_state_host_bytes: forward_budget
                        .min(TrainingForwardOptions::default().max_state_host_bytes),
                    composite: spirula_render::CompositeOptions {
                        max_host_bytes: forward_budget
                            .min(spirula_render::CompositeOptions::default().max_host_bytes),
                        ..spirula_render::CompositeOptions::default()
                    },
                },
            )?;
            let frame_host = payload_sum(&[frame_host, forward.retained_host_bytes])?;
            let pixel_count = usize::try_from(pixels).map_err(|_| {
                err(
                    ErrorCode::ValueOutOfRange,
                    "image",
                    "pixel count exceeds host range",
                )
            })?;
            host_remainder(
                host_budget,
                payload_sum(&[frame_host, payload_bytes::<[f64; 3]>(pixel_count)?])?,
            )?;
            let target = frame
                .rgb
                .as_chunks::<3>()
                .0
                .iter()
                .map(|rgb| {
                    [
                        f64::from(rgb[0]) / 255.0,
                        f64::from(rgb[1]) / 255.0,
                        f64::from(rgb[2]) / 255.0,
                    ]
                })
                .collect::<Vec<_>>();
            let image_loss = configured_image_loss(
                plan,
                &forward.image,
                &target,
                self.loss,
                host_remainder(
                    host_budget,
                    payload_sum(&[frame_host, payload_bytes::<[f64; 3]>(target.capacity())?])?,
                )?,
                None,
                cancel,
            )?;
            drop(target);
            total_loss += image_loss.value;
            let raster = CpuRasterVjp::run(
                &request,
                &forward,
                &image_loss.gradients,
                RasterVjpOptions::default(),
            )?;
            let gradients =
                CpuProjectionVjp::run(&request, &raster, ProjectionVjpOptions::default())?;
            for (sum, gradient) in summed.iter_mut().zip(gradients.gradients) {
                sum.mean
                    .iter_mut()
                    .zip(gradient.mean)
                    .for_each(|(a, b)| *a += b);
                sum.rotation_wxyz
                    .iter_mut()
                    .zip(gradient.rotation_wxyz)
                    .for_each(|(a, b)| *a += b);
                sum.scale_log
                    .iter_mut()
                    .zip(gradient.scale_log)
                    .for_each(|(a, b)| *a += b);
                sum.opacity_logit += gradient.opacity_logit;
                sum.dc
                    .iter_mut()
                    .zip(gradient.dc)
                    .for_each(|(a, b)| *a += b);
            }
        }
        if batch.is_empty() {
            return Err(err(
                ErrorCode::InvalidArgument,
                "batch",
                "training batch is empty",
            ));
        }
        let inv = 1.0 / batch.len() as f64;
        for g in &mut summed {
            g.mean.iter_mut().for_each(|v| *v *= inv);
            g.rotation_wxyz.iter_mut().for_each(|v| *v *= inv);
            g.scale_log.iter_mut().for_each(|v| *v *= inv);
            g.opacity_logit *= inv;
            g.dc.iter_mut().for_each(|v| *v *= inv);
        }
        let gradients = ParameterVjpOutput {
            contract_version: spirula_render::PARAMETER_VJP_CONTRACT_VERSION,
            gradients: summed,
            retained_host_bytes: (self.parameters.capacity()
                * std::mem::size_of::<ParameterGradient>()) as u64
                + 256,
            host_peak_bound_bytes: u64::MAX,
        };
        let adam_options = scheduled_adam_options(plan, schedule, self.adam_options)?;
        self.adam
            .update(&mut self.parameters, &gradients, adam_options, cancel)?;
        Ok(TrainingStepResult {
            loss: total_loss * inv,
            splats: self.parameters.len() as u64,
        })
    }
}
impl AdamState {
    pub(crate) fn first_len(&self) -> usize {
        self.first.len()
    }
    pub fn new(count: usize) -> Self {
        Self {
            step: 0,
            first: vec![[0.0; 14]; count],
            second: vec![[0.0; 14]; count],
        }
    }
    pub fn retained_host_bytes(&self) -> u64 {
        (self.first.capacity() + self.second.capacity()) as u64 * 14 * 8 + 64
    }

    pub(crate) fn checkpoint_value(&self) -> serde_json::Value {
        serde_json::json!({"step": self.step, "first": self.first, "second": self.second})
    }

    pub(crate) fn from_checkpoint_value(
        value: &serde_json::Value,
        count: usize,
    ) -> Result<Self, DomainError> {
        let object = value.as_object().ok_or_else(|| {
            err(
                ErrorCode::MalformedRecord,
                "adam",
                "Adam state must be an object",
            )
        })?;
        let step = object
            .get("step")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| err(ErrorCode::MalformedRecord, "adam.step", "Adam step missing"))?;
        let parse = |key: &str| -> Result<Vec<[f64; 14]>, DomainError> {
            let rows = object
                .get(key)
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| err(ErrorCode::MalformedRecord, key, "Adam moment array missing"))?;
            if rows.len() != count {
                return Err(err(
                    ErrorCode::IntegrityMismatch,
                    key,
                    "Adam moment count differs from parameters",
                ));
            }
            rows.iter()
                .map(|row| {
                    let values = row.as_array().ok_or_else(|| {
                        err(
                            ErrorCode::MalformedRecord,
                            key,
                            "Adam moment row is not an array",
                        )
                    })?;
                    if values.len() != 14 {
                        return Err(err(
                            ErrorCode::IntegrityMismatch,
                            key,
                            "Adam moment row must contain 14 values",
                        ));
                    }
                    let mut out = [0.0; 14];
                    for (index, value) in values.iter().enumerate() {
                        out[index] = value.as_f64().ok_or_else(|| {
                            err(
                                ErrorCode::MalformedRecord,
                                key,
                                "Adam moment is not a number",
                            )
                        })?;
                    }
                    if out.iter().any(|value| !value.is_finite()) {
                        return Err(err(
                            ErrorCode::ValueOutOfRange,
                            key,
                            "Adam moment is non-finite",
                        ));
                    }
                    Ok(out)
                })
                .collect()
        };
        Ok(Self {
            step,
            first: parse("first")?,
            second: parse("second")?,
        })
    }
    pub fn update(
        &mut self,
        params: &mut [TrainableSplat],
        gradients: &ParameterVjpOutput,
        options: AdamOptions,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        if params.len() != gradients.gradients.len() || self.first.len() != params.len() {
            return Err(err(
                ErrorCode::InvalidArgument,
                "adam",
                "parameter, gradient and moment lengths differ",
            ));
        }
        if ![
            options.means_lr,
            options.scales_lr,
            options.rotation_lr,
            options.opacity_lr,
            options.dc_lr,
            options.beta1,
            options.beta2,
            options.epsilon,
        ]
        .iter()
        .all(|v| v.is_finite())
            || !(0.0..1.0).contains(&options.beta1)
            || !(0.0..1.0).contains(&options.beta2)
            || options.epsilon <= 0.0
        {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "adam",
                "invalid Adam options",
            ));
        }
        for g in &gradients.gradients {
            g.validate()?;
        }
        let next = self
            .step
            .checked_add(1)
            .ok_or_else(|| err(ErrorCode::ValueOutOfRange, "step", "Adam step overflow"))?;
        let b1 = 1.0 - options.beta1.powf(next as f64);
        let b2 = 1.0 - options.beta2.powf(next as f64);
        let mut candidate = params.to_vec();
        let mut first = self.first.clone();
        let mut second = self.second.clone();
        for (idx, (p, g)) in candidate.iter_mut().zip(&gradients.gradients).enumerate() {
            cancel.check()?;
            let values = [
                g.mean[0],
                g.mean[1],
                g.mean[2],
                g.rotation_wxyz[0],
                g.rotation_wxyz[1],
                g.rotation_wxyz[2],
                g.rotation_wxyz[3],
                g.scale_log[0],
                g.scale_log[1],
                g.scale_log[2],
                g.opacity_logit,
                g.dc[0],
                g.dc[1],
                g.dc[2],
            ];
            let lrs = [options.means_lr; 3]
                .into_iter()
                .chain([options.rotation_lr; 4])
                .chain([options.scales_lr; 3])
                .chain([options.opacity_lr])
                .chain([options.dc_lr; 3]);
            for (j, (grad, lr)) in values.into_iter().zip(lrs).enumerate() {
                first[idx][j] = options.beta1 * first[idx][j] + (1.0 - options.beta1) * grad;
                second[idx][j] =
                    options.beta2 * second[idx][j] + (1.0 - options.beta2) * grad * grad;
                let delta =
                    lr * (first[idx][j] / b1) / ((second[idx][j] / b2).sqrt() + options.epsilon);
                if j < 3 {
                    p.mean[j] -= delta;
                } else if j < 7 {
                    p.rotation_wxyz[j - 3] -= delta;
                } else if j < 10 {
                    p.scale_log[j - 7] -= delta;
                } else if j == 10 {
                    p.opacity_logit -= delta;
                } else {
                    p.dc[j - 11] -= delta;
                }
            }
            if !p.finite() {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "adam",
                    "update produced non-finite parameters",
                ));
            }
            let normalized = try_quat_wxyz(
                p.rotation_wxyz[0],
                p.rotation_wxyz[1],
                p.rotation_wxyz[2],
                p.rotation_wxyz[3],
            )?;
            p.rotation_wxyz = quat_wxyz(&normalized);
            p.to_splat()?;
        }
        params.copy_from_slice(&candidate);
        self.first = first;
        self.second = second;
        self.step = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_render::{
        COMPOSITE_CONTRACT_VERSION, CompositePixel, PARAMETER_VJP_CONTRACT_VERSION,
    };

    fn image(pixel: CompositePixel) -> CompositeImage {
        CompositeImage {
            contract_version: COMPOSITE_CONTRACT_VERSION,
            width: 1,
            height: 1,
            alpha_cutoff: 1e-4,
            effective_alpha_cutoff: 1e-4,
            early_out_transmittance: 1e-4,
            effective_early_out: 1e-4,
            background: spirula_render::BackgroundPolicy::Constant([0.0; 3]),
            pixels: vec![pixel],
        }
    }
    fn gradient() -> ParameterVjpOutput {
        ParameterVjpOutput {
            contract_version: PARAMETER_VJP_CONTRACT_VERSION,
            gradients: vec![ParameterGradient {
                source_index: 0,
                mean: [1.0; 3],
                rotation_wxyz: [0.0; 4],
                scale_log: [0.0; 3],
                opacity_logit: 0.0,
                dc: [0.0; 3],
            }],
            retained_host_bytes: std::mem::size_of::<ParameterGradient>() as u64 + 256,
            host_peak_bound_bytes: 4096,
        }
    }
    fn splat() -> GaussianSplat {
        GaussianSplat::try_new(
            Vec3::new(0.0, 0.0, 1.0),
            try_quat_wxyz(1.0, 0.0, 0.0, 0.0).unwrap(),
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
            Vec3::new(0.0, 0.0, 0.0),
        )
        .unwrap()
    }

    #[test]
    fn stale_schedule_step_is_rejected_before_execution() {
        let schedule = StepSchedule {
            step: 3,
            total_steps: 4,
            lr_max_steps: 4,
            epoch: 0,
            evaluate_after: false,
            kernel_host_byte_budget: 1,
        };
        let error = validate_schedule_step(2, schedule).unwrap_err();
        assert_eq!(error.code(), ErrorCode::InvalidState);
        assert_eq!(
            error.context_value(spirula_core::ContextKey::Field),
            Some("step")
        );
    }

    #[test]
    fn scheduled_learning_rate_matches_reference_geometric_decay() {
        let value = scheduled_learning_rate(1, 4, 1.0, Some(0.0625));
        assert!((value - 0.5).abs() < 1e-12);
        assert_eq!(scheduled_learning_rate(9, 4, 0.0, Some(1.0)), 0.0);
        assert_eq!(scheduled_learning_rate(0, 4, 1.0, None), 1.0);
    }

    #[test]
    fn production_default_options_consume_plan_rates() {
        let plan = crate::resolve_train_plan_from_config(
            spirula_core::TrainConfig {
                num_iterations: 4,
                max_steps: Some(4),
                means_lr: 0.5,
                means_lr_final: Some(0.0625),
                scales_lr: 0.25,
                scales_lr_final: Some(0.125),
                quats_lr: 0.125,
                opacities_lr: 0.75,
                features_dc_lr: 0.375,
                ..spirula_core::TrainConfig::default()
            },
            DatasetSummary {
                dataset_id: "schedule-consumer".into(),
                train_images: 1,
                eval_images: 0,
                validation_images: 0,
                point_count: 1,
                max_width: 1,
                max_height: 1,
            },
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        let options = scheduled_adam_options(
            &plan,
            StepSchedule {
                step: 1,
                total_steps: 4,
                lr_max_steps: 4,
                epoch: 0,
                evaluate_after: false,
                kernel_host_byte_budget: u64::MAX,
            },
            AdamOptions::default(),
        )
        .unwrap();
        assert!((options.means_lr - 0.29730177875).abs() < 1e-8);
        assert!((options.scales_lr - 0.2102241038).abs() < 1e-8);
        assert_eq!(options.rotation_lr, 0.125);
        assert_eq!(options.opacity_lr, 0.75);
        assert_eq!(options.dc_lr, 0.375);
    }

    fn loss_plan() -> TrainPlan {
        crate::resolve_train_plan_from_config(
            spirula_core::TrainConfig {
                num_iterations: 1,
                max_steps: Some(1),
                l1_weight: 1.0,
                l2_weight: 0.0,
                l1_weight_y: 0.0,
                l2_weight_y: 0.0,
                l2_weight_u: 0.0,
                l2_weight_v: 0.0,
                ssim_lambda: 0.0,
                ..spirula_core::TrainConfig::default()
            },
            DatasetSummary {
                dataset_id: "loss-consumer".into(),
                train_images: 1,
                eval_images: 0,
                validation_images: 0,
                point_count: 1,
                max_width: 1,
                max_height: 1,
            },
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap()
    }

    #[test]
    fn production_loss_admits_staging_and_graph_together() {
        let plan = loss_plan();
        let weights = crate::resolve_native_default_loss_weights(
            &LoadedTrainConfig::parse(&plan.config).unwrap().config,
        )
        .unwrap();
        let peak = crate::native_default_loss_host_peak(1, 1, weights).unwrap()
            + 2 * std::mem::size_of::<[f32; 3]>() as u64;
        let rendered = image(CompositePixel::default());
        let target = [[0.5; 3]];
        let error = configured_image_loss(
            &plan,
            &rendered,
            &target,
            LossOptions::default(),
            peak - 1,
            None,
            &CancelToken::new(),
        )
        .unwrap_err();
        assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(
            error.context_value(spirula_core::ContextKey::Field),
            Some("host_bytes")
        );
        configured_image_loss(
            &plan,
            &rendered,
            &target,
            LossOptions::default(),
            peak,
            None,
            &CancelToken::new(),
        )
        .unwrap();
    }

    #[test]
    fn configured_loss_checks_cancel_and_shape_before_conversion() {
        let plan = loss_plan();
        let rendered = image(CompositePixel::default());
        for options in [
            LossOptions::default(),
            LossOptions {
                rgb_weight: 2.0,
                ..LossOptions::default()
            },
        ] {
            let cancel = CancelToken::new();
            cancel.request(spirula_core::CancelReason::User);
            let error = configured_image_loss(&plan, &rendered, &[], options, 0, None, &cancel)
                .unwrap_err();
            assert_eq!(error.code(), ErrorCode::Canceled);
            let error = configured_image_loss(
                &plan,
                &rendered,
                &[],
                options,
                u64::MAX,
                None,
                &CancelToken::new(),
            )
            .unwrap_err();
            assert_eq!(error.code(), ErrorCode::InvalidArgument);
        }
    }

    #[test]
    fn production_default_loss_consumes_plan_weights() {
        let plan = loss_plan();
        let rendered = image(CompositePixel {
            rgb: [0.8, 0.2, 0.4],
            ..Default::default()
        });
        let target = [[0.2, 0.4, 0.1]];
        let configured = configured_image_loss(
            &plan,
            &rendered,
            &target,
            LossOptions::default(),
            u64::MAX,
            None,
            &CancelToken::new(),
        )
        .unwrap();
        let legacy = rgb_loss(&rendered, &target, LossOptions::default()).unwrap();
        assert!(configured.value.is_finite());
        assert_ne!(configured.value, legacy.value);
        assert!(
            configured
                .gradients
                .iter()
                .flat_map(|gradient| gradient.rgb)
                .all(|value| value.is_finite())
        );
    }

    fn gpu_test_worker(
        config: spirula_core::TrainConfig,
    ) -> Option<(GpuTrainingStep, TrainingWorker)> {
        gpu_test_worker_with_batch(config, 1)
    }

    fn gpu_test_worker_with_batch(
        config: spirula_core::TrainConfig,
        batch_size: usize,
    ) -> Option<(GpuTrainingStep, TrainingWorker)> {
        let context = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(context) => context,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                return None;
            }
        };
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/datasets/tiny-colmap");
        let mut dataset =
            spirula_io::load_colmap_dataset(&root, &spirula_io::ColmapLoadConfig::default(), None)
                .unwrap();
        dataset.points.points.truncate(2);
        dataset.frames[0].c2w = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        if batch_size == 2 {
            let mut second = dataset.frames[0].clone();
            second.image_id += 1;
            dataset.frames.push(second);
            dataset.split.train.push(1);
        }
        let plan = resolve_train_plan(
            &TrainPlanRequest::new(
                spirula_core::TrainConfig {
                    num_iterations: 2,
                    max_steps: Some(2),
                    max_train_batch_size: batch_size as i32,
                    sh_degree: 0,
                    ..config
                },
                DatasetSummary {
                    dataset_id: "gpu-loss-worker".into(),
                    train_images: dataset.split.train.len() as u64,
                    eval_images: dataset.split.eval.len() as u64,
                    validation_images: dataset.split.validation.len() as u64,
                    point_count: 2,
                    max_width: dataset.frames[0].width,
                    max_height: dataset.frames[0].height,
                },
                Some(GpuCapabilitySnapshot::from_device_report(
                    context.report().unwrap(),
                )),
            )
            .with_production_gpu_guard(),
        )
        .unwrap();
        let initial = GaussianSplat::try_new(
            Vec3::new(0.0, 0.0, -2.0),
            try_quat_wxyz(1.0, 0.0, 0.0, 0.0).unwrap(),
            Vec3::repeat(-1.0),
            -1.0,
            Vec3::repeat(0.3),
        )
        .unwrap();
        let step = GpuTrainingStep::new(
            context,
            vec![initial; 2],
            LossOptions::default(),
            AdamOptions::default(),
        )
        .unwrap();
        let worker = TrainingWorker::new(
            1,
            plan,
            dataset,
            TrainingWorkerOptions {
                batch_size,
                ..Default::default()
            },
        )
        .unwrap();
        Some((step, worker))
    }

    #[test]
    fn configured_gpu_loss_matches_cpu_and_enforces_graph_budget_with_live_buffers() {
        for (perceptual, lambda, scales) in [
            ("ssim", 0.0, 0),
            ("ssim", 0.2, 0),
            ("ssim_blur_tolerant", 0.2, 0),
            ("ssim_blur_tolerant", 0.2, 2),
        ] {
            let Some((mut step, worker)) = gpu_test_worker(spirula_core::TrainConfig {
                perceptual_loss: perceptual.into(),
                ssim_lambda: lambda,
                num_loss_scales: scales,
                loss_scale_min_pixels: 0,
                densify_loss_map_mode: "loss_full".into(),
                ..Default::default()
            }) else {
                return;
            };
            let plan = worker.plan();
            let mut rendered = image(CompositePixel::default());
            rendered.width = 17;
            rendered.height = 9;
            rendered.pixels = (0..153)
                .map(|i| CompositePixel {
                    rgb: [0.1 + (i % 7) as f64 * 0.1, 0.3, 0.8],
                    ..Default::default()
                })
                .collect();
            let target = vec![[0.2, 0.6, 0.4]; 153];
            let cancel = CancelToken::new();
            let cpu = configured_image_loss(
                plan,
                &rendered,
                &target,
                LossOptions::default(),
                u64::MAX,
                None,
                &cancel,
            )
            .unwrap();
            let weights = crate::resolve_native_default_loss_weights(
                &LoadedTrainConfig::parse(&plan.config).unwrap().config,
            )
            .unwrap();
            let (graph_peak, _) = crate::native_default_loss_gpu_bounds(17, 9, weights).unwrap();
            let live = step
                .context
                .create_buffer(spirula_gpu::BufferDesc {
                    label: spirula_gpu::ResourceLabel::parse("spirula:train:buffer:loss-live-test")
                        .unwrap(),
                    size: 64,
                    usage: spirula_gpu::BufferUsage::STORAGE_COPY,
                })
                .unwrap();
            let before = step.context.resource_accounting();
            let error = configured_image_loss(
                plan,
                &rendered,
                &target,
                LossOptions::default(),
                u64::MAX,
                Some((&mut step.context, graph_peak + 63)),
                &cancel,
            )
            .unwrap_err();
            assert_eq!(error.code(), ErrorCode::AllocationFailed);
            assert_eq!(
                step.context.resource_accounting().peak_bytes,
                before.peak_bytes
            );
            step.context.set_resource_budget(Some(graph_peak + 64));
            let gpu = configured_image_loss(
                plan,
                &rendered,
                &target,
                LossOptions::default(),
                u64::MAX,
                Some((&mut step.context, graph_peak + 64)),
                &cancel,
            )
            .unwrap();
            assert!(
                (gpu.value - cpu.value).abs() <= 2e-5,
                "{perceptual}/{scales}"
            );
            for (a, b) in gpu.gradients.iter().zip(&cpu.gradients) {
                for (ga, gb) in a.rgb.iter().zip(b.rgb) {
                    assert!(
                        (ga - gb).abs() <= 2e-5,
                        "{perceptual}/{scales}: {ga} vs {gb}"
                    );
                }
            }
            assert!(
                step.context.pipeline_cache_stats().entries > 0,
                "must dispatch real loss kernels"
            );
            assert!(step.context.resource_accounting().peak_bytes <= graph_peak + 64);
            assert_eq!(step.context.resource_accounting().current_bytes, 64);
            drop(live);
            assert_eq!(step.context.resource_accounting().current_bytes, 0);
        }
    }

    #[test]
    fn gpu_worker_loss_failures_preserve_committed_model_moments_sampler_and_retry() {
        for (batch_size, fail_frame) in [(1, 0), (2, 1)] {
            for scales in [0, 2] {
                for fault in [
                    TestLossFault::Cancel,
                    TestLossFault::Submit,
                    TestLossFault::OutOfMemory,
                    TestLossFault::Timeout,
                ] {
                    let Some((mut step, mut worker)) = gpu_test_worker_with_batch(
                        spirula_core::TrainConfig {
                            num_loss_scales: scales,
                            loss_scale_min_pixels: 0,
                            ..Default::default()
                        },
                        batch_size,
                    ) else {
                        return;
                    };
                    worker
                        .advance(&mut step, &CancelToken::new())
                        .unwrap()
                        .unwrap();
                    let parameters = step.parameters.clone();
                    let adam = step.adam.clone();
                    let sampler = worker.sampler().clone();
                    let latest = worker.latest().clone();
                    step.next_loss_fault = Some((fail_frame, fault));
                    let error = worker.advance(&mut step, &CancelToken::new()).unwrap_err();
                    let expected = match fault {
                        TestLossFault::Cancel => ErrorCode::Canceled,
                        TestLossFault::OutOfMemory => ErrorCode::AllocationFailed,
                        TestLossFault::Submit | TestLossFault::Timeout => ErrorCode::SubmitFailed,
                    };
                    assert_eq!(error.code(), expected, "{fault:?}/{scales}");
                    assert!(
                        step.next_loss_fault.is_none(),
                        "must reach post-forward loss boundary"
                    );
                    assert_eq!(step.parameters, parameters);
                    assert_eq!(step.adam, adam);
                    assert_eq!(worker.sampler(), &sampler);
                    assert_eq!(worker.latest(), &latest);
                    assert_eq!(worker.completed_steps(), 1);
                    if matches!(fault, TestLossFault::Timeout) {
                        step.context
                            .wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
                            .unwrap();
                    }
                    assert_eq!(step.context.resource_accounting().current_bytes, 0);
                    let pending = step.context.pending_resource_counts();
                    assert_eq!(
                        pending.commands + pending.buffers + pending.textures + pending.stagings,
                        0
                    );
                    worker
                        .advance(&mut step, &CancelToken::new())
                        .unwrap()
                        .unwrap();
                    assert_eq!(step.adam.step, 2);
                    assert_eq!(worker.completed_steps(), 2);
                    assert_ne!(step.parameters, parameters);
                    assert_eq!(step.context.resource_accounting().current_bytes, 0);
                }
            }
        }
    }

    #[test]
    fn configured_gpu_worker_ssim_and_multiscale_change_two_step_state() {
        let mut states = Vec::new();
        for (lambda, scales) in [(0.2, 0), (0.0, 0), (0.2, 2)] {
            let Some((mut step, mut worker)) = gpu_test_worker(spirula_core::TrainConfig {
                ssim_lambda: lambda,
                num_loss_scales: scales,
                loss_scale_min_pixels: 0,
                densify_loss_map_mode: "loss_full".into(),
                ..Default::default()
            }) else {
                return;
            };
            let initial = step.parameters.clone();
            let mut losses = Vec::new();
            for _ in 0..2 {
                let result = worker
                    .advance(&mut step, &CancelToken::new())
                    .unwrap()
                    .unwrap();
                losses.push(result.snapshot.metrics[0].value);
            }
            assert_eq!(step.adam.step, 2);
            assert_ne!(step.parameters, initial);
            assert_eq!(step.context.resource_accounting().current_bytes, 0);
            states.push((step.parameters, step.adam, losses));
        }
        for alternative in &states[1..] {
            assert_ne!(states[0].0, alternative.0);
            assert_ne!(states[0].1, alternative.1);
            assert_ne!(states[0].2, alternative.2);
        }
    }

    #[test]
    fn historical_schema4_gpu_worker_retains_cpu_loss_execution() {
        let Some((mut legacy_step, mut worker)) = gpu_test_worker(Default::default()) else {
            return;
        };
        let old = TrainPlan::from_json(include_str!(
            "../../../fixtures/train-plan/configured-v4/default.plan.json"
        ))
        .unwrap();
        assert!(!old.uses_gpu_loss());
        assert!(worker.plan().uses_gpu_loss());
        let initial = legacy_step.parameters.clone();
        let dataset = worker.dataset();
        let frame = LoadedRgbFrame {
            frame_index: 0,
            image_id: dataset.frames[0].image_id,
            width: dataset.frames[0].width,
            height: dataset.frames[0].height,
            path: dataset.frames[0].path.clone(),
            rgb: vec![128; 64 * 48 * 3],
        };
        let schedule = StepSchedule {
            step: 0,
            total_steps: 2,
            lr_max_steps: 2,
            epoch: 0,
            evaluate_after: false,
            kernel_host_byte_budget: old.budget.host_bytes,
        };
        legacy_step
            .execute(&old, dataset, &[frame], schedule, &CancelToken::new())
            .unwrap();
        let legacy_pipelines = legacy_step.context.pipeline_cache_stats().entries;
        let (mut current_step, _) = gpu_test_worker(Default::default()).unwrap();
        assert_eq!(current_step.parameters, initial);
        worker
            .advance(&mut current_step, &CancelToken::new())
            .unwrap()
            .unwrap();
        assert!(
            current_step.context.pipeline_cache_stats().entries > legacy_pipelines,
            "new worker must create loss pipelines in addition to identical forward/backward pipelines"
        );
        assert!(
            current_step.context.resource_accounting().peak_bytes
                > legacy_step.context.resource_accounting().peak_bytes
        );
        assert_eq!(current_step.context.resource_accounting().current_bytes, 0);
        assert_eq!(legacy_step.context.resource_accounting().current_bytes, 0);
    }

    #[test]
    fn rgb_l2_returns_mean_loss_and_pixel_vjp() {
        let loss = rgb_loss(
            &image(CompositePixel {
                rgb: [0.8, 0.2, 0.4],
                ..Default::default()
            }),
            &[[0.2, 0.4, 0.1]],
            LossOptions::default(),
        )
        .unwrap();
        assert!((loss.value - 0.49).abs() < 1e-12);
        for (actual, expected) in loss.gradients[0].rgb.into_iter().zip([1.2, -0.4, 0.6]) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
    #[test]
    fn adam_matches_first_step_and_normalizes_rotation() {
        let mut params = vec![TrainableSplat::from_splat(splat())];
        let mut adam = AdamState::new(1);
        adam.update(
            &mut params,
            &gradient(),
            AdamOptions {
                means_lr: 0.1,
                ..AdamOptions::default()
            },
            &CancelToken::new(),
        )
        .unwrap();
        assert!((params[0].mean[0] + 0.1).abs() < 1e-8);
        assert!((params[0].rotation_wxyz.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(adam.step, 1);
        assert!(params[0].to_splat().is_ok());
    }
    #[test]
    fn invalid_gradient_and_cancel_publish_no_parameter_update() {
        let mut params = vec![TrainableSplat::from_splat(splat())];
        let before = params.clone();
        let mut bad = gradient();
        bad.gradients[0].mean[0] = f64::NAN;
        assert!(
            AdamState::new(1)
                .update(
                    &mut params,
                    &bad,
                    AdamOptions::default(),
                    &CancelToken::new()
                )
                .is_err()
        );
        assert_eq!(params, before);
        let token = CancelToken::new();
        token.request(spirula_core::CancelReason::User);
        assert_eq!(
            AdamState::new(1)
                .update(&mut params, &gradient(), AdamOptions::default(), &token)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );
        assert_eq!(params, before);
    }

    #[test]
    fn invalid_later_parameter_does_not_publish_earlier_moments() {
        let mut params = vec![TrainableSplat::from_splat(splat()); 2];
        params[1].scale_log = [1000.0; 3];
        let before_params = params.clone();
        let mut gradients = gradient();
        gradients.gradients.push(gradients.gradients[0]);
        let mut adam = AdamState::new(2);
        let before_adam = adam.clone();
        assert!(
            adam.update(
                &mut params,
                &gradients,
                AdamOptions::default(),
                &CancelToken::new()
            )
            .is_err()
        );
        assert_eq!(params, before_params);
        assert_eq!(adam, before_adam);
    }
}
