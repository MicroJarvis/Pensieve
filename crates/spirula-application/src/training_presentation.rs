use std::path::{Path, PathBuf};
use std::time::Instant;

use spirula_core::{
    CancelToken, ContextKey, DomainError, ErrorCode, FrameCopyReport, LoadedTrainConfig,
    PresentationPathKind, PresentedFrame, TrainConfig,
};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{
    ColmapLoadConfig, encode_preview_png_rgb8, load_colmap_dataset, publish_preview_png,
};
use spirula_train::TrainingCheckpoint;
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, PlanBudget, TrainPlan, TrainPlanRequest,
    render_gpu_parameters, resolve_train_plan, run_gpu_dataset, run_gpu_dataset_from_checkpoint,
};

/// Cap for training RGB staging length and encoded PNG size (early CLI path).
/// Not a whole-call host peak; concurrent encode/publish peaks stay for S02.
const TRAINING_PNG_MAX_IMAGE_BYTES: u64 = 512 << 20;

/// Bounded metadata returned after training PNG encode + atomic publish.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainingPngSummary {
    pub step: u64,
    pub width: u32,
    pub height: u32,
    pub output_path: PathBuf,
    pub png_bytes: u64,
}

/// Application-owned bridge for a complete tiny training preview. UI receives
/// only a host `PresentedFrame`; it never parses datasets or owns GPU handles.
pub fn produce_training_frame_once(
    dataset_path: &Path,
    steps: u64,
    batch_size: usize,
    cancel: &CancelToken,
) -> Result<PresentedFrame, spirula_core::DomainError> {
    let started = Instant::now();
    let dataset = load_colmap_dataset(dataset_path, &ColmapLoadConfig::default(), Some(cancel))?;
    let result = run_gpu_dataset(
        dataset.clone(),
        TrainConfig::default(),
        steps,
        batch_size,
        cancel,
    )?;
    let mut context = GpuContext::open(&CapabilityRequest::diagnose_default()).map_err(|e| {
        spirula_core::DomainError::try_new(
            spirula_core::ErrorCode::NoAdapter,
            format!("GPU open failed: {e:?}"),
        )
        .expect("gpu error")
    })?;
    let image = render_gpu_parameters(&mut context, &result.parameters, &dataset, 0, cancel)?;
    let mut rgba8 = Vec::with_capacity(image.pixels.len() * 4);
    for pixel in image.pixels {
        for channel in pixel.rgb {
            rgba8.push((channel.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        rgba8.push((pixel.alpha.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    Ok(PresentedFrame {
        frame_id: result.progress.snapshot.step,
        size_generation: 0,
        width: image.width,
        height: image.height,
        rgba8,
        path: PresentationPathKind::ReadbackToHost,
        copies: FrameCopyReport {
            logical_rgba_bytes: (image.width as u64) * (image.height as u64) * 4,
            sync_points: vec!["submit", "wait", "map", "training-step"],
            produce_duration: Some(started.elapsed()),
            unavailable: vec!["wgpu_surface_present"],
            ..FrameCopyReport::default()
        },
        device_label: "training-gpu-readback".into(),
    })
}

pub fn produce_training_frame_with_checkpoint(
    dataset_path: &Path,
    steps: u64,
    batch_size: usize,
    checkpoint_path: Option<&Path>,
    cancel: &CancelToken,
) -> Result<PresentedFrame, spirula_core::DomainError> {
    let started = Instant::now();
    let dataset = load_colmap_dataset(dataset_path, &ColmapLoadConfig::default(), Some(cancel))?;
    let result = run_gpu_dataset(
        dataset.clone(),
        TrainConfig::default(),
        steps,
        batch_size,
        cancel,
    )?;
    if let Some(path) = checkpoint_path {
        let checkpoint = TrainingCheckpoint::new(
            &result.plan,
            result.sampler.clone(),
            result.parameters.clone(),
            result.adam.clone(),
        )?;
        checkpoint.save(path, &result.plan, cancel)?;
    }
    let mut context = GpuContext::open(&CapabilityRequest::diagnose_default()).map_err(|e| {
        spirula_core::DomainError::try_new(
            spirula_core::ErrorCode::NoAdapter,
            format!("GPU open failed: {e:?}"),
        )
        .expect("gpu error")
    })?;
    let image = render_gpu_parameters(&mut context, &result.parameters, &dataset, 0, cancel)?;
    let mut rgba8 = Vec::with_capacity(image.pixels.len() * 4);
    for pixel in image.pixels {
        for channel in pixel.rgb {
            rgba8.push((channel.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        rgba8.push((pixel.alpha.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    Ok(PresentedFrame {
        frame_id: result.progress.snapshot.step,
        size_generation: 0,
        width: image.width,
        height: image.height,
        rgba8,
        path: PresentationPathKind::ReadbackToHost,
        copies: FrameCopyReport {
            logical_rgba_bytes: image.width as u64 * image.height as u64 * 4,
            sync_points: vec!["submit", "wait", "map", "training-step", "checkpoint"],
            produce_duration: Some(started.elapsed()),
            unavailable: vec!["wgpu_surface_present"],
            ..FrameCopyReport::default()
        },
        device_label: "training-gpu-readback".into(),
    })
}

pub fn produce_training_frame_from_checkpoint(
    dataset_path: &Path,
    steps: u64,
    batch_size: usize,
    checkpoint_path: &Path,
    cancel: &CancelToken,
) -> Result<PresentedFrame, spirula_core::DomainError> {
    let started = Instant::now();
    let dataset = load_colmap_dataset(dataset_path, &ColmapLoadConfig::default(), Some(cancel))?;
    let result = run_gpu_dataset_from_checkpoint(
        dataset.clone(),
        TrainConfig::default(),
        steps,
        batch_size,
        checkpoint_path,
        cancel,
    )?;
    let mut context = GpuContext::open(&CapabilityRequest::diagnose_default()).map_err(|e| {
        spirula_core::DomainError::try_new(
            spirula_core::ErrorCode::NoAdapter,
            format!("GPU open failed: {e:?}"),
        )
        .expect("gpu error")
    })?;
    let image = render_gpu_parameters(&mut context, &result.parameters, &dataset, 0, cancel)?;
    let mut rgba8 = Vec::with_capacity(image.pixels.len() * 4);
    for pixel in image.pixels {
        for channel in pixel.rgb {
            rgba8.push((channel.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        rgba8.push((pixel.alpha.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    Ok(PresentedFrame {
        frame_id: result.progress.snapshot.step,
        size_generation: 0,
        width: image.width,
        height: image.height,
        rgba8,
        path: PresentationPathKind::ReadbackToHost,
        copies: FrameCopyReport {
            logical_rgba_bytes: image.width as u64 * image.height as u64 * 4,
            sync_points: vec!["submit", "wait", "map", "training-resume"],
            produce_duration: Some(started.elapsed()),
            unavailable: vec!["wgpu_surface_present"],
            ..FrameCopyReport::default()
        },
        device_label: "training-gpu-readback".into(),
    })
}

fn training_png_err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("message")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

/// Narrow train capability snapshot from an opened application-owned context.
/// Production planning must use this real device report, never a host_test stub.
pub fn train_capability_from_context(
    context: &GpuContext,
) -> Result<GpuCapabilitySnapshot, DomainError> {
    let report = context.report().ok_or_else(|| {
        training_png_err(
            ErrorCode::NoAdapter,
            "gpu",
            "GPU context has no device capability report",
        )
    })?;
    Ok(GpuCapabilitySnapshot::from_device_report(report))
}

/// Application-owned S01.2 admission: open a real context, snapshot capability,
/// resolve the train plan, then drop the context (peak/release for planning).
///
/// UI/CLI must call this (or an equivalent session path) instead of touching
/// GPU/IO directly. A resolved plan is not a trainability claim.
pub fn admit_train_plan(
    loaded: &LoadedTrainConfig,
    dataset: DatasetSummary,
    budget: PlanBudget,
    cancel: &CancelToken,
) -> Result<TrainPlan, DomainError> {
    cancel.check()?;
    let context = GpuContext::open(&CapabilityRequest::diagnose_default()).map_err(|e| {
        training_png_err(
            ErrorCode::NoAdapter,
            "gpu",
            format!("GPU open failed during plan admission: {e:?}"),
        )
    })?;
    cancel.check()?;
    let gpu = train_capability_from_context(&context)?;
    if gpu.is_synthetic_host_test() {
        return Err(training_png_err(
            ErrorCode::NoAdapter,
            "gpu",
            "synthetic host_test capability is not admitted for production planning",
        ));
    }
    let mut request = TrainPlanRequest::from_loaded_config(loaded, dataset, Some(gpu));
    request.budget = budget;
    let plan = resolve_train_plan(&request)?;
    cancel.check()?;
    // Context drops here: planning must not retain device resources.
    drop(context);
    Ok(plan)
}

/// Encode a training host frame as opaque RGB8 PNG and atomically publish it.
///
/// Reuses the shared `spirula-io` preview encode/publish helpers so CLI/UI do
/// not own IO edges. Validates extent / exact RGBA length / RGB staging and
/// encoded-PNG byte caps and cancel **before** any large reserve. On cancel
/// or invalid bytes the destination is left untouched (no partial publication).
pub fn publish_training_frame_png(
    frame: &PresentedFrame,
    output: &Path,
    cancel: &CancelToken,
) -> Result<TrainingPngSummary, DomainError> {
    cancel.check()?;
    if frame.width == 0 || frame.height == 0 {
        return Err(training_png_err(
            ErrorCode::ValueOutOfRange,
            "extent",
            "width and height must be > 0",
        ));
    }
    let expected_rgba =
        PresentedFrame::expected_bytes(frame.width, frame.height).ok_or_else(|| {
            training_png_err(
                ErrorCode::ValueOutOfRange,
                "rgba8",
                "width*height*4 overflow",
            )
        })?;
    let rgb_len_u64 = u64::from(frame.width)
        .checked_mul(u64::from(frame.height))
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| {
            training_png_err(
                ErrorCode::ValueOutOfRange,
                "rgb8",
                "width*height*3 overflow",
            )
        })?;
    if rgb_len_u64 > TRAINING_PNG_MAX_IMAGE_BYTES {
        return Err(training_png_err(
            ErrorCode::ValueOutOfRange,
            "max_image_bytes",
            "training RGB staging exceeds encoded PNG byte cap",
        ));
    }
    if frame.rgba8.len() != expected_rgba {
        return Err(training_png_err(
            ErrorCode::InvalidArgument,
            "rgba8",
            format!(
                "rgba8 len {} != expected {expected_rgba}",
                frame.rgba8.len()
            ),
        ));
    }
    let rgb_len = usize::try_from(rgb_len_u64).map_err(|_| {
        training_png_err(
            ErrorCode::ValueOutOfRange,
            "rgb8",
            "rgb8 length exceeds usize",
        )
    })?;
    // Exact RGBA length already implies no trailing remainder; reject anyway if
    // the slice shape ever diverges so we never silently drop bytes.
    let (pixels, remainder) = frame.rgba8.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(training_png_err(
            ErrorCode::InvalidArgument,
            "rgba8",
            format!(
                "rgba8 trailing {} byte(s) after RGBA packing",
                remainder.len()
            ),
        ));
    }
    cancel.check()?;

    let mut rgb8 = Vec::new();
    rgb8.try_reserve_exact(rgb_len).map_err(|_| {
        training_png_err(
            ErrorCode::AllocationFailed,
            "rgb8",
            "host rgb8 allocation failed",
        )
    })?;
    for pixel in pixels {
        rgb8.extend_from_slice(&pixel[..3]);
    }
    debug_assert_eq!(rgb8.len(), rgb_len);
    cancel.check()?;

    let png = encode_preview_png_rgb8(
        frame.width,
        frame.height,
        &rgb8,
        TRAINING_PNG_MAX_IMAGE_BYTES,
    )?;
    publish_preview_png(output, &png, Some(cancel))?;
    Ok(TrainingPngSummary {
        step: frame.frame_id,
        width: frame.width,
        height: frame.height,
        output_path: output.to_path_buf(),
        png_bytes: png.len() as u64,
    })
}

/// Train (optionally checkpoint), render a host frame, then publish PNG.
///
/// CLI passes dataset/steps/batch/output/checkpoint/resume only; encode and
/// atomic publish stay inside application.
pub fn produce_training_png_with_checkpoint(
    dataset_path: &Path,
    steps: u64,
    batch_size: usize,
    output: &Path,
    checkpoint_path: Option<&Path>,
    cancel: &CancelToken,
) -> Result<TrainingPngSummary, spirula_core::DomainError> {
    let frame = produce_training_frame_with_checkpoint(
        dataset_path,
        steps,
        batch_size,
        checkpoint_path,
        cancel,
    )?;
    publish_training_frame_png(&frame, output, cancel)
}

/// Resume from checkpoint, render a host frame, then publish PNG.
pub fn produce_training_png_from_checkpoint(
    dataset_path: &Path,
    steps: u64,
    batch_size: usize,
    output: &Path,
    checkpoint_path: &Path,
    cancel: &CancelToken,
) -> Result<TrainingPngSummary, spirula_core::DomainError> {
    let frame = produce_training_frame_from_checkpoint(
        dataset_path,
        steps,
        batch_size,
        checkpoint_path,
        cancel,
    )?;
    publish_training_frame_png(&frame, output, cancel)
}
