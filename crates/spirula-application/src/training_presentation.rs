use std::path::Path;
use std::time::Instant;

use spirula_core::{
    CancelToken, FrameCopyReport, PresentationPathKind, PresentedFrame, TrainConfig,
};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{ColmapLoadConfig, load_colmap_dataset};
use spirula_train::TrainingCheckpoint;
use spirula_train::{render_gpu_parameters, run_gpu_dataset, run_gpu_dataset_from_checkpoint};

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
