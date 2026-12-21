use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use spirula_core::{DomainError, ErrorCode};

use crate::diagnostics::ScopeClass;
use crate::resource::wgpu_scoped;
use crate::{GpuContext, PipelineKey};

const MAX_PASSES: usize = 256;
const QUERY_BYTES: u64 = 8;
const RESOLVE_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Default)]
pub struct GpuStageTiming {
    pub calls: usize,
    pub gpu_ns: Option<f64>,
    pub host_ns: u128,
}

#[derive(Debug, Default)]
pub struct GpuStageTimingReport {
    pub gpu_timestamps: bool,
    pub dropped_passes: usize,
    pub stages: BTreeMap<&'static str, GpuStageTiming>,
    pub work_counts: BTreeMap<&'static str, u64>,
}

struct PassTiming {
    stage: &'static str,
    host_ns: u128,
}

pub(crate) struct StageTimingCapture {
    queries: Option<wgpu::QuerySet>,
    passes: Vec<PassTiming>,
    submitted_passes: usize,
    report: GpuStageTimingReport,
}

impl StageTimingCapture {
    pub(crate) fn compute_writes(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let index = self.passes.len();
        if index == MAX_PASSES {
            return None;
        }
        let begin = (index * 2) as u32;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: self.queries.as_ref()?,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(begin + 1),
        })
    }

    pub(crate) fn record_pass(&mut self, stage: &'static str, start: Instant) {
        if self.passes.len() == MAX_PASSES {
            self.report.dropped_passes += 1;
        } else {
            self.passes.push(PassTiming {
                stage,
                host_ns: start.elapsed().as_nanos(),
            });
        }
    }

    pub(crate) fn mark_submitted(&mut self) {
        self.submitted_passes = self.passes.len();
    }

    pub(crate) fn discard_pending(&mut self) {
        self.passes.truncate(self.submitted_passes);
    }
}

pub(crate) fn compute_stage(key: &PipelineKey) -> Option<&'static str> {
    match (key.shader_name.as_str(), key.entry_point.as_str()) {
        ("projection-tiles", "project" | "project_resident") => Some("projection"),
        ("projection-tiles", "scan" | "scan_tile_counts" | "scan_tile_blocks") => {
            Some("projection_scan")
        }
        ("projection-tiles", "emit" | "emit_tile_offsets") => Some("tile_emit"),
        (
            "projection-tiles",
            "projection_metadata"
            | "projection_device_metadata"
            | "projection_reduce_metadata"
            | "projection_compact_metadata"
            | "projection_reduce_compact_metadata",
        ) => Some("projection_metadata"),
        ("compositing", "pack_resident" | "pack_resident_colors") => Some("raster_pack"),
        ("sort-raster", "raster")
        | ("compositing", "composite" | "composite_saved" | "composite_saved_macro") => {
            Some("raster_forward")
        }
        ("sort-raster", "keys" | "keys_resident") => Some("sort_keys"),
        ("sort-raster", "histogram") => Some("sort_histogram"),
        ("sort-raster", "prefix") => Some("sort_prefix"),
        ("sort-raster", "prefix_blocks") => Some("sort_prefix_blocks"),
        ("sort-raster" | "sort-radix-scatter", "scatter") => Some("sort_scatter"),
        ("sort-raster", "ranges" | "ranges_in_place") => Some("sort_ranges"),
        ("view-color", "view_color" | "view_color_resident" | "view_color_projected") => {
            Some("sh_forward")
        }
        (
            "view-color",
            "view_color_device_raster"
            | "view_color_projected_raster"
            | "view_color_compact_raster",
        ) => Some("sh_backward_device_raster"),
        ("projection-vjp", "parameter_vjp_device_raster" | "parameter_vjp_compact_raster") => {
            Some("projection_backward_device_raster")
        }
        (
            "native-update",
            "native_update" | "native_update_device_radii" | "native_update_device_gradients",
        ) => Some("adam_update"),
        ("native-update", "native_update_device_color") => Some("adam_update_color"),
        ("native-update", "native_update_device_geometry") => Some("adam_update_geometry_publish"),
        ("native-update", "native_read_step") => Some("adam_publish"),
        ("native-update", "native_validate_publication") => Some("adam_validate_publication"),
        ("native-update", "native_scatter_color") => Some("adam_color_scatter"),
        ("native-update", "native_scatter_projection") => Some("adam_projection_scatter"),
        ("native-update", "native_update_fused_projection") => Some("adam_fused_projection"),
        ("native-rgb-loss", "pixels") => Some("rgb_loss"),
        ("native-loss-images", "pack") => Some("loss_image_pack"),
        ("native-ssim" | "native-ssim-bt", _) => Some("ssim_loss"),
        ("native-pixel-adjoint", "rgb" | "ssim") => Some("pixel_adjoint"),
        ("raster-vjp", "clear") => Some("raster_backward_clear"),
        ("raster-vjp", "raster_vjp" | "raster_vjp_saved" | "raster_vjp_tile") => {
            Some("raster_backward")
        }
        _ => None,
    }
}

impl GpuContext {
    /// Capture at most 256 compute passes for one step. A device without the
    /// timestamp feature records host encoding durations for the same passes.
    pub fn start_stage_timing(&mut self) -> Result<(), DomainError> {
        self.stage_timing = None;
        let queries = self
            .backend_device_queue()
            .filter(|(device, _)| device.features().contains(wgpu::Features::TIMESTAMP_QUERY))
            .map(|(device, _)| {
                wgpu_scoped(&device, ScopeClass::Resource, None, || {
                    device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some("spirula:gpu:timing:queries"),
                        ty: wgpu::QueryType::Timestamp,
                        count: (MAX_PASSES * 2) as u32,
                    })
                })
            })
            .transpose()?;
        self.stage_timing = Some(StageTimingCapture {
            report: GpuStageTimingReport {
                gpu_timestamps: queries.is_some(),
                ..Default::default()
            },
            queries,
            passes: Vec::new(),
            submitted_passes: 0,
        });
        Ok(())
    }

    pub fn stage_timing_active(&self) -> bool {
        self.stage_timing.is_some()
    }

    pub fn record_stage_work_count(&mut self, name: &'static str, count: u32) {
        if let Some(capture) = &mut self.stage_timing {
            *capture.report.work_counts.entry(name).or_default() += u64::from(count);
        }
    }

    pub fn record_host_stage_timing(&mut self, stage: &'static str, start: Instant) {
        if let Some(capture) = &mut self.stage_timing {
            let entry = capture.report.stages.entry(stage).or_default();
            entry.calls += 1;
            entry.host_ns += start.elapsed().as_nanos();
        }
    }

    /// Resolve the submitted pass timestamps once after the step has settled.
    /// The diagnostic submission and its two scratch buffers are separate from
    /// the training resource counters. Each buffer is bounded at 4 KiB.
    pub fn finish_stage_timing(&mut self) -> Result<GpuStageTimingReport, DomainError> {
        let Some(mut capture) = self.stage_timing.take() else {
            return Err(timing_error("no active GPU stage capture"));
        };
        capture.discard_pending();
        let gpu_ns = match (&capture.queries, self.backend_device_queue()) {
            (Some(queries), Some((device, queue))) if !capture.passes.is_empty() => {
                Some(resolve(&device, &queue, queries, capture.passes.len())?)
            }
            _ => None,
        };
        for (index, pass) in capture.passes.into_iter().enumerate() {
            let entry = capture.report.stages.entry(pass.stage).or_default();
            entry.calls += 1;
            entry.host_ns += pass.host_ns;
            if let Some(values) = &gpu_ns {
                *entry.gpu_ns.get_or_insert(0.0) += values[index];
            }
        }
        Ok(capture.report)
    }
}

fn resolve(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    queries: &wgpu::QuerySet,
    passes: usize,
) -> Result<Vec<f64>, DomainError> {
    let count = (passes * 2) as u32;
    let bytes = u64::from(count) * QUERY_BYTES;
    let (readback, command) = wgpu_scoped(device, ScopeClass::Resource, None, || {
        let resolved = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spirula:gpu:timing:resolve"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spirula:gpu:timing:readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spirula:gpu:timing:encoder"),
        });
        encoder.resolve_query_set(queries, 0..count, &resolved, 0);
        encoder.copy_buffer_to_buffer(&resolved, 0, &readback, 0, bytes);
        (readback, encoder.finish())
    })?;
    let submission = wgpu_scoped(device, ScopeClass::Submit, None, || queue.submit([command]))?;
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(RESOLVE_TIMEOUT),
        })
        .map_err(|error| timing_error(format!("timestamp resolve poll failed: {error}")))?;
    receiver
        .try_recv()
        .map_err(|error| timing_error(format!("timestamp resolve callback missing: {error}")))?
        .map_err(|error| timing_error(format!("timestamp resolve mapping failed: {error}")))?;

    let period = f64::from(queue.get_timestamp_period());
    let view = slice.get_mapped_range().map_err(|error| {
        timing_error(format!(
            "timestamp resolve mapped range unavailable: {error}"
        ))
    })?;
    view.as_chunks::<16>()
        .0
        .iter()
        .map(|pair| {
            let start = u64::from_le_bytes(pair[..8].try_into().expect("timestamp word"));
            let end = u64::from_le_bytes(pair[8..].try_into().expect("timestamp word"));
            end.checked_sub(start)
                .filter(|_| start != 0 && period.is_finite() && period > 0.0)
                .map(|ticks| ticks as f64 * period)
                .ok_or_else(|| timing_error("unavailable or reversed GPU timestamp"))
        })
        .collect()
}

fn timing_error(message: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::Internal, message).expect("stage timing error")
}
