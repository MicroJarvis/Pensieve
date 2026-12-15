use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use spirula_core::{DomainError, ErrorCode};

use crate::diagnostics::{DiagnosticKind, GpuOperation, ScopeClass};
use crate::resource::wgpu_scoped;
use crate::{GpuContext, GpuWorkCounters, PipelineKey};

const MAX_PASSES: usize = 256;
const QUERY_BYTES: u64 = 8;
const RESOLVE_TIMEOUT: Duration = Duration::from_secs(30);
static NEXT_CAPTURE: AtomicU64 = AtomicU64::new(1);
const DIAGNOSTIC_LABEL: &str = "spirula:gpu:timing:submission";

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

#[derive(Default)]
struct SubmissionTiming {
    id: u64,
    pass_end: usize,
    resources: ResourceSnapshot,
    work: GpuWorkCounters,
    upload_ns: u128,
    readback_ns: u128,
    submit_ns: u128,
    wait_ns: u128,
    map_ns: u128,
}

#[derive(Default)]
struct ResourceSnapshot {
    allocations: u64,
    allocated: u64,
    releases: u64,
    released: u64,
    live: u64,
    peak: u64,
}

pub(crate) struct ResourceTiming {
    initial_bytes: u64,
    last_change: Instant,
    live_bytes: u64,
    peak_bytes: u64,
    allocated_bytes: u64,
    allocation_count: u64,
    largest_allocation_bytes: u64,
    released_bytes: u64,
    release_count: u64,
    live_byte_ns: u128,
}

impl ResourceTiming {
    pub(crate) fn new(live_bytes: u64) -> Self {
        Self {
            initial_bytes: live_bytes,
            last_change: Instant::now(),
            live_bytes,
            peak_bytes: live_bytes,
            allocated_bytes: 0,
            allocation_count: 0,
            largest_allocation_bytes: 0,
            released_bytes: 0,
            release_count: 0,
            live_byte_ns: 0,
        }
    }

    fn sample(&mut self, live_bytes: u64) {
        let now = Instant::now();
        self.live_byte_ns += (now - self.last_change).as_nanos() * u128::from(self.live_bytes);
        self.last_change = now;
        self.live_bytes = live_bytes;
        self.peak_bytes = self.peak_bytes.max(live_bytes);
    }

    pub(crate) fn allocate(&mut self, bytes: u64, live_bytes: u64) {
        self.sample(live_bytes);
        self.allocated_bytes = self.allocated_bytes.saturating_add(bytes);
        self.allocation_count += 1;
        self.largest_allocation_bytes = self.largest_allocation_bytes.max(bytes);
    }

    pub(crate) fn release(&mut self, bytes: u64, live_bytes: u64) {
        self.sample(live_bytes);
        self.released_bytes = self.released_bytes.saturating_add(bytes);
        self.release_count += 1;
    }

    fn finish(mut self, counts: &mut BTreeMap<&'static str, u64>) {
        self.sample(self.live_bytes);
        counts.extend([
            ("ledger_live_bytes_at_start", self.initial_bytes),
            ("ledger_allocations", self.allocation_count),
            ("ledger_allocated_bytes", self.allocated_bytes),
            (
                "ledger_largest_allocation_bytes",
                self.largest_allocation_bytes,
            ),
            ("ledger_releases", self.release_count),
            ("ledger_released_bytes", self.released_bytes),
            ("ledger_live_bytes_at_end", self.live_bytes),
            ("ledger_peak_live_bytes", self.peak_bytes),
            (
                "ledger_live_byte_microseconds",
                u64::try_from(self.live_byte_ns / 1_000).unwrap_or(u64::MAX),
            ),
        ]);
    }
}

pub(crate) struct StageTimingCapture {
    id: u64,
    queries: Option<wgpu::QuerySet>,
    passes: Vec<PassTiming>,
    submissions: Vec<SubmissionTiming>,
    readback_submissions: BTreeMap<u64, usize>,
    transfer_ns: [u128; 2],
    last_upload_total: u64,
    work_before: GpuWorkCounters,
    report: GpuStageTimingReport,
}

impl StageTimingCapture {
    pub(crate) fn record_training_clear(&mut self, bytes: u64) {
        let counts = &mut self.report.work_counts;
        *counts.entry("training_clear_calls").or_default() += 1;
        *counts.entry("training_clear_bytes").or_default() += bytes;
    }

    pub(crate) fn encoder_label(&self, stage: &str) -> String {
        format!(
            "spirula:c00:{}:{}:{stage}",
            self.id,
            self.submissions.len() + 1
        )
    }

    pub(crate) fn record_host_stage(&mut self, stage: &'static str, start: Instant) {
        self.add_host_time(stage, start.elapsed().as_nanos());
    }
    fn add_host_time(&mut self, stage: &'static str, ns: u128) {
        let entry = self.report.stages.entry(stage).or_default();
        entry.calls += 1;
        entry.host_ns += ns;
    }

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

    pub(crate) fn mark_submitted(
        &mut self,
        id: u64,
        upload_total: u64,
        resources: Option<&ResourceTiming>,
        readbacks: impl Iterator<Item = u64>,
        started: Instant,
    ) {
        let elapsed = started.elapsed().as_nanos();
        let index = self.submissions.len();
        self.readback_submissions
            .extend(readbacks.map(|readback| (readback, index)));
        let upload_bytes = upload_total.saturating_sub(self.last_upload_total);
        self.last_upload_total = upload_total;
        let totals = ["upload_encode_host", "readback_encode_host"]
            .map(|key| self.report.stages.get(key).map_or(0, |s| s.host_ns));
        let previous = std::mem::replace(&mut self.transfer_ns, totals);
        // Cumulative counters at the submit boundary. Post-wait releases are
        // accounted at the next boundary or by the end-of-step snapshot.
        let resources = resources
            .map(|r| ResourceSnapshot {
                allocations: r.allocation_count,
                allocated: r.allocated_bytes,
                releases: r.release_count,
                released: r.released_bytes,
                live: r.live_bytes,
                peak: r.peak_bytes,
            })
            .unwrap_or_default();
        self.submissions.push(SubmissionTiming {
            resources,
            upload_ns: totals[0] - previous[0],
            readback_ns: totals[1] - previous[1],
            id,
            pass_end: self.passes.len(),
            work: GpuWorkCounters {
                upload_bytes,
                submissions: 1,
                ..GpuWorkCounters::default()
            },
            submit_ns: elapsed,
            ..SubmissionTiming::default()
        });
        self.add_host_time("queue_submit_host", elapsed);
    }

    pub(crate) fn record_wait(&mut self, id: u64, started: Instant) {
        let elapsed = started.elapsed().as_nanos();
        if let Some(submission) = self.submissions.iter_mut().find(|record| record.id == id) {
            submission.work.waits += 1;
            submission.wait_ns += elapsed;
        }
        self.add_host_time("queue_wait_host", elapsed);
    }

    pub(crate) fn record_map(&mut self, id: u64, bytes: u64, started: Instant) {
        let elapsed = started.elapsed().as_nanos();
        if let Some(index) = self.readback_submissions.remove(&id) {
            let submission = &mut self.submissions[index];
            submission.work.readback_maps += 1;
            submission.work.readback_bytes += bytes;
            submission.map_ns += elapsed;
        }
        self.add_host_time("readback_map_host", elapsed);
    }

    pub(crate) fn discard_pending(&mut self) {
        self.passes
            .truncate(self.submissions.last().map_or(0, |record| record.pass_end));
    }
}

pub(crate) fn compute_stage(key: &PipelineKey) -> Option<&'static str> {
    match (key.shader_name.as_str(), key.entry_point.as_str()) {
        ("projection-tiles", "project" | "project_resident") => Some("projection"),
        ("projection-tiles", "scan" | "scan_tile_counts" | "scan_tile_blocks") => {
            Some("projection_scan")
        }
        ("projection-tiles", "emit" | "emit_tile_offsets") => Some("tile_emit"),
        ("projection-tiles", "validate_tile_emission") => Some("tile_emit_validation"),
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
        ("native-update", "native_projection_adam" | "native_projection_compact_adam") => {
            Some("projection_adam")
        }
        ("native-update", "native_color_pack") => Some("color_adam_pack"),
        ("native-update", "native_update_device_geometry") => Some("adam_update_geometry_publish"),
        ("native-update", "native_read_step") => Some("adam_publish"),
        ("native-update", "native_validate_publication") => Some("adam_validate_publication"),
        ("native-update", "native_scatter_color") => Some("adam_color_scatter"),
        ("native-update", "native_scatter_projection") => Some("adam_projection_scatter"),
        ("native-update", "native_refinement_resize") => Some("refinement_resize"),
        ("native-update", "native_refinement_split") => Some("refinement_split"),
        ("native-refinement", "accumulate") => Some("refinement_accumulate"),
        ("native-refinement", "count_dead" | "prefix_dead") => Some("refinement_dead"),
        ("native-refinement", "weights" | "draw_status") => Some("refinement_draw"),
        ("native-refinement", "pair_relocate") => Some("refinement_relocate"),
        ("native-refinement", "pair_growth") => Some("refinement_append"),
        ("native-refinement", "migrate") => Some("refinement_migrate"),
        ("native-refinement", "reset") => Some("refinement_reset"),
        ("native-weighted-sample", _) => Some("weighted_sample"),
        ("native-level1-codec", _) => Some("level1_codec"),
        ("raster-score", _) => Some("raster_score"),
        ("view-color", _) => Some("sh_other"),
        ("projection-vjp", _) => Some("projection_backward"),
        ("native-rgb-loss", "pixels") => Some("rgb_loss"),
        ("native-loss-images", "pack" | "pack_rgb8") => Some("loss_image_pack"),
        (
            "native-appearance-forward",
            "ppisp_vjp_pixels" | "ppisp_vjp_reduce" | "grid_vjp_pixels" | "grid_vjp_8"
            | "grid_vjp_16" | "grid_vjp_reduce",
        ) => Some("appearance_backward"),
        ("native-appearance-forward", "import_loss_adjoint") => Some("appearance_import_loss"),
        ("native-appearance-forward", "export_raster_adjoint") => Some("appearance_export_raster"),
        ("native-appearance-forward", "appearance_adagrad") => Some("appearance_update"),
        ("native-appearance-forward", _) => Some("appearance_forward"),
        ("native-ssim" | "native-ssim-bt", _) => Some("ssim_loss"),
        ("native-pixel-adjoint", "rgb" | "ssim") => Some("pixel_adjoint"),
        ("native-pixel-adjoint", "compact_metrics") => Some("pixel_loss_compact_metrics"),
        ("raster-vjp", "clear") => Some("raster_backward_clear"),
        ("raster-vjp", "raster_vjp" | "raster_vjp_saved" | "raster_vjp_tile") => {
            Some("raster_backward")
        }
        _ => None,
    }
}

impl GpuContext {
    pub(crate) fn stage_encoder_label(
        &self,
        default: &'static str,
        stage: &str,
    ) -> Cow<'static, str> {
        self.stage_timing
            .as_ref()
            .map_or(Cow::Borrowed(default), |capture| {
                Cow::Owned(capture.encoder_label(stage))
            })
    }

    /// Capture at most 256 compute passes for one step. A device without the
    /// timestamp feature records host encoding durations for the same passes.
    pub fn start_stage_timing(&mut self) -> Result<(), DomainError> {
        if self.stage_timing.take().is_some() {
            self.ledger_arc()
                .lock()
                .expect("ledger")
                .take_resource_timing();
        }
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
            id: NEXT_CAPTURE.fetch_add(1, Ordering::Relaxed),
            report: GpuStageTimingReport {
                gpu_timestamps: queries.is_some(),
                ..Default::default()
            },
            queries,
            passes: Vec::new(),
            submissions: Vec::new(),
            readback_submissions: BTreeMap::new(),
            transfer_ns: [0; 2],
            last_upload_total: self.work_counters().upload_bytes,
            work_before: self.work_counters(),
        });
        let ledger = self.ledger_arc();
        let mut ledger = ledger.lock().expect("ledger");
        ledger.start_resource_timing();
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
            capture.record_host_stage(stage, start);
        }
    }

    /// Resolve the submitted pass timestamps once after the step has settled.
    /// The diagnostic submission and its two scratch buffers are separate from
    /// the training resource counters. Each buffer is bounded at 4 KiB.
    pub fn finish_stage_timing(&mut self) -> Result<GpuStageTimingReport, DomainError> {
        let resource_timing = self
            .ledger_arc()
            .lock()
            .expect("ledger")
            .take_resource_timing();
        let Some(mut capture) = self.stage_timing.take() else {
            return Err(timing_error("no active GPU stage capture"));
        };
        if let Some(resource_timing) = resource_timing {
            resource_timing.finish(&mut capture.report.work_counts);
        }
        capture.discard_pending();
        let raw = match (&capture.queries, self.backend_device_queue()) {
            (Some(queries), Some((device, queue))) if !capture.passes.is_empty() => {
                let started = Instant::now();
                let data = resolve(&device, &queue, queries, capture.passes.len())?;
                capture.report.stages.insert(
                    "timestamp_resolve",
                    GpuStageTiming {
                        calls: 1,
                        gpu_ns: None,
                        host_ns: started.elapsed().as_nanos(),
                    },
                );
                Some(data)
            }
            _ => None,
        };
        if capture.queries.is_some()
            || self.report().is_none_or(|r| {
                !r.adapter.features.timestamp_query || r.enabled_features.timestamp_query
            })
        {
            self.record_submission_timings(&capture, raw.as_ref());
        }
        let mut unavailable = BTreeSet::new();
        let mut missing_timestamps = 0;
        for (index, pass) in capture.passes.into_iter().enumerate() {
            let entry = capture.report.stages.entry(pass.stage).or_default();
            entry.calls += 1;
            entry.host_ns += pass.host_ns;
            if let Some(ns) = raw.as_ref().and_then(|data| data.span_ns(index, index)) {
                *entry.gpu_ns.get_or_insert(0.0) += ns;
            } else {
                unavailable.insert(pass.stage);
                missing_timestamps += 1;
            }
        }
        for stage in unavailable {
            capture
                .report
                .stages
                .get_mut(stage)
                .expect("recorded pass")
                .gpu_ns = None;
        }
        if let Some(raw) = raw {
            raw.record_submission_spans(&capture.submissions, &mut capture.report);
        }
        let work = self.work_counters().since(capture.work_before);
        let resolved = capture.report.stages.contains_key("timestamp_resolve");
        capture.report.work_counts.extend([
            ("probe_submissions", u64::from(resolved)),
            ("probe_waits", u64::from(resolved)),
            ("probe_maps", u64::from(resolved)),
            (
                "probe_readback_bytes",
                if resolved {
                    capture
                        .submissions
                        .last()
                        .map_or(0, |s| s.pass_end as u64 * 16)
                } else {
                    0
                },
            ),
        ]);
        capture.report.work_counts.extend([
            ("step_upload_bytes", work.upload_bytes),
            ("step_readback_bytes", work.readback_bytes),
            ("step_submissions", work.submissions),
            ("step_waits", work.waits),
            ("step_readback_maps", work.readback_maps),
            ("capture_sequence", capture.id),
            ("passes_without_gpu_timestamp", missing_timestamps),
            (
                "captured_compute_submissions",
                capture
                    .submissions
                    .iter()
                    .scan(0, |previous, submission| {
                        let has_compute = *previous != submission.pass_end;
                        *previous = submission.pass_end;
                        Some(has_compute)
                    })
                    .filter(|&has_compute| has_compute)
                    .count() as u64,
            ),
        ]);
        Ok(capture.report)
    }

    fn record_submission_timings(
        &mut self,
        capture: &StageTimingCapture,
        raw: Option<&TimestampData>,
    ) {
        let mut first = 0;
        let mut previous_end = None;
        for (index, submission) in capture.submissions.iter().enumerate() {
            let ordinal = index + 1;
            let GpuWorkCounters {
                upload_bytes,
                readback_bytes,
                submissions,
                waits,
                readback_maps,
            } = submission.work;
            let stages = capture.passes[first..submission.pass_end]
                .iter()
                .map(|pass| pass.stage)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>()
                .join(",");
            let gap = raw
                .and_then(|data| {
                    if first == submission.pass_end
                        || data.span_ns(first, submission.pass_end - 1).is_none()
                    {
                        previous_end = None;
                        return None;
                    }
                    let last = previous_end.replace(data.ticks[submission.pass_end - 1].1);
                    Some(data.ticks[first].0.checked_sub(last?)? as f64 * data.period)
                })
                .map_or_else(|| "unavailable".to_owned(), |ns| format!("{ns:.0}"));
            let message = format!(
                "capture={} submit={ordinal} compute_gap_ns={gap} stages={} upload_bytes={upload_bytes} readback_bytes={readback_bytes} submissions={submissions} waits={waits} readback_maps={readback_maps} submit_host_ns={} wait_host_ns={} map_host_ns={} upload_encode_ns={} readback_encode_ns={} alloc_count={} alloc_bytes={} free_count={} free_bytes={} live_bytes={} peak_bytes={}",
                capture.id,
                if stages.is_empty() { "none" } else { &stages },
                submission.submit_ns,
                submission.wait_ns,
                submission.map_ns,
                submission.upload_ns,
                submission.readback_ns,
                submission.resources.allocations,
                submission.resources.allocated,
                submission.resources.releases,
                submission.resources.released,
                submission.resources.live,
                submission.resources.peak,
            );
            self.record_diagnostic(
                DiagnosticKind::Info,
                GpuOperation::Submit,
                Some(DIAGNOSTIC_LABEL),
                None,
                message,
                None,
                None,
                None,
            );
            for (offset, pass) in capture.passes[first..submission.pass_end]
                .iter()
                .enumerate()
            {
                let pass_index = first + offset;
                let gpu_ns = raw
                    .and_then(|data| data.span_ns(pass_index, pass_index))
                    .map_or_else(|| "unavailable".to_owned(), |ns| format!("{ns:.0}"));
                let message = format!(
                    "capture={} submit={ordinal} pass={} stage={} gpu_ns={gpu_ns} encode_host_ns={}",
                    capture.id,
                    pass_index + 1,
                    pass.stage,
                    pass.host_ns,
                );
                self.record_diagnostic(
                    DiagnosticKind::Info,
                    GpuOperation::Dispatch,
                    Some(DIAGNOSTIC_LABEL),
                    None,
                    message,
                    None,
                    None,
                    None,
                );
            }
            first = submission.pass_end;
        }
    }
}

struct TimestampData {
    ticks: Vec<(u64, u64)>,
    period: f64,
}

impl TimestampData {
    fn span_ns(&self, first: usize, last: usize) -> Option<f64> {
        let span = self.ticks.get(first..=last)?;
        if span.iter().any(|&(begin, end)| begin == 0 || end < begin) {
            return None;
        }
        let (begin, _) = *span.first()?;
        let (_, end) = *span.last()?;
        end.checked_sub(begin)
            .filter(|_| self.period.is_finite() && self.period > 0.0)
            .map(|ticks| ticks as f64 * self.period)
    }

    fn record_submission_spans(
        &self,
        submissions: &[SubmissionTiming],
        report: &mut GpuStageTimingReport,
    ) {
        let mut first = 0;
        let mut span_ns = 0.0;
        let mut calls = 0;
        for submission in submissions {
            let end = submission.pass_end;
            if first == end {
                continue;
            }
            let Some(ns) = self.span_ns(first, end - 1) else {
                return;
            };
            span_ns += ns;
            first = end;
            calls += 1;
        }
        report.stages.insert(
            "submission_compute_span",
            GpuStageTiming {
                calls,
                gpu_ns: Some(span_ns),
                host_ns: 0,
            },
        );
    }
}

fn resolve(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    queries: &wgpu::QuerySet,
    passes: usize,
) -> Result<TimestampData, DomainError> {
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
    let ticks = view
        .as_chunks::<16>()
        .0
        .iter()
        .map(|pair| {
            let start = u64::from_le_bytes(pair[..8].try_into().expect("timestamp word"));
            let end = u64::from_le_bytes(pair[8..].try_into().expect("timestamp word"));
            (start, end)
        })
        .collect();
    Ok(TimestampData { ticks, period })
}

fn timing_error(message: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::Internal, message).expect("stage timing error")
}

#[cfg(test)]
mod tests {
    use super::TimestampData;

    #[test]
    fn missing_and_reversed_queries_do_not_produce_a_pass_or_submission_duration() {
        let data = TimestampData {
            ticks: vec![(10, 20), (0, 0), (40, 30), (60, 70)],
            period: 2.0,
        };
        assert_eq!(data.span_ns(0, 0), Some(20.0));
        assert_eq!(data.span_ns(1, 1), None);
        assert_eq!(data.span_ns(2, 2), None);
        assert_eq!(data.span_ns(3, 3), Some(20.0));
        assert_eq!(data.span_ns(0, 3), None);
        let data = TimestampData {
            ticks: vec![(10, 20)],
            period: 0.0,
        };
        assert_eq!(data.span_ns(0, 0), None);
    }
}
