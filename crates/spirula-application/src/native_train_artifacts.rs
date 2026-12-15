use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};
use std::time::Instant;

use spirula_core::{CancelToken, DomainError, ErrorCode, TrainConfig};
use spirula_gpu::{DiagnosticKind, GpuContext};
use spirula_io::atomic::{PublishOptions, publish_bytes};
use spirula_render::NativeModelIdentity;
use spirula_train::{
    NativeCommonMetrics, NativeEvalTelemetry, NativeModelOwnerBudgets, NativeModelOwnerStep,
};

use crate::native_owner_bridge::{NativeOwnerBridgeEvent, elapsed_ms, err};

pub(crate) struct StepPath {
    pub committed_loss: f64,
    pub probe: bool,
    pub requested: &'static str,
    pub quantization: i32,
    pub optimizer: u64,
    pub target: u64,
    pub fallback: Option<&'static str>,
}

fn update_mode(report: &spirula_gpu::GpuStageTimingReport) -> &'static str {
    let seen = |name: &str| report.stages.contains_key(name);
    match (seen("projection_adam"), seen("color_adam_pack")) {
        _ if report.dropped_passes != 0 => "unobserved",
        (true, true) => "both",
        (true, false) => "geometry",
        (false, true) => "color",
        _ if seen("adam_update") || seen("adam_update_geometry_publish") => "split",
        _ => "unobserved",
    }
}

#[test]
fn update_mode_requires_dispatch_evidence() {
    for (stages, expected) in [
        (vec![], "unobserved"),
        (vec!["adam_update"], "split"),
        (vec!["projection_adam"], "geometry"),
        (vec!["color_adam_pack"], "color"),
        (vec!["projection_adam", "color_adam_pack"], "both"),
    ] {
        let mut report = spirula_gpu::GpuStageTimingReport::default();
        for stage in stages {
            report.stages.entry(stage).or_default().calls = 1;
        }
        assert_eq!(update_mode(&report), expected);
        report.dropped_passes = 1;
        assert_eq!(update_mode(&report), "unobserved");
    }
}

impl StepPath {
    fn emit(&self, step: u64, idle: u64, report: &spirula_gpu::GpuStageTimingReport) {
        let has = |name: &str| report.stages.contains_key(name);
        let count = |name: &str| report.work_counts.get(name).copied().unwrap_or_default();
        let ns = |name: &str| report.stages.get(name).map_or(0, |s| s.host_ns);
        let mode = update_mode(report);
        let experiment = match std::env::var("SPIRULA_GPU_FUSION").as_deref() {
            Ok("geometry") => "geometry",
            Ok("color") => "color",
            Ok("both") => "both",
            _ => "split",
        };
        let fusion_reason = match mode {
            "unobserved" => "missing_dispatch",
            "split" if experiment != "split" && !self.probe => "probe_required",
            "split" if experiment != "split" => "fusion_not_admitted",
            "split" if self.requested == "fused" => "split_policy",
            _ => "matched",
        };
        let mut reasons = String::new();
        let mut note = |stage: &str, reason: &str| {
            if !reasons.is_empty() {
                reasons.push(',');
            }
            write!(reasons, "{stage}:{reason}").unwrap();
        };
        for (stage, key) in [
            ("forward", "appearance_gpu_disabled"),
            ("forward", "appearance_not_admitted"),
            ("vjp", "vjp_gpu_disabled"),
            ("vjp", "vjp_not_admitted"),
            ("chain", "q1_chain_disabled"),
            ("chain", "q1_cold_or_staged"),
            ("chain", "q1_chain_not_admitted"),
            ("render", "device_render_rejected"),
        ] {
            if count(key) > 0 {
                note(stage, key);
            }
        }
        if self.fallback.is_some()
            && self.optimizer == 0
            && self.quantization == 1
            && std::env::var_os("SPIRULA_RESIDENT_LEVEL1").is_some_and(|v| v != "1")
        {
            note("residency", "resident_level1_disabled");
        }
        if let Some(reason) = self.fallback {
            note("optimizer", reason);
        } else if self.optimizer == 0 {
            note(
                "optimizer",
                if std::env::var_os("SPIRULA_RESIDENT_LEVEL1").is_some_and(|v| v != "1")
                    && self.quantization == 1
                {
                    "resident_level1_disabled"
                } else {
                    "staged_update"
                },
            );
        }
        if fusion_reason != "matched" {
            note("fusion", fusion_reason);
        }
        if has("loss_host_bridge") {
            note("loss", "host_bridge");
        }
        if has("cpu_appearance_update") {
            note(
                "appearance_update",
                if count("appearance_gradient_readback") > 0 {
                    "gradient_readback"
                } else {
                    "host_optimizer"
                },
            );
        }
        if has("cpu_quant_commit") {
            note("quantization", "host_commit");
        }
        let location = |gpu, cpu| match (gpu, cpu) {
            (true, true) => "mixed",
            (true, false) => "gpu",
            (false, true) => "cpu",
            _ => "unobserved",
        };
        let app_location = |gpu, cpu| {
            if count("appearance_disabled") > 0 {
                "disabled"
            } else {
                location(gpu, cpu)
            }
        };
        let forward = app_location(
            has("appearance_forward"),
            count("appearance_gpu_disabled") + count("appearance_not_admitted") > 0,
        );
        let vjp = app_location(
            has("appearance_backward"),
            count("vjp_gpu_disabled") + count("vjp_not_admitted") > 0,
        );
        let loss = if has("rgb_loss") || has("pixel_adjoint") {
            if has("loss_host_bridge") {
                "gpu_host_bridge"
            } else {
                "gpu"
            }
        } else {
            "unobserved"
        };
        let score = if count("score_fused_raster") > 0 && has("raster_backward") {
            "gpu_fused"
        } else if has("raster_score") {
            "gpu"
        } else {
            "unobserved"
        };
        let quant = if self.quantization == 0 {
            "disabled"
        } else {
            location(has("level1_codec"), has("cpu_quant_commit"))
        };
        let stamp = if !self.probe {
            "probe_disabled"
        } else if !report.gpu_timestamps {
            "feature_unavailable"
        } else if count("passes_without_gpu_timestamp") > 0 {
            "incomplete_queries"
        } else {
            "available"
        };
        // The cold bridge still uses CPU appearance. Do not infer whole-run
        // residency from an individual device update.
        let full = if has("appearance_update")
            || count("appearance_disabled") > 0
            || has("cpu_appearance_update")
            || has("loss_host_bridge")
            || self.optimizer == 0
        {
            "false"
        } else {
            "unobserved"
        };
        eprintln!(
            "train-path step={step} capture={} committed_loss={} probe={} timestamps={stamp} queue_idle=external_metal_trace forward={forward} vjp={vjp} loss={loss} score={score} update={} appearance_update={} quantization={quant} requested={} experiment={experiment} executed={mode} fusion_reason={fusion_reason} optimizer_resident={} q1_device_chain={} full_chain_resident={full} fallback_reason={} optimizer_bytes={} target_bytes={} idle_bytes={idle} start_bytes={} allocated_bytes={} released_bytes={} end_bytes={} peak_bytes={} forward_host_ns={} vjp_host_ns={} appearance_update_host_ns={} loss_bridge_host_ns={} submit_ns={} wait_ns={} map_ns={} probe_submissions={} probe_resolve_ns={} upload_encode_ns={} readback_encode_ns={} quant_commit_host_ns={} dropped_passes={}",
            count("capture_sequence"),
            self.committed_loss,
            self.probe,
            location(mode != "unobserved", false),
            app_location(has("appearance_update"), has("cpu_appearance_update")),
            self.requested,
            self.optimizer > 0,
            count("q1_device_chain") > 0,
            if reasons.is_empty() { "none" } else { &reasons },
            self.optimizer,
            self.target,
            count("ledger_live_bytes_at_start"),
            count("ledger_allocated_bytes"),
            count("ledger_released_bytes"),
            count("ledger_live_bytes_at_end"),
            count("ledger_peak_live_bytes"),
            ns("owner_appearance_forward"),
            ns("owner_appearance_backward"),
            ns("cpu_appearance_update"),
            ns("loss_host_bridge"),
            ns("queue_submit_host"),
            ns("queue_wait_host"),
            ns("readback_map_host"),
            count("probe_submissions"),
            ns("timestamp_resolve"),
            ns("upload_encode_host"),
            ns("readback_encode_host"),
            ns("cpu_quant_commit"),
            report.dropped_passes
        );
        let draws = count("sampler_draws_low") | (count("sampler_draws_high") << 32);
        let cache = if has("target_rgb8_cache_hit") {
            "hit"
        } else if count("target_rgb8_evictions") > 0 {
            "evict"
        } else if has("target_rgb8_upload") {
            "upload"
        } else {
            "unused"
        };
        eprintln!(
            "train-residency step={step} cache={cache} cpu_appearance={} appearance_gradient_readbacks={} noise_rows={} added={} relocated={} dead={} draws={draws} pairs={} intersections_bytes={} sort_a_bytes={} sort_b_bytes={} allocations={} largest_bytes={}",
            count("cpu_appearance_forward") > 0
                || count("cpu_appearance_backward") > 0
                || has("cpu_appearance_update"),
            count("appearance_gradient_readback"),
            count("q1_noise_rows"),
            count("refinement_added"),
            count("refinement_relocated"),
            count("refinement_dead"),
            count("sort_pairs"),
            4 * count("sort_input_capacity_words"),
            4 * count("sort_a_capacity_words"),
            4 * count("sort_b_capacity_words"),
            count("ledger_allocations"),
            count("ledger_largest_allocation_bytes"),
        );
    }
}

pub(crate) fn emit_gpu_stage_timing(ctx: &mut GpuContext, step: u64, path: StepPath) {
    let started = Instant::now();
    let since = ctx.diagnostic_stats().next_seq.saturating_sub(1);
    match ctx.finish_stage_timing() {
        Ok(report) => {
            path.emit(step, ctx.resource_accounting().idle_training_bytes, &report);
            if !path.probe {
                return;
            }
            for event in ctx.filter_diagnostics(
                since,
                Some(DiagnosticKind::Info),
                Some("spirula:gpu:timing:submission"),
            ) {
                if event.truncated {
                    eprintln!("gpu-stage-timing step={step} truncated_submission_detail=true");
                } else {
                    eprintln!("gpu-stage-detail step={step} {}", event.message);
                }
            }
            eprintln!(
                "gpu-stage-timing step={step} gpu_timestamps={} dropped_passes={} context_peak_bytes={}",
                report.gpu_timestamps,
                report.dropped_passes,
                ctx.resource_accounting().peak_bytes,
            );
            let mode = update_mode(&report);
            eprintln!("gpu-update-mode step={step} executed={mode}");
            for (stage, timing) in report.stages {
                let gpu_ns = timing
                    .gpu_ns
                    .map_or_else(|| "unavailable".to_owned(), |ns| format!("{ns:.0}"));
                eprintln!(
                    "gpu-stage-timing step={step} stage={stage} calls={} gpu_ns={gpu_ns} host_ns={}",
                    timing.calls, timing.host_ns,
                );
            }
            for (counter, count) in report.work_counts {
                eprintln!("gpu-stage-timing step={step} counter={counter} count={count}");
            }
            eprintln!(
                "gpu-stage-timing step={step} finish_and_emit_ns={}",
                started.elapsed().as_nanos()
            );
        }
        Err(error) => eprintln!(
            "gpu-stage-timing step={step} unavailable: {}",
            error.message()
        ),
    }
}

#[derive(Debug)]
pub struct HeldOutViewMetrics {
    pub frame_index: usize,
    pub image_id: i32,
    pub frame_id: String,
    pub width: u32,
    pub height: u32,
    pub metrics: NativeCommonMetrics,
    pub telemetry: NativeEvalTelemetry,
}

#[derive(Debug)]
pub struct HeldOutEvaluation {
    pub steps_committed: u64,
    pub logical_step: i32,
    prepared_digest: [u8; 64],
    plan_digest: [u8; 64],
    pub model_identity: NativeModelIdentity,
    pub per_view: Vec<HeldOutViewMetrics>,
    pub metrics_path: PathBuf,
    pub training_elapsed_ms: u64,
    pub eval_elapsed_ms: u64,
    pub io_elapsed_ns: u64,
    pub render_elapsed_ns: u64,
    pub metric_elapsed_ns: u64,
    /// Peak accounted payload across view evaluation and metrics publication.
    pub host_peak_bound_bytes: u64,
    /// Maximum lower-level owner/view bound before adding endpoint results.
    pub host_view_peak_bound_bytes: u64,
    /// Accounted owner, result storage, and serialized metrics payload.
    pub host_publish_peak_bound_bytes: u64,
    pub host_result_bound_bytes: u64,
    json_bound_bytes: usize,
    pub gpu_peak_bound_bytes: u64,
    pub gpu: Option<HeldOutGpuTelemetry>,
}

#[derive(Debug)]
pub struct HeldOutGpuTelemetry {
    pub accounting_source: &'static str,
    pub context_peak_before_bytes: u64,
    pub context_peak_after_bytes: u64,
    pub eval_accounted_peak_bytes: Option<u64>,
    pub allocated_bytes: u64,
    pub work: spirula_gpu::GpuWorkCounters,
}

impl HeldOutViewMetrics {
    fn rgb_payload_bytes(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height) * 3
    }
}

impl HeldOutEvaluation {
    pub(crate) fn json_line(&self) -> String {
        self.try_json_line().expect("admitted held-out event JSON")
    }

    fn try_json_line(&self) -> Result<String, DomainError> {
        let mut json = String::new();
        json.try_reserve_exact(self.json_bound_bytes)
            .map_err(|_| eval_storage_error())?;
        if json.capacity() > self.json_bound_bytes {
            return Err(eval_storage_error());
        }
        self.write_json(&mut JsonBuffer(&mut json))
            .map_err(|_| eval_storage_error())?;
        Ok(json)
    }

    fn write_json(&self, writer: &mut impl fmt::Write) -> fmt::Result {
        let count = self.per_view.len();
        let average = |metric: fn(&NativeCommonMetrics) -> f64| {
            (self
                .per_view
                .iter()
                .map(|view| metric(&view.metrics))
                .sum::<f64>()
                / count as f64) as f32
        };
        let metric_heap_peak_bytes = self
            .per_view
            .iter()
            .map(|view| view.metrics.metric_heap_peak_bytes)
            .max()
            .unwrap_or(0);
        let decoded_rgb_payload_bytes: u64 = self
            .per_view
            .iter()
            .map(HeldOutViewMetrics::rgb_payload_bytes)
            .sum();
        write!(
            writer,
            concat!(
                "{{\"event\":\"HeldOutEvaluated\",\"steps_committed\":{},\"logical_step\":{},",
                "\"model_digest\":\"{}\",\"prepared_digest\":\"{}\",\"plan_digest\":\"{}\",\"num_eval_images\":{},",
                "\"avg_l1\":{},\"avg_psnr\":{},\"avg_ssim\":{},\"avg_cc_l1\":{},\"avg_cc_psnr\":{},\"avg_cc_ssim\":{},",
                "\"training_elapsed_ms\":{},\"eval_elapsed_ms\":{},\"io_elapsed_ns\":{},\"render_elapsed_ns\":{},\"metric_elapsed_ns\":{},",
                "\"host_peak_bound_bytes\":{},\"gpu_peak_bound_bytes\":{},\"metric_heap_peak_bytes\":{},\"decoded_rgb_payload_bytes\":{},",
                "\"host_view_peak_bound_bytes\":{},\"host_publish_peak_bound_bytes\":{},\"host_result_bound_bytes\":{},",
                "\"path\":\"{}\",\"gpu_accounted\":"
            ),
            self.steps_committed,
            self.logical_step,
            JsonModelHex(self.model_identity),
            std::str::from_utf8(&self.prepared_digest).expect("validated prepared digest"),
            std::str::from_utf8(&self.plan_digest).expect("validated plan digest"),
            count,
            average(|metrics| f64::from(metrics.l1)),
            JsonPsnr(average(|metrics| metrics.psnr.as_f64())),
            average(|metrics| f64::from(metrics.ssim)),
            average(|metrics| f64::from(metrics.cc_l1)),
            JsonPsnr(average(|metrics| metrics.cc_psnr.as_f64())),
            average(|metrics| f64::from(metrics.cc_ssim)),
            self.training_elapsed_ms,
            self.eval_elapsed_ms,
            self.io_elapsed_ns,
            self.render_elapsed_ns,
            self.metric_elapsed_ns,
            self.host_peak_bound_bytes,
            self.gpu_peak_bound_bytes,
            metric_heap_peak_bytes,
            decoded_rgb_payload_bytes,
            self.host_view_peak_bound_bytes,
            self.host_publish_peak_bound_bytes,
            self.host_result_bound_bytes,
            JsonEscaped(self.metrics_path.display()),
        )?;
        if let Some(gpu) = &self.gpu {
            write!(
                writer,
                concat!(
                    "{{\"accounting_source\":\"{}\",\"context_peak_before_bytes\":{},\"context_peak_after_bytes\":{},",
                    "\"eval_accounted_peak_bytes\":{},\"allocated_bytes\":{},\"upload_bytes\":{},\"readback_bytes\":{},",
                    "\"submissions\":{},\"waits\":{},\"readback_maps\":{}}}"
                ),
                gpu.accounting_source,
                gpu.context_peak_before_bytes,
                gpu.context_peak_after_bytes,
                JsonOption(gpu.eval_accounted_peak_bytes),
                gpu.allocated_bytes,
                gpu.work.upload_bytes,
                gpu.work.readback_bytes,
                gpu.work.submissions,
                gpu.work.waits,
                gpu.work.readback_maps
            )?;
        } else {
            writer.write_str("null")?;
        }
        writer.write_str(",\"per_view\":[")?;
        for (position, view) in self.per_view.iter().enumerate() {
            if position > 0 {
                writer.write_char(',')?;
            }
            write!(
                writer,
                concat!(
                    "{{\"frame_index\":{},\"image_id\":{},\"frame_id\":\"{}\",\"width\":{},\"height\":{},",
                    "\"l1\":{},\"psnr\":{},\"ssim\":{},\"cc_l1\":{},\"cc_psnr\":{},\"cc_ssim\":{},",
                    "\"io_elapsed_ns\":{},\"render_elapsed_ns\":{},\"metric_elapsed_ns\":{},",
                    "\"host_peak_bound_bytes\":{},\"gpu_peak_bound_bytes\":{},\"metric_heap_peak_bytes\":{},\"decoded_rgb_payload_bytes\":{}}}"
                ),
                view.frame_index,
                view.image_id,
                JsonEscaped(&view.frame_id),
                view.width,
                view.height,
                view.metrics.l1,
                JsonPsnr(view.metrics.psnr.as_f32()),
                view.metrics.ssim,
                view.metrics.cc_l1,
                JsonPsnr(view.metrics.cc_psnr.as_f32()),
                view.metrics.cc_ssim,
                view.telemetry.io_elapsed_ns,
                view.telemetry.render_elapsed_ns,
                view.telemetry.metric_elapsed_ns,
                view.telemetry.host_peak_bound_bytes,
                view.telemetry.gpu_peak_bound_bytes,
                view.metrics.metric_heap_peak_bytes,
                view.rgb_payload_bytes()
            )?;
        }
        writer.write_str("]}\n")
    }
}

struct JsonCount(usize);

impl fmt::Write for JsonCount {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.0 = self.0.checked_add(text.len()).ok_or(fmt::Error)?;
        Ok(())
    }
}

struct JsonBuffer<'a>(&'a mut String);

impl fmt::Write for JsonBuffer<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if text.len() > self.0.capacity() - self.0.len() {
            return Err(fmt::Error);
        }
        self.0.push_str(text);
        Ok(())
    }
}

struct JsonOption(Option<u64>);

impl fmt::Display for JsonOption {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(value) => value.fmt(formatter),
            None => formatter.write_str("null"),
        }
    }
}

struct JsonEscaped<T>(T);
struct JsonEscapeWriter<'a, 'b>(&'a mut fmt::Formatter<'b>);

impl<T: fmt::Display> fmt::Display for JsonEscaped<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(JsonEscapeWriter(formatter), "{}", self.0)
    }
}

impl fmt::Write for JsonEscapeWriter<'_, '_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for character in text.chars() {
            match character {
                '"' => self.0.write_str("\\\"")?,
                '\\' => self.0.write_str("\\\\")?,
                '\n' => self.0.write_str("\\n")?,
                '\r' => self.0.write_str("\\r")?,
                '\t' => self.0.write_str("\\t")?,
                value if value.is_control() => write!(self.0, "\\u{:04x}", value as u32)?,
                value => self.0.write_char(value)?,
            }
        }
        Ok(())
    }
}

struct JsonPsnr(f32);

impl fmt::Display for JsonPsnr {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == f32::INFINITY {
            formatter.write_str("\"+Infinity\"")
        } else {
            self.0.fmt(formatter)
        }
    }
}

struct JsonModelHex(NativeModelIdentity);

impl fmt::Display for JsonModelHex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0.as_bytes() {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

pub(crate) fn model_hex(identity: NativeModelIdentity) -> String {
    JsonModelHex(identity).to_string()
}

fn model_identity(
    owner: &NativeModelOwnerStep,
    cancel: &CancelToken,
) -> Result<NativeModelIdentity, DomainError> {
    let model = owner.model();
    let layout = model.layout();
    NativeModelIdentity::for_model(
        model.tensors(),
        layout.count(),
        layout.basis(),
        layout.color_space(),
        cancel,
    )
}

fn digest_bytes(digest: &str) -> Result<[u8; 64], DomainError> {
    if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "eval_digest",
            "held-out evaluation requires a 64-digit source digest",
        ));
    }
    Ok(digest.as_bytes().try_into().expect("checked digest length"))
}

pub(crate) struct EvalResultAdmission {
    pub(crate) view_budget: NativeModelOwnerBudgets,
    result_bytes: u64,
    path_bytes: usize,
}

pub(crate) struct NativeTrainArtifacts<'a> {
    directory: &'a Path,
    created: bool,
    interval: i32,
    keep_latest: bool,
    previous: Option<u64>,
}

impl<'a> NativeTrainArtifacts<'a> {
    pub(crate) fn new(directory: &'a Path, config: &TrainConfig) -> Self {
        Self {
            directory,
            created: false,
            interval: config.steps_per_save,
            keep_latest: config.save_only_latest_checkpoint,
            previous: None,
        }
    }

    pub(crate) fn save_due(&self, step: u64, final_step: bool) -> bool {
        step > 0
            && if final_step {
                self.interval != 0
            } else {
                self.interval > 0 && step.is_multiple_of(self.interval as u64)
            }
    }

    pub(crate) fn save_count(&self, final_step: u64) -> u64 {
        match self.interval {
            0 => 0,
            interval if interval > 0 => (final_step - 1) / interval as u64 + 1,
            _ => 1,
        }
    }

    pub(crate) fn retained_path_bound(&self) -> u64 {
        self.directory.as_os_str().len() as u64 + 32
    }

    fn artifact_path(&self, filename: &str) -> PathBuf {
        let mut path = PathBuf::with_capacity(self.retained_path_bound() as usize);
        path.push(self.directory);
        path.push(filename);
        path
    }

    fn ply_path(&self, steps_committed: u64) -> PathBuf {
        self.artifact_path(&format!("step-{steps_committed:09}.ply"))
    }

    pub(crate) fn ensure_directory(&mut self, cancel: &CancelToken) -> Result<(), DomainError> {
        cancel.check()?;
        if self.created {
            return Ok(());
        }
        if let Some(parent) = self
            .directory
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent).map_err(|source| {
                err(
                    ErrorCode::WriteFailed,
                    "output_dir",
                    format!("{}: {source}", parent.display()),
                )
            })?;
        }
        std::fs::create_dir(self.directory).map_err(|source| {
            err(
                ErrorCode::WriteFailed,
                "output_dir",
                format!(
                    "cannot create fresh run directory {}: {source}",
                    self.directory.display()
                ),
            )
        })?;
        self.created = true;
        Ok(())
    }

    pub(crate) fn save(
        &mut self,
        owner: &NativeModelOwnerStep,
        cancel: &CancelToken,
    ) -> Result<NativeOwnerBridgeEvent, DomainError> {
        let steps_committed = owner.committed_trace_steps();
        let started = Instant::now();
        let model_identity = model_identity(owner, cancel)?;
        let model = owner.model();
        let layout = model.layout();
        let path = self.ply_path(steps_committed);
        self.ensure_directory(cancel)?;
        spirula_io::write_native_splat_ply(
            &path,
            model.tensors(),
            layout.count(),
            layout.basis(),
            cancel,
        )?;
        if let Some(previous) = self.previous.replace(steps_committed)
            && self.keep_latest
        {
            let stale = self.ply_path(previous);
            std::fs::remove_file(&stale).map_err(|source| {
                err(
                    ErrorCode::WriteFailed,
                    "output_dir",
                    format!("could not remove {}: {source}", stale.display()),
                )
            })?;
        }
        Ok(NativeOwnerBridgeEvent::ArtifactSaved {
            steps_committed,
            model_identity,
            path,
            save_elapsed_ms: elapsed_ms(started),
        })
    }

    pub(crate) fn admit_eval_result(
        &self,
        owner: &NativeModelOwnerStep,
        budgets: NativeModelOwnerBudgets,
        cancel: &CancelToken,
    ) -> Result<EvalResultAdmission, DomainError> {
        let dataset = owner.dataset();
        let indices = &dataset.split.eval;
        let path_bytes = self
            .directory
            .as_os_str()
            .len()
            .checked_add(32)
            .ok_or_else(eval_storage_error)?;
        let result_bytes = indices.iter().try_fold(
            indices
                .len()
                .checked_mul(size_of::<HeldOutViewMetrics>())
                .and_then(|bytes| bytes.checked_add(path_bytes))
                .ok_or_else(eval_storage_error)?,
            |bytes, &frame_index| {
                cancel.check()?;
                let frame = dataset.frames.get(frame_index).ok_or_else(|| {
                    err(
                        ErrorCode::IntegrityMismatch,
                        "eval_index",
                        "held-out index is out of range",
                    )
                })?;
                bytes
                    .checked_add(frame.name.len())
                    .ok_or_else(eval_storage_error)
            },
        )? as u64;
        let view_budget = NativeModelOwnerBudgets {
            max_host_bytes: budgets
                .max_host_bytes
                .checked_sub(result_bytes)
                .ok_or_else(eval_storage_error)?,
            ..budgets
        };
        Ok(EvalResultAdmission {
            view_budget,
            result_bytes,
            path_bytes,
        })
    }

    pub(crate) fn evaluate(
        &mut self,
        owner: &NativeModelOwnerStep,
        mut ctx: Option<&mut GpuContext>,
        budgets: NativeModelOwnerBudgets,
        training_elapsed_ms: u64,
        cancel: &CancelToken,
    ) -> Result<NativeOwnerBridgeEvent, DomainError> {
        let started = Instant::now();
        let EvalResultAdmission {
            view_budget,
            result_bytes,
            path_bytes,
        } = self.admit_eval_result(owner, budgets, cancel)?;
        let dataset = owner.dataset();
        let indices = &dataset.split.eval;
        let mut metrics_path = PathBuf::new();
        metrics_path
            .try_reserve_exact(path_bytes)
            .map_err(|_| eval_storage_error())?;
        if metrics_path.capacity() > path_bytes {
            return Err(eval_storage_error());
        }
        metrics_path.push(self.directory);
        metrics_path.push("metrics.json");
        if metrics_path.capacity() > path_bytes {
            return Err(eval_storage_error());
        }
        let gpu_before = ctx
            .as_ref()
            .map(|context| (context.resource_accounting(), context.work_counters()));
        let mut per_view = Vec::new();
        per_view
            .try_reserve_exact(indices.len())
            .map_err(|_| eval_storage_error())?;
        if per_view.capacity() != indices.len() {
            return Err(eval_storage_error());
        }
        owner.evaluate_common_views_with_telemetry(
            ctx.as_deref_mut(),
            view_budget,
            cancel,
            |frame_index, metrics, telemetry| {
                let frame = &dataset.frames[frame_index];
                let mut frame_id = String::new();
                frame_id
                    .try_reserve_exact(frame.name.len())
                    .map_err(|_| eval_storage_error())?;
                if frame_id.capacity() != frame.name.len() {
                    return Err(eval_storage_error());
                }
                frame_id.push_str(&frame.name);
                per_view.push(HeldOutViewMetrics {
                    frame_index,
                    image_id: frame.image_id,
                    frame_id,
                    width: frame.width,
                    height: frame.height,
                    metrics,
                    telemetry,
                });
                Ok(())
            },
        )?;
        let gpu = ctx.zip(gpu_before).map(|(context, (before, work))| {
            let after = context.resource_accounting();
            HeldOutGpuTelemetry {
                accounting_source: after.source,
                context_peak_before_bytes: before.peak_bytes,
                context_peak_after_bytes: after.peak_bytes,
                eval_accounted_peak_bytes: (after.peak_bytes > before.peak_bytes)
                    .then_some(after.peak_bytes),
                allocated_bytes: after.allocated_bytes.saturating_sub(before.allocated_bytes),
                work: context.work_counters().since(work),
            }
        });
        let io_elapsed_ns = per_view
            .iter()
            .map(|view| view.telemetry.io_elapsed_ns)
            .sum();
        let render_elapsed_ns = per_view
            .iter()
            .map(|view| view.telemetry.render_elapsed_ns)
            .sum();
        let metric_elapsed_ns = per_view
            .iter()
            .map(|view| view.telemetry.metric_elapsed_ns)
            .sum();
        let host_view_peak_bound_bytes = per_view
            .iter()
            .map(|view| view.telemetry.host_peak_bound_bytes)
            .max()
            .unwrap_or(0);
        let gpu_peak_bound_bytes = per_view
            .iter()
            .map(|view| view.telemetry.gpu_peak_bound_bytes)
            .max()
            .unwrap_or(0);
        let view_phase_bytes = host_view_peak_bound_bytes
            .checked_add(result_bytes)
            .ok_or_else(eval_storage_error)?;
        let mut evaluation = HeldOutEvaluation {
            steps_committed: owner.committed_trace_steps(),
            logical_step: owner.lifecycle().logical_step(),
            prepared_digest: digest_bytes(owner.prepared_digest())?,
            plan_digest: digest_bytes(&owner.plan().digest)?,
            model_identity: model_identity(owner, cancel)?,
            per_view,
            metrics_path,
            training_elapsed_ms,
            eval_elapsed_ms: elapsed_ms(started),
            io_elapsed_ns,
            render_elapsed_ns,
            metric_elapsed_ns,
            host_peak_bound_bytes: u64::MAX,
            host_view_peak_bound_bytes,
            host_publish_peak_bound_bytes: u64::MAX,
            host_result_bound_bytes: result_bytes,
            json_bound_bytes: 0,
            gpu_peak_bound_bytes,
            gpu,
        };
        let mut json_bytes = JsonCount(0);
        evaluation
            .write_json(&mut json_bytes)
            .map_err(|_| eval_storage_error())?;
        let publish_phase_bytes = owner
            .common_eval_retained_host_bound_bytes()?
            .checked_add(result_bytes)
            .and_then(|bytes| bytes.checked_add(json_bytes.0 as u64))
            .ok_or_else(eval_storage_error)?;
        let host_peak_bound_bytes = view_phase_bytes.max(publish_phase_bytes);
        if host_peak_bound_bytes > budgets.max_host_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "eval_publish_bytes",
                "held-out metrics publication exceeds host budget",
            ));
        }
        evaluation.host_peak_bound_bytes = host_peak_bound_bytes;
        evaluation.host_publish_peak_bound_bytes = publish_phase_bytes;
        evaluation.json_bound_bytes = json_bytes.0;
        cancel.check()?;
        let json = evaluation.try_json_line()?;
        self.ensure_directory(cancel)?;
        publish_bytes(
            &evaluation.metrics_path,
            json.as_bytes(),
            PublishOptions::default().with_cancel(cancel),
        )?;
        Ok(NativeOwnerBridgeEvent::HeldOutEvaluated { evaluation })
    }
}

pub(crate) fn eval_storage_error() -> DomainError {
    err(
        ErrorCode::AllocationFailed,
        "eval_bytes",
        "held-out result storage exceeds budget",
    )
}
