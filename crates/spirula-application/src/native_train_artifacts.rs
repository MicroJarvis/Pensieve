use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use spirula_core::{CancelToken, DomainError, ErrorCode, TrainConfig};
use spirula_gpu::GpuContext;
use spirula_io::atomic::{PublishOptions, publish_bytes};
use spirula_render::NativeModelIdentity;
use spirula_train::{
    NativeCommonMetrics, NativeEvalTelemetry, NativeModelOwnerBudgets, NativeModelOwnerStep,
};

use crate::native_owner_bridge::{NativeOwnerBridgeEvent, elapsed_ms, err, json_escape};

#[derive(Debug)]
pub struct HeldOutViewMetrics {
    pub frame_index: usize,
    pub image_id: i32,
    pub frame_id: String,
    pub metrics: NativeCommonMetrics,
    pub telemetry: NativeEvalTelemetry,
}

#[derive(Debug)]
pub struct HeldOutEvaluation {
    pub steps_committed: u64,
    pub model_identity: NativeModelIdentity,
    pub per_view: Vec<HeldOutViewMetrics>,
    pub metrics_path: PathBuf,
    pub training_elapsed_ms: u64,
    pub eval_elapsed_ms: u64,
    pub io_elapsed_ns: u64,
    pub render_elapsed_ns: u64,
    pub metric_elapsed_ns: u64,
    pub host_peak_bound_bytes: u64,
    pub gpu_peak_bound_bytes: u64,
}

impl HeldOutEvaluation {
    pub(crate) fn json_line(&self) -> String {
        let count = self.per_view.len();
        let average = |metric: fn(&NativeCommonMetrics) -> f64| {
            (self
                .per_view
                .iter()
                .map(|view| metric(&view.metrics))
                .sum::<f64>()
                / count as f64) as f32
        };
        let mut json = format!(
            "{{\"event\":\"HeldOutEvaluated\",\"steps_committed\":{},\"model_digest\":\"{}\",\"num_eval_images\":{count},\"avg_l1\":{},\"avg_psnr\":{},\"avg_ssim\":{},\"training_elapsed_ms\":{},\"eval_elapsed_ms\":{},\"io_elapsed_ns\":{},\"render_elapsed_ns\":{},\"metric_elapsed_ns\":{},\"host_peak_bound_bytes\":{},\"gpu_peak_bound_bytes\":{},\"path\":\"{}\",\"per_view\":[",
            self.steps_committed,
            model_hex(self.model_identity),
            average(|metrics| f64::from(metrics.l1)),
            psnr_json(average(|metrics| metrics.psnr.as_f64())),
            average(|metrics| f64::from(metrics.ssim)),
            self.training_elapsed_ms,
            self.eval_elapsed_ms,
            self.io_elapsed_ns,
            self.render_elapsed_ns,
            self.metric_elapsed_ns,
            self.host_peak_bound_bytes,
            self.gpu_peak_bound_bytes,
            json_escape(&self.metrics_path.to_string_lossy()),
        );
        for (position, view) in self.per_view.iter().enumerate() {
            if position > 0 {
                json.push(',');
            }
            write!(
                json,
                "{{\"frame_index\":{},\"image_id\":{},\"frame_id\":\"{}\",\"l1\":{},\"psnr\":{},\"ssim\":{},\"io_elapsed_ns\":{},\"render_elapsed_ns\":{},\"metric_elapsed_ns\":{},\"host_peak_bound_bytes\":{},\"gpu_peak_bound_bytes\":{}}}",
                view.frame_index,
                view.image_id,
                json_escape(&view.frame_id),
                view.metrics.l1,
                psnr_json(view.metrics.psnr.as_f32()),
                view.metrics.ssim,
                view.telemetry.io_elapsed_ns,
                view.telemetry.render_elapsed_ns,
                view.telemetry.metric_elapsed_ns,
                view.telemetry.host_peak_bound_bytes,
                view.telemetry.gpu_peak_bound_bytes,
            )
            .expect("string write");
        }
        json.push_str("]}\n");
        json
    }
}

fn psnr_json(value: f32) -> String {
    if value == f32::INFINITY {
        "\"+Infinity\"".into()
    } else {
        value.to_string()
    }
}

pub(crate) fn model_hex(identity: NativeModelIdentity) -> String {
    let mut hex = String::with_capacity(64);
    for byte in identity.as_bytes() {
        write!(hex, "{byte:02x}").expect("string write");
    }
    hex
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

    pub(crate) fn evaluate(
        &mut self,
        owner: &NativeModelOwnerStep,
        ctx: Option<&mut GpuContext>,
        budgets: NativeModelOwnerBudgets,
        training_elapsed_ms: u64,
        cancel: &CancelToken,
    ) -> Result<NativeOwnerBridgeEvent, DomainError> {
        let started = Instant::now();
        let dataset = owner.dataset();
        let indices = &dataset.split.eval;
        let mut per_view = Vec::new();
        per_view
            .try_reserve_exact(indices.len())
            .map_err(|_| eval_storage_error())?;
        if per_view.capacity() != indices.len() {
            return Err(eval_storage_error());
        }
        owner.evaluate_common_views_with_telemetry(
            ctx,
            budgets,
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
                    metrics,
                    telemetry,
                });
                Ok(())
            },
        )?;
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
        let host_peak_bound_bytes = per_view
            .iter()
            .map(|view| view.telemetry.host_peak_bound_bytes)
            .max()
            .unwrap_or(0);
        let gpu_peak_bound_bytes = per_view
            .iter()
            .map(|view| view.telemetry.gpu_peak_bound_bytes)
            .max()
            .unwrap_or(0);
        let evaluation = HeldOutEvaluation {
            steps_committed: owner.committed_trace_steps(),
            model_identity: model_identity(owner, cancel)?,
            per_view,
            metrics_path: self.artifact_path("metrics.json"),
            training_elapsed_ms,
            eval_elapsed_ms: elapsed_ms(started),
            io_elapsed_ns,
            render_elapsed_ns,
            metric_elapsed_ns,
            host_peak_bound_bytes,
            gpu_peak_bound_bytes,
        };
        self.ensure_directory(cancel)?;
        publish_bytes(
            &evaluation.metrics_path,
            evaluation.json_line().as_bytes(),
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
