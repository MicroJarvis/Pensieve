//! Deterministic benchmark harness built on the production photo pipeline.
//!
//! Supports both pre-solved COLMAP reconstructions (isolating Brush training
//! quality/speed) and end-to-end local LoopMap runs, with explicit train/eval
//! splits and zero-LPIPS RGB `[0, 1]` PSNR / SSIM offline evaluation.

use super::{
    Error, Job, JobConfig, LocalSolver, Observer, Report, TrainingConfig, commit_export,
    headless_with_budget, prepare_export, solver, train,
};
use crate::offline_eval::{
    self, BrushHeldOutRenderer, EvaluationConfig, Metric, MetricResult, RenderedFrame,
};
use image::RgbImage;
use pensieve_core::Cancellation;
use pensieve_engine::{ModelRevision, checkpoint::permutation};
use pensieve_gpu::Budget;
use pensieve_io::{dataset::View, sog::SogWriteOptions};
use pensieve_reconstruction::{Reconstruction, ScalePolicy};
use pensieve_scene::AssetId;
use pensieve_viewport::live::Telemetry;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

pub const BENCHMARK_SCHEMA: u32 = 1;

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoseSource {
    Colmap,
    Loopmap,
}

impl PoseSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Colmap => "colmap",
            Self::Loopmap => "loopmap",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkManifest {
    pub schema: u32,
    pub dataset: String,
    pub scene: String,
    pub pose_source: PoseSource,
    #[serde(default)]
    pub photos_dir: Option<PathBuf>,
    #[serde(default)]
    pub reconstruction_root: Option<PathBuf>,
    #[serde(default)]
    pub reconstruction_json: Option<PathBuf>,
    #[serde(default)]
    pub source_hw: Option<[u32; 2]>,
    pub train_image_ids: Vec<u64>,
    pub eval_image_ids: Vec<u64>,
    pub long_side: u32,
    pub steps: u32,
    pub seed: u64,
    #[serde(default = "default_true")]
    pub export_ply: bool,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
}

impl BenchmarkManifest {
    pub fn validate(&self) -> Result<TrainingConfig, Error> {
        if self.schema != BENCHMARK_SCHEMA {
            return Err(format!("unsupported benchmark manifest schema {}", self.schema).into());
        }
        if self.dataset.trim().is_empty() || self.scene.trim().is_empty() {
            return Err("benchmark manifest requires non-empty dataset and scene".into());
        }
        if !(64..=4096).contains(&self.long_side) {
            return Err(format!("long_side {} out of range 64..=4096", self.long_side).into());
        }
        let config = TrainingConfig {
            max_steps: self.steps,
            ..Default::default()
        };
        config.validate().map_err(|e| format!("steps: {e:?}"))?;
        validate_split_ids(&self.train_image_ids, &self.eval_image_ids)?;
        match self.pose_source {
            PoseSource::Colmap => {
                if self.reconstruction_root.is_none() || self.reconstruction_json.is_none() {
                    return Err(
                        "colmap pose_source requires reconstruction_root and reconstruction_json"
                            .into(),
                    );
                }
            }
            PoseSource::Loopmap => {
                if self.photos_dir.is_none() {
                    return Err("loopmap pose_source requires photos_dir".into());
                }
            }
        }
        Ok(config)
    }

    pub fn split_sha256(&self) -> Result<String, Error> {
        let canonical = serde_json::json!({
            "eval_image_ids": self.eval_image_ids,
            "long_side": self.long_side,
            "seed": self.seed,
            "steps": self.steps,
            "train_image_ids": self.train_image_ids,
        });
        let bytes = serde_json::to_vec(&canonical)?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkViewMetric {
    pub id: u64,
    pub size: [u32; 2],
    pub psnr: Option<f64>,
    pub ssim: Option<f64>,
    pub gt_path: PathBuf,
    pub render_path: PathBuf,
    pub diff_path: PathBuf,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkReport {
    pub schema: u32,
    pub status: String,
    pub failure_reason: Option<String>,
    pub dataset: String,
    pub scene: String,
    pub manifest_sha256: String,
    pub split_sha256: String,
    pub pose_source: PoseSource,
    pub train_views: usize,
    pub eval_views: usize,
    pub source_hw: [u32; 2],
    pub inference_hw: [u32; 2],
    pub seed: u64,
    pub backend: String,
    pub adapter: String,
    pub steps: u32,
    pub loopmap_ms: u128,
    pub train_ms: u128,
    pub eval_ms: u128,
    pub total_ms: u128,
    pub steps_per_s: f64,
    pub ledger_host_peak_mib: f64,
    pub ledger_gpu_peak_mib: f64,
    pub gaussian_initial: usize,
    pub gaussian_final: usize,
    pub sh_count: usize,
    pub loss_initial: Option<f32>,
    pub loss_final: Option<f32>,
    pub psnr_mean: Option<f64>,
    pub psnr_p50: Option<f64>,
    pub ssim_mean: Option<f64>,
    pub ssim_p50: Option<f64>,
    pub per_view: Vec<BenchmarkViewMetric>,
    pub preview_dir: PathBuf,
    pub evaluation_archive: PathBuf,
    pub export_ply: Option<PathBuf>,
}

struct BenchmarkObserver {
    loss_initial: Option<f32>,
    loss_final: Option<f32>,
}

impl Observer for BenchmarkObserver {
    fn step(&mut self, sample: Telemetry) {
        if let Some(loss) = sample.loss {
            if self.loss_initial.is_none() {
                self.loss_initial = Some(loss);
            }
            self.loss_final = Some(loss);
        }
        if sample.step == 1 || sample.step.is_multiple_of(100) {
            eprintln!("benchmark step={} loss={:?}", sample.step, sample.loss);
        }
    }

    fn confirm_inspection(&mut self, _: &super::InspectionSummary) -> bool {
        true
    }
}

fn validate_split_ids(train_ids: &[u64], eval_ids: &[u64]) -> Result<(), Error> {
    if train_ids.is_empty() || eval_ids.is_empty() {
        return Err("train_image_ids and eval_image_ids must both be non-empty".into());
    }
    let mut seen = BTreeSet::new();
    for &id in train_ids {
        if !seen.insert(id) {
            return Err(format!("duplicate train_image_id {id}").into());
        }
    }
    for &id in eval_ids {
        if !seen.insert(id) {
            return Err(format!("duplicate or overlapping eval_image_id {id}").into());
        }
    }
    Ok(())
}

fn split_views_by_ids(
    views: Vec<View>,
    train_ids: &[u64],
    eval_ids: &[u64],
    seed: u64,
) -> Result<(Vec<View>, Vec<View>), Error> {
    validate_split_ids(train_ids, eval_ids)?;
    let mut by_id: BTreeMap<u64, View> = views.into_iter().map(|v| (v.id().0, v)).collect();
    let mut train_ordered = Vec::with_capacity(train_ids.len());
    for &id in train_ids {
        let view = by_id
            .remove(&id)
            .ok_or_else(|| format!("train_image_id {id} not found in dataset"))?;
        train_ordered.push(view);
    }
    let mut eval_ordered = Vec::with_capacity(eval_ids.len());
    for &id in eval_ids {
        let view = by_id
            .remove(&id)
            .ok_or_else(|| format!("eval_image_id {id} not found in dataset"))?;
        eval_ordered.push(view);
    }
    let mut order = vec![0; train_ordered.len()];
    permutation(&mut order, seed, 0);
    let mut slots: Vec<Option<View>> = train_ordered.into_iter().map(Some).collect();
    let mut train_seeded = Vec::with_capacity(slots.len());
    for idx in order {
        train_seeded.push(slots[idx].take().expect("bijective permutation"));
    }
    Ok((train_seeded, eval_ordered))
}

fn metric_finite(result: &Option<MetricResult>) -> Option<f64> {
    match result {
        Some(MetricResult::Available { value }) => {
            let v = value.as_f64();
            v.is_finite().then_some(v)
        }
        _ => None,
    }
}

fn mean_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    Some(values.iter().sum::<f64>() / values.len() as f64)
}

fn median_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        Some(0.5 * (sorted[mid - 1] + sorted[mid]))
    } else {
        Some(sorted[mid])
    }
}

fn save_eval_previews(
    preview_dir: &Path,
    view: &View,
    rendered: &RenderedFrame,
) -> Result<(PathBuf, PathBuf, PathBuf), Error> {
    let id = view.id().0;
    let gt = view.decode()?.to_rgb8();
    let [width, height] = rendered.size;
    if gt.width() != width || gt.height() != height {
        return Err(format!(
            "preview size mismatch for view {id}: gt={}x{}, render={width}x{height}",
            gt.width(),
            gt.height()
        )
        .into());
    }
    let render_pixels: Vec<u8> = rendered
        .rgb
        .iter()
        .flat_map(|pixel| pixel.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8))
        .collect();
    let render_img =
        RgbImage::from_raw(width, height, render_pixels).ok_or("rendered image buffer mismatch")?;

    // 4x amplified absolute RGB error map for visual inspection.
    let diff_pixels: Vec<u8> = gt
        .as_raw()
        .iter()
        .zip(render_img.as_raw().iter())
        .map(|(&g, &r)| {
            let delta = (f32::from(r) - f32::from(g)).abs() * 4.0;
            delta.clamp(0.0, 255.0).round() as u8
        })
        .collect();
    let diff_img =
        RgbImage::from_raw(width, height, diff_pixels).ok_or("diff image buffer mismatch")?;

    let gt_path = preview_dir.join(format!("gt_{id}.png"));
    let render_path = preview_dir.join(format!("render_{id}.png"));
    let diff_path = preview_dir.join(format!("diff_{id}.png"));
    gt.save(&gt_path)?;
    render_img.save(&render_path)?;
    diff_img.save(&diff_path)?;
    Ok((gt_path, render_path, diff_path))
}

fn bytes_to_mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

pub fn run_benchmark_with_budget(
    manifest_path: &Path,
    out_dir: &Path,
    budget: Budget,
) -> Result<BenchmarkReport, Error> {
    let total_start = Instant::now();
    let manifest_bytes = fs::read(manifest_path)
        .map_err(|e| format!("read manifest {}: {e}", manifest_path.display()))?;
    let manifest_sha256 = format!("{:x}", Sha256::digest(&manifest_bytes));
    let manifest: BenchmarkManifest = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| format!("parse manifest {}: {e}", manifest_path.display()))?;
    let training_config = manifest.validate()?;
    let split_sha256 = manifest.split_sha256()?;

    fs::create_dir_all(out_dir)?;
    let preview_dir = out_dir.join("previews");
    fs::create_dir_all(&preview_dir)?;

    let cancel = Cancellation::default();
    let (mut data, loopmap_ms, detected_source_hw) = match manifest.pose_source {
        PoseSource::Colmap => {
            let root = manifest
                .reconstruction_root
                .as_deref()
                .ok_or("missing reconstruction_root")?;
            let json_path = manifest
                .reconstruction_json
                .as_deref()
                .ok_or("missing reconstruction_json")?;
            let bytes = fs::read(json_path)
                .map_err(|e| format!("read reconstruction {}: {e}", json_path.display()))?;
            let digest = format!("{:x}", Sha256::digest(&bytes));
            let model = Reconstruction::from_json(&bytes, root, ScalePolicy::AllowUnknown)
                .map_err(|e| format!("invalid reconstruction: {e}"))?;
            let clip = solver::camera_space_clip_planes(&model)?;
            let views = pensieve_io::dataset::colmap_views(&model, root, clip)
                .map_err(|e| format!("colmap views: {e:?}"))?;
            (
                solver::Dataset::from_colmap(model, views, digest),
                0u128,
                None,
            )
        }
        PoseSource::Loopmap => {
            let photos_dir = manifest.photos_dir.as_deref().ok_or("missing photos_dir")?;
            let solve_start = Instant::now();
            let (prepared, hw) = solver::prepare_benchmark_loopmap(
                photos_dir,
                &LocalSolver,
                manifest.long_side,
                &cancel,
                |stage| eprintln!("benchmark stage={stage:?}"),
            )?;
            let confirmed = prepared.confirm()?;
            let elapsed = solve_start.elapsed().as_millis();
            (confirmed, elapsed, Some(hw))
        }
    };

    let all_views = std::mem::take(&mut data.views);
    let (train_views, eval_views) = split_views_by_ids(
        all_views,
        &manifest.train_image_ids,
        &manifest.eval_image_ids,
        manifest.seed,
    )?;

    let first_size = eval_views[0].camera().intrinsics.size();
    let inference_hw = [first_size.y, first_size.x];
    let source_hw = manifest
        .source_hw
        .or(detected_source_hw)
        .unwrap_or(inference_hw);
    let gaussian_initial = data.model.manifest().points.len();

    let (gpu, brush) = headless_with_budget(budget)?;
    let adapter_info = gpu.handles().adapter().get_info();
    let backend = format!("{:?}", adapter_info.backend);
    let adapter = adapter_info.name;

    let dummy_job_config = JobConfig {
        photos: manifest
            .photos_dir
            .clone()
            .or_else(|| manifest.reconstruction_root.clone())
            .unwrap_or_else(|| out_dir.to_path_buf()),
        output_dir: out_dir.to_path_buf(),
        steps: manifest.steps,
        export_path: Some(PathBuf::from("model.ply")),
        sog_path: None,
        sog_version: None,
        cancel_file: None,
        max_frames: None,
    };
    let mut observer = BenchmarkObserver {
        loss_initial: None,
        loss_final: None,
    };
    let mut job = Job {
        config: &dummy_job_config,
        cancel: &cancel,
        observer: &mut observer,
        report: Report::failed(String::new()),
    };

    let train_start = Instant::now();
    let (queue, trainer) = train(
        &gpu,
        &brush,
        &data,
        &train_views,
        training_config,
        AssetId(1),
        &mut job,
    )?;
    let session = queue.session();
    let completed_steps = session.completed_steps();
    let rows = trainer.snapshot(completed_steps)?;
    drop(trainer);
    let train_ms = train_start.elapsed().as_millis();

    let gaussian_final = rows.len();
    let sh_count = rows.sh_count();

    let mut upload =
        brush
            .assets(&gpu)
            .begin(AssetId(1), rows.len(), rows.sh_count(), rows.len())?;
    upload.write(&rows, || {})?;
    let version = upload.finish_at(completed_steps)?.publish()?;

    let eval_start = Instant::now();
    let mut renderer = BrushHeldOutRenderer::terminal(&brush, &gpu, session, version, &rows)?;
    let mut eval_config =
        EvaluationConfig::new(ModelRevision(version.data), [Metric::Psnr, Metric::Ssim]);
    eval_config
        .external
        .insert("dataset".into(), Value::String(manifest.dataset.clone()));
    eval_config
        .external
        .insert("scene".into(), Value::String(manifest.scene.clone()));
    eval_config.external.insert(
        "manifest_sha256".into(),
        Value::String(manifest_sha256.clone()),
    );
    eval_config
        .external
        .insert("split_sha256".into(), Value::String(split_sha256.clone()));

    let eval_run = offline_eval::evaluate(&eval_config, &eval_views, &mut renderer, &cancel)?;
    let archive = eval_run.archive(
        eval_config,
        vec!["pensieve-cli".into(), "benchmark".into()],
        0,
        BTreeMap::new(),
    );
    let evaluation_archive = out_dir.join("evaluation.json");
    archive.write_json(&evaluation_archive)?;

    let mut per_view = Vec::with_capacity(eval_views.len());
    let mut psnr_values = Vec::with_capacity(eval_views.len());
    let mut ssim_values = Vec::with_capacity(eval_views.len());
    for ((view, (_, frame)), vm) in eval_views
        .iter()
        .zip(&eval_run.frames)
        .zip(&eval_run.summary.per_view)
    {
        let (gt_path, render_path, diff_path) = save_eval_previews(&preview_dir, view, frame)?;
        let psnr = metric_finite(&vm.psnr);
        let ssim = metric_finite(&vm.ssim);
        if let Some(v) = psnr {
            psnr_values.push(v);
        }
        if let Some(v) = ssim {
            ssim_values.push(v);
        }
        per_view.push(BenchmarkViewMetric {
            id: vm.id,
            size: vm.size,
            psnr,
            ssim,
            gt_path,
            render_path,
            diff_path,
        });
    }
    let eval_ms = eval_start.elapsed().as_millis();

    let export_ply = if manifest.export_ply {
        let ply_path = out_dir.join("model.ply");
        let tmp = prepare_export(
            &gpu,
            &brush,
            version,
            &ply_path,
            SogWriteOptions::default(),
            &cancel,
        )?;
        commit_export(tmp, &ply_path, &cancel)?;
        Some(ply_path)
    } else {
        None
    };

    let ledger_host_peak_mib = bytes_to_mib(gpu.asset_store().cpu_ledger().snapshot().peak_total);
    let ledger_gpu_peak_mib = bytes_to_mib(gpu.ledger().snapshot().peak_total);
    let _ = gpu.release_asset(version.asset);
    gpu.handles().wait(None)?;
    let total_ms = total_start.elapsed().as_millis();
    let steps_per_s = if train_ms > 0 {
        f64::from(completed_steps) / (train_ms as f64 / 1000.0)
    } else {
        0.0
    };

    Ok(BenchmarkReport {
        schema: BENCHMARK_SCHEMA,
        status: "ok".into(),
        failure_reason: None,
        dataset: manifest.dataset,
        scene: manifest.scene,
        manifest_sha256,
        split_sha256,
        pose_source: manifest.pose_source,
        train_views: train_views.len(),
        eval_views: eval_views.len(),
        source_hw,
        inference_hw,
        seed: manifest.seed,
        backend,
        adapter,
        steps: completed_steps,
        loopmap_ms,
        train_ms,
        eval_ms,
        total_ms,
        steps_per_s,
        ledger_host_peak_mib,
        ledger_gpu_peak_mib,
        gaussian_initial,
        gaussian_final,
        sh_count,
        loss_initial: observer.loss_initial,
        loss_final: observer.loss_final,
        psnr_mean: mean_f64(&psnr_values),
        psnr_p50: median_f64(&psnr_values),
        ssim_mean: mean_f64(&ssim_values),
        ssim_p50: median_f64(&ssim_values),
        per_view,
        preview_dir,
        evaluation_archive,
        export_ply,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest() -> BenchmarkManifest {
        BenchmarkManifest {
            schema: BENCHMARK_SCHEMA,
            dataset: "office".into(),
            scene: "office16_loopmap".into(),
            pose_source: PoseSource::Loopmap,
            photos_dir: Some(PathBuf::from("/tmp/photos")),
            reconstruction_root: None,
            reconstruction_json: None,
            source_hw: Some([1058, 1883]),
            train_image_ids: vec![2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16],
            eval_image_ids: vec![1, 9],
            long_side: 512,
            steps: 1000,
            seed: 31,
            export_ply: true,
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn manifest_split_sha256_is_deterministic_and_sensitive() {
        let m1 = sample_manifest();
        m1.validate().unwrap();
        let h1 = m1.split_sha256().unwrap();
        let h2 = m1.split_sha256().unwrap();
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);

        let mut m2 = sample_manifest();
        m2.seed = 32;
        assert_ne!(h1, m2.split_sha256().unwrap());

        let mut m3 = sample_manifest();
        m3.eval_image_ids = vec![1, 8];
        m3.train_image_ids = vec![2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16];
        assert_ne!(h1, m3.split_sha256().unwrap());
    }

    #[test]
    fn validate_split_rejects_overlap_duplicate_and_empty() {
        assert!(validate_split_ids(&[], &[1]).is_err());
        assert!(validate_split_ids(&[1], &[]).is_err());
        assert!(validate_split_ids(&[1, 1], &[2]).is_err());
        assert!(validate_split_ids(&[1, 2], &[2, 3]).is_err());
        assert!(validate_split_ids(&[2, 3, 4], &[1, 5]).is_ok());
    }

    #[test]
    fn median_handles_odd_and_even_counts() {
        assert_eq!(median_f64(&[]), None);
        assert_eq!(median_f64(&[10.0]), Some(10.0));
        assert_eq!(median_f64(&[30.0, 10.0, 20.0]), Some(20.0));
        assert_eq!(median_f64(&[40.0, 10.0, 30.0, 20.0]), Some(25.0));
    }

    #[test]
    fn manifest_rejects_missing_pose_source_paths_and_bad_bounds() {
        let mut m = sample_manifest();
        m.photos_dir = None;
        assert!(m.validate().is_err());

        m.pose_source = PoseSource::Colmap;
        assert!(m.validate().is_err());
        m.reconstruction_root = Some(PathBuf::from("/tmp/root"));
        m.reconstruction_json = Some(PathBuf::from("/tmp/root/reconstruction.json"));
        assert!(m.validate().is_ok());

        m.long_side = 16;
        assert!(m.validate().is_err());
    }
}
