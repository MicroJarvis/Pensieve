//! Independent Rust production probe. It owns the same native model owner and
//! sampler used by the application. `--check` performs no GPU work. `--capture`
//! opens one real device context and commits exactly one owner step.
use serde_json::json;
use spirula_core::{CancelToken, LoadedTrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{
    BoundedLoaderConfig, ColmapLoadConfig, PreparedDataset, decode_rgb8, load_dataset_budgeted,
    sha256_hex,
};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeModelOwnerBudgets, NativeModelOwnerStep,
    NativeTrainingWorker, NativeTrainingWorkerBackend, TrainPlanRequest, resolve_train_plan_budgeted,
};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const HOST_BYTES: u64 = 4096 << 20;
const GPU_BYTES: u64 = 4096 << 20;

fn parse_config(path: &Path, dataset: &Path) -> Result<spirula_core::TrainConfig, Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    let first = text.lines().next().ok_or("empty config")?;
    let mut config = LoadedTrainConfig::parse(first)?.config;
    config.data = dataset.to_string_lossy().into_owned();
    if config.num_iterations != 30000
        || config.max_steps != Some(30000)
        || config.quality != "medium"
        || config.eval_interval != 8
        || config.sh_degree != 3
        || config.sb_lobes != 0
    {
        return Err("probe config identity does not match frozen R7 recipe".into());
    }
    Ok(config)
}

fn prepared(config: &spirula_core::TrainConfig, dataset: &Path, cancel: &CancelToken)
    -> Result<PreparedDataset, Box<dyn std::error::Error>> {
    let load = ColmapLoadConfig::try_from_train_config(config)?;
    let parsed = load_dataset_budgeted(dataset, &load, Some(cancel), HOST_BYTES)?;
    Ok(PreparedDataset::prepare_budgeted(parsed, cancel, HOST_BYTES)?)
}

fn worker(
    config: spirula_core::TrainConfig,
    prepared: PreparedDataset,
    gpu: GpuCapabilitySnapshot,
    cancel: &CancelToken,
) -> Result<NativeTrainingWorker, Box<dyn std::error::Error>> {
    let ds = prepared.dataset();
    let request = TrainPlanRequest::new(
        config.clone(),
        DatasetSummary {
            dataset_id: prepared.identity().digest.clone(),
            train_images: ds.split.train.len() as u64,
            eval_images: ds.split.eval.len() as u64,
            validation_images: ds.split.validation.len() as u64,
            point_count: ds.points.num() as u64,
            max_width: ds.frames.iter().map(|f| f.width).max().unwrap_or(0),
            max_height: ds.frames.iter().map(|f| f.height).max().unwrap_or(0),
        },
        Some(gpu),
    );
    let mut request = request;
    request.materialize_strategy = false;
    request.preset = "3dgs".into();
    let plan = resolve_train_plan_budgeted(&request, HOST_BYTES, cancel)?;
    Ok(NativeTrainingWorker::try_new(
        plan,
        config,
        prepared,
        BoundedLoaderConfig { seed: 42, ..Default::default() },
        NativeModelOwnerBudgets { max_host_bytes: HOST_BYTES, max_gpu_bytes: GPU_BYTES },
        30000,
        cancel,
    )?)
}

fn flatten(owner: &NativeModelOwnerStep) -> (Vec<u64>, Vec<f32>) {
    let points = &owner.dataset().points.points;
    let tensors = owner.model().tensors();
    let width = owner.model().layout().basis().row_floats();
    let count = owner.model().layout().count();
    let mut ids = Vec::with_capacity(count);
    let mut rows = Vec::with_capacity(count * (14 + width));
    for i in 0..count {
        ids.push(points[i].point3d_id);
        rows.extend_from_slice(tensors.means[i].as_slice());
        rows.extend_from_slice(&tensors.quats_wxyz[i]);
        rows.extend_from_slice(tensors.scales_log[i].as_slice());
        rows.push(tensors.opacities_logit[i]);
        rows.extend_from_slice(tensors.features_dc[i].as_slice());
        rows.extend_from_slice(&tensors.features_sh[i * width..(i + 1) * width]);
    }
    (ids, rows)
}

fn rows(path: &Path, ids: &[u64], values: &[f32], width: usize) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = BufWriter::new(File::create(path)?);
    for (i, id) in ids.iter().enumerate() {
        out.write_all(&id.to_le_bytes())?;
        let begin = i * width;
        for value in &values[begin..begin + width] { out.write_all(&value.to_le_bytes())?; }
    }
    out.flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let mode = args.next().ok_or("missing mode")?.to_string_lossy().into_owned();
    let config_path = PathBuf::from(args.next().ok_or("missing config")?);
    let dataset = PathBuf::from(args.next().ok_or("missing dataset")?);
    let out = PathBuf::from(args.next().ok_or("missing output")?);
    if mode != "--check" && mode != "--capture" { return Err("unknown mode".into()); }
    fs::create_dir_all(&out)?;
    let config = parse_config(&config_path, &dataset)?;
    let cancel = CancelToken::new();
    let prepared = prepared(&config, &dataset, &cancel)?;
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut worker = worker(config.clone(), prepared, gpu, &cancel)?;
    let (ids, s0) = flatten(worker.owner());
    let width = worker.owner().model().layout().basis().row_floats() + 14;
    let check_frame_contract = if mode == "--check" {
        let frame_index = worker
            .owner()
            .sampler()
            .peek()
            .ok_or("sampler has no frame for contract check")?;
        let frame = worker
            .owner()
            .dataset()
            .frames
            .get(frame_index)
            .ok_or("sampler frame is outside the prepared dataset")?;
        let (rgb_width, rgb_height, rgb) = decode_rgb8(&frame.path)?;
        if (rgb_width, rgb_height) != (frame.width, frame.height) {
            return Err("checked frame RGB dimensions differ from admitted frame".into());
        }
        Some(json!({
            "frame_index": frame_index,
            "frame_id": frame.image_id,
            "frame_name": frame.name,
            "frame_width": rgb_width,
            "frame_height": rgb_height,
            "frame_rgb_sha256": sha256_hex(&rgb),
        }))
    } else {
        None
    };
    let interface = json!({
        "mode": mode.trim_start_matches('-'),
        "production_entry": "NativeTrainingWorker::try_new+execute_step(Gpu)",
        "seed": 42,
        "count": ids.len(),
        "plan_digest": worker.owner().plan().digest,
        "prepared_digest": worker.owner().prepared_digest(),
        "frame_contract_check": check_frame_contract,
    });
    serde_json::to_writer_pretty(File::create(out.join("rust-interface.json"))?, &interface)?;
    if mode == "--check" { return Ok(()); }
    rows(&out.join("rust.S0"), &ids, &s0, width)?;

    let mut context = GpuContext::open(&CapabilityRequest::diagnose_default())
        .map_err(|error| format!("GPU open failed after CPU gate: {error:?}"))?;
    worker.enable_gpu_optimizer_residency();
    worker.enable_deferred_optimizer_publication();
    let result = worker.execute_step(
        NativeTrainingWorkerBackend::Gpu,
        Some(&mut context),
        None,
        &cancel,
    )?;
    worker.materialize_gpu_optimizer(&mut context, &cancel)?;
    let (_, s1) = flatten(worker.owner());
    rows(&out.join("rust.S1"), &ids, &s1, width)?;
    let mut delta = Vec::with_capacity(s1.len());
    for (after, before) in s1.iter().zip(&s0) { delta.push(after - before); }
    rows(&out.join("rust.delta"), &ids, &delta, width)?;
    let first = worker.owner().lifecycle().optimizer().first();
    let second = worker.owner().lifecycle().optimizer().second();
    let mut opt = BufWriter::new(File::create(out.join("rust.optimizer"))?);
    let zero = vec![0.0_f32; width];
    let d = width;
    for (i, id) in ids.iter().enumerate() {
        opt.write_all(&id.to_le_bytes())?;
        for values in [&zero[..], &zero[..], &first[i * d..(i + 1) * d], &second[i * d..(i + 1) * d]] {
            for value in values { opt.write_all(&value.to_le_bytes())?; }
        }
    }
    opt.flush()?;
    let frame = &worker.owner().dataset().frames[result.frame_index];
    let frame_rgb_sha256 = result
        .frame_rgb_sha256
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let event = json!({
        "event": "StepCommitted",
        "step_index": result.lifecycle_logical_step,
        "frame_index": result.frame_index,
        "frame_id": frame.image_id,
        "frame_name": frame.name,
        "frame_width": result.frame_width,
        "frame_height": result.frame_height,
        "frame_rgb_sha256": frame_rgb_sha256,
        "splats": ids.len(),
        "loss": result.loss_value,
        "sampler_cursor": result.sampler_cursor,
        "sampler_epoch": result.sampler_epoch,
        "committed_trace_steps": result.committed_trace_steps,
    });
    serde_json::to_writer_pretty(File::create(out.join("rust.event"))?, &event)?;
    serde_json::to_writer_pretty(File::create(out.join("rust.loss"))?, &json!({"total": result.loss_value}))?;
    Ok(())
}
