//! Independent Rust production probe. It owns the same native model owner and
//! sampler used by the application. This review build accepts only `--check`.
use serde_json::{Value, json};
use spirula_application::ConfiguredNativeTrainRequest;
use spirula_cli::{CliAction, TrainMode, parse_args};
use spirula_core::CancelToken;
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{SamplerTraceEvent, sha256_hex};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeModelOwnerBudgets, NativeModelOwnerStep,
    NativeTrainingWorker, NativeTrainingWorkerBackend, TrainPlanRequest,
    resolve_train_plan_budgeted,
};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const HOST_BYTES: u64 = 4096 << 20;
const GPU_BYTES: u64 = 4096 << 20;

fn worker(
    launch: &Path,
    dataset: &Path,
    gpu: GpuCapabilitySnapshot,
    cancel: &CancelToken,
) -> Result<NativeTrainingWorker, Box<dyn std::error::Error>> {
    let bytes = fs::read(launch)?;
    if sha256_hex(&bytes) != "c1cf456d9566fb1da9e86ee2742281d5f4b008ff5c0d24b08cf40504912bdc22" {
        return Err("untrusted R7 launch".into());
    }
    let manifest: Value = serde_json::from_slice(&bytes)?;
    let argv: Vec<String> = serde_json::from_value(manifest["rust"].clone())?;
    let args = argv.iter().skip(1).map(String::as_str).collect::<Vec<_>>();
    let Ok(CliAction::Train {
        dataset: path,
        mode:
            TrainMode::ConfiguredNative {
                steps,
                seed,
                config: config_path,
                eval_mode,
                eval_interval,
                diagnostic_eval_index,
                memory_budget_bytes,
            },
    }) = parse_args(&args)
    else {
        return Err("expected configured native train".into());
    };
    if path != dataset || seed.is_some() || memory_budget_bytes != Some(HOST_BYTES) {
        return Err("unexpected R7 override".into());
    }
    let budgets = NativeModelOwnerBudgets {
        max_host_bytes: HOST_BYTES,
        max_gpu_bytes: GPU_BYTES,
    };
    let (config, prepared, loader) = ConfiguredNativeTrainRequest {
        dataset: path,
        config_path,
        steps,
        seed,
        eval_mode,
        eval_interval,
        diagnostic_eval_index,
        budgets,
    }
    .into_training_input(cancel)?;
    if config.num_iterations != 30000
        || config.max_steps != Some(30000)
        || config.quality != "medium"
        || config.eval_interval != 8
        || config.sh_degree != 3
        || config.sb_lobes != 0
        || config.view_sampling != "uniform"
    {
        return Err("unexpected R7 effective config".into());
    }
    let ds = prepared.dataset();
    if (
        ds.split.train.len(),
        ds.split.eval.len(),
        ds.split.validation.len(),
    ) != (219, 32, 0)
    {
        return Err("unexpected Truck split".into());
    }
    let production = !gpu.is_synthetic_host_test();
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
    if production {
        request = request.with_production_gpu_guard();
    }
    let plan = resolve_train_plan_budgeted(&request, HOST_BYTES, cancel)?;
    Ok(NativeTrainingWorker::try_new(
        plan, config, prepared, loader, budgets, 30000, cancel,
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

fn rows(
    path: &Path,
    ids: &[u64],
    values: &[f32],
    width: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = BufWriter::new(File::create(path)?);
    for (i, id) in ids.iter().enumerate() {
        out.write_all(&id.to_le_bytes())?;
        let begin = i * width;
        for value in &values[begin..begin + width] {
            out.write_all(&value.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let mode = args
        .next()
        .ok_or("missing mode")?
        .to_string_lossy()
        .into_owned();
    let config_path = PathBuf::from(args.next().ok_or("missing config")?);
    let dataset = PathBuf::from(args.next().ok_or("missing dataset")?);
    let out = PathBuf::from(args.next().ok_or("missing output")?);
    if mode != "--check" {
        return Err("CPU review requires --check".into());
    }
    if args.next().is_some() {
        return Err("extra probe arguments".into());
    }
    fs::create_dir(&out)?;
    let cancel = CancelToken::new();
    let mut context = if mode == "--capture" {
        Some(
            GpuContext::open(&CapabilityRequest::diagnose_default())
                .map_err(|e| format!("GPU open failed: {e:?}"))?,
        )
    } else {
        None
    };
    let gpu = match &context {
        Some(ctx) => {
            GpuCapabilitySnapshot::from_device_report(ctx.report().ok_or("missing device report")?)
        }
        None => GpuCapabilitySnapshot::host_test(),
    };
    let mut worker = worker(&config_path, &dataset, gpu, &cancel)?;
    let owner = worker.owner();
    let (ids, s0) = flatten(owner);
    let width = owner.model().layout().basis().row_floats() + 14;
    let (schedule, view, _) = owner.sampler_snapshot(HOST_BYTES, &cancel)?.restore();
    let slot = view.peek().ok_or("empty schedule")?;
    let meta = owner.dataset().frames[slot].clone();
    let frames: Vec<_> = owner.dataset().split.train.iter().map(|&index| {
        let f = &owner.dataset().frames[index];
        json!({"index":index,"image_id":f.image_id,"name":f.name,"size":[f.width,f.height],"K":f.intrins.map(f64::from),"c2w":f.c2w})
    }).collect();
    fs::write(out.join("rust-schedule.txt"), format!("{schedule:?}\n"))?;
    let mut interface = json!({
        "mode":mode.trim_start_matches('-'), "requested_seed": null, "seed":view.seed,
        "draws":schedule.rng_draws(), "order":view.frame_indices, "frames":frames,
        "production_entry":"ConfiguredNativeTrainRequest+NativeTrainingWorker",
        "count":ids.len(), "plan_digest":owner.plan().digest, "prepared_digest":owner.prepared_digest(),
    });
    if mode == "--check" {
        let (frame, sink) = worker.into_first_delivery(&cancel)?;
        let events = sink.to_vec();
        let [
            SamplerTraceEvent::Issued {
                frame_ids,
                cursor_before: 0,
                divisor: 1,
                ..
            },
            SamplerTraceEvent::Completed {
                frame_id: completed,
                ..
            },
            SamplerTraceEvent::Consumed {
                frame_id: consumed, ..
            },
        ] = events.as_slice()
        else {
            return Err("incomplete B1 trace".into());
        };
        if frame_ids != &[slot]
            || *completed != slot
            || *consumed != frame.frame_index
            || slot != frame.frame_index
            || meta.image_id != frame.image_id
            || meta.path != frame.path
            || (meta.width, meta.height) != (frame.width, frame.height)
            || frame.rgb.len() != frame.width as usize * frame.height as usize * 3
        {
            return Err("consumed frame contract mismatch".into());
        }
        interface["issued"] = json!(frame_ids[0]);
        interface["completed"] = json!(completed);
        interface["delivered"] = json!(consumed);
        interface["image_id"] = json!(frame.image_id);
        interface["dataset"] = json!(dataset);
        interface["frame_path"] = json!(frame.path);
        interface["frame_contract_check"] = json!({"frame_index":frame.frame_index,"frame_id":frame.image_id,
            "frame_name":meta.name,"frame_width":frame.width,"frame_height":frame.height,"frame_rgb_sha256":sha256_hex(&frame.rgb)});
        fs::write(out.join("rust.rgb"), frame.rgb)?;
        rows(&out.join("rust.bin"), &ids, &s0, width)?;
        serde_json::to_writer_pretty(
            File::create_new(out.join("rust-interface.json"))?,
            &interface,
        )?;
        return Ok(());
    }
    serde_json::to_writer_pretty(
        File::create_new(out.join("rust-interface.json"))?,
        &interface,
    )?;
    rows(&out.join("rust.S0"), &ids, &s0, width)?;
    let context = context.as_mut().ok_or("missing GPU context")?;
    worker.enable_gpu_optimizer_residency();
    worker.enable_deferred_optimizer_publication();
    let result = worker.execute_step(
        NativeTrainingWorkerBackend::Gpu,
        Some(context),
        None,
        &cancel,
    )?;
    if result.frame_indices != [slot]
        || result.frame_width != meta.width
        || result.frame_height != meta.height
    {
        return Err("committed frame differs from issue".into());
    }
    worker.materialize_gpu_optimizer(context, &cancel)?;
    let (_, s1) = flatten(worker.owner());
    rows(&out.join("rust.S1"), &ids, &s1, width)?;
    let mut delta = Vec::with_capacity(s1.len());
    for (after, before) in s1.iter().zip(&s0) {
        delta.push(after - before);
    }
    rows(&out.join("rust.delta"), &ids, &delta, width)?;
    let first = worker.owner().lifecycle().optimizer().first();
    let second = worker.owner().lifecycle().optimizer().second();
    let mut opt = BufWriter::new(File::create(out.join("rust.optimizer"))?);
    let zero = vec![0.0_f32; width];
    let d = width;
    for (i, id) in ids.iter().enumerate() {
        opt.write_all(&id.to_le_bytes())?;
        for values in [
            &zero[..],
            &zero[..],
            &first[i * d..(i + 1) * d],
            &second[i * d..(i + 1) * d],
        ] {
            for value in values {
                opt.write_all(&value.to_le_bytes())?;
            }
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
    serde_json::to_writer_pretty(
        File::create(out.join("rust.loss"))?,
        &json!({"total": result.loss_value}),
    )?;
    Ok(())
}
