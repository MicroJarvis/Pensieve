//! Independent Rust production probe. It owns the same native model owner and
//! sampler used by the application. The production entry requires the reviewed CPU receipt.
use serde_json::{Value, json};
use spirula_application::ConfiguredNativeTrainRequest;
use spirula_cli::{CliAction, TrainMode, parse_args};
use spirula_core::CancelToken;
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::{SamplerTraceEvent, sha256_hex};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NativeModelOwnerBudgets, NativeModelOwnerStep,
    NativeTrainingWorker, NativeTrainingWorkerBackend, TrainPlan, TrainPlanRequest,
    resolve_train_plan_budgeted,
};
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
mod raw;
mod raw_export;

const HOST_BYTES: u64 = 4096 << 20;
const GPU_BYTES: u64 = 4096 << 20;

fn allowed_capture_entry(key: &OsStr, value: &OsStr) -> bool {
    match key.to_str() {
        Some("HOME" | "PATH" | "LC_ALL") => true,
        // CoreFoundation adds this locale marker to Rust processes on macOS
        // after the supervisor has installed its clean environment.
        Some("__CF_USER_TEXT_ENCODING") => {
            let Some(value) = value.to_str() else {
                return false;
            };
            let fields: Vec<_> = value.split(':').collect();
            fields.len() == 3
                && fields.iter().all(|field| {
                    field.len() > 2
                        && field.starts_with("0x")
                        && field[2..].chars().all(|c| c.is_ascii_hexdigit())
                })
        }
        _ => false,
    }
}

fn allowed_capture_environment() -> bool {
    std::env::vars_os().all(|(key, value)| allowed_capture_entry(&key, &value))
}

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

type ProbeResult<T> = Result<T, Box<dyn std::error::Error>>;

fn authorize(mode: &str, input: &Path, dataset: &Path, out: &Path) -> ProbeResult<()> {
    let gate = Path::new(env!("R7_REPO")).join("tools/ae0102/first-step.sh");
    if sha256_hex(&fs::read(&gate)?) != env!("R7_GATE_SHA") {
        return Err("untrusted R7 gate".into());
    }
    let status = std::process::Command::new("/bin/bash")
        .env_clear()
        .env("PATH", "/usr/bin:/bin:/opt/homebrew/bin")
        .env("HOME", "/Users/tfjiang")
        .env("LC_ALL", "C")
        .arg(gate)
        .args([env!("R7_REPO"), env!("R7_BUILD"), mode, "rust"])
        .arg(std::env::current_exe()?.canonicalize()?)
        .args([input, dataset, out])
        .status()?;
    if !status.success() {
        return Err("R7 gate rejected".into());
    }
    if fs::read_to_string(Path::new(env!("R7_BUILD")).join("rust.source"))?.trim()
        != env!("R7_SOURCE")
    {
        return Err("R7 gate rejected mismatched compiled source".into());
    }
    Ok(())
}

// Archive the same active packed cells as the C++ FPBO reader. Decode with the
// native codec, never the transient pre-quantization FP32 working rows.
fn snapshot(
    owner: &NativeModelOwnerStep,
    age: i32,
    out: &Path,
    values: &mut [f32],
) -> ProbeResult<Vec<f32>> {
    use spirula_train::NonShAdamAttr::*;
    let storage = owner.level1_storage().ok_or("missing q1 storage")?;
    let layout = storage.layout();
    let count = layout.count;
    if count != 136029 || layout.cells_per_splat != 45 || values.len() != count * 59 {
        return Err("unexpected packed layout".into());
    }
    let mut raw = BufWriter::new(File::create_new(out.join(format!("rust.packed{age}")))?);
    let blocks = count.div_ceil(256);
    let cells = blocks * 256 * 46;
    let ages = &owner.lifecycle().steps()[..count];
    for actual in ages {
        if *actual != age {
            return Err("unexpected optimizer age".into());
        }
        raw.write_all(&actual.to_le_bytes())?;
    }
    let mut rows = vec![0.0; 118 * count];
    let mut offset = 0;
    for (attr, width) in [
        (Means, 3),
        (Quats, 4),
        (Scales, 3),
        (Opacities, 1),
        (FeaturesDc, 3),
    ] {
        let (bytes, bounds) = storage.non_sh_adam_storage(attr);
        raw.write_all(&bytes[..count * width * 4])?;
        for x in bounds[..blocks].iter().flatten() {
            raw.write_all(&x.to_le_bytes())?;
        }
        for (i, row) in rows.chunks_exact_mut(118).enumerate() {
            for j in 0..width {
                (row[offset + j], row[59 + offset + j]) =
                    storage.decode_non_sh_adam_g1g2(attr, i, j)?;
            }
        }
        offset += width;
    }
    raw.write_all(&storage.sh_adam_packed()[..2 * cells])?;
    for x in storage.sh_adam_bounds()[..blocks].iter().flatten() {
        raw.write_all(&x.to_le_bytes())?;
    }
    raw.write_all(&storage.sh_value_packed()[..2 * cells])?;
    for x in storage.sh_value_bounds()[..blocks].iter().flatten() {
        raw.write_all(&x.to_le_bytes())?;
    }
    raw.flush()?;
    for (i, row) in rows.chunks_exact_mut(118).enumerate() {
        for j in 0..45 {
            (row[14 + j], row[73 + j]) = storage.decode_sh_adam_g1g2(i, j)?;
            values[59 * i + 14 + j] = storage.decode_sh_value_cell(i, j)?;
        }
        if row.iter().any(|x| !x.is_finite() || age == 0 && *x != 0.0)
            || row[59..].iter().any(|x| *x < 0.0)
        {
            return Err("invalid packed moments".into());
        }
    }
    Ok(rows)
}

fn image_step<T>(out: &Path, n: usize, run: impl FnOnce() -> T) -> T {
    if !matches!(n, 1 | 10 | 50 | 100 | 200 | 300) {
        return run();
    }
    let out = out.to_owned();
    spirula_train::staged_observation::observe_image(
        Box::new(move |image, rgb| {
            if image.len() != 979 * 546 || rgb.len() != image.len() * 3 {
                return Err(std::io::Error::other("invalid observed frame"));
            }
            if n != 1 {
                File::create_new(out.join(format!("rust.rgb{n}")))?.write_all(rgb)?;
            }
            let mut file = BufWriter::new(File::create_new(out.join(format!("rust.render{n}")))?);
            for value in image.iter().flatten() {
                file.write_all(&value.to_le_bytes())?;
            }
            file.flush()
        }),
        run,
    )
}

fn peak_rss() -> std::io::Result<i64> {
    let mut r = std::mem::MaybeUninit::uninit();
    // SAFETY: getrusage initializes the entire macOS rusage on success.
    unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, r.as_mut_ptr()) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(r.assume_init().ru_maxrss)
    }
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
        if !matches!(mode.as_str(), "--preflight" | "--review" | "--capture") {
            return Err("invalid mode".into());
        }
        if args.next().is_some() {
            return Err("extra probe arguments".into());
        }
        if mode == "--capture" && !allowed_capture_environment() {
            return Err("expected clean R7 process environment".into());
        }
        authorize(&mode, &config_path, &dataset, &out)?;
        if mode != "--capture" {
            return Ok(());
        }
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
    let mut worker = worker(&config_path, &dataset, gpu.clone(), &cancel)?;
    let owner = worker.owner();
    let plan = owner.plan();
    let encoded_plan = plan.to_json()?;
    if TrainPlan::from_json(&encoded_plan)? != *plan {
        return Err("noncanonical plan".into());
    }
    fs::write(out.join("rust-plan.json"), &encoded_plan)?;
    let requested = spirula_core::LoadedTrainConfig::parse(&plan.config)?.config;
    let (ids, s0) = flatten(owner);
    let width = owner.model().layout().basis().row_floats() + 14;
    let (schedule, view, _) = owner.sampler_snapshot(HOST_BYTES, &cancel)?.restore();
    let slot = view.peek().ok_or("empty schedule")?;
    let (_, next) = schedule.prepare_next_epoch(HOST_BYTES, &cancel)?;
    let order: Vec<_> = view
        .frame_indices
        .iter()
        .chain(&next.frame_indices)
        .take(300)
        .map(|&i| owner.dataset().frames[i].name.clone())
        .collect();
    let meta = owner.dataset().frames[slot].clone();
    let frames: Vec<_> = owner.dataset().split.train.iter().map(|&index| {
        let f = &owner.dataset().frames[index];
        json!({"index":index,"image_id":f.image_id,"name":f.name,"size":[f.width,f.height],"K":f.intrins.map(f64::from),"c2w":f.c2w})
    }).collect();
    fs::write(out.join("rust-schedule.txt"), format!("{schedule:?}\n"))?;
    let mut interface = json!({
        "mode":mode.trim_start_matches('-'), "requested_seed": null, "seed":view.seed,
        "draws":schedule.rng_draws(), "order":view.frame_indices, "frames":frames, "order300":order,
        "production_entry":"ConfiguredNativeTrainRequest+NativeTrainingWorker",
        "count":ids.len(), "plan_digest":owner.plan().digest, "prepared_digest":owner.prepared_digest(),
        "requested_fused":requested.use_fused_proj_bwd_optim,
        "requested_split":requested.split_batch,"quantization_level":requested.quantization_level,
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
    let iterations = owner.plan().resolved.iterations;
    let step = owner.peek_next_training_schedule(&cancel)?.step;
    let weights = owner.loss_weights();
    if width != 59
        || step.split_batch
        || !step.use_fused_proj_bwd_optim
        || !step.use_per_splat_bias_correction
        || step.quantization_level != 1
        || step.logical_step != 0
        || weights.rgb.rgb_l1 != 0.8
        || weights.ssim_lambda != 0.2
    {
        return Err("unexpected step config".into());
    }
    let mut s0 = s0;
    let before = snapshot(owner, 0, &out, &mut s0)?;
    rows(&out.join("rust.S0"), &ids, &s0, width)?;
    let build = Path::new(env!("R7_BUILD"));
    let work = build.parent().ok_or("missing build root")?;
    let host = TrainPlan::from_json(&fs::read_to_string(
        work.join("interface/rust/rust-plan.json"),
    )?)?;
    if host.re_admit(gpu)? != *plan || plan.gpu.backend != "metal" {
        return Err("device plan differs from admitted CPU recipe".into());
    }
    interface["effective_split"] = json!(step.split_batch);
    interface["effective_fused"] = json!(step.use_fused_proj_bwd_optim);
    if fs::read(out.join("rust.S0"))? != fs::read(work.join("interface/rust/rust.bin"))? {
        return Err("initial state differs from CPU".into());
    }
    let context = context.as_mut().ok_or("missing GPU context")?;
    worker.observe_first_delivery();
    worker.enable_gpu_optimizer_residency();
    worker.enable_deferred_optimizer_publication();
    let cpp: Vec<Value> = fs::read_to_string(work.join("attempt/cpp/cpp.curve"))?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let start = std::time::Instant::now();
    let mut curve = File::create_new(out.join("rust.curve"))?;
    let mut record =
        |n: usize, name: &str, hash: &str, loss: f64, count: usize| -> ProbeResult<()> {
            if !loss.is_finite()
                || count != 136029
                || cpp[n - 1]["name"] != name
                || cpp[n - 1]["rgb"] != hash
                || order[n - 1] != name
            {
                return Err(format!("step {n} delivery or measurement mismatch for {name}").into());
            }
            writeln!(
                curve,
                "{}",
                json!({"step":n,"name":name,"rgb":hash,"loss":loss,"count":count,
            "seconds":start.elapsed().as_secs_f64(),"rss":peak_rss()?})
            )?;
            Ok(())
        };
    let (result, raw_sha) = image_step(&out, 1, || {
        raw_export::capture(work, &ids, || {
            worker
                .execute_step(
                    NativeTrainingWorkerBackend::Gpu,
                    Some(context),
                    None,
                    &cancel,
                )
                .map_err(Box::<dyn std::error::Error>::from)
        })
    })?;
    let observed = result.first_delivery.ok_or("missing first delivery")?;
    if !observed.staged_gpu || observed.queued_projection {
        return Err("unexpected default Q1 execution route".into());
    }
    let frame = observed.frame;
    let rgb = sha256_hex(&frame.rgb);
    if result.frame_indices != [slot]
        || frame.frame_index != slot
        || frame.image_id != meta.image_id
        || frame.path != meta.path
        || frame.width != meta.width
        || frame.height != meta.height
        || frame.rgb.len() != frame.width as usize * frame.height as usize * 3
        || result
            .frame_rgb_sha256
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
            != rgb
    {
        return Err("committed payload mismatch".into());
    }
    let trace = worker.owner().sampler_trace().to_vec();
    let [
        SamplerTraceEvent::Issued {
            logical_step: 0,
            epoch: 0,
            cursor_before: 0,
            frame_ids,
            divisor: 1,
            ..
        },
        SamplerTraceEvent::Completed {
            logical_step: 0,
            frame_id: completed,
            ..
        },
        SamplerTraceEvent::Consumed {
            logical_step: 0,
            frame_id: consumed,
            ..
        },
        SamplerTraceEvent::CommittedSuccess {
            logical_step: 0,
            epoch: 0,
            cursor_after: 1,
            frame_ids: committed,
        },
    ] = trace.as_slice()
    else {
        return Err("incomplete committed B1 trace".into());
    };
    if frame_ids != &[slot]
        || committed != frame_ids
        || *completed != slot
        || *consumed != slot
        || worker.committed_steps() != 1
    {
        return Err("trace differs from first delivery".into());
    }
    interface["dataset"] = json!(dataset);
    interface["frame_path"] = json!(frame.path);
    interface["issued"] = json!(frame_ids[0]);
    interface["completed"] = json!(completed);
    interface["delivered"] = json!(consumed);
    interface["committed"] = json!(committed[0]);
    interface["image_id"] = json!(frame.image_id);
    interface["queued_projection"] = json!(observed.queued_projection);
    interface["staged_gpu"] = json!(observed.staged_gpu);
    interface["frame_contract_check"] = json!({"frame_index":frame.frame_index,"frame_id":frame.image_id,
        "frame_name":meta.name,"frame_width":frame.width,"frame_height":frame.height,"frame_rgb_sha256":rgb});
    fs::write(out.join("rust.rgb"), frame.rgb)?;
    serde_json::to_writer_pretty(
        File::create_new(out.join("rust-interface.json"))?,
        &interface,
    )?;
    worker.materialize_gpu_optimizer(context, &cancel)?;
    let (post_ids, mut s1) = flatten(worker.owner());
    if ids != post_ids {
        return Err("active source rows changed".into());
    }
    let age = result.lifecycle_logical_step;
    if age != 1 {
        return Err("unexpected logical step".into());
    }
    let after = snapshot(worker.owner(), age, &out, &mut s1)?;
    rows(&out.join("rust.S1"), &ids, &s1, width)?;
    let mut opt = BufWriter::new(File::create_new(out.join("rust.optimizer"))?);
    for (i, id) in ids.iter().enumerate() {
        opt.write_all(&id.to_le_bytes())?;
        for state in [&before, &after] {
            for x in &state[i * 118..(i + 1) * 118] {
                opt.write_all(&x.to_le_bytes())?;
            }
        }
    }
    opt.flush()?;
    let u = observed.update;
    let [b1, b2] = spirula_train::NativeFp32UpdateConfig::beta_powers(age);
    let measurement = json!({"event":"StepCommitted", "raw_sha256":raw_sha,"step":age,"commit_count":result.committed_trace_steps,
        "iterations":iterations,"count":ids.len(),"optimizer_age":age,"image_id":frame.image_id,"rgb":rgb,
        "rates":{"means":u.lr_means,"rotation":u.lr_quats,"scale":u.lr_scales,"opacity":u.lr_opacities,
            "dc":u.lr_dc,"sh":u.lr_sh,"beta1_power":b1,"beta2_power":b2},
        "loss":{"rgb_l1":observed.weighted_rgb/f64::from(weights.rgb.rgb_l1),"ssim":observed.mean_ssim,
            "one_minus_ssim":1.0-observed.mean_ssim,"weighted_rgb":observed.weighted_rgb,
            "weighted_ssim":observed.weighted_ssim,"total":result.loss_value}});
    serde_json::to_writer_pretty(
        File::create_new(out.join("rust.measurement"))?,
        &measurement,
    )?;
    record(1, &meta.name, &rgb, result.loss_value, ids.len())?;
    drop((s0, s1, before, after));
    for n in 2..=300 {
        let step = image_step(&out, n, || {
            worker.execute_step(
                NativeTrainingWorkerBackend::Gpu,
                Some(context),
                None,
                &cancel,
            )
        })?;
        if step.lifecycle_logical_step != n as i32
            || worker.committed_steps() != n as u64
            || step.frame_indices != [step.frame_index]
            || (step.frame_width, step.frame_height) != (979, 546)
        {
            return Err(format!("invalid B1 commit {n}").into());
        }
        if matches!(n, 10 | 50 | 100 | 200 | 300) {
            worker.materialize_gpu_optimizer(context, &cancel)?;
            let (actual, mut values) = flatten(worker.owner());
            if actual != ids {
                return Err("source row change".into());
            }
            let storage = worker
                .owner()
                .level1_storage()
                .ok_or("missing Q1 storage")?;
            for (i, row) in values.chunks_exact_mut(width).enumerate() {
                for j in 0..45 {
                    row[14 + j] = storage.decode_sh_value_cell(i, j)?;
                }
            }
            rows(&out.join(format!("rust.S{n}")), &ids, &values, width)?;
        }
        let hash = step
            .frame_rgb_sha256
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        record(
            n,
            &worker.owner().dataset().frames[step.frame_index].name,
            &hash,
            step.loss_value,
            worker.owner().model().layout().count(),
        )?;
    }
    curve.sync_all()?;
    eprintln!("GPU accounting {:?}", context.resource_accounting());
    if !std::process::Command::new(build.join("step-validator"))
        .arg("finish-rust")
        .arg(work)
        .status()?
        .success()
    {
        return Err("strict paired validation failed".into());
    }
    // The child must have sealed the original in-memory stream digests, even
    // if both the sidecar and its adjacent manifest changed before validation.
    let seal: Value = serde_json::from_slice(&fs::read(work.join("attempt/finish-rust.json"))?)?;
    if seal["r7/rust.raw.json"] != raw_sha {
        return Err("Rust raw seal differs from observed bytes".into());
    }
    Ok(())
}

#[cfg(test)]
mod environment_tests {
    #[test]
    fn accepts_macos_corefoundation_locale_marker() {
        assert!(super::allowed_capture_entry(
            std::ffi::OsStr::new("__CF_USER_TEXT_ENCODING"),
            std::ffi::OsStr::new("0x1F5:0x19:0x34"),
        ));
    }

    #[test]
    fn rejects_unapproved_environment_keys_and_malformed_marker() {
        assert!(!super::allowed_capture_entry(
            std::ffi::OsStr::new("ORCA_AGENT_SESSION_ID"),
            std::ffi::OsStr::new("unexpected"),
        ));
        assert!(!super::allowed_capture_entry(
            std::ffi::OsStr::new("__CF_USER_TEXT_ENCODING"),
            std::ffi::OsStr::new("not-a-locale-marker"),
        ));
    }
}
