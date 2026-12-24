//! Runtime identities come from the reviewed dual build, never the historical
//! decoder fixture. No device dependencies or publication writes.
use serde_json::{Value, json};
use spirula_io::sha256_hex;
use std::{fs, io::Write, path::Path};
mod paired;
mod raw;
#[cfg(test)]
mod raw_export;
mod raw_verify;
mod supervisor;

const ROW: usize = 8 + 59 * 4;
const ADAM: usize = 8 + 4 * 59 * 4;

fn bytes(path: &Path) -> Vec<u8> {
    assert_eq!(path.canonicalize().unwrap(), path);
    fs::read(path).unwrap()
}
fn object(data: &[u8]) -> Value {
    serde_json::from_slice(data).unwrap()
}
fn digest(path: &Path) -> String {
    sha256_hex(&bytes(path))
}
fn create(path: &Path, data: &[u8]) {
    let mut file = fs::File::create_new(path).unwrap();
    file.write_all(data).unwrap();
    file.sync_all().unwrap();
}
// Adapt the private, side-separated staging directories to the locked reader.
fn read(work: &Path, name: &str) -> Vec<u8> {
    let file = name.strip_prefix("r7/").unwrap();
    let side = file.split_once('.').unwrap().0;
    bytes(&work.join("attempt").join(side).join(file))
}
fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .filter(|x| x.is_finite())
        .expect("missing or invalid scalar")
}
fn loss_check(loss: &Value) {
    let l1 = number(&loss["rgb_l1"]);
    let ssim = number(&loss["ssim"]);
    let rgb = number(&loss["weighted_rgb"]);
    let perceptual = number(&loss["weighted_ssim"]);
    assert!(l1 >= 0.0 && (-1.0..=1.0).contains(&ssim));
    for (x, y) in [
        (number(&loss["one_minus_ssim"]), 1.0 - ssim),
        (rgb, 0.8 * l1),
        (perceptual, 0.2 * (1.0 - ssim)),
        (number(&loss["total"]), rgb + perceptual),
    ] {
        assert!(
            (x - y).abs() <= 4e-6 * (1.0 + x.abs()),
            "inconsistent loss {x} vs {y}"
        );
    }
}
fn delta(before: &[u8], after: &[u8], adam: &[u8]) -> Vec<u8> {
    let count = before.len() / ROW;
    assert!(
        count > 0
            && before.len() == count * ROW
            && before.len() == after.len()
            && adam.len() == count * ADAM
    );
    let mut out = Vec::with_capacity(before.len());
    for ((a, b), opt) in before
        .chunks_exact(ROW)
        .zip(after.chunks_exact(ROW))
        .zip(adam.chunks_exact(ADAM))
    {
        assert_eq!(&a[..8], &b[..8]);
        assert_eq!(&a[..8], &opt[..8]);
        out.extend_from_slice(&a[..8]);
        for (x, y) in a[8..]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b[8..].as_chunks::<4>().0)
        {
            let change = f32::from_le_bytes(*y) - f32::from_le_bytes(*x);
            assert!(change.is_finite());
            out.extend_from_slice(&change.to_le_bytes());
        }
        for (i, word) in opt[8..].as_chunks::<4>().0.iter().enumerate() {
            let v = f32::from_le_bytes(*word);
            assert!(v.is_finite() && (i >= 118 || v == 0.) && (i < 177 || v >= 0.));
        }
    }
    out
}

// The raw sidecars are attribute-major: per-splat ages, five (codes,bounds)
// records, SH Adam and SH values. Regroup them for the production q1 decoder.
fn verify_storage(raw: &[u8], age: i32, state: &[u8], adam: &[u8]) {
    use spirula_train::{Level1QuantStorage, Level1StorageLayout};
    let count = state.len() / ROW;
    let layout = Level1StorageLayout::try_new(count, count, 15).unwrap();
    let (ages, mut data) = raw.split_at(count * 4);
    assert!(
        ages.as_chunks::<4>()
            .0
            .iter()
            .all(|b| i32::from_le_bytes(*b) == age)
    );
    let mut codes = Vec::new();
    let mut bounds = Vec::new();
    for width in [3, 4, 3, 1, 3] {
        codes.push(data.split_off(..count * width * 4).unwrap());
        bounds.push(data.split_off(..layout.splat_blocks * 16).unwrap());
    }
    let sh = data.split_off(..layout.sh_fpbo_cells * 2).unwrap();
    let sh_bounds = data.split_off(..layout.splat_blocks * 16).unwrap();
    let values = data.split_off(..layout.sh_fpbo_cells * 2).unwrap();
    let value_bounds = data.split_off(..layout.splat_blocks * 8).unwrap();
    assert!(data.is_empty());
    let mut canonical = Vec::with_capacity(raw.len() - ages.len());
    for block in [values, sh]
        .into_iter()
        .chain(codes)
        .chain([value_bounds, sh_bounds])
        .chain(bounds)
    {
        canonical.extend_from_slice(block);
    }
    let cancel = spirula_core::CancelToken::new();
    let storage = Level1QuantStorage::from_device_packed(layout, &canonical, &cancel).unwrap();
    let mut m = vec![0.0; count * 59];
    let mut v = vec![0.0; count * 59];
    storage
        .hydrate_adam_moments(&mut m, &mut v, &cancel)
        .unwrap();
    if age == 1 {
        assert!(v.iter().any(|x| *x > 0.0), "empty first update");
    }
    for (i, row) in adam.chunks_exact(ADAM).enumerate() {
        let start = 8 + age as usize * 118 * 4;
        for (j, word) in row[start..start + 118 * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            let stored = f32::from_le_bytes(*word);
            let decoded = if j < 59 {
                m[59 * i + j]
            } else {
                v[59 * i + j - 59]
            };
            assert!(decoded.is_finite() && (stored - decoded).abs() <= 2e-6 * (1.0 + stored.abs()));
        }
        for j in 0..45 {
            let at = i * ROW + 8 + 4 * (14 + j);
            let stored = f32::from_le_bytes(state[at..at + 4].try_into().unwrap());
            let decoded = storage.decode_sh_value_cell(i, j).unwrap();
            assert!(decoded.is_finite() && (stored - decoded).abs() <= 2e-6 * (1.0 + stored.abs()));
        }
    }
}

fn read_plan(dir: &Path, trace: &Value) -> spirula_train::TrainPlan {
    let encoded = bytes(&dir.join("rust-plan.json"));
    let plan = spirula_train::TrainPlan::from_json(std::str::from_utf8(&encoded).unwrap()).unwrap();
    assert_eq!(plan.to_json().unwrap().as_bytes(), encoded);
    assert_eq!(trace["plan_digest"], plan.digest);
    assert_eq!(trace["prepared_digest"], plan.dataset.dataset_id);
    let config = spirula_core::LoadedTrainConfig::parse(&plan.config)
        .unwrap()
        .config;
    assert!(config.use_fused_proj_bwd_optim && config.split_batch);
    assert_eq!(config.quantization_level, 1);
    assert_eq!(trace["requested_fused"], true);
    assert_eq!(trace["requested_split"], true);
    assert_eq!(trace["quantization_level"], 1);
    plan
}

fn verify_plan(cpu: &Path, reference: &Value, dir: &Path, live: &Value) {
    use spirula_gpu::{AdapterLimits, BackendKind, FeatureBits};
    let host = read_plan(cpu, reference);
    let device = read_plan(dir, live);
    assert_eq!(host.gpu.backend, "noop");
    assert_eq!(host.gpu.adapter_name, "host-test");
    let gpu = &device.gpu;
    assert_eq!(gpu.backend, BackendKind::Metal.as_str());
    assert_ne!(gpu.adapter_name, "host-test");
    let snapshot = spirula_train::GpuCapabilitySnapshot {
        adapter_name: gpu.adapter_name.clone(),
        backend: BackendKind::Metal,
        features: FeatureBits {
            subgroup: gpu.subgroup,
            shader_f16: gpu.shader_f16,
            timestamp_query: gpu.timestamp_query,
            float32_atomic_add: gpu.float32_atomic_add,
        },
        limits: AdapterLimits {
            max_buffer_size: gpu.max_buffer_size,
            max_storage_buffers_per_shader_stage: gpu.max_storage_buffers_per_shader_stage,
            max_compute_workgroup_storage_size: gpu.max_compute_workgroup_storage_size,
        },
    };
    assert_eq!(host.re_admit(snapshot).unwrap(), device);
    assert_eq!(live["effective_fused"], true);
    assert_eq!(live["effective_split"], false);
    assert_eq!(live["staged_gpu"], true);
    assert_eq!(live["queued_projection"], false);
}

fn verify_trace(side: &str, cpu: &Value, live: &Value) {
    assert_eq!(cpu["mode"], "check");
    assert_eq!(live["mode"], "capture");
    for (key, value) in cpu.as_object().unwrap() {
        // verify_plan recomputes the distinct live device plan from the CPU recipe.
        if key != "mode" && !(side == "rust" && key == "plan_digest") {
            assert_eq!(live.get(key), Some(value), "{side} {key}");
        }
    }
    let frame = &live["frame_contract_check"];
    for name in [
        "issued",
        "completed",
        "delivered",
        if side == "cpp" {
            "dequeued"
        } else {
            "committed"
        },
    ] {
        assert_eq!(
            live[name].as_u64().unwrap(),
            frame["frame_index"].as_u64().unwrap()
        );
    }
}

fn check_curve(rows: &[Value], order: &Value, cpp: Option<&[Value]>) {
    assert_eq!(rows.len(), 300);
    assert_eq!(order.as_array().unwrap().len(), 300);
    let mut seconds = 0.;
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row["step"], i + 1);
        assert_eq!(row["count"], 136029);
        assert_eq!(row["name"], order[i]);
        let hash = row["rgb"].as_str().unwrap();
        assert!(hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(number(&row["seconds"]) > seconds && row["rss"].as_u64().unwrap() > 0);
        seconds = number(&row["seconds"]);
        assert!(number(&row["loss"]) >= 0.);
        if let Some(reference) = cpp {
            assert_eq!(
                row["rgb"],
                reference[i]["rgb"],
                "different RGB at step {}",
                i + 1
            );
            assert_eq!(row["name"], reference[i]["name"]);
        }
    }
}

#[test]
fn require_300_distinct_commits_and_matched_frames() {
    let rows:Vec<Value>=(1..=300).map(|i|json!({"step":i,"count":136029,"name":format!("{i}.jpg"),"rgb":"a".repeat(64),"seconds":i,"rss":1,"loss":0.25})).collect();
    let order = json!(rows.iter().map(|r| &r["name"]).collect::<Vec<_>>());
    let check = |v: &[Value]| check_curve(v, &order, Some(&rows));
    check(&rows);
    assert!(std::panic::catch_unwind(|| check(&rows[..299])).is_err());
    for (key, bad) in [
        ("step", json!(219)),
        ("step", json!(301)),
        ("name", json!("1.jpg")),
        ("rgb", json!("b".repeat(64))),
        ("loss", Value::Null),
        ("count", json!(0)),
        ("seconds", json!(1)),
    ] {
        let mut copy = rows.clone();
        copy[219][key] = bad;
        assert!(std::panic::catch_unwind(|| check(&copy)).is_err());
    }
}

fn window(work: &Path, side: &str, live: &Value, lock: &mut Value, loss: &Value) {
    let load = |ext: &str| read(work, &format!("r7/{side}.{ext}"));
    let mut bind = |ext: &str| {
        let data = load(ext);
        lock[format!("r7/{side}.{ext}")] = json!(sha256_hex(&data));
        data
    };
    let parse = |data: Vec<u8>| {
        String::from_utf8(data)
            .unwrap()
            .lines()
            .map(|s| object(s.as_bytes()))
            .collect::<Vec<_>>()
    };
    let rows = parse(bind("curve"));
    let cpp = (side == "rust").then(|| parse(read(work, "r7/cpp.curve")));
    check_curve(&rows, &live["order300"], cpp.as_deref());
    assert!((number(&rows[0]["loss"]) - number(&loss["total"])).abs() < 1e-12);
    let initial = load("S0");
    let finite = |data: &[u8]| {
        data.chunks_exact(4)
            .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite())
    };
    for n in [1, 10, 50, 100, 200, 300] {
        let render = bind(&format!("render{n}"));
        assert_eq!(render.len(), 979 * 546 * 3 * 4);
        assert!(finite(&render));
        let rgb = if n == 1 {
            load("rgb")
        } else {
            bind(&format!("rgb{n}"))
        };
        assert_eq!(rgb.len(), 979 * 546 * 3);
        assert_eq!(rows[n - 1]["rgb"], sha256_hex(&rgb));
        if n != 1 {
            let state = bind(&format!("S{n}"));
            assert_eq!(state.len(), initial.len());
            for (a, b) in initial.chunks_exact(ROW).zip(state.chunks_exact(ROW)) {
                assert_eq!(&a[..8], &b[..8]);
                assert!(finite(&b[8..]));
            }
            if side == "cpp" {
                assert_eq!(
                    bind(&format!("sh{n}")).len(),
                    136029usize.div_ceil(256) * (256 * 46 * 2 + 8)
                );
            }
        }
    }
    let projection = bind("projection");
    if side == "cpp" {
        let ids = bind("indices");
        assert!(!ids.is_empty() && ids.len() % 4 == 0);
        let mut seen = vec![false; 136029];
        for id in ids.chunks_exact(4) {
            let i = u32::from_le_bytes(id.try_into().unwrap()) as usize;
            assert!(!std::mem::replace(&mut seen[i], true));
        }
        assert_eq!(projection.len(), ids.len() * 10);
        let grad = bind("screen_gradient");
        assert_eq!(grad.len(), projection.len());
        assert!(finite(&projection) && finite(&grad));
    } else {
        assert_eq!(projection.len(), 136029 * 17 * 4);
        for row in projection.chunks_exact(17 * 4) {
            assert!(raw::word(row, 15) <= 1);
            if raw::word(row, 15) == 1 {
                assert!(finite(&row[..40]));
            }
        }
    }
}

fn validate_step(
    work: &Path,
    side: &str,
    finish: bool,
    trusted: &mut Value,
    lock: &mut Value,
    count: usize,
) {
    let dir = work.join("attempt").join(side);
    let cpu = work.join("interface").join(side);
    let build = work.join("build");
    let file = |ext: &str| dir.join(format!("{side}.{ext}"));
    let name = |ext: &str| format!("r7/{side}.{ext}");
    let trace = format!("{side}-interface.json");
    let reference = object(&bytes(&cpu.join(&trace)));
    let live = object(&bytes(&dir.join(&trace)));
    verify_trace(side, &reference, &live);
    let frame = &reference["frame_contract_check"];
    let rgb = digest(&cpu.join(format!("{side}.rgb")));
    assert_eq!(digest(&file("rgb")), rgb);
    assert_eq!(frame["frame_rgb_sha256"], rgb);
    if side == "rust" {
        verify_plan(&cpu, &reference, &dir, &live);
        assert_eq!(
            bytes(&dir.join("rust-schedule.txt")),
            bytes(&cpu.join("rust-schedule.txt"))
        );
    }
    let source = fs::read_to_string(build.join(format!("{side}.source"))).unwrap();
    let (commit, tree) = source.trim_end().split_once(' ').unwrap();
    let producer = digest(&build.join(format!("capture-{side}")));
    trusted["producers"][side] = json!({"commit":commit,"production_sha256":producer});
    trusted["sampler"][format!("{side}_delivered")] = json!({"rgb_sha256":rgb});
    assert_eq!(trusted["sampler"]["issued"]["image_id"], frame["frame_id"]);
    let mut event = object(&bytes(&file("measurement")));
    assert_eq!(event["count"], count);
    let loss = event.as_object_mut().unwrap().remove("loss").unwrap();
    loss_check(&loss);
    if !cfg!(test) || count != 1 {
        window(work, side, &live, lock, &loss);
    }
    for field in [
        "means",
        "rotation",
        "scale",
        "opacity",
        "dc",
        "sh",
        "beta1_power",
        "beta2_power",
    ] {
        assert!(number(&event["rates"][field]) > 0.0);
    }
    for (key, expected) in [("beta1_power", 0.9), ("beta2_power", 0.999)] {
        assert!((number(&event["rates"][key]) - expected).abs() <= 2e-6);
    }
    let initial = digest(&cpu.join(format!("{side}.bin")));
    assert_eq!(digest(&file("S0")), initial);
    lock[name("bin")] = json!(initial);
    let changes = delta(
        &bytes(&file("S0")),
        &bytes(&file("S1")),
        &bytes(&file("optimizer")),
    );
    if finish {
        create(&file("delta"), &changes);
        create(&file("loss"), &serde_json::to_vec(&loss).unwrap());
    } else {
        assert_eq!(sha256_hex(&changes), digest(&file("delta")));
        assert_eq!(bytes(&file("loss")), serde_json::to_vec(&loss).unwrap());
    }
    event["source"] = json!(commit);
    event["tree"] = json!(tree);
    event["producer"] = json!(producer);
    event["build_sha256"] = json!(digest(&build.join("build.sha256")));
    let run = supervisor::read_run(work);
    let binding = &run["binding"];
    event["receipt_sha256"] = binding["cpu"].clone();
    for key in [
        "review",
        "entry_status",
        "resource_status",
        "release_artifact_summary",
    ] {
        let field = format!("{key}_sha256");
        if let Some(hash) = binding.get(key) {
            event[field] = hash.clone();
        } else {
            assert!(event.get(&field).is_none(), "unbound {field}");
        }
    }
    event["claim"] = supervisor::claim(work, side);
    if side == "rust" {
        let seal = raw_verify::verify(work, count);
        for (ext, hash) in seal["sha256"].as_object().unwrap() {
            lock[name(ext)] = hash.clone();
        }
        assert_eq!(
            event["raw_sha256"],
            sha256_hex(&serde_json::to_vec(&seal).unwrap())
        );
        lock[name(raw::MANIFEST)] = event["raw_sha256"].clone();
        event["plan_sha256"] = json!(digest(&dir.join("rust-plan.json")));
        event["plan_digest"] = live["plan_digest"].clone();
    }
    event["frame"] = frame.clone();
    event["trace_sha256"] = json!(digest(&dir.join(&trace)));
    event["measurement_sha256"] = json!(digest(&file("measurement")));
    for age in 0..=1 {
        let packed = bytes(&file(&format!("packed{age}")));
        verify_storage(
            &packed,
            age,
            &bytes(&file(&format!("S{age}"))),
            &bytes(&file("optimizer")),
        );
        event[format!("packed{age}_sha256")] = json!(sha256_hex(&packed));
    }
    for ext in ["S0", "S1", "optimizer", "delta", "loss"] {
        let hash = json!(digest(&file(ext)));
        lock[name(ext)] = hash.clone();
        event["artifacts"][ext] = hash;
    }
    if finish {
        create(&file("event"), &serde_json::to_vec(&event).unwrap());
    }
    assert_eq!(serde_json::to_vec(&event).unwrap(), bytes(&file("event")));
    lock[name("event")] = json!(digest(&file("event")));
}

fn validate(work: &Path, mode: &str, count: usize) {
    supervisor::read_run(work);
    let cpu = object(&bytes(&work.join("interface/rust/rust-interface.json")));
    let id = cpu["frame_contract_check"]["frame_id"].as_u64().unwrap();
    let mut trusted = json!({"sampler":{"issued":{"image_id":id}}});
    let mut lock = json!({});
    validate_step(
        work,
        "cpp",
        mode == "finish-cpp",
        &mut trusted,
        &mut lock,
        count,
    );
    if matches!(mode, "cpp" | "finish-cpp") {
        paired::validate_side(work, &trusted, &lock, count, "cpp");
    } else {
        supervisor::check_completion(work, "cpp");
        assert_eq!(lock, object(&bytes(&work.join("attempt/finish-cpp.json"))));
        validate_step(
            work,
            "rust",
            mode == "finish-rust",
            &mut trusted,
            &mut lock,
            count,
        );
        paired::validate(work, &trusted, &lock, count);
    }
    if mode.starts_with("finish-") {
        supervisor::publish(&work.join("attempt").join(format!("{mode}.json")), &lock);
    } else {
        let side = if mode == "cpp" { "cpp" } else { "rust" };
        assert_eq!(
            serde_json::to_vec_pretty(&lock).unwrap(),
            bytes(&work.join("attempt").join(format!("finish-{side}.json")))
        );
        if mode == "pair" {
            supervisor::check_completion(work, "rust");
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 3);
    if args[1] == "cpu-plan" {
        let dir = Path::new(&args[2]);
        let trace = object(&bytes(&dir.join("rust-interface.json")));
        assert_eq!(trace["mode"], "check");
        let plan = read_plan(dir, &trace);
        assert_eq!(plan.gpu.backend, "noop");
        assert_eq!(plan.gpu.adapter_name, "host-test");
        let points = Path::new(trace["dataset"].as_str().unwrap()).join("sparse/0/points3D.bin");
        let (digest, point) = raw::index(&points, &bytes(&dir.join("rust.bin")), 136029);
        println!(
            "R7 points3D {digest} source row {} point {point}",
            raw::focus(136029)
        );
        return;
    }
    assert!(matches!(
        args[1].as_str(),
        "finish-cpp"
            | "finish-rust"
            | "cpp"
            | "pair"
            | "supervise"
            | "admit-cpp"
            | "admit-rust"
            | "check-receipts"
    ));
    let work = Path::new(&args[2]);
    assert_eq!(
        work.join("build/step-validator"),
        std::env::current_exe().unwrap().canonicalize().unwrap()
    );
    // Issue #84 policy revision removes review signature replay. CPU, identity,
    // resource, frame, artifact and completion gates remain active.
    let build = Path::new(env!("R7_BUILD"));
    assert_eq!(work.join("build"), build);
    assert_eq!(
        fs::read_to_string(build.join("rust.source"))
            .unwrap()
            .trim(),
        env!("R7_SOURCE")
    );
    let map = object(&bytes(&work.join("interface/input-mapping.json")));
    match args[1].as_str() {
        "check-receipts" => {
            supervisor::check_receipts(work, &std::env::var("R7_CHECKED_CPU").unwrap())
        }
        "supervise" => supervisor::supervise(work, &map),
        "admit-cpp" => supervisor::admit(work, "cpp"),
        "admit-rust" => supervisor::admit(work, "rust"),
        mode => validate(work, mode, 136029),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::catch_unwind;

    // Only synthetic one-row inputs, in a temporary root with no trusted keys,
    // executable probes, external lock or publication directory.
    fn fixture() -> spirula_io::TempHarness {
        let fixture = spirula_io::TempHarness::new().unwrap();
        let root = &fixture.path().canonicalize().unwrap();
        fs::create_dir(root.join("build")).unwrap();
        create(&root.join("build/step-validator"), b"fixture validator");
        fs::create_dir_all(root.join("sparse/0")).unwrap();
        let mut points = vec![0u8; 8 + 51];
        points[..8].copy_from_slice(&1u64.to_le_bytes());
        points[8..16].copy_from_slice(&37u64.to_le_bytes());
        create(&root.join("sparse/0/points3D.bin"), &points);
        fs::create_dir(root.join("interface")).unwrap();
        create(&root.join("interface/input-mapping.json"), &serde_json::to_vec(&json!({"dataset_realpath":root,
            "truck":{"files":[{"relative":"sparse/0/points3D.bin","physical":root.join("sparse/0/points3D.bin"),"sha256":sha256_hex(&points)}]}})).unwrap());
        create(&root.join("build/build.sha256"), b"isolated build");
        create(&root.join("cpu.sha256"), b"isolated CPU");
        for (side, step, name, slot) in [("cpp", 0, "on_step", 1), ("rust", 1, "StepCommitted", 2)]
        {
            let cpu = root.join("interface").join(side);
            let dir = root.join("samples").join(side);
            fs::create_dir_all(&cpu).unwrap();
            fs::create_dir_all(&dir).unwrap();
            let rgb = [7, 23, 52];
            let file = |ext: &str| dir.join(format!("{side}.{ext}"));
            create(
                &root.join(format!("build/{side}.source")),
                if side == "rust" {
                    env!("R7_SOURCE").as_bytes()
                } else {
                    b"cpp-source cpp-tree"
                },
            );
            create(&root.join(format!("build/capture-{side}")), side.as_bytes());
            let mut trace = json!({"dataset":root,"mode":"check","issued":slot,"completed":slot,"delivered":slot,
                "frame_contract_check":{"frame_index":slot,"frame_id":7,"frame_name":"sample.jpg","frame_rgb_sha256":sha256_hex(&rgb)}});
            if side == "cpp" {
                trace["dequeued"] = json!(slot);
            } else {
                use spirula_train::{
                    DatasetSummary, GpuCapabilitySnapshot, resolve_train_plan_from_config,
                };
                let host = resolve_train_plan_from_config(
                    spirula_core::TrainConfig::default(),
                    DatasetSummary {
                        dataset_id: "tiny-colmap".into(),
                        train_images: 1,
                        eval_images: 0,
                        validation_images: 0,
                        point_count: 4,
                        max_width: 64,
                        max_height: 48,
                    },
                    Some(GpuCapabilitySnapshot::host_test()),
                )
                .unwrap();
                create(
                    &cpu.join("rust-plan.json"),
                    host.to_json().unwrap().as_bytes(),
                );
                trace["plan_digest"] = json!(host.digest);
                trace["prepared_digest"] = json!(host.dataset.dataset_id);
                trace["requested_fused"] = json!(true);
                trace["requested_split"] = json!(true);
                trace["quantization_level"] = json!(1);
                let mut capabilities = GpuCapabilitySnapshot::host_test();
                capabilities.backend = spirula_gpu::BackendKind::Metal;
                capabilities.adapter_name = "isolated synthetic plan".into();
                let device = host.re_admit(capabilities).unwrap();
                create(
                    &dir.join("rust-plan.json"),
                    device.to_json().unwrap().as_bytes(),
                );
                for d in [&cpu, &dir] {
                    create(&d.join("rust-schedule.txt"), b"synthetic order");
                }
            }
            let log = format!("{side}-interface.json");
            create(&cpu.join(&log), &serde_json::to_vec(&trace).unwrap());
            trace["mode"] = json!("capture");
            if side == "rust" {
                trace["committed"] = json!(slot);
                trace["plan_digest"] =
                    object(&bytes(&dir.join("rust-plan.json")))["digest"].clone();
                trace["effective_fused"] = json!(true);
                trace["effective_split"] = json!(false);
                trace["staged_gpu"] = json!(true);
                trace["queued_projection"] = json!(false);
            }
            create(&dir.join(&log), &serde_json::to_vec(&trace).unwrap());
            create(&cpu.join(format!("{side}.rgb")), &rgb);
            create(&file("rgb"), &rgb);
            let row = |x: f32| [37u64.to_le_bytes().to_vec(), x.to_le_bytes().repeat(59)].concat();
            create(&cpu.join(format!("{side}.bin")), &row(0.5));
            create(&file("S0"), &row(0.5));
            create(&file("S1"), &row(0.25));
            let mut adam = vec![0; ADAM];
            adam[..8].copy_from_slice(&37u64.to_le_bytes());
            let sqrt_v = 1e-15f32 * 30.0f32.exp_m1();
            for j in 0..3 {
                adam[480 + 4 * j..484 + 4 * j].copy_from_slice(&(sqrt_v + 1e-15f32).to_le_bytes());
                adam[716 + 4 * j..720 + 4 * j].copy_from_slice(&(sqrt_v * sqrt_v).to_le_bytes());
            }
            create(&file("optimizer"), &adam);
            for age in 0i32..=1 {
                let mut packed = vec![0; 60 + 104 + 256 * 46 * 4];
                packed[..4].copy_from_slice(&age.to_le_bytes());
                if age == 1 {
                    for (chunk, x) in packed[16..32].chunks_exact_mut(4).zip([1f32, 1., 30., 30.]) {
                        chunk.copy_from_slice(&x.to_le_bytes());
                    }
                }
                let end = packed.len();
                let sh = if age == 0 { 0.5f32 } else { 0.25f32 };
                packed[end - 8..].copy_from_slice(&sh.to_le_bytes().repeat(2));
                create(&file(&format!("packed{age}")), &packed);
            }
            let measured = json!({"event":name,"step":step,"commit_count":1,"iterations":30000,"count":1,"optimizer_age":1,
                "image_id":7,"rgb":sha256_hex(&rgb),"rates":{"means":0.001,"rotation":0.002,"scale":0.003,
                "opacity":0.01,"dc":0.01,"sh":0.001,"beta1_power":0.9,"beta2_power":0.999},
                "loss":{"rgb_l1":0.25,"ssim":0.75,"one_minus_ssim":0.25,"weighted_rgb":0.2,"weighted_ssim":0.05,"total":0.25}});
            create(
                &file("measurement"),
                &serde_json::to_vec(&measured).unwrap(),
            );
        }
        supervisor::tests::install_receipts(root);
        supervisor::tests::start_fixture(root);
        fixture
    }

    pub(crate) fn export_fixture(work: &Path) {
        use spirula_train::staged_observation::{Sample, emit};
        let mut pi = [0; 256];
        pi[8..12].copy_from_slice(&1u32.to_le_bytes());
        pi[128..188].copy_from_slice(&0.5f32.to_le_bytes().repeat(15));
        let mut pg = [0; 64];
        pg[..4].copy_from_slice(&2f32.to_le_bytes());
        pg[44..48].copy_from_slice(&(-1f32).to_le_bytes());
        let mut ci = [0; 228];
        ci[24..36].copy_from_slice(&0.5f32.to_le_bytes().repeat(3));
        let mut cg = [0; 216];
        cg[24..28].copy_from_slice(&3f32.to_le_bytes());
        let mut params = [0; 128];
        for (i, v) in [1u32, 1, 59, 45, 65544, 1, 1].into_iter().enumerate() {
            params[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut row = [0; raw::UPDATE];
        row[..236].copy_from_slice(&0.5f32.to_le_bytes().repeat(59));
        row[236..240].copy_from_slice(&5f32.to_le_bytes());
        row[276..280].copy_from_slice(&(-1f32).to_le_bytes());
        row[948..952].copy_from_slice(&1u32.to_le_bytes());
        let (_, hash) =
            raw_export::capture(work, &[37], || -> Result<(), Box<dyn std::error::Error>> {
                emit(Sample::Projection {
                    input: &pi,
                    output: &pg,
                })?;
                emit(Sample::ColorInput {
                    start: 0,
                    rows: 1,
                    coefficients: 45,
                    input: &ci,
                })?;
                emit(Sample::ColorOutput {
                    start: 0,
                    output: &cg,
                })?;
                emit(Sample::Update {
                    params: &params,
                    input: &row,
                })?;
                emit(Sample::Rendered(&3u32.to_le_bytes()))?;
                Ok(())
            })
            .unwrap();
        let path = work.join("attempt/rust/rust.measurement");
        let mut value = object(&bytes(&path));
        value["raw_sha256"] = json!(hash);
        fs::write(path, serde_json::to_vec(&value).unwrap()).unwrap();
    }

    #[test]
    fn raw_files_required_before_finish_and_after_exit() {
        for ext in raw::FILES.into_iter().chain([raw::MANIFEST]) {
            for late in [false, true] {
                let fixture = fixture();
                let work = fixture.path().canonicalize().unwrap();
                let file = work.join(format!("attempt/rust/rust.{ext}"));
                assert!(
                    catch_unwind(|| supervisor::tests::complete_with(&work, |_, finished| {
                        if late == finished {
                            fs::remove_file(&file).unwrap();
                        }
                    }))
                    .is_err()
                );
                assert!(!file.exists());
                assert_eq!(work.join("attempt/finish-rust.json").exists(), late);
                assert!(!work.join("attempt/complete-rust.json").exists());
            }
        }
    }

    #[test]
    fn raw_self_consistent_replacements_cannot_rebind_batch_or_row() {
        for field in [
            "source",
            "producer",
            "build",
            "mapping",
            "entry",
            "claim",
            "point_id",
            "row",
            "chunks",
            "index",
            raw::FOCUS,
            raw::ACTIVE,
            raw::PROJECTION,
            raw::COLOR,
            "projection-input",
            "color-input",
            "update-input",
            "rendered-words",
        ] {
            let fixture = fixture();
            let work = fixture.path().canonicalize().unwrap();
            let dir = work.join("attempt/rust");
            let path = dir.join("rust.raw.json");
            let result = catch_unwind(|| {
                supervisor::tests::complete_with(&work, |_, finished| {
                    if finished {
                        return;
                    }
                    let mut doc = object(&bytes(&path));
                    match field {
                        "source" | "producer" => {
                            doc["binding"]["run"]["binding"]["rust"][field] = json!("other")
                        }
                        "build" | "mapping" | "entry" => {
                            doc["binding"]["run"]["binding"][field] = json!("other")
                        }
                        "claim" => doc["binding"]["claim"]["pid"] = json!(1),
                        "point_id" | "row" => doc["binding"][field] = json!(99),
                        "chunks" => doc["layout"]["chunks_start_rows_k"][0][0] = json!(1),
                        "index" => {
                            let file = work.join("sparse/0/points3D.bin");
                            let mut data = bytes(&file);
                            data[8] ^= 1;
                            fs::write(&file, &data).unwrap();
                            doc["binding"]["points3D_sha256"] = json!(sha256_hex(&data));
                        }
                        ext => {
                            let file = dir.join(format!("rust.{ext}"));
                            let mut data = bytes(&file);
                            let at = match ext {
                                raw::COLOR => 27,
                                raw::PROJECTION => 3,
                                "projection-input" => 128 + 16,
                                "color-input" => 36,
                                "update-input" => 128 + 236 + 3,
                                raw::FOCUS => 8,
                                _ => 0,
                            };
                            data[at] ^= 1;
                            fs::write(&file, &data).unwrap();
                            doc["sha256"][ext] = json!(sha256_hex(&data));
                        }
                    }
                    fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
                    let measurement = dir.join("rust.measurement");
                    let mut value = object(&bytes(&measurement));
                    value["raw_sha256"] = json!(digest(&path));
                    fs::write(measurement, serde_json::to_vec(&value).unwrap()).unwrap();
                })
            });
            assert!(result.is_err() && path.is_file(), "{field}");
            assert!(!work.join("attempt/finish-rust.json").exists());
            assert!(!work.join("attempt/complete-rust.json").exists());
        }
    }

    #[test]
    fn raw_staged_export_bound_to_completion() {
        let fixture = fixture();
        let work = fixture.path().canonicalize().unwrap();
        supervisor::tests::complete_fixture(&work);
        validate(&work, "pair", 1);
        let complete = object(&bytes(&work.join("attempt/complete-rust.json")));
        for side in ["cpp", "rust"] {
            let event = object(&bytes(&work.join(format!("attempt/{side}/{side}.event"))));
            let bound = &complete["run"]["binding"];
            assert_eq!(event["receipt_sha256"], bound["cpu"]);
            for key in [
                "review",
                "entry_status",
                "resource_status",
                "release_artifact_summary",
            ] {
                assert!(bound[key].is_string());
                assert_eq!(event[format!("{key}_sha256")], bound[key]);
            }
        }
        for ext in raw::FILES.into_iter().chain([raw::MANIFEST]) {
            assert_eq!(
                complete["artifacts"][format!("r7/rust.{ext}")],
                digest(&work.join(format!("attempt/rust/rust.{ext}")))
            );
        }
        assert_eq!(
            bytes(&work.join("attempt/rust/rust.active-row-bitmap-original")),
            [1]
        );
    }
    #[test]
    fn legitimate_zero_means_keep_signed_delta() {
        let tmp = fixture();
        let root = tmp.path().canonicalize().unwrap();
        for side in ["cpp", "rust"] {
            let path = root.join(format!("attempt/{side}/{side}.S1"));
            let mut state = bytes(&path);
            state[8..20].fill(0);
            fs::write(path, state).unwrap();
        }
        supervisor::tests::complete_fixture(&root);
        validate(&root, "pair", 1);
        assert_eq!(
            bytes(&root.join("attempt/cpp/cpp.delta"))[8..20],
            (-0.5f32).to_le_bytes().repeat(3)
        );
    }
    #[test]
    fn strict_pair_and_mutations() {
        let fixture = fixture();
        let root = fixture.path().canonicalize().unwrap();
        supervisor::tests::complete_fixture(&root);
        validate(&root, "pair", 1);
        let dir = root.join("attempt/rust");
        let change = bytes(&dir.join("rust.delta"));
        assert_eq!(change[8..], (-0.25f32).to_le_bytes().repeat(59));
        for name in [
            "cpu.sha256",
            "build/capture-rust",
            "build/cpp.source",
            "build/build.sha256",
            "attempt/finish-cpp.json",
            "attempt/finish-rust.json",
            "attempt/complete-cpp.json",
            "attempt/complete-rust.json",
            "attempt/run.json",
            "attempt/cpp.claim",
            "attempt/rust.claim",
            "attempt/rust/rust-plan.json",
            "review.sha256",
            "entry.status",
            "entry-results.log",
            "resource.status",
            "release-artifact-summary.sha256",
            "build/release/spirula",
            "build/build/release/spirula",
            "attempt/rust/rust.rgb",
            "attempt/cpp/cpp-interface.json",
            "attempt/rust/rust.S0",
            "attempt/cpp/cpp.S1",
            "attempt/cpp/cpp.optimizer",
            "attempt/rust/rust.delta",
            "attempt/rust/rust.loss",
            "attempt/rust/rust.event",
            "attempt/rust/rust.packed1",
            "attempt/cpp/cpp.packed0",
            "attempt/rust/rust.measurement",
        ] {
            let path = root.join(name);
            let original = bytes(&path);
            let mut modified = original.clone();
            modified[0] ^= 1;
            fs::write(&path, modified).unwrap();
            assert!(
                catch_unwind(|| validate(&root, "pair", 1)).is_err(),
                "accepted {name}"
            );
            fs::write(path, original).unwrap();
        }
    }
    #[test]
    fn plan_and_actual_route_are_required_before_sealing() {
        let fixture = fixture();
        let root = fixture.path().canonicalize().unwrap();
        let cpu = root.join("interface/rust");
        let dir = root.join("attempt/rust");
        let host = object(&bytes(&cpu.join("rust-interface.json")));
        let trace = object(&bytes(&dir.join("rust-interface.json")));
        verify_plan(&cpu, &host, &dir, &trace);
        for key in [
            "queued_projection",
            "staged_gpu",
            "effective_fused",
            "effective_split",
            "requested_fused",
            "requested_split",
            "plan_digest",
            "prepared_digest",
            "quantization_level",
        ] {
            for value in [Value::Null, json!(!trace[key].as_bool().unwrap_or(false))] {
                let mut change = trace.clone();
                change[key] = value;
                assert!(
                    catch_unwind(|| verify_plan(&cpu, &host, &dir, &change)).is_err(),
                    "accepted {key}"
                );
            }
        }
        let mut changed = trace.clone();
        changed["plan_digest"] = host["plan_digest"].clone();
        fs::copy(cpu.join("rust-plan.json"), dir.join("rust-plan.json")).unwrap();
        assert!(catch_unwind(|| verify_plan(&cpu, &host, &dir, &changed)).is_err());
    }
    #[test]
    fn first_side_rejects_incomplete_measurements() {
        for key in [
            "rates",
            "loss",
            "event",
            "commit_count",
            "iterations",
            "image_id",
            "rgb",
            "optimizer_age",
            "step",
            "count",
        ] {
            let fixture = fixture();
            let root = fixture.path().canonicalize().unwrap();
            let path = root.join("attempt/cpp/cpp.measurement");
            let mut doc = object(&bytes(&path));
            doc.as_object_mut().unwrap().remove(key);
            fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
            assert!(
                catch_unwind(|| validate(&root, "finish-cpp", 1)).is_err(),
                "accepted missing {key}"
            );
            assert!(!root.join("attempt/finish-cpp.json").exists());
        }
    }
}
