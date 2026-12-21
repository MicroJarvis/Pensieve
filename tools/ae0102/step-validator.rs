//! Runtime identities come from the reviewed dual build, never the historical
//! decoder fixture. No device dependencies or publication writes.
use serde_json::{Value, json};
use spirula_io::sha256_hex;
use std::{fs, io::Write, path::Path};
mod paired;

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

fn verify_trace(side: &str, cpu: &Value, live: &Value) {
    assert_eq!(cpu["mode"], "check");
    assert_eq!(live["mode"], "capture");
    for (key, value) in cpu.as_object().unwrap() {
        // CPU and physical device have distinct plan capabilities.
        if !matches!(key.as_str(), "mode" | "plan_digest") {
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
    event["receipt_sha256"] = json!(digest(&work.join("cpu.sha256")));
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
        create(
            &work.join("attempt").join(format!("{mode}.json")),
            &serde_json::to_vec_pretty(&lock).unwrap(),
        );
    } else {
        let side = if mode == "cpp" { "cpp" } else { "rust" };
        assert_eq!(
            lock,
            object(&bytes(
                &work.join("attempt").join(format!("finish-{side}.json"))
            ))
        );
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 3);
    assert!(matches!(
        args[1].as_str(),
        "finish-cpp" | "finish-rust" | "cpp" | "pair"
    ));
    let work = Path::new(&args[2]);
    assert_eq!(
        work.join("build/step-validator"),
        std::env::current_exe().unwrap().canonicalize().unwrap()
    );
    // A direct validator call must also replay the signed inputs. This check
    // only reads the approval and cannot claim an attempt or dispatch work.
    let build = Path::new(env!("R7_BUILD"));
    assert_eq!(work.join("build"), build);
    let gate = Path::new(env!("R7_REPO")).join("tools/ae0102/first-step.sh");
    assert_eq!(digest(&gate), env!("R7_GATE_SHA"));
    let map = object(&bytes(&work.join("interface/input-mapping.json")));
    let approved = std::process::Command::new("/bin/bash")
        .env_clear()
        .env("PATH", "/usr/bin:/bin:/opt/homebrew/bin")
        .env("HOME", "/Users/tfjiang")
        .env("LC_ALL", "C")
        .arg(gate)
        .args([env!("R7_REPO"), env!("R7_BUILD"), "--review", "cpp"])
        .arg(build.join("capture-cpp"))
        .arg(map["probe_inputs"]["cpp"][0].as_str().unwrap())
        .arg(map["dataset_realpath"].as_str().unwrap())
        .arg(work.join("attempt/cpp"))
        .status()
        .unwrap();
    assert!(approved.success(), "missing signed R7 review");
    validate(work, &args[1], 136029);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::catch_unwind;

    // Only synthetic one-row inputs, in a temporary root with no trusted keys,
    // executable probes, external lock or publication directory.
    fn fixture() -> spirula_io::TempHarness {
        let fixture = spirula_io::TempHarness::new().unwrap();
        let root = fixture.path();
        fs::create_dir(root.join("build")).unwrap();
        create(&root.join("build/build.sha256"), b"isolated build");
        create(&root.join("cpu.sha256"), b"isolated CPU");
        for (side, step, name, slot) in [("cpp", 0, "on_step", 1), ("rust", 1, "StepCommitted", 2)]
        {
            let cpu = root.join("interface").join(side);
            let dir = root.join("attempt").join(side);
            fs::create_dir_all(&cpu).unwrap();
            fs::create_dir_all(&dir).unwrap();
            let rgb = [7, 23, 52];
            let file = |ext: &str| dir.join(format!("{side}.{ext}"));
            create(
                &root.join(format!("build/{side}.source")),
                format!("{side}-source {side}-tree").as_bytes(),
            );
            create(&root.join(format!("build/capture-{side}")), side.as_bytes());
            let mut trace = json!({"mode":"check","issued":slot,"completed":slot,"delivered":slot,
                "frame_contract_check":{"frame_index":slot,"frame_id":7,"frame_name":"sample.jpg","frame_rgb_sha256":sha256_hex(&rgb)}});
            if side == "cpp" {
                trace["dequeued"] = json!(slot);
            } else {
                for d in [&cpu, &dir] {
                    create(&d.join("rust-schedule.txt"), b"synthetic order");
                }
            }
            let log = format!("{side}-interface.json");
            create(&cpu.join(&log), &serde_json::to_vec(&trace).unwrap());
            trace["mode"] = json!("capture");
            if side == "rust" {
                trace["committed"] = json!(slot);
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
        fixture
    }
    #[test]
    fn strict_pair_and_mutations() {
        let fixture = fixture();
        let root = fixture.path().canonicalize().unwrap();
        for mode in ["finish-cpp", "cpp", "finish-rust", "pair"] {
            validate(&root, mode, 1);
        }
        let dir = root.join("attempt/rust");
        let change = bytes(&dir.join("rust.delta"));
        assert_eq!(change[8..], (-0.25f32).to_le_bytes().repeat(59));
        for name in [
            "cpu.sha256",
            "build/capture-rust",
            "build/cpp.source",
            "build/build.sha256",
            "attempt/finish-cpp.json",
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
