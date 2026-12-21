//! Recompute the frozen Truck host observations. All inputs are read-only.
use nalgebra::{Matrix3x4, Vector3};
use serde_json::{Value, json};
use spirula_io::hash::sha256_hex;
use std::{collections::BTreeSet, fs, path::Path};

const PLAN: &str = include_str!("r5-plan.json");
const ROW: usize = 8 + 59 * 4;

fn scalar(bytes: &[u8], offset: usize) -> f64 {
    f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()).into()
}

fn compare(plan: &Value, domain: &str, a: f64, b: f64, label: &str) -> f64 {
    let [atol, rtol] = numbers(&plan["limits"][domain]);
    let error = (a - b).abs();
    let limit = atol + rtol * a.abs();
    assert!(
        a.is_finite() && b.is_finite() && error <= limit,
        "{label} {domain} cpp={a} rust={b} abs={error} limit={limit}"
    );
    error
}

fn numbers<const N: usize>(v: &Value) -> [f64; N] {
    assert_eq!(v.as_array().unwrap().len(), N);
    std::array::from_fn(|i| v[i].as_f64().unwrap())
}

fn model(plan: &Value, cpp: &[u8], rust: &[u8]) -> Value {
    assert_eq!(cpp.len(), 136029 * ROW);
    assert_eq!(rust.len(), cpp.len());
    let (cpp, _) = cpp.as_chunks::<ROW>();
    let (rust, _) = rust.as_chunks::<ROW>();
    let mut ids = BTreeSet::new();
    let mut order = Vec::new();
    for (a, b) in cpp.iter().zip(rust) {
        let id = u64::from_le_bytes(a[..8].try_into().unwrap());
        assert!(ids.insert(id), "duplicate ID {id}");
        assert_eq!(&a[..8], &b[..8], "ID {id}");
        order.extend_from_slice(&a[..8]);
    }
    let mut fields = json!({});
    let mut offset = 8;
    for (name, width, domain) in [
        ("means", 3, "scene_units"),
        ("quats_wxyz", 4, "unit_rotation_f32"),
        ("scales_log", 3, "log_scale_logit_dc_sh"),
        ("opacities_logit", 1, "log_scale_logit_dc_sh"),
        ("features_dc", 3, "log_scale_logit_dc_sh"),
        ("features_sh", 45, "log_scale_logit_dc_sh"),
    ] {
        let [atol, rtol] = numbers(&plan["limits"][domain]);
        let mut maximum = 0.0_f64;
        let mut hashes = Vec::new();
        for side in [cpp, rust] {
            let mut bytes = Vec::with_capacity(ids.len() * width * 4);
            let mut low = f64::INFINITY;
            let mut high = f64::NEG_INFINITY;
            for row in side {
                bytes.extend_from_slice(&row[offset..offset + width * 4]);
                for j in 0..width {
                    let value = scalar(row, offset + 4 * j);
                    assert!(value.is_finite(), "nonfinite {name}");
                    low = low.min(value);
                    high = high.max(value);
                }
            }
            hashes.push(json!({"sha256":sha256_hex(&bytes),"min":low,"max":high}));
        }
        for (a, b) in cpp.iter().zip(rust) {
            let id = u64::from_le_bytes(a[..8].try_into().unwrap());
            for j in 0..width {
                let x = scalar(a, offset + 4 * j);
                let y = scalar(b, offset + 4 * j);
                let error = (x - y).abs();
                let limit = atol + rtol * x.abs();
                assert!(
                    error <= limit && (name != "features_sh" || (x == 0.0 && y == 0.0)),
                    "ID {id} {name}[{j}] cpp={x} rust={y} abs={error} limit={limit}"
                );
                maximum = maximum.max(error);
            }
        }
        fields[name] = json!({"width":width,"cpp":hashes[0],"rust":hashes[1],"max_abs":maximum});
        offset += 4 * width;
    }
    assert_eq!(offset, ROW);
    json!({"count":ids.len(),"id_order_sha256":sha256_hex(&order),"fields":fields})
}

fn project(pose: &Matrix3x4<f64>, k: [f64; 4], world: Vector3<f64>) -> ([f64; 3], bool) {
    let local = pose.fixed_columns::<3>(0).transpose() * (world - pose.column(3));
    let z = -local.z;
    let u = k[0] * local.x / z + k[2];
    let v = k[3] - k[1] * local.y / z;
    (
        [u, v, z],
        z > 0.0 && (0.0..979.0).contains(&u) && (0.0..546.0).contains(&v),
    )
}

fn project_frame(plan: &Value, cpp: &Value, rust: &Value, name: &str) -> Vec<Value> {
    let mut samples = Vec::new();
    for f in [cpp, rust] {
        assert_eq!(f["name"], name);
        assert_eq!(f["size"], json!([979, 546]));
    }
    let [a, b] = [cpp, rust].map(|f| Matrix3x4::from_row_slice(&numbers::<12>(&f["c2w"])));
    let [k, l] = [cpp, rust].map(|f| numbers::<4>(&f["K"]));
    for j in 0..4 {
        compare(plan, "intrinsic_pixels", k[j], l[j], name);
        for r in 0..3 {
            let domain = if j == 3 {
                "scene_units"
            } else {
                "unit_rotation_f32"
            };
            compare(plan, domain, a[(r, j)], b[(r, j)], name);
        }
    }
    for (slot, target) in plan["samples_uvz"].as_array().unwrap().iter().enumerate() {
        let [u, v, z] = numbers(target);
        let ray = Vector3::new((u - k[2]) * z / k[0], (k[3] - v) * z / k[1], -z);
        let world = a.fixed_columns::<3>(0) * ray + a.column(3);
        let (left, visible) = project(&a, k, world);
        let (right, other) = project(&b, l, world);
        assert_eq!(visible, slot < 5, "{name} {slot} reference visibility");
        assert_eq!(visible, other, "{name} {slot} visibility");
        let errors: [f64; 3] = std::array::from_fn(|j| {
            let domain = if j == 2 {
                "depth_scene_units"
            } else {
                "projected_pixels"
            };
            let label = format!("{name} {slot}[{j}]");
            compare(plan, domain, target[j].as_f64().unwrap(), left[j], &label);
            compare(plan, domain, left[j], right[j], &label)
        });
        samples.push(json!({
            "frame": name, "sample": slot, "world": world.as_slice(),
            "cpp_uvz": left, "rust_uvz": right, "abs": errors,
            "cpp_visible": visible, "rust_visible": other
        }));
    }
    assert_eq!(samples.len(), 10);
    samples
}

// The archived Debug output is pinned to the reviewed Rust source. libc++
// streams the previous 312 words oldest first, Rust twists a full block eagerly.
fn verify_rng(root: &Path, cpp: &Value, rust: &Value) -> String {
    let debug = fs::read_to_string(root.join("rust-schedule.txt")).unwrap();
    let array = |key: &str| -> Vec<u64> {
        let values = debug.split_once(key).unwrap().1.split_once(']').unwrap().0;
        serde_json::from_str(&format!("{values}]")).unwrap()
    };
    let grouped = array("grouped: ");
    assert_eq!(grouped.len(), 219);
    for (i, index) in grouped.iter().enumerate() {
        let slot = cpp["grouped"][i].as_u64().unwrap() as usize;
        assert_eq!(rust["frames"][slot]["index"], *index);
    }
    let words = array("words: ");
    let mut lazy: Vec<u64> = cpp["mt64"]
        .as_str()
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let cursor: usize = debug
        .split_once("cursor: ")
        .unwrap()
        .1
        .split_once(',')
        .unwrap()
        .0
        .parse()
        .unwrap();
    assert_eq!(cursor, rust["draws"].as_u64().unwrap() as usize % 312);
    assert_eq!(lazy.len(), 312);
    // Advance just the untwisted suffix to compare all words at the same cursor.
    for i in 0..312 - cursor {
        let joined = (lazy[i] & 0xffff_ffff_8000_0000) | (lazy[i + 1] & 0x7fff_ffff);
        lazy[i] = lazy[(i + 156) % 312]
            ^ (joined >> 1)
            ^ if joined & 1 == 1 {
                0xb502_6f5a_a966_19e9
            } else {
                0
            };
    }
    lazy.rotate_right(cursor);
    assert_eq!(lazy, words, "post-shuffle MT19937-64 state");
    sha256_hex(
        &words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn schedule(root: &Path, plan: &Value, natural: bool) -> (Value, Vec<Value>) {
    let [cpp, rust] = ["cpp", "rust"].map(|side| {
        let bytes = fs::read(root.join(format!("{side}-sampler.json"))).unwrap();
        let captured: Value = serde_json::from_slice(&bytes).unwrap();
        if natural {
            assert!(captured.get("requested_seed").unwrap().is_null());
            assert_eq!(captured["issued"], captured["order"][0]);
            assert_eq!(captured["completed"], captured["delivered"]);
        }
        assert_eq!(captured["seed"], 42);
        for field in ["frames", "order"] {
            assert_eq!(captured[field].as_array().unwrap().len(), 219);
        }
        captured
    });
    let mut unique = BTreeSet::new();
    for i in 0..219 {
        let global = i + i / 7 + 1;
        let name = format!("{:06}.jpg", global + 1);
        assert_eq!(cpp["frames"][i]["name"], name);
        assert_eq!(rust["frames"][i]["name"], name);
        assert_eq!(cpp["frames"][i]["index"], i);
        assert_eq!(rust["frames"][i]["index"], global);
        assert_eq!(rust["frames"][i]["image_id"], global + 1);
        let slot = cpp["order"][i].as_u64().unwrap() as usize;
        assert!(slot < 219 && unique.insert(slot));
        assert_eq!(rust["frames"][slot]["index"], rust["order"][i], "issue {i}");
    }
    let mt = verify_rng(root, &cpp, &rust);
    let first = cpp["order"][0].as_u64().unwrap() as usize;
    let delivery = if natural { "delivered" } else { "consumed" };
    let delivered = cpp[delivery].as_u64().unwrap() as usize;
    assert_eq!(rust[delivery], rust["order"][0]);
    if natural {
        assert_eq!(cpp["workers"], 1);
        assert_eq!(cpp["prefetch"], 4);
        assert_eq!(cpp["draws"], rust["draws"]);
        assert_eq!(cpp["cursor"], rust["draws"].as_u64().unwrap() % 312);
    }
    assert_eq!(rust["image_id"], rust["frames"][first]["image_id"]);
    let mut samples = Vec::new();
    let mut mapping = json!({});
    for (label, slot) in [
        ("issued", first),
        ("cpp_delivered", delivered),
        ("rust_delivered", first),
    ] {
        let a = &cpp["frames"][slot];
        let b = &rust["frames"][slot];
        let name = a["name"].as_str().unwrap();
        let jpeg = fs::read(root.join(name)).unwrap();
        mapping[label] = json!({
            "slot": slot, "index": b["index"], "image_id": b["image_id"],
            "name": name, "jpeg_sha256": sha256_hex(&jpeg)
        });
        if label != "rust_delivered" && (!natural || label == "issued") {
            samples.extend(project_frame(plan, a, b, name));
            mapping[label]["cpp_camera"] = a.clone();
            mapping[label]["rust_camera"] = b.clone();
        }
    }
    for side in ["cpp", "rust"] {
        let rgb = fs::read(root.join(format!("{side}.rgb"))).unwrap();
        assert_eq!(rgb.len(), 979 * 546 * 3);
        mapping[format!("{side}_delivered")]["rgb_sha256"] = json!(sha256_hex(&rgb));
    }
    let position = cpp["order"]
        .as_array()
        .unwrap()
        .iter()
        .position(|v| v == delivered)
        .unwrap();
    mapping["cpp_delivery_issue_offset"] = json!(position);
    mapping["same_delivery"] = json!(first == delivered);
    mapping["seed"] = json!(42);
    mapping["mt64_sha256"] = json!(mt);
    mapping["draws"] = rust["draws"].clone();
    mapping["ordered_frames"] = json!(unique.len());
    (mapping, samples)
}

pub fn recompute(root: &Path) -> Value {
    recompute_for(root, None)
}

pub fn recompute_for(root: &Path, producers: Option<&Value>) -> Value {
    let mut plan: Value = serde_json::from_str(PLAN).unwrap();
    if let Some(ids) = producers {
        for side in ["cpp", "rust"] {
            plan[side] = ids[side]["commit"].clone();
        }
    }
    let mut observations = json!({});
    let [cpp, rust] = ["cpp", "rust"].map(|side| {
        let meta = fs::read(root.join(format!("{side}.json"))).unwrap();
        let raw = fs::read(root.join(format!("{side}.bin"))).unwrap();
        let camera: Value = serde_json::from_slice(&meta).unwrap();
        assert_eq!(camera["count"], 136029);
        assert_eq!(camera["capacity"], 1000000);
        observations[side] = json!({
            "commit": plan[side], "raw_sha256": sha256_hex(&raw),
            "metadata_sha256": sha256_hex(&meta), "metadata": camera
        });
        raw
    });
    let a = &observations["cpp"]["metadata"];
    let b = &observations["rust"]["metadata"];
    assert_eq!(a["center_mode"], b["center_mode"]);
    compare(
        &plan,
        "scene_units",
        a["scale"].as_f64().unwrap(),
        b["scale"].as_f64().unwrap(),
        "scale",
    );
    for (field, n, domain) in [
        ("center", 3, "center_raw_f64"),
        ("raw_to_file", 16, "center_raw_f64"),
        ("rotation", 9, "unit_rotation_f32"),
        ("train_to_normalized", 16, "scene_units"),
    ] {
        for side in [a, b] {
            assert_eq!(side[field].as_array().unwrap().len(), n);
        }
        for i in 0..n {
            compare(
                &plan,
                domain,
                a[field][i].as_f64().unwrap(),
                b[field][i].as_f64().unwrap(),
                field,
            );
        }
    }
    let initial = model(&plan, &cpp, &rust);
    let mut samples = Vec::new();
    for side in [a, b] {
        assert_eq!(side["frames"].as_array().unwrap().len(), 2);
        assert_ne!(side["frames"][0]["c2w"], side["frames"][1]["c2w"]);
    }
    for i in 0..2 {
        samples.extend(project_frame(
            &plan,
            &a["frames"][i],
            &b["frames"][i],
            plan["filenames"][i].as_str().unwrap(),
        ));
    }
    let (sampler, extra) = schedule(root, &plan, producers.is_some());
    samples.extend(extra);
    let mut result = json!({
        "sampler": sampler,
        "plan_sha256": sha256_hex(PLAN.as_bytes()),
        "inventory": plan["inventory"], "observations": observations,
        "initial_model": initial, "camera_projection": samples
    });
    if producers.is_some() {
        result["default_plan_sha256"] = json!(sha256_hex(include_bytes!("r7-plan.json")));
    } else {
        result["controlled_sha256"] = json!(sha256_hex(include_bytes!("r5-controlled.json")));
    }
    result
}

#[cfg(not(test))]
fn main() {
    let root = std::env::args_os().nth(1).unwrap();
    println!("{}", recompute(Path::new(&root)));
}
