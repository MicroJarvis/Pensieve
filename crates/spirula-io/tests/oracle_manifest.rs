use serde_json::{Value, json};
use spirula_io::hash::sha256_hex;
use spirula_io::oracle_manifest::{
    OracleBudget, OracleBundle, normalize_reference_config, reference_config_bytes,
};
use spirula_io::temp_harness::TempHarness;
use std::fs;
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    spirula_io::fixtures::default_fixture_root().join("oracle/seed-config-step-v1")
}
fn json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
}
struct Copy {
    temp: TempHarness,
    manifest: Value,
}
impl Copy {
    fn new() -> Self {
        let temp = TempHarness::new().unwrap();
        let root = fixture();
        let manifest = json(&root.join("manifest.json"));
        for file in manifest["files"].as_array().unwrap() {
            let relative = file["path"].as_str().unwrap();
            let path = temp.prepare_file(relative).unwrap();
            fs::copy(root.join(relative), path).unwrap();
        }
        Self { temp, manifest }
    }
    fn replace(&mut self, id: &str, bytes: &[u8]) {
        let f = self.manifest["files"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|f| f["id"] == id)
            .unwrap();
        fs::write(self.temp.path().join(f["path"].as_str().unwrap()), bytes).unwrap();
        f["bytes"] = json!(bytes.len());
        f["sha256"] = json!(sha256_hex(bytes));
    }
    fn load_file(&self, id: &str) -> Value {
        let f = self.manifest["files"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["id"] == id)
            .unwrap();
        json(&self.temp.path().join(f["path"].as_str().unwrap()))
    }
    fn open(&self) -> Result<OracleBundle, String> {
        write_json(&self.temp.path().join("manifest.json"), &self.manifest);
        OracleBundle::open(self.temp.path(), OracleBudget::default()).map_err(|e| e.to_string())
    }
    fn fails(&self, expected: &str) {
        let error = self.open().unwrap_err();
        assert!(error.contains(expected), "expected {expected:?}: {error}");
    }
}

#[test]
fn complete_profile_preserves_repeat_cap_preallocation_and_step_ordinals() {
    let bundle = OracleBundle::open(&fixture(), OracleBudget::default()).unwrap();
    assert_eq!(bundle.file_count(), 174);
    for (name, src, distinct, valid, cap) in [
        ("repeat-one-to-four", 1, 1, 4, 4),
        ("over-cap-shuffle", 7, 3, 3, 3),
        ("preallocated", 4, 4, 4, 16),
        ("mixed-sh4-eight-lobes-preallocated", 4, 4, 4, 8),
    ] {
        let seed = bundle.seeds().iter().find(|s| s.id == name).unwrap();
        assert_eq!(
            (
                seed.source_count,
                seed.distinct_count,
                seed.valid_count,
                seed.capacity
            ),
            (src, distinct, valid, cap)
        );
        for field in [
            "means",
            "quats_wxyz",
            "scales_log",
            "opacities_logit",
            "features_dc",
            "features_sh",
        ] {
            assert!(
                bundle
                    .read_tensor_f32(seed, field)
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite())
            );
        }
    }
    let mixed = bundle.seeds().last().unwrap();
    assert_eq!(
        bundle.tensor_layout(mixed, "features_sh").unwrap().shape,
        [8, 40, 3]
    );
    assert_eq!((mixed.sh_degree, mixed.sb_lobes), (4, 8));
    let mut duplicate_labels = 0;
    for (i, step) in bundle.steps().iter().enumerate() {
        assert_eq!(step.ordinal, i);
        assert_eq!(step.id, format!("step-{i:02}"));
        let record = bundle.step_record(step).unwrap();
        assert_eq!(record["name"], step.label);
        duplicate_labels += usize::from(step.label == "slr_exact_boundaries");
    }
    assert_eq!(duplicate_labels, 4);
    for (name, cap) in [
        ("default", 1_000_000),
        ("low", 200_000),
        ("medium", 1_000_000),
        ("high", 3_000_000),
        ("ultra", 10_000_000),
    ] {
        let config = bundle.quality(name).unwrap();
        assert_eq!(config.as_object().unwrap().len(), 251);
        assert_eq!(
            config["cap_max"], cap,
            "tiny overrides must not mutate named defaults"
        );
    }
}

#[test]
fn inventory_rejects_empty_duplicate_id_path_version_and_hash_syntax() {
    let cases: Vec<(&str, Value)> = vec![("empty", json!([])), ("duplicate", json!(null))];
    for (kind, value) in cases {
        let mut c = Copy::new();
        if kind == "empty" {
            c.manifest["files"] = value;
            c.fails("empty");
        } else {
            let entry = c.manifest["files"][0].clone();
            c.manifest["files"].as_array_mut().unwrap().push(entry);
            c.fails("duplicate");
        }
    }
    for (field, value, expected) in [
        ("path", json!("../escape"), "relative path"),
        ("path", json!("/tmp/escape"), "relative path"),
        ("path", json!("C:escape"), "relative path"),
        ("path", json!("raw/./seed.json"), "relative path"),
        ("sha256", json!("FF"), "SHA-256"),
        ("kind", json!("unrecognized"), "unsupported"),
    ] {
        let mut c = Copy::new();
        c.manifest["files"][0][field] = value;
        c.fails(expected);
    }
    let mut c = Copy::new();
    c.manifest["version"] = json!(2);
    c.fails("version");
    let mut c = Copy::new();
    c.manifest["reference_commit"] = json!("wrong");
    c.fails("reference_commit");
    let mut c = Copy::new();
    c.manifest["files"][1]["id"] = c.manifest["files"][0]["id"].clone();
    c.fails("duplicate oracle file id");
}

#[test]
fn metadata_budget_and_shape_admission_happen_before_payload_open() {
    let temp = TempHarness::new().unwrap();
    let original = json(&fixture().join("manifest.json"));
    let assert_before_open =
        |mut manifest: Value, edit: fn(&mut Value), budget: OracleBudget, expected: &str| {
            edit(&mut manifest);
            write_json(&temp.path().join("manifest.json"), &manifest);
            // There are deliberately no payloads at all.
            let error = OracleBundle::open(temp.path(), budget)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{error}");
        };
    assert_before_open(
        original.clone(),
        |m| m["files"][0]["bytes"] = json!(u64::MAX),
        OracleBudget::default(),
        "byte budget",
    );
    assert_before_open(
        original.clone(),
        |_| {},
        OracleBudget {
            total_bytes: 1,
            ..Default::default()
        },
        "byte budget",
    );
    assert_before_open(
        original.clone(),
        |_| {},
        OracleBudget {
            file_count: 1,
            ..Default::default()
        },
        "inventory",
    );
    assert_before_open(
        original.clone(),
        |m| {
            let f = m["files"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|f| f["kind"] == "tensor")
                .unwrap();
            f["tensor"]["shape"] = json!([u64::MAX, 4]);
        },
        OracleBudget::default(),
        "dimension",
    );
    assert_before_open(
        original.clone(),
        |m| {
            let f = m["files"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|f| f["kind"] == "tensor")
                .unwrap();
            f["tensor"]["stride_bytes"] = json!([4, 12]);
        },
        OracleBudget::default(),
        "stride",
    );
    assert_before_open(
        original.clone(),
        |_| {},
        OracleBudget {
            manifest_bytes: 10,
            ..Default::default()
        },
        "file size",
    );
    assert_before_open(
        original,
        |_| {},
        OracleBudget {
            total_bytes: u64::MAX,
            ..Default::default()
        },
        "hard cap",
    );
}

#[test]
fn required_files_qualities_steps_and_unique_order_are_enforced() {
    for group in ["qualities", "seeds", "steps"] {
        let mut c = Copy::new();
        c.manifest[group].as_array_mut().unwrap().pop();
        c.fails("missing");
    }
    let mut c = Copy::new();
    c.manifest["seeds"][1]["id"] = c.manifest["seeds"][0]["id"].clone();
    c.fails("seed id");
    let mut c = Copy::new();
    c.manifest["steps"].as_array_mut().unwrap().swap(0, 1);
    c.fails("step identity/order");
    let mut c = Copy::new();
    c.manifest["seeds"][0]["input"] = json!("missing-input");
    c.fails("reference");
    let mut c = Copy::new();
    c.manifest["steps"][26]["record"] = c.manifest["steps"][0]["record"].clone();
    c.fails("reused payload");
    let mut c = Copy::new();
    c.manifest["files"]
        .as_array_mut()
        .unwrap()
        .retain(|f| f["id"] != "step-26");
    c.fails("reference");
}

#[test]
fn tensor_layout_quaternion_counts_length_and_hash_refusals() {
    for (field, value) in [
        ("valid_count", json!(1)),
        ("source_count", json!(99)),
        ("capacity", json!(99)),
        ("distinct_count", json!(99)),
        ("quaternion_order", json!("XYZW")),
        ("sh_degree", json!(4)),
    ] {
        let mut c = Copy::new();
        c.manifest["seeds"][0][field] = value;
        assert!(c.open().is_err(), "accepted corrupt {field}");
    }
    for (field, value, expected) in [
        ("endian", json!("big"), "endian"),
        ("dtype", json!("f64"), "dtype"),
        ("order", json!("F"), "order"),
        ("units", json!("pixels"), "units"),
        ("shape", json!([4, 1]), "stride"),
    ] {
        // Find the first tensor, independently of inventory order.
        let mut c = Copy::new();
        let f = c.manifest["files"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|f| f["kind"] == "tensor")
            .unwrap();
        f["tensor"][field] = value;
        c.fails(expected);
    }
    let mut c = Copy::new();
    let f = c.manifest["files"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|f| f["kind"] == "tensor")
        .unwrap();
    f["bytes"] = json!(47);
    c.fails("byte length");
    let c = Copy::new();
    fs::write(
        c.temp.path().join("seed/distinct-four/means.bin"),
        [0u8; 48],
    )
    .unwrap();
    c.fails("hash mismatch");
    let c = Copy::new();
    fs::write(
        c.temp.path().join("seed/distinct-four/means.bin"),
        [0u8; 47],
    )
    .unwrap();
    c.fails("length/hash");
}

#[test]
fn self_consistently_rehashed_nonfinite_tensor_still_fails() {
    let mut c = Copy::new();
    let mut raw = c.load_file("seed-origin");
    raw["cases"][0]["tensors_f32_bits"]["means"][0] = json!(f32::NAN.to_bits());
    c.replace("seed-origin", &serde_json::to_vec(&raw).unwrap());
    let mut bytes = fs::read(c.temp.path().join("seed/distinct-four/means.bin")).unwrap();
    bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    c.replace("distinct-four-means", &bytes);
    c.fails("nonfinite tensor");
}

#[test]
fn typed_infinity_is_field_scoped_lossless_and_not_a_text_replacement() {
    let raw = br#"{"outlier_threshold":Infinity,"max_world_size":Infinity,"label":"Infinity -Infinity NaN","background_color":[0,0,0]}"#;
    let normalized = normalize_reference_config(raw).unwrap();
    assert_eq!(normalized["label"], "Infinity -Infinity NaN");
    assert_eq!(
        normalized["max_world_size"],
        json!({"$float":"positive-infinity"})
    );
    assert_eq!(
        normalize_reference_config(&reference_config_bytes(&normalized).unwrap()).unwrap(),
        normalized
    );
    for raw in [
        r#"{"outlier_threshold":-Infinity}"#,
        r#"{"outlier_threshold":NaN}"#,
        r#"{"cap_max":Infinity}"#,
        r#"{"nested":{"max_world_size":Infinity}}"#,
        r#"{"max_world_size":"Infinity"}"#,
        r#"{"max_world_size":inf}"#,
        r#"{"max_world_size":{"$float":"positive-infinity"}}"#,
        r#"{"label":"first","label":"second"}"#,
    ] {
        assert!(
            normalize_reference_config(raw.as_bytes()).is_err(),
            "accepted {raw}"
        );
    }
    let strings = normalize_reference_config(br#"{"label":"Infinity","other":"NaN"}"#).unwrap();
    assert_eq!(strings["label"], "Infinity");
    assert!(reference_config_bytes(&json!({"cap_max":{"$float":"positive-infinity"}})).is_err());
    assert!(
        reference_config_bytes(&json!({"max_world_size":{"$float":"negative-infinity"}})).is_err()
    );
}

#[test]
fn standard_manifest_rejects_duplicate_keys_nonfinite_tokens_and_deep_nesting() {
    let c = Copy::new();
    let valid = serde_json::to_string(&c.manifest).unwrap();
    for (text, expected) in [
        (
            valid.replacen('{', "{\"version\":1,", 1),
            "duplicate JSON key",
        ),
        (
            valid.replacen("\"version\":1", "\"version\":NaN", 1),
            "nonfinite",
        ),
        (
            valid.replacen("\"version\":1", "\"version\":Infinity", 1),
            "nonfinite",
        ),
        (
            format!("{}0{}", "[".repeat(33), "]".repeat(33)),
            "nesting budget",
        ),
    ] {
        fs::write(c.temp.path().join("manifest.json"), text).unwrap();
        let error = OracleBundle::open(c.temp.path(), OracleBudget::default())
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{error}");
    }
}

#[cfg(unix)]
#[test]
fn symlink_payload_and_parent_are_refused() {
    use std::os::unix::fs::symlink;
    for parent in [false, true] {
        let c = Copy::new();
        let relative = if parent { "quality" } else { "raw/seed.json" };
        let original = c.temp.path().join(relative);
        let moved = c.temp.path().join(if parent {
            "quality-owned"
        } else {
            "seed-owned.json"
        });
        fs::rename(&original, &moved).unwrap();
        symlink(&moved, &original).unwrap();
        c.fails("symlink component");
    }
}

#[test]
fn tensor_is_rechecked_after_admission() {
    let c = Copy::new();
    let bundle = c.open().unwrap();
    fs::write(
        c.temp.path().join("seed/distinct-four/means.bin"),
        [0u8; 48],
    )
    .unwrap();
    assert!(
        bundle
            .read_tensor_f32(&bundle.seeds()[0], "means")
            .unwrap_err()
            .to_string()
            .contains("hash mismatch")
    );
}
