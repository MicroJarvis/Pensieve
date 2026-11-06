use serde_json::{Value, json};
use spirula_io::TempHarness;
use spirula_io::hash::sha256_hex;
use spirula_io::oracle_manifest::production::{
    ProductionBudget, ProductionBundle, ProductionRecord,
};
use spirula_io::oracle_manifest::{normalize_reference_config, reference_config_bytes};
use std::fs;
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    spirula_io::fixtures::default_fixture_root().join("oracle/production-stage-v1")
}
fn load(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
struct Copy {
    temp: TempHarness,
    manifest: Value,
}
impl Copy {
    fn new() -> Self {
        let temp = TempHarness::new().unwrap();
        let root = fixture();
        let manifest = load(&root.join("manifest.json"));
        for file in manifest["files"].as_array().unwrap() {
            let rel = file["path"].as_str().unwrap();
            fs::copy(root.join(rel), temp.prepare_file(rel).unwrap()).unwrap();
        }
        Self { temp, manifest }
    }
    fn replace(&mut self, path: &str, bytes: &[u8]) {
        fs::write(self.temp.path().join(path), bytes).unwrap();
        let file = self.manifest["files"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|f| f["path"] == path)
            .unwrap();
        file["bytes"] = json!(bytes.len());
        file["sha256"] = json!(sha256_hex(bytes));
    }
    fn replace_json(&mut self, path: &str, change: impl FnOnce(&mut Value)) {
        let mut v = load(&self.temp.path().join(path));
        change(&mut v);
        self.replace(path, &serde_json::to_vec(&v).unwrap());
    }
    fn change_segment(&mut self, ordinal: usize, lane: [u8; 4]) {
        let t = &mut self.manifest["runs"][0]["records"][ordinal]["tensors"][0];
        let offset = t["offset"].as_u64().unwrap() as usize;
        let len = t["bytes"].as_u64().unwrap() as usize;
        let mut blob = fs::read(self.temp.path().join("tensors.bin")).unwrap();
        blob[offset..offset + 4].copy_from_slice(&lane);
        t["sha256"] = json!(sha256_hex(&blob[offset..offset + len]));
        self.replace("tensors.bin", &blob);
    }
    fn open(&self) -> Result<ProductionBundle, String> {
        fs::write(
            self.temp.path().join("manifest.json"),
            serde_json::to_vec(&self.manifest).unwrap(),
        )
        .unwrap();
        ProductionBundle::open(self.temp.path(), ProductionBudget::default())
            .map_err(|e| e.to_string())
    }
    fn rejects(&self, expected: &str) {
        let error = self.open().unwrap_err();
        assert!(error.contains(expected), "expected {expected:?}: {error}");
    }
}
fn values(bundle: &ProductionBundle, record: &ProductionRecord, name: &str) -> Vec<f32> {
    let t = record.tensors.iter().find(|t| t.name() == name).unwrap();
    bundle.read_f32(t).unwrap()
}

#[test]
fn production_bytes_have_real_forward_backward_updates_and_two_growths() {
    let bundle = ProductionBundle::open(&fixture(), ProductionBudget::default()).unwrap();
    assert_eq!(bundle.runs().len(), 3);
    for run in bundle.runs() {
        assert_eq!(run.records.len(), 32);
        assert_eq!(run.checkpoint.len(), 26);
        assert_eq!(
            run.records.iter().map(|r| r.tensors.len()).sum::<usize>(),
            388
        );
        let committed = run
            .records
            .iter()
            .filter(|r| r.stage == "committed")
            .collect::<Vec<_>>();
        assert_eq!(
            committed.iter().map(|r| r.valid_count).collect::<Vec<_>>(),
            [4, 4, 5, 5, 6, 6]
        );
        assert!(run.records.iter().all(|r| r.capacity == 16));
        for name in ["render_rgb", "gt_rgb", "render_Ts"] {
            assert!(
                values(&bundle, &run.records[1], name)
                    .iter()
                    .any(|v| *v != 0.0)
            );
        }
        for name in ["grad_means", "grad_dc", "loss_map", "grad_rgb"] {
            assert!(
                values(&bundle, &run.records[2], name)
                    .iter()
                    .any(|v| *v != 0.0)
            );
        }
        assert_ne!(
            values(&bundle, &run.records[0], "means"),
            values(&bundle, &run.records[3], "means")
        );
        assert!(
            values(&bundle, &run.records[3], "m1_Means")
                .iter()
                .any(|v| *v != 0.0)
        );
        assert!(
            values(&bundle, &run.records[3], "m2_Means")
                .iter()
                .any(|v| *v > 0.0)
        );
        let trace = committed
            .iter()
            .map(|r| i32::from_le_bytes(bundle.bytes(&r.tensors[0]).unwrap().try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(
            trace,
            if run.seed == 42 {
                vec![0, 2, 1, 3, 1, 2]
            } else {
                vec![3, 1, 2, 0, 0, 2]
            }
        );
        for t in run
            .records
            .iter()
            .flat_map(|r| &r.tensors)
            .chain(&run.checkpoint)
        {
            assert!(!t.units().is_empty());
            assert!(!t.shape().is_empty());
            if t.dtype() == "f32" {
                assert!(bundle.read_f32(t).unwrap().iter().all(|v| v.is_finite()));
            }
        }
    }
    let repeat = load(&fixture().join("repeat.json"));
    let changed = repeat["channels"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["changed_elements"] != 0)
        .collect::<Vec<_>>();
    assert!(!changed.is_empty());
    assert!(changed.iter().any(|c| c["ordinal"] == 32
        && c["name"] == "eng.bg.rgb.grids"
        && c["max_abs"].as_f64().unwrap() > 0.07));
    // Noise is observed, never promoted to a Rust tolerance. All metrics are
    // recomputed by open(), including the later core-channel differences.
}

#[test]
fn admitted_bytes_are_immutable_and_metadata_is_bundle_bound() {
    let c = Copy::new();
    let bundle = c.open().unwrap();
    let tensor = &bundle.runs()[0].records[0].tensors[0];
    let admitted = bundle.bytes(tensor).unwrap().to_vec();
    fs::write(
        c.temp.path().join("tensors.bin"),
        b"changed after admission",
    )
    .unwrap();
    assert_eq!(bundle.bytes(tensor).unwrap(), admitted);
    assert!(bundle.bytes(&tensor.clone()).is_err());
    let other = ProductionBundle::open(&fixture(), ProductionBudget::default()).unwrap();
    assert!(other.bytes(tensor).is_err());
    assert!(
        bundle
            .read_f32(&bundle.runs()[0].records[5].tensors[0])
            .is_err()
    );
}

#[test]
fn missing_swapped_or_duplicate_stage_is_rejected() {
    for mode in 0..3 {
        let mut c = Copy::new();
        let rows = c.manifest["runs"][0]["records"].as_array_mut().unwrap();
        match mode {
            0 => {
                rows.remove(2);
            }
            1 => rows.swap(1, 2),
            _ => rows[2]["stage"] = json!("forward"),
        }
        c.rejects(if mode == 0 {
            "missing/extra production stage"
        } else {
            "stage step/order"
        });
    }
}

#[test]
fn tensor_layout_checks_precede_blob_access() {
    for (key, value, error) in [
        ("shape", json!([u64::MAX, 3]), "shape/element budget"),
        ("shape", json!([0, 3]), "shape/element budget"),
        ("stride_bytes", json!([4, 12]), "noncontiguous"),
        ("offset", json!(u64::MAX), "noncontiguous"),
        ("endian", json!("big"), "unsupported endian"),
        ("dtype", json!("f64"), "unsupported production dtype"),
        ("units", json!("meters"), "identity/shape/units/order"),
    ] {
        let mut c = Copy::new();
        c.manifest["runs"][0]["records"][0]["tensors"][0][key] = value;
        fs::remove_file(c.temp.path().join("tensors.bin")).unwrap();
        c.rejects(error);
    }
}

#[test]
fn missing_or_swapped_tensors_and_blob_tail_are_rejected() {
    for mode in 0..3 {
        let mut c = Copy::new();
        if mode == 2 {
            let mut blob = fs::read(c.temp.path().join("tensors.bin")).unwrap();
            blob.extend([0; 4]);
            c.replace("tensors.bin", &blob);
        } else {
            let ts = c.manifest["runs"][0]["records"][0]["tensors"]
                .as_array_mut()
                .unwrap();
            if mode == 0 {
                ts.pop();
            } else {
                ts.swap(0, 1);
            }
        }
        assert!(c.open().is_err());
    }
}

#[test]
fn rehashed_nonfinite_and_final_checkpoint_disagreement_are_rejected() {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut c = Copy::new();
        c.change_segment(2, value.to_le_bytes());
        c.rejects("nonfinite normal production tensor");
    }
    let mut c = Copy::new();
    c.change_segment(31, 10.0f32.to_le_bytes());
    c.rejects("checkpoint differs from final raw state");
}

#[test]
fn whole_file_and_individual_segment_hashes_are_checked() {
    let mut c = Copy::new();
    let mut blob = fs::read(c.temp.path().join("tensors.bin")).unwrap();
    blob[0] ^= 1;
    fs::write(c.temp.path().join("tensors.bin"), &blob).unwrap();
    c.rejects("payload length/hash");
    c.replace("tensors.bin", &blob);
    c.rejects("segment hash");
}

#[test]
fn rehashed_repeat_report_and_seed_control_tampering_are_rejected() {
    let mut c = Copy::new();
    c.replace_json("repeat.json", |r| r["channels"][0]["max_abs"] = json!(0.08));
    c.rejects("repeat noise report differs");
    let mut c = Copy::new();
    c.manifest["runs"][2]["seed"] = json!(42);
    c.rejects("sampler seed/cache/batch");
    let mut c = Copy::new();
    c.change_segment(5, 9i32.to_le_bytes());
    // Preserve all untouched decimal tokens while changing this one channel.
    let report = fs::read_to_string(c.temp.path().join("repeat.json")).unwrap();
    let old = r#"{"ordinal":5,"name":"frame_slots","changed_elements":0,"first_difference":null,"max_abs":0}"#;
    let new = r#"{"ordinal":5,"name":"frame_slots","changed_elements":1,"first_difference":0,"max_abs":9}"#;
    assert_eq!(report.matches(old).count(), 1);
    c.replace("repeat.json", report.replace(old, new).as_bytes());
    c.rejects("invalid production frame trace");
}

#[test]
fn recipe_full_config_checkpoint_and_growth_metadata_are_required() {
    let mut c = Copy::new();
    c.replace_json("recipe.json", |r| {
        r.as_object_mut().unwrap().remove("growth_factor");
    });
    c.rejects("production recipe mismatch");
    let mut c = Copy::new();
    let mut config =
        normalize_reference_config(&fs::read(c.temp.path().join("effective-config.json")).unwrap())
            .unwrap();
    config.as_object_mut().unwrap().remove("num_iterations");
    c.replace(
        "effective-config.json",
        &reference_config_bytes(&config).unwrap(),
    );
    c.rejects("missing/unknown object field");
    let mut c = Copy::new();
    c.replace_json("seed42-a-state.json", |s| {
        s["bilagrid_rgb"]["value_bits"] = json!(16)
    });
    c.rejects("checkpoint scalar/layout");
    let mut c = Copy::new();
    c.manifest["runs"][0]["records"][15]["losses"]["num_added"] = json!(0);
    c.rejects("loss/growth trace");
}

#[test]
fn inventories_paths_duplicates_and_budgets_are_bounded() {
    let mut c = Copy::new();
    c.manifest["files"].as_array_mut().unwrap().pop();
    c.rejects("payload inventory");
    for path in [
        "../outside",
        "/absolute",
        "input/../escape",
        "input\\escape",
    ] {
        let mut c = Copy::new();
        c.manifest["files"][0]["path"] = json!(path);
        assert!(c.open().is_err());
    }
    let c = Copy::new();
    c.open().unwrap();
    let path = c.temp.path().join("manifest.json");
    let text = fs::read_to_string(&path).unwrap();
    fs::write(&path, text.replacen('{', "{\"version\":1,", 1)).unwrap();
    assert!(ProductionBundle::open(c.temp.path(), ProductionBudget::default()).is_err());
    for budget in [
        ProductionBudget {
            manifest_bytes: 1,
            ..ProductionBudget::default()
        },
        ProductionBudget {
            blob_bytes: 32,
            ..ProductionBudget::default()
        },
        ProductionBudget {
            total_bytes: 64,
            ..ProductionBudget::default()
        },
        ProductionBudget {
            blob_bytes: 8 << 20,
            ..ProductionBudget::default()
        },
    ] {
        assert!(ProductionBundle::open(&fixture(), budget).is_err());
    }
}

#[cfg(unix)]
#[test]
fn linked_payloads_or_parent_directories_are_rejected() {
    for parent in [false, true] {
        let c = Copy::new();
        let path = c.temp.path().join(if parent {
            "input/images"
        } else {
            "tensors.bin"
        });
        if parent {
            fs::remove_dir_all(&path).unwrap();
        } else {
            fs::remove_file(&path).unwrap();
        }
        std::os::unix::fs::symlink(
            fixture().join(if parent {
                "input/images"
            } else {
                "tensors.bin"
            }),
            path,
        )
        .unwrap();
        c.rejects("symlink");
    }
}
