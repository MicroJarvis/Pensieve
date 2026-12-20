use serde_json::Value;
use spirula_io::hash::sha256_hex;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    spirula_io::fixtures::default_fixture_root().join("ae0102")
}

fn json(name: &str) -> Value {
    serde_json::from_slice(&fs::read(root().join(name)).unwrap()).unwrap()
}

fn file_hash(name: &str) -> String {
    sha256_hex(&fs::read(root().join(name)).unwrap())
}

#[test]
fn ae0102_protocol_has_complete_field_coverage_and_no_unknowns() {
    let protocol = json("protocol.json");
    assert_eq!(protocol["schema"], "spirula.ae0102.reference-protocol.v1");
    assert_eq!(protocol["issue"], 84);
    assert_eq!(protocol["coverage"]["effective_fields"], 251);
    assert_eq!(protocol["coverage"]["required_fields"], 251);
    assert_eq!(protocol["coverage"]["coverage_percent"], 100);
    assert_eq!(
        protocol["coverage"]["unknown_fields"],
        Value::Array(Vec::new())
    );

    let config = json("effective-config.json");
    let ledger = json("effective-config-ledger.json");
    assert_eq!(config.as_object().unwrap().len(), 251);
    assert_eq!(ledger["field_count"], 251);
    assert_eq!(ledger["coverage_percent"], 100);
    assert_eq!(ledger["unknown_fields"], Value::Array(Vec::new()));
    assert_eq!(ledger["missing_fields"], Value::Array(Vec::new()));

    let fields = ledger["fields"].as_array().unwrap();
    let mut names = BTreeSet::new();
    for field in fields {
        let name = field["field"].as_str().unwrap();
        assert!(names.insert(name), "duplicate field {name}");
        assert_eq!(field["coverage"], "covered");
        assert!(
            field["default_source"]["path"]
                .as_str()
                .unwrap()
                .ends_with("TrainConfig.h")
        );
        assert!(field["default_source"]["line"].as_u64().unwrap() > 0);
        assert!(
            field["rust_consumer"]["owner"]
                .as_str()
                .unwrap()
                .contains("crates/")
        );
        assert_eq!(field["value"], config[name]);
        assert!(!field["cpp_reads"].as_array().unwrap().is_empty());
        assert!(
            field["cpp_runtime_value"].is_null()
                || field["cpp_runtime_value"].is_string()
                || field["cpp_runtime_value"].is_boolean()
                || field["cpp_runtime_value"].is_number()
                || field["cpp_runtime_value"].is_array()
        );
        assert!(
            field["rust_runtime_value"].is_null()
                || field["rust_runtime_value"].is_string()
                || field["rust_runtime_value"].is_boolean()
                || field["rust_runtime_value"].is_number()
                || field["rust_runtime_value"].is_array()
        );
        for side in ["cpp", "rust"] {
            let provenance = &field["runtime_provenance"][side];
            assert_eq!(provenance["reference_head"].as_str().unwrap().len(), 40);
            assert_eq!(provenance["output_sha256"].as_str().unwrap().len(), 64);
            assert!(!provenance["sources"].as_array().unwrap().is_empty());
            assert!(
                provenance["sources"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|source| {
                        source["path"].as_str().is_some()
                            && source["line"].as_u64().unwrap_or(0) > 0
                    })
            );
        }
    }
    assert_eq!(names.len(), config.as_object().unwrap().len());

    let cpp = json("effective-config-cpp.json");
    let rust = json("effective-config-rust.json");
    assert_eq!(cpp.as_object().unwrap().len(), 251);
    assert_eq!(rust.as_object().unwrap().len(), 251);
    let comparisons = ledger["comparison"].as_array().unwrap();
    assert_eq!(comparisons.len(), 251);
    assert!(comparisons.iter().all(|entry| {
        let field = entry["field"].as_str().unwrap();
        entry["missing"]["cpp"] == false
            && entry["missing"]["rust"] == false
            && entry["cpp_raw_value"] == cpp[field]
            && entry["rust_raw_value"] == rust[field]
            && entry["cpp_value"] == entry["rust_value"]
            && entry["type_match"] == true
            && entry["value_difference"] == false
            && entry["semantic_difference"] == false
            && entry["reference_head"].as_str().unwrap().len() == 40
    }));
    assert_eq!(ledger["comparison_summary"]["fields"], 251);
    assert_eq!(ledger["comparison_summary"]["missing_fields"], 0);
    assert_eq!(ledger["comparison_summary"]["numeric_differences"], 0);
    assert_eq!(ledger["comparison_summary"]["default_differences"], 0);
    assert_eq!(ledger["comparison_summary"]["type_mismatches"], 0);
    assert_eq!(ledger["comparison_summary"]["value_differences"], 0);
    assert_eq!(ledger["comparison_summary"]["semantic_differences"], 0);
    assert_eq!(ledger["comparison_summary"]["raw_type_mismatches"], 7);
    assert_eq!(ledger["comparison_summary"]["raw_value_differences"], 10);

    let comparison = json("effective-config-comparison.json");
    assert_eq!(comparison["field_count"], 251);
    assert_eq!(comparison["unknown_fields"], Value::Array(Vec::new()));
    assert_eq!(
        comparison["export_extras"]["cpp"],
        serde_json::json!(["preset"])
    );
    assert_eq!(
        comparison["export_extras"]["rust"],
        serde_json::json!(["schema_version"])
    );
}

#[test]
fn ae0102_truck_inventory_split_camera_and_initial_ply_are_bound() {
    let inventory = json("input-inventory.json");
    assert_eq!(inventory["image_count"], 251);
    assert_eq!(
        inventory["image_dimensions"],
        serde_json::json!({"width": 979, "height": 546, "basis": "JPEG SOF probe"})
    );
    let files = inventory["files"].as_array().unwrap();
    assert_eq!(
        files
            .iter()
            .filter(|file| file["path"].as_str().unwrap().ends_with(".jpg"))
            .count(),
        251
    );
    assert_eq!(files.len(), 255);

    let split = json("split-manifest.json");
    let train = split["train_image_ids"].as_array().unwrap();
    let eval = split["eval_image_ids"].as_array().unwrap();
    assert_eq!(train.len(), 219);
    assert_eq!(eval.len(), 32);
    let all = train
        .iter()
        .chain(eval)
        .map(|value| value.as_u64().unwrap())
        .collect::<BTreeSet<_>>();
    assert_eq!(all.len(), 251);
    assert_eq!(all.first(), Some(&1));
    assert_eq!(all.last(), Some(&251));
    assert!(train.iter().all(|value| !eval.contains(value)));

    let camera = json("camera-manifest.json");
    assert_eq!(camera["camera_count"], 1);
    assert_eq!(camera["frame_count"], 251);
    assert_eq!(
        camera["conversion"]["actual_dimensions"],
        serde_json::json!([979, 546])
    );
    assert_eq!(
        camera["conversion"]["scale_xy"],
        serde_json::json!([979.0 / 1957.0, 546.0 / 1091.0])
    );
    assert_eq!(camera["frames"].as_array().unwrap().len(), 251);

    let initial = json("initial-ply.json");
    assert_eq!(initial["point_count"], 136029);
    let ply = fs::read(root().join("initial-points.ply")).unwrap();
    assert_eq!(sha256_hex(&ply), initial["derived_file"]["sha256"]);
    let header = String::from_utf8_lossy(
        &ply[..ply
            .windows(b"end_header\n".len())
            .position(|window| window == b"end_header\n")
            .unwrap()
            + b"end_header\n".len()],
    );
    assert!(header.contains("element vertex 136029"));
}

#[test]
fn ae0102_identity_and_event_dictionary_are_traceable() {
    let identity = json("identity.json");
    for (name, key) in [
        ("input-inventory.json", "input_inventory_sha256"),
        ("effective-config.json", "effective_config_sha256"),
        ("camera-manifest.json", "camera_manifest_sha256"),
        ("split-manifest.json", "split_manifest_sha256"),
        ("initial-ply.json", "initial_ply_manifest_sha256"),
    ] {
        assert_eq!(identity[key], file_hash(name), "hash mismatch for {name}");
    }
    assert_eq!(identity["seed"]["value"], 42);
    assert_eq!(
        identity["seed"]["identity_sha256"],
        "f43c89b365f22147e069e5c3fe1d02681aee1ff1c4ca1a0997914aef71c8a99d"
    );
    let layers = &identity["identity_layers"];
    assert_eq!(
        layers["reviewed_head"]["commit"],
        "f00fc060dda15d4f35be4f7f36105059e2a02aac"
    );
    assert_eq!(
        layers["semantic_repair"]["commit"],
        "a616758ed2b6cbee68f1a9f6edce7b92efb82203"
    );
    assert_eq!(
        layers["publication_docs"]["commit"],
        "f00fc060dda15d4f35be4f7f36105059e2a02aac"
    );
    assert_eq!(
        layers["binary_build"]["commit"],
        "583aa14d87ce2064ef46221c13f8c8f3921fce02"
    );
    for layer in [
        "reviewed_head",
        "semantic_repair",
        "publication_docs",
        "binary_build",
    ] {
        assert_eq!(layers[layer]["commit"].as_str().unwrap().len(), 40);
        assert_eq!(layers[layer]["tree"].as_str().unwrap().len(), 40);
    }
    assert_eq!(identity["reference"]["commit"].as_str().unwrap().len(), 40);
    assert_eq!(identity["rust"]["commit"].as_str().unwrap().len(), 40);
    for side in ["cpp", "rust"] {
        let export = &identity["effective_config_exports"][side];
        assert_eq!(export["reference_head"].as_str().unwrap().len(), 40);
        assert_eq!(export["binary_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(export["raw_output_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(
            export["canonical_output_sha256"].as_str().unwrap().len(),
            64
        );
        assert!(!export["command"].as_str().unwrap().is_empty());
    }

    let events = json("event-dictionary.json");
    assert_eq!(events["unknown_fields"], Value::Array(Vec::new()));
    let variants = events["variants"].as_array().unwrap();
    assert_eq!(variants.len(), 9);
    let names = variants
        .iter()
        .map(|event| event["name"].as_str().unwrap())
        .collect::<BTreeSet<_>>();
    for required in [
        "SetupAdmitted",
        "Started",
        "StepCommitted",
        "Evaluated",
        "HeldOutEvaluated",
        "ArtifactSaved",
        "Failed",
        "Cancelled",
        "Finished",
    ] {
        assert!(names.contains(required), "missing event {required}");
    }
    assert!(
        variants
            .iter()
            .all(|event| !event["fields"].as_array().unwrap().is_empty())
    );

    let evidence = json("recomputation-evidence.json");
    assert_eq!(
        evidence["result"],
        "offline recomputation completed with recorded raw encodings; resolved comparison passed"
    );
    assert!(
        evidence["checks"]
            .as_array()
            .unwrap()
            .iter()
            .all(|check| check["status"] == "pass")
    );
}

#[allow(dead_code)]
fn _path_exists(path: &Path) -> bool {
    path.exists()
}
