use serde_json::{Value, json};
use spirula_io::hash::sha256_hex;
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

#[path = "../../../tools/ae0102/compare.rs"]
mod host;

#[path = "../../../tools/ae0102/r7.rs"]
mod r7;

const R7_INDEX: &str = "01cf078181d463afe1b5a13bf9792d0de05fa2cada374aa7b4f4f5bc7495a4b5";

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
    assert_eq!(comparison["fields"], ledger["comparison"]);
    assert_eq!(comparison["summary"], ledger["comparison_summary"]);
    assert_eq!(comparison["summary"], protocol["comparison"]["summary"]);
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
    assert_eq!(layers["reviewed_head"], layers["publication_docs"]);
    assert_eq!(
        identity["rust"]["commit"],
        "27ac1850fba95678e228175fc4fbe2146b09869c"
    );
    assert_eq!(
        identity["rust"]["tree"],
        "4205bda54ddbfd0b4873f4fdf2c978d0573a2c4b"
    );
    for (layer, tree) in [
        ("reviewed_head", "e0b9e98bbb7689cb94ea65c87e779b1a3dacfd66"),
        (
            "semantic_repair",
            "58cb8331649ff027cb769f435e64984ac141e5bb",
        ),
        ("binary_build", "91d8289e73c61c76108c590ca36ce32f05b11992"),
    ] {
        assert_eq!(layers[layer]["tree"], tree);
    }
    assert_eq!(
        identity["reference"]["commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    assert_eq!(
        identity["reference"]["tree"],
        "f051b7b06f0447c26b823a73591024b94fe43a88"
    );
    assert_eq!(
        identity["rust_binary"]["sha256"],
        "822694664c741f203caef6004755866c32c713f696a0ce0776b4eb7b920fd5b1"
    );
    let ledger = json("effective-config-ledger.json");
    let capture = &identity["historical_capture"];
    for side in ["cpp", "rust"] {
        let export = &identity["effective_config_exports"][side];
        for (key, value) in export.as_object().unwrap() {
            assert_eq!(ledger["runtime_exports"][side][key], *value);
        }
        assert_eq!(export["reference_head"], identity["reference"]["commit"]);
        assert_eq!(export["raw_output_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(
            export["canonical_output_sha256"],
            file_hash(&format!("effective-config-{side}.json"))
        );
        assert!(!export["command"].as_str().unwrap().is_empty());
    }
    let exports = &identity["effective_config_exports"];
    assert_eq!(
        identity["cpp_binary"]["sha256"],
        "80b95e3c70d7482bb1fd9e373cccad6a96c28e22eed813c2c57412e990d469bc"
    );
    assert_eq!(
        capture["probe_binary_sha256"],
        "80242c85d634a9d1dd85795026b76c6f3670d2cb6d6eae24d10ef26504a62266"
    );
    assert_eq!(
        exports["cpp"]["binary_sha256"],
        identity["cpp_binary"]["sha256"]
    );
    assert_eq!(
        exports["rust"]["binary_sha256"],
        capture["probe_binary_sha256"]
    );
    assert_eq!(
        exports["rust"]["command_binary_sha256"],
        capture["cli_binary_sha256"]
    );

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
    let artifacts = evidence["artifacts_sha256"].as_object().unwrap();
    assert_eq!(artifacts.len(), 14);
    let names = fs::read_dir(root())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect::<BTreeSet<_>>();
    assert_eq!(names.len(), artifacts.len() + 1);
    for name in names {
        if name != "recomputation-evidence.json" {
            assert_eq!(
                file_hash(&name),
                artifacts[&name],
                "stale evidence for {name}"
            );
        }
    }
    assert_eq!(evidence["result"], "blocked");
    assert_eq!(evidence["offline"], "blocked");
    assert_eq!(
        evidence["paired_step"],
        json("state-summary.json")["paired_step"]
    );
    assert_eq!(evidence["checks"].as_array().unwrap().len(), 24);
    assert!(evidence["checks"].as_array().unwrap().iter().all(|check| {
        match check["name"].as_str().unwrap() {
            "paired_step" => check["status"] == "blocked" && check["value"] != check["expected"],
            _ => check["status"] == "pass" && check["value"] == check["expected"],
        }
    }));
}

#[test]
fn ae0102_first_step_is_bound_to_the_historical_run() {
    let identity = json("identity.json");
    let capture = &identity["historical_capture"];
    let state = json("state-summary.json");
    let initial = &state["step_0"];
    let first = &state["step_1"];
    assert_eq!(initial["step_index"], 0);
    assert_eq!(initial["splats"], 136029);
    assert_eq!(
        initial["source_sha256"],
        "3a7122551dd03dc86c3352db5232d8ad040cbdaf8f6b083fa3a05c8d2e761f56"
    );
    assert_eq!(first["source"], "t07-ft8-20261220/run-30000/train.stdout:3");
    assert_eq!(
        first["source_sha256"],
        "5892c774778aa0473b6e24d8fbfca0c0faca85258da088c4375dd83efdec746b"
    );
    assert_eq!(first["event"], "StepCommitted");
    assert_eq!(first["scope"], "historical Rust event only");
    assert_eq!(first["frame_index"], 239);
    assert_eq!(
        first["event_sha256"],
        "c6ea542342ff75051ad71e3c0923765e0a268523be03b659077971df090025cd"
    );
    assert_eq!(first["step_index"], 1);
    assert_eq!(first["splats"], initial["splats"]);
    assert_eq!(
        first["baseline"]["commit"],
        "31f2a1d8021abd00ec5f20e64a405ccbd0e28674"
    );
    assert_eq!(
        first["build"]["commit"],
        "4ac93a3f289d3230dcde94f99ae922abbbc37a0d"
    );
    assert_eq!(
        first["binary_sha256"],
        "8fa1b2fcc67ac2fd09e69d61ed61e33312ef1be5b0d9533a92633da15d94b3cf"
    );
    assert_eq!(first["binary_sha256"], capture["cli_binary_sha256"]);
    assert_eq!(
        first["inventory_sha256"],
        json("input-inventory.json")["inventory_sha256"]
    );
    for key in ["baseline", "build", "prepared_digest", "inventory_sha256"] {
        assert_eq!(first[key], capture[key]);
    }
    assert_eq!(first["terminal"]["event"], "Failed");
    assert_eq!(first["terminal"]["after_steps"], 3500);
}

#[test]
fn ae0102_host_receipt_and_delivery_boundary() {
    // Independent trust root even when the caller supplies every fixture file.
    let state = json("state-summary.json");
    let identity = json("identity.json");
    let lock: Value =
        serde_json::from_str(include_str!("../../../tools/ae0102/r5-lock.json")).unwrap();
    assert_eq!(state["receipt"], lock);
    assert_eq!(state["schema"], "spirula.ae0102.state-summary.v3");
    assert_eq!(
        state["input_ply"]["ply_sha256"],
        file_hash("initial-points.ply")
    );
    assert_eq!(
        state["inventory"],
        json("input-inventory.json")["inventory_sha256"]
    );
    let model = &state["initial_model"];
    assert_eq!(model["count"], 136029);
    assert_eq!(model["fields"].as_object().unwrap().len(), 6);
    for side in ["cpp", "rust"] {
        let observed = &state["observations"][side];
        assert_eq!(observed["commit"], lock[side]["commit"]);
        assert_eq!(
            observed["raw_sha256"],
            lock["originals"][format!("{side}.bin")]
        );
        assert_eq!(
            observed["metadata_sha256"],
            lock["originals"][format!("{side}.json")]
        );
        assert_eq!(observed["metadata"]["count"], model["count"]);
    }
    for field in model["fields"].as_object().unwrap().values() {
        assert_eq!(field["cpp"], field["rust"]);
        assert_eq!(field["max_abs"], 0.0);
    }
    let samples = state["camera_projection"].as_array().unwrap();
    assert_eq!(samples.len(), 40);
    let schedule = &state["sampler"];
    assert_eq!(schedule["seed"], 42);
    assert_eq!(schedule["issued"]["name"], "000240.jpg");
    assert_eq!(schedule["cpp_delivered"]["name"], "000150.jpg");
    assert_eq!(schedule["rust_delivered"]["name"], "000240.jpg");
    assert_eq!(schedule["same_delivery"], false);
    assert_eq!(state["paired_step"]["status"], "blocked");
    assert_eq!(
        file_hash("state-summary.json"),
        json("recomputation-evidence.json")["artifacts_sha256"]["state-summary.json"]
    );
    assert_eq!(
        file_hash("recomputation-evidence.json"),
        R7_INDEX,
        "untrusted R7 index"
    );

    let attempts = &state["r6_attempts"];
    assert_eq!(attempts.as_array().unwrap().len(), 2);
    assert!(attempts[0]["source_head"].is_null());
    assert_eq!(attempts[0]["cpp"]["delivered"], "000127.jpg");
    assert_eq!(attempts[0]["rust"]["delivered"], "000142.jpg");
    assert_eq!(attempts[1]["cpp"]["delivered"], "000046.jpg");
    assert!(attempts[1]["cpp"]["resolved_seed"].is_null());
    assert_eq!(attempts[1]["rust"]["delivered"], "000039.jpg");
    assert_eq!(attempts[1]["rust"]["train_slot"], 33);
    assert_eq!(attempts[1]["rust"]["global_index"], 38);
    let current = &state["default_path"];
    assert_eq!(current["initial_model"]["count"], 136029);
    assert_eq!(current["camera_projection"].as_array().unwrap().len(), 30);
    assert_eq!(current["configuration"]["fields"], 251);
    assert_eq!(current["configuration"]["resolved_differences"], 0);
    assert_eq!(current["status"], "pass");
    assert_eq!(current["same_frame"], true);
    assert_eq!(current["same_rgb"], true);
    assert_eq!(current["rgb8"]["different"], 0);
    assert!(current["first_difference"].is_null());
    assert_eq!(current["rgb8"]["historical"]["different"], 292361);
    assert_eq!(
        current["rgb8"]["historical"]["first_difference"]["byte_offset"],
        1
    );
    let decoder = &current["decoder_diagnosis"];
    assert_eq!(decoder["status"], "pass");
    assert_eq!(
        decoder["input"]["sha256"],
        "c8f2026d65d75ecf67418b4454455ebb227155be760c1cad0fb2c8d2aceb2792"
    );
    assert_eq!(decoder["input"]["dimensions"], json!([979, 546]));
    assert_eq!(decoder["input"]["channel_order"], "RGB interleaved");
    assert_eq!(decoder["input"]["row_stride"], 2937);
    assert_eq!(decoder["cpp"]["decoder"], "stb_image v2.30");
    assert_eq!(
        decoder["rust"]["decoder"],
        "stb_image_nrp scalar port verified against stb_image v2.30"
    );
    for check in [
        "same_input_bytes",
        "same_dimensions",
        "same_channel_order",
        "same_row_stride",
        "same_orientation_transform",
        "same_resize",
        "first_difference_preserved",
        "aligned_bytewise_equal",
    ] {
        assert_eq!(decoder["checks"][check], true, "decoder check {check}");
    }
    assert!(decoder["cause"].as_str().unwrap().contains("stb_image"));
    assert_eq!(decoder["fallback_policy"]["status"], "fail_closed");
    assert_eq!(
        decoder["fallback_policy"]["legacy_decoder"],
        "image crate fallback disabled"
    );
    assert_eq!(
        identity["candidate"]["commit"],
        "6dd51fca43306d04c3b57220f983eb639d65bb6e"
    );
    assert_eq!(
        identity["candidate"]["tree"],
        "b4006c84f290cde2736bce30ec2feaffa949e5a4"
    );
    assert_eq!(
        identity["candidate"]["report_sha256"],
        "299c70cfbe43bfeea00df3f03e81a6711da6da3f9c0e2c693c22279942c8f392"
    );
    assert_eq!(
        identity["candidate"]["fixture_artifacts_sha256"]["state-summary.json"],
        file_hash("state-summary.json")
    );
    assert_eq!(
        identity["candidate"]["fixture_artifacts_sha256"]["protocol.json"],
        file_hash("protocol.json")
    );
    assert_eq!(
        identity["candidate"]["recomputation_binding_sha256"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    assert_eq!(
        current["producers"]["rust"]["aligned"]["commit"],
        "6dd51fca43306d04c3b57220f983eb639d65bb6e"
    );
    assert_eq!(
        current["producers"]["rust"]["aligned"]["tree"],
        "b4006c84f290cde2736bce30ec2feaffa949e5a4"
    );
    assert_eq!(
        current["producers"]["rust"]["aligned"]["production_sha256"],
        "9691110e725a900af5ee4bb430e3548c90ac75fc68afe6167042d4316353c356"
    );
    assert_eq!(current["sampler"]["ordered_frames"], 219);
    assert_eq!(current["sampler"]["draws"], 986);
    assert_eq!(current["sampler"]["cursor"], 50);
    for side in ["cpp", "rust"] {
        let producer = &current["producers"][side];
        assert_eq!(producer["resolved_seed"], 42);
        assert_eq!(producer["issued"], producer["delivered"]);
        assert_eq!(
            current["sampler"][format!("{side}_delivered")]["image_id"],
            240
        );
    }
    if std::env::var_os("SPIRULA_FIXTURES").is_some()
        || std::env::var_os("AE0102_ORIGINALS").is_some()
    {
        let originals = PathBuf::from(
            std::env::var_os("AE0102_ORIGINALS").expect("external replay requires originals"),
        );
        let expected = r7::rebuild(&originals);
        let diagnostic = std::env::var("AE0102_DIAGNOSTIC_ONLY").as_deref() == Ok("1");
        r7::validate(&root(), &expected, diagnostic);
    }
}

#[test]
fn ae0102_r7_stb_image_decoder_matches_frozen_cpp() {
    let Some(originals) = std::env::var_os("AE0102_ORIGINALS") else {
        return;
    };
    let originals = PathBuf::from(originals);
    let jpeg = fs::read(originals.join("r7/000240.jpg")).unwrap();
    let cpp = fs::read(originals.join("r7/cpp.rgb")).unwrap();
    let (width, height, rust) = spirula_io::decode_rgb8_bytes_hinted(&jpeg, Some("jpg")).unwrap();
    assert_eq!((width, height), (979, 546));
    assert_eq!(rust, cpp);
    assert_eq!(
        sha256_hex(&rust),
        "a4eb882d89790cc1a7345c4149162f3e1d4a46cfa13e3144ed3712c2ddaf9748"
    );
}
