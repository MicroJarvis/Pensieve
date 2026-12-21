//! Truck-only replay of pre-registered host captures. No capture or device API.
use serde_json::{Value, json};
use spirula_io::hash::sha256_hex;
use std::{collections::BTreeMap, fs, path::Path};

#[path = "paired.rs"]
mod paired;

#[cfg(test)]
use super::host;
#[cfg(not(test))]
#[path = "compare.rs"]
mod host;

const LOCK: &str = include_str!("r7-originals.sha256");
const INDEX: &str = "recomputation-evidence.json";
const STATE: &str = "state-summary.json";
const R6: &str = "dc4bc93824563f42e5eb1187788578148d073bcd";
const CPP: &str = "1f7d670d517afd8f2fff8cf4c35ca98af21b5d9a";
const RUST: &str = "27ac1850fba95678e228175fc4fbe2146b09869c";
type Bundle = BTreeMap<String, Vec<u8>>;

fn stable_lock_sha256() -> String {
    let stable = LOCK
        .lines()
        .filter(|line| {
            !line.ends_with("./base/identity.json")
                && !line.ends_with("./base/recomputation-evidence.json")
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    sha256_hex(stable.as_bytes())
}

fn read(root: &Path, name: &str) -> Vec<u8> {
    let path = root.join(name);
    assert_eq!(path.canonicalize().unwrap(), path, "redirected {name}");
    assert!(path.is_file(), "missing {name}");
    fs::read(path).unwrap()
}

fn object(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

fn encode(value: &Value) -> Vec<u8> {
    let mut bytes = serde_json::to_vec_pretty(value).unwrap();
    bytes.push(b'\n');
    bytes
}

fn verify_originals(root: &Path) -> Value {
    let mut digests = json!({});
    for line in LOCK.lines() {
        let (hash, name) = line.split_once("  ./").unwrap();
        assert!(digests.get(name).is_none());
        assert_eq!(
            sha256_hex(&read(root, name)),
            hash,
            "untrusted original {name}"
        );
        digests[name] = json!(hash);
    }
    assert_eq!(
        digests["r7/r7-plan.json"],
        sha256_hex(include_bytes!("r7-plan.json"))
    );
    digests
}

fn configuration(root: &Path, launch: &Value) -> Value {
    let mut exports = Vec::new();
    for (side, file, extra) in [
        ("cpp", "config.json", "preset"),
        ("rust", "rust-config.json", "schema_version"),
    ] {
        let argv = launch[side].as_array().unwrap();
        assert!(!argv.iter().any(|v| v == "--seed"));
        let text = String::from_utf8(read(root, &format!("r7/{file}"))).unwrap();
        // Both native writers spell the two disabled thresholds as Infinity.
        let raw = object(
            text.replace(": Infinity", ":\"Infinity\"")
                .replace(":Infinity", ":\"Infinity\"")
                .as_bytes(),
        );
        let mut fields = raw.as_object().unwrap().clone();
        fields.remove(extra).unwrap();
        assert_eq!(fields.len(), 251);
        assert_eq!(fields["output_dir_name"], side);
        assert_eq!(fields["warp_spherical_to_pinhole"], true);
        assert_eq!(fields["exif_orientation"], "orient");
        let data = &launch[side][if side == "cpp" { 4 } else { 3 }];
        assert_eq!(*data, launch["cpp"][4]);
        if side == "rust" && fields["data"].is_null() {
            fields["data"] = data.clone();
        }
        assert_eq!(&fields["data"], data);
        fields["output_dir_name"] = json!("");
        for (key, fallback) in [
            ("apply_loss_for_mask", json!(false)),
            ("roi_region", json!("")),
            ("image_color_gamut", json!("Rec.709")),
            ("image_color_is_linear", json!(false)),
            ("splat_color_gamut", json!("Rec.709")),
            ("splat_color_is_linear", json!(false)),
        ] {
            if fields[key].is_null() || (key == "roi_region" && fields[key] == "off") {
                fields[key] = fallback;
            }
        }
        exports.push(Value::Object(fields));
    }
    let ledger = object(&read(root, "base/effective-config-comparison.json"));
    assert_eq!(ledger["fields"].as_array().unwrap().len(), 251);
    for row in ledger["fields"].as_array().unwrap() {
        let key = row["field"].as_str().unwrap();
        for export in &exports {
            let value = export.get(key).unwrap();
            let expected = &row["cpp_value"];
            assert!(
                value == expected || (value.is_number() && value.as_f64() == expected.as_f64()),
                "{key} {value} != {expected}"
            );
        }
    }
    assert_eq!(exports[0], exports[1]);
    json!({"fields":251, "unknown":0, "missing":0, "resolved_differences":0,
           "resolved_sha256":sha256_hex(&encode(&exports[0])),
           "boundary":"CLI materialization before Rust input canonicalization. Historical exports retain their own 7/10 raw differences."})
}

fn historical_attempt(root: &Path, generation: &str, trusted: bool) -> Value {
    let mut attempt = json!({"source_head":trusted.then_some(R6),"build":if trusted {1797819285} else {1797819141},
        "scope":if trusted {"R6 loader diagnosis"} else {"quarantined: source not established"}});
    for side in ["cpp", "rust"] {
        let captured = object(&read(
            root,
            &format!("{generation}/{side}/{side}-sampler.json"),
        ));
        let frames = captured["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 219);
        let slot = frames
            .iter()
            .position(|frame| frame["index"] == captured["consumed"])
            .unwrap();
        let issued = frames
            .iter()
            .find(|frame| frame["index"] == captured["order"][0])
            .unwrap();
        let rank = captured["order"]
            .as_array()
            .unwrap()
            .iter()
            .position(|i| *i == captured["consumed"])
            .unwrap();
        attempt[side] = json!({"issued":issued["name"],"delivered":frames[slot]["name"],"train_slot":slot,
            "global_index":slot+slot/7+1,"issue_rank_one_based":rank+1,"resolved_seed":captured["resolved_seed"],
            "clock_branch":"not observed"});
    }
    attempt
}

fn default_path(root: &Path, digests: &Value) -> Value {
    let raw = root.join("r7");
    let launch = object(&read(&raw, "launch.json"));
    let config = configuration(root, &launch);
    let source_jpeg = read(&raw, "000240.jpg");
    assert_eq!(source_jpeg.len(), 434_990);
    assert_eq!(&source_jpeg[..2], b"\xff\xd8");
    let decoder_input = json!({
        "path": "r7/000240.jpg",
        "sha256": digests["r7/000240.jpg"],
        "bytes": source_jpeg.len(),
        "dimensions": [979, 546],
        "jpeg_components": 3,
        "jpeg_sampling": "YCbCr 4:2:0 (SOF0 component sampling 2x2, 1x1, 1x1)",
        "channel_order": "RGB interleaved",
        "row_stride": 979 * 3,
        "orientation_transform": "none",
        "resize": "none"
    });
    let mut ids = json!({
        "cpp":{"commit":CPP,"tree":"e9c21062730752b832ee7434a0c8a36f4583ecf4"},
        "rust":{"commit":RUST,"tree":"4205bda54ddbfd0b4873f4fdf2c978d0573a2c4b"}
    });
    for side in ["cpp", "rust"] {
        assert_eq!(read(&raw, &format!("{side}.attempt/status")), b"0\n");
        let obs = object(&read(&raw, &format!("{side}-sampler.json")));
        let order = obs["order"].as_array().unwrap();
        ids[side]["source_head"] = ids[side]["commit"].clone();
        ids[side]["argv"] = launch[side].clone();
        ids[side]["resolved_seed"] = obs["seed"].clone();
        ids[side]["order_head"] = json!(&order[..5]);
        for key in ["issued", "completed", "delivered", "draws"] {
            ids[side][key] = obs[key].clone();
        }
        for kind in ["host", "production"] {
            ids[side][format!("{kind}_sha256")] = digests[format!("r7/{side}-{kind}")].clone();
        }
        ids[side]["output_sha256"] = digests[format!("r7/{side}-sampler.json")].clone();
    }
    let mut result = host::recompute_for(&raw, Some(&ids));
    let first = &result["sampler"]["issued"];
    assert_eq!(
        first["jpeg_sha256"],
        digests[format!("r7/{}", first["name"].as_str().unwrap())]
    );
    let same_frame = result["sampler"]["cpp_delivered"]["image_id"]
        == result["sampler"]["rust_delivered"]["image_id"];
    let [cpp, rust] = ["cpp.rgb", "rust.rgb"].map(|name| read(&raw, name));
    let mut different = 0;
    let mut max_abs = 0;
    let mut first_difference = Value::Null;
    if !same_frame {
        first_difference = json!({"field":"frame"});
    } else {
        for (offset, (&a, &b)) in cpp.iter().zip(&rust).enumerate() {
            if a != b {
                if different == 0 {
                    first_difference = json!({"field":"RGB8","byte_offset":offset,"x":offset/3%979,"y":offset/3/979,
                                              "channel":offset%3,"cpp":a,"rust":b});
                }
                different += 1;
                max_abs = max_abs.max(a.abs_diff(b));
            }
        }
    }
    result["sampler"]["cursor"] = json!(result["sampler"]["draws"].as_u64().unwrap() % 312);
    result["producers"] = ids.clone();
    result["same_frame"] = json!(same_frame);
    result["configuration"] = config;
    result["same_rgb"] = json!(same_frame && different == 0);
    result["status"] = json!(if same_frame && different == 0 {
        "pass"
    } else {
        "blocked"
    });
    result["first_difference"] = first_difference;
    result["rgb8"] = json!({"bytes":cpp.len(), "different":different, "max_abs":max_abs});
    result["decoder_diagnosis"] = json!({
        "status": "blocked",
        "input": decoder_input,
        "cpp": {
            "binary_sha256": ids["cpp"]["production_sha256"],
            "decoder": "stb_image v2.30",
            "source": [
                {"path": "src/data/DataManager.cpp", "lines": "448-513", "role": "decode_rgb_into calls stbi_load with desired_channels=3 and copies decoded RGB bytes"},
                {"path": "src/external/stb_image.h", "lines": "3505-3522", "role": "4:2:0 chroma upsample"},
                {"path": "src/external/stb_image.h", "lines": "3657-3683", "role": "fixed-point YCbCr to RGB conversion"}
            ],
            "source_sha256": {
                "src/data/DataManager.cpp": "0fc477eed254bdb237cf639909d0fc12647636bbc74da04d65a445477e981f47",
                "src/external/stb_image.h": "cc6117a7370d197ee109111a14485027be27f0a870c7c1edbee5e1f7ed434607",
                "src/external/stb_image_impl.cpp": "07ef54804972bbd57ef6f3068a605e67d464ca161288728abf19f4f88b75a2f4"
            },
            "output_sha256": digests["r7/cpp.rgb"]
        },
        "rust": {
            "binary_sha256": ids["rust"]["production_sha256"],
            "decoder": "image 0.25.10 -> zune-jpeg 0.5.15",
            "source": [
                {"path": "crates/spirula-io/src/image_probe.rs", "lines": "373-421,424-445,494-505", "role": "read bytes, image::load_from_memory, DynamicImage::into_rgb8, contiguous RGB output"},
                {"path": "image-0.25.10/src/codecs/jpeg/decoder.rs", "lines": "28-40", "role": "image JPEG decoder constructs zune-jpeg"},
                {"path": "zune-jpeg-0.5.15/src/upsampler/scalar.rs", "lines": "77-115", "role": "4:2:0 bilinear chroma upsample"},
                {"path": "zune-jpeg-0.5.15/src/color_convert/scalar.rs", "lines": "81-128", "role": "fixed-point YCbCr to RGB conversion"}
            ],
            "source_sha256": {
                "crates/spirula-io/src/image_probe.rs": "abcc558c438788deec0885344e2cd5f4cefba5faf049e178f334f76807a249f9",
                "image-0.25.10/src/codecs/jpeg/decoder.rs": "135116b08028d03ba7481f7e704a461e239b01f960f576c1e70f48d7e9616569",
                "zune-jpeg-0.5.15/src/upsampler/scalar.rs": "cc86288e29db2d6cbb25f5238f3064e3ad30179d0c1cfdab35d51fd54b074710",
                "zune-jpeg-0.5.15/src/color_convert/scalar.rs": "daf7a7595775ce00bec28997330bc72f0fd3cd113d764cf742a7b502ca93c108"
            },
            "output_sha256": digests["r7/rust.rgb"]
        },
        "checks": {
            "same_input_bytes": true,
            "same_dimensions": true,
            "same_channel_order": true,
            "same_row_stride": true,
            "same_orientation_transform": true,
            "same_resize": true,
            "first_difference_preserved": true
        },
        "cause": "decoder implementation split in JPEG 4:2:0 chroma upsampling and YCbCr-to-RGB fixed-point arithmetic",
        "scope": "CPU first delivery only. This blocks GPU capture and S0/S1 pairing."
    });
    result["scope"] = json!("CPU loader delivery before training consumption");
    result
}

// Only an independently locked, validated step pair can enable publication.
// The two historical single-run records are intentionally outside this namespace.
fn paired_status(root: &Path, default: &Value, originals: &Value, count: usize) -> Value {
    let mut missing = Vec::new();
    for side in ["cpp", "rust"] {
        for file in ["S0", "S1", "delta", "optimizer", "loss", "event"] {
            let path = format!("r7/{side}.{file}");
            if originals.get(&path).is_none() {
                missing.push(path);
            }
        }
    }
    let difference = &default["first_difference"];
    let status = if missing.is_empty()
        && difference.is_null()
        && default["same_frame"] == true
        && default["same_rgb"] == true
    {
        paired::validate(root, default, originals, count);
        "pass"
    } else {
        "blocked"
    };
    json!({"status":status,"default":difference,"missing":missing,
           "controlled":"R5 seed override is diagnostic only"})
}

pub fn rebuild(originals: &Path) -> Bundle {
    let root = &originals.canonicalize().unwrap();
    let digests = verify_originals(root);
    let base = root.join("base");
    let mut index = object(&read(&base, INDEX));
    let mut bundle = Bundle::new();
    for (name, digest) in index["artifacts_sha256"].as_object().unwrap() {
        let bytes = read(&base, name);
        assert_eq!(*digest, sha256_hex(&bytes));
        bundle.insert(name.clone(), bytes);
    }
    assert_eq!(bundle.len(), 14);
    let mut state = object(&bundle[STATE]);
    let mut identity = object(&bundle["identity.json"]);
    let mut protocol = object(&bundle["protocol.json"]);
    let history = root.join("r5/originals");
    let replay = host::recompute(&history);
    assert_eq!(
        format!("{replay}\n").as_bytes(),
        read(&history, "host.json")
    );
    let archived = object(&read(&history, "host.json"));
    for key in archived.as_object().unwrap().keys() {
        assert!(state.get(key).is_some(), "missing R5 state field {key}");
        // Reuse the independently recomputed Value so serde round-tripping cannot
        // alter a binary64 boundary digit in the archived R5 evidence.
        state[key] = replay[key].clone();
    }
    state["receipt"] = object(&read(root, "r5-lock.json"));
    assert_eq!(digests["run.txt"], state["step_0"]["source_sha256"]);
    let stdout = read(root, "t07/train.stdout");
    let event = stdout.split(|b| *b == b'\n').nth(2).unwrap();
    assert_eq!(sha256_hex(event), state["step_1"]["event_sha256"]);
    assert_eq!(object(event)["step_index"], 1);
    assert_eq!(object(event)["splats"], 136029);
    let attempts = json!([
        historical_attempt(root, "r6a", false),
        historical_attempt(root, "r6b", true)
    ]);
    let default = default_path(root, &digests);
    let pair = paired_status(root, &default, &digests, 136029);
    let status = &pair["status"];
    let sampler = &default["sampler"];
    identity["default_path"] = json!({"status":status,"producers":default["producers"],
        "r6_attempts":attempts,"content_lock_sha256":stable_lock_sha256(),
        "launch_sha256":digests["r7/launch.json"],"plan_sha256":digests["r7/r7-plan.json"],
        "cpp_patch_sha256":digests["r7/cpp.patch"],"cpp_bundle_sha256":digests["r7/cpp.bundle"],
        "configuration_exports":[digests["r7/config.json"],digests["r7/rust-config.json"]]});
    protocol["reproduction"] =
        json!("See tools/ae0102/README.md for the Rust replay and the external consumer.");
    protocol["default_path_gate"] = json!({"status":status,"seed_policy":"fresh production training defaults to 42",
        "cpp_first_frame":sampler["cpp_delivered"]["name"],"rust_first_frame":sampler["rust_delivered"]["name"],
        "first_difference":default["first_difference"],"gpu_count":0,"controlled_seed42":"diagnostic only"});
    state["historical_scope"] = json!(
        "receipt, sampler, initial_model, observations and camera_projection are R5. step_0 and step_1 are single historical C16/T07 records. Only default_path contains R7 observations."
    );
    state["schema"] = json!("spirula.ae0102.state-summary.v3");
    state["r6_attempts"] = attempts;
    state["default_path"] = default;
    state["paired_step"] = pair.clone();
    index["checks"].as_array_mut().unwrap().retain(|c| {
        !matches!(
            c["name"].as_str(),
            Some("camera_projection" | "initial_model" | "frame" | "decoded_rgb8" | "paired_step")
        )
    });
    for (name, value, expected) in [
        (
            "initial_model",
            state["default_path"]["initial_model"]["count"].clone(),
            json!(136029),
        ),
        (
            "camera_projection",
            json!(
                state["default_path"]["camera_projection"]
                    .as_array()
                    .unwrap()
                    .len()
            ),
            json!(30),
        ),
        (
            "frame",
            state["default_path"]["same_frame"].clone(),
            json!(true),
        ),
        (
            "decoded_rgb8",
            state["default_path"]["same_rgb"].clone(),
            json!(true),
        ),
        ("paired_step", status.clone(), json!("pass")),
    ] {
        let outcome = if value == expected { "pass" } else { "blocked" };
        index["checks"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":name,"value":value,"expected":expected,"status":outcome}));
    }
    index["result"] = status.clone();
    index["offline"] = status.clone();
    index["paired_step"] = pair.clone();
    index["default_path"] = protocol["default_path_gate"].clone();
    index["mode"] =
        json!("Offline replay with separate historical single-run and current default gates.");
    for (name, value) in [
        (STATE, state),
        ("identity.json", identity),
        ("protocol.json", protocol),
    ] {
        let bytes = encode(&value);
        index["artifacts_sha256"][name] = json!(sha256_hex(&bytes));
        bundle.insert(name.into(), bytes);
    }
    bundle.insert(INDEX.into(), encode(&index));
    bundle
}

pub fn validate(bundle: &Path, expected: &Bundle, diagnostic: bool) {
    let root = bundle.canonicalize().unwrap();
    assert_eq!(fs::read_dir(&root).unwrap().count(), expected.len());
    for (name, bytes) in expected {
        assert!(read(&root, name) == *bytes, "mismatched {name}");
    }
    let result = object(&expected[INDEX]);
    assert!(
        diagnostic || result["result"] == "pass",
        "strict gate: {}",
        result["paired_step"]
    );
}

#[cfg(not(test))]
fn main() {
    use std::path::PathBuf;
    let mut args = std::env::args_os().skip(1);
    let mode = args.next().unwrap();
    let diagnostic = mode == "diagnostic";
    assert!(diagnostic || mode == "strict");
    let originals = PathBuf::from(args.next().unwrap());
    let output = PathBuf::from(args.next().unwrap());
    let expected = rebuild(&originals);
    if let Some(staging) = args.next() {
        assert!(args.next().is_none());
        validate(Path::new(&staging), &expected, diagnostic);
    }
    if output.try_exists().unwrap() {
        validate(&output, &expected, diagnostic);
        return;
    }
    struct Staging(PathBuf);
    impl Drop for Staging {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let path = output.with_file_name(format!(".ae0102-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let staging = Staging(path);
    for (name, bytes) in &expected {
        fs::write(staging.0.join(name), bytes).unwrap();
    }
    validate(&staging.0, &expected, diagnostic);
    fs::rename(&staging.0, output).unwrap();
}

#[test]
fn synthetic_pair_requires_both_bound_updates_and_signed_deltas() {
    let fixture = spirula_io::TempHarness::new().unwrap();
    let root = fixture.path().canonicalize().unwrap();
    fs::create_dir(root.join("r7")).unwrap();
    let mut digests = json!({});
    let mut default = json!({"first_difference":null, "same_frame":true,"same_rgb":true,
        "sampler":{"issued":{"image_id":240}}});
    // One synthetic row with all 59 components, kept outside the capture lock.
    let row = |x: f32, width| {
        let mut bytes = 37_u64.to_le_bytes().to_vec();
        bytes.extend(x.to_le_bytes().repeat(width));
        bytes
    };
    let loss = json!({"rgb_l1":0.25,"ssim":0.75,"one_minus_ssim":0.25,
                     "weighted_rgb":0.2,"weighted_ssim":0.05,"total":0.25});
    for (side, source, step, name) in [
        ("cpp", CPP, 0, "on_step"),
        ("rust", RUST, 1, "StepCommitted"),
    ] {
        default["producers"][side] = json!({"commit":source,"production_sha256":side});
        default["sampler"][format!("{side}_delivered")] = json!({"rgb_sha256":"sample"});
        let mut event = json!({"source":source,"producer":side,"step":step,"event":name,"count":1,
            "rgb":"sample","image_id":240,"commit_count":1,"iterations":30000,"optimizer_age":1,
            "rates":{"means":1,"rotation":1,"scale":1,"opacity":1,"dc":1,"sh":1,"beta1_power":0.9,"beta2_power":0.999}});
        for (file, bytes) in [
            ("bin", row(0.5, 59)),
            ("S0", row(0.5, 59)),
            ("S1", row(0.25, 59)),
            ("delta", row(-0.25, 59)),
            ("optimizer", row(0.0, 236)),
            ("loss", encode(&loss)),
        ] {
            let path = format!("r7/{side}.{file}");
            let digest = sha256_hex(&bytes);
            digests[&path] = json!(digest);
            event["artifacts"][file] = json!(digest);
            fs::write(root.join(path), bytes).unwrap();
        }
        let path = format!("r7/{side}.event");
        digests[&path] = json!(sha256_hex(&encode(&event)));
        fs::write(root.join(path), encode(&event)).unwrap();
    }
    let status = |lock| paired_status(&root, &default, lock, 1)["status"].clone();
    assert_eq!(status(&digests), "pass");
    let mut missing = digests.clone();
    missing.as_object_mut().unwrap().remove("r7/cpp.event");
    assert_eq!(status(&missing), "blocked");
    let wrong = row(0.25, 59);
    fs::write(root.join("r7/rust.delta"), &wrong).unwrap();
    let mut event = object(&read(&root, "r7/rust.event"));
    event["artifacts"]["delta"] = json!(sha256_hex(&wrong));
    let mut relocked = digests.clone();
    relocked["r7/rust.delta"] = event["artifacts"]["delta"].clone();
    relocked["r7/rust.event"] = json!(sha256_hex(&encode(&event)));
    fs::write(root.join("r7/rust.event"), encode(&event)).unwrap();
    assert!(std::panic::catch_unwind(|| paired_status(&root, &default, &relocked, 1)).is_err());
}
