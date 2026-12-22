//! R7 staged backward evidence. All offsets below are source rows, never point IDs.
use serde_json::{Value, json};
use spirula_io::sha256_hex;
use std::{fs, path::Path};

pub const WIDTH: usize = 59;
pub const ROW: usize = 8 + WIDTH * 4;
pub const UPDATE: usize = (4 * WIDTH + 4) * 4;
pub const CHUNK: usize = 16384;
pub const PROJECTION: &str = "projection-gradient-original";
pub const COLOR: &str = "color-gradient-original";
pub const ACTIVE: &str = "active-row-bitmap-original";
pub const FOCUS: &str = "row49779-producer-input";
pub const MANIFEST: &str = "raw.json";
pub const FILES: [&str; 8] = [
    "projection-input",
    PROJECTION,
    "color-input",
    COLOR,
    "update-input",
    "rendered-words",
    ACTIVE,
    FOCUS,
];

pub fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
}

pub fn focus(n: usize) -> usize {
    #[cfg(test)]
    if n == 1 {
        return 0;
    }
    assert_eq!(n, 136029);
    49779
}

fn read(path: &Path) -> Vec<u8> {
    assert_eq!(path.canonicalize().unwrap(), path);
    assert!(path.is_file());
    fs::read(path).unwrap()
}

// Pin the ordered index independently of either producer's metadata or S0.
pub fn index(path: &Path, s0: &[u8], n: usize) -> (String, u64) {
    let digest = sha256_hex(&read(path));
    if !cfg!(test) || n != 1 {
        assert_eq!(
            digest,
            "6ac9db28d60a3edd5e14c34e972ad2f4486f2925b0964f19c3ddb4d4cbf2069b"
        );
    }
    let points = spirula_io::colmap::read_points3d_binary(path, None)
        .unwrap()
        .points;
    assert_eq!(sha256_hex(&read(path)), digest);
    assert_eq!(points.len(), n);
    assert_eq!(s0.len(), n * ROW);
    for (point, row) in points.iter().zip(s0.chunks_exact(ROW)) {
        assert_eq!(point.point3d_id.to_le_bytes(), row[..8]);
    }
    (digest, points[focus(n)].point3d_id)
}

pub fn binding(work: &Path, n: usize) -> Value {
    let load = |name: &str| read(&work.join(name));
    let hash = |name: &str| sha256_hex(&load(name));
    let object = |name: &str| serde_json::from_slice::<Value>(&load(name)).unwrap();
    let run = object("attempt/run.json");
    let claim = object("attempt/rust.claim");
    assert_eq!(claim["side"], "rust");
    assert_eq!(claim["run_sha256"], hash("attempt/run.json"));
    let batch = &run["binding"];
    assert_eq!(batch["rust"]["source"], env!("R7_SOURCE"));
    assert_eq!(batch["rust"]["producer"], hash("build/capture-rust"));
    assert_eq!(batch["build"], hash("build/build.sha256"));
    assert_eq!(batch["validator"], hash("build/step-validator"));
    assert_eq!(batch["entry"], sha256_hex(include_bytes!("first-step.sh")));
    assert_eq!(batch["cpu"], hash("cpu.sha256"));
    assert_eq!(batch["mapping"], hash("interface/input-mapping.json"));
    let map = object("interface/input-mapping.json");
    let dataset = Path::new(map["dataset_realpath"].as_str().unwrap());
    let points = dataset.join("sparse/0/points3D.bin");
    let s0 = load("interface/rust/rust.bin");
    assert_eq!(sha256_hex(&s0), batch["initial"]);
    assert_eq!(sha256_hex(&s0), hash("attempt/rust/rust.S0"));
    let (index_sha, id) = index(&points, &s0, n);
    let frame = object("interface/rust/rust-interface.json");
    assert_eq!(frame["dataset"], map["dataset_realpath"]);
    let records = map["truck"]["files"].as_array().unwrap();
    let mut matches = records
        .iter()
        .filter(|p| p["relative"] == "sparse/0/points3D.bin");
    let record = matches.next().unwrap();
    assert!(matches.next().is_none());
    assert_eq!(record["sha256"], index_sha);
    assert_eq!(record["physical"], json!(points));
    assert_eq!(
        batch["rust"]["rgb"],
        frame["frame_contract_check"]["frame_rgb_sha256"]
    );
    json!({"run":run,"claim":claim,"entry_sha256":sha256_hex(include_bytes!("first-step.sh")),
        "capture_source_sha256":sha256_hex(include_bytes!("capture.rs")),
        "plan_sha256":hash("attempt/rust/rust-plan.json"),"frame":frame["frame_contract_check"],
        "points3D_sha256":index_sha,"row":focus(n),"point_id":id,"count":n})
}

pub fn manifest(binding: Value, hashes: Value, chunks: Value) -> Value {
    json!({"schema":"r7-staged-v1","binding":binding,"sha256":hashes,
        "order":["projection-vjp","per-chunk color-vjp then merge-direction","staged-upload","rendered-before-adam"],
        "layout":{"endian":"little","source":"points3D.bin file order, zero based",
            "words":"4 bytes, f32 except dimensions, counters and flags (u32)",
            "projection":"camera[32] + input[32]/row, upstream at 16; output[16]/row mean@0 quat@4 scales@8 logit@11 dc@12 invalid@15",
            "color":"12+k in (direction@3 dc@6 upstream@9), 9+k out (rgb@0 dc@3 direction@6 coefficients@9), concatenated by chunk",
            "chunks_start_rows_k":chunks,"update":"32 word params + 240 words/row (59 params, grad, m, v, radius, age, visits, score)",
            "active":"u32 valid:bit1 rendered:bit0, bitmap LSB-first zero padded",
            "focus":"u64 row, u64 id, projection header + row, color input row, update params + row"}})
}
