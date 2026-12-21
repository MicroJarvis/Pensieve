//! Shared by archival replay and the separately attested runtime pair.
//! Each caller supplies the trusted producer identities for its own layer.
use super::{object, read};
use serde_json::Value;
use spirula_io::hash::sha256_hex;
use std::path::Path;

const WIDTH: usize = 59;
const ROW: usize = 8 + 4 * WIDTH;

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance * (1.0 + a.abs()));
}

fn floats(bytes: &[u8]) -> impl Iterator<Item = f64> + '_ {
    assert!(bytes.len().is_multiple_of(4));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f64::from(f32::from_le_bytes(*x)))
}

fn compare_fields(a: &Value, b: &Value, required: &[&str], tolerance: f64) {
    let a = a.as_object().unwrap();
    let b = b.as_object().unwrap();
    assert!(required.iter().all(|name| a.contains_key(*name)));
    assert_eq!(a.len(), b.len());
    for (key, x) in a {
        close(x.as_f64().unwrap(), b[key].as_f64().unwrap(), tolerance);
    }
}

// S0/S1 and signed delta repeat the source u64 id on every little-endian row.
// The optimizer carries the same id followed by m0,v0,m1,v1, each 59 f32.
pub(super) fn validate(root: &Path, default: &Value, digests: &Value, count: usize) {
    let [left, right] =
        ["cpp", "rust"].map(|side| validate_side(root, default, digests, count, side));
    compare_pair(left, right, count);
}

type Step = (Value, Value, [Vec<u8>; 3], Vec<u8>);

pub(super) fn validate_side(
    root: &Path,
    default: &Value,
    digests: &Value,
    count: usize,
    side: &str,
) -> Step {
    let path = |file: &str| format!("r7/{side}.{file}");
    let load = |file: &str| read(root, &path(file));
    let event_bytes = load("event");
    assert_eq!(sha256_hex(&event_bytes), digests[&path("event")]);
    let event = object(&event_bytes);
    for field in ["source", "producer", "rgb"] {
        assert!(event[field].as_str().is_some_and(|x| !x.is_empty()));
    }
    assert_eq!(event["source"], default["producers"][side]["commit"]);
    assert_eq!(
        event["producer"],
        default["producers"][side]["production_sha256"]
    );
    assert_eq!(
        event["rgb"],
        default["sampler"][format!("{side}_delivered")]["rgb_sha256"]
    );
    assert_eq!(event["image_id"], default["sampler"]["issued"]["image_id"]);
    assert_eq!(event["commit_count"], 1);
    assert_eq!(event["iterations"], 30000);
    assert_eq!(event["step"], if side == "cpp" { 0 } else { 1 });
    assert_eq!(
        event["event"],
        if side == "cpp" {
            "on_step"
        } else {
            "StepCommitted"
        }
    );
    assert_eq!(event["optimizer_age"], 1);
    assert_eq!(event["count"], count);
    for name in ["S0", "S1", "delta", "optimizer", "loss"] {
        assert_eq!(event["artifacts"][name], digests[&path(name)]);
        assert_eq!(sha256_hex(&load(name)), digests[&path(name)]);
    }
    assert_eq!(digests[&path("S0")], digests[&path("bin")]);
    let states = ["S0", "S1", "delta"].map(load);
    let adam = load("optimizer");
    assert_eq!(adam.len(), count * (8 + 16 * WIDTH));
    for bytes in &states {
        assert_eq!(bytes.len(), count * ROW);
    }
    (event, object(&load("loss")), states, adam)
}

fn compare_pair(left: Step, right: Step, count: usize) {
    compare_fields(
        &left.1,
        &right.1,
        &[
            "rgb_l1",
            "ssim",
            "one_minus_ssim",
            "weighted_rgb",
            "weighted_ssim",
            "total",
        ],
        4e-6,
    );
    compare_fields(
        &left.0["rates"],
        &right.0["rates"],
        &[
            "means",
            "rotation",
            "scale",
            "opacity",
            "dc",
            "sh",
            "beta1_power",
            "beta2_power",
        ],
        2e-6,
    );
    for i in 0..count {
        let id = &left.2[0][i * ROW..i * ROW + 8];
        for side in [&left, &right] {
            let [start, end, delta] = side.2.each_ref().map(|bytes| {
                let row = &bytes[i * ROW..(i + 1) * ROW];
                assert_eq!(id, &row[..8]);
                floats(&row[8..])
            });
            for ((a, b), change) in start.zip(end).zip(delta) {
                assert_eq!((b - a) as f32, change as f32);
            }
        }
        for (a, b) in left.2.iter().zip(&right.2) {
            let values = i * ROW + 8..(i + 1) * ROW;
            for (j, (x, y)) in floats(&a[values.clone()])
                .zip(floats(&b[values]))
                .enumerate()
            {
                if (3..7).contains(&j) {
                    assert!(
                        x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-5 + 1e-3 * x.abs()
                    );
                } else {
                    close(x, y, 2e-6);
                }
            }
        }
        let size = 8 + 16 * WIDTH;
        let [a, b] = [&left.3, &right.3].map(|bytes| {
            let row = &bytes[i * size..(i + 1) * size];
            assert_eq!(&row[..8], id);
            floats(&row[8..])
        });
        for (j, (x, y)) in a.zip(b).enumerate() {
            if j < WIDTH * 2 {
                assert!(x == 0.0 && y == 0.0);
            }
            close(x, y, 2e-6);
        }
    }
}
