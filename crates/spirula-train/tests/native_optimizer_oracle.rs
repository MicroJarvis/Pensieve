//! Locks observed reference behavior before the native model update is ported.
//! This is not a Rust optimizer acceptance test or production-training claim.
use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/train-optim/native-fp32.json"
    ))
    .unwrap()
}

fn bits(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect()
}

fn floats(value: &Value) -> Vec<f64> {
    bits(value)
        .into_iter()
        .map(|v| f64::from(f32::from_bits(v)))
        .collect()
}

#[test]
fn capture_is_bound_to_checked_in_observer_and_scripts() {
    let data = fixture();
    for (field, bytes) in [
        (
            "observer_sha256",
            include_bytes!("../../../tools/native-optim-golden/main.cpp").as_slice(),
        ),
        (
            "build_script_sha256",
            include_bytes!("../../../tools/native-optim-golden/build.py").as_slice(),
        ),
        (
            "audit_script_sha256",
            include_bytes!("../../../tools/native-optim-golden/audit.py").as_slice(),
        ),
    ] {
        assert_eq!(
            data["provenance"][field].as_str().unwrap(),
            format!("{:x}", Sha256::digest(bytes))
        );
    }
    assert_eq!(data["provenance"]["verified_archived_source_files"], 1837);
    let modules = data["provenance"]["shader_modules_sha256"]
        .as_object()
        .unwrap();
    let dumps = data["provenance"]["runtime_shader_dumps_sha256"]
        .as_object()
        .unwrap();
    assert!(dumps.keys().any(|name| name.ends_with(".metal")));
    assert!(dumps.keys().any(|name| name.ends_with(".spv")));
    for (name, digest) in dumps {
        if name.ends_with(".spv") {
            assert!(modules.values().any(|v| v == digest));
        }
    }
}

#[test]
fn native_capture_shapes_finiteness_padding_and_visit_semantics() {
    let data = fixture();
    assert_eq!(data["schema"], "spirula.native_optimizer_fp32.v1");
    assert_eq!(
        data["provenance"]["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    let cases = data["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 17);
    let mut outputs = 0;
    for case in cases {
        let n = case["count"].as_u64().unwrap() as usize;
        let cap = case["capacity"].as_u64().unwrap() as usize;
        let sh = case["sh"].as_u64().unwrap() as usize;
        let sb = case["sb"].as_u64().unwrap() as usize;
        for stage in [
            "input",
            "grad",
            "m1",
            "m2",
            "output",
            "output_grad",
            "output_m1",
            "output_m2",
        ] {
            for (name, width) in [
                ("means", 3),
                ("quats_wxyz", 4),
                ("scales_log", 3),
                ("opacities_logit", 1),
                ("features_dc", 3),
                ("features_sh", 3 * (sh * (sh + 2) + 2 * sb)),
            ] {
                let v = bits(&case[stage][name]);
                assert_eq!(v.len(), cap * width);
                assert!(v.iter().all(|b| f32::from_bits(*b).is_finite()));
                assert!(v[n * width..].iter().all(|b| *b == 0));
                if stage.starts_with("output") {
                    outputs += v.len();
                }
                if stage == "output_m2" {
                    assert!(v.iter().all(|b| f32::from_bits(*b) >= 0.0));
                }
                if stage == "output_grad" && case["config"]["zero_grad"] == 1 {
                    assert!(v.iter().all(|b| *b == 0));
                }
            }
        }
        for field in ["radii", "steps", "visits", "output_score", "output_visits"] {
            let v = bits(&case[field]);
            assert_eq!(v.len(), cap);
            assert!(v[n..].iter().all(|b| *b == 0));
        }
        let original = bits(&case["visits"]);
        let updated = bits(&case["output_visits"]);
        let opacity_grad = floats(&case["grad"]["opacities_logit"]);
        for i in 0..n {
            let mut value = original[i];
            for round in 0..case["repeats"].as_u64().unwrap() {
                let rendered =
                    opacity_grad[i] != 0.0 && (round == 0 || case["config"]["zero_grad"] == 0);
                let renders = (value & 65535) + u32::from(rendered);
                let missing = if rendered { 0 } else { (value >> 16) + 1 };
                value = renders.min(65535) | (missing.min(65535) << 16);
            }
            assert_eq!(updated[i], value);
        }
    }
    assert_eq!(outputs, 59_844);
}

// An independent f64 reconstruction distinguishes the concrete buffer-read
// timing. This intentionally does not implement Adam/regularizers or pretend
// to be the reference oracle: expected state comes from actual native kernels.
fn sam_moment_error(case: &Value, scales_after: bool, quat_after: bool) -> (f64, f64) {
    let stage = if scales_after { "output" } else { "input" };
    let scales = floats(&case[stage]["scales_log"]);
    let qstage = if quat_after { "output" } else { "input" };
    let quats = floats(&case[qstage]["quats_wxyz"]);
    let opacity = floats(&case["input"]["opacities_logit"]);
    let gradient = floats(&case["grad"]["means"]);
    let previous = floats(&case["m1"]["means"]);
    let actual = floats(&case["output_m1"]["means"]);
    let scores = floats(&case["output_score"]);
    let beta = f64::from(0.9_f32);
    let grad_scale = case["config"]["grad_scale"].as_f64().unwrap();
    let mut moment_error = 0.0_f64;
    let mut score_error = 0.0_f64;
    for i in 0..case["count"].as_u64().unwrap() as usize {
        let q = &quats[i * 4..i * 4 + 4];
        let r = UnitQuaternion::new_normalize(Quaternion::new(q[0], q[1], q[2], q[3]))
            .to_rotation_matrix();
        let s = Vector3::from_column_slice(&scales[3 * i..3 * i + 3]);
        let g = Vector3::from_column_slice(&gradient[3 * i..3 * i + 3]) * grad_scale;
        let covariance = r.matrix() * Matrix3::from_diagonal(&s.map(f64::exp)) * r.transpose();
        let factor = (2.0 * (255.0 / (1.0 + (-opacity[i]).exp())).max(1.00001).ln()).sqrt();
        let m = Vector3::from_column_slice(&previous[3 * i..3 * i + 3]) * beta
            + covariance * g * ((1.0 - beta) * factor);
        let reference = Vector3::from_column_slice(&actual[3 * i..3 * i + 3]);
        moment_error = moment_error.max((m - reference).amax());
        score_error = score_error.max((s.max().exp() * g.norm() - scores[i]).abs());
    }
    (moment_error, score_error)
}

#[test]
fn apple_native_sam_reads_post_scale_but_pre_quaternion_and_opacity() {
    let data = fixture();
    let cases = data["cases"].as_array().unwrap();
    let low = cases
        .iter()
        .find(|c| c["name"] == "sam_lr_scale_zero")
        .unwrap();
    let high = cases
        .iter()
        .find(|c| c["name"] == "sam_lr_scale_large")
        .unwrap();
    for field in ["input", "grad", "m1", "m2", "radii", "steps", "visits"] {
        assert_eq!(
            low[field], high[field],
            "uncontrolled difference in {field}"
        );
    }
    let mut config = low["config"].clone();
    config["lr_scales"] = high["config"]["lr_scales"].clone();
    assert_eq!(config, high["config"]);
    assert_ne!(low["output_m1"]["means"], high["output_m1"]["means"]);
    let pre = sam_moment_error(high, false, false);
    let actual = sam_moment_error(high, true, false);
    let post_quat = sam_moment_error(high, true, true);
    assert!(pre.0 > 1e-4 && pre.1 > 1e-3, "{pre:?}");
    assert!(actual.0 < 2e-8 && actual.1 < 2e-8, "{actual:?}");
    assert!(post_quat.0 > 10.0 * actual.0, "{post_quat:?}");
    eprintln!("native SAM diagnostic: pre={pre:?}, observed={actual:?}, post-quat={post_quat:?}");
}
