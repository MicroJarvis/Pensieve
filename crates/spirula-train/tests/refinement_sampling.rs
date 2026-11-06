use spirula_core::CancelToken;
use spirula_io::oracle_manifest::refinement_sampling::read_refinement_sampling;
use spirula_train::{
    NativeWeightedSampleBudget, native_refinement_hash, native_weighted_sample_cpu,
};

const BUDGET: NativeWeightedSampleBudget = NativeWeightedSampleBudget {
    max_sources: 1024,
    max_host_bytes: 16384,
};
fn key_float(key: u32) -> f32 {
    f32::from_bits(
        key ^ if key >> 31 != 0 {
            0x8000_0000
        } else {
            u32::MAX
        },
    )
}

// Frozen before the first Rust replay: finite key abs<=2e-6 + 3e-6*|reference|;
// signed zero/Infinity, full source order, selected rows and eligibility exact.
#[test]
fn original_production_growth_and_operator_keys_replay_with_exact_discrete_draws() {
    let runs =
        read_refinement_sampling(&spirula_io::fixtures::default_fixture_root(), 256 << 10).unwrap();
    let mut max_relative = 0.0_f64;
    let mut keys = 0;
    for run in runs {
        for record in run.observations {
            let actual = native_weighted_sample_cpu(
                &record.weights,
                record.mask.as_deref(),
                record.count,
                record.seed,
                BUDGET,
                &CancelToken::new(),
            )
            .unwrap();
            assert_eq!(
                actual.order, record.order,
                "{}/{} step{} order",
                run.id, record.name, record.step
            );
            assert_eq!(
                actual.selected, record.selected,
                "{}/{} selected",
                run.id, record.name
            );
            assert_eq!(
                actual.eligible, record.eligible,
                "{}/{} eligible",
                run.id, record.name
            );
            assert_eq!(actual.keys.len(), record.keys.len());
            for (i, (&actual, &expected)) in actual.keys.iter().zip(&record.keys).enumerate() {
                let a = key_float(actual);
                let e = key_float(expected);
                if e == 0.0 || e.is_infinite() {
                    assert_eq!(
                        actual, expected,
                        "{}/{}[{i}] special key",
                        run.id, record.name
                    );
                } else {
                    let error = (f64::from(a) - f64::from(e)).abs();
                    assert!(
                        a.is_finite() && error <= 2e-6 + 3e-6 * f64::from(e).abs(),
                        "{}/{}[{i}] {a} vs {e}, error={error}",
                        run.id,
                        record.name
                    );
                    max_relative = max_relative.max(error / f64::from(e).abs());
                }
                keys += 1;
            }
        }
    }
    assert_eq!(keys, 2385);
    eprintln!("native sampling {keys} keys; worst finite relative error={max_relative}");
}

#[test]
fn zero_weight_stability_mask_shortfall_and_seed_zero_are_preserved() {
    let cancel = CancelToken::new();
    let zero = native_weighted_sample_cpu(&[[0.0, 1.0]; 4], None, 4, 5, BUDGET, &cancel).unwrap();
    assert_eq!(zero.keys, vec![0x7fff_ffff; 4]);
    assert_eq!(zero.order, [0, 1, 2, 3]);
    assert_eq!(zero.eligible, 0);
    let masked =
        native_weighted_sample_cpu(&[[1.0, 0.0]; 4], Some(&[0, 1, 0, 0]), 4, 5, BUDGET, &cancel)
            .unwrap();
    assert_eq!(masked.selected, [1, 0, 2, 3]);
    assert_eq!(masked.eligible, 1);
    assert_eq!(native_refinement_hash(0, 0, 0), 0);
    let inf = native_weighted_sample_cpu(&[[1.0, 0.0]; 4], None, 4, 0, BUDGET, &cancel).unwrap();
    assert_eq!(key_float(inf.keys[0]), f32::INFINITY);
    assert_eq!(inf.order.last(), Some(&0));
    // Native's masked assignment is +0 even when the division would be 0/0.
    let all_masked =
        native_weighted_sample_cpu(&[[0.0, 0.0]; 4], Some(&[0; 4]), 4, 0, BUDGET, &cancel).unwrap();
    assert_eq!(all_masked.keys, vec![0x8000_0000; 4]);
    assert!(native_weighted_sample_cpu(&[[0.0, 0.0]; 4], None, 4, 0, BUDGET, &cancel).is_err());
}

#[test]
fn lane_one_is_not_a_probability_denominator_and_inputs_are_read_only() {
    let weights = [[0.25, 0.0], [0.5, 1000.0], [0.75, -2.0], [1.0, 2.0]];
    let before = weights;
    let a = native_weighted_sample_cpu(&weights, None, 2, 5, BUDGET, &CancelToken::new()).unwrap();
    let b = native_weighted_sample_cpu(
        &weights.map(|v| [v[0], 3.0]),
        None,
        2,
        5,
        BUDGET,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(a.keys, b.keys);
    assert_eq!(a.selected, b.selected);
    assert_eq!(weights, before);
}

#[test]
fn rehashed_well_sorted_fake_keys_still_fail_the_independent_numeric_replay() {
    use serde_json::{Value, json};
    use spirula_io::{TempHarness, hash::sha256_hex};
    use std::fs;
    let source = spirula_io::fixtures::default_fixture_root();
    let temp = TempHarness::new().unwrap();
    let stage = "oracle/production-stage-v1";
    let manifest: Value =
        serde_json::from_slice(&fs::read(source.join(stage).join("manifest.json")).unwrap())
            .unwrap();
    for name in manifest["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["path"].as_str().unwrap())
        .chain(std::iter::once("manifest.json"))
    {
        let rel = format!("{stage}/{name}");
        fs::copy(source.join(&rel), temp.prepare_file(&rel).unwrap()).unwrap();
    }
    let mut fixture: Value = serde_json::from_slice(
        &fs::read(source.join("oracle/refinement-sampling-v1.json")).unwrap(),
    )
    .unwrap();
    let run = &mut fixture["runs"][0];
    let mut raw: Value = serde_json::from_str(run["record"].as_str().unwrap()).unwrap();
    let record = &mut raw["records"][0];
    let fake_key = !(-0.5f32).to_bits();
    record["keys_before"][0] = json!(fake_key);
    let position = record["indices_after"]
        .as_array()
        .unwrap()
        .iter()
        .position(|v| v.as_u64() == Some(0))
        .unwrap();
    record["keys_after"][position] = json!(fake_key);
    let text = serde_json::to_string(&raw).unwrap();
    run["record"] = json!(text);
    run["raw"] = json!({"bytes":text.len(),"sha256":sha256_hex(text.as_bytes())});
    fs::write(
        temp.prepare_file("oracle/refinement-sampling-v1.json")
            .unwrap(),
        serde_json::to_vec(&fixture).unwrap(),
    )
    .unwrap();
    let runs = read_refinement_sampling(temp.path(), 256 << 10).unwrap();
    let record = &runs[0].observations[0];
    let actual = native_weighted_sample_cpu(
        &record.weights,
        None,
        record.count,
        record.seed,
        BUDGET,
        &CancelToken::new(),
    )
    .unwrap();
    // Structural/schema/hash/sort checks all passed, including unchanged donor;
    // the original weights cannot generate the fabricated numeric key.
    assert_eq!(actual.selected, record.selected);
    let expected = key_float(record.keys[0]);
    let error = (key_float(actual.keys[0]) - expected).abs();
    assert!(error > 2e-6 + 3e-6 * expected.abs());
}

#[test]
fn budget_shape_invalid_weights_and_cancellation_refuse_before_publication() {
    let cancel = CancelToken::new();
    let weights = [[1.0, 0.0]; 4];
    for (sources, bytes) in [(3, 1024), (4, 39)] {
        assert!(
            native_weighted_sample_cpu(
                &weights,
                None,
                2,
                5,
                NativeWeightedSampleBudget {
                    max_sources: sources,
                    max_host_bytes: bytes
                },
                &cancel
            )
            .is_err()
        );
    }
    let exact = native_weighted_sample_cpu(
        &weights,
        None,
        2,
        5,
        NativeWeightedSampleBudget {
            max_sources: 4,
            max_host_bytes: 40,
        },
        &cancel,
    )
    .unwrap();
    assert_eq!(exact.host_peak_bytes, 40);
    for count in [0, 5] {
        assert!(native_weighted_sample_cpu(&weights, None, count, 5, BUDGET, &cancel).is_err());
    }
    assert!(native_weighted_sample_cpu(&[], None, 1, 5, BUDGET, &cancel).is_err());
    assert!(native_weighted_sample_cpu(&weights, Some(&[1]), 1, 5, BUDGET, &cancel).is_err());
    for value in [-1.0, f32::NAN, f32::INFINITY] {
        assert!(native_weighted_sample_cpu(&[[value, 0.0]], None, 1, 5, BUDGET, &cancel).is_err());
    }
    assert!(native_weighted_sample_cpu(&[[1.0, f32::NAN]], None, 1, 5, BUDGET, &cancel).is_err());
    cancel.request(spirula_core::CancelReason::User);
    assert!(native_weighted_sample_cpu(&weights, None, 1, 5, BUDGET, &cancel).is_err());
}
