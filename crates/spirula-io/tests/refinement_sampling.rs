use serde_json::{Value, json};
use spirula_io::{
    TempHarness, hash::sha256_hex, oracle_manifest::refinement_sampling::read_refinement_sampling,
};
use std::{fs, path::PathBuf};

fn root() -> PathBuf {
    spirula_io::fixtures::default_fixture_root()
}
struct Copy {
    temp: TempHarness,
    value: Value,
}
impl Copy {
    fn new() -> Self {
        let temp = TempHarness::new().unwrap();
        let base = "oracle/production-stage-v1";
        let manifest: Value =
            serde_json::from_slice(&fs::read(root().join(base).join("manifest.json")).unwrap())
                .unwrap();
        for name in manifest["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["path"].as_str().unwrap())
            .chain(std::iter::once("manifest.json"))
        {
            let rel = format!("{base}/{name}");
            fs::copy(root().join(&rel), temp.prepare_file(&rel).unwrap()).unwrap();
        }
        let value = serde_json::from_slice(
            &fs::read(root().join("oracle/refinement-sampling-v1.json")).unwrap(),
        )
        .unwrap();
        Self { temp, value }
    }
    fn open(&self) -> Result<(), String> {
        fs::write(
            self.temp
                .prepare_file("oracle/refinement-sampling-v1.json")
                .unwrap(),
            serde_json::to_vec(&self.value).unwrap(),
        )
        .unwrap();
        read_refinement_sampling(self.temp.path(), 256 << 10)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
    fn change(&mut self, change: impl FnOnce(&mut Value)) {
        let run = &mut self.value["runs"][0];
        let mut v: Value = serde_json::from_str(run["record"].as_str().unwrap()).unwrap();
        change(&mut v);
        let text = serde_json::to_string(&v).unwrap();
        run["raw"] = json!({"bytes":text.len(),"sha256":sha256_hex(text.as_bytes())});
        run["record"] = json!(text);
    }
    fn rejects(&self, expected: &str) {
        let e = self.open().unwrap_err();
        assert!(e.contains(expected), "expected {expected}: {e}");
    }
}

#[test]
fn bounded_original_draws_and_operator_corpus_are_readable() {
    let runs = read_refinement_sampling(&root(), 256 << 10).unwrap();
    assert_eq!(runs.len(), 3);
    assert!(runs.iter().all(|r| r.observations.len() == 7));
    assert_eq!(runs[0].observations[0].selected, [3]);
    assert_eq!(runs[0].observations[1].selected, [4]);
    Copy::new().open().unwrap();
}
#[test]
fn missing_swapped_and_relabelled_draws_are_refused_after_rehash() {
    let mut c = Copy::new();
    c.change(|v| {
        v["records"].as_array_mut().unwrap().pop();
    });
    c.rejects("missing draw/probe");
    let mut c = Copy::new();
    c.change(|v| v["records"].as_array_mut().unwrap().swap(0, 1));
    c.rejects("record profile");
    let mut c = Copy::new();
    c.change(|v| v["records"][0]["kind"] = json!("operator"));
    c.rejects("expected growth");
}
#[test]
fn rehashed_sort_selected_eligibility_and_mask_changes_are_refused() {
    for (key, index, expected) in [
        ("indices_before", 1, "pre-sort iota"),
        ("keys_after", 0, "captured stable sort"),
        ("selected", 0, "selected prefix"),
        ("eligible", 0, "eligible count"),
    ] {
        let mut c = Copy::new();
        c.change(|v| v["records"][0][key][index] = json!(0));
        c.rejects(expected);
    }
    let mut c = Copy::new();
    c.change(|v| {
        v["records"][2]["indices_after"]
            .as_array_mut()
            .unwrap()
            .swap(0, 1)
    });
    c.rejects("captured stable sort");
    let mut c = Copy::new();
    c.change(|v| v["records"][3]["mask"][0] = json!(1));
    c.rejects("mask corpus");
}
#[test]
fn weights_nonfinite_profile_words_and_expected_probe_inputs_are_required() {
    for bits in [
        f32::NAN.to_bits(),
        f32::INFINITY.to_bits(),
        (-1.0f32).to_bits(),
    ] {
        let mut c = Copy::new();
        c.change(|v| v["records"][0]["weights_bits"][0] = json!(bits));
        c.rejects("weights finite/nonnegative");
    }
    let mut c = Copy::new();
    c.change(|v| v["records"][2]["weights_bits"][0] = json!(1f32.to_bits()));
    c.rejects("operator weights corpus");
    let mut c = Copy::new();
    c.change(|v| v["records"][0]["weights_bits"][0] = json!(u64::MAX));
    c.rejects("u32 word");
    let mut c = Copy::new();
    c.change(|v| v["records"][0]["seed"] = json!(42));
    c.rejects("record profile");
    let mut c = Copy::new();
    c.change(|v| v["records"][0]["split_opacity_k_bits"] = json!(1f32.to_bits()));
    c.rejects("split opacity");
}
#[test]
fn raw_stage_seed_and_committed_trace_are_bound() {
    let mut c = Copy::new();
    c.value["runs"][0]["record"] = json!("{}");
    c.rejects("raw identity");
    let mut c = Copy::new();
    c.value["stage_manifest_sha256"] = json!("0".repeat(64));
    c.rejects("stage identity");
    let mut c = Copy::new();
    c.value["runs"][0]["frames"][0] = json!(3);
    c.rejects("production frame/count trace");
    let mut c = Copy::new();
    c.value["runs"][0]["valid_counts"][2] = json!(4);
    c.rejects("production frame/count trace");
    let mut c = Copy::new();
    c.value["runs"][0]["setup"]["seed_after"] = json!(7);
    c.rejects("setup seam");
}
#[test]
fn exact_schema_duplicate_json_and_hard_budget_are_required() {
    let mut c = Copy::new();
    c.value["sources"]
        .as_object_mut()
        .unwrap()
        .remove("tools/native-refinement-sampling-golden/backend.cpp");
    c.rejects("missing/unknown object field");
    let mut c = Copy::new();
    c.value["extra"] = json!(1);
    c.rejects("missing/unknown object field");
    let c = Copy::new();
    c.open().unwrap();
    let path = c.temp.path().join("oracle/refinement-sampling-v1.json");
    let raw = fs::read_to_string(&path).unwrap();
    fs::write(&path, raw.replacen('{', "{\"version\":1,", 1)).unwrap();
    assert!(read_refinement_sampling(c.temp.path(), 256 << 10).is_err());
    assert!(read_refinement_sampling(&root(), 1).is_err());
    assert!(read_refinement_sampling(&root(), (256 << 10) + 1).is_err());
}
#[cfg(unix)]
#[test]
fn linked_sampling_observation_is_refused() {
    let c = Copy::new();
    c.open().unwrap();
    let path = c.temp.path().join("oracle/refinement-sampling-v1.json");
    fs::remove_file(&path).unwrap();
    std::os::unix::fs::symlink(root().join("oracle/refinement-sampling-v1.json"), &path).unwrap();
    assert!(
        read_refinement_sampling(c.temp.path(), 256 << 10)
            .unwrap_err()
            .to_string()
            .contains("symlink")
    );
}
