use serde_json::{Value, json};
use spirula_io::TempHarness;
use spirula_io::hash::sha256_hex;
use spirula_io::oracle_manifest::production_rng::check_production_rng;
use std::fs;
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    spirula_io::fixtures::default_fixture_root()
}
fn load(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
struct Copy {
    temp: TempHarness,
    value: Value,
}
impl Copy {
    fn new() -> Self {
        let temp = TempHarness::new().unwrap();
        let source = fixture();
        let manifest = load(&source.join("oracle/production-stage-v1/manifest.json"));
        for relative in manifest["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["path"].as_str().unwrap())
            .chain(std::iter::once("manifest.json"))
        {
            let relative = format!("oracle/production-stage-v1/{relative}");
            fs::copy(
                source.join(&relative),
                temp.prepare_file(&relative).unwrap(),
            )
            .unwrap();
        }
        let value = load(&source.join("oracle/production-rng-v1.json"));
        Self { temp, value }
    }
    fn open(&self) -> Result<(), String> {
        fs::write(
            self.temp
                .prepare_file("oracle/production-rng-v1.json")
                .unwrap(),
            serde_json::to_vec(&self.value).unwrap(),
        )
        .unwrap();
        check_production_rng(self.temp.path(), 512 << 10)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
    fn change(&mut self, run: usize, boundary: usize, change: impl FnOnce(&mut Value)) {
        let snapshot = &mut self.value["runs"][run]["snapshots"][boundary];
        let mut record: Value = serde_json::from_str(snapshot["record"].as_str().unwrap()).unwrap();
        change(&mut record);
        let raw = serde_json::to_string(&record).unwrap();
        snapshot["record"] = json!(raw);
        snapshot["raw"] = json!({"bytes":raw.len(),"sha256":sha256_hex(raw.as_bytes())});
    }
    fn rejects(&self, expected: &str) {
        let error = self.open().unwrap_err();
        assert!(error.contains(expected), "expected {expected}: {error}");
    }
}

#[test]
fn production_session_rng_matches_existing_uniform_sampler_states() {
    let report = check_production_rng(&fixture(), 512 << 10).unwrap();
    assert_eq!(
        (report.runs, report.snapshots, report.continuation_outputs),
        (3, 36, 22464)
    );
    let c = Copy::new();
    c.open().unwrap();
}
#[test]
fn missing_swapped_or_relabelled_boundaries_are_refused() {
    for mode in 0..3 {
        let mut c = Copy::new();
        if mode == 0 {
            c.value["runs"][0]["snapshots"]
                .as_array_mut()
                .unwrap()
                .pop();
            c.rejects("missing production RNG boundary");
        } else if mode == 1 {
            c.value["runs"][0]["snapshots"]
                .as_array_mut()
                .unwrap()
                .swap(2, 3);
            c.rejects("boundary order");
        } else {
            c.change(0, 0, |r| r["boundary"] = json!("after"));
            c.rejects("boundary order");
        }
    }
}
#[test]
fn rehashed_full_state_tampering_is_detected_beyond_the_eight_peeks() {
    let mut c = Copy::new();
    c.change(0, 0, |r| {
        let mut words = r["state"]["rng_state"]
            .as_str()
            .unwrap()
            .split(' ')
            .map(str::to_string)
            .collect::<Vec<_>>();
        words[300] = (words[300].parse::<u64>().unwrap() ^ 0x8000_0000_0000_0000).to_string();
        r["state"]["rng_state"] = json!(words.join(" "));
    });
    c.rejects("production RNG continuation differs");
    let mut c = Copy::new();
    c.change(0, 0, |r| r["state"]["peek"][0] = json!("1"));
    c.rejects("production RNG continuation differs");
}
#[test]
fn epoch_group_schedule_and_cursor_tampering_are_refused_after_rehash() {
    let mut c = Copy::new();
    c.change(0, 9, |r| r["state"]["issued"] = json!(4));
    c.rejects("state scalar mismatch: issued");
    let mut c = Copy::new();
    c.change(0, 9, |r| r["state"]["schedule_cursor"] = json!(4));
    c.rejects("state scalar mismatch: schedule_cursor");
    let mut c = Copy::new();
    c.change(0, 9, |r| {
        r["state"]["groups"][0]["indices"]
            .as_array_mut()
            .unwrap()
            .swap(0, 1)
    });
    c.rejects("production group order differs");
    let mut c = Copy::new();
    c.change(0, 9, |r| {
        r["state"]["schedule"].as_array_mut().unwrap().swap(0, 1)
    });
    c.rejects("schedule differs from Rust");
}
#[test]
fn invalid_rng_word_counts_decimal_encodings_and_zero_state_are_refused() {
    for raw in [
        "0".to_string(),
        vec!["0"; 312].join(" "),
        vec!["18446744073709551616"; 312].join(" "),
        vec!["01"; 312].join(" "),
    ] {
        let mut c = Copy::new();
        c.change(0, 0, |r| r["state"]["rng_state"] = json!(raw));
        assert!(c.open().is_err());
    }
}
#[test]
fn seed_forwarding_actual_frames_and_no_validation_scope_are_required() {
    let mut c = Copy::new();
    c.value["runs"][2]["setup"]["seed_after"] = json!(42);
    c.rejects("seed forwarding mismatch");
    let mut c = Copy::new();
    c.value["runs"][0]["frames"][0] = json!(3);
    c.rejects("consumed frame identity");
    let mut c = Copy::new();
    c.change(0, 0, |r| r["state"]["val_indices"] = json!([0]));
    c.rejects("no-validation profile");
    let mut c = Copy::new();
    c.change(0, 0, |r| r["state"]["deficit_sampling"] = json!(true));
    c.rejects("no-validation profile");
}
#[test]
fn raw_observation_and_stage_identity_are_checked_independently() {
    let mut c = Copy::new();
    c.value["runs"][0]["snapshots"][0]["record"] = json!("{}");
    c.rejects("raw observation identity");
    let mut c = Copy::new();
    c.value["stage_manifest_sha256"] = json!("0".repeat(64));
    c.rejects("stage manifest identity");
    let mut c = Copy::new();
    c.value["origins"]["access_control"]["access"]["sha256"] = json!("0".repeat(64));
    c.rejects("access-control object differs");
}
#[test]
fn exact_sources_inventory_duplicate_json_and_budget_are_required() {
    let mut c = Copy::new();
    c.value["sources"]
        .as_object_mut()
        .unwrap()
        .remove("tools/native-production-rng-golden/data_manager.cpp");
    c.rejects("missing/unknown object field");
    let c = Copy::new();
    c.open().unwrap();
    let path = c.temp.path().join("oracle/production-rng-v1.json");
    let raw = fs::read_to_string(&path).unwrap();
    fs::write(&path, raw.replacen('{', "{\"version\":1,", 1)).unwrap();
    assert!(check_production_rng(c.temp.path(), 512 << 10).is_err());
    assert!(check_production_rng(&fixture(), 1).is_err());
    assert!(check_production_rng(&fixture(), (512 << 10) + 1).is_err());
}
#[cfg(unix)]
#[test]
fn linked_rng_record_is_refused() {
    let c = Copy::new();
    c.open().unwrap();
    let relative = "oracle/production-rng-v1.json";
    fs::remove_file(c.temp.path().join(relative)).unwrap();
    std::os::unix::fs::symlink(fixture().join(relative), c.temp.path().join(relative)).unwrap();
    assert!(
        check_production_rng(c.temp.path(), 512 << 10)
            .unwrap_err()
            .to_string()
            .contains("symlink")
    );
}
