use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use spirula_io::TempHarness;
use spirula_xtask::field_ledger::{check_field_ledger, check_reference_snapshots};
use spirula_xtask::workspace_root;
use std::fs;
use std::path::Path;

const LEDGER: &str = "fixtures/oracle/field-ledger-v1/ledger.json";
const AST: &str = "fixtures/oracle/field-ledger-v1/reference-ast.json";
fn load(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
fn write(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}
struct Copy(TempHarness);
impl Copy {
    fn new() -> Self {
        let temp = TempHarness::new().unwrap();
        let source = workspace_root();
        let ledger = load(&source.join(LEDGER));
        let groups = load(&source.join("tools/s00-oracle/field-ledger-groups.json"));
        let mut paths = vec![
            LEDGER,
            AST,
            "fixtures/oracle/field-ledger-v1/REFERENCE-LICENSE.txt",
            "fixtures/config/catalog.json",
            "tools/s00-oracle/field_ledger.py",
            "tools/s00-oracle/repackage_field_ledger.py",
            "tools/s00-oracle/field-ledger-groups.json",
        ];
        for path in ledger["rust_sources"].as_object().unwrap().keys() {
            paths.push(path);
        }
        for r in ledger["rust_source_reads"].as_array().unwrap() {
            paths.push(r["evidence"].as_str().unwrap());
        }
        for group in groups["groups"].as_array().unwrap() {
            paths.push(group["target"].as_str().unwrap());
        }
        for path in paths {
            let dest = temp.prepare_file(path).unwrap();
            fs::copy(source.join(path), dest).unwrap();
        }
        for quality in ["default", "low", "medium", "high", "ultra"] {
            let relative = format!("fixtures/oracle/seed-config-step-v1/quality/{quality}.json");
            fs::copy(
                source.join(&relative),
                temp.prepare_file(&relative).unwrap(),
            )
            .unwrap();
        }
        Self(temp)
    }
    fn ledger(&self, change: impl FnOnce(&mut Value)) {
        let path = self.0.path().join(LEDGER);
        let mut v = load(&path);
        change(&mut v);
        write(&path, &v);
    }
    fn ast(&self, change: impl FnOnce(&mut Value)) {
        let path = self.0.path().join(AST);
        let mut v = load(&path);
        change(&mut v);
        write(&path, &v);
        let hash = format!("{:x}", Sha256::digest(fs::read(path).unwrap()));
        self.ledger(|v| v["reference_ast_sha256"] = json!(hash));
    }
    fn rejects(&self, expected: &str) {
        let error = check_field_ledger(self.0.path(), &self.0.path().join("fixtures")).unwrap_err();
        assert!(error.contains(expected), "expected {expected}: {error}");
    }
}

#[test]
fn every_field_and_record_has_an_exact_source_assignment() {
    let report = check_field_ledger(&workspace_root(), &workspace_root().join("fixtures")).unwrap();
    assert_eq!(report.fields, 251);
    assert_eq!(report.reference_reads, 2337);
    assert_eq!(report.controls, 155);
    assert_eq!(report.rust_source_reads, 300);
}
#[test]
fn omitted_or_swapped_fields_and_unassigned_reads_are_refused() {
    let c = Copy::new();
    c.ledger(|v| {
        v["fields"].as_array_mut().unwrap().pop();
    });
    c.rejects("missing/extra field");
    let c = Copy::new();
    c.ledger(|v| v["fields"].as_array_mut().unwrap().swap(0, 1));
    c.rejects("order/identity");
    let c = Copy::new();
    c.ledger(|v| v["fields"][0]["references"]["host-behavior"] = json!([]));
    c.rejects("audit");
    let c = Copy::new();
    c.ledger(|v| v["fields"][0]["planned_owner"]["target"] = json!("made-up"));
    c.rejects("target assignment");
}
#[test]
fn crossed_field_stage_and_unknown_ids_cannot_masquerade_as_consumers() {
    let c = Copy::new();
    c.ledger(|v| v["fields"][0]["references"]["host-behavior"][0] = json!("missing"));
    c.rejects("unknown reference");
    let c = Copy::new();
    c.ledger(|v| {
        let id = v["fields"][0]["references"]["host-behavior"][0].clone();
        v["fields"][0]["references"]["admission"]
            .as_array_mut()
            .unwrap()
            .push(id);
    });
    c.rejects("misclassified");
    let c = Copy::new();
    c.ledger(|v| {
        let id = v["fields"][1]["references"]["codec-cli-registration"][0].clone();
        v["fields"][0]["references"]["codec-cli-registration"][0] = id;
    });
    c.rejects("misclassified");
}
#[test]
fn ast_span_hash_path_and_duplicate_id_tampering_fails_after_rehash() {
    let c = Copy::new();
    c.ast(|v| v["references"][0]["expression"]["begin"] = json!(u64::MAX));
    c.rejects("span");
    let c = Copy::new();
    c.ast(|v| v["references"][1]["id"] = v["references"][0]["id"].clone());
    c.rejects("duplicate reference");
    let c = Copy::new();
    c.ast(|v| v["references"][0]["expression"]["text"] = json!("forged"));
    c.rejects("span text");
    let c = Copy::new();
    c.ast(|v| v["controls"][0]["source_sha256"] = json!("wrong"));
    c.rejects("control source/hash");
    let c = Copy::new();
    c.ast(|v| v["references"][0]["conditions"] = json!([{"control":"missing","child_ordinal":0}]));
    c.rejects("unknown control");
    let c = Copy::new();
    c.ast(|v| v["sources"]["../escape"] = v["sources"]["src/app/TrainerCore.cpp"].clone());
    c.rejects("snapshot");
}
#[test]
fn stale_rust_sources_generator_and_observations_are_rejected() {
    let c = Copy::new();
    fs::write(
        c.0.path()
            .join("crates/spirula-train/src/initialization.rs"),
        "changed",
    )
    .unwrap();
    c.rejects("Rust source evidence is stale");
    let c = Copy::new();
    fs::write(
        c.0.path().join("tools/s00-oracle/field_ledger.py"),
        "changed",
    )
    .unwrap();
    c.rejects("generator/group hash");
    let c = Copy::new();
    c.ledger(|v| v["fields"][0]["qualities"]["ultra"] = json!("forged"));
    c.rejects("quality observation");
    let c = Copy::new();
    c.ledger(|v| {
        v["fields"][0]["observed_preset_cases"]
            .as_array_mut()
            .unwrap()
            .pop()
            .map(|_| ())
            .unwrap()
    });
    c.rejects("preset observation");
    let c = Copy::new();
    c.ledger(|v| v["rust_source_reads"][0]["line"] = json!(0));
    c.rejects("Rust source span");
}
#[test]
fn actual_reference_bytes_are_checked_separately_from_self_consistent_snapshots() {
    let c = Copy::new();
    let reference = TempHarness::new().unwrap();
    let ast = load(&c.0.path().join(AST));
    for (path, record) in ast["sources"].as_object().unwrap() {
        fs::write(
            reference.prepare_file(path).unwrap(),
            record["text"].as_str().unwrap(),
        )
        .unwrap();
    }
    check_reference_snapshots(&c.0.path().join("fixtures"), reference.path()).unwrap();
    fs::write(
        reference.path().join("src/app/TrainerCore.cpp"),
        "substituted source",
    )
    .unwrap();
    assert!(
        check_reference_snapshots(&c.0.path().join("fixtures"), reference.path())
            .unwrap_err()
            .contains("differs from validated reference")
    );
}
#[test]
fn no_member_text_search_promotes_same_named_non_train_structs_to_reference_reads() {
    let ast = load(&workspace_root().join(AST));
    let references = ast["references"].as_array().unwrap();
    assert!(
        references
            .iter()
            .all(|r| r["expression"]["path"] != "src/engine/EngineConfig.h")
    );
    // The depth unit setting has codec/resume references but no TrainConfig
    // behavior read in this build. A DatasetConfig field of the same name
    // must not be mistaken for a forwarding path.
    let ledger = load(&workspace_root().join(LEDGER));
    let row = ledger["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["field"] == "depth_unit_scale_factor")
        .unwrap();
    assert!(
        row["references"]["host-behavior"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(row["audit"], "no-direct-host-read-in-profile");
    assert!(row["rust_source_reads"].as_array().unwrap().is_empty());
}

#[test]
fn production_reads_after_test_injection_items_are_kept_and_tests_are_excluded() {
    let ledger = load(&workspace_root().join(LEDGER));
    let reads = ledger["rust_source_reads"].as_array().unwrap();
    for (path, function, field) in [
        (
            "crates/spirula-train/src/optimization.rs",
            "scheduled_adam_options",
            "means_lr",
        ),
        (
            "crates/spirula-train/src/native_batch_policy.rs",
            "resolve_native_train_batch_size",
            "min_renders_per_refine",
        ),
    ] {
        assert!(
            reads
                .iter()
                .any(|r| r["path"] == path && r["function"] == function && r["field"] == field),
            "missing {path} {function} {field}"
        );
    }
    assert!(reads.iter().all(|r| r["function"] != "loss_plan"));
}

#[test]
fn custom_fixture_root_is_audited_and_overbudget_ast_is_rejected_before_parse() {
    let c = Copy::new();
    // Source evidence comes from the workspace, oracle data from the selected
    // fixtures. These roots can differ exactly as SPIRULA_FIXTURES permits.
    check_field_ledger(&workspace_root(), &c.0.path().join("fixtures")).unwrap();
    c.ledger(|v| v["fields"][0]["qualities"]["high"] = json!("mutant"));
    assert!(
        check_field_ledger(&workspace_root(), &c.0.path().join("fixtures"))
            .unwrap_err()
            .contains("quality observation")
    );
    let c = Copy::new();
    fs::OpenOptions::new()
        .write(true)
        .open(c.0.path().join(AST))
        .unwrap()
        .set_len((4 << 20) + 1)
        .unwrap();
    c.rejects("exceeds budget");
}
