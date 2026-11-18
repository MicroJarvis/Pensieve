use std::fs;

use spirula_core::{CancelReason, CancelToken, ErrorCode, train_config_document_parse_bound_bytes};
use spirula_io::{load_train_config, load_train_config_budgeted_cancel};

fn fixtures() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

#[test]
fn bounded_loader_refuses_tight_total_budget() {
    let path = fixtures().join("checkpoints/tiny-run/config.json");
    let meta = fs::metadata(&path).unwrap();
    let cancel = CancelToken::new();
    let text = fs::read_to_string(&path).unwrap();
    let parse_need = train_config_document_parse_bound_bytes(&text, &cancel).unwrap();
    let total = meta.len() + parse_need.saturating_sub(1);
    let err = load_train_config_budgeted_cancel(&path, total, &cancel).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
}

#[test]
fn bounded_loader_exact_budget_roundtrip() {
    let path = fixtures().join("checkpoints/tiny-run/config.json");
    let cancel = CancelToken::new();
    let text = fs::read_to_string(&path).unwrap();
    let parse_need = train_config_document_parse_bound_bytes(&text, &cancel).unwrap();
    let meta = fs::metadata(&path).unwrap();
    let budget = meta.len() + parse_need;
    let loaded = load_train_config_budgeted_cancel(&path, budget, &cancel).unwrap();
    let baseline = load_train_config(&path).unwrap();
    assert!(loaded.config.same_values(&baseline.config));
    assert_eq!(loaded.unknown_fields(), baseline.unknown_fields());
}

#[test]
fn bounded_loader_cancel_before_read() {
    let path = fixtures().join("checkpoints/tiny-run/config.json");
    let cancel = CancelToken::new();
    assert!(cancel.request(CancelReason::User));
    let err = load_train_config_budgeted_cancel(&path, u64::MAX, &cancel).unwrap_err();
    assert_eq!(err.code(), ErrorCode::Canceled);
}
