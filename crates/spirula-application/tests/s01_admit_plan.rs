//! Application-owned S01.2 plan admission against a live GPU when available.

use spirula_application::admit_train_plan;
use spirula_core::{CancelReason, CancelToken, ErrorCode, LoadedTrainConfig};
use spirula_train::{DatasetSummary, PlanBudget};

fn tiny_dataset() -> DatasetSummary {
    DatasetSummary {
        dataset_id: "s01-app-tiny".into(),
        train_images: 1,
        eval_images: 0,
        validation_images: 0,
        point_count: 4,
        max_width: 32,
        max_height: 18,
    }
}

#[test]
fn admit_train_plan_uses_live_gpu_or_skips() {
    let loaded = LoadedTrainConfig::parse(
        r#"{"quality":"medium","num_iterations":2,"max_steps":30000,"preset":"3dgs"}"#,
    )
    .unwrap();
    let cancel = CancelToken::new();
    match admit_train_plan(&loaded, tiny_dataset(), PlanBudget::default(), &cancel) {
        Ok(plan) => {
            assert_ne!(plan.gpu.adapter_name, "host-test");
            assert_eq!(plan.resolved.iterations, 2);
            assert_eq!(plan.resolved.max_steps, 30_000);
            assert!(!plan.gpu.adapter_name.trim().is_empty());
        }
        Err(err) if err.code() == ErrorCode::NoAdapter => {
            if std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_some() {
                panic!("required GPU admit failed: {err:?}");
            }
            eprintln!("skip application GPU admit: {err:?}");
        }
        Err(err) => panic!("unexpected admit failure: {err:?}"),
    }
}

#[test]
fn admit_train_plan_honors_cancel() {
    let loaded = LoadedTrainConfig::parse(r#"{"quality":"low"}"#).unwrap();
    let cancel = CancelToken::new();
    assert!(cancel.request(CancelReason::User));
    let err =
        admit_train_plan(&loaded, tiny_dataset(), PlanBudget::default(), &cancel).unwrap_err();
    assert_eq!(err.code(), ErrorCode::Canceled);
}
