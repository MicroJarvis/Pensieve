//! Formal/owner plan resolve and digest transient admission (FT1).

use std::mem::size_of;

use spirula_core::{
    CancelToken, ContextKey, DomainError, ErrorCode, LoadedTrainConfig, TrainConfig,
    json_parse_payload_bound_bytes, train_config_current_json_peak_bound_bytes,
    train_config_document_parse_bound_bytes, train_config_owned_payload_bytes,
    unknown_fields_backing_bytes,
};
use spirula_gpu::CapabilityId;

use crate::plan::{
    DatasetSummary, GpuCapabilitySnapshot, PlanBudget, TrainPlan, TrainPlanRequest,
    field_consumers_catalog_peak_bytes, field_consumers_catalog_peak_from_resolved,
    resolve_train_plan, unknown_fields_validate_peak_bytes,
};
use crate::plan_payload::train_plan_owned_payload_bytes;

/// Cap allocations that may stay idle between resident steps. The GPU ledger
/// can evict them earlier to fit concurrent resident, transient and migration work.
pub(crate) fn training_idle_gpu_limit(device_budget: u64) -> u64 {
    device_budget / 3
}

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("plan transient")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

fn overflow() -> DomainError {
    err(
        ErrorCode::AllocationFailed,
        "plan_transient_bytes",
        "plan transient byte overflow",
    )
}

fn add(acc: u64, n: u64) -> Result<u64, DomainError> {
    acc.checked_add(n).ok_or_else(overflow)
}

fn usize_bytes(n: usize) -> Result<u64, DomainError> {
    u64::try_from(n).map_err(|_| overflow())
}

fn dataset_summary_clone_peak(
    dataset: &DatasetSummary,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    add(
        usize_bytes(size_of::<DatasetSummary>())?,
        dataset.dataset_id.capacity() as u64,
    )
}

fn resolved_train_options_clone_peak(
    config: &TrainConfig,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let mut total = usize_bytes(size_of::<crate::plan::ResolvedTrainOptions>())?;
    total = add(total, config.primitive.capacity() as u64)?;
    let loss_cap = if config.perceptual_loss.is_empty() {
        4
    } else {
        config.perceptual_loss.capacity() as u64
    };
    total = add(total, loss_cap)?;
    Ok(total)
}

fn resolved_gpu_clone_peak(
    gpu: &GpuCapabilitySnapshot,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let mut total = usize_bytes(size_of::<crate::plan::ResolvedGpuPlan>())?;
    total = add(total, gpu.adapter_name.capacity() as u64)?;
    total = add(total, gpu.backend.as_str().len() as u64)?;
    total = add(total, size_of::<spirula_gpu::AdapterCapabilities>() as u64)?;
    total = add(total, gpu.adapter_name.capacity() as u64)?;
    Ok(total)
}

fn capability_request_peak_bytes(cancel: &CancelToken) -> Result<u64, DomainError> {
    cancel.check()?;
    usize_bytes(CapabilityId::ALL.len() * size_of::<CapabilityId>())
}

fn resolve_train_plan_transient_peak_bytes(
    request: &TrainPlanRequest,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let config_owned = train_config_owned_payload_bytes(&request.config, cancel)?;
    let unknown = unknown_fields_backing_bytes(&request.unknown_fields, cancel)?;
    let json_out = train_config_current_json_peak_bound_bytes(
        &request.config,
        &request.unknown_fields,
        cancel,
    )?;
    let unknown_validate = unknown_fields_validate_peak_bytes(&request.unknown_fields, cancel)?;
    let consumers = field_consumers_catalog_peak_bytes(&request.config, &request.preset, cancel)?;
    let dataset = dataset_summary_clone_peak(&request.dataset, cancel)?;
    let resolved = resolved_train_options_clone_peak(&request.config, cancel)?;
    let gpu = request
        .gpu
        .as_ref()
        .map(|g| resolved_gpu_clone_peak(g, cancel))
        .transpose()?
        .unwrap_or(0);
    let negotiate = capability_request_peak_bytes(cancel)?;
    let budget = usize_bytes(size_of::<PlanBudget>())?;
    let digest_sort = (request.unknown_fields.len() as u64)
        .checked_mul(size_of::<usize>() as u64)
        .ok_or_else(overflow)?;
    const DIGEST_HEX: u64 = 64;
    let plan_shell = usize_bytes(size_of::<TrainPlan>())?;
    let preset = request.preset.capacity() as u64;
    let mut peak = config_owned;
    peak = add(peak, unknown)?;
    peak = add(peak, json_out)?;
    peak = add(peak, unknown_validate)?;
    peak = add(peak, consumers)?;
    peak = add(peak, dataset)?;
    peak = add(peak, resolved)?;
    peak = add(peak, gpu)?;
    peak = add(peak, negotiate)?;
    peak = add(peak, budget)?;
    peak = add(peak, digest_sort)?;
    peak = add(peak, DIGEST_HEX)?;
    peak = add(peak, plan_shell)?;
    peak = add(peak, preset)?;
    peak = add(peak, crate::plan::TRAIN_PLAN_DIGEST_VERSION.len() as u64)?;
    cancel.check()?;
    Ok(peak)
}

fn staged_config_json_validation_peak(
    config: &TrainConfig,
    unknown: &[spirula_core::UnknownField],
    available: u64,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let json_peak = train_config_current_json_peak_bound_bytes(config, unknown, cancel)?;
    if json_peak > available {
        return Err(err(
            ErrorCode::AllocationFailed,
            "plan_transient_bytes",
            format!("config serialization peak {json_peak} exceeds host remainder {available}"),
        ));
    }
    let json = config.to_current_json()?;
    if (json.capacity() as u64) > json_peak {
        return Err(err(
            ErrorCode::AllocationFailed,
            "plan_transient_bytes",
            format!(
                "config json capacity {} exceeds pre-admitted peak {json_peak}",
                json.capacity()
            ),
        ));
    }
    let parse_peak = json_parse_payload_bound_bytes(&json, cancel)?;
    Ok(json_peak.max(add(json.capacity() as u64, parse_peak)?))
}

/// Resolve a plan while admitting inspectable resolve/digest transients against
/// `host_budget_bytes`. Digests match historical [`TrainPlan::compute_digest`].
pub fn resolve_train_plan_budgeted(
    request: &TrainPlanRequest,
    host_budget_bytes: u64,
    cancel: &CancelToken,
) -> Result<TrainPlan, DomainError> {
    cancel.check()?;
    if request.materialize_strategy {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "plan_transient_bytes",
            "budgeted plan resolve requires an already materialized TrainConfig; enable materialize_strategy only on the legacy resolve path",
        ));
    }
    let unknown = unknown_fields_backing_bytes(&request.unknown_fields, cancel)?;
    let config_live = request.config.retained_owned_payload_bytes(cancel)?;
    let pre_live = add(config_live, unknown)?;
    if pre_live > host_budget_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "plan_transient_bytes",
            format!(
                "plan resolve live config/unknown {pre_live} exceeds host remainder {host_budget_bytes}"
            ),
        ));
    }
    let staged = staged_config_json_validation_peak(
        &request.config,
        &request.unknown_fields,
        host_budget_bytes - pre_live,
        cancel,
    )?;
    let transient_peak = resolve_train_plan_transient_peak_bytes(request, cancel)?;
    let pre = add(add(pre_live, staged)?, transient_peak)?;
    if pre > host_budget_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "plan_transient_bytes",
            format!(
                "plan resolve transient peak {pre} (staged json {staged} + resolve {transient_peak}) with live {pre_live} exceeds host remainder {host_budget_bytes}",
            ),
        ));
    }
    cancel.check()?;
    let plan = resolve_train_plan(request)?;
    cancel.check()?;
    let retained = train_plan_owned_payload_bytes(&plan, cancel)?;
    let retained_with_live = add(pre_live, retained)?;
    if retained_with_live > host_budget_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "plan_transient_bytes",
            format!(
                "retained train plan payload {retained} with live material {pre_live} exceeds host remainder {host_budget_bytes}"
            ),
        ));
    }
    cancel.check()?;
    Ok(plan)
}

/// Admit digest verification scratch, then verify.
pub fn admit_plan_digest_verify(
    plan: &TrainPlan,
    host_budget_bytes: u64,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    let need = plan.digest_verify_scratch_bytes(cancel)?;
    if need > host_budget_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "plan_transient_bytes",
            format!("plan digest verify scratch {need} exceeds host remainder {host_budget_bytes}"),
        ));
    }
    plan.verify_digest()?;
    cancel.check()?;
    Ok(())
}

/// Admit plan validation / config re-parse peaks, then integrity checks.
pub fn admit_plan_loaded_validation(
    plan: &TrainPlan,
    host_budget_bytes: u64,
    cancel: &CancelToken,
) -> Result<LoadedTrainConfig, DomainError> {
    cancel.check()?;
    let need = plan_loaded_validation_scratch_bytes(plan, cancel)?;
    if need > host_budget_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "plan_transient_bytes",
            format!(
                "plan loaded validation scratch {need} exceeds host remainder {host_budget_bytes}"
            ),
        ));
    }
    let parse_budget = train_config_document_parse_bound_bytes(&plan.config, cancel)?;
    crate::plan::validate_loaded_plan(plan)?;
    let loaded =
        LoadedTrainConfig::parse_budgeted(&plan.config, parse_budget, cancel).map_err(|e| {
            err(
                e.code(),
                "plan.config",
                format!("admitted plan config parse failed: {e}"),
            )
        })?;
    cancel.check()?;
    Ok(loaded)
}

/// Plan integrity scratch before model construction. Digest and loaded-config
/// admission use this conservative combined bound; retained owners are separate.
pub fn native_owner_plan_integrity_scratch_bytes(
    plan: &TrainPlan,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    add(
        plan.digest_verify_scratch_bytes(cancel)?,
        plan_loaded_validation_scratch_bytes(plan, cancel)?,
    )
}

pub(crate) fn plan_loaded_validation_scratch_bytes(
    plan: &TrainPlan,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let parse = train_config_document_parse_bound_bytes(&plan.config, cancel)?;
    let preset = plan
        .field_consumers
        .iter()
        .find(|b| b.field == "preset")
        .and_then(|b| b.resolved.as_deref())
        .unwrap_or("3dgs");
    let consumers = field_consumers_catalog_peak_from_resolved(&plan.resolved, preset, cancel)?;
    let mut peak = add(parse, consumers)?;
    peak = add(peak, json_parse_payload_bound_bytes(&plan.config, cancel)?)?;
    peak = add(
        peak,
        unknown_fields_validate_peak_bytes(&plan.unknown_fields, cancel)?,
    )?;
    peak = add(peak, plan.config.len() as u64)?;
    peak = add(peak, size_of::<crate::plan::ResolvedTrainOptions>() as u64)?;
    peak = add(peak, plan.resolved.primitive.capacity() as u64)?;
    peak = add(peak, plan.resolved.loss.capacity() as u64)?;
    peak = add(peak, preset.len() as u64)?;
    peak = add(peak, plan.config.len() as u64)?;
    Ok(peak)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::TrainConfig;

    use crate::plan::{GpuCapabilitySnapshot, TrainPlanRequest};

    #[test]
    fn budgeted_resolve_rejects_materialize_strategy() {
        let mut request = TrainPlanRequest::new(TrainConfig::default(), dataset_fixture(), None);
        request.materialize_strategy = true;
        let err = resolve_train_plan_budgeted(&request, u64::MAX, &CancelToken::new()).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
    }

    #[test]
    fn budgeted_resolve_rejects_transient_peak_before_allocate() {
        let config = TrainConfig {
            num_iterations: 2,
            max_steps: Some(30_000),
            sh_degree: 1,
            cap_max: 32,
            ..TrainConfig::default()
        };
        let dataset = dataset_fixture();
        let gpu = GpuCapabilitySnapshot::host_test();
        let mut request = TrainPlanRequest::new(config, dataset, Some(gpu));
        request.materialize_strategy = false;
        request.allow_synthetic_gpu = true;
        let cancel = CancelToken::new();
        let unknown = unknown_fields_backing_bytes(&request.unknown_fields, &cancel).unwrap();
        let live = request
            .config
            .retained_owned_payload_bytes(&cancel)
            .unwrap();
        let peak = resolve_train_plan_transient_peak_bytes(&request, &cancel).unwrap();
        let staged = staged_config_json_validation_peak(
            &request.config,
            &request.unknown_fields,
            u64::MAX,
            &cancel,
        )
        .unwrap();
        let budget = add(add(live, unknown).unwrap(), add(staged, peak).unwrap()).unwrap() - 1;
        let err = resolve_train_plan_budgeted(&request, budget, &cancel).unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert!(
            err.message().contains("transient peak"),
            "{}",
            err.message()
        );
    }

    #[test]
    fn budgeted_resolve_preserves_historical_digest() {
        let config = TrainConfig {
            num_iterations: 2,
            max_steps: Some(30_000),
            sh_degree: 1,
            cap_max: 32,
            use_ppisp: false,
            use_bilateral_grid: false,
            use_bilateral_grid_for_geometry: false,
            quantization_level: 0,
            use_fused_proj_bwd_optim: false,
            progressive_splat_budget: false,
            noise_lr: 0.0,
            noise_lr_final: 0.0,
            refine_every: 0,
            steps_per_save: 0,
            ..TrainConfig::default()
        };
        let dataset = dataset_fixture();
        let gpu = GpuCapabilitySnapshot::host_test();
        let mut request = TrainPlanRequest::new(config, dataset, Some(gpu));
        request.materialize_strategy = false;
        request.allow_synthetic_gpu = true;
        let cancel = CancelToken::new();
        let legacy = resolve_train_plan(&request).unwrap();
        let budgeted = resolve_train_plan_budgeted(&request, u64::MAX, &cancel).unwrap();
        assert_eq!(budgeted.digest, legacy.digest);
        assert_eq!(budgeted.compute_digest().unwrap(), legacy.digest);
    }

    fn dataset_fixture() -> DatasetSummary {
        DatasetSummary {
            dataset_id: "digest-fixture".into(),
            train_images: 4,
            eval_images: 1,
            validation_images: 0,
            point_count: 8,
            max_width: 16,
            max_height: 16,
        }
    }
}
