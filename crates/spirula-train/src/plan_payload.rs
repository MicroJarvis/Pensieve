//! Checked retained [`TrainPlan`] typed payload (shell + string/Vec capacities).
//!
//! Does not invent allocator/RSS/BTree/Arc overhead, and does not cover
//! plan.validate / digest serialization transient peaks.

use std::mem::size_of;

use spirula_core::{
    CancelToken, ContextKey, DomainError, ErrorCode, option_string_capacity_bytes,
    string_capacity_bytes, unknown_fields_backing_bytes,
};

use crate::plan::{FieldConsumerBinding, TrainPlan};

fn overflow() -> DomainError {
    DomainError::try_new(
        ErrorCode::AllocationFailed,
        "train plan payload byte overflow",
    )
    .expect("message")
    .with_context(ContextKey::Field, "train_plan_bytes")
    .expect("field")
}

fn add(acc: u64, n: u64) -> Result<u64, DomainError> {
    acc.checked_add(n).ok_or_else(overflow)
}

fn usize_bytes(n: usize) -> Result<u64, DomainError> {
    u64::try_from(n).map_err(|_| overflow())
}

fn field_consumers_backing_bytes(
    bindings: &Vec<FieldConsumerBinding>,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let element_bytes = bindings
        .capacity()
        .checked_mul(size_of::<FieldConsumerBinding>())
        .ok_or_else(overflow)?;
    let mut total = usize_bytes(element_bytes)?;
    for (i, binding) in bindings.iter().enumerate() {
        if i.is_multiple_of(8) {
            cancel.check()?;
        }
        total = add(total, string_capacity_bytes(&binding.field)?)?;
        total = add(total, string_capacity_bytes(&binding.role)?)?;
        total = add(total, string_capacity_bytes(&binding.consumer)?)?;
        total = add(total, option_string_capacity_bytes(&binding.resolved)?)?;
    }
    cancel.check()?;
    Ok(total)
}

/// Owned typed payload for a retained [`TrainPlan`].
pub fn train_plan_owned_payload_bytes(
    plan: &TrainPlan,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let mut total = usize_bytes(size_of::<TrainPlan>())?;
    total = add(total, string_capacity_bytes(&plan.digest_version)?)?;
    total = add(total, string_capacity_bytes(&plan.config)?)?;
    total = add(
        total,
        unknown_fields_backing_bytes(&plan.unknown_fields, cancel)?,
    )?;
    total = add(total, string_capacity_bytes(&plan.dataset.dataset_id)?)?;
    total = add(total, string_capacity_bytes(&plan.resolved.primitive)?)?;
    total = add(total, string_capacity_bytes(&plan.resolved.loss)?)?;
    total = add(
        total,
        field_consumers_backing_bytes(&plan.field_consumers, cancel)?,
    )?;
    total = add(total, string_capacity_bytes(&plan.gpu.adapter_name)?)?;
    total = add(total, string_capacity_bytes(&plan.gpu.backend)?)?;
    total = add(total, string_capacity_bytes(&plan.digest)?)?;
    cancel.check()?;
    Ok(total)
}

impl TrainPlan {
    /// Retained owned payload for native owner / formal admission.
    pub fn retained_owned_payload_bytes(&self, cancel: &CancelToken) -> Result<u64, DomainError> {
        train_plan_owned_payload_bytes(self, cancel)
    }
}

/// Live owner metadata with the plan, config, prepared digest and resolution stages.
pub fn native_owner_plan_config_payload_bytes(
    plan: &TrainPlan,
    config: &spirula_core::TrainConfig,
    prepared_digest: &String,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let mut total = train_plan_owned_payload_bytes(plan, cancel)?;
    total = add(total, config.retained_owned_payload_bytes(cancel)?)?;
    total = add(total, string_capacity_bytes(prepared_digest)?)?;
    total = add(
        total,
        crate::reference_admission::resolution_stage_payload_bound(config),
    )?;
    cancel.check()?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::{CancelReason, TrainConfig, UnknownField};

    use crate::plan::{
        DatasetSummary, GpuCapabilitySnapshot, TrainPlanRequest, resolve_train_plan,
    };

    fn resolved_plan() -> TrainPlan {
        let config = TrainConfig {
            num_iterations: 1,
            max_steps: Some(1),
            sh_degree: 1,
            sb_lobes: 0,
            cap_max: 32,
            min_init_fraction: 0.0,
            preallocate_splat_tensors: true,
            quantization_level: 0,
            use_fused_proj_bwd_optim: false,
            progressive_resolution: false,
            progressive_splat_budget: false,
            ..Default::default()
        };
        let request = TrainPlanRequest::new(
            config,
            DatasetSummary {
                dataset_id: "digest".into(),
                train_images: 1,
                eval_images: 0,
                validation_images: 0,
                point_count: 1,
                max_width: 4,
                max_height: 4,
            },
            Some(GpuCapabilitySnapshot::host_test()),
        );
        resolve_train_plan(&request).unwrap()
    }

    #[test]
    fn spare_plan_string_and_unknown_capacity_raise_payload() {
        let cancel = CancelToken::new();
        let mut plan = resolved_plan();
        let base = plan.retained_owned_payload_bytes(&cancel).unwrap();
        let before = plan.config.capacity();
        plan.config.reserve(before + 256);
        let grown = (plan.config.capacity() - before) as u64;
        assert!(grown > 0);
        assert_eq!(
            plan.retained_owned_payload_bytes(&cancel).unwrap() - base,
            grown
        );

        let base = plan.retained_owned_payload_bytes(&cancel).unwrap();
        let before_cap = plan.unknown_fields.capacity();
        plan.unknown_fields.push(UnknownField {
            name: String::new(),
            raw: String::new(),
        });
        plan.unknown_fields.reserve(before_cap.saturating_add(4));
        let after_push = plan.retained_owned_payload_bytes(&cancel).unwrap();
        assert!(after_push > base);
        let name_before = plan.unknown_fields[0].name.capacity();
        plan.unknown_fields[0]
            .name
            .reserve(name_before.saturating_add(48));
        let name_grown = (plan.unknown_fields[0].name.capacity() - name_before) as u64;
        assert!(name_grown > 0);
        assert_eq!(
            plan.retained_owned_payload_bytes(&cancel).unwrap() - after_push,
            name_grown
        );
    }

    #[test]
    fn option_resolved_and_field_consumer_vec_spare_capacity() {
        let cancel = CancelToken::new();
        let mut plan = resolved_plan();
        assert!(!plan.field_consumers.is_empty());
        if plan.field_consumers[0].resolved.is_none() {
            plan.field_consumers[0].resolved = Some(String::new());
        }
        let base = plan.retained_owned_payload_bytes(&cancel).unwrap();
        let resolved = plan.field_consumers[0].resolved.as_mut().unwrap();
        let before = resolved.capacity();
        resolved.reserve(before.saturating_add(64));
        let grown = (resolved.capacity() - before) as u64;
        assert!(grown > 0);
        assert_eq!(
            plan.retained_owned_payload_bytes(&cancel).unwrap() - base,
            grown
        );
        let after_resolved = plan.retained_owned_payload_bytes(&cancel).unwrap();
        let slot_before = plan.field_consumers.capacity();
        plan.field_consumers.reserve(slot_before + 2);
        let slot_grown = ((plan.field_consumers.capacity() - slot_before)
            * size_of::<FieldConsumerBinding>()) as u64;
        assert!(slot_grown > 0);
        assert_eq!(
            plan.retained_owned_payload_bytes(&cancel).unwrap() - after_resolved,
            slot_grown
        );
        plan.field_consumers[0].resolved = None;
        let without = plan.retained_owned_payload_bytes(&cancel).unwrap();
        assert!(without < after_resolved + slot_grown);
    }

    #[test]
    fn owner_plan_config_sums_checked_components() {
        let cancel = CancelToken::new();
        let plan = resolved_plan();
        let config = TrainConfig::default();
        let digest = String::with_capacity(80);
        let total =
            native_owner_plan_config_payload_bytes(&plan, &config, &digest, &cancel).unwrap();
        let expected = plan.retained_owned_payload_bytes(&cancel).unwrap()
            + config.retained_owned_payload_bytes(&cancel).unwrap()
            + digest.capacity() as u64;
        assert_eq!(total, expected);
    }

    #[test]
    fn cancel_rejects_plan_payload() {
        let cancel = CancelToken::new();
        assert!(cancel.request(CancelReason::User));
        let err = resolved_plan()
            .retained_owned_payload_bytes(&cancel)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Canceled);
    }
}
