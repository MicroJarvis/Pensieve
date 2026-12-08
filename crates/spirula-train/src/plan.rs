//! Capability-validated executable training plan (P5-F08).
//!
//! The plan is a business-layer value. It consumes the compatibility config,
//! a dataset summary, and portable GPU capability values; no `wgpu` type is
//! exposed here. Compatibility fields stay in the canonical payload, while
//! only explicitly resolved fields are executable behavior.

use std::collections::BTreeSet;
use std::io::Write;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use spirula_core::{
    CancelToken, ContextKey, DomainError, ErrorCode, JsonKind, JsonNumber, LoadedTrainConfig,
    TRAIN_CONFIG_FIELDS, TrainConfig, UnknownField, json_parse_payload_bound_bytes, parse_json,
};
use spirula_gpu::{
    AdapterCapabilities, AdapterClass, AdapterIdentity, AdapterLimits, BackendKind, CapabilityId,
    CapabilityRequest, DeviceOpenReport, FeatureBits, FieldAvailability, LimitFloor, negotiate,
};

use crate::strategy::expand_train_config;

pub const TRAIN_PLAN_SCHEMA_VERSION: u64 = 6;
pub const TRAIN_PLAN_DIGEST_VERSION: &str = "sha256-canonical-json-v1";
/// Schema 6: default SH0/f64 step owners plus signed native-init layout facts.
pub const TRAIN_PLAN_MEMORY_CONTRACT: &str = "existing-sh0-gpu-loss-native-init-v4";
const HISTORICAL_GPU_LOSS_MEMORY_CONTRACT: &str = "existing-sh0-gpu-loss-snapshot-v3";
const HISTORICAL_CONFIGURED_MEMORY_CONTRACT: &str = "existing-sh0-configured-loss-snapshot-v2";
const HISTORICAL_STEP_MEMORY_CONTRACT: &str = "existing-sh0-step-payload-v1";

fn error(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("nonempty train plan error")
        .with_context(ContextKey::Field, field)
        .expect("field context")
}

fn no_gpu(message: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::NoAdapter, message)
        .expect("nonempty gpu error")
        .with_context(ContextKey::Field, "gpu")
        .expect("gpu field")
}

/// Dataset facts needed by planning. It intentionally contains no parsed IO
/// object or image buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetSummary {
    pub dataset_id: String,
    pub train_images: u64,
    pub eval_images: u64,
    pub validation_images: u64,
    pub point_count: u64,
    pub max_width: u32,
    pub max_height: u32,
}

impl DatasetSummary {
    pub fn validate(&self) -> Result<(), DomainError> {
        if self.dataset_id.trim().is_empty() {
            return Err(error(
                ErrorCode::InvalidArgument,
                "dataset_id",
                "dataset id is empty",
            ));
        }
        if self.train_images == 0 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "train_images",
                "train split is empty",
            ));
        }
        if self.max_width == 0 || self.max_height == 0 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "image_size",
                "dataset dimensions must be positive",
            ));
        }
        Ok(())
    }
}

/// Portable GPU facts copied from the narrow `spirula-gpu` capability surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuCapabilitySnapshot {
    pub adapter_name: String,
    pub backend: BackendKind,
    pub features: FeatureBits,
    pub limits: AdapterLimits,
}

impl GpuCapabilitySnapshot {
    pub fn from_adapter(adapter: &AdapterCapabilities) -> Self {
        Self {
            adapter_name: adapter.identity.name.clone(),
            backend: adapter.identity.backend,
            features: adapter.features,
            limits: adapter.limits,
        }
    }

    /// Narrow capability copy from a live device open report. Production
    /// planning must use this (or [`Self::from_adapter`] on a real adapter),
    /// never [`Self::host_test`].
    pub fn from_device_report(report: &DeviceOpenReport) -> Self {
        Self {
            adapter_name: report.adapter.identity.name.clone(),
            backend: report.backend,
            features: report.enabled_features,
            limits: AdapterLimits {
                max_buffer_size: report.device_limits.max_buffer_size,
                max_storage_buffers_per_shader_stage: report
                    .device_limits
                    .max_storage_buffers_per_shader_stage,
                max_compute_workgroup_storage_size: report
                    .device_limits
                    .max_compute_workgroup_storage_size,
            },
        }
    }

    /// Synthetic capability for unit tests only. Production `run_gpu_dataset`
    /// and application training paths must not call this.
    pub fn host_test() -> Self {
        Self {
            adapter_name: "host-test".into(),
            backend: BackendKind::Noop,
            features: FeatureBits::default(),
            limits: AdapterLimits {
                max_buffer_size: 1 << 30,
                max_storage_buffers_per_shader_stage: 8,
                max_compute_workgroup_storage_size: 16_384,
            },
        }
    }

    pub fn is_synthetic_host_test(&self) -> bool {
        self.adapter_name == "host-test" && self.backend == BackendKind::Noop
    }

    fn as_adapter(&self) -> AdapterCapabilities {
        AdapterCapabilities {
            identity: AdapterIdentity {
                index: 0,
                name: self.adapter_name.clone(),
                backend: self.backend,
                class: AdapterClass::Other,
                vendor: 0,
                device: 0,
                driver: String::new(),
                driver_info: String::new(),
                dedicated_vram_bytes: FieldAvailability::Unavailable {
                    reason: "plan snapshot",
                },
                uuid: FieldAvailability::Unavailable {
                    reason: "plan snapshot",
                },
            },
            features: self.features,
            limits: self.limits,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanBudget {
    pub host_bytes: u64,
    pub device_bytes: u64,
}

/// Checked payload bounds for the existing SH0 step, split by owner/lifetime.
/// Loader cache/decode, parsed inputs, growth, higher SH and snapshot encoding
/// are outside this scope; typed snapshots are included in current plans.
/// Runtime steps also charge actual Vec capacities.
/// Historical plans expose their frozen estimator for compatibility only.
///
/// Schema 6 adds [`Self::native_initialization_peak_bytes`] /
/// [`Self::native_retained_payload_bytes`] as **independent** native-init facts.
/// They are not folded into [`Self::host_peak_bytes`]: the default SH0/f64 worker
/// and the opt-in native owner are mutually exclusive execution paths, so their
/// payloads must not be summed, and native retained must not replace still-live
/// legacy parameter/moment accounting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanMemoryBreakdown {
    pub model_parameter_bytes: u64,
    pub sh_bytes: u64,
    pub adam_bytes: u64,
    pub image_bytes: u64,
    pub supervision_bytes: u64,
    pub sort_pair_bytes: u64,
    pub forward_state_bytes: u64,
    pub growth_migration_bytes: u64,
    pub snapshot_bytes: u64,
    pub host_peak_bytes: u64,
    pub device_peak_bytes: u64,
    /// Per-buffer requirement, separate from simultaneous GPU buffers/staging.
    pub max_buffer_bytes: u64,
    pub gradient_bytes: u64,
    pub request_bytes: u64,
    pub optimizer_update_bytes: u64,
    pub render_forward_host_peak_bytes: u64,
    pub render_backward_host_peak_bytes: u64,
    /// Allocation-free native init peak from [`crate::ReferenceModelLayout`].
    /// Zero on historical schema ≤5 breakdowns.
    pub native_initialization_peak_bytes: u64,
    /// Native retained SoA payload; exact with owner storage when schema 6.
    pub native_retained_payload_bytes: u64,
}

/// Signed native initialization layout facts for schema 6 plans.
///
/// These mirror [`crate::ReferenceModelLayout`] / [`crate::SeedLayout`] before any
/// large allocation. Equal-K bases (SH2/SB0 vs SH0/SB4) stay distinct via SH/SB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeInitPlanFacts {
    pub source_count: u64,
    pub distinct_count: u64,
    pub count: u64,
    pub capacity: u64,
    pub sh_degree: u32,
    pub sb_lobes: u32,
    pub initialization_peak_bytes: u64,
    pub retained_payload_bytes: u64,
}

impl NativeInitPlanFacts {
    /// Allocation-free layout from dataset source count and effective config.
    /// Empty clouds stay zeroed: native production init still rejects them.
    pub fn for_dataset(
        dataset: &DatasetSummary,
        config: &TrainConfig,
    ) -> Result<Self, DomainError> {
        if dataset.point_count == 0 {
            return Ok(Self {
                source_count: 0,
                distinct_count: 0,
                count: 0,
                capacity: 0,
                sh_degree: u32::try_from(config.sh_degree).map_err(|_| {
                    error(
                        ErrorCode::ValueOutOfRange,
                        "sh_degree",
                        "sh_degree exceeds u32",
                    )
                })?,
                sb_lobes: u32::try_from(config.sb_lobes).map_err(|_| {
                    error(
                        ErrorCode::ValueOutOfRange,
                        "sb_lobes",
                        "sb_lobes exceeds u32",
                    )
                })?,
                initialization_peak_bytes: 0,
                retained_payload_bytes: 0,
            });
        }
        let source = usize::try_from(dataset.point_count).map_err(|_| {
            error(
                ErrorCode::ValueOutOfRange,
                "point_count",
                "point_count exceeds addressable source range",
            )
        })?;
        let layout = crate::ReferenceModelLayout::for_points(source, config)?;
        Ok(Self {
            source_count: layout.source_count() as u64,
            distinct_count: layout.distinct_count() as u64,
            count: layout.count() as u64,
            capacity: layout.capacity() as u64,
            sh_degree: layout.basis().sh_degree(),
            sb_lobes: layout.basis().sb_lobes(),
            initialization_peak_bytes: layout.initialization_peak_bytes(),
            retained_payload_bytes: layout.storage_payload_bytes(),
        })
    }

    pub fn matches_layout(self, layout: crate::ReferenceModelLayout) -> bool {
        self.source_count == layout.source_count() as u64
            && self.distinct_count == layout.distinct_count() as u64
            && self.count == layout.count() as u64
            && self.capacity == layout.capacity() as u64
            && self.sh_degree == layout.basis().sh_degree()
            && self.sb_lobes == layout.basis().sb_lobes()
            && self.initialization_peak_bytes == layout.initialization_peak_bytes()
            && self.retained_payload_bytes == layout.storage_payload_bytes()
    }
}

impl PlanMemoryBreakdown {
    fn add(values: &[u64], field: &'static str) -> Result<u64, DomainError> {
        values.iter().try_fold(0_u64, |total, value| {
            total.checked_add(*value).ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    field,
                    "memory estimate overflow",
                )
            })
        })
    }
}

impl Default for PlanBudget {
    fn default() -> Self {
        Self {
            host_bytes: 2 << 30,
            device_bytes: 1 << 30,
        }
    }
}

impl PlanBudget {
    fn validate(&self) -> Result<(), DomainError> {
        if self.host_bytes == 0 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "host budget must be greater than zero",
            ));
        }
        if self.device_bytes == 0 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "device_bytes",
                "device budget must be greater than zero",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct TrainPlanRequest {
    pub config: TrainConfig,
    pub unknown_fields: Vec<UnknownField>,
    pub dataset: DatasetSummary,
    pub gpu: Option<GpuCapabilitySnapshot>,
    pub budget: PlanBudget,
    /// Named preset (`3dgs`, …). Consumed when [`Self::materialize_strategy`] is set.
    pub preset: String,
    /// Document/CLI fields that macros must not overwrite.
    pub explicit_fields: BTreeSet<String>,
    /// Run preset → macros before admission (S01.1).
    pub materialize_strategy: bool,
    /// When false, reject synthetic [`GpuCapabilitySnapshot::host_test`].
    pub allow_synthetic_gpu: bool,
}

impl TrainPlanRequest {
    pub fn new(
        config: TrainConfig,
        dataset: DatasetSummary,
        gpu: Option<GpuCapabilitySnapshot>,
    ) -> Self {
        Self {
            config,
            unknown_fields: Vec::new(),
            dataset,
            gpu,
            budget: PlanBudget::default(),
            preset: "3dgs".into(),
            explicit_fields: BTreeSet::new(),
            // Callers that build a final TrainConfig (tests / short runs) skip
            // re-expansion; use from_loaded_config / strategy helpers to expand.
            materialize_strategy: false,
            allow_synthetic_gpu: true,
        }
    }

    /// Build a request from the compatibility document, retaining unknown
    /// root fields in the plan payload and digest.
    pub fn from_loaded_config(
        loaded: &LoadedTrainConfig,
        dataset: DatasetSummary,
        gpu: Option<GpuCapabilitySnapshot>,
    ) -> Self {
        let mut unknown_fields = loaded.unknown_fields();
        let preset = take_preset_unknown(&mut unknown_fields).unwrap_or_else(|| "3dgs".into());
        Self {
            config: loaded.config.clone(),
            unknown_fields,
            dataset,
            gpu,
            budget: PlanBudget::default(),
            preset,
            explicit_fields: loaded.explicit_field_names(),
            materialize_strategy: true,
            allow_synthetic_gpu: false,
        }
    }

    pub fn with_production_gpu_guard(mut self) -> Self {
        self.allow_synthetic_gpu = false;
        self
    }
}

fn take_preset_unknown(fields: &mut Vec<UnknownField>) -> Option<String> {
    let index = fields.iter().position(|field| field.name == "preset")?;
    let raw = fields.remove(index).raw;
    let value = parse_json(&raw).ok()?;
    match value.kind {
        JsonKind::String(text) => Some(text),
        // Keep the field out of the compatibility payload only after routing
        // it through the strategy resolver. A valid non-string JSON value must
        // fail admission instead of silently falling back to the default.
        _ => Some("__invalid_preset_type__".into()),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedTrainOptions {
    pub primitive: String,
    pub sh_degree: u32,
    /// Training termination horizon from `num_iterations` only.
    pub iterations: u64,
    /// LR / schedule time domain from `max_steps`, defaulting to `num_iterations`
    /// when unset. Must not be conflated with [`Self::iterations`].
    pub max_steps: u64,
    pub eval_interval: u64,
    pub train_split_percent: u32,
    pub validation_split_percent: u32,
    pub max_splats: u64,
    pub max_train_batch_size: u64,
    pub loss: String,
}

/// Per-field binding from compatibility config to the actual plan consumer.
/// Retained fields stay in the config payload without claiming execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldConsumerBinding {
    pub field: String,
    /// `executable`, `admission_resolved`, `planned`, or `retained_compat`.
    pub role: String,
    pub consumer: String,
    pub resolved: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedGpuPlan {
    pub adapter_name: String,
    pub backend: String,
    pub subgroup: bool,
    pub shader_f16: bool,
    pub timestamp_query: bool,
    pub float32_atomic_add: bool,
    pub max_buffer_size: u64,
    pub max_storage_buffers_per_shader_stage: u32,
    pub max_compute_workgroup_storage_size: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainPlan {
    format: PlanFormat,
    pub schema_version: u64,
    pub digest_version: String,
    pub config: String,
    pub unknown_fields: Vec<UnknownField>,
    pub dataset: DatasetSummary,
    pub resolved: ResolvedTrainOptions,
    pub field_consumers: Vec<FieldConsumerBinding>,
    pub gpu: ResolvedGpuPlan,
    pub budget: PlanBudget,
    pub required_device_bytes: u64,
    /// Present only on schema 6+; historical plans keep `None`.
    native_init: Option<NativeInitPlanFacts>,
    pub digest: String,
}

// Three incompatible writers used schema 1. Keep the decoded family private so
// mutating public fields cannot silently switch its signed payload layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlanFormat {
    LegacyV1,
    StrategyInitialV1,
    StrategyV1,
    BudgetV2,
    StepV3,
    ConfiguredV4,
    /// Frozen schema-5 GPU-loss/snapshot estimator without native-init facts.
    GpuLossV5,
    CurrentV6,
}

impl PlanFormat {
    fn schema_version(self) -> u64 {
        match self {
            Self::LegacyV1 | Self::StrategyInitialV1 | Self::StrategyV1 => 1,
            Self::BudgetV2 => 2,
            Self::StepV3 => 3,
            Self::ConfiguredV4 => 4,
            Self::GpuLossV5 => 5,
            Self::CurrentV6 => TRAIN_PLAN_SCHEMA_VERSION,
        }
    }

    fn read(schema: u64, object: &Map<String, Value>) -> Result<Self, DomainError> {
        let expected_contract = match schema {
            3 => Some(HISTORICAL_STEP_MEMORY_CONTRACT),
            4 => Some(HISTORICAL_CONFIGURED_MEMORY_CONTRACT),
            5 => Some(HISTORICAL_GPU_LOSS_MEMORY_CONTRACT),
            TRAIN_PLAN_SCHEMA_VERSION => Some(TRAIN_PLAN_MEMORY_CONTRACT),
            _ => None,
        };
        if expected_contract.is_some()
            && object.get("memory_contract").and_then(Value::as_str) != expected_contract
        {
            return Err(error(
                ErrorCode::UnsupportedVersion,
                "memory_contract",
                "unsupported or missing training memory contract",
            ));
        }
        let ledger = object.contains_key("field_consumers");
        let max_steps = object
            .get("resolved")
            .and_then(Value::as_object)
            .is_some_and(|resolved| resolved.contains_key("max_steps"));
        match (schema, ledger, max_steps) {
            (1, false, false) => Ok(Self::LegacyV1),
            (1, true, true) => Ok(Self::StrategyV1),
            (2, true, true) => Ok(Self::BudgetV2),
            (3, true, true) => Ok(Self::StepV3),
            (4, true, true) => Ok(Self::ConfiguredV4),
            (5, true, true) => Ok(Self::GpuLossV5),
            (TRAIN_PLAN_SCHEMA_VERSION, true, true) => Ok(Self::CurrentV6),
            (1 | 2 | 3 | 4 | 5 | TRAIN_PLAN_SCHEMA_VERSION, _, _) => Err(error(
                ErrorCode::MalformedRecord,
                "plan_layout",
                "plan contains incomplete strategy fields",
            )),
            _ => Err(error(
                ErrorCode::UnsupportedVersion,
                "schema_version",
                "unsupported train plan version",
            )),
        }
    }
}

/// Resolve compatibility config into an executable, capability-checked plan.
///
/// A successful plan admits a strategy; it does **not** claim the run is
/// trainable end-to-end (S02–S11 still own execution consumers).
pub fn resolve_train_plan(request: &TrainPlanRequest) -> Result<TrainPlan, DomainError> {
    request.dataset.validate()?;
    let config = if request.materialize_strategy {
        expand_train_config(
            request.config.clone(),
            &request.preset,
            &request.explicit_fields,
        )?
    } else {
        request.config.clone()
    };
    crate::reference_admission::validate_reference_training_options(&config)?;
    // Resolve plan-owned unsupported combinations before the compatibility
    // writer reports a generic closed-choice error for the same field.
    validate_numeric_and_combinations(&config)?;
    config.validate()?;
    validate_nonfinite_config(&config)?;
    request.budget.validate()?;
    validate_unknown_fields(&request.unknown_fields)?;
    let resolved = resolve_options(&config)?;
    let field_consumers = build_current_field_consumers(&config, &resolved, &request.preset);
    let native_init = NativeInitPlanFacts::for_dataset(&request.dataset, &config)?;
    let memory = estimate_memory(&request.dataset, &resolved, &config)?;
    if memory.host_peak_bytes > request.budget.host_bytes {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "host_bytes",
            format!(
                "estimated host peak {} exceeds budget {}",
                memory.host_peak_bytes, request.budget.host_bytes
            ),
        ));
    }
    // Native init is opt-in and exclusive of the default SH0/f64 step path.
    // Schema 6 signs its peak/retained facts for later owner equality checks,
    // but does not gate default resolve on them: large cap/preallocate native
    // peaks must not reject plans that only run the legacy worker under the
    // same PlanBudget.host_bytes. admit_native_production_layout enforces the
    // native budget against the caller allowance (and plan.budget).
    if memory.device_peak_bytes > request.budget.device_bytes {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "device_bytes",
            format!(
                "estimated device peak {} exceeds budget {}",
                memory.device_peak_bytes, request.budget.device_bytes
            ),
        ));
    }
    let gpu = request
        .gpu
        .as_ref()
        .ok_or_else(|| no_gpu("no GPU capability snapshot was supplied"))?;
    if !request.allow_synthetic_gpu && gpu.is_synthetic_host_test() {
        return Err(no_gpu(
            "synthetic host_test capability is not admitted for production planning",
        ));
    }
    if gpu.adapter_name.trim().is_empty() {
        return Err(no_gpu(
            "GPU capability snapshot is missing adapter identity",
        ));
    }
    let required = LimitFloor {
        max_buffer_size: Some(memory.max_buffer_bytes),
        max_storage_buffers_per_shader_stage: Some(4),
        max_compute_workgroup_storage_size: None,
    };
    let capability_request = CapabilityRequest {
        required_features: Vec::<CapabilityId>::new(),
        optional_features: CapabilityId::ALL.to_vec(),
        required_min_limits: required,
        optional_desired_limits: LimitFloor::default(),
        prefer_staged_reduce_fallback: true,
    };
    let negotiated = negotiate(&gpu.as_adapter(), &capability_request)?;
    let resolved_gpu = ResolvedGpuPlan {
        adapter_name: gpu.adapter_name.clone(),
        backend: gpu.backend.as_str().to_owned(),
        subgroup: matches!(
            negotiated.subgroup,
            spirula_gpu::SubgroupPlan::AvailableDeclared
        ),
        shader_f16: matches!(
            negotiated.shader_f16,
            spirula_gpu::F16Plan::AvailableDeclared
        ),
        timestamp_query: matches!(
            negotiated.timestamp,
            spirula_gpu::TimestampPlan::AvailableDeclared
        ),
        float32_atomic_add: matches!(
            negotiated.float_atomic,
            spirula_gpu::FloatAtomicPlan::AvailableDeclared
        ),
        max_buffer_size: negotiated.limits.max_buffer_size.effective,
        max_storage_buffers_per_shader_stage: negotiated
            .limits
            .max_storage_buffers_per_shader_stage
            .effective,
        max_compute_workgroup_storage_size: negotiated
            .limits
            .max_compute_workgroup_storage_size
            .effective,
    };
    let config_json = config.to_current_json()?;
    let mut plan = TrainPlan {
        format: PlanFormat::CurrentV6,
        schema_version: TRAIN_PLAN_SCHEMA_VERSION,
        digest_version: TRAIN_PLAN_DIGEST_VERSION.to_owned(),
        config: config_json,
        unknown_fields: request.unknown_fields.clone(),
        dataset: request.dataset.clone(),
        resolved,
        field_consumers,
        gpu: resolved_gpu,
        budget: request.budget.clone(),
        required_device_bytes: memory.device_peak_bytes,
        native_init: Some(native_init),
        digest: String::new(),
    };
    plan.digest = plan.compute_digest()?;
    Ok(plan)
}

pub fn resolve_train_plan_from_config(
    config: TrainConfig,
    dataset: DatasetSummary,
    gpu: Option<GpuCapabilitySnapshot>,
) -> Result<TrainPlan, DomainError> {
    resolve_train_plan(&TrainPlanRequest::new(config, dataset, gpu))
}

impl TrainPlan {
    pub fn resolve(request: &TrainPlanRequest) -> Result<Self, DomainError> {
        resolve_train_plan(request)
    }

    pub fn compute_digest(&self) -> Result<String, DomainError> {
        self.validate_format()?;
        validate_digest_version(&self.digest_version)?;
        let cancel = CancelToken::new();
        let mut hasher = Sha256::new();
        write_canonical_digest_payload(self, &cancel, &mut DigestWriter(&mut hasher))?;
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let digest = hasher.finalize();
        let mut out = String::new();
        out.try_reserve_exact(64).map_err(|_| {
            error(
                ErrorCode::AllocationFailed,
                "digest",
                "digest hex reserve failed",
            )
        })?;
        if out.capacity() != 64 {
            return Err(error(
                ErrorCode::AllocationFailed,
                "digest",
                "digest hex capacity exceeds admitted bytes",
            ));
        }
        for byte in digest {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0xf) as usize] as char);
        }
        debug_assert_eq!(out.len(), 64);
        Ok(out)
    }

    /// Exact canonical digest payload byte length (streaming; no `Value` tree).
    #[cfg(test)]
    pub(crate) fn canonical_payload_byte_len(
        &self,
        cancel: &CancelToken,
    ) -> Result<u64, DomainError> {
        let mut counter = ByteCountWriter::default();
        write_canonical_digest_payload(self, cancel, &mut counter)?;
        Ok(counter.0)
    }

    /// Transient scratch for [`Self::verify_digest`] / [`Self::compute_digest`]:
    /// stable-sort index vec, streaming write, and hex output shell.
    pub(crate) fn digest_verify_scratch_bytes(
        &self,
        cancel: &CancelToken,
    ) -> Result<u64, DomainError> {
        cancel.check()?;
        let sort = (self.unknown_fields.len() as u64)
            .checked_mul(std::mem::size_of::<usize>() as u64)
            .ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "plan_transient_bytes",
                    "digest sort scratch overflow",
                )
            })?;
        sort.checked_add(64).ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "digest verify scratch overflow",
            )
        })
    }

    #[cfg(test)]
    fn compute_digest_via_value_tree(&self) -> Result<String, DomainError> {
        self.validate_format()?;
        validate_digest_version(&self.digest_version)?;
        let bytes = serde_json::to_vec(&self.payload_value()).map_err(|_| {
            error(
                ErrorCode::Internal,
                "digest",
                "canonical plan serialization failed",
            )
        })?;
        Ok(hex_digest(&bytes))
    }

    pub fn verify_digest(&self) -> Result<(), DomainError> {
        let expected = self.compute_digest()?;
        if expected != self.digest {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "digest",
                "train plan digest does not match canonical payload",
            ));
        }
        Ok(())
    }

    /// Recompute the checked simultaneous-lifetime estimate for diagnostics
    /// without allocating any model, image, or GPU buffers.
    pub fn memory_breakdown(&self) -> Result<PlanMemoryBreakdown, DomainError> {
        if matches!(
            self.format,
            PlanFormat::LegacyV1 | PlanFormat::StrategyInitialV1
        ) {
            return Err(error(
                ErrorCode::UnsupportedVersion,
                "memory_breakdown",
                "legacy plans have historical aggregate estimates; re-admit explicitly for a current breakdown",
            ));
        }
        if self.format == PlanFormat::CurrentV6 {
            let config = LoadedTrainConfig::parse(&self.config)?.config;
            estimate_memory(&self.dataset, &self.resolved, &config)
        } else if self.format == PlanFormat::GpuLossV5 {
            let config = LoadedTrainConfig::parse(&self.config)?.config;
            // Schema 5 freezes the GPU-loss step estimator without native facts.
            let mut memory = estimate_gpu_loss_step_memory(&self.dataset, &self.resolved, &config)?;
            memory.native_initialization_peak_bytes = 0;
            memory.native_retained_payload_bytes = 0;
            Ok(memory)
        } else if self.format == PlanFormat::ConfiguredV4 {
            let config = LoadedTrainConfig::parse(&self.config)?.config;
            configured_host_loss_memory(&self.dataset, &self.resolved, &config)
        } else if self.format == PlanFormat::StepV3 {
            historical_step_memory(&self.dataset, &self.resolved)
        } else {
            historical_strategy_memory(&self.dataset, &self.resolved)
        }
    }

    /// Signed native-init layout facts when the plan is schema 6+.
    pub fn native_init_facts(&self) -> Option<NativeInitPlanFacts> {
        self.native_init
    }

    /// Old plans keep their signed payload, historical estimates, and stop
    /// horizon. Re-admission is explicit and changes checkpoint identity.
    pub fn is_legacy(&self) -> bool {
        self.format != PlanFormat::CurrentV6
    }

    pub(crate) fn uses_gpu_loss(&self) -> bool {
        matches!(self.format, PlanFormat::CurrentV6 | PlanFormat::GpuLossV5)
    }

    pub fn memory_contract(&self) -> Option<&'static str> {
        match self.format {
            PlanFormat::CurrentV6 => Some(TRAIN_PLAN_MEMORY_CONTRACT),
            PlanFormat::GpuLossV5 => Some(HISTORICAL_GPU_LOSS_MEMORY_CONTRACT),
            PlanFormat::ConfiguredV4 => Some(HISTORICAL_CONFIGURED_MEMORY_CONTRACT),
            PlanFormat::StepV3 => Some(HISTORICAL_STEP_MEMORY_CONTRACT),
            _ => None,
        }
    }

    /// Resolve the stored effective config against a new live GPU snapshot.
    /// Does not mutate this plan or rewrite checkpoints belonging to it.
    pub fn re_admit(&self, gpu: GpuCapabilitySnapshot) -> Result<Self, DomainError> {
        self.verify_digest()?;
        validate_loaded_plan(self)?;
        let loaded = LoadedTrainConfig::parse(&self.config)?;
        let mut request = TrainPlanRequest::new(loaded.config, self.dataset.clone(), Some(gpu))
            .with_production_gpu_guard();
        request.unknown_fields = self.unknown_fields.clone();
        request.budget = self.budget.clone();
        let mut result = resolve_train_plan(&request)?;
        // Config is already effective: record its original preset without
        // applying that preset (and overwriting edits) a second time.
        if let Some(preset) = self
            .field_consumers
            .iter()
            .find(|entry| entry.field == "preset")
        {
            if let Some(target) = result
                .field_consumers
                .iter_mut()
                .find(|entry| entry.field == "preset")
            {
                target.resolved.clone_from(&preset.resolved);
            }
            result.digest = result.compute_digest()?;
        }
        Ok(result)
    }

    pub(crate) fn validate_format(&self) -> Result<(), DomainError> {
        if self.schema_version != self.format.schema_version()
            || (self.format == PlanFormat::LegacyV1
                && (!self.field_consumers.is_empty()
                    || self.resolved.max_steps != self.resolved.iterations))
        {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "plan_layout",
                "plan fields do not match the decoded format",
            ));
        }
        Ok(())
    }

    pub fn to_json(&self) -> Result<String, DomainError> {
        self.verify_digest()?;
        let mut object = self
            .payload_value()
            .as_object()
            .cloned()
            .expect("plan object");
        object.insert("digest".into(), Value::String(self.digest.clone()));
        serde_json::to_string(&Value::Object(object))
            .map_err(|_| error(ErrorCode::Internal, "plan", "plan serialization failed"))
    }

    pub fn from_json(text: &str) -> Result<Self, DomainError> {
        let value: Value = serde_json::from_str(text)
            .map_err(|_| error(ErrorCode::MalformedRecord, "plan", "plan JSON is malformed"))?;
        let object = value.as_object().ok_or_else(|| {
            error(
                ErrorCode::MalformedRecord,
                "plan",
                "plan JSON must be an object",
            )
        })?;
        let digest = object
            .get("digest")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                error(
                    ErrorCode::MalformedRecord,
                    "digest",
                    "plan digest is missing",
                )
            })?
            .to_owned();
        let schema_version = object
            .get("schema_version")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                error(
                    ErrorCode::MalformedRecord,
                    "schema_version",
                    "schema version missing",
                )
            })?;
        let mut format = PlanFormat::read(schema_version, object)?;
        // Rebuilding the typed view is intentionally strict; the canonical
        // resolver remains the authority for creating new plans.
        let config = object
            .get("config")
            .and_then(Value::as_str)
            .ok_or_else(|| error(ErrorCode::MalformedRecord, "config", "config missing"))?
            .to_owned();
        let dataset = parse_dataset(object.get("dataset"))?;
        let resolved = parse_resolved(object.get("resolved"))?;
        let field_consumers = parse_field_consumers(object.get("field_consumers"))?;
        let gpu = parse_gpu(object.get("gpu"))?;
        let budget = parse_budget(object.get("budget"))?;
        let required_device_bytes = object
            .get("required_device_bytes")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                error(
                    ErrorCode::MalformedRecord,
                    "required_device_bytes",
                    "required device bytes missing",
                )
            })?;
        if format == PlanFormat::StrategyV1
            && required_device_bytes == legacy_memory_requirements(&dataset, &resolved)?.1
        {
            format = PlanFormat::StrategyInitialV1;
        }
        let unknown_fields = parse_unknown(object.get("unknown_fields"))?;
        let digest_version = object
            .get("digest_version")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                error(
                    ErrorCode::MalformedRecord,
                    "digest_version",
                    "digest version missing",
                )
            })?
            .to_owned();
        validate_digest_version(&digest_version)?;
        let native_init = match format {
            PlanFormat::CurrentV6 => Some(parse_native_init(object.get("native_init"))?),
            _ => {
                if object.contains_key("native_init") {
                    return Err(error(
                        ErrorCode::MalformedRecord,
                        "native_init",
                        "native_init is only valid on schema 6 plans",
                    ));
                }
                None
            }
        };
        let plan = Self {
            format,
            schema_version,
            digest_version,
            config,
            unknown_fields,
            dataset,
            resolved,
            field_consumers,
            gpu,
            budget,
            required_device_bytes,
            native_init,
            digest: digest.clone(),
        };
        validate_loaded_plan(&plan)?;
        if plan.compute_digest()? != digest {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "digest",
                "train plan digest does not match canonical payload",
            ));
        }
        Ok(plan)
    }

    fn payload_value(&self) -> Value {
        let mut unknown_fields = self.unknown_fields.clone();
        unknown_fields
            .sort_by(|left, right| left.name.cmp(&right.name).then(left.raw.cmp(&right.raw)));
        let unknown = unknown_fields
            .iter()
            .map(|field| json!({"name": field.name, "raw": field.raw}))
            .collect::<Vec<_>>();
        let mut payload = json!({
            "schema_version": self.schema_version,
            "digest_version": self.digest_version,
            "config": self.config,
            "unknown_fields": unknown,
            "dataset": {"dataset_id": self.dataset.dataset_id, "train_images": self.dataset.train_images, "eval_images": self.dataset.eval_images, "validation_images": self.dataset.validation_images, "point_count": self.dataset.point_count, "max_width": self.dataset.max_width, "max_height": self.dataset.max_height},
            "resolved": {"primitive": self.resolved.primitive, "sh_degree": self.resolved.sh_degree, "iterations": self.resolved.iterations, "max_steps": self.resolved.max_steps, "eval_interval": self.resolved.eval_interval, "train_split_percent": self.resolved.train_split_percent, "validation_split_percent": self.resolved.validation_split_percent, "max_splats": self.resolved.max_splats, "max_train_batch_size": self.resolved.max_train_batch_size, "loss": self.resolved.loss},
            "field_consumers": self.field_consumers.iter().map(|binding| {
                json!({
                    "field": binding.field,
                    "role": binding.role,
                    "consumer": binding.consumer,
                    "resolved": binding.resolved,
                })
            }).collect::<Vec<_>>(),
            "gpu": {"adapter_name": self.gpu.adapter_name, "backend": self.gpu.backend, "subgroup": self.gpu.subgroup, "shader_f16": self.gpu.shader_f16, "timestamp_query": self.gpu.timestamp_query, "float32_atomic_add": self.gpu.float32_atomic_add, "max_buffer_size": self.gpu.max_buffer_size, "max_storage_buffers_per_shader_stage": self.gpu.max_storage_buffers_per_shader_stage, "max_compute_workgroup_storage_size": self.gpu.max_compute_workgroup_storage_size},
            "budget": {"host_bytes": self.budget.host_bytes, "device_bytes": self.budget.device_bytes},
            "required_device_bytes": self.required_device_bytes,
        });
        if self.format == PlanFormat::LegacyV1 {
            let object = payload.as_object_mut().expect("plan object");
            object.remove("field_consumers");
            object["resolved"]
                .as_object_mut()
                .expect("resolved object")
                .remove("max_steps");
        }
        if let Some(contract) = self.memory_contract() {
            payload
                .as_object_mut()
                .expect("plan object")
                .insert("memory_contract".into(), Value::String(contract.into()));
        }
        if let Some(native) = self.native_init {
            payload.as_object_mut().expect("plan object").insert(
                "native_init".into(),
                json!({
                    "source_count": native.source_count,
                    "distinct_count": native.distinct_count,
                    "count": native.count,
                    "capacity": native.capacity,
                    "sh_degree": native.sh_degree,
                    "sb_lobes": native.sb_lobes,
                    "initialization_peak_bytes": native.initialization_peak_bytes,
                    "retained_payload_bytes": native.retained_payload_bytes,
                }),
            );
        }
        payload
    }
}

fn validate_numeric_and_combinations(config: &TrainConfig) -> Result<(), DomainError> {
    for (field, value) in [
        ("train_split_fraction", config.train_split_fraction),
        ("validation_fraction", config.validation_fraction),
        ("scene_center_threshold", config.scene_center_threshold),
        (
            "progressive_resolution_full_at",
            config.progressive_resolution_full_at,
        ),
    ] {
        if !value.is_finite() {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                field,
                "value must be finite",
            ));
        }
    }
    if !(0.0..=1.0).contains(&config.train_split_fraction) {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "train_split_fraction",
            "must be in [0,1]",
        ));
    }
    if !(0.0..=1.0).contains(&config.validation_fraction) {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "validation_fraction",
            "must be in [0,1]",
        ));
    }
    if config.train_split_fraction + config.validation_fraction > 1.0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "validation_fraction",
            "train and validation fractions must sum to at most one",
        ));
    }
    if config.num_iterations <= 0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "num_iterations",
            "must be positive",
        ));
    }
    if config.eval_interval <= 0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "eval_interval",
            "must be positive",
        ));
    }
    if !(0..=3).contains(&config.sh_degree) {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "sh_degree",
            "must be in [0,3]",
        ));
    }
    if config.cap_max <= 0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "cap_max",
            "splat cap must be positive",
        ));
    }
    if config.primitive != "3dgs" {
        return Err(error(
            ErrorCode::UnimplementedOption,
            "primitive",
            "only 3dgs is executable in this plan",
        ));
    }
    if config.max_train_batch_size == 0 || config.max_train_batch_size < -1 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "max_train_batch_size",
            "must be -1 or positive",
        ));
    }
    if config.max_steps.is_some_and(|steps| steps <= 0) {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "max_steps",
            "must be positive when supplied",
        ));
    }
    // Restricted raw score-map admission: plain ssim + BT; densify subset.
    // Default densify_loss_map_power=2 is stored post-process only — not applied.
    match config.perceptual_loss.as_str() {
        "" | "ssim_blur_tolerant" | "ssim" => {}
        "s_cielab" | "flip" => {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "perceptual_loss",
                "loss is retained for compatibility but not executable",
            ));
        }
        other => {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "perceptual_loss",
                format!("unknown perceptual_loss: {other}"),
            ));
        }
    }
    match config.densify_loss_map_mode.as_str() {
        "auto" | "none" | "loss_full" | "ssim_full" | "ssim_cs" | "ssim_structure"
        | "loss_full_nms" | "ssim_full_nms" | "ssim_cs_nms" | "ssim_structure_nms"
        | "edge_aware" | "robust_edge_aware" => {}
        "s_cielab" | "s_cielab_nms" | "flip" | "flip_nms" | "flip_feature" | "flip_feature_nms" => {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "densify_loss_map_mode",
                "restricted raw score-map admission rejects this densify_loss_map_mode",
            ));
        }
        other => {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "densify_loss_map_mode",
                format!("unknown densify_loss_map_mode: {other}"),
            ));
        }
    }
    if !config.densify_score_blend_world_grad.is_finite() {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "densify_score_blend_world_grad",
            "densify_score_blend_world_grad must be finite",
        ));
    }
    if !config.optimizer_offload.is_empty() && config.optimizer_offload != "cpu" {
        return Err(error(
            ErrorCode::UnimplementedOption,
            "optimizer_offload",
            "optimizer offload mode is not executable",
        ));
    }
    Ok(())
}

pub(crate) fn validate_digest_version(version: &str) -> Result<(), DomainError> {
    if version != TRAIN_PLAN_DIGEST_VERSION {
        return Err(error(
            ErrorCode::UnsupportedVersion,
            "digest_version",
            format!("unsupported digest version `{version}`"),
        ));
    }
    Ok(())
}

pub(crate) fn unknown_fields_validate_peak_bytes(
    fields: &[UnknownField],
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let mut total = (fields.len() as u64)
        .checked_mul(size_of::<String>() as u64)
        .ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "unknown field name shell overflow",
            )
        })?;
    for field in fields {
        cancel.check()?;
        total = total
            .checked_add(field.name.capacity() as u64)
            .ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "plan_transient_bytes",
                    "unknown field name overflow",
                )
            })?;
        let raw = json_parse_payload_bound_bytes(&field.raw, cancel)?;
        total = total.checked_add(raw).ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "unknown field raw parse bound overflow",
            )
        })?;
    }
    cancel.check()?;
    Ok(total)
}

const U64_BINDING_TEXT_MAX: u64 = 20;

pub(crate) fn field_consumers_catalog_peak_from_resolved(
    resolved: &ResolvedTrainOptions,
    preset: &str,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let count = TRAIN_CONFIG_FIELDS.len().saturating_add(1);
    let mut total = (count as u64)
        .checked_mul(size_of::<FieldConsumerBinding>() as u64)
        .ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "field consumers vec overflow",
            )
        })?;
    for spec in TRAIN_CONFIG_FIELDS {
        cancel.check()?;
        total = total.checked_add(spec.name.len() as u64).ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "field name overflow",
            )
        })?;
        let (role, consumer, resolved_cap) =
            field_consumer_binding_text_caps_from_resolved(spec.name, resolved)?;
        total = total
            .checked_add(role.len() as u64)
            .and_then(|v| v.checked_add(consumer.len() as u64))
            .ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "plan_transient_bytes",
                    "field consumer literal overflow",
                )
            })?;
        if let Some(cap) = resolved_cap {
            total = total.checked_add(cap).ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "plan_transient_bytes",
                    "field consumer resolved overflow",
                )
            })?;
        }
        total = total
            .checked_add(field_consumer_rewrite_peak_bytes(spec.name))
            .ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "plan_transient_bytes",
                    "consumer rewrite overflow",
                )
            })?;
    }
    total = total
        .checked_add("preset".len() as u64)
        .and_then(|v| v.checked_add("planned".len() as u64))
        .and_then(|v| v.checked_add("strategy.preset".len() as u64))
        .and_then(|v| v.checked_add(preset.len() as u64))
        .ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "preset consumer overflow",
            )
        })?;
    cancel.check()?;
    Ok(total)
}

fn field_consumer_binding_text_caps_from_resolved(
    field: &str,
    resolved: &ResolvedTrainOptions,
) -> Result<(&'static str, &'static str, Option<u64>), DomainError> {
    if matches!(
        field,
        "max_steps"
            | "means_lr"
            | "means_lr_final"
            | "scales_lr"
            | "scales_lr_final"
            | "quats_lr"
            | "opacities_lr"
            | "features_dc_lr"
    ) {
        return Ok((
            "executable",
            "step.scheduled_adam_options",
            Some(U64_BINDING_TEXT_MAX),
        ));
    }
    if matches!(
        field,
        "l1_weight"
            | "l2_weight"
            | "l1_weight_y"
            | "l2_weight_y"
            | "l2_weight_u"
            | "l2_weight_v"
            | "ssim_lambda"
            | "perceptual_loss"
            | "loss_saturation_threshold"
            | "num_loss_scales"
            | "loss_scale_min_pixels"
    ) {
        return Ok((
            "executable",
            "step.configured_image_loss",
            Some(U64_BINDING_TEXT_MAX),
        ));
    }
    let caps = match field {
        "primitive" => (
            "admission_resolved",
            "plan.resolved.primitive",
            Some(resolved.primitive.capacity() as u64),
        ),
        "sh_degree" => (
            "admission_resolved",
            "plan.resolved.sh_degree",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "num_iterations" => (
            "executable",
            "worker.stop_iterations",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "eval_interval" => (
            "executable",
            "worker.evaluate_after",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "train_split_fraction" => (
            "admission_resolved",
            "plan.resolved.train_split_percent",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "validation_fraction" => (
            "admission_resolved",
            "plan.resolved.validation_split_percent",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "cap_max" => (
            "admission_resolved",
            "plan.resolved.max_splats",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "max_train_batch_size" => ("executable", "worker.batch_cap", Some(U64_BINDING_TEXT_MAX)),
        "perceptual_loss" => (
            "admission_resolved",
            "plan.resolved.loss",
            Some(resolved.loss.capacity() as u64),
        ),
        "quality" => (
            "planned",
            "strategy.quality_macro",
            Some(
                spirula_core::field_spec("quality")
                    .expect("quality")
                    .choices
                    .split('|')
                    .map(str::len)
                    .max()
                    .unwrap_or(0) as u64,
            ),
        ),
        _ => ("retained_compat", "config_payload_retained", None),
    };
    Ok(caps)
}

pub(crate) fn field_consumers_catalog_peak_bytes(
    config: &TrainConfig,
    preset: &str,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let count = TRAIN_CONFIG_FIELDS.len().saturating_add(1);
    let mut total = (count as u64)
        .checked_mul(size_of::<FieldConsumerBinding>() as u64)
        .ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "field consumers vec overflow",
            )
        })?;
    for spec in TRAIN_CONFIG_FIELDS {
        cancel.check()?;
        total = total.checked_add(spec.name.len() as u64).ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "field name overflow",
            )
        })?;
        let (role, consumer, resolved_cap) = field_consumer_binding_text_caps(spec.name, config)?;
        total = total
            .checked_add(role.len() as u64)
            .and_then(|v| v.checked_add(consumer.len() as u64))
            .ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "plan_transient_bytes",
                    "field consumer literal overflow",
                )
            })?;
        if let Some(cap) = resolved_cap {
            total = total.checked_add(cap).ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "plan_transient_bytes",
                    "field consumer resolved overflow",
                )
            })?;
        }
        total = total
            .checked_add(field_consumer_rewrite_peak_bytes(spec.name))
            .ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "plan_transient_bytes",
                    "consumer rewrite overflow",
                )
            })?;
    }
    total = total
        .checked_add("preset".len() as u64)
        .and_then(|v| v.checked_add("planned".len() as u64))
        .and_then(|v| v.checked_add("strategy.preset".len() as u64))
        .and_then(|v| v.checked_add(preset.len() as u64))
        .ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "preset consumer overflow",
            )
        })?;
    cancel.check()?;
    Ok(total)
}

fn field_consumer_binding_text_caps(
    field: &str,
    config: &TrainConfig,
) -> Result<(&'static str, &'static str, Option<u64>), DomainError> {
    if matches!(
        field,
        "max_steps"
            | "means_lr"
            | "means_lr_final"
            | "scales_lr"
            | "scales_lr_final"
            | "quats_lr"
            | "opacities_lr"
            | "features_dc_lr"
    ) {
        return Ok((
            "executable",
            "step.scheduled_adam_options",
            Some(U64_BINDING_TEXT_MAX),
        ));
    }
    if matches!(
        field,
        "l1_weight"
            | "l2_weight"
            | "l1_weight_y"
            | "l2_weight_y"
            | "l2_weight_u"
            | "l2_weight_v"
            | "ssim_lambda"
            | "perceptual_loss"
            | "loss_saturation_threshold"
            | "num_loss_scales"
            | "loss_scale_min_pixels"
    ) {
        return Ok((
            "executable",
            "step.configured_image_loss",
            Some(U64_BINDING_TEXT_MAX),
        ));
    }
    let caps = match field {
        "primitive" => (
            "admission_resolved",
            "plan.resolved.primitive",
            Some(config.primitive.capacity() as u64),
        ),
        "sh_degree" => (
            "admission_resolved",
            "plan.resolved.sh_degree",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "num_iterations" => (
            "executable",
            "worker.stop_iterations",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "eval_interval" => (
            "executable",
            "worker.evaluate_after",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "train_split_fraction" => (
            "admission_resolved",
            "plan.resolved.train_split_percent",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "validation_fraction" => (
            "admission_resolved",
            "plan.resolved.validation_split_percent",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "cap_max" => (
            "admission_resolved",
            "plan.resolved.max_splats",
            Some(U64_BINDING_TEXT_MAX),
        ),
        "max_train_batch_size" => ("executable", "worker.batch_cap", Some(U64_BINDING_TEXT_MAX)),
        "perceptual_loss" => (
            "admission_resolved",
            "plan.resolved.loss",
            Some(if config.perceptual_loss.is_empty() {
                4
            } else {
                config.perceptual_loss.capacity() as u64
            }),
        ),
        "quality" => (
            "planned",
            "strategy.quality_macro",
            Some(config.quality.capacity() as u64),
        ),
        _ => ("retained_compat", "config_payload_retained", None),
    };
    Ok(caps)
}

fn field_consumer_rewrite_peak_bytes(field: &str) -> u64 {
    match field {
        "max_steps" => ("planned".len() + "schedule.lr_max_steps".len()) as u64,
        "perceptual_loss" => ("admission_resolved".len() + "plan.resolved.loss".len()) as u64,
        "means_lr"
        | "means_lr_final"
        | "scales_lr"
        | "scales_lr_final"
        | "quats_lr"
        | "opacities_lr"
        | "features_dc_lr"
        | "l1_weight"
        | "l2_weight"
        | "l1_weight_y"
        | "l2_weight_y"
        | "l2_weight_u"
        | "l2_weight_v"
        | "ssim_lambda"
        | "loss_saturation_threshold"
        | "num_loss_scales"
        | "loss_scale_min_pixels" => {
            ("retained_compat".len() + "config_payload_retained".len()) as u64
        }
        _ => 0,
    }
}

fn validate_unknown_fields(fields: &[UnknownField]) -> Result<(), DomainError> {
    let mut names = std::collections::BTreeSet::new();
    for field in fields {
        if field.name.trim().is_empty() {
            return Err(error(
                ErrorCode::MalformedRecord,
                "unknown_fields",
                "unknown field name is empty",
            ));
        }
        if !names.insert(&field.name) {
            return Err(error(
                ErrorCode::MalformedRecord,
                "unknown_fields",
                format!("duplicate unknown field `{}`", field.name),
            ));
        }
        parse_json(&field.raw).map_err(|_| {
            error(
                ErrorCode::MalformedRecord,
                "unknown_fields",
                format!("unknown field `{}` has invalid JSON", field.name),
            )
        })?;
    }
    Ok(())
}

fn validate_nonfinite_config(config: &TrainConfig) -> Result<(), DomainError> {
    let text = config.to_current_json()?;
    let value = parse_json(&text).map_err(|_| {
        error(
            ErrorCode::MalformedRecord,
            "config",
            "canonical config could not be parsed",
        )
    })?;
    let JsonKind::Object(fields) = value.kind else {
        return Err(error(
            ErrorCode::MalformedRecord,
            "config",
            "canonical config is not an object",
        ));
    };
    for (name, value) in fields {
        if let Some(path) = first_disallowed_nonfinite(&value, &name) {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                &path,
                "non-finite value is not executable",
            ));
        }
    }
    Ok(())
}

fn first_disallowed_nonfinite(value: &spirula_core::JsonValue, path: &str) -> Option<String> {
    match &value.kind {
        JsonKind::Number(number) if !matches!(number, JsonNumber::Finite(_)) => {
            let allowed = matches!(
                (path, number),
                ("outlier_threshold", JsonNumber::Infinity)
                    | ("max_world_size", JsonNumber::Infinity)
                    | ("max_screen_size", JsonNumber::Infinity)
            );
            (!allowed).then(|| path.to_owned())
        }
        JsonKind::Array(values) => values.iter().enumerate().find_map(|(index, child)| {
            first_disallowed_nonfinite(child, &format!("{path}[{index}]"))
        }),
        JsonKind::Object(fields) => fields
            .iter()
            .find_map(|(name, child)| first_disallowed_nonfinite(child, &format!("{path}.{name}"))),
        _ => None,
    }
}

pub(crate) fn validate_loaded_plan(plan: &TrainPlan) -> Result<(), DomainError> {
    plan.validate_format()?;
    validate_digest_version(&plan.digest_version)?;
    plan.dataset.validate()?;
    plan.budget.validate()?;
    validate_unknown_fields(&plan.unknown_fields)?;
    if plan.gpu.adapter_name.trim().is_empty() || plan.gpu.backend.trim().is_empty() {
        return Err(error(
            ErrorCode::MalformedRecord,
            "gpu",
            "resolved GPU identity is incomplete",
        ));
    }
    if plan.gpu.max_buffer_size == 0 || plan.gpu.max_storage_buffers_per_shader_stage < 4 {
        return Err(no_gpu("resolved GPU limits are insufficient"));
    }
    validate_resolved_options(&plan.resolved)?;
    let (required_host, required_device, required_buffer) = if matches!(
        plan.format,
        PlanFormat::LegacyV1 | PlanFormat::StrategyInitialV1
    ) {
        let (host, device) = legacy_memory_requirements(&plan.dataset, &plan.resolved)?;
        (host, device, device)
    } else {
        let memory = plan.memory_breakdown()?;
        (
            memory.host_peak_bytes,
            memory.device_peak_bytes,
            memory.max_buffer_bytes,
        )
    };
    if required_host > plan.budget.host_bytes {
        return Err(error(
            ErrorCode::IntegrityMismatch,
            "host_bytes",
            "resolved host budget does not match the plan",
        ));
    }
    if required_device != plan.required_device_bytes
        || required_device > plan.budget.device_bytes
        || required_buffer > plan.gpu.max_buffer_size
    {
        return Err(error(
            ErrorCode::IntegrityMismatch,
            "required_device_bytes",
            "resolved device budget does not match the plan",
        ));
    }
    let loaded = LoadedTrainConfig::parse(&plan.config)?;
    loaded.config.validate()?;
    validate_nonfinite_config(&loaded.config)?;
    validate_numeric_and_combinations(&loaded.config)?;
    let mut expected_resolved = resolve_options(&loaded.config)?;
    if plan.format == PlanFormat::LegacyV1 {
        // Historical writer used max_steps as termination, before separating
        // stop and LR horizons. Reading cannot change a checkpoint's meaning.
        expected_resolved.iterations = expected_resolved.max_steps;
    }
    if expected_resolved != plan.resolved {
        return Err(error(
            ErrorCode::IntegrityMismatch,
            "resolved",
            "resolved options do not match the compatibility config",
        ));
    }
    if plan.format == PlanFormat::LegacyV1 {
        return Ok(());
    }
    let preset = plan
        .field_consumers
        .iter()
        .find(|binding| binding.field == "preset")
        .and_then(|binding| binding.resolved.clone())
        .unwrap_or_else(|| "3dgs".into());
    let expected_consumers = if matches!(plan.format, PlanFormat::CurrentV6 | PlanFormat::GpuLossV5)
    {
        build_current_field_consumers(&loaded.config, &expected_resolved, &preset)
    } else {
        build_field_consumers(&loaded.config, &expected_resolved, &preset)
    };
    if expected_consumers != plan.field_consumers {
        return Err(error(
            ErrorCode::IntegrityMismatch,
            "field_consumers",
            "field consumers do not match the compatibility config",
        ));
    }
    if plan.format == PlanFormat::CurrentV6 {
        let Some(signed) = plan.native_init else {
            return Err(error(
                ErrorCode::MalformedRecord,
                "native_init",
                "schema 6 plan is missing native_init facts",
            ));
        };
        let expected = NativeInitPlanFacts::for_dataset(&plan.dataset, &loaded.config)?;
        if signed != expected {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "native_init",
                "signed native_init facts do not match config/dataset layout",
            ));
        }
        // Native peak may exceed plan.budget.host_bytes while the legacy step
        // peak still fits; that is not a load integrity failure. The opt-in
        // native owner rejects such budgets at admit time.
    } else if plan.native_init.is_some() {
        return Err(error(
            ErrorCode::IntegrityMismatch,
            "native_init",
            "historical plans must not carry native_init facts",
        ));
    }
    Ok(())
}

// Frozen cdfeb64 writer contract, retained solely for validating old plans.
// These aggregate estimates are not current runtime allocation guarantees.
fn legacy_memory_requirements(
    dataset: &DatasetSummary,
    resolved: &ResolvedTrainOptions,
) -> Result<(u64, u64), DomainError> {
    let pixels = u64::from(dataset.max_width)
        .checked_mul(u64::from(dataset.max_height))
        .and_then(|count| count.checked_mul(dataset.train_images));
    let host = pixels
        .and_then(|count| count.checked_mul(3))
        .and_then(|bytes| bytes.checked_add(dataset.point_count.checked_mul(32)?))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "legacy host estimate overflow",
            )
        })?;
    let device = pixels
        .and_then(|count| count.checked_mul(16))
        .and_then(|bytes| bytes.checked_add(resolved.max_splats.checked_mul(64)?))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "device_bytes",
                "legacy device estimate overflow",
            )
        })?;
    Ok((host, device))
}

fn validate_resolved_options(options: &ResolvedTrainOptions) -> Result<(), DomainError> {
    if options.primitive != "3dgs" {
        return Err(error(
            ErrorCode::UnimplementedOption,
            "primitive",
            "only 3dgs is executable in this plan",
        ));
    }
    if options.sh_degree > 3
        || options.iterations == 0
        || options.max_steps == 0
        || options.eval_interval == 0
    {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "resolved",
            "resolved numeric option is out of range",
        ));
    }
    if options.train_split_percent + options.validation_split_percent > 100
        || options.max_splats == 0
        || options.max_train_batch_size == 0
    {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "resolved",
            "resolved split or resource option is out of range",
        ));
    }
    if options.loss != "none" && options.loss != "ssim_blur_tolerant" && options.loss != "ssim" {
        return Err(error(
            ErrorCode::UnimplementedOption,
            "loss",
            "resolved loss is not executable",
        ));
    }
    Ok(())
}

fn resolve_options(config: &TrainConfig) -> Result<ResolvedTrainOptions, DomainError> {
    // Stop horizon and LR time domain are independent. `max_steps` never
    // overrides training termination (`num_iterations`).
    if config.num_iterations <= 0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "num_iterations",
            "effective iterations must be positive",
        ));
    }
    let max_steps = config.max_steps.unwrap_or(config.num_iterations);
    if max_steps <= 0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "max_steps",
            "lr max_steps must be positive when supplied",
        ));
    }
    Ok(ResolvedTrainOptions {
        primitive: config.primitive.clone(),
        sh_degree: config.sh_degree as u32,
        iterations: config.num_iterations as u64,
        max_steps: max_steps as u64,
        eval_interval: config.eval_interval as u64,
        train_split_percent: (config.train_split_fraction * 100.0).round() as u32,
        validation_split_percent: (config.validation_fraction * 100.0).round() as u32,
        max_splats: config.cap_max as u64,
        max_train_batch_size: if config.max_train_batch_size < 0 {
            1
        } else {
            config.max_train_batch_size as u64
        },
        loss: if config.perceptual_loss.is_empty() {
            "none".into()
        } else {
            config.perceptual_loss.clone()
        },
    })
}

fn binding(
    field: &str,
    role: &str,
    consumer: &str,
    resolved: impl Into<String>,
) -> FieldConsumerBinding {
    FieldConsumerBinding {
        field: field.to_owned(),
        role: role.to_owned(),
        consumer: consumer.to_owned(),
        resolved: Some(resolved.into()),
    }
}

// Schema 5 records the default step's actual consumers. Historical plans
// retain their original ledger bytes, even where those entries were stale.
fn build_current_field_consumers(
    config: &TrainConfig,
    resolved: &ResolvedTrainOptions,
    preset: &str,
) -> Vec<FieldConsumerBinding> {
    let mut bindings = build_field_consumers(config, resolved, preset);
    for binding in &mut bindings {
        let consumer = match binding.field.as_str() {
            "max_steps" | "means_lr" | "means_lr_final" | "scales_lr" | "scales_lr_final"
            | "quats_lr" | "opacities_lr" | "features_dc_lr" => "step.scheduled_adam_options",
            "l1_weight"
            | "l2_weight"
            | "l1_weight_y"
            | "l2_weight_y"
            | "l2_weight_u"
            | "l2_weight_v"
            | "ssim_lambda"
            | "perceptual_loss"
            | "loss_saturation_threshold"
            | "num_loss_scales"
            | "loss_scale_min_pixels" => "step.configured_image_loss",
            _ => continue,
        };
        binding.role = "executable".into();
        binding.consumer = consumer.into();
    }
    bindings
}

fn build_field_consumers(
    config: &TrainConfig,
    resolved: &ResolvedTrainOptions,
    preset: &str,
) -> Vec<FieldConsumerBinding> {
    // Catalog order matches TRAIN_CONFIG_FIELDS so digests stay stable.
    TRAIN_CONFIG_FIELDS
        .iter()
        .map(|spec| match spec.name {
            "primitive" => binding(
                spec.name,
                "admission_resolved",
                "plan.resolved.primitive",
                &resolved.primitive,
            ),
            "sh_degree" => binding(
                spec.name,
                "admission_resolved",
                "plan.resolved.sh_degree",
                resolved.sh_degree.to_string(),
            ),
            "num_iterations" => binding(
                spec.name,
                "executable",
                "worker.stop_iterations",
                resolved.iterations.to_string(),
            ),
            "max_steps" => binding(
                spec.name,
                "planned",
                "schedule.lr_max_steps",
                resolved.max_steps.to_string(),
            ),
            "eval_interval" => binding(
                spec.name,
                "executable",
                "worker.evaluate_after",
                resolved.eval_interval.to_string(),
            ),
            "train_split_fraction" => binding(
                spec.name,
                "admission_resolved",
                "plan.resolved.train_split_percent",
                resolved.train_split_percent.to_string(),
            ),
            "validation_fraction" => binding(
                spec.name,
                "admission_resolved",
                "plan.resolved.validation_split_percent",
                resolved.validation_split_percent.to_string(),
            ),
            "cap_max" => binding(
                spec.name,
                "admission_resolved",
                "plan.resolved.max_splats",
                resolved.max_splats.to_string(),
            ),
            "max_train_batch_size" => binding(
                spec.name,
                "executable",
                "worker.batch_cap",
                resolved.max_train_batch_size.to_string(),
            ),
            "perceptual_loss" => binding(
                spec.name,
                "admission_resolved",
                "plan.resolved.loss",
                &resolved.loss,
            ),
            "quality" => binding(
                spec.name,
                "planned",
                "strategy.quality_macro",
                &config.quality,
            ),
            _ => FieldConsumerBinding {
                field: spec.name.to_owned(),
                role: "retained_compat".into(),
                consumer: "config_payload_retained".into(),
                resolved: None,
            },
        })
        .chain(std::iter::once(binding(
            "preset",
            "planned",
            "strategy.preset",
            preset,
        )))
        .collect()
}

fn historical_strategy_memory(
    dataset: &DatasetSummary,
    resolved: &ResolvedTrainOptions,
) -> Result<PlanMemoryBreakdown, DomainError> {
    let pixels = u64::from(dataset.max_width)
        .checked_mul(u64::from(dataset.max_height))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "image_size",
                "pixel count overflow",
            )
        })?;
    let batch_pixels = pixels
        .checked_mul(dataset.train_images.min(resolved.max_train_batch_size))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "image_size",
                "pixel estimate overflow",
            )
        })?;
    let sh_coefficients = u64::from(resolved.sh_degree + 1)
        .checked_mul(u64::from(resolved.sh_degree + 1))
        .and_then(|n| n.checked_sub(1))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "sh_degree",
                "SH estimate overflow",
            )
        })?;
    let live_splats = dataset.point_count.max(1).min(resolved.max_splats);
    let growth_splats = live_splats
        .checked_mul(2)
        .unwrap_or(resolved.max_splats)
        .min(resolved.max_splats);
    let sh_bytes = live_splats
        .checked_mul(sh_coefficients)
        .and_then(|n| n.checked_mul(3 * 4))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "max_splats",
                "SH estimate overflow",
            )
        })?;
    let base_parameter_bytes = live_splats.checked_mul(56).ok_or_else(|| {
        error(
            ErrorCode::ValueOutOfRange,
            "max_splats",
            "parameter estimate overflow",
        )
    })?;
    let model_parameter_bytes =
        PlanMemoryBreakdown::add(&[base_parameter_bytes, sh_bytes], "max_splats")?;
    let adam_bytes = model_parameter_bytes.checked_mul(2).ok_or_else(|| {
        error(
            ErrorCode::ValueOutOfRange,
            "max_splats",
            "Adam estimate overflow",
        )
    })?;
    let image_bytes = batch_pixels.checked_mul(3 * 4).ok_or_else(|| {
        error(
            ErrorCode::ValueOutOfRange,
            "image_size",
            "image estimate overflow",
        )
    })?;
    let supervision_bytes = batch_pixels.checked_mul(4 * 4).ok_or_else(|| {
        error(
            ErrorCode::ValueOutOfRange,
            "image_size",
            "supervision estimate overflow",
        )
    })?;
    // Frozen schema-1/schema-2 formula. This was an incorrect geometry
    // assumption, retained ONLY to validate historical signed payloads.
    let sort_pair_bytes = batch_pixels
        .checked_mul(64)
        .and_then(|n| n.checked_mul(16))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "device_bytes",
                "sort estimate overflow",
            )
        })?;
    let forward_state_bytes = batch_pixels.checked_mul(24).ok_or_else(|| {
        error(
            ErrorCode::ValueOutOfRange,
            "image_size",
            "forward estimate overflow",
        )
    })?;
    let growth_model_bytes = growth_splats
        .checked_mul(56)
        .and_then(|base| {
            growth_splats
                .checked_mul(sh_coefficients)
                .and_then(|count| count.checked_mul(3 * 4))
                .and_then(|sh| base.checked_add(sh))
        })
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "max_splats",
                "growth estimate overflow",
            )
        })?;
    let growth_migration_bytes = growth_model_bytes
        .checked_add(growth_model_bytes.checked_mul(2).ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "max_splats",
                "growth estimate overflow",
            )
        })?)
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "max_splats",
                "growth estimate overflow",
            )
        })?;
    let snapshot_bytes = model_parameter_bytes
        .checked_add(adam_bytes)
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "max_splats",
                "snapshot estimate overflow",
            )
        })?;
    let host_peak_bytes = PlanMemoryBreakdown::add(
        &[
            model_parameter_bytes,
            adam_bytes,
            image_bytes,
            supervision_bytes,
            sort_pair_bytes,
            forward_state_bytes,
            growth_migration_bytes,
            snapshot_bytes,
        ],
        "host_bytes",
    )?;
    let device_peak_bytes = PlanMemoryBreakdown::add(
        &[
            model_parameter_bytes,
            image_bytes,
            supervision_bytes,
            sort_pair_bytes,
            forward_state_bytes,
        ],
        "device_bytes",
    )?;
    Ok(PlanMemoryBreakdown {
        model_parameter_bytes,
        sh_bytes,
        adam_bytes,
        image_bytes,
        supervision_bytes,
        sort_pair_bytes,
        forward_state_bytes,
        growth_migration_bytes,
        snapshot_bytes,
        host_peak_bytes,
        device_peak_bytes,
        max_buffer_bytes: device_peak_bytes,
        gradient_bytes: 0,
        request_bytes: 0,
        optimizer_update_bytes: 0,
        render_forward_host_peak_bytes: 0,
        render_backward_host_peak_bytes: 0,
        native_initialization_peak_bytes: 0,
        native_retained_payload_bytes: 0,
    })
}

// Frozen 0cfb101 schema-3 contract. Later snapshot/default-loss owners need
// their own schema; loading old signed bytes must not re-admit them implicitly.
fn historical_step_memory(
    dataset: &DatasetSummary,
    resolved: &ResolvedTrainOptions,
) -> Result<PlanMemoryBreakdown, DomainError> {
    // 0cfb101 used 64-bit host layouts and these literal shader byte lengths.
    // Later render fields/shader edits must not change historical validation.
    let sources = dataset.point_count.max(1);
    let width = u64::from(dataset.max_width);
    let height = u64::from(dataset.max_height);
    let pixels = width * height;
    let tiles = width.div_ceil(8) * height.div_ceil(8);
    if sources > i32::MAX as u64
        || width == 0
        || height == 0
        || width > 65_535
        || height > 65_535
        || pixels > 4_000_000
        || tiles > 1_000_000
    {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "image_size",
            "historical step shape exceeds schema-3 limits",
        ));
    }
    // All stage arithmetic below is bounded by the checked shape limits;
    // image batch multiplication is separately checked below.
    let pairs = (sources * tiles).min(1_000_000);
    let bins = 2 * (140 * sources + 16 * pairs + 256);
    let sorted = 16 * pairs + 8 * tiles + 16 * pixels + 256;
    let sort_host = 80 * pairs + 128 * sources + 24 * tiles + 48 * pixels + 8192;
    let pack = 64 * sources + 16 * pairs + 8 * tiles + 64;
    let composite_host = 24 * sources + 2 * pack + 88 * pixels + 8192;
    let forward_host = (256 * sources + 32 * pairs + 4096)
        .max(bins + sort_host)
        .max(bins + sorted + composite_host)
        + 8 * sources
        + 256;
    let forward_retained = 288 * sources + 48 * pairs + 8 * tiles + 72 * pixels + 1024;
    let sort_state = 32 + 16 * pairs + 64 * pairs.div_ceil(64) + 8 * tiles + 64 * sources;
    let sort_input = 32 + 64 * sources + 8 * pairs;
    let sort_readback = 16 * pairs + 8 * tiles;
    let scan_steps = if sources <= 1 {
        0
    } else {
        64 - (sources - 1).leading_zeros() as u64
    };
    let forward_gpu = (64 * sources * 5 + 256 + 32 * (scan_steps + 1))
        .max(16 * pairs + 64 * sources + 32)
        .max(2 * sort_input + 2 * sort_state + sort_readback + 4096)
        .max(sort_state + 32 * pixels + 256)
        .max(2 * pack + 64 * pixels + 4096);
    let raster_input = pack + 32 * pixels;
    let raster_output = 64 * (sources + 1);
    let raster_retained = 120 * sources + 512;
    let raster_host =
        2 * raster_input + raster_output + raster_retained + pairs + 24 * sources + 4096 + 2 * 4539;
    let parameter_input = 128 * sources + 128;
    let parameter_output = 64 * sources;
    let parameter_host =
        2 * parameter_input + parameter_output + 120 * sources + 256 + 4096 + 2 * 4644;
    let backward_host = raster_host.max(raster_retained + parameter_host);
    let backward_gpu = (2 * raster_input + 2 * raster_output + 4096)
        .max(2 * parameter_input + 2 * parameter_output + 4096);
    let max_buffer = [
        64 * sources + 128,
        8 * pairs,
        sort_state,
        sort_input,
        sort_readback,
        pack,
        32 * pixels,
        raster_input,
        raster_output,
        parameter_input,
        parameter_output,
    ]
    .into_iter()
    .max()
    .expect("nonempty historical bounds");
    let mul = |count: u64, stride: u64| {
        count.checked_mul(stride).ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "training payload estimate overflow",
            )
        })
    };
    let add = |parts: &[u64]| PlanMemoryBreakdown::add(parts, "host_bytes");
    // Historical SH0 parameters and moment arrays each contain fourteen f64s.
    let model_parameter_bytes = mul(sources, 112)?;
    let moment_bytes = mul(sources, 112)?;
    let adam_bytes = add(&[moment_bytes, moment_bytes, 64])?;
    let gradient_bytes = add(&[mul(sources, 120)?, 256])?;
    let request_bytes = mul(sources, 112)?;
    let image_bytes = mul(
        mul(pixels, 3)?,
        dataset.train_images.min(resolved.max_train_batch_size),
    )?;
    let supervision_bytes = mul(pixels, 24)?;
    let pixel_gradient_bytes = mul(pixels, 48)?;
    let base = add(&[model_parameter_bytes, adam_bytes, gradient_bytes])?;
    let during_forward = add(&[base, request_bytes, forward_host])?;
    let during_loss = add(&[
        base,
        request_bytes,
        forward_retained,
        supervision_bytes,
        pixel_gradient_bytes,
    ])?;
    let during_backward = add(&[
        base,
        request_bytes,
        forward_retained,
        pixel_gradient_bytes,
        backward_host,
    ])?;
    let optimizer_update_bytes = add(&[model_parameter_bytes, moment_bytes, moment_bytes])?;
    let during_update = add(&[base, optimizer_update_bytes])?;
    Ok(PlanMemoryBreakdown {
        model_parameter_bytes,
        sh_bytes: 0,
        adam_bytes,
        image_bytes,
        supervision_bytes,
        sort_pair_bytes: mul(pairs, 16)?,
        forward_state_bytes: forward_retained,
        growth_migration_bytes: 0,
        snapshot_bytes: 0,
        host_peak_bytes: add(&[
            image_bytes,
            during_forward
                .max(during_loss)
                .max(during_backward)
                .max(during_update),
        ])?,
        device_peak_bytes: forward_gpu.max(backward_gpu),
        max_buffer_bytes: max_buffer,
        gradient_bytes,
        request_bytes,
        optimizer_update_bytes,
        render_forward_host_peak_bytes: forward_host,
        render_backward_host_peak_bytes: backward_host,
        native_initialization_peak_bytes: 0,
        native_retained_payload_bytes: 0,
    })
}

fn estimate_memory(
    dataset: &DatasetSummary,
    resolved: &ResolvedTrainOptions,
    config: &TrainConfig,
) -> Result<PlanMemoryBreakdown, DomainError> {
    let mut memory = estimate_gpu_loss_step_memory(dataset, resolved, config)?;
    let native = NativeInitPlanFacts::for_dataset(dataset, config)?;
    memory.native_initialization_peak_bytes = native.initialization_peak_bytes;
    memory.native_retained_payload_bytes = native.retained_payload_bytes;
    Ok(memory)
}

/// Schema-5/6 shared default-worker step estimator (SH0/f64 + GPU loss).
/// Does not include native-init facts; callers attach those independently.
fn estimate_gpu_loss_step_memory(
    dataset: &DatasetSummary,
    resolved: &ResolvedTrainOptions,
    config: &TrainConfig,
) -> Result<PlanMemoryBreakdown, DomainError> {
    let mut memory = configured_host_loss_memory(dataset, resolved, config)?;
    let weights = crate::resolve_native_default_loss_weights(config)?;
    let (loss_peak, loss_buffer) =
        crate::native_default_loss_gpu_bounds(dataset.max_width, dataset.max_height, weights)?;
    // Existing render stages finish their submissions and retain host state,
    // so loss and renderer device scratch do not overlap. Caller-live buffers
    // are charged separately at runtime before each graph dispatch.
    memory.device_peak_bytes = memory.device_peak_bytes.max(loss_peak);
    memory.max_buffer_bytes = memory.max_buffer_bytes.max(loss_buffer);
    Ok(memory)
}

// Schema-4 host-loss/snapshot estimator. Its fields, config interpretation and
// render/loss bounds are unchanged by the schema-5 GPU execution transition.
fn configured_host_loss_memory(
    dataset: &DatasetSummary,
    resolved: &ResolvedTrainOptions,
    config: &TrainConfig,
) -> Result<PlanMemoryBreakdown, DomainError> {
    use spirula_core::GaussianSplat;
    use spirula_render::{
        ParameterGradient, PixelGradient, TilePair, TrainingForwardOptions, TrainingRenderBounds,
    };
    use std::mem::size_of;

    let sources = dataset.point_count.max(1);
    let render = TrainingRenderBounds::for_shape(
        dataset.max_width,
        dataset.max_height,
        sources,
        TrainingForwardOptions::default(),
    )?;
    let mul = |count: u64, stride: u64| {
        count.checked_mul(stride).ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "training payload estimate overflow",
            )
        })
    };
    let add = |parts: &[u64]| PlanMemoryBreakdown::add(parts, "host_bytes");
    // Actual current step layout: SH0 parameters and Adam moments are f64.
    // Higher SH/growth/resume owners are not implemented by this payload scope.
    let model_parameter_bytes = mul(sources, size_of::<crate::TrainableSplat>() as u64)?;
    let moment_bytes = mul(sources, size_of::<[f64; 14]>() as u64)?;
    let adam_bytes = add(&[moment_bytes, moment_bytes, 64])?;
    let gradient_bytes = add(&[mul(sources, size_of::<ParameterGradient>() as u64)?, 256])?;
    let request_bytes = mul(sources, size_of::<GaussianSplat>() as u64)?;
    let image_bytes = mul(
        mul(render.pixels, 3)?,
        dataset.train_images.min(resolved.max_train_batch_size),
    )?;
    let supervision_bytes = mul(render.pixels, size_of::<[f64; 3]>() as u64)?;
    let pixel_gradient_bytes = mul(render.pixels, size_of::<PixelGradient>() as u64)?;
    let loss_weights = crate::resolve_native_default_loss_weights(config)?;
    let native_loss_peak =
        crate::native_default_loss_host_peak(dataset.max_width, dataset.max_height, loss_weights)?;
    let native_loss_staging = mul(render.pixels, 2 * 3 * 4)?;
    let configured_loss_bytes = add(&[native_loss_peak, native_loss_staging])?;
    let base = add(&[model_parameter_bytes, adam_bytes, gradient_bytes])?;
    let during_forward = add(&[base, request_bytes, render.forward_host_peak_bytes])?;
    let during_loss = add(&[
        base,
        request_bytes,
        render.forward_retained_host_bytes,
        supervision_bytes,
        pixel_gradient_bytes,
        configured_loss_bytes,
    ])?;
    let during_backward = add(&[
        base,
        request_bytes,
        render.forward_retained_host_bytes,
        pixel_gradient_bytes,
        render.backward_host_peak_bytes,
    ])?;
    let optimizer_update_bytes = add(&[model_parameter_bytes, moment_bytes, moment_bytes])?;
    let during_update = add(&[base, optimizer_update_bytes])?;
    // A save/resume snapshot retains a second typed copy of the model and
    // both Adam moment arrays while the live training state remains resident.
    // JSON encoding is a persistence concern; this owner bound covers the
    // in-memory snapshot payload before atomic publication.
    let snapshot_bytes = add(&[model_parameter_bytes, adam_bytes])?;
    let during_snapshot = add(&[base, snapshot_bytes])?;
    Ok(PlanMemoryBreakdown {
        model_parameter_bytes,
        sh_bytes: 0,
        adam_bytes,
        image_bytes,
        supervision_bytes,
        sort_pair_bytes: mul(render.pair_bound, size_of::<TilePair>() as u64)?,
        forward_state_bytes: render.forward_retained_host_bytes,
        growth_migration_bytes: 0,
        snapshot_bytes,
        host_peak_bytes: add(&[
            image_bytes,
            during_forward
                .max(during_loss)
                .max(during_backward)
                .max(during_update)
                .max(during_snapshot),
        ])?,
        device_peak_bytes: render
            .forward_gpu_peak_bytes
            .max(render.backward_gpu_peak_bytes),
        max_buffer_bytes: render.max_buffer_bytes,
        gradient_bytes,
        request_bytes,
        optimizer_update_bytes,
        render_forward_host_peak_bytes: render.forward_host_peak_bytes,
        render_backward_host_peak_bytes: render.backward_host_peak_bytes,
        native_initialization_peak_bytes: 0,
        native_retained_payload_bytes: 0,
    })
}

fn parse_native_init(value: Option<&Value>) -> Result<NativeInitPlanFacts, DomainError> {
    let object = value.and_then(Value::as_object).ok_or_else(|| {
        error(
            ErrorCode::MalformedRecord,
            "native_init",
            "native_init section missing",
        )
    })?;
    Ok(NativeInitPlanFacts {
        source_count: required_u64(object, "source_count")?,
        distinct_count: required_u64(object, "distinct_count")?,
        count: required_u64(object, "count")?,
        capacity: required_u64(object, "capacity")?,
        sh_degree: u32::try_from(required_u64(object, "sh_degree")?).map_err(|_| {
            error(
                ErrorCode::ValueOutOfRange,
                "sh_degree",
                "native_init sh_degree exceeds u32",
            )
        })?,
        sb_lobes: u32::try_from(required_u64(object, "sb_lobes")?).map_err(|_| {
            error(
                ErrorCode::ValueOutOfRange,
                "sb_lobes",
                "native_init sb_lobes exceeds u32",
            )
        })?,
        initialization_peak_bytes: required_u64(object, "initialization_peak_bytes")?,
        retained_payload_bytes: required_u64(object, "retained_payload_bytes")?,
    })
}

#[cfg(test)]
fn hex_digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn digest_serialization_failed() -> DomainError {
    error(
        ErrorCode::Internal,
        "digest",
        "canonical plan serialization failed",
    )
}

fn write_raw<W: Write + ?Sized>(w: &mut W, bytes: &[u8]) -> Result<(), DomainError> {
    w.write_all(bytes)
        .map_err(|_| digest_serialization_failed())
}

macro_rules! write_json_part {
    ($w:expr, $value:expr) => {{
        serde_json::to_writer(&mut *$w, &$value).map_err(|_| digest_serialization_failed())?;
    }};
}

#[cfg(test)]
#[derive(Default)]
struct ByteCountWriter(u64);

#[cfg(test)]
impl Write for ByteCountWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len() as u64);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct DigestWriter<'a>(&'a mut Sha256);

impl Write for DigestWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) fn write_canonical_digest_payload<W: Write + ?Sized>(
    plan: &TrainPlan,
    cancel: &CancelToken,
    w: &mut W,
) -> Result<(), DomainError> {
    cancel.check()?;
    plan.validate_format()?;
    validate_digest_version(&plan.digest_version)?;
    let include_consumers = plan.format != PlanFormat::LegacyV1;
    let include_max_steps = plan.format != PlanFormat::LegacyV1;
    write_raw(w, b"{")?;
    write_raw(w, b"\"budget\":")?;
    write_budget(w, &plan.budget)?;
    write_raw(w, b",\"config\":")?;
    write_json_part!(w, plan.config);
    write_raw(w, b",\"dataset\":")?;
    write_dataset(w, &plan.dataset)?;
    write_raw(w, b",\"digest_version\":")?;
    write_json_part!(w, plan.digest_version);
    if include_consumers {
        write_raw(w, b",\"field_consumers\":")?;
        write_field_consumers(w, &plan.field_consumers, cancel)?;
    }
    write_raw(w, b",\"gpu\":")?;
    write_gpu(w, &plan.gpu)?;
    if let Some(contract) = plan.memory_contract() {
        write_raw(w, b",\"memory_contract\":")?;
        write_json_part!(w, contract);
    }
    if let Some(native) = plan.native_init {
        write_raw(w, b",\"native_init\":{\"capacity\":")?;
        write_json_part!(w, native.capacity);
        write_raw(w, b",\"count\":")?;
        write_json_part!(w, native.count);
        write_raw(w, b",\"distinct_count\":")?;
        write_json_part!(w, native.distinct_count);
        write_raw(w, b",\"initialization_peak_bytes\":")?;
        write_json_part!(w, native.initialization_peak_bytes);
        write_raw(w, b",\"retained_payload_bytes\":")?;
        write_json_part!(w, native.retained_payload_bytes);
        write_raw(w, b",\"sb_lobes\":")?;
        write_json_part!(w, native.sb_lobes);
        write_raw(w, b",\"sh_degree\":")?;
        write_json_part!(w, native.sh_degree);
        write_raw(w, b",\"source_count\":")?;
        write_json_part!(w, native.source_count);
        write_raw(w, b"}")?;
    }
    write_raw(w, b",\"required_device_bytes\":")?;
    write_json_part!(w, plan.required_device_bytes);
    write_raw(w, b",\"resolved\":")?;
    write_resolved(w, &plan.resolved, include_max_steps)?;
    write_raw(w, b",\"schema_version\":")?;
    write_json_part!(w, plan.schema_version);
    write_raw(w, b",\"unknown_fields\":")?;
    write_unknown_fields(w, &plan.unknown_fields, cancel)?;
    write_raw(w, b"}")?;
    cancel.check()?;
    Ok(())
}

fn write_budget<W: Write + ?Sized>(w: &mut W, budget: &PlanBudget) -> Result<(), DomainError> {
    write_raw(w, b"{\"device_bytes\":")?;
    write_json_part!(w, budget.device_bytes);
    write_raw(w, b",\"host_bytes\":")?;
    write_json_part!(w, budget.host_bytes);
    write_raw(w, b"}")?;
    Ok(())
}

fn write_dataset<W: Write + ?Sized>(
    w: &mut W,
    dataset: &DatasetSummary,
) -> Result<(), DomainError> {
    write_raw(w, b"{\"dataset_id\":")?;
    write_json_part!(w, dataset.dataset_id);
    write_raw(w, b",\"eval_images\":")?;
    write_json_part!(w, dataset.eval_images);
    write_raw(w, b",\"max_height\":")?;
    write_json_part!(w, dataset.max_height);
    write_raw(w, b",\"max_width\":")?;
    write_json_part!(w, dataset.max_width);
    write_raw(w, b",\"point_count\":")?;
    write_json_part!(w, dataset.point_count);
    write_raw(w, b",\"train_images\":")?;
    write_json_part!(w, dataset.train_images);
    write_raw(w, b",\"validation_images\":")?;
    write_json_part!(w, dataset.validation_images);
    write_raw(w, b"}")?;
    Ok(())
}

fn write_resolved<W: Write + ?Sized>(
    w: &mut W,
    resolved: &ResolvedTrainOptions,
    include_max_steps: bool,
) -> Result<(), DomainError> {
    write_raw(w, b"{\"eval_interval\":")?;
    write_json_part!(w, resolved.eval_interval);
    write_raw(w, b",\"iterations\":")?;
    write_json_part!(w, resolved.iterations);
    write_raw(w, b",\"loss\":")?;
    write_json_part!(w, resolved.loss);
    write_raw(w, b",\"max_splats\":")?;
    write_json_part!(w, resolved.max_splats);
    if include_max_steps {
        write_raw(w, b",\"max_steps\":")?;
        write_json_part!(w, resolved.max_steps);
    }
    write_raw(w, b",\"max_train_batch_size\":")?;
    write_json_part!(w, resolved.max_train_batch_size);
    write_raw(w, b",\"primitive\":")?;
    write_json_part!(w, resolved.primitive);
    write_raw(w, b",\"sh_degree\":")?;
    write_json_part!(w, resolved.sh_degree);
    write_raw(w, b",\"train_split_percent\":")?;
    write_json_part!(w, resolved.train_split_percent);
    write_raw(w, b",\"validation_split_percent\":")?;
    write_json_part!(w, resolved.validation_split_percent);
    write_raw(w, b"}")?;
    Ok(())
}

fn write_gpu<W: Write + ?Sized>(w: &mut W, gpu: &ResolvedGpuPlan) -> Result<(), DomainError> {
    write_raw(w, b"{\"adapter_name\":")?;
    write_json_part!(w, gpu.adapter_name);
    write_raw(w, b",\"backend\":")?;
    write_json_part!(w, gpu.backend);
    write_raw(w, b",\"float32_atomic_add\":")?;
    write_json_part!(w, gpu.float32_atomic_add);
    write_raw(w, b",\"max_buffer_size\":")?;
    write_json_part!(w, gpu.max_buffer_size);
    write_raw(w, b",\"max_compute_workgroup_storage_size\":")?;
    write_json_part!(w, gpu.max_compute_workgroup_storage_size);
    write_raw(w, b",\"max_storage_buffers_per_shader_stage\":")?;
    write_json_part!(w, gpu.max_storage_buffers_per_shader_stage);
    write_raw(w, b",\"shader_f16\":")?;
    write_json_part!(w, gpu.shader_f16);
    write_raw(w, b",\"subgroup\":")?;
    write_json_part!(w, gpu.subgroup);
    write_raw(w, b",\"timestamp_query\":")?;
    write_json_part!(w, gpu.timestamp_query);
    write_raw(w, b"}")?;
    Ok(())
}

fn write_field_consumers<W: Write + ?Sized>(
    w: &mut W,
    bindings: &[FieldConsumerBinding],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    write_raw(w, b"[")?;
    for (index, binding) in bindings.iter().enumerate() {
        if index > 0 {
            write_raw(w, b",")?;
        }
        if index.is_multiple_of(32) {
            cancel.check()?;
        }
        write_raw(w, b"{\"consumer\":")?;
        write_json_part!(w, binding.consumer);
        write_raw(w, b",\"field\":")?;
        write_json_part!(w, binding.field);
        write_raw(w, b",\"resolved\":")?;
        write_json_part!(w, binding.resolved);
        write_raw(w, b",\"role\":")?;
        write_json_part!(w, binding.role);
        write_raw(w, b"}")?;
    }
    write_raw(w, b"]")?;
    Ok(())
}

fn write_unknown_fields<W: Write + ?Sized>(
    w: &mut W,
    fields: &[UnknownField],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let mut order = Vec::new();
    order.try_reserve_exact(fields.len()).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "plan_transient_bytes",
            "digest sort allocation failed",
        )
    })?;
    if order.capacity() != fields.len() {
        return Err(error(
            ErrorCode::AllocationFailed,
            "plan_transient_bytes",
            "digest sort capacity exceeds admitted indices",
        ));
    }
    order.extend(0..fields.len());
    order.sort_unstable_by(|left, right| {
        fields[*left]
            .name
            .cmp(&fields[*right].name)
            .then(fields[*left].raw.cmp(&fields[*right].raw))
    });
    write_raw(w, b"[")?;
    for (index, field_idx) in order.iter().enumerate() {
        let field = &fields[*field_idx];
        if index > 0 {
            write_raw(w, b",")?;
        }
        if index.is_multiple_of(8) {
            cancel.check()?;
        }
        write_raw(w, b"{\"name\":")?;
        write_json_part!(w, field.name);
        write_raw(w, b",\"raw\":")?;
        write_json_part!(w, field.raw);
        write_raw(w, b"}")?;
    }
    write_raw(w, b"]")?;
    Ok(())
}

fn parse_dataset(value: Option<&Value>) -> Result<DatasetSummary, DomainError> {
    let object = value.and_then(Value::as_object).ok_or_else(|| {
        error(
            ErrorCode::MalformedRecord,
            "dataset",
            "dataset section missing",
        )
    })?;
    Ok(DatasetSummary {
        dataset_id: required_str(object, "dataset_id")?,
        train_images: required_u64(object, "train_images")?,
        eval_images: required_u64(object, "eval_images")?,
        validation_images: required_u64(object, "validation_images")?,
        point_count: required_u64(object, "point_count")?,
        max_width: u32::try_from(required_u64(object, "max_width")?)
            .map_err(|_| error(ErrorCode::ValueOutOfRange, "max_width", "width exceeds u32"))?,
        max_height: u32::try_from(required_u64(object, "max_height")?).map_err(|_| {
            error(
                ErrorCode::ValueOutOfRange,
                "max_height",
                "height exceeds u32",
            )
        })?,
    })
}
fn parse_resolved(value: Option<&Value>) -> Result<ResolvedTrainOptions, DomainError> {
    let o = value.and_then(Value::as_object).ok_or_else(|| {
        error(
            ErrorCode::MalformedRecord,
            "resolved",
            "resolved section missing",
        )
    })?;
    let iterations = required_u64(o, "iterations")?;
    // Only the pre-strategy schema-1 layout omits max_steps. Present malformed
    // values must fail instead of being silently defaulted.
    let max_steps = if o.contains_key("max_steps") {
        required_u64(o, "max_steps")?
    } else {
        iterations
    };
    Ok(ResolvedTrainOptions {
        primitive: required_str(o, "primitive")?,
        sh_degree: u32::try_from(required_u64(o, "sh_degree")?)
            .map_err(|_| error(ErrorCode::ValueOutOfRange, "sh_degree", "invalid sh degree"))?,
        iterations,
        max_steps,
        eval_interval: required_u64(o, "eval_interval")?,
        train_split_percent: u32::try_from(required_u64(o, "train_split_percent")?).map_err(
            |_| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "train_split_percent",
                    "invalid split",
                )
            },
        )?,
        validation_split_percent: u32::try_from(required_u64(o, "validation_split_percent")?)
            .map_err(|_| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "validation_split_percent",
                    "invalid split",
                )
            })?,
        max_splats: required_u64(o, "max_splats")?,
        max_train_batch_size: required_u64(o, "max_train_batch_size")?,
        loss: required_str(o, "loss")?,
    })
}

fn parse_field_consumers(value: Option<&Value>) -> Result<Vec<FieldConsumerBinding>, DomainError> {
    let Some(value) = value else {
        // Pre-S01 plans retain an absent ledger; never invent signed fields.
        return Ok(Vec::new());
    };
    let array = value.as_array().ok_or_else(|| {
        error(
            ErrorCode::MalformedRecord,
            "field_consumers",
            "field_consumers must be an array",
        )
    })?;
    array
        .iter()
        .map(|entry| {
            let o = entry.as_object().ok_or_else(|| {
                error(
                    ErrorCode::MalformedRecord,
                    "field_consumers",
                    "field consumer must be an object",
                )
            })?;
            let resolved = match o.get("resolved") {
                None | Some(Value::Null) => None,
                Some(Value::String(text)) => Some(text.clone()),
                Some(_) => {
                    return Err(error(
                        ErrorCode::MalformedRecord,
                        "field_consumers",
                        "resolved must be string or null",
                    ));
                }
            };
            Ok(FieldConsumerBinding {
                field: required_str(o, "field")?,
                role: required_str(o, "role")?,
                consumer: required_str(o, "consumer")?,
                resolved,
            })
        })
        .collect()
}
fn parse_gpu(value: Option<&Value>) -> Result<ResolvedGpuPlan, DomainError> {
    let o = value
        .and_then(Value::as_object)
        .ok_or_else(|| error(ErrorCode::MalformedRecord, "gpu", "gpu section missing"))?;
    Ok(ResolvedGpuPlan {
        adapter_name: required_str(o, "adapter_name")?,
        backend: required_str(o, "backend")?,
        subgroup: required_bool(o, "subgroup")?,
        shader_f16: required_bool(o, "shader_f16")?,
        timestamp_query: required_bool(o, "timestamp_query")?,
        float32_atomic_add: required_bool(o, "float32_atomic_add")?,
        max_buffer_size: required_u64(o, "max_buffer_size")?,
        max_storage_buffers_per_shader_stage: u32::try_from(required_u64(
            o,
            "max_storage_buffers_per_shader_stage",
        )?)
        .map_err(|_| {
            error(
                ErrorCode::ValueOutOfRange,
                "max_storage_buffers_per_shader_stage",
                "invalid limit",
            )
        })?,
        max_compute_workgroup_storage_size: u32::try_from(required_u64(
            o,
            "max_compute_workgroup_storage_size",
        )?)
        .map_err(|_| {
            error(
                ErrorCode::ValueOutOfRange,
                "max_compute_workgroup_storage_size",
                "invalid limit",
            )
        })?,
    })
}
fn parse_budget(value: Option<&Value>) -> Result<PlanBudget, DomainError> {
    let o = value.and_then(Value::as_object).ok_or_else(|| {
        error(
            ErrorCode::MalformedRecord,
            "budget",
            "budget section missing",
        )
    })?;
    Ok(PlanBudget {
        host_bytes: required_u64(o, "host_bytes")?,
        device_bytes: required_u64(o, "device_bytes")?,
    })
}
fn parse_unknown(value: Option<&Value>) -> Result<Vec<UnknownField>, DomainError> {
    let a = value.and_then(Value::as_array).ok_or_else(|| {
        error(
            ErrorCode::MalformedRecord,
            "unknown_fields",
            "unknown fields missing",
        )
    })?;
    a.iter()
        .map(|v| {
            let o = v.as_object().ok_or_else(|| {
                error(
                    ErrorCode::MalformedRecord,
                    "unknown_fields",
                    "unknown field must be object",
                )
            })?;
            Ok(UnknownField {
                name: required_str(o, "name")?,
                raw: required_str(o, "raw")?,
            })
        })
        .collect()
}
fn required_str(o: &Map<String, Value>, key: &str) -> Result<String, DomainError> {
    o.get(key)
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .ok_or_else(|| error(ErrorCode::MalformedRecord, key, "string field missing"))
}
fn required_u64(o: &Map<String, Value>, key: &str) -> Result<u64, DomainError> {
    o.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| error(ErrorCode::MalformedRecord, key, "integer field missing"))
}
fn required_bool(o: &Map<String, Value>, key: &str) -> Result<bool, DomainError> {
    o.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| error(ErrorCode::MalformedRecord, key, "boolean field missing"))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn dataset() -> DatasetSummary {
        DatasetSummary {
            dataset_id: "tiny-colmap".into(),
            train_images: 1,
            eval_images: 0,
            validation_images: 0,
            point_count: 4,
            max_width: 64,
            max_height: 48,
        }
    }

    #[test]
    fn frozen_schema3_memory_matches_archived_writer_across_shapes() {
        let cases: Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-plan/step-v3/memory-bounds.json"
        ))
        .unwrap();
        for case in cases.as_array().unwrap() {
            let config = TrainConfig {
                sh_degree: 0,
                cap_max: 64,
                max_train_batch_size: case["batch"].as_i64().unwrap() as i32,
                ..Default::default()
            };
            let dataset = DatasetSummary {
                point_count: case["points"].as_u64().unwrap(),
                max_width: case["width"].as_u64().unwrap() as u32,
                max_height: case["height"].as_u64().unwrap() as u32,
                train_images: case["train_images"].as_u64().unwrap(),
                ..dataset()
            };
            let memory =
                historical_step_memory(&dataset, &resolve_options(&config).unwrap()).unwrap();
            let actual = json!({
                "model_parameter_bytes": memory.model_parameter_bytes,
                "sh_bytes": memory.sh_bytes,
                "adam_bytes": memory.adam_bytes,
                "image_bytes": memory.image_bytes,
                "supervision_bytes": memory.supervision_bytes,
                "sort_pair_bytes": memory.sort_pair_bytes,
                "forward_state_bytes": memory.forward_state_bytes,
                "growth_migration_bytes": memory.growth_migration_bytes,
                "snapshot_bytes": memory.snapshot_bytes,
                "host_peak_bytes": memory.host_peak_bytes,
                "device_peak_bytes": memory.device_peak_bytes,
                "max_buffer_bytes": memory.max_buffer_bytes,
                "gradient_bytes": memory.gradient_bytes,
                "request_bytes": memory.request_bytes,
                "optimizer_update_bytes": memory.optimizer_update_bytes,
                "render_forward_host_peak_bytes": memory.render_forward_host_peak_bytes,
                "render_backward_host_peak_bytes": memory.render_backward_host_peak_bytes,
            });
            assert_eq!(actual, case["memory"], "shape {case}");
        }
    }

    #[test]
    fn default_resolves_and_roundtrips_digest() {
        let plan = resolve_train_plan_from_config(
            TrainConfig::default(),
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        assert_eq!(plan.schema_version, TRAIN_PLAN_SCHEMA_VERSION);
        plan.verify_digest().unwrap();
        let text = plan.to_json().unwrap();
        let restored = TrainPlan::from_json(&text).unwrap();
        assert_eq!(restored.digest, plan.digest);
        assert_eq!(restored.to_json().unwrap(), text);
    }
    #[test]
    fn nonfinite_and_range_are_rejected() {
        let config = TrainConfig {
            train_split_fraction: f32::NAN,
            ..TrainConfig::default()
        };
        let err = resolve_train_plan_from_config(
            config,
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
        let config = TrainConfig {
            sh_degree: 4,
            ..TrainConfig::default()
        };
        let err = resolve_train_plan_from_config(
            config,
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);

        let config = TrainConfig {
            means_lr: f32::NAN,
            ..TrainConfig::default()
        };
        let err = resolve_train_plan_from_config(
            config,
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);

        let config = TrainConfig {
            cap_max: -1,
            ..TrainConfig::default()
        };
        let err = resolve_train_plan_from_config(
            config,
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);

        let config = TrainConfig {
            train_split_fraction: 0.8,
            validation_fraction: 0.3,
            ..TrainConfig::default()
        };
        let err = resolve_train_plan_from_config(
            config,
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }
    #[test]
    fn unsupported_combo_and_gpu_gap_are_explicit() {
        let config = TrainConfig {
            primitive: "2dgs".into(),
            ..TrainConfig::default()
        };
        let err = resolve_train_plan_from_config(
            config,
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
        let err =
            resolve_train_plan_from_config(TrainConfig::default(), dataset(), None).unwrap_err();
        assert_eq!(err.code(), ErrorCode::NoAdapter);
    }
    #[test]
    fn unknown_fields_change_digest_but_not_resolved_behavior() {
        let mut req = TrainPlanRequest::new(
            TrainConfig::default(),
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        );
        let a = resolve_train_plan(&req).unwrap();
        req.unknown_fields.push(UnknownField {
            name: "future_option".into(),
            raw: "true".into(),
        });
        let b = resolve_train_plan(&req).unwrap();
        assert_ne!(a.digest, b.digest);
        assert_eq!(a.resolved, b.resolved);
    }

    #[test]
    fn loaded_unknown_fields_are_preserved_and_canonicalized() {
        let loaded = LoadedTrainConfig::parse(
            r#"{"schema_version":1,"primitive":"3dgs","future_option":{"enabled":true}}"#,
        )
        .unwrap();
        let mut request = TrainPlanRequest::from_loaded_config(
            &loaded,
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        );
        // Unit test exercises unknown-field digests; production paths keep the guard.
        request.allow_synthetic_gpu = true;
        let plan = resolve_train_plan(&request).unwrap();
        assert_eq!(plan.unknown_fields.len(), 1);
        let text = plan.to_json().unwrap();
        assert!(text.contains("future_option"));
        assert_eq!(TrainPlan::from_json(&text).unwrap().digest, plan.digest);

        let mut reordered = request;
        reordered.unknown_fields = vec![
            UnknownField {
                name: "zeta".into(),
                raw: "1".into(),
            },
            UnknownField {
                name: "alpha".into(),
                raw: "2".into(),
            },
        ];
        let mut sorted = reordered.clone();
        sorted.unknown_fields.reverse();
        assert_eq!(
            resolve_train_plan(&reordered).unwrap().digest,
            resolve_train_plan(&sorted).unwrap().digest
        );
    }

    #[test]
    fn saved_plan_rejects_digest_version_and_semantic_tampering() {
        let plan = resolve_train_plan_from_config(
            TrainConfig::default(),
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        let mut value: Value = serde_json::from_str(&plan.to_json().unwrap()).unwrap();
        value["digest_version"] = Value::String("sha256-other-v1".into());
        value["digest"] = Value::String(hex_digest(
            &serde_json::to_vec(&Value::Object(
                value
                    .as_object()
                    .unwrap()
                    .iter()
                    .filter(|(key, _)| key.as_str() != "digest")
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
            ))
            .unwrap(),
        ));
        let err = TrainPlan::from_json(&serde_json::to_string(&value).unwrap()).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnsupportedVersion);

        let mut value: Value = serde_json::from_str(&plan.to_json().unwrap()).unwrap();
        value["required_device_bytes"] = Value::from(1_u64);
        let err = TrainPlan::from_json(&serde_json::to_string(&value).unwrap()).unwrap_err();
        assert_eq!(err.code(), ErrorCode::IntegrityMismatch);

        let mut value: Value = serde_json::from_str(&plan.to_json().unwrap()).unwrap();
        value["resolved"]["iterations"] = Value::from(1_u64);
        let payload = Value::Object(
            value
                .as_object()
                .unwrap()
                .iter()
                .filter(|(key, _)| key.as_str() != "digest")
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        );
        value["digest"] = Value::String(hex_digest(&serde_json::to_vec(&payload).unwrap()));
        let err = TrainPlan::from_json(&serde_json::to_string(&value).unwrap()).unwrap_err();
        assert_eq!(err.code(), ErrorCode::IntegrityMismatch);
    }

    #[test]
    fn loaded_config_rejects_synthetic_host_test_gpu() {
        let loaded =
            LoadedTrainConfig::parse(r#"{"schema_version":1,"primitive":"3dgs"}"#).unwrap();
        let request = TrainPlanRequest::from_loaded_config(
            &loaded,
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        );
        let err = resolve_train_plan(&request).unwrap_err();
        assert_eq!(err.code(), ErrorCode::NoAdapter);
        assert!(err.message().contains("host_test"));
    }

    #[test]
    fn num_iterations_and_max_steps_stay_independent() {
        let plan = resolve_train_plan_from_config(
            TrainConfig {
                num_iterations: 8,
                max_steps: Some(30_000),
                ..TrainConfig::default()
            },
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        assert_eq!(plan.resolved.iterations, 8);
        assert_eq!(plan.resolved.max_steps, 30_000);
        let num = plan
            .field_consumers
            .iter()
            .find(|b| b.field == "num_iterations")
            .unwrap();
        let max = plan
            .field_consumers
            .iter()
            .find(|b| b.field == "max_steps")
            .unwrap();
        assert_eq!(num.consumer, "worker.stop_iterations");
        assert_eq!(num.resolved.as_deref(), Some("8"));
        assert_eq!(max.consumer, "step.scheduled_adam_options");
        assert_eq!(max.resolved.as_deref(), Some("30000"));
        // 251 catalog fields + synthetic preset binding.
        assert_eq!(plan.field_consumers.len(), TRAIN_CONFIG_FIELDS.len() + 1);
    }

    #[test]
    fn field_change_updates_consumer_digest_or_rejects() {
        let base = resolve_train_plan_from_config(
            TrainConfig::default(),
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        let changed_stop = resolve_train_plan_from_config(
            TrainConfig {
                num_iterations: 4,
                max_steps: Some(30_000),
                ..TrainConfig::default()
            },
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        assert_ne!(base.digest, changed_stop.digest);
        assert_eq!(changed_stop.resolved.iterations, 4);
        assert_eq!(changed_stop.resolved.max_steps, 30_000);

        let retained = resolve_train_plan_from_config(
            TrainConfig {
                means_lr: 0.001,
                ..TrainConfig::default()
            },
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        assert_ne!(base.digest, retained.digest);
        assert_eq!(base.resolved, retained.resolved);

        let unsupported = resolve_train_plan_from_config(
            TrainConfig {
                primitive: "2dgs".into(),
                ..TrainConfig::default()
            },
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap_err();
        assert_eq!(unsupported.code(), ErrorCode::UnimplementedOption);
    }

    #[test]
    fn nms_plan_binds_mode_and_falloff_and_round_trips() {
        let mut config = TrainConfig {
            densify_loss_map_mode: "ssim_full_nms".into(),
            densify_nms_falloff: 0.5,
            ..Default::default()
        };
        let resolve = |config| {
            resolve_train_plan_from_config(
                config,
                dataset(),
                Some(GpuCapabilitySnapshot::host_test()),
            )
        };
        let first = resolve(config.clone()).unwrap();
        assert_eq!(
            TrainPlan::from_json(&first.to_json().unwrap())
                .unwrap()
                .digest,
            first.digest
        );
        config.densify_nms_falloff = 0.25;
        let softer = resolve(config.clone()).unwrap();
        assert_ne!(first.digest, softer.digest);
        config.densify_loss_map_mode = "ssim_cs_nms".into();
        assert_ne!(softer.digest, resolve(config.clone()).unwrap().digest);
        config.densify_nms_falloff = 1.01;
        let invalid = resolve(config).unwrap_err();
        assert_eq!(invalid.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(
            invalid.context_value(ContextKey::Field),
            Some("densify_nms_falloff")
        );
    }

    #[test]
    fn edge_score_train_plan_admits_both_modes_and_binds_robust_quantile() {
        let mut config = TrainConfig {
            densify_loss_map_mode: "edge_aware".into(),
            ..Default::default()
        };
        let resolve = |config| {
            resolve_train_plan_from_config(
                config,
                dataset(),
                Some(GpuCapabilitySnapshot::host_test()),
            )
        };
        let edge = resolve(config.clone()).unwrap();
        config.densify_loss_map_mode = "robust_edge_aware".into();
        let robust = resolve(config.clone()).unwrap();
        assert_ne!(edge.digest, robust.digest);
        assert_eq!(
            TrainPlan::from_json(&robust.to_json().unwrap())
                .unwrap()
                .digest,
            robust.digest
        );
        config.densify_robust_edge_aware_quantile = 0.375;
        assert_ne!(resolve(config).unwrap().digest, robust.digest);
    }

    #[test]
    fn budget_and_device_limit_failures_are_stable() {
        let mut request = TrainPlanRequest::new(
            TrainConfig::default(),
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        );
        request.budget.device_bytes = 1;
        let err = resolve_train_plan(&request).unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(err.context_value(ContextKey::Field), Some("device_bytes"));

        let tiny = GpuCapabilitySnapshot {
            adapter_name: "tiny".into(),
            backend: BackendKind::Noop,
            features: FeatureBits::default(),
            limits: AdapterLimits {
                max_buffer_size: 16,
                max_storage_buffers_per_shader_stage: 8,
                max_compute_workgroup_storage_size: 16_384,
            },
        };
        let err = resolve_train_plan_from_config(TrainConfig::default(), dataset(), Some(tiny))
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::NoAdapter);

        let blank = GpuCapabilitySnapshot {
            adapter_name: "  ".into(),
            ..GpuCapabilitySnapshot::host_test()
        };
        let err = resolve_train_plan_from_config(TrainConfig::default(), dataset(), Some(blank))
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::NoAdapter);
    }

    #[test]
    fn canonical_byte_len_respects_cancel_before_walk() {
        use spirula_core::CancelReason;

        let plan = resolve_train_plan_from_config(
            TrainConfig::default(),
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        let cancel = CancelToken::new();
        cancel.request(CancelReason::User);
        let err = plan.canonical_payload_byte_len(&cancel).unwrap_err();
        assert_eq!(err.code(), ErrorCode::Canceled);
    }

    #[test]
    fn digest_verify_scratch_is_sort_indices_and_hex_only() {
        let plan = resolve_train_plan_from_config(
            TrainConfig::default(),
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        let cancel = CancelToken::new();
        let scratch = plan.digest_verify_scratch_bytes(&cancel).unwrap();
        let sort = (plan.unknown_fields.len() as u64) * (size_of::<usize>() as u64);
        assert_eq!(scratch, sort + 64);
        assert_eq!(plan.compute_digest().unwrap().capacity(), 64);
    }

    #[test]
    fn streaming_digest_matches_value_tree_on_resolved_plan() {
        let plan = resolve_train_plan_from_config(
            TrainConfig::default(),
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        assert_eq!(
            plan.compute_digest().unwrap(),
            plan.compute_digest_via_value_tree().unwrap()
        );
        let value_len = serde_json::to_vec(&plan.payload_value()).unwrap().len() as u64;
        assert_eq!(
            plan.canonical_payload_byte_len(&CancelToken::new())
                .unwrap(),
            value_len
        );
    }

    #[test]
    fn streaming_digest_matches_archived_fixtures() {
        const LEGACY: &str =
            include_str!("../../../fixtures/train-plan/legacy-v1/default.plan.json");
        const STRATEGY_V2: &str =
            include_str!("../../../fixtures/train-plan/strategy-v2/default.plan.json");
        const STEP_V3: &str =
            include_str!("../../../fixtures/train-plan/step-v3/default.plan.json");
        const CONFIGURED_V4: &str =
            include_str!("../../../fixtures/train-plan/configured-v4/default.plan.json");
        for text in [LEGACY, STRATEGY_V2, STEP_V3, CONFIGURED_V4] {
            let plan = TrainPlan::from_json(text).unwrap();
            assert_eq!(
                plan.compute_digest().unwrap(),
                plan.compute_digest_via_value_tree().unwrap(),
                "fixture digest mismatch"
            );
        }
    }

    #[test]
    fn default_plan_consumers_cover_catalog_and_roundtrip() {
        let plan = resolve_train_plan_from_config(
            TrainConfig::default(),
            dataset(),
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        assert_eq!(plan.field_consumers.len(), TRAIN_CONFIG_FIELDS.len() + 1);
        assert!(
            plan.field_consumers
                .iter()
                .any(|b| b.role == "retained_compat")
        );
        assert!(
            plan.field_consumers
                .iter()
                .any(|b| b.field == "preset" && b.resolved.as_deref() == Some("3dgs"))
        );
        let text = plan.to_json().unwrap();
        assert!(text.contains("field_consumers"));
        assert!(text.contains("\"max_steps\""));
        let restored = TrainPlan::from_json(&text).unwrap();
        assert_eq!(restored.field_consumers, plan.field_consumers);
        assert_eq!(restored.resolved.max_steps, plan.resolved.iterations);
    }
}
