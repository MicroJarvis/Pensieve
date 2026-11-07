//! S03 production/native initialization consumer.
//!
//! Binds [`SeedLayout`] / [`ReferenceModelLayout`] facts to a prepared dataset
//! and signed [`TrainPlan`] before publishing a [`ReferenceSplatModel`]. This is
//! an opt-in seam for the native owner path; it does **not** migrate
//! `run_gpu_dataset` or the default [`crate::TrainingWorker`].
use crate::model::{REFERENCE_MODEL_CONTRACT, ReferenceModelLayout, ReferenceSplatModel};
use crate::{SeedLayout, TrainPlan};
use spirula_core::{
    CancelToken, ColorBasis, ContextKey, DomainError, ErrorCode, LoadedTrainConfig, TrainConfig,
    WorkingColorSpace,
};
use spirula_io::PreparedDataset;

/// Versioned contract for the production/native init binding (not a TrainPlan schema).
pub const NATIVE_PRODUCTION_INIT_CONTRACT: &str = "native-production-init-v1";

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("production-init")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

/// Explicit layout/plan/dataset identity recorded at successful admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeProductionInitIdentity {
    pub plan_digest: String,
    pub prepared_digest: String,
    pub source_count: usize,
    pub distinct_count: usize,
    pub count: usize,
    pub capacity: usize,
    pub color_basis: ColorBasis,
    pub color_space: WorkingColorSpace,
}

impl NativeProductionInitIdentity {
    pub fn model_contract(&self) -> &'static str {
        REFERENCE_MODEL_CONTRACT
    }
}

/// Published native model plus the identity that admitted it.
#[derive(Debug)]
pub struct NativeProductionInitialized {
    identity: NativeProductionInitIdentity,
    model: ReferenceSplatModel,
    initialization_peak_bytes: u64,
}

impl NativeProductionInitialized {
    pub fn contract() -> &'static str {
        NATIVE_PRODUCTION_INIT_CONTRACT
    }

    pub fn identity(&self) -> &NativeProductionInitIdentity {
        &self.identity
    }

    pub fn model(&self) -> &ReferenceSplatModel {
        &self.model
    }

    pub fn layout(&self) -> ReferenceModelLayout {
        self.model.layout()
    }

    pub fn initialization_peak_bytes(&self) -> u64 {
        self.initialization_peak_bytes
    }

    pub fn retained_host_bytes(&self) -> u64 {
        self.model.retained_host_bytes()
    }

    /// Move the native model out; identity facts remain available via [`Self::identity`].
    pub fn into_model(self) -> ReferenceSplatModel {
        self.model
    }

    pub fn into_parts(self) -> (NativeProductionInitIdentity, ReferenceSplatModel) {
        (self.identity, self.model)
    }
}

/// Allocation-free layout admission against prepared points, plan summary and
/// effective config. Does not publish a model.
pub fn admit_native_production_layout(
    plan: &TrainPlan,
    config: &TrainConfig,
    prepared: &PreparedDataset,
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<ReferenceModelLayout, DomainError> {
    cancel.check()?;
    plan.verify_digest().map_err(|e| {
        err(
            e.code(),
            "plan_digest",
            format!("production init plan digest failed: {e}"),
        )
    })?;
    crate::plan::validate_loaded_plan(plan).map_err(|e| {
        err(
            e.code(),
            "plan",
            format!("production init plan validation failed: {e}"),
        )
    })?;
    if plan.dataset.dataset_id != prepared.identity().digest {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "dataset_id",
            "prepared content differs from the training plan",
        ));
    }
    let source_count = prepared.dataset().points.num();
    if plan.dataset.point_count != source_count as u64 {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "point_count",
            format!(
                "plan point_count {} differs from prepared source count {source_count}",
                plan.dataset.point_count
            ),
        ));
    }
    if source_count == 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "points",
            "production init requires a nonempty source point cloud",
        ));
    }
    let plan_loaded = LoadedTrainConfig::parse(&plan.config).map_err(|e| {
        err(
            e.code(),
            "plan.config",
            format!("admitted plan config parse failed: {e}"),
        )
    })?;
    if !config.same_values(&plan_loaded.config) {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "plan.config",
            "supplied effective TrainConfig differs from admitted plan.config",
        ));
    }
    // Layout from prepared sources + effective config. Cap/preallocate/basis
    // come from the config, never from raw source count alone.
    let layout = ReferenceModelLayout::for_points(source_count, config)?;
    let seed = SeedLayout::for_points(source_count, config)?;
    if layout.source_count() != seed.source_count
        || layout.count() != seed.count
        || layout.capacity() != seed.capacity
        || layout.basis() != seed.color_basis
        || layout.color_space() != seed.splat_color_space
    {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "model_layout",
            "reference model layout diverged from seed layout facts",
        ));
    }
    // Equal coefficient-count bases (e.g. SH2/SB0 vs SH0/SB4) must not collapse.
    let plan_basis = ColorBasis::try_new(
        plan_loaded.config.sh_degree as u32,
        plan_loaded.config.sb_lobes as u32,
    )?;
    if plan_basis != layout.basis() {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "color_basis",
            "effective ColorBasis differs from plan.config SH/SB identity",
        ));
    }
    if layout.initialization_peak_bytes() > max_host_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "host_bytes",
            format!(
                "initialization peak {} exceeds host budget {max_host_bytes}",
                layout.initialization_peak_bytes()
            ),
        ));
    }
    if layout.storage_payload_bytes() > max_host_bytes {
        return Err(err(
            ErrorCode::AllocationFailed,
            "host_bytes",
            format!(
                "retained model payload {} exceeds host budget {max_host_bytes}",
                layout.storage_payload_bytes()
            ),
        ));
    }
    cancel.check()?;
    Ok(layout)
}

/// Admit layout/plan/dataset identity, then publish a native [`ReferenceSplatModel`].
/// On any failure no model is returned (initializer does not partially publish).
pub fn native_production_initialize(
    plan: &TrainPlan,
    config: &TrainConfig,
    prepared: &PreparedDataset,
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<NativeProductionInitialized, DomainError> {
    let layout = admit_native_production_layout(plan, config, prepared, max_host_bytes, cancel)?;
    let peak = layout.initialization_peak_bytes();
    // Initialize under the admitted peak; retained check happens inside try_from_seed.
    let model = ReferenceSplatModel::initialize(
        &prepared.dataset().points,
        config,
        max_host_bytes,
        cancel,
    )?;
    if model.layout() != layout {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "model_layout",
            "published model layout differs from admitted production layout",
        ));
    }
    if model.layout().count() != layout.count()
        || model.layout().capacity() != layout.capacity()
        || model.layout().basis() != layout.basis()
    {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "model_layout",
            "published count/capacity/basis drifted from admission",
        ));
    }
    // Higher-color stride must remain addressable (no SH0 truncate).
    let row = layout.basis().row_floats();
    let sh_len = model.tensors().features_sh.len();
    if sh_len != layout.capacity().saturating_mul(row) {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "features_sh",
            "higher SH/SB row was truncated at production publish",
        ));
    }
    cancel.check()?;
    Ok(NativeProductionInitialized {
        identity: NativeProductionInitIdentity {
            plan_digest: plan.digest.clone(),
            prepared_digest: prepared.identity().digest.clone(),
            source_count: layout.source_count(),
            distinct_count: layout.distinct_count(),
            count: layout.count(),
            capacity: layout.capacity(),
            color_basis: layout.basis(),
            color_space: layout.color_space(),
        },
        model,
        initialization_peak_bytes: peak,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::ColorBasis;

    #[test]
    fn contract_label_stable() {
        assert_eq!(
            NativeProductionInitialized::contract(),
            "native-production-init-v1"
        );
    }

    #[test]
    fn equal_coefficient_bases_remain_distinct() {
        let a = ColorBasis::try_new(2, 0).unwrap();
        let b = ColorBasis::try_new(0, 4).unwrap();
        assert_eq!(a.row_cells(), b.row_cells());
        assert_ne!(a, b);
    }
}
