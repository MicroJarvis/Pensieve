//! Allocation-free native owner **setup** host admission.
//!
//! Covers optional retained prepared-input payload (composed via
//! [`NativeOwnerSetupBounds::with_prepared_input`]; IO counts typed shells and
//! inspectable capacities only—BTreeMap node/unused-slot storage is outside
//! that IO contract), optional retained plan/config/prepared-digest payload
//! via [`NativeOwnerSetupBounds::with_plan_config_bytes`], simultaneous model
//! init/retain, FP32 optimizer + lifecycle age staging, uniform sampler peak,
//! and empty trace-sink ring storage before those owners allocate. Setup peak
//! is `prepared_input + plan_config + max(raw_init, raw_simultaneous)`,
//! independent of compose order for the two live-meta helpers. This is not
//! full lifecycle accounting: loader task/container metadata, parse/prepare
//! transient peak, plan.validate/digest serialization spikes, outer
//! application clones unless composed by the caller, allocator overhead,
//! decode/render/loss/update peaks, appearance, growth, persistence, and
//! process RSS remain outside this bound unless separately integrated.

use crate::{
    Level1StorageBounds, Level1StorageLayout, NativeFp32Optimizer, NativeUpdateBounds,
    ReferenceModelLayout, ReferenceSplatModel, growth_disabled_q1_uses_initialized_physical_rows,
};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_io::{BoundedSamplerTraceSink, NativeUniformSchedule};

/// Event-slot capacity used by [`crate::NativeModelOwnerStep::try_new`].
pub const NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY: usize = 256;

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("setup bounds error")
        .with_context(ContextKey::Field, field)
        .expect("setup bounds field")
}

/// Itemized setup host bound. Without prepared input, `setup_peak_bytes` is
/// the max of disjoint-stage peaks (initialization vs simultaneous retained
/// owners). With [`Self::with_prepared_input`], the immutable live input
/// payload is added to that max (not to each stage independently).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeOwnerSetupBounds {
    pub source_count: usize,
    pub distinct_count: usize,
    pub initialized_count: usize,
    /// Physical model/optimizer/packed row count after admission.
    pub allocated_capacity: usize,
    /// User `cap_max` kept in the effective config / digest (may exceed physical).
    pub logical_cap_max: usize,
    /// True when q1 + `refine_every=0` sized physical rows to initialized count.
    pub growth_disabled_q1_physical_fit: bool,
    pub color_row_floats: usize,
    /// Retained prepared-input payload (0 until [`Self::with_prepared_input`]).
    pub prepared_input_bytes: u64,
    /// Retained plan + config + prepared-digest payload (0 until
    /// [`Self::with_plan_config_bytes`]).
    pub plan_config_bytes: u64,
    pub model_initialization_peak_bytes: u64,
    pub model_retained_bytes: u64,
    pub optimizer_retained_bytes: u64,
    pub lifecycle_staging_bytes: u64,
    pub lifecycle_retained_bytes: u64,
    pub sampler_peak_bytes: u64,
    pub trace_sink_bytes: u64,
    /// Level-1 packed SH/Adam retained between steps (0 when quantization_level=0).
    pub level1_packed_retained_bytes: u64,
    /// Second packed allocation while a post-update candidate is staged (0 when q0).
    pub level1_packed_candidate_bytes: u64,
    /// Peak for live packed + candidate + tile staging (excludes FP32 owners).
    pub level1_packed_peak_bytes: u64,
    /// Physical-capacity FP32 model + optimizer/lifecycle buffers still retained for
    /// the existing split update path even when packed is canonical between steps.
    pub fp32_full_capacity_buffers_retained: bool,
    /// Retained appearance payload (0 when disabled).
    pub appearance_retained_bytes: u64,
    /// Simultaneous per-step appearance staging (0 when disabled).
    pub appearance_step_staging_bytes: u64,
    pub simultaneous_retained_bytes: u64,
    pub setup_peak_bytes: u64,
}

impl NativeOwnerSetupBounds {
    /// Allocation-free bound from an admitted layout, train-frame count and
    /// batch size. Trace capacity must match the owner constructor.
    ///
    /// `logical_cap_max` is the user `cap_max` (digest). Physical allocation is
    /// `layout.capacity()` and may be smaller under growth-disabled q1.
    pub fn for_layout(
        layout: ReferenceModelLayout,
        train_frame_count: usize,
        batch_size: usize,
        trace_sink_capacity: usize,
    ) -> Result<Self, DomainError> {
        Self::for_layout_with_logical_cap(
            layout,
            layout.capacity(),
            false,
            train_frame_count,
            batch_size,
            trace_sink_capacity,
        )
    }

    fn for_layout_with_logical_cap(
        layout: ReferenceModelLayout,
        logical_cap_max: usize,
        growth_disabled_q1_physical_fit: bool,
        train_frame_count: usize,
        batch_size: usize,
        trace_sink_capacity: usize,
    ) -> Result<Self, DomainError> {
        let update = NativeUpdateBounds::for_layout(layout)?;
        let staging = NativeFp32Optimizer::candidate_ages_staging_bytes(layout.capacity())?;
        let lifecycle_retained = update
            .retained_state_bytes
            .checked_add(64)
            .and_then(|v| v.checked_add(staging))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "lifecycle_bytes",
                    "lifecycle retained setup bytes overflow",
                )
            })?;
        let sampler =
            NativeUniformSchedule::host_peak_bound_for_batch(train_frame_count, batch_size)?;
        let trace = BoundedSamplerTraceSink::empty_storage_bound_bytes(trace_sink_capacity)?;
        let model_retained = layout.storage_payload_bytes();
        let model_init = layout.initialization_peak_bytes();
        let simultaneous = model_retained
            .checked_add(lifecycle_retained)
            .and_then(|v| v.checked_add(sampler))
            .and_then(|v| v.checked_add(trace))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "setup_host_bytes",
                    "simultaneous setup retained bytes overflow",
                )
            })?;
        Ok(Self {
            source_count: layout.source_count(),
            distinct_count: layout.distinct_count(),
            initialized_count: layout.count(),
            allocated_capacity: layout.capacity(),
            logical_cap_max,
            growth_disabled_q1_physical_fit,
            color_row_floats: layout.basis().row_floats(),
            prepared_input_bytes: 0,
            plan_config_bytes: 0,
            model_initialization_peak_bytes: model_init,
            model_retained_bytes: model_retained,
            optimizer_retained_bytes: update.retained_state_bytes,
            lifecycle_staging_bytes: staging,
            lifecycle_retained_bytes: lifecycle_retained,
            sampler_peak_bytes: sampler,
            trace_sink_bytes: trace,
            level1_packed_retained_bytes: 0,
            level1_packed_candidate_bytes: 0,
            level1_packed_peak_bytes: 0,
            fp32_full_capacity_buffers_retained: true,
            appearance_retained_bytes: 0,
            appearance_step_staging_bytes: 0,
            simultaneous_retained_bytes: simultaneous,
            setup_peak_bytes: model_init.max(simultaneous),
        })
    }

    pub fn for_points(
        source_count: usize,
        config: &TrainConfig,
        train_frame_count: usize,
        batch_size: usize,
        trace_sink_capacity: usize,
    ) -> Result<Self, DomainError> {
        if config.view_sampling == "deficit" {
            return Err(err(
                ErrorCode::InvalidArgument,
                "view_sampling",
                "deficit setup needs the prepared input frame count",
            ));
        }
        let layout = ReferenceModelLayout::for_points(source_count, config)?;
        Self::for_configured_layout(
            layout,
            config,
            train_frame_count,
            batch_size,
            trace_sink_capacity,
        )
    }

    pub fn for_prepared(
        prepared: &spirula_io::PreparedDataset,
        config: &TrainConfig,
        batch_size: usize,
        trace_sink_capacity: usize,
    ) -> Result<Self, DomainError> {
        let layout = ReferenceModelLayout::for_prepared(prepared, config)?;
        let train_count = prepared.dataset().split.train.len();
        let mut bounds = Self::for_configured_layout(
            layout,
            config,
            train_count,
            batch_size,
            trace_sink_capacity,
        )?;
        if config.view_sampling == "deficit" {
            if batch_size != 1 {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "view_sampling",
                    "deficit setup requires B1",
                ));
            }
            let peak = spirula_io::NativeDeficitSchedule::owner_host_peak_bound(
                train_count,
                prepared.dataset().frames.len(),
            )?;
            let extra = peak.checked_sub(bounds.sampler_peak_bytes).ok_or_else(|| {
                err(
                    ErrorCode::Internal,
                    "sampler_bytes",
                    "deficit setup peak fell below uniform bound",
                )
            })?;
            bounds.sampler_peak_bytes = peak;
            bounds.simultaneous_retained_bytes = bounds
                .simultaneous_retained_bytes
                .checked_add(extra)
                .ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "sampler_bytes",
                        "deficit setup peak overflow",
                    )
                })?;
            bounds.recompute_setup_peak()?;
        }
        Ok(bounds)
    }

    fn for_configured_layout(
        layout: ReferenceModelLayout,
        config: &TrainConfig,
        train_frame_count: usize,
        batch_size: usize,
        trace_sink_capacity: usize,
    ) -> Result<Self, DomainError> {
        let logical_cap = usize::try_from(config.cap_max).map_err(|_| {
            err(
                ErrorCode::ValueOutOfRange,
                "cap_max",
                "cap_max does not fit usize",
            )
        })?;
        let mut bounds = Self::for_layout_with_logical_cap(
            layout,
            logical_cap,
            growth_disabled_q1_uses_initialized_physical_rows(config),
            train_frame_count,
            batch_size,
            trace_sink_capacity,
        )?;
        if config.quantization_level == 1 {
            bounds = bounds.with_level1_quant(layout)?;
        }
        Ok(bounds)
    }

    /// Compose level-1 packed retained/candidate/peak into setup admission.
    /// FP32 model and optimizer full-capacity buffers remain accounted separately
    /// in `model_retained_bytes` / `optimizer_retained_bytes` /
    /// `lifecycle_retained_bytes`.
    pub fn with_level1_quant(mut self, layout: ReferenceModelLayout) -> Result<Self, DomainError> {
        if self.level1_packed_retained_bytes != 0 {
            return Err(err(
                ErrorCode::InvalidState,
                "level1_packed_bytes",
                "level-1 packed bounds already composed into setup",
            ));
        }
        let quant_layout = Level1StorageLayout::for_model_layout(layout)?;
        let quant = Level1StorageBounds::for_layout(quant_layout)?;
        self.level1_packed_retained_bytes = quant.retained_bytes;
        self.level1_packed_candidate_bytes = quant.candidate_allocation_bytes;
        self.level1_packed_peak_bytes = quant.host_peak_bytes;
        self.fp32_full_capacity_buffers_retained = true;
        self.simultaneous_retained_bytes = self
            .simultaneous_retained_bytes
            .checked_add(quant.retained_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "level1_packed_bytes",
                    "simultaneous setup retained overflow with level-1 packed",
                )
            })?;
        self.recompute_setup_peak()?;
        Ok(self)
    }

    fn recompute_setup_peak(&mut self) -> Result<(), DomainError> {
        // Historical contract: prepared + plan + max(raw_init, raw_simultaneous).
        // Appearance setup peak adds retained+step staging onto the init side and
        // step staging beside simultaneous (staging is not retained). When q1 is
        // composed, simultaneous already includes packed retained; setup encode may
        // also stage a candidate + tile beside that live packed.
        let appearance_setup_peak = self
            .appearance_retained_bytes
            .checked_add(self.appearance_step_staging_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "appearance_bytes",
                    "appearance setup peak overflow",
                )
            })?;
        let init = self
            .model_initialization_peak_bytes
            .checked_add(self.prepared_input_bytes)
            .and_then(|v| v.checked_add(self.plan_config_bytes))
            .and_then(|v| v.checked_add(appearance_setup_peak))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "setup_host_bytes",
                    "setup init peak overflow",
                )
            })?;
        let quant_extra = self
            .level1_packed_peak_bytes
            .saturating_sub(self.level1_packed_retained_bytes);
        let encode_peak = self
            .simultaneous_retained_bytes
            .checked_add(quant_extra)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "setup_host_bytes",
                    "setup simultaneous peak overflow with level-1 candidate",
                )
            })?;
        let simultaneous_with_app_staging = self
            .simultaneous_retained_bytes
            .checked_add(self.appearance_step_staging_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "appearance_bytes",
                    "simultaneous setup staging overflow with appearance",
                )
            })?;
        self.setup_peak_bytes = init
            .max(self.simultaneous_retained_bytes)
            .max(encode_peak)
            .max(simultaneous_with_app_staging);
        Ok(())
    }

    /// Compose appearance retained params/accum/staging tables plus setup-only frame
    /// workspace peak into admission. Step staging is **not** added to
    /// [`Self::simultaneous_retained_bytes`]; it is accounted only in setup peak.
    pub fn with_appearance_setup(
        mut self,
        retained_bytes: u64,
        step_staging_bytes: u64,
    ) -> Result<Self, DomainError> {
        if self.appearance_retained_bytes != 0 || self.appearance_step_staging_bytes != 0 {
            return Err(err(
                ErrorCode::InvalidState,
                "appearance_bytes",
                "appearance payload already composed into setup bounds",
            ));
        }
        self.appearance_retained_bytes = retained_bytes;
        self.appearance_step_staging_bytes = step_staging_bytes;
        self.simultaneous_retained_bytes = self
            .simultaneous_retained_bytes
            .checked_add(retained_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "appearance_bytes",
                    "simultaneous setup retained bytes overflow with appearance",
                )
            })?;
        self.recompute_setup_peak()?;
        Ok(self)
    }

    /// Compose immutable prepared-input payload into setup admission.
    ///
    /// Preserves [`Self::for_layout`] / [`Self::for_points`] fixture behavior
    /// when omitted (`prepared_input_bytes == 0`). With optional
    /// [`Self::with_plan_config_bytes`], peak is always
    /// `prepared_input + plan_config + max(raw_init, raw_simultaneous)`.
    pub fn with_prepared_input(mut self, prepared_input_bytes: u64) -> Result<Self, DomainError> {
        if self.prepared_input_bytes != 0 {
            return Err(err(
                ErrorCode::InvalidState,
                "prepared_input_bytes",
                "prepared input already composed into setup bounds",
            ));
        }
        self.prepared_input_bytes = prepared_input_bytes;
        self.simultaneous_retained_bytes = self
            .simultaneous_retained_bytes
            .checked_add(prepared_input_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "prepared_input_bytes",
                    "simultaneous setup retained bytes overflow with prepared input",
                )
            })?;
        self.recompute_setup_peak()?;
        Ok(self)
    }

    /// Compose retained plan/config/prepared-digest payload into setup admission.
    ///
    /// Preserves zero-metadata fixture behavior when omitted. With optional
    /// [`Self::with_prepared_input`], peak is always
    /// `prepared_input + plan_config + max(raw_init, raw_simultaneous)`.
    pub fn with_plan_config_bytes(mut self, plan_config_bytes: u64) -> Result<Self, DomainError> {
        if self.plan_config_bytes != 0 {
            return Err(err(
                ErrorCode::InvalidState,
                "plan_config_bytes",
                "plan/config payload already composed into setup bounds",
            ));
        }
        self.plan_config_bytes = plan_config_bytes;
        self.simultaneous_retained_bytes = self
            .simultaneous_retained_bytes
            .checked_add(plan_config_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "plan_config_bytes",
                    "simultaneous setup retained bytes overflow with plan/config",
                )
            })?;
        self.recompute_setup_peak()?;
        Ok(self)
    }

    /// Exact equality is admitted: `setup_peak_bytes <= allowed`. This bound is
    /// setup-only; it does not reserve an arbitrary per-step remainder.
    pub fn admit(&self, allowed: u64) -> Result<(), DomainError> {
        if self.setup_peak_bytes > allowed {
            return Err(err(
                ErrorCode::AllocationFailed,
                "setup_host_bytes",
                format!(
                    "native owner setup peak {} exceeds host budget {allowed}: \
                     prepared_input={} plan_config={} init_peak={} model_retained={} \
                     optimizer={} lifecycle_staging={} lifecycle_retained={} \
                     sampler_peak={} trace_sink={} \
                     level1_packed_retained={} level1_packed_candidate={} \
                     level1_packed_peak={} fp32_full_capacity_buffers_retained={} \
                     appearance_retained={} appearance_step={} simultaneous_retained={} \
                     (source={} distinct={} count={} capacity={} logical_cap_max={} \
                     growth_disabled_q1_physical_fit={} color_floats={})",
                    self.setup_peak_bytes,
                    self.prepared_input_bytes,
                    self.plan_config_bytes,
                    self.model_initialization_peak_bytes,
                    self.model_retained_bytes,
                    self.optimizer_retained_bytes,
                    self.lifecycle_staging_bytes,
                    self.lifecycle_retained_bytes,
                    self.sampler_peak_bytes,
                    self.trace_sink_bytes,
                    self.level1_packed_retained_bytes,
                    self.level1_packed_candidate_bytes,
                    self.level1_packed_peak_bytes,
                    self.fp32_full_capacity_buffers_retained,
                    self.appearance_retained_bytes,
                    self.appearance_step_staging_bytes,
                    self.simultaneous_retained_bytes,
                    self.source_count,
                    self.distinct_count,
                    self.initialized_count,
                    self.allocated_capacity,
                    self.logical_cap_max,
                    self.growth_disabled_q1_physical_fit,
                    self.color_row_floats
                ),
            ));
        }
        Ok(())
    }

    /// Compare live capacities against the admitted setup formulas.
    pub fn validate_constructed(
        &self,
        model: &ReferenceSplatModel,
        lifecycle_retained: u64,
        sampler_peak: u64,
        trace_retained: u64,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        if model.layout().source_count() != self.source_count
            || model.layout().distinct_count() != self.distinct_count
            || model.layout().count() != self.initialized_count
            || model.layout().capacity() != self.allocated_capacity
            || model.layout().basis().row_floats() != self.color_row_floats
        {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "setup_layout",
                "constructed model layout drifted from admitted setup bounds",
            ));
        }
        if model.retained_host_bytes() > self.model_retained_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "model_bytes",
                format!(
                    "constructed model retained {} exceeds admitted {}",
                    model.retained_host_bytes(),
                    self.model_retained_bytes
                ),
            ));
        }
        if lifecycle_retained > self.lifecycle_retained_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "lifecycle_bytes",
                format!(
                    "constructed lifecycle retained {lifecycle_retained} exceeds admitted {}",
                    self.lifecycle_retained_bytes
                ),
            ));
        }
        if sampler_peak > self.sampler_peak_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "sampler_bytes",
                format!(
                    "constructed sampler peak {sampler_peak} exceeds admitted {}",
                    self.sampler_peak_bytes
                ),
            ));
        }
        if trace_retained < self.trace_sink_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "trace_bytes",
                format!(
                    "constructed trace sink retained {trace_retained} below admitted empty ring {}",
                    self.trace_sink_bytes
                ),
            ));
        }
        let simultaneous = model
            .retained_host_bytes()
            .checked_add(lifecycle_retained)
            .and_then(|v| v.checked_add(sampler_peak))
            .and_then(|v| v.checked_add(self.trace_sink_bytes))
            .and_then(|v| v.checked_add(self.prepared_input_bytes))
            .and_then(|v| v.checked_add(self.plan_config_bytes))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "setup_host_bytes",
                    "constructed simultaneous setup bytes overflow",
                )
            })?;
        if simultaneous > self.simultaneous_retained_bytes {
            return Err(err(
                ErrorCode::AllocationFailed,
                "setup_host_bytes",
                format!(
                    "constructed simultaneous retained {simultaneous} exceeds admitted {}",
                    self.simultaneous_retained_bytes
                ),
            ));
        }
        cancel.check()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::TrainConfig;

    fn tiny_config() -> TrainConfig {
        TrainConfig {
            sh_degree: 1,
            sb_lobes: 0,
            cap_max: 32,
            min_init_fraction: 0.0,
            preallocate_splat_tensors: true,
            // Historical setup-bounds fixtures are q0; q1 packed compose is
            // covered by dedicated level-1 setup tests / Metal diagnostics.
            quantization_level: 0,
            ..Default::default()
        }
    }

    #[test]
    fn appearance_setup_retained_and_staging_split() {
        let cfg = tiny_config();
        let base = NativeOwnerSetupBounds::for_points(4, &cfg, 2, 1, 256).unwrap();
        let retained = 10_000u64;
        let staging = 90_000u64;
        let composed = base.with_appearance_setup(retained, staging).unwrap();
        assert_eq!(composed.appearance_retained_bytes, retained);
        assert_eq!(composed.appearance_step_staging_bytes, staging);
        assert_eq!(
            composed.simultaneous_retained_bytes,
            base.simultaneous_retained_bytes + retained
        );
        let expected_peak = base
            .model_initialization_peak_bytes
            .checked_add(retained + staging)
            .unwrap()
            .max(base.simultaneous_retained_bytes + staging);
        assert_eq!(composed.setup_peak_bytes, expected_peak);
    }

    #[test]
    fn level1_quant_compose_accounts_packed_candidate_peak() {
        let mut cfg = tiny_config();
        cfg.quantization_level = 1;
        cfg.use_fused_proj_bwd_optim = true;
        let q0 = NativeOwnerSetupBounds::for_points(
            4,
            &tiny_config(),
            2,
            1,
            NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
        )
        .unwrap();
        let q1 = NativeOwnerSetupBounds::for_points(
            4,
            &cfg,
            2,
            1,
            NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
        )
        .unwrap();
        assert_eq!(q0.level1_packed_retained_bytes, 0);
        assert!(q1.level1_packed_retained_bytes > 0);
        assert_eq!(
            q1.level1_packed_candidate_bytes,
            q1.level1_packed_retained_bytes
        );
        assert!(q1.level1_packed_peak_bytes > q1.level1_packed_retained_bytes);
        assert!(q1.fp32_full_capacity_buffers_retained);
        assert!(q1.setup_peak_bytes > q0.setup_peak_bytes);
        assert!(q1.simultaneous_retained_bytes > q0.simultaneous_retained_bytes);
    }

    #[test]
    fn setup_peak_is_max_not_sum_of_init_and_retained() {
        let cfg = tiny_config();
        let bounds = NativeOwnerSetupBounds::for_points(
            4,
            &cfg,
            2,
            1,
            NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
        )
        .unwrap();
        assert!(bounds.model_initialization_peak_bytes >= bounds.model_retained_bytes);
        assert_eq!(
            bounds.setup_peak_bytes,
            bounds
                .model_initialization_peak_bytes
                .max(bounds.simultaneous_retained_bytes)
        );
        assert!(
            bounds.setup_peak_bytes
                < bounds.model_initialization_peak_bytes + bounds.simultaneous_retained_bytes
        );
        bounds.admit(bounds.setup_peak_bytes).unwrap();
        let err = bounds
            .admit(bounds.setup_peak_bytes.saturating_sub(1).max(1))
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert!(err.message().contains("init_peak="));
        assert!(err.message().contains("sampler_peak="));
    }

    #[test]
    fn preallocate_and_sh_widen_capacity_bytes() {
        let mut cfg = tiny_config();
        cfg.preallocate_splat_tensors = false;
        cfg.cap_max = 1000;
        let tight = NativeOwnerSetupBounds::for_points(4, &cfg, 2, 1, 256).unwrap();
        cfg.preallocate_splat_tensors = true;
        let pre = NativeOwnerSetupBounds::for_points(4, &cfg, 2, 1, 256).unwrap();
        assert_eq!(tight.allocated_capacity, 4);
        assert_eq!(pre.allocated_capacity, 1000);
        assert!(pre.model_retained_bytes > tight.model_retained_bytes);
        assert!(pre.optimizer_retained_bytes > tight.optimizer_retained_bytes);

        cfg.sh_degree = 3;
        let sh3 = NativeOwnerSetupBounds::for_points(4, &cfg, 2, 1, 256).unwrap();
        assert!(sh3.color_row_floats > pre.color_row_floats);
        assert!(sh3.setup_peak_bytes > pre.setup_peak_bytes);
    }

    #[test]
    fn large_capacity_rejects_before_model_allocation() {
        let mut cfg = tiny_config();
        cfg.cap_max = 2_000_000;
        cfg.preallocate_splat_tensors = true;
        let err = NativeOwnerSetupBounds::for_points(4, &cfg, 2, 1, 256)
            .and_then(|b| b.admit(1 << 20))
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert!(err.message().contains("setup peak"), "{}", err.message());
    }

    #[test]
    fn growth_disabled_q1_physical_rows_ignore_preallocate_cap() {
        let mut cfg = tiny_config();
        cfg.quantization_level = 1;
        cfg.use_fused_proj_bwd_optim = true;
        cfg.refine_every = 0;
        cfg.cap_max = 1000;
        cfg.preallocate_splat_tensors = true;
        cfg.sh_degree = 3;
        let bounds = NativeOwnerSetupBounds::for_points(64, &cfg, 2, 1, 256).unwrap();
        assert_eq!(bounds.initialized_count, 64);
        assert_eq!(bounds.allocated_capacity, 64);
        assert_eq!(bounds.logical_cap_max, 1000);
        assert!(bounds.growth_disabled_q1_physical_fit);
        assert!(bounds.level1_packed_retained_bytes > 0);
        // q0 with the same preallocate still materializes the logical cap.
        cfg.quantization_level = 0;
        let q0 = NativeOwnerSetupBounds::for_points(64, &cfg, 2, 1, 256).unwrap();
        assert_eq!(q0.allocated_capacity, 1000);
        assert_eq!(q0.logical_cap_max, 1000);
        assert!(!q0.growth_disabled_q1_physical_fit);
        assert!(q0.model_retained_bytes > bounds.model_retained_bytes);
    }

    #[test]
    fn growth_enabled_q1_keeps_preallocate_spare_rows() {
        let mut cfg = tiny_config();
        cfg.quantization_level = 1;
        cfg.use_fused_proj_bwd_optim = true;
        cfg.refine_every = 100;
        cfg.cap_max = 1000;
        cfg.preallocate_splat_tensors = true;
        let bounds = NativeOwnerSetupBounds::for_points(64, &cfg, 2, 1, 256).unwrap();
        assert_eq!(bounds.allocated_capacity, 1000);
        assert_eq!(bounds.logical_cap_max, 1000);
        assert!(!bounds.growth_disabled_q1_physical_fit);
    }

    #[test]
    fn truck_scale_growth_disabled_q1_admits_512mib_host() {
        // Original Truck active count with medium logical cap_max=1_000_000.
        const ACTIVE: usize = 136_029;
        const LOGICAL_CAP: i32 = 1_000_000;
        const HOST: u64 = 512 * 1024 * 1024;
        let mut cfg = tiny_config();
        cfg.quantization_level = 1;
        cfg.use_fused_proj_bwd_optim = true;
        cfg.refine_every = 0;
        cfg.cap_max = LOGICAL_CAP;
        cfg.preallocate_splat_tensors = true;
        cfg.sh_degree = 3;
        cfg.sb_lobes = 0;
        let bounds = NativeOwnerSetupBounds::for_points(ACTIVE, &cfg, 219, 1, 256).unwrap();
        assert_eq!(bounds.initialized_count, ACTIVE);
        assert_eq!(bounds.allocated_capacity, ACTIVE);
        assert_eq!(bounds.logical_cap_max, LOGICAL_CAP as usize);
        assert!(bounds.growth_disabled_q1_physical_fit);
        // Artifact prepared_input from q1-fused-cap-default.stderr.log.
        const PREPARED: u64 = 81_127_268;
        const PLAN_CONFIG: u64 = 2_304;
        let composed = bounds
            .with_prepared_input(PREPARED)
            .unwrap()
            .with_plan_config_bytes(PLAN_CONFIG)
            .unwrap();
        eprintln!(
            "TRUCK_Q1_PHYSICAL_FIT stages: peak={} model={} opt={} life={} l1_ret={} l1_cand={} l1_peak={} init={} sim={} logical={} physical={} fit={}",
            composed.setup_peak_bytes,
            composed.model_retained_bytes,
            composed.optimizer_retained_bytes,
            composed.lifecycle_retained_bytes,
            composed.level1_packed_retained_bytes,
            composed.level1_packed_candidate_bytes,
            composed.level1_packed_peak_bytes,
            composed.model_initialization_peak_bytes,
            composed.simultaneous_retained_bytes,
            composed.logical_cap_max,
            composed.allocated_capacity,
            composed.growth_disabled_q1_physical_fit
        );
        assert!(
            composed.setup_peak_bytes <= HOST,
            "setup_peak={} must fit under {HOST} (model={} opt={} life={} l1_ret={} l1_peak={} sim={})",
            composed.setup_peak_bytes,
            composed.model_retained_bytes,
            composed.optimizer_retained_bytes,
            composed.lifecycle_retained_bytes,
            composed.level1_packed_retained_bytes,
            composed.level1_packed_peak_bytes,
            composed.simultaneous_retained_bytes
        );
        composed.admit(HOST).unwrap();
        // Without the physical fit, preallocate-to-cap would still reject.
        cfg.quantization_level = 0;
        let q0 = NativeOwnerSetupBounds::for_points(ACTIVE, &cfg, 219, 1, 256).unwrap();
        assert_eq!(q0.allocated_capacity, LOGICAL_CAP as usize);
        assert!(q0.setup_peak_bytes > HOST);
        let q1_msg = bounds.admit(1).unwrap_err().message().to_string();
        assert!(q1_msg.contains("logical_cap_max=1000000"), "{q1_msg}");
        assert!(
            q1_msg.contains("growth_disabled_q1_physical_fit=true"),
            "{q1_msg}"
        );
        assert!(q1_msg.contains(&format!("capacity={ACTIVE}")), "{q1_msg}");
    }

    #[test]
    fn prepared_input_adds_to_max_stage_not_sum() {
        let cfg = tiny_config();
        let base = NativeOwnerSetupBounds::for_points(
            4,
            &cfg,
            2,
            1,
            NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
        )
        .unwrap();
        let input = 12_345u64;
        let composed = base.with_prepared_input(input).unwrap();
        assert_eq!(composed.prepared_input_bytes, input);
        assert_eq!(
            composed.simultaneous_retained_bytes,
            base.simultaneous_retained_bytes + input
        );
        assert_eq!(
            composed.setup_peak_bytes,
            input
                + base
                    .model_initialization_peak_bytes
                    .max(base.simultaneous_retained_bytes)
        );
        assert!(
            composed.setup_peak_bytes
                < input + base.model_initialization_peak_bytes + base.simultaneous_retained_bytes
        );
        let err = composed
            .admit(composed.setup_peak_bytes.saturating_sub(1).max(1))
            .unwrap_err();
        assert!(
            err.message().contains("prepared_input="),
            "{}",
            err.message()
        );
    }

    #[test]
    fn plan_config_compose_orders_match_on_init_dominated_layout() {
        let cfg = tiny_config();
        let base = NativeOwnerSetupBounds::for_points(
            4,
            &cfg,
            2,
            1,
            NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
        )
        .unwrap();
        assert!(
            base.model_initialization_peak_bytes > base.simultaneous_retained_bytes,
            "fixture must be init-dominated so order bugs surface on init peak"
        );
        let input = 1_000u64;
        let meta = 2_000u64;
        let expected = input
            + meta
            + base
                .model_initialization_peak_bytes
                .max(base.simultaneous_retained_bytes);
        let input_first = base
            .with_prepared_input(input)
            .unwrap()
            .with_plan_config_bytes(meta)
            .unwrap();
        let meta_first = base
            .with_plan_config_bytes(meta)
            .unwrap()
            .with_prepared_input(input)
            .unwrap();
        assert_eq!(input_first.setup_peak_bytes, expected);
        assert_eq!(meta_first.setup_peak_bytes, expected);
        assert_eq!(input_first, meta_first);
        input_first.admit(expected).unwrap();
        meta_first.admit(expected).unwrap();
        let minus = input_first
            .admit(expected.saturating_sub(1).max(1))
            .unwrap_err();
        assert_eq!(minus.code(), ErrorCode::AllocationFailed);
        assert!(
            minus.message().contains("plan_config="),
            "{}",
            minus.message()
        );
        let overflow = base
            .with_prepared_input(u64::MAX)
            .and_then(|b| b.with_plan_config_bytes(1))
            .unwrap_err();
        assert_eq!(overflow.code(), ErrorCode::AllocationFailed);
        assert!(
            base.with_plan_config_bytes(meta)
                .unwrap()
                .with_plan_config_bytes(1)
                .unwrap_err()
                .message()
                .contains("already composed")
        );
    }
}
