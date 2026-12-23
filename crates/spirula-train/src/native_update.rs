//! Native fp32 model update. The explicit Apple/MoltenVK reference profile
//! follows observed runtime buffer-read timing, not a presumed generic Adam.
//! Operation-local staging is transactional; this is not the persistent S09 loop.
use crate::{Level1QuantStorage, Level1StorageBounds, ReferenceSplatModel};
use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3, Vector4};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, ReferenceModelTensors};
use spirula_render::{NativeModelGradients, NativeModelIdentity};

const B1: f32 = 0.9;
const B2: f32 = 0.999;
const EPS: f32 = 1e-15;
const C0: f32 = 0.282_094_8;
pub const NATIVE_FP32_UPDATE_PROFILE: &str = "spirula-9a24f099-apple-moltenvk-fp32-pre-scale-v2";
pub const WGSL: &str = include_str!("../shaders/native-update.wgsl");

pub(crate) fn error(message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, message)
        .expect("message")
        .with_context(ContextKey::Field, "native_update")
        .expect("field")
}

/// Explicit restricted execution contract: no TrainConfig is admitted here.
/// Quantization/FPBO, schedules, appearance and complete lifecycle admission
/// must enter their real implementation before the production worker switches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativePlainColorExtent {
    /// Operator diagnostic tensors expose only active rows.
    ActiveRows,
    /// EngineOptim passes full preallocated tensors to plain color Adam. The
    /// original stride is floor(capacity * row_width / active_count), including
    /// its per-cell step indexing and regularization denominator.
    AllocatedRows,
}

#[derive(Clone, Copy, Debug)]
pub struct NativeFp32UpdateConfig {
    pub scalar_step: i32,
    pub scale_agnostic: bool,
    pub color_trust: bool,
    pub linear: bool,
    pub per_splat_steps: bool,
    pub plain_color_extent: NativePlainColorExtent,
    pub zero_grad: bool,
    pub reg_rendered_only: bool,
    pub lr_means: f32,
    pub lr_quats: f32,
    pub lr_scales: f32,
    pub lr_opacities: f32,
    pub lr_dc: f32,
    pub lr_sh: f32,
    pub lr_sb: f32,
    pub grad_scale: f32,
    pub eps_tr: f32,
    pub max_gauss_ratio: f32,
    pub scale_reg: f32,
    pub mcmc_opacity_reg: f32,
    pub mcmc_scale_reg: f32,
    pub erank_reg: f32,
    pub erank_s3: f32,
    pub quat_norm_reg: f32,
    pub dc_reg: f32,
    pub sh_reg: f32,
    pub max_screen_size: f32,
    pub screen_penalty: f32,
}
impl NativeFp32UpdateConfig {
    /// Uncorrected powers used in the two Adam bias denominators.
    pub fn beta_powers(age: i32) -> [f32; 2] {
        [B1.powf(age as f32), B2.powf(age as f32)]
    }

    pub(crate) fn validate_color_extent(
        self,
        model: &ReferenceSplatModel,
    ) -> Result<(), DomainError> {
        if self.color_trust || self.plain_color_extent == NativePlainColorExtent::ActiveRows {
            return Ok(());
        }
        let layout = model.layout();
        let width = layout.basis().row_floats();
        let stride = layout
            .capacity()
            .checked_mul(width)
            .ok_or_else(|| error("plain color extent overflow"))?
            / layout.count();
        let first = 3 * layout.basis().sh_cells();
        if layout.basis().sb_lobes() != 0 && (stride < first || !(stride - first).is_multiple_of(6))
        {
            return Err(error(
                "plain color allocated extent does not contain whole SB lobes",
            ));
        }
        Ok(())
    }
    pub(crate) fn values(self) -> [f32; 23] {
        let [beta1, beta2] = Self::beta_powers(self.scalar_step);
        [
            self.lr_means,
            self.lr_quats,
            self.lr_scales,
            self.lr_opacities,
            self.lr_dc,
            self.lr_sh,
            self.lr_sb,
            self.grad_scale,
            self.eps_tr,
            self.max_gauss_ratio,
            self.scale_reg,
            self.mcmc_opacity_reg,
            self.mcmc_scale_reg,
            self.erank_reg,
            self.erank_s3,
            self.quat_norm_reg,
            self.dc_reg,
            self.sh_reg,
            self.max_screen_size,
            self.screen_penalty,
            1.0 - beta1,
            1.0 - beta2,
            0.0,
        ]
    }
    pub(crate) fn validate(self) -> Result<(), DomainError> {
        if self.scalar_step <= 0
            || self.values().iter().any(|x| !x.is_finite() || *x < 0.0)
            || (self.screen_penalty > 0.0 && self.max_screen_size <= 0.0)
        {
            return Err(error("invalid native fp32 update settings"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NativeUpdateBudget {
    pub max_host_bytes: u64,
    pub max_gpu_bytes: u64,
}
impl Default for NativeUpdateBudget {
    fn default() -> Self {
        Self {
            max_host_bytes: 512 << 20,
            max_gpu_bytes: 512 << 20,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct NativeUpdateBounds {
    pub retained_state_bytes: u64,
    pub packed_bytes: u64,
    pub host_peak_bytes: u64,
    pub gpu_peak_bytes: u64,
}
impl NativeUpdateBounds {
    /// Allocation-free optimizer/pack bounds from an admitted model layout.
    /// State bytes depend only on capacity and SH/SB row width; host peak uses
    /// layout storage payload (not a live model Vec).
    pub fn for_layout(layout: crate::ReferenceModelLayout) -> Result<Self, DomainError> {
        let cap = layout.capacity() as u64;
        let d = 14 + layout.basis().row_floats() as u64;
        let retained_state_bytes = cap
            .checked_mul(8 * d + 12)
            .and_then(|v| v.checked_add(512))
            .ok_or_else(|| error("native state bytes overflow"))?;
        let packed_bytes = cap
            .checked_mul(4 * (4 * d + 4))
            .ok_or_else(|| error("native pack bytes overflow"))?;
        // Host pack staging: packed input is released after upload; readback
        // follows. Peak is max(pack, readback)=P plus shader text — not 4P.
        let host_peak_bytes = layout
            .storage_payload_bytes()
            .checked_add(cap * 4 * d)
            .and_then(|v| v.checked_add(retained_state_bytes))
            .and_then(|v| v.checked_add(packed_bytes))
            .and_then(|v| v.checked_add(2 * WGSL.len() as u64 + 16384))
            .ok_or_else(|| error("native host peak overflow"))?;
        let gpu_peak_bytes = packed_bytes
            .checked_mul(4)
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(|| error("native GPU peak overflow"))?;
        if packed_bytes > u32::MAX as u64 || d > 134 {
            return Err(error("native row addressing exceeds u32"));
        }
        Ok(Self {
            retained_state_bytes,
            packed_bytes,
            host_peak_bytes,
            gpu_peak_bytes,
        })
    }

    /// Includes caller model, caller adjoints, optimizer state and transient
    /// staging/readback/shader strings. Excludes forward/loss/loader owners;
    /// their live allocations must be subtracted from caller admission first.
    pub fn for_model(model: &ReferenceSplatModel) -> Result<Self, DomainError> {
        let layout = model.layout();
        let mut bounds = Self::for_layout(layout)?;
        let storage = layout.storage_payload_bytes();
        let actual = model.retained_host_bytes();
        if actual != storage {
            bounds.host_peak_bytes = bounds
                .host_peak_bytes
                .checked_sub(storage)
                .and_then(|v| v.checked_add(actual))
                .ok_or_else(|| error("native host peak overflow"))?;
        }
        Ok(bounds)
    }
}

/// Full-capacity moments/counters, bound to the current exact native model.
/// Birth steps are supplied/incremented by the future schedule owner, not
/// silently changed by this kernel (matching the original launch contract).
/// Inactive parameter/moment rows are zero, while inactive step counters may
/// be positive: pinned EngineOptim increments the whole allocated step tensor.
#[derive(Debug)]
pub struct NativeFp32Optimizer {
    identity: NativeModelIdentity,
    first: Vec<f32>,
    second: Vec<f32>,
    steps: Vec<i32>,
    visits: Vec<u32>,
    scores: Vec<f32>,
}
impl NativeFp32Optimizer {
    pub fn new(
        model: &ReferenceSplatModel,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        let b = NativeUpdateBounds::for_model(model)?;
        if b.retained_state_bytes > max_host_bytes {
            return Err(error("native state exceeds host budget"));
        }
        let cap = model.layout().capacity();
        let d = 14 + model.layout().basis().row_floats();
        let identity = identity(model, cancel)?;
        let first = zeroed(cap * d, 0.0)?;
        let second = zeroed(cap * d, 0.0)?;
        // Kernel-ready first update. This is not Engine's zero-initialized,
        // pre-increment schedule state; the complete step owner must adopt it
        // explicitly rather than counting first use twice.
        let mut steps = zeroed(cap, 0)?;
        steps[..model.layout().count()].fill(1);
        let result = Self {
            identity,
            first,
            second,
            steps,
            visits: zeroed(cap, 0)?,
            scores: zeroed(cap, 0.0)?,
        };
        cancel.check()?;
        Ok(result)
    }
    /// Pre-step lifecycle seed: full-capacity ages are 0 and the committed
    /// logical step is owned outside this struct. Distinct from [`Self::new`],
    /// which is kernel-ready with active ages already at 1.
    pub fn new_lifecycle_counters(
        model: &ReferenceSplatModel,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        let b = NativeUpdateBounds::for_model(model)?;
        if b.retained_state_bytes > max_host_bytes {
            return Err(error("native state exceeds host budget"));
        }
        let cap = model.layout().capacity();
        let d = 14 + model.layout().basis().row_floats();
        let result = Self {
            identity: identity(model, cancel)?,
            first: zeroed(cap * d, 0.0)?,
            second: zeroed(cap * d, 0.0)?,
            steps: zeroed(cap, 0)?,
            visits: zeroed(cap, 0)?,
            scores: zeroed(cap, 0.0)?,
        };
        result.validate_lifecycle_seed(model, cancel)?;
        Ok(result)
    }
    /// Explicit imported-state boundary, used for native numerical replay and
    /// future checkpoint decoding. Shape/padding/nonfinite validation is shared
    /// with every update. Ownership moves here; no hidden tensor copies occur.
    /// Moments are source-major scalar rows: mean3, WXYZ4, log-scale3,
    /// opacity1, DC3, then the stored higher SH/SB row. Steps stay unchanged
    /// by this update; active entries are already positive bias-correction steps.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        model: &ReferenceSplatModel,
        first: Vec<f32>,
        second: Vec<f32>,
        steps: Vec<i32>,
        visits: Vec<u32>,
        scores: Vec<f32>,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let value = Self {
            identity: identity(model, cancel)?,
            first,
            second,
            steps,
            visits,
            scores,
        };
        if value.retained_host_bytes() > max_host_bytes {
            return Err(error("imported native state exceeds budget"));
        }
        value.validate(model, cancel)?;
        Ok(value)
    }
    pub fn first(&self) -> &[f32] {
        &self.first
    }
    pub fn second(&self) -> &[f32] {
        &self.second
    }
    pub(crate) fn moments_mut(&mut self) -> (&mut [f32], &mut [f32]) {
        (&mut self.first, &mut self.second)
    }
    pub fn steps(&self) -> &[i32] {
        &self.steps
    }
    pub fn visits(&self) -> &[u32] {
        &self.visits
    }
    pub fn scores(&self) -> &[f32] {
        &self.scores
    }
    pub fn retained_host_bytes(&self) -> u64 {
        4 * (self.first.capacity()
            + self.second.capacity()
            + self.steps.capacity()
            + self.visits.capacity()
            + self.scores.capacity()) as u64
            + 512
    }

    pub(crate) fn stage_refinement(&self, cancel: &CancelToken) -> Result<Self, DomainError> {
        use crate::native_owner_refinement::copy_rows;
        Ok(Self {
            identity: self.identity,
            first: copy_rows(&self.first, cancel)?,
            second: copy_rows(&self.second, cancel)?,
            steps: copy_rows(&self.steps, cancel)?,
            visits: copy_rows(&self.visits, cancel)?,
            scores: copy_rows(&self.scores, cancel)?,
        })
    }

    pub(crate) fn bind_refined_model(
        &mut self,
        model: &ReferenceSplatModel,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.identity = identity(model, cancel)?;
        Ok(())
    }

    /// Apply the state part of a revised relocation. Parameters are migrated
    /// by the model owner in a separate staged operation; this method only
    /// handles full-capacity Adam/visit/score rows.
    pub fn migrate_relocation_state(
        &mut self,
        active_count: usize,
        donors: &[u32],
        destinations: &[u32],
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        if donors.len() != destinations.len() || active_count > self.steps.len() {
            return Err(error("relocation state shape"));
        }
        let d = self.first.len() / self.steps.len();
        let mut seen = crate::native_owner_refinement::zero_rows(self.steps.len(), false)?;
        for (i, (&src, &dst)) in donors.iter().zip(destinations).enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let src = src as usize;
            let dst = dst as usize;
            if src >= active_count
                || dst >= self.steps.len()
                || src == dst
                || seen[src]
                || seen[dst]
            {
                return Err(error("relocation state indices"));
            }
            seen[src] = true;
            seen[dst] = true;
        }
        // All validation and cancellation happen before the first mutation.
        for (&src, &dst) in donors.iter().zip(destinations) {
            let src = src as usize;
            let dst = dst as usize;
            self.first[dst * d..(dst + 1) * d].fill(0.0);
            self.second[dst * d..(dst + 1) * d].fill(0.0);
            self.steps[dst] = 0;
            self.visits[src] = 0;
            self.visits[dst] = 0;
            self.scores[dst] = self.scores[src];
        }
        Ok(())
    }
    fn validate(
        &self,
        model: &ReferenceSplatModel,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        if self.identity != identity(model, cancel)? {
            return Err(error("native optimizer model identity mismatch"));
        }
        let cap = model.layout().capacity();
        let n = model.layout().count();
        let d = 14 + model.layout().basis().row_floats();
        if self.first.len() != cap * d
            || self.second.len() != cap * d
            || self.steps.len() != cap
            || self.visits.len() != cap
            || self.scores.len() != cap
        {
            return Err(error("native optimizer state shape mismatch"));
        }
        for i in 0..cap {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            for (j, (&a, &b)) in self.first[i * d..(i + 1) * d]
                .iter()
                .zip(&self.second[i * d..(i + 1) * d])
                .enumerate()
            {
                // Plain color has a documented self-healing rule. Trust/geometry
                // output must still be finite before publishing a new state.
                if (j < 11 && (!a.is_finite() || !b.is_finite()))
                    || (b.is_finite() && b < 0.0)
                    || (i >= n && (a.to_bits() != 0 || b.to_bits() != 0))
                {
                    return Err(error("invalid native moments or padding"));
                }
            }
            if (i < n && self.steps[i] <= 0)
                || self.steps[i] < 0
                || !self.scores[i].is_finite()
                || self.scores[i] < 0.0
                || (i >= n && (self.visits[i] != 0 || self.scores[i].to_bits() != 0))
            {
                return Err(error("invalid native counters/score/padding"));
            }
        }
        cancel.check()
    }
    /// Fresh lifecycle seed may keep ages at 0 before the first pre-step age.
    fn validate_lifecycle_seed(
        &self,
        model: &ReferenceSplatModel,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.validate_lifecycle_ages(model, cancel)?;
        if self.steps.iter().any(|s| *s != 0)
            || self.visits.iter().any(|v| *v != 0)
            || self.scores.iter().any(|s| s.to_bits() != 0)
            || self
                .first
                .iter()
                .chain(&self.second)
                .any(|v| v.to_bits() != 0)
        {
            return Err(error("lifecycle seed must be all-zero ages/moments"));
        }
        Ok(())
    }
    /// Production-like ages: nonnegative over capacity, including active zeros
    /// (fresh init / densify births). Distinct from diagnostic [`Self::validate`]
    /// which requires already-positive active kernel-ready steps.
    fn validate_lifecycle_ages(
        &self,
        model: &ReferenceSplatModel,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        if self.identity != identity(model, cancel)? {
            return Err(error("native optimizer model identity mismatch"));
        }
        self.validate_lifecycle_age_rows(model, cancel)
    }

    fn validate_lifecycle_age_rows(
        &self,
        model: &ReferenceSplatModel,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let cap = model.layout().capacity();
        let n = model.layout().count();
        let d = 14 + model.layout().basis().row_floats();
        if self.first.len() != cap * d
            || self.second.len() != cap * d
            || self.steps.len() != cap
            || self.visits.len() != cap
            || self.scores.len() != cap
        {
            return Err(error("native optimizer state shape mismatch"));
        }
        for i in 0..cap {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            for (j, (&a, &b)) in self.first[i * d..(i + 1) * d]
                .iter()
                .zip(&self.second[i * d..(i + 1) * d])
                .enumerate()
            {
                if (j < 11 && (!a.is_finite() || !b.is_finite()))
                    || (b.is_finite() && b < 0.0)
                    || (i >= n && (a.to_bits() != 0 || b.to_bits() != 0))
                {
                    return Err(error("invalid native moments or padding"));
                }
            }
            if self.steps[i] < 0
                || !self.scores[i].is_finite()
                || self.scores[i] < 0.0
                || (i >= n && (self.visits[i] != 0 || self.scores[i].to_bits() != 0))
            {
                return Err(error("invalid lifecycle counters/score/padding"));
            }
        }
        cancel.check()
    }
    /// Import full-capacity ages for lifecycle replay. Active ages may be 0.
    #[allow(clippy::too_many_arguments)]
    pub fn from_lifecycle_parts(
        model: &ReferenceSplatModel,
        first: Vec<f32>,
        second: Vec<f32>,
        steps: Vec<i32>,
        visits: Vec<u32>,
        scores: Vec<f32>,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let value = Self {
            identity: identity(model, cancel)?,
            first,
            second,
            steps,
            visits,
            scores,
        };
        if value.retained_host_bytes() > max_host_bytes {
            return Err(error("imported lifecycle state exceeds budget"));
        }
        value.validate_lifecycle_ages(model, cancel)?;
        Ok(value)
    }
    /// Host bytes for a full-capacity candidate-age staging vector.
    pub fn candidate_ages_staging_bytes(capacity: usize) -> Result<u64, DomainError> {
        (capacity as u64)
            .checked_mul(std::mem::size_of::<i32>() as u64)
            .ok_or_else(|| error("pre-step age staging byte count overflow"))
    }
    /// Full-capacity `age + 1` candidates. Overflow refuses before dispatch.
    pub fn candidate_pre_step_ages(&self, cancel: &CancelToken) -> Result<Vec<i32>, DomainError> {
        cancel.check()?;
        let mut out = Vec::new();
        out.try_reserve_exact(self.steps.len())
            .map_err(|_| error("pre-step age staging allocation failed"))?;
        for (i, &age) in self.steps.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            if age < 0 {
                return Err(error("native ages must be nonnegative"));
            }
            let next = age
                .checked_add(1)
                .ok_or_else(|| error("native per-splat age overflow"))?;
            out.push(next);
        }
        Ok(out)
    }
    /// Portable host-libm diagnostic. Metal SFU trajectory parity requires the
    /// explicit device-input method; this function retains the CPU29 difference.
    #[allow(clippy::too_many_arguments)]
    pub fn update_cpu(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<NativeUpdateBounds, DomainError> {
        self.update_cpu_inner(model, grad, radii, config, budget, cancel, None)
    }
    /// CPU algebra with explicitly captured device pow inputs. This remains a
    /// diagnostic replay: capture requires a GPU; host-only `update_cpu` keeps
    /// libm semantics and does not claim Metal intermediate-trajectory parity.
    #[allow(clippy::too_many_arguments)]
    pub fn update_cpu_with_device_bias(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        bias: &crate::NativeDeviceBias,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<NativeUpdateBounds, DomainError> {
        self.update_cpu_inner(model, grad, radii, config, budget, cancel, Some(bias))
    }
    #[allow(clippy::too_many_arguments)]
    fn update_cpu_inner(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
        bias: Option<&crate::NativeDeviceBias>,
    ) -> Result<NativeUpdateBounds, DomainError> {
        cancel.check()?;
        let mut bounds = self.preflight(model, grad, radii, config, budget, cancel)?;
        let bias_bytes = bias.map_or(0, crate::NativeDeviceBias::retained_host_bytes);
        if let Some(bias) = bias {
            bias.validate_steps(
                &self.steps[..model.layout().count()],
                config.scalar_step,
                config.per_splat_steps,
                cancel,
            )?;
        }
        bounds.host_peak_bytes = bounds
            .host_peak_bytes
            .checked_add(bias_bytes)
            .filter(|v| *v <= budget.max_host_bytes)
            .ok_or_else(|| error("device bias owner exceeds update host budget"))?;
        let mut packed = self.pack(model, grad, radii, cancel)?;
        let d = 14 + model.layout().basis().row_floats();
        let row_words = 4 * d + 4;
        for i in 0..model.layout().count() {
            if i.is_multiple_of(64) {
                cancel.check()?;
            }
            let mut row = [0.0_f32; 540];
            for (j, value) in row[..row_words].iter_mut().enumerate() {
                *value = get_f32(&packed, (i * row_words + j) * 4);
            }
            cpu_row(
                &mut row,
                d,
                model.layout().basis().sh_cells() * 3,
                model.layout().count(),
                config,
                bias.map(|v| v.for_row(i)),
                CpuPlainColorBias {
                    source: i,
                    capacity: model.layout().capacity(),
                    steps: &self.steps,
                    device: bias,
                },
            );
            for (j, value) in row[..row_words].iter().enumerate() {
                put_f32(&mut packed, (i * row_words + j) * 4, *value);
            }
        }
        self.commit(model, grad, &packed, radii, config, cancel)?;
        Ok(bounds)
    }
    pub(crate) fn preflight(
        &self,
        model: &ReferenceSplatModel,
        grad: &NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<NativeUpdateBounds, DomainError> {
        cancel.check()?;
        config.validate()?;
        config.validate_color_extent(model)?;
        self.validate(model, cancel)?;
        if config.linear != model.layout().color_space().linear {
            return Err(error(
                "native update linear profile differs from model storage identity",
            ));
        }
        let b = NativeUpdateBounds::for_model(model)?;
        // Actual capacities can exceed lengths at imported boundaries.
        let actual_grad = 4
            * (grad.means.capacity() * 3
                + grad.quats_wxyz.capacity() * 4
                + grad.scales_log.capacity() * 3
                + grad.opacities_logit.capacity()
                + grad.features_dc.capacity() * 3
                + grad.features_sh.capacity()) as u64;
        let payload =
            (model.layout().capacity() * (14 + model.layout().basis().row_floats()) * 4) as u64;
        let mut b = NativeUpdateBounds {
            host_peak_bytes: b
                .host_peak_bytes
                .checked_add(
                    self.retained_host_bytes()
                        .saturating_sub(b.retained_state_bytes),
                )
                .and_then(|v| v.checked_add(actual_grad.saturating_sub(payload)))
                .ok_or_else(|| error("native actual host peak overflow"))?,
            ..b
        };
        b.retained_state_bytes = self.retained_host_bytes();
        // Model, optimizer state, and adjoints are already caller-resident;
        // only admit the transient peak beyond those live payloads.
        let live_model = model.retained_host_bytes();
        let additional = b
            .host_peak_bytes
            .saturating_sub(b.retained_state_bytes)
            .saturating_sub(live_model)
            .saturating_sub(actual_grad);
        if additional > budget.max_host_bytes {
            let message = format!(
                "native update host peak exceeds budget \
                 (additional={additional} peak={} budget={} retained_state={} \
                  live_model={live_model} actual_grad={actual_grad} packed={})",
                b.host_peak_bytes, budget.max_host_bytes, b.retained_state_bytes, b.packed_bytes,
            );
            return Err(error(&message));
        }
        if grad.model_identity() != self.identity {
            return Err(error("native gradient belongs to another model snapshot"));
        }
        let t = ReferenceModelTensors {
            means: &grad.means,
            quats_wxyz: &grad.quats_wxyz,
            scales_log: &grad.scales_log,
            opacities_logit: &grad.opacities_logit,
            features_dc: &grad.features_dc,
            features_sh: &grad.features_sh,
        };
        validate_adjoints(model, t, false, false, cancel)?;
        for q in model
            .tensors()
            .quats_wxyz
            .iter()
            .take(model.layout().count())
        {
            let norm = Vector4::from_row_slice(q).norm_squared();
            if !norm.is_finite() || norm <= 0.0 {
                return Err(error("native update quaternion cannot normalize in fp32"));
            }
        }
        if radii.len() != model.layout().capacity()
            || radii
                .iter()
                .any(|r| !r.is_finite() || !(0.0..=1.0).contains(r))
            || radii[model.layout().count()..]
                .iter()
                .any(|r| r.to_bits() != 0)
        {
            return Err(error("native radii shape/value/padding mismatch"));
        }
        Ok(b)
    }
    pub(crate) fn pack(
        &self,
        model: &ReferenceSplatModel,
        grad: &NativeModelGradients,
        radii: &[f32],
        cancel: &CancelToken,
    ) -> Result<Vec<u8>, DomainError> {
        self.pack_with_steps(model, grad, radii, &self.steps, cancel)
    }
    pub(crate) fn pack_with_steps(
        &self,
        model: &ReferenceSplatModel,
        grad: &NativeModelGradients,
        radii: &[f32],
        steps: &[i32],
        cancel: &CancelToken,
    ) -> Result<Vec<u8>, DomainError> {
        self.pack_rows(model, grad, radii, steps, model.layout().capacity(), cancel)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_rows(
        &self,
        model: &ReferenceSplatModel,
        grad: &NativeModelGradients,
        radii: &[f32],
        steps: &[i32],
        rows: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<u8>, DomainError> {
        let cap = model.layout().capacity();
        if steps.len() != cap {
            return Err(error("native pack steps length mismatch"));
        }
        let d = 14 + model.layout().basis().row_floats();
        let words = 4 * d + 4;
        let mut out = zeroed(rows * words * 4, 0_u8)?;
        let p = model.tensors();
        let g = ReferenceModelTensors {
            means: &grad.means,
            quats_wxyz: &grad.quats_wxyz,
            scales_log: &grad.scales_log,
            opacities_logit: &grad.opacities_logit,
            features_dc: &grad.features_dc,
            features_sh: &grad.features_sh,
        };
        for (i, &radius) in radii.iter().take(rows).enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let base = i * words;
            for (stage, t) in [p, g].into_iter().enumerate() {
                for (j, v) in t.means[i]
                    .iter()
                    .chain(&t.quats_wxyz[i])
                    .chain(t.scales_log[i].iter())
                    .chain(std::iter::once(&t.opacities_logit[i]))
                    .chain(t.features_dc[i].iter())
                    .chain(&t.features_sh[i * (d - 14)..(i + 1) * (d - 14)])
                    .enumerate()
                {
                    put_f32(&mut out, 4 * (base + stage * d + j), *v);
                }
            }
            for j in 0..d {
                put_f32(&mut out, 4 * (base + 2 * d + j), self.first[i * d + j]);
                put_f32(&mut out, 4 * (base + 3 * d + j), self.second[i * d + j]);
            }
            put_f32(&mut out, 4 * (base + 4 * d), radius);
            out[4 * (base + 4 * d + 1)..4 * (base + 4 * d + 2)]
                .copy_from_slice(&steps[i].to_le_bytes());
            out[4 * (base + 4 * d + 2)..4 * (base + 4 * d + 3)]
                .copy_from_slice(&self.visits[i].to_le_bytes());
            put_f32(&mut out, 4 * (base + 4 * d + 3), self.scores[i]);
        }
        Ok(out)
    }
    pub(crate) fn commit(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        packed: &[u8],
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        // Diagnostic path keeps ages fixed; copy so commit can borrow `self` mutably.
        let steps = self.steps.clone();
        self.commit_with_steps(model, grad, packed, radii, config, &steps, false, cancel)
    }
    /// Publish after one or more GPU-resident updates. Visits are taken from the
    /// device pack (authoritative across repeated steps); host-relative single-step
    /// visit deltas are not re-derived.
    pub(crate) fn commit_resident(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        packed: &[u8],
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let steps = self.steps.clone();
        self.commit_with_steps_mode(
            model, grad, packed, radii, config, &steps, false, true, false, cancel,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_with_steps(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        packed: &[u8],
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        expected_steps: &[i32],
        publish_steps: bool,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.commit_with_steps_mode(
            model,
            grad,
            packed,
            radii,
            config,
            expected_steps,
            publish_steps,
            false,
            false,
            cancel,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn commit_with_steps_mode(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        packed: &[u8],
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        expected_steps: &[i32],
        publish_steps: bool,
        device_visits: bool,
        active_rows_only: bool,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let cap = model.layout().capacity();
        let n = model.layout().count();
        let d = 14 + model.layout().basis().row_floats();
        let words = 4 * d + 4;
        let rows = if active_rows_only { n } else { cap };
        if packed.len() != rows * words * 4 || radii.len() != cap || expected_steps.len() != cap {
            return Err(error("native update readback length mismatch"));
        }
        for (i, radius) in radii.iter().take(rows).enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            for j in 0..4 * d {
                let v = get_f32(packed, 4 * (i * words + j));
                let color_input_gradient = j >= d + 11 && j < 2 * d;
                if (!color_input_gradient && !v.is_finite())
                    || (j >= 3 * d && v < 0.0)
                    || (i >= n && v.to_bits() != 0)
                {
                    return Err(error(
                        "native update output nonfinite/negative m2/nonzero padding",
                    ));
                }
            }
            if i < n && (3..7).all(|j| get_f32(packed, 4 * (i * words + j)) == 0.0) {
                return Err(error("native update produced zero quaternion"));
            }
            let score = get_f32(packed, 4 * (i * words + 4 * d + 3));
            if !score.is_finite() || score < 0.0 {
                return Err(error("native score output invalid"));
            }
            let at = 4 * (i * words + 4 * d);
            let step = i32::from_le_bytes(packed[at + 4..at + 8].try_into().expect("shape"));
            let visits = u32::from_le_bytes(packed[at + 8..at + 12].try_into().expect("shape"));
            let visits_ok = if device_visits {
                (i >= n && visits == 0) || i < n
            } else {
                let old = self.visits[i];
                let rendered = grad.opacities_logit[i] != 0.0;
                let expected = if i < n {
                    ((old & 65535) + u32::from(rendered)).min(65535)
                        | (if rendered { 0 } else { (old >> 16) + 1 }.min(65535) << 16)
                } else {
                    0
                };
                visits == expected
            };
            if step != expected_steps[i]
                || !visits_ok
                || get_f32(packed, at).to_bits() != radius.to_bits()
                || (i >= n && score.to_bits() != 0)
            {
                return Err(error(
                    "native readback counter/radius/padding integrity mismatch",
                ));
            }
            if !device_visits {
                let expected_grad = grad.means[i]
                    .iter()
                    .chain(&grad.quats_wxyz[i])
                    .chain(grad.scales_log[i].iter())
                    .chain(std::iter::once(&grad.opacities_logit[i]))
                    .chain(grad.features_dc[i].iter())
                    .chain(&grad.features_sh[i * (d - 14)..(i + 1) * (d - 14)]);
                for (j, v) in expected_grad.enumerate() {
                    let expected = if config.zero_grad { 0 } else { v.to_bits() };
                    if get_f32(packed, 4 * (i * words + d + j)).to_bits() != expected {
                        return Err(error(
                            "native readback gradient consumption integrity mismatch",
                        ));
                    }
                }
            }
        }
        let commit_token = CancelToken::new();
        cancel.check()?;
        // The only publication boundary. No allocation, validation, cancellation
        // or other fallible operation may occur until all exclusive owners are
        // updated. Retain the model's actual six allocations and layout.
        model.commit_native_rows(packed, d, words, rows);
        for i in 0..rows {
            for j in 0..d {
                self.first[i * d + j] = get_f32(packed, 4 * (i * words + 2 * d + j));
                self.second[i * d + j] = get_f32(packed, 4 * (i * words + 3 * d + j));
            }
            self.visits[i] = u32::from_le_bytes(
                packed[4 * (i * words + 4 * d + 2)..4 * (i * words + 4 * d + 3)]
                    .try_into()
                    .expect("shape"),
            );
            self.scores[i] = get_f32(packed, 4 * (i * words + 4 * d + 3));
            let base = 4 * (i * words + d);
            grad.means[i] = Vector3::new(
                get_f32(packed, base),
                get_f32(packed, base + 4),
                get_f32(packed, base + 8),
            );
            for (j, value) in grad.quats_wxyz[i].iter_mut().enumerate() {
                *value = get_f32(packed, base + 4 * (3 + j));
            }
            for j in 0..3 {
                grad.scales_log[i][j] = get_f32(packed, base + 4 * (7 + j));
                grad.features_dc[i][j] = get_f32(packed, base + 4 * (11 + j));
            }
            grad.opacities_logit[i] = get_f32(packed, base + 40);
            for j in 0..d - 14 {
                grad.features_sh[i * (d - 14) + j] = get_f32(packed, base + 4 * (14 + j));
            }
        }
        if publish_steps {
            self.steps.copy_from_slice(expected_steps);
        }
        // Validation cannot fail after checked output, and cancellation must not
        // turn a completed transaction into a reported rollback. Use a fresh
        // uncanceled token for the allocation-free new content digest.
        self.identity = identity(model, &commit_token).expect("validated model output");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_window_step(
        &mut self,
        model: &mut ReferenceSplatModel,
        host_opacity_gradients: Option<&[f32]>,
        packed: &[u8],
        radii: &[f32],
        ages: &[i32],
        device_identity: Option<NativeModelIdentity>,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let layout = model.layout();
        let count = layout.count();
        let dimension = 14 + layout.basis().row_floats();
        let (words, visits_column) = if device_identity.is_some() {
            (crate::native_resident_window::WARM_PUBLICATION_WORDS, 0)
        } else {
            (dimension + 5, dimension + 2)
        };
        let score_column = visits_column + 1;
        if packed.len() != count * words * 4 || ages.len() != layout.capacity() {
            return Err(error("resident update readback length mismatch"));
        }
        for (row, bytes) in packed.chunks_exact(words * 4).enumerate() {
            if row.is_multiple_of(256) {
                cancel.check()?;
            }
            let bits = |column| get_f32(bytes, 4 * column).to_bits();
            let old = self.visits[row];
            let rendered = ((old & 65535) + 1).min(65535);
            let missed = (old & 65535) | (((old >> 16) + 1).min(65535) << 16);
            let visits = bits(visits_column);
            let score = get_f32(bytes, 4 * score_column);
            let valid_visits = match host_opacity_gradients {
                Some(gradients) => {
                    visits
                        == if gradients[row] != 0.0 {
                            rendered
                        } else {
                            missed
                        }
                }
                None => visits == rendered || visits == missed,
            };
            let invalid_cold = device_identity.is_none()
                && ((0..dimension).any(|column| !get_f32(bytes, 4 * column).is_finite())
                    || (3..7).all(|column| get_f32(bytes, 4 * column) == 0.0)
                    || bits(dimension) != radii[row].to_bits()
                    || bits(dimension + 1) != ages[row] as u32
                    || bits(dimension + 4) != 1);
            if invalid_cold || !valid_visits || !score.is_finite() || score < 0.0 {
                return Err(error("resident update readback integrity mismatch"));
            }
        }
        cancel.check()?;
        self.identity = if let Some(device_identity) = device_identity {
            device_identity
        } else {
            model.commit_native_rows(packed, dimension, words, count);
            identity(model, &CancelToken::new()).expect("validated model output")
        };
        for (row, bytes) in packed.chunks_exact(words * 4).enumerate() {
            self.visits[row] = get_f32(bytes, 4 * visits_column).to_bits();
            self.scores[row] = get_f32(bytes, 4 * score_column);
        }
        self.steps.copy_from_slice(ages);
        Ok(())
    }

    pub(crate) fn commit_resident_identity(&mut self, identity: NativeModelIdentity, ages: &[i32]) {
        self.bind_resident_identity(identity);
        self.steps.copy_from_slice(ages);
    }

    pub(crate) fn bind_resident_identity(&mut self, identity: NativeModelIdentity) {
        self.identity = identity;
    }

    pub(crate) fn commit_resident_metadata(
        &mut self,
        count: usize,
        mut metadata: impl FnMut(usize) -> (u32, f32),
    ) {
        for row in 0..count {
            (self.visits[row], self.scores[row]) = metadata(row);
        }
    }
    /// Transactional per-splat pre-step: stage ages `old+1`, run the update with
    /// those ages, and publish ages with the same final model/moment boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn update_cpu_pre_step(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        mut config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
        bias: Option<&crate::NativeDeviceBias>,
    ) -> Result<NativeUpdateBounds, DomainError> {
        let ages = self.candidate_pre_step_ages(cancel)?;
        config.per_splat_steps = true;
        self.update_cpu_with_pre_step_ages(
            model,
            grad,
            radii,
            config,
            budget,
            cancel,
            bias,
            &ages,
            ages.capacity(),
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_cpu_with_pre_step_ages(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
        bias: Option<&crate::NativeDeviceBias>,
        ages: &[i32],
        ages_capacity: usize,
    ) -> Result<NativeUpdateBounds, DomainError> {
        self.update_cpu_with_pre_step_ages_inner(
            model,
            grad,
            radii,
            config,
            budget,
            cancel,
            bias,
            ages,
            ages_capacity,
            None,
        )
    }

    /// Same as [`Self::update_cpu_with_pre_step_ages`], but packs level-1 quant
    /// from the validated readback and publishes quantized SH with model/
    /// moments/identity in one boundary. Live quant storage is unchanged until
    /// that publish succeeds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_cpu_with_pre_step_ages_level1(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
        bias: Option<&crate::NativeDeviceBias>,
        ages: &[i32],
        ages_capacity: usize,
        quant: &mut Level1QuantStorage,
    ) -> Result<NativeUpdateBounds, DomainError> {
        self.update_cpu_with_pre_step_ages_inner(
            model,
            grad,
            radii,
            config,
            budget,
            cancel,
            bias,
            ages,
            ages_capacity,
            Some(quant),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_cpu_with_pre_step_ages_inner(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
        bias: Option<&crate::NativeDeviceBias>,
        ages: &[i32],
        ages_capacity: usize,
        mut quant: Option<&mut Level1QuantStorage>,
    ) -> Result<NativeUpdateBounds, DomainError> {
        cancel.check()?;
        let mut bounds = self.preflight_pre_step(
            model,
            grad,
            radii,
            config,
            budget,
            ages,
            ages_capacity,
            cancel,
        )?;
        if let Some(storage) = quant.as_ref() {
            let q_peak = Level1StorageBounds::for_layout(storage.layout())?
                .post_update_candidate_peak_bytes()?;
            // Candidate is charged here; live packed retained stays in the owner.
            bounds.host_peak_bytes = bounds
                .host_peak_bytes
                .checked_add(q_peak)
                .filter(|v| *v <= budget.max_host_bytes)
                .ok_or_else(|| error("level-1 quant candidate exceeds update host budget"))?;
        }
        let bias_bytes = bias.map_or(0, crate::NativeDeviceBias::retained_host_bytes);
        if let Some(bias) = bias {
            bias.validate_steps(
                &ages[..model.layout().count()],
                config.scalar_step,
                true,
                cancel,
            )?;
        }
        bounds.host_peak_bytes = bounds
            .host_peak_bytes
            .checked_add(bias_bytes)
            .filter(|v| *v <= budget.max_host_bytes)
            .ok_or_else(|| error("device bias owner exceeds update host budget"))?;
        let mut packed = self.pack_with_steps(model, grad, radii, ages, cancel)?;
        let d = 14 + model.layout().basis().row_floats();
        let row_words = 4 * d + 4;
        for i in 0..model.layout().count() {
            if i.is_multiple_of(64) {
                cancel.check()?;
            }
            let mut row = [0.0_f32; 540];
            for (j, value) in row[..row_words].iter_mut().enumerate() {
                *value = get_f32(&packed, (i * row_words + j) * 4);
            }
            cpu_row(
                &mut row,
                d,
                model.layout().basis().sh_cells() * 3,
                model.layout().count(),
                config,
                bias.map(|v| v.for_row(i)),
                CpuPlainColorBias {
                    source: i,
                    capacity: model.layout().capacity(),
                    steps: ages,
                    device: bias,
                },
            );
            for (j, value) in row[..row_words].iter().enumerate() {
                put_f32(&mut packed, (i * row_words + j) * 4, *value);
            }
        }
        if let Some(storage) = quant.as_mut() {
            self.commit_with_steps_level1_quant(
                model,
                grad,
                &mut packed,
                radii,
                config,
                ages,
                true,
                false,
                false,
                storage,
                cancel,
            )?;
        } else {
            self.commit_with_steps(model, grad, &packed, radii, config, ages, true, cancel)?;
        }
        Ok(bounds)
    }

    /// Rebind optimizer identity to the current model (setup quant hydrate).
    pub(crate) fn rebind_identity(
        &mut self,
        model: &ReferenceSplatModel,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.identity = identity(model, cancel)?;
        Ok(())
    }

    /// Pack level-1 candidate + decode SH into readback, then publish native
    /// state and install the candidate together. Fallible pack/hydrate run
    /// before any exclusive model/moment/identity/quant publish.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_with_steps_level1_quant(
        &mut self,
        model: &mut ReferenceSplatModel,
        grad: &mut NativeModelGradients,
        packed: &mut [u8],
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        expected_steps: &[i32],
        publish_steps: bool,
        device_visits: bool,
        active_rows_only: bool,
        quant: &mut Level1QuantStorage,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let d = 14 + model.layout().basis().row_floats();
        let candidate = Level1QuantStorage::candidate_from_native_update_readback(
            quant.layout(),
            packed,
            d,
            cancel,
        )?;
        candidate.write_quantized_sh_into_update_readback(packed, d, cancel)?;
        cancel.check()?;
        // Publication boundary: model/moments/identity/steps then quant install.
        self.commit_with_steps_mode(
            model,
            grad,
            packed,
            radii,
            config,
            expected_steps,
            publish_steps,
            device_visits,
            active_rows_only,
            cancel,
        )?;
        // Infallible after a successful native publish; keeps quant aligned.
        quant.install_candidate(candidate);
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn preflight_pre_step(
        &self,
        model: &ReferenceSplatModel,
        grad: &NativeModelGradients,
        radii: &[f32],
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        ages: &[i32],
        ages_capacity: usize,
        cancel: &CancelToken,
    ) -> Result<NativeUpdateBounds, DomainError> {
        cancel.check()?;
        if !config.per_splat_steps {
            return Err(error("pre-step update requires per_splat_steps"));
        }
        if ages.len() != model.layout().capacity() {
            return Err(error("pre-step ages capacity mismatch"));
        }
        if ages_capacity < ages.len() {
            return Err(error("pre-step ages capacity undersized"));
        }
        for (i, &age) in ages.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            if age <= 0 {
                return Err(error("pre-step candidate ages must be positive"));
            }
        }
        if grad.model_identity() != self.identity {
            return Err(error("native gradient belongs to another model snapshot"));
        }
        self.validate_lifecycle_age_rows(model, cancel)?;
        let b = NativeUpdateBounds::for_model(model)?;
        let actual_grad = 4
            * (grad.means.capacity() * 3
                + grad.quats_wxyz.capacity() * 4
                + grad.scales_log.capacity() * 3
                + grad.opacities_logit.capacity()
                + grad.features_dc.capacity() * 3
                + grad.features_sh.capacity()) as u64;
        let payload =
            (model.layout().capacity() * (14 + model.layout().basis().row_floats()) * 4) as u64;
        let ages_staging = Self::candidate_ages_staging_bytes(ages_capacity)?;
        let mut b = NativeUpdateBounds {
            host_peak_bytes: b
                .host_peak_bytes
                .checked_add(
                    self.retained_host_bytes()
                        .saturating_sub(b.retained_state_bytes),
                )
                .and_then(|v| v.checked_add(actual_grad.saturating_sub(payload)))
                .and_then(|v| v.checked_add(ages_staging))
                .ok_or_else(|| error("native actual host peak overflow"))?,
            ..b
        };
        b.retained_state_bytes = self.retained_host_bytes();
        // Model, optimizer state, and adjoints are already caller-resident;
        // only admit the transient peak beyond those live payloads.
        let live_model = model.retained_host_bytes();
        let additional = b
            .host_peak_bytes
            .saturating_sub(b.retained_state_bytes)
            .saturating_sub(live_model)
            .saturating_sub(actual_grad);
        if additional > budget.max_host_bytes {
            let message = format!(
                "native update host peak exceeds budget \
                 (additional={additional} peak={} budget={} retained_state={} \
                  live_model={live_model} actual_grad={actual_grad} packed={} ages_staging={ages_staging})",
                b.host_peak_bytes, budget.max_host_bytes, b.retained_state_bytes, b.packed_bytes,
            );
            return Err(error(&message));
        }
        self.validate_pre_step_inputs(model, grad, Some(radii), config, false, false, cancel)?;
        Ok(b)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_pre_step_inputs(
        &self,
        model: &ReferenceSplatModel,
        grad: &NativeModelGradients,
        radii: Option<&[f32]>,
        config: NativeFp32UpdateConfig,
        device_color: bool,
        device_pose: bool,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        config.validate()?;
        config.validate_color_extent(model)?;
        if config.linear != model.layout().color_space().linear {
            return Err(error(
                "native update linear profile differs from model storage identity",
            ));
        }
        if grad.model_identity() != self.identity {
            return Err(error("native gradient belongs to another model snapshot"));
        }
        let t = ReferenceModelTensors {
            means: &grad.means,
            quats_wxyz: &grad.quats_wxyz,
            scales_log: &grad.scales_log,
            opacities_logit: &grad.opacities_logit,
            features_dc: &grad.features_dc,
            features_sh: &grad.features_sh,
        };
        validate_adjoints(model, t, device_color, device_pose, cancel)?;
        for q in model
            .tensors()
            .quats_wxyz
            .iter()
            .take(model.layout().count())
        {
            let norm = Vector4::from_row_slice(q).norm_squared();
            if !norm.is_finite() || norm <= 0.0 {
                return Err(error("native update quaternion cannot normalize in fp32"));
            }
        }
        if let Some(radii) = radii
            && (radii.len() != model.layout().capacity()
                || radii
                    .iter()
                    .any(|r| !r.is_finite() || !(0.0..=1.0).contains(r))
                || radii[model.layout().count()..]
                    .iter()
                    .any(|r| r.to_bits() != 0))
        {
            return Err(error("native radii shape/value/padding mismatch"));
        }
        Ok(())
    }

    pub(crate) fn model_identity(&self) -> NativeModelIdentity {
        self.identity
    }
}
fn identity(
    model: &ReferenceSplatModel,
    cancel: &CancelToken,
) -> Result<NativeModelIdentity, DomainError> {
    NativeModelIdentity::for_model(
        model.tensors(),
        model.layout().count(),
        model.layout().basis(),
        model.layout().color_space(),
        cancel,
    )
}
fn validate_adjoints(
    model: &ReferenceSplatModel,
    g: ReferenceModelTensors<'_>,
    device_color: bool,
    device_pose: bool,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let cap = model.layout().capacity();
    let n = model.layout().count();
    let stride = model.layout().basis().row_floats();
    let pose_rows = if device_pose { 0 } else { cap };
    if g.means.len() != pose_rows
        || g.quats_wxyz.len() != pose_rows
        || g.scales_log.len() != pose_rows
        || g.opacities_logit.len() != pose_rows
        || if device_color {
            !g.features_dc.is_empty() || !g.features_sh.is_empty()
        } else {
            g.features_dc.len() != cap || g.features_sh.len() != cap * stride
        }
    {
        return Err(error("native gradient shape mismatch"));
    }
    if device_pose && !device_color {
        return Err(error(
            "device pose gradients require device color gradients",
        ));
    }
    for i in 0..pose_rows {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        let (dc, sh) = if device_color {
            (&[][..], &[][..])
        } else {
            (
                g.features_dc[i].as_slice(),
                &g.features_sh[i * stride..(i + 1) * stride],
            )
        };
        for (j, v) in g.means[i]
            .iter()
            .chain(&g.quats_wxyz[i])
            .chain(g.scales_log[i].iter())
            .chain(std::iter::once(&g.opacities_logit[i]))
            .chain(dc)
            .chain(sh)
            .enumerate()
        {
            if (j < 11 && !v.is_finite()) || (i >= n && v.to_bits() != 0) {
                return Err(error("native data gradient invalid"));
            }
        }
    }
    Ok(())
}
pub(crate) fn zeroed<T: Clone>(n: usize, value: T) -> Result<Vec<T>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| error("native host allocation failed"))?;
    out.resize(n, value);
    Ok(out)
}
pub(crate) fn get_f32(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(b[at..at + 4].try_into().expect("shape"))
}
pub(crate) fn put_f32(b: &mut [u8], at: usize, v: f32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

// Reverse scalar chain for the reference per-splat regularizers. Keep the
// native quotient adjoint as dy/(denominator*denominator), then multiply by
// numerator/denominator inputs; regrouping it as dy/denominator changes f32
// cancellation at tied eigenvalues. Common vector math remains nalgebra.
fn gate(a: f32, b: f32) -> f32 {
    if a > b {
        1.0
    } else if a < b {
        0.0
    } else {
        0.5
    }
}
fn max_weights(v: Vector3<f32>) -> Vector3<f32> {
    let xy = v.x.max(v.y);
    let outer = gate(xy, v.z);
    Vector3::new(
        outer * gate(v.x, v.y),
        outer * gate(v.y, v.x),
        gate(v.z, xy),
    )
}
fn min_weights(v: Vector3<f32>) -> Vector3<f32> {
    max_weights(-v)
}
fn scale_regularizer(raw: Vector3<f32>, c: NativeFp32UpdateConfig, n: f32) -> Vector3<f32> {
    let s = raw.map(|v| v.max(-1e4));
    let hi = s.max();
    let lo = s.min();
    let hi_weights = max_weights(s);
    let lo_weights = min_weights(s);
    let e = ((s - Vector3::repeat(hi)) * 2.0).map(f32::exp);
    let sum = (e.x + e.y) + e.z;
    let square = sum * sum;
    let max_e = e.max();
    let min_e = e.min();
    let p1 = max_e / sum;
    let p3_raw = min_e / sum;
    let p3 = p3_raw.max(1e-30);
    let p2_raw = (1.0 - p1) - p3;
    let p2 = p2_raw.max(1e-30);
    let rank = ((-p1 * p1.ln() - p2 * p2.ln()) - p3 * p3.ln()).exp();
    let value = -(rank - 0.99999).ln();
    let d_rank = -(c.erank_reg / n) * gate(value, 0.0) / (rank - 0.99999);
    let d_entropy = rank * d_rank;
    let d_p2 = (-d_entropy * (p2.ln() + 1.0)) * gate(p2_raw, 1e-30);
    let d_p1 = -d_entropy * (p1.ln() + 1.0) - d_p2;
    let d_p3 = ((c.erank_s3 / n) - d_entropy * (p3.ln() + 1.0) - d_p2) * gate(p3_raw, 1e-30);
    let div1 = d_p1 / square;
    let div3 = d_p3 / square;
    let ds = -(min_e * div3) - (max_e * div1);
    let de = min_weights(e) * (sum * div3) + max_weights(e) * (sum * div1) + Vector3::repeat(ds);
    let weighted = e.component_mul(&de);
    let shift = weighted * (-2.0);
    let d_hi = (shift.x + shift.y) + shift.z;
    let mut g = weighted * 2.0 + hi_weights * d_hi;
    let log_ratio = hi - lo;
    let ratio = log_ratio.min(80.0).exp();
    let d_ratio =
        (c.scale_reg / n) * gate(ratio, c.max_gauss_ratio) * ratio * gate(80.0, log_ratio);
    g += (hi_weights - lo_weights) * d_ratio;
    for j in 0..3 {
        g[j] += (c.mcmc_scale_reg / n) * 1e-2 / 3.0 * gate(s[j], -40.0);
        g[j] *= gate(raw[j], -1e4);
    }
    g
}
fn moments(row: &mut [f32], d: usize, j: usize, g: f32) -> (f32, f32) {
    let m = B1.mul_add(row[2 * d + j], (1.0 - B1) * g);
    let v = B2.mul_add(row[3 * d + j], ((1.0 - B2) * g) * g);
    row[2 * d + j] = m;
    row[3 * d + j] = v;
    (m, v)
}
fn adam(row: &mut [f32], d: usize, j: usize, g: f32, lr: f32, bc1: f32, bc2: f32) -> f32 {
    let (m, v) = moments(row, d, j, g);
    -(lr * bc1.recip()) * m / ((v * bc2.recip()).max(0.0).sqrt() + EPS)
}
fn srgb_grad(x: f32) -> f32 {
    if x < 0.0031308 {
        12.92
    } else {
        1.055 * (1.0 / 2.4) * x.powf(1.0 / 2.4 - 1.0)
    }
}
struct CpuPlainColorBias<'a> {
    source: usize,
    capacity: usize,
    steps: &'a [i32],
    device: Option<&'a crate::NativeDeviceBias>,
}
impl CpuPlainColorBias<'_> {
    fn stride(&self, c: NativeFp32UpdateConfig, n: usize, width: usize) -> usize {
        if c.plain_color_extent == NativePlainColorExtent::AllocatedRows {
            self.capacity * width / n
        } else {
            width
        }
    }
    fn for_cell(&self, c: NativeFp32UpdateConfig, n: usize, width: usize, cell: usize) -> [f32; 2] {
        let row = (self.source * width + cell) / self.stride(c, n, width);
        let step = if c.per_splat_steps {
            self.steps[row]
        } else {
            c.scalar_step
        };
        self.device.map_or_else(
            || [1.0 - B1.powf(step as f32), 1.0 - B2.powf(step as f32)],
            |b| b.for_row(row),
        )
    }
}

fn cpu_row(
    row: &mut [f32; 540],
    d: usize,
    sh: usize,
    n: usize,
    c: NativeFp32UpdateConfig,
    device_bias: Option<[f32; 2]>,
    color_bias: CpuPlainColorBias<'_>,
) {
    // The row stores the original i32 bits, not its floating point conversion.
    let step = if c.per_splat_steps {
        row[4 * d + 1].to_bits() as i32
    } else {
        c.scalar_step
    };
    let [bc1, bc2] =
        device_bias.unwrap_or_else(|| [1.0 - B1.powf(step as f32), 1.0 - B2.powf(step as f32)]);
    let old_s = Vector3::new(row[7], row[8], row[9]);
    let rawq = Vector4::new(row[3], row[4], row[5], row[6]);
    // Emulate the native inverse-sqrt directly, avoiding sqrt-to-f32 then
    // reciprocal-to-f32 double rounding in the CPU diagnostic reference.
    let invnorm = (f64::from(rawq.norm_squared()).sqrt().recip()) as f32;
    let qv = rawq * invnorm;
    let q = UnitQuaternion::new_unchecked(Quaternion::new(qv[0], qv[1], qv[2], qv[3]));
    let old_opacity = row[10];
    let rendered = row[d + 10] != 0.0;
    let vis = row[4 * d + 2].to_bits();
    row[4 * d + 2] = f32::from_bits(
        ((vis & 65535) + u32::from(rendered)).min(65535)
            | (if rendered { 0 } else { (vis >> 16) + 1 }.min(65535) << 16),
    );
    let regularize = !(c.reg_rendered_only && !rendered);
    let mut gs = if regularize {
        scale_regularizer(old_s, c, n as f32)
    } else {
        Vector3::zeros()
    };
    let qinv = (f64::from(qv.norm_squared()).sqrt().recip()) as f32;
    let qweight = c.quat_norm_reg / n as f32;
    let qreg = qv * (0.5 * qinv * (-qweight).mul_add(qinv, qweight));
    let mut gq = if regularize {
        qreg + qreg
    } else {
        Vector4::zeros()
    };
    for j in 0..3 {
        gs[j] += c.grad_scale * row[d + 7 + j];
    }
    for j in 0..4 {
        gq[j] += c.grad_scale * row[d + 3 + j];
    }
    let sig = 1.0 / (1.0 + (-old_opacity).exp());
    let linear = 0.5 + 0.25 * old_opacity;
    let dsig = sig * (1.0 - sig);
    let dop = if sig > linear {
        dsig
    } else if sig < linear {
        0.25
    } else {
        0.5 * (dsig + 0.25)
    };
    let go = c.grad_scale * row[d + 10]
        + if regularize {
            (c.mcmc_opacity_reg / n as f32) * dop
        } else {
            0.0
        };
    if regularize && c.screen_penalty > 0.0 && row[4 * d] > c.max_screen_size {
        let push = c.screen_penalty * (row[4 * d] / c.max_screen_size).log2();
        let relative = ((old_s - Vector3::repeat(old_s.max())) * 2.0).map(f32::exp);
        for j in 0..3 {
            gs[j] +=
                push * relative[j] * ((row[3 * d + 7 + j] * bc2.recip()).max(0.0).sqrt() + EPS);
        }
    }
    for j in 0..3 {
        row[7 + j] += adam(row, d, 7 + j, gs[j], c.lr_scales, bc1, bc2);
    }
    // Actual native Metal contracts v - q*dot(q,v). Preserving the FMA
    // residual matters: Adam with epsilon=1e-15 amplifies a near-zero tangent
    // component. A separately rounded subtraction can turn it into exact zero.
    let tangent_dot = qv.dot(&gq);
    gq = Vector4::from_fn(|j, _| (-qv[j]).mul_add(tangent_dot, gq[j]));
    let mut newq = qv;
    for j in 0..4 {
        newq[j] += adam(row, d, 3 + j, gq[j], c.lr_quats, bc1, bc2);
    }
    newq /= newq.norm();
    for j in 0..4 {
        row[3 + j] = newq[j];
    }
    row[10] += adam(row, d, 10, go, c.lr_opacities, bc1, bc2);
    let gm = Vector3::new(row[d], row[d + 1], row[d + 2]) * c.grad_scale;
    // The native optimizer computes the scale-agnostic mean numerator from
    // the pre-update scale snapshot.  Keep using the snapshot captured above
    // even though the scale Adam update has already written row[7..10].
    let s = old_s;
    row[4 * d + 3] = s.max().exp() * gm.norm();
    let vnum = if c.scale_agnostic {
        let r = q.to_rotation_matrix();
        r.matrix()
            * Matrix3::from_diagonal(&s.map(f32::exp))
            * r.transpose()
            * gm
            * (2.0 * (255.0 * sig).max(1.00001).ln()).sqrt()
    } else {
        gm
    };
    for j in 0..3 {
        let g2 = if c.scale_agnostic {
            gm[j] * row[4 * d] * 0.6
        } else {
            gm[j]
        };
        row[2 * d + j] = B1.mul_add(row[2 * d + j], (1.0 - B1) * vnum[j]);
        row[3 * d + j] = B2.mul_add(row[3 * d + j], ((1.0 - B2) * g2) * g2);
        row[j] -= (c.lr_means * bc1.recip()) * row[2 * d + j]
            / ((row[3 * d + j] * bc2.recip()).max(0.0).sqrt() + EPS);
    }
    let tbc1 = 1.0 - B1.powf(c.scalar_step as f32);
    let tbc2 = 1.0 - B2.powf(c.scalar_step as f32);
    let opac = (1.0 / (1.0 + (-row[10]).exp())).max(1e-12);
    for j in 11..d {
        let dc = j < 14;
        let width = if dc { 3 } else { d - 14 };
        let cell = if dc { j - 11 } else { j - 14 };
        let stride = color_bias.stride(c, n, width);
        let column = (color_bias.source * width + cell) % stride;
        let sb = !dc
            && d - 14 > sh
            && if c.color_trust {
                cell >= sh
            } else {
                column >= sh
            };
        let lr = if dc {
            c.lr_dc
        } else if sb {
            c.lr_sb
        } else {
            c.lr_sh
        };
        let mut g = c.grad_scale * row[d + j];
        let x = row[j];
        if c.color_trust {
            if dc {
                let off = 0.5 / C0;
                g += (2.0 * c.dc_reg / 3.0) * (x - off).max(0.0)
                    + (2.0 * c.dc_reg / 3.0 + 2.0 * c.sh_reg / (3 * n) as f32) * (x + off).min(0.0);
            } else if !sb {
                g += (2.0 * c.sh_reg / (n * sh) as f32) * x;
            }
            let color = if dc {
                C0 * x + 0.5
            } else {
                C0 * row[11 + (j - 14) % 3] + 0.5
            };
            if c.linear && !sb {
                g /= srgb_grad(color);
            }
            let (m, v) = moments(row, d, j, g);
            let mut delta = -(lr / tbc1) * (m / ((v / tbc2).max(0.0).sqrt() + EPS));
            if !sb {
                let clip = if dc && c.linear {
                    C0 * (2.0 * c.eps_tr / opac).max(0.0).sqrt()
                } else {
                    C0 * (4.0 * c.eps_tr * color.max((1.0 / 255.0) * (1.0 / 255.0)) / opac)
                        .max(0.0)
                        .sqrt()
                };
                delta = delta.clamp(-clip, clip);
            }
            if !delta.is_finite() {
                delta = 0.0;
            }
            row[j] = if dc && c.linear {
                ((0.5 * (2.0 * (2.0 * C0 * x + 1.0).max(1e-12).ln() + delta)).exp() - 1.0)
                    * (0.5 / C0)
            } else {
                x + delta
            };
        } else {
            if !row[d + j].is_finite() {
                g = 0.0;
            }
            if !sb {
                let decay = if dc {
                    if c.plain_color_extent == NativePlainColorExtent::AllocatedRows {
                        2.0 * (c.dc_reg * n as f32) / (n * stride) as f32
                    } else {
                        2.0 * c.dc_reg / 3.0
                    }
                } else {
                    2.0 * c.sh_reg / (n * if d - 14 > sh { sh } else { stride }) as f32
                };
                let off = if dc { 0.5 / C0 } else { 0.0 };
                g += decay * ((x - off).max(0.0) + (x + off).min(0.0));
            }
            if !row[2 * d + j].is_finite() {
                row[2 * d + j] = 0.0;
            }
            if !row[3 * d + j].is_finite() {
                row[3 * d + j] = 0.0;
            }
            let oldm = row[2 * d + j];
            let oldv = row[3 * d + j];
            let [cbc1, cbc2] = color_bias.for_cell(c, n, width, cell);
            let next = x + adam(row, d, j, g, lr, cbc1, cbc2);
            if next.is_finite() {
                row[j] = next;
            }
            if !row[2 * d + j].is_finite() {
                row[2 * d + j] = oldm;
            }
            if !row[3 * d + j].is_finite() {
                row[3 * d + j] = oldv;
            }
        }
    }
    if c.zero_grad {
        row[d..2 * d].fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SeedInitialization, SeedLayout};
    use spirula_core::{CancelReason, TrainConfig};

    #[test]
    fn staged_readback_integrity_and_cancellation_precede_all_publication() {
        let cancel = CancelToken::new();
        let config = TrainConfig {
            cap_max: 2,
            min_init_fraction: 0.0,
            preallocate_splat_tensors: true,
            sh_degree: 0,
            sb_lobes: 0,
            ..Default::default()
        };
        let layout = SeedLayout::for_points(1, &config).unwrap();
        let seed = SeedInitialization {
            layout,
            means: vec![Vector3::zeros(); 2],
            quats_wxyz: vec![[1., 0., 0., 0.], [0.; 4]],
            scales_log: vec![Vector3::zeros(); 2],
            opacities_logit: vec![0.; 2],
            features_dc: vec![Vector3::zeros(); 2],
            features_sh: vec![],
            rng_draws: 0,
        };
        let mut model =
            ReferenceSplatModel::try_from_seed(seed, &config, u64::MAX, &cancel).unwrap();
        let mut g = NativeModelGradients::bind_raw(
            model.tensors(),
            1,
            layout.color_basis,
            layout.splat_color_space,
            model.tensors(),
            u64::MAX,
            &cancel,
        )
        .unwrap();
        let mut state = NativeFp32Optimizer::new(&model, u64::MAX, &cancel).unwrap();
        let c = NativeFp32UpdateConfig {
            scalar_step: 1,
            scale_agnostic: false,
            color_trust: false,
            linear: layout.splat_color_space.linear,
            per_splat_steps: false,
            plain_color_extent: crate::NativePlainColorExtent::ActiveRows,
            zero_grad: true,
            reg_rendered_only: false,
            lr_means: 0.,
            lr_quats: 0.,
            lr_scales: 0.,
            lr_opacities: 0.,
            lr_dc: 0.,
            lr_sh: 0.,
            lr_sb: 0.,
            grad_scale: 1.,
            eps_tr: 0.,
            max_gauss_ratio: 4.,
            scale_reg: 0.,
            mcmc_opacity_reg: 0.,
            mcmc_scale_reg: 0.,
            erank_reg: 0.,
            erank_s3: 0.,
            quat_norm_reg: 0.,
            dc_reg: 0.,
            sh_reg: 0.,
            max_screen_size: 1.,
            screen_penalty: 0.,
        };
        let radii = [0.; 2];
        let original = state.pack(&model, &g, &radii, &cancel).unwrap();
        let mut candidate = original.clone();
        let mut row = [0.; 540];
        for (j, v) in row[..60].iter_mut().enumerate() {
            *v = get_f32(&candidate, j * 4);
        }
        cpu_row(
            &mut row,
            14,
            0,
            1,
            c,
            None,
            CpuPlainColorBias {
                source: 0,
                capacity: 1,
                steps: &[1],
                device: None,
            },
        );
        for (j, v) in row[..60].iter().enumerate() {
            put_f32(&mut candidate, j * 4, *v);
        }
        for (word, value) in [
            (0, f32::NAN),
            (57, f32::from_bits(3)),
            (56, 1.0),
            (60, 1.0),
            (14 + 11, 1.0),
            (59, f32::INFINITY),
        ] {
            let mut corrupt = candidate.clone();
            put_f32(&mut corrupt, word * 4, value);
            assert!(
                state
                    .commit(&mut model, &mut g, &corrupt, &radii, c, &cancel)
                    .is_err()
            );
            assert_eq!(state.pack(&model, &g, &radii, &cancel).unwrap(), original);
        }
        let token = CancelToken::new();
        token.request(CancelReason::User);
        assert!(
            state
                .commit(&mut model, &mut g, &candidate, &radii, c, &token)
                .is_err()
        );
        assert_eq!(state.pack(&model, &g, &radii, &cancel).unwrap(), original);
        state
            .commit(&mut model, &mut g, &candidate, &radii, c, &cancel)
            .unwrap();
        assert_eq!(state.visits(), [65536, 0]);
        assert_eq!(g.quats_wxyz, [[0.; 4]; 2]);
    }

    #[test]
    fn scale_agnostic_mean_uses_pre_update_scale_snapshot() {
        let mut config = NativeFp32UpdateConfig {
            scalar_step: 1,
            scale_agnostic: true,
            color_trust: false,
            linear: false,
            per_splat_steps: false,
            plain_color_extent: crate::NativePlainColorExtent::ActiveRows,
            zero_grad: false,
            reg_rendered_only: false,
            lr_means: 0.1,
            lr_quats: 0.0,
            lr_scales: 0.0,
            lr_opacities: 0.0,
            lr_dc: 0.0,
            lr_sh: 0.0,
            lr_sb: 0.0,
            grad_scale: 1.0,
            eps_tr: 0.0,
            max_gauss_ratio: 4.0,
            scale_reg: 0.0,
            mcmc_opacity_reg: 0.0,
            mcmc_scale_reg: 0.0,
            erank_reg: 0.0,
            erank_s3: 0.0,
            quat_norm_reg: 0.0,
            dc_reg: 0.0,
            sh_reg: 0.0,
            max_screen_size: 1.0,
            screen_penalty: 0.0,
        };
        let mut initial = [0.0_f32; 540];
        initial[3] = 1.0;
        initial[14] = 1.0;
        initial[21] = -1.0;
        initial[22] = -1.0;
        initial[23] = -1.0;
        initial[56] = 1.0;
        let mut run = |lr_scales: f32| {
            config.lr_scales = lr_scales;
            let mut row = initial;
            cpu_row(
                &mut row,
                14,
                0,
                1,
                config,
                None,
                CpuPlainColorBias {
                    source: 0,
                    capacity: 1,
                    steps: &[1],
                    device: None,
                },
            );
            row
        };
        let without_scale_update = run(0.0);
        let with_scale_update = run(0.02);
        assert_eq!(&with_scale_update[..3], &without_scale_update[..3]);
        assert!(
            with_scale_update[7..10]
                .iter()
                .all(|x| (*x - 0.02).abs() <= f32::EPSILON)
        );
        assert_eq!(without_scale_update[7..10], [0.0; 3]);
    }

    #[test]
    fn native_shader_keeps_scale_and_quaternion_snapshots_before_updates() {
        let s0 = WGSL
            .find("let s0=vec3(r[7u],r[8u],r[9u]);")
            .expect("shader must snapshot the pre-update scale");
        let scale_update = WGSL
            .find("r[7u+j]+=adam(7u+j,gs[j],c(2u),bc1,bc2);")
            .expect("shader must update scale through Adam");
        let mean_snapshot = WGSL
            .find("let gm=c(7u)*vec3(r[dim],r[dim+1u],r[dim+2u]);let s=s0;")
            .expect("scale-agnostic mean must consume the scale snapshot");
        assert!(s0 < scale_update && scale_update < mean_snapshot);
        assert!(!WGSL.contains("let s=vec3(r[7u],r[8u],r[9u]);"));

        let quaternion_snapshot = WGSL
            .find("let s0=vec3(r[7u],r[8u],r[9u]);let q=normalize(vec4(r[3u],r[4u],r[5u],r[6u]));")
            .expect("shader must normalize the pre-update quaternion");
        let tangent_projection = WGSL
            .find("let tangent_dot=dot(q,gq);for(var j=0u;j<4u;j++){gq[j]=fma(-q[j],tangent_dot,gq[j]);}var newq=q;")
            .expect("shader must project quaternion gradients to the tangent space with FMA");
        let quaternion_update = WGSL
            .find("newq=normalize(newq);for(var j=0u;j<4u;j++){r[3u+j]=newq[j];}")
            .expect("shader must normalize the post-update quaternion");
        assert!(quaternion_snapshot < tangent_projection && tangent_projection < quaternion_update);
    }

    #[test]
    fn relocation_state_clears_destination_and_visit_rows_transactionally() {
        let cancel = CancelToken::new();
        let config = TrainConfig {
            cap_max: 2,
            min_init_fraction: 0.0,
            preallocate_splat_tensors: true,
            sh_degree: 0,
            sb_lobes: 0,
            ..Default::default()
        };
        let layout = SeedLayout::for_points(1, &config).unwrap();
        let seed = SeedInitialization {
            layout,
            means: vec![Vector3::zeros(); 2],
            quats_wxyz: vec![[1., 0., 0., 0.], [0.; 4]],
            scales_log: vec![Vector3::zeros(); 2],
            opacities_logit: vec![0.; 2],
            features_dc: vec![Vector3::zeros(); 2],
            features_sh: vec![],
            rng_draws: 0,
        };
        let model = ReferenceSplatModel::try_from_seed(seed, &config, u64::MAX, &cancel).unwrap();
        let mut state = NativeFp32Optimizer::new(&model, u64::MAX, &cancel).unwrap();
        state
            .migrate_relocation_state(1, &[0], &[1], &cancel)
            .unwrap();
        assert_eq!(state.steps()[1], 0);
        assert_eq!(state.visits(), &[0, 0]);
        assert_eq!(state.scores(), &[0., 0.]);
    }
}
