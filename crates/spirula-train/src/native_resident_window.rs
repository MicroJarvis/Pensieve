use crate::gpu_pixel_adjoint::DeferredPixelLoss;
use crate::gpu_resident_refinement::{
    OpacityBounds, PAIR_BYTES, PENDING_SPLIT_BYTES, RESET_BYTES, ResidentScore, ResidentSplit,
};
use crate::native_owner_refinement::{HardSizeClip, RefinementDraws, refinement_score_config};
use crate::native_update::{WGSL, error, get_f32, zeroed};
use crate::{
    DeviceLevel1Codec, DeviceLevel1State, Level1QuantStorage, Level1StorageBounds,
    Level1StorageLayout, NativeFp32Optimizer, NativeFp32StepLifecycle, NativeFp32UpdateConfig,
    NativeRefinementReport, NativeRefinementScoreState, NativeUpdateBudget, ReferenceSplatModel,
};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, DeviceHandle, GpuContext,
    ResourceLabel, SpecConstants,
};
use spirula_render::{
    DeviceModelRows, EncodedProjectionGradients, EncodedProjectionRadii, EncodedViewColorChunk,
    NativeModelGradients, NativeModelIdentity, NativeRenderer,
};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(30);
const POSE_STEP_BYTES: u64 = 13 * 4;
const STEP_METADATA_BYTES: u64 = 2 * 4;
pub(crate) const WARM_PUBLICATION_WORDS: usize = 2;
pub(crate) const WARM_PUBLICATION_BYTES: u64 = WARM_PUBLICATION_WORDS as u64 * 4;
const SCATTER_PARAMS_BYTES: u64 = 128;
const UPDATE_PARAMS_BYTES: u64 = 128;
const REFINEMENT_BUDGET_FIELD: &str = "resident_refinement_precommit_budget";
const DEVICE_ONLY_RENDER_FIELD: &str = "resident_device_only_render";

pub(crate) fn device_only_render_fallback(message: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::InvalidState, message)
        .expect("message")
        .with_context(ContextKey::Field, DEVICE_ONLY_RENDER_FIELD)
        .expect("field")
}

pub(crate) fn is_device_only_render_fallback(error: &DomainError) -> bool {
    error.code() == ErrorCode::InvalidState
        && error.context_value(ContextKey::Field) == Some(DEVICE_ONLY_RENDER_FIELD)
}

pub(crate) fn refinement_budget_error(message: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::AllocationFailed, message)
        .expect("message")
        .with_context(ContextKey::Field, REFINEMENT_BUDGET_FIELD)
        .expect("field")
}

pub(crate) fn is_refinement_budget_error(error: &DomainError) -> bool {
    error.code() == ErrorCode::AllocationFailed
        && error.context_value(ContextKey::Field) == Some(REFINEMENT_BUDGET_FIELD)
}

pub(crate) struct ResidentRefinement<'a> {
    pub config: &'a TrainConfig,
    pub logical_step: i32,
    pub growth: Option<RefinementDraws>,
    pub steps_per_epoch: usize,
    pub render_extent: (u32, u32),
    pub render_options: spirula_render::NativeRenderOptions,
    pub projection_cutoff: f32,
    pub observed_pairs: Option<u32>,
    pub raster: Option<&'a spirula_render::RasterScoreOutput>,
    pub encoded_raster: Option<spirula_render::EncodedRasterScore>,
    pub score: &'a mut Option<NativeRefinementScoreState>,
    pub quant: &'a mut Level1QuantStorage,
    pub report: &'a mut NativeRefinementReport,
    #[cfg(test)]
    pub cancel_growth: bool,
    #[cfg(test)]
    pub fail_rebind: bool,
}

impl ResidentRefinement<'_> {
    fn pair_capacity(&self, old: usize, new: usize) -> Option<u64> {
        // Reserve the observed density plus room for the next view.
        self.observed_pairs
            .map(|pairs| (u64::from(pairs) * new as u64 * 5).div_ceil(old as u64 * 4))
    }

    fn check_migration(
        &self,
        ctx: &GpuContext,
        model: &ReferenceSplatModel,
        count: usize,
        generations: u64,
        limit: u64,
    ) -> Result<u64, DomainError> {
        let old = model.layout().count();
        if old == count {
            return Ok(0);
        }
        let work = NativeRenderer::resident_growth_buffer_bytes(
            ctx,
            self.render_options,
            self.render_extent,
            count as u32,
            model.layout().basis(),
            self.pair_capacity(old, count),
        )
        .map_err(migration_error)?;
        if generations.saturating_add(work) > limit {
            return Err(refinement_budget_error(
                "resident growth working capacity: migration work capacity exceeds device or reuse budget",
            ));
        }
        Ok(work)
    }
}

fn migration_error(cause: DomainError) -> DomainError {
    if cause.code() == ErrorCode::AllocationFailed {
        refinement_budget_error(format!("resident growth working capacity: {cause}"))
    } else {
        cause
    }
}

struct RefinedCapacity {
    layout: Layout,
    codec: DeviceLevel1Codec,
    retained: u64,
    scratch: u64,
}

impl RefinedCapacity {
    fn new(
        ctx: &GpuContext,
        previous: &Layout,
        quant: Level1StorageLayout,
        passes: usize,
    ) -> Result<Self, DomainError> {
        let layout = Layout::for_count(quant.count, previous.dimension)?;
        let codec = DeviceLevel1Codec::try_new(quant)?;
        let limits = ctx
            .report()
            .ok_or_else(|| error("missing refinement device limits"))?
            .device_limits;
        if !codec.fits_device(ctx)
            || layout.slot_bytes()
                > limits
                    .max_buffer_size
                    .min(limits.max_storage_buffer_binding_size)
            || (layout.count as u32).div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return Err(refinement_budget_error(
                "resident refined slots exceed device limits",
            ));
        }
        let retained = 2 * (layout.slot_bytes() + codec.packed_bytes());
        let scratch = 2 * (1 + passes as u64) * SCATTER_PARAMS_BYTES
            + DeviceLevel1State::candidate_scratch_bytes()
            + 2 * 16;
        Ok(Self {
            layout,
            codec,
            retained,
            scratch,
        })
    }

    fn check(&self, active: u64, limit: u64) -> Result<(), DomainError> {
        let peak = active.saturating_add(self.retained + self.scratch);
        if peak > limit {
            return Err(refinement_budget_error(
                "resident refined slots exceed device budget or limits",
            ));
        }
        Ok(())
    }
}

#[derive(PartialEq, Eq)]
struct Layout {
    count: usize,
    dimension: usize,
    packed: u64,
    step_input: u64,
    step_output: u64,
}

impl Layout {
    fn for_model(model: &ReferenceSplatModel) -> Result<Self, DomainError> {
        let layout = model.layout();
        Self::for_count(layout.count(), 14 + layout.basis().row_floats())
    }

    fn for_count(count: usize, dimension: usize) -> Result<Self, DomainError> {
        let packed = (count as u64) * (4 * dimension + 4) as u64 * 4;
        if count == 0 || packed > u64::from(u32::MAX) || dimension > 134 {
            return Err(error("resident window row addressing exceeds limits"));
        }
        Ok(Self {
            count,
            dimension,
            packed,
            step_input: (count * (dimension + 2) * 4) as u64,
            step_output: (count * (dimension + 5) * 4) as u64,
        })
    }

    fn slot_bytes(&self) -> u64 {
        self.packed + self.step_input
    }

    fn model_word(&self, row: usize, plane: usize, column: usize) -> usize {
        if column < 11 {
            row * 48 + plane * 11 + column
        } else {
            self.count * 48 + (plane * self.count + row) * (self.dimension - 11) + column - 11
        }
    }

    fn peak_bytes(&self, cold: bool) -> u64 {
        let upload = if cold { self.packed } else { self.step_input };
        let transient = upload + (1 + u64::from(cold)) * self.output_bytes(cold) + 256;
        2 * self.slot_bytes() + transient.max(self.packed)
    }

    fn pose_input_bytes(&self) -> u64 {
        self.count as u64 * POSE_STEP_BYTES
    }

    fn output_bytes(&self, cold: bool) -> u64 {
        if cold {
            self.step_output
        } else {
            self.count as u64 * WARM_PUBLICATION_BYTES
        }
    }
}

pub(crate) struct ResidentState {
    device: DeviceHandle,
    slots: [BufferHandle; 2],
    layout: Layout,
    current: usize,
    model_identity: NativeModelIdentity,
    compact_publication: bool,
    level1: Option<DeviceLevel1State>,
    score: Option<ResidentScore>,
    spare_score: Option<BufferHandle>,
    pub(crate) appearance: Option<crate::gpu_appearance_forward::DeviceAppearance>,
}

impl ResidentState {
    #[allow(clippy::too_many_arguments)]
    fn preview_growth(
        &self,
        ctx: &mut GpuContext,
        model: &ReferenceSplatModel,
        refinement: &ResidentRefinement<'_>,
        opacity: OpacityBounds,
        update: NativeFp32UpdateConfig,
        clip: Option<HardSizeClip>,
        noise_amplitude: f32,
        publication_bytes: u64,
        appearance: Option<&crate::NativeDefaultAppearance>,
        max_gpu_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let Some(draws) = &refinement.growth else {
            return Ok(());
        };
        let old = self.layout.count;
        let added = draws.added(0);
        let score_config = refinement_score_config(refinement.config, refinement.steps_per_epoch);
        let may_draw_relocation = !opacity.excludes_death(score_config)
            && self
                .score
                .as_ref()
                .is_none_or(|score| !score.excludes_death(score_config, update, clip));
        // A dead destination and a live donor are both required for a pair.
        // With no donors, the full append allowance remains available.
        let may_have_live = may_draw_relocation
            && old > 1
            && !ResidentScore::all_rows_dead(score_config, clip, opacity.updated)
            && !ResidentScore::all_weights_dead(
                self.score.as_ref(),
                refinement.score.as_ref(),
                opacity.before,
                refinement.raster,
                opacity.device_raster(),
                refinement.logical_step,
                score_config,
                cancel,
            )?;
        let count = old + added;
        let limit = max_gpu_bytes.min(ctx.resource_accounting().budget_limit.unwrap_or(u64::MAX));
        // The current render batch is waited and mapped before drawing. Only
        // still-owned leases, update parameters and publication buffers survive.
        let score = if self.spare_score.is_none() {
            crate::gpu_resident_refinement::allocation_bytes(model.layout().capacity() as u32)
        } else {
            0
        };
        let appearance = appearance
            .filter(|_| self.appearance.is_none())
            .map_or(0, |app| {
                2 * crate::gpu_appearance_forward::DeviceAppearance::slot_bytes(app)
            });
        let active = ctx.training_bytes_after_pending_wait()
            + score
            + appearance
            + UPDATE_PARAMS_BYTES
            + publication_bytes;
        // Pair buffers survive through split. The final migrate uniform and
        // reset (uniform, upload and status) retire with that submission.
        let live = if may_have_live {
            opacity.live_limit(old)
        } else {
            0
        };
        let donors = opacity.donor_limit(live);
        let may_relocate = donors > 0;
        let (draw_limit, pair_limit) = draws.pair_bounds(old, live, donors);
        let pairs = pair_limit as u64 * PAIR_BYTES;
        let draw_peak = active
            + ResidentScore::growth_scratch_bytes(
                count as u32,
                may_draw_relocation,
                draw_limit as u64 * PAIR_BYTES,
            )?;
        if draw_peak > limit {
            return Err(refinement_budget_error(
                "resident refinement scratch exceeds device budget",
            ));
        }
        if ctx.stage_timing_active()
            && let Ok(words) = u32::try_from(draw_peak / 4)
        {
            ctx.record_stage_work_count("growth_draw_peak_words", words);
        }
        // Even without a split, grow counts dead rows and resets the scores.
        // Nonzero noise still binds a new generation at the same row count.
        if pairs == 0 && noise_amplitude == 0.0 {
            return Ok(());
        }
        let quant = Level1StorageLayout::try_new(
            model.layout().capacity(),
            count,
            refinement.quant.layout().num_sh_buffer,
        )?;
        let append_passes = draws
            .append_draws(refinement.config, added, 0)
            .into_iter()
            .filter(|(n, _, _)| *n != 0)
            .count();
        let passes = usize::from(may_relocate) + append_passes;
        let plan = RefinedCapacity::new(ctx, &self.layout, quant, passes)?;
        let pending = if pairs == 0 {
            RESET_BYTES
        } else {
            PENDING_SPLIT_BYTES
        };
        let rebind_active = active + pairs + pending;
        plan.check(active + added as u64 * PAIR_BYTES, limit)?;
        let generations = active + plan.retained;
        let work = refinement.check_migration(ctx, model, count, generations, limit)?;
        plan.check(rebind_active, limit)?;
        if ctx.stage_timing_active() {
            let rebind = rebind_active + plan.retained + plan.scratch;
            for (name, bytes) in [
                ("growth_rebind_peak_words", rebind),
                ("growth_migration_words", work),
                ("growth_migration_peak_words", generations + work),
            ] {
                if let Ok(words) = u32::try_from(bytes / 4) {
                    ctx.record_stage_work_count(name, words);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn fits_device(
        ctx: &GpuContext,
        model: &ReferenceSplatModel,
        max_gpu_bytes: u64,
        cold: bool,
    ) -> bool {
        let (Ok(layout), Some(report)) = (Layout::for_model(model), ctx.report()) else {
            return false;
        };
        let limits = report.device_limits;
        let gpu_budget = ctx.resource_accounting().budget_limit.unwrap_or(u64::MAX);
        ctx.backend_is_host()
            && layout.peak_bytes(cold) <= max_gpu_bytes.min(gpu_budget)
            && layout.slot_bytes() <= limits.max_storage_buffer_binding_size
            && layout.slot_bytes() <= limits.max_buffer_size
            && (layout.count as u32).div_ceil(64) <= limits.max_compute_workgroups_per_dimension
    }

    pub(crate) fn retained_gpu_bytes(&self) -> u64 {
        self.appearance
            .as_ref()
            .map_or(0, |app| app.retained_bytes())
            + 2 * self.layout.slot_bytes()
            + self
                .level1
                .as_ref()
                .map_or(0, DeviceLevel1State::retained_gpu_bytes)
            + self.score.as_ref().map_or(0, |score| {
                score.retained_bytes() * (1 + u64::from(self.spare_score.is_some()))
            })
    }

    pub(crate) fn supports_deferred_raster_validation(&self) -> bool {
        self.compact_publication
    }

    pub(crate) fn materialization_host_bytes(&self, model: &ReferenceSplatModel) -> u64 {
        self.layout.packed
            + self
                .appearance
                .as_ref()
                .map_or(0, |app| app.retained_bytes() / 2)
            + self
                .score
                .as_ref()
                .map_or(0, ResidentScore::materialization_host_bytes)
            + self
                .level1
                .as_ref()
                .map_or(0, DeviceLevel1State::retained_gpu_bytes)
            + if model.has_host_rows() {
                0
            } else {
                model.layout().storage_payload_bytes()
                    + (model.layout().capacity() as u64) * (8 * self.layout.dimension) as u64
            }
    }

    pub(crate) fn can_discard_host_mirror(&self) -> bool {
        self.level1.is_some() && self.compact_publication
    }

    pub(crate) fn fits_device_level1(
        ctx: &GpuContext,
        model: &ReferenceSplatModel,
        quant: Level1StorageLayout,
        max_gpu_bytes: u64,
        cold: bool,
    ) -> bool {
        let Ok(codec) = DeviceLevel1Codec::try_new(quant) else {
            return false;
        };
        let Ok(layout) = Layout::for_model(model) else {
            return false;
        };
        let resident_budget = max_gpu_bytes
            .min(ctx.resource_accounting().budget_limit.unwrap_or(u64::MAX))
            .saturating_sub(
                2 * codec.packed_bytes() + DeviceLevel1State::candidate_scratch_bytes(),
            );
        codec.fits_device(ctx)
            && Self::fits_device(ctx, model, resident_budget, false)
            && (!cold
                || 2 * layout.slot_bytes() + layout.packed.max(2 * layout.output_bytes(true)) + 256
                    <= resident_budget)
    }

    pub(crate) fn render_rows(
        &self,
        model: &ReferenceSplatModel,
        identity: NativeModelIdentity,
    ) -> Result<DeviceModelRows<'_>, DomainError> {
        if self.layout != Layout::for_model(model)? || self.model_identity != identity {
            return Err(error("resident render model identity or layout changed"));
        }
        DeviceModelRows::adam_slot_split_color(
            &self.slots[self.current],
            self.layout.count,
            model.layout().basis(),
            self.model_identity,
        )
    }

    pub(crate) fn color_batch_fits(
        ctx: &GpuContext,
        model: &ReferenceSplatModel,
        max_gpu_bytes: u64,
        device_adjoints: bool,
    ) -> bool {
        let Ok(layout) = Layout::for_model(model) else {
            return false;
        };
        let accounting = ctx.resource_accounting();
        let adjoint_bytes = if device_adjoints {
            NativeRenderer::retained_raster_gradients_gpu_bytes(layout.count)
                + NativeRenderer::resident_training_projection_gpu_bytes(layout.count)
                + layout.count as u64 * STEP_METADATA_BYTES
        } else {
            layout.pose_input_bytes()
        };
        let additional = NativeRenderer::resident_training_color_batch_gpu_bytes(
            layout.count,
            layout.dimension - 14,
            2 * SCATTER_PARAMS_BYTES,
        ) + adjoint_bytes
            + layout.output_bytes(false)
            + 256;
        accounting.active_bytes().saturating_add(additional)
            <= max_gpu_bytes.min(accounting.budget_limit.unwrap_or(u64::MAX))
    }

    pub(crate) fn check_device(&self, device: DeviceHandle) -> Result<(), DomainError> {
        if self.device != device {
            return Err(DomainError::try_new(
                ErrorCode::DeviceLost,
                "resident window is bound to another device generation",
            )
            .expect("message"));
        }
        Ok(())
    }

    pub(crate) fn check_boundary(
        state: Option<&Self>,
        retained_target_bytes: u64,
        ctx: &mut GpuContext,
    ) -> Result<DeviceHandle, DomainError> {
        let device = ctx.device_handle()?;
        if let Some(state) = state {
            state.check_device(device)?;
        }
        let pending = ctx.pending_resource_counts();
        if pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0
            || ctx.resource_accounting().active_bytes()
                != state.map_or(0, Self::retained_gpu_bytes) + retained_target_bytes
        {
            return Err(error(
                "resident window requires an idle, dedicated GPU context",
            ));
        }
        if !ctx.backend_is_host() {
            return Err(error("resident window requires real GPU execution"));
        }
        Ok(device)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update(
        state: &mut Option<Self>,
        ctx: &mut GpuContext,
        retained_target_bytes: u64,
        model: &mut ReferenceSplatModel,
        lifecycle: &mut NativeFp32StepLifecycle,
        grad: &mut NativeModelGradients,
        colors: Option<&[EncodedViewColorChunk]>,
        projection: Option<(
            &EncodedProjectionGradients,
            crate::gpu_native_update::Fusion,
        )>,
        radii: &[f32],
        device_radii: Option<&EncodedProjectionRadii>,
        allow_deferred_publication: bool,
        raster_scores: Option<&mut [f32]>,
        quant: Option<(Level1StorageLayout, Option<HardSizeClip>, f32)>,
        refinement: Option<ResidentRefinement<'_>>,
        config: NativeFp32UpdateConfig,
        budget: NativeUpdateBudget,
        deferred_loss: Option<(&DeferredPixelLoss, &mut f64)>,
        pending_appearance: Option<(
            &crate::gpu_appearance_forward::PendingAppearance,
            &crate::NativeDefaultAppearance,
        )>,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let timing = ctx.stage_timing_active();
        let prepare_started = timing.then(Instant::now);
        let hard_clip = quant.and_then(|(_, clip, _)| clip);
        let noise_amplitude = quant.map_or(0.0, |(_, _, noise)| noise);
        let quant = quant.map(|(layout, _, _)| layout);
        let grows = refinement.as_ref().is_some_and(|r| r.growth.is_some());
        let update_noise = if grows { 0.0 } else { noise_amplitude };
        cancel.check()?;
        let device = if colors.is_some() {
            ctx.poll_host_lost();
            ctx.device_handle()?
        } else {
            Self::check_boundary(state.as_ref(), retained_target_bytes, ctx)?
        };
        let next = lifecycle.next_logical_step()?;
        if !config.zero_grad || !config.per_splat_steps || config.scalar_step != next {
            return Err(error(
                "resident window requires consuming gradients at the next lifecycle step",
            ));
        }
        let optimizer = lifecycle.optimizer();
        let cold = state.is_none();
        let layout = Layout::for_model(model)?;
        if state.as_ref().is_some_and(|state| {
            state.layout != layout
                || state.device != device
                || state.model_identity != optimizer.model_identity()
                || state.level1.is_some() != quant.is_some()
        }) {
            return Err(error(
                "resident window does not match the optimizer model or device",
            ));
        }
        if let Some(colors) = colors
            && (cold
                || colors
                    .iter()
                    .any(|chunk| chunk.coefficient_words() != layout.dimension - 14)
                || colors.iter().map(|chunk| chunk.rows() as u64).sum::<u64>()
                    != layout.count as u64)
        {
            return Err(error(
                "queued color rows do not match the warm resident layout",
            ));
        }
        let source = state.as_ref().map_or(0, |s| s.slots[s.current].id());
        let fusion = projection.map(|(_, mode)| mode).unwrap_or_default();
        let projection = projection.map(|(p, _)| p);
        let mut deferred = projection.and_then(|p| p.deferred_inputs(source));
        let raster = deferred.as_mut().and_then(Iterator::next);
        let slots = deferred.as_mut().and_then(Iterator::next);
        let pose = projection
            .map(|projection| {
                projection.update_input(ctx, layout.count, optimizer.model_identity(), source)
            })
            .transpose()?;
        let device_radii = device_radii
            .map(|radii| radii.binding(ctx, layout.count, optimizer.model_identity()))
            .transpose()?;
        if cold && device_radii.is_some() {
            return Err(error("device radii require a warm resident step"));
        }
        let age_only_metadata = device_radii.is_some() && pose.is_some();
        let direct_gradients = match (colors, pose, device_radii) {
            (Some(colors), Some(pose), Some(radii))
                if !config.color_trust
                    && ctx.report().is_some_and(|report| {
                        report.device_limits.max_storage_buffers_per_shader_stage >= 5
                    }) =>
            {
                Some((colors, pose, radii))
            }
            _ => None,
        };
        let compact_publication = state
            .as_ref()
            .is_some_and(|resident| resident.compact_publication);
        let raster_validation = projection.and_then(EncodedProjectionGradients::raster_validation);
        if (raster_validation.is_some() || deferred_loss.is_some() || pending_appearance.is_some())
            && !compact_publication
        {
            return Err(error("deferred validation requires compact publication"));
        }
        let raster_status_bytes = raster_validation.map_or(0, |validation| validation.bytes());
        let loss_offset = 4 + raster_status_bytes;
        let appearance_offset =
            loss_offset + deferred_loss.as_ref().map_or(0, |(loss, _)| loss.bytes());
        let codec_offset = appearance_offset
            + pending_appearance
                .as_ref()
                .map_or(0, |(pending, _)| pending.bytes());
        let combined = pending_appearance.is_some();
        let score_offset = codec_offset
            + crate::gpu_level1_codec::EncodedLevel1Candidate::STATUS_BYTES * u64::from(combined);
        let status_bytes = score_offset + 4 * u64::from(refinement.is_some());
        let device_ages = compact_publication && direct_gradients.is_some();
        if fusion.geometry() != raster.is_some()
            || ((fusion.geometry() || fusion.color())
                && (refinement.is_some()
                    || !timing
                    || !device_ages
                    || quant.is_none()
                    || !combined
                    || layout.dimension > 75))
        {
            return Err(error("incomplete fusion update inputs"));
        }
        let color_packed = fusion.color() && colors.is_some_and(|chunks| chunks.len() == 1);
        let metadata_words = if device_ages {
            0
        } else if age_only_metadata {
            1
        } else {
            2
        };
        let radius_bytes = device_radii.map_or(0, |(_, bytes)| bytes);
        let gpu_budget = budget.max_gpu_bytes.saturating_sub(radius_bytes);
        let fits_device = match quant {
            Some(quant) => Self::fits_device_level1(ctx, model, quant, gpu_budget, cold),
            None => Self::fits_device(ctx, model, gpu_budget, cold),
        };
        if !fits_device {
            return Err(DomainError::try_new(
                ErrorCode::AllocationFailed,
                "resident window update or exit exceeds device budget or limits",
            )
            .expect("message"));
        }
        let age_bytes =
            NativeFp32Optimizer::candidate_ages_staging_bytes(model.layout().capacity())?;
        let step_input = if pose.is_some() {
            layout.count as u64 * u64::from(metadata_words) * 4
        } else if colors.is_some() {
            layout.pose_input_bytes()
        } else {
            layout.step_input
        };
        let host_payload = if cold {
            layout.packed
        } else {
            step_input.max(layout.output_bytes(false))
        };
        let refinement_scratch = if let Some(refinement) = &refinement {
            if quant != Some(refinement.quant.layout()) || (!cold && !compact_publication) {
                return Err(error("resident refinement requires level-1 publication"));
            }
            let rows = layout.count as u64;
            let pairs = if grows { 41 * rows } else { 0 };
            let host_raster = if refinement.encoded_raster.is_none() {
                8 * rows
            } else {
                0
            };
            let host_seed = if state
                .as_ref()
                .is_none_or(|resident| resident.score.is_none())
                && refinement.score.is_some()
            {
                crate::gpu_resident_refinement::ROW_BYTES * rows
            } else {
                0
            };
            pairs.max(host_raster.max(host_seed)) + 128
        } else {
            0
        };
        let bind_scratch = pending_appearance
            .filter(|_| state.as_ref().is_none_or(|s| s.appearance.is_none()))
            .map_or(0, |(_, app)| {
                crate::gpu_appearance_forward::DeviceAppearance::bind_scratch(app)
            });
        let host_peak = host_payload
            .max(if combined { codec_offset } else { status_bytes })
            .max(layout.output_bytes(cold) * u64::from(cold))
            + age_bytes
            + refinement_scratch
            + bind_scratch
            + (codec_offset - appearance_offset)
            + 2 * WGSL.len() as u64
            + u64::from(fusion.geometry() || color_packed)
                * crate::gpu_native_update::FUSION_SCRATCH
            + 16384;
        if host_peak > budget.max_host_bytes {
            if refinement.is_some() {
                return Err(refinement_budget_error(format!(
                    "resident refinement requires {host_peak} host bytes, available {}",
                    budget.max_host_bytes
                )));
            }
            return Err(DomainError::try_new(
                ErrorCode::AllocationFailed,
                format!(
                    "resident window update or exit requires {host_peak} host bytes, available {}",
                    budget.max_host_bytes
                ),
            )
            .expect("message"));
        }
        optimizer.validate_pre_step_inputs(
            model,
            grad,
            device_radii.is_none().then_some(radii),
            config,
            colors.is_some(),
            pose.is_some(),
            cancel,
        )?;
        let ages = optimizer.candidate_pre_step_ages(cancel)?;
        let input = if device_ages {
            Vec::new()
        } else if cold {
            optimizer.pack_rows(model, grad, radii, &ages, layout.count, cancel)?
        } else {
            pack_step(
                &layout,
                grad,
                device_radii.is_none().then_some(radii),
                &ages,
                colors.is_some(),
                pose.is_some(),
                step_input,
                cancel,
            )?
        };
        // pack_rows copies the cold logits verbatim, including on save
        // reentry with a weight history. Never inspect a stale warm mirror.
        let cold_logits = (cold && refinement.is_some())
            .then(|| &model.tensors().opacities_logit[..layout.count]);
        let opacity = if let Some(refinement) = &refinement {
            ResidentScore::refinement_bounds(
                state.as_ref().and_then(|resident| resident.score.as_ref()),
                cold_logits,
                (&input, layout.dimension),
                config,
                hard_clip,
                refinement_score_config(refinement.config, refinement.steps_per_epoch),
                refinement
                    .encoded_raster
                    .as_ref()
                    .map(|_| refinement.projection_cutoff),
                refinement.raster,
                refinement.score.as_ref(),
                cancel,
            )?
        } else {
            OpacityBounds::default()
        };
        if let Some(start) = prepare_started {
            ctx.record_host_stage_timing("adam_prepare", start);
        }
        let mut rebound = None;
        let result = (|| {
            let mut refinement_mut = refinement;
            let refinement = &refinement_mut;
            let encode_started = timing.then(Instant::now);
            let mut first_step = None;
            let resident = if let Some(resident) = state.as_mut() {
                resident
            } else {
                let slots = [
                    buffer(
                        ctx,
                        "resident-window-a",
                        layout.slot_bytes(),
                        BufferUsage::STORAGE_COPY,
                    )?,
                    buffer(
                        ctx,
                        "resident-window-b",
                        layout.slot_bytes(),
                        BufferUsage::STORAGE_COPY,
                    )?,
                ];
                first_step.insert(Self {
                    device,
                    slots,
                    layout,
                    current: 0,
                    model_identity: grad.model_identity(),
                    compact_publication: allow_deferred_publication,
                    score: None,
                    spare_score: None,
                    appearance: None,
                    level1: quant
                        .map(|layout| {
                            DeviceLevel1State::new(ctx, DeviceLevel1Codec::try_new(layout)?)
                        })
                        .transpose()?,
                })
            };
            if let Some(refinement) = refinement.as_ref().filter(|_| grows) {
                let publication_bytes = if cold {
                    ctx.training_buffer_capacity(
                        resident.layout.output_bytes(true),
                        BufferUsage::STORAGE_COPY,
                    )
                } else {
                    status_bytes
                };
                resident.preview_growth(
                    ctx,
                    model,
                    refinement,
                    opacity,
                    config,
                    hard_clip,
                    noise_amplitude,
                    publication_bytes,
                    pending_appearance.map(|(_, app)| app),
                    budget.max_gpu_bytes,
                    cancel,
                )?;
            }
            let next_appearance = pending_appearance
                .map(|(pending, app)| {
                    pending.encode(ctx, app, resident.appearance.as_ref(), cancel)
                })
                .transpose()?;
            let layout = &resident.layout;
            let current = &resident.slots[resident.current];
            let next_slot = 1 - resident.current;
            let candidate = &resident.slots[next_slot];
            let output_bytes = layout.output_bytes(cold);
            let params = training_buffer(
                ctx,
                "resident-window-params",
                UPDATE_PARAMS_BYTES,
                BufferUsage::UNIFORM_UPLOAD,
            )?;
            let update_uniform = uniform(
                model,
                config,
                !cold,
                colors.is_some(),
                pose.is_some(),
                metadata_words,
                compact_publication,
            );
            if !input.is_empty() {
                ctx.upload_buffer(current, if cold { 0 } else { layout.packed }, &input)?;
            }
            drop(input);
            if cold && resident.level1.is_some() {
                cancel.check()?;
                let upload = ctx.submit()?;
                ctx.wait(upload, Some(WAIT))?;
                cancel.check()?;
            }
            let compact = cold
                .then(|| {
                    training_buffer(
                        ctx,
                        "resident-window-output",
                        output_bytes,
                        BufferUsage::STORAGE_COPY,
                    )
                })
                .transpose()?;
            if let Some((colors, pose, radii)) = direct_gradients {
                let split_color = layout.dimension <= 75
                    && colors
                        .iter()
                        .all(|chunk| ctx.supports_native_update_device_color(chunk.rows()));
                let color = split_color
                    .then(|| {
                        pipeline(
                            ctx,
                            if color_packed {
                                "native_color_pack"
                            } else {
                                "native_update_device_color"
                            },
                        )
                    })
                    .transpose()?;
                let update = pipeline(
                    ctx,
                    if slots.is_some() {
                        "native_projection_compact_adam"
                    } else if raster.is_some() {
                        "native_projection_adam"
                    } else if split_color {
                        "native_update_device_geometry"
                    } else {
                        "native_update_device_gradients"
                    },
                )?;
                let mut start = 0u32;
                for chunk in colors {
                    cancel.check()?;
                    let chunk_params = if start == 0 {
                        params.clone()
                    } else {
                        training_buffer(
                            ctx,
                            "resident-gradient-params",
                            128,
                            BufferUsage::UNIFORM_UPLOAD,
                        )?
                    };
                    let mut words = update_uniform;
                    words[28..32].copy_from_slice(&chunk.rows().to_le_bytes());
                    words[124..128].copy_from_slice(&start.to_le_bytes());
                    ctx.upload_buffer(&chunk_params, 0, &words)?;
                    let input = (current, layout.slot_bytes());
                    let output = (candidate, layout.packed + output_bytes);
                    let rgb = (chunk.output(), chunk.output_bytes());
                    if let Some(color) = &color {
                        if color_packed {
                            let (packed, blocks) =
                                resident.level1.as_ref().expect("Q1").color_destination();
                            ctx.dispatch_native_fusion(
                                color,
                                &chunk_params,
                                input,
                                output,
                                &[packed, rgb],
                                blocks,
                            )?;
                        } else {
                            ctx.dispatch_native_update_device_gradients(
                                color,
                                &chunk_params,
                                input,
                                output,
                                [radii, pose, rgb],
                                chunk.rows(),
                            )?;
                        }
                    }
                    if let Some(raster) = raster {
                        let bindings = [radii, pose, rgb, raster, slots.unwrap_or(raster)];
                        ctx.dispatch_native_fusion(
                            &update,
                            &chunk_params,
                            input,
                            output,
                            &bindings[..4 + usize::from(slots.is_some())],
                            chunk.rows(),
                        )?;
                    } else {
                        ctx.dispatch_native_update_device_gradients(
                            &update,
                            &chunk_params,
                            input,
                            output,
                            [radii, pose, rgb],
                            chunk.rows(),
                        )?;
                    }
                    start += chunk.rows();
                }
            } else {
                let update = pipeline(
                    ctx,
                    if device_radii.is_some() {
                        "native_update_device_radii"
                    } else {
                        "native_update"
                    },
                )?;
                ctx.upload_buffer(&params, 0, &update_uniform)?;
                if let Some((output, bytes)) = pose {
                    let scatter = pipeline(ctx, "native_scatter_projection")?;
                    ctx.dispatch_native_update(
                        &scatter,
                        &params,
                        output,
                        current,
                        bytes,
                        layout.slot_bytes(),
                        layout.count as u32,
                    )?;
                }
                if let Some(colors) = colors {
                    scatter_colors(
                        ctx,
                        layout,
                        current,
                        colors,
                        pose.is_some(),
                        age_only_metadata,
                        cancel,
                    )?;
                }
                cancel.check()?;
                if let Some(radii) = device_radii {
                    ctx.dispatch_resident_render(
                        &update,
                        &params,
                        (current, layout.slot_bytes()),
                        (candidate, layout.packed + output_bytes),
                        radii,
                        layout.count as u32,
                    )?;
                } else {
                    ctx.dispatch_native_update(
                        &update,
                        &params,
                        current,
                        candidate,
                        if cold {
                            layout.packed
                        } else {
                            layout.slot_bytes()
                        },
                        if cold {
                            layout.packed
                        } else {
                            layout.packed + output_bytes
                        },
                        layout.count as u32,
                    )?;
                }
            }
            let level1_candidate = resident
                .level1
                .as_mut()
                .map(|state| {
                    state.encode_update(
                        ctx,
                        candidate,
                        hard_clip,
                        update_noise,
                        color_packed,
                        cancel,
                    )
                })
                .transpose()?;
            let mut score_candidate = refinement
                .as_ref()
                .map(|refinement| {
                    ResidentScore::encode(
                        ctx,
                        resident.score.as_ref(),
                        resident.spare_score.as_ref(),
                        refinement.score.as_ref(),
                        opacity,
                        refinement.raster,
                        refinement.encoded_raster.as_ref(),
                        (current, layout.slot_bytes()),
                        (candidate, layout.packed),
                        cold,
                        layout.dimension,
                        layout.count,
                        model.layout().capacity(),
                        refinement.logical_step,
                        refinement.config,
                        refinement.steps_per_epoch,
                        budget.max_gpu_bytes,
                        cancel,
                    )
                })
                .transpose()?;
            let (combined_codec, codec_ticket) = if combined {
                (level1_candidate, None)
            } else {
                (
                    None,
                    level1_candidate
                        .map(|candidate| candidate.readback(ctx))
                        .transpose()?,
                )
            };
            let status = compact_publication
                .then(|| {
                    let accounting = ctx.resource_accounting();
                    if status_bytes > 4
                        && accounting.active_bytes().saturating_add(2 * status_bytes)
                            > budget
                                .max_gpu_bytes
                                .min(accounting.budget_limit.unwrap_or(u64::MAX))
                    {
                        if refinement.is_some() {
                            return Err(refinement_budget_error(
                                "resident refinement publication exceeds device budget",
                            ));
                        }
                        return Err(error("deferred publication readback exceeds device budget"));
                    }
                    training_buffer(
                        ctx,
                        "resident-publication-status",
                        status_bytes,
                        BufferUsage::STORAGE_COPY,
                    )
                })
                .transpose()?;
            let (publication, publication_offset, publication_bytes) = if let Some(status) = &status
            {
                let validate = pipeline(ctx, "native_validate_publication")?;
                ctx.upload_buffer(&params, 0, &update_uniform)?;
                ctx.dispatch_native_update(
                    &validate,
                    &params,
                    candidate,
                    status,
                    layout.packed + output_bytes,
                    4,
                    layout.count as u32,
                )?;
                if let Some(validation) = raster_validation {
                    validation.append_to_publication(ctx, status, 4)?;
                }
                if let Some((loss, _)) = &deferred_loss {
                    loss.append(ctx, status, loss_offset)?;
                }
                if let Some(pending) = &next_appearance {
                    pending.append(ctx, status, appearance_offset)?;
                }
                if let Some(codec) = &combined_codec {
                    codec.append(ctx, status, codec_offset)?;
                    #[cfg(test)]
                    if pending_appearance
                        .as_ref()
                        .is_some_and(|(pending, _)| pending.invalid_q1_status)
                    {
                        ctx.upload_buffer(status, codec_offset, &1_u32.to_le_bytes())?;
                    }
                }
                if let Some(score) = &score_candidate {
                    score.append_status(ctx, status, score_offset)?;
                }
                (status, 0, status_bytes)
            } else if let Some(compact) = &compact {
                let read = pipeline(ctx, "native_read_step")?;
                ctx.dispatch_native_update(
                    &read,
                    &params,
                    candidate,
                    compact,
                    layout.packed,
                    output_bytes,
                    layout.count as u32,
                )?;
                (compact, 0, output_bytes)
            } else {
                (candidate, layout.packed, output_bytes)
            };
            if let Some(start) = encode_started {
                ctx.record_host_stage_timing("adam_encode", start);
            }
            let copy_started = timing.then(Instant::now);
            let ticket = ctx.readback_buffer(publication, publication_offset, publication_bytes)?;
            let cold_score_status = score_candidate
                .as_ref()
                .filter(|_| !compact_publication)
                .map(|score| score.read_status(ctx))
                .transpose()?;
            if let Some(start) = copy_started {
                ctx.record_host_stage_timing("adam_copy_encode", start);
            }
            cancel.check()?;
            let submit_started = timing.then(Instant::now);
            let submission = ctx.submit()?;
            if let Some(start) = submit_started {
                ctx.record_host_stage_timing("adam_submit", start);
            }
            let wait_started = timing.then(Instant::now);
            ctx.wait(submission, Some(WAIT))?;
            if let Some(start) = wait_started {
                ctx.record_host_stage_timing("adam_wait", start);
            }
            cancel.check()?;
            let map_started = timing.then(Instant::now);
            let bytes = ctx.map_readback(&ticket)?;
            let level1_candidate = codec_ticket
                .map(|pending| pending.verify(ctx, cancel))
                .transpose()?;
            if let Some(start) = map_started {
                ctx.record_host_stage_timing("adam_map", start);
            }
            let publish_started = timing.then(Instant::now);
            let identity = (!cold)
                .then(|| NativeModelIdentity::for_device_step(device, candidate, next as u64));
            if compact_publication {
                if let Some((pending, _)) = pending_appearance {
                    #[cfg(test)]
                    if pending.cancel_candidate {
                        cancel.request(spirula_core::CancelReason::User);
                    }
                    cancel.check()?;
                    pending.validate(
                        bytes
                            .get(appearance_offset as usize..codec_offset as usize)
                            .ok_or_else(|| error("missing appearance publication"))?,
                    )?;
                }
                if let Some((loss, value)) = deferred_loss {
                    *value = loss.validate(
                        bytes
                            .get(loss_offset as usize..appearance_offset as usize)
                            .ok_or_else(|| error("missing deferred pixel loss"))?,
                        cancel,
                    )?;
                }
                if let Some(validation) = raster_validation {
                    validation.validate_with_timing(
                        ctx,
                        bytes
                            .get(4..loss_offset as usize)
                            .ok_or_else(|| error("missing raster status"))?,
                        raster_scores,
                        cancel,
                    )?;
                }
                let invalid_row = bytes
                    .get(..4)
                    .unwrap_or_default()
                    .try_into()
                    .map(u32::from_le_bytes)
                    .map_err(|_| error("resident update status length mismatch"))?;
                if invalid_row != 0 {
                    return Err(error(&format!(
                        "resident update readback integrity mismatch at source {}",
                        invalid_row - 1,
                    )));
                }
                cancel.check()?;
            }
            let level1_candidate = if let Some(codec) = combined_codec {
                Some(
                    codec.validate(
                        bytes
                            .get(codec_offset as usize..score_offset as usize)
                            .ok_or_else(|| error("missing level-1 publication"))?,
                        cancel,
                    )?,
                )
            } else {
                level1_candidate
            };
            let mut report = NativeRefinementReport::default();
            if let (Some(refinement), Some(score)) = (&refinement_mut, &mut score_candidate) {
                if let Some(ticket) = cold_score_status.as_ref() {
                    score.validate_status(&ctx.map_readback(ticket)?)?;
                } else {
                    score.validate_status(
                        bytes
                            .get(score_offset as usize..status_bytes as usize)
                            .ok_or_else(|| error("missing resident refinement status"))?,
                    )?;
                }
                if let Some(draws) = &refinement.growth {
                    let (growth_report, passes) =
                        score.grow(ctx, refinement.config, draws, budget.max_gpu_bytes, cancel)?;
                    report = growth_report;
                    if !passes.is_empty() || noise_amplitude > 0.0 {
                        let capacity = model.layout().capacity();
                        let new_count = layout.count + report.added;
                        let new_quant = Level1StorageLayout::try_new(
                            capacity,
                            new_count,
                            refinement.quant.layout().num_sh_buffer,
                        )?;
                        let plan = RefinedCapacity::new(ctx, layout, new_quant, passes.len())?;
                        let retained = ctx.training_bytes_after_pending_wait()
                            - passes.iter().map(ResidentSplit::bytes).sum::<u64>();
                        refinement.check_migration(
                            ctx,
                            model,
                            new_count,
                            retained + plan.retained,
                            budget
                                .max_gpu_bytes
                                .min(ctx.resource_accounting().budget_limit.unwrap_or(u64::MAX)),
                        )?;
                        let mut next_state = Self::bind_refined(
                            ctx,
                            layout,
                            candidate,
                            plan,
                            &passes,
                            next,
                            noise_amplitude,
                            budget.max_gpu_bytes,
                            cancel,
                            #[cfg(test)]
                            refinement.fail_rebind,
                        )?;
                        // Split is complete. Only the host indices are still
                        // needed at commit, so migration never overlaps GPU pairs.
                        let indices: Vec<_> = passes.into_iter().map(|pass| pass.pairs).collect();
                        if new_count != layout.count {
                            NativeRenderer::prepare_resident_growth_buffers(
                                ctx,
                                refinement.render_options,
                                refinement.render_extent,
                                new_count as u32,
                                model.layout().basis(),
                                refinement.pair_capacity(layout.count, new_count),
                            )
                            .map_err(migration_error)?;
                        }
                        #[cfg(test)]
                        if refinement.cancel_growth {
                            cancel.request(spirula_core::CancelReason::User);
                        }
                        cancel.check()?;
                        let optimizer = lifecycle.optimizer_mut();
                        optimizer.commit_resident_identity(next_state.model_identity, &ages);
                        optimizer.reset_resident_ages(
                            indices.iter().flatten().map(|&[_, dst]| dst as usize),
                        );
                        optimizer.clear_resident_visits(
                            indices.iter().flatten().flatten().map(|&row| row as usize),
                        );
                        model.finish_growth(new_count);
                        model.discard_host_rows();
                        optimizer.discard_host_moments();
                        lifecycle.publish_resident_step(next);
                        next_state.spare_score =
                            resident.score.take().map(ResidentScore::into_buffer);
                        resident.spare_score = None;
                        score.invalidate_survival();
                        next_state.score = score_candidate.take();
                        next_state.appearance = next_appearance;
                        rebound = Some(next_state);
                        if let Some(refinement) = refinement_mut.take() {
                            refinement.quant.set_resident_count(new_count);
                            *refinement.score = None;
                            *refinement.report = report;
                        }
                        return Ok(());
                    }
                    #[cfg(test)]
                    if refinement.cancel_growth {
                        cancel.request(spirula_core::CancelReason::User);
                    }
                    score.finish_reset(ctx, budget.max_gpu_bytes, cancel)?;
                }
            }
            let optimizer = lifecycle.optimizer_mut();
            if compact_publication {
                cancel.check()?;
                optimizer.commit_resident_identity(identity.expect("warm optimizer slot"), &ages);
            } else {
                optimizer.commit_window_step(
                    model,
                    pose.is_none().then_some(grad.opacities_logit.as_slice()),
                    &bytes,
                    radii,
                    &ages,
                    identity,
                    cancel,
                )?;
            }
            resident.spare_score = score_candidate
                .as_ref()
                .and_then(|_| resident.score.take())
                .map(ResidentScore::into_buffer);
            resident.score = score_candidate;
            if let Some(refinement) = refinement_mut {
                *refinement.score = None;
                *refinement.report = report;
            }
            if let Some(candidate) = level1_candidate {
                candidate.publish();
            }
            resident.appearance = next_appearance;
            resident.current = next_slot;
            resident.model_identity = lifecycle.optimizer().model_identity();
            lifecycle.publish_resident_step(next);
            if let Some(initial) = first_step {
                *state = Some(initial);
            }
            if let Some(start) = publish_started {
                ctx.record_host_stage_timing("adam_validate_and_publish", start);
            }
            Ok(())
        })();
        if result.is_ok() {
            if let Some(rebound) = rebound {
                *state = Some(rebound);
            }
        } else {
            ctx.abandon_unsubmitted_pending();
            let _ = ctx.wait_retained_submissions(Some(WAIT));
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_refined(
        ctx: &mut GpuContext,
        previous: &Layout,
        candidate: &BufferHandle,
        plan: RefinedCapacity,
        passes: &[ResidentSplit],
        next: i32,
        noise_amplitude: f32,
        max_gpu_bytes: u64,
        cancel: &CancelToken,
        #[cfg(test)] fail_rebind: bool,
    ) -> Result<Self, DomainError> {
        let device = ctx.device_handle()?;
        let accounting = ctx.resource_accounting();
        let gpu_limit = max_gpu_bytes.min(accounting.budget_limit.unwrap_or(u64::MAX));
        if ctx.stage_timing_active() {
            for (name, bytes) in [
                ("refinement_active_words", accounting.active_bytes()),
                ("refinement_new_words", plan.retained),
                ("refinement_scratch_words", plan.scratch),
            ] {
                if let Ok(words) = u32::try_from(bytes / 4) {
                    ctx.record_stage_work_count(name, words);
                }
            }
        }
        plan.check(accounting.active_bytes(), gpu_limit)?;
        let RefinedCapacity { layout, codec, .. } = plan;
        let slots = [
            buffer(
                ctx,
                "resident-refined-a",
                layout.slot_bytes(),
                BufferUsage::STORAGE_COPY,
            )?,
            buffer(
                ctx,
                "resident-refined-b",
                layout.slot_bytes(),
                BufferUsage::STORAGE_COPY,
            )?,
        ];
        let mut level1 = DeviceLevel1State::new(ctx, codec)?;
        let identity = NativeModelIdentity::for_device_step(device, &slots[0], next as u64);
        if previous.count == layout.count {
            ctx.copy_buffer(candidate, 0, &slots[0], 0, previous.packed)?;
        } else {
            let params = growth_params(ctx, &layout, previous.count)?;
            let resize = pipeline(ctx, "native_refinement_resize")?;
            ctx.dispatch_native_update(
                &resize,
                &params,
                candidate,
                &slots[0],
                previous.packed,
                layout.packed,
                previous.count as u32,
            )?;
        }
        if !passes.is_empty() {
            let split = pipeline(ctx, "native_refinement_split")?;
            for pass in passes {
                cancel.check()?;
                let params = growth_params(ctx, &layout, pass.pairs.len())?;
                ctx.dispatch_native_update(
                    &split,
                    &params,
                    &pass.handle,
                    &slots[0],
                    pass.bytes(),
                    layout.packed,
                    pass.pairs.len() as u32,
                )?;
            }
        }
        let pending = level1.stage_refined(
            ctx,
            &slots[0],
            noise_amplitude,
            cancel,
            #[cfg(test)]
            fail_rebind,
        )?;
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(WAIT))?;
        pending.verify(ctx, cancel)?.publish();
        Ok(Self {
            device,
            slots,
            layout,
            current: 0,
            model_identity: identity,
            compact_publication: true,
            level1: Some(level1),
            score: None,
            spare_score: None,
            appearance: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn test_radii(&self, ctx: &mut GpuContext) -> Vec<f32> {
        let ticket = ctx
            .readback_buffer(&self.slots[self.current], 0, self.layout.packed)
            .unwrap();
        let submission = ctx.submit().unwrap();
        ctx.wait(submission, Some(WAIT)).unwrap();
        let bytes = ctx.map_readback(&ticket).unwrap();
        (0..self.layout.count)
            .map(|row| get_f32(&bytes, 4 * self.layout.model_word(row, 4, 0)))
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn test_packed(&self, ctx: &mut GpuContext) -> Vec<u8> {
        let codec = self.level1.as_ref().unwrap();
        let (_, packed) = codec.published().unwrap();
        let ticket = ctx
            .readback_buffer(packed, 0, codec.retained_gpu_bytes() / 2)
            .unwrap();
        let submission = ctx.submit().unwrap();
        ctx.wait(submission, Some(WAIT)).unwrap();
        ctx.map_readback(&ticket).unwrap()
    }

    #[cfg(test)]
    pub(crate) fn test_published_slots(&self) -> (usize, u64, u64) {
        let (rows, packed) = self.level1.as_ref().unwrap().published().unwrap();
        (self.current, rows.id(), packed.id())
    }

    #[cfg(test)]
    pub(crate) fn test_device_state(&self, ctx: &mut GpuContext) -> (Vec<u8>, Vec<u8>) {
        (self.test_rows(ctx), self.test_packed(ctx))
    }

    #[cfg(test)]
    pub(crate) fn test_weight_bound(&self) -> Option<f32> {
        self.score
            .as_ref()
            .and_then(ResidentScore::test_weight_bound)
    }

    #[cfg(test)]
    pub(crate) fn test_score_snapshot(&self, ctx: &mut GpuContext) -> (u64, u32, i32, Vec<u8>) {
        self.score
            .as_ref()
            .expect("published device score")
            .test_snapshot(ctx)
    }

    #[cfg(test)]
    pub(crate) fn test_replay_slot(&self) -> Self {
        Self {
            device: self.device,
            slots: self.slots.clone(),
            layout: Layout {
                count: self.layout.count,
                dimension: self.layout.dimension,
                packed: self.layout.packed,
                step_input: self.layout.step_input,
                step_output: self.layout.step_output,
            },
            current: self.current,
            model_identity: self.model_identity,
            compact_publication: self.compact_publication,
            score: self.score.clone(),
            spare_score: self.spare_score.clone(),
            appearance: self.appearance.clone(),
            level1: self
                .level1
                .as_ref()
                .map(DeviceLevel1State::test_replay_slot),
        }
    }

    #[cfg(test)]
    pub(crate) fn test_rows(&self, ctx: &mut GpuContext) -> Vec<u8> {
        let ticket = ctx
            .readback_buffer(&self.slots[self.current], 0, self.layout.packed)
            .unwrap();
        let submission = ctx.submit().unwrap();
        ctx.wait(submission, Some(WAIT)).unwrap();
        ctx.map_readback(&ticket).unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn materialize(
        &self,
        ctx: &mut GpuContext,
        model: &mut ReferenceSplatModel,
        lifecycle: &mut NativeFp32StepLifecycle,
        quant: Option<&mut Level1QuantStorage>,
        score: &mut Option<NativeRefinementScoreState>,
        appearance: Option<&mut crate::NativeDefaultAppearance>,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        Self::check_boundary(Some(self), 0, ctx)?;
        let layout = &self.layout;
        if layout != &Layout::for_model(model)?
            || self.model_identity != lifecycle.optimizer().model_identity()
        {
            return Err(error(
                "resident materialization model identity or layout changed",
            ));
        }
        let level1 = self
            .level1
            .as_ref()
            .map(|state| {
                state
                    .published()
                    .filter(|(rows, _)| rows.id() == self.slots[self.current].id())
                    .map(|(_, packed)| packed)
                    .ok_or_else(|| error("resident level-1 packed state is unavailable"))
            })
            .transpose()?;
        let quant_bytes = self
            .level1
            .as_ref()
            .map_or(0, |state| state.retained_gpu_bytes() / 2);
        if level1.is_some() != quant.is_some()
            || self.materialization_host_bytes(model) > budget.max_host_bytes
            || self.retained_gpu_bytes() + layout.packed + quant_bytes > budget.max_gpu_bytes
        {
            return Err(error("resident model materialization exceeds budget"));
        }
        let snapshot = if let Some(state) = &self.appearance {
            let app = appearance.ok_or_else(|| error("missing appearance owner"))?;
            if self.retained_gpu_bytes() + state.retained_bytes() / 2 > budget.max_gpu_bytes {
                return Err(error("appearance materialization exceeds device budget"));
            }
            Some((app, state.snapshot(ctx, cancel)?))
        } else {
            None
        };
        let next_score = self.read_score(ctx, budget.max_gpu_bytes, cancel)?;
        let next_quant = Self::read_rows(
            ctx,
            layout,
            &self.slots[self.current],
            level1.zip(quant.as_ref().map(|storage| storage.layout())),
            model,
            lifecycle,
            budget.max_gpu_bytes,
            cancel,
        )?;
        if let (Some(quant), Some(next)) = (quant, next_quant) {
            *quant = next;
        }
        if let Some((app, data)) = snapshot {
            crate::gpu_appearance_forward::DeviceAppearance::restore(app, &data);
        }
        *score = next_score;
        Ok(())
    }

    pub(crate) fn read_score(
        &self,
        ctx: &mut GpuContext,
        max_gpu_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Option<NativeRefinementScoreState>, DomainError> {
        let result = self
            .score
            .as_ref()
            .map(|score| score.read(ctx, max_gpu_bytes, cancel))
            .transpose();
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
            let _ = ctx.wait_retained_submissions(Some(WAIT));
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn read_rows(
        ctx: &mut GpuContext,
        layout: &Layout,
        rows: &BufferHandle,
        level1: Option<(&BufferHandle, Level1StorageLayout)>,
        model: &mut ReferenceSplatModel,
        lifecycle: &mut NativeFp32StepLifecycle,
        max_gpu_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Option<Level1QuantStorage>, DomainError> {
        cancel.check()?;
        let quant_bytes = level1
            .map(|(_, layout)| Level1StorageBounds::for_layout(layout))
            .transpose()?
            .map_or(0, |bounds| bounds.retained_bytes);
        let accounting = ctx.resource_accounting();
        if accounting.active_bytes() + layout.packed + quant_bytes
            > max_gpu_bytes.min(accounting.budget_limit.unwrap_or(u64::MAX))
        {
            return Err(refinement_budget_error(
                "resident row readback exceeds device budget",
            ));
        }
        let result = (|| {
            let ticket = ctx.readback_buffer(rows, 0, layout.packed)?;
            let quant_ticket = level1
                .map(|(packed, _)| ctx.readback_buffer(packed, 0, quant_bytes))
                .transpose()?;
            cancel.check()?;
            let submission = ctx.submit()?;
            ctx.wait(submission, Some(WAIT))?;
            cancel.check()?;
            let bytes = ctx.map_readback(&ticket)?;
            let next_quant = if let (Some(ticket), Some((_, quant))) = (&quant_ticket, level1) {
                let bytes = ctx.map_readback(ticket)?;
                Some(Level1QuantStorage::from_device_packed(
                    quant, &bytes, cancel,
                )?)
            } else {
                None
            };
            let optimizer = lifecycle.optimizer_mut();
            if bytes.len() as u64 != layout.packed {
                return Err(error("resident model materialization length mismatch"));
            }
            for row in 0..layout.count {
                if row.is_multiple_of(256) {
                    cancel.check()?;
                }
                for column in 0..layout.dimension {
                    let parameter = get_f32(&bytes, 4 * layout.model_word(row, 0, column));
                    let first = get_f32(&bytes, 4 * layout.model_word(row, 2, column));
                    let second = get_f32(&bytes, 4 * layout.model_word(row, 3, column));
                    if !parameter.is_finite()
                        || !first.is_finite()
                        || !second.is_finite()
                        || second < 0.0
                    {
                        return Err(error(
                            "resident materialization contains invalid parameters or moments",
                        ));
                    }
                }
                if (3..7)
                    .all(|column| get_f32(&bytes, 4 * layout.model_word(row, 0, column)) == 0.0)
                {
                    return Err(error("resident materialization contains a zero quaternion"));
                }
                let metadata = 4 * (48 * row + 44);
                let age = get_f32(&bytes, metadata + 4).to_bits();
                let score = get_f32(&bytes, metadata + 12);
                if age != optimizer.steps()[row] as u32 || !score.is_finite() || score < 0.0 {
                    return Err(error(
                        "resident materialization contains invalid counters or score",
                    ));
                }
            }
            let host_mirror = if model.has_host_rows() {
                None
            } else {
                let cells = model.layout().capacity() * layout.dimension;
                Some((
                    model.allocate_host_rows(cancel)?,
                    zeroed(cells, 0.0)?,
                    zeroed(cells, 0.0)?,
                ))
            };
            cancel.check()?;
            if let Some((rows, first, second)) = host_mirror {
                model.install_host_rows(rows);
                optimizer.install_host_moments(first, second);
            }
            model.commit_native_values(layout.dimension, layout.count, |row, column| {
                get_f32(&bytes, 4 * layout.model_word(row, 0, column))
            });
            let (first, second) = optimizer.moments_mut();
            for row in 0..layout.count {
                for column in 0..layout.dimension {
                    let index = row * layout.dimension + column;
                    first[index] = get_f32(&bytes, 4 * layout.model_word(row, 2, column));
                    second[index] = get_f32(&bytes, 4 * layout.model_word(row, 3, column));
                }
            }
            optimizer.commit_resident_metadata(layout.count, |row| {
                let metadata = 4 * (48 * row + 44);
                (
                    get_f32(&bytes, metadata + 8).to_bits(),
                    get_f32(&bytes, metadata + 12),
                )
            });
            optimizer
                .rebind_identity(model, &CancelToken::new())
                .expect("validated resident model rows");
            Ok(next_quant)
        })();
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
            let _ = ctx.wait_retained_submissions(Some(WAIT));
        }
        result
    }
}

fn growth_params(
    ctx: &mut GpuContext,
    layout: &Layout,
    rows: usize,
) -> Result<BufferHandle, DomainError> {
    let params = buffer(
        ctx,
        "resident-refinement-params",
        SCATTER_PARAMS_BYTES,
        BufferUsage::UNIFORM_UPLOAD,
    )?;
    let mut words = [0_u32; 32];
    words[..5].copy_from_slice(&[
        layout.count as u32,
        rows as u32,
        layout.dimension as u32,
        0,
        4096,
    ]);
    ctx.upload_buffer(&params, 0, words.map(u32::to_le_bytes).as_flattened())?;
    Ok(params)
}

#[allow(clippy::too_many_arguments)]
fn pack_step(
    layout: &Layout,
    grad: &NativeModelGradients,
    radii: Option<&[f32]>,
    ages: &[i32],
    device_color: bool,
    device_pose: bool,
    bytes: u64,
    cancel: &CancelToken,
) -> Result<Vec<u8>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact(bytes as usize)
        .map_err(|_| error("resident step pack allocation failed"))?;
    let colors = layout.dimension - 14;
    for row in 0..layout.count {
        if row.is_multiple_of(256) {
            cancel.check()?;
        }
        if !device_pose {
            for value in grad.means[row]
                .iter()
                .chain(&grad.quats_wxyz[row])
                .chain(grad.scales_log[row].iter())
                .chain(std::iter::once(&grad.opacities_logit[row]))
            {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        if !device_color {
            for value in grad.features_dc[row]
                .iter()
                .chain(&grad.features_sh[row * colors..(row + 1) * colors])
            {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        if let Some(radii) = radii {
            out.extend_from_slice(&radii[row].to_le_bytes());
        } else if !device_pose {
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out.extend_from_slice(&ages[row].to_le_bytes());
    }
    Ok(out)
}

fn scatter_colors(
    ctx: &mut GpuContext,
    layout: &Layout,
    slot: &BufferHandle,
    colors: &[EncodedViewColorChunk],
    device_pose: bool,
    age_only_metadata: bool,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let scatter = pipeline(ctx, "native_scatter_color")?;
    let mut start = 0;
    for chunk in colors {
        cancel.check()?;
        let params = buffer(
            ctx,
            "resident-color-scatter",
            SCATTER_PARAMS_BYTES,
            BufferUsage::UNIFORM_UPLOAD,
        )?;
        let mut uniform = [0; SCATTER_PARAMS_BYTES as usize];
        for (word, value) in uniform.as_chunks_mut::<4>().0.iter_mut().zip([
            layout.count as u32,
            start,
            layout.dimension as u32,
            0,
            256 | u32::from(device_pose) << 10 | u32::from(age_only_metadata) << 11,
            0,
            chunk.rows(),
        ]) {
            *word = value.to_le_bytes();
        }
        ctx.upload_buffer(&params, 0, &uniform)?;
        ctx.dispatch_native_update(
            &scatter,
            &params,
            chunk.output(),
            slot,
            chunk.output_bytes(),
            layout.slot_bytes(),
            chunk.rows(),
        )?;
        start += chunk.rows();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn uniform(
    model: &ReferenceSplatModel,
    config: NativeFp32UpdateConfig,
    warm: bool,
    device_color: bool,
    device_pose: bool,
    metadata_words: u32,
    compact_publication: bool,
) -> [u8; 128] {
    let layout = model.layout();
    let flags = u32::from(config.scale_agnostic)
        | u32::from(config.color_trust) << 1
        | u32::from(config.linear) << 2
        | u32::from(config.per_splat_steps) << 3
        | u32::from(config.zero_grad) << 4
        | u32::from(config.reg_rendered_only) << 5
        | u32::from(config.plain_color_extent == crate::NativePlainColorExtent::AllocatedRows) << 6
        | u32::from(warm) << 7
        | u32::from(device_color) << 8
        | u32::from(warm) << 9
        | u32::from(device_pose) << 10
        | u32::from(metadata_words == 1) << 11
        | 1 << 12
        | u32::from(compact_publication) << 13
        | u32::from(metadata_words == 0) << 14;
    let mut bytes = [0_u8; 128];
    for (destination, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip([
        layout.count() as u32,
        layout.capacity() as u32,
        (14 + layout.basis().row_floats()) as u32,
        3 * layout.basis().sh_cells() as u32,
        flags,
        config.scalar_step as u32,
        1,
        0,
    ]) {
        *destination = value.to_le_bytes();
    }
    for (destination, value) in bytes[32..]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(config.values())
    {
        *destination = value.to_le_bytes();
    }
    bytes
}

fn training_buffer(
    ctx: &mut GpuContext,
    name: &str,
    size: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_training_buffer(BufferDesc {
        label: ResourceLabel::parse(&format!("spirula:train:buffer:{name}"))?,
        size,
        usage,
    })
}

fn buffer(
    ctx: &mut GpuContext,
    name: &str,
    size: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_buffer(BufferDesc {
        label: ResourceLabel::parse(&format!("spirula:train:buffer:{name}")).expect("label"),
        size,
        usage,
    })
}

fn pipeline(
    ctx: &mut GpuContext,
    entry: &str,
) -> Result<spirula_gpu::ComputePipelineHandle, DomainError> {
    ctx.obtain_compute_pipeline(ComputePipelineDesc {
        source: crate::gpu_native_update::update_shader(entry),
        entry_point: entry.to_owned(),
        spec: SpecConstants::empty(),
        bind_layout_version: 1,
        label: ResourceLabel::parse("spirula:train:pipeline:resident-window").expect("label"),
    })
}

#[cfg(test)]
mod fusion_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_planes_are_contiguous_and_disjoint_from_geometry() {
        let count = 5;
        let dimension = 59;
        let layout = Layout {
            count,
            dimension,
            packed: (count * (4 * dimension + 4) * 4) as u64,
            step_input: 0,
            step_output: 0,
        };
        let width = dimension - 11;
        for plane in 0..4 {
            for row in 0..count {
                assert_eq!(
                    layout.model_word(row, plane, 10),
                    row * 48 + plane * 11 + 10
                );
                assert_eq!(
                    layout.model_word(row, plane, 11),
                    count * 48 + (plane * count + row) * width
                );
                assert_eq!(
                    layout.model_word(row, plane, dimension - 1),
                    count * 48 + (plane * count + row + 1) * width - 1
                );
            }
        }
        assert_eq!(
            layout.model_word(count - 1, 3, dimension - 1) as u64 * 4 + 4,
            layout.packed
        );
    }

    #[test]
    fn fixed_resident_splits_match_independent_q1_and_optimizer_reference() {
        let mut ctx = match GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) if std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none() => {
                eprintln!("GPU unavailable: {error:?}");
                return;
            }
            Err(error) => panic!("GPU unavailable: {error:?}"),
        };
        let cancel = CancelToken::new();
        let capacity = 269;
        let num_sh_buffer = 3;
        let quant = Level1StorageLayout::try_new(capacity, 255, num_sh_buffer).unwrap();
        let sh = quant.cells_per_splat;
        let d = 14 + sh;
        // Use fixed pre-migration rows at each count. Chaining CPU and Metal
        // dequantizations would feed different f32 inputs into the next pack.
        let stages = [
            (255, vec![[33, 0]]),
            (
                255,
                (255..262)
                    .zip(60..67)
                    .map(|(dst, src)| [src, dst])
                    .collect(),
            ),
            (
                262,
                (262..269)
                    .zip(255..262)
                    .map(|(dst, src)| [src, dst])
                    .collect(),
            ),
        ];
        for (stage, (count, pairs)) in stages.into_iter().enumerate() {
            let mut features = vec![0.0; capacity * sh];
            let mut first = vec![0.0; capacity * d];
            let mut second = vec![0.0; capacity * d];
            let mut ages = vec![0; capacity];
            let mut visits = vec![0; capacity];
            for row in 0..count {
                ages[row] = 7 + row as u32;
                visits[row] = 0x10001 + row as u32;
                for cell in 0..sh {
                    features[row * sh + cell] = (1 + (row + cell) % 8) as f32 / 8.0;
                }
                for cell in 0..d {
                    let epsilon = 1e-15f32;
                    let root = if (row + cell).is_multiple_of(3) {
                        epsilon
                    } else {
                        0.0
                    };
                    first[row * d + cell] = (1 + (row + cell) % 8) as f32 * (root + epsilon);
                    second[row * d + cell] = root * root;
                }
            }
            let initial = Layout::for_count(count, d).unwrap();
            let mut input = vec![0u32; initial.packed as usize / 4];
            for row in 0..count {
                input[48 * row + 3] = 1.0f32.to_bits();
                input[48 * row + 45] = ages[row];
                input[48 * row + 46] = visits[row];
                for cell in 0..sh {
                    input[initial.model_word(row, 0, 14 + cell)] =
                        features[row * sh + cell].to_bits();
                }
                for cell in 0..d {
                    input[initial.model_word(row, 2, cell)] = first[row * d + cell].to_bits();
                    input[initial.model_word(row, 3, cell)] = second[row * d + cell].to_bits();
                }
            }
            let seed = buffer(
                &mut ctx,
                "refinement-test-rows",
                initial.packed,
                BufferUsage::STORAGE_COPY,
            )
            .unwrap();
            let input_bytes: Vec<u8> = input.into_iter().flat_map(u32::to_le_bytes).collect();
            ctx.upload_buffer(&seed, 0, &input_bytes).unwrap();
            let pair_data: Vec<u8> = pairs
                .iter()
                .flat_map(|&[src, dst]| {
                    [src, dst, (-0.5f32).to_bits()]
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                })
                .collect();
            let handle = buffer(
                &mut ctx,
                "refinement-test-splits",
                pair_data.len() as u64,
                BufferUsage::STORAGE_COPY,
            )
            .unwrap();
            ctx.upload_buffer(&handle, 0, &pair_data).unwrap();
            let count = count.max(1 + pairs.last().unwrap()[1] as usize);
            let layout = Level1StorageLayout::try_new(capacity, count, num_sh_buffer).unwrap();
            for &[src, dst] in &pairs {
                let (src, dst) = (src as usize, dst as usize);
                features.copy_within(src * sh..(src + 1) * sh, dst * sh);
                first[dst * d..(dst + 1) * d].fill(0.0);
                second[dst * d..(dst + 1) * d].fill(0.0);
                ages[dst] = 0;
                visits[src] = 0;
                visits[dst] = 0;
            }
            let expected = Level1QuantStorage::from_model_and_moments(
                layout, &features, &first, &second, &cancel,
            )
            .unwrap();
            expected.hydrate_sh_values(&mut features, &cancel).unwrap();
            expected
                .hydrate_adam_moments(&mut first, &mut second, &cancel)
                .unwrap();
            let pass = ResidentSplit { handle, pairs };
            // The live seed and pair buffer must coexist with two new
            // model/codec slots, the resize/split uniforms and validation.
            let before = ctx.resource_accounting();
            let codec = DeviceLevel1Codec::try_new(layout).unwrap();
            let slots = Layout::for_count(count, d).unwrap().slot_bytes() + codec.packed_bytes();
            let limit = before.active_bytes()
                + 2 * slots
                + 4 * SCATTER_PARAMS_BYTES
                + DeviceLevel1State::candidate_scratch_bytes()
                + 32;
            let pending = ctx.pending_resource_counts();
            let denied_plan = RefinedCapacity::new(&ctx, &initial, layout, 1).unwrap();
            let denied = ResidentState::bind_refined(
                &mut ctx,
                &initial,
                &seed,
                denied_plan,
                std::slice::from_ref(&pass),
                stage as i32 + 1,
                0.0,
                limit - 1,
                &cancel,
                false,
            )
            .err()
            .expect("one byte below coexistence peak");
            assert!(is_refinement_budget_error(&denied));
            assert_eq!(ctx.pending_resource_counts(), pending);
            assert_eq!(
                ctx.resource_accounting().allocated_bytes,
                before.allocated_bytes
            );
            let admitted_plan = RefinedCapacity::new(&ctx, &initial, layout, 1).unwrap();
            let next = ResidentState::bind_refined(
                &mut ctx,
                &initial,
                &seed,
                admitted_plan,
                std::slice::from_ref(&pass),
                stage as i32 + 1,
                0.0,
                limit,
                &cancel,
                false,
            )
            .unwrap();
            let actual_packed = next.test_packed(&mut ctx);
            let expected_packed = expected.to_device_packed(&cancel).unwrap();
            assert_eq!(actual_packed.len(), expected_packed.len());
            let first_difference = actual_packed
                .iter()
                .zip(&expected_packed)
                .enumerate()
                .find(|(_, (actual, expected))| actual != expected);
            assert!(
                first_difference.is_none(),
                "Q1 bytes at stage {stage}, count {count}, first difference {first_difference:?}"
            );
            let actual_rows = next.test_rows(&mut ctx);
            for row in 0..count {
                assert_eq!(
                    get_f32(&actual_rows, 4 * (48 * row + 45)).to_bits(),
                    ages[row],
                    "age at stage {stage}, row {row}"
                );
                assert_eq!(
                    get_f32(&actual_rows, 4 * (48 * row + 46)).to_bits(),
                    visits[row],
                    "visits at stage {stage}, row {row}"
                );
                for cell in 0..d {
                    for (plane, expected) in [(2, &first), (3, &second)] {
                        let offset = 4 * next.layout.model_word(row, plane, cell);
                        let actual = get_f32(&actual_rows, offset);
                        let expected = expected[row * d + cell];
                        let tolerance = expected.abs() * 4e-6;
                        assert!(
                            (actual - expected).abs() <= tolerance,
                            "moment plane {plane} at stage {stage}, row {row}, cell {cell}: GPU {actual:e}, CPU {expected:e}"
                        );
                    }
                }
            }
            for &[src, dst] in &pass.pairs {
                let (src, dst) = (src as usize, dst as usize);
                assert!(
                    first[src * d..(src + 1) * d]
                        .iter()
                        .any(|&value| value > 0.0)
                );
                assert!(
                    second[src * d..(src + 1) * d]
                        .iter()
                        .any(|&value| value > 0.0)
                );
                assert!(
                    first[dst * d..(dst + 1) * d]
                        .iter()
                        .all(|&value| value == 0.0)
                );
                assert!(
                    second[dst * d..(dst + 1) * d]
                        .iter()
                        .all(|&value| value == 0.0)
                );
            }
        }
    }

    #[test]
    fn resident_window_truck_layout_and_cross_row_ages() {
        let count = 587_881;
        let dimension = 59;
        let layout = Layout {
            count,
            dimension,
            packed: (count * (4 * dimension + 4) * 4) as u64,
            step_input: (count * (dimension + 2) * 4) as u64,
            step_output: (count * (dimension + 5) * 4) as u64,
        };
        assert_eq!(layout.packed, 564_365_760);
        assert_eq!(layout.step_input, 143_442_964);
        assert_eq!(layout.step_output, 150_497_536);
        assert_eq!(layout.peak_bytes(true), 2_280_978_536);
        assert_eq!(layout.peak_bytes(false), 1_979_983_208);
        let capacity = 1_000_000;
        for width in [3, dimension - 14] {
            let stride = capacity * width / count;
            let last_cell = count * width - 1;
            assert!(last_cell / stride < count - 1);
            let end_of_ages =
                layout.packed / 4 + (last_cell / stride * (dimension + 2) + dimension + 1) as u64;
            assert!(end_of_ages < layout.slot_bytes() / 4);
        }
    }
}
