use crate::gpu_pixel_adjoint::DeferredPixelLoss;
use crate::native_owner_refinement::{HardSizeClip, accumulate_frame, refine_candidate};
use crate::native_update::{WGSL, error, get_f32, zeroed};
use crate::{
    DeviceLevel1Codec, DeviceLevel1State, Level1QuantStorage, Level1StorageBounds,
    Level1StorageLayout, NativeFp32Optimizer, NativeFp32StepLifecycle, NativeFp32UpdateConfig,
    NativeRefinementReport, NativeRefinementScoreState, NativeTrainingSchedule, NativeUpdateBounds,
    NativeUpdateBudget, ReferenceSplatModel,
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
const REFINEMENT_ROW_BYTES: u64 = 12;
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

fn refinement_budget_error(message: impl Into<String>) -> DomainError {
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
    pub schedule: NativeTrainingSchedule,
    pub steps_per_epoch: usize,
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
        let count = layout.count();
        let dimension = 14 + layout.basis().row_floats();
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
}

impl ResidentState {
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
        2 * self.layout.slot_bytes()
            + self
                .level1
                .as_ref()
                .map_or(0, DeviceLevel1State::retained_gpu_bytes)
    }

    pub(crate) fn supports_deferred_raster_validation(&self) -> bool {
        self.compact_publication
    }

    pub(crate) fn materialization_host_bytes(&self, model: &ReferenceSplatModel) -> u64 {
        self.layout.packed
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
        accounting.current_bytes.saturating_add(additional)
            <= max_gpu_bytes.min(accounting.budget_limit.unwrap_or(u64::MAX))
    }

    pub(crate) fn check_boundary(
        state: Option<&Self>,
        ctx: &mut GpuContext,
    ) -> Result<DeviceHandle, DomainError> {
        ctx.poll_host_lost();
        let device = ctx.device_handle()?;
        if state.is_some_and(|state| state.device != device) {
            return Err(DomainError::try_new(
                ErrorCode::DeviceLost,
                "resident window is bound to another device generation",
            )
            .expect("message"));
        }
        let pending = ctx.pending_resource_counts();
        if pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0
            || ctx.resource_accounting().current_bytes != state.map_or(0, Self::retained_gpu_bytes)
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
        model: &mut ReferenceSplatModel,
        lifecycle: &mut NativeFp32StepLifecycle,
        grad: &mut NativeModelGradients,
        colors: Option<&[EncodedViewColorChunk]>,
        projection: Option<&EncodedProjectionGradients>,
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
            &mut crate::NativeDefaultAppearance,
        )>,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let timing = ctx.stage_timing_active();
        let prepare_started = timing.then(Instant::now);
        let hard_clip = quant.and_then(|(_, clip, _)| clip);
        let noise_amplitude = quant.map_or(0.0, |(_, _, noise)| noise);
        let quant = quant.map(|(layout, _, _)| layout);
        cancel.check()?;
        let device = if colors.is_some() {
            ctx.poll_host_lost();
            ctx.device_handle()?
        } else {
            Self::check_boundary(state.as_ref(), ctx)?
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
        let refinement_bytes = if !cold && refinement.is_some() {
            layout.count as u64 * REFINEMENT_ROW_BYTES
        } else {
            0
        };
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
        let pose = projection
            .map(|projection| projection.binding(ctx, layout.count, optimizer.model_identity()))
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
        let radius_offset =
            loss_offset + deferred_loss.as_ref().map_or(0, |(loss, _)| loss.bytes());
        let refinement_radius_input = device_radii.filter(|_| refinement.is_some());
        let refinement_radius_bytes = refinement_radius_input.map_or(0, |(_, bytes)| bytes);
        let appearance_offset = radius_offset + refinement_radius_bytes;
        let codec_offset = appearance_offset
            + pending_appearance
                .as_ref()
                .map_or(0, |(pending, _)| pending.bytes());
        let combined = pending_appearance.is_some();
        let refinement_offset = codec_offset
            + crate::gpu_level1_codec::EncodedLevel1Candidate::STATUS_BYTES * u64::from(combined);
        let score_offset = refinement_offset + refinement_bytes * u64::from(combined);
        let (score_bytes, score_host_bytes) = refinement
            .as_ref()
            .and_then(|refinement| refinement.encoded_raster.as_ref())
            .map_or((0, 0), |score| (score.bytes(), score.decode_host_bytes()));
        let status_bytes = score_offset + score_bytes;
        let device_ages = compact_publication && direct_gradients.is_some();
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
            if quant != Some(refinement.quant.layout())
                || (!cold && !compact_publication)
                || (refinement.schedule.refinement.grows && noise_amplitude > 0.0)
            {
                return Err(error(
                    "resident refinement requires level-1 publication and compatible noise",
                ));
            }
            let grows = refinement.schedule.refinement.grows;
            let scratch = (model.layout().capacity() as u64) * if grows { 128 } else { 64 } + 128;
            if grows {
                let old_quant = refinement.quant.layout();
                let old_packed = Level1StorageBounds::for_layout(old_quant)?.retained_bytes;
                let growth_count = ((refinement.config.growth_factor * layout.count as f32)
                    as usize)
                    .min(model.layout().capacity())
                    .min(refinement.schedule.growth_cap as usize)
                    .max(layout.count);
                let refined_bounds =
                    Level1StorageBounds::for_layout(Level1StorageLayout::try_new(
                        old_quant.capacity,
                        growth_count,
                        old_quant.num_sh_buffer,
                    )?)?;
                let seed_rows = growth_count as u64 * (4 * layout.dimension + 4) as u64 * 4;
                let decode_peak = layout.packed + 2 * old_packed;
                let encode_peak = old_packed + refined_bounds.post_update_candidate_peak_bytes()?;
                let seed_peak = seed_rows + 2 * refined_bounds.retained_bytes;
                scratch
                    + model
                        .layout()
                        .storage_payload_bytes()
                        .max(model.retained_host_bytes())
                    + lifecycle.retained_host_bytes()?
                    + if model.has_host_rows() {
                        0
                    } else {
                        NativeUpdateBounds::for_layout(model.layout())?.retained_state_bytes
                            - optimizer.retained_host_bytes()
                    }
                    + decode_peak.max(encode_peak).max(seed_peak)
            } else {
                scratch
            }
        } else {
            0
        };
        let host_peak = host_payload
            .max(if combined { codec_offset } else { status_bytes })
            .max(layout.output_bytes(cold) * u64::from(cold))
            + age_bytes
            + refinement_scratch
            + refinement_bytes
            + refinement_radius_bytes
            + score_bytes
            + score_host_bytes
            + (codec_offset - appearance_offset)
            + 2 * WGSL.len() as u64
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
        if let Some(start) = prepare_started {
            ctx.record_host_stage_timing("adam_prepare", start);
        }
        let mut rebound = None;
        let result = (|| {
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
                    level1: quant
                        .map(|layout| {
                            DeviceLevel1State::new(ctx, DeviceLevel1Codec::try_new(layout)?)
                        })
                        .transpose()?,
                })
            };
            let layout = &resident.layout;
            let current = &resident.slots[resident.current];
            let next_slot = 1 - resident.current;
            let candidate = &resident.slots[next_slot];
            let output_bytes = layout.output_bytes(cold) + refinement_bytes;
            let params = buffer(
                ctx,
                "resident-window-params",
                128,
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
                refinement_bytes != 0,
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
                    buffer(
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
                    .then(|| pipeline(ctx, "native_update_device_color"))
                    .transpose()?;
                let update = pipeline(
                    ctx,
                    if split_color {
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
                        buffer(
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
                    for entry in color.iter().chain(std::iter::once(&update)) {
                        ctx.dispatch_native_update_device_gradients(
                            entry,
                            &chunk_params,
                            (current, layout.slot_bytes()),
                            (candidate, layout.packed + output_bytes),
                            [radii, pose, (chunk.output(), chunk.output_bytes())],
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
                    state.encode_candidate(ctx, candidate, hard_clip, noise_amplitude, cancel)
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
                        && accounting.current_bytes.saturating_add(2 * status_bytes)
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
                    buffer(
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
                if let Some((radii_buffer, bytes)) = refinement_radius_input {
                    ctx.copy_buffer(radii_buffer, 0, status, radius_offset, bytes)?;
                }
                if let Some((pending, _)) = &pending_appearance {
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
                if combined && refinement_bytes > 0 {
                    ctx.copy_buffer(
                        candidate,
                        layout.packed + layout.output_bytes(false),
                        status,
                        refinement_offset,
                        refinement_bytes,
                    )?;
                }
                if let Some(score) = refinement
                    .as_ref()
                    .and_then(|refinement| refinement.encoded_raster.as_ref())
                {
                    score.append(ctx, status, score_offset)?;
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
            if !combined && refinement_bytes > 0 {
                let accounting = ctx.resource_accounting();
                if accounting.current_bytes + refinement_bytes
                    > budget
                        .max_gpu_bytes
                        .min(accounting.budget_limit.unwrap_or(u64::MAX))
                {
                    return Err(refinement_budget_error(
                        "resident refinement metadata exceeds device budget",
                    ));
                }
            }
            let refinement_ticket = (!combined && refinement_bytes > 0)
                .then(|| {
                    ctx.readback_buffer(
                        candidate,
                        layout.packed + layout.output_bytes(false),
                        refinement_bytes,
                    )
                })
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
                if let Some((pending, appearance)) = pending_appearance {
                    pending.prepare(
                        bytes
                            .get(appearance_offset as usize..codec_offset as usize)
                            .ok_or_else(|| error("missing appearance publication"))?,
                        appearance,
                        cancel,
                    )?;
                }
                if let Some((loss, value)) = deferred_loss {
                    *value = loss.validate(
                        bytes
                            .get(loss_offset as usize..radius_offset as usize)
                            .ok_or_else(|| error("missing deferred pixel loss"))?,
                        cancel,
                    )?;
                }
                if let Some(validation) = raster_validation {
                    validation.validate(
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
                            .get(codec_offset as usize..refinement_offset as usize)
                            .ok_or_else(|| error("missing level-1 publication"))?,
                        cancel,
                    )?,
                )
            } else {
                level1_candidate
            };
            let pending_score = if let Some(refinement) = refinement {
                let decoded_score = refinement
                    .encoded_raster
                    .map(|score| {
                        let data = bytes
                            .get(score_offset as usize..status_bytes as usize)
                            .ok_or_else(|| error("missing refinement score publication"))?;
                        score.decode(data, cancel)
                    })
                    .transpose()?;
                let raster = decoded_score.as_ref().or(refinement.raster);
                let device_radius_values = if refinement_radius_bytes > 0 {
                    let data = bytes
                        .get(radius_offset as usize..appearance_offset as usize)
                        .ok_or_else(|| error("missing resident refinement radii"))?;
                    let mut values = crate::native_owner_refinement::reserve_rows(layout.count)?;
                    for (index, word) in data.as_chunks::<4>().0.iter().enumerate() {
                        if index.is_multiple_of(256) {
                            cancel.check()?;
                        }
                        let bits = u32::from_le_bytes(*word);
                        let radius = if bits == u32::MAX {
                            0.0
                        } else {
                            f32::from_bits(bits)
                        };
                        if !radius.is_finite() || radius < 0.0 {
                            return Err(error("invalid resident refinement radius"));
                        }
                        values.push(radius);
                    }
                    Some(values)
                } else {
                    None
                };
                let radii = device_radius_values.as_deref().unwrap_or(radii);
                let mapped_refinement = refinement_ticket
                    .as_ref()
                    .map(|ticket| ctx.map_readback(ticket))
                    .transpose()?;
                let warm_metadata = if combined {
                    Some(
                        bytes
                            .get(refinement_offset as usize..score_offset as usize)
                            .ok_or_else(|| error("missing refinement publication"))?,
                    )
                } else {
                    mapped_refinement.as_deref()
                };
                let metadata = |row: usize| {
                    if let Some(bytes) = &warm_metadata {
                        let base = row * REFINEMENT_ROW_BYTES as usize;
                        (
                            get_f32(bytes, base),
                            get_f32(bytes, base + 4),
                            get_f32(bytes, base + 8).to_bits(),
                        )
                    } else {
                        let base = row * (layout.dimension + 5) * 4;
                        (
                            model.tensors().opacities_logit[row],
                            get_f32(&bytes, base + 40),
                            get_f32(&bytes, base + 4 * (layout.dimension + 2)).to_bits(),
                        )
                    }
                };
                let expected_bytes = if warm_metadata.is_some() {
                    refinement_bytes
                } else {
                    layout.output_bytes(true)
                };
                if warm_metadata.unwrap_or(&bytes).len() as u64 != expected_bytes {
                    return Err(error("resident refinement metadata length mismatch"));
                }
                let mut score = refinement
                    .score
                    .as_ref()
                    .map(|state| state.stage(cancel))
                    .transpose()?;
                if refinement.schedule.refinement.grows {
                    let mut staged_model = model.stage_refinement(cancel)?;
                    let mut staged_lifecycle = lifecycle.stage_refinement(cancel)?;
                    staged_lifecycle.optimizer_mut().commit_resident_identity(
                        NativeModelIdentity::for_device_step(device, candidate, next as u64),
                        &ages,
                    );
                    let packed = level1_candidate
                        .as_ref()
                        .expect("validated level-1 candidate")
                        .packed();
                    let mut quant = Self::read_rows(
                        ctx,
                        layout,
                        candidate,
                        Some((packed, refinement.quant.layout())),
                        &mut staged_model,
                        &mut staged_lifecycle,
                        budget.max_gpu_bytes,
                        cancel,
                    )?
                    .expect("level-1 candidate was provided");
                    let report = refine_candidate(
                        &mut staged_model,
                        &mut staged_lifecycle,
                        &mut score,
                        refinement.config,
                        refinement.schedule,
                        None,
                        refinement.steps_per_epoch,
                        |row| metadata(row).0,
                        radii,
                        raster,
                        (model.layout().capacity() as u64) * 128 + 128,
                        cancel,
                    )?;
                    if report.added > 0 || report.relocated > 0 {
                        quant = Level1QuantStorage::from_model_and_moments(
                            Level1StorageLayout::for_model_layout(staged_model.layout())?,
                            staged_model.tensors().features_sh,
                            staged_lifecycle.optimizer().first(),
                            staged_lifecycle.optimizer().second(),
                            cancel,
                        )?;
                        quant.hydrate_sh_values(staged_model.features_sh_mut(), cancel)?;
                        staged_lifecycle.rebind_optimizer_identity(&staged_model, cancel)?;
                        rebound = Some(Self::bind_refined(
                            ctx,
                            &staged_model,
                            &staged_lifecycle,
                            &quant,
                            radii,
                            layout.count,
                            budget.max_gpu_bytes,
                            cancel,
                            #[cfg(test)]
                            refinement.fail_rebind,
                        )?);
                    }
                    #[cfg(test)]
                    if refinement.cancel_growth {
                        cancel.request(spirula_core::CancelReason::User);
                    }
                    cancel.check()?;
                    if let Some(next_state) = &rebound {
                        staged_lifecycle
                            .optimizer_mut()
                            .bind_resident_identity(next_state.model_identity);
                        staged_lifecycle.publish_resident_step(next);
                        *model = staged_model;
                        *lifecycle = staged_lifecycle;
                        *refinement.quant = quant;
                        *refinement.score = score;
                        *refinement.report = report;
                        return Ok(());
                    }
                    *refinement.report = report;
                    Some((refinement.score, score))
                } else {
                    accumulate_frame(
                        &mut score,
                        refinement.config,
                        refinement.schedule.step.logical_step,
                        refinement.steps_per_epoch,
                        radii,
                        raster,
                        layout.count,
                        metadata,
                        cancel,
                    )?;
                    Some((refinement.score, score))
                }
            } else {
                None
            };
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
            if let Some((current_score, score)) = pending_score {
                *current_score = score;
            }
            if let Some(candidate) = level1_candidate {
                candidate.publish();
            }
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
        model: &ReferenceSplatModel,
        lifecycle: &NativeFp32StepLifecycle,
        quant: &Level1QuantStorage,
        radii: &[f32],
        previous_count: usize,
        max_gpu_bytes: u64,
        cancel: &CancelToken,
        #[cfg(test)] fail_rebind: bool,
    ) -> Result<Self, DomainError> {
        let device = ctx.device_handle()?;
        if !Self::fits_device_level1(ctx, model, quant.layout(), max_gpu_bytes, false) {
            return Err(refinement_budget_error(
                "resident refined layout exceeds device budget or limits",
            ));
        }
        let layout = Layout::for_model(model)?;
        let codec = DeviceLevel1Codec::try_new(quant.layout())?;
        let accounting = ctx.resource_accounting();
        let gpu_limit = max_gpu_bytes.min(accounting.budget_limit.unwrap_or(u64::MAX));
        let retained = 2 * (layout.slot_bytes() + codec.packed_bytes());
        let scratch =
            layout.packed + codec.packed_bytes() + DeviceLevel1State::candidate_scratch_bytes();
        if accounting.current_bytes + retained + scratch > gpu_limit {
            return Err(refinement_budget_error(
                "resident refined slots exceed device budget or limits",
            ));
        }
        let optimizer = lifecycle.optimizer();
        let mut rows = crate::native_owner_refinement::zero_rows(layout.packed as usize, 0_u8)?;
        let tensors = model.tensors();
        let sh_width = layout.dimension - 14;
        let indexed_radii = radii[..previous_count]
            .iter()
            .copied()
            .chain(std::iter::repeat(0.0));
        for (row, radius) in indexed_radii.take(layout.count).enumerate() {
            if row.is_multiple_of(256) {
                cancel.check()?;
            }
            for (column, value) in tensors.means[row]
                .iter()
                .chain(&tensors.quats_wxyz[row])
                .chain(tensors.scales_log[row].iter())
                .chain(std::iter::once(&tensors.opacities_logit[row]))
                .chain(&tensors.features_dc[row])
                .chain(&tensors.features_sh[row * sh_width..(row + 1) * sh_width])
                .enumerate()
            {
                let start = 4 * layout.model_word(row, 0, column);
                rows[start..start + 4].copy_from_slice(&value.to_le_bytes());
            }
            let metadata = 4 * (48 * row + 44);
            for (column, bits) in [
                radius.to_bits(),
                optimizer.steps()[row] as u32,
                optimizer.visits()[row],
                optimizer.scores()[row].to_bits(),
            ]
            .into_iter()
            .enumerate()
            {
                let start = metadata + 4 * column;
                rows[start..start + 4].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let packed = quant.to_device_packed(cancel)?;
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
        let identity = NativeModelIdentity::for_device_step(
            device,
            &slots[0],
            lifecycle.next_logical_step()? as u64,
        );
        ctx.upload_buffer(&slots[0], 0, &rows)?;
        let pending = level1.seed_refined(
            ctx,
            &slots[0],
            &packed,
            #[cfg(test)]
            fail_rebind,
        )?;
        DeviceModelRows::adam_slot_split_color(
            &slots[0],
            layout.count,
            model.layout().basis(),
            identity,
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

    pub(crate) fn materialize(
        &self,
        ctx: &mut GpuContext,
        model: &mut ReferenceSplatModel,
        lifecycle: &mut NativeFp32StepLifecycle,
        quant: Option<&mut Level1QuantStorage>,
        budget: NativeUpdateBudget,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        Self::check_boundary(Some(self), ctx)?;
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
        Ok(())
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
        if accounting.current_bytes + layout.packed + quant_bytes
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
    refinement_metadata: bool,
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
        | u32::from(metadata_words == 0) << 14
        | u32::from(refinement_metadata) << 15;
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
        source: WGSL.to_owned(),
        entry_point: entry.to_owned(),
        spec: SpecConstants::empty(),
        bind_layout_version: 1,
        label: ResourceLabel::parse("spirula:train:pipeline:resident-window").expect("label"),
    })
}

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
