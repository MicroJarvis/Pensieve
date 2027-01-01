//! Bounded synthetic-128 audit only. The real #129 native operation receives
//! the committed candidate of #162. Never claim the upstream private moments
//! as our own. Stage the entire topology change off to the side.
use super::*;
use crate::full_step::{refinement::trace, synthetic};
use brush_dataset::scene::SceneBatch;
use brush_render::AlphaMode;
use brush_train::train::{BOUND_PERCENTILE, SplatTrainer, get_splat_bounds};
use pensieve_engine::refinement::{Refinement, Role};

impl FixedTrainer {
    /// One seeded replacement on the calibrated synthetic views. The weak
    /// point is part of the initial asset, never edited into a trained step.
    pub fn synthetic_replacement_boundary<'a>(
        &'a mut self,
        gpu: &'a Gpu,
        binding: Binding,
        stream: Box<dyn SampleStream<Camera>>,
        step: u32,
        parent_initial: Option<PackedGaussians>,
    ) -> Result<StepBoundary<'a>, Rejection> {
        let mut gate = self.owned_step_boundary(gpu, binding, stream, None)?;
        let model =
            adam::snapshot(&gate.source.trainer().model).map_err(|_| Rejection::Readback)?;
        let mut expected = synthetic::model().into_parts();
        expected.2[1] = -9.;
        if gate.contract.binding.lineage.is_some() != parent_initial.is_some()
            || model.opacity_logits().get(1).is_none_or(|&v| v >= -6.)
            || parent_initial.unwrap_or(model).into_parts() != expected
        {
            return Err(Rejection::Configuration);
        }
        gate.contract.path = Path::Replacement;
        gate.contract.split_step = Some(step);
        gate.contract.check()?;
        Ok(gate)
    }

    /// Separate validation entry point for the original growth-only policy.
    pub fn synthetic_split_boundary<'a>(
        &'a mut self,
        gpu: &'a Gpu,
        binding: Binding,
        stream: &'a mut dyn SampleStream<Camera>,
        step: u32,
    ) -> Result<StepBoundary<'a>, Rejection> {
        self.step_boundary(gpu, binding, stream)?.with_split(step)
    }
}

impl StepBoundary<'_> {
    pub(super) fn with_split(mut self, step: u32) -> Result<Self, Rejection> {
        let model =
            adam::snapshot(&self.source.trainer().model).map_err(|_| Rejection::Readback)?;
        if model.into_parts() != synthetic::model().into_parts() {
            return Err(Rejection::Configuration);
        }

        self.contract.split_step = Some(step);
        self.contract.check()?;

        Ok(self)
    }
}

impl StepBoundary<'_> {
    pub fn refinement(&self) -> Option<&Refinement> {
        self.event.as_ref()
    }
}

pub(super) fn advance(
    fixed: &mut FixedTrainer,
    id: TrainingSample,
    batch: &dyn HostBatch<Camera>,
    asset: u64,
    replace: bool,
    audit: Option<&mut Option<StepInput>>,
) -> Result<(StepReport, Refinement), Rejection> {
    let (camera, img_packed) =
        synthetic::unpack(id, batch).map_err(|_| Rejection::Configuration)?;
    let model = fixed.trainer.model.clone();
    // Admit the largest legal replacement before any staged trainer, step or
    // trace allocation. The reservation is narrowed after the real event is
    // known, and every failure before publication drops it without touching
    // the resident trainer.
    let reserved_points = model.num_splats() as u64 + u64::from(!replace);
    let mut densification = fixed.reserve_densification(reserved_points).map_err(|e| {
        if e == StepError::DeviceLost {
            Rejection::DeviceLost
        } else {
            Rejection::Budget
        }
    })?;
    // Upstream requires a real differentiable pass to initialize visibility,
    // screen size and its private optimizer. Only this view drives the cap.
    let mut config = synthetic::config();
    config.growth_stop_iter = 0;
    config.opac_decay = 0.;
    config.split_at_screen_size = if replace { 0. } else { 0.1 };
    config.max_splats = model.num_splats() + u32::from(!replace);
    let device = model.device();
    device.seed(synthetic::SEED);
    let bounds = block_on(get_splat_bounds(model.clone(), BOUND_PERCENTILE));
    let mut native = SplatTrainer::new_seeded(&config, &device, bounds, synthetic::SEED);
    let (_, stats) = block_on(native.step(
        SceneBatch {
            camera: camera.raw,
            img_packed,
            has_alpha: true,
            alpha_mode: AlphaMode::Masked,
        },
        model,
    ));
    let loss: f32 = stats
        .loss
        .try_into_scalar()
        .map_err(|_| Rejection::Readback)?;
    if stats.num_visible == 0 || !loss.is_finite() {
        return Err(Rejection::Refinement);
    }

    let viewer = BrushViewer::from_device(fixed.trainer.device.clone());
    let mut staged = viewer
        .restore_fixed(
            fixed.checkpoint().map_err(|_| Rejection::Readback)?,
            fixed.schedule,
        )
        .map_err(|_| Rejection::Readback)?;
    let report = staged
        .advance(id, batch, audit)
        .map_err(|_| Rejection::Readback)?;
    let mut state = staged.checkpoint().map_err(|_| Rejection::Readback)?;
    let points = AssetPoints::trained(AssetId(asset), state.model, report.step)
        .map_err(|_| Rejection::Identity)?;
    let mut updated = staged.trainer.model;
    updated.transforms = updated.transforms.map(|v| v.inner());
    updated.sh_coeffs = updated.sh_coeffs.map(|v| v.inner());
    updated.raw_opacities = updated.raw_opacities.map(|v| v.inner());
    let order: &[usize] = if replace {
        &[3, 2, 0, 1]
    } else {
        &[4, 0, 1, 2, 3]
    };
    let observed =
        trace(native, updated, points, report.step, order).map_err(|_| Rejection::Refinement)?;
    let event = observed.event();
    if event.splits.len() != 1
        || event.deleted.len() != usize::from(replace)
        || event.deleted.first().is_some_and(|d| d.source.id != 2)
    {
        return Err(Rejection::Refinement);
    }

    // Same reset as brush-train::refine_splats. Keep survivor lanes by
    // actual source row, including SH's reduced second moment.
    let adam = state.adam.as_mut().ok_or(Rejection::OutOfSync)?;
    for p in adam.first.iter_mut().chain(&mut adam.second) {
        let width = p.values.len() / p.shape[0];
        let mut values = vec![0.; width * event.rows.len()];
        for row in &event.rows {
            if row.role == Role::Survivor {
                let src = row.source.row * width;
                let dst = row.target.row * width;
                values[dst..dst + width].copy_from_slice(&p.values[src..src + width]);
            }
        }
        p.shape[0] = event.rows.len();
        p.values = values;
    }
    for p in &mut state.statistics {
        p.shape[0] = event.rows.len();
        p.values = vec![0.; event.rows.len()];
    }
    state.model = observed.after().parameters.clone();
    let degree = state.model.sh_count().isqrt().saturating_sub(1) as u32;
    let bytes = GaussianLayout::estimate(event.rows.len() as u64, degree)
        .ok_or(Rejection::Upload)?
        .total;
    let exact = densification
        .try_split_off(bytes)
        .map_err(|_| Rejection::Budget)?;
    drop(densification);
    let mut replacement = viewer
        .restore_fixed(state, fixed.schedule)
        .map_err(|_| Rejection::Readback)?;
    replacement.trainer.bounds = fixed.trainer.bounds;
    let densification = exact.commit_checked().map_err(|error| {
        if error.is_device_lost() {
            Rejection::DeviceLost
        } else {
            Rejection::Budget
        }
    })?;
    *fixed = replacement;
    drop(densification);
    Ok((report, observed))
}
