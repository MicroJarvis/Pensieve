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
    /// Separate validation entry point. In particular a RunStore lease
    /// cannot enable a topology change on a fixed-topology branch.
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
    audit: Option<&mut Option<StepInput>>,
) -> Result<(StepReport, Refinement), Rejection> {
    let (camera, img_packed) =
        synthetic::unpack(id, batch).map_err(|_| Rejection::Configuration)?;
    let model = fixed.trainer.model.clone();
    // Upstream requires a real differentiable pass to initialize visibility,
    // screen size and its private optimizer. Only this view drives the cap.
    let mut config = synthetic::config();
    config.growth_stop_iter = 0;
    config.opac_decay = 0.;
    config.split_at_screen_size = 0.1;
    config.max_splats = model.num_splats() + 1;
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
    let observed = trace(native, updated, points, report.step, &[4, 0, 1, 2, 3])
        .map_err(|_| Rejection::Refinement)?;
    let event = observed.event();
    if event.splits.len() != 1 || !event.deleted.is_empty() {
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
    let mut replacement = viewer
        .restore_fixed(state, fixed.schedule)
        .map_err(|_| Rejection::Readback)?;
    replacement.trainer.bounds = fixed.trainer.bounds;
    *fixed = replacement;
    Ok((report, observed))
}
