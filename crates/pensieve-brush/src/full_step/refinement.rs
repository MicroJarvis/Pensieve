//! One terminal refinement of the admitted synthetic-128 model. No training,
//! rendering or checkpointing occurs while provenance tags are attached.
use super::*;
use brush_dataset::scene::SceneBatch;
use brush_render::AlphaMode;
use brush_train::train::SplatTrainer;
use pensieve_engine::refinement::{Error, Model, Operation, Refinement, Version};

#[derive(Debug)]
pub enum RefineError {
    Step(StepError),
    Scene(pensieve_scene::PointError),
    Trace,
    Event(Error),
}

impl From<StepError> for RefineError {
    fn from(value: StepError) -> Self {
        Self::Step(value)
    }
}

impl From<pensieve_scene::PointError> for RefineError {
    fn from(value: pensieve_scene::PointError) -> Self {
        Self::Scene(value)
    }
}

// Append five temporary SH coefficients to SH1. The pinned refine path checks SH
// finiteness, gathers survivors, then copies each selected parent's entire
// coefficient row to its child. It never evaluates the basis. Small positive
// integers are exact in FP32. Real coefficients (including DC) are never replaced.
fn tag(model: &mut Splats) -> Result<(), RefineError> {
    let [n, k, _] = model.sh_coeffs.val().dims();
    if k != 4 || n > 1 << 24 {
        return Err(RefineError::Trace);
    }
    let labels = (1..=n).flat_map(|i| [i as f32; 15]).collect::<Vec<_>>();
    let tags = Tensor::<3>::from_data(TensorData::new(labels, [n, 5, 3]), &model.device());
    model.sh_coeffs = model
        .sh_coeffs
        .clone()
        .map(|sh| Tensor::cat(vec![sh, tags], 1));
    Ok(())
}

fn untag(model: Splats, limit: usize) -> Result<(Splats, Vec<usize>), RefineError> {
    let data = checked(&model.sh_coeffs.val(), StepError::NonFiniteParameter)?;
    let mut sources = Vec::new();
    for row in data.as_chunks::<27>().0 {
        let id = row[12] as usize;
        if id == 0 || id > limit || row[12..].iter().any(|&x| x != id as f32) {
            return Err(RefineError::Trace);
        }
        sources.push(id - 1);
    }
    if sources.len() != model.num_splats() as usize {
        return Err(RefineError::Trace);
    }
    Ok((model.with_sh_degree(1), sources))
}

fn permute(mut model: Splats, order: &[usize]) -> Result<Splats, RefineError> {
    let mut seen = vec![false; model.num_splats() as usize];
    if order.len() != seen.len()
        || order
            .iter()
            .any(|&i| i >= seen.len() || std::mem::replace(&mut seen[i], true))
    {
        return Err(RefineError::Trace);
    }
    let indices = Tensor::<1, Int>::from_data(
        TensorData::new(
            order.iter().map(|&i| i as i32).collect::<Vec<_>>(),
            [order.len()],
        ),
        &model.device(),
    );
    model.transforms = model.transforms.map(|x| x.select(0, indices.clone()));
    model.sh_coeffs = model.sh_coeffs.map(|x| x.select(0, indices.clone()));
    model.raw_opacities = model.raw_opacities.map(|x| x.select(0, indices));
    Ok(model)
}

fn observed(points: &AssetPoints, model: &Splats) -> Result<Model, RefineError> {
    let version = points.version();
    let ids = (0..points.parameters().len())
        .map(|i| points.point_at(version, i).map(|p| p.id.0))
        .collect::<Result<_, _>>()?;
    let observed = Model {
        version: Version {
            asset: version.asset.0,
            topology: version.topology,
            data: version.data,
        },
        ids,
        last_issued: points.last_issued(),
        parameters: snapshot(model)?,
    };
    observed
        .verify_parameters(points.parameters())
        .map_err(RefineError::Event)?;
    Ok(observed)
}

impl SyntheticDevice<'_> {
    fn prepare_refine(
        &self,
        asset: AssetId,
        sample: TrainingSample,
        batch: &dyn HostBatch<Camera>,
    ) -> Result<(SplatTrainer, Splats, AssetPoints), RefineError> {
        let (camera, pixels) = synthetic::unpack(sample, batch)?;
        let input = SceneBatch {
            camera: camera.raw,
            img_packed: pixels,
            has_alpha: true,
            alpha_mode: AlphaMode::Masked,
        };
        let Trainer {
            model,
            mut points,
            mut config,
            ..
        } = self.start(asset, Initial::Model, MaskPolicy::Apply)?;
        // Only the native replacement sampler may split. Its visibility
        // and optimizer state must come from an actual differentiable step.
        config.growth_stop_iter = 0;
        config.split_at_screen_size = 0.;
        config.opac_decay = 0.;
        let bounds = block_on(get_splat_bounds(model.clone(), BOUND_PERCENTILE));
        let mut trainer =
            SplatTrainer::new_seeded(&config, &model.device(), bounds, synthetic::SEED);
        let (mut model, stats) = block_on(trainer.step(input, model));
        let loss: f32 = stats
            .loss
            .try_into_scalar()
            .map_err(|_| StepError::Readback)?;
        if !loss.is_finite() || stats.num_visible == 0 {
            return Err(StepError::InvalidLoss.into());
        }
        // Force B below Brush's 1/255 opacity threshold, bias the seeded
        // replacement draw toward C. The tags determine the actual choice.
        model.raw_opacities = model
            .raw_opacities
            .map(|v| Tensor::<1>::from_floats([-5.4, -9., 2., -5.4], &v.device()));
        points.replace_parameters(points.version(), snapshot(&model)?)?;
        Ok((trainer, model, points))
    }

    /// One bounded, local refinement. The caller provides a fresh namespace
    /// and the same approved batch as for the ordinary synthetic step. The
    /// trainer is consumed here, so private optimizer state cannot be resumed
    /// after the final device permutation.
    pub fn refine(
        &self,
        asset: AssetId,
        sample: TrainingSample,
        batch: &dyn HostBatch<Camera>,
        order: &[usize],
    ) -> Result<Refinement, RefineError> {
        let (trainer, model, points) = self.prepare_refine(asset, sample, batch)?;
        trace(trainer, model, points, 1, order)
    }
}

pub(crate) fn trace(
    mut trainer: SplatTrainer,
    mut model: Splats,
    mut points: AssetPoints,
    step: u32,
    order: &[usize],
) -> Result<Refinement, RefineError> {
    let before = observed(&points, &model)?;
    tag(&mut model)?;
    let (model, stats) = block_on(trainer.refine(step, model));
    let (mut model, sources) = untag(model, before.ids.len())?;
    let kept_count = before
        .ids
        .len()
        .checked_sub(stats.num_pruned as usize)
        .ok_or(RefineError::Trace)?;
    if sources.len() != stats.total_splats as usize
        || sources.len() != kept_count + stats.num_added as usize
    {
        return Err(RefineError::Trace);
    }
    let (kept, parents) = sources.split_at(kept_count);
    let intermediate = snapshot(&model)?;
    // Stage identity changes on this private asset. No intermediate
    // version is published, and no ID is inferred from parameter values.
    points.compact(points.version(), kept)?;
    let range = |rows: std::ops::Range<usize>| {
        intermediate
            .gather(&rows.collect::<Vec<_>>())
            .map_err(|_| StepError::InvalidModel)
    };
    points.replace_parameters(points.version(), range(0..kept_count)?)?;
    points.append(points.version(), &range(kept_count..sources.len())?)?;

    // Mark the *slots* again. Parent and child now have distinct tags,
    // even if their final positions or coefficients happen to coincide.
    tag(&mut model)?;
    let (model, actual) = untag(permute(model, order)?, sources.len())?;
    if actual != order {
        return Err(RefineError::Trace);
    }
    points.permute(points.version(), order)?;
    let after = observed(&points, &model)?;
    Refinement::capture(
        before,
        Operation {
            kept,
            parents,
            parameters: &intermediate,
            order: &actual,
        },
        after,
    )
    .map_err(RefineError::Event)
}

#[cfg(test)]
mod tests;
