//! Upload into a private trainer. The caller supplies a separately staged
//! stream at the *consumer* position. Neither live object is advanced here.
use super::*;
use pensieve_engine::checkpoint::{Field, OptimizerProgress};
use pensieve_engine::refinement::{Model, Operation, Refinement, Version};

/// Historical parameters immediately before and after the native operation.
/// These are tiny (4 or 5 rows) and preserve the reversible event even
/// when the current model has since received additional updates.
pub struct SplitHistory {
    pub before: PackedGaussians,
    pub after: PackedGaussians,
}

fn history(m: &Manifest, h: Option<SplitHistory>) -> Result<Option<Refinement>, Rejection> {
    let Some(parent) = m.split_parent else {
        return if h.is_none() {
            Ok(None)
        } else {
            Err(Rejection::Refinement)
        };
    };
    let c = &m.contract;
    let step = u64::from(c.split_step.ok_or(Rejection::Refinement)?);
    let h = h.ok_or(Rejection::Refinement)?;
    let replace = c.path == Path::Replacement;
    for (model, n) in [(&h.before, 4), (&h.after, c.rows_at(m.step) as usize)] {
        if model.len() != n
            || model.sh_count() != 4
            || model
                .transforms()
                .iter()
                .chain(model.sh())
                .chain(model.opacity_logits())
                .any(|x| !x.is_finite())
        {
            return Err(Rejection::Refinement);
        }
    }
    // Both policies place the child first. Find the parent by ID. Both writes
    // share the new scale and opacity. The retained rotation is raw.
    let retained = h
        .after
        .point(
            m.ids
                .iter()
                .position(|&id| id == parent)
                .ok_or(Rejection::Identity)?,
        )
        .ok_or(Rejection::Refinement)?;
    let original = h
        .before
        .point(parent as usize - 1)
        .ok_or(Rejection::Refinement)?;
    let child = h.after.point(0).ok_or(Rejection::Refinement)?;
    if child.log_scale.map(f32::to_bits) != retained.log_scale.map(f32::to_bits)
        || original.rotation_wxyz.map(f32::to_bits) != retained.rotation_wxyz.map(f32::to_bits)
        || child.opacity_logit.to_bits() != retained.opacity_logit.to_bits()
    {
        return Err(Rejection::Refinement);
    }
    let version = |topology, data| Version {
        asset: c.binding.asset,
        topology,
        data,
    };
    let (kept, order): (&[usize], &[usize]) = if replace {
        (&[0, 2, 3], &[3, 2, 0, 1])
    } else {
        (&[0, 1, 2, 3], &[4, 0, 1, 2, 3])
    };
    let mut inverse = vec![0; order.len()];
    for (row, &slot) in order.iter().enumerate() {
        inverse[slot] = row;
    }
    let intermediate = h
        .after
        .gather(&inverse)
        .map_err(|_| Rejection::Refinement)?;
    Refinement::capture(
        Model {
            version: version(0, step),
            ids: (1..=4).collect(),
            last_issued: 4,
            parameters: h.before,
        },
        Operation {
            kept,
            parents: &[parent as usize - 1],
            parameters: &intermediate,
            order,
        },
        Model {
            version: version(m.topology, step + 3 + u64::from(replace)),
            ids: m.ids.clone(),
            last_issued: m.last_issued,
            parameters: h.after,
        },
    )
    .map(Some)
    .map_err(|_| Rejection::Refinement)
}

// Compare actual device storage one tensor at a time. as_slice rejects
// dtype conversion. IEEE comparisons alone would miss a lost sign of zero.
fn verify<const D: usize>(
    field: Field,
    tensor: Tensor<D>,
    shape: &[usize],
    expected: &[f32],
) -> Result<(), Rejection> {
    if tensor.dims() != shape {
        return Err(Rejection::Dimensions);
    }
    let data = block_on(tensor.into_data_async()).map_err(|_| Rejection::Readback)?;
    let values = data.as_slice::<f32>().map_err(|_| Rejection::Dtype)?;
    if !values
        .iter()
        .map(|v| v.to_bits())
        .eq(expected.iter().map(|v| v.to_bits()))
    {
        return Err(Rejection::UploadMismatch(field));
    }
    Ok(())
}

fn verify_moments<const D: usize>(
    group: &Option<Moments<D>>,
    fields: [Field; 2],
    adam: &AdamState,
    index: usize,
) -> Result<(), Rejection> {
    let group = group.as_ref().ok_or(Rejection::OutOfSync)?;
    let first = &adam.first[index];
    let second = &adam.second[index];
    verify(fields[0], group.first.clone(), &first.shape, &first.values)?;
    verify(
        fields[1],
        group.second.clone(),
        &second.shape,
        &second.values,
    )
}

impl StepBoundary<'_> {
    // Only called on an unpublished trainer. The same Adam upload and
    // barrier apply to Photo and to both fixed paths, before/after a split.
    fn install_optimizer(
        &mut self,
        state: &Snapshot,
        progress: OptimizerProgress,
    ) -> Result<(), Rejection> {
        use Field::*;
        let t = match &mut self.source {
            Source::Fixed(f, _) => &mut f.trainer,
            Source::Photo(p, _) => *p,
        };
        t.step = progress.step;
        t.adam = Adam::upload(&state.adam, progress.updates, t);
        self.flush()?;

        let t = self.source.trainer();
        let p = &state.model;
        let n = p.len();
        verify(
            Transform,
            t.model.transforms.val(),
            &[n, 10],
            p.transforms(),
        )?;
        verify(Sh, t.model.sh_coeffs.val(), &[n, p.sh_count(), 3], p.sh())?;
        verify(
            Opacity,
            t.model.raw_opacities.val(),
            &[n],
            p.opacity_logits(),
        )?;
        verify_moments(
            &t.adam.transform,
            [MeanTransform, VarianceTransform],
            &state.adam,
            0,
        )?;
        verify_moments(&t.adam.color, [MeanSh, VarianceSh], &state.adam, 1)?;
        verify_moments(
            &t.adam.opacity,
            [MeanOpacity, VarianceOpacity],
            &state.adam,
            2,
        )?;
        if let Source::Fixed(f, _) = &self.source {
            let stats = state.statistics.as_ref().ok_or(Rejection::Dimensions)?;
            for ((field, tensor), plane) in [Weight, Visibility, Radius]
                .into_iter()
                .zip(&f.stats)
                .zip(stats)
            {
                verify(field, tensor.clone(), &plane.shape, &plane.values)?;
            }
        }
        Ok(())
    }
}

impl<'a> StepBoundary<'a> {
    pub fn last_report(&self) -> Result<StepReport, Rejection> {
        self.ready()?;
        self.report.ok_or(Rejection::NotReady)
    }

    pub fn split_history(&self) -> Option<SplitHistory> {
        #[cfg(feature = "internal-training")]
        if let Some(event) = &self.event {
            return Some(SplitHistory {
                before: event.before().parameters.clone(),
                after: event.after().parameters.clone(),
            });
        }
        None
    }

    /// The PCTX v1 reader calls this after decoding a single snapshot,
    /// report and split history. Check the independently persisted Adam
    /// count before installing it and compare the staged device tensors
    /// against those exact decoded planes before publishing either side.
    ///
    /// Replace a fresh or flushed lease. On failure the original trainer,
    /// phase, event and consumer are all still owned by the original lease.
    /// For an initially borrowed stream the lender remains responsible for
    /// cancellation. Prefer owned_step_boundary when replacing a live feed.
    pub fn restore(
        &mut self,
        snapshot: Snapshot,
        report: StepReport,
        split: Option<SplitHistory>,
        stream: Option<Box<dyn SampleStream<Camera>>>,
    ) -> Result<(), Rejection> {
        match self.phase {
            Phase::Initial => self.consistent()?,
            _ => self.ready()?,
        }
        let progress = self.contract.optimizer_progress(&snapshot)?;
        let m = &snapshot.manifest;
        let event = history(m, split)?;
        if let Some(event) = &event
            && self.contract.split_step == Some(m.step)
        {
            event
                .after()
                .verify_parameters(&snapshot.model)
                .map_err(|_| Rejection::Refinement)?;
        }
        if report.step != m.step
            || report.sample != self.sample_at(m.step - 1)
            || !report.loss.is_finite()
            || report.loss < 0.
            || progress.applied != report.rates
            || u64::from(report.visible) > self.contract.rows_at(m.step - 1)
        {
            return Err(Rejection::OutOfSync);
        }
        let viewer = BrushViewer::from_device(self.source.trainer().device.clone());
        let step = m.step;
        let bounds = self.source.trainer().bounds;
        let stage = |source| StepBoundary {
            source,
            owner: self.owner,
            contract: self.contract.clone(),
            phase: Phase::Pending,
            report: Some(report),
            last_error: None,
            adaptive_photo: self.adaptive_photo,
            #[cfg(feature = "internal-training")]
            event,
        };
        match (&mut self.source, stream) {
            (Source::Fixed(current, old), Some(mut next)) => {
                if next.training_ids() != self.contract.split
                    || Some(next.cursor().seed) != self.contract.seed
                    || next.cursor().position != m.cursor
                {
                    return Err(Rejection::OutOfSync);
                }
                let mut candidate = viewer
                    .fixed_trainer(snapshot.model.clone(), self.contract.schedule)
                    .map_err(|_| Rejection::Upload)?;
                candidate.install_statistics(
                    snapshot.statistics.clone().ok_or(Rejection::Dimensions)?,
                    step,
                );
                candidate.trainer.bounds = bounds;
                let mut staged = stage(Source::Fixed(&mut candidate, Feed::Lent(&mut *next)));
                staged.install_optimizer(&snapshot, progress)?;
                #[cfg(feature = "internal-training")]
                {
                    self.event = staged.event.take();
                }
                drop(staged);
                **current = candidate;
                *old = Feed::Owned(next);
            }
            (Source::Photo(current, views), None) => {
                let mut candidate = viewer
                    .photo_trainer(current.session, snapshot.model.clone().into())
                    .map_err(|_| Rejection::Upload)?;
                candidate.bounds = bounds;
                candidate.densification = current.densification;
                candidate.sh_degree_interval = current.sh_degree_interval;
                candidate.progressive_resolution = current.progressive_resolution;
                candidate.visible_only_adam = current.visible_only_adam;
                let mut staged = stage(Source::Photo(&mut candidate, views));
                staged.install_optimizer(&snapshot, progress)?;
                drop(staged);
                **current = candidate;
            }
            _ => return Err(Rejection::Configuration),
        }
        self.report = Some(report);
        self.phase = Phase::Ready;
        Ok(())
    }
}
