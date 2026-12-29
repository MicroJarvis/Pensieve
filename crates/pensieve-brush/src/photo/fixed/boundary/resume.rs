//! Upload into a private trainer. The caller supplies a separately staged
//! stream at the *consumer* position. Neither live object is advanced here.
use super::*;
use pensieve_engine::refinement::{Model, Operation, Refinement, Version};

/// Historical parameters immediately before and after the native operation.
/// These are tiny (4 and 5 rows) and preserve the reversible event even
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
    for (model, n) in [(&h.before, 4), (&h.after, 5)] {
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
    // The order is child first followed by original IDs. Both writes
    // share the new scale and opacity. The retained rotation is raw.
    let retained = h
        .after
        .point(parent as usize)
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
    let intermediate = h
        .after
        .gather(&[1, 2, 3, 4, 0])
        .map_err(|_| Rejection::Refinement)?;
    Refinement::capture(
        Model {
            version: version(0, step),
            ids: (1..=4).collect(),
            last_issued: 4,
            parameters: h.before,
        },
        Operation {
            kept: &[0, 1, 2, 3],
            parents: &[parent as usize - 1],
            parameters: &intermediate,
            order: &[4, 0, 1, 2, 3],
        },
        Model {
            version: version(2, step + 3),
            ids: m.ids.clone(),
            last_issued: m.last_issued,
            parameters: h.after,
        },
    )
    .map(Some)
    .map_err(|_| Rejection::Refinement)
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
        self.contract.validate(&snapshot)?;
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
            || self.contract.schedule.rates(m.step - 1) != Ok(report.rates)
            || u64::from(report.visible)
                > self.contract.initial_count
                    + u64::from(self.contract.split_step.is_some_and(|s| s < m.step))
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
                    .restore_fixed(
                        Checkpoint {
                            model: snapshot.model,
                            completed: step,
                            adam: Some(snapshot.adam),
                            statistics: snapshot.statistics.ok_or(Rejection::Dimensions)?,
                        },
                        self.contract.schedule,
                    )
                    .map_err(|_| Rejection::Readback)?;
                candidate.trainer.bounds = bounds;
                let mut staged = stage(Source::Fixed(&mut candidate, Feed::Lent(&mut *next)));
                staged.flush()?;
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
                    .photo_trainer(current.session, snapshot.model.into())
                    .map_err(|_| Rejection::Readback)?;
                candidate.bounds = bounds;
                candidate.step = step;
                candidate.adam = Adam::upload(snapshot.adam, step, &candidate);
                let mut staged = stage(Source::Photo(&mut candidate, views));
                staged.flush()?;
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
