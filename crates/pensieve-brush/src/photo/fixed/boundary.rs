//! Exclusive, opt-in observation of existing training paths. The synchronization
//! proof never escapes this borrow. Advancing invalidates it before delivery.
use super::*;
use brush_render::burn_glue::resolve_to_cube_float;
use pensieve_engine::checkpoint::{
    Binding, Contract, Dtype, ENGINE, Manifest, Path, Rejection, SampleStream, Snapshot, VERSION,
};
use pensieve_scene::{AssetId, AssetPoints};

#[cfg(feature = "internal-training")]
mod split;

// A restored lease owns its new producer and joins it on replacement/drop.
// Existing callers can still lend a stream for the duration of a lease.
enum Feed<'a> {
    Lent(&'a mut dyn SampleStream<Camera>),
    Owned(Box<dyn SampleStream<Camera>>),
}
impl<'a> std::ops::Deref for Feed<'a> {
    type Target = dyn SampleStream<Camera> + 'a;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Lent(s) => *s,
            Self::Owned(s) => s.as_ref(),
        }
    }
}
impl std::ops::DerefMut for Feed<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Lent(s) => *s,
            Self::Owned(s) => s.as_mut(),
        }
    }
}

enum Source<'a> {
    Fixed(&'a mut FixedTrainer, Feed<'a>),
    Photo(&'a mut PhotoTrainer, &'a [View]),
}

enum Phase<'a> {
    Initial,
    Batch(TrainingSample, Box<dyn HostBatch<Camera>>),
    View(&'a View),
    Pending,
    Ready,
    Invalid,
}

/// An exclusive lease on both sides of a training step. No detachable token,
/// caller-supplied fence, or independent setter for the committed position.
pub struct StepBoundary<'a> {
    source: Source<'a>,
    owner: &'a Handles,
    contract: Contract,
    phase: Phase<'a>,
    report: Option<StepReport>,
    #[cfg(feature = "internal-training")]
    event: Option<pensieve_engine::refinement::Refinement>,
}

impl FixedTrainer {
    /// Own the producer across restores so replacing the stream also joins
    /// its old worker. The optional trigger is only legal for the separately
    /// admitted synthetic model. A Run exposes no mutable trainer handle.
    pub fn owned_step_boundary<'a>(
        &'a mut self,
        gpu: &'a Gpu,
        binding: Binding,
        stream: Box<dyn SampleStream<Camera>>,
        synthetic_split: Option<u32>,
    ) -> Result<StepBoundary<'a>, Rejection> {
        let schedule = self.schedule;
        let gate = StepBoundary::bind(
            Source::Fixed(self, Feed::Owned(stream)),
            gpu,
            binding,
            schedule,
        )?;
        match synthetic_split {
            None => Ok(gate),
            #[cfg(feature = "internal-training")]
            Some(step) => gate.with_split(step),
            #[cfg(not(feature = "internal-training"))]
            Some(_) => Err(Rejection::Configuration),
        }
    }

    pub fn step_boundary<'a>(
        &'a mut self,
        gpu: &'a Gpu,
        binding: Binding,
        stream: &'a mut dyn SampleStream<Camera>,
    ) -> Result<StepBoundary<'a>, Rejection> {
        let schedule = self.schedule;
        StepBoundary::bind(
            Source::Fixed(self, Feed::Lent(stream)),
            gpu,
            binding,
            schedule,
        )
    }
}

impl PhotoTrainer {
    /// Pass the training partition only, in pipeline order.
    pub fn step_boundary<'a>(
        &'a mut self,
        gpu: &'a Gpu,
        binding: Binding,
        views: &'a [View],
        schedule: Schedule,
    ) -> Result<StepBoundary<'a>, Rejection> {
        StepBoundary::bind(Source::Photo(self, views), gpu, binding, schedule)
    }
}

impl Source<'_> {
    fn trainer(&self) -> &PhotoTrainer {
        match self {
            Self::Fixed(f, _) => &f.trainer,
            Self::Photo(p, _) => p,
        }
    }
}

impl<'a> StepBoundary<'a> {
    fn bind(
        source: Source<'a>,
        gpu: &'a Gpu,
        binding: Binding,
        schedule: Schedule,
    ) -> Result<Self, Rejection> {
        let info = gpu.handles().adapter().get_info();
        let t = source.trainer();
        // A legacy partial checkpoint cannot supply the original sampler or bounds.
        if t.step != 0 || t.adam.updates != 0 {
            return Err(Rejection::OutOfSync);
        }
        let (path, seed, split) = match &source {
            Source::Fixed(_, stream) => (
                if cfg!(feature = "internal-training") {
                    Path::Internal
                } else {
                    Path::Fixed
                },
                Some(stream.cursor().seed),
                stream.training_ids(),
            ),
            Source::Photo(_, views) => {
                (Path::Photo, None, views.iter().map(|v| v.id().0).collect())
            }
        };
        let contract = Contract {
            binding,
            path,
            seed,
            split,
            schedule,
            split_step: None,
            engine: ENGINE.into(),
            backend: format!(
                "{:?}/{}/{}/{}/internal={}",
                info.backend,
                info.name,
                info.driver,
                info.driver_info,
                cfg!(feature = "internal-training")
            ),
            initial_count: t.model.num_splats().into(),
            degree: t.model.sh_degree(),
            bounds: [t.bounds.0.to_array(), t.bounds.1.to_array()],
        };
        contract.check()?;
        let barrier = Self {
            source,
            owner: gpu.handles(),
            contract,
            phase: Phase::Initial,
            report: None,
            #[cfg(feature = "internal-training")]
            event: None,
        };
        barrier.consistent()?;
        Ok(barrier)
    }

    pub fn contract(&self) -> &Contract {
        &self.contract
    }

    fn consistent(&self) -> Result<(), Rejection> {
        let t = self.source.trainer();
        let step = t.step;
        if t.model.min_scale.is_some() || t.model.render_mip {
            return Err(Rejection::Filter);
        }
        if t.adam.updates != step || self.report.map_or(0, |r| r.step) != step {
            return Err(Rejection::OutOfSync);
        }
        if let Source::Fixed(f, stream) = &self.source {
            let cursor = stream.cursor();
            if f.validate_layout().is_err()
                || Some(cursor.seed) != self.contract.seed
                || cursor.position != u64::from(step)
            {
                return Err(Rejection::OutOfSync);
            }
        }
        if let Some(r) = self.report
            && (r.sample != self.sample_at(step - 1)
                || self.contract.schedule.rates(step - 1) != Ok(r.rates))
        {
            return Err(Rejection::OutOfSync);
        }
        #[cfg(feature = "internal-training")]
        if self.event.is_some() != self.contract.split_step.is_some_and(|s| s <= step) {
            return Err(Rejection::OutOfSync);
        }
        Ok(())
    }

    fn step_error(error: StepError) -> Rejection {
        match error {
            StepError::DeviceLost => Rejection::DeviceLost,
            _ => Rejection::Readback,
        }
    }

    fn sample_at(&self, step: u32) -> TrainingSample {
        let order = self.contract.epoch_order(step.into());
        TrainingSample(order[step as usize % order.len()])
    }

    /// Reserve exactly the next delivered sample. No snapshot may observe
    /// the interval between delivery and optimizer/refinement commit.
    pub fn begin_step(&mut self) -> Result<TrainingSample, Rejection> {
        if !matches!(self.phase, Phase::Initial | Phase::Ready | Phase::Pending) {
            return Err(Rejection::InStep);
        }
        self.consistent()?;
        let step = self.source.trainer().step;
        if step >= self.contract.schedule.steps {
            return Err(Rejection::Step);
        }
        let expected = self.sample_at(step);
        self.phase = Phase::Invalid;
        self.phase = match &mut self.source {
            Source::Fixed(_, stream) => {
                let (id, batch) = stream.receive().ok_or(Rejection::NotReady)?;
                if id != expected || stream.cursor().position != u64::from(step) + 1 {
                    return Err(Rejection::OutOfSync);
                }
                Phase::Batch(id, batch)
            }
            Source::Photo(_, views) => Phase::View(&views[step as usize % views.len()]),
        };
        Ok(expected)
    }

    pub fn finish_step(&mut self) -> Result<StepReport, Rejection> {
        let (report, _) = self.advance(false)?;
        Ok(report)
    }

    /// Transform, SH and opacity gradients, reduced SH square, and (only
    /// for fixed training) the three real refinement observations.
    pub fn audited_step(&mut self) -> Result<(StepReport, Vec<Plane>), Rejection> {
        self.advance(true)
    }

    fn advance(&mut self, audit: bool) -> Result<(StepReport, Vec<Plane>), Rejection> {
        let mut input = None;
        let mut photo = None;
        let report = match (&mut self.source, &self.phase) {
            (Source::Fixed(f, _), Phase::Batch(id, batch)) => {
                #[cfg(feature = "internal-training")]
                if self.contract.split_step == Some(f.completed() + 1) {
                    let (report, event) = split::advance(
                        f,
                        *id,
                        batch.as_ref(),
                        self.contract.binding.asset,
                        self.contract.path == Path::Replacement,
                        audit.then_some(&mut input),
                    )?;
                    self.event = Some(event);
                    report
                } else {
                    f.advance(*id, batch.as_ref(), audit.then_some(&mut input))
                        .map_err(Self::step_error)?
                }
                #[cfg(not(feature = "internal-training"))]
                f.advance(*id, batch.as_ref(), audit.then_some(&mut input))
                    .map_err(Self::step_error)?
            }
            (Source::Photo(p, _), Phase::View(view)) => {
                let rates = self
                    .contract
                    .schedule
                    .rates(p.step)
                    .map_err(|_| Rejection::Configuration)?;
                let metrics = p
                    .advance_photo(view, rates, audit.then_some(&mut photo))
                    .map_err(|_| Rejection::Readback)?;
                StepReport {
                    step: p.step,
                    sample: TrainingSample(view.id().0),
                    rates,
                    loss: metrics.loss,
                    visible: metrics.visible,
                }
            }
            _ => return Err(Rejection::NotReady),
        };
        self.report = Some(report);
        self.phase = Phase::Pending;
        let mut observed = Vec::new();
        if let Some(input) = input {
            observed.extend(input.gradients);
            observed.push(input.sh_square);
            observed.extend(input.refinement);
        }
        if let Some((gradients, square)) = photo {
            observed.extend(gradients);
            observed.push(square);
        }
        Ok((report, observed))
    }

    fn committed(&self) -> Result<(), Rejection> {
        match self.phase {
            Phase::Initial => Err(Rejection::NotReady),
            Phase::Batch(..) | Phase::View(_) => Err(Rejection::InStep),
            Phase::Invalid => Err(Rejection::OutOfSync),
            Phase::Pending | Phase::Ready => self.consistent(),
        }
    }

    /// Force lazy Burn expressions into CubeCL before waiting. A queue poll
    /// alone would not submit pending moments and statistic reductions.
    pub fn flush(&mut self) -> Result<(), Rejection> {
        self.committed()?;
        self.phase = Phase::Pending;
        let t = self.source.trainer();
        let (Some(a), Some(b), Some(c)) = (&t.adam.transform, &t.adam.color, &t.adam.opacity)
        else {
            return Err(Rejection::OutOfSync);
        };
        let mut tensors = vec![
            resolve_to_cube_float(t.model.transforms.val().inner()),
            resolve_to_cube_float(t.model.sh_coeffs.val().inner()),
            resolve_to_cube_float(t.model.raw_opacities.val().inner()),
            resolve_to_cube_float(a.first.clone()),
            resolve_to_cube_float(a.second.clone()),
            resolve_to_cube_float(b.first.clone()),
            resolve_to_cube_float(b.second.clone()),
            resolve_to_cube_float(c.first.clone()),
            resolve_to_cube_float(c.second.clone()),
        ];
        if let Source::Fixed(f, _) = &self.source {
            tensors.extend(f.stats.clone().map(resolve_to_cube_float));
        }
        let client = t.device.client();
        if tensors
            .iter()
            .any(|v| v.device != t.device || v.client.service_id() != client.service_id())
        {
            return Err(Rejection::Synchronization);
        }
        block_on(client.sync_buffers(tensors.iter().map(|v| &v.handle)))
            .map_err(|_| Rejection::Synchronization)?;
        self.owner
            .wait(None)
            .map_err(|_| Rejection::Synchronization)?;
        self.phase = Phase::Ready;
        Ok(())
    }

    fn ready(&self) -> Result<(), Rejection> {
        self.committed()?;
        if !matches!(self.phase, Phase::Ready) {
            return Err(Rejection::Unflushed);
        }
        Ok(())
    }

    /// Read-only preflight. Does not authorize a later upload after a step.
    pub fn preflight(&self, incoming: &Snapshot) -> Result<(), Rejection> {
        self.ready()?;
        self.contract.validate(incoming)
    }

    pub fn capture(&self) -> Result<Snapshot, Rejection> {
        self.ready()?;
        let (model, adam, statistics, cursor) = match &self.source {
            Source::Fixed(f, stream) => {
                let state = f.checkpoint().map_err(|_| Rejection::Readback)?;
                (
                    state.model,
                    state.adam,
                    Some(state.statistics),
                    stream.cursor().position,
                )
            }
            Source::Photo(p, _) => (
                adam::snapshot(&p.model).map_err(|_| Rejection::Readback)?,
                p.adam.readback().map_err(|_| Rejection::Readback)?,
                None,
                u64::from(p.step),
            ),
        };
        let step = self.source.trainer().step;
        let (ids, last_issued, topology, data) = self.identity(&model, step)?;
        let snapshot = Snapshot {
            manifest: Manifest {
                version: VERSION,
                contract: self.contract.clone(),
                fields: self.contract.fields(),
                step,
                cursor,
                adam_count: self.source.trainer().adam.updates,
                #[cfg(feature = "internal-training")]
                split_parent: self.event.as_ref().map(|r| r.event().splits[0].parent.id),
                #[cfg(not(feature = "internal-training"))]
                split_parent: None,
                ids,
                last_issued,
                topology,
                data,
                dtype: Dtype::F32,
            },
            model,
            adam: adam.ok_or(Rejection::OutOfSync)?,
            statistics,
        };
        self.preflight(&snapshot)?;
        Ok(snapshot)
    }

    fn identity(
        &self,
        model: &PackedGaussians,
        step: u32,
    ) -> Result<(Vec<u64>, u64, u64, u64), Rejection> {
        #[cfg(feature = "internal-training")]
        if let (Some(trace), Some(trigger)) = (&self.event, self.contract.split_step) {
            let after = trace.after();
            if trigger == step {
                after
                    .verify_parameters(model)
                    .map_err(|_| Rejection::Identity)?;
            }
            return Ok((
                after.ids.clone(),
                after.last_issued,
                after.version.topology,
                after.version.data + u64::from(step - trigger),
            ));
        }
        // Same publication rule as RunStore. A fixed run has no editable
        // history or point namespace before trained() establishes one.
        let points =
            AssetPoints::trained(AssetId(self.contract.binding.asset), model.clone(), step)
                .map_err(|_| Rejection::Identity)?;
        let v = points.version();
        let ids = (0..model.len())
            .map(|i| points.point_at(v, i).map(|p| p.id.0))
            .collect::<Result<_, _>>()
            .map_err(|_| Rejection::Identity)?;
        Ok((ids, points.last_issued(), v.topology, v.data))
    }
}

mod resume;
pub use resume::SplitHistory;
