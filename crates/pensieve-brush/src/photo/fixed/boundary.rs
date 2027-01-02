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
    last_error: Option<String>,
    adaptive_photo: bool,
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
            false,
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
            false,
        )
    }
}

impl PhotoTrainer {
    /// Fixed-topology checkpoint boundary (used by checkpoint / lock-editing
    /// contracts). Adaptive densification is suppressed while bound here.
    pub fn step_boundary<'a>(
        &'a mut self,
        gpu: &'a Gpu,
        binding: Binding,
        views: &'a [View],
        schedule: Schedule,
    ) -> Result<StepBoundary<'a>, Rejection> {
        StepBoundary::bind(Source::Photo(self, views), gpu, binding, schedule, false)
    }

    /// Adaptive photo training boundary for `Pipeline::run`: permits periodic
    /// densification / pruning while synchronizing paused lock snapshots.
    pub fn adaptive_step_boundary<'a>(
        &'a mut self,
        gpu: &'a Gpu,
        binding: Binding,
        views: &'a [View],
        schedule: Schedule,
    ) -> Result<StepBoundary<'a>, Rejection> {
        StepBoundary::bind(Source::Photo(self, views), gpu, binding, schedule, true)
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
        adaptive_photo: bool,
    ) -> Result<Self, Rejection> {
        let info = gpu.handles().adapter().get_info();
        let t = source.trainer();
        // A boundary can only be created from the initial, committed trainer.
        // Resumed or partially restored state must enter through `restore`,
        // which validates the checkpoint, report and sampler together.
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
            last_error: None,
            adaptive_photo,
            #[cfg(feature = "internal-training")]
            event: None,
        };
        barrier.consistent()?;
        Ok(barrier)
    }

    pub fn contract(&self) -> &Contract {
        &self.contract
    }

    /// Read-only access to the last committed trainer state. The boundary
    /// remains the exclusive mutable owner, so callers cannot observe an
    /// optimizer update between admission and commit.
    pub fn preview_trainer(&self) -> Result<&PhotoTrainer, Rejection> {
        self.ready()?;
        Ok(self.source.trainer())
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
            && (step == 0
                || r.sample != self.sample_at(step - 1)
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

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Reserve exactly the next delivered sample. No snapshot may observe
    /// the interval between delivery and optimizer/refinement commit.
    pub fn begin_step(&mut self) -> Result<TrainingSample, Rejection> {
        self.last_error = None;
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
        let (report, _, _) = self.advance(false, true)?;
        Ok(report)
    }

    /// Finish the reserved step, preserving the underlying photo step error
    /// message (such as `CameraConversionError::ViewPrecisionLoss`, decode
    /// failure, non-finite loss, or Adam error) instead of flattening it into
    /// a generic `Rejection::Readback`.
    pub fn finish_step_detailed(&mut self) -> Result<StepReport, String> {
        self.finish_step()
            .map_err(|rejection| match &self.last_error {
                Some(detail) => detail.clone(),
                None => format!("{rejection:?}"),
            })
    }

    /// Finish the reserved photo step with optional scalar loss readback.
    ///
    /// When `read_loss` is `false`, the trainer skips the mid-step GPU->CPU
    /// scalar loss synchronization (returning `observed_loss = None`) so
    /// backward + selective Adam + stats accumulation execute without stalling
    /// the Metal command pipeline.
    pub fn finish_step_with_loss_readback(
        &mut self,
        read_loss: bool,
    ) -> Result<(StepReport, Option<f32>), String> {
        let (report, _, observed_loss) =
            self.advance(false, read_loss)
                .map_err(|rejection| match &self.last_error {
                    Some(detail) => detail.clone(),
                    None => format!("{rejection:?}"),
                })?;
        Ok((report, observed_loss))
    }

    /// Transform, SH and opacity gradients, reduced SH square, and (only
    /// for fixed training) the three real refinement observations.
    pub fn audited_step(&mut self) -> Result<(StepReport, Vec<Plane>), Rejection> {
        let (report, observed, _) = self.advance(true, true)?;
        Ok((report, observed))
    }

    fn advance(
        &mut self,
        audit: bool,
        read_loss: bool,
    ) -> Result<(StepReport, Vec<Plane>, Option<f32>), Rejection> {
        self.last_error = None;
        let mut input = None;
        let mut photo = None;
        let (report, observed_loss) = match (&mut self.source, &self.phase) {
            (Source::Fixed(f, _), Phase::Batch(id, batch)) => {
                #[cfg(feature = "internal-training")]
                let report = if self.contract.split_step == Some(f.completed() + 1) {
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
                        .map_err(|error| {
                            self.last_error = Some(format!("{error:?}"));
                            Self::step_error(error)
                        })?
                };
                #[cfg(not(feature = "internal-training"))]
                let report = f
                    .advance(*id, batch.as_ref(), audit.then_some(&mut input))
                    .map_err(|error| {
                        self.last_error = Some(format!("{error:?}"));
                        Self::step_error(error)
                    })?;
                (report, Some(report.loss))
            }
            (Source::Photo(p, _), Phase::View(view)) => {
                let rates = self
                    .contract
                    .schedule
                    .rates(p.step)
                    .map_err(|_| Rejection::Configuration)?;
                let allow_refine = self.adaptive_photo && !audit;
                let (metrics, observed_loss) = p
                    .advance_photo(
                        view,
                        rates,
                        audit.then_some(&mut photo),
                        allow_refine,
                        read_loss || audit,
                    )
                    .map_err(|error| {
                        self.last_error = Some(error.to_string());
                        Rejection::Readback
                    })?;
                if allow_refine {
                    self.contract.initial_count = u64::from(p.model.num_splats());
                    self.contract.bounds = [p.bounds.0.to_array(), p.bounds.1.to_array()];
                }
                (
                    StepReport {
                        step: p.step,
                        sample: TrainingSample(view.id().0),
                        rates,
                        loss: metrics.loss,
                        visible: metrics.visible,
                    },
                    observed_loss,
                )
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
        Ok((report, observed, observed_loss))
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
        let previous = std::mem::replace(&mut self.phase, Phase::Pending);
        let result = (|| {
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
            } else if let Source::Photo(p, _) = &self.source
                && let Some(stats) = &p.densify_stats
            {
                tensors.extend(stats.tensors().map(resolve_to_cube_float));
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
            if self.adaptive_photo
                && let Source::Photo(p, _) = &mut self.source
                && p.bounds_dirty
            {
                p.bounds = densify::read_bounds_from_model(&p.model, p.bounds)
                    .map_err(|_| Rejection::Readback)?;
                self.contract.bounds = [p.bounds.0.to_array(), p.bounds.1.to_array()];
                p.bounds_dirty = false;
            }
            Ok(())
        })();
        if result.is_ok() {
            self.phase = Phase::Ready;
        } else {
            self.phase = previous;
        }
        result
    }

    /// Flush and capture a read-only lock while reserving transient staging
    /// budget. A failed admission or readback drops the reservation and keeps
    /// the live trainer at its last committed step.
    pub fn lock_snapshot(&mut self) -> Result<Snapshot, Rejection> {
        if let Source::Photo(p, _) = &mut self.source {
            // Reclaim GPU target cache before reserving editing staging budget.
            p.clear_target_cache();
        }
        let t = self.source.trainer();
        let [n, k, channels] = t.model.sh_coeffs.val().dims();
        if channels != 3 || t.model.transforms.val().dims() != [n, 10] {
            return Err(Rejection::Dimensions);
        }
        let model_floats = 10usize
            .checked_add(3usize.checked_mul(k).ok_or(Rejection::Dimensions)?)
            .and_then(|v| v.checked_add(1))
            .and_then(|v| n.checked_mul(v))
            .ok_or(Rejection::Dimensions)?;
        // Readback may retain the model plus both Adam planes while IDs are
        // copied into the immutable point snapshot. Admit that actual peak,
        // rather than an estimate that can under-reserve on larger SH models.
        let floats = model_floats.checked_mul(3).ok_or(Rejection::Dimensions)?;
        let model_and_adam = u64::try_from(floats)
            .ok()
            .and_then(|v| v.checked_mul(4))
            .ok_or(Rejection::Dimensions)?;
        let ids = u64::try_from(n)
            .ok()
            .and_then(|v| v.checked_mul(8))
            .ok_or(Rejection::Dimensions)?;
        let bytes = model_and_adam
            .checked_add(ids)
            .ok_or(Rejection::Dimensions)?;
        let reservation = Gpu::global_ledger()
            .ok_or(Rejection::Budget)?
            .reserve_kind(AllocationKind::Editing, bytes)
            .map_err(|_| Rejection::Budget)?;
        self.flush()?;
        let snapshot = self.capture();
        drop(reservation);
        snapshot
    }

    /// Recheck a snapshot against the still-paused live trainer. Contract
    /// validation covers shape and policy, while this fence compares every
    /// model and Adam plane bit-for-bit so a caller cannot resume from a
    /// torn or stale lock payload.
    pub fn verify_snapshot(&mut self, incoming: &Snapshot) -> Result<(), Rejection> {
        self.ready()?;
        self.contract.validate(incoming)?;
        let current = self.capture()?;
        let same_model = |a: &PackedGaussians, b: &PackedGaussians| {
            a.len() == b.len()
                && a.sh_count() == b.sh_count()
                && a.transforms()
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(b.transforms().iter().map(|v| v.to_bits()))
                && a.sh()
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(b.sh().iter().map(|v| v.to_bits()))
                && a.opacity_logits()
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(b.opacity_logits().iter().map(|v| v.to_bits()))
        };
        let same_manifest = current.manifest.version == incoming.manifest.version
            && current.manifest.contract == incoming.manifest.contract
            && current.manifest.fields == incoming.manifest.fields
            && current.manifest.dtype == incoming.manifest.dtype
            && current.manifest.step == incoming.manifest.step
            && current.manifest.cursor == incoming.manifest.cursor
            && current.manifest.adam_count == incoming.manifest.adam_count
            && current.manifest.split_parent == incoming.manifest.split_parent
            && current.manifest.topology == incoming.manifest.topology
            && current.manifest.data == incoming.manifest.data
            && current.manifest.ids == incoming.manifest.ids
            && current.manifest.last_issued == incoming.manifest.last_issued;
        if !same_manifest
            || !same_model(&current.model, &incoming.model)
            || current.adam != incoming.adam
            || current.statistics != incoming.statistics
        {
            return Err(Rejection::OutOfSync);
        }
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

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use image::RgbImage;
    use pensieve_gpu::Source as GpuSource;
    use pensieve_reconstruction::{
        Calibration, Camera as Sensor, CameraId, Frame, Image, ImageId, Manifest, Raster,
        Reconstruction, Scale, ScalePolicy, Source as ReconstructionSource,
        VERSION as RECON_VERSION, WorldFrame, WorldToCamera,
    };
    use pensieve_scene::camera::ClipPlanes;

    #[test]
    fn photo_boundary_preserves_underlying_step_error_detail() {
        if std::env::var_os("PENSIEVE_BOUNDARY_ERROR_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    concat!(
                        module_path!(),
                        "::photo_boundary_preserves_underlying_step_error_detail"
                    )
                    .split_once("::")
                    .unwrap()
                    .1,
                    "--nocapture",
                ])
                .env("PENSIEVE_BOUNDARY_ERROR_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }
        let source = block_on(GpuSource::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
        drop(preview);

        let dir = tempfile::tempdir().unwrap();
        RgbImage::new(16, 16)
            .save(dir.path().join("0.png"))
            .unwrap();
        let manifest = Manifest {
            version: RECON_VERSION,
            source: ReconstructionSource::External("pensieve-synthetic".into()),
            source_version: "boundary-error".into(),
            world_frame: WorldFrame::RightHandedXRightYDownZForward,
            scale: Scale::Unknown,
            cameras: vec![Sensor {
                id: CameraId(1),
                calibration: Calibration {
                    width: 16,
                    height: 16,
                    model: "PINHOLE".into(),
                    parameters: vec![200., 200., 8., 8.],
                },
            }],
            images: vec![Image {
                id: ImageId(1),
                original: Raster {
                    path: "0.png".into(),
                    width: 16,
                    height: 16,
                },
                mask: None,
                keypoints: vec![],
            }],
            frames: vec![Frame {
                image_id: ImageId(1),
                camera_id: CameraId(1),
                world_to_camera: WorldToCamera {
                    rotation_wxyz: [1., 0., 0., 0.],
                    translation: [3., 0., 0.],
                },
            }],
            points: vec![],
        };
        let recon = Reconstruction::new(manifest, dir.path(), ScalePolicy::AllowUnknown).unwrap();
        // Tiny near plane with large camera translation triggers ViewPrecisionLoss.
        let views = pensieve_io::dataset::synthetic_views(
            &recon,
            dir.path(),
            ClipPlanes::new(1e-6, 100.).unwrap(),
        )
        .unwrap();
        let model = PackedGaussians::from_parts(
            1,
            1,
            vec![0., 0., 2., 1., 0., 0., 0., -2., -2., -2.],
            vec![0., 0., 0.],
            vec![0.],
        )
        .unwrap();
        let mut trainer = brush.photo_trainer(1, model.into()).unwrap();
        let binding = Binding {
            dataset: [1; 32],
            run: 1,
            asset: 1,
            lineage: None,
        };
        let initial = pensieve_application::TrainingConfig::default().rates;
        let schedule = pensieve_engine::retrain::Schedule {
            initial,
            position_end: initial.position,
            steps: 2,
        };
        let mut gate = trainer
            .step_boundary(&gpu, binding, &views, schedule)
            .unwrap();
        // Unreserved finish_step still preserves Rejection::NotReady semantics.
        assert_eq!(gate.finish_step(), Err(Rejection::NotReady));
        assert_eq!(gate.last_error(), None);

        gate.begin_step().unwrap();
        let detail = gate.finish_step_detailed().unwrap_err();
        assert!(
            detail.contains("ViewPrecisionLoss"),
            "expected ViewPrecisionLoss in error detail, got: {detail}"
        );
        assert!(
            gate.last_error()
                .is_some_and(|e| e.contains("ViewPrecisionLoss"))
        );
    }

    #[test]
    fn photo_boundary_decaying_schedule_resume_matches_continuous_bit_for_bit() {
        if std::env::var_os("PENSIEVE_BOUNDARY_DECAY_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    concat!(
                        module_path!(),
                        "::photo_boundary_decaying_schedule_resume_matches_continuous_bit_for_bit"
                    )
                    .split_once("::")
                    .unwrap()
                    .1,
                    "--nocapture",
                ])
                .env("PENSIEVE_BOUNDARY_DECAY_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }
        let source = block_on(GpuSource::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
        drop(preview);

        let (_dir, model, views, binding) =
            pensieve_application::pipeline::metal_photo_fixture(16).unwrap();
        let initial = pensieve_application::TrainingConfig::default().rates;
        let steps = 8_u32;
        let cut = 3_u32;
        let schedule = pensieve_engine::retrain::Schedule::with_position_decay(
            initial,
            steps,
            pensieve_engine::retrain::Schedule::DEFAULT_POSITION_DECAY_RATIO,
        );

        let mut continuous = brush
            .photo_trainer(binding.run, model.clone().into())
            .unwrap();
        let mut cont_gate = continuous
            .step_boundary(&gpu, binding.clone(), &views, schedule)
            .unwrap();
        let mut cont_reports: Vec<StepReport> = Vec::with_capacity(steps as usize);
        let mut cut_snapshot = None;
        let mut cut_report = None;
        for step in 1..=steps {
            cont_gate.begin_step().unwrap();
            let report = cont_gate.finish_step().unwrap();
            cont_gate.flush().unwrap();
            assert_eq!(
                report.rates.position.to_bits(),
                schedule.rates(step - 1).unwrap().position.to_bits()
            );
            if step > 1 {
                assert!(
                    report.rates.position < cont_reports[step as usize - 2].rates.position,
                    "position LR must strictly decrease at step {step}"
                );
            }
            if step == cut {
                cut_snapshot = Some(cont_gate.capture().unwrap());
                cut_report = Some(report);
            }
            cont_reports.push(report);
        }
        let cont_final = cont_gate.capture().unwrap();
        drop(cont_gate);
        drop(continuous);

        let mut resumed = brush.photo_trainer(binding.run, model.into()).unwrap();
        let mut res_gate = resumed
            .step_boundary(&gpu, binding, &views, schedule)
            .unwrap();
        res_gate
            .restore(cut_snapshot.unwrap(), cut_report.unwrap(), None, None)
            .unwrap();
        for step in (cut + 1)..=steps {
            res_gate.begin_step().unwrap();
            let report = res_gate.finish_step().unwrap();
            res_gate.flush().unwrap();
            let expected = cont_reports[step as usize - 1];
            assert_eq!(
                report.rates.position.to_bits(),
                expected.rates.position.to_bits()
            );
            assert_eq!(report.rates, expected.rates);
            assert_eq!(report.loss.to_bits(), expected.loss.to_bits());
        }
        let res_final = res_gate.capture().unwrap();
        assert_eq!(
            res_final
                .model
                .transforms()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            cont_final
                .model
                .transforms()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn photo_boundary_progressive_sh3_and_legacy_dc_resume_bit_exact() {
        if std::env::var_os("PENSIEVE_BOUNDARY_SH3_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    concat!(
                        module_path!(),
                        "::photo_boundary_progressive_sh3_and_legacy_dc_resume_bit_exact"
                    )
                    .split_once("::")
                    .unwrap()
                    .1,
                    "--nocapture",
                ])
                .env("PENSIEVE_BOUNDARY_SH3_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }
        let source = block_on(GpuSource::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
        drop(preview);

        let (_dir, base_model, views, binding) =
            pensieve_application::pipeline::metal_photo_fixture(16).unwrap();
        let initial = pensieve_application::TrainingConfig::default().rates;

        let build_model = |sh_count: usize| -> PackedGaussians {
            let n = base_model.len();
            let mut sh = vec![0.0_f32; n * sh_count * 3];
            for i in 0..n {
                let src = &base_model.sh()[i * base_model.sh_count() * 3..][..3];
                sh[i * sh_count * 3..][..3].copy_from_slice(src);
            }
            PackedGaussians::from_parts(
                n,
                sh_count,
                base_model.transforms().to_vec(),
                sh,
                base_model.opacity_logits().to_vec(),
            )
            .unwrap()
        };

        let assert_planes_exact =
            |a: &pensieve_engine::retrain::AdamState, b: &pensieve_engine::retrain::AdamState| {
                for (pa, pb) in a
                    .first
                    .iter()
                    .chain(&a.second)
                    .zip(b.first.iter().chain(&b.second))
                {
                    assert_eq!(pa.shape, pb.shape);
                    assert_eq!(
                        pa.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        pb.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                }
            };

        // Case A: Legacy DC-only (sh_count = 1) checkpoint N+M bit-exact resume.
        // Case B: Progressive SH3 (sh_count = 16, interval = 2) across mid-degree (cut=3)
        //         and exact degree-transition boundary (cut=4).
        for (sh_count, interval, steps, cuts) in [
            (1usize, 0u32, 6u32, vec![3u32]),
            (16usize, 2u32, 8u32, vec![3u32, 4u32]),
        ] {
            let model = build_model(sh_count);
            let schedule = pensieve_engine::retrain::Schedule::with_position_decay(
                pensieve_engine::LearningRates {
                    color_rest: initial.color_dc / 20.0,
                    ..initial
                },
                steps,
                0.05,
            );

            let mut continuous = brush
                .photo_trainer(binding.run, model.clone().into())
                .unwrap()
                .with_sh_degree_interval(interval);
            let mut cont_gate = continuous
                .step_boundary(&gpu, binding.clone(), &views, schedule)
                .unwrap();
            let mut cont_reports = Vec::with_capacity(steps as usize);
            let mut saved_cuts = Vec::new();
            for step in 1..=steps {
                cont_gate.begin_step().unwrap();
                let report = cont_gate.finish_step().unwrap();
                cont_gate.flush().unwrap();
                if cuts.contains(&step) {
                    saved_cuts.push((step, cont_gate.capture().unwrap(), report));
                }
                cont_reports.push(report);
            }
            let cont_final = cont_gate.capture().unwrap();
            let cont_active = cont_gate.preview_trainer().unwrap().active_sh_degree();
            drop(cont_gate);
            drop(continuous);

            for (cut, snap, cut_report) in saved_cuts {
                let mut resumed = brush
                    .photo_trainer(binding.run, model.clone().into())
                    .unwrap()
                    .with_sh_degree_interval(interval);
                let mut res_gate = resumed
                    .step_boundary(&gpu, binding.clone(), &views, schedule)
                    .unwrap();
                res_gate.restore(snap, cut_report, None, None).unwrap();
                assert_eq!(
                    res_gate.preview_trainer().unwrap().active_sh_degree(),
                    crate::active_sh_degree_for_step(cut, interval, (sh_count.isqrt() - 1) as u32)
                );
                for step in (cut + 1)..=steps {
                    res_gate.begin_step().unwrap();
                    let report = res_gate.finish_step().unwrap();
                    res_gate.flush().unwrap();
                    assert_eq!(
                        report.loss.to_bits(),
                        cont_reports[step as usize - 1].loss.to_bits()
                    );
                }
                let res_final = res_gate.capture().unwrap();
                assert_eq!(
                    res_gate.preview_trainer().unwrap().active_sh_degree(),
                    cont_active
                );
                assert_eq!(res_final.model.sh_count(), sh_count);
                assert_eq!(
                    res_final
                        .model
                        .transforms()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    cont_final
                        .model
                        .transforms()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    res_final
                        .model
                        .sh()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    cont_final
                        .model
                        .sh()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    res_final
                        .model
                        .opacity_logits()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    cont_final
                        .model
                        .opacity_logits()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_planes_exact(&res_final.adam, &cont_final.adam);
                drop(res_gate);
                drop(resumed);
            }
        }

        drop(brush);
        gpu.handles().wait(None).unwrap();
        let host = gpu.asset_store().cpu_ledger().snapshot();
        let dev = gpu.ledger().snapshot();
        assert_eq!(
            (host.active, host.reserved, dev.active, dev.reserved),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn photo_boundary_progressive_resolution_resume_bit_exact() {
        if std::env::var_os("PENSIEVE_BOUNDARY_PROG_RES_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    concat!(
                        module_path!(),
                        "::photo_boundary_progressive_resolution_resume_bit_exact"
                    )
                    .split_once("::")
                    .unwrap()
                    .1,
                    "--nocapture",
                ])
                .env("PENSIEVE_BOUNDARY_PROG_RES_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }
        let source = block_on(GpuSource::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
        drop(preview);

        // Case 1 (single-tile 16x16: 11x11 -> 13x13 -> 16x16): eliminates Metal
        // multi-tile atomic-add ordering variance so we can assert strict
        // bit-for-bit (`to_bits()`) equivalence across mid-stage (`cut=2`) and
        // exact stage-transition (`cut=3`, `cut=6`) N+M resumes.
        {
            let (_dir, model, views, binding) =
                pensieve_application::pipeline::metal_photo_fixture(16).unwrap();
            let initial = pensieve_application::TrainingConfig::default().rates;
            let steps = 9_u32;
            let schedule =
                pensieve_engine::retrain::Schedule::with_position_decay(initial, steps, 0.05);
            let prog_res = crate::ProgressiveResolutionConfig {
                enabled: true,
                coarse_scale: 11.0 / 16.0,
                coarse_end_step: 3,
                medium_scale: 13.0 / 16.0,
                medium_end_step: 6,
                min_source_edge: 16,
                min_scaled_edge: crate::MIN_SSIM_SIDE,
            };
            prog_res.validate().unwrap();
            let cuts = [2_u32, 3_u32, 6_u32];

            let mut continuous = brush
                .photo_trainer(binding.run, model.clone().into())
                .unwrap()
                .with_progressive_resolution(prog_res)
                .unwrap();
            let mut cont_gate = continuous
                .step_boundary(&gpu, binding.clone(), &views, schedule)
                .unwrap();
            let mut cont_reports = Vec::with_capacity(steps as usize);
            let mut saved_cuts = Vec::new();
            for step in 1..=steps {
                let expected_size = match step {
                    1..=3 => glam::UVec2::new(11, 11),
                    4..=6 => glam::UVec2::new(13, 13),
                    _ => glam::UVec2::new(16, 16),
                };
                if step == 1 {
                    assert_eq!(
                        prog_res.scaled_size_for_step(0, glam::UVec2::new(16, 16)),
                        expected_size
                    );
                } else {
                    assert_eq!(
                        cont_gate
                            .preview_trainer()
                            .unwrap()
                            .active_size_for(glam::UVec2::new(16, 16)),
                        expected_size
                    );
                }
                cont_gate.begin_step().unwrap();
                let report = cont_gate.finish_step().unwrap();
                cont_gate.flush().unwrap();
                if step >= 7 {
                    let cache = &cont_gate.preview_trainer().unwrap().target_cache;
                    assert_eq!(cache.active_stage(), Some(resolution::TargetStage::Full));
                    assert!(!cache.contains_size(11, 11));
                    assert!(!cache.contains_size(13, 13));
                }
                if cuts.contains(&step) {
                    saved_cuts.push((step, cont_gate.capture().unwrap(), report));
                }
                cont_reports.push(report);
            }
            let cont_final = cont_gate.capture().unwrap();
            drop(cont_gate);
            drop(continuous);

            for (cut, snap, cut_report) in saved_cuts {
                let mut resumed = brush
                    .photo_trainer(binding.run, model.clone().into())
                    .unwrap()
                    .with_progressive_resolution(prog_res)
                    .unwrap();
                let mut res_gate = resumed
                    .step_boundary(&gpu, binding.clone(), &views, schedule)
                    .unwrap();
                res_gate.restore(snap, cut_report, None, None).unwrap();
                assert_eq!(
                    res_gate
                        .preview_trainer()
                        .unwrap()
                        .active_resolution_scale(),
                    prog_res.scale_for_step(cut)
                );
                for step in (cut + 1)..=steps {
                    res_gate.begin_step().unwrap();
                    let report = res_gate.finish_step().unwrap();
                    res_gate.flush().unwrap();
                    assert_eq!(
                        report.loss.to_bits(),
                        cont_reports[step as usize - 1].loss.to_bits(),
                        "loss mismatch at step={step} after cut={cut}"
                    );
                }
                let res_final = res_gate.capture().unwrap();
                let res_cache = &res_gate.preview_trainer().unwrap().target_cache;
                assert_eq!(
                    res_cache.active_stage(),
                    Some(resolution::TargetStage::Full)
                );
                assert!(!res_cache.contains_size(11, 11));
                assert!(!res_cache.contains_size(13, 13));
                assert_eq!(
                    res_final
                        .model
                        .transforms()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    cont_final
                        .model
                        .transforms()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    res_final
                        .model
                        .sh()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    cont_final
                        .model
                        .sh()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    res_final
                        .model
                        .opacity_logits()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    cont_final
                        .model
                        .opacity_logits()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                for (pa, pb) in res_final
                    .adam
                    .first
                    .iter()
                    .chain(&res_final.adam.second)
                    .zip(cont_final.adam.first.iter().chain(&cont_final.adam.second))
                {
                    assert_eq!(pa.shape, pb.shape);
                    assert_eq!(
                        pa.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        pb.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                }
                drop(res_gate);
                drop(resumed);
            }
        }

        // Case 2 (production 128x128 thresholds: 64x64 (0.5x) -> 96x96 (0.75x) -> 128x128 (1.0x)):
        // verifies full multi-tile progressive transitions, cache eviction on 1.0x entry,
        // and cross-boundary N+M resume convergence within Metal FP32 atomic-add tolerance.
        {
            let (_dir, model, views, binding) =
                pensieve_application::pipeline::metal_photo_fixture(128).unwrap();
            let initial = pensieve_application::TrainingConfig::default().rates;
            let steps = 9_u32;
            let schedule =
                pensieve_engine::retrain::Schedule::with_position_decay(initial, steps, 0.05);
            let prog_res = crate::ProgressiveResolutionConfig {
                enabled: true,
                coarse_scale: 0.5,
                coarse_end_step: 3,
                medium_scale: 0.75,
                medium_end_step: 6,
                min_source_edge: crate::MIN_PROGRESSIVE_SOURCE_EDGE,
                min_scaled_edge: crate::MIN_PROGRESSIVE_SCALED_EDGE,
            };
            prog_res.validate().unwrap();

            let mut continuous = brush
                .photo_trainer(binding.run, model.clone().into())
                .unwrap()
                .with_progressive_resolution(prog_res)
                .unwrap();
            let mut cont_gate = continuous
                .step_boundary(&gpu, binding.clone(), &views, schedule)
                .unwrap();
            let mut cut_state = None;
            let mut cont_losses = Vec::with_capacity(steps as usize);
            for step in 1..=steps {
                let expected_size = match step {
                    1..=3 => glam::UVec2::new(64, 64),
                    4..=6 => glam::UVec2::new(96, 96),
                    _ => glam::UVec2::new(128, 128),
                };
                if step > 1 {
                    assert_eq!(
                        cont_gate
                            .preview_trainer()
                            .unwrap()
                            .active_size_for(glam::UVec2::new(128, 128)),
                        expected_size
                    );
                }
                cont_gate.begin_step().unwrap();
                let report = cont_gate.finish_step().unwrap();
                cont_gate.flush().unwrap();
                if step >= 7 {
                    let cache = &cont_gate.preview_trainer().unwrap().target_cache;
                    assert_eq!(cache.active_stage(), Some(resolution::TargetStage::Full));
                    assert!(!cache.contains_size(11, 11));
                    assert!(!cache.contains_size(13, 13));
                }
                if step == 3 {
                    cut_state = Some((cont_gate.capture().unwrap(), report));
                }
                cont_losses.push(report.loss);
            }
            let cont_final = cont_gate.capture().unwrap();
            drop(cont_gate);
            drop(continuous);

            let (snap, cut_report) = cut_state.unwrap();
            let mut resumed = brush
                .photo_trainer(binding.run, model.into())
                .unwrap()
                .with_progressive_resolution(prog_res)
                .unwrap();
            let mut res_gate = resumed
                .step_boundary(&gpu, binding, &views, schedule)
                .unwrap();
            res_gate.restore(snap, cut_report, None, None).unwrap();
            assert_eq!(
                res_gate
                    .preview_trainer()
                    .unwrap()
                    .active_size_for(glam::UVec2::new(128, 128)),
                glam::UVec2::new(96, 96)
            );
            for step in 4..=steps {
                res_gate.begin_step().unwrap();
                let report = res_gate.finish_step().unwrap();
                res_gate.flush().unwrap();
                assert!(
                    (report.loss - cont_losses[step as usize - 1]).abs() < 1e-5,
                    "multi-tile loss drift at step={step}: {} vs {}",
                    report.loss,
                    cont_losses[step as usize - 1]
                );
            }
            let res_final = res_gate.capture().unwrap();
            let res_cache = &res_gate.preview_trainer().unwrap().target_cache;
            assert_eq!(
                res_cache.active_stage(),
                Some(resolution::TargetStage::Full)
            );
            assert!(!res_cache.contains_size(64, 64));
            assert!(!res_cache.contains_size(96, 96));
            for (&a, &b) in res_final
                .model
                .transforms()
                .iter()
                .zip(cont_final.model.transforms())
            {
                assert!((a - b).abs() < 1e-5, "transform drift: {a} vs {b}");
            }
            drop(res_gate);
            drop(resumed);
        }

        drop(brush);
        gpu.handles().wait(None).unwrap();
        let host = gpu.asset_store().cpu_ledger().snapshot();
        let dev = gpu.ledger().snapshot();
        assert_eq!(
            (host.active, host.reserved, dev.active, dev.reserved),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn photo_boundary_visible_only_adam_resume_and_legacy_compat_bit_exact() {
        if std::env::var_os("PENSIEVE_BOUNDARY_VISIBLE_ADAM_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    concat!(
                        module_path!(),
                        "::photo_boundary_visible_only_adam_resume_and_legacy_compat_bit_exact"
                    )
                    .split_once("::")
                    .unwrap()
                    .1,
                    "--nocapture",
                ])
                .env("PENSIEVE_BOUNDARY_VISIBLE_ADAM_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }
        let source = block_on(GpuSource::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
        drop(preview);

        let (_dir, base_model, views, binding) =
            pensieve_application::pipeline::metal_photo_fixture(16).unwrap();
        // Append one strictly-invisible Gaussian behind all cameras (z = -5.0)
        // alongside the 4 visible Gaussians, with full SH3 (k = 16).
        let sh_count = 16usize;
        let vis_n = base_model.len();
        let total_n = vis_n + 1;
        let mut transforms = base_model.transforms().to_vec();
        let invis_transform = [0.0_f32, 0.0, -5.0, 1.0, 0.0, 0.0, 0.0, -2.0, -2.0, -2.0];
        transforms.extend_from_slice(&invis_transform);
        let mut sh = vec![0.0_f32; total_n * sh_count * 3];
        for i in 0..vis_n {
            let src = &base_model.sh()[i * base_model.sh_count() * 3..][..3];
            sh[i * sh_count * 3..][..3].copy_from_slice(src);
        }
        // Distinct non-zero SH values on the invisible splat to verify bit preservation.
        let invis_sh_offset = vis_n * sh_count * 3;
        sh[invis_sh_offset] = 0.33;
        sh[invis_sh_offset + 1] = -0.17;
        sh[invis_sh_offset + 2] = 0.29;
        sh[invis_sh_offset + 47] = 0.11;
        let mut opacities = base_model.opacity_logits().to_vec();
        let invis_opacity = 0.42_f32;
        opacities.push(invis_opacity);

        let model =
            PackedGaussians::from_parts(total_n, sh_count, transforms, sh, opacities).unwrap();
        let initial = pensieve_application::TrainingConfig::default().rates;
        let steps = 8_u32;
        let interval = 2_u32;
        let schedule = pensieve_engine::retrain::Schedule::with_position_decay(
            pensieve_engine::LearningRates {
                color_rest: initial.color_dc / 10.0,
                ..initial
            },
            steps,
            0.05,
        );

        let mut continuous = brush
            .photo_trainer(binding.run, model.clone().into())
            .unwrap()
            .with_sh_degree_interval(interval)
            .with_visible_only_adam(true);
        let mut cont_gate = continuous
            .step_boundary(&gpu, binding.clone(), &views, schedule)
            .unwrap();
        let mut cont_reports = Vec::with_capacity(steps as usize);
        let mut saved_cuts = Vec::new();
        let cuts = [3_u32, 4_u32];
        for step in 1..=steps {
            cont_gate.begin_step().unwrap();
            let report = cont_gate.finish_step().unwrap();
            cont_gate.flush().unwrap();
            assert_eq!(
                report.visible as usize, vis_n,
                "only the 4 front splats should be visible"
            );
            if cuts.contains(&step) {
                saved_cuts.push((step, cont_gate.capture().unwrap(), report));
            }
            cont_reports.push(report);
        }
        let cont_final = cont_gate.capture().unwrap();
        drop(cont_gate);
        drop(continuous);

        // Verify invisible Gaussian (row `vis_n`) remained bit-for-bit untouched across all 8 steps.
        let invis_t_out = &cont_final.model.transforms()[vis_n * 10..(vis_n + 1) * 10];
        assert_eq!(
            invis_t_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            invis_transform
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        let invis_sh_out = &cont_final.model.sh()[invis_sh_offset..(vis_n + 1) * sh_count * 3];
        assert_eq!(
            invis_sh_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            model.sh()[invis_sh_offset..(vis_n + 1) * sh_count * 3]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            cont_final.model.opacity_logits()[vis_n].to_bits(),
            invis_opacity.to_bits()
        );
        // Invisible Gaussian moments must stay exact zero.
        for v in &cont_final.adam.first[0].values[vis_n * 10..(vis_n + 1) * 10] {
            assert_eq!(v.to_bits(), 0.0_f32.to_bits());
        }
        for v in &cont_final.adam.second[0].values[vis_n * 10..(vis_n + 1) * 10] {
            assert_eq!(v.to_bits(), 0.0_f32.to_bits());
        }
        assert_eq!(
            cont_final.adam.first[2].values[vis_n].to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            cont_final.adam.second[2].values[vis_n].to_bits(),
            0.0_f32.to_bits()
        );

        // Verify N+M resume across mid-degree (cut=3) and exact SH-transition (cut=4) is bit-exact.
        for (cut, snap, cut_report) in saved_cuts {
            let mut resumed = brush
                .photo_trainer(binding.run, model.clone().into())
                .unwrap()
                .with_sh_degree_interval(interval)
                .with_visible_only_adam(true);
            let mut res_gate = resumed
                .step_boundary(&gpu, binding.clone(), &views, schedule)
                .unwrap();
            res_gate.restore(snap, cut_report, None, None).unwrap();
            assert!(res_gate.preview_trainer().unwrap().visible_only_adam());
            for step in (cut + 1)..=steps {
                res_gate.begin_step().unwrap();
                let report = res_gate.finish_step().unwrap();
                res_gate.flush().unwrap();
                assert_eq!(
                    report.loss.to_bits(),
                    cont_reports[step as usize - 1].loss.to_bits(),
                    "loss drift at step={step} cut={cut}"
                );
            }
            let res_final = res_gate.capture().unwrap();
            assert_eq!(
                res_final
                    .model
                    .transforms()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                cont_final
                    .model
                    .transforms()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                res_final
                    .model
                    .sh()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                cont_final
                    .model
                    .sh()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                res_final
                    .model
                    .opacity_logits()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                cont_final
                    .model
                    .opacity_logits()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            for (pa, pb) in res_final
                .adam
                .first
                .iter()
                .chain(&res_final.adam.second)
                .zip(cont_final.adam.first.iter().chain(&cont_final.adam.second))
            {
                assert_eq!(pa.shape, pb.shape);
                assert_eq!(
                    pa.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    pb.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
            drop(res_gate);
            drop(resumed);
        }

        // Legacy dense checkpoint backward compatibility: capture from dense PhotoTrainer
        // at step 2, restore into visible-only PhotoTrainer, and step forward cleanly.
        let mut legacy_dense = brush
            .photo_trainer(binding.run, model.clone().into())
            .unwrap()
            .with_sh_degree_interval(interval);
        let mut dense_gate = legacy_dense
            .step_boundary(&gpu, binding.clone(), &views, schedule)
            .unwrap();
        let mut legacy_snap = None;
        let mut legacy_report = None;
        for step in 1..=2 {
            dense_gate.begin_step().unwrap();
            let report = dense_gate.finish_step().unwrap();
            dense_gate.flush().unwrap();
            if step == 2 {
                legacy_snap = Some(dense_gate.capture().unwrap());
                legacy_report = Some(report);
            }
        }
        drop(dense_gate);
        drop(legacy_dense);

        let mut migrated = brush
            .photo_trainer(binding.run, model.into())
            .unwrap()
            .with_sh_degree_interval(interval)
            .with_visible_only_adam(true);
        let mut mig_gate = migrated
            .step_boundary(&gpu, binding, &views, schedule)
            .unwrap();
        mig_gate
            .restore(legacy_snap.unwrap(), legacy_report.unwrap(), None, None)
            .unwrap();
        mig_gate.begin_step().unwrap();
        let step3 = mig_gate.finish_step().unwrap();
        mig_gate.flush().unwrap();
        assert!(step3.loss.is_finite());
        let after_mig = mig_gate.capture().unwrap();
        assert_eq!(
            after_mig.model.opacity_logits()[vis_n].to_bits(),
            invis_opacity.to_bits()
        );
        drop(mig_gate);
        drop(migrated);

        drop(brush);
        gpu.handles().wait(None).unwrap();
        let host = gpu.asset_store().cpu_ledger().snapshot();
        let dev = gpu.ledger().snapshot();
        assert_eq!(
            (host.active, host.reserved, dev.active, dev.reserved),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn photo_boundary_adaptive_refine_resume_bit_exact() {
        if std::env::var_os("PENSIEVE_BOUNDARY_ADAPTIVE_REFINE_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    concat!(
                        module_path!(),
                        "::photo_boundary_adaptive_refine_resume_bit_exact"
                    )
                    .split_once("::")
                    .unwrap()
                    .1,
                    "--nocapture",
                ])
                .env("PENSIEVE_BOUNDARY_ADAPTIVE_REFINE_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }
        let source = block_on(GpuSource::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
        drop(preview);

        let (_dir, base_model, views, binding) =
            pensieve_application::pipeline::metal_photo_fixture(16).unwrap();
        let sh_count = 16usize;
        let init_n = base_model.len();
        let mut sh = vec![0.0_f32; init_n * sh_count * 3];
        for i in 0..init_n {
            let src = &base_model.sh()[i * base_model.sh_count() * 3..][..3];
            sh[i * sh_count * 3..][..3].copy_from_slice(src);
        }
        let model = PackedGaussians::from_parts(
            init_n,
            sh_count,
            base_model.transforms().to_vec(),
            sh,
            base_model.opacity_logits().to_vec(),
        )
        .unwrap();

        let initial = pensieve_application::TrainingConfig::default().rates;
        let steps = 8_u32;
        let schedule = pensieve_engine::retrain::Schedule::with_position_decay(
            pensieve_engine::LearningRates {
                color_rest: initial.color_dc / 10.0,
                ..initial
            },
            steps,
            0.05,
        );
        let refine_cfg = crate::DensificationConfig {
            enabled: true,
            refine_start: 4,
            refine_every: 4,
            refine_stop: 8,
            growth_grad_threshold: 1e-6,
            split_scale_fraction: 0.01,
            growth_select_fraction: 0.5,
            min_growth_opacity: 0.05,
            max_growth_fraction: 0.5,
            evidence_vis_prior: 4.0,
            prune_opacity_threshold: 0.005,
            max_world_scale_multiplier: 10.0,
            max_screen_radius: 0.5,
            max_splats: 32,
            min_splats: 1,
            adam_prune_fraction: 0.0,
            opacity_reset_every: 0,
            opacity_reset_stop: 0,
            opacity_reset_value: 0.05,
            ssim_weight: crate::DEFAULT_SSIM_WEIGHT,
        };

        // Continuous 8-step run with evidence-guided selective split at steps 4 and 8.
        let mut continuous = brush
            .photo_trainer(binding.run, model.clone().into())
            .unwrap()
            .with_densification(refine_cfg)
            .unwrap()
            .with_sh_degree_interval(2)
            .with_visible_only_adam(true);
        let mut cont_gate = continuous
            .adaptive_step_boundary(&gpu, binding.clone(), &views, schedule)
            .unwrap();
        let mut cont_reports = Vec::with_capacity(steps as usize);
        let mut cut4_snap = None;
        let mut cut4_report = None;
        for step in 1..=steps {
            cont_gate.begin_step().unwrap();
            let report = cont_gate.finish_step().unwrap();
            cont_gate.flush().unwrap();
            if step == 4 {
                cut4_snap = Some(cont_gate.capture().unwrap());
                cut4_report = Some(report);
            }
            cont_reports.push(report);
        }
        let cont_final = cont_gate.capture().unwrap();
        let cont_refines = cont_gate.preview_trainer().unwrap().refine_count();
        assert_eq!(cont_refines, 2, "expected refines at step 4 and step 8");
        assert!(
            cont_final.model.len() > init_n,
            "expected selective split/clone growth across steps 4 and 8"
        );
        drop(cont_gate);
        drop(continuous);

        // N+M resume right at the step-4 refine boundary (where densify_stats reset)
        // and continue across the step-8 refine boundary: must match bit-for-bit.
        let cut4_snap = cut4_snap.unwrap();
        let cut4_report = cut4_report.unwrap();
        let mut resumed = brush
            .photo_trainer(binding.run, cut4_snap.model.clone().into())
            .unwrap()
            .with_densification(refine_cfg)
            .unwrap()
            .with_sh_degree_interval(2)
            .with_visible_only_adam(true);
        let mut res_gate = resumed
            .adaptive_step_boundary(&gpu, binding, &views, schedule)
            .unwrap();
        res_gate
            .restore(cut4_snap, cut4_report, None, None)
            .unwrap();
        assert_eq!(
            res_gate.preview_trainer().unwrap().densification_config(),
            refine_cfg
        );
        for step in 5..=steps {
            res_gate.begin_step().unwrap();
            let report = res_gate.finish_step().unwrap();
            res_gate.flush().unwrap();
            assert_eq!(
                report.loss.to_bits(),
                cont_reports[step as usize - 1].loss.to_bits(),
                "loss drift across refine boundary at step={step}"
            );
        }
        let res_final = res_gate.capture().unwrap();
        assert_eq!(res_final.model.len(), cont_final.model.len());
        assert_eq!(
            res_final
                .model
                .transforms()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            cont_final
                .model
                .transforms()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            res_final
                .model
                .sh()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            cont_final
                .model
                .sh()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            res_final
                .model
                .opacity_logits()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            cont_final
                .model
                .opacity_logits()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        for (pa, pb) in res_final
            .adam
            .first
            .iter()
            .chain(&res_final.adam.second)
            .zip(cont_final.adam.first.iter().chain(&cont_final.adam.second))
        {
            assert_eq!(pa.shape, pb.shape);
            assert_eq!(
                pa.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                pb.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        drop(res_gate);
        drop(resumed);

        drop(brush);
        gpu.handles().wait(None).unwrap();
        let host = gpu.asset_store().cpu_ledger().snapshot();
        let dev = gpu.ledger().snapshot();
        assert_eq!(
            (host.active, host.reserved, dev.active, dev.reserved),
            (0, 0, 0, 0)
        );
    }
}
