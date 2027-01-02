//! Append-only fixed-topology runs. A directory is the catalog entry. The
//! baked asset, lineage and seal become visible in one no-replace rename.
mod checkpoint;
use crate::{
    TrainingConfig,
    delivery::{self, Error, Format},
    editing::{EditError, EditFrame, EditKind, EditLease, EditScheduler, EditSnapshot},
    offline_eval::parameter_digest,
};
use pensieve_brush::{BrushViewer, FixedTrainer};
use pensieve_core::{AssetId, Cancellation, TrainingRunId};
use pensieve_engine::{
    HostBatch, LearningRates, PackedGaussians, StepError, StepReport, TrainingSample,
    retrain::{Checkpoint, Schedule, StepInput},
};
use pensieve_gpu::{Allocation, Gpu};
use pensieve_io::delivery::{decode_bake, encode_bake};
use pensieve_scene::{AssetPoints, PointVersion, camera::Camera, modifiers::ModifierEvaluator};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn training_error(error: StepError) -> Error {
    if error == StepError::DeviceLost {
        return "GPU device lost, reopen the project or restart the GPU session".into();
    }
    format!("training state: {error:?}").into()
}

fn checkpoint_staging_bytes(record: &Record) -> Result<u64, Error> {
    let body = 37u64
        .checked_add(
            6u64.checked_mul(record.sh_count as u64)
                .ok_or("checkpoint size overflow")?,
        )
        .ok_or("checkpoint size overflow")?;
    (record.points as u64)
        .checked_mul(body)
        .and_then(|bytes| bytes.checked_mul(4))
        .and_then(|bytes| bytes.checked_add(68))
        .ok_or_else(|| "checkpoint size overflow".into())
}

fn read(path: &Path) -> Result<Vec<u8>, Error> {
    if !path.symlink_metadata()?.is_file() {
        return Err("expected regular run file".into());
    }
    Ok(fs::read(path)?)
}
fn write(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let mut f = File::create_new(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Baseline {
    pub source_run: u64,
    pub source_record_sha256: String,
    pub checkpoint_sha256: String,
    pub version: PointVersion,
    pub parameter_sha256: String,
    pub ids_sha256: [u8; 32],
    pub step: u32,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Lineage {
    pub baseline_sha256: String,
    pub history_version: u64,
    pub history_cursor: usize,
    pub history_sha256: String,
    pub stack_sha256: String,
    pub bake_sha256: String,
    pub mapping_sha256: String,
    pub source_rows: Vec<usize>,
}

#[derive(Serialize, Deserialize, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Record {
    schema: u32,
    pub run: u64,
    pub asset: u64,
    pub points: usize,
    pub sh_count: usize,
    pub asset_sha256: String,
    pub lineage: Option<Lineage>,
    steps: u32,
    // Preserve the exact binary64 schedule across JSON round trips.
    rate_bits: [u64; 7],
}

impl Record {
    pub fn schedule(&self) -> Schedule {
        let [
            position,
            rotation,
            scale,
            color_dc,
            color_rest,
            opacity,
            position_end,
        ] = self.rate_bits.map(f64::from_bits);
        Schedule {
            initial: LearningRates {
                position,
                rotation,
                scale,
                color_dc,
                color_rest,
                opacity,
            },
            position_end,
            steps: self.steps,
        }
    }
}

/// Editor port. Read the live bound history in one borrow, including redo
/// payloads. Callers cannot supply a precomputed bake, hash or mapping.
pub trait RetrainHistory {
    fn lease(&self) -> EditLease;
    fn snapshot(&self) -> &EditSnapshot;
    fn stack(&self) -> &ModifierEvaluator;
    fn version(&self) -> u64;
    fn cursor(&self) -> usize;
    fn write_history(&self, out: &mut dyn Write) -> Result<(), Error>;
}

pub fn history_sha256(history: &impl RetrainHistory) -> Result<String, Error> {
    let mut hash = Sha256::new();
    history.write_history(&mut hash)?;
    serde_json::to_writer(&mut hash, history.stack().nodes())?;
    Ok(format!("{:x}", hash.finalize()))
}

#[derive(Clone, Copy)]
pub struct Destination {
    pub run: TrainingRunId,
    pub asset: AssetId,
    pub schedule: Schedule,
}

pub struct RunStore<'a> {
    root: PathBuf,
    _lock: File,
    publication: std::sync::Mutex<()>,
    gpu: &'a Gpu,
    brush: &'a BrushViewer,
}

/// A live branch owns its verified resident source. Serialized lineage
/// and detached baseline metadata are deliberately non-owning.
pub struct LineageSource {
    baseline: Baseline,
    _pin: pensieve_gpu::AssetPin,
}

impl LineageSource {
    pub fn baseline(&self) -> &Baseline {
        &self.baseline
    }
}

pub struct Run<'a> {
    source: Option<LineageSource>,
    locked: bool,
    store: &'a RunStore<'a>,
    record: Record,
    trainer: FixedTrainer,
}

pub struct RunEdit<'a> {
    run: &'a Run<'a>,
    scheduler: EditScheduler<(), (), ()>,
    _host: Allocation,
}

impl<'a> RunStore<'a> {
    /// Open a dedicated, existing training directory under the project.
    pub fn open(root: &Path, gpu: &'a Gpu, brush: &'a BrushViewer) -> Result<Self, Error> {
        if !root.symlink_metadata()?.is_dir() {
            return Err("invalid training root".into());
        }
        let root = root.canonicalize()?;
        let lock = File::open(&root)?;
        lock.try_lock()?;
        Ok(Self {
            root,
            _lock: lock,
            publication: Default::default(),
            gpu,
            brush,
        })
    }

    pub fn resources(&self) -> (&Path, &Gpu, &BrushViewer) {
        (&self.root, self.gpu, self.brush)
    }

    pub fn path(&self, id: TrainingRunId) -> PathBuf {
        self.root.join(format!("run-{}", id.0))
    }

    pub fn record(&self, id: TrainingRunId) -> Result<Record, Error> {
        let dir = self.path(id);
        if !dir.symlink_metadata()?.is_dir() {
            return Err("invalid run directory".into());
        }
        let bytes = read(&dir.join("run.json"))?;
        if read(&dir.join("run.sha256"))? != sha(&bytes).as_bytes() {
            return Err("invalid run record digest".into());
        }
        let record: Record = serde_json::from_slice(&bytes)?;
        if record.schema != 1
            || record.run != id.0
            || record.points == 0
            || !matches!(record.sh_count, 1 | 4 | 9 | 16 | 25)
        {
            return Err("invalid run identity or layout".into());
        }
        record.schedule().rates(0).map_err(training_error)?;
        Ok(record)
    }

    fn asset(&self, record: &Record) -> Result<PackedGaussians, Error> {
        let path = self.path(TrainingRunId(record.run));
        let model = if let Some(info) = &record.lineage {
            let bake = path.join("bake");
            if !bake.symlink_metadata()?.is_dir() {
                return Err("invalid bake directory".into());
            }
            let (points, meta) = delivery::reopen(&bake, AssetId(record.asset))?;
            if meta.lineage_sha256 != info.bake_sha256
                || meta.stack_sha256 != info.stack_sha256
                || mapping_digest(&info.source_rows, &meta.source_stable_ids)?
                    != info.mapping_sha256
                || info.source_rows.len() != record.points
                || meta.model_sha256 != record.asset_sha256
            {
                return Err("invalid bake lineage".into());
            }
            points.parameters().clone()
        } else {
            let bytes = read(&path.join("asset.f32"))?;
            if sha(&bytes) != record.asset_sha256 {
                return Err("invalid initial asset digest".into());
            }
            decode_bake(&bytes, record.points, record.sh_count)?
        };
        if model.len() != record.points || model.sh_count() != record.sh_count {
            return Err("wrong asset layout".into());
        }
        delivery::validate_model(&model)?;
        Ok(model)
    }

    pub fn verify_baseline(&self, id: TrainingRunId) -> Result<Baseline, Error> {
        let record = self.record(id)?;
        let lineage = record.lineage.as_ref().ok_or("run has no parent")?;
        let bytes = read(&self.path(id).join("baseline.json"))?;
        if sha(&bytes) != lineage.baseline_sha256 {
            return Err("broken baseline seal".into());
        }
        let seal: Baseline = serde_json::from_slice(&bytes)?;
        let parent = TrainingRunId(seal.source_run);
        let source = self.record(parent)?;
        if parent == id
            || source.asset == record.asset
            || sha(&read(&self.path(parent).join("run.json"))?) != seal.source_record_sha256
        {
            return Err("source record changed".into());
        }
        self.asset(&source)?;
        let (state, digest) = checkpoint::load(&self.path(parent), &source, seal.step)?;
        let points = AssetPoints::trained(AssetId(source.asset), state.model, seal.step)
            .map_err(|_| "invalid source asset")?;
        let bake = self.path(id).join("bake");
        if !bake.symlink_metadata()?.is_dir() {
            return Err("invalid bake directory".into());
        }
        let (_, meta) = delivery::reopen(&bake, AssetId(record.asset))?;
        if digest != seal.checkpoint_sha256
            || seal.version != points.version()
            || meta.source != seal.version
            || parameter_digest(points.parameters()) != seal.parameter_sha256
            || id_digest(&points)? != seal.ids_sha256
            || meta.lineage_sha256 != lineage.bake_sha256
            || mapping_digest(&lineage.source_rows, &meta.source_stable_ids)?
                != lineage.mapping_sha256
            || lineage.source_rows.len() != meta.source_stable_ids.len()
            || lineage
                .source_rows
                .iter()
                .zip(meta.source_stable_ids)
                .any(|(&row, id)| points.point_at(seal.version, row).map(|p| p.id) != Ok(id))
        {
            return Err("source checkpoint or mapping changed".into());
        }
        Ok(seal)
    }

    /// Resolve the sealed step explicitly, even when the source has since advanced.
    pub fn resume_baseline(&self, branch: TrainingRunId) -> Result<Run<'_>, Error> {
        let seal = self.verify_baseline(branch)?;
        self.restore(TrainingRunId(seal.source_run), seal.step)
    }

    fn resident(
        &self,
        seal: &Baseline,
    ) -> Result<Option<std::sync::Arc<pensieve_gpu::HostPoints>>, Error> {
        let Some(host) = self.gpu.asset_store().get(seal.version.asset) else {
            return Ok(None);
        };
        let points = host.points();
        if points.version() != seal.version {
            return Ok(None);
        }
        if parameter_digest(points.parameters()) != seal.parameter_sha256
            || id_digest(points)? != seal.ids_sha256
        {
            return Err("resident source conflicts with sealed version".into());
        }
        Ok(Some(host))
    }

    fn pin_source(&self, baseline: Baseline) -> Result<Option<LineageSource>, Error> {
        let Some(host) = self.resident(&baseline)? else {
            return Ok(None);
        };
        Ok(Some(LineageSource {
            baseline,
            _pin: host.pin(pensieve_gpu::Holder::Lineage)?,
        }))
    }

    pub fn restore(&self, id: TrainingRunId, step: u32) -> Result<Run<'_>, Error> {
        let record = self.record(id)?;
        let model = self.asset(&record)?;
        // A cold branch has no resident source pin, but its verified lineage
        // still locks the source checkpoint. Keep the two states distinct so
        // restore cannot silently turn a sealed branch into an editable one.
        let baseline = record
            .lineage
            .is_some()
            .then(|| self.verify_baseline(id))
            .transpose()?;
        let source = match baseline.as_ref() {
            Some(baseline) => self.pin_source(baseline.clone())?,
            None => None,
        };
        let trainer = if step == 0 {
            self.brush.fixed_trainer(model, record.schedule())?
        } else {
            let (state, _) = checkpoint::load(&self.path(id), &record, step)?;
            self.brush.restore_fixed(state, record.schedule())?
        };
        Ok(Run {
            locked: record.lineage.is_some(),
            source,
            store: self,
            record,
            trainer,
        })
    }

    fn stage(&self, dest: Destination) -> Result<tempfile::TempDir, Error> {
        dest.schedule.rates(0).map_err(training_error)?;
        TrainingConfig {
            rates: dest.schedule.initial,
            max_steps: dest.schedule.steps,
            ..Default::default()
        }
        .validate()
        .map_err(|_| "invalid training schedule")?;
        if self.gpu.asset_status(dest.asset).is_ok() {
            return Err("asset already resident".into());
        }
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let name = entry.file_name();
            if let Some(id) = name
                .to_str()
                .and_then(|s| s.strip_prefix("run-"))
                .and_then(|s| s.parse().ok())
                && (TrainingRunId(id) == dest.run
                    || self.record(TrainingRunId(id))?.asset == dest.asset.0)
            {
                return Err("run or asset collision".into());
            }
        }
        Ok(tempfile::Builder::new()
            .prefix(".branch-")
            .tempdir_in(&self.root)?)
    }

    pub fn create(&self, dest: Destination, model: PackedGaussians) -> Result<Run<'_>, Error> {
        let _guard = self.publication.lock().map_err(|_| "publication failed")?;
        let stage = self.stage(dest)?;
        let mut bytes = Vec::new();
        encode_bake(&model, &mut bytes)?;
        write(&stage.path().join("asset.f32"), &bytes)?;
        self.publish(stage, dest, model, sha(&bytes), None)
    }

    fn publish(
        &self,
        stage: tempfile::TempDir,
        dest: Destination,
        model: PackedGaussians,
        asset_sha256: String,
        branch: Option<(Lineage, Baseline)>,
    ) -> Result<Run<'_>, Error> {
        delivery::validate_model(&model)?;
        let (lineage, source) = match branch {
            Some((lineage, baseline)) => (Some(lineage), self.pin_source(baseline)?),
            None => (None, None),
        };
        let locked = lineage.is_some();
        let r = dest.schedule.initial;
        let record = Record {
            schema: 1,
            run: dest.run.0,
            asset: dest.asset.0,
            points: model.len(),
            sh_count: model.sh_count(),
            asset_sha256,
            lineage,
            steps: dest.schedule.steps,
            rate_bits: [
                r.position,
                r.rotation,
                r.scale,
                r.color_dc,
                r.color_rest,
                r.opacity,
                dest.schedule.position_end,
            ]
            .map(f64::to_bits),
        };
        let bytes = serde_json::to_vec(&record)?;
        write(&stage.path().join("run.json"), &bytes)?;
        write(&stage.path().join("run.sha256"), sha(&bytes).as_bytes())?;
        let trainer = self.brush.fixed_trainer(model, dest.schedule)?;
        File::open(stage.path())?.sync_all()?;
        delivery::commit(stage.path(), &self.path(dest.run))?;
        let _ = stage.keep();
        Ok(Run {
            locked,
            source,
            store: self,
            record,
            trainer,
        })
    }
}

fn id_digest(points: &AssetPoints) -> Result<[u8; 32], Error> {
    let mut ids = Sha256::new();
    for row in 0..points.parameters().len() {
        let point = points
            .point_at(points.version(), row)
            .map_err(|_| "missing source id")?;
        ids.update(point.id.0.to_le_bytes());
    }
    Ok(ids.finalize().into())
}

fn mapping_digest(rows: &[usize], ids: &[pensieve_scene::StablePointId]) -> Result<String, Error> {
    Ok(sha(&serde_json::to_vec(&(rows, ids))?))
}

impl<'a> Run<'a> {
    /// Keep a verified source available after closing the trainer and store.
    pub fn into_lineage_source(self) -> Option<LineageSource> {
        self.source
    }

    /// Borrow the same catalog and device that own this resident trainer.
    pub fn store(&self) -> &RunStore<'a> {
        self.store
    }

    pub fn record(&self) -> &Record {
        &self.record
    }

    /// Whether this run has a verified source lock. Resident branches also
    /// carry a lineage pin, while a cold branch retains the sealed manifest
    /// lock and its immutable checkpoint identity.
    pub fn source_locked(&self) -> bool {
        self.locked || self.source.is_some()
    }

    /// Digest of the immutable run manifest used by branch lineage checks.
    pub fn record_sha256(&self) -> Result<String, Error> {
        let path = self.validated_path()?;
        Ok(sha(&read(&path.join("run.json"))?))
    }
    /// Opt in at the start of a run. The dataset owner supplies its immutable
    /// input digest. Resolve the branch exclusively from the verified store.
    pub fn step_boundary<'b>(
        &'b mut self,
        dataset: [u8; 32],
        stream: &'b mut crate::dataset::Prefetch,
    ) -> Result<pensieve_brush::StepBoundary<'b>, Error> {
        let binding = self.verified_binding(dataset)?;
        self.trainer
            .step_boundary(self.store.gpu, binding, stream)
            .map_err(|e| format!("step boundary: {e:?}").into())
    }

    /// Consume the verified branch so a repacked trainer cannot subsequently
    /// be saved as a legacy fixed-topology Run. Keep the source pinned until
    /// the boundary and its producer have been dropped.
    #[cfg(feature = "internal-training")]
    pub fn with_replacement<T>(
        mut self,
        dataset: [u8; 32],
        stream: crate::dataset::Prefetch,
        step: u32,
        train: impl FnOnce(pensieve_brush::StepBoundary<'_>) -> T,
    ) -> Result<T, Error> {
        let binding = self.verified_binding(dataset)?;
        let source = self.source.as_ref().ok_or("missing resident lineage")?;
        let seal = source.baseline();
        let original = self
            .store
            .asset(&self.store.record(TrainingRunId(seal.source_run))?)?;
        let gate = self
            .trainer
            .synthetic_replacement_boundary(
                self.store.gpu,
                binding,
                Box::new(stream),
                step,
                Some(original),
            )
            .map_err(|e| format!("replacement boundary: {e:?}"))?;
        Ok(train(gate))
    }

    fn verified_binding(
        &self,
        dataset: [u8; 32],
    ) -> Result<pensieve_engine::checkpoint::Binding, Error> {
        use pensieve_engine::checkpoint::{Binding, Lineage};
        self.validated_path()?;
        let run = self.record.run;
        let lineage = if self.record.lineage.is_some() {
            let seal = self.store.verify_baseline(TrainingRunId(run))?;
            Some(Lineage {
                source_run: seal.source_run,
                source_step: seal.step,
                record: Sha256::digest(serde_json::to_vec(&self.record)?).into(),
            })
        } else {
            None
        };
        Ok(Binding {
            dataset,
            run,
            asset: self.record.asset,
            lineage,
        })
    }

    pub fn trainer(&self) -> &FixedTrainer {
        &self.trainer
    }
    pub fn step(
        &mut self,
        sample: TrainingSample,
        batch: &dyn HostBatch<Camera>,
    ) -> Result<StepReport, Error> {
        use pensieve_engine::TrainingStep;
        self.trainer.step(sample, batch).map_err(training_error)
    }
    pub fn audited_step(
        &mut self,
        sample: TrainingSample,
        batch: &dyn HostBatch<Camera>,
    ) -> Result<(StepReport, StepInput), Error> {
        self.trainer
            .audited_step(sample, batch)
            .map_err(training_error)
    }
    fn validated_path(&self) -> Result<PathBuf, Error> {
        let id = TrainingRunId(self.record.run);
        if self.store.record(id)? != self.record {
            return Err("run changed".into());
        }
        Ok(self.store.path(id))
    }

    /// Fingerprint the resident parameters, optimizer and statistics without publishing a file.
    pub fn checkpoint_sha256(&self) -> Result<String, Error> {
        let state = self.trainer.checkpoint().map_err(training_error)?;
        Ok(sha(&checkpoint::encode(&self.record, &state)?))
    }

    pub fn save(&self) -> Result<String, Error> {
        let path = self.validated_path()?;
        let state = self.trainer.checkpoint().map_err(training_error)?;
        let staging_bytes = checkpoint_staging_bytes(&self.record)?;
        let _staging = self
            .store
            .gpu
            .asset_store()
            .cpu_ledger()
            .reserve_kind(pensieve_gpu::AllocationKind::SaveStaging, staging_bytes)?
            .commit_checked()?;
        let bytes = checkpoint::encode(&self.record, &state)?;
        let mut stage = tempfile::NamedTempFile::new_in(&path)?;
        stage.write_all(&bytes)?;
        stage.as_file().sync_all()?;
        // A PersistError owns the temporary file. Drop it here even if the
        // caller retains the returned diagnostic for the lifetime of the run.
        stage
            .persist_noclobber(path.join(format!("step-{}.bin", state.completed)))
            .map_err(|e| e.error)?;
        Ok(sha(&bytes))
    }

    fn baseline(&self) -> Result<(Baseline, AssetPoints), Error> {
        let path = self.validated_path()?;
        let state = self.trainer.checkpoint().map_err(training_error)?;
        let step = state.completed;
        let bytes = checkpoint::encode(&self.record, &state)?;
        if bytes != read(&path.join(format!("step-{step}.bin")))? {
            return Err("resident checkpoint mismatch".into());
        }
        self.store.asset(&self.record)?;
        if self.record.lineage.is_some() {
            self.store.verify_baseline(TrainingRunId(self.record.run))?;
        }
        let points = AssetPoints::trained(AssetId(self.record.asset), state.model, step)
            .map_err(|_| "invalid source")?;
        let baseline = Baseline {
            source_run: self.record.run,
            source_record_sha256: sha(&read(&path.join("run.json"))?),
            checkpoint_sha256: sha(&bytes),
            step,
            version: points.version(),
            parameter_sha256: parameter_digest(points.parameters()),
            ids_sha256: id_digest(&points)?,
        };
        Ok((baseline, points))
    }

    /// The shared borrow pins the resident training state until the editor
    /// closes. No optimizer tensor is ever handed to the edit scheduler.
    pub fn edit(&self) -> Result<RunEdit<'_>, Error> {
        let (seal, points) = self.baseline()?;
        let model = points.parameters();
        let host = self.store.gpu.asset_store().cpu_ledger().reserve_kind(
            pensieve_gpu::AllocationKind::Parameters,
            (model.len() * (11 + 3 * model.sh_count()) * 4) as u64,
        )?;

        let schedule = self.record.schedule();
        let config = TrainingConfig {
            max_steps: schedule.steps,
            rates: schedule.initial,
            ..Default::default()
        };
        let source = self
            .store
            .resident(&seal)?
            .as_ref()
            .map(std::sync::Arc::downgrade);
        let scheduler = EditScheduler::checkpoint_view(config, points, seal.step, source)?;
        Ok(RunEdit {
            run: self,
            scheduler,
            _host: host.commit(),
        })
    }
}

impl<'a> RunEdit<'a> {
    pub fn scheduler(&self) -> &EditScheduler<(), (), ()> {
        &self.scheduler
    }
    pub fn pause(&mut self) -> Result<crate::editing::PauseRequest, Error> {
        let request = self.scheduler.request_edit(EditKind::Select)?;
        if let Err(error) = self.scheduler.confirm_pause(request) {
            if matches!(error, EditError::InFlight) {
                return Ok(request);
            }
            self.scheduler.cancel_request(request)?;
            return Err(error.into());
        }
        Ok(request)
    }
    pub fn poll_pause(&mut self, request: crate::editing::PauseRequest) -> Result<bool, Error> {
        Ok(self.scheduler.poll_pause(request)?.is_some())
    }
    pub fn cancel_pause(&mut self, request: crate::editing::PauseRequest) -> Result<(), Error> {
        Ok(self.scheduler.cancel_request(request)?)
    }
    pub fn acquire(
        &mut self,
        request: crate::editing::PauseRequest,
    ) -> Result<(EditLease, EditFrame), Error> {
        let lease = self.scheduler.acquire(request)?;
        match self.scheduler.preview() {
            Ok(frame) => Ok((lease, frame)),
            Err(error) => {
                self.scheduler.release(lease)?;
                Err(error.into())
            }
        }
    }
    pub fn lock(&mut self) -> Result<(EditLease, EditFrame), Error> {
        let request = self.pause()?;
        self.acquire(request)
    }
    pub fn preview(&mut self) -> Result<EditFrame, Error> {
        Ok(self.scheduler.preview()?)
    }
    pub fn unlock_completed(
        &mut self,
        lease: EditLease,
        frame: &EditFrame,
    ) -> Result<crate::editing::PauseRequest, Error> {
        Ok(self.scheduler.unlock_completed(lease, frame)?)
    }
    pub fn release(&mut self, lease: EditLease) -> Result<(), Error> {
        Ok(self.scheduler.release(lease)?)
    }

    pub fn branch(
        &self,
        source: TrainingRunId,
        lease: EditLease,
        frame: &EditFrame,
        history: &impl RetrainHistory,
        dest: Destination,
        cancel: &Cancellation,
    ) -> Result<Run<'a>, Error> {
        cancel.check()?;
        self.scheduler.validate_result(lease, frame)?;
        let snapshot = &frame.snapshot;
        let store = self.run.store;
        if store.record(source)? != self.run.record
            || history.lease() != lease
            || history.snapshot() != snapshot
            || history.stack().source_version() != snapshot.point_version
        {
            return Err("wrong source run or edit history".into());
        }
        let (seal, _) = self.run.baseline()?;
        if seal.step != snapshot.training_step
            || seal.version != snapshot.point_version
            || seal.ids_sha256 != snapshot.id_digest
            || seal.parameter_sha256 != snapshot.parameter_digest
        {
            return Err("source version mismatch".into());
        }
        let points = self.scheduler.points()?;
        let mut stack = history.stack().clone();
        let scene = stack.evaluate(points)?;
        let _guard = store.publication.lock().map_err(|_| "publication failed")?;
        let stage = store.stage(dest)?;
        let bake = stage.path().join("bake");
        let meta = delivery::deliver(
            points,
            &stack,
            &scene,
            Format::Bake {
                asset: dest.asset.0,
                mode: pensieve_io::delivery::BakeMode::CompactLogicalDeleted,
            },
            &bake,
            cancel,
        )?;
        File::open(&bake)?.sync_all()?;
        let (initial, reopened) = delivery::reopen(&bake, dest.asset)?;
        if meta != reopened {
            return Err("bake changed during publication".into());
        }
        let rows: Vec<_> = (0..scene.ids().len())
            .filter(|&i| scene.is_visible(i))
            .collect();
        if !rows
            .iter()
            .map(|&i| scene.ids()[i])
            .eq(meta.source_stable_ids.iter().copied())
        {
            return Err("invalid source mapping".into());
        }
        let baseline = serde_json::to_vec(&seal)?;
        write(&stage.path().join("baseline.json"), &baseline)?;
        let lineage = Lineage {
            baseline_sha256: sha(&baseline),
            history_version: history.version(),
            history_cursor: history.cursor(),
            history_sha256: history_sha256(history)?,
            stack_sha256: meta.stack_sha256,
            bake_sha256: meta.lineage_sha256,
            mapping_sha256: mapping_digest(&rows, &meta.source_stable_ids)?,
            source_rows: rows,
        };
        cancel.check()?;
        store.publish(
            stage,
            dest,
            initial.parameters().clone(),
            meta.model_sha256,
            Some((lineage, seal)),
        )
    }
}
