//! Immutable runs/<id>/checkpoints/step_<n> directories, reachable only
//! through the project publication pointer. The directory is the index.
//! PCTX remains the adapter format: concatenation is byte-for-byte exact.
use crate::{
    Project,
    ProjectError::{self, Invalid},
    Result, RunConfig, Workflow, records,
    save_generation::{Progress, PublishStep},
};
use pensieve_editor::document::{Document, Scene};
use pensieve_engine::{
    checkpoint::{Binding, Contract, ENGINE, Lineage, Path as TrainingPath, Snapshot, VERSION},
    retrain::Schedule,
};
use pensieve_scene::{
    AssetId, AssetPoints, EditMasks, PointSnapshot, PointVersion, StablePointId, camera::ClipPlanes,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
};

mod directory;
pub(crate) use directory::{initial_versions, pin, stage_entry};

type Hash = [u8; 32];
const FILES: [&str; 3] = ["context.bin", "parameters.bin", "optimizer.bin"];
const MANIFEST: &str = "manifest.json";
const SEAL: &str = "manifest.sha256";

fn encode(v: &impl Serialize) -> Result<Vec<u8>> {
    serde_json::to_vec(v).map_err(|_| Invalid("checkpoint encoding"))
}
fn digest(v: &impl Serialize) -> Result<Hash> {
    Ok(Sha256::digest(encode(v)?).into())
}

/// #176 canonical fingerprint, including decoded masks, held-out views and
/// clipping planes. Recheck the external media against #168 before decoding.
impl crate::Dataset {
    pub fn checkpoint_fingerprint(&self, clip: ClipPlanes) -> Result<Hash> {
        let model = self.reconstruction()?;
        let mut hash = Sha256::new();
        hash.update(encode(model.manifest())?);
        let views = pensieve_io::dataset::synthetic_views(&model, &self.index().root, clip)
            .map_err(|_| Invalid("checkpoint views"))?;
        for view in views {
            hash.update(
                view.decode()
                    .map_err(|_| Invalid("checkpoint media"))?
                    .into_rgba8()
                    .into_raw(),
            );
        }
        hash.update(clip.near().to_le_bytes());
        hash.update(clip.far().to_le_bytes());
        for id in &self.index().sampling.validation {
            hash.update(id.0.to_le_bytes());
        }
        Ok(hash.finalize().into())
    }
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Layout {
    path: u8,
    seed: Option<u64>,
    split_step: Option<u32>,
    end_bits: u64,
    initial_count: u64,
    degree: u32,
    bounds_bits: [[u64; 3]; 2],
    clip_bits: [u64; 2],
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Identity {
    project: String,
    run: String,
    branch: String,
    parent: Option<String>,
    source: Option<(u64, u32, Hash)>,
    dataset: String,
    fingerprint: Hash,
    asset: u64,
    engine: String,
    backend: String,
    version: u32,
    layout: Layout,
    run_sha256: Hash,
    config_sha256: Hash,
}
#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Block {
    file: String,
    length: u64,
    sha256: Hash,
}
#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Index {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    position: Option<Position>,
    identity: Identity,
    step: u32,
    blocks: [Block; 3],
}

/// Editor and published Gaussian paired with this precise training step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Position {
    pub branch: usize,
    pub cursor: usize,
    pub version: PointVersion,
    pub training_step: u32,
    pub sample: u64,
    pub loss_bits: u32,
}

/// Per-run checkpoint health used by the Studio read-only run directory.
/// Healthy steps remain inspectable when another step is damaged.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckpointSummary {
    pub healthy_steps: Vec<u32>,
    pub damaged_steps: Vec<u32>,
    pub exact_resume: bool,
}

/// A checkpoint after the project reader has verified its sealed manifest,
/// block hashes, run configuration and PCTX contract. The payload remains in
/// its original byte representation so the training owner can hand it to the
/// engine's restore adapter without a lossy intermediate format.
#[derive(Clone, Debug)]
pub struct LoadedCheckpoint {
    pub contract: Contract,
    pub clip: ClipPlanes,
    pub position: Option<Position>,
    pub step: u32,
    pub bytes: Vec<u8>,
}

fn check_payload(
    c: &Contract,
    step: u32,
    bytes: &[u8],
    state: Option<&Snapshot>,
) -> Result<[Block; 3]> {
    let parts = c.payload_blocks(step, bytes, state).map_err(|e| {
        use pensieve_engine::checkpoint::Rejection::*;
        Invalid(match e {
            Step => "checkpoint step",
            Branch => "checkpoint branch",
            Dataset => "checkpoint dataset",
            Version => "checkpoint version",
            Engine => "checkpoint engine",
            Backend => "checkpoint backend",
            Configuration => "checkpoint configuration",
            _ => "checkpoint state",
        })
    })?;
    let (data, checksum) = bytes.split_at(bytes.len() - 32);
    if Sha256::digest(data)[..] != *checksum {
        return Err(Invalid("checkpoint payload checksum"));
    }
    Ok(std::array::from_fn(|i| Block {
        file: FILES[i].into(),
        length: parts[i].len() as u64,
        sha256: Sha256::digest(parts[i]).into(),
    }))
}

/// Private fields prevent substituting a different payload after preflight.
pub struct Checkpoint {
    index: Index,
    bytes: Vec<u8>,
}

impl Project {
    fn identity(&self, c: &Contract, clip: ClipPlanes) -> Result<Identity> {
        c.check().map_err(|_| Invalid("checkpoint contract"))?;
        let b = &c.binding;
        let run = b.run.to_string();
        let config = self.run(&run)?.config;
        let data = self.dataset(&config.dataset_id)?;
        if config.max_steps != c.schedule.steps
            || config.rates != c.schedule.initial
            || data
                .manifest()
                .images
                .iter()
                .any(|v| [v.original.width, v.original.height] != config.resolution)
        {
            return Err(Invalid("checkpoint configuration"));
        }
        if !config
            .sample_to_image
            .iter()
            .map(|i| i.0)
            .eq(c.split.iter().copied())
            || data.checkpoint_fingerprint(clip)? != b.dataset
        {
            return Err(Invalid("checkpoint dataset"));
        }
        let source = b
            .lineage
            .as_ref()
            .map(|l| (l.source_run, l.source_step, l.record));
        let retrain = if let Some(parent) = &config.parent_run {
            let r = self
                .load_scene()?
                .and_then(|w| w.workflow.retrain)
                .ok_or(Invalid("checkpoint lineage"))?;
            if r.run != b.run
                || *parent != r.baseline.source_run.to_string()
                || source.map(|(run, step, _)| (run, step))
                    != Some((r.baseline.source_run, r.baseline.step))
                || b.asset == r.baseline.version.asset.0
                || c.initial_count != r.lineage.source_rows.len() as u64
            {
                return Err(Invalid("checkpoint lineage"));
            }
            Some((r, self.run(parent)?.config))
        } else {
            if source.is_some() {
                return Err(Invalid("checkpoint lineage"));
            }
            None
        };
        let run_sha256 = digest(&config)?;
        // A RunStore child binds the verified bake through its sealed record.
        // A root instead starts from the immutable project asset at generation 0.
        let initial = if retrain.is_none() {
            let index = crate::gaussian::manifest(
                &self.root,
                PointVersion {
                    asset: AssetId(b.asset),
                    topology: 0,
                    data: 0,
                },
            )?;
            if index.point_count as u64 != c.initial_count || index.sh_degree != c.degree {
                return Err(Invalid("checkpoint initial asset"));
            }
            Some(digest(&index)?)
        } else {
            None
        };
        let layout = Layout {
            path: c.path as u8,
            seed: c.seed,
            split_step: c.split_step,
            end_bits: c.schedule.position_end.to_bits(),
            initial_count: c.initial_count,
            degree: c.degree,
            bounds_bits: c.bounds.map(|v| v.map(f64::to_bits)),
            clip_bits: [clip.near().to_bits(), clip.far().to_bits()],
        };
        let config_sha256 = digest(&(run_sha256, &retrain, initial, &layout))?;
        Ok(Identity {
            project: self.metadata.project_id.clone(),
            run,
            branch: config.branch,
            parent: config.parent_run,
            source,
            dataset: config.dataset_id,
            fingerprint: b.dataset,
            asset: b.asset,
            engine: c.engine.clone(),
            backend: c.backend.clone(),
            version: VERSION,
            layout,
            run_sha256,
            config_sha256,
        })
    }

    /// The gate and clip come from the resource owner, never the directory.
    pub fn prepare_checkpoint(
        &self,
        c: &Contract,
        clip: ClipPlanes,
        state: &Snapshot,
        bytes: Vec<u8>,
    ) -> Result<Checkpoint> {
        let step = state.manifest.step;
        let identity = self.identity(c, clip)?;
        let blocks = check_payload(c, step, &bytes, Some(state))?;
        Ok(Checkpoint {
            index: Index {
                position: None,
                identity,
                step,
                blocks,
            },
            bytes,
        })
    }

    /// A sealed directory alone (including an orphaned freeze) is not proof
    /// of publication. Readers must have resolved the logical anchor.
    pub fn checkpoint_steps(&self, run: &str) -> Result<Vec<u32>> {
        let config = self.run(run)?.config;
        let steps = directory::steps(self, run)?;
        if !steps.is_empty() && self.entry.is_none() {
            return Err(Invalid("unpublished checkpoint"));
        }
        for &step in &steps {
            directory::read(self, &config, step)?;
        }
        Ok(steps)
    }

    /// Verify each checkpoint independently and retain healthy steps when a
    /// sibling directory is missing, corrupt, or bound to another contract.
    pub fn checkpoint_summary(&self, run: &str) -> Result<CheckpointSummary> {
        let config = self.run(run)?.config;
        let mut summary = CheckpointSummary::default();
        for step in directory::steps(self, run)? {
            match directory::read(self, &config, step) {
                Ok(checkpoint) => match checkpoint.index.identity.contract(&config) {
                    Ok(contract) => {
                        summary.healthy_steps.push(step);
                        summary.exact_resume |= matches!(
                            contract.path,
                            TrainingPath::Internal | TrainingPath::Replacement
                        );
                    }
                    Err(_) => summary.damaged_steps.push(step),
                },
                Err(_) => summary.damaged_steps.push(step),
            }
        }
        if !summary.healthy_steps.is_empty() && self.entry.is_none() {
            return Err(Invalid("unpublished checkpoint"));
        }
        Ok(summary)
    }

    /// None means a valid but absent target. Zero, invalid and damaged
    /// targets are errors. Pass the result to #178 Inputs::restore so only
    /// the privately staged and verified trainer/producer can become live.
    pub fn load_checkpoint(
        &self,
        c: &Contract,
        clip: ClipPlanes,
        step: u32,
    ) -> Result<Option<Vec<u8>>> {
        if step == 0 || step > c.schedule.steps {
            return Err(Invalid("checkpoint step"));
        }
        let expected = self.identity(c, clip)?;
        if !directory::steps(self, &expected.run)?.contains(&step) {
            return Ok(None);
        }
        if self.entry.is_none() {
            return Err(Invalid("unpublished checkpoint"));
        }
        let config = self.run(&expected.run)?.config;
        let Checkpoint { index, bytes } = directory::read(self, &config, step)?;
        index.identity.matches(&expected)?;
        Ok(Some(bytes))
    }

    /// Load a published checkpoint using only its run and step. The sealed
    /// identity supplies the candidate contract, while the project rederives
    /// the expected identity from the live run and media before returning any
    /// payload bytes. This is the UI-safe entry point for exact resume.
    pub fn load_checkpoint_verified(&self, run: &str, step: u32) -> Result<LoadedCheckpoint> {
        if self.entry.is_none() {
            return Err(Invalid("unpublished checkpoint"));
        }
        if step == 0 {
            return Err(Invalid("checkpoint step"));
        }
        let config = self.run(run)?.config;
        let checkpoint = directory::read(self, &config, step)?;
        let contract = checkpoint.index.identity.contract(&config)?;
        let [near, far] = checkpoint
            .index
            .identity
            .layout
            .clip_bits
            .map(f64::from_bits);
        let clip = ClipPlanes::new(near, far).map_err(|_| Invalid("checkpoint clip"))?;
        checkpoint
            .index
            .identity
            .matches(&self.identity(&contract, clip)?)?;
        check_payload(&contract, step, &checkpoint.bytes, None)?;
        Ok(LoadedCheckpoint {
            contract,
            clip,
            position: checkpoint.index.position,
            step,
            bytes: checkpoint.bytes,
        })
    }

    /// Consume this writer. A cancelled freeze or pre-commit failure must
    /// reopen from the anchor, never from the unpublished session base.
    pub fn publish_checkpoint(self, checkpoint: Checkpoint) -> Result<()> {
        self.publish_checkpoint_with(checkpoint, |_| true, |_, _| Ok(()))
    }

    pub fn publish_checkpoint_with(
        self,
        checkpoint: Checkpoint,
        progress: impl FnMut(Progress) -> bool + Send + 'static,
        observe: impl FnMut(PublishStep, &Path) -> io::Result<()>,
    ) -> Result<()> {
        self.check_publication(&checkpoint)?;
        let (document, workflow) = match self.load_scene()? {
            Some(ws) => (ws.document, ws.workflow),
            None => (
                Document::new(Scene::default(), []).map_err(Invalid)?,
                Workflow::default(),
            ),
        };
        let mut session = self.into_save_session(document, workflow)?;
        session.checkpoint = Some(Arc::new(checkpoint));
        session.start(1, progress)?;
        let receipt = session.finish()?;
        session.publish_with(&receipt, observe)
    }
}

/// A verified optimizer payload and its one matching immutable scene asset.
pub struct TrainingFrame {
    checkpoint: Checkpoint,
    points: Arc<AssetPoints>,
    report: pensieve_engine::StepReport,
}
impl TrainingFrame {
    pub fn points(&self) -> &Arc<AssetPoints> {
        &self.points
    }
}

impl Project {
    pub fn training_frame(
        &self,
        c: &Contract,
        clip: ClipPlanes,
        state: Snapshot,
        report: pensieve_engine::StepReport,
        bytes: Vec<u8>,
    ) -> Result<TrainingFrame> {
        let checkpoint = self.prepare_checkpoint(c, clip, &state, bytes)?;
        let m = state.manifest;
        let version = PointVersion {
            asset: AssetId(c.binding.asset),
            topology: m.topology,
            data: m.data,
        };
        let ids: Vec<_> = m.ids.into_iter().map(StablePointId).collect();
        let points = Arc::new(
            AssetPoints::restore(PointSnapshot {
                version,
                last_issued: m.last_issued,
                parents: ids
                    .iter()
                    .map(|id| {
                        if id.0 > c.initial_count {
                            m.split_parent.map(StablePointId)
                        } else {
                            None
                        }
                    })
                    .collect(),
                attributes: vec![Default::default(); ids.len()],
                masks: EditMasks::new(ids.len()).map_err(|_| Invalid("training asset"))?,
                ids,
                parameters: state.model,
            })
            .map_err(|_| Invalid("training asset"))?,
        );
        Ok(TrainingFrame {
            checkpoint,
            points,
            report,
        })
    }

    fn check_publication(&self, checkpoint: &Checkpoint) -> Result<()> {
        let id = &checkpoint.index.identity;
        let run = self.run(&id.run)?;
        if run
            .metrics
            .last()
            .is_some_and(|metric| metric.step >= run.config.max_steps)
        {
            return Err(Invalid("archived run requires a derived branch"));
        }
        let config = run.config;
        let [near, far] = id.layout.clip_bits.map(f64::from_bits);
        let clip = ClipPlanes::new(near, far).map_err(|_| Invalid("checkpoint clip"))?;
        id.matches(&self.identity(&id.contract(&config)?, clip)?)?;
        let steps = directory::steps(self, &id.run)?;
        if steps.contains(&checkpoint.index.step) {
            return Err(Invalid("checkpoint already exists"));
        }
        if let Some(&old) = steps.first()
            && let Ok(existing) = directory::read(self, &config, old)
        {
            existing.index.identity.matches(id)?;
        }
        Ok(())
    }

    /// Compare the fixed #162 source against the selected #179 payload,
    /// including Adam and refinement statistics. Before a scheduled replacement
    /// the internal trainer performs ordinary fixed steps. This comparison
    /// never authorizes restoring one contract into another trainer.
    pub fn verify_edit_source(&self, mut source: Snapshot, clip: ClipPlanes) -> Result<()> {
        let m = &mut source.manifest;
        let run = m.contract.binding.run.to_string();
        let config = self.run(&run)?.config;
        if self.entry.is_none() || m.topology != 0 || config.parent_run.is_some() {
            return Err(Invalid("expected published fixed source"));
        }
        let Checkpoint { index, bytes } = directory::read(self, &config, m.step)?;
        let expected = index.identity.contract(&config)?;
        if expected.path == TrainingPath::Replacement
            && m.contract.path == TrainingPath::Internal
            && expected.split_step.is_some_and(|s| s > m.step)
        {
            m.contract.path = expected.path;
            m.contract.split_step = expected.split_step;
        }
        index.identity.matches(&self.identity(&m.contract, clip)?)?;
        check_payload(&expected, m.step, &bytes, Some(&source))?;
        Ok(())
    }

    pub fn checkpoint_position(&self, run: &str, step: u32) -> Result<Position> {
        if self.entry.is_none() || step == 0 {
            return Err(Invalid("unpublished checkpoint"));
        }
        let index = directory::read(self, &self.run(run)?.config, step)?.index;
        let pos = index.position.ok_or(Invalid("no editor position"))?;
        if pos.training_step != step || pos.version.asset.0 != index.identity.asset {
            return Err(Invalid("checkpoint position"));
        }
        self.gaussian_asset(pos.version)?;
        Ok(pos)
    }

    /// Queue editor, training payload and output asset for a single stamped
    /// publication through the application save coordinator.
    pub fn training_session(
        self,
        frame: TrainingFrame,
        document: Document,
        workflow: Workflow,
        detached_from: Option<u32>,
    ) -> Result<crate::save_generation::SaveSession> {
        let TrainingFrame {
            mut checkpoint,
            points,
            report,
        } = frame;
        self.check_publication(&checkpoint)?;
        let version = points.version();
        if report.step != checkpoint.index.step
            || version.asset.0 != checkpoint.index.identity.asset
        {
            return Err(Invalid("checkpoint position"));
        }
        let id = &checkpoint.index.identity;
        let (branch, cursor) = if let Some(step) = detached_from {
            // Preserve the active edit branch, even when publishing a new
            // historical parent step. No live edit can enter that training.
            if workflow
                .retrain
                .as_ref()
                .is_none_or(|r| r.baseline.source_run.to_string() != id.run)
            {
                return Err(Invalid("not the sealed parent"));
            }
            let pos = self.checkpoint_position(&id.run, step)?;
            (pos.branch, pos.cursor)
        } else {
            if workflow.active_run.as_ref() != Some(&id.run) {
                return Err(Invalid("wrong active run"));
            }
            (document.history().branch, document.history().cursor)
        };
        checkpoint.index.position = Some(Position {
            branch,
            cursor,
            version,
            training_step: report.step,
            sample: report.sample.0,
            loss_bits: report.loss.to_bits(),
        });
        let prior = self
            .gaussian_versions()?
            .into_iter()
            .filter(|v| v.asset == version.asset)
            .max_by_key(|v| v.data);
        let mut session = self.into_save_session(document, workflow)?;
        session.queue_asset(
            points,
            crate::AssetLineage {
                parent_version: prior,
                sources: vec![],
            },
            65536,
        )?;
        session.checkpoint = Some(Arc::new(checkpoint));
        Ok(session)
    }
}
