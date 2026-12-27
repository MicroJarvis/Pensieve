//! Bind the session's last committed worker step to the exact model drawn by Brush.
use super::{EvaluationError, HeldOutRenderer, ModelSnapshot, RenderedFrame};
use crate::{EngineWorker, TrainingSession, TrainingWorker};
use pensieve_brush::BrushViewer;
use pensieve_engine::{CommittedModel, ModelRevision, PackedGaussians, refinement::Version};
use pensieve_gpu::Gpu;
use pensieve_io::dataset::View;
use pensieve_scene::{AssetId, AssetPoints, PointVersion};
use pensieve_viewport::ModelRequest;
use sha2::{Digest, Sha256};

/// Read-only access to the worker's committed rows and optimizer state.
/// The session owns the step number and revision, not the evaluation request.
pub trait EvaluationModel: TrainingWorker {
    fn points(&self) -> &AssetPoints;
    fn optimizer_generation(&self) -> u64;
}

/// Adapter for workers with scene rows and engines with an optional
/// read-only model port. The session supplies the committed revision.
pub trait EvaluationSource: TrainingWorker {
    fn model_at(&self, revision: ModelRevision) -> Option<CommittedModel<'_>>;
}

impl<W: EvaluationModel> EvaluationSource for W {
    fn model_at(&self, revision: ModelRevision) -> Option<CommittedModel<'_>> {
        let points = self.points();
        let version = points.version();
        Some(CommittedModel {
            revision,
            version: Version {
                asset: version.asset.0,
                topology: version.topology,
                data: version.data,
            },
            optimizer_generation: self.optimizer_generation(),
            parameters: points.parameters(),
        })
    }
}

impl EvaluationSource for EngineWorker {
    fn model_at(&self, revision: ModelRevision) -> Option<CommittedModel<'_>> {
        self.engine()
            .committed_model()
            .filter(|model| model.revision == revision)
    }
}

pub(crate) fn digest(model: &PackedGaussians) -> String {
    let mut hash = Sha256::new();
    hash.update((model.len() as u64).to_le_bytes());
    hash.update((model.sh_count() as u64).to_le_bytes());
    for field in [model.transforms(), model.sh(), model.opacity_logits()] {
        for value in field {
            hash.update(value.to_le_bytes());
        }
    }
    format!("{:x}", hash.finalize())
}

// A shared borrow pins the session and prevents the next step or config
// update for the renderer lifetime. Re-read the model on each observation.
struct CommittedStep<'a> {
    worker: &'a dyn EvaluationSource,
    session_id: u64,
    revision: ModelRevision,
    step: u32,
}

impl<'a> CommittedStep<'a> {
    fn model(&self) -> Result<CommittedModel<'a>, EvaluationError> {
        self.worker
            .model_at(self.revision)
            .filter(|model| model.revision == self.revision)
            .ok_or(EvaluationError::SnapshotChanged)
    }

    fn snapshot(&self) -> Result<ModelSnapshot, EvaluationError> {
        let model = self.model()?;
        Ok(ModelSnapshot {
            session_id: Some(self.session_id),
            point_version: Some(PointVersion {
                asset: AssetId(model.version.asset),
                topology: model.version.topology,
                data: model.version.data,
            }),
            revision: self.revision.0,
            training_step: self.step.into(),
            optimizer_generation: model.optimizer_generation,
            refinement_generation: model.version.topology,
            parameter_digest: digest(model.parameters),
        })
    }
}

impl<W: EvaluationModel> TrainingSession<W> {
    /// The immutable rows to publish to the renderer for this step.
    pub fn evaluation_points(&self) -> Result<&AssetPoints, EvaluationError> {
        let (worker, _) = self
            .committed_worker()
            .ok_or(EvaluationError::SnapshotChanged)?;
        Ok(worker.points())
    }
}

impl<W: EvaluationSource> TrainingSession<W> {
    fn committed_step(&self) -> Result<CommittedStep<'_>, EvaluationError> {
        let (worker, revision) = self
            .committed_worker()
            .ok_or(EvaluationError::SnapshotChanged)?;
        Ok(CommittedStep {
            worker,
            session_id: self.session_id(),
            revision,
            step: self.completed_steps(),
        })
    }

    /// Borrow the rows for publication without advancing the training worker.
    /// An EngineWorker requires a backend that publishes a matching commit.
    pub fn evaluation_model(&self) -> Result<CommittedModel<'_>, EvaluationError> {
        self.committed_step()?.model()
    }

    pub fn evaluation_snapshot(&self) -> Result<ModelSnapshot, EvaluationError> {
        self.committed_step()?.snapshot()
    }
}

pub struct BrushHeldOutRenderer<'a> {
    viewer: &'a BrushViewer,
    gpu: &'a Gpu,
    asset: AssetId,
    step: Option<CommittedStep<'a>>,
    expected: ModelSnapshot,
    terminal: Option<&'a TrainingSession<()>>,
}

impl<'a> BrushHeldOutRenderer<'a> {
    /// Standalone imports can attest only the published asset's data version
    /// and zero training counters. Use from_session for trained models.
    pub fn new(
        viewer: &'a BrushViewer,
        gpu: &'a Gpu,
        asset: AssetId,
        mut expected: ModelSnapshot,
    ) -> Self {
        // Legacy standalone callers pass the asset separately. A session
        // expectation must always supply its own full point version.
        if expected.session_id.is_none() && expected.point_version.is_none() {
            expected.point_version = Some(PointVersion {
                asset,
                topology: 0,
                data: expected.revision,
            });
        }
        Self {
            viewer,
            gpu,
            asset,
            step: None,
            expected,
            terminal: None,
        }
    }

    /// Derive the rendered asset and step from the session. A saved snapshot
    /// may constrain a job queued earlier but cannot supply its identity.
    pub fn from_session<W: EvaluationSource>(
        viewer: &'a BrushViewer,
        gpu: &'a Gpu,
        session: &'a TrainingSession<W>,
        expected: ModelSnapshot,
    ) -> Result<Self, EvaluationError> {
        let step = session.committed_step()?;
        let asset = AssetId(step.model()?.version.asset);
        let renderer = Self {
            viewer,
            gpu,
            asset,
            step: Some(step),
            expected,
            terminal: None,
        };
        renderer.checked_snapshot()?;
        Ok(renderer)
    }

    /// Bind the final optimizer readback to the completed scheduler and
    /// verify the published copy independently on every snapshot check.
    pub(crate) fn terminal(
        viewer: &'a BrushViewer,
        gpu: &'a Gpu,
        session: &'a TrainingSession<()>,
        version: PointVersion,
        rows: &PackedGaussians,
    ) -> Result<Self, EvaluationError> {
        if !matches!(
            session.state(),
            crate::RunState::Completed | crate::RunState::Stopped
        ) || version.data == 0
            || version.data != u64::from(session.completed_steps())
        {
            return Err(EvaluationError::SnapshotChanged);
        }
        let expected = ModelSnapshot {
            session_id: Some(session.session_id()),
            point_version: Some(version),
            revision: version.data,
            training_step: version.data,
            optimizer_generation: version.data,
            refinement_generation: version.topology,
            parameter_digest: digest(rows),
        };
        Ok(Self {
            viewer,
            gpu,
            asset: version.asset,
            step: None,
            terminal: Some(session),
            expected,
        })
    }

    fn observe(&self) -> Result<ModelSnapshot, EvaluationError> {
        let host = self
            .gpu
            .asset_store()
            .get(self.asset)
            .ok_or(EvaluationError::SnapshotChanged)?;
        let points = host.points();
        let resident = digest(points.parameters());
        if let Some(session) = self.terminal {
            let version = points.version();
            let step = u64::from(session.completed_steps());
            return Ok(ModelSnapshot {
                session_id: Some(session.session_id()),
                point_version: Some(version),
                revision: version.data,
                training_step: step,
                optimizer_generation: step,
                refinement_generation: version.topology,
                parameter_digest: resident,
            });
        }
        if let Some(step) = &self.step {
            // Importing a PLY starts a fresh storage namespace. The worker
            // owns the source generations, while the published copy must
            // match the asset and every parameter byte.
            let observed = step.snapshot()?;
            if observed.point_version.map(|v| v.asset) != Some(self.asset)
                || observed.parameter_digest != resident
            {
                return Err(EvaluationError::SnapshotChanged);
            }
            Ok(observed)
        } else {
            let version = points.version();
            Ok(ModelSnapshot {
                point_version: Some(version),
                refinement_generation: version.topology,
                ..ModelSnapshot::for_revision(ModelRevision(version.data), resident)
            })
        }
    }
}

impl HeldOutRenderer for BrushHeldOutRenderer<'_> {
    type Error = String;

    fn snapshot(&self) -> ModelSnapshot {
        // Legacy infallible observation. An absent asset has no digest and
        // checked_snapshot always rejects it, even for an empty expectation.
        self.observe()
            .unwrap_or_else(|_| ModelSnapshot::for_revision(ModelRevision(0), ""))
    }

    fn checked_snapshot(&self) -> Result<ModelSnapshot, EvaluationError> {
        let observed = self.observe()?;
        if self.expected != observed {
            return Err(EvaluationError::SnapshotChanged);
        }
        // The loader publishes immutable host rows and separate GPU storage.
        // Validate all three device slices in both debug and release builds.
        BrushViewer::check_parameters(self.gpu, self.asset)
            .map_err(|_| EvaluationError::SnapshotChanged)?;
        Ok(observed)
    }

    fn render(&mut self, view: &View) -> Result<RenderedFrame, Self::Error> {
        let camera = view.camera();
        let size = camera.intrinsics.size().to_array();
        let request = ModelRequest::from_camera(self.asset, camera);
        let bytes = self
            .viewer
            .export_rgb(self.gpu, request)
            .map_err(|e| e.to_string())?;
        RenderedFrame::from_rgb8(size, &bytes).map_err(|e| e.to_string())
    }
}
