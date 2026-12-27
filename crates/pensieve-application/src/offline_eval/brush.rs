//! Bind the session's last committed worker step to the exact model drawn by Brush.
use super::{EvaluationError, HeldOutRenderer, ModelSnapshot, RenderedFrame};
use crate::{TrainingSession, TrainingWorker};
use pensieve_brush::BrushViewer;
use pensieve_engine::{ModelRevision, PackedGaussians};
use pensieve_gpu::Gpu;
use pensieve_io::dataset::View;
use pensieve_scene::{AssetId, AssetPoints};
use pensieve_viewport::ModelRequest;
use sha2::{Digest, Sha256};

/// Read-only access to the worker's committed rows and optimizer state.
/// The session owns the step number and revision, not the evaluation request.
pub trait EvaluationModel: TrainingWorker {
    fn points(&self) -> &AssetPoints;
    fn optimizer_generation(&self) -> u64;
}

fn digest(model: &PackedGaussians) -> String {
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
    worker: &'a dyn EvaluationModel,
    revision: ModelRevision,
    step: u32,
}

impl CommittedStep<'_> {
    fn snapshot(&self) -> ModelSnapshot {
        let points = self.worker.points();
        ModelSnapshot {
            revision: self.revision.0,
            training_step: self.step.into(),
            optimizer_generation: self.worker.optimizer_generation(),
            refinement_generation: points.version().topology,
            parameter_digest: digest(points.parameters()),
        }
    }
}

impl<W: EvaluationModel> TrainingSession<W> {
    fn committed_step(&self) -> Result<CommittedStep<'_>, EvaluationError> {
        let (worker, revision) = self
            .committed_worker()
            .ok_or(EvaluationError::SnapshotChanged)?;
        Ok(CommittedStep {
            worker,
            revision,
            step: self.completed_steps(),
        })
    }

    /// The immutable rows to publish to the renderer for this step.
    pub fn evaluation_points(&self) -> Result<&AssetPoints, EvaluationError> {
        Ok(self.committed_step()?.worker.points())
    }

    pub fn evaluation_snapshot(&self) -> Result<ModelSnapshot, EvaluationError> {
        Ok(self.committed_step()?.snapshot())
    }
}

pub struct BrushHeldOutRenderer<'a> {
    viewer: &'a BrushViewer,
    gpu: &'a Gpu,
    asset: AssetId,
    step: Option<CommittedStep<'a>>,
    expected: ModelSnapshot,
}

impl<'a> BrushHeldOutRenderer<'a> {
    /// Standalone imports can attest only the published asset's data version
    /// and zero training counters. Use from_session for trained models.
    pub fn new(
        viewer: &'a BrushViewer,
        gpu: &'a Gpu,
        asset: AssetId,
        expected: ModelSnapshot,
    ) -> Self {
        Self {
            viewer,
            gpu,
            asset,
            step: None,
            expected,
        }
    }

    /// Derive the rendered asset and step from the session. A saved snapshot
    /// may constrain a job queued earlier but cannot supply its identity.
    pub fn from_session<W: EvaluationModel>(
        viewer: &'a BrushViewer,
        gpu: &'a Gpu,
        session: &'a TrainingSession<W>,
        expected: ModelSnapshot,
    ) -> Result<Self, EvaluationError> {
        let step = session.committed_step()?;
        let asset = step.worker.points().version().asset;
        let renderer = Self {
            viewer,
            gpu,
            asset,
            step: Some(step),
            expected,
        };
        renderer.checked_snapshot()?;
        Ok(renderer)
    }

    fn observe(&self) -> Result<ModelSnapshot, EvaluationError> {
        let host = self
            .gpu
            .asset_store()
            .get(self.asset)
            .ok_or(EvaluationError::SnapshotChanged)?;
        let points = host.points();
        let resident = digest(points.parameters());
        if let Some(step) = &self.step {
            let observed = step.snapshot();
            if step.worker.points().version().asset != self.asset
                || observed.parameter_digest != resident
            {
                return Err(EvaluationError::SnapshotChanged);
            }
            Ok(observed)
        } else {
            Ok(ModelSnapshot::for_revision(
                ModelRevision(points.version().data),
                resident,
            ))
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
