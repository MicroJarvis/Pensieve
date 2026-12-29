//! One session owns one backend. All identifiers are scoped to that session.
//! No native devices, tensors or frame buffers cross these ports.

use std::num::NonZeroU32;

mod dataset;
pub use dataset::{BatchError, BatchLoader, HostBatch};

mod training;
pub use training::{LearningRates, MaskPolicy, StepError, StepReport, TrainingStep};

pub mod checkpoint;
pub mod editing;
pub mod refinement;

mod gaussians;
pub use gaussians::{Gaussian, LayoutError, PackedGaussians};

/// Logical identity of the device already bound to the session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceId(pub u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TrainingSample(pub u64);

/// Identifies a completed state that the renderer can consume.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModelRevision(pub u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RenderRequest {
    pub revision: ModelRevision,
    pub width: NonZeroU32,
    pub height: NonZeroU32,
}

/// Reference to a backend-owned output, without copying pixels to the host.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FrameId(pub u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Operation {
    Device,
    Train,
    Render,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum EngineError {
    Unavailable(Operation),
    UnknownRevision(ModelRevision),
    InvalidSample(TrainingSample),
    InvalidExtent,
    InvalidOutput,
    DeviceMismatch,
}

pub trait DevicePort {
    /// Query the current binding without allocating a device.
    fn device(&self) -> Result<DeviceId, EngineError>;
}

/// Telemetry from a completed optimizer step. No model data leaves the backend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepMetrics {
    pub revision: ModelRevision,
    pub loss: f32,
    pub visible: u32,
}

/// An immutable view of one backend commit. The version and the rows
/// belong to the same observation. Device handles remain private.
pub struct CommittedModel<'a> {
    pub revision: ModelRevision,
    pub version: refinement::Version,
    pub optimizer_generation: u64,
    pub parameters: &'a PackedGaussians,
}

pub trait TrainingEngine {
    /// Backends without a published CPU model cannot attest offline renders.
    fn committed_model(&self) -> Option<CommittedModel<'_>> {
        None
    }

    fn latest_step(&self) -> Option<StepMetrics> {
        None
    }

    fn train_step(&mut self, sample: TrainingSample) -> Result<ModelRevision, EngineError>;

    /// Run a step with the configuration selected at the step boundary.
    ///
    /// Existing backends may ignore the rates until their optimizer exposes
    /// them. Keeping this as a default preserves the original training port
    /// while allowing the application session to pass one immutable snapshot
    /// to every step.
    fn train_step_with_config(
        &mut self,
        sample: TrainingSample,
        _rates: LearningRates,
    ) -> Result<ModelRevision, EngineError> {
        self.train_step(sample)
    }
}

pub trait RenderEngine {
    fn render(&mut self, request: RenderRequest) -> Result<FrameId, EngineError>;
}

trait Backend: DevicePort + TrainingEngine + RenderEngine {}
impl<T: DevicePort + TrainingEngine + RenderEngine> Backend for T {}

/// The composition root supplies all three ports on the same object.
pub struct Engine {
    backend: Box<dyn Backend>,
}

impl Engine {
    pub fn new(backend: impl DevicePort + TrainingEngine + RenderEngine + 'static) -> Self {
        Self {
            backend: Box::new(backend),
        }
    }

    pub fn device(&self) -> Result<DeviceId, EngineError> {
        self.backend.device()
    }

    pub fn committed_model(&self) -> Option<CommittedModel<'_>> {
        self.backend.committed_model()
    }

    pub fn latest_step(&self) -> Option<StepMetrics> {
        self.backend.latest_step()
    }

    pub fn train_step(&mut self, sample: TrainingSample) -> Result<ModelRevision, EngineError> {
        self.backend.train_step(sample)
    }

    pub fn train_step_with_config(
        &mut self,
        sample: TrainingSample,
        rates: LearningRates,
    ) -> Result<ModelRevision, EngineError> {
        self.backend.train_step_with_config(sample, rates)
    }

    pub fn render(&mut self, request: RenderRequest) -> Result<FrameId, EngineError> {
        self.backend.render(request)
    }
}
pub mod retrain;
