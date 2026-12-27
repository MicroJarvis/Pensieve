//! The Studio attachment shares the existing CubeCL import. Only project
//! synthetic-97 is accepted, even in a locally admitted training build.
use crate::BrushViewer;
use pensieve_engine::{LearningRates, StepMetrics, TrainingSample};
use pensieve_gpu::Handles;
use pensieve_viewport::{NativeImage, live::Request};

pub const SYNTHETIC_SAMPLE: TrainingSample = TrainingSample(97);
pub(crate) type Error = Box<dyn std::error::Error + Send + Sync>;

pub trait LiveTrainer {
    fn step(&mut self, sample: TrainingSample) -> Result<StepMetrics, Error>;
    fn encode(
        &self,
        owner: &Handles,
        image: &NativeImage,
        request: &Request,
    ) -> Result<cubecl::wgpu::wgpu::CommandBuffer, Error>;
}

#[cfg(not(feature = "internal-training"))]
impl BrushViewer {
    pub fn trainer(&self, _: u64, _: u32, _: LearningRates) -> Result<Box<dyn LiveTrainer>, Error> {
        Err(crate::capabilities().training.unwrap_err().into())
    }
}

#[cfg(feature = "internal-training")]
impl BrushViewer {
    pub fn trainer(
        &self,
        session: u64,
        steps: u32,
        rates: LearningRates,
    ) -> Result<Box<dyn LiveTrainer>, Error> {
        crate::training::live::start(self.device.clone(), session, steps, rates)
    }
}
