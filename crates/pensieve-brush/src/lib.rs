//! Brush backend adapter. Only this crate may depend on upstream Brush.

use pensieve_engine::{
    DeviceId, DevicePort, Engine, EngineError, FrameId, ModelRevision, Operation, RenderEngine,
    RenderRequest, TrainingEngine, TrainingSample,
};

// Check the actual Burn re-exports and renderer types even in a headless check.
// Keep all upstream types private to the adapter.
const _: fn(brush_cube::MainDevice) -> cubecl::wgpu::WgpuDevice = std::convert::identity;
const _: fn(brush_cube::CubeDevice) -> cubek::cubecl::Device = std::convert::identity;
const _: fn(brush_render::camera::Camera) -> glam::Vec3 = |camera| camera.position;

/// Assemble the validation build without creating a GPU or loading training weights.
pub fn engine() -> Engine {
    Engine::new(BrushBackend { device: None })
}

struct BrushBackend {
    device: Option<brush_cube::CubeDevice>,
}

impl DevicePort for BrushBackend {
    fn device(&self) -> Result<DeviceId, EngineError> {
        if let Some(brush_cube::CubeDevice::Wgpu(d)) = &self.device
            && let cubecl::wgpu::WgpuDeviceKind::Existing(index) = d.kind
        {
            return Ok(DeviceId(index.into()));
        }
        Err(EngineError::Unavailable(Operation::Device))
    }
}

impl TrainingEngine for BrushBackend {
    fn train_step(&mut self, _: TrainingSample) -> Result<ModelRevision, EngineError> {
        Err(EngineError::Unavailable(Operation::Train))
    }
}

impl RenderEngine for BrushBackend {
    fn render(&mut self, _: RenderRequest) -> Result<FrameId, EngineError> {
        Err(EngineError::Unavailable(Operation::Render))
    }
}

mod compute;
pub use compute::attach;
