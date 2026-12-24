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

/// Availability in this build, independent of GPU attachment. An error is
/// suitable for display alongside a disabled control.
#[derive(Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub lpips: Result<(), &'static str>,
    pub training: Result<(), &'static str>,
}

/// Query before opening a device or accepting training data.
pub fn capabilities() -> Capabilities {
    Capabilities {
        lpips: Err("LPIPS 已禁用，VGG 和校准权重的使用授权未核实，本构建不含这些权重。"),
        training: Err(
            "训练已禁用，当前 brush-train 强制依赖 LPIPS，将损失权重设为零也无法移除依赖。",
        ),
    }
}

#[test]
fn validation_capabilities() {
    let status = capabilities();
    let lpips = status.lpips.unwrap_err();
    let training = status.training.unwrap_err();
    println!("{lpips}\n{training}");
    assert!(lpips.contains("VGG") && lpips.contains("授权"));
    assert!(training.contains("brush-train") && training.contains("LPIPS"));
}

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

mod camera;
pub use camera::{CameraConversionError, RenderCamera};
mod compute;
pub use compute::{Preview, attach};

#[cfg(all(test, target_os = "macos"))]
#[path = "../../../benchmarks/allocation.rs"]
mod allocation;
