//! Brush backend adapter. Only this crate may depend on upstream Brush.

#[cfg(all(
    feature = "internal-training",
    not(all(target_os = "macos", target_arch = "aarch64"))
))]
compile_error!("internal-training is only reviewed on Apple Silicon macOS");

#[cfg(feature = "internal-training")]
mod training;

#[cfg(feature = "internal-training")]
pub mod full_step;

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
        #[cfg(feature = "internal-training")]
        lpips: Err("LPIPS 已禁用。仅限本机合成样本验证，构建含 VGG 权重，使用授权未核实。"),
        #[cfg(feature = "internal-training")]
        training: Ok(()),
        #[cfg(not(feature = "internal-training"))]
        lpips: Err("LPIPS 已禁用，VGG 和校准权重的使用授权未核实，本构建不含这些权重。"),
        #[cfg(not(feature = "internal-training"))]
        training: Err(
            "训练已禁用，当前 brush-train 强制依赖 LPIPS，将损失权重设为零也无法移除依赖。",
        ),
    }
}

#[test]
fn validation_capabilities() {
    let status = capabilities();
    let lpips = status.lpips.unwrap_err();
    println!("{status:?}");
    assert!(lpips.contains("VGG") && lpips.contains("授权"));
    #[cfg(not(feature = "internal-training"))]
    assert!(
        status
            .training
            .is_err_and(|s| s.contains("brush-train") && s.contains("LPIPS"))
    );
    #[cfg(feature = "internal-training")]
    assert!(status.training.is_ok() && lpips.contains("构建含"));
}

/// Assemble the validation build without creating a GPU or loading training weights.
pub fn engine() -> Engine {
    Engine::new(BrushBackend::default())
}

#[derive(Default)]
struct BrushBackend {
    #[cfg(feature = "internal-training")]
    resident: Option<Box<training::Resident>>,
    #[cfg(feature = "internal-training")]
    output: Option<training::Output>,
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

#[cfg(not(feature = "internal-training"))]
impl TrainingEngine for BrushBackend {
    fn train_step(&mut self, _: TrainingSample) -> Result<ModelRevision, EngineError> {
        Err(EngineError::Unavailable(Operation::Train))
    }
}

#[cfg(not(feature = "internal-training"))]
impl RenderEngine for BrushBackend {
    fn render(&mut self, _: RenderRequest) -> Result<FrameId, EngineError> {
        Err(EngineError::Unavailable(Operation::Render))
    }
}

mod splats;
pub use splats::SplatFields;
pub mod sparse;
pub use sparse::{INSPECTION_SAMPLE_LIMIT, sample, sample_indices};
mod camera;
pub use camera::{CameraConversionError, RenderCamera};
mod compute;
pub use compute::{Preview, attach};

#[cfg(all(test, target_os = "macos"))]
#[path = "../../../benchmarks/allocation.rs"]
mod allocation;

#[cfg(all(test, target_os = "macos"))]
mod display;

mod ply;
pub use ply::{BrushPly, BrushPlyExportError};

mod viewer;
pub use viewer::BrushViewer;

mod dataset;
pub use dataset::BrushLoader;

mod live;
pub use live::{LiveTrainer, SYNTHETIC_SAMPLE};

mod adam;
mod photo;
pub use photo::{
    DEFAULT_COARSE_SCALE, DEFAULT_MEDIUM_SCALE, DEFAULT_PHOTO_SH_DEGREE, DEFAULT_SSIM_WEIGHT,
    DensificationConfig, FixedTrainer, MIN_PROGRESSIVE_SCALED_EDGE, MIN_PROGRESSIVE_SOURCE_EDGE,
    MIN_SSIM_SIDE, PhotoTrainer, ProgressiveResolutionConfig, RefineSummary,
    SELECTIVE_ADAM_VISIBILITY_COMP_EXPONENT, SELECTIVE_ADAM_VISIBILITY_COMP_MAX, SplitHistory,
    StepBoundary, active_sh_degree_for_step, scale_camera_for_size,
    selective_adam_visibility_compensation, sh_coeffs_for_degree,
    sh_degree_interval_for_total_steps,
};
