//! One local validation step. No dataset, checkpoint or loss options from callers.
use super::{
    BrushBackend, EngineError, FrameId, ModelRevision, Operation, RenderEngine, RenderRequest,
    TrainingEngine, TrainingSample,
};
use brush_cube::{CubeDevice, CubeTensor};
use brush_dataset::scene::SceneBatch;
use brush_render::{
    AlphaMode, Splats, bounding_box::BoundingBox, burn_glue::resolve_to_cube_float, camera::Camera,
    gaussian_splats::SplatRenderMode,
};
use brush_train::{config::TrainConfig, train::SplatTrainer};
use glam::{Vec2, Vec3, uvec2};
use pensieve_engine::StepMetrics;
use pensieve_gpu::Gpu;
use pensieve_viewport::DoubleBuffer;
use std::{cell::RefCell, rc::Rc};

mod direct;

pub(crate) type Latest = Rc<RefCell<DoubleBuffer>>;

pub(super) struct Output {
    gpu: Rc<Gpu>,
    latest: Latest,
}

impl Output {
    pub(super) fn new(gpu: Rc<Gpu>, latest: Latest) -> Self {
        Self { gpu, latest }
    }
}

#[cfg(test)]
mod probe;

/// The only accepted input in the internal-training build. One step per attachment.
pub const SYNTHETIC_SAMPLE: TrainingSample = TrainingSample(97);
const SIDE: u32 = 32;

fn camera() -> Camera {
    Camera {
        fov_x: 1.,
        fov_y: 1.,
        center_uv: Vec2::splat(0.5),
        ..Default::default()
    }
}

fn target() -> SceneBatch {
    let mut pixels = [[0i32; SIDE as usize]; SIDE as usize];
    for (y, row) in pixels.iter_mut().enumerate() {
        for (x, pixel) in row.iter_mut().enumerate() {
            *pixel = i32::from_le_bytes([(x * 8) as u8, (y * 8) as u8, 64, 255]);
        }
    }
    SceneBatch {
        img_packed: pixels.into(),
        has_alpha: false,
        alpha_mode: AlphaMode::Transparent,
        camera: camera(),
    }
}

fn initialize(device: &CubeDevice) -> Splats {
    let mut splats = Splats::from_raw(
        vec![
            -0.45, -0.4, 2., 0.4, -0.3, 2.2, -0.3, 0.45, 1.9, 0.4, 0.4, 2.1,
        ],
        [1., 0., 0., 0.].repeat(4),
        vec![-1.9; 12],
        vec![1., -1., 0., 0., 1., -1., -1., 0., 1., 1., 1., 0.],
        vec![0.5; 4],
        SplatRenderMode::Default,
        &device.clone().into(),
    );
    // Lift the three trainable leaves, retaining their existing device allocations.
    splats.transforms = splats.transforms.map(|v| v.autodiff().require_grad());
    splats.sh_coeffs = splats.sh_coeffs.map(|v| v.autodiff().require_grad());
    splats.raw_opacities = splats.raw_opacities.map(|v| v.autodiff().require_grad());
    splats
}

pub(super) struct Resident {
    splats: Splats,
    metrics: StepMetrics,
    frame: FrameId,
    projection: direct::Projection,
    #[cfg(test)]
    allocations: probe::Allocations,
}

impl TrainingEngine for BrushBackend {
    fn latest_step(&self) -> Option<StepMetrics> {
        self.resident.as_ref().map(|r| r.metrics)
    }

    fn train_step(&mut self, sample: TrainingSample) -> Result<ModelRevision, EngineError> {
        let device = self
            .device
            .as_ref()
            .ok_or(EngineError::Unavailable(Operation::Train))?;
        if sample != SYNTHETIC_SAMPLE {
            return Err(EngineError::InvalidSample(sample));
        }
        if self.resident.is_some() {
            return Err(EngineError::Unavailable(Operation::Train));
        }
        let splats = initialize(device);
        let config = TrainConfig {
            total_train_iters: 1,
            lpips_loss_weight: 0.,
            background_noise_strength: 0.,
            mean_noise_weight: 0.,
            ssim_weight: 0.,
            ..Default::default()
        };
        let bounds =
            BoundingBox::from_min_max(Vec3::new(-0.5, -0.5, 1.8), Vec3::new(0.5, 0.5, 2.2));
        let mut trainer = SplatTrainer::new_seeded(&config, &splats.device(), bounds, 97);
        #[cfg(test)]
        let before = probe::parameters(&splats, device);
        let (splats, stats) = pollster::block_on(trainer.step(target(), splats));
        if stats.loss.device() != device.clone().into()
            || splats.device().inner() != device.clone().into()
        {
            return Err(EngineError::DeviceMismatch);
        }
        let loss: f32 = stats
            .loss
            .try_into_scalar()
            .map_err(|_| EngineError::InvalidOutput)?;
        if !loss.is_finite() || stats.num_visible != 4 {
            return Err(EngineError::InvalidOutput);
        }
        let revision = ModelRevision(1);
        let metrics = StepMetrics {
            revision,
            loss,
            visible: stats.num_visible,
        };
        self.resident = Some(Box::new(Resident {
            #[cfg(test)]
            allocations: probe::updated(before, &splats, device),
            splats,
            metrics,
            frame: FrameId(0),
            projection: direct::Projection::new(device)?,
        }));
        Ok(revision)
    }
}

impl RenderEngine for BrushBackend {
    fn render(&mut self, request: RenderRequest) -> Result<FrameId, EngineError> {
        let device = self
            .device
            .as_ref()
            .ok_or(EngineError::Unavailable(Operation::Render))?;
        let resident = self
            .resident
            .as_mut()
            .filter(|r| r.metrics.revision == request.revision)
            .ok_or(EngineError::UnknownRevision(request.revision))?;
        let size = uvec2(request.width.get(), request.height.get());
        if size != uvec2(SIDE, SIDE) && !matches!((size.x, size.y), (17, 13) | (65, 31)) {
            return Err(EngineError::InvalidExtent);
        }
        let frame = FrameId(
            resident
                .frame
                .0
                .checked_add(1)
                .ok_or(EngineError::InvalidOutput)?,
        );
        let output = self.output.as_ref().ok_or(EngineError::DeviceMismatch)?;
        let params = direct::tensors(&resident.splats);
        #[cfg(test)]
        resident
            .allocations
            .check(&resident.splats, params.clone(), device, frame);
        output
            .latest
            .borrow_mut()
            .render(&output.gpu, size.into(), frame.0, |image| {
                resident
                    .projection
                    .encode(image, &output.gpu, params, device, size)
            })
            .map_err(|err| {
                eprintln!("direct render failed: {err}");
                EngineError::InvalidOutput
            })?;
        resident.frame = frame;
        Ok(frame)
    }
}
