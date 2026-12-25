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
    latest: Option<(FrameId, CubeTensor)>,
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
        if !loss.is_finite() || stats.num_visible == 0 {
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
            latest: None,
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
        if size != uvec2(SIDE, SIDE) {
            return Err(EngineError::InvalidExtent);
        }
        let frame = FrameId(resident.latest.as_ref().map_or(1, |(id, _)| id.0 + 1));
        // Splats::clone shares the initialized Param states. Rasterize again on each request.
        let input = resident.splats.clone();
        #[cfg(test)]
        resident
            .allocations
            .check(&resident.splats, &input, device, frame);
        let out = pollster::block_on(brush_render::bwd::render_splats(
            input,
            &camera(),
            size,
            Vec3::ZERO,
        ));
        if out.num_visible == 0
            || out.img.dims() != [SIDE as usize, SIDE as usize, 4]
            || !out.img.is_tracked()
        {
            return Err(EngineError::InvalidOutput);
        }
        #[cfg(test)]
        if frame.0 == 1 {
            // Independently differentiate the first viewport output, without another step.
            let grads = out.img.clone().sum().backward();
            let sh = resident.splats.sh_coeffs.val().grad(&grads).unwrap();
            let norm: f32 = sh.abs().sum().into_scalar();
            eprintln!("viewport SH gradient L1={norm}");
            assert!(norm.is_finite() && norm > 0.);
        }
        let image = resolve_to_cube_float(out.img.inner());
        if image.device != *device || image.client.service_id() != device.client().service_id() {
            return Err(EngineError::DeviceMismatch);
        }
        image
            .client
            .flush()
            .map_err(|_| EngineError::InvalidOutput)?;
        #[cfg(test)]
        probe::inspect(frame, &image, out.num_visible);
        resident.latest = Some((frame, image));
        Ok(frame)
    }
}
