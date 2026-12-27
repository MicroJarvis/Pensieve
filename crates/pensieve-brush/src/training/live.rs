use super::*;
use crate::{
    LiveTrainer, RenderCamera,
    compute::preview::{binding, encode},
    live::Error,
};
use brush_render::{TextureMode, render_splats};
use cubecl::wgpu::{AutoCompiler, WgpuServer, wgpu::CommandBuffer};
use glam::{DVec3, UVec2};
use pensieve_engine::LearningRates;
use pensieve_gpu::{Allocation, GaussianLayout, Handles};
use pensieve_viewport::{NativeImage, live::Request};
use pollster::block_on;

struct Run {
    device: CubeDevice,
    session: u64,
    trainer: SplatTrainer,
    model: Option<Splats>,
    completed: u32,
    steps: u32,
    _charge: Allocation,
}

pub(crate) fn start(
    device: CubeDevice,
    session: u64,
    steps: u32,
    rates: LearningRates,
) -> Result<Box<dyn LiveTrainer>, Error> {
    rates.validate().map_err(|_| "invalid learning rates")?;
    let scale = (rates.color_dc / rates.color_rest) as f32;
    if steps == 0 || steps > 30_000 || !scale.is_finite() || scale <= 0. {
        return Err("invalid synthetic run configuration".into());
    }
    let charge = Gpu::global_ledger()
        .ok_or("no GPU")?
        .reserve(GaussianLayout::estimate(4, 0).unwrap().total)?;
    let model = initialize(&device);
    let config = TrainConfig {
        total_train_iters: steps,
        lr_mean: rates.position,
        lr_mean_end: rates.position,
        lr_rotation: rates.rotation,
        lr_scale: rates.scale,
        lr_opac: rates.opacity,
        lr_coeffs_dc: rates.color_dc,
        lr_coeffs_sh_scale: scale,
        lpips_loss_weight: 0.,
        background_noise_strength: 0.,
        mean_noise_weight: 0.,
        ssim_weight: 0.,
        ..Default::default()
    };
    let bounds = BoundingBox::from_min_max(Vec3::new(-0.5, -0.5, 1.8), Vec3::new(0.5, 0.5, 2.2));
    let trainer = SplatTrainer::new_seeded(&config, &model.device(), bounds, 97);
    Ok(Box::new(Run {
        device,
        session,
        trainer,
        model: Some(model),
        completed: 0,
        steps,
        _charge: charge.commit(),
    }))
}

impl LiveTrainer for Run {
    fn step(&mut self, sample: TrainingSample) -> Result<StepMetrics, Error> {
        if sample != SYNTHETIC_SAMPLE || self.completed >= self.steps {
            return Err("invalid live training step".into());
        }
        let (model, stats) = block_on(
            self.trainer
                .step(target(), self.model.take().ok_or("missing model")?),
        );
        let loss: f32 = stats.loss.try_into_scalar()?;
        let params = direct::tensors(&model);
        if !loss.is_finite()
            || params.iter().any(|t| {
                t.device != self.device
                    || t.client.service_id() != self.device.client().service_id()
            })
        {
            return Err("invalid optimizer output".into());
        }
        block_on(
            self.device
                .client()
                .sync_buffers(params.iter().map(|t| &t.handle)),
        )?;
        self.model = Some(model);
        self.completed += 1;
        Ok(StepMetrics {
            revision: ModelRevision(self.completed.into()),
            loss,
            visible: stats.num_visible,
        })
    }

    fn encode(
        &self,
        owner: &Handles,
        image: &NativeImage,
        request: &Request,
    ) -> Result<CommandBuffer, Error> {
        if request.session() != self.session
            || request.sample().revision != u64::from(self.completed)
            || request.sample().step != self.completed
            || image.device() != owner.device()
        {
            return Err("stale model or foreign attachment".into());
        }
        let size = UVec2::new(
            image.view().texture().width(),
            image.view().texture().height(),
        );
        let center = DVec3::Z * 2.;
        let camera = RenderCamera::try_from(
            request
                .camera()
                .camera(size.into(), Some((center - 0.5, center + 0.5)))?,
        )?;
        // A shallow, non-differentiable view of the committed GPU parameters.
        let mut view = self.model.as_ref().ok_or("missing model")?.clone();
        view.transforms = view.transforms.map(|v| v.inner());
        view.sh_coeffs = view.sh_coeffs.map(|v| v.inner());
        view.raw_opacities = view.raw_opacities.map(|v| v.inner());
        let (packed, aux) = block_on(render_splats(
            view,
            &camera.raw,
            size,
            Vec3::ZERO,
            None,
            TextureMode::Packed,
        ));
        let pixels = resolve_to_cube_float(packed);
        if pixels.device != self.device
            || pixels.client.service_id() != self.device.client().service_id()
            || aux.img_size != size
        {
            return Err("invalid live render output".into());
        }
        pixels.client.flush()?;
        let lease = pixels
            .client
            .get_resource::<WgpuServer<AutoCompiler>>(pixels.handle.clone())?;
        let command = encode(
            owner,
            image.view(),
            "live",
            &[binding(
                lease.resource(),
                3,
                u64::from(size.element_product()) * 4,
            )?],
        )?;
        command.on_submitted_work_done(move || drop(lease));
        Ok(command)
    }
}
