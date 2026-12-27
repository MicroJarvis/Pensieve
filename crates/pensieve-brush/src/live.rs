//! The legacy LiveTrainer accepts only synthetic-97. PhotoTrainer shares
//! the preview encoder and the existing CubeCL import.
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

pub(crate) fn encode_splats(
    model: &brush_render::Splats,
    device: &brush_cube::CubeDevice,
    owner: &Handles,
    image: &NativeImage,
    request: &Request,
    bounds: (glam::DVec3, glam::DVec3),
) -> Result<cubecl::wgpu::wgpu::CommandBuffer, Error> {
    use crate::{
        RenderCamera,
        compute::preview::{binding, encode},
    };
    use brush_render::{TextureMode, burn_glue::resolve_to_cube_float, render_splats};
    use cubecl::wgpu::{AutoCompiler, WgpuServer};
    use glam::{UVec2, Vec3};
    use pollster::block_on;
    let size = UVec2::new(
        image.view().texture().width(),
        image.view().texture().height(),
    );
    let camera = RenderCamera::try_from(request.camera().camera(size.into(), Some(bounds))?)?;
    // A shallow, non-differentiable view of the committed GPU parameters.
    let mut view = model.clone();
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
    if pixels.device != *device
        || pixels.client.service_id() != device.client().service_id()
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
