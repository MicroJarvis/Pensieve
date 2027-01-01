//! Fixed topology RGB training with Brush's differentiable rasterizer. No
//! brush-train, perceptual model or external weights in the default build.
use crate::{
    BrushViewer, RenderCamera, SplatFields, adam,
    live::{Error, encode_splats},
};
use brush_cube::CubeDevice;
use brush_render::{Splats, bwd::render_splats, gaussian_splats::SplatRenderMode};
use burn::{
    module::Module,
    tensor::{Tensor, TensorData, s},
};
use glam::{DVec3, Vec3};
use pensieve_engine::{LearningRates, ModelRevision, PackedGaussians, StepMetrics};
use pensieve_gpu::{Allocation, AllocationKind, GaussianLayout, Gpu, Handles};
use pensieve_io::dataset::View;
use pensieve_viewport::{NativeImage, live::Request};
use pollster::block_on;

pub struct PhotoTrainer {
    session: u64,
    device: CubeDevice,
    model: Splats,
    adam: adam::Adam,
    step: u32,
    bounds: (DVec3, DVec3),
    _charge: Allocation,
}

impl BrushViewer {
    pub fn photo_trainer(&self, session: u64, fields: SplatFields) -> Result<PhotoTrainer, Error> {
        let n = fields.opacity_logits.len();
        if n == 0
            || !matches!(fields.sh_count, 1 | 4 | 9 | 16 | 25)
            || fields.positions.len() != n * 3
            || fields.log_scales.len() != n * 3
            || fields.rotations_wxyz.len() != n * 4
            || fields.sh.len() != n * 3 * fields.sh_count
            || fields
                .positions
                .iter()
                .chain(&fields.log_scales)
                .chain(&fields.rotations_wxyz)
                .chain(&fields.opacity_logits)
                .chain(&fields.sh)
                .any(|v| !v.is_finite())
        {
            return Err("invalid initial Gaussians".into());
        }
        let charge = Gpu::global_ledger().ok_or("no GPU")?.reserve_kind(
            pensieve_gpu::AllocationKind::Parameters,
            GaussianLayout::estimate(n as u64, fields.sh_count.isqrt() as u32 - 1)
                .ok_or("model too large")?
                .total,
        )?;
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = -lo;
        for (p, scale) in fields
            .positions
            .as_chunks::<3>()
            .0
            .iter()
            .zip(fields.log_scales.as_chunks::<3>().0)
        {
            let p = Vec3::from_array(*p).as_dvec3();
            let radius = 2. * f64::from(Vec3::from_array(*scale).max_element()).exp();
            lo = lo.min(p - radius);
            hi = hi.max(p + radius);
        }
        #[cfg(feature = "internal-training")]
        let model = brush_train::to_init_splats(
            brush_serde::SplatData {
                means: fields.positions,
                rotations: Some(fields.rotations_wxyz),
                log_scales: Some(fields.log_scales),
                sh_coeffs: Some(fields.sh),
                raw_opacities: Some(fields.opacity_logits),
            },
            SplatRenderMode::Default,
            &self.device.clone().into(),
        )
        .train();
        #[cfg(not(feature = "internal-training"))]
        let model = Splats::from_raw(
            fields.positions,
            fields.rotations_wxyz,
            fields.log_scales,
            fields.sh,
            fields.opacity_logits,
            SplatRenderMode::Default,
            &self.device.clone().into(),
        )
        .train();
        Ok(PhotoTrainer {
            session,
            device: self.device.clone(),
            model,
            adam: Default::default(),
            step: 0,
            bounds: (lo, hi),
            _charge: charge.commit(),
        })
    }
}

impl PhotoTrainer {
    pub fn step(&mut self, view: &View, rates: LearningRates) -> Result<StepMetrics, Error> {
        self.advance_photo(view, rates, None)
    }

    fn advance_photo(
        &mut self,
        view: &View,
        rates: LearningRates,
        capture: Option<&mut adam::Capture>,
    ) -> Result<StepMetrics, Error> {
        rates.validate().map_err(|e| format!("{e:?}"))?;
        let scene = view.camera();
        let camera = RenderCamera::try_from(scene)?;
        let size = scene.intrinsics.size();
        let pixels = view.decode()?.into_rgb32f().into_raw();
        let target = Tensor::<3>::from_data(
            TensorData::new(pixels, [size.y as usize, size.x as usize, 3]),
            &self.model.device(),
        );
        let output = block_on(render_splats(
            self.model.clone(),
            &camera.raw,
            size,
            Vec3::ZERO,
        ));
        let objective = (output.img.slice(s![.., .., 0..3]) - target).abs().mean();
        let scalar = objective.clone().inner();
        let mut gradients = block_on(self.model.bwd_validate(objective));
        let loss: f32 = scalar.try_into_scalar()?;
        if !loss.is_finite() {
            return Err("non-finite RGB loss".into());
        }
        let square = output
            .coeffs_grad_sq_holder
            .grad_remove(&mut gradients)
            .ok_or("missing gradient")?
            .without_autodiff();
        let step = self.step + 1;
        let (model, adam) = self
            .adam
            .update::<false>(self.model.clone(), gradients, square, rates, step, capture)
            .map_err(|e| format!("Adam: {e:?}"))?;
        self.model = model;
        self.adam = adam;
        self.step = step;
        Ok(StepMetrics {
            revision: ModelRevision(step.into()),
            loss,
            visible: output.num_visible,
        })
    }

    pub fn snapshot(&self, step: u32) -> Result<PackedGaussians, Error> {
        if step != self.step || step == 0 {
            return Err("uncommitted training step".into());
        }
        adam::snapshot(&self.model).map_err(|e| format!("snapshot: {e:?}").into())
    }

    pub fn encode(
        &self,
        owner: &Handles,
        image: &NativeImage,
        request: &Request,
    ) -> Result<cubecl::wgpu::wgpu::CommandBuffer, Error> {
        if request.session() != self.session
            || request.sample().step != self.step
            || request.sample().revision != u64::from(self.step)
            || image.device() != owner.device()
        {
            return Err("stale photo preview".into());
        }
        encode_splats(
            &self.model,
            &self.device,
            owner,
            image,
            request,
            self.bounds,
        )
    }
}

mod fixed;
pub use fixed::{FixedTrainer, SplitHistory, StepBoundary};
