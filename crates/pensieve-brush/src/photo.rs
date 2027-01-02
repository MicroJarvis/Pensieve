//! RGB 3DGS photo training with Brush's differentiable rasterizer, Apache-2.0
//! `brush-loss` (`0.8 L1 + 0.2 SSIM`), and adaptive densification / pruning.
//! No brush-train, LPIPS perceptual model, or external weights in the default build.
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

mod densify;
pub use densify::{DEFAULT_SSIM_WEIGHT, DensificationConfig, MIN_SSIM_SIDE, RefineSummary};

pub struct PhotoTrainer {
    session: u64,
    device: CubeDevice,
    model: Splats,
    adam: adam::Adam,
    step: u32,
    bounds: (DVec3, DVec3),
    densification: DensificationConfig,
    densify_stats: Option<densify::DensifyStats>,
    last_refine: Option<RefineSummary>,
    refine_count: u32,
    _charge: Allocation,
    _densify_charge: Option<Allocation>,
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
            densification: DensificationConfig::default(),
            densify_stats: None,
            last_refine: None,
            refine_count: 0,
            _charge: charge.commit(),
            _densify_charge: None,
        })
    }
}

impl PhotoTrainer {
    pub fn with_densification(mut self, config: DensificationConfig) -> Result<Self, Error> {
        self.set_densification(config)?;
        Ok(self)
    }

    pub fn set_densification(&mut self, config: DensificationConfig) -> Result<(), Error> {
        config.validate()?;
        self.densification = config;
        if !config.enabled {
            self.densify_stats = None;
            self._densify_charge = None;
        }
        Ok(())
    }

    pub fn densification_config(&self) -> DensificationConfig {
        self.densification
    }

    pub fn num_splats(&self) -> usize {
        self.model.num_splats() as usize
    }

    pub fn last_refine(&self) -> Option<RefineSummary> {
        self.last_refine
    }

    pub fn refine_count(&self) -> u32 {
        self.refine_count
    }

    pub fn step(&mut self, view: &View, rates: LearningRates) -> Result<StepMetrics, Error> {
        self.advance_photo(view, rates, None, true)
    }

    fn ensure_densify_stats(&mut self) -> Result<(), Error> {
        if self.densify_stats.is_some() {
            return Ok(());
        }
        let n = self.model.num_splats() as usize;
        let bytes = (n as u64).saturating_mul(12);
        let charge = Gpu::global_ledger()
            .ok_or("no GPU")?
            .reserve_kind(AllocationKind::Gradients, bytes)?;
        let inner_device = self.model.device().inner();
        self.densify_stats = Some(densify::DensifyStats::new(n, &inner_device));
        self._densify_charge = Some(charge.commit());
        Ok(())
    }

    fn advance_photo(
        &mut self,
        view: &View,
        rates: LearningRates,
        capture: Option<&mut adam::Capture>,
        allow_refine: bool,
    ) -> Result<StepMetrics, Error> {
        rates.validate().map_err(|e| format!("{e:?}"))?;
        let scene = view.camera();
        let camera = RenderCamera::try_from(scene)?;
        let size = scene.intrinsics.size();
        let output = block_on(render_splats(
            self.model.clone(),
            &camera.raw,
            size,
            Vec3::ZERO,
        ));
        let objective =
            densify::photo_rgb_loss(output.img, view, size, self.densification.ssim_weight)?;
        let scalar = objective.clone().inner();
        let mut gradients = block_on(self.model.bwd_validate(objective));
        let raw_loss: f32 = scalar.try_into_scalar()?;
        if !raw_loss.is_finite() {
            return Err("non-finite RGB loss".into());
        }
        // Clamp tiny negative floating-point rounding near exact-match (0.0).
        let loss = if raw_loss < 0.0 && raw_loss > -1e-4 {
            0.0
        } else {
            raw_loss
        };
        let refine_weight = output
            .refine_weight_holder
            .grad_remove(&mut gradients)
            .map(Tensor::without_autodiff);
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

        let track_densify =
            allow_refine && self.densification.enabled && step <= self.densification.refine_stop;
        if track_densify && let Some(weight) = refine_weight {
            self.ensure_densify_stats()?;
            if let Some(stats) = self.densify_stats.as_mut() {
                stats.accumulate(weight, output.visible, output.max_radius);
            }
            if self.densification.should_refine(step)
                && let Some(summary) = densify::refine_photo_model(densify::RefineContext {
                    step,
                    config: self.densification,
                    model: &mut self.model,
                    adam: &mut self.adam,
                    stats: &mut self.densify_stats,
                    bounds: &mut self.bounds,
                    param_charge: &mut self._charge,
                    stats_charge: &mut self._densify_charge,
                })?
            {
                self.last_refine = Some(summary);
                self.refine_count = self.refine_count.saturating_add(1);
            }
        } else if step > self.densification.refine_stop {
            self.densify_stats = None;
            self._densify_charge = None;
        }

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
