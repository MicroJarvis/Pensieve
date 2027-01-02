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

pub(crate) mod densify;
pub use densify::{DEFAULT_SSIM_WEIGHT, DensificationConfig, MIN_SSIM_SIDE, RefineSummary};
mod resolution;
pub use resolution::{
    DEFAULT_COARSE_SCALE, DEFAULT_MEDIUM_SCALE, MIN_PROGRESSIVE_SCALED_EDGE,
    MIN_PROGRESSIVE_SOURCE_EDGE, ProgressiveResolutionConfig, scale_camera_for_size,
};

/// Default maximum spherical harmonics degree for real photo/video 3DGS training
/// (`degree = 3` -> `16` coefficients per channel: 1 DC + 15 higher-order rest).
pub const DEFAULT_PHOTO_SH_DEGREE: u32 = 3;

/// Number of spherical harmonics coefficients per RGB channel for a given SH
/// degree (`(degree + 1)^2`).
pub const fn sh_coeffs_for_degree(degree: u32) -> usize {
    let side = degree as usize + 1;
    side * side
}

/// Compute the progressive SH degree step-up interval adapted to a run's total
/// step budget: `(total_steps / 4).clamp(150, 1_000)`.
///
/// - `1,000` steps (Fast): interval `250` (0..250 deg 0, 250..500 deg 1,
///   500..750 deg 2, 750..1000 deg 3).
/// - `3,000` steps (Medium): interval `750`.
/// - `7,000+` steps (Quality): interval `1,000`, matching classic 3DGS.
pub const fn sh_degree_interval_for_total_steps(total_steps: u32) -> u32 {
    let quarter = total_steps / 4;
    if quarter < 150 {
        150
    } else if quarter > 1_000 {
        1_000
    } else {
        quarter
    }
}

/// Active spherical harmonic degree (`0..=max_degree`) at `completed_steps`
/// before executing step `completed_steps + 1`.
///
/// Setting `interval == 0` disables progressive ramping and activates all
/// `max_degree` bands from the first step.
pub const fn active_sh_degree_for_step(
    completed_steps: u32,
    interval: u32,
    max_degree: u32,
) -> u32 {
    if interval == 0 || max_degree == 0 {
        max_degree
    } else {
        let stepped = completed_steps / interval;
        if stepped > max_degree {
            max_degree
        } else {
            stepped
        }
    }
}

/// Exponent mapping frustum visibility ratio `N / num_visible` to effective
/// step-size compensation for Visible-Only Selective Adam.
///
/// Under dense Adam, a Gaussian visible in fraction `p` of views coasts across
/// invisible steps while its second moment is diluted by `p`, yielding a steady-
/// state displacement `1 / sqrt(p)` larger per visible hit than uncompensated
/// selective updates. Because raster-visible (pixel-contributing) splats are a
/// subset of frustum-visible splats (`p_raster ≈ p_frustum^1.5`), scaling the
/// visible-only step by `(N / num_visible)^0.75` (clamped to `[1.0, 3.0]`)
/// restores dense-equivalent per-view progress while keeping invisible splats
/// strictly untouched and equals `1.0` whenever all splats are visible.
pub const SELECTIVE_ADAM_VISIBILITY_COMP_EXPONENT: f64 = 0.75;
/// Upper bound on visibility-ratio step-size compensation to guard degenerate
/// views with very few visible Gaussians.
pub const SELECTIVE_ADAM_VISIBILITY_COMP_MAX: f64 = 3.0;

/// Compute the deterministic step-size compensation factor for Visible-Only
/// Selective Adam from `(total_splats, num_visible)`.
///
/// Returns `1.0` whenever `num_visible == 0` or `num_visible >= total_splats`.
pub fn selective_adam_visibility_compensation(total_splats: u32, num_visible: u32) -> f64 {
    if num_visible == 0 || num_visible >= total_splats {
        1.0
    } else {
        (f64::from(total_splats) / f64::from(num_visible))
            .powf(SELECTIVE_ADAM_VISIBILITY_COMP_EXPONENT)
            .clamp(1.0, SELECTIVE_ADAM_VISIBILITY_COMP_MAX)
    }
}

pub struct PhotoTrainer {
    session: u64,
    device: CubeDevice,
    model: Splats,
    adam: adam::Adam,
    step: u32,
    bounds: (DVec3, DVec3),
    densification: DensificationConfig,
    sh_degree_interval: u32,
    progressive_resolution: ProgressiveResolutionConfig,
    visible_only_adam: bool,
    target_cache: resolution::GpuTargetCache,
    densify_stats: Option<densify::DensifyStats>,
    last_refine: Option<RefineSummary>,
    last_observed_loss: Option<f32>,
    bounds_dirty: bool,
    refine_count: u32,
    _charge: Allocation,
    _densify_charge: Option<Allocation>,
    _adam_pool_charge: Option<Allocation>,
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
            sh_degree_interval: 0,
            progressive_resolution: ProgressiveResolutionConfig::disabled(),
            visible_only_adam: false,
            target_cache: resolution::GpuTargetCache::default(),
            densify_stats: None,
            last_refine: None,
            last_observed_loss: None,
            bounds_dirty: false,
            refine_count: 0,
            _charge: charge.commit(),
            _densify_charge: None,
            _adam_pool_charge: None,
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

    pub fn with_sh_degree_interval(mut self, interval: u32) -> Self {
        self.sh_degree_interval = interval;
        self
    }

    pub fn set_sh_degree_interval(&mut self, interval: u32) {
        self.sh_degree_interval = interval;
    }

    pub fn sh_degree_interval(&self) -> u32 {
        self.sh_degree_interval
    }

    pub fn max_sh_degree(&self) -> u32 {
        self.model.sh_degree()
    }

    pub fn active_sh_degree(&self) -> u32 {
        active_sh_degree_for_step(self.step, self.sh_degree_interval, self.max_sh_degree())
    }

    pub fn with_progressive_resolution(
        mut self,
        config: ProgressiveResolutionConfig,
    ) -> Result<Self, Error> {
        self.set_progressive_resolution(config)?;
        Ok(self)
    }

    pub fn set_progressive_resolution(
        &mut self,
        config: ProgressiveResolutionConfig,
    ) -> Result<(), Error> {
        config.validate()?;
        if self.progressive_resolution != config {
            self.target_cache.clear();
        }
        self.progressive_resolution = config;
        Ok(())
    }

    pub fn progressive_resolution_config(&self) -> ProgressiveResolutionConfig {
        self.progressive_resolution
    }

    pub fn with_visible_only_adam(mut self, enabled: bool) -> Self {
        self.visible_only_adam = enabled;
        self
    }

    pub fn set_visible_only_adam(&mut self, enabled: bool) {
        self.visible_only_adam = enabled;
    }

    pub fn visible_only_adam(&self) -> bool {
        self.visible_only_adam
    }

    pub fn active_resolution_scale(&self) -> f32 {
        self.progressive_resolution.scale_for_step(self.step)
    }

    pub fn active_size_for(&self, full_size: glam::UVec2) -> glam::UVec2 {
        self.progressive_resolution
            .scaled_size_for_step(self.step, full_size)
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

    pub fn clear_target_cache(&mut self) {
        self.target_cache.clear();
    }

    #[cfg(test)]
    pub(crate) fn adam_capacity(&self) -> usize {
        self.adam.capacity()
    }

    #[cfg(test)]
    pub(crate) fn densify_stats_capacity(&self) -> Option<usize> {
        self.densify_stats.as_ref().map(|s| s.capacity())
    }

    pub fn step(&mut self, view: &View, rates: LearningRates) -> Result<StepMetrics, Error> {
        let (metrics, _) = self.advance_photo(view, rates, None, true, true)?;
        Ok(metrics)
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
        read_loss: bool,
    ) -> Result<(StepMetrics, Option<f32>), Error> {
        rates.validate().map_err(|e| format!("{e:?}"))?;
        let scene = view.camera();
        let full_size = scene.intrinsics.size();
        let stage = self.progressive_resolution.stage_for_step(self.step);
        let size = self
            .progressive_resolution
            .scaled_size_for_step(self.step, full_size);
        let render_scene = if size != full_size {
            resolution::scale_camera_for_size(scene, size)?
        } else {
            scene
        };
        let camera = RenderCamera::try_from(render_scene)?;
        let [_, max_k, _] = self.model.sh_coeffs.val().dims();
        let active_degree = self.active_sh_degree();
        let active_k = sh_coeffs_for_degree(active_degree).min(max_k);
        let render_model = if active_k < max_k {
            let mut sliced = self.model.clone();
            sliced.sh_coeffs = self.model.sh_coeffs.clone().map(|sh| {
                Tensor::from_inner(sh.inner().slice(s![.., 0..active_k, ..])).require_grad()
            });
            sliced
        } else {
            self.model.clone()
        };
        let output = block_on(render_splats(
            render_model.clone(),
            &camera.raw,
            size,
            Vec3::ZERO,
        ));
        let objective = if size.x >= MIN_SSIM_SIDE && size.y >= MIN_SSIM_SIDE {
            let target_stage = if size != full_size
                && let Some((stage_id, _)) = stage
            {
                resolution::TargetStage::Downsampled(stage_id)
            } else {
                resolution::TargetStage::Full
            };
            let gt_packed = self.target_cache.get_or_upload(
                target_stage,
                view,
                full_size,
                size,
                &output.img.device().inner(),
            )?;
            densify::composite_rgb_loss_from_packed(
                output.img,
                gt_packed,
                size,
                self.densification.ssim_weight,
            )
        } else {
            self.target_cache.clear();
            densify::photo_rgb_loss(output.img, view, full_size, self.densification.ssim_weight)?
        };
        let scalar = read_loss.then(|| objective.clone().inner());
        let mut gradients = block_on(render_model.bwd_validate(objective));
        let observed_loss = if let Some(scalar) = scalar {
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
            self.last_observed_loss = Some(loss);
            Some(loss)
        } else {
            None
        };
        let loss = observed_loss.unwrap_or_else(|| self.last_observed_loss.unwrap_or(0.0));
        let refine_weight = output
            .refine_weight_holder
            .grad_remove(&mut gradients)
            .map(Tensor::without_autodiff);
        let square = output
            .coeffs_grad_sq_holder
            .grad_remove(&mut gradients)
            .ok_or("missing gradient")?
            .without_autodiff();
        let sh_grad_override = if active_k < max_k {
            Some(
                render_model
                    .sh_coeffs
                    .grad_remove(&mut gradients)
                    .ok_or("missing SH gradient")?,
            )
        } else {
            None
        };
        let brush_render::bwd::SplatOutputDiff {
            visible,
            max_radius,
            num_visible,
            ..
        } = output;
        // Release render/autodiff parameter clones before Adam so in-place
        // selective updates observe unique ownership (`can_mut() == true`).
        drop(render_model);

        let step = self.step + 1;
        let track_densify =
            allow_refine && self.densification.enabled && step <= self.densification.refine_stop;
        let mut densify_visible = if track_densify && refine_weight.is_some() {
            Some(visible.clone())
        } else {
            None
        };
        if self.visible_only_adam {
            let vis_comp =
                selective_adam_visibility_compensation(self.model.num_splats(), num_visible);
            let selective_rates = LearningRates {
                position: rates.position * vis_comp,
                rotation: rates.rotation * vis_comp,
                scale: rates.scale * vis_comp,
                color_dc: rates.color_dc * vis_comp,
                color_rest: rates.color_rest * vis_comp,
                opacity: rates.opacity * vis_comp,
            };
            self.adam
                .update_visible_in_place(
                    &mut self.model,
                    gradients,
                    square,
                    visible,
                    selective_rates,
                    step,
                    active_k,
                    sh_grad_override,
                    capture,
                )
                .map_err(|e| format!("Adam: {e:?}"))?;
            self.step = step;
        } else {
            drop(visible);
            let (model, adam) = self
                .adam
                .update_with_active_sh::<false>(
                    self.model.clone(),
                    gradients,
                    square,
                    rates,
                    step,
                    active_k,
                    sh_grad_override,
                    capture,
                )
                .map_err(|e| format!("Adam: {e:?}"))?;
            self.model = model;
            self.adam = adam;
            self.step = step;
        }

        if track_densify && let (Some(weight), Some(vis)) = (refine_weight, densify_visible.take())
        {
            self.ensure_densify_stats()?;
            if let Some(stats) = self.densify_stats.as_mut() {
                stats.accumulate(weight, vis, max_radius);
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
                    adam_pool_charge: &mut self._adam_pool_charge,
                    target_cache: &mut self.target_cache,
                })?
            {
                self.last_refine = Some(summary);
                self.bounds_dirty = true;
                self.refine_count = self.refine_count.saturating_add(1);
            }
        } else if step > self.densification.refine_stop {
            self.densify_stats = None;
            self._densify_charge = None;
        }

        Ok((
            StepMetrics {
                revision: ModelRevision(step.into()),
                loss,
                visible: num_visible,
            },
            observed_loss,
        ))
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
        let max_k = self.model.sh_coeffs.val().dims()[1];
        let committed_degree = active_sh_degree_for_step(
            self.step.saturating_sub(1),
            self.sh_degree_interval,
            self.max_sh_degree(),
        );
        let active_k = sh_coeffs_for_degree(committed_degree).min(max_k);
        let preview_model = if active_k < max_k {
            let mut sliced = self.model.clone();
            sliced.sh_coeffs = self
                .model
                .sh_coeffs
                .clone()
                .map(|sh| sh.slice(s![.., 0..active_k, ..]));
            sliced
        } else {
            self.model.clone()
        };
        encode_splats(
            &preview_model,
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
