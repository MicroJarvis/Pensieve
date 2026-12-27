//! Local synthetic validation only (decision 173). This
//! attachment owns the existing GPU import instead of the #97 preview port.
use crate::{RenderCamera, SplatFields};
use brush_cube::CubeDevice;
use brush_loss::{ImageLossConfig, image_loss};
use brush_render::{Splats, bwd::render_splats, gaussian_splats::SplatRenderMode};
use brush_serde::SplatData;
use brush_train::{
    config::TrainConfig,
    to_init_splats,
    train::{BOUND_PERCENTILE, get_splat_bounds},
};
use burn::{
    module::Module,
    tensor::{Device, Int, Tensor, TensorData},
};
use glam::Vec3;
use pensieve_engine::{
    HostBatch, LearningRates, MaskPolicy, PackedGaussians, StepError, StepReport, TrainingSample,
    TrainingStep,
};
use pensieve_gpu::Gpu;
use pensieve_scene::{AssetId, AssetPoints, EditMasks, camera::Camera};
use pollster::block_on;

mod adam;
mod refinement;
pub use refinement::RefineError;
mod synthetic;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug)]
pub enum Initial {
    Sparse,
    Model,
}

/// The only public input choices select project-authored, fixed data.
pub struct SyntheticDevice<'a> {
    _owner: &'a Gpu,
    device: CubeDevice,
}

impl<'a> SyntheticDevice<'a> {
    pub fn attach(gpu: &'a Gpu) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        if gpu.handles().adapter().get_info().backend != cubecl::wgpu::wgpu::Backend::Metal {
            return Err("internal-training requires Metal".into());
        }
        let (device, ()) = crate::compute::with_scalar(gpu, |_| Ok(()))?;
        Ok(Self {
            _owner: gpu,
            device,
        })
    }

    /// The caller supplies a fresh asset namespace for each independent run.
    pub fn start(
        &self,
        asset: AssetId,
        initial: Initial,
        mask: MaskPolicy,
    ) -> Result<Trainer<'_>, StepError> {
        let device: Device = self.device.clone().into();
        device.seed(synthetic::SEED);
        let input = match initial {
            Initial::Sparse => SplatData {
                means: synthetic::points(),
                rotations: None,
                log_scales: None,
                sh_coeffs: None,
                raw_opacities: None,
            },
            Initial::Model => {
                let fields = SplatFields::from(synthetic::model());
                SplatData {
                    means: fields.positions,
                    rotations: Some(fields.rotations_wxyz),
                    log_scales: Some(fields.log_scales),
                    sh_coeffs: Some(fields.sh),
                    raw_opacities: Some(fields.opacity_logits),
                }
            }
        };
        let mut model = to_init_splats(input, SplatRenderMode::Default, &device);
        if matches!(initial, Initial::Sparse) {
            // A spherical splat has no identifiable rotation. Break the
            // symmetry for this optimizer fixture, retaining the KNN scale
            // and volume. Only the last three columns are log scales.
            let offsets = Tensor::<2>::from_floats(
                [[0., 0., 0., 0., 0., 0., 0., -0.125, 0., 0.125]],
                &device,
            );
            model.transforms = model.transforms.map(|v| v + offsets);
        }
        let bounds = block_on(get_splat_bounds(model.clone(), BOUND_PERCENTILE));
        let parameters = snapshot(&model)?;
        let masks = EditMasks::new(parameters.len()).map_err(|_| StepError::InvalidModel)?;
        let points = AssetPoints::new(asset, parameters, masks, u32::MAX as u64)
            .map_err(|_| StepError::InvalidModel)?;
        Ok(Trainer {
            _device: &self.device,
            config: synthetic::config(),
            extent: f64::from(bounds.median_size()),
            mask,
            points,
            model: model.train(),
            adam: adam::Adam::default(),
            completed: 0,
        })
    }
}

pub struct Trainer<'a> {
    _device: &'a CubeDevice,
    config: TrainConfig,
    extent: f64,
    mask: MaskPolicy,
    points: AssetPoints,
    model: Splats,
    adam: adam::Adam,
    completed: u32,
}

impl Trainer<'_> {
    pub fn points(&self) -> &AssetPoints {
        &self.points
    }

    fn rates(&self) -> LearningRates {
        let c = &self.config;
        let decay = (c.lr_mean_end / c.lr_mean).powf(1. / f64::from(c.total_train_iters));
        LearningRates {
            position: c.lr_mean * decay.powi(self.completed as i32) * self.extent,
            rotation: c.lr_rotation,
            scale: c.lr_scale,
            color_dc: c.lr_coeffs_dc,
            color_rest: c.lr_coeffs_dc / f64::from(c.lr_coeffs_sh_scale),
            opacity: c.lr_opac,
        }
    }
}

// Deliberate synchronous audit of every lane for the tiny validation model.
fn checked<const D: usize>(tensor: &Tensor<D>, error: StepError) -> Result<Vec<f32>, StepError> {
    let data = block_on(tensor.clone().into_data_async()).map_err(|_| StepError::Readback)?;
    let values = data.try_to_vec::<f32>().map_err(|_| StepError::Readback)?;
    if values.is_empty() || !values.iter().all(|v| v.is_finite()) {
        return Err(error);
    }
    Ok(values)
}

fn snapshot(splats: &Splats) -> Result<PackedGaussians, StepError> {
    let [n, k, _] = splats.sh_coeffs.val().dims();
    let error = StepError::NonFiniteParameter;
    PackedGaussians::from_parts(
        n,
        k,
        checked(&splats.transforms.val(), error)?,
        checked(&splats.sh_coeffs.val(), error)?,
        checked(&splats.raw_opacities.val(), error)?,
    )
    .map_err(|_| StepError::InvalidModel)
}

impl TrainingStep<Camera> for Trainer<'_> {
    fn step(
        &mut self,
        sample: TrainingSample,
        batch: &dyn HostBatch<Camera>,
    ) -> Result<StepReport, StepError> {
        if self.completed >= self.config.total_iters() {
            return Err(StepError::Finished);
        }
        let step = self.completed + 1;
        #[cfg(test)]
        let step = tests::inject_number(step);
        let (camera, pixels) = synthetic::unpack(sample, batch)?;
        let mask = self.mask == MaskPolicy::Apply;
        let rates = self.rates();
        #[cfg(test)]
        let (mask, rates) = tests::inject_settings(mask, rates);
        rates.validate()?;

        let gt = Tensor::<2, Int>::from_data(pixels, &self.model.device().inner());
        let output = block_on(render_splats(
            self.model.clone(),
            &camera.raw,
            glam::UVec2::splat(synthetic::SIDE as u32),
            Vec3::ZERO,
        ));
        let objective = image_loss(
            output.img,
            gt,
            ImageLossConfig {
                l1_weight: 1.,
                ssim_weight: 0.,
                mask,
                composite_bg: None,
                alpha_weight: 0.,
            },
        );
        let scalar = objective.clone().inner();
        let mut gradients = block_on(self.model.bwd_validate(objective));
        let loss: f32 = scalar.try_into_scalar().map_err(|_| StepError::Readback)?;
        if !loss.is_finite() {
            return Err(StepError::InvalidLoss);
        }
        let sh_square = output
            .coeffs_grad_sq_holder
            .grad_remove(&mut gradients)
            .ok_or(StepError::MissingGradient)?
            .without_autodiff();
        let (model, adam) =
            self.adam
                .update(self.model.clone(), gradients, sh_square, rates, step)?;
        #[cfg(test)]
        let model = tests::inject_parameter(model);
        let parameters = snapshot(&model)?;
        self.points
            .replace_parameters(self.points.version(), parameters)
            .map_err(|_| StepError::InvalidModel)?;
        self.model = model;
        self.adam = adam;
        self.completed = step;
        Ok(StepReport {
            step,
            sample,
            loss,
            visible: output.num_visible,
            rates,
        })
    }
}
