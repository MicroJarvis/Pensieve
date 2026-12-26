//! The pinned trainer keeps its moments private. Keep the actual state used
//! by our update here. SH variance comes directly from the raster backward.
use super::*;
use burn::{module::Param, tensor::Gradients};

#[derive(Default)]
pub(super) struct Adam {
    pub(super) transform: Option<Moments<2>>,
    pub(super) color: Option<Moments<3>>,
    pub(super) opacity: Option<Moments<1>>,
}

pub(super) struct Moments<const D: usize> {
    pub(super) first: Tensor<D>,
    pub(super) second: Tensor<D>,
}

fn average<const D: usize>(old: Option<&Tensor<D>>, value: Tensor<D>, beta: f32) -> Tensor<D> {
    let weighted = value.mul_scalar(1. - beta);
    match old {
        Some(previous) => previous.clone().mul_scalar(beta) + weighted,
        None => weighted,
    }
}

impl<const D: usize> Moments<D> {
    fn advance(
        previous: Option<&Self>,
        gradient: Tensor<D>,
        squared: Option<Tensor<D>>,
    ) -> Result<Self, StepError> {
        let square = squared.unwrap_or_else(|| gradient.clone().powi_scalar(2));
        let next = Self {
            first: average(previous.map(|m| &m.first), gradient, 0.9),
            second: average(previous.map(|m| &m.second), square, 0.999),
        };
        #[cfg(test)]
        let next = tests::inject_moment(next);
        checked(&next.first, StepError::NonFiniteFirstMoment)?;
        checked(&next.second, StepError::NonFiniteSecondMoment)?;
        Ok(next)
    }

    fn apply(&self, step: u32, param: Param<Tensor<D>>, lr: Tensor<D>) -> Param<Tensor<D>> {
        let corrected = |value: &Tensor<D>, beta: f32| {
            value.clone().mul_scalar(1. / (1. - beta.powi(step as i32)))
        };
        let mean = corrected(&self.first, 0.9);
        let rms = corrected(&self.second, 0.999).sqrt();
        let delta = (mean / rms.add_scalar(1e-15f32)) * lr;
        param.map(|p| Tensor::from_inner(p.inner() - delta).require_grad())
    }
}

impl Adam {
    pub(super) fn update(
        &self,
        mut model: Splats,
        mut gradients: Gradients,
        sh_square: Tensor<3>,
        rates: LearningRates,
        step: u32,
    ) -> Result<(Splats, Self), StepError> {
        let device = model.device().inner();
        let [n, k, _] = model.sh_coeffs.val().dims();
        if sh_square.dims() != [n, 1, 1] {
            return Err(StepError::MissingGradient);
        }
        let transform = Moments::advance(
            self.transform.as_ref(),
            model
                .transforms
                .grad_remove(&mut gradients)
                .ok_or(StepError::MissingGradient)?,
            None,
        )?;
        let color = Moments::advance(
            self.color.as_ref(),
            model
                .sh_coeffs
                .grad_remove(&mut gradients)
                .ok_or(StepError::MissingGradient)?,
            Some(sh_square),
        )?;
        let opacity = Moments::advance(
            self.opacity.as_ref(),
            model
                .raw_opacities
                .grad_remove(&mut gradients)
                .ok_or(StepError::MissingGradient)?,
            None,
        )?;

        let mut columns = [rates.position as f32; 10];
        columns[3..7].fill(rates.rotation as f32);
        columns[7..].fill(rates.scale as f32);
        let mut bands = vec![rates.color_rest as f32; k];
        bands[0] = rates.color_dc as f32;
        model.transforms = transform.apply(
            step,
            model.transforms,
            Tensor::from_data(TensorData::new(columns.to_vec(), [1, 10]), &device),
        );
        model.sh_coeffs = color.apply(
            step,
            model.sh_coeffs,
            Tensor::from_data(TensorData::new(bands, [1, k, 1]), &device),
        );
        model.raw_opacities = opacity.apply(
            step,
            model.raw_opacities,
            Tensor::from_floats([rates.opacity as f32], &device),
        );
        Ok((
            model,
            Self {
                transform: Some(transform),
                color: Some(color),
                opacity: Some(opacity),
            },
        ))
    }
}
