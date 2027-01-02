//! The pinned trainer keeps its moments private. Keep the actual state used
//! by our update here. SH variance comes directly from the raster backward.
use brush_render::Splats;
use burn::{
    module::Param,
    tensor::{Device, Gradients, IndexingUpdateOp::Assign, Int, Tensor, TensorData, s},
};
use pensieve_engine::retrain::{Plane, Planes};
use pensieve_engine::{LearningRates, PackedGaussians, StepError};
use pollster::block_on;

pub(super) type Capture = Option<(Planes, Plane)>;

#[derive(Default)]
pub(super) struct Adam {
    pub(super) updates: u32,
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
    fn advance<const AUDIT: bool>(
        previous: Option<&Self>,
        gradient: Tensor<D>,
        squared: Option<Tensor<D>>,
    ) -> Result<Self, StepError> {
        let square = squared.unwrap_or_else(|| gradient.clone().powi_scalar(2));
        let next = Self {
            first: average(previous.map(|m| &m.first), gradient, 0.9),
            second: average(previous.map(|m| &m.second), square, 0.999),
        };
        #[cfg(all(test, feature = "internal-training"))]
        let next = crate::full_step::tests::inject_moment(next);
        // #128 audits every lane. Live training keeps moments resident.
        if AUDIT {
            checked(&next.first, StepError::NonFiniteFirstMoment)?;
            checked(&next.second, StepError::NonFiniteSecondMoment)?;
        }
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
    pub(super) fn update<const AUDIT: bool>(
        &self,
        model: Splats,
        gradients: Gradients,
        sh_square: Tensor<3>,
        rates: LearningRates,
        step: u32,
        capture: Option<&mut Capture>,
    ) -> Result<(Splats, Self), StepError> {
        let k = model.sh_coeffs.val().dims()[1];
        self.update_with_active_sh::<AUDIT>(
            model, gradients, sh_square, rates, step, k, None, capture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_with_active_sh<const AUDIT: bool>(
        &self,
        mut model: Splats,
        mut gradients: Gradients,
        sh_square: Tensor<3>,
        rates: LearningRates,
        step: u32,
        active_sh_count: usize,
        sh_grad_override: Option<Tensor<3>>,
        capture: Option<&mut Capture>,
    ) -> Result<(Splats, Self), StepError> {
        let device = model.device().inner();
        let [n, k, _] = model.sh_coeffs.val().dims();
        if sh_square.dims() != [n, 1, 1]
            || active_sh_count == 0
            || active_sh_count > k
            || !matches!(active_sh_count, 1 | 4 | 9 | 16 | 25)
        {
            return Err(StepError::MissingGradient);
        }
        let t = model
            .transforms
            .grad_remove(&mut gradients)
            .ok_or(StepError::MissingGradient)?;
        let c = match sh_grad_override {
            Some(active_grad) => {
                if active_grad.dims() != [n, active_sh_count, 3] {
                    return Err(StepError::MissingGradient);
                }
                if active_sh_count < k {
                    let zeros = Tensor::<3>::zeros([n, k - active_sh_count, 3], &device);
                    Tensor::cat(vec![active_grad, zeros], 1)
                } else {
                    active_grad
                }
            }
            None => {
                let raw = model
                    .sh_coeffs
                    .grad_remove(&mut gradients)
                    .ok_or(StepError::MissingGradient)?;
                if raw.dims() != [n, k, 3] {
                    return Err(StepError::MissingGradient);
                }
                if active_sh_count < k {
                    let active = raw.slice(s![.., 0..active_sh_count, ..]);
                    let zeros = Tensor::<3>::zeros([n, k - active_sh_count, 3], &device);
                    Tensor::cat(vec![active, zeros], 1)
                } else {
                    raw
                }
            }
        };
        let o = model
            .raw_opacities
            .grad_remove(&mut gradients)
            .ok_or(StepError::MissingGradient)?;
        if t.dims() != [n, 10] || c.dims() != [n, k, 3] || o.dims() != [n] {
            return Err(StepError::MissingGradient);
        }
        if let Some(input) = capture {
            *input = Some(([read(&t)?, read(&c)?, read(&o)?], read(&sh_square)?));
        }
        let transform = Moments::advance::<AUDIT>(self.transform.as_ref(), t, None)?;
        let color = Moments::advance::<AUDIT>(self.color.as_ref(), c, Some(sh_square))?;
        let opacity = Moments::advance::<AUDIT>(self.opacity.as_ref(), o, None)?;

        let mut columns = [rates.position as f32; 10];
        columns[3..7].fill(rates.rotation as f32);
        columns[7..].fill(rates.scale as f32);
        let mut bands = vec![0.0_f32; k];
        bands[0] = rates.color_dc as f32;
        for slot in bands.iter_mut().take(active_sh_count).skip(1) {
            *slot = rates.color_rest as f32;
        }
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
                updates: self.updates.checked_add(1).ok_or(StepError::Finished)?,
                transform: Some(transform),
                color: Some(color),
                opacity: Some(opacity),
            },
        ))
    }

    /// Synchronize Adam first/second moments with a topology refinement:
    /// optionally gather surviving rows, zero-reset modified split parents, and
    /// append zero-initialized moments for cloned/split children.
    pub(super) fn remap(
        &mut self,
        device: &Device,
        kept: Option<&Tensor<1, Int>>,
        reset_positions: Option<&Tensor<1, Int>>,
        appended: usize,
    ) {
        if let Some(m) = self.transform.as_mut() {
            remap_moments_2d(m, device, kept, reset_positions, appended);
        }
        if let Some(m) = self.color.as_mut() {
            remap_moments_3d(m, device, kept, reset_positions, appended);
        }
        if let Some(m) = self.opacity.as_mut() {
            remap_moments_1d(m, device, kept, reset_positions, appended);
        }
    }

    /// Read-only view of the Adam second moment (`exp_avg_sq`) for `raw_opacities`.
    pub(super) fn opacity_second_moment(&self) -> Option<Tensor<1>> {
        self.opacity.as_ref().map(|m| m.second.clone())
    }

    pub(super) fn reset_opacity_moments(&mut self, device: &Device, n: usize) {
        if let Some(m) = self.opacity.as_mut() {
            m.first = Tensor::zeros([n], device);
            m.second = Tensor::zeros([n], device);
        }
    }
}

fn remap_moments_1d(
    m: &mut Moments<1>,
    device: &Device,
    kept: Option<&Tensor<1, Int>>,
    reset_positions: Option<&Tensor<1, Int>>,
    appended: usize,
) {
    let mut first = m.first.clone();
    let mut second = m.second.clone();
    if let Some(idx) = kept {
        first = first.select(0, idx.clone());
        second = second.select(0, idx.clone());
    }
    if let Some(idx) = reset_positions {
        let count = idx.dims()[0];
        if count > 0 {
            let zeros = Tensor::zeros([count], device);
            first = first.select_assign(0, idx.clone(), zeros.clone(), Assign);
            second = second.select_assign(0, idx.clone(), zeros, Assign);
        }
    }
    if appended > 0 {
        let zeros = Tensor::zeros([appended], device);
        first = Tensor::cat(vec![first, zeros.clone()], 0);
        second = Tensor::cat(vec![second, zeros], 0);
    }
    m.first = first;
    m.second = second;
}

fn remap_moments_2d(
    m: &mut Moments<2>,
    device: &Device,
    kept: Option<&Tensor<1, Int>>,
    reset_positions: Option<&Tensor<1, Int>>,
    appended: usize,
) {
    let mut first = m.first.clone();
    let mut second = m.second.clone();
    if let Some(idx) = kept {
        first = first.select(0, idx.clone());
        second = second.select(0, idx.clone());
    }
    if let Some(idx) = reset_positions {
        let count = idx.dims()[0];
        if count > 0 {
            let cols = first.dims()[1];
            let zeros = Tensor::zeros([count, cols], device);
            first = first.select_assign(0, idx.clone(), zeros.clone(), Assign);
            second = second.select_assign(0, idx.clone(), zeros, Assign);
        }
    }
    if appended > 0 {
        let cols = first.dims()[1];
        let zeros = Tensor::zeros([appended, cols], device);
        first = Tensor::cat(vec![first, zeros.clone()], 0);
        second = Tensor::cat(vec![second, zeros], 0);
    }
    m.first = first;
    m.second = second;
}

fn remap_moments_3d(
    m: &mut Moments<3>,
    device: &Device,
    kept: Option<&Tensor<1, Int>>,
    reset_positions: Option<&Tensor<1, Int>>,
    appended: usize,
) {
    let mut first = m.first.clone();
    let mut second = m.second.clone();
    if let Some(idx) = kept {
        first = first.select(0, idx.clone());
        second = second.select(0, idx.clone());
    }
    if let Some(idx) = reset_positions {
        let count = idx.dims()[0];
        if count > 0 {
            let [_, d1, d2] = first.dims();
            let [_, s1, s2] = second.dims();
            let zeros_first = Tensor::zeros([count, d1, d2], device);
            let zeros_second = Tensor::zeros([count, s1, s2], device);
            first = first.select_assign(0, idx.clone(), zeros_first, Assign);
            second = second.select_assign(0, idx.clone(), zeros_second, Assign);
        }
    }
    if appended > 0 {
        let [_, d1, d2] = first.dims();
        let [_, s1, s2] = second.dims();
        let zeros_first = Tensor::zeros([appended, d1, d2], device);
        let zeros_second = Tensor::zeros([appended, s1, s2], device);
        first = Tensor::cat(vec![first, zeros_first], 0);
        second = Tensor::cat(vec![second, zeros_second], 0);
    }
    m.first = first;
    m.second = second;
}
// Full readbacks are reserved for final publication and validation probes.
pub(crate) fn checked<const D: usize>(
    tensor: &Tensor<D>,
    error: StepError,
) -> Result<Vec<f32>, StepError> {
    let data = block_on(tensor.clone().into_data_async()).map_err(|_| StepError::Readback)?;
    let values = data.try_to_vec::<f32>().map_err(|_| StepError::Readback)?;
    if values.is_empty() || !values.iter().all(|v| v.is_finite()) {
        return Err(error);
    }
    Ok(values)
}

pub(crate) fn snapshot(splats: &Splats) -> Result<PackedGaussians, StepError> {
    let [n, k, channels] = splats.sh_coeffs.val().dims();
    // PackedGaussians checks element counts. Check the actual axes as well
    // before flattening, including on Photo which has no FixedTrainer guard.
    if channels != 3
        || splats.transforms.val().dims() != [n, 10]
        || splats.raw_opacities.val().dims() != [n]
    {
        return Err(StepError::InvalidModel);
    }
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

pub(super) fn read<const D: usize>(tensor: &Tensor<D>) -> Result<Plane, StepError> {
    Ok(Plane {
        shape: tensor.dims().to_vec(),
        values: checked(tensor, StepError::InvalidModel)?,
    })
}
