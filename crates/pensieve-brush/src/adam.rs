//! The pinned trainer keeps its moments private. Keep the actual state used
//! by our update here. SH variance comes directly from the raster backward.
use brush_render::Splats;
use burn::{
    module::Param,
    tensor::{Device, Gradients, Int, Tensor, TensorData, s},
};
use pensieve_engine::retrain::{Plane, Planes};
use pensieve_engine::{LearningRates, PackedGaussians, StepError};
use pollster::block_on;

pub(crate) mod pool;
mod selective;

pub(super) type Capture = Option<(Planes, Plane)>;

#[derive(Default)]
pub(super) struct Adam {
    pub(super) updates: u32,
    pub(super) active_len: usize,
    pub(super) capacity: usize,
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
        let prev_t = self.transform.as_ref().map(|m| Moments {
            first: if m.first.dims()[0] > n {
                m.first.clone().slice(s![0..n, ..])
            } else {
                m.first.clone()
            },
            second: if m.second.dims()[0] > n {
                m.second.clone().slice(s![0..n, ..])
            } else {
                m.second.clone()
            },
        });
        let prev_c = self.color.as_ref().map(|m| Moments {
            first: if m.first.dims()[0] > n {
                m.first.clone().slice(s![0..n, .., ..])
            } else {
                m.first.clone()
            },
            second: if m.second.dims()[0] > n {
                m.second.clone().slice(s![0..n, .., ..])
            } else {
                m.second.clone()
            },
        });
        let prev_o = self.opacity.as_ref().map(|m| Moments {
            first: if m.first.dims()[0] > n {
                m.first.clone().slice(s![0..n])
            } else {
                m.first.clone()
            },
            second: if m.second.dims()[0] > n {
                m.second.clone().slice(s![0..n])
            } else {
                m.second.clone()
            },
        });
        let transform = Moments::advance::<AUDIT>(prev_t.as_ref(), t, None)?;
        let color = Moments::advance::<AUDIT>(prev_c.as_ref(), c, Some(sh_square))?;
        let opacity = Moments::advance::<AUDIT>(prev_o.as_ref(), o, None)?;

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
                active_len: n,
                capacity: n,
                transform: Some(transform),
                color: Some(color),
                opacity: Some(opacity),
            },
        ))
    }

    /// Visible-Only Selective Adam (A3): only Gaussians with `visible[gid] > 0.0`
    /// update their parameters and Adam moments `(m, v)`. Invisible Gaussians and
    /// inactive SH bands (`active_sh_count..k`) are left bit-for-bit untouched.
    ///
    /// Uses fused zero-`unsafe` CubeCL kernels that execute strictly in-place
    /// when parameter and moment tensors are uniquely referenced.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_visible_in_place(
        &mut self,
        model: &mut Splats,
        mut gradients: Gradients,
        sh_square: Tensor<3>,
        visible: Tensor<1>,
        rates: LearningRates,
        step: u32,
        active_sh_count: usize,
        sh_grad_override: Option<Tensor<3>>,
        capture: Option<&mut Capture>,
    ) -> Result<(), StepError> {
        let ad_device = model.device();
        let device = ad_device.clone().inner();
        let [n, k, channels] = model.sh_coeffs.val().dims();
        let n_u32 = u32::try_from(n).map_err(|_| StepError::InvalidModel)?;
        let k_u32 = u32::try_from(k).map_err(|_| StepError::InvalidModel)?;
        let active_u32 = u32::try_from(active_sh_count).map_err(|_| StepError::InvalidModel)?;
        if channels != 3
            || n == 0
            || sh_square.dims() != [n, 1, 1]
            || visible.dims() != [n]
            || active_sh_count == 0
            || active_sh_count > k
            || !matches!(active_sh_count, 1 | 4 | 9 | 16 | 25)
        {
            return Err(StepError::MissingGradient);
        }
        let next_updates = self.updates.checked_add(1).ok_or(StepError::Finished)?;
        let inv_bc1 = 1.0_f32 / (1.0_f32 - 0.9_f32.powi(step as i32));
        let inv_bc2 = 1.0_f32 / (1.0_f32 - 0.999_f32.powi(step as i32));
        if !inv_bc1.is_finite() || !inv_bc2.is_finite() {
            return Err(StepError::Finished);
        }

        let t = model
            .transforms
            .grad_remove(&mut gradients)
            .ok_or(StepError::MissingGradient)?;
        let c_active = match sh_grad_override {
            Some(active_grad) => {
                if active_grad.dims() != [n, active_sh_count, 3] {
                    return Err(StepError::MissingGradient);
                }
                active_grad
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
                    raw.slice(s![.., 0..active_sh_count, ..])
                } else {
                    raw
                }
            }
        };
        let o = model
            .raw_opacities
            .grad_remove(&mut gradients)
            .ok_or(StepError::MissingGradient)?;
        drop(gradients);

        if t.dims() != [n, 10] || c_active.dims() != [n, active_sh_count, 3] || o.dims() != [n] {
            return Err(StepError::MissingGradient);
        }
        if let Some(input) = capture {
            let c_full = if active_sh_count < k {
                let zeros = Tensor::<3>::zeros([n, k - active_sh_count, 3], &device);
                Tensor::cat(vec![c_active.clone(), zeros], 1)
            } else {
                c_active.clone()
            };
            *input = Some(([read(&t)?, read(&c_full)?, read(&o)?], read(&sh_square)?));
        }

        let prev_t = self.transform.take().unwrap_or_else(|| Moments {
            first: Tensor::zeros([n, 10], &device),
            second: Tensor::zeros([n, 10], &device),
        });
        let prev_c = self.color.take().unwrap_or_else(|| Moments {
            first: Tensor::zeros([n, k, 3], &device),
            second: Tensor::zeros([n, 1, 1], &device),
        });
        let prev_o = self.opacity.take().unwrap_or_else(|| Moments {
            first: Tensor::zeros([n], &device),
            second: Tensor::zeros([n], &device),
        });
        let cap = prev_o.first.dims()[0];
        if cap < n
            || prev_o.second.dims()[0] != cap
            || prev_t.first.dims() != [cap, 10]
            || prev_t.second.dims() != [cap, 10]
            || prev_c.first.dims() != [cap, k, 3]
            || prev_c.second.dims() != [cap, 1, 1]
        {
            return Err(StepError::InvalidModel);
        }

        let t_param = take_param(&mut model.transforms, &ad_device);
        let (t_id, t_val, t_mapper) = t_param.consume();
        let (new_t_param, new_t_first, new_t_second) = selective::step_transforms(
            t_val.inner(),
            t,
            prev_t.first,
            prev_t.second,
            visible.clone(),
            selective::TransformsAdamArgs {
                n: n_u32,
                lr_pos: rates.position as f32,
                lr_rot: rates.rotation as f32,
                lr_scale: rates.scale as f32,
                inv_bc1,
                inv_bc2,
            },
        );
        model.transforms = Param::from_mapped_value(
            t_id,
            Tensor::from_inner(new_t_param).require_grad(),
            t_mapper,
        );

        let c_param = take_param(&mut model.sh_coeffs, &ad_device);
        let (c_id, c_val, c_mapper) = c_param.consume();
        let (new_c_param, new_c_first, new_c_second) = selective::step_sh(
            c_val.inner(),
            c_active,
            sh_square,
            prev_c.first,
            prev_c.second,
            visible.clone(),
            selective::ShAdamArgs {
                n: n_u32,
                total_k: k_u32,
                active_k: active_u32,
                lr_dc: rates.color_dc as f32,
                lr_rest: rates.color_rest as f32,
                inv_bc1,
                inv_bc2,
            },
        );
        model.sh_coeffs = Param::from_mapped_value(
            c_id,
            Tensor::from_inner(new_c_param).require_grad(),
            c_mapper,
        );

        let o_param = take_param(&mut model.raw_opacities, &ad_device);
        let (o_id, o_val, o_mapper) = o_param.consume();
        let (new_o_param, new_o_first, new_o_second) = selective::step_opacity(
            o_val.inner(),
            o,
            prev_o.first,
            prev_o.second,
            visible,
            selective::OpacityAdamArgs {
                n: n_u32,
                lr: rates.opacity as f32,
                inv_bc1,
                inv_bc2,
            },
        );
        model.raw_opacities = Param::from_mapped_value(
            o_id,
            Tensor::from_inner(new_o_param).require_grad(),
            o_mapper,
        );

        self.updates = next_updates;
        self.active_len = n;
        self.capacity = cap;
        self.transform = Some(Moments {
            first: new_t_first,
            second: new_t_second,
        });
        self.color = Some(Moments {
            first: new_c_first,
            second: new_c_second,
        });
        self.opacity = Some(Moments {
            first: new_o_first,
            second: new_o_second,
        });
        Ok(())
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn has_moments(&self) -> bool {
        self.transform.is_some() || self.color.is_some() || self.opacity.is_some()
    }

    /// Synchronize Adam first/second moments with a topology refinement using
    /// preallocated capacity (`target_capacity >= final_n`):
    ///
    /// - When `pruned_count == 0` and `final_n <= current_capacity == target_capacity`,
    ///   zeros reset parents and appended tail rows strictly in-place with zero
    ///   GPU allocation and zero copies of surviving rows.
    /// - Otherwise runs a single fused CubeCL `remap_rows` gather/zero-fill
    ///   pass per moment tensor directly into `[target_capacity, ...]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn remap_pooled(
        &mut self,
        device: &Device,
        old_n: usize,
        final_n: usize,
        target_capacity: usize,
        pruned_count: usize,
        remap_src_indices: Option<&Tensor<1, Int>>,
        reset_positions: Option<&Tensor<1, Int>>,
    ) {
        if !self.has_moments() {
            return;
        }
        let target_capacity = target_capacity.max(final_n);
        if pruned_count == 0 && final_n <= self.capacity && target_capacity == self.capacity {
            let (reset_idx, n_reset) = match reset_positions {
                Some(idx) if idx.dims()[0] > 0 => (idx.clone(), idx.dims()[0]),
                _ => (Tensor::<1, Int>::zeros([1], device), 0),
            };
            if n_reset > 0 || final_n > old_n {
                if let Some(m) = self.transform.take() {
                    self.transform = Some(Moments {
                        first: pool::reset_rows_and_tail_in_place(
                            m.first,
                            reset_idx.clone(),
                            n_reset,
                            old_n,
                            final_n,
                        ),
                        second: pool::reset_rows_and_tail_in_place(
                            m.second,
                            reset_idx.clone(),
                            n_reset,
                            old_n,
                            final_n,
                        ),
                    });
                }
                if let Some(m) = self.color.take() {
                    self.color = Some(Moments {
                        first: pool::reset_rows_and_tail_in_place(
                            m.first,
                            reset_idx.clone(),
                            n_reset,
                            old_n,
                            final_n,
                        ),
                        second: pool::reset_rows_and_tail_in_place(
                            m.second,
                            reset_idx.clone(),
                            n_reset,
                            old_n,
                            final_n,
                        ),
                    });
                }
                if let Some(m) = self.opacity.take() {
                    self.opacity = Some(Moments {
                        first: pool::reset_rows_and_tail_in_place(
                            m.first,
                            reset_idx.clone(),
                            n_reset,
                            old_n,
                            final_n,
                        ),
                        second: pool::reset_rows_and_tail_in_place(
                            m.second, reset_idx, n_reset, old_n, final_n,
                        ),
                    });
                }
            }
            self.active_len = final_n;
            return;
        }

        let Some(src_idx) = remap_src_indices else {
            return;
        };
        if let Some(m) = self.transform.take() {
            self.transform = Some(Moments {
                first: pool::remap_rows(m.first, src_idx.clone(), final_n, target_capacity),
                second: pool::remap_rows(m.second, src_idx.clone(), final_n, target_capacity),
            });
        }
        if let Some(m) = self.color.take() {
            self.color = Some(Moments {
                first: pool::remap_rows(m.first, src_idx.clone(), final_n, target_capacity),
                second: pool::remap_rows(m.second, src_idx.clone(), final_n, target_capacity),
            });
        }
        if let Some(m) = self.opacity.take() {
            self.opacity = Some(Moments {
                first: pool::remap_rows(m.first, src_idx.clone(), final_n, target_capacity),
                second: pool::remap_rows(m.second, src_idx.clone(), final_n, target_capacity),
            });
        }
        self.active_len = final_n;
        self.capacity = target_capacity;
    }

    /// Read-only view of the active Adam second moment (`exp_avg_sq`) for
    /// `raw_opacities` (`[active_n]`).
    pub(super) fn opacity_second_moment(&self, n: usize) -> Option<Tensor<1>> {
        self.opacity.as_ref().map(|m| {
            if m.second.dims()[0] > n {
                m.second.clone().slice(s![0..n])
            } else {
                m.second.clone()
            }
        })
    }

    pub(super) fn reset_opacity_moments(&mut self, device: &Device, n: usize) {
        if let Some(m) = self.opacity.take() {
            let cap = m.first.dims()[0];
            if n <= cap && m.second.dims()[0] == cap {
                let (first, second) = pool::zero_pair_prefix(m.first, m.second, n);
                self.opacity = Some(Moments { first, second });
            } else {
                self.opacity = Some(Moments {
                    first: Tensor::zeros([n], device),
                    second: Tensor::zeros([n], device),
                });
            }
        }
    }
}

fn take_param<const D: usize>(param: &mut Param<Tensor<D>>, device: &Device) -> Param<Tensor<D>> {
    let id = param.id;
    let placeholder = Param::uninitialized(
        id,
        move |d, _| Tensor::<D>::zeros([1; D], d),
        device.clone(),
        false,
        burn::tensor::Shape::from([1; D]),
    );
    std::mem::replace(param, placeholder)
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

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::BrushViewer;
    use brush_render::gaussian_splats::SplatRenderMode;
    use pensieve_gpu::{Gpu, Source};

    fn cpu_adam_step(
        param: f32,
        grad: f32,
        m_prev: f32,
        v_prev: f32,
        sq_override: Option<f32>,
        lr: f32,
        step: u32,
    ) -> (f32, f32, f32) {
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let m_new = m_prev * beta1 + grad * (1.0 - beta1);
        let sq = sq_override.unwrap_or(grad * grad);
        let v_new = v_prev * beta2 + sq * (1.0 - beta2);
        let inv_bc1 = 1.0_f32 / (1.0_f32 - beta1.powi(step as i32));
        let inv_bc2 = 1.0_f32 / (1.0_f32 - beta2.powi(step as i32));
        let mean = m_new * inv_bc1;
        let rms = (v_new * inv_bc2).sqrt();
        let delta = (mean / (rms + 1e-15_f32)) * lr;
        (param - delta, m_new, v_new)
    }

    #[test]
    fn selective_adam_preserves_invisible_updates_visible_and_respects_active_sh() {
        if std::env::var_os("PENSIEVE_SELECTIVE_ADAM_UNIT_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "adam::tests::selective_adam_preserves_invisible_updates_visible_and_respects_active_sh",
                    "--nocapture",
                ])
                .env("PENSIEVE_SELECTIVE_ADAM_UNIT_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }

        let source = block_on(Source::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
        drop(preview);

        // Build a 4-splat degree-3 (k=16) model on the autodiff device.
        let n = 4usize;
        let k = 16usize;
        let ad_device: Device = Device::from(brush.device.clone()).autodiff();
        let inner_device = ad_device.clone().inner();

        let init_t: Vec<f32> = (0..n * 10).map(|i| 0.25 + (i as f32) * 0.03).collect();
        let init_sh: Vec<f32> = (0..n * k * 3).map(|i| -0.4 + (i as f32) * 0.01).collect();
        let init_o: Vec<f32> = vec![-0.5, 0.2, 0.8, -0.1];

        let mut model = Splats::from_raw(
            init_t
                .as_chunks::<10>()
                .0
                .iter()
                .flat_map(|r| [r[0], r[1], r[2]])
                .collect(),
            init_t
                .as_chunks::<10>()
                .0
                .iter()
                .flat_map(|r| [r[3], r[4], r[5], r[6]])
                .collect(),
            init_t
                .as_chunks::<10>()
                .0
                .iter()
                .flat_map(|r| [r[7], r[8], r[9]])
                .collect(),
            init_sh.clone(),
            init_o.clone(),
            SplatRenderMode::Default,
            &ad_device,
        );
        // Set exact transform layout `[pos(3), rot(4), log_scale(3)]`.
        model.transforms = model.transforms.map(|_| {
            Tensor::<2>::from_data(TensorData::new(init_t.clone(), [n, 10]), &inner_device)
                .autodiff()
                .require_grad()
        });
        model.sh_coeffs = model.sh_coeffs.map(|_| {
            Tensor::<3>::from_data(TensorData::new(init_sh.clone(), [n, k, 3]), &inner_device)
                .autodiff()
                .require_grad()
        });
        model.raw_opacities = model.raw_opacities.map(|_| {
            Tensor::<1>::from_data(TensorData::new(init_o.clone(), [n]), &inner_device)
                .autodiff()
                .require_grad()
        });

        // Pre-seed non-zero Adam moments so we can verify invisible rows do NOT decay.
        let prev_tm: Vec<f32> = (0..n * 10).map(|i| 0.01 * ((i as f32) - 5.0)).collect();
        let prev_tv: Vec<f32> = (0..n * 10).map(|i| 1e-4 * ((i + 1) as f32)).collect();
        let prev_cm: Vec<f32> = (0..n * k * 3)
            .map(|i| 0.005 * ((i as f32) - 10.0))
            .collect();
        let prev_cv: Vec<f32> = vec![2e-4, 3e-4, 4e-4, 5e-4];
        let prev_om: Vec<f32> = vec![0.02, -0.03, 0.04, -0.05];
        let prev_ov: Vec<f32> = vec![1e-3, 2e-3, 3e-3, 4e-3];

        let mut adam = Adam {
            updates: 4,
            active_len: n,
            capacity: n,
            transform: Some(Moments {
                first: Tensor::from_data(TensorData::new(prev_tm.clone(), [n, 10]), &inner_device),
                second: Tensor::from_data(TensorData::new(prev_tv.clone(), [n, 10]), &inner_device),
            }),
            color: Some(Moments {
                first: Tensor::from_data(
                    TensorData::new(prev_cm.clone(), [n, k, 3]),
                    &inner_device,
                ),
                second: Tensor::from_data(
                    TensorData::new(prev_cv.clone(), [n, 1, 1]),
                    &inner_device,
                ),
            }),
            opacity: Some(Moments {
                first: Tensor::from_data(TensorData::new(prev_om.clone(), [n]), &inner_device),
                second: Tensor::from_data(TensorData::new(prev_ov.clone(), [n]), &inner_device),
            }),
        };

        // Splats 0 and 2 are visible; splats 1 and 3 are invisible (even if non-zero
        // gradients are supplied, invisible splats MUST remain bit-for-bit untouched).
        let vis_vec = vec![1.0_f32, 0.0, 1.0, 0.0];
        let visible = Tensor::<1>::from_data(TensorData::new(vis_vec.clone(), [n]), &inner_device);
        let active_k = 4usize; // degree 1 (bands 0..4 active, 4..16 frozen)

        let grad_t: Vec<f32> = (0..n * 10).map(|i| 0.05 * ((i as f32) - 12.0)).collect();
        let grad_c_active: Vec<f32> = (0..n * active_k * 3)
            .map(|i| -0.02 * ((i as f32) - 7.0))
            .collect();
        let grad_o: Vec<f32> = vec![0.15, -0.25, 0.35, -0.45];
        let sh_sq_vec: Vec<f32> = vec![0.008, 0.009, 0.011, 0.012];

        // Synthesize gradients via a linear loss whose gradient equals our test vectors.
        let wt = Tensor::<2>::from_data(TensorData::new(grad_t.clone(), [n, 10]), &inner_device)
            .autodiff();
        let wo =
            Tensor::<1>::from_data(TensorData::new(grad_o.clone(), [n]), &inner_device).autodiff();
        let loss = (model.transforms.val() * wt).sum() + (model.raw_opacities.val() * wo).sum();
        let gradients = loss.backward();

        let sh_grad_override = Tensor::<3>::from_data(
            TensorData::new(grad_c_active.clone(), [n, active_k, 3]),
            &inner_device,
        );
        let sh_square =
            Tensor::<3>::from_data(TensorData::new(sh_sq_vec.clone(), [n, 1, 1]), &inner_device);

        let rates = LearningRates {
            position: 1.6e-4,
            rotation: 1e-3,
            scale: 5e-3,
            color_dc: 2e-3,
            color_rest: 2e-4,
            opacity: 1.2e-2,
        };
        let step = 5_u32;

        adam.update_visible_in_place(
            &mut model,
            gradients,
            sh_square,
            visible,
            rates,
            step,
            active_k,
            Some(sh_grad_override),
            None,
        )
        .unwrap();
        assert_eq!(adam.updates, 5);

        let out_t = checked(&model.transforms.val().inner(), StepError::Readback).unwrap();
        let out_sh = checked(&model.sh_coeffs.val().inner(), StepError::Readback).unwrap();
        let out_o = checked(&model.raw_opacities.val().inner(), StepError::Readback).unwrap();
        let out_tm = checked(&adam.transform.as_ref().unwrap().first, StepError::Readback).unwrap();
        let out_tv = checked(
            &adam.transform.as_ref().unwrap().second,
            StepError::Readback,
        )
        .unwrap();
        let out_cm = checked(&adam.color.as_ref().unwrap().first, StepError::Readback).unwrap();
        let out_cv = checked(&adam.color.as_ref().unwrap().second, StepError::Readback).unwrap();
        let out_om = checked(&adam.opacity.as_ref().unwrap().first, StepError::Readback).unwrap();
        let out_ov = checked(&adam.opacity.as_ref().unwrap().second, StepError::Readback).unwrap();

        for gid in 0..n {
            let is_vis = vis_vec[gid] > 0.0;
            // Transforms [N, 10]
            for c in 0..10 {
                let idx = gid * 10 + c;
                if !is_vis {
                    assert_eq!(
                        out_t[idx].to_bits(),
                        init_t[idx].to_bits(),
                        "invis t[{gid},{c}]"
                    );
                    assert_eq!(
                        out_tm[idx].to_bits(),
                        prev_tm[idx].to_bits(),
                        "invis tm[{gid},{c}]"
                    );
                    assert_eq!(
                        out_tv[idx].to_bits(),
                        prev_tv[idx].to_bits(),
                        "invis tv[{gid},{c}]"
                    );
                } else {
                    let lr = if c < 3 {
                        rates.position as f32
                    } else if c < 7 {
                        rates.rotation as f32
                    } else {
                        rates.scale as f32
                    };
                    let (ep, em, ev) = cpu_adam_step(
                        init_t[idx],
                        grad_t[idx],
                        prev_tm[idx],
                        prev_tv[idx],
                        None,
                        lr,
                        step,
                    );
                    assert!(
                        (out_t[idx] - ep).abs() <= 1e-6,
                        "vis t[{gid},{c}]: {} vs {ep}",
                        out_t[idx]
                    );
                    assert!((out_tm[idx] - em).abs() <= 1e-6, "vis tm[{gid},{c}]");
                    assert!((out_tv[idx] - ev).abs() <= 1e-6, "vis tv[{gid},{c}]");
                }
            }
            // SH [N, K, 3] & v [N, 1, 1]
            if !is_vis {
                assert_eq!(
                    out_cv[gid].to_bits(),
                    prev_cv[gid].to_bits(),
                    "invis cv[{gid}]"
                );
                for e in 0..k * 3 {
                    let idx = gid * k * 3 + e;
                    assert_eq!(
                        out_sh[idx].to_bits(),
                        init_sh[idx].to_bits(),
                        "invis sh[{gid},{e}]"
                    );
                    assert_eq!(
                        out_cm[idx].to_bits(),
                        prev_cm[idx].to_bits(),
                        "invis cm[{gid},{e}]"
                    );
                }
            } else {
                for e in 0..k * 3 {
                    let p_idx = gid * k * 3 + e;
                    if e < active_k * 3 {
                        let g = grad_c_active[gid * active_k * 3 + e];
                        let lr = if e < 3 {
                            rates.color_dc as f32
                        } else {
                            rates.color_rest as f32
                        };
                        let (ep, em, ev) = cpu_adam_step(
                            init_sh[p_idx],
                            g,
                            prev_cm[p_idx],
                            prev_cv[gid],
                            Some(sh_sq_vec[gid]),
                            lr,
                            step,
                        );
                        assert!(
                            (out_sh[p_idx] - ep).abs() <= 1e-6,
                            "vis sh[{gid},{e}]: {} vs {ep}",
                            out_sh[p_idx]
                        );
                        assert!((out_cm[p_idx] - em).abs() <= 1e-6, "vis cm[{gid},{e}]");
                        if e == 0 {
                            assert!((out_cv[gid] - ev).abs() <= 1e-7, "vis cv[{gid}]");
                        }
                    } else {
                        // Inactive SH bands must remain bit-for-bit untouched.
                        assert_eq!(
                            out_sh[p_idx].to_bits(),
                            init_sh[p_idx].to_bits(),
                            "frozen sh[{gid},{e}]"
                        );
                        assert_eq!(
                            out_cm[p_idx].to_bits(),
                            prev_cm[p_idx].to_bits(),
                            "frozen cm[{gid},{e}]"
                        );
                    }
                }
            }
            // Opacity [N]
            if !is_vis {
                assert_eq!(
                    out_o[gid].to_bits(),
                    init_o[gid].to_bits(),
                    "invis o[{gid}]"
                );
                assert_eq!(
                    out_om[gid].to_bits(),
                    prev_om[gid].to_bits(),
                    "invis om[{gid}]"
                );
                assert_eq!(
                    out_ov[gid].to_bits(),
                    prev_ov[gid].to_bits(),
                    "invis ov[{gid}]"
                );
            } else {
                let (ep, em, ev) = cpu_adam_step(
                    init_o[gid],
                    grad_o[gid],
                    prev_om[gid],
                    prev_ov[gid],
                    None,
                    rates.opacity as f32,
                    step,
                );
                assert!(
                    (out_o[gid] - ep).abs() <= 1e-6,
                    "vis o[{gid}]: {} vs {ep}",
                    out_o[gid]
                );
                assert!((out_om[gid] - em).abs() <= 1e-6, "vis om[{gid}]");
                assert!((out_ov[gid] - ev).abs() <= 1e-6, "vis ov[{gid}]");
            }
        }

        drop(model);
        drop(adam);
        drop(brush);
        gpu.handles().wait(None).unwrap();
        let h = gpu.asset_store().cpu_ledger().snapshot();
        let g = gpu.ledger().snapshot();
        assert_eq!((h.active, h.reserved, g.active, g.reserved), (0, 0, 0, 0));
    }

    #[test]
    fn selective_adam_cold_start_aliasing_and_remap_preserve_invariants() {
        if std::env::var_os("PENSIEVE_SELECTIVE_ADAM_REMAP_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "adam::tests::selective_adam_cold_start_aliasing_and_remap_preserve_invariants",
                    "--nocapture",
                ])
                .env("PENSIEVE_SELECTIVE_ADAM_REMAP_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }

        let source = block_on(Source::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
        drop(preview);

        let n = 4usize;
        let k = 4usize;
        let ad_device: Device = Device::from(brush.device.clone()).autodiff();
        let inner_device = ad_device.clone().inner();

        let init_t: Vec<f32> = (0..n * 10).map(|i| 0.1 + (i as f32) * 0.02).collect();
        let init_sh: Vec<f32> = (0..n * k * 3).map(|i| -0.2 + (i as f32) * 0.01).collect();
        let init_o: Vec<f32> = vec![0.1, -0.3, 0.5, -0.7];

        let mut model = Splats::from_raw(
            vec![0.0; n * 3],
            [1.0, 0.0, 0.0, 0.0].repeat(n),
            vec![-2.0; n * 3],
            init_sh.clone(),
            init_o.clone(),
            SplatRenderMode::Default,
            &ad_device,
        );
        model.transforms = model.transforms.map(|_| {
            Tensor::<2>::from_data(TensorData::new(init_t.clone(), [n, 10]), &inner_device)
                .autodiff()
                .require_grad()
        });

        // Hold an external clone of `model` to force the aliased copy fallback (`!can_mut()`).
        let aliased_clone = model.clone();
        let mut adam = Adam::default();
        let vis1 = Tensor::<1>::from_floats([1.0, 0.0, 0.0, 1.0], &inner_device);
        let grad_t = Tensor::<2>::from_data(
            TensorData::new(vec![0.1_f32; n * 10], [n, 10]),
            &inner_device,
        )
        .autodiff();
        let grad_sh = Tensor::<3>::from_data(
            TensorData::new(vec![0.05_f32; n * k * 3], [n, k, 3]),
            &inner_device,
        )
        .autodiff();
        let grad_o = Tensor::<1>::from_floats([0.2, 0.2, 0.2, 0.2], &inner_device).autodiff();
        let loss = (model.transforms.val() * grad_t).sum()
            + (model.sh_coeffs.val() * grad_sh).sum()
            + (model.raw_opacities.val() * grad_o).sum();
        let grads = loss.backward();
        let sh_sq = Tensor::<3>::from_data(
            TensorData::new(vec![0.0025_f32; n], [n, 1, 1]),
            &inner_device,
        );
        let rates = LearningRates {
            position: 1e-4,
            rotation: 1e-3,
            scale: 5e-3,
            color_dc: 2e-3,
            color_rest: 2e-4,
            opacity: 1.2e-2,
        };

        adam.update_visible_in_place(&mut model, grads, sh_sq, vis1, rates, 1, k, None, None)
            .unwrap();

        // External aliased clone must NOT have been mutated.
        let alias_t =
            checked(&aliased_clone.transforms.val().inner(), StepError::Readback).unwrap();
        assert_eq!(
            alias_t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            init_t.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        drop(aliased_clone);

        // Cold-start invisible rows (1, 2) must keep exact initial params and zero moments.
        let step1_o = checked(&model.raw_opacities.val().inner(), StepError::Readback).unwrap();
        let step1_om = checked(&adam.opacity.as_ref().unwrap().first, StepError::Readback).unwrap();
        let step1_ov =
            checked(&adam.opacity.as_ref().unwrap().second, StepError::Readback).unwrap();
        for &invis in &[1usize, 2] {
            assert_eq!(step1_o[invis].to_bits(), init_o[invis].to_bits());
            assert_eq!(step1_om[invis].to_bits(), 0.0_f32.to_bits());
            assert_eq!(step1_ov[invis].to_bits(), 0.0_f32.to_bits());
        }
        assert_ne!(step1_o[0].to_bits(), init_o[0].to_bits());
        assert!(step1_ov[0] > 0.0 && step1_ov[3] > 0.0);

        // Remap topology: prune row 1 (keep [0, 2, 3]), reset split parent at kept_pos=0, append 2 children -> 5 splats.
        let src_idx = Tensor::<1, Int>::from_ints([-1, 2, 3, -1, -1], &inner_device);
        let reset = Tensor::<1, Int>::from_ints([0], &inner_device);
        adam.remap_pooled(&inner_device, n, 5, 5, 1, Some(&src_idx), Some(&reset));
        assert_eq!(adam.transform.as_ref().unwrap().first.dims(), [5, 10]);
        assert_eq!(adam.color.as_ref().unwrap().first.dims(), [5, k, 3]);
        assert_eq!(adam.color.as_ref().unwrap().second.dims(), [5, 1, 1]);
        assert_eq!(adam.opacity.as_ref().unwrap().second.dims(), [5]);

        let remapped_ov =
            checked(&adam.opacity.as_ref().unwrap().second, StepError::Readback).unwrap();
        assert_eq!(remapped_ov[0], 0.0); // reset parent
        assert_eq!(remapped_ov[1], 0.0); // formerly invisible row 2
        assert_eq!(remapped_ov[2].to_bits(), step1_ov[3].to_bits()); // preserved row 3
        assert_eq!(remapped_ov[3], 0.0); // appended child 0
        assert_eq!(remapped_ov[4], 0.0); // appended child 1

        // Check E5 pruning compatibility: preserved visible splat (row 2) outranks zero-v rows.
        let remapped_opac = vec![0.0_f32; 5];
        let pruned = crate::photo::densify::select_adam_second_moment_prune(
            &[0, 1, 2, 3, 4],
            &remapped_opac,
            &remapped_ov,
            0.2,
            1,
        );
        assert_eq!(pruned.len(), 1);
        assert_ne!(
            pruned[0], 2,
            "high-second-moment visible splat must not be pruned first"
        );

        drop(model);
        drop(adam);
        drop(brush);
        gpu.handles().wait(None).unwrap();
        let h = gpu.asset_store().cpu_ledger().snapshot();
        let g = gpu.ledger().snapshot();
        assert_eq!((h.active, h.reserved, g.active, g.reserved), (0, 0, 0, 0));
    }

    #[test]
    fn selective_adam_visibility_compensation_bounds_and_identity() {
        assert_eq!(crate::selective_adam_visibility_compensation(100, 0), 1.0);
        assert_eq!(crate::selective_adam_visibility_compensation(100, 100), 1.0);
        assert_eq!(crate::selective_adam_visibility_compensation(100, 120), 1.0);
        let half = crate::selective_adam_visibility_compensation(100, 50);
        assert!((half - 2.0_f64.powf(0.75)).abs() < 1e-12);
        let quarter = crate::selective_adam_visibility_compensation(100, 25);
        assert!(quarter > half);
        assert_eq!(
            crate::selective_adam_visibility_compensation(100_000, 1),
            crate::SELECTIVE_ADAM_VISIBILITY_COMP_MAX
        );
    }
}
