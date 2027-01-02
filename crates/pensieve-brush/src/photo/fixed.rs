//! Checkpointable fixed-topology P2 steps. Keep private Brush/Burn objects
//! here, returning owned host data only at an explicit barrier or audit.
use super::*;
use adam::{Adam, Moments, read};
use pensieve_engine::{
    HostBatch, StepError, StepReport, TrainingSample, TrainingStep,
    retrain::{AdamState, Checkpoint, Plane, Schedule, StepInput},
};
use pensieve_scene::camera::Camera;

pub struct FixedTrainer {
    trainer: PhotoTrainer,
    schedule: Schedule,
    stats: [Tensor<1>; 3],
    stats_step: u32,
    _statistics: Allocation,
}

fn error(e: StepError) -> Error {
    format!("fixed training: {e:?}").into()
}

fn densification_commit(error: pensieve_gpu::AllocationError) -> StepError {
    if error.is_device_lost() {
        StepError::DeviceLost
    } else {
        StepError::Budget
    }
}

impl BrushViewer {
    pub fn fixed_trainer(
        &self,
        model: PackedGaussians,
        schedule: Schedule,
    ) -> Result<FixedTrainer, Error> {
        schedule.rates(0).map_err(error)?;
        let n = model.len();
        let reservation = Gpu::global_ledger()
            .ok_or("no GPU")?
            .reserve_kind(pensieve_gpu::AllocationKind::Gradients, n as u64 * 12)?;
        let trainer = self.photo_trainer(0, model.into())?;
        let device = trainer.model.device().inner();
        let stats = std::array::from_fn(|_| Tensor::zeros([n], &device));
        Ok(FixedTrainer {
            trainer,
            schedule,
            stats,
            stats_step: 0,
            _statistics: reservation.commit(),
        })
    }

    pub fn restore_fixed(
        &self,
        state: Checkpoint,
        schedule: Schedule,
    ) -> Result<FixedTrainer, Error> {
        state.validate().map_err(error)?;
        if state.completed > schedule.steps {
            return Err("step beyond schedule".into());
        }
        let mut run = self.fixed_trainer(state.model, schedule)?;
        run.install_statistics(state.statistics, state.completed);
        if let Some(moments) = state.adam {
            run.trainer.adam = Adam::upload(&moments, state.completed, &run.trainer);
        }
        run.trainer.step = state.completed;
        Ok(run)
    }
}

impl Adam {
    fn upload(moments: &AdamState, updates: u32, trainer: &PhotoTrainer) -> Self {
        let device = trainer.model.device().inner();
        // Keep the original host planes available for byte verification.
        // Stage a single plane at a time, never broadcast SH variance.
        let data = |p: &Plane| TensorData::new(p.values.clone(), p.shape.clone());
        let [t, c, o] = &moments.first;
        let [tt, cc, oo] = &moments.second;
        let n = o.shape.first().copied().unwrap_or(0);
        Adam {
            updates,
            active_len: n,
            capacity: n,
            transform: Some(Moments {
                first: Tensor::from_data(data(t), &device),
                second: Tensor::from_data(data(tt), &device),
            }),
            color: Some(Moments {
                first: Tensor::from_data(data(c), &device),
                second: Tensor::from_data(data(cc), &device),
            }),
            opacity: Some(Moments {
                first: Tensor::from_data(data(o), &device),
                second: Tensor::from_data(data(oo), &device),
            }),
        }
    }
}

impl FixedTrainer {
    fn install_statistics(&mut self, planes: [Plane; 3], completed: u32) {
        let device = self.trainer.model.device().inner();
        self.stats = planes.map(|p| Tensor::from_data(TensorData::new(p.values, p.shape), &device));
        self.stats_step = completed;
    }

    pub fn completed(&self) -> u32 {
        self.trainer.step
    }

    pub fn parameter_shapes(&self) -> [Vec<usize>; 3] {
        let model = &self.trainer.model;
        [
            model.transforms.val().dims().to_vec(),
            model.sh_coeffs.val().dims().to_vec(),
            model.raw_opacities.val().dims().to_vec(),
        ]
    }

    fn validate_layout(&self) -> Result<(), StepError> {
        let t = &self.trainer;
        let [n, k, channels] = t.model.sh_coeffs.val().dims();
        let transforms = [n, 10];
        let opacity = [n];
        if self.stats_step != t.step
            || t.adam.updates != t.step
            || channels != 3
            || t.model.transforms.val().dims() != transforms
            || t.model.raw_opacities.val().dims() != opacity
            || self.stats.iter().any(|p| p.dims() != opacity)
        {
            return Err(StepError::InvalidModel);
        }
        match (&t.adam.transform, &t.adam.color, &t.adam.opacity) {
            (None, None, None) if t.step == 0 => Ok(()),
            (Some(a), Some(b), Some(c))
                if t.step > 0
                    && a.first.dims() == transforms
                    && a.second.dims() == transforms
                    && b.first.dims() == [n, k, 3]
                    && b.second.dims() == [n, 1, 1]
                    && c.first.dims() == opacity
                    && c.second.dims() == opacity =>
            {
                Ok(())
            }
            _ => Err(StepError::InvalidModel),
        }
    }

    /// Admit the next model image before Burn creates replacement tensors. The
    /// charge is transient because the resulting model owns its normal
    /// parameter/gradient/optimizer charges after the update commits.
    fn reserve_densification(&self, points: u64) -> Result<pensieve_gpu::Reservation, StepError> {
        let degree = self
            .trainer
            .model
            .sh_coeffs
            .val()
            .dims()
            .get(1)
            .copied()
            .ok_or(StepError::InvalidModel)?
            .isqrt()
            .saturating_sub(1) as u32;
        let bytes = GaussianLayout::estimate(points, degree)
            .ok_or(StepError::InvalidModel)?
            .total;
        Gpu::global_ledger()
            .ok_or(StepError::InvalidModel)?
            .reserve_kind(pensieve_gpu::AllocationKind::Densification, bytes)
            .map_err(|_| StepError::Budget)
    }

    pub fn checkpoint(&self) -> Result<Checkpoint, StepError> {
        self.validate_layout()?;
        let t = &self.trainer;
        let adam = t.adam.readback()?;
        let [w, v, r] = &self.stats;
        let state = Checkpoint {
            completed: t.step,
            model: adam::snapshot(&t.model)?,
            adam,
            statistics: [read(w)?, read(v)?, read(r)?],
        };
        state.validate()?;
        Ok(state)
    }

    pub fn audited_step(
        &mut self,
        sample: TrainingSample,
        batch: &dyn HostBatch<Camera>,
    ) -> Result<(StepReport, StepInput), StepError> {
        let mut capture = None;
        let report = self.advance(sample, batch, Some(&mut capture))?;
        Ok((report, capture.expect("requested input capture")))
    }

    fn advance(
        &mut self,
        sample: TrainingSample,
        batch: &dyn HostBatch<Camera>,
        capture: Option<&mut Option<StepInput>>,
    ) -> Result<StepReport, StepError> {
        self.validate_layout()?;
        let rates = self.schedule.rates(self.completed())?;
        let t = &self.trainer;
        let step = t.step + 1;
        #[cfg(feature = "internal-training")]
        let (camera, pixels) = crate::full_step::synthetic::unpack(sample, batch)?;
        #[cfg(not(feature = "internal-training"))]
        let (camera, size) = {
            let view = batch.camera();
            (
                RenderCamera::try_from(view).map_err(|_| StepError::InvalidBatch)?,
                view.intrinsics.size(),
            )
        };
        #[cfg(feature = "internal-training")]
        let size = glam::UVec2::splat(crate::full_step::synthetic::SIDE as u32);
        let parameters = capture
            .as_ref()
            .map(|_| adam::snapshot(&t.model))
            .transpose()?;
        let output = block_on(render_splats(
            t.model.clone(),
            &camera.raw,
            size,
            Vec3::ZERO,
        ));
        #[cfg(feature = "internal-training")]
        let objective = crate::full_step::rgb_loss(
            output.img,
            Tensor::from_data(pixels, &t.model.device().inner()),
            true,
        );
        #[cfg(not(feature = "internal-training"))]
        let objective = rgb_loss(t, output.img, size, batch)?;
        let scalar = objective.clone().inner();
        let mut grads = block_on(t.model.bwd_validate(objective));
        let loss: f32 = scalar.try_into_scalar().map_err(|_| StepError::Readback)?;
        if !loss.is_finite() {
            return Err(StepError::InvalidLoss);
        }
        let weight = output
            .refine_weight_holder
            .grad_remove(&mut grads)
            .ok_or(StepError::MissingGradient)?
            .without_autodiff();
        let square = output
            .coeffs_grad_sq_holder
            .grad_remove(&mut grads)
            .ok_or(StepError::MissingGradient)?
            .without_autodiff();
        let [old, vis, radius] = &self.stats;
        let n = t.model.num_splats() as usize;
        if [&weight, &output.visible, &output.max_radius]
            .iter()
            .any(|x| x.dims() != [n])
        {
            return Err(StepError::InvalidModel);
        }
        let mut observed = None;
        let densification = self.reserve_densification(n as u64)?;
        let (model, adam) = t.adam.update::<false>(
            t.model.clone(),
            grads,
            square,
            rates,
            step,
            capture.as_ref().map(|_| &mut observed),
        )?;
        let densification = densification
            .commit_checked()
            .map_err(densification_commit)?;
        if let (Some(slot), Some(parameters), Some((gradients, sh_square))) =
            (capture, parameters, observed)
        {
            *slot = Some(StepInput {
                parameters,
                parameter_shapes: self.parameter_shapes(),
                gradients,
                sh_square,
                refinement: [
                    read(&weight)?,
                    read(&output.visible)?,
                    read(&output.max_radius)?,
                ],
            });
        }
        self.stats = [
            weight.max_pair(old.clone()),
            vis.clone() + output.visible,
            output.max_radius.max_pair(radius.clone()),
        ];
        self.trainer.model = model;
        self.trainer.adam = adam;
        self.stats_step = step;
        self.trainer.step = step;
        drop(densification);
        Ok(StepReport {
            step,
            sample,
            loss,
            visible: output.num_visible,
            rates,
        })
    }
}

impl TrainingStep<Camera> for FixedTrainer {
    fn step(
        &mut self,
        sample: TrainingSample,
        batch: &dyn HostBatch<Camera>,
    ) -> Result<StepReport, StepError> {
        self.advance(sample, batch, None)
    }
}

#[cfg(feature = "internal-training")]
impl FixedTrainer {
    /// Independent first-step oracle. Accept only #128 synthetic views. Never
    /// attach the opaque upstream optimizer to a checkpointable run.
    pub fn synthetic_reference(
        &self,
        sample: TrainingSample,
        batch: &dyn HostBatch<Camera>,
    ) -> Result<(PackedGaussians, f32), StepError> {
        use crate::full_step::synthetic;
        use brush_train::train::{BOUND_PERCENTILE, SplatTrainer, get_splat_bounds};
        if self.completed() != 0 {
            return Err(StepError::InvalidModel);
        }
        let (camera, img_packed) = synthetic::unpack(sample, batch)?;
        let model = self.trainer.model.clone();
        let bounds = block_on(get_splat_bounds(model.clone(), BOUND_PERCENTILE));
        let extent = f64::from(bounds.median_size());
        if !extent.is_finite() || extent <= 0. {
            return Err(StepError::InvalidModel);
        }
        let rates = self.schedule.rates(0)?;
        let config = brush_train::config::TrainConfig {
            lr_mean: rates.position / extent,
            lr_mean_end: self.schedule.position_end / extent,
            lr_rotation: rates.rotation,
            lr_scale: rates.scale,
            lr_opac: rates.opacity,
            lr_coeffs_dc: rates.color_dc,
            lr_coeffs_sh_scale: (rates.color_dc / rates.color_rest) as f32,
            total_train_iters: self.schedule.steps,
            ..synthetic::config()
        };
        let mut trainer = SplatTrainer::new_seeded(&config, &model.device(), bounds, 128);
        let input = brush_dataset::scene::SceneBatch {
            camera: camera.raw,
            img_packed,
            has_alpha: true,
            alpha_mode: brush_render::AlphaMode::Masked,
        };
        let (after, stats) = block_on(trainer.step(input, model));
        Ok((
            adam::snapshot(&after)?,
            stats
                .loss
                .try_into_scalar()
                .map_err(|_| StepError::Readback)?,
        ))
    }
}

#[cfg(not(feature = "internal-training"))]
fn rgb_loss(
    t: &PhotoTrainer,
    image: Tensor<3>,
    size: glam::UVec2,
    batch: &dyn HostBatch<Camera>,
) -> Result<Tensor<1>, StepError> {
    let bytes = batch.rgba();
    let [w, h] = [size.x as usize, size.y as usize];
    if w.checked_mul(h).and_then(|x| x.checked_mul(4)) != Some(bytes.len()) {
        return Err(StepError::InvalidBatch);
    }
    let mut pixels = Vec::with_capacity(w * h * 3);
    for rgba in bytes.as_chunks::<4>().0 {
        pixels.extend(rgba[..3].iter().map(|&x| f32::from(x) / 255.));
    }
    let target = Tensor::<3>::from_data(TensorData::new(pixels, [h, w, 3]), &t.model.device());
    let mut diff = (image.slice(s![.., .., 0..3]) - target).abs();
    if batch.masked() {
        let mask: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from(v[3]) / 255.)
            .collect();
        diff = diff * Tensor::<3>::from_data(TensorData::new(mask, [h, w, 1]), &t.model.device());
    }
    Ok(diff.mean())
}

impl Adam {
    fn readback(&self) -> Result<Option<AdamState>, StepError> {
        let state = match (&self.transform, &self.color, &self.opacity) {
            (None, None, None) => None,
            (Some(a), Some(b), Some(c)) => {
                let n = self.active_len;
                let a1 = if a.first.dims()[0] > n {
                    a.first.clone().slice(s![0..n, ..])
                } else {
                    a.first.clone()
                };
                let a2 = if a.second.dims()[0] > n {
                    a.second.clone().slice(s![0..n, ..])
                } else {
                    a.second.clone()
                };
                let b1 = if b.first.dims()[0] > n {
                    b.first.clone().slice(s![0..n, .., ..])
                } else {
                    b.first.clone()
                };
                let b2 = if b.second.dims()[0] > n {
                    b.second.clone().slice(s![0..n, .., ..])
                } else {
                    b.second.clone()
                };
                let c1 = if c.first.dims()[0] > n {
                    c.first.clone().slice(s![0..n])
                } else {
                    c.first.clone()
                };
                let c2 = if c.second.dims()[0] > n {
                    c.second.clone().slice(s![0..n])
                } else {
                    c.second.clone()
                };
                Some(AdamState {
                    first: [read(&a1)?, read(&b1)?, read(&c1)?],
                    second: [read(&a2)?, read(&b2)?, read(&c2)?],
                })
            }
            _ => return Err(StepError::InvalidModel),
        };
        Ok(state)
    }
}

mod boundary;
pub use boundary::{SplitHistory, StepBoundary};
