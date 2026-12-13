//! Staged S12.1 refinement score state. Stops before donor selection/growth.
use spirula_core::{CancelToken, DomainError, ErrorCode};
fn error(message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, message).expect("score error")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefinementScoreMode {
    Mean,
    Max,
    Geom,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefinementDeadCriterion {
    Opacity,
    MaxWeight,
    Either,
}
#[derive(Clone, Copy, Debug)]
pub struct RefinementScoreConfig {
    pub mode: RefinementScoreMode,
    pub score_power: f32,
    pub max_screen_size: f32,
    pub max_weight_half_life: f32,
    pub min_opacity: f32,
    pub dead_after_steps: u32,
    pub dead_criterion: RefinementDeadCriterion,
}
#[derive(Clone, Copy, Debug)]
pub struct RefinementScoreInput {
    pub radius: f32,
    pub score: f32,
    pub score2: Option<f32>,
    pub blend_weight: f32,
    pub opacity_logit: f32,
    pub max_weight: f32,
    pub visits: u32,
}
#[derive(Clone, Debug, PartialEq)]
pub struct RefinementScoreStep {
    pub sample_scores: Vec<f32>,
    pub oversize: Vec<f32>,
    pub max_weights: Vec<f32>,
    pub dead: Vec<bool>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct NativeRefinementScoreState {
    accum: Vec<[f32; 2]>,
    oversize: Vec<f32>,
    max_weights: Vec<f32>,
    base_step: i32,
    retained_host_bytes: u64,
}
impl NativeRefinementScoreState {
    #[cfg(test)]
    pub(crate) fn test_compare(&self, other: &Self) {
        assert_eq!(self.base_step, other.base_step);
        for (actual, expected) in [
            (self.accum.as_flattened(), other.accum.as_flattened()),
            (self.oversize.as_slice(), other.oversize.as_slice()),
            (self.max_weights.as_slice(), other.max_weights.as_slice()),
        ] {
            assert_eq!(actual.len(), expected.len());
            for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (actual - expected).abs() <= 2e-5,
                    "score row {index}: {actual} != {expected}"
                );
            }
        }
    }

    pub(crate) fn stage(&self, cancel: &CancelToken) -> Result<Self, DomainError> {
        use crate::native_owner_refinement::copy_rows;
        Ok(Self {
            accum: copy_rows(&self.accum, cancel)?,
            oversize: copy_rows(&self.oversize, cancel)?,
            max_weights: copy_rows(&self.max_weights, cancel)?,
            base_step: self.base_step,
            retained_host_bytes: self.retained_host_bytes,
        })
    }

    pub(crate) fn migrate_split(
        &mut self,
        src: usize,
        dst: usize,
        old_opacity: f32,
        new_opacity: f32,
    ) -> Result<(), DomainError> {
        let len = self.accum.len();
        if self.oversize.len() != len
            || self.max_weights.len() != len
            || src >= len
            || dst > len
            || src == dst
            || !old_opacity.is_finite()
            || !new_opacity.is_finite()
        {
            return Err(error("split score row shape"));
        }
        // Reserve every lane before changing logical lengths. This keeps a
        // direct seam call atomic even when growth needs a fresh allocation.
        if dst == len {
            self.accum
                .try_reserve_exact(1)
                .map_err(|_| error("split score allocation"))?;
            self.oversize
                .try_reserve_exact(1)
                .map_err(|_| error("split oversize allocation"))?;
            self.max_weights
                .try_reserve_exact(1)
                .map_err(|_| error("split weight allocation"))?;
        }
        let source_accum = self.accum[src];
        let source_weight = self.max_weights[src];
        let weight = source_weight * sigmoid(new_opacity) / sigmoid(old_opacity).max(1e-12);
        if !weight.is_finite() {
            return Err(error("split weight is nonfinite"));
        }
        if dst == len {
            self.accum.push([0.0; 2]);
            self.oversize.push(0.0);
            self.max_weights.push(0.0);
        }
        self.accum[dst] = source_accum;
        self.max_weights[src] = weight;
        self.max_weights[dst] = weight;
        self.retained_host_bytes = (self.accum.len() * 16 + 128) as u64;
        Ok(())
    }

    pub(crate) fn reserve_growth(&mut self, count: usize) -> Result<(), DomainError> {
        let extra = count.saturating_sub(self.accum.len());
        self.accum
            .try_reserve_exact(extra)
            .map_err(|_| error("split score allocation"))?;
        self.oversize
            .try_reserve_exact(extra)
            .map_err(|_| error("split oversize allocation"))?;
        self.max_weights
            .try_reserve_exact(extra)
            .map_err(|_| error("split weight allocation"))?;
        Ok(())
    }

    pub(crate) fn reset_draw_accumulators(&mut self) {
        self.accum.fill([0.0; 2]);
        self.oversize.fill(0.0);
    }

    pub fn new(
        inputs: &[RefinementScoreInput],
        step: i32,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        if inputs.is_empty() || step < 0 {
            return Err(error("refinement score shape/step"));
        }
        use crate::native_owner_refinement::{reserve_rows, zero_rows};
        let mut max_weights = reserve_rows(inputs.len())?;
        for (i, input) in inputs.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            validate_input(input)?;
            max_weights.push(sigmoid(input.opacity_logit));
        }
        Ok(Self {
            accum: zero_rows(inputs.len(), [0.; 2])?,
            oversize: zero_rows(inputs.len(), 0.)?,
            max_weights,
            base_step: step,
            retained_host_bytes: (inputs.len() * 16 + 128) as u64,
        })
    }
    pub fn accum(&self) -> &[[f32; 2]] {
        &self.accum
    }
    pub fn oversize(&self) -> &[f32] {
        &self.oversize
    }
    pub fn max_weights(&self) -> &[f32] {
        &self.max_weights
    }
    pub fn retained_host_bytes(&self) -> u64 {
        self.retained_host_bytes
    }

    pub(crate) fn base_step(&self) -> i32 {
        self.base_step
    }

    pub(crate) fn from_resident_rows(
        bytes: &[u8],
        base_step: i32,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        use crate::native_owner_refinement::reserve_rows;
        const ROW_BYTES: usize = crate::gpu_resident_refinement::ROW_BYTES as usize;
        if bytes.is_empty() || !bytes.len().is_multiple_of(ROW_BYTES) || base_step < 0 {
            return Err(error("invalid resident score shape/step"));
        }
        let count = bytes.len() / ROW_BYTES;
        let mut accum = reserve_rows(count)?;
        let mut oversize = reserve_rows(count)?;
        let mut max_weights = reserve_rows(count)?;
        for (index, row) in bytes.as_chunks::<24>().0.iter().enumerate() {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            let [weight, samples, large, maximum] =
                [0, 4, 8, 12].map(|offset| crate::native_update::get_f32(row, offset));
            if [weight, samples, large, maximum]
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            {
                return Err(error("invalid resident score row"));
            }
            accum.push([weight, samples]);
            oversize.push(large);
            max_weights.push(maximum);
        }
        cancel.check()?;
        Ok(Self {
            accum,
            oversize,
            max_weights,
            base_step,
            retained_host_bytes: (count * 16 + 128) as u64,
        })
    }
    pub fn update(
        &mut self,
        step: i32,
        inputs: &[RefinementScoreInput],
        config: RefinementScoreConfig,
        cancel: &CancelToken,
    ) -> Result<RefinementScoreStep, DomainError> {
        let mut next = self.stage(cancel)?;
        next.accumulate(step, inputs, config, true, cancel)?;
        let result = next.draw_state(inputs, config, true, cancel)?;
        *self = next;
        Ok(result)
    }

    pub(crate) fn accumulate(
        &mut self,
        step: i32,
        inputs: &[RefinementScoreInput],
        config: RefinementScoreConfig,
        weight_by_opacity: bool,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        if step < self.base_step || inputs.len() != self.accum.len() {
            return Err(error("refinement score state identity/step"));
        }
        validate_config(config)?;
        let decay = 2.0_f32.powf(-((step - self.base_step) as f32) / config.max_weight_half_life);
        for (i, input) in inputs.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            validate_input(input)?;
            self.max_weights[i] = (self.max_weights[i] * decay).max(input.max_weight);
            if input.radius > config.max_screen_size {
                self.oversize[i] += (input.radius / config.max_screen_size).log2();
                if !self.oversize[i].is_finite() {
                    return Err(error("refinement oversize accumulation overflow"));
                }
            }
            if input.radius <= 0.0 {
                continue;
            }
            let mut weight = input.score.abs();
            if let Some(score2) = input.score2 {
                weight =
                    weight.powf(1. - input.blend_weight) * score2.abs().powf(input.blend_weight);
            }
            if weight_by_opacity {
                weight *= sigmoid(input.opacity_logit);
            }
            if weight == 0. {
                continue;
            }
            weight = weight.powf(config.score_power);
            if !weight.is_finite() {
                return Err(error("refinement score power overflow"));
            }
            let a = &mut self.accum[i];
            match config.mode {
                RefinementScoreMode::Mean => {
                    a[0] = (a[0] * a[1] + weight) / (a[1] + 1.);
                    a[1] += 1.;
                }
                RefinementScoreMode::Max => {
                    a[0] = a[0].max(weight);
                    a[1] = a[1].max(1.);
                }
                RefinementScoreMode::Geom => {
                    a[0] = ((a[0].max(1e-30).ln() * a[1] + weight.max(1e-30).ln()) / (a[1] + 1.))
                        .exp();
                    a[1] += 1.;
                }
            }
            if !a[0].is_finite() {
                return Err(error("refinement score accumulation overflow"));
            }
        }
        cancel.check()?;
        self.base_step = step;
        Ok(())
    }

    pub(crate) fn draw_state(
        &self,
        inputs: &[RefinementScoreInput],
        config: RefinementScoreConfig,
        weight_by_renders: bool,
        cancel: &CancelToken,
    ) -> Result<RefinementScoreStep, DomainError> {
        use crate::native_owner_refinement::{copy_rows, reserve_rows};
        let mut sample_scores = reserve_rows(inputs.len())?;
        let mut dead = reserve_rows(inputs.len())?;
        for (i, input) in inputs.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let multiplier = if weight_by_renders {
                (input.visits & 0xffff) as f32
            } else {
                1.0
            };
            sample_scores.push(self.accum[i][0] * multiplier);
            let opacity = sigmoid(input.opacity_logit) <= config.min_opacity;
            let max_weight = self.max_weights[i] <= config.min_opacity;
            let stale =
                config.dead_after_steps != 0 && (input.visits >> 16) >= config.dead_after_steps;
            let criterion = match config.dead_criterion {
                RefinementDeadCriterion::Opacity => opacity,
                RefinementDeadCriterion::MaxWeight => max_weight,
                RefinementDeadCriterion::Either => opacity || max_weight,
            };
            dead.push(criterion || stale);
        }
        Ok(RefinementScoreStep {
            sample_scores,
            oversize: copy_rows(&self.oversize, cancel)?,
            max_weights: copy_rows(&self.max_weights, cancel)?,
            dead,
        })
    }
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn validate_input(x: &RefinementScoreInput) -> Result<(), DomainError> {
    if !x.radius.is_finite()
        || !x.score.is_finite()
        || x.score2.is_some_and(|v| !v.is_finite())
        || !x.blend_weight.is_finite()
        || !(0. ..=1.).contains(&x.blend_weight)
        || !x.opacity_logit.is_finite()
        || !x.max_weight.is_finite()
        || x.max_weight < 0.
    {
        return Err(error("invalid refinement score input"));
    }
    Ok(())
}
pub(crate) fn validate_config(c: RefinementScoreConfig) -> Result<(), DomainError> {
    if !c.score_power.is_finite()
        || c.score_power < 0.
        || !c.max_screen_size.is_finite()
        || c.max_screen_size <= 0.
        || !c.max_weight_half_life.is_finite()
        || c.max_weight_half_life < 1.
        || !c.min_opacity.is_finite()
        || !(0. ..=1.).contains(&c.min_opacity)
    {
        return Err(error("invalid refinement score config"));
    }
    Ok(())
}
