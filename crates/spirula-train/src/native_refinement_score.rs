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
#[derive(Clone, Debug)]
pub struct NativeRefinementScoreState {
    accum: Vec<[f32; 2]>,
    oversize: Vec<f32>,
    max_weights: Vec<f32>,
    base_step: i32,
    retained_host_bytes: u64,
}
impl NativeRefinementScoreState {
    pub fn new(
        inputs: &[RefinementScoreInput],
        step: i32,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        if inputs.is_empty() || step < 0 {
            return Err(error("refinement score shape/step"));
        }
        let mut max_weights = Vec::new();
        max_weights
            .try_reserve_exact(inputs.len())
            .map_err(|_| error("refinement score allocation"))?;
        for (i, input) in inputs.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            validate_input(input)?;
            max_weights.push(sigmoid(input.opacity_logit));
        }
        Ok(Self {
            accum: vec![[0.; 2]; inputs.len()],
            oversize: vec![0.; inputs.len()],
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
    pub fn update(
        &mut self,
        step: i32,
        inputs: &[RefinementScoreInput],
        config: RefinementScoreConfig,
        cancel: &CancelToken,
    ) -> Result<RefinementScoreStep, DomainError> {
        if step < self.base_step || inputs.len() != self.accum.len() {
            return Err(error("refinement score state identity/step"));
        }
        validate_config(config)?;
        let decay = 2.0_f32.powf(-((step - self.base_step) as f32) / config.max_weight_half_life);
        let mut next = self.clone();
        for (i, input) in inputs.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            validate_input(input)?;
            next.max_weights[i] = (next.max_weights[i] * decay).max(input.max_weight);
            if input.radius > config.max_screen_size {
                next.oversize[i] += (input.radius / config.max_screen_size).log2();
            }
            if input.radius <= 0.0 {
                continue;
            }
            let mut weight = input.score.abs();
            if let Some(score2) = input.score2 {
                weight =
                    weight.powf(1. - input.blend_weight) * score2.abs().powf(input.blend_weight);
            }
            weight *= sigmoid(input.opacity_logit);
            if weight == 0. {
                continue;
            }
            weight = weight.powf(config.score_power);
            let a = &mut next.accum[i];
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
        }
        cancel.check()?;
        next.base_step = step;
        let mut sample_scores = Vec::with_capacity(inputs.len());
        let mut dead = Vec::with_capacity(inputs.len());
        for (i, input) in inputs.iter().enumerate() {
            sample_scores.push(next.accum[i][0] * (input.visits & 0xffff) as f32);
            let opacity = sigmoid(input.opacity_logit) <= config.min_opacity;
            let max_weight = next.max_weights[i] <= config.min_opacity;
            let stale =
                config.dead_after_steps != 0 && (input.visits >> 16) >= config.dead_after_steps;
            let criterion = match config.dead_criterion {
                RefinementDeadCriterion::Opacity => opacity,
                RefinementDeadCriterion::MaxWeight => max_weight,
                RefinementDeadCriterion::Either => opacity || max_weight,
            };
            dead.push(criterion || stale);
        }
        *self = next.clone();
        Ok(RefinementScoreStep {
            sample_scores,
            oversize: next.oversize,
            max_weights: next.max_weights,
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
fn validate_config(c: RefinementScoreConfig) -> Result<(), DomainError> {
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
