//! Fixed-topology continuation. Tensor readbacks carry their observed shapes,
//! including Brush's reduced SH variance. No device handles cross this port.
use crate::{LearningRates, PackedGaussians, StepError};

#[derive(Clone, Debug, PartialEq)]
pub struct Plane {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

impl Plane {
    pub fn check(&self, expected: &[usize]) -> Result<(), StepError> {
        if self.shape != expected
            || self.shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b))
                != Some(self.values.len())
            || self.values.iter().any(|x| !x.is_finite())
        {
            return Err(StepError::InvalidModel);
        }
        Ok(())
    }
}

pub type Planes = [Plane; 3];

#[derive(Clone, Debug, PartialEq)]
pub struct AdamState {
    pub first: Planes,
    pub second: Planes,
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub completed: u32,
    pub model: PackedGaussians,
    pub adam: Option<AdamState>,
    /// Max refinement weight, accumulated visibility, max screen radius.
    pub statistics: Planes,
}

impl Checkpoint {
    pub fn validate(&self) -> Result<(), StepError> {
        let n = self.model.len();
        let k = self.model.sh_count();
        if n == 0 || (self.completed == 0) != self.adam.is_none() {
            return Err(StepError::InvalidModel);
        }
        if let Some(adam) = &self.adam {
            for (planes, bands) in [(&adam.first, [n, k, 3]), (&adam.second, [n, 1, 1])] {
                planes[0].check(&[n, 10])?;
                planes[1].check(&bands)?;
                planes[2].check(&[n])?;
            }
        }
        for plane in &self.statistics {
            plane.check(&[n])?;
            if self.completed == 0 && plane.values.iter().any(|v| *v != 0.) {
                return Err(StepError::InvalidModel);
            }
        }
        Ok(())
    }
}

/// Only the position rate decays, as in the P2 fixed-topology step.
/// The checkpoint step is the sole cursor for Adam and scheduling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Schedule {
    pub initial: LearningRates,
    pub position_end: f64,
    pub steps: u32,
}

impl Schedule {
    /// Standard 3DGS / Brush exponential decay ratio (`lr_final = lr_init * 0.01`).
    pub const DEFAULT_POSITION_DECAY_RATIO: f64 = 0.01;

    /// Build a schedule whose position learning rate decays exponentially from
    /// `initial.position` to `initial.position * ratio`, clamped so the final
    /// rate remains representable as a positive `f32`.
    pub fn with_position_decay(initial: LearningRates, steps: u32, ratio: f64) -> Self {
        let position_end = if initial.position.is_finite()
            && initial.position > 0.0
            && ratio.is_finite()
            && ratio > 0.0
        {
            (initial.position * ratio)
                .max(f64::from(f32::MIN_POSITIVE))
                .min(initial.position)
        } else {
            initial.position * ratio
        };
        Self {
            initial,
            position_end,
            steps,
        }
    }

    /// Log-linear exponential decay for the position learning rate:
    /// `lr(step) = lr_init * (lr_final / lr_init)^(clamp(step / max_steps, 0, 1))`.
    ///
    /// Safely clamps to `position_end` when `step >= steps` or `steps == 0`
    /// without dividing by zero.
    pub fn position_rate_at(self, step: u32) -> f64 {
        if self.steps == 0 {
            return self.position_end;
        }
        let t = (f64::from(step) / f64::from(self.steps)).clamp(0.0, 1.0);
        if t == 0.0 {
            return self.initial.position;
        }
        if t == 1.0 {
            return self.position_end;
        }
        self.initial.position * (self.position_end / self.initial.position).powf(t)
    }

    pub fn rates(self, completed: u32) -> Result<LearningRates, StepError> {
        if completed >= self.steps {
            return Err(StepError::Finished);
        }
        self.initial.validate()?;
        LearningRates {
            position: self.position_end,
            ..self.initial
        }
        .validate()?;
        let mut rates = self.initial;
        rates.position = self.position_rate_at(completed);
        rates.validate()?;
        Ok(rates)
    }
}

#[derive(Debug)]
pub struct StepInput {
    pub parameters: PackedGaussians,
    pub parameter_shapes: [Vec<usize>; 3],
    pub gradients: Planes,
    pub sh_square: Plane,
    pub refinement: Planes,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_rates() -> LearningRates {
        LearningRates {
            position: 1e-4,
            rotation: 1e-3,
            scale: 5e-3,
            color_dc: 2e-3,
            color_rest: 2e-4,
            opacity: 1.2e-2,
        }
    }

    #[test]
    fn position_rate_decay_endpoints_midpoint_monotonicity_and_clamping() {
        let initial = sample_rates();
        let max_steps = 1_000;
        let schedule = Schedule::with_position_decay(
            initial,
            max_steps,
            Schedule::DEFAULT_POSITION_DECAY_RATIO,
        );
        assert!(
            (schedule.position_end - 1e-6).abs() <= 1e-18,
            "position_end={}",
            schedule.position_end
        );

        // step = 0 equals lr_init exactly.
        assert_eq!(
            schedule.position_rate_at(0).to_bits(),
            initial.position.to_bits()
        );
        // step = max_steps equals lr_final exactly.
        assert_eq!(
            schedule.position_rate_at(max_steps).to_bits(),
            schedule.position_end.to_bits()
        );
        // Midpoint equals geometric mean sqrt(lr_init * lr_final).
        let mid = schedule.position_rate_at(max_steps / 2);
        let geom = (initial.position * schedule.position_end).sqrt();
        assert!((mid - geom).abs() <= 1e-15 * geom, "mid={mid} geom={geom}");
        // Equivalent to exp(lerp(ln(lr_init), ln(lr_final), t)) across all steps,
        // strictly monotonically decreasing, and always finite.
        let mut prev = f64::INFINITY;
        for step in 0..=max_steps {
            let lr = schedule.position_rate_at(step);
            assert!(lr.is_finite() && lr > 0.0);
            assert!(
                lr < prev,
                "expected strict decrease at step {step}: {lr} >= {prev}"
            );
            let t = f64::from(step) / f64::from(max_steps);
            let expected =
                ((1.0 - t) * initial.position.ln() + t * schedule.position_end.ln()).exp();
            assert!(
                (lr - expected).abs() <= 1e-14 * expected,
                "step={step} lr={lr} expected={expected}"
            );
            prev = lr;
        }
        // Steps beyond max_steps safely clamp to lr_final.
        for beyond in [max_steps + 1, max_steps * 5, u32::MAX] {
            assert_eq!(
                schedule.position_rate_at(beyond).to_bits(),
                schedule.position_end.to_bits()
            );
            assert_eq!(schedule.rates(beyond), Err(StepError::Finished));
        }
    }

    #[test]
    fn position_rate_handles_degenerate_total_steps_without_div_zero() {
        let initial = sample_rates();

        let single =
            Schedule::with_position_decay(initial, 1, Schedule::DEFAULT_POSITION_DECAY_RATIO);
        assert_eq!(
            single.position_rate_at(0).to_bits(),
            initial.position.to_bits()
        );
        assert_eq!(
            single.position_rate_at(1).to_bits(),
            single.position_end.to_bits()
        );
        assert_eq!(
            single.position_rate_at(99).to_bits(),
            single.position_end.to_bits()
        );
        assert_eq!(single.rates(0), Ok(initial));
        assert_eq!(single.rates(1), Err(StepError::Finished));

        let zero =
            Schedule::with_position_decay(initial, 0, Schedule::DEFAULT_POSITION_DECAY_RATIO);
        assert!(zero.position_rate_at(0).is_finite());
        assert_eq!(
            zero.position_rate_at(0).to_bits(),
            zero.position_end.to_bits()
        );
        assert_eq!(
            zero.position_rate_at(5).to_bits(),
            zero.position_end.to_bits()
        );
        assert_eq!(zero.rates(0), Err(StepError::Finished));
    }

    #[test]
    fn resumed_schedule_matches_continuous_position_lr_bit_for_bit() {
        let initial = sample_rates();
        let continuous =
            Schedule::with_position_decay(initial, 3_000, Schedule::DEFAULT_POSITION_DECAY_RATIO);
        // Simulate binary64 checkpoint round-trip of schedule parameters.
        let resumed = Schedule {
            initial: LearningRates {
                position: f64::from_bits(continuous.initial.position.to_bits()),
                rotation: f64::from_bits(continuous.initial.rotation.to_bits()),
                scale: f64::from_bits(continuous.initial.scale.to_bits()),
                color_dc: f64::from_bits(continuous.initial.color_dc.to_bits()),
                color_rest: f64::from_bits(continuous.initial.color_rest.to_bits()),
                opacity: f64::from_bits(continuous.initial.opacity.to_bits()),
            },
            position_end: f64::from_bits(continuous.position_end.to_bits()),
            steps: continuous.steps,
        };
        for cut in [1_u32, 17, 500, 1_500, 2_999] {
            let cont_prev = continuous.rates(cut - 1).unwrap();
            let res_prev = resumed.rates(cut - 1).unwrap();
            assert_eq!(cont_prev.position.to_bits(), res_prev.position.to_bits());

            let cont_next = continuous.rates(cut).unwrap();
            let res_next = resumed.rates(cut).unwrap();
            assert_eq!(cont_next.position.to_bits(), res_next.position.to_bits());
            assert!(cont_next.position < cont_prev.position);
            // Non-position parameter groups stay bit-identical to initial.
            assert_eq!(cont_next.rotation.to_bits(), initial.rotation.to_bits());
            assert_eq!(cont_next.scale.to_bits(), initial.scale.to_bits());
            assert_eq!(cont_next.color_dc.to_bits(), initial.color_dc.to_bits());
            assert_eq!(cont_next.color_rest.to_bits(), initial.color_rest.to_bits());
            assert_eq!(cont_next.opacity.to_bits(), initial.opacity.to_bits());
        }
    }

    #[test]
    fn with_position_decay_keeps_tiny_end_rate_valid_in_f32() {
        let tiny = LearningRates {
            position: f64::from(f32::MIN_POSITIVE) * 2.0,
            ..sample_rates()
        };
        let schedule =
            Schedule::with_position_decay(tiny, 100, Schedule::DEFAULT_POSITION_DECAY_RATIO);
        assert!(schedule.rates(0).is_ok());
        assert!(schedule.rates(99).is_ok());
        assert!(schedule.position_end <= tiny.position);
        assert!((schedule.position_end as f32) > 0.0);
    }
}
