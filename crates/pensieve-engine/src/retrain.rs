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
        rates.position *=
            (self.position_end / rates.position).powf(f64::from(completed) / f64::from(self.steps));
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
