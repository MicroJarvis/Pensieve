//! Fixed-topology optimization. No renderer, optimizer or camera type is
//! prescribed. The loader owns the sample until the synchronous call returns.
use crate::{HostBatch, TrainingSample};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskPolicy {
    /// Use the fourth channel of a masked sample as a per-pixel loss weight.
    Apply,
    /// Use all RGB pixels. A mask byte never becomes target opacity.
    Ignore,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LearningRates {
    pub position: f64,
    pub rotation: f64,
    pub scale: f64,
    pub color_dc: f64,
    pub color_rest: f64,
    pub opacity: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepReport {
    /// One-based count of committed updates for this run.
    pub step: u32,
    pub sample: TrainingSample,
    /// Objective before the update.
    pub loss: f32,
    pub visible: u32,
    /// Rates used for this update.
    pub rates: LearningRates,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StepError {
    Finished,
    Budget,
    DeviceLost,
    InvalidBatch,
    InvalidModel,
    MissingGradient,
    InvalidLoss,
    InvalidRate,
    NonFiniteParameter,
    NonFiniteFirstMoment,
    NonFiniteSecondMoment,
    Readback,
}

impl LearningRates {
    pub fn named(self) -> [(&'static str, f64); 6] {
        [
            ("position_rate", self.position),
            ("rotation_rate", self.rotation),
            ("scale_rate", self.scale),
            ("color_dc_rate", self.color_dc),
            ("color_rest_rate", self.color_rest),
            ("opacity_rate", self.opacity),
        ]
    }

    pub fn validate(self) -> Result<(), StepError> {
        let rates = [
            self.position,
            self.rotation,
            self.scale,
            self.color_dc,
            self.color_rest,
            self.opacity,
        ];
        if rates
            .into_iter()
            .all(|r| (r as f32).is_finite() && (r as f32) > 0.)
        {
            Ok(())
        } else {
            Err(StepError::InvalidRate)
        }
    }
}

/// An error leaves the last committed model, moments and step unchanged.
pub trait TrainingStep<C> {
    fn step(
        &mut self,
        sample: TrainingSample,
        batch: &dyn HostBatch<C>,
    ) -> Result<StepReport, StepError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_must_survive_device_precision() {
        let rates = LearningRates {
            position: 0.0001,
            rotation: 0.001,
            scale: 0.005,
            color_dc: 0.002,
            color_rest: 0.0002,
            opacity: 0.012,
        };
        assert_eq!(rates.validate(), Ok(()));
        for bad in [
            0.,
            -1.,
            f64::INFINITY,
            f64::NAN,
            f64::MIN_POSITIVE,
            f64::MAX,
        ] {
            assert_eq!(
                LearningRates {
                    color_rest: bad,
                    ..rates
                }
                .validate(),
                Err(StepError::InvalidRate)
            );
        }
    }
}
