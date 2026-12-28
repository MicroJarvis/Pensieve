use super::ModifierError;
use serde::{Deserialize, Deserializer, Serialize};

/// Affine edit of user-visible opacity, applied in stack order.
///
/// Each non-identity node maps the incoming finite logit x to
/// p = clamp(scale * sigmoid(x) + offset, 2^-24, 1 - 2^-24).
/// Store log(p / (1 - p)) as f32 after each node. The symmetric guard
/// keeps even rounded endpoints finite and representable as f32 opacities.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct OpacityAdjustment {
    /// Finite multiplier in [0, 8]. Zero yields a constant opacity.
    pub scale: f32,
    /// Finite additive opacity in [-1, 1], applied after scaling.
    pub offset: f32,
}

impl Default for OpacityAdjustment {
    fn default() -> Self {
        Self {
            scale: 1.,
            offset: 0.,
        }
    }
}

impl<'de> Deserialize<'de> for OpacityAdjustment {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            scale: f32,
            offset: f32,
        }
        let Fields { scale, offset } = Fields::deserialize(deserializer)?;
        Self::new(scale, offset).map_err(serde::de::Error::custom)
    }
}

impl OpacityAdjustment {
    pub fn new(scale: f32, offset: f32) -> Result<Self, ModifierError> {
        let value = Self { scale, offset };
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), ModifierError> {
        if (0.0..=8.0).contains(&self.scale) && (-1.0..=1.0).contains(&self.offset) {
            Ok(())
        } else {
            Err(ModifierError::InvalidOpacityAdjustment)
        }
    }

    /// Exact comparison includes either sign of zero. Bypass before decoding.
    pub fn is_identity(&self) -> bool {
        self.scale == 1. && self.offset == 0.
    }

    pub(super) fn apply(self, raw: f32) -> Result<f32, ModifierError> {
        if !raw.is_finite() {
            return Err(ModifierError::InvalidGaussian);
        }
        let tail = (-f64::from(raw).abs()).exp();
        let opacity = if raw < 0. { tail } else { 1. } / (1. + tail);
        const GUARD: f64 = f32::EPSILON as f64 / 2.;
        let p = (f64::from(self.scale) * opacity + f64::from(self.offset)).clamp(GUARD, 1. - GUARD);
        Ok((p.ln() - (-p).ln_1p()) as f32)
    }
}
