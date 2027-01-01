use super::ModifierError;
use glam::{DMat3, DVec3};
use serde::{Deserialize, Deserializer, Serialize};

/// Linear RGB correction before the renderer clamps or blends radiance.
///
/// For a color x, multiply by per-channel gain, add a common brightness
/// bias, interpolate from Rec.709 luminance to that RGB by saturation,
/// then apply contrast around 0.5. No intermediate clipping or gamma.
/// With w = (0.2126, 0.7152, 0.0722), S = s I + (1-s) 1 wᵀ and
/// A = contrast S diag(gain), this gives
/// F(x) = A x + contrast (bias - 0.5) + 0.5 (scalars broadcast).
///
/// Brush decodes x(v) = 0.5 + C0 h0 + Σ Yj(v) hj, C0 = 1/√(4π).
/// Therefore h0' = A h0 + (F(0.5) - 0.5) / C0 and hj' = A hj for
/// every j > 0. A constant offset never leaks into directional bands.
/// Nodes run in stack order, computing in f64 and storing f32 per node.
/// This makes cached and replayed prefixes identical.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ColorCorrection {
    /// Per-channel multipliers in [0, 8].
    pub gain: [f32; 3],
    /// Additive linear brightness in [-1, 1].
    pub bias: f32,
    /// [0, 8], with 0 producing grayscale and 1 preserving chroma.
    pub saturation: f32,
    /// [0, 8], with 0 producing constant mid-gray.
    pub contrast: f32,
}

impl Default for ColorCorrection {
    fn default() -> Self {
        Self {
            gain: [1.; 3],
            bias: 0.,
            saturation: 1.,
            contrast: 1.,
        }
    }
}

impl<'de> Deserialize<'de> for ColorCorrection {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            gain: [f32; 3],
            bias: f32,
            saturation: f32,
            contrast: f32,
        }
        let Fields {
            gain,
            bias,
            saturation,
            contrast,
        } = Fields::deserialize(deserializer)?;
        Self::new(gain, bias, saturation, contrast).map_err(serde::de::Error::custom)
    }
}

impl ColorCorrection {
    pub fn new(
        gain: [f32; 3],
        bias: f32,
        saturation: f32,
        contrast: f32,
    ) -> Result<Self, ModifierError> {
        let value = Self {
            gain,
            bias,
            saturation,
            contrast,
        };
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), ModifierError> {
        if self
            .gain
            .iter()
            .chain([&self.saturation, &self.contrast])
            .all(|v| (0.0..=8.0).contains(v))
            && (-1.0..=1.0).contains(&self.bias)
        {
            Ok(())
        } else {
            Err(ModifierError::InvalidColorCorrection)
        }
    }

    /// A UI-facing exposure proxy derived from the stored per-channel gain.
    /// The serialized representation remains the legacy `gain` plus `bias`
    /// fields so old projects continue to deserialize unchanged.
    pub fn ev_proxy(&self) -> f32 {
        let mean =
            (f64::from(self.gain[0]) + f64::from(self.gain[1]) + f64::from(self.gain[2])) / 3.;
        mean.max(f64::MIN_POSITIVE).log2() as f32
    }

    pub fn ev(&self) -> f32 {
        self.ev_proxy()
    }

    /// A temperature proxy in the symmetric red/blue gain domain.
    pub fn temperature_proxy(&self) -> f32 {
        let red = f64::from(self.gain[0]);
        let blue = f64::from(self.gain[2]);
        let denominator = (red + blue).max(f64::MIN_POSITIVE);
        ((red - blue) / denominator) as f32
    }

    pub fn temperature(&self) -> f32 {
        self.temperature_proxy()
    }

    /// Update the UI proxies while retaining the legacy bias field and the
    /// existing saturation and contrast values.
    pub fn with_ev_temperature(mut self, ev: f32, temperature: f32) -> Result<Self, ModifierError> {
        if !ev.is_finite() || !temperature.is_finite() {
            return Err(ModifierError::InvalidColorCorrection);
        }
        let base = 2_f32.powf(ev);
        let temperature = temperature.clamp(-0.999, 0.999);
        self.gain = [base * (1. + temperature), base, base * (1. - temperature)];
        self.validate()?;
        Ok(self)
    }

    pub fn set_ev_temperature(&mut self, ev: f32, temperature: f32) -> Result<(), ModifierError> {
        *self = self.with_ev_temperature(ev, temperature)?;
        Ok(())
    }

    /// Bypass exact identities, including reciprocal gain and contrast
    /// with a compensating bias. No epsilon or rounding of f32 products.
    pub fn is_identity(&self) -> bool {
        self.saturation == 1.
            && self
                .gain
                .iter()
                .all(|&g| f64::from(g) * f64::from(self.contrast) == 1.)
            && f64::from(self.bias) == 0.5 * (1. - f64::from(self.gain[0]))
    }

    /// Prepare the affine map once for all scoped rows.
    pub(super) fn prepare(self) -> impl Fn(&mut [f32]) -> Result<(), ModifierError> {
        let saturation = f64::from(self.saturation);
        let contrast = f64::from(self.contrast);
        let gray = DMat3::from_cols(
            DVec3::splat(0.2126),
            DVec3::splat(0.7152),
            DVec3::splat(0.0722),
        );
        let mix = DMat3::IDENTITY * saturation + gray * (1. - saturation);
        let linear =
            mix * DMat3::from_diagonal(DVec3::from_array(self.gain.map(f64::from))) * contrast;
        let half = DVec3::splat(0.5);
        let offset = (linear * half - half * contrast
            + DVec3::splat(f64::from(self.bias) * contrast))
            * (4. * std::f64::consts::PI).sqrt();
        move |row| {
            for (index, coefficient) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let mut result = linear * DVec3::from_array(coefficient.map(f64::from));
                if index == 0 {
                    result += offset;
                }
                let stored = result.as_vec3();
                if !stored.is_finite() {
                    return Err(ModifierError::EvaluationFailed);
                }
                *coefficient = stored.to_array();
            }
            Ok(())
        }
    }
}
