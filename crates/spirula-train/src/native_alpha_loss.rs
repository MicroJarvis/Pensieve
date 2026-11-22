use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_render::{CompositePixel, PixelGradient};

use crate::native_multiscale::PyramidLevel;

#[derive(Clone, Copy)]
pub(crate) struct AlphaLossWeights {
    pub(crate) over: f32,
    pub(crate) under: f32,
    pub(crate) regularization: f32,
}

impl AlphaLossWeights {
    pub(crate) fn validate_config(config: &TrainConfig) -> Result<(), DomainError> {
        if [
            config.alpha_loss_weight,
            config.alpha_loss_weight_under,
            config.alpha_reg_weight,
        ]
        .into_iter()
        .any(|weight| !weight.is_finite() || weight < 0.0)
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "alpha losses require finite nonnegative weights",
            ));
        }
        Ok(())
    }

    pub(crate) fn for_step(config: &TrainConfig, step: i32, has_mask: bool) -> Self {
        let supervised = has_mask && config.apply_loss_for_mask.unwrap_or(false);
        Self {
            over: if supervised {
                config.alpha_loss_weight
            } else {
                0.0
            },
            under: if supervised {
                config.alpha_loss_weight_under
            } else {
                0.0
            },
            regularization: if step >= config.reg_warmup_length {
                config.alpha_reg_weight
                    * (step as f32 / config.alpha_reg_warmup.max(1) as f32).min(1.0)
            } else {
                0.0
            },
        }
    }

    pub(crate) fn active(self) -> bool {
        self.over != 0.0 || self.under != 0.0 || self.regularization != 0.0
    }
}

fn error(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("alpha loss error")
        .with_context(ContextKey::Field, "alpha_loss")
        .expect("field")
}

pub(crate) struct AlphaLossInput<'a> {
    pub(crate) transmittance: AlphaTransmittance<'a>,
    pub(crate) render_rgb: &'a [[f32; 3]],
    pub(crate) target_rgb: &'a [[f32; 3]],
    pub(crate) mask: Option<&'a [bool]>,
    pub(crate) saturation_threshold: f32,
}

#[derive(Clone, Copy)]
pub(crate) enum AlphaTransmittance<'a> {
    Pixels(&'a [CompositePixel]),
    Pooled(&'a [f32]),
}

impl AlphaTransmittance<'_> {
    fn len(self) -> usize {
        match self {
            Self::Pixels(pixels) => pixels.len(),
            Self::Pooled(values) => values.len(),
        }
    }

    fn get(self, index: usize) -> f32 {
        match self {
            Self::Pixels(pixels) => pixels[index].transmittance as f32,
            Self::Pooled(values) => values[index],
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AlphaPyramidInput<'a> {
    pub(crate) pixels: &'a [CompositePixel],
    pub(crate) weights: AlphaLossWeights,
}

impl AlphaLossInput<'_> {
    fn kept(&self, index: usize) -> bool {
        self.mask.is_none_or(|mask| mask[index])
            && (self.saturation_threshold <= 0.0
                || !self.render_rgb[index]
                    .iter()
                    .chain(&self.target_rgb[index])
                    .all(|value| *value > self.saturation_threshold))
    }
}

pub(crate) fn add_alpha_loss(
    input: AlphaLossInput<'_>,
    weights: AlphaLossWeights,
    gradients: &mut [PixelGradient],
    mut score: Option<&mut [f32]>,
    cancel: &CancelToken,
) -> Result<f64, DomainError> {
    if score
        .as_ref()
        .is_some_and(|score| score.len() != gradients.len())
    {
        return Err(error(
            ErrorCode::IntegrityMismatch,
            "alpha score and gradient shapes differ",
        ));
    }
    evaluate_alpha_loss(
        input,
        weights,
        gradients.len(),
        cancel,
        |index, cotangent, raw| {
            gradients[index].alpha += f64::from(cotangent);
            if let Some(score) = score.as_deref_mut() {
                score[index] += raw;
            }
        },
    )
}

fn evaluate_alpha_loss(
    input: AlphaLossInput<'_>,
    weights: AlphaLossWeights,
    gradient_count: usize,
    cancel: &CancelToken,
    mut write_pixel: impl FnMut(usize, f32, f32),
) -> Result<f64, DomainError> {
    let count = input.transmittance.len();
    if count == 0
        || gradient_count != count
        || input.render_rgb.len() != count
        || input.target_rgb.len() != count
        || input.mask.is_some_and(|mask| mask.len() != count)
        || (input.mask.is_none() && (weights.over != 0.0 || weights.under != 0.0))
    {
        return Err(error(
            ErrorCode::IntegrityMismatch,
            "alpha loss input and gradient image shapes differ",
        ));
    }
    let mut foreground = 0;
    let mut regularized = 0;
    for index in 0..count {
        if index.is_multiple_of(1024) {
            cancel.check()?;
        }
        foreground += usize::from(input.mask.is_some_and(|mask| mask[index]));
        regularized += usize::from(input.kept(index));
    }
    let over_count = (count - foreground).max(1) as f32;
    let under_count = foreground.max(1) as f32;
    let regularization_count = regularized.max(1) as f32;
    let regularization = weights.regularization / regularization_count;
    let mut value = 0.0_f64;
    for index in 0..count {
        if index.is_multiple_of(1024) {
            cancel.check()?;
        }
        let transmittance = input.transmittance.get(index);
        if !transmittance.is_finite() {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "alpha loss transmittance is nonfinite",
            ));
        }
        let alpha = (1.0 - transmittance).clamp(0.0, 1.0);
        let inverse_alpha = 1.0 - alpha;
        let mut cotangent = 0.0;
        let mut raw = 0.0;
        if let Some(mask) = input.mask {
            let (correct, weight, denom, sign) = if mask[index] {
                (1.0 - inverse_alpha, weights.under, under_count, -1.0)
            } else {
                (inverse_alpha, weights.over, over_count, 1.0)
            };
            let floor = 1e-6;
            raw = -weight * correct.max(floor).ln();
            value += f64::from(raw / denom);
            if correct > floor {
                cotangent += sign * (weight / denom) / correct;
            }
        }
        if input.kept(index) {
            let term = weights.regularization * 4.0 * alpha * inverse_alpha;
            raw += term;
            value += f64::from(term / regularization_count);
            cotangent += regularization * 4.0 * (1.0 - 2.0 * alpha);
        }
        if !cotangent.is_finite() || !raw.is_finite() {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "alpha loss pixel is nonfinite",
            ));
        }
        write_pixel(
            index,
            if (0.0..=1.0).contains(&transmittance) {
                cotangent
            } else {
                0.0
            },
            raw,
        );
    }
    cancel.check()?;
    if !value.is_finite() {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "alpha loss value is nonfinite",
        ));
    }
    Ok(value)
}

pub(crate) fn alpha_pyramid_scratch_bytes(
    width: u32,
    height: u32,
    scores: bool,
) -> Result<u64, DomainError> {
    let planes = if scores { 8 } else { 4 };
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(planes * size_of::<f32>() as u64))
        .and_then(|bytes| bytes.checked_add(4 * size_of::<Vec<f32>>() as u64))
        .ok_or_else(|| error(ErrorCode::AllocationFailed, "alpha pyramid budget overflow"))
}

pub(crate) struct FoldedAlpha {
    pub(crate) value: f64,
    pub(crate) gradients: Vec<f32>,
    pub(crate) scores: Option<Vec<Vec<f32>>>,
}

pub(crate) fn fold_alpha_pyramid(
    input: AlphaPyramidInput<'_>,
    pyramid: &[PyramidLevel],
    saturation_threshold: f32,
    with_scores: bool,
    cancel: &CancelToken,
) -> Result<FoldedAlpha, DomainError> {
    let Some(full) = pyramid.first() else {
        return Err(error(ErrorCode::IntegrityMismatch, "empty alpha pyramid"));
    };
    let levels = pyramid.len() as f32;
    let mut pooled = Vec::new();
    let mut result = FoldedAlpha {
        value: 0.0,
        gradients: reserve_scalar_level(full.render.len())?,
        scores: None,
    };
    if with_scores {
        let mut maps = Vec::new();
        maps.try_reserve_exact(pyramid.len()).map_err(|_| {
            error(
                ErrorCode::AllocationFailed,
                "alpha score reservation failed",
            )
        })?;
        result.scores = Some(maps);
    }
    for (scale, level) in pyramid.iter().enumerate() {
        cancel.check()?;
        let mut raw = if with_scores {
            reserve_scalar_level(level.render.len())?
        } else {
            Vec::new()
        };
        if scale == 0 {
            result.value += evaluate_alpha_loss(
                level_input(
                    level,
                    AlphaTransmittance::Pixels(input.pixels),
                    saturation_threshold,
                ),
                input.weights,
                full.render.len(),
                cancel,
                |_, value, score| {
                    result.gradients.push(value / levels);
                    if with_scores {
                        raw.push(score);
                    }
                },
            )?;
            if let Some(maps) = result.scores.as_mut() {
                maps.push(raw);
            }
            continue;
        }
        let previous = if scale == 1 {
            AlphaTransmittance::Pixels(input.pixels)
        } else {
            AlphaTransmittance::Pooled(&pooled)
        };
        pooled = pool_transmittance(previous, &pyramid[scale - 1], level, cancel)?;
        let mut coarse_gradient = reserve_scalar_level(pooled.len())?;
        result.value += evaluate_alpha_loss(
            level_input(
                level,
                AlphaTransmittance::Pooled(&pooled),
                saturation_threshold,
            ),
            input.weights,
            pooled.len(),
            cancel,
            |_, value, score| {
                coarse_gradient.push(value);
                if with_scores {
                    raw.push(score);
                }
            },
        )?;
        if let Some(maps) = result.scores.as_mut() {
            maps.push(raw);
        }
        let stride = 1u32 << scale;
        let factor = 0.25_f32.powi(scale as i32) / levels;
        for (index, gradient) in result.gradients.iter_mut().enumerate() {
            if index.is_multiple_of(1024) {
                cancel.check()?;
            }
            let col = (index % full.width as usize) as u32 / stride;
            let row = (index / full.width as usize) as u32 / stride;
            if col < level.width && row < level.height {
                let coarse = (row * level.width + col) as usize;
                *gradient += factor * coarse_gradient[coarse];
            }
        }
    }
    cancel.check()?;
    result.value /= f64::from(levels);
    Ok(result)
}

fn level_input<'a>(
    level: &'a PyramidLevel,
    transmittance: AlphaTransmittance<'a>,
    saturation_threshold: f32,
) -> AlphaLossInput<'a> {
    AlphaLossInput {
        transmittance,
        render_rgb: &level.render,
        target_rgb: &level.target,
        mask: level.mask.as_deref(),
        saturation_threshold,
    }
}

fn pool_transmittance(
    values: AlphaTransmittance<'_>,
    from: &PyramidLevel,
    to: &PyramidLevel,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    let mut out = reserve_scalar_level(to.render.len())?;
    for row in 0..to.height {
        let row0 = (2 * row).min(from.height - 1);
        let row1 = (row0 + 1).min(from.height - 1);
        for col in 0..to.width {
            if out.len().is_multiple_of(1024) {
                cancel.check()?;
            }
            let col0 = (2 * col).min(from.width - 1);
            let col1 = (col0 + 1).min(from.width - 1);
            let mut all = 0.0;
            let mut valid = 0.0;
            let mut count = 0;
            for (ys, xs) in [(row0, col0), (row0, col1), (row1, col0), (row1, col1)] {
                let index = (ys * from.width + xs) as usize;
                let value = values.get(index);
                all += 0.25 * value;
                if from.mask.as_ref().is_none_or(|mask| mask[index]) {
                    valid += value;
                    count += 1;
                }
            }
            out.push(if count == 0 {
                all
            } else {
                valid * (1.0 / count as f32)
            });
        }
    }
    Ok(out)
}

fn reserve_scalar_level(count: usize) -> Result<Vec<f32>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "alpha pyramid allocation failed",
        )
    })?;
    if out.capacity() != count {
        return Err(error(
            ErrorCode::AllocationFailed,
            "alpha pyramid capacity exceeds budget",
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_loss_multiscale_pools_unmasked_ts_and_folds_into_background_pixels() {
        let pixels = [0.25, 0.75, 0.5, 0.25, 0.75, 0.5].map(|transmittance| CompositePixel {
            transmittance,
            ..Default::default()
        });
        let mask = [true, false, true, true, false, true];
        let render = [[0.5; 3]; 6];
        let target = [[0.25; 3]; 6];
        let cancel = CancelToken::new();
        let pyramid = crate::native_multiscale::build_pyramid(
            3,
            2,
            &render,
            &target,
            Some(&mask),
            2,
            &cancel,
        )
        .unwrap();
        let folded = fold_alpha_pyramid(
            AlphaPyramidInput {
                pixels: &pixels,
                weights: AlphaLossWeights {
                    over: 0.0,
                    under: 1.0,
                    regularization: 0.0,
                },
            },
            &pyramid,
            0.0,
            true,
            &cancel,
        )
        .unwrap();
        let expected = -(0.75_f64.ln() + 0.5_f64.ln()) * 0.25 - 0.75_f64.ln() * 0.5;
        assert!((folded.value - expected).abs() < 1e-7);
        let expected = [-1.0 / 3.0, -1.0 / 6.0, -0.25, -1.0 / 3.0, -1.0 / 6.0, -0.25];
        for (gradient, reference) in folded.gradients.iter().zip(expected) {
            assert!((f64::from(*gradient) - reference).abs() < 1e-7);
        }
        let scores = folded.scores.unwrap();
        assert_eq!(scores[1], vec![-0.75_f32.ln()]);
        assert_eq!(scores[0][1], 0.0);
        assert_eq!(scores[0][2], -0.5_f32.ln());
    }

    #[test]
    fn alpha_loss_uses_separate_mask_and_regularization_gates() {
        let config = TrainConfig {
            apply_loss_for_mask: Some(true),
            alpha_loss_weight: 1.5,
            alpha_loss_weight_under: 2.0,
            alpha_reg_weight: 0.5,
            reg_warmup_length: 5,
            alpha_reg_warmup: 10,
            ..Default::default()
        };
        assert!(!AlphaLossWeights::for_step(&config, 4, false).active());
        let supervised = AlphaLossWeights::for_step(&config, 4, true);
        assert_eq!((supervised.over, supervised.under), (1.5, 2.0));
        assert_eq!(supervised.regularization, 0.0);
        let regularized = AlphaLossWeights::for_step(&config, 5, false);
        assert_eq!((regularized.over, regularized.under), (0.0, 0.0));
        assert_eq!(regularized.regularization, 0.25);
        assert_eq!(
            AlphaLossWeights::for_step(&config, 11, true).regularization,
            0.5
        );
    }

    #[test]
    fn alpha_loss_normalizes_background_foreground_and_regularization_separately() {
        let pixels = [0.75, 0.5, 0.25, 0.0].map(|transmittance| CompositePixel {
            transmittance,
            ..Default::default()
        });
        let mask = [false, false, true, true];
        let render = [[0.5; 3], [0.5; 3], [0.5; 3], [1.5; 3]];
        let target = [[0.5; 3], [0.5; 3], [0.5; 3], [1.5; 3]];
        let mut gradients = [PixelGradient::ZERO; 4];
        let value = add_alpha_loss(
            AlphaLossInput {
                transmittance: AlphaTransmittance::Pixels(&pixels),
                render_rgb: &render,
                target_rgb: &target,
                mask: Some(&mask),
                saturation_threshold: 1.0,
            },
            AlphaLossWeights {
                over: 0.5,
                under: 1.0,
                regularization: 0.25,
            },
            &mut gradients,
            None,
            &CancelToken::new(),
        )
        .unwrap();
        let expected =
            -0.25 * (0.75_f64.ln() + 0.5_f64.ln()) - 0.5 * 0.75_f64.ln() + 0.25 * 4.0 * 0.75 * 0.25;
        assert!((value - expected).abs() < 1e-7);
        for (gradient, reference) in gradients.iter().zip([1.0 / 3.0, 0.5, -7.0 / 6.0, -0.5]) {
            assert!((gradient.alpha - reference).abs() < 1e-7);
            assert_eq!(gradient.rgb, [0.0; 3]);
        }
    }
}
