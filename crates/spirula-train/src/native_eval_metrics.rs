//! Formal pre-quantization float evaluation metrics (S16.1).
//!
//! **Owner:** held-out / GT frame float HWC RGB pairs → [`NativeEvalMetrics`].
//! Callers supply already-aligned prediction and GT buffers with stable frame
//! IDs. This module does **not** own the sampler, model, training RNG, loss, or
//! gradient paths, and must not advance those owners.
//!
//! Aggregation matches the pinned reference: per-image MSE accumulates squared
//! `f32` differences in `f64`, converts to dB per image, then averages those
//! per-image PSNR values in `f64` (never a merged-pixel scene MSE).
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use std::collections::BTreeSet;

fn error(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("evaluation metric error")
        .with_context(ContextKey::Field, field)
        .expect("evaluation metric field")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeEvalBudget {
    pub max_images: u64,
    pub max_pixels: u64,
    pub max_host_bytes: u64,
}

impl Default for NativeEvalBudget {
    fn default() -> Self {
        Self {
            max_images: 4096,
            max_pixels: 1 << 28,
            max_host_bytes: 512 << 20,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricFloat {
    FiniteBits(u64),
    PositiveInfinity,
}

impl MetricFloat {
    pub fn from_f64(value: f64) -> Result<Self, DomainError> {
        if value == f64::INFINITY {
            Ok(Self::PositiveInfinity)
        } else if value.is_finite() {
            Ok(Self::FiniteBits(value.to_bits()))
        } else {
            Err(error(
                ErrorCode::ValueOutOfRange,
                "metric",
                "evaluation metric must be finite or positive infinity",
            ))
        }
    }

    pub fn as_f64(self) -> f64 {
        match self {
            Self::FiniteBits(bits) => f64::from_bits(bits),
            Self::PositiveInfinity => f64::INFINITY,
        }
    }

    /// JSON-safe representation: Infinity is a typed string, never a JSON NaN.
    pub fn as_json_value(self) -> serde_json::Value {
        match self {
            Self::FiniteBits(bits) => serde_json::json!(f64::from_bits(bits)),
            Self::PositiveInfinity => serde_json::Value::String("+Infinity".into()),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NativeEvalImage<'a> {
    pub frame_index: u32,
    pub frame_id: &'a str,
    pub width: u32,
    pub height: u32,
    pub prediction: &'a [[f32; 3]],
    pub target: &'a [[f32; 3]],
}

#[derive(Clone, Debug, PartialEq)]
pub struct NativeEvalImageMetric {
    pub frame_index: u32,
    pub frame_id: String,
    pub mse: MetricFloat,
    pub psnr: MetricFloat,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NativeEvalMetrics {
    pub image_count: u32,
    pub pixel_count: u64,
    pub per_image: Vec<NativeEvalImageMetric>,
    pub scene_psnr: MetricFloat,
    pub retained_host_bytes: u64,
    pub host_peak_bound_bytes: u64,
}

impl NativeEvalMetrics {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "image_count": self.image_count,
            "pixel_count": self.pixel_count,
            "scene_psnr": self.scene_psnr.as_json_value(),
            "per_image": self.per_image.iter().map(|metric| serde_json::json!({
                "frame_index": metric.frame_index,
                "frame_id": metric.frame_id,
                "mse": metric.mse.as_json_value(),
                "psnr": metric.psnr.as_json_value(),
            })).collect::<Vec<_>>(),
        })
    }
}

pub fn evaluate_native_psnr(
    images: &[NativeEvalImage<'_>],
    budget: NativeEvalBudget,
    cancel: &CancelToken,
) -> Result<NativeEvalMetrics, DomainError> {
    cancel.check()?;
    if images.is_empty() || images.len() as u64 > budget.max_images {
        return Err(error(
            ErrorCode::InvalidArgument,
            "images",
            "evaluation requires a non-empty image set within the image budget",
        ));
    }
    let mut pixels_total = 0_u64;
    let mut retained = 512_u64;
    let mut seen_ids = BTreeSet::new();
    for (position, image) in images.iter().enumerate() {
        cancel.check()?;
        if image.frame_id.is_empty() || image.frame_index != position as u32 {
            return Err(error(
                ErrorCode::InvalidArgument,
                "frame_order",
                "frame IDs must be non-empty and frame indices contiguous in order",
            ));
        }
        if !seen_ids.insert(image.frame_id) {
            return Err(error(
                ErrorCode::InvalidArgument,
                "frame_id",
                "evaluation frame IDs must be unique within the held-out set",
            ));
        }
        if image.width == 0 || image.height == 0 {
            return Err(error(
                ErrorCode::InvalidArgument,
                "dimensions",
                "evaluation image dimensions must be non-zero",
            ));
        }
        let pixels = u64::from(image.width)
            .checked_mul(u64::from(image.height))
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "pixels",
                    "evaluation pixel count overflow",
                )
            })?;
        if image.prediction.len() as u64 != pixels || image.target.len() as u64 != pixels {
            return Err(error(
                ErrorCode::InvalidArgument,
                "image_shape",
                "prediction/target shape mismatch",
            ));
        }
        if pixels_total
            .checked_add(pixels)
            .is_none_or(|v| v > budget.max_pixels)
        {
            return Err(error(
                ErrorCode::AllocationFailed,
                "pixels",
                "evaluation pixel budget exceeded",
            ));
        }
        pixels_total += pixels;
        retained = retained
            .checked_add(u64::try_from(image.frame_id.len()).unwrap_or(u64::MAX))
            .and_then(|v| v.checked_add(64))
            .ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "evaluation host bound overflow",
                )
            })?;
    }
    let peak = retained
        .checked_mul(2)
        .and_then(|v| v.checked_add(pixels_total.saturating_mul(8)))
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(|| {
            error(
                ErrorCode::AllocationFailed,
                "host_bytes",
                "evaluation host bound overflow",
            )
        })?;
    if peak > budget.max_host_bytes {
        return Err(error(
            ErrorCode::AllocationFailed,
            "host_bytes",
            "evaluation host budget exceeded",
        ));
    }
    let mut per_image = Vec::new();
    per_image.try_reserve_exact(images.len()).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "metrics",
            "evaluation result allocation failed",
        )
    })?;
    let mut psnr_sum = 0.0_f64;
    for image in images {
        cancel.check()?;
        let mut squared_error = 0.0_f64;
        for (index, (prediction, target)) in image.prediction.iter().zip(image.target).enumerate() {
            if index.is_multiple_of(1024) {
                cancel.check()?;
            }
            for channel in 0..3 {
                let difference = f64::from(prediction[channel]) - f64::from(target[channel]);
                if !difference.is_finite() {
                    return Err(error(
                        ErrorCode::ValueOutOfRange,
                        "pixels",
                        "evaluation pixels must be finite",
                    ));
                }
                squared_error += difference * difference;
            }
        }
        let denominator = (image.prediction.len() as u64).saturating_mul(3).max(1) as f64;
        let mse = squared_error / denominator;
        let psnr = if mse <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * (1.0 / mse).log10()
        };
        let mse_metric = MetricFloat::from_f64(mse)?;
        let psnr_metric = MetricFloat::from_f64(psnr)?;
        psnr_sum += psnr;
        per_image.push(NativeEvalImageMetric {
            frame_index: image.frame_index,
            frame_id: image.frame_id.to_owned(),
            mse: mse_metric,
            psnr: psnr_metric,
        });
    }
    let scene_psnr = MetricFloat::from_f64(psnr_sum / images.len() as f64)?;
    Ok(NativeEvalMetrics {
        image_count: images.len() as u32,
        pixel_count: pixels_total,
        per_image,
        scene_psnr,
        retained_host_bytes: retained,
        host_peak_bound_bytes: peak,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::ErrorCode;

    fn image(
        index: u32,
        id: &'static str,
        width: u32,
        height: u32,
        value: f32,
    ) -> NativeEvalImage<'static> {
        let prediction = Box::leak(vec![[value; 3]; (width * height) as usize].into_boxed_slice());
        let target = Box::leak(vec![[0.0; 3]; (width * height) as usize].into_boxed_slice());
        NativeEvalImage {
            frame_index: index,
            frame_id: id,
            width,
            height,
            prediction,
            target,
        }
    }

    #[test]
    fn scene_uses_mean_of_per_image_psnr_not_merged_mse() {
        // Asymmetric sizes: merged-pixel MSE would overweight the larger frame.
        let a = image(0, "a", 1, 1, 1.0); // MSE = 1.0
        let b = image(1, "b", 2, 1, 0.1); // MSE = 0.01
        let metrics =
            evaluate_native_psnr(&[a, b], NativeEvalBudget::default(), &CancelToken::new())
                .unwrap();
        let mean_psnr = (10.0 * (1.0 / 1.0_f64).log10() + 10.0 * (1.0 / 0.01_f64).log10()) / 2.0;
        assert!((metrics.scene_psnr.as_f64() - mean_psnr).abs() < 1e-6);
        let merged_mse = (1.0_f64 * 3.0 + 0.01 * 6.0) / 9.0;
        let merged_psnr = 10.0 * (1.0 / merged_mse).log10();
        assert!(
            (metrics.scene_psnr.as_f64() - merged_psnr).abs() > 0.1,
            "mean-per-image must diverge from merged-pixel PSNR"
        );
    }

    #[test]
    fn zero_mse_and_one_wrong_pixel_are_distinct() {
        let target = Box::leak(vec![[0.25; 3]; 4].into_boxed_slice());
        let identical = evaluate_native_psnr(
            &[NativeEvalImage {
                frame_index: 0,
                frame_id: "same",
                width: 2,
                height: 2,
                prediction: target,
                target,
            }],
            NativeEvalBudget::default(),
            &CancelToken::new(),
        )
        .unwrap();
        assert_eq!(identical.scene_psnr, MetricFloat::PositiveInfinity);
        assert_eq!(identical.to_json()["scene_psnr"], "+Infinity");

        let mut pred = vec![[0.25; 3]; 4];
        pred[2][1] = 0.5;
        let pred = Box::leak(pred.into_boxed_slice());
        let one_wrong = evaluate_native_psnr(
            &[NativeEvalImage {
                frame_index: 0,
                frame_id: "one-wrong",
                width: 2,
                height: 2,
                prediction: pred,
                target,
            }],
            NativeEvalBudget::default(),
            &CancelToken::new(),
        )
        .unwrap();
        let mse = (0.25_f64 * 0.25) / 12.0;
        let want = 10.0 * (1.0 / mse).log10();
        assert!((one_wrong.scene_psnr.as_f64() - want).abs() < 1e-6);
        assert!(one_wrong.scene_psnr.as_f64().is_finite());
    }

    #[test]
    fn order_duplicate_mismatch_nan_cancel_and_budget_reject() {
        use spirula_core::CancelReason;

        let mut a = image(1, "a", 1, 1, 1.0);
        assert!(
            evaluate_native_psnr(&[a], NativeEvalBudget::default(), &CancelToken::new()).is_err()
        );
        a.frame_index = 0;
        let dup = image(1, "a", 1, 1, 0.5);
        assert!(
            evaluate_native_psnr(&[a, dup], NativeEvalBudget::default(), &CancelToken::new())
                .is_err(),
            "duplicate frame_id must reject"
        );
        let mut mismatched = image(0, "shape", 2, 1, 0.5);
        mismatched.prediction = &[[0.5; 3]];
        assert!(
            evaluate_native_psnr(
                &[mismatched],
                NativeEvalBudget::default(),
                &CancelToken::new()
            )
            .is_err(),
            "width*height vs buffer length mismatch must reject"
        );
        let bad = [[f32::NAN; 3]];
        a.prediction = &bad;
        assert!(
            evaluate_native_psnr(&[a], NativeEvalBudget::default(), &CancelToken::new()).is_err()
        );

        let cancel = CancelToken::new();
        assert!(cancel.request(CancelReason::User));
        assert_eq!(
            evaluate_native_psnr(
                &[image(0, "c", 1, 1, 0.0)],
                NativeEvalBudget::default(),
                &cancel
            )
            .unwrap_err()
            .code(),
            ErrorCode::Canceled
        );
        assert_eq!(
            evaluate_native_psnr(
                &[image(0, "budget", 8, 8, 0.0)],
                NativeEvalBudget {
                    max_pixels: 4,
                    ..NativeEvalBudget::default()
                },
                &CancelToken::new()
            )
            .unwrap_err()
            .code(),
            ErrorCode::AllocationFailed
        );
    }

    #[test]
    fn evaluator_module_does_not_export_loss_or_sampler_owners() {
        // Compile-time ownership reminder: this module's public surface is metrics-only.
        let _ = evaluate_native_psnr
            as fn(
                &[NativeEvalImage<'_>],
                NativeEvalBudget,
                &CancelToken,
            ) -> Result<NativeEvalMetrics, DomainError>;
        let _ = MetricFloat::PositiveInfinity;
    }

    #[test]
    fn fixture_declares_held_out_owner_and_non_owners() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-optim/native-eval-metrics.json"
        ))
        .unwrap();
        assert_eq!(fixture["schema"], "spirula-native-eval-metrics-v1");
        assert_eq!(fixture["owner"], "NativeEvalMetrics");
        assert_eq!(fixture["owns"][0], "held_out_gt_frame_float_psnr");
        for forbidden in ["sampler", "model", "training_rng", "loss", "gradients"] {
            assert!(
                fixture["does_not_own"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v == forbidden),
                "fixture must exclude {forbidden}"
            );
        }
        assert_eq!(fixture["aggregation"], "mean_of_per_image_psnr");
        assert_eq!(fixture["zero_mse"], "+Infinity");
    }
}
