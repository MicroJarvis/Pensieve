//! Formal pre-quantization float evaluation metrics (S16.1 seam).
//!
//! **Owner (limited):** caller-supplied held-out / GT float HWC RGB pairs →
//! [`NativeEvalMetrics`]. Does **not** own sampler, model, training RNG, loss,
//! gradients, or held-out rendering. Actual model/held-out integration is
//! pending (S16.2+); this module is not an S16 completion claim.
//!
//! Numeric semantics follow pin `9a24f099…`:
//! - `EvalMetrics.cpp:68` `image_psnr`: double SSE → MSE → `(float)(10*log10(1/MSE))`
//! - `TrainerCore.cpp:2320`: sum per-image `float` PSNR in `double`, cast average
//!   to `float`. Never merge pixels across images.
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use std::collections::BinaryHeap;
use std::mem::size_of;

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

/// Published metric scalar. Invalid (NaN / −∞) states are not constructible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetricFloat {
    repr: MetricFloatRepr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetricFloatRepr {
    /// Finite value stored as `f64` bits (MSE diagnostic, or `f64::from(f32)` PSNR).
    FiniteBits(u64),
    PositiveInfinity,
}

impl MetricFloat {
    pub fn positive_infinity() -> Self {
        Self {
            repr: MetricFloatRepr::PositiveInfinity,
        }
    }

    /// MSE diagnostic path: finite `f64` only (including +0.0 / −0.0).
    pub fn from_finite_f64(value: f64) -> Result<Self, DomainError> {
        if value.is_finite() {
            Ok(Self {
                repr: MetricFloatRepr::FiniteBits(value.to_bits()),
            })
        } else {
            Err(error(
                ErrorCode::ValueOutOfRange,
                "metric",
                "finite metric requires a finite f64",
            ))
        }
    }

    /// PSNR publish path: `f32` finite or +∞ (matches `image_psnr` return).
    pub fn from_f32(value: f32) -> Result<Self, DomainError> {
        if value.is_nan() || value.is_sign_negative() && value.is_infinite() {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "metric",
                "PSNR metric must be finite f32 or positive infinity",
            ));
        }
        if value.is_infinite() {
            return Ok(Self::positive_infinity());
        }
        Ok(Self {
            repr: MetricFloatRepr::FiniteBits(f64::from(value).to_bits()),
        })
    }

    pub fn as_f64(self) -> f64 {
        match self.repr {
            MetricFloatRepr::FiniteBits(bits) => f64::from_bits(bits),
            MetricFloatRepr::PositiveInfinity => f64::INFINITY,
        }
    }

    pub fn as_f32(self) -> f32 {
        match self.repr {
            MetricFloatRepr::FiniteBits(bits) => f64::from_bits(bits) as f32,
            MetricFloatRepr::PositiveInfinity => f32::INFINITY,
        }
    }

    pub fn is_positive_infinity(self) -> bool {
        matches!(self.repr, MetricFloatRepr::PositiveInfinity)
    }

    /// Checked JSON: finite number or `"+Infinity"`; never JSON null/NaN.
    pub fn try_as_json_value(self) -> Result<serde_json::Value, DomainError> {
        match self.repr {
            MetricFloatRepr::PositiveInfinity => Ok(serde_json::Value::String("+Infinity".into())),
            MetricFloatRepr::FiniteBits(bits) => {
                let value = f64::from_bits(bits);
                if !value.is_finite() {
                    return Err(error(
                        ErrorCode::ValueOutOfRange,
                        "metric",
                        "metric bits are non-finite; refusing JSON serialization",
                    ));
                }
                Ok(serde_json::json!(value))
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NativeEvalImage<'a> {
    /// Dataset / held-out frame index (not required to be contiguous 0..N).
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
    /// Double diagnostic MSE (not cast to float).
    pub mse: MetricFloat,
    /// Float PSNR publish value (`image_psnr` semantics).
    pub psnr: MetricFloat,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NativeEvalMetrics {
    pub image_count: u32,
    pub pixel_count: u64,
    pub per_image: Vec<NativeEvalImageMetric>,
    pub scene_psnr: MetricFloat,
    /// Actual retained host bytes from result `Vec`/`String` capacities.
    pub retained_host_bytes: u64,
    /// Peak covering validation scratch + result overlap (not JSON serialize).
    pub host_peak_bound_bytes: u64,
}

impl NativeEvalMetrics {
    pub fn try_to_json(&self) -> Result<serde_json::Value, DomainError> {
        let mut per_image = Vec::new();
        per_image
            .try_reserve_exact(self.per_image.len())
            .map_err(|_| {
                error(
                    ErrorCode::AllocationFailed,
                    "json",
                    "JSON serialization allocation failed",
                )
            })?;
        for metric in &self.per_image {
            per_image.push(serde_json::json!({
                "frame_index": metric.frame_index,
                "frame_id": metric.frame_id,
                "mse": metric.mse.try_as_json_value()?,
                "psnr": metric.psnr.try_as_json_value()?,
            }));
        }
        Ok(serde_json::json!({
            "image_count": self.image_count,
            "pixel_count": self.pixel_count,
            "scene_psnr": self.scene_psnr.try_as_json_value()?,
            "per_image": per_image,
            "note": "JSON allocation is a separate serialization surface; not part of host_peak_bound_bytes",
        }))
    }

    fn retained_from_capacities(&self) -> u64 {
        let mut bytes = (self.per_image.capacity() * size_of::<NativeEvalImageMetric>()) as u64;
        for metric in &self.per_image {
            bytes = bytes.saturating_add(metric.frame_id.capacity() as u64);
        }
        bytes.saturating_add(size_of::<Self>() as u64)
    }
}

pub(crate) fn image_psnr_f32(
    prediction: &[[f32; 3]],
    target: &[[f32; 3]],
    check: &mut impl FnMut() -> Result<(), DomainError>,
) -> Result<(f64, f32), DomainError> {
    let mut squared = 0.0_f64;
    for (index, (pred, tgt)) in prediction.iter().zip(target).enumerate() {
        if index.is_multiple_of(1024) {
            check()?;
        }
        for channel in 0..3 {
            let difference = f64::from(pred[channel]) - f64::from(tgt[channel]);
            if !difference.is_finite() {
                return Err(error(
                    ErrorCode::ValueOutOfRange,
                    "pixels",
                    "evaluation pixels must be finite",
                ));
            }
            squared += difference * difference;
        }
    }
    let n = (prediction.len() as u64).saturating_mul(3).max(1) as f64;
    let mse = squared / n;
    let psnr = if mse <= 0.0 {
        f32::INFINITY
    } else {
        // EvalMetrics.cpp:82 — cast the double dB to float before publish/avg.
        (10.0 * (1.0 / mse).log10()) as f32
    };
    Ok((mse, psnr))
}

/// Validation heaps are sequential and released before result allocation.
/// Each heap reserves exactly once, then push/pop never allocates. Cancellation
/// is checked between operations; each operation does at most O(log N) compares.
fn validate_unique<T: Copy + Ord>(
    values: impl ExactSizeIterator<Item = T>,
    field: &str,
    check: &mut impl FnMut() -> Result<(), DomainError>,
) -> Result<(), DomainError> {
    let mut heap = BinaryHeap::new();
    heap.try_reserve_exact(values.len()).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "frame_identity",
            "identity heap reserve failed",
        )
    })?;
    for value in values {
        check()?;
        heap.push(value);
    }
    let mut previous = None;
    while let Some(value) = heap.pop() {
        check()?;
        if previous == Some(value) {
            return Err(error(
                ErrorCode::InvalidArgument,
                field,
                "evaluation frame identity must be unique",
            ));
        }
        previous = Some(value);
    }
    check()
}

/// Borrowed pixels have no per-pixel scratch. ID and index heaps do not overlap
/// one another or result storage. Counts use checked arithmetic before reserve.
pub(crate) fn preflight_host_peak(image_count: usize, id_bytes: u64) -> Result<u64, DomainError> {
    let overflow = || {
        error(
            ErrorCode::AllocationFailed,
            "host_bytes",
            "evaluation host bound overflow",
        )
    };
    let result = image_count
        .checked_mul(size_of::<NativeEvalImageMetric>())
        .and_then(|v| v.checked_add(size_of::<NativeEvalMetrics>()))
        .and_then(|v| u64::try_from(v).ok())
        .and_then(|v| v.checked_add(id_bytes))
        .ok_or_else(overflow)?;
    let scratch = image_count
        .checked_mul(size_of::<&str>().max(size_of::<u32>()))
        .and_then(|v| v.checked_add(size_of::<BinaryHeap<&str>>()))
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(overflow)?;
    Ok(result.max(scratch))
}

pub fn evaluate_native_psnr(
    images: &[NativeEvalImage<'_>],
    budget: NativeEvalBudget,
    cancel: &CancelToken,
) -> Result<NativeEvalMetrics, DomainError> {
    evaluate_impl(images, budget, &mut || cancel.check())
}

fn evaluate_impl(
    images: &[NativeEvalImage<'_>],
    budget: NativeEvalBudget,
    check: &mut impl FnMut() -> Result<(), DomainError>,
) -> Result<NativeEvalMetrics, DomainError> {
    check()?;
    let image_count = images.len();
    if image_count == 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "images",
            "evaluation requires a non-empty image set",
        ));
    }
    if image_count as u64 > budget.max_images || image_count > u32::MAX as usize {
        return Err(error(
            ErrorCode::InvalidArgument,
            "images",
            "evaluation image count exceeds budget or u32 limit",
        ));
    }

    // Preflight from metadata only — no heap allocation yet.
    let mut pixels_total = 0_u64;
    let mut id_bytes = 0_u64;
    for image in images {
        check()?;
        if image.frame_id.is_empty() {
            return Err(error(
                ErrorCode::InvalidArgument,
                "frame_id",
                "evaluation frame IDs must be non-empty",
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
        pixels_total = pixels_total.checked_add(pixels).ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "pixels",
                "evaluation pixel count overflow",
            )
        })?;
        if pixels_total > budget.max_pixels {
            return Err(error(
                ErrorCode::AllocationFailed,
                "pixels",
                "evaluation pixel budget exceeded",
            ));
        }
        id_bytes = id_bytes
            .checked_add(image.frame_id.len() as u64)
            .ok_or_else(|| {
                error(
                    ErrorCode::AllocationFailed,
                    "host_bytes",
                    "evaluation host bound overflow",
                )
            })?;
    }
    let peak_estimate = preflight_host_peak(image_count, id_bytes)?;
    if peak_estimate > budget.max_host_bytes {
        return Err(error(
            ErrorCode::AllocationFailed,
            "host_bytes",
            "evaluation host budget exceeded before allocation",
        ));
    }

    validate_unique(images.iter().map(|image| image.frame_id), "frame_id", check)?;
    validate_unique(
        images.iter().map(|image| image.frame_index),
        "frame_index",
        check,
    )?;
    let mut per_image = Vec::new();
    per_image.try_reserve_exact(image_count).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "metrics",
            "evaluation result allocation failed",
        )
    })?;

    let mut psnr_sum = 0.0_f64;
    for image in images {
        check()?;
        let (mse, psnr_f32) = image_psnr_f32(image.prediction, image.target, check)?;
        let mse_metric = MetricFloat::from_finite_f64(mse)?;
        let psnr_metric = MetricFloat::from_f32(psnr_f32)?;
        psnr_sum += f64::from(psnr_f32);
        let mut frame_id = String::new();
        frame_id
            .try_reserve_exact(image.frame_id.len())
            .map_err(|_| {
                error(
                    ErrorCode::AllocationFailed,
                    "frame_id",
                    "evaluation frame ID allocation failed",
                )
            })?;
        frame_id.push_str(image.frame_id);
        per_image.push(NativeEvalImageMetric {
            frame_index: image.frame_index,
            frame_id,
            mse: mse_metric,
            psnr: psnr_metric,
        });
    }

    // TrainerCore.cpp:2320 — average float PSNRs in double, publish float.
    let scene_f32 = (psnr_sum / image_count as f64) as f32;
    let scene_psnr = MetricFloat::from_f32(scene_f32)?;

    check()?;
    let mut output = NativeEvalMetrics {
        image_count: image_count as u32,
        pixel_count: pixels_total,
        per_image,
        scene_psnr,
        retained_host_bytes: 0,
        host_peak_bound_bytes: peak_estimate,
    };
    output.retained_host_bytes = output.retained_from_capacities();
    if output.retained_host_bytes > output.host_peak_bound_bytes {
        return Err(error(
            ErrorCode::AllocationFailed,
            "host_bytes",
            "actual result capacity exceeds admitted bound",
        ));
    }
    // Final cancel after owned ID construction; no partial publish on cancel.
    check()?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::{CancelReason, ErrorCode};

    fn rgb(w: u32, h: u32, fill: f32) -> Vec<[f32; 3]> {
        vec![[fill; 3]; (w * h) as usize]
    }

    fn image<'a>(
        index: u32,
        id: &'a str,
        width: u32,
        height: u32,
        prediction: &'a [[f32; 3]],
        target: &'a [[f32; 3]],
    ) -> NativeEvalImage<'a> {
        NativeEvalImage {
            frame_index: index,
            frame_id: id,
            width,
            height,
            prediction,
            target,
        }
    }

    fn bits_f32(v: serde_json::Value) -> u32 {
        match v {
            serde_json::Value::String(s) if s == "+Infinity" => f32::INFINITY.to_bits(),
            serde_json::Value::Number(n) => n.as_u64().unwrap() as u32,
            other => panic!("unexpected bits {other:?}"),
        }
    }

    #[test]
    fn oracle_fixture_matches_original_float_psnr_bits() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-optim/native-eval-metrics.json"
        ))
        .unwrap();
        assert_eq!(fixture["schema"], "spirula-native-eval-metrics-v1");
        assert_eq!(
            fixture["oracle_schema"],
            "spirula-native-eval-metrics-oracle-v1"
        );
        for case in fixture["cases"].as_array().unwrap() {
            let mut preds: Vec<Vec<[f32; 3]>> = Vec::new();
            let mut gts: Vec<Vec<[f32; 3]>> = Vec::new();
            let mut images = Vec::new();
            let widths = case["width"].as_array().unwrap();
            let heights = case["height"].as_array().unwrap();
            let indices = case["frame_index"].as_array().unwrap();
            let ids = case["frame_id"].as_array().unwrap();
            for (i, (pred_bits, gt_bits)) in case["pred_f32_bits"]
                .as_array()
                .unwrap()
                .iter()
                .zip(case["gt_f32_bits"].as_array().unwrap())
                .enumerate()
            {
                let w = widths[i].as_u64().unwrap() as u32;
                let h = heights[i].as_u64().unwrap() as u32;
                let mut pred = Vec::with_capacity((w * h) as usize);
                let mut gt = Vec::with_capacity((w * h) as usize);
                let pb = pred_bits.as_array().unwrap();
                let gb = gt_bits.as_array().unwrap();
                for k in 0..(w * h) as usize {
                    pred.push([
                        f32::from_bits(pb[k * 3].as_u64().unwrap() as u32),
                        f32::from_bits(pb[k * 3 + 1].as_u64().unwrap() as u32),
                        f32::from_bits(pb[k * 3 + 2].as_u64().unwrap() as u32),
                    ]);
                    gt.push([
                        f32::from_bits(gb[k * 3].as_u64().unwrap() as u32),
                        f32::from_bits(gb[k * 3 + 1].as_u64().unwrap() as u32),
                        f32::from_bits(gb[k * 3 + 2].as_u64().unwrap() as u32),
                    ]);
                }
                preds.push(pred);
                gts.push(gt);
            }
            for i in 0..preds.len() {
                images.push(image(
                    indices[i].as_u64().unwrap() as u32,
                    ids[i].as_str().unwrap(),
                    widths[i].as_u64().unwrap() as u32,
                    heights[i].as_u64().unwrap() as u32,
                    &preds[i],
                    &gts[i],
                ));
            }
            let metrics =
                evaluate_native_psnr(&images, NativeEvalBudget::default(), &CancelToken::new())
                    .unwrap();
            for (got, want) in metrics
                .per_image
                .iter()
                .zip(case["psnr_f32_bits"].as_array().unwrap())
            {
                assert_eq!(
                    got.psnr.as_f32().to_bits(),
                    bits_f32(want.clone()),
                    "case {} frame {}",
                    case["id"],
                    got.frame_id
                );
                // MSE diagnostic remains double bits from original observer.
            }
            for (got, want_bits) in metrics
                .per_image
                .iter()
                .zip(case["mse_f64_bits"].as_array().unwrap())
            {
                assert_eq!(
                    got.mse.as_f64().to_bits(),
                    want_bits.as_u64().unwrap(),
                    "mse {}",
                    case["id"]
                );
            }
            assert_eq!(
                metrics.scene_psnr.as_f32().to_bits(),
                bits_f32(case["scene_psnr_f32_bits"].clone()),
                "scene {}",
                case["id"]
            );
        }
    }

    #[test]
    fn f64_psnr_without_float_cast_disagrees_with_native_f32_publish() {
        // near_identical: double dB then keep f64 can disagree with float cast.
        let mut pred = rgb(2, 2, 0.5);
        pred[1][0] = f32::from_bits(0.5f32.to_bits() + 1);
        let gt = rgb(2, 2, 0.5);
        let metrics = evaluate_native_psnr(
            &[image(100, "near", 2, 2, &pred, &gt)],
            NativeEvalBudget::default(),
            &CancelToken::new(),
        )
        .unwrap();
        let (_, psnr_f32) = image_psnr_f32(&pred, &gt, &mut || Ok(())).unwrap();
        let mut squared = 0.0_f64;
        for (p, t) in pred.iter().zip(&gt) {
            for c in 0..3 {
                let d = f64::from(p[c]) - f64::from(t[c]);
                squared += d * d;
            }
        }
        let mse = squared / 12.0;
        let psnr_f64_keep = 10.0 * (1.0 / mse).log10();
        assert_ne!(
            psnr_f64_keep.to_bits(),
            f64::from(psnr_f32).to_bits(),
            "expected f64-vs-f32 publish discrepancy"
        );
        assert_eq!(metrics.psnr_bits_for_test(), psnr_f32.to_bits());
    }

    impl NativeEvalMetrics {
        fn psnr_bits_for_test(&self) -> u32 {
            self.per_image[0].psnr.as_f32().to_bits()
        }
    }

    #[test]
    fn native_fixture_distinguishes_both_psnr_rounding_boundaries() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-optim/native-eval-metrics.json"
        ))
        .unwrap();
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["id"] == "both_rounding_boundaries")
            .unwrap();
        let expected = bits_f32(case["scene_psnr_f32_bits"].clone());
        let doubles: Vec<_> = case["mse_f64_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| {
                let mse = f64::from_bits(v.as_u64().unwrap());
                10.0 * (1.0 / mse).log10()
            })
            .collect();
        let without_image_cast = (doubles.iter().sum::<f64>() / doubles.len() as f64) as f32;
        let float_sum = case["psnr_f32_bits"]
            .as_array()
            .unwrap()
            .iter()
            .fold(0.0_f32, |sum, v| sum + f32::from_bits(bits_f32(v.clone())));
        let with_float_accumulator = float_sum / doubles.len() as f32;
        assert_ne!(expected, without_image_cast.to_bits());
        assert_ne!(expected, with_float_accumulator.to_bits());
    }

    #[test]
    fn sparse_indices_preserve_caller_order_and_reject_duplicates() {
        let a_pred = rgb(1, 1, 1.0);
        let a_gt = rgb(1, 1, 0.0);
        let b_pred = rgb(1, 1, 0.1);
        let b_gt = rgb(1, 1, 0.0);
        let metrics = evaluate_native_psnr(
            &[
                image(7, "heldout-a", 1, 1, &a_pred, &a_gt),
                image(3, "heldout-b", 1, 1, &b_pred, &b_gt),
            ],
            NativeEvalBudget::default(),
            &CancelToken::new(),
        )
        .unwrap();
        assert_eq!(metrics.per_image[0].frame_index, 7);
        assert_eq!(metrics.per_image[1].frame_index, 3);

        assert!(
            evaluate_native_psnr(
                &[
                    image(7, "a", 1, 1, &a_pred, &a_gt),
                    image(7, "b", 1, 1, &b_pred, &b_gt),
                ],
                NativeEvalBudget::default(),
                &CancelToken::new()
            )
            .is_err()
        );
        assert!(
            evaluate_native_psnr(
                &[
                    image(1, "dup", 1, 1, &a_pred, &a_gt),
                    image(2, "dup", 1, 1, &b_pred, &b_gt),
                ],
                NativeEvalBudget::default(),
                &CancelToken::new()
            )
            .is_err()
        );
    }

    #[test]
    fn zero_host_budget_rejects_before_payload_reserve() {
        let pred = rgb(1, 1, 0.0);
        let err = evaluate_native_psnr(
            &[image(0, "x", 1, 1, &pred, &pred)],
            NativeEvalBudget {
                max_host_bytes: 0,
                ..NativeEvalBudget::default()
            },
            &CancelToken::new(),
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
    }

    #[test]
    fn pre_canceled_evaluation_does_not_publish() {
        let pred = rgb(1, 1, 0.0);
        let cancel = CancelToken::new();
        assert!(cancel.request(CancelReason::User));
        assert_eq!(
            evaluate_native_psnr(
                &[image(0, "x", 1, 1, &pred, &pred)],
                NativeEvalBudget::default(),
                &cancel
            )
            .unwrap_err()
            .code(),
            ErrorCode::Canceled
        );
    }

    #[test]
    fn every_checkpoint_cancellation_prevents_publication() {
        let pred = rgb(8192, 1, 0.2);
        let gt = rgb(8192, 1, 0.1);
        let images = [image(13, "wide", 8192, 1, &pred, &gt)];
        let mut total = 0;
        evaluate_impl(&images, NativeEvalBudget::default(), &mut || {
            total += 1;
            Ok(())
        })
        .unwrap();
        assert!(
            total >= 8 + 10,
            "must include pixel chunks, identity validation, final publication"
        );
        for reject_at in 1..=total {
            let token = CancelToken::new();
            let mut calls = 0;
            let err = evaluate_impl(&images, NativeEvalBudget::default(), &mut || {
                calls += 1;
                if calls == reject_at {
                    token.request(CancelReason::User);
                }
                token.check()
            })
            .unwrap_err();
            assert_eq!(err.code(), ErrorCode::Canceled, "checkpoint {reject_at}");
            assert_eq!(calls, reject_at);
        }
    }

    #[test]
    fn single_image_checks_cancel_before_later_pixel_chunks() {
        let mut pred = rgb(8192, 1, 0.2);
        pred[4096][0] = f32::NAN;
        let gt = rgb(8192, 1, 0.1);
        let mut calls = 0;
        let token = CancelToken::new();
        let err = image_psnr_f32(&pred, &gt, &mut || {
            calls += 1;
            if calls == 3 {
                token.request(CancelReason::User);
            }
            token.check()
        })
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Canceled);
        assert_eq!(calls, 3);
    }

    #[test]
    fn exact_host_bound_admits_and_one_byte_less_rejects() {
        let pred = rgb(1, 1, 0.2);
        let gt = rgb(1, 1, 0.1);
        let images = [image(99, "held-out-frame", 1, 1, &pred, &gt)];
        let bound = preflight_host_peak(1, images[0].frame_id.len() as u64).unwrap();
        let mut budget = NativeEvalBudget {
            max_host_bytes: bound,
            ..NativeEvalBudget::default()
        };
        let result = evaluate_native_psnr(&images, budget, &CancelToken::new()).unwrap();
        assert_eq!(
            result.retained_host_bytes,
            result.retained_from_capacities()
        );
        assert!(result.retained_host_bytes <= bound);
        budget.max_host_bytes -= 1;
        assert_eq!(
            evaluate_native_psnr(&images, budget, &CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
    }

    #[test]
    fn invalid_images_and_pixel_limits_remain_rejected() {
        let pred = [[0.2; 3]];
        let gt = [[0.1; 3]];
        let base = image(13, "held-out", 1, 1, &pred, &gt);
        for malformed in [
            NativeEvalImage { width: 0, ..base },
            NativeEvalImage { height: 0, ..base },
            NativeEvalImage { width: 2, ..base },
            NativeEvalImage {
                target: &[],
                ..base
            },
            NativeEvalImage {
                frame_id: "",
                ..base
            },
        ] {
            assert_eq!(
                evaluate_native_psnr(
                    &[malformed],
                    NativeEvalBudget::default(),
                    &CancelToken::new()
                )
                .unwrap_err()
                .code(),
                ErrorCode::InvalidArgument
            );
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad = [[value; 3]];
            for malformed in [
                NativeEvalImage {
                    prediction: &bad,
                    ..base
                },
                NativeEvalImage {
                    target: &bad,
                    ..base
                },
            ] {
                assert_eq!(
                    evaluate_native_psnr(
                        &[malformed],
                        NativeEvalBudget::default(),
                        &CancelToken::new()
                    )
                    .unwrap_err()
                    .code(),
                    ErrorCode::ValueOutOfRange
                );
            }
        }
        assert_eq!(
            evaluate_native_psnr(&[], NativeEvalBudget::default(), &CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidArgument
        );
        assert_eq!(
            evaluate_native_psnr(
                &[base],
                NativeEvalBudget {
                    max_images: 0,
                    ..NativeEvalBudget::default()
                },
                &CancelToken::new()
            )
            .unwrap_err()
            .code(),
            ErrorCode::InvalidArgument
        );
        assert_eq!(
            evaluate_native_psnr(
                &[base],
                NativeEvalBudget {
                    max_pixels: 0,
                    ..NativeEvalBudget::default()
                },
                &CancelToken::new()
            )
            .unwrap_err()
            .code(),
            ErrorCode::AllocationFailed
        );
        assert!(preflight_host_peak(usize::MAX, u64::MAX).is_err());
    }

    #[test]
    fn metric_float_rejects_nan_and_json_never_null() {
        assert!(MetricFloat::from_f32(f32::NAN).is_err());
        assert!(MetricFloat::from_finite_f64(f64::NAN).is_err());
        assert!(MetricFloat::from_f32(f32::NEG_INFINITY).is_err());
        let inf = MetricFloat::from_f32(f32::INFINITY).unwrap();
        assert_eq!(inf.try_as_json_value().unwrap(), "+Infinity");
        let finite = MetricFloat::from_f32(20.0).unwrap();
        assert!(
            finite
                .try_as_json_value()
                .unwrap()
                .as_f64()
                .unwrap()
                .is_finite()
        );
    }

    #[test]
    fn scene_mean_diverges_from_merged_pixel_mse() {
        let a_pred = rgb(1, 1, 1.0);
        let a_gt = rgb(1, 1, 0.0);
        let b_pred = rgb(2, 1, 0.1);
        let b_gt = rgb(2, 1, 0.0);
        let metrics = evaluate_native_psnr(
            &[
                image(7, "a", 1, 1, &a_pred, &a_gt),
                image(3, "b", 2, 1, &b_pred, &b_gt),
            ],
            NativeEvalBudget::default(),
            &CancelToken::new(),
        )
        .unwrap();
        let merged_mse = (1.0_f64 * 3.0 + 0.01 * 6.0) / 9.0;
        let merged = (10.0 * (1.0 / merged_mse).log10()) as f32;
        assert!(
            (metrics.scene_psnr.as_f32() - merged).abs() > 0.1,
            "mean-per-image must diverge from merged-pixel PSNR"
        );
    }
}
