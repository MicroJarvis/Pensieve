//! FP16 RGB storage boundary tests (S11 / FT6 image slice).

use spirula_core::{CancelReason, CancelToken, ErrorCode};
use spirula_train::{
    IMAGE16_NORMAL_MAX, IMAGE16_NORMAL_MIN, NativeImage16Budget, NativeImageStorageKind,
    NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossWeights,
    admit_image16_pack_domain_scalar, binary16_bits_to_f32, f32_to_binary16_bits_rte,
    image16_packed_bytes, image16_packed_words, image16_storage_bound, native_rgb_loss_cpu,
    pack_rgb_image16, prepare_render_rgb_for_native_loss, resolve_native_image_bits,
    resolve_native_image_storage_from_config, unpack_rgb_image16,
};

const EXACT_ONE: u16 = 0x3c00;
const EXACT_HALF: u16 = 0x3800;
const EXACT_ZERO: u16 = 0x0000;
const EXACT_NEG_ZERO: u16 = 0x8000;
const EXACT_MAX: u16 = 0x7bff;
const EXACT_MIN_NORMAL: u16 = 0x0400;

fn weights_l1_l2() -> NativeRgbLossWeights {
    NativeRgbLossWeights {
        rgb_l1: 1.0,
        rgb_l2: 1.0,
        y_l1: 0.0,
        y_l2: 0.0,
        u_l2: 0.0,
        v_l2: 0.0,
    }
}

#[test]
fn reference_selector_maps_medium_quantization_to_fp16_and_preserves_fp32() {
    assert_eq!(resolve_native_image_bits(0).unwrap(), 32);
    assert_eq!(resolve_native_image_bits(1).unwrap(), 16);
    assert_eq!(
        resolve_native_image_storage_from_config(0, 0.0).unwrap(),
        NativeImageStorageKind::Fp32
    );
    assert_eq!(
        resolve_native_image_storage_from_config(1, 0.0).unwrap(),
        NativeImageStorageKind::Fp16Packed
    );
    // color-shift regularizer forces float stages (appearance.allow=false).
    assert_eq!(
        resolve_native_image_storage_from_config(1, 1e-3).unwrap(),
        NativeImageStorageKind::Fp32
    );
}

#[test]
fn exact_representables_round_trip_and_odd_tail_pads_zero() {
    let cancel = CancelToken::new();
    assert_eq!(f32_to_binary16_bits_rte(1.0).unwrap(), EXACT_ONE);
    assert_eq!(f32_to_binary16_bits_rte(0.5).unwrap(), EXACT_HALF);
    assert_eq!(f32_to_binary16_bits_rte(0.0).unwrap(), EXACT_ZERO);
    assert_eq!(f32_to_binary16_bits_rte(-0.0).unwrap(), EXACT_NEG_ZERO);
    assert_eq!(
        f32_to_binary16_bits_rte(IMAGE16_NORMAL_MAX).unwrap(),
        EXACT_MAX
    );
    assert_eq!(
        f32_to_binary16_bits_rte(IMAGE16_NORMAL_MIN).unwrap(),
        EXACT_MIN_NORMAL
    );
    assert_eq!(binary16_bits_to_f32(EXACT_ONE), 1.0);
    assert_eq!(binary16_bits_to_f32(EXACT_HALF), 0.5);

    for pixels in [1usize, 3, 257] {
        let mut rgb = Vec::with_capacity(pixels);
        for i in 0..pixels {
            let t = (i % 7) as f32 / 6.0;
            rgb.push([t, 1.0 - t, 0.5]);
        }
        let packed = pack_rgb_image16(&rgb, &cancel).unwrap();
        assert_eq!(packed.len(), image16_packed_words(pixels).unwrap());
        assert_eq!(
            (packed.len() * 4) as u64,
            image16_packed_bytes(pixels).unwrap()
        );
        if pixels % 2 == 1 {
            let base = (pixels / 2) * 3;
            assert_eq!(packed[base + 1] >> 16, 0, "odd-tail r1");
            assert_eq!(packed[base + 2], 0, "odd-tail g1/b1");
        }
        let decoded = unpack_rgb_image16(&packed, pixels, &cancel).unwrap();
        assert_eq!(decoded.len(), pixels);
        for (before, after) in rgb.iter().zip(decoded.iter()) {
            for (b, a) in before.iter().zip(after.iter()) {
                assert!(
                    (a - b).abs() <= image16_storage_bound(*b),
                    "storage bound {b} -> {a}"
                );
            }
        }
    }
}

#[test]
fn render_storage_rounds_binary16_subnormals_and_signed_underflow() {
    let smallest_subnormal = IMAGE16_NORMAL_MIN / 1024.0;
    let rgb = vec![
        [smallest_subnormal, smallest_subnormal * 0.5, -1e-8],
        [
            smallest_subnormal * 1.5,
            smallest_subnormal * 2.5,
            -smallest_subnormal,
        ],
    ];
    let result = prepare_render_rgb_for_native_loss(
        NativeImageStorageKind::Fp16Packed,
        rgb,
        NativeImage16Budget::default(),
        &CancelToken::new(),
    )
    .unwrap();

    assert_eq!(
        result.packed.as_deref(),
        Some([0x0000_0001, 0x0002_8000, 0x8001_0002].as_slice())
    );
    assert_eq!(result.decoded[0][0], smallest_subnormal);
    assert_eq!(result.decoded[0][2].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn domain_budget_and_cancel_reject_before_partial_publish() {
    let cancel = CancelToken::new();
    assert_eq!(
        admit_image16_pack_domain_scalar(f32::NAN, "x")
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );
    assert_eq!(
        admit_image16_pack_domain_scalar(70000.0, "x")
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );

    let rgb = vec![[1.0, 0.5, 0.25]; 8];
    let err = prepare_render_rgb_for_native_loss(
        NativeImageStorageKind::Fp16Packed,
        rgb.clone(),
        NativeImage16Budget { max_host_bytes: 64 },
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::AllocationFailed);

    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    let err = prepare_render_rgb_for_native_loss(
        NativeImageStorageKind::Fp16Packed,
        rgb,
        NativeImage16Budget::default(),
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::Canceled);
}

#[test]
fn exact_fp16_projection_matches_existing_f32_loss_nonexact_differs_within_storage() {
    let cancel = CancelToken::new();
    let width = 4u32;
    let height = 3u32;
    let n = (width * height) as usize;
    let mut exact = Vec::with_capacity(n);
    let mut nonexact = Vec::with_capacity(n);
    let mut target = Vec::with_capacity(n);
    for i in 0..n {
        let exact_pixel = [
            if i % 2 == 0 { 1.0 } else { 0.5 },
            0.0,
            if i % 3 == 0 { 0.5 } else { 1.0 },
        ];
        exact.push(exact_pixel);
        nonexact.push([
            f32::from_bits(0x3fc0_0800), // between 1.5 and next half
            0.25,
            0.75,
        ]);
        target.push([0.25, 0.5, 0.75]);
    }

    let prepared_exact = prepare_render_rgb_for_native_loss(
        NativeImageStorageKind::Fp16Packed,
        exact.clone(),
        NativeImage16Budget::default(),
        &cancel,
    )
    .unwrap();
    assert_eq!(prepared_exact.decoded, exact);
    assert!(prepared_exact.packed.is_some());

    let budget = NativeRgbLossBudget::default();
    let fp32 = native_rgb_loss_cpu(
        NativeRgbLossInput {
            width,
            height,
            render: &exact,
            target: &target,
            mask: None,
            weights: weights_l1_l2(),
            saturation_threshold: 0.0,
        },
        budget,
        &cancel,
    )
    .unwrap();
    let through_storage = native_rgb_loss_cpu(
        NativeRgbLossInput {
            width,
            height,
            render: prepared_exact.as_slice(),
            target: &target,
            mask: None,
            weights: weights_l1_l2(),
            saturation_threshold: 0.0,
        },
        budget,
        &cancel,
    )
    .unwrap();
    assert_eq!(through_storage.value.to_bits(), fp32.value.to_bits());
    for (a, b) in through_storage.gradients.iter().zip(fp32.gradients.iter()) {
        assert_eq!(a.rgb.map(f64::to_bits), b.rgb.map(f64::to_bits));
    }

    let prepared_nonexact = prepare_render_rgb_for_native_loss(
        NativeImageStorageKind::Fp16Packed,
        nonexact.clone(),
        NativeImage16Budget::default(),
        &cancel,
    )
    .unwrap();
    for (before, after) in nonexact.iter().zip(prepared_nonexact.as_slice().iter()) {
        assert_ne!(before[0].to_bits(), after[0].to_bits());
        assert!((after[0] - before[0]).abs() <= image16_storage_bound(before[0]));
    }
    let loss_fp32 = native_rgb_loss_cpu(
        NativeRgbLossInput {
            width,
            height,
            render: &nonexact,
            target: &target,
            mask: None,
            weights: weights_l1_l2(),
            saturation_threshold: 0.0,
        },
        budget,
        &cancel,
    )
    .unwrap();
    let loss_storage = native_rgb_loss_cpu(
        NativeRgbLossInput {
            width,
            height,
            render: prepared_nonexact.as_slice(),
            target: &target,
            mask: None,
            weights: weights_l1_l2(),
            saturation_threshold: 0.0,
        },
        budget,
        &cancel,
    )
    .unwrap();
    assert_ne!(loss_storage.value.to_bits(), loss_fp32.value.to_bits());

    let fp32_prepare = prepare_render_rgb_for_native_loss(
        NativeImageStorageKind::Fp32,
        nonexact.clone(),
        NativeImage16Budget::default(),
        &cancel,
    )
    .unwrap();
    assert!(fp32_prepare.packed.is_none());
    assert_eq!(fp32_prepare.as_slice(), nonexact.as_slice());
}
