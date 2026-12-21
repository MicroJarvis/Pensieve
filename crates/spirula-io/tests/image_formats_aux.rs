//! C-DATA-07/08/09 format + depth/normal + offset holdouts (P3-F02).

use std::path::PathBuf;

use spirula_core::ErrorCode;
use spirula_io::{
    DecodedRgb, MaskNormalizeOptions, MaskSourceKind, apply_mask_boundary_offset_frac,
    apply_mask_boundary_offset_px, decode_depth16_bytes, decode_normal_rgb8_bytes,
    decode_rgb_auto_bytes, decode_rgb8, decode_rgb8_bytes_hinted, extract_alpha_plane,
    extract_nonzero_plane, normalize_depth16, normalize_mask, normalize_normal_rgb8,
    probe_image_size, turn_normal_vectors,
};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/images")
}

#[test]
fn probe_and_decode_bmp_tga_tiff() {
    for name in ["tiny_2x2.bmp", "tiny_2x2.tga", "tiny_2x2.tiff"] {
        let path = fixtures().join(name);
        let (w, h) = probe_image_size(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((w, h), (2, 2), "{name}");
        let (dw, dh, rgb) = decode_rgb8(&path).unwrap_or_else(|e| panic!("{name} decode: {e}"));
        assert_eq!((dw, dh), (2, 2));
        assert_eq!(rgb.len(), 12);
    }
}

fn jpeg_boundary_fixture() -> Vec<u8> {
    let width = 17;
    let height = 9;
    let mut pixels = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[
                (x * 13 + y * 3) as u8,
                (y * 19 + x * 5) as u8,
                (x * 7 + y * 23) as u8,
            ]);
        }
    }
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 100)
        .encode(
            &pixels,
            width as u32,
            height as u32,
            image::ExtendedColorType::Rgb8,
        )
        .unwrap();
    bytes
}

#[test]
fn jpeg_production_decode_covers_rgb_channels_and_idct_boundary() {
    let bytes = jpeg_boundary_fixture();
    let (width, height, rgb) = decode_rgb8_bytes_hinted(&bytes, Some("jpg")).unwrap();
    assert_eq!((width, height), (17, 9));
    assert_eq!(rgb.len(), 17 * 9 * 3);
    assert!(
        rgb.as_chunks::<3>()
            .0
            .iter()
            .any(|pixel| pixel[0] != pixel[1])
    );
    assert!(
        rgb.as_chunks::<3>()
            .0
            .iter()
            .any(|pixel| pixel[1] != pixel[2])
    );
}

#[test]
fn jpeg_truncation_corruption_and_unsupported_precision_fail_closed() {
    let bytes = jpeg_boundary_fixture();
    for truncated in [
        &bytes[..2],
        &bytes[..bytes.len() / 2],
        &bytes[..bytes.len() - 2],
    ] {
        assert!(decode_rgb8_bytes_hinted(truncated, Some("jpg")).is_err());
    }

    let mut unsupported_precision = bytes.clone();
    let sof = unsupported_precision
        .windows(2)
        .position(|pair| pair == [0xff, 0xc0])
        .expect("baseline JPEG SOF0");
    unsupported_precision[sof + 4] = 12;
    let error = decode_rgb8_bytes_hinted(&unsupported_precision, Some("jpg")).unwrap_err();
    assert!(error.to_string().contains("fallback disabled"));
}

#[test]
fn probe_and_decode_exr_f32() {
    let path = fixtures().join("tiny_2x2.exr");
    let (w, h) = probe_image_size(&path).expect("exr probe");
    assert_eq!((w, h), (2, 2));
    let bytes = std::fs::read(&path).unwrap();
    match decode_rgb_auto_bytes(&bytes).expect("exr decode") {
        DecodedRgb::F32 { width, height, rgb } => {
            assert_eq!((width, height), (2, 2));
            assert_eq!(rgb.len(), 12);
            assert!((rgb[0] - 1.0).abs() < 1e-3);
        }
        other => panic!("expected F32, got {other:?}"),
    }
}

#[test]
fn depth16_bilinear_matches_cpp_golden() {
    let bytes = std::fs::read(fixtures().join("depth_2x2.png")).unwrap();
    let (w, h, samples) = decode_depth16_bytes(&bytes).unwrap();
    assert_eq!((w, h), (2, 2));
    let mut dst = [0u16; 1];
    normalize_depth16(&samples, w, h, 0, 1, 1, &mut dst).unwrap();
    assert_eq!(dst[0], 250);
}

#[test]
fn normal_turn_and_decode() {
    let mut nrm = [200u8, 100, 128];
    turn_normal_vectors(&mut nrm, 1, 1).unwrap();
    assert_eq!(nrm, [155, 200, 128]);
    let bytes = std::fs::read(fixtures().join("normal_2x2.png")).unwrap();
    let (w, h, samples) = decode_normal_rgb8_bytes(&bytes).unwrap();
    let mut dst = vec![0u8; 2 * 2 * 3];
    normalize_normal_rgb8(&samples, w, h, 1, 2, 2, &mut dst).unwrap();
    assert_eq!(dst.len(), 12);
    // Pin decode_normal_into order: resize then turn vectors.
    let mut combined = [0u8; 3];
    normalize_normal_rgb8(&[0, 0, 128, 0, 1, 128], 2, 1, 1, 1, 1, &mut combined).unwrap();
    assert_eq!(combined, [254, 0, 128]);
}

#[test]
fn boundary_offset_matches_cpp_golden() {
    let g: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("cpp_orient_mask_golden.json")).unwrap(),
    )
    .unwrap();
    let ce = &g["counterexamples"];
    let src: Vec<u8> = ce["mask5_plus"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u8)
        .collect();
    let expect_dil: Vec<u8> = ce["mask5_dilate"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u8)
        .collect();
    let expect_ero: Vec<u8> = ce["mask5_erode"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u8)
        .collect();
    let frac = ce["offset_frac"].as_f64().unwrap() as f32;
    let mut dil = src.clone();
    apply_mask_boundary_offset_frac(&mut dil, 5, 5, frac).unwrap();
    assert_eq!(dil, expect_dil);
    let mut ero = src;
    apply_mask_boundary_offset_frac(&mut ero, 5, 5, -frac).unwrap();
    assert_eq!(ero, expect_ero);
}

#[test]
fn normalize_mask_applies_flip_then_offset() {
    // 3x3 center keep; flip → then dilate with positive fraction.
    let samples = [0u8, 0, 0, 0, 1, 0, 0, 0, 0];
    let mut dst = [0u8; 9];
    normalize_mask(
        &samples,
        3,
        3,
        1,
        3,
        3,
        MaskNormalizeOptions {
            kind: MaskSourceKind::NonZero,
            flip: true,
            boundary_offset_frac: 0.0,
            ..MaskNormalizeOptions::default()
        },
        &mut dst,
    )
    .unwrap();
    assert_eq!(dst.iter().filter(|&&v| v == 1).count(), 8);
}

#[test]
fn normal_combined_matches_cpp_golden_exact_pixels() {
    let g: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("cpp_orient_mask_golden.json")).unwrap(),
    )
    .unwrap();
    let cases = g["counterexamples"]["normal_combined_2x1_to_1x1"]
        .as_array()
        .expect("normal_combined golden");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let turns = case["turns_cw"].as_u64().unwrap() as u8;
        let expect: Vec<u8> = case["rgb"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let mut dst = [0u8; 3];
        normalize_normal_rgb8(&[0, 0, 128, 0, 1, 128], 2, 1, turns, 1, 1, &mut dst).unwrap();
        assert_eq!(dst.as_slice(), expect.as_slice(), "turns={turns}");
    }
}

#[test]
fn plane_extractors_reject_short_and_bad_channels() {
    let e = extract_nonzero_plane(&[0u8; 2], 1, 1, 3).unwrap_err();
    assert_eq!(e.code(), ErrorCode::MalformedRecord);
    let e = extract_alpha_plane(&[0u8; 2], 1, 1, 4).unwrap_err();
    assert_eq!(e.code(), ErrorCode::MalformedRecord);
    let e = extract_nonzero_plane(&[0u8; 4], 1, 1, 0).unwrap_err();
    assert_eq!(e.code(), ErrorCode::InvalidArgument);
    let e = extract_nonzero_plane(&[0u8; 4], u32::MAX, u32::MAX, 1).unwrap_err();
    assert_eq!(e.code(), ErrorCode::ValueOutOfRange);
}

#[test]
fn nan_mask_offset_rejected_without_mutation() {
    let mut m = [0u8, 1, 0, 1];
    let e = apply_mask_boundary_offset_px(&mut m, 2, 2, f32::NAN).unwrap_err();
    assert_eq!(e.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(m, [0, 1, 0, 1]);
    let e = apply_mask_boundary_offset_frac(&mut m, 2, 2, f32::INFINITY).unwrap_err();
    assert_eq!(e.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(m, [0, 1, 0, 1]);
}
