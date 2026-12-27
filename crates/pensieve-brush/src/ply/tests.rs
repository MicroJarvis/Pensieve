//! Project-authored PLYs only. Feed the original bytes independently to
//! upstream, then compare both readers to analytic per-channel values.
use super::*;
use pensieve_engine::LayoutError;
use pensieve_io::ply::{BATCH_ROWS, Import, PlyAssets, PlyError, Problem};
use pensieve_io::ply_export::{PlyExportOptions, decorate_ply};
use pensieve_scene::{
    AssetId, AssetPoints, EditMasks, Mask, PointAttributes, PointError, PointRef, PointSnapshot,
    PointVersion, StablePointId,
};
use std::io::Write;
use std::{collections::BTreeMap, fs, process::Command};
use tempfile::tempdir;

const A: AssetId = AssetId(4);
const B: AssetId = AssetId(5);
const ASCII: &str = "ascii";
const BINARY: &str = "binary_little_endian";
// Deliberately interleave fields and reverse the wire order of f_rest.
const BASE: [&str; 17] = [
    "z", "rot_2", "opacity", "scale_0", "f_dc_2", "rot_0", "nx", "y", "scale_2", "nz", "rot_1",
    "f_dc_0", "ny", "scale_1", "x", "f_dc_1", "rot_3",
];

fn header(format: &str, n: usize, k: usize) -> String {
    let mut s = format!("ply\nformat {format} 1.0\ncomment Vertical axis: z\nelement vertex {n}\n");
    for name in BASE {
        s.push_str(&format!("property float {name}\n"));
    }
    for i in (0..3 * (k - 1)).rev() {
        s.push_str(&format!("property float f_rest_{i}\n"));
    }
    s + "end_header\n"
}

fn fixture(format: &str, n: usize, k: usize) -> Vec<u8> {
    let mut bytes = header(format, n, k).into_bytes();
    for i in 0..n {
        let p = i as f32;
        let base = [
            3.5 + p,
            -0.75,
            -7.25 + p,
            -2.0,
            30.0 + p,
            1.5,
            0.0,
            -2.0 - p,
            -0.0,
            1.0,
            0.25,
            10.0 + p,
            0.0,
            0.5,
            1.0 + p,
            20.0 + p,
            -1.25,
        ];
        let rest = (0..3 * (k - 1)).rev().map(|j| p * 128.0 + j as f32 + 0.5);
        for x in base.into_iter().chain(rest) {
            if format == ASCII {
                write!(bytes, "{x} ").unwrap();
            } else {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        if format == ASCII {
            bytes.push(b'\n');
        }
    }
    bytes
}

fn bits(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.to_bits(), y.to_bits(), "{x} vs {y}");
    }
}

#[test]
fn brush_serde_export_reimports_through_the_project_ply_chain() {
    let n = 2;
    let parameters = PackedGaussians::from_parts(
        n,
        4,
        vec![
            1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, -1.0, -2.0, -3.0, -4.0, 5.0, -6.0, 0.5, 0.5, 0.5,
            0.5, 0.1, 0.2, 0.3,
        ],
        (0..n * 4 * 3).map(|i| i as f32 * 0.125).collect(),
        vec![-0.25, 0.75],
    )
    .unwrap();
    let snapshot = PointSnapshot {
        version: PointVersion {
            asset: A,
            topology: 2,
            data: 9,
        },
        last_issued: n as u64,
        ids: vec![StablePointId(1), StablePointId(2)],
        parents: vec![None; n],
        attributes: vec![
            PointAttributes {
                local: 0,
                overrides: BTreeMap::new()
            };
            n
        ],
        masks: EditMasks::new(n).unwrap(),
        parameters,
    };
    let options = PlyExportOptions {
        units_per_meter: 2.0,
        ..Default::default()
    };
    let bytes = decorate_ply(encode_snapshot(&snapshot, options), &snapshot, options).unwrap();
    let mut assets = PlyAssets::default();
    assets.import(Import::New(A), &bytes, &BrushPly).unwrap();
    let model = assets.get(A).unwrap().parameters();
    assert_eq!(model.len(), n);
    bits(&model.transforms()[..6], &[2.0, 4.0, 6.0, 1.0, 0.0, 0.0]);
    bits(model.opacity_logits(), &[-0.25, 0.75]);
    bits(&model.sh()[..12], &snapshot.parameters.sh()[..12]);
    let header = String::from_utf8_lossy(&bytes);
    assert!(header.contains("Pensieve exact training resume: forbidden"));
    assert!(header.contains("Pensieve external fields lost:"));
}

#[cfg(target_os = "macos")]
#[test]
fn default_public_exports_roundtrip_on_existing_metal() {
    if std::env::var_os("PENSIEVE_PLY_PUBLIC_EXPORT_CHILD").is_none() {
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "ply::tests::default_public_exports_roundtrip_on_existing_metal",
                "--nocapture",
            ])
            .env("PENSIEVE_PLY_PUBLIC_EXPORT_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success(), "public PLY export child failed");
        return;
    }

    let (_handles, _ui, gpu) = crate::display::setup();
    let (viewer, _preview) = BrushViewer::attach(&gpu).unwrap();
    let n = 2;
    let parameters = PackedGaussians::from_parts(
        n,
        4,
        vec![
            1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, -1.0, -2.0, -3.0, 0.5, -1.0, 0.5, 0.5, 0.5, 0.5,
            0.1, 0.2, 0.3, 0.4,
        ],
        (0..n * 4 * 3).map(|i| i as f32 * 0.125).collect(),
        vec![-0.25, 0.75],
    )
    .unwrap();
    let snapshot = PointSnapshot {
        version: PointVersion {
            asset: A,
            topology: 2,
            data: 9,
        },
        last_issued: n as u64,
        ids: vec![StablePointId(1), StablePointId(2)],
        parents: vec![None; n],
        attributes: vec![PointAttributes::default(); n],
        masks: EditMasks::new(n).unwrap(),
        parameters,
    };
    let options = PlyExportOptions {
        units_per_meter: 2.0,
        ..Default::default()
    };
    let dir = tempdir().unwrap();
    let direct_path = dir.path().join("direct.ply");
    let token = pensieve_core::Cancellation::default();
    let direct_report = viewer
        .export_ply(&snapshot, &direct_path, options, &token)
        .unwrap();
    assert_eq!(direct_report.points, n);
    let direct_bytes = fs::read(&direct_path).unwrap();

    let points = AssetPoints::fresh(A, snapshot.parameters.clone()).unwrap();
    let asset_path = dir.path().join("asset.ply");
    let asset_report = viewer
        .export_asset(&points, points.version(), &asset_path, options, &token)
        .unwrap();
    assert_eq!(asset_report.points, n);
    let asset_bytes = fs::read(&asset_path).unwrap();

    for bytes in [direct_bytes, asset_bytes] {
        let mut assets = PlyAssets::default();
        let version = assets.import(Import::New(A), &bytes, &BrushPly).unwrap();
        let model = assets.get(A).unwrap().parameters();
        assert_eq!(version, assets.get(A).unwrap().version());
        assert_eq!(model.len(), n);
        bits(&model.transforms()[..6], &[2.0, 4.0, 6.0, 1.0, 0.0, 0.0]);
        bits(model.opacity_logits(), &[-0.25, 0.75]);
        bits(model.sh(), snapshot.parameters.sh());
    }
}

#[test]
fn original_ply_and_brush_agree_with_every_reference_field() {
    for format in [ASCII, BINARY] {
        for (k, n) in [(1, 31), (4, 32), (9, 33), (16, BATCH_ROWS + 1), (25, 2)] {
            let bytes = fixture(format, n, k);
            let raw =
                pollster::block_on(brush_serde::import::load_splat_from_ply(&bytes[..], None))
                    .unwrap();
            assert_eq!(raw.meta.total_splats as usize, n);
            assert_eq!(raw.meta.up_axis, Some(glam::Vec3::NEG_Z));
            let raw = raw.data;
            assert_eq!(raw.num_splats(), n);
            let mut assets = PlyAssets::default();
            let v = assets.import(Import::New(A), &bytes, &BrushPly).unwrap();
            let asset = assets.get(A).unwrap();
            let model = asset.parameters();
            assert_eq!((model.len(), model.sh_count()), (n, k));
            assert_eq!(asset.last_issued(), n as u64);
            assert_eq!(model.transforms().len(), 10 * n);
            assert_eq!(model.sh().len(), 3 * k * n);
            assert_eq!(model.opacity_logits().len(), n);
            bits(model.sh(), raw.sh_coeffs.as_ref().unwrap());
            bits(model.opacity_logits(), raw.raw_opacities.as_ref().unwrap());
            for i in 0..n {
                let p = i as f32;
                let row = model.point(i).unwrap();
                let point = asset.point_at(v, i).unwrap();
                assert_eq!(point.id, StablePointId(i as u64 + 1));
                assert_eq!(asset.index_of(point), Ok(i));
                bits(row.position, &raw.means[3 * i..][..3]);
                bits(
                    row.rotation_wxyz,
                    &raw.rotations.as_ref().unwrap()[4 * i..][..4],
                );
                bits(
                    row.log_scale,
                    &raw.log_scales.as_ref().unwrap()[3 * i..][..3],
                );
                bits(
                    &model.transforms()[10 * i..][..10],
                    &[
                        1.0 + p,
                        -2.0 - p,
                        3.5 + p,
                        1.5,
                        0.25,
                        -0.75,
                        -1.25,
                        -2.0,
                        0.5,
                        -0.0,
                    ],
                );
                assert_eq!(row.opacity_logit, -7.25 + p);
                bits(&row.sh[0], &[10.0 + p, 20.0 + p, 30.0 + p]);
                for (j, rgb) in row.sh.iter().enumerate().skip(1) {
                    let r = p * 128.0 + j as f32 - 0.5;
                    let stride = (k - 1) as f32;
                    bits(rgb, &[r, r + stride, r + 2.0 * stride]);
                }
            }
            let masks = asset.masks();
            assert_eq!(masks.len(), n);
            assert_eq!(masks.words(Mask::Selection), vec![0; n.div_ceil(32)]);
            let mut visible = vec![u32::MAX; n.div_ceil(32)];
            if n % 32 != 0 {
                *visible.last_mut().unwrap() = (1 << (n % 32)) - 1;
            }
            assert_eq!(masks.words(Mask::Visibility), visible);
            println!("{format} n={n} k={k} raw Brush, packed FP32, IDs and mask words match");
        }
    }
}

fn reject(
    bytes: &[u8],
    field: &str,
    problem: Problem,
    line: Option<usize>,
    vertex: Option<usize>,
    byte: usize,
) {
    let mut assets = PlyAssets::default();
    assert_eq!(
        assets.import(Import::New(A), bytes, &BrushPly),
        Err(PlyError::Input {
            field: field.into(),
            byte,
            line,
            vertex,
            problem
        })
    );
    assert!(assets.get(A).is_none());
}

#[test]
fn strict_schema_reports_exact_header_locations() {
    use Problem::*;
    let h = header(BINARY, 1, 16);
    for name in BASE
        .into_iter()
        .filter(|s| !["nx", "ny", "nz"].contains(s))
        .chain(["f_rest_0", "f_rest_22", "f_rest_44"])
    {
        let input = h.replace(&format!("property float {name}\n"), "");
        reject(
            input.as_bytes(),
            name,
            Missing,
            Some(input.lines().count()),
            None,
            input.find("end_header").unwrap(),
        );
    }
    for (old, new, field, reason) in [
        (
            "binary_little_endian",
            "binary_big_endian",
            "format",
            UnsupportedEncoding,
        ),
        (
            "binary_little_endian",
            "ascii2",
            "format",
            UnsupportedEncoding,
        ),
        (
            "element vertex 1",
            "element vertex 0",
            "vertex",
            InvalidNumber,
        ),
        (
            "element vertex 1",
            "element vertex 4294967296",
            "vertex",
            InvalidNumber,
        ),
        ("element vertex 1", "element chunk 1", "chunk", Header),
        ("float rot_2", "double rot_2", "rot_2", UnsupportedType),
        ("float opacity", "uchar opacity", "opacity", UnsupportedType),
        ("float x", "list uchar int x", "x", UnsupportedType),
        ("float y", "float z", "z", Duplicate),
        ("float nx", "float red", "red", UnsupportedProperty),
        ("f_rest_44", "f_rest_72", "f_rest_72", UnsupportedProperty),
        ("f_rest_44", "f_rest_00", "f_rest_00", UnsupportedProperty),
        ("end_header", "element face 2", "face", Header),
    ] {
        let input = h.replacen(old, new, 1);
        let prefix = &h[..h.find(old).unwrap()];
        reject(
            input.as_bytes(),
            field,
            reason,
            Some(prefix.matches('\n').count() + 1),
            None,
            prefix.rfind('\n').unwrap() + 1,
        );
    }
    let cut = h.find("end_header").unwrap();
    reject(
        &h.as_bytes()[..cut + 5],
        "end_header",
        Truncated,
        Some(h.lines().count()),
        None,
        cut,
    );
    let input = header(ASCII, u32::MAX as usize, 1);
    reject(
        input.as_bytes(),
        "z",
        Truncated,
        Some(input.lines().count() + 1),
        Some(0),
        input.len(),
    );
}

#[test]
fn binary_errors_name_global_vertex_and_byte_across_batches() {
    let n = BATCH_ROWS + 1;
    let start = header(BINARY, n, 1).len();
    let mut bytes = fixture(BINARY, n, 1);
    for (i, j, x) in [
        (0, 0, f32::NAN),
        (BATCH_ROWS - 1, 2, f32::INFINITY),
        (BATCH_ROWS, 16, f32::NEG_INFINITY),
    ] {
        let byte = start + 4 * (BASE.len() * i + j);
        let saved = bytes[byte..byte + 4].to_vec();
        bytes[byte..byte + 4].copy_from_slice(&x.to_le_bytes());
        reject(&bytes, BASE[j], Problem::NonFinite, None, Some(i), byte);
        bytes[byte..byte + 4].copy_from_slice(&saved);
    }
    for removed in 1..=4 {
        reject(
            &bytes[..bytes.len() - removed],
            "rot_3",
            Problem::Truncated,
            None,
            Some(n - 1),
            bytes.len() - 4,
        );
    }
    bytes.push(0);
    reject(
        &bytes,
        "end_of_file",
        Problem::TrailingData,
        None,
        Some(n),
        bytes.len() - 1,
    );
}

#[test]
fn ascii_rows_do_not_borrow_from_the_next_vertex() {
    let h = header(ASCII, 2, 1);
    let line = h.lines().count() + 1;
    for (token, problem) in [
        ("NaN", Problem::NonFinite),
        ("+Inf", Problem::NonFinite),
        ("-Inf", Problem::NonFinite),
        ("1e90", Problem::NonFinite),
        ("?", Problem::InvalidNumber),
    ] {
        let start = format!("{h}3.5 -0.75  ");
        reject(
            format!("{start}{token}\n").as_bytes(),
            "opacity",
            problem,
            Some(line),
            Some(0),
            start.len(),
        );
    }
    reject(
        format!("{h}3 4\n5 6").as_bytes(),
        "opacity",
        Problem::Truncated,
        Some(line),
        Some(0),
        h.len() + 3,
    );
    let mut bytes = fixture(ASCII, 2, 1);
    bytes.pop();
    bytes.push(b'7');
    reject(
        &bytes,
        "vertex",
        Problem::TrailingData,
        Some(line + 1),
        Some(1),
        bytes.len() - 1,
    );
    let mut bytes = fixture(ASCII, 2, 1);
    bytes.extend_from_slice(b"\r\n \xff");
    reject(
        &bytes,
        "end_of_file",
        Problem::TrailingData,
        Some(line + 3),
        Some(2),
        bytes.len() - 1,
    );
}

#[test]
fn append_and_reimport_commit_once_after_a_clean_tail() {
    let mut assets = PlyAssets::default();
    let small = fixture(ASCII, 2, 1);
    let original = assets.import(Import::New(A), &small, &BrushPly).unwrap();
    assert_eq!(
        assets.import(Import::New(A), &small, &BrushPly),
        Err(PlyError::DuplicateAsset(A))
    );
    assert_eq!(
        assets
            .import(Import::New(B), &small, &BrushPly)
            .unwrap()
            .asset,
        B
    );
    let v = assets
        .import(Import::Append(original), &small, &BrushPly)
        .unwrap();
    assert_eq!((v.topology, v.data), (1, 1));
    let old = assets.get(A).unwrap().point_at(v, 3).unwrap();
    assert_eq!(old.id, StablePointId(4));
    assert_eq!(
        assets.import(Import::Reimport(original), &small, &BrushPly),
        Err(PlyError::Points(PointError::WrongVersion))
    );
    assert_eq!(
        assets.import(Import::Append(v), &fixture(BINARY, 1, 16), &BrushPly),
        Err(PlyError::Points(PointError::Layout(LayoutError::ShShape)))
    );
    let mut large = fixture(BINARY, BATCH_ROWS + 1, 1);
    large.push(0);
    for op in [Import::Append(v), Import::Reimport(v)] {
        for invalid in [&large[..], &large[..large.len() - 2]] {
            assert!(matches!(
                assets.import(op, invalid, &BrushPly),
                Err(PlyError::Input { .. })
            ));
            let a = assets.get(A).unwrap();
            assert_eq!(
                (a.version(), a.last_issued(), a.parameters().len()),
                (v, 4, 4)
            );
            assert_eq!(a.index_of(old), Ok(3));
            assert_eq!(a.masks().words(Mask::Visibility), &[15]);
            bits(
                a.parameters().opacity_logits(),
                &[-7.25, -6.25, -7.25, -6.25],
            );
        }
    }
    let next = assets
        .import(Import::Reimport(v), &fixture(BINARY, 1, 16), &BrushPly)
        .unwrap();
    assert_eq!((next.topology, next.data), (2, 2));
    let a = assets.get(A).unwrap();
    assert_eq!(a.index_of(old), Err(PointError::WrongVersion));
    assert_eq!(
        a.index_of(PointRef {
            version: next,
            ..old
        }),
        Err(PointError::UnknownId(old.id))
    );
    assert_eq!(a.point_at(next, 0).unwrap().id, StablePointId(5));
    let v = assets
        .import(Import::Append(next), &fixture(ASCII, 1, 16), &BrushPly)
        .unwrap();
    assert_eq!(
        assets.get(A).unwrap().point_at(v, 1).unwrap().id,
        StablePointId(6)
    );
    assert_eq!(assets.get(B).unwrap().last_issued(), 2);
}

#[test]
fn minimal_columns_crlf_and_final_ascii_token_without_lf() {
    let mut s = header(ASCII, 1, 1).replace("property float ", "property float32 ");
    for normal in ["nx", "ny", "nz"] {
        s = s.replace(&format!("property float32 {normal}\n"), "");
    }
    s.push_str("3.5 -0.75 -7.25 -2 30 1.5 -2 -0 0.25 10 0.5 1 20 -1.25");
    let mut assets = PlyAssets::default();
    assets
        .import(
            Import::New(A),
            s.replace('\n', "\r\n").as_bytes(),
            &BrushPly,
        )
        .unwrap();
    let row = assets.get(A).unwrap().parameters().point(0).unwrap();
    bits(row.rotation_wxyz, &[1.5, 0.25, -0.75, -1.25]);
    bits(row.log_scale, &[-2.0, 0.5, -0.0]);
}

#[test]
fn ascii_last_sh_field_reports_absolute_row_after_first_batch() {
    let n = BATCH_ROWS + 1;
    let mut bytes = fixture(ASCII, n, 16);
    let start = bytes[..bytes.len() - 2]
        .iter()
        .rposition(|&b| b == b' ')
        .unwrap()
        + 1;
    bytes.truncate(start);
    let line = Some(header(ASCII, n, 16).lines().count() + n);
    reject(
        &bytes,
        "f_rest_0",
        Problem::Truncated,
        line,
        Some(n - 1),
        start,
    );
    bytes.extend_from_slice(b"-inf\n");
    reject(
        &bytes,
        "f_rest_0",
        Problem::NonFinite,
        line,
        Some(n - 1),
        start,
    );
}
