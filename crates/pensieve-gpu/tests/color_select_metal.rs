#![cfg(target_os = "macos")]

use pensieve_engine::PackedGaussians;
use pensieve_gpu::{
    ColorDistance, ColorSelectQuery, ColorSpace, Gpu, ShEvaluation, Source,
    color_select::{select_cpu, select_gpu},
    selection::{Bitmap, Operation},
};

fn model(count: usize) -> PackedGaussians {
    let mut transforms = Vec::with_capacity(count * 10);
    let mut sh = Vec::with_capacity(count * 16 * 3);
    let mut opacity = Vec::with_capacity(count);
    for row in 0..count {
        transforms.extend([row as f32 * 0.001, 0., 1., 1., 0., 0., 0., 0., 0., 0.]);
        let mut coeffs = [0.; 48];
        coeffs[..3].copy_from_slice(&[0.5 / 0.282_094_8; 3]);
        coeffs[3] = 0.05 * (row % 3) as f32;
        coeffs[4] = -0.02;
        coeffs[8] = 0.07;
        sh.extend(coeffs);
        opacity.push(0.);
    }
    PackedGaussians::from_parts(count, 16, transforms, sh, opacity).unwrap()
}

fn boundary_model() -> PackedGaussians {
    let mut transforms = Vec::new();
    let mut sh = Vec::new();
    let mut opacity = Vec::new();
    for delta in [0., 0.01, 0.02] {
        transforms.extend([0., 0., 1., 1., 0., 0., 0., 0., 0., 0.]);
        sh.extend([(delta / 0.282_094_8), 0., 0.]);
        opacity.push(0.);
    }
    PackedGaussians::from_parts(3, 1, transforms, sh, opacity).unwrap()
}

#[test]
fn color_select_gpu_matches_cpu_and_replays() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
    let gpu = Gpu::register(handles).unwrap();
    let model = model(4097);
    let mut visible = vec![true; model.len()];
    visible[7] = false;
    visible[4096] = false;
    for color_space in [ColorSpace::LinearRgb, ColorSpace::Srgb] {
        for sh in [
            ShEvaluation::DcOnly,
            ShEvaluation::Degree0,
            ShEvaluation::Degree1,
            ShEvaluation::Degree2,
            ShEvaluation::Degree3,
        ] {
            let query = ColorSelectQuery {
                target: [0.5, 0.5, 0.5],
                threshold: 0.15,
                color_space,
                distance: ColorDistance::Euclidean,
                sh,
                camera_pos: [0., 0., 0.],
            };
            let cpu = select_cpu(&model, &visible, query).unwrap();
            let gpu_result = select_gpu(&gpu, &model, &visible, query).unwrap();
            assert_eq!(gpu_result.words(), cpu.words());
            assert_eq!(gpu_result.replay(), cpu.replay());
            let second = select_gpu(&gpu, &model, &visible, query).unwrap();
            assert_eq!(second.replay(), gpu_result.replay());
        }
    }
    let before = gpu.ledger().snapshot();
    let bad = ColorSelectQuery::new(
        [f32::NAN; 3],
        0.,
        ColorSpace::LinearRgb,
        ShEvaluation::Degree0,
        [0.; 3],
    );
    assert!(select_gpu(&gpu, &model, &visible, bad).is_err());
    assert_eq!(gpu.ledger().snapshot(), before);

    let boundaries = boundary_model();
    let boundary_visible = vec![true; boundaries.len()];
    let boundary_query = ColorSelectQuery::new(
        [0.5, 0.5, 0.5],
        0.01,
        ColorSpace::LinearRgb,
        ShEvaluation::DcOnly,
        [0., 0., 0.],
    );
    let boundary_cpu = select_cpu(&boundaries, &boundary_visible, boundary_query).unwrap();
    let boundary_gpu = select_gpu(&gpu, &boundaries, &boundary_visible, boundary_query).unwrap();
    assert_eq!(boundary_cpu.words(), &[0b011]);
    assert_eq!(boundary_gpu.words(), boundary_cpu.words());
    let exact = select_cpu(
        &boundaries,
        &boundary_visible,
        ColorSelectQuery::new(
            [0.5, 0.5, 0.5],
            0.,
            ColorSpace::LinearRgb,
            ShEvaluation::DcOnly,
            [0., 0., 0.],
        ),
    )
    .unwrap();
    assert_eq!(exact.words(), &[1]);

    let camera_a = ColorSelectQuery::new(
        [1., 1., 1.],
        0.01,
        ColorSpace::LinearRgb,
        ShEvaluation::Degree1,
        [0., 0., 0.],
    );
    let camera_b = ColorSelectQuery::new(
        [1., 1., 1.],
        0.01,
        ColorSpace::LinearRgb,
        ShEvaluation::Degree1,
        [0., 0., 2.],
    );
    let camera_a_cpu = select_cpu(&model, &visible, camera_a).unwrap();
    let camera_b_cpu = select_cpu(&model, &visible, camera_b).unwrap();
    assert_ne!(camera_a_cpu.words(), camera_b_cpu.words());
    assert_eq!(
        select_gpu(&gpu, &model, &visible, camera_a)
            .unwrap()
            .words(),
        camera_a_cpu.words()
    );
    assert_eq!(
        select_gpu(&gpu, &model, &visible, camera_b)
            .unwrap()
            .words(),
        camera_b_cpu.words()
    );

    let words = vec![u32::MAX; model.len().div_ceil(32)];
    let empty = vec![0; words.len()];
    let selected =
        Bitmap::combine(&gpu, model.len() as u32, None, Operation::Replace, &words).unwrap();
    assert_eq!(selected.count(), model.len() as u32);
    let union = Bitmap::combine(
        &gpu,
        model.len() as u32,
        Some(&selected),
        Operation::Union,
        &empty,
    )
    .unwrap();
    assert_eq!(union.read_words(&gpu).unwrap().last().unwrap() & !1, 0);
    let subtract = Bitmap::combine(
        &gpu,
        model.len() as u32,
        Some(&union),
        Operation::Subtract,
        &words,
    )
    .unwrap();
    assert_eq!(subtract.count(), 0);
    let intersect = Bitmap::combine(
        &gpu,
        model.len() as u32,
        Some(&selected),
        Operation::Intersect,
        &empty,
    )
    .unwrap();
    assert_eq!(intersect.count(), 0);
    let clear = Bitmap::combine(
        &gpu,
        model.len() as u32,
        Some(&selected),
        Operation::Clear,
        &empty,
    )
    .unwrap();
    assert_eq!(clear.count(), 0);
    drop(clear);
    drop(intersect);
    drop(subtract);
    drop(union);
    drop(selected);
    gpu.handles().wait(None).unwrap();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    assert_eq!((host.active, host.reserved), (0, 0));
    drop(gpu);
    let after = pensieve_gpu::Gpu::global_ledger().unwrap().snapshot();
    assert_eq!((after.active, after.reserved), (0, 0));
    eprintln!("color select GPU active=0 reserved=0 host_active=0 host_reserved=0");
}
