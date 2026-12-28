#![cfg(target_os = "macos")]

use pensieve_engine::PackedGaussians;
use pensieve_gpu::{
    Gpu, OpacitySelectQuery, Source,
    opacity_select::{select_cpu, select_gpu, sigmoid},
    selection::{Bitmap, Operation},
};

fn model(logits: &[f32]) -> PackedGaussians {
    let mut transforms = Vec::with_capacity(logits.len() * 10);
    for row in 0..logits.len() {
        transforms.extend([row as f32, 0., 1., 1., 0., 0., 0., 0., 0., 0.]);
    }
    PackedGaussians::from_parts(
        logits.len(),
        1,
        transforms,
        vec![0.; logits.len() * 3],
        logits.to_vec(),
    )
    .unwrap()
}

#[test]
fn opacity_select_metal_matches_cpu_boundaries_and_bitmap_contract() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
    let gpu = Gpu::register(handles).unwrap();

    let logits = [
        -1000.0,
        -88.7,
        -20.0,
        0.0,
        20.0,
        88.7,
        1000.0,
        -f32::MAX,
        f32::MAX,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for &logit in &logits {
        let value = sigmoid(logit);
        assert!((0.0..=1.0).contains(&value));
    }
    assert_eq!(sigmoid(0.0), 0.5);
    assert_eq!(sigmoid(f32::NAN), 0.0);
    assert_eq!(sigmoid(f32::INFINITY), 1.0);
    assert_eq!(sigmoid(f32::NEG_INFINITY), 0.0);

    let parameters = model(&logits);
    let visible = vec![true; logits.len()];
    for query in [
        OpacitySelectQuery::new(0.0, 1.0),
        OpacitySelectQuery::new(0.5, 0.5),
        OpacitySelectQuery::new(0.0, 0.0000001),
        OpacitySelectQuery::new(0.9999999, 1.0),
        OpacitySelectQuery::new(0.25, 0.75),
    ] {
        let cpu = select_cpu(&parameters, &visible, query).unwrap();
        let device = select_gpu(&gpu, &parameters, &visible, query).unwrap();
        assert_eq!(device.words(), cpu.words(), "query={query:?}");
        assert_eq!(device.replay(), cpu.replay());
    }

    for &logit in &logits {
        let value = sigmoid(logit);
        let query = OpacitySelectQuery::new(value, value);
        let cpu = select_cpu(&parameters, &visible, query).unwrap();
        let device = select_gpu(&gpu, &parameters, &visible, query).unwrap();
        assert_eq!(
            device.words(),
            cpu.words(),
            "exact opacity={value:?} logit={logit:?}"
        );
    }

    let rows = 4097;
    let large = model(&vec![0.0; rows]);
    let mut large_visible = vec![true; rows];
    large_visible[7] = false;
    large_visible[4096] = false;
    let query = OpacitySelectQuery::new(0.5, 0.5);
    let cpu = select_cpu(&large, &large_visible, query).unwrap();
    let device = select_gpu(&gpu, &large, &large_visible, query).unwrap();
    assert_eq!(device.words(), cpu.words());
    assert_eq!(device.words().len(), 129);
    assert_eq!(device.words().last().copied().unwrap() & !1, 0);

    let words = vec![u32::MAX; rows.div_ceil(32)];
    let empty = vec![0; words.len()];
    let selected = Bitmap::combine(&gpu, rows as u32, None, Operation::Replace, &words).unwrap();
    let before = selected.read_words(&gpu).unwrap();
    assert_eq!(before.last().copied().unwrap() & !1, 0);
    for (op, operand, expected) in [
        (Operation::Union, &empty, before.clone()),
        (Operation::Subtract, &words, vec![0; words.len()]),
        (Operation::Intersect, &empty, vec![0; words.len()]),
        (Operation::Clear, &empty, vec![0; words.len()]),
    ] {
        let next = Bitmap::combine(&gpu, rows as u32, Some(&selected), op, operand).unwrap();
        let actual = next.read_words(&gpu).unwrap();
        assert_eq!(actual, expected, "op={op:?}");
    }

    let prior = gpu.ledger().snapshot();
    for query in [
        OpacitySelectQuery::new(-0.01, 0.5),
        OpacitySelectQuery::new(0.5, 1.01),
        OpacitySelectQuery::new(0.6, 0.5),
        OpacitySelectQuery::new(f32::NAN, 1.0),
        OpacitySelectQuery::new(0.0, f32::INFINITY),
    ] {
        assert!(select_gpu(&gpu, &parameters, &visible, query).is_err());
    }
    assert_eq!(gpu.ledger().snapshot(), prior);

    drop(selected);
    drop(gpu);
    let ledger = pensieve_gpu::Gpu::global_ledger().unwrap().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
}
