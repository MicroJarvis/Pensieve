#![cfg(target_os = "macos")]

use pensieve_engine::PackedGaussians;
use pensieve_gpu::{
    Gpu, OpacitySelectError, OpacitySelectQuery, Source,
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

fn boundaries(gpu: &Gpu) {
    let logits = [
        -1000.,
        -88.7,
        -20.,
        0.,
        20.,
        88.7,
        1000.,
        -f32::MAX,
        f32::MAX,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.,
        f32::from_bits(0xff80_0001),
    ];
    for &x in &logits {
        assert!((0.0..=1.0).contains(&sigmoid(x)));
    }
    let input = model(&logits);
    let visible = [true; 14];
    let check = |min, max, expected| {
        let query = OpacitySelectQuery::new(min, max);
        let cpu = select_cpu(&input, &visible, query).unwrap();
        let device = select_gpu(gpu, &input, &visible, query).unwrap();
        eprintln!(
            "range [{:08x},{:08x}] cpu={:x?} gpu={:x?} expected={expected:x}",
            min.to_bits(),
            max.to_bits(),
            cpu.words(),
            device.words()
        );
        assert_eq!(cpu.words(), [expected], "{query:?}");
        assert_eq!(device, cpu, "{query:?}");
        assert_eq!(
            (device.replay().min_bits, device.replay().max_bits),
            (min.to_bits(), max.to_bits())
        );
    };
    let zero = (1 << 0) | (1 << 1) | (1 << 7) | (1 << 9) | (1 << 11) | (1 << 13);
    let half = (1 << 3) | (1 << 12);
    let one = (1 << 4) | (1 << 5) | (1 << 6) | (1 << 8) | (1 << 10);
    for (min, max) in [(0., 0.), (-0., 0.), (0., -0.), (-0., -0.)] {
        check(min, max, zero);
    }
    check(-0., 1., (1 << 14) - 1);
    check(0., 1e-7, zero | 4);
    check(0.999_999_9, 1., one);
    check(0.25, 0.75, half);
    check(0.5, 0.5, half);
    check(1., 1., one);
    for (value, mask) in [(0.0_f32, zero), (sigmoid(-20.), 4), (0.5, half), (1., one)] {
        for offset in [-5_i32, -4, -1, 0, 1, 4, 5] {
            if let Some(bits) = value.to_bits().checked_add_signed(offset)
                && bits <= 1.0_f32.to_bits()
            {
                let target = f32::from_bits(bits);
                check(target, target, if offset.abs() <= 4 { mask } else { 0 });
            }
        }
    }
}

#[test]
fn opacity_select_metal_matches_cpu_boundaries_and_bitmap_contract() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
    let gpu = Gpu::register(handles).unwrap();
    boundaries(&gpu);

    // Exercise both native comparisons and logit tie-breaking around the
    // normal/subnormal transition, the rounded denominator, and saturation.
    for x in [
        -87.33655_f32,
        -80.,
        -20.,
        -0.69314736,
        -0.1,
        0.1,
        2.,
        16.63553,
    ] {
        let logits: Vec<_> = (-512..=512)
            .map(|i| f32::from_bits(x.to_bits().checked_add_signed(i).unwrap()))
            .collect();
        let parameters = model(&logits);
        let visible = vec![true; logits.len()];
        let target = sigmoid(x);
        for query in [
            OpacitySelectQuery::new(0., target),
            OpacitySelectQuery::new(target, 1.),
            OpacitySelectQuery::new(target, target),
        ] {
            let cpu = select_cpu(&parameters, &visible, query).unwrap();
            let device = select_gpu(&gpu, &parameters, &visible, query).unwrap();
            assert_eq!(device, cpu, "x={x} query={query:?}");
        }
        eprintln!("logit={x} nearby_rows=1025 lower/upper/singleton diff=0");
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
    for (min, max) in [(-0.01, 0.5), (0.5, 1.01), (0.6, 0.5)].into_iter().chain(
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .into_iter()
            .flat_map(|bad| [(bad, 1.), (0., bad), (bad, bad)]),
    ) {
        let query = OpacitySelectQuery::new(min, max);
        let expected = OpacitySelectError::InvalidInterval;
        assert_eq!(select_cpu(&large, &large_visible, query), Err(expected));
        let error = select_gpu(&gpu, &large, &large_visible, query).unwrap_err();
        assert_eq!(error.downcast_ref::<OpacitySelectError>(), Some(&expected));
    }
    assert_eq!(gpu.ledger().snapshot(), prior);

    eprintln!("invalid intervals=12 CPU/GPU InvalidInterval delta_creates=0");
    drop(selected);
    drop(gpu);
    let ledger = pensieve_gpu::Gpu::global_ledger().unwrap().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
    eprintln!("GPU released {ledger:?}");
}
