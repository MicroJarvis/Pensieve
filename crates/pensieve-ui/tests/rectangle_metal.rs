#![cfg(target_os = "macos")]
#[path = "support/selection.rs"]
mod support;

use egui::Event;
use pensieve_editor::selection::{
    Operation::*,
    PickingMode::{self, *},
};
use pensieve_engine::PackedGaussians;
use pensieve_scene::{AssetPoints, EditMasks, Mask};
use pensieve_ui::selection::{ClickAction, ClickRecord};
use pensieve_viewport::{click::PixelRect, picking::PickInstance};
use std::collections::BTreeMap;
use support::*;

// Construct points from known center pixels, independently of viewport or
// Brush projection. The pinhole has f=128 and principal point (64.5,64.5).
#[derive(Clone, Copy)]
struct Sample(i32, i32, f32, f32);

fn fixture() -> Vec<Sample> {
    let mut rows = vec![
        Sample(64, 64, 3., 4f32.ln()),
        Sample(64, 64, 2., -9f32.ln()),
        Sample(128, 64, 2., 2.),
        Sample(192, 64, 2., 2.),
        Sample(64, 64, -2., 10.),
        Sample(64, 64, 0.05, 10.),
        Sample(64, 64, 20., 10.),
        Sample(160, 96, 2., 10.),
        Sample(160, 96, 2.5, 10.),
        Sample(160, 96, 3., 2.),
        Sample(96, 96, 2., -7.),
        Sample(220, 64, 2., -4.1846),
        Sample(0, 0, 2., 2.),
        Sample(383, 191, 2., 2.),
        Sample(-1, 0, 2., 2.),
        Sample(384, 191, 2., 2.),
        Sample(383, 192, 2., 2.),
        Sample(128, -1, 2., 2.),
    ];
    // The strongest contribution comes after 68 eligible foreground rows.
    rows.extend(
        (0..69).map(|i| Sample(256, 96, 2. + i as f32 / 32., if i == 68 { 2. } else { -5. })),
    );
    rows
}

fn model(rows: &[Sample]) -> PackedGaussians {
    let transforms = rows
        .iter()
        .flat_map(|&Sample(x, y, z, _)| {
            let scale = if x == 220 { -10. } else { -4. };
            [
                (x - 64) as f32 * z / 128.,
                (y - 64) as f32 * z / 128.,
                z,
                1.,
                0.,
                0.,
                0.,
                scale,
                scale,
                scale,
            ]
        })
        .collect();
    PackedGaussians::from_parts(
        rows.len(),
        1,
        transforms,
        vec![0.; 3 * rows.len()],
        rows.iter().map(|p| p.3).collect(),
    )
    .unwrap()
}

// On these exact centers the Gaussian exponent is zero. Composite the full
// stack analytically in f64, with neither a slot nor a rectangle-area budget.
fn reference(rows: &[Sample], [x0, y0, x1, y1]: [i32; 4], mode: PickingMode) -> Vec<u64> {
    let mut stacks = BTreeMap::new();
    for (i, &Sample(x, y, z, logit)) in rows.iter().enumerate() {
        if (x0..x1).contains(&x) && (y0..y1).contains(&y) && (0.1..=10.).contains(&z) {
            stacks
                .entry((x, y))
                .or_insert_with(Vec::new)
                .push((z, i as u64 + 1, logit));
        }
    }
    let mut ids = vec![];
    for mut stack in stacks.into_values() {
        stack.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut t = 1.;
        let mut best = None;
        for (_, id, logit) in stack {
            if mode == Through {
                ids.push(id);
                continue;
            }
            let alpha = (1. / (1. + (-f64::from(logit)).exp())).min(0.999);
            if alpha < 1. / 255. {
                continue;
            }
            let contribution = t * alpha;
            t *= 1. - alpha;
            if t <= 1e-4 {
                break;
            }
            if contribution >= 1. / 255. && best.is_none_or(|(c, _)| contribution > c) {
                best = Some((contribution, id));
                if mode == VisibleOnly {
                    break;
                }
            }
        }
        if let Some((_, id)) = best {
            ids.push(id)
        }
    }
    ids.sort_unstable();
    ids
}

impl Harness {
    fn drag(&mut self, a: [f32; 2], b: [f32; 2], ids: &[u64]) -> ClickRecord {
        self.ready();
        let a = self.pos(a[0], a[1]);
        let b = self.pos(b[0], b[1]);
        self.draw(vec![Event::PointerMoved(a), button(a, true)])
            .unwrap();
        let (_, frame) = self
            .draw(vec![Event::PointerMoved(b), button(b, false)])
            .unwrap();
        let record = self.tool.last_record().unwrap().clone();
        assert_eq!(record.frame.rendered_camera(), Some(frame.unwrap().id()));
        assert_eq!(record.instance, self.node);
        let ClickAction::Rectangle {
            first,
            second,
            rect,
            mode,
            operation,
        } = record.action
        else {
            panic!()
        };
        assert_eq!(first, [a.x, a.y]);
        assert_eq!(second, [b.x, b.y]);
        self.assert_ids(self.node, ids);
        self.tool.replay(&self.gpu, &self.brush, &record).unwrap();
        assert_eq!(self.tool.last_record(), Some(&record));
        self.assert_ids(self.node, ids);
        println!(
            "rectangle dpi={} {rect:?} {mode:?} {operation:?} ids={ids:?} replay=equal",
            self.scale
        );
        record
    }
}

fn regions(h: &mut Harness, rows: &[Sample]) {
    h.control("Rectangle");
    for (text, mode) in [
        ("Visible", VisibleOnly),
        ("Dominant", Dominant),
        ("Through", Through),
    ] {
        h.control(text);
        for (a, b, bounds) in [
            ([0., 0.], [384., 192.], [0, 0, 384, 192]),
            ([0., 0.], [192., 192.], [0, 0, 192, 192]),
            ([-20., -30.], [402., 200.], [0, 0, 384, 192]),
            ([-20., -30.], [5., 5.], [0, 0, 5, 5]),
            ([378., 186.], [384., 192.], [378, 186, 384, 192]),
            ([378., 186.], [402., 200.], [378, 186, 384, 192]),
            ([60., 60.], [132., 68.], [60, 60, 132, 68]),
            ([55., 55.], [75., 75.], [55, 55, 75, 75]),
            ([60., 60.], [68., 68.], [60, 60, 68, 68]),
            ([158., 94.], [162., 98.], [158, 94, 162, 98]),
            ([92., 92.], [100., 100.], [92, 92, 100, 100]),
            ([216.2, 60.2], [220.9, 64.9], [216, 60, 221, 65]),
            ([220.2, 64.2], [220.8, 64.8], [220, 64, 221, 65]),
            ([255., 95.], [257., 97.], [255, 95, 257, 97]),
            // A nearby footprint extends into this box but its center is outside.
            ([65., 64.], [66., 65.], [65, 64, 66, 65]),
        ] {
            let expected = reference(rows, bounds, mode);
            let [x, y, x1, y1] = bounds.map(|v| v as u32);
            let c = [a[0], b[1]];
            let d = [b[0], a[1]];
            for (start, end) in [(a, b), (b, a), (c, d), (d, c)] {
                let r = h.drag(start, end, &expected);
                let ClickAction::Rectangle {
                    rect,
                    mode: actual,
                    operation,
                    ..
                } = r.action
                else {
                    unreachable!()
                };
                assert_eq!(actual, mode);
                assert_eq!(operation, Replace);
                assert_eq!(
                    rect,
                    PixelRect {
                        origin: [x, y],
                        extent: [x1 - x, y1 - y]
                    }
                );
            }
        }
    }
}

fn operations(h: &mut Harness) {
    h.control("Visible");
    for (op, a, b, ids) in [
        ("Replace", [60., 60.], [68., 68.], &[2][..]),
        ("Union", [126., 60.], [132., 68.], &[2, 3]),
        ("Union", [30., 30.], [40., 40.], &[2, 3]),
        ("Subtract", [30., 30.], [40., 40.], &[2, 3]),
        ("Subtract", [60., 60.], [68., 68.], &[3]),
        ("Intersect", [60., 60.], [132., 68.], &[3]),
        ("Intersect", [30., 30.], [40., 40.], &[]),
        ("Replace", [60., 60.], [68., 68.], &[2]),
        ("Replace", [30., 30.], [40., 40.], &[]),
    ] {
        h.control(op);
        h.drag(a, b, ids);
    }
    h.node = B;
    h.drag([126., 60.], [132., 68.], &[3]);
    h.assert_ids(A, &[]);
    h.node = A;
    h.drag([60., 60.], [68., 68.], &[2]);
    h.control("Clear");
    assert_eq!(h.tool.last_record().unwrap().action, ClickAction::Clear);
    h.verify(&[]);
    h.assert_ids(B, &[3]);
}

fn rejections(h: &mut Harness) {
    let record = h.drag([60., 60.], [68., 68.], &[2]);
    for (a, b) in [
        ([10., 10.], [10., 10.]),
        ([1.2, 1.], [1.2, 8.]),
        ([1., 1.2], [8., 1.2]),
        ([-30., -30.], [-10., -10.]),
    ] {
        for operation in [Replace, Intersect, Union, Subtract] {
            let mut bad = record.clone();
            bad.action = ClickAction::Rectangle {
                first: h.pos(a[0], a[1]).into(),
                second: h.pos(b[0], b[1]).into(),
                rect: PixelRect::EMPTY,
                mode: Through,
                operation,
            };
            h.reject(&bad, "empty geometry");
            assert_eq!(h.tool.last_record(), Some(&record));
        }
    }
    let mut bad = record.clone();
    if let ClickAction::Rectangle { rect, .. } = &mut bad.action {
        rect.origin[0] += 1;
    }
    h.reject(&bad, "tampered rectangle");
    let mut bad = record.clone();
    if let ClickAction::Rectangle { operation, .. } = &mut bad.action {
        *operation = Clear;
    }
    h.reject(&bad, "invalid operation");
    let mut bad = record.clone();
    bad.frame.snapshot.point_version.data += 1;
    h.reject(&bad, "data");
    let mut bad = record.clone();
    bad.frame.snapshot.point_version.topology += 1;
    h.reject(&bad, "topology");
    let mut bad = record.clone();
    bad.instance = B;
    h.reject(&bad, "other instance");
    // Exhaust the host scratch budget before projecting. A failed query
    // must never be interpreted as an empty selection or a partial result.
    let store = h.gpu.asset_store();
    let host = store.cpu_ledger();
    let guard = host
        .reserve(host.budget().bytes() - host.snapshot().active)
        .unwrap();
    h.reject(&record, "host projection budget");
    drop(guard);
    h.verify(&[2]);
    h.reject(&record, "old frame");
    for (a, b) in [
        ([-8., -9.], [-1., -1.]),
        ([2.2, 1.], [2.2, 8.]),
        ([1., 4.4], [8., 4.4]),
    ] {
        let a = h.pos(a[0], a[1]);
        let b = h.pos(b[0], b[1]);
        let before = h.gpu.ledger().snapshot().create_calls;
        h.draw(vec![
            button(a, true),
            Event::PointerMoved(b),
            button(b, false),
        ])
        .unwrap();
        assert_eq!(h.gpu.ledger().snapshot().create_calls, before);
        assert_eq!(h.tool.last_record(), Some(&record));
        h.assert_ids(A, &[2]);
    }
    let latest = h.drag([60., 60.], [68., 68.], &[2]);
    h.tool.suspend();
    h.reject(&latest, "expired lease");
    h.verify(&[2]);
    let record = h.drag([60., 60.], [68., 68.], &[2]);
    h.size = SMALL;
    let ledger = h.gpu.ledger();
    let guard = ledger
        .reserve(ledger.budget().bytes() - ledger.snapshot().active)
        .unwrap();
    assert!(h.draw(vec![]).is_err());
    drop(guard);
    h.reject(&record, "failed render");
    assert!(h.draw(vec![]).unwrap().1.is_none());
    h.reject(&record, "pending render");
    h.verify(&[2]);
    h.assert_ids(B, &[3]);
}

fn hidden_stack(h: &Harness) {
    let camera = h.tool.last_record().unwrap().camera;
    let mut rows = vec![Sample(256, 96, 1., 10.)];
    rows.extend(fixture().into_iter().filter(|p| p.0 == 256));
    assert_eq!(rows.len(), 70);
    let mut masks = EditMasks::new(rows.len()).unwrap();
    masks.set_many(Mask::Visibility, &[0], false).unwrap();
    let points = AssetPoints::new(ASSET, model(&rows), masks, 1 << 40).unwrap();
    let input = PickInstance {
        node: A,
        version: points.version(),
        points: &points,
    };
    for mode in [VisibleOnly, Dominant, Through] {
        let rect = PixelRect {
            origin: [255, 95],
            extent: [2, 2],
        };
        let found = h
            .brush
            .pick_rectangle(&h.gpu, camera, rect, input, mode)
            .unwrap();
        let expected = reference(&rows[1..], [255, 95, 257, 97], mode);
        let ids: Vec<_> = expected
            .iter()
            .map(|&id| points.point_at(input.version, id as usize).unwrap())
            .collect();
        assert_eq!(found, ids);
        println!(
            "masked 70-row stack {mode:?} selected={} hidden=false",
            ids.len()
        );
    }
}

#[test]
fn headless_metal_rectangle_selection() {
    let mut rows = fixture();
    // More occupied cells than a workgroup, with gaps between them.
    rows.extend((0..100).map(|i| Sample(3 * i, 150, 2., 1.)));
    let mut h = Harness::new(&model(&rows));
    h.size = LARGE;
    h.scale = 1.25;
    regions(&mut h, &rows);
    hidden_stack(&h);
    for scale in [1., 1.5, 2., 2.5] {
        h.scale = scale;
        h.drag([132., 68.], [60., 60.], &[1, 2, 3]);
    }
    operations(&mut h);
    rejections(&mut h);
    h.finish();
}
