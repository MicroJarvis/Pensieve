#![cfg(target_os = "macos")]
#![allow(dead_code)]
#[path = "support/selection.rs"]
mod support;

use egui::Event;
use pensieve_editor::selection::{Operation, PickingMode};
use pensieve_engine::PackedGaussians;
use pensieve_ui::selection::{ClickAction, ClickRecord};
use support::{Harness, button};

#[derive(Clone, Copy)]
struct Sample(i32, i32, f32);

fn model(samples: &[Sample]) -> PackedGaussians {
    let transforms = samples
        .iter()
        .flat_map(|&Sample(x, y, z)| {
            [
                (x as f32 - 64.5) * z / 128.,
                (y as f32 - 64.5) * z / 128.,
                z,
                1.,
                0.,
                0.,
                0.,
                -4.,
                -4.,
                -4.,
            ]
        })
        .collect();
    PackedGaussians::from_parts(
        samples.len(),
        1,
        transforms,
        vec![0.; 3 * samples.len()],
        vec![2.; samples.len()],
    )
    .unwrap()
}

fn lasso(
    h: &mut Harness,
    path: &[[f32; 2]],
    mode: PickingMode,
    operation: Operation,
) -> ClickRecord {
    h.ready();
    let points: Vec<_> = path.iter().map(|&[x, y]| h.pos(x, y)).collect();
    let first = points[0];
    let last = *points.last().unwrap();
    let mut events = vec![Event::PointerMoved(first), button(first, true)];
    events.extend(points[1..].iter().copied().map(Event::PointerMoved));
    events.push(button(last, false));
    h.draw(events).unwrap();
    let record = h.tool.last_record().unwrap().clone();
    let ClickAction::Lasso {
        path: actual,
        mode: actual_mode,
        operation: actual_operation,
        ..
    } = &record.action
    else {
        panic!("expected lasso action");
    };
    assert_eq!(actual.len(), path.len());
    assert_eq!(*actual_mode, mode);
    assert_eq!(*actual_operation, operation);
    h.tool.replay(&h.gpu, &h.brush, &record).unwrap();
    record
}

#[test]
fn headless_metal_lasso_polygon_and_replay() {
    let mut samples = vec![
        Sample(60, 60, 2.),
        Sample(68, 60, 2.),
        Sample(68, 68, 2.),
        Sample(60, 68, 2.),
        Sample(96, 96, 2.),
        Sample(128, 64, 2.),
    ];
    samples.extend((0..68).map(|_| Sample(128, 64, 2.)));
    let mut h = Harness::new(&model(&samples));
    for mode in [
        PickingMode::VisibleOnly,
        PickingMode::Dominant,
        PickingMode::Through,
    ] {
        h.control(match mode {
            PickingMode::VisibleOnly => "Visible",
            PickingMode::Dominant => "Dominant",
            PickingMode::Through => "Through",
        });
        let record = lasso(
            &mut h,
            &[[55., 55.], [73., 55.], [73., 73.], [55., 73.]],
            mode,
            Operation::Replace,
        );
        assert_eq!(h.tool.last_record(), Some(&record));
        h.assert_ids(h.node, &[1, 2, 3, 4]);
    }
    let stack_ids: Vec<_> = (6..=74).collect();
    h.control("Through");
    h.control("Replace");
    lasso(
        &mut h,
        &[[120., 55.], [136., 55.], [136., 73.], [120., 73.]],
        PickingMode::Through,
        Operation::Replace,
    );
    h.assert_ids(h.node, &stack_ids);
    h.control("Visible");
    h.control("Replace");
    lasso(
        &mut h,
        &[[55., 55.], [73., 55.], [73., 73.], [55., 73.]],
        PickingMode::VisibleOnly,
        Operation::Replace,
    );
    h.assert_ids(h.node, &[1, 2, 3, 4]);
    h.control("Visible");
    h.control("Union");
    lasso(
        &mut h,
        &[[90., 90.], [102., 90.], [102., 102.], [90., 102.]],
        PickingMode::VisibleOnly,
        Operation::Union,
    );
    h.assert_ids(h.node, &[1, 2, 3, 4, 5]);
    h.control("Subtract");
    lasso(
        &mut h,
        &[[90., 90.], [102., 90.], [102., 102.], [90., 102.]],
        PickingMode::VisibleOnly,
        Operation::Subtract,
    );
    h.assert_ids(h.node, &[1, 2, 3, 4]);
    h.control("Union");
    lasso(
        &mut h,
        &[[200., 100.], [220., 100.], [220., 120.], [200., 120.]],
        PickingMode::VisibleOnly,
        Operation::Union,
    );
    h.assert_ids(h.node, &[1, 2, 3, 4]);
    h.control("Intersect");
    lasso(
        &mut h,
        &[[200., 100.], [220., 100.], [220., 120.], [200., 120.]],
        PickingMode::VisibleOnly,
        Operation::Intersect,
    );
    h.assert_ids(h.node, &[]);
    h.control("Replace");
    let valid = lasso(
        &mut h,
        &[[55., 55.], [73., 55.], [73., 73.], [55., 73.]],
        PickingMode::VisibleOnly,
        Operation::Replace,
    );
    let mut invalid = valid.clone();
    invalid.action = ClickAction::Lasso {
        path: vec![
            h.pos(10., 10.).into(),
            h.pos(20., 20.).into(),
            h.pos(30., 30.).into(),
        ],
        polygon: pensieve_viewport::click::PixelPolygon {
            vertices: vec![[10., 10.], [20., 20.], [30., 30.]],
        },
        mode: PickingMode::Through,
        operation: Operation::Replace,
    };
    assert!(h.tool.replay(&h.gpu, &h.brush, &invalid).is_err());
    h.finish();
}
