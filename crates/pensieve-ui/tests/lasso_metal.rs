#![cfg(target_os = "macos")]
#![allow(dead_code)]
#[path = "support/selection.rs"]
mod support;

use egui::Event;
use pensieve_application::editing::{EditKind, EditScheduler};
use pensieve_editor::selection::{Operation, PickingMode};
use pensieve_engine::PackedGaussians;
use pensieve_scene::{
    EvaluatedScene,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_ui::selection::{ClickAction, ClickRecord};
use std::sync::Arc;
use support::{A, ASSET, Harness, SMALL, button};

#[derive(Clone, Copy)]
struct Sample(f32, f32, f32);

fn model(samples: &[Sample]) -> PackedGaussians {
    let transforms = samples
        .iter()
        .flat_map(|&Sample(x, y, z)| {
            [
                (x - 64.5) * z / 128.,
                (y - 64.5) * z / 128.,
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
        Sample(60., 60., 2.),
        Sample(68., 60., 2.),
        Sample(68., 68., 2.),
        Sample(60., 68., 2.),
        Sample(96., 96., 2.),
        Sample(128., 64., 2.),
    ];
    samples.extend((0..68).map(|_| Sample(128., 64., 2.)));
    samples.extend([
        Sample(240., 60., 2.),
        Sample(240., 100., 2.),
        Sample(240., 80., 2.),
        Sample(300., 60., 2.),
        Sample(84., 96., 2.),
        Sample(108., 96., 2.),
        Sample(96., 84., 2.),
    ]);
    samples.extend((0..5).map(|_| Sample(40.2, 40.5, 1.)));
    samples.push(Sample(40.8, 40.5, 2.));
    samples.extend([Sample(22., 24., 2.), Sample(30., 29., 2.)]);
    let mut h = Harness::new(&model(&samples));
    h.control("Lasso");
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
    h.control("Through");
    h.control("Replace");
    lasso(
        &mut h,
        &[[280., 120.], [200., 120.], [280., 40.], [200., 40.]],
        PickingMode::Through,
        Operation::Replace,
    );
    h.assert_ids(h.node, &[75, 76, 77]);
    let same_cell_path = [[40.5, 40.0], [41.5, 40.0], [41.5, 41.0], [40.5, 41.0]];
    for mode in [PickingMode::VisibleOnly, PickingMode::Dominant] {
        h.control(match mode {
            PickingMode::VisibleOnly => "Visible",
            PickingMode::Dominant => "Dominant",
            PickingMode::Through => unreachable!(),
        });
        h.control("Replace");
        lasso(&mut h, &same_cell_path, mode, Operation::Replace);
        h.assert_ids(h.node, &[]);
    }
    h.control("Through");
    h.control("Replace");
    lasso(
        &mut h,
        &same_cell_path,
        PickingMode::Through,
        Operation::Replace,
    );
    h.assert_ids(h.node, &[87]);
    let triangle = [[20.3, 20.7], [33.9, 31.1], [20.3, 31.1]];
    h.control("Through");
    h.control("Replace");
    lasso(&mut h, &triangle, PickingMode::Through, Operation::Replace);
    h.assert_ids(h.node, &[88, 89]);
    let mut reversed = triangle;
    reversed.reverse();
    h.control("Through");
    h.control("Replace");
    lasso(&mut h, &reversed, PickingMode::Through, Operation::Replace);
    h.assert_ids(h.node, &[88, 89]);
    let concave = [
        [80., 80.],
        [112., 80.],
        [112., 112.],
        [104., 112.],
        [104., 88.],
        [88., 88.],
        [88., 112.],
        [80., 112.],
    ];
    h.control("Through");
    h.control("Replace");
    lasso(&mut h, &concave, PickingMode::Through, Operation::Replace);
    h.assert_ids(h.node, &[79, 80, 81]);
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
    for scale in [1.25, 1.5, 2.0, 2.5] {
        h.scale = scale;
        h.control("Lasso");
        h.control("Through");
        h.control("Replace");
        lasso(
            &mut h,
            &[[200., 40.], [280., 40.], [200., 120.], [280., 120.]],
            PickingMode::Through,
            Operation::Replace,
        );
        h.assert_ids(h.node, &[75, 76, 77]);
    }
    h.control("Visible");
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
    for (name, raw) in [
        ("outside AABB", vec![[-60., 10.], [10., -60.], [-60., -60.]]),
        (
            "left boundary tangent",
            vec![[-20., 10.], [0., 10.], [0., 50.], [-20., 50.]],
        ),
        (
            "right boundary tangent",
            vec![[256., 10.], [276., 10.], [276., 50.], [256., 50.]],
        ),
    ] {
        let logical: Vec<_> = raw.iter().map(|&[x, y]| h.pos(x, y).into()).collect();
        let mut rejected = valid.clone();
        rejected.action = ClickAction::Lasso {
            path: logical,
            polygon: pensieve_viewport::click::PixelPolygon {
                vertices: raw.to_vec(),
            },
            mode: PickingMode::VisibleOnly,
            operation: Operation::Replace,
        };
        h.reject(&rejected, name);
    }
    h.node = support::B;
    h.control("Lasso");
    h.control("Visible");
    h.control("Replace");
    lasso(
        &mut h,
        &[[55., 55.], [73., 55.], [73., 73.], [55., 73.]],
        PickingMode::VisibleOnly,
        Operation::Replace,
    );
    h.assert_ids(support::B, &[1, 2, 3, 4]);
    h.node = support::A;
    h.ready();
    h.assert_ids(support::A, &[1, 2, 3, 4]);
    let host = h.gpu.asset_store().get(ASSET).unwrap();
    let mut run = EditScheduler::<(), (), ()>::published(host).unwrap();
    let request = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(request).unwrap();
    let lease = run.acquire(request).unwrap();
    let frame = run.preview().unwrap();
    let snapshot = Arc::new(
        run.points()
            .unwrap()
            .snapshot_at(run.points().unwrap().version())
            .unwrap(),
    );
    let scene = Arc::new(EvaluatedScene::new(snapshot.clone(), 0, None).unwrap());
    let instance = run
        .pick_instance(lease, &frame, A)
        .unwrap()
        .with_evaluated(scene.clone())
        .unwrap();
    let camera = Camera {
        pose: Pose::from_colmap([1., 0., 0., 0.], [0.; 3].into()).unwrap(),
        clip: ClipPlanes::new(0.1, 10.).unwrap(),
        intrinsics: Intrinsics::from_colmap(SMALL.into(), "PINHOLE", &[128., 128., 64.5, 64.5])
            .unwrap(),
    };
    let polygon = pensieve_viewport::click::PixelPolygon::new(vec![
        [55., 55.],
        [73., 55.],
        [73., 73.],
        [55., 73.],
    ])
    .unwrap();
    let hits = h
        .brush
        .pick_lasso_evaluated(
            &h.gpu,
            camera,
            &polygon,
            instance.input(),
            &scene,
            PickingMode::Through,
        )
        .unwrap();
    assert_eq!(hits.len(), 4);
    let mut stale = (*snapshot).clone();
    stale.last_issued += 1;
    let stale_scene = Arc::new(EvaluatedScene::new(Arc::new(stale), 0, None).unwrap());
    assert!(
        run.pick_instance(lease, &frame, A)
            .unwrap()
            .with_evaluated(stale_scene)
            .is_err()
    );
    drop(run);
    h.finish();
}
