#![cfg(target_os = "macos")]
#[path = "support/selection.rs"]
#[allow(dead_code)]
mod support;

use egui::{Event, FullOutput, PointerButton, Shape};
use pensieve_editor::selection::{Operation, PickingMode};
use pensieve_engine::PackedGaussians;
use pensieve_scene::{AssetPoints, EditMasks, Mask};
use pensieve_ui::selection::{ClickAction, ClickRecord};
use pensieve_viewport::picking::PickInstance;
use support::{A, ASSET, B, Harness, button};

const GRID: u64 = 80 * 64;
const MODES: [(&str, PickingMode); 3] = [
    ("Visible", PickingMode::VisibleFrontmost),
    ("Dominant", PickingMode::DepthFiltered),
    ("Through", PickingMode::AllProjected),
];

fn model() -> PackedGaussians {
    // Known pixel centers under the harness pinhole, without calling any
    // projection helper. The last cell has a thin front and a thick back.
    let mut rows: Vec<_> = (0..GRID)
        .map(|i| ((i % 80) as f32, (i / 80) as f32, 2., 2.))
        .collect();
    rows.extend([
        (140., 65., 3., 4f32.ln()),
        (140., 65., 2., -9f32.ln()),
        (140., 65., 0.05, 2.),
        (140., 65., 20., 2.),
        (140., 65., -2., 2.),
        (200., 65., 2., 2.),
        (255., 127., 2., 2.),
    ]);
    packed(&rows)
}

fn packed(rows: &[(f32, f32, f32, f32)]) -> PackedGaussians {
    let transforms = rows
        .iter()
        .flat_map(|&(x, y, z, _)| {
            [
                (x - 64.) * z / 128.,
                (y - 64.) * z / 128.,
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
        rows.len(),
        1,
        transforms,
        vec![0.; rows.len() * 3],
        rows.iter().map(|p| p.3).collect(),
    )
    .unwrap()
}

// Independent closest-point oracle in physical coordinates. Do not derive
// reference centers, offsets or radius from the recorded stroke.
fn reference(path: &[[f32; 2]], r: f64, x: f64, y: f64) -> bool {
    path.iter().enumerate().any(|(i, &[bx, by])| {
        let [ax, ay] = path[i.saturating_sub(1)].map(f64::from);
        let (dx, dy) = (f64::from(bx) - ax, f64::from(by) - ay);
        let length = dx * dx + dy * dy;
        let t = if length == 0. {
            0.
        } else {
            (((x - ax) * dx + (y - ay) * dy) / length).clamp(0., 1.)
        };
        (x - ax - t * dx).hypot(y - ay - t * dy) <= r
    })
}

fn paint(h: &mut Harness, path: &[[f32; 2]], ids: &[u64]) -> ClickRecord {
    h.ready();
    let mut points = path.iter().map(|&[x, y]| h.pos(x, y));
    let first = points.next().unwrap();
    let mut events = vec![Event::PointerMoved(first), button(first, true)];
    events.extend(points.map(Event::PointerMoved));
    let [x, y] = *path.last().unwrap();
    events.push(button(h.pos(x, y), false));
    let before = h.tool.last_record().cloned();
    h.draw(events).unwrap();
    let record = h.tool.last_record().unwrap().clone();
    assert_ne!(before.as_ref(), Some(&record));
    assert!(matches!(record.action, ClickAction::Brush { .. }));
    h.assert_ids(h.node, ids);
    record
}

fn trajectories(h: &mut Harness) {
    let sparse = [[-10.5, 8.5], [21.5, 40.5], [53.5, 8.5], [117.5, 8.5]];
    let mut dense = vec![sparse[0]];
    for pair in sparse.windows(2) {
        for i in 1..=32 {
            dense.push(std::array::from_fn(|axis| {
                pair[0][axis] + (pair[1][axis] - pair[0][axis]) * i as f32 / 32.
            }));
        }
    }
    for scale in [1., 1.25, 1.5, 2., 2.5] {
        h.scale = scale;
        let r = f64::from(scale) * 8.;
        let expected: Vec<_> = (0..GRID)
            .filter(|&i| reference(&sparse, r, (i % 80) as f64 + 0.5, (i / 80) as f64 + 0.5))
            .map(|i| i + 1)
            .collect();
        for (name, mode) in MODES {
            h.control(name);
            for path in [&sparse[..], &dense] {
                let record = paint(h, path, &expected);
                let ClickAction::Brush {
                    stroke,
                    mode: actual,
                    radius,
                    operation,
                    path: logical,
                } = &record.action
                else {
                    unreachable!()
                };
                assert_eq!(
                    (*actual, *operation, *radius, stroke.radius()),
                    (mode, Operation::Replace, 8., r)
                );
                assert_eq!(logical.len(), path.len());
                assert_eq!(record.viewport.min, [313. / scale, 191. / scale]);
                for y in 0..128 {
                    for x in 0..256 {
                        let p = [x as f64 + 0.5, y as f64 + 0.5];
                        assert_eq!(
                            stroke.contains(p),
                            reference(&sparse, r, p[0], p[1]),
                            "dpi={scale} {p:?}"
                        );
                    }
                }
                h.tool.replay(&h.gpu, &h.brush, &record).unwrap();
                h.assert_ids(A, &expected);
                println!(
                    "sweep dpi={scale} mode={mode:?} samples={} radius_px={r} pixels=32768 selected={} geometry_diff=0 id_diff=0 bitmap_diff=0 replay_diff=0",
                    path.len(),
                    expected.len()
                );
            }
        }
    }
}

fn edges(h: &mut Harness) {
    h.scale = 1.;
    for path in [
        vec![[-50000., 12.5], [50000., 12.5]],
        vec![[0.5, -7.5], [79.5, -7.5]],
        vec![[10.5, 5.5], [-50., 5.5], [-50., 60.5], [10.5, 60.5]],
        vec![[0.5, 0.5]],
        vec![[24.25, 24.75], [63.25, 38.75]],
    ] {
        let ids: Vec<_> = (0..GRID)
            .filter(|&i| reference(&path, 8., (i % 80) as f64 + 0.5, (i / 80) as f64 + 0.5))
            .map(|i| i + 1)
            .collect();
        for (name, _) in MODES {
            h.control(name);
            let mut record = paint(h, &path, &ids);
            if path.len() == 1 {
                if let ClickAction::Brush {
                    path,
                    radius,
                    stroke,
                    ..
                } = &mut record.action
                {
                    path.push(path[0]);
                    *stroke = record.viewport.brush(path, *radius).unwrap();
                }
                h.tool.replay(&h.gpu, &h.brush, &record).unwrap();
                h.assert_ids(A, &ids);
            }
        }
        println!("edge={path:?} modes=3 selected={} diff=0", ids.len());
    }
    for (name, mode) in MODES {
        h.control(name);
        let expected = match mode {
            PickingMode::VisibleOnly => vec![GRID + 2],
            PickingMode::Dominant => vec![GRID + 1],
            PickingMode::Through => vec![GRID + 1, GRID + 2],
        };
        let mut record = paint(h, &[[140.5, 65.5]], &expected);
        let mut masks = EditMasks::new(model().len()).unwrap();
        masks
            .set_many(Mask::Visibility, &[GRID as usize + 1], false)
            .unwrap();
        let points = AssetPoints::new(ASSET, model(), masks, 1 << 40).unwrap();
        let input = PickInstance {
            node: A,
            version: points.version(),
            points: &points,
        };
        let ClickAction::Brush {
            path,
            radius,
            stroke,
            ..
        } = &mut record.action
        else {
            unreachable!()
        };
        let found = h
            .brush
            .pick_brush(&h.gpu, record.camera, stroke, input, None, mode)
            .unwrap();
        assert_eq!(
            found,
            [points.point_at(input.version, GRID as usize).unwrap()]
        );
        // More than 4096 cells. At 256x128 the 1/16 limit forces 2048
        // winners per map, so both visible modes require three batches.
        *radius = 350.;
        *stroke = record.viewport.brush(path, *radius).unwrap();
        h.tool.replay(&h.gpu, &h.brush, &record).unwrap();
        let mut full: Vec<_> = (1..=GRID).collect();
        full.extend(&expected);
        full.extend([GRID + 6, GRID + 7]);
        h.assert_ids(A, &full);
        println!(
            "mode={name} stack={expected:?} masked=1 cells=5123 selected={} diff=0",
            full.len()
        );
    }
}

fn partial_cell(h: &Harness) {
    use pensieve_editor::{Modifier, ModifierEvaluator, ModifierId, ModifierNode, ModifierScope};
    // The 129 foreground centers lie just outside the disk in the same
    // cell. They must attenuate the last row until hidden by evaluation.
    let mut rows = vec![(139.75, 65., 1., 2.); 129];
    rows.push((140.25, 65., 2., 2.));
    let points = AssetPoints::new(
        ASSET,
        packed(&rows),
        EditMasks::new(rows.len()).unwrap(),
        1 << 40,
    )
    .unwrap();
    let source = PickInstance {
        node: A,
        points: &points,
        version: points.version(),
    };
    let back = points.point_at(source.version, 129).unwrap();
    let mut stack = ModifierEvaluator::new(&points);
    let mut hide = ModifierNode::new(ModifierId(1), Modifier::hide());
    hide.scope =
        ModifierScope::ids((0..129).map(|row| points.point_at(source.version, row).unwrap().id));
    stack.add(hide).unwrap();
    let scene = stack.evaluate(&points).unwrap();
    let record = h.tool.last_record().unwrap();
    let stroke = record
        .viewport
        .brush(&[h.pos(140.75, 65.5).into()], 0.125)
        .unwrap();
    for (_, mode) in MODES {
        let query = |input, evaluated| {
            h.brush
                .pick_brush(&h.gpu, record.camera, &stroke, input, evaluated, mode)
        };
        let raw = query(source, None).unwrap();
        if mode == PickingMode::Through {
            assert_eq!(raw, [back]);
        } else {
            assert!(raw.is_empty());
        }
        assert_eq!(query(source, Some(&scene)).unwrap(), [back]);
        let mut stale = source;
        stale.version.data += 1;
        assert!(query(stale, Some(&scene)).is_err());
    }
    println!(
        "same_cell foreground_outside=129 through=1 visible=0 dominant=0 evaluated_hidden=129 modes_reveal=3 stale_rejected=3"
    );
}

fn operations(h: &mut Harness) {
    h.control("Through");
    let a = [140.5, 65.5];
    let b = [200.5, 65.5];
    let stack = [GRID + 1, GRID + 2];
    let both = [GRID + 1, GRID + 2, GRID + 6];
    paint(h, &[a], &stack);
    h.control("Add");
    paint(h, &[b], &both);
    h.control("Subtract");
    paint(h, &[b], &stack);
    h.control("Toggle");
    let record = paint(h, &[a, b, a, b, a], &[GRID + 6]);
    h.tool.replay(&h.gpu, &h.brush, &record).unwrap();
    h.assert_ids(A, &stack);
    h.control("Intersect");
    paint(h, &[a], &stack);
    paint(h, &[[120., 100.]], &[]);
    h.control("Replace");
    paint(h, &[a], &stack);
    paint(h, &[[120., 100.]], &[]);
    paint(h, &[a], &stack);
    h.node = B;
    h.verify(&[]);
    paint(h, &[b], &[GRID + 6]);
    h.assert_ids(A, &stack);
    h.control("Clear");
    h.verify(&[]);
    h.node = A;
    h.verify(&stack);
    println!("operations=5 toggle_return=once valid_miss=empty instances=2 clear=isolated");
}

fn ring(output: &FullOutput) -> bool {
    output
        .shapes
        .iter()
        .any(|s| matches!(&s.shape,Shape::Circle(c) if c.radius==8. && c.stroke.width==1.5))
}

fn cancellation(h: &mut Harness) {
    let p = h.pos(140., 65.);
    let q = h.pos(200., 65.);
    let old = h.tool.last_record().unwrap().clone();
    for cancel in [
        Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Default::default(),
        },
        Event::PointerButton {
            pos: q,
            button: PointerButton::Secondary,
            pressed: true,
            modifiers: Default::default(),
        },
        Event::WindowFocused(false),
        Event::PointerGone,
    ] {
        let output = h
            .draw(vec![
                Event::PointerMoved(p),
                button(p, true),
                Event::PointerMoved(q),
            ])
            .unwrap()
            .0;
        assert!(ring(&output));
        assert!(output.shapes.iter().any(|s|matches!(s.shape,Shape::LineSegment{points,stroke} if points==[p,q] && stroke.width==16.)));
        assert!(!ring(&h.draw(vec![cancel]).unwrap().0));
        assert!(!ring(&h.draw(vec![button(q, false)]).unwrap().0));
        assert_eq!(h.tool.last_record(), Some(&old));
        h.assert_ids(A, &[GRID + 1, GRID + 2]);
    }
    for control in ["Visible", "Rectangle", "Lasso", "Click"] {
        h.control("Brush");
        assert!(ring(
            &h.draw(vec![
                Event::PointerMoved(p),
                button(p, true),
                Event::PointerMoved(q)
            ])
            .unwrap()
            .0
        ));
        h.control(control);
        assert!(!ring(&h.draw(vec![button(q, false)]).unwrap().0));
        assert_eq!(h.tool.last_record(), Some(&old));
    }
    h.control("Brush");
    // Change the actual Studio radius widget through egui, then check the
    // recorded logical value and the preview rather than setting test state.
    let drag = h
        .ready()
        .0
        .shapes
        .into_iter()
        .find_map(|s| match s.shape {
            Shape::Text(t) if t.galley.text().ends_with(" pt") => {
                Some(t.visual_bounding_rect().center())
            }
            _ => None,
        })
        .unwrap();
    h.draw(vec![Event::PointerMoved(drag), button(drag, true)])
        .unwrap();
    let end = drag + egui::vec2(24., 0.);
    h.draw(vec![Event::PointerMoved(end)]).unwrap();
    h.draw(vec![button(end, false)]).unwrap();
    let output = h.draw(vec![Event::PointerMoved(p)]).unwrap().0;
    let radius = output
        .shapes
        .iter()
        .find_map(|s| match &s.shape {
            Shape::Circle(c) if c.center == p && c.stroke.width == 1.5 => Some(c.radius),
            _ => None,
        })
        .unwrap();
    assert!(radius > 8.);
    let actual = paint(h, &[[200.5, 65.5]], &[GRID + 6]);
    assert!(matches!(actual.action,ClickAction::Brush{radius:r,..} if r==radius));
    println!("radius_control={radius} preview=match");
    println!("cancel=escape,right,focus,gone,mode,rectangle,lasso,click late_release_writes=0");
}

fn rejection(mut h: Harness) {
    let valid = paint(&mut h, &[[200.5, 65.5]], &[GRID + 6]);
    h.tool.set_locked(true);
    h.reject(&valid, "locked");
    h.tool.set_locked(false);
    let ledger = h.gpu.ledger();
    let guard = ledger
        .reserve(ledger.budget().bytes() - ledger.snapshot().active)
        .unwrap();
    assert!(h.tool.replay(&h.gpu, &h.brush, &valid).is_err());
    drop(guard);
    h.assert_ids(A, &[GRID + 6]);
    for r in [0., -1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad = valid.clone();
        if let ClickAction::Brush { radius, .. } = &mut bad.action {
            *radius = r;
        }
        h.reject(&bad, "bad or inconsistent radius");
    }
    for points in [
        vec![],
        vec![[f32::NAN, 1.]],
        vec![[1., f32::INFINITY]],
        vec![[-10., -10.]],
    ] {
        assert!(valid.viewport.brush(&points, 8.).is_none());
        let mut bad = valid.clone();
        if let ClickAction::Brush { path, .. } = &mut bad.action {
            *path = points;
        }
        h.reject(&bad, "invalid path");
    }
    let mut bad = valid.clone();
    if let ClickAction::Brush { radius, .. } = &mut bad.action {
        *radius += 1.;
    }
    h.reject(&bad, "mismatched replay radius");
    let mut bad = valid.clone();
    bad.frame.snapshot.point_version.topology += 1;
    h.reject(&bad, "stale topology");
    bad = valid.clone();
    bad.instance = B;
    h.reject(&bad, "foreign instance");
    bad = valid.clone();
    if let ClickAction::Brush { operation, .. } = &mut bad.action {
        *operation = Operation::Clear;
    }
    h.reject(&bad, "clear as brush");
    h.verify(&[GRID + 6]);
    h.reject(&valid, "old frame");
    let p = h.pos(-10., -10.);
    let before = h.gpu.ledger().snapshot().create_calls;
    h.draw(support::click(p)).unwrap();
    assert_eq!(h.gpu.ledger().snapshot().create_calls, before);
    assert_eq!(h.tool.last_record(), Some(&valid));
    h.tool.suspend();
    h.reject(&valid, "expired edit lease");
    h.verify(&[GRID + 6]);
    let current = paint(&mut h, &[[200.5, 65.5]], &[GRID + 6]);
    h.gpu.handles().wait(None).unwrap();
    h.gpu.release_asset(ASSET).unwrap();
    h.reject(&current, "retired resource");
    drop(h.tool);
    h.gpu.handles().wait(None).unwrap();
    let host = h.gpu.asset_store().cpu_ledger().snapshot();
    let gpu = h.gpu.ledger().snapshot();
    assert_eq!(
        (host.active, host.reserved, gpu.active, gpu.reserved),
        (0, 0, 0, 0)
    );
    println!("host active=0 reserved=0 gpu active=0 reserved=0");
}

#[test]
fn continuous_brush_selection_and_replay() {
    let mut h = Harness::new(&model());
    h.control("Brush");
    trajectories(&mut h);
    edges(&mut h);
    partial_cell(&h);
    operations(&mut h);
    cancellation(&mut h);
    rejection(h);
}
