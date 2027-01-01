#![cfg(target_os = "macos")]

//! Release Metal coverage for the default Studio darkroom selection path.
//! The fixture drives the same `ClickViewport` used by `Studio::draw_view`,
//! including native Brush rendering, GPU bitmap publication and egui controls.

#[allow(dead_code)]
mod support {
    use eframe::{egui, wgpu};
    include!("../../../crates/pensieve-ui/tests/support/selection.rs");
}

use eframe::egui::{self, Event, Modifiers, MouseWheelUnit, Pos2, TouchPhase, vec2};
use pensieve_editor::selection::PickingMode;
use pensieve_engine::PackedGaussians;
use pensieve_studio::input::{Action, Dispatcher};
use pensieve_ui::{
    commands::{Command, Mode},
    i18n::Language,
    selection::ClickAction,
};
use support::{A, Harness, button};

fn model() -> PackedGaussians {
    let rows = [-0.5_f32, 0.0, 0.5]
        .into_iter()
        .flat_map(|x| [x, 0., 2., 1., 0., 0., 0., -4., -4., -4.])
        .collect();
    PackedGaussians::from_parts(3, 1, rows, vec![0.; 9], vec![0.; 3]).unwrap()
}

fn brush(h: &mut Harness, point: Pos2, modifiers: Modifiers) {
    h.ready();
    h.draw(vec![
        Event::PointerMoved(point),
        Event::PointerButton {
            pos: point,
            pressed: true,
            button: egui::PointerButton::Primary,
            modifiers,
        },
        Event::PointerButton {
            pos: point,
            pressed: false,
            button: egui::PointerButton::Primary,
            modifiers,
        },
    ])
    .unwrap();
}

#[test]
fn phase2_j1_j2_j3_default_darkroom_metal() {
    let dispatcher_ctx = egui::Context::default();
    let mut dispatcher = Dispatcher::default();
    dispatcher.context.mode = Mode::Inspect;
    dispatcher.context.model = true;
    dispatcher.context.project = true;
    dispatcher.context.editable_target = true;
    let mut raw = egui::RawInput {
        focused: true,
        events: vec![Event::Key {
            key: egui::Key::N,
            physical_key: Some(egui::Key::N),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }],
        ..Default::default()
    };
    dispatcher.raw_input_hook(&dispatcher_ctx, &mut raw);
    assert!(dispatcher.deliveries.iter().any(|delivery| {
        matches!(
            delivery.action,
            Some(Action::Command(ref intent)) if intent.command == Command::Xray
        )
    }));

    let mut h = Harness::new(&model());
    let (output, _) = h.ready();
    for label in [
        "Click",
        "Rectangle",
        "Lasso",
        "Brush",
        "Sphere",
        "Box",
        "Color",
        "Opacity",
        "Outlier",
    ] {
        assert!(
            output.shapes.iter().any(|shape| {
                matches!(&shape.shape, egui::Shape::Text(text) if text.galley.text() == label)
            }),
            "missing nine-tool control {label}"
        );
    }

    h.tool.set_language(Language::Zh);
    let (output, _) = h.ready();
    assert!(output.shapes.iter().any(|shape| {
        matches!(&shape.shape, egui::Shape::Text(text) if text.galley.text() == "点选")
    }));
    h.tool.set_language(Language::En);
    h.tool.adjust_radius(-1000.);
    assert_eq!(h.tool.radius(), 8.);
    h.tool.adjust_radius(1000.);
    assert_eq!(h.tool.radius(), 200.);
    h.tool.adjust_radius(-192.);
    assert_eq!(h.tool.radius(), 8.);

    h.control("Brush");
    let first = h.pos(32.5, 64.5);
    let second = h.pos(64.5, 64.5);
    brush(&mut h, first, Modifiers::NONE);
    assert!(matches!(
        h.tool.last_record().map(|r| &r.action),
        Some(ClickAction::Brush {
            operation: pensieve_editor::selection::Operation::Replace,
            ..
        })
    ));
    h.assert_ids(A, &[1]);

    brush(
        &mut h,
        second,
        Modifiers {
            shift: true,
            ..Modifiers::NONE
        },
    );
    h.assert_ids(A, &[1, 2]);
    brush(
        &mut h,
        first,
        Modifiers {
            alt: true,
            ..Modifiers::NONE
        },
    );
    h.assert_ids(A, &[2]);
    assert_eq!(h.tool.selection().published(A).unwrap().1.len(), 1);

    let rect_start = h.pos(20., 40.);
    let rect_end = h.pos(95., 90.);
    h.control("Clear");
    let rectangle_preview = {
        h.control("Rectangle");
        h.ready();
        h.draw(vec![
            Event::PointerMoved(rect_start),
            button(rect_start, true),
            Event::PointerMoved(rect_end),
        ])
        .unwrap()
        .0
    };
    assert!(rectangle_preview.shapes.iter().any(|shape| {
        matches!(&shape.shape, egui::Shape::Rect(rect) if rect.fill != egui::Color32::TRANSPARENT)
    }));
    h.draw(vec![button(rect_end, false)]).unwrap();
    assert!(matches!(
        h.tool.last_record().map(|r| &r.action),
        Some(ClickAction::Rectangle { .. } | ClickAction::RectPick { .. })
    ));

    let concave = [
        h.pos(20., 30.),
        h.pos(100., 30.),
        h.pos(100., 55.),
        h.pos(55., 55.),
        h.pos(55., 100.),
        h.pos(20., 100.),
    ];
    h.control("Lasso");
    h.ready();
    let lasso_preview = h
        .draw(
            [
                Event::PointerMoved(concave[0]),
                button(concave[0], true),
                Event::PointerMoved(concave[1]),
                Event::PointerMoved(concave[2]),
                Event::PointerMoved(concave[3]),
                Event::PointerMoved(concave[4]),
            ]
            .into_iter()
            .collect(),
        )
        .unwrap()
        .0;
    assert!(
        lasso_preview
            .shapes
            .iter()
            .any(|shape| { matches!(&shape.shape, egui::Shape::Path(path) if path.closed) })
    );
    h.draw(vec![button(concave[4], false)]).unwrap();
    assert!(matches!(
        h.tool.last_record().map(|r| &r.action),
        Some(ClickAction::Lasso { polygon, .. }) if polygon.vertices.len() >= 5
    ));

    h.control("Clear");
    h.control("Brush");
    let brush_start = h.pos(32.5, 64.5);
    let brush_mid = h.pos(48.5, 64.5);
    let brush_preview = {
        h.ready();
        h.draw(vec![
            Event::PointerMoved(brush_start),
            button(brush_start, true),
            Event::PointerMoved(brush_mid),
        ])
        .unwrap()
        .0
    };
    assert!(
        brush_preview
            .shapes
            .iter()
            .filter(|shape| { matches!(shape.shape, egui::Shape::Circle(_)) })
            .count()
            >= 3
    );
    let old_ids = h.tool.selection().published(A).unwrap().1.clone();
    h.draw(vec![Event::WindowFocused(false)]).unwrap();
    assert_eq!(h.tool.selection().published(A).unwrap().1, &old_ids);

    h.ready();
    h.draw(vec![
        Event::PointerMoved(first),
        button(first, true),
        Event::ModifiersChanged(Modifiers::SHIFT),
        Event::PointerMoved(second),
        button(second, false),
    ])
    .unwrap();
    assert!(matches!(
        h.tool.last_record().map(|r| &r.action),
        Some(ClickAction::Brush {
            operation: pensieve_editor::selection::Operation::Union,
            ..
        })
    ));
    brush(
        &mut h,
        first,
        Modifiers {
            alt: true,
            ..Modifiers::NONE
        },
    );
    h.assert_ids(A, &[2]);

    let before_cancel = h.tool.last_record().cloned();
    h.draw(vec![
        Event::PointerMoved(first),
        button(first, true),
        Event::PointerMoved(first + vec2(10., 0.)),
        Event::MouseWheel {
            unit: MouseWheelUnit::Point,
            delta: vec2(0., 1.),
            modifiers: Modifiers::NONE,
            phase: TouchPhase::Move,
        },
        button(first + vec2(10., 0.), false),
    ])
    .unwrap();
    assert_eq!(h.tool.last_record().cloned(), before_cancel);
    h.assert_ids(A, &[2]);

    assert_eq!(h.tool.selection().published(A).unwrap().1.len(), 1);
    h.ready();
    assert!(h.tool.undo_selection(&h.gpu, A).unwrap());
    h.assert_ids(A, &[1, 2]);
    assert!(h.tool.redo_selection(&h.gpu, A).unwrap());
    h.assert_ids(A, &[2]);
    h.tool.toggle_depth_mode();
    assert_eq!(h.tool.mode(), PickingMode::Through);
    h.tool.toggle_depth_mode();
    assert_eq!(h.tool.mode(), PickingMode::VisibleOnly);
    h.finish();
}
