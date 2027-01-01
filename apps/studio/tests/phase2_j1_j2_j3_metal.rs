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
use pensieve_ui::{i18n::Language, selection::ClickAction};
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
    assert_eq!(h.tool.mode(), PickingMode::Dominant);
    h.tool.toggle_depth_mode();
    assert_eq!(h.tool.mode(), PickingMode::VisibleOnly);
    h.finish();
}
