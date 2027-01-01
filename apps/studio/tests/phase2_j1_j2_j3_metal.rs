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

#[cfg(target_os = "macos")]
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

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

fn phase2_j1_j2_j3_default_darkroom_harness() {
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
    let first_replay = h.tool.last_record().cloned().unwrap();
    h.tool.replay(&h.gpu, &h.brush, &first_replay).unwrap();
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
    h.tool.set_depth_mode(PickingMode::Dominant);
    h.tool.toggle_depth_mode();
    assert_eq!(h.tool.mode(), PickingMode::Through);
    h.tool.toggle_depth_mode();
    assert_eq!(h.tool.mode(), PickingMode::Dominant);
    h.finish();
}

#[cfg(target_os = "macos")]
#[test]
fn phase2_j1_j2_j3_studio_main_shell_metal() {
    use app::top_metal_frames;
    use eframe::egui::{Key, PointerButton};
    use std::process::Command as ProcessCommand;

    fn key(d: &mut app::Desktop, key: Key, modifiers: Modifiers) {
        d.draw(
            [true, false]
                .map(|pressed| Event::Key {
                    key,
                    physical_key: Some(key),
                    pressed,
                    repeat: false,
                    modifiers,
                })
                .to_vec(),
        );
    }

    if std::env::var_os("PENSIEVE_PHASE2_STUDIO_METAL_CHILD").is_none() {
        phase2_j1_j2_j3_default_darkroom_harness();
        let result = ProcessCommand::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "phase2_j1_j2_j3_studio_main_shell_metal",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("PENSIEVE_PHASE2_STUDIO_METAL_CHILD", "1")
            .output()
            .unwrap();
        println!("{}", String::from_utf8_lossy(&result.stdout));
        eprintln!("{}", String::from_utf8_lossy(&result.stderr));
        assert!(result.status.success());
        return;
    }
    top_metal_frames(|d, root| {
        d.scene_fixture(root);
        d.native.app.mark_scene_saved();
        assert!(!d.native.app.exit_dirty());

        key(d, Key::Num2, Modifiers::NONE);
        for _ in 0..4 {
            d.draw(vec![]);
        }
        assert_eq!(
            d.native.app.input.as_ref().unwrap().context.mode,
            Mode::Clean
        );
        for (tool, command) in [
            (Key::Q, Command::Pick),
            (Key::R, Command::Rectangle),
            (Key::L, Command::Lasso),
            (Key::B, Command::Brush),
            (Key::U, Command::Sphere),
            (Key::P, Command::Box),
            (Key::C, Command::Color),
            (Key::O, Command::Opacity),
            (Key::Y, Command::Outlier),
        ] {
            key(d, tool, Modifiers::NONE);
            assert!(d.native.app.input.as_ref().unwrap().deliveries.iter().any(
                |delivery| matches!(
                    delivery.action,
                    Some(Action::Command(ref intent)) if intent.command == command
                )
            ));
        }

        // N is routed through the real Dispatcher and shell executor in both
        // directions. The selection fixture below verifies the restored
        // non-Through state in the shared ClickViewport implementation.
        for _ in 0..2 {
            key(d, Key::N, Modifiers::NONE);
            assert!(d.native.app.input.as_ref().unwrap().deliveries.iter().any(
                |delivery| matches!(
                    delivery.action,
                    Some(Action::Command(ref intent)) if intent.command == Command::Xray
                )
            ));
        }
        d.draw(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        assert!(d.native.app.input.as_ref().unwrap().capture.is_none());

        let node = d.native.app.viewer.preview().unwrap();
        let rect = d.native.app.sampled.unwrap().0;
        key(d, Key::Q, Modifiers::NONE);
        d.draw(vec![Event::PointerMoved(rect.center())]);
        d.draw(vec![Event::PointerButton {
            pos: rect.center(),
            pressed: true,
            button: PointerButton::Primary,
            modifiers: Modifiers::NONE,
        }]);
        d.draw(vec![Event::PointerButton {
            pos: rect.center(),
            pressed: false,
            button: PointerButton::Primary,
            modifiers: Modifiers::NONE,
        }]);
        for _ in 0..3 {
            d.draw(vec![]);
        }
        let clean_selection = d.native.app.editor_selection_count(node);
        let clean_dirty = d.native.app.exit_dirty();

        // Clean selection history is transient and must leave project state
        // unchanged across both undo and redo.
        key(d, Key::Z, Modifiers::COMMAND);
        assert_eq!(clean_selection, 1);
        assert_eq!(d.native.app.editor_selection_count(node), 0);
        assert_eq!(d.native.app.exit_dirty(), clean_dirty);
        key(d, Key::Z, Modifiers::COMMAND | Modifiers::SHIFT);
        assert_eq!(d.native.app.exit_dirty(), clean_dirty);
        let transient_selection = d.native.app.editor_selection_count(node);

        // Rectangle and concave lasso gestures use the live foreground shell
        // viewport. Their cancellation paths preserve the previous selection.
        key(d, Key::R, Modifiers::NONE);
        let a = rect.left_top() + vec2(2., 2.);
        let b = rect.center();
        d.draw(vec![
            Event::PointerMoved(a),
            Event::PointerButton {
                pos: a,
                pressed: true,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
        ]);
        d.draw(vec![Event::PointerMoved(b)]);
        d.draw(vec![Event::PointerButton {
            pos: b,
            pressed: false,
            button: PointerButton::Primary,
            modifiers: Modifiers::NONE,
        }]);
        assert_eq!(
            d.native.app.editor_selection_count(node),
            transient_selection
        );

        key(d, Key::L, Modifiers::NONE);
        let concave = [
            rect.left_top() + vec2(4., 4.),
            rect.left_top() + vec2(rect.width() * 0.8, 4.),
            rect.left_top() + vec2(rect.width() * 0.8, rect.height() * 0.4),
            rect.left_top() + vec2(rect.width() * 0.4, rect.height() * 0.4),
            rect.left_top() + vec2(rect.width() * 0.4, rect.height() * 0.8),
            rect.left_top() + vec2(4., rect.height() * 0.8),
        ];
        d.draw(vec![
            Event::PointerMoved(concave[0]),
            Event::PointerButton {
                pos: concave[0],
                pressed: true,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
        ]);
        for point in &concave[1..] {
            d.draw(vec![Event::PointerMoved(*point)]);
        }
        d.draw(vec![Event::PointerButton {
            pos: concave[5],
            pressed: false,
            button: PointerButton::Primary,
            modifiers: Modifiers::NONE,
        }]);
        assert_eq!(
            d.native.app.editor_selection_count(node),
            transient_selection
        );

        let before_cancel = d.native.app.editor_selection_count(node);
        key(d, Key::R, Modifiers::NONE);
        d.draw(vec![
            Event::PointerMoved(a),
            Event::PointerButton {
                pos: a,
                pressed: true,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
        ]);
        d.draw(vec![Event::PointerButton {
            pos: a,
            pressed: true,
            button: PointerButton::Secondary,
            modifiers: Modifiers::NONE,
        }]);
        d.draw(vec![Event::WindowFocused(false)]);
        assert_eq!(d.native.app.editor_selection_count(node), before_cancel);

        // Brush radius changes are consumed by the shell without moving the
        // camera. A regular wheel event interrupts the stroke cleanly.
        d.draw(vec![Event::WindowFocused(true)]);
        key(d, Key::B, Modifiers::NONE);
        let camera = d.native.app.input.as_ref().unwrap().camera();
        d.draw(vec![
            Event::PointerMoved(rect.center()),
            Event::MouseWheel {
                unit: MouseWheelUnit::Point,
                delta: vec2(0., 8.),
                modifiers: Modifiers::ALT,
                phase: TouchPhase::Move,
            },
        ]);
        assert_eq!(d.native.app.input.as_ref().unwrap().camera(), camera);
        d.draw(vec![
            Event::PointerMoved(rect.center()),
            Event::PointerButton {
                pos: rect.center(),
                pressed: true,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
            Event::MouseWheel {
                unit: MouseWheelUnit::Point,
                delta: vec2(0., 8.),
                modifiers: Modifiers::NONE,
                phase: TouchPhase::Move,
            },
        ]);
        d.draw(vec![Event::WindowFocused(false)]);
        assert!(d.native.app.input.as_ref().unwrap().capture.is_none());
        assert!(d.circles.len() >= 2, "soft brush preview rings missing");

        // Edit mode must route Cmd+Z to the document stream instead of the
        // ClickViewport history, which is the StaleFrame regression guard.
        d.draw(vec![Event::WindowFocused(true)]);
        d.draw(vec![]);
        d.native.app.execute_shell_for_test(Command::Edit);
        d.native.app.open_editor();
        d.draw(vec![]);
        assert_eq!(
            d.native.app.input.as_ref().unwrap().context.mode,
            Mode::Edit
        );
        key(d, Key::Z, Modifiers::COMMAND);
        assert_eq!(
            d.native.app.input.as_ref().unwrap().context.mode,
            Mode::Edit,
            "Edit undo must stay in the document path"
        );
    });
}
