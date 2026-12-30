use eframe::egui::{
    Context, Event, Key, Modifiers, OutputCommand, PointerButton, RawInput, Rect, pos2, vec2,
};
use pensieve_studio::gesture::{GestureOutcome, GestureTransaction, xyz_preview};
use pensieve_ui::i18n::{self, Language};
use pensieve_ui::numeric::{
    Axis, NumericOptions, PreviewTransaction, invalid_highlight_active, parse_finite, parse_triple,
    safe_scale, scrub_value, xyz,
};

#[test]
fn one_hundred_previews_publish_once() {
    let mut transaction = GestureTransaction::begin([0.0_f64; 3]);
    for index in 1..=100 {
        assert!(transaction.preview([f64::from(index), 0.0, 0.0]));
    }
    let mut publications = 0;
    assert!(transaction.commit_once(|value| {
        publications += 1;
        assert_eq!(value[0], 100.0);
    }));
    assert_eq!(publications, 1);
    assert_eq!(transaction.preview_count(), 100);
    assert_eq!(transaction.commit_count(), 1);
    assert!(!transaction.commit_once(|_| publications += 1));
    assert_eq!(publications, 1);
}

#[test]
fn unchanged_and_cancelled_gestures_publish_nothing() {
    let mut unchanged = PreviewTransaction::begin([1_u32, 2, 3]);
    unchanged.preview([1, 2, 3]);
    assert_eq!(unchanged.commit(), None);
    assert_eq!(unchanged.commit_count(), 0);

    let mut canceled = GestureTransaction::begin([1.0_f64, 2.0, 3.0]);
    canceled.preview([4.0, 5.0, 6.0]);
    assert_eq!(canceled.cancel(), [1.0, 2.0, 3.0]);
    assert_eq!(canceled.commit(), None);
    assert_eq!(canceled.cancel_count(), 1);
    assert_eq!(canceled.value(), &[1.0, 2.0, 3.0]);
}

#[test]
fn parser_rejects_invalid_and_accepts_three_value_clipboard() {
    assert_eq!(parse_finite(" 1.25 "), Some(1.25));
    assert_eq!(parse_finite("NaN"), None);
    assert_eq!(parse_finite("∞"), None);
    assert_eq!(parse_triple("1, -2; 3"), Some([1.0, -2.0, 3.0]));
    assert_eq!(parse_triple("1 2"), None);
    assert_eq!(parse_triple("1 2 3 4"), None);
    assert!(invalid_highlight_active(10.299, 10.0));
    assert!(!invalid_highlight_active(10.3, 10.0));
}

#[test]
fn modifiers_and_scale_are_deterministic() {
    assert_eq!(scrub_value(1.0, 1.0, true, false, 0.1), 1.1);
    assert_eq!(scrub_value(1.02, 0.02, false, true, 0.1), 1.0);
    assert_eq!(safe_scale(0.0), 0.001);
    assert_eq!(safe_scale(-0.00001), -0.001);
    assert_eq!(safe_scale(f64::NAN), 1.0);
    assert_eq!(safe_scale(2.0), 2.0);
    assert_eq!(Axis::X.next(), Axis::Y);
    assert_eq!(Axis::X.previous(), Axis::Z);
    let normal_delta = scrub_value(1.0, 1.0, false, false, 0.1) - 1.0;
    let shift_delta = scrub_value(1.0, 1.0, true, false, 0.1) - 1.0;
    assert!((shift_delta / normal_delta - 0.1).abs() < f64::EPSILON * 2.0);
    assert!(!NumericOptions::default().scale_guard);
}

fn headless_input(events: Vec<Event>) -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(640.0, 480.0))),
        focused: true,
        events,
        ..Default::default()
    }
}

fn timed_input(time: f64, events: Vec<Event>) -> RawInput {
    RawInput {
        time: Some(time),
        ..headless_input(events)
    }
}

#[test]
fn headless_xyz_paste_and_read_only_are_frame_deterministic() {
    let context = Context::default();
    let mut values = [0.0_f64; 3];
    let mut ids = [None; 3];
    let mut output = context.run_ui(headless_input(Vec::new()), |ui| {
        ids = xyz(ui, "xyz", &mut values, [0.0; 3], NumericOptions::default()).control_ids;
    });
    output.textures_delta.clear();
    let _ = context.run_ui(headless_input(Vec::new()), |ui| {
        ui.memory_mut(|memory| memory.request_focus(ids[0].unwrap()));
        let _ = xyz(ui, "xyz", &mut values, [0.0; 3], NumericOptions::default());
    });
    let mut first = None;
    let mut output = context.run_ui(
        headless_input(vec![Event::Paste("1.5, 2.5, 3.5".into())]),
        |ui| {
            first = Some(xyz(
                ui,
                "xyz",
                &mut values,
                [0.0; 3],
                NumericOptions::default(),
            ))
        },
    );
    output.textures_delta.clear();
    assert!(first.unwrap().changed);
    assert_eq!(values, [1.5, 2.5, 3.5]);

    let read_only = NumericOptions {
        read_only: true,
        mixed: [true, false, true],
        ..NumericOptions::default()
    };
    let mut second = None;
    let mut output = context.run_ui(headless_input(vec![Event::Paste("9, 8, 7".into())]), |ui| {
        second = Some(xyz(
            ui,
            "readonly",
            &mut values,
            [0.0; 3],
            read_only.clone(),
        ))
    });
    output.textures_delta.clear();
    let second = second.unwrap();
    assert!(!second.changed);
    assert_eq!(values, [1.5, 2.5, 3.5]);
}

#[test]
fn escape_is_consumed_and_rolls_back_exactly() {
    let context = Context::default();
    let mut transaction = GestureTransaction::begin([0.0_f64; 3]);
    transaction.preview([10.0, 20.0, 30.0]);
    let mut output = context.run_ui(
        headless_input(vec![Event::Key {
            key: Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]),
        |ui| {
            assert!(transaction.handle_cancel(ui));
            assert_eq!(transaction.value(), &[0.0, 0.0, 0.0]);
        },
    );
    output.textures_delta.clear();
    assert_eq!(transaction.cancel_count(), 1);
    assert!(!transaction.is_active());
    assert_eq!(
        transaction.outcome_after_preview(false),
        GestureOutcome::Canceled
    );
}

#[test]
fn closed_transactions_are_strict_no_ops() {
    let mut preview = PreviewTransaction::begin(4_u32);
    assert_eq!(preview.commit(), None);
    assert!(!preview.preview(8));
    assert_eq!(preview.cancel(), 4);
    assert_eq!(preview.preview_count(), 0);
    assert_eq!(preview.commit_count(), 0);

    let mut gesture = GestureTransaction::begin([1.0, 2.0, 3.0]);
    assert_eq!(gesture.commit(), None);
    assert!(!gesture.preview([4.0, 5.0, 6.0]));
    assert_eq!(gesture.cancel(), [1.0, 2.0, 3.0]);
    assert_eq!(gesture.preview_count(), 0);
    assert_eq!(gesture.commit_count(), 0);
    assert_eq!(gesture.cancel_count(), 0);
}

#[test]
fn headless_control_ids_tab_and_invalid_entry_are_frame_deterministic() {
    let context = Context::default();
    let mut values = [1.0_f64, 2.0, 3.0];
    let mut ids = [None; 3];
    let mut output = context.run_ui(headless_input(Vec::new()), |ui| {
        let response = xyz(
            ui,
            "frame-controls",
            &mut values,
            [0.0; 3],
            NumericOptions::default(),
        );
        ids = response.control_ids;
        assert!(ids.iter().all(Option::is_some));
        assert_ne!(ids[0], ids[1]);
        assert_ne!(ids[1], ids[2]);
    });
    output.textures_delta.clear();

    let _ = context.run_ui(headless_input(Vec::new()), |ui| {
        ui.memory_mut(|memory| memory.request_focus(ids[0].unwrap()));
        let _ = xyz(
            ui,
            "frame-controls",
            &mut values,
            [0.0; 3],
            NumericOptions::default(),
        );
    });
    let mut focused = None;
    let mut output = context.run_ui(
        headless_input(vec![Event::Key {
            key: Key::Tab,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]),
        |ui| {
            let _ = xyz(
                ui,
                "frame-controls",
                &mut values,
                [0.0; 3],
                NumericOptions::default(),
            );
            focused = ui.memory(|memory| memory.focused());
        },
    );
    output.textures_delta.clear();
    assert_eq!(focused, ids[1]);

    let mut invalid_response = None;
    let mut output = context.run_ui(
        timed_input(
            0.0,
            vec![
                Event::Text("oops".into()),
                Event::Key {
                    key: Key::Enter,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
            ],
        ),
        |ui| {
            ui.memory_mut(|memory| memory.request_focus(ids[1].unwrap()));
            invalid_response = Some(xyz(
                ui,
                "frame-controls",
                &mut values,
                [0.0; 3],
                NumericOptions::default(),
            ));
        },
    );
    output.textures_delta.clear();
    let invalid_response = invalid_response.unwrap();
    assert!(!invalid_response.changed);
    assert!(!invalid_response.committed);
    assert_eq!(values, [1.0, 2.0, 3.0]);
    assert!(invalid_highlight_active(0.299, 0.0));
    assert!(!invalid_highlight_active(0.300, 0.0));
}

#[test]
fn headless_focused_triple_paste_and_secondary_cancel() {
    let context = Context::default();
    let mut values = [1.0_f64, 2.0, 3.0];
    let mut ids = [None; 3];
    let mut output = context.run_ui(headless_input(Vec::new()), |ui| {
        ids = xyz(
            ui,
            "focused-paste",
            &mut values,
            [0.0; 3],
            NumericOptions::default(),
        )
        .control_ids;
    });
    output.textures_delta.clear();
    let _ = context.run_ui(headless_input(Vec::new()), |ui| {
        ui.memory_mut(|memory| memory.request_focus(ids[0].unwrap()));
        let _ = xyz(
            ui,
            "focused-paste",
            &mut values,
            [0.0; 3],
            NumericOptions::default(),
        );
    });
    let mut paste_response = None;
    let mut output = context.run_ui(headless_input(vec![Event::Paste("0, 2, 3".into())]), |ui| {
        paste_response = Some(xyz(
            ui,
            "focused-paste",
            &mut values,
            [0.0; 3],
            NumericOptions::default(),
        ));
    });
    output.textures_delta.clear();
    assert!(paste_response.unwrap().changed);
    assert_eq!(values, [0.0, 2.0, 3.0]);

    let mut transaction = GestureTransaction::begin(values);
    transaction.preview([9.0, 8.0, 7.0]);
    let mut output = context.run_ui(
        headless_input(vec![Event::PointerButton {
            pos: pos2(20.0, 20.0),
            button: PointerButton::Secondary,
            pressed: true,
            modifiers: Modifiers::NONE,
        }]),
        |ui| {
            assert!(transaction.handle_cancel(ui));
        },
    );
    output.textures_delta.clear();
    assert_eq!(transaction.value(), &values);
    assert_eq!(transaction.cancel_count(), 1);
}

#[test]
fn scale_guard_is_explicit_for_zero_reset_and_paste() {
    let context = Context::default();
    let mut values = [2.0_f64, 3.0, 4.0];
    let mut ids = [None; 3];
    let mut output = context.run_ui(headless_input(Vec::new()), |ui| {
        ids = xyz(
            ui,
            "scale-guard",
            &mut values,
            [0.0; 3],
            NumericOptions::default(),
        )
        .control_ids;
    });
    output.textures_delta.clear();
    let _ = context.run_ui(headless_input(Vec::new()), |ui| {
        ui.memory_mut(|memory| memory.request_focus(ids[0].unwrap()));
        let _ = xyz(
            ui,
            "scale-guard",
            &mut values,
            [0.0; 3],
            NumericOptions::default(),
        );
    });
    let mut response = None;
    let mut output = context.run_ui(headless_input(vec![Event::Paste("0, 3, 4".into())]), |ui| {
        response = Some(xyz(
            ui,
            "scale-guard",
            &mut values,
            [0.0; 3],
            NumericOptions::default(),
        ));
    });
    output.textures_delta.clear();
    assert!(response.unwrap().changed);
    assert_eq!(values[0], 0.0);

    let guarded = NumericOptions {
        scale_guard: true,
        ..NumericOptions::default()
    };
    let mut guarded_ids = [None; 3];
    let mut output = context.run_ui(headless_input(Vec::new()), |ui| {
        guarded_ids = xyz(ui, "scale-guarded", &mut values, [0.0; 3], guarded.clone()).control_ids;
    });
    output.textures_delta.clear();
    let mut output = context.run_ui(headless_input(Vec::new()), |ui| {
        ui.memory_mut(|memory| memory.request_focus(guarded_ids[0].unwrap()));
        let _ = xyz(ui, "scale-guarded", &mut values, [0.0; 3], guarded.clone());
    });
    output.textures_delta.clear();
    let mut response = None;
    let mut output = context.run_ui(headless_input(vec![Event::Paste("0, 3, 4".into())]), |ui| {
        response = Some(xyz(
            ui,
            "scale-guarded",
            &mut values,
            [0.0; 3],
            guarded.clone(),
        ));
    });
    output.textures_delta.clear();
    assert!(response.unwrap().changed);
    assert_eq!(values[0], 0.001);
}

#[test]
fn scale_guard_clamps_drag_and_text_commit_writeback() {
    let context = Context::default();
    let options = NumericOptions {
        scale_guard: true,
        speed: 0.0001,
        ..NumericOptions::default()
    };
    let frame = |events| RawInput {
        screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(640.0, 480.0))),
        focused: true,
        events,
        ..Default::default()
    };

    let mut values = [0.0_f64, 2.0, 3.0];
    let mut rect = None;
    let mut output = context.run_ui(frame(Vec::new()), |ui| {
        let response = xyz(
            ui,
            "scale-guard-drag",
            &mut values,
            [0.0; 3],
            options.clone(),
        );
        rect = response.control_rects[0];
    });
    output.textures_delta.clear();
    let center = rect.unwrap().center();
    let mut output = context.run_ui(
        frame(vec![
            Event::PointerMoved(center),
            Event::PointerButton {
                pos: center,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]),
        |ui| {
            let _ = xyz(
                ui,
                "scale-guard-drag",
                &mut values,
                [0.0; 3],
                options.clone(),
            );
        },
    );
    output.textures_delta.clear();
    let mut output = context.run_ui(
        frame(vec![Event::PointerMoved(pos2(center.x + 1.0, center.y))]),
        |ui| {
            let _ = xyz(
                ui,
                "scale-guard-drag",
                &mut values,
                [0.0; 3],
                options.clone(),
            );
        },
    );
    output.textures_delta.clear();
    assert_eq!(values[0], 0.001);

    let mut text_values = [0.0_f64, 2.0, 3.0];
    let mut ids = [None; 3];
    let mut output = context.run_ui(frame(Vec::new()), |ui| {
        ids = xyz(
            ui,
            "scale-guard-text",
            &mut text_values,
            [0.0; 3],
            options.clone(),
        )
        .control_ids;
    });
    output.textures_delta.clear();
    let mut output = context.run_ui(frame(Vec::new()), |ui| {
        ui.memory_mut(|memory| memory.request_focus(ids[0].unwrap()));
        let _ = xyz(
            ui,
            "scale-guard-text",
            &mut text_values,
            [0.0; 3],
            options.clone(),
        );
    });
    output.textures_delta.clear();
    let mut output = context.run_ui(
        frame(vec![
            Event::Text("0".to_owned()),
            Event::Key {
                key: Key::Enter,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            },
        ]),
        |ui| {
            let _ = xyz(
                ui,
                "scale-guard-text",
                &mut text_values,
                [0.0; 3],
                options.clone(),
            );
        },
    );
    output.textures_delta.clear();
    assert_eq!(text_values[0], 0.001);
}

#[test]
fn frame_layout_has_equal_columns_and_exact_strip_height() {
    let context = Context::default();
    let mut values = [1.23456789_f64, 123456789.0, -987654321.0];
    let mut response = None;
    let mut output = context.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(300.0, 480.0))),
            max_texture_side: Some(4096),
            focused: true,
            ..Default::default()
        },
        |ui| {
            response = Some(xyz(
                ui,
                "layout-budget",
                &mut values,
                [0.0; 3],
                NumericOptions::default(),
            ));
        },
    );
    output.textures_delta.clear();
    let response = response.unwrap();
    let widths: Vec<_> = response
        .column_rects
        .into_iter()
        .flatten()
        .map(|rect| rect.width())
        .collect();
    assert_eq!(widths.len(), 3);
    let control_widths: Vec<_> = response
        .control_rects
        .into_iter()
        .flatten()
        .map(|rect| rect.width())
        .collect();
    assert!(control_widths.iter().all(|width| *width <= widths[0]));
    assert!((widths[0] - widths[1]).abs() <= 1.0);
    assert!((widths[1] - widths[2]).abs() <= 1.0);
    for (control, strip) in response
        .control_rects
        .into_iter()
        .zip(response.axis_strip_rects)
    {
        let (Some(control), Some(strip)) = (control, strip) else {
            panic!("missing frame geometry");
        };
        assert_eq!(strip.height(), control.height());
        assert_eq!(strip.width(), 3.0);
    }
}

#[test]
fn command_snap_accumulates_twenty_one_pixel_frames() {
    let context = Context::default();
    let mut values = [0.0_f64; 3];
    let options = NumericOptions {
        speed: 0.01,
        snap: 0.1,
        ..NumericOptions::default()
    };
    let frame = |events| RawInput {
        screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(640.0, 480.0))),
        focused: true,
        events,
        ..Default::default()
    };
    let mut ids = [None; 3];
    let mut output = context.run_ui(frame(Vec::new()), |ui| {
        ids = xyz(ui, "snap-frames", &mut values, [0.0; 3], options.clone()).control_ids;
    });
    output.textures_delta.clear();
    for frame_index in 0..=20 {
        let mut events = Vec::new();
        if frame_index == 0 {
            events.push(Event::PointerMoved(pos2(50.0, 10.0)));
            events.push(Event::PointerButton {
                pos: pos2(50.0, 10.0),
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers {
                    command: true,
                    ..Modifiers::NONE
                },
            });
        } else {
            events.push(Event::PointerMoved(pos2(50.0 + frame_index as f32, 10.0)));
        }
        let mut output = context.run_ui(frame(events), |ui| {
            let _ = xyz(ui, "snap-frames", &mut values, [0.0; 3], options.clone());
        });
        output.textures_delta.clear();
    }
    assert!((values[0] - 0.2).abs() < 1e-12);
}

#[test]
fn headless_drag_commits_only_on_release() {
    let context = Context::default();
    let mut values = [0.0_f64; 3];
    let frame = |events| RawInput {
        screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(640.0, 480.0))),
        focused: true,
        events,
        ..Default::default()
    };
    let mut output = context.run_ui(frame(Vec::new()), |ui| {
        let _ = xyz(
            ui,
            "drag-lifecycle",
            &mut values,
            [0.0; 3],
            NumericOptions::default(),
        );
    });
    output.textures_delta.clear();
    let mut preview = None;
    let mut output = context.run_ui(
        frame(vec![
            Event::PointerMoved(pos2(100.0, 10.0)),
            Event::PointerButton {
                pos: pos2(100.0, 10.0),
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]),
        |ui| {
            preview = Some(xyz(
                ui,
                "drag-lifecycle",
                &mut values,
                [0.0; 3],
                NumericOptions::default(),
            ));
        },
    );
    output.textures_delta.clear();
    let mut moved = None;
    let mut output = context.run_ui(frame(vec![Event::PointerMoved(pos2(130.0, 10.0))]), |ui| {
        moved = Some(xyz(
            ui,
            "drag-lifecycle",
            &mut values,
            [0.0; 3],
            NumericOptions::default(),
        ));
    });
    output.textures_delta.clear();
    let mut release = None;
    let mut output = context.run_ui(
        frame(vec![Event::PointerButton {
            pos: pos2(130.0, 10.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }]),
        |ui| {
            release = Some(xyz(
                ui,
                "drag-lifecycle",
                &mut values,
                [0.0; 3],
                NumericOptions::default(),
            ));
        },
    );
    output.textures_delta.clear();
    assert!(!preview.unwrap().committed);
    assert!(moved.unwrap().changed);
    assert!(release.unwrap().committed);
    assert_ne!(values, [0.0; 3]);
}

#[test]
fn headless_paste_without_focus_is_not_consumed() {
    let context = Context::default();
    let mut values = [0.0_f64; 3];
    let mut response = None;
    let mut output = context.run_ui(headless_input(vec![Event::Paste("4, 5, 6".into())]), |ui| {
        response = Some(xyz(
            ui,
            "paste-without-focus",
            &mut values,
            [0.0; 3],
            NumericOptions::default(),
        ));
    });
    output.textures_delta.clear();
    let response = response.unwrap();
    assert!(!response.changed);
    assert_eq!(values, [0.0; 3]);
}

#[test]
fn xyz_preview_links_preview_commit_and_cancel() {
    let context = Context::default();
    let values = [0.0_f64; 3];
    let mut transaction = GestureTransaction::begin(values);
    let frame = |events| RawInput {
        screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(640.0, 480.0))),
        focused: true,
        events,
        ..Default::default()
    };
    let mut output = context.run_ui(frame(Vec::new()), |ui| {
        let _ = xyz_preview(
            ui,
            "linked-gesture",
            &mut transaction,
            [0.0; 3],
            NumericOptions::default(),
        );
    });
    output.textures_delta.clear();
    let _ = context.run_ui(
        frame(vec![
            Event::PointerMoved(pos2(100.0, 10.0)),
            Event::PointerButton {
                pos: pos2(100.0, 10.0),
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]),
        |ui| {
            let _ = xyz_preview(
                ui,
                "linked-gesture",
                &mut transaction,
                [0.0; 3],
                NumericOptions::default(),
            );
        },
    );
    let mut outcome = GestureOutcome::Active;
    let mut output = context.run_ui(frame(vec![Event::PointerMoved(pos2(130.0, 10.0))]), |ui| {
        let (_, next) = xyz_preview(
            ui,
            "linked-gesture",
            &mut transaction,
            [0.0; 3],
            NumericOptions::default(),
        );
        outcome = next;
    });
    output.textures_delta.clear();
    assert_eq!(outcome, GestureOutcome::Previewed);
    let mut output = context.run_ui(
        frame(vec![Event::PointerButton {
            pos: pos2(130.0, 10.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }]),
        |ui| {
            let (_, next) = xyz_preview(
                ui,
                "linked-gesture",
                &mut transaction,
                [0.0; 3],
                NumericOptions::default(),
            );
            outcome = next;
        },
    );
    output.textures_delta.clear();
    assert_eq!(outcome, GestureOutcome::Committed);
    assert_eq!(transaction.commit_count(), 1);
    assert!(!transaction.is_active());

    let mut canceled = GestureTransaction::begin([1.0, 2.0, 3.0]);
    canceled.preview([4.0, 5.0, 6.0]);
    let mut output = context.run_ui(
        headless_input(vec![Event::Key {
            key: Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]),
        |ui| {
            let (_, next) = xyz_preview(
                ui,
                "linked-cancel",
                &mut canceled,
                [0.0; 3],
                NumericOptions::default(),
            );
            outcome = next;
        },
    );
    output.textures_delta.clear();
    assert_eq!(outcome, GestureOutcome::Canceled);
    assert_eq!(canceled.value(), &[1.0, 2.0, 3.0]);
    assert_eq!(canceled.cancel_count(), 1);
}

#[test]
fn b1b_long_values_keep_real_drag_values_inside_equal_columns() {
    let context = Context::default();
    let mut values = [0.0, 123_456.789, -0.5];
    let mut response = None;
    let mut output = context.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(300.0, 480.0))),
            focused: true,
            ..Default::default()
        },
        |ui| {
            response = Some(xyz(
                ui,
                "b1b-long-values",
                &mut values,
                [0.0; 3],
                NumericOptions::default(),
            ));
        },
    );
    output.textures_delta.clear();
    let response = response.unwrap();
    let columns: Vec<_> = response.column_rects.into_iter().flatten().collect();
    let controls: Vec<_> = response.control_rects.into_iter().flatten().collect();
    assert_eq!(columns.len(), 3);
    assert_eq!(controls.len(), 3);
    assert!((columns[0].width() - columns[1].width()).abs() <= 1.0);
    assert!((columns[1].width() - columns[2].width()).abs() <= 1.0);
    assert!((controls[0].width() - controls[1].width()).abs() <= 1.0);
    assert!((controls[1].width() - controls[2].width()).abs() <= 1.0);
    for (control, column) in controls.into_iter().zip(columns) {
        assert!(control.right() <= column.right() + 0.01);
    }
}

#[test]
fn b8a_read_only_menu_has_copy_and_disabled_write_actions() {
    let context = Context::default();
    let mut values = [1.0, 2.0, 3.0];
    let options = NumericOptions {
        read_only: true,
        ..NumericOptions::default()
    };
    let mut ids = [None; 3];
    let mut control_rect = None;
    let mut output = context.run_ui(headless_input(Vec::new()), |ui| {
        let response = xyz(ui, "b8a-readonly", &mut values, [0.0; 3], options.clone());
        ids = response.control_ids;
        control_rect = response.control_rects[0];
    });
    output.textures_delta.clear();
    let center = control_rect.expect("readonly control rect").center();
    let mut output = context.run_ui(
        headless_input(vec![
            Event::PointerMoved(center),
            Event::PointerButton {
                pos: center,
                button: PointerButton::Secondary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]),
        |ui| {
            let _ = xyz(ui, "b8a-readonly", &mut values, [0.0; 3], options.clone());
        },
    );
    output.textures_delta.clear();
    let mut output = context.run_ui(
        headless_input(vec![
            Event::PointerMoved(center),
            Event::PointerButton {
                pos: center,
                button: PointerButton::Secondary,
                pressed: false,
                modifiers: Modifiers::NONE,
            },
        ]),
        |ui| {
            let _ = xyz(ui, "b8a-readonly", &mut values, [0.0; 3], options.clone());
        },
    );
    output.textures_delta.clear();
    for key in [
        "numeric.reset_default",
        "numeric.copy_current",
        "numeric.copy_xyz",
        "numeric.paste_triple",
    ] {
        assert!(i18n::text(key, Language::En).is_some());
        assert!(i18n::text(key, Language::Zh).is_some());
    }

    let popup_id = ids[0].unwrap().with("readonly_menu").with("popup");
    let popup_rect = context
        .memory(|memory| memory.area_rect(popup_id))
        .expect("readonly context menu area");
    let item_height = context
        .style_of(eframe::egui::Theme::Dark)
        .spacing
        .interact_size
        .y;
    let copy_pos = pos2(
        popup_rect.center().x,
        popup_rect.top() + item_height * 1.5 + 4.0,
    );
    let mut output = context.run_ui(headless_input(vec![Event::PointerMoved(copy_pos)]), |ui| {
        let _ = xyz(ui, "b8a-readonly", &mut values, [0.0; 3], options.clone());
    });
    output.textures_delta.clear();
    let mut output = context.run_ui(
        headless_input(vec![
            Event::PointerMoved(copy_pos),
            Event::PointerButton {
                pos: copy_pos,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]),
        |ui| {
            let _ = xyz(ui, "b8a-readonly", &mut values, [0.0; 3], options.clone());
        },
    );
    output.textures_delta.clear();
    let output = context.run_ui(
        headless_input(vec![
            Event::PointerMoved(copy_pos),
            Event::PointerButton {
                pos: copy_pos,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            },
        ]),
        |ui| {
            let _ = xyz(ui, "b8a-readonly", &mut values, [0.0; 3], options.clone());
        },
    );
    assert!(
        output
            .platform_output
            .commands
            .contains(&OutputCommand::CopyText("1.000".to_owned()))
    );
}
