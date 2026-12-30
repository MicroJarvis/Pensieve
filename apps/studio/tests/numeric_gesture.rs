use eframe::egui::{Context, Event, Key, Modifiers, RawInput, Rect, pos2, vec2};
use pensieve_studio::gesture::{GestureOutcome, GestureTransaction};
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
}

fn headless_input(events: Vec<Event>) -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(640.0, 480.0))),
        focused: true,
        events,
        ..Default::default()
    }
}

#[test]
fn headless_xyz_paste_and_read_only_are_frame_deterministic() {
    let context = Context::default();
    let mut values = [0.0_f64; 3];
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
    assert!(!second.unwrap().changed);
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
