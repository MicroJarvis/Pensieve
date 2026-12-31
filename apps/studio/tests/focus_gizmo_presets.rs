use eframe::egui::{self, Event, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
use pensieve_ui::{
    hud::{Action, AxisPreset, Hud},
    i18n::{self, Language},
};
use pensieve_viewport::Navigation;

fn key(key: Key) -> Event {
    Event::Key {
        key,
        physical_key: Some(key),
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    }
}

fn click(pos: Pos2) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    }
}

#[test]
fn focus_bounds_degenerate_and_clamped_distance_are_deterministic() {
    let bounds = Navigation::bounds_from_points([[3., 3., 3.], [3., 3., 3.]]);
    let mut view = Navigation::default();
    view.focus_bounds_arrays(bounds);
    assert!((view.focus_distance(None) - 2.0).abs() < 1e-12);
}

#[test]
fn hud_focus_double_click_and_axis_click_are_consumed() {
    let ctx = egui::Context::default();
    let viewport = Rect::from_min_size(Pos2::new(0., 0.), Vec2::new(640., 480.));
    let mut hud = Hud::default();
    let mut output = ctx.run_ui(RawInput::default(), |ctx| {
        let painter = ctx.layer_painter(egui::LayerId::background());
        hud.show(
            &painter,
            viewport,
            Navigation::default(),
            true,
            true,
            false,
            Language::En,
        );
    });
    output.textures_delta.clear();
    let focus = hud.rects()[1].unwrap().center();
    hud.capture(&[click(focus)], 0.1);
    assert_eq!(hud.take_actions(), vec![Action::Focus]);
    hud.capture(&[click(focus)], 0.2);
    assert_eq!(hud.take_actions(), vec![Action::Reset]);
    let axis = hud.rects()[0].unwrap();
    hud.capture(&[click(axis.center() + Vec2::new(24., 0.))], 0.3);
    assert_eq!(
        hud.take_actions(),
        vec![Action::Preset(AxisPreset::PositiveX)]
    );
}

#[test]
fn hud_keyboard_focus_and_catalog_are_bilingual() {
    let mut hud = Hud::default();
    hud.capture_keys(&[key(Key::F), key(Key::Home)]);
    assert_eq!(hud.take_actions(), vec![Action::Focus, Action::Reset]);
    i18n::validate_catalog().unwrap();
    for key in [
        "hud.focus",
        "hud.reset",
        "hud.front",
        "hud.top",
        "hud.right",
        "hud.isometric",
        "hud.axis_x",
        "hud.axis_y",
        "hud.axis_z",
    ] {
        assert!(i18n::text(key, Language::Zh).is_some());
        assert!(i18n::text(key, Language::En).is_some());
    }
}
