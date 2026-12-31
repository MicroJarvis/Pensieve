use eframe::egui::{self, Event, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
use pensieve_ui::{
    hud::{Action, AxisPreset, Hud},
    i18n::{self, Language},
};
use pensieve_viewport::Navigation;

#[cfg(target_os = "macos")]
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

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
    view.focus_bounds_arrays(bounds, bounds);
    assert!(view.focus_distance(None) >= 0.5);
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
fn hud_focus_rect_avoids_floating_card_and_axis_hover_has_one_ring() {
    let ctx = egui::Context::default();
    let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(959., 640.));
    let floating = Rect::from_min_size(Pos2::new(752., 575.), Vec2::new(195., 56.));
    let mut hud = Hud::default();
    let mut output = ctx.run_ui(RawInput::default(), |ctx| {
        let painter = ctx.layer_painter(egui::LayerId::background());
        hud.show_with_focus(
            &painter,
            viewport,
            Navigation::default(),
            true,
            true,
            Some(floating),
            false,
            false,
            Language::En,
        );
    });
    output.textures_delta.clear();
    let focus = hud.rects()[1].unwrap();
    assert!(!focus.intersects(floating));
    assert!(focus.left() >= viewport.left() + 8.);
    assert!(focus.right() <= viewport.right() - 8.);
    let axis_center = hud.rects()[0].unwrap().center();
    hud.capture(&[Event::PointerMoved(axis_center)], 0.3);
    let mut output = ctx.run_ui(RawInput::default(), |ctx| {
        let painter = ctx.layer_painter(egui::LayerId::background());
        hud.show_with_focus(
            &painter,
            viewport,
            Navigation::default(),
            true,
            true,
            Some(floating),
            false,
            false,
            Language::En,
        );
    });
    let rings = output
        .shapes
        .iter()
        .filter(|shape| {
            matches!(
                &shape.shape,
                egui::Shape::Circle(circle) if circle.stroke.color == egui::Color32::WHITE
            )
        })
        .count();
    assert_eq!(rings, 1);
    output.textures_delta.clear();
}

#[test]
fn axis_preset_same_axis_click_flips_to_the_opposite_end() {
    let home = Navigation::default();
    let positive_z = AxisPreset::PositiveZ.target(home);
    let second_positive_z = AxisPreset::PositiveZ.target(positive_z);
    assert_eq!(second_positive_z, home);
    let positive_x = AxisPreset::PositiveX.target(home);
    let second_positive_x = AxisPreset::PositiveX.target(positive_x);
    assert_eq!(second_positive_x, AxisPreset::NegativeX.target(home));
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

#[cfg(target_os = "macos")]
#[test]
fn focus_gizmo_presets_native_metal_frames() {
    use app::scene_multiselect_metal_frames;
    use std::time::Duration;

    scene_multiselect_metal_frames(|desktop, model, _other, _blank| {
        desktop.click(desktop.label(model));
        for _ in 0..3 {
            desktop.draw(vec![]);
        }
        let hud_focus = desktop.native.app.hud.rects()[1].expect("Focus HUD rect");
        let axis = desktop.native.app.hud.rects()[0].expect("axis HUD rect");
        let before_project = desktop.native.app.viewer.project().cloned();
        let before_camera = desktop.native.app.input.as_ref().unwrap().camera();

        desktop.draw(vec![
            Event::PointerMoved(hud_focus.center()),
            click(hud_focus.center()),
        ]);
        desktop.draw(vec![]);
        assert_eq!(desktop.native.app.viewer.project().cloned(), before_project);
        assert_eq!(
            desktop.native.app.input.as_ref().unwrap().camera(),
            before_camera,
            "Focus click must not penetrate to the camera dispatcher"
        );

        desktop.draw(vec![click(hud_focus.center())]);
        desktop.draw(vec![]);
        assert_eq!(desktop.native.app.viewer.project().cloned(), before_project);

        let negative_x = axis.center() + Vec2::new(-24., 0.);
        desktop.draw(vec![Event::PointerMoved(negative_x), click(negative_x)]);
        for _ in 0..3 {
            desktop.draw(vec![]);
        }
        let start = desktop
            .native
            .app
            .sampled_request
            .as_ref()
            .unwrap()
            .navigation();
        assert_ne!(
            start, before_camera,
            "axis preset click must be owned by the HUD transition"
        );

        std::thread::sleep(Duration::from_millis(100));
        desktop.draw(vec![]);
        for _ in 0..3 {
            desktop.draw(vec![]);
        }
        let midpoint = desktop
            .native
            .app
            .sampled_request
            .as_ref()
            .unwrap()
            .navigation();
        assert_ne!(
            midpoint, start,
            "axis preset should move by the 90 ms midpoint"
        );
        assert_ne!(
            midpoint, before_camera,
            "midpoint must be a real transition sample"
        );

        std::thread::sleep(Duration::from_millis(120));
        desktop.draw(vec![]);
        for _ in 0..3 {
            desktop.draw(vec![]);
        }
        let settled = desktop
            .native
            .app
            .sampled_request
            .as_ref()
            .unwrap()
            .navigation();
        assert_ne!(settled, midpoint);
        assert_ne!(
            settled, before_camera,
            "HUD transition must settle on the selected axis preset"
        );
        // The shared shell fixture resumes with a strict postcondition that
        // all groups are expanded. Restore that state after exercising HUD
        // routing so this standalone Metal check cannot contaminate the
        // retained shell regression.
        desktop.open_menu(_blank);
        desktop.choose("Expand all");
        desktop.draw(vec![]);
        println!(
            "PASS Native<Studio> Metal focus_gizmo_presets focus/double-click/axis midpoint/settled consumption"
        );
    });
}
