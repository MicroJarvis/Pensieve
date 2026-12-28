//! Exercise the raw eframe hook, the camera actually submitted to Brush,
//! and the pixels sampled after completion. No physical keyboard required.
use super::{Screen, Studio, app, read};
use eframe::{
    App,
    egui::{self, Event::*, Key, pos2, vec2},
};
use pensieve_gpu::Handles;

pub(super) fn replay(
    native: &mut app::Native<Studio>,
    frame: &mut eframe::Frame,
    h: &Handles,
    screen: &mut Screen,
    scale: u32,
) {
    screen.ppp = scale as f32;
    screen.size = [480 * scale, 336 * scale];
    let mut time = screen.ctx.input(|i| i.time);
    let mut previous = None;
    let mut step = |name: &str, events, focused, x: f64, z: f64, moved| {
        time += 1. / 16.;
        let mut input = screen.input();
        input.events = events;
        // The second pass waits for the submitted frame without advancing flight.
        for pass in 0..2 {
            input.focused = focused;
            input.time = Some(time);
            input
                .viewports
                .get_mut(&input.viewport_id)
                .unwrap()
                .native_pixels_per_point = Some(screen.ppp);
            native.raw_input_hook(&screen.ctx, &mut input);
            let output = screen.ctx.run_ui(input, |ui| native.ui(ui, frame));
            let texture = screen.paint(output, frame, h, false, false);
            input = screen.input();
            if pass == 0 {
                continue;
            }

            let (rect, id, _, _) = native.app.sampled.expect("completed camera");
            let request = native.app.sampled_request.clone().unwrap();
            assert_eq!(request.size(), [480 * scale, 240 * scale]);
            let view = request
                .navigation()
                .camera(request.size(), None)
                .unwrap()
                .pose
                .world_to_camera();
            let t = view.translation;
            assert!(
                (t.x - x).abs() < 1e-12 && t.y.abs() < 1e-12 && (t.z - z).abs() < 1e-12,
                "{name}: {t:?}"
            );
            let pixels = read(h, &texture, rect, screen.ppp, true, true, false);
            let count = pixels.len();
            assert_eq!(count, (480 * 240 * scale * scale) as usize);
            let mut changed = 0;
            if let Some((last, old_view, old_pixels)) = previous.replace((id, view, pixels)) {
                let current = &previous.as_ref().unwrap().2;
                changed = current
                    .iter()
                    .zip(old_pixels)
                    .filter(|(a, b)| **a != *b)
                    .count();
                assert_eq!(id, last + u64::from(moved), "{name}");
                assert_eq!(view != old_view, moved, "{name}");
                assert_eq!(changed > 0, moved, "{name}");
            }
            eprintln!(
                "input scale={scale} step={name} frame={id} x={} z={} pixels={count} changed={changed}",
                t.x, t.z,
            );
        }
    };
    let key = |key, repeat| egui::Event::Key {
        key,
        physical_key: Some(key),
        pressed: true,
        repeat,
        modifiers: Default::default(),
    };
    let inside = pos2(100., 180.);
    let outside = pos2(50., 40.);
    let down = PointerButton {
        button: egui::PointerButton::Primary,
        pressed: true,
        pos: inside,
        modifiers: Default::default(),
    };
    let w = key(Key::W, false);
    let home = key(Key::Home, false);
    step("start", vec![PointerMoved(inside)], true, 0., 4., false);
    step(
        "drag",
        vec![w.clone(), down, PointerMoved(inside + vec2(20., 10.))],
        true,
        0.,
        3.75,
        true,
    );
    step("loss", vec![WindowFocused(false)], false, 0., 3.75, false);
    step(
        "regain",
        vec![WindowFocused(true), PointerMoved(inside)],
        true,
        0.,
        3.75,
        false,
    );
    step("repeat", vec![key(Key::W, true)], true, 0., 3.75, false);
    for i in 0..10 {
        step(&format!("idle{i}"), vec![], true, 0., 3.75, false);
    }
    step("reset", vec![home.clone()], true, 0., 4., true);
    step("press", vec![w.clone()], true, 0., 3.75, true);
    step("rawLoss", vec![], false, 0., 3.75, false);
    step("rawFresh", vec![w.clone()], true, 0., 3.5, true);
    step("gone", vec![PointerGone], true, 0., 3.5, false);
    step("fresh", vec![w], true, 0., 3.25, true);
    step(
        "rapid",
        vec![
            WindowFocused(false),
            WindowFocused(true),
            key(Key::D, false),
        ],
        true,
        -0.25,
        3.25,
        true,
    );
    step("held", vec![], true, -0.5, 3.25, true);
    step(
        "outside",
        vec![home.clone(), PointerMoved(outside)],
        true,
        0.,
        4.,
        true,
    );
    let wheel = MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: vec2(0., 240.),
        modifiers: Default::default(),
        phase: egui::TouchPhase::Move,
    };
    for (name, zoom) in [("wheel", wheel), ("pinch", Zoom(2.))] {
        step(
            &format!("{name}Out"),
            vec![zoom.clone(), PointerMoved(inside)],
            true,
            0.,
            4.,
            false,
        );
        step(
            &format!("{name}In"),
            vec![zoom, PointerMoved(outside)],
            true,
            0.,
            2.,
            true,
        );
        step(
            &format!("{name}Reset"),
            vec![home.clone()],
            true,
            0.,
            4.,
            true,
        );
    }
}
