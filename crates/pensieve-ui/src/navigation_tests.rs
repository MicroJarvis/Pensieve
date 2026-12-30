use super::*;
use egui::{RawInput, pos2, vec2};

#[derive(Default)]
struct Replay {
    ctx: Context,
    controls: CameraControls,
    time: f64,
}

impl Replay {
    fn step(&mut self, scale: f32, focused: bool, events: Vec<Event>) -> Navigation {
        self.time += 1. / 16.;
        let rect = Rect::from_min_size(pos2(10., 30.), vec2(480., 240.));
        let mut raw = RawInput {
            screen_rect: Some(rect),
            time: Some(self.time),
            focused,
            events,
            ..Default::default()
        };
        raw.viewports
            .get_mut(&raw.viewport_id)
            .unwrap()
            .native_pixels_per_point = Some(scale);
        self.controls.capture(&raw);
        let mut output = self.ctx.run_ui(raw, |ui| {
            assert_eq!(ui.ctx().pixels_per_point(), scale);
            self.controls.update(ui.ctx(), rect);
        });
        output.textures_delta.clear();
        self.controls.view
    }
}

fn key(key: Key, pressed: bool) -> Event {
    Event::Key {
        key,
        physical_key: None,
        pressed,
        repeat: false,
        modifiers: Default::default(),
    }
}

fn button(button: PointerButton, pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers: Default::default(),
    }
}

fn wheel(delta: f32) -> Event {
    Event::MouseWheel {
        unit: MouseWheelUnit::Point,
        delta: vec2(0., delta),
        modifiers: Default::default(),
        phase: egui::TouchPhase::Move,
    }
}

fn drag(button_id: PointerButton, end: Pos2) -> Vec<Event> {
    vec![
        button(button_id, pos2(110., 130.), true),
        Event::PointerMoved(end),
        button(button_id, end, false),
    ]
}

type Matrix = [[f64; 4]; 4];

fn check_matrix(actual: Matrix, expected: Matrix) {
    for (a, b) in actual.iter().flatten().zip(expected.iter().flatten()) {
        assert!(
            (a - b).abs() < 1e-12,
            "actual={actual:?} expected={expected:?}"
        );
    }
}

#[test]
fn navigation_dpi_trace() {
    // Bounds center (2,-1,3), radius 2. R = Rx(30°) Ry(-90°).
    // The last column is -R center + (0,0,d) plus the accumulated
    // inverse camera translation in the rotated basis.
    let c = 3_f64.sqrt() / 2.;
    let a = 1. + c;
    let b = 0.5 - 2. * c;
    let home = [
        [1., 0., 0., -2.],
        [0., 1., 0., 1.],
        [0., 0., 1., 5.],
        [0., 0., 0., 1.],
    ];
    let rotated = |x, y, z| {
        [
            [0., 0., -1., 3. + x],
            [-0.5, c, 0., a + y],
            [c, 0.5, 0., b + z],
            [0., 0., 0., 1.],
        ]
    };
    let mut first = Replay::default();
    let mut second = Replay::default();
    let mut switching = Replay::default();
    let mut scale = 1.;
    let mut stage = |name, events: Vec<Event>, expected: Matrix, distance: f64, offset_sq: f64| {
        scale = 3. - scale;
        let mut pair = None;
        for (replay, dpi) in [(&mut first, 1.), (&mut second, 2.), (&mut switching, scale)] {
            let view = replay.step(dpi, true, events.clone());
            let size = [480 * dpi as u32, 240 * dpi as u32];
            let camera = view
                .camera(size, Some(([0., -2., 2.].into(), [4., 0., 4.].into())))
                .unwrap();
            let pose = camera.pose.world_to_camera();
            let mut matrix = [[0.; 4]; 4];
            for (i, row) in matrix[..3].iter_mut().enumerate() {
                *row = pose.matrix3.row(i).extend(pose.translation[i]).to_array();
            }
            matrix[3][3] = 1.;
            let k = camera.intrinsics;
            let [w, h] = k.size().as_dvec2().to_array();
            let near = camera.clip.near();
            let q = 1. / (1. - near / camera.clip.far());
            let projection = [
                [2. * k.focal().x / w, 0., 2. * k.center().x / w - 1., 0.],
                [0., -2. * k.focal().y / h, 1. - 2. * k.center().y / h, 0.],
                [0., 0., q, -near * q],
                [0., 0., 1., 0.],
            ];
            let n = distance / 4.;
            let far = distance + 8. + offset_sq.sqrt();
            let depth = far / (far - n);
            let expected_projection = [
                [1., 0., 0., 0.],
                [0., -2., 0., 0.],
                [0., 0., depth, -n * depth],
                [0., 0., 1., 0.],
            ];
            println!(
                "{name} dpi={dpi} view={matrix:?} expected={expected:?} projection={projection:?} expected={expected_projection:?}"
            );
            check_matrix(matrix, expected);
            check_matrix(projection, expected_projection);
            assert_eq!(k.size().to_array(), size);
            let (other, other_projection) = *pair.get_or_insert((matrix, projection));
            check_matrix(matrix, other);
            check_matrix(projection, other_projection);
        }
    };
    stage("fit", vec![], home, 8., 0.);
    stage(
        "orbit",
        drag(PointerButton::Primary, pos2(230., 170.)),
        rotated(0., 0., 8.),
        8.,
        0.,
    );
    stage(
        "pan",
        drag(PointerButton::Secondary, pos2(140., 115.)),
        rotated(1., -0.5, 8.),
        8.,
        1.25,
    );
    stage(
        "zoom",
        vec![Event::PointerMoved(pos2(140., 115.)), wheel(240.)],
        rotated(1., -0.5, 4.),
        4.,
        1.25,
    );
    stage(
        "reverse-zoom",
        vec![Event::PointerMoved(pos2(140., 115.)), wheel(-240.)],
        rotated(1., -0.5, 8.),
        8.,
        1.25,
    );
    stage(
        "pinch",
        vec![Event::PointerMoved(pos2(140., 115.)), Event::Zoom(2.)],
        rotated(1., -0.5, 4.),
        4.,
        1.25,
    );
    stage("scale", vec![], rotated(1., -0.5, 4.), 4., 1.25);
    stage(
        "W",
        vec![key(Key::W, true)],
        rotated(1., -0.5, 3.75),
        4.,
        1.3125,
    );
    stage("hold", vec![], rotated(1., -0.5, 3.5), 4., 1.5);
    stage(
        "D",
        vec![key(Key::W, false), key(Key::D, true)],
        rotated(0.75, -0.5, 3.5),
        4.,
        1.0625,
    );
    stage(
        "S",
        vec![key(Key::D, false), key(Key::S, true)],
        rotated(0.75, -0.5, 3.75),
        4.,
        0.875,
    );
    stage(
        "A",
        vec![key(Key::S, false), key(Key::A, true)],
        rotated(1., -0.5, 3.75),
        4.,
        1.3125,
    );
    stage(
        "release",
        vec![key(Key::A, false)],
        rotated(1., -0.5, 3.75),
        4.,
        1.3125,
    );
    stage(
        "focus",
        vec![key(Key::F, true)],
        rotated(0., 0., 8.),
        8.,
        0.,
    );
    stage("reset", vec![key(Key::Home, true)], home, 8., 0.);
}

#[test]
fn navigation_interruptions_require_new_input() {
    use PointerButton::{Middle, Primary};
    let start = pos2(100., 100.);
    let moved = Event::PointerMoved(pos2(150., 120.));
    for (focused, events) in [
        (false, vec![]),
        (
            true,
            vec![Event::WindowFocused(false), Event::WindowFocused(true)],
        ),
        (true, vec![Event::PointerGone]),
        (true, vec![Event::PointerMoved(Pos2::ZERO)]),
        (true, vec![key(Key::Escape, true)]),
        (
            true,
            vec![key(Key::W, false), button(Primary, start, false)],
        ),
    ] {
        println!("interrupt focused={focused} events={events:?}");
        let mut r = Replay::default();
        let before = r.step(
            1.,
            true,
            vec![
                key(Key::W, true),
                button(Primary, start, true),
                moved.clone(),
            ],
        );
        assert_ne!(before, Navigation::default());
        assert_eq!(before, r.step(1., focused, events));
        assert_eq!(
            before,
            r.step(
                1.,
                true,
                vec![Event::WindowFocused(true), Event::PointerMoved(start)]
            )
        );
        for _ in 0..8 {
            assert_eq!(before, r.step(1., true, vec![]));
        }
        assert_eq!(
            before,
            r.step(
                1.,
                true,
                vec![key(Key::W, false), button(Primary, start, false)]
            )
        );
        let resumed = r.step(1., true, vec![key(Key::W, true)]);
        assert_ne!(resumed, before);
        assert_eq!(resumed, r.step(1., true, vec![key(Key::W, false)]));
        assert_ne!(resumed, r.step(1., true, drag(Middle, pos2(180., 170.))));
    }
    let mut r = Replay::default();
    let idle = r.step(1., true, vec![button(Primary, start, true)]);
    assert_eq!(idle, r.step(2., true, vec![moved.clone()]));
    assert_eq!(
        idle,
        r.step(
            2.,
            true,
            vec![
                Event::PointerMoved(Pos2::ZERO),
                wheel(120.),
                button(Primary, Pos2::ZERO, true),
                moved
            ]
        )
    );
}

#[test]
fn navigation_ordered_input() {
    use Event::{PointerGone, PointerMoved, WindowFocused, Zoom};
    let inside = PointerMoved(pos2(100., 180.));
    let outside = PointerMoved(pos2(50., 10.));
    for dpi in [1., 2.] {
        for zoom in [wheel(240.), Zoom(2.)] {
            let mut r = Replay::default();
            let home = r.step(dpi, true, vec![outside.clone()]);
            assert_eq!(home, r.step(dpi, true, vec![zoom.clone(), inside.clone()]));
            let close = r.step(dpi, true, vec![zoom.clone(), outside.clone()]);
            assert_ne!(home, close);
            let reset = key(Key::Home, true);
            assert_eq!(
                close,
                r.step(dpi, true, vec![reset.clone(), inside.clone(), zoom.clone()])
            );
            assert_eq!(
                home,
                r.step(
                    dpi,
                    true,
                    vec![reset.clone(), outside.clone(), zoom.clone()]
                )
            );
            for interrupt in [
                vec![PointerGone],
                vec![WindowFocused(false), WindowFocused(true)],
            ] {
                r.step(dpi, true, vec![inside.clone()]);
                let mut events = interrupt;
                events.extend([zoom.clone(), inside.clone()]);
                assert_eq!(home, r.step(dpi, true, events));
            }
            assert_eq!(home, r.step(dpi, false, vec![]));
            assert_eq!(
                home,
                r.step(
                    dpi,
                    true,
                    vec![inside.clone(), zoom.clone(), WindowFocused(true)]
                )
            );
            r.step(dpi, true, vec![inside.clone()]);
            assert_eq!(
                home,
                r.step(3. - dpi, true, vec![zoom.clone(), inside.clone()])
            );
            assert_eq!(close, r.step(3. - dpi, true, vec![zoom]));
        }
        let mut r = Replay::default();
        r.step(dpi, true, vec![]);
        let mut repeat = key(Key::W, true);
        if let Event::Key { repeat, .. } = &mut repeat {
            *repeat = true;
        }
        let start = r.step(
            dpi,
            true,
            vec![
                key(Key::W, true),
                button(PointerButton::Primary, pos2(110., 130.), true),
                inside.clone(),
            ],
        );
        assert_eq!(start, r.step(dpi, false, vec![WindowFocused(false)]));
        assert_eq!(
            start,
            r.step(
                dpi,
                true,
                vec![WindowFocused(true), PointerMoved(pos2(180., 130.))]
            )
        );
        assert_eq!(start, r.step(dpi, true, vec![repeat.clone()]));
        for _ in 0..10 {
            assert_eq!(start, r.step(dpi, true, vec![]));
        }
        for (focused, events) in [(false, vec![]), (true, vec![PointerGone])] {
            let held = r.step(dpi, true, vec![key(Key::W, true)]);
            assert_eq!(held, r.step(dpi, focused, events));
            let fresh = r.step(dpi, true, vec![key(Key::W, true)]);
            assert_ne!(held, fresh);
            let repeated = r.step(dpi, true, vec![repeat.clone()]);
            assert_ne!(fresh, repeated);
            assert_ne!(repeated, r.step(dpi, true, vec![]));
        }
        let d = r.step(dpi, true, vec![key(Key::D, true)]);
        let next = r.step(
            dpi,
            true,
            vec![
                WindowFocused(false),
                key(Key::W, true),
                WindowFocused(true),
                key(Key::D, true),
            ],
        );
        assert_ne!(d, next);
        assert_eq!(r.controls.held, [false, false, false, true]);
        println!("ordered dpi_scale={dpi} repeat_idle=10 fresh=raw,gone rapid=D zoom=wheel,pinch");
    }
}

#[test]
fn selection_drag_keeps_the_camera_still_but_pan_remains_available() {
    let ctx = Context::default();
    let rect = Rect::from_min_size(pos2(10., 30.), vec2(480., 240.));
    let mut controls = CameraControls::default();
    let start = controls.view;
    for button in [PointerButton::Primary, PointerButton::Secondary] {
        let input = RawInput {
            screen_rect: Some(rect),
            events: drag(button, pos2(150., 160.)),
            ..Default::default()
        };
        controls.capture(&input);
        let mut output = ctx.run_ui(input, |ui| {
            controls.update_selecting(ui.ctx(), rect);
        });
        output.textures_delta.clear();
        assert_eq!(controls.view == start, button == PointerButton::Primary);
    }
}

#[test]
fn orbit_zoom_is_bounded_and_trackpad_pan_stays_in_the_viewport() {
    let ctx = Context::default();
    let rect = Rect::from_min_size(pos2(10., 30.), vec2(480., 240.));
    let mut controls = CameraControls::default();
    let mut frame = |events| -> Navigation {
        let input = RawInput {
            screen_rect: Some(rect),
            events,
            ..Default::default()
        };
        controls.capture(&input);
        let mut output = ctx.run_ui(input, |ui| {
            controls.update(ui.ctx(), rect);
        });
        output.textures_delta.clear();
        controls.view
    };
    let home = frame(vec![Event::PointerMoved(rect.center())]);
    let near = frame(vec![wheel(1_000_000.)])
        .camera([480, 240], None)
        .unwrap()
        .pose
        .camera_to_world()
        .translation
        .length();
    assert!((near - pensieve_viewport::Navigation::MIN_DISTANCE).abs() < 1e-12);
    let far = frame(vec![wheel(-1_000_000.)])
        .camera([480, 240], None)
        .unwrap()
        .pose
        .camera_to_world()
        .translation
        .length();
    assert!((far - pensieve_viewport::Navigation::MAX_DISTANCE).abs() < 1e-10);
    let _ = frame(vec![
        Event::MouseWheel {
            unit: MouseWheelUnit::Point,
            delta: vec2(24., 12.),
            modifiers: Default::default(),
            phase: egui::TouchPhase::Start,
        },
        Event::MouseWheel {
            unit: MouseWheelUnit::Point,
            delta: vec2(24., 12.),
            modifiers: Default::default(),
            phase: egui::TouchPhase::Move,
        },
    ]);
    assert_ne!(controls.view, home);
}

#[test]
fn touchpad_phases_pan_without_zoom_and_convert_line_units() {
    let ctx = Context::default();
    let rect = Rect::from_min_size(pos2(10., 30.), vec2(480., 240.));
    let run = |unit, delta| {
        let mut controls = CameraControls::default();
        let input = RawInput {
            screen_rect: Some(rect),
            events: vec![
                Event::PointerMoved(rect.center()),
                Event::MouseWheel {
                    unit,
                    delta: vec2(0., 0.),
                    modifiers: Default::default(),
                    phase: egui::TouchPhase::Start,
                },
                Event::MouseWheel {
                    unit,
                    delta: vec2(0., delta),
                    modifiers: Default::default(),
                    phase: egui::TouchPhase::Move,
                },
                Event::MouseWheel {
                    unit,
                    delta: vec2(0., 0.),
                    modifiers: Default::default(),
                    phase: egui::TouchPhase::End,
                },
            ],
            ..Default::default()
        };
        controls.capture(&input);
        let mut output = ctx.run_ui(input, |ui| {
            controls.update(ui.ctx(), rect);
        });
        output.textures_delta.clear();
        controls.view
    };
    let home = Navigation::default();
    let point = run(MouseWheelUnit::Point, 1.);
    let line = run(MouseWheelUnit::Line, 1.);
    let translation = |view: Navigation| {
        view.camera([480, 240], None)
            .unwrap()
            .pose
            .camera_to_world()
            .translation
    };
    let point_offset = (translation(point) - translation(home)).length();
    let line_offset = (translation(line) - translation(home)).length();
    assert!(point_offset > 0.);
    assert!((line_offset / point_offset - 40.).abs() < 1e-10);

    let mut controls = CameraControls::default();
    let input = RawInput {
        screen_rect: Some(rect),
        events: vec![
            Event::PointerMoved(rect.center()),
            Event::MouseWheel {
                unit: MouseWheelUnit::Point,
                delta: vec2(0., 0.),
                modifiers: Default::default(),
                phase: egui::TouchPhase::Start,
            },
            Event::MouseWheel {
                unit: MouseWheelUnit::Point,
                delta: vec2(0., 12.),
                modifiers: Default::default(),
                phase: egui::TouchPhase::Move,
            },
            Event::MouseWheel {
                unit: MouseWheelUnit::Point,
                delta: vec2(0., 0.),
                modifiers: Default::default(),
                phase: egui::TouchPhase::End,
            },
        ],
        ..Default::default()
    };
    controls.capture(&input);
    let mut output = ctx.run_ui(input, |ui| {
        controls.update(ui.ctx(), rect);
    });
    output.textures_delta.clear();
    let panned = controls.view;
    let input = RawInput {
        screen_rect: Some(rect),
        events: vec![Event::MouseWheel {
            unit: MouseWheelUnit::Point,
            delta: vec2(0., 240.),
            modifiers: Default::default(),
            phase: egui::TouchPhase::Move,
        }],
        ..Default::default()
    };
    controls.capture(&input);
    let mut output = ctx.run_ui(input, |ui| {
        controls.update(ui.ctx(), rect);
    });
    output.textures_delta.clear();
    assert_ne!(controls.view, panned);
}
