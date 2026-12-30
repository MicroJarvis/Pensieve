use eframe::egui::{
    self, Event, ImeEvent, Key, Modifiers, PointerButton, RawInput, Rect, pos2, vec2,
};
use pensieve_studio::input::{Action, Capture, Dispatcher, Layer, LayerKind, Owner};
use pensieve_ui::commands::Mode;
use pensieve_ui::i18n::Language;
use pensieve_viewport::Navigation;

fn rect() -> Rect {
    Rect::from_min_size(pos2(10., 20.), vec2(480., 240.))
}

fn key(key: Key, pressed: bool, modifiers: Modifiers) -> Event {
    Event::Key {
        key,
        physical_key: Some(key),
        pressed,
        repeat: false,
        modifiers,
    }
}

fn button(button: PointerButton, pos: egui::Pos2, pressed: bool, modifiers: Modifiers) -> Event {
    Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers,
    }
}

struct Replay {
    ctx: egui::Context,
    dispatcher: Dispatcher,
    time: f64,
}

impl Replay {
    fn new() -> Self {
        let mut replay = Self {
            ctx: egui::Context::default(),
            dispatcher: Dispatcher::default(),
            time: 0.,
        };
        replay.dispatcher.context.model = true;
        replay.dispatcher.context.project = true;
        replay.frame(vec![Event::PointerMoved(rect().center())]);
        replay
    }

    fn frame(&mut self, events: Vec<Event>) -> Navigation {
        self.time += 1. / 16.;
        let mut raw = RawInput {
            screen_rect: Some(rect()),
            focused: true,
            time: Some(self.time),
            events,
            ..Default::default()
        };
        self.dispatcher.raw_input_hook(&self.ctx, &mut raw);
        let mut output = self.ctx.run_ui(raw, |ui| {
            self.dispatcher.viewport(ui.ctx(), rect());
        });
        output.textures_delta.clear();
        self.dispatcher.camera()
    }

    fn frame_texts(&mut self, events: Vec<Event>) -> Vec<String> {
        self.time += 1. / 16.;
        let mut raw = RawInput {
            screen_rect: Some(rect()),
            focused: true,
            time: Some(self.time),
            events,
            ..Default::default()
        };
        self.dispatcher.raw_input_hook(&self.ctx, &mut raw);
        let mut output = self.ctx.run_ui(raw, |ui| {
            self.dispatcher.viewport(ui.ctx(), rect());
        });
        let texts = output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
                _ => None,
            })
            .collect();
        output.textures_delta.clear();
        texts
    }
}

#[test]
fn headless_frame_orbit_pan_zoom_and_clean_arbitration() {
    let mut replay = Replay::new();
    let start = replay.dispatcher.camera();
    let center = rect().center();
    replay.frame(vec![
        button(PointerButton::Primary, center, true, Modifiers::NONE),
        Event::PointerMoved(center + vec2(80., 20.)),
    ]);
    assert_eq!(replay.dispatcher.capture, Some(Capture::Orbit));
    assert_ne!(replay.dispatcher.camera(), start);
    replay.frame(vec![button(
        PointerButton::Primary,
        center + vec2(80., 20.),
        false,
        Modifiers::NONE,
    )]);
    assert!(replay.dispatcher.capture.is_none());

    replay.dispatcher.context.mode = Mode::Clean;
    let clean = replay.dispatcher.camera();
    replay.frame(vec![
        button(PointerButton::Primary, center, true, Modifiers::NONE),
        Event::PointerMoved(center + vec2(80., 20.)),
    ]);
    assert_eq!(replay.dispatcher.capture, Some(Capture::Stroke));
    assert_eq!(replay.dispatcher.camera(), clean);
    replay.frame(vec![
        key(Key::Escape, true, Modifiers::NONE),
        key(Key::Escape, false, Modifiers::NONE),
    ]);
    replay.frame(vec![
        button(PointerButton::Primary, center, true, Modifiers::ALT),
        Event::PointerMoved(center + vec2(80., 20.)),
    ]);
    assert_eq!(replay.dispatcher.capture, Some(Capture::Orbit));
    assert_ne!(replay.dispatcher.camera(), clean);

    replay.frame(vec![
        key(Key::Escape, true, Modifiers::NONE),
        key(Key::Escape, false, Modifiers::NONE),
    ]);
    let before_pan = replay.dispatcher.camera();
    replay.dispatcher.context.mode = Mode::Inspect;
    replay.frame(vec![
        Event::PointerMoved(center),
        Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(20., 8.),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::Start,
        },
    ]);
    assert_ne!(replay.dispatcher.camera(), before_pan);
    let before_zoom = replay.dispatcher.camera();
    replay.frame(vec![Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: vec2(0., 6.),
        modifiers: Modifiers::NONE,
        phase: egui::TouchPhase::Move,
    }]);
    assert_ne!(replay.dispatcher.camera(), before_zoom);
}

#[test]
fn headless_frame_fly_hint_speed_focus_and_capture_ownership() {
    let mut replay = Replay::new();
    let center = rect().center();
    let start = replay.dispatcher.camera();
    replay.frame(vec![button(
        PointerButton::Secondary,
        center,
        true,
        Modifiers::NONE,
    )]);
    assert!(replay.dispatcher.flying());
    assert_eq!(
        replay.dispatcher.deliveries[0].action,
        Some(Action::EnterFly)
    );
    assert_eq!(replay.dispatcher.deliveries[0].owner, Owner::Fly);
    assert!(replay.dispatcher.fly_hint_visible(replay.time));
    replay.frame(vec![key(Key::W, true, Modifiers::NONE)]);
    assert_ne!(replay.dispatcher.camera(), start);
    assert!(replay.dispatcher.velocity()[2] > 0.);
    replay.frame(vec![key(Key::W, true, Modifiers::SHIFT)]);
    assert!((replay.dispatcher.fly_speed() - 3.).abs() < 1e-12);
    replay.frame(vec![button(
        PointerButton::Secondary,
        center,
        false,
        Modifiers::NONE,
    )]);
    assert!(!replay.dispatcher.flying());
    assert_eq!(replay.dispatcher.velocity(), [0.; 3]);

    replay.dispatcher.set_fly(true);
    replay.frame(vec![key(Key::Q, true, Modifiers::NONE)]);
    assert!(replay.dispatcher.flying());
    replay.frame(vec![Event::WindowFocused(false)]);
    assert!(!replay.dispatcher.flying());
    assert!(replay.dispatcher.held().is_empty());
    assert_eq!(replay.dispatcher.velocity(), [0.; 3]);

    let mut replay = Replay::new();
    replay.dispatcher.capture = Some(Capture::Stroke);
    let before = replay.dispatcher.camera();
    replay.frame(vec![button(
        PointerButton::Secondary,
        center,
        true,
        Modifiers::NONE,
    )]);
    assert!(!replay.dispatcher.flying());
    assert_eq!(replay.dispatcher.capture, None);
    assert_eq!(replay.dispatcher.camera(), before);

    replay.dispatcher.open(Layer {
        id: egui::Id::new("modal"),
        kind: LayerKind::Modal,
        rect: rect(),
        child: None,
    });
    replay.frame(vec![button(
        PointerButton::Secondary,
        center,
        true,
        Modifiers::NONE,
    )]);
    assert!(!replay.dispatcher.flying());
    replay.frame(vec![Event::Ime(ImeEvent::Preedit {
        text: "x".into(),
        active_range_chars: None,
    })]);
    assert_eq!(replay.dispatcher.velocity(), [0.; 3]);
}

#[test]
fn headless_frame_fly_speed_hud_language_touchpad_and_orbit_modal_release() {
    let mut replay = Replay::new();
    let center = rect().center();
    replay.frame(vec![button(
        PointerButton::Secondary,
        center,
        true,
        Modifiers::NONE,
    )]);
    for _ in 0..49 {
        replay.frame(vec![]);
    }
    assert!(!replay.dispatcher.fly_hint_visible(replay.time));
    replay.frame(vec![Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: vec2(0., 1.),
        modifiers: Modifiers::NONE,
        phase: egui::TouchPhase::Move,
    }]);
    assert!(replay.dispatcher.fly_speed_hud_visible(replay.time));
    assert!(!replay.dispatcher.fly_hint_visible(replay.time));

    replay.dispatcher.set_fly(false);
    replay.dispatcher.set_language(Language::En);
    replay.dispatcher.set_fly(true);
    let english = replay.frame_texts(vec![]);
    assert!(english.iter().any(|text| text.starts_with("Fly:")));
    assert!(
        english
            .iter()
            .all(|text| !text.contains("飞行") && !text.contains("速度"))
    );
    replay.dispatcher.set_fly(false);
    replay.dispatcher.set_language(Language::Zh);
    replay.dispatcher.set_fly(true);
    let chinese = replay.frame_texts(vec![]);
    assert!(chinese.iter().any(|text| text.starts_with("飞行")));
    assert!(
        chinese
            .iter()
            .all(|text| !text.starts_with("Fly:") && !text.starts_with("Speed"))
    );

    replay.dispatcher.capture = Some(Capture::Orbit);
    replay.dispatcher.open(Layer {
        id: egui::Id::new("modal-orbit-release"),
        kind: LayerKind::Modal,
        rect: rect(),
        child: None,
    });
    assert_eq!(replay.dispatcher.capture, None);
    replay.frame(vec![Event::PointerMoved(center + vec2(80., 20.))]);
    assert_eq!(replay.dispatcher.capture, None);

    replay.dispatcher.set_fly(false);
    let before = replay.dispatcher.camera();
    replay.dispatcher.layers.clear();
    replay.frame(vec![Event::PointerMoved(center)]);
    replay.frame(vec![
        Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: vec2(0., 0.),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::Start,
        },
        Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: vec2(0., 1.),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::Move,
        },
        Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: vec2(0., 0.),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::End,
        },
    ]);
    assert_ne!(replay.dispatcher.camera(), before);
}
