use eframe::egui::{
    self, Event, ImeEvent, Key, Modifiers, PointerButton, RawInput, Rect, pos2, vec2,
};
use pensieve_studio::input::{Action, Capture, Dispatcher, Layer, LayerKind, Owner, Text};
use pensieve_ui::commands::{Command, Disabled, Focus, Mode, Target};
use pensieve_viewport::Navigation;

fn key(key: Key, pressed: bool, repeat: bool, modifiers: Modifiers) -> Event {
    Event::Key {
        key,
        physical_key: Some(key),
        pressed,
        repeat,
        modifiers,
    }
}
fn down(k: Key) -> Event {
    key(k, true, false, Modifiers::NONE)
}
fn up(k: Key) -> Event {
    key(k, false, false, Modifiers::NONE)
}
fn repeated(k: Key) -> Event {
    key(k, true, true, Modifiers::NONE)
}
fn primary(k: Key) -> Event {
    key(k, true, false, Modifiers::COMMAND)
}
fn button(button: PointerButton, pressed: bool) -> Event {
    Event::PointerButton {
        pos: pos2(110., 110.),
        button,
        pressed,
        modifiers: Modifiers::NONE,
    }
}
fn right(pressed: bool) -> Event {
    button(PointerButton::Secondary, pressed)
}
fn rect() -> Rect {
    Rect::from_min_size(pos2(10., 10.), vec2(400., 200.))
}
fn layer(id: u8, kind: LayerKind, child: Option<Text>) -> Layer {
    Layer {
        id: egui::Id::new(id),
        kind,
        rect: Rect::from_min_size(pos2(15., 15.), vec2(20., 20.)),
        child,
    }
}
fn preedit(text: &str) -> Event {
    Event::Ime(ImeEvent::Preedit {
        text: text.into(),
        active_range_chars: None,
    })
}
fn wheel() -> Event {
    Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: vec2(0., 6.),
        modifiers: Modifiers::NONE,
        phase: egui::TouchPhase::Move,
    }
}
fn position(camera: Navigation) -> [f64; 3] {
    camera
        .camera([400, 200], None)
        .unwrap()
        .pose
        .camera_to_world()
        .translation
        .to_array()
}

#[derive(Default)]
struct Replay {
    d: Dispatcher,
    ctx: egui::Context,
}

impl Replay {
    fn new() -> Self {
        let mut r = Self::default();
        r.d.context.model = true;
        r.d.context.project = true;
        r.d.context.editable_target = true;
        r.d.context.can_undo = true;
        r.step(vec![]);
        r.step(vec![Event::PointerMoved(rect().center())]);
        r
    }

    fn step(&mut self, events: Vec<Event>) -> Vec<Action> {
        self.frame(events, true, |_| {})
    }

    fn frame(
        &mut self,
        events: Vec<Event>,
        focused: bool,
        mut draw: impl FnMut(&mut egui::Ui),
    ) -> Vec<Action> {
        let frame = self.ctx.cumulative_frame_nr();
        let mut raw = RawInput {
            events: events.clone(),
            time: Some(frame as f64 / 16.),
            focused,
            ..Default::default()
        };
        let start = position(self.d.camera());
        self.d.raw_input_hook(&self.ctx, &mut raw);
        let mut output = self.ctx.run_ui(raw, |ui| {
            draw(ui);
            let first = self.d.viewport(ui.ctx(), rect());
            assert_eq!(first, self.d.viewport(ui.ctx(), rect()));
        });
        output.textures_delta.clear();
        let end = position(self.d.camera());
        let delta: [f64; 3] = std::array::from_fn(|i| end[i] - start[i]);
        let actions: Vec<_> = self
            .d
            .deliveries
            .iter()
            .filter_map(|d| d.action.clone())
            .collect();
        println!(
            "frame={frame} input={events:?} deliveries={:?} actions={} focused={focused} widget={:?} text={:?} mode={:?} focus={:?} fly={} held={:?} velocity={:?} displacement={delta:?}",
            self.d.deliveries,
            actions.len(),
            self.ctx.memory(|m| m.focused()),
            self.d.text,
            self.d.context.mode,
            self.d.context.focus,
            self.d.flying(),
            self.d.held(),
            self.d.velocity()
        );
        assert_eq!(self.d.deliveries.len(), events.len());
        actions
    }

    fn tap(&mut self, k: Key) -> Vec<Action> {
        self.step(vec![down(k), up(k)])
    }

    fn stopped(&mut self, start: Navigation) {
        for _ in 0..6 {
            assert!(self.d.held().is_empty());
            assert_eq!(self.d.velocity(), [0.; 3]);
            assert_eq!(self.d.camera(), start);
            assert!(self.step(vec![repeated(Key::W)]).is_empty());
            self.step(vec![]);
        }
        assert_eq!(self.d.camera(), start);
    }
}

fn commands(actions: Vec<Action>) -> Vec<Command> {
    actions
        .into_iter()
        .map(|a| match a {
            Action::Command(intent) => intent.command,
            _ => panic!("unexpected {a:?}"),
        })
        .collect()
}

#[test]
fn replay_repeat_serial_and_distinct_events() {
    use Key::*;
    let mut r = Replay::new();
    r.d.context.selected_points = 2;
    let a = r.step(vec![
        down(G),
        down(G),
        repeated(G),
        down(Delete),
        repeated(Delete),
        down(Backspace),
    ]);
    assert_eq!(
        commands(a),
        [Command::Grid, Command::Delete, Command::Delete]
    );
    assert!(r.d.grid);
    let a = r.step(vec![
        repeated(G),
        up(G),
        down(G),
        up(G),
        down(G),
        up(G),
        up(Delete),
        down(Delete),
    ]);
    assert_eq!(commands(a), [Command::Grid, Command::Grid, Command::Delete]);
    assert!(r.d.grid);
    let mut d = Dispatcher::default();
    d.context.model = true;
    for (frame, serials, n) in [
        (7, [10, 11, 11], 1),
        (7, [10, 11, 12], 0),
        (8, [10, 11, 12], 1),
        (9, [10, 11, 12], 0),
    ] {
        let mut raw = RawInput {
            events: vec![down(G), up(G), down(G)],
            ..Default::default()
        };
        d.collect(frame, &mut raw, |i| (serials[i], false));
        println!(
            "frame={frame} replay={serials:?} deliveries={:?} forwarded={:?} grid={}",
            d.deliveries, raw.events, d.grid
        );
        assert_eq!(
            d.deliveries.iter().filter(|d| d.action.is_some()).count(),
            n
        );
    }
    assert!(!d.grid);
    let mut passes = 0;
    r.frame(vec![down(G)], true, |ui| {
        passes += 1;
        if passes == 1 {
            ui.ctx().request_discard("test layout pass");
        }
    });
    assert_eq!(passes, 2);
    assert!(!r.d.grid);
    assert!(r.step(vec![]).is_empty());
}

#[test]
fn orbit_gizmo_clean_tree_timeline_and_primary_precedence() {
    use Key::*;
    let mut r = Replay::new();
    let start = r.d.camera();
    for (k, expected, mode) in [
        (R, Command::Rectangle, Mode::Clean),
        (Q, Command::Pick, Mode::Clean),
        (W, Command::Translate, Mode::Edit),
        (E, Command::Rotate, Mode::Edit),
        (R, Command::Scale, Mode::Edit),
        (Num4, Command::Train, Mode::Train),
        (L, Command::Lasso, Mode::Clean),
        (B, Command::Brush, Mode::Clean),
        (OpenBracket, Command::Smaller, Mode::Clean),
        (Num1, Command::Inspect, Mode::Inspect),
    ] {
        assert_eq!(commands(r.tap(k)), [expected]);
        assert_eq!(r.d.context.mode, mode);
    }
    assert!(r.tap(V).is_empty(), "viewport V must not reach visibility");
    assert_eq!(r.d.context.focus, Focus::Viewport);
    for k in [F2, Space, K, CloseBracket, A, D, S] {
        assert!(r.tap(k).is_empty());
    }
    assert_eq!(r.d.camera(), start);
    r.d.context.focus = Focus::Tree;
    r.d.context.selected_nodes = 1;
    assert_eq!(commands(r.tap(V)), [Command::Visibility]);
    assert_eq!(commands(r.tap(F2)), [Command::Rename]);
    r.d.context.timeline = true;
    assert_eq!(commands(r.tap(K)), [Command::InsertFrame]);
    assert_eq!(
        commands(r.step(vec![primary(K), up(K), primary(E), up(E)])),
        [Command::Palette, Command::Export]
    );
    r.d.context.editable_target = false;
    assert_eq!(
        r.tap(W),
        [Action::Disabled(
            Command::Translate,
            Disabled::NoVisibleTarget
        )]
    );
    assert_eq!(r.d.camera(), start);
}

#[test]
fn rejected_ambiguous_and_read_only_do_not_delete_or_fly() {
    let mut r = Replay::new();
    r.d.context.focus = Focus::Tree;
    r.d.context.selected_nodes = 2;
    r.d.context.selected_points = 2;
    r.d.context.ambiguous = Some("Oak, Maple".into());
    assert_eq!(
        r.tap(Key::Delete),
        [Action::Disabled(
            Command::Delete,
            Disabled::Ambiguous("Oak, Maple".into())
        )]
    );
    r.d.context.ambiguous = None;
    r.d.context.read_only = true;
    assert_eq!(
        r.tap(Key::Backspace),
        [Action::Disabled(Command::Delete, Disabled::ReadOnly)]
    );
    r.d.context.read_only = false;
    assert!(
        matches!(r.tap(Key::Delete).as_slice(),[Action::Command(i)] if i.target==Some(Target::Gaussians))
    );
    r.step(vec![right(true)]);
    r.d.context.read_only = true;
    assert_eq!(
        r.step(vec![primary(Key::S)]),
        [Action::Disabled(Command::Save, Disabled::ReadOnly)]
    );
    assert_eq!(r.d.velocity(), [0.; 3]);
}

#[test]
fn fly_all_axes_shift_wheel_and_release() {
    use Key::*;
    for (k, axis, sign) in [
        (W, 2, 1.),
        (S, 2, -1.),
        (A, 0, -1.),
        (D, 0, 1.),
        (Q, 1, 1.),
        (E, 1, -1.),
    ] {
        let mut r = Replay::new();
        r.d.context.mode = Mode::Edit;
        let start = position(r.d.camera());
        r.step(vec![right(true), down(k)]);
        assert_eq!(r.d.deliveries[1].owner, Owner::Fly);
        assert_eq!(r.d.context.mode, Mode::Edit);
        assert_eq!(position(r.d.camera())[axis] - start[axis], 0.25 * sign);
        r.step(vec![Event::ModifiersChanged(Modifiers::SHIFT)]);
        assert_eq!(position(r.d.camera())[axis] - start[axis], sign);
        r.step(vec![Event::ModifiersChanged(Modifiers::NONE), wheel()]);
        assert_eq!(position(r.d.camera())[axis] - start[axis], 1.5 * sign);
        let moved = r.d.camera();
        assert_eq!(r.step(vec![right(false)]), [Action::ExitFly]);
        assert!(!r.d.flying());
        r.stopped(moved);
        r.step(vec![up(k)]);
        assert_eq!(commands(r.tap(W)), [Command::Translate]);
    }
}

#[test]
fn takeover_stops_moving_camera_without_revival() {
    use Key::*;
    for cause in [
        "focus", "rapid", "raw", "modal", "ime", "escape", "text", "gone", "outside",
    ] {
        println!("cause={cause}");
        let mut r = Replay::new();
        r.d.set_fly(true);
        let start = r.d.camera();
        r.step(vec![
            down(W),
            down(E),
            Event::ModifiersChanged(Modifiers::SHIFT),
        ]);
        let moved = r.d.camera();
        assert_ne!(start, moved);
        assert_eq!(r.d.held().len(), 2);
        match cause {
            "focus" => {
                r.frame(vec![Event::WindowFocused(false)], false, |_| {});
                r.step(vec![Event::WindowFocused(true)]);
            }
            "rapid" => {
                r.step(vec![
                    Event::WindowFocused(false),
                    down(D),
                    Event::WindowFocused(true),
                    repeated(W),
                ]);
            }
            "raw" => {
                r.frame(vec![], false, |_| {});
            }
            "modal" => {
                r.d.open(layer(1, LayerKind::Modal, None));
                r.tap(Escape);
            }
            "ime" => {
                r.step(vec![preedit("zi"), down(Escape), up(Escape)]);
                r.step(vec![preedit("")]);
            }
            "escape" => {
                assert_eq!(r.tap(Escape), [Action::ExitFly]);
            }
            "text" => {
                r.d.text = Some(Text::Numeric);
                r.step(vec![]);
                r.d.text = None;
            }
            "gone" => {
                r.step(vec![Event::PointerGone]);
            }
            "outside" => {
                r.step(vec![Event::PointerMoved(pos2(0., 0.))]);
            }
            _ => unreachable!(),
        }
        r.stopped(moved);
    }
}

#[test]
fn escape_pops_once_and_outside_press_cannot_start_fly() {
    use Key::*;
    let mut r = Replay::new();
    r.d.context.selected_points = 1;
    r.d.set_fly(true);
    r.d.text = Some(Text::Search { nonempty: true });
    let modal = layer(1, LayerKind::Modal, None);
    let popup = layer(2, LayerKind::Popup, Some(Text::Palette));
    r.d.open(modal);
    r.d.open(popup);
    r.d.capture = Some(Capture::Gizmo);
    assert_eq!(
        r.step(vec![down(Escape), repeated(Escape), up(Escape)]),
        [Action::Cancel(Capture::Gizmo)]
    );
    assert_eq!(r.tap(Escape), [Action::Dismiss(popup.id)]);
    assert_eq!(r.tap(Escape), [Action::Dismiss(modal.id)]);
    assert_eq!(r.tap(Escape), [Action::ClearSearch]);
    assert_eq!(
        r.tap(Escape),
        [Action::Blur(Text::Search { nonempty: false })]
    );
    assert_eq!(r.tap(Escape), [Action::ExitFly]);
    assert_eq!(r.tap(Escape), [Action::ClearSelection]);
    r.d.load_focused = true;
    r.d.open(layer(3, LayerKind::Drop, None));
    assert_eq!(r.tap(Escape), [Action::Dismiss(egui::Id::new(3u8))]);
    assert_eq!(r.tap(Escape), [Action::CancelLoad]);
    assert!(r.tap(Escape).is_empty());
    r.d.open(modal);
    r.d.open(popup);
    assert_eq!(
        r.step(vec![right(true), right(false)]),
        [Action::Dismiss(popup.id)]
    );
    assert!(!r.d.flying());
    assert!(r.tap(W).is_empty());
    assert_eq!(r.d.deliveries[0].owner, Owner::Layer(modal.id));
    r.tap(Escape);
    r.d.capture = Some(Capture::Stroke);
    assert_eq!(r.step(vec![right(true)]), [Action::Cancel(Capture::Stroke)]);
    assert!(!r.d.flying());
}

#[test]
fn all_text_scopes_keep_local_keys_and_top_child_is_exclusive() {
    use Key::*;
    for text in [
        Text::Search { nonempty: true },
        Text::Rename,
        Text::Numeric,
        Text::Palette,
    ] {
        let mut r = Replay::new();
        r.d.text = Some(text);
        for k in [
            W,
            E,
            R,
            L,
            B,
            M,
            N,
            F,
            G,
            Tab,
            Delete,
            Space,
            Questionmark,
            Enter,
            ArrowUp,
            ArrowDown,
        ] {
            assert!(r.tap(k).is_empty());
            let sent = &r.d.deliveries[0];
            assert_eq!(sent.owner, Owner::Text(text));
            assert!(sent.forwarded);
        }
        for k in [A, C, V, X, Z, K, S, E, D, T, I] {
            assert!(r.step(vec![primary(k), up(k)]).is_empty());
            assert_eq!(r.d.deliveries[0].forwarded, matches!(k, A | C | V | X | Z));
        }
        assert!(!r.d.grid && !r.d.zen);
        assert_eq!(r.d.camera(), Navigation::default());
    }
    let mut r = Replay::new();
    r.d.text = Some(Text::Rename);
    r.d.open(layer(
        1,
        LayerKind::Modal,
        Some(Text::Search { nonempty: false }),
    ));
    r.d.open(layer(2, LayerKind::Popup, Some(Text::Palette)));
    assert!(
        r.step(vec![down(ArrowDown), down(Enter), repeated(Enter)])
            .is_empty()
    );
    assert_eq!(
        r.d.deliveries
            .iter()
            .filter(|d| d.owner == Owner::Text(Text::Palette) && d.forwarded)
            .count(),
        2
    );
    assert!(!r.d.deliveries[2].forwarded);
}

#[test]
fn actual_text_edit_ime_commit_once_undo_tab_and_focus_return() {
    use Key::*;
    let mut r = Replay::new();
    let id = egui::Id::new("first");
    let next = egui::Id::new("second");
    let mut value = String::new();
    let mut second = String::new();
    let mut edit = |r: &mut Replay, events: Vec<Event>, focus: bool| {
        let actions = r.frame(events, true, |ui| {
            let response = ui.add(egui::TextEdit::singleline(&mut value).id(id));
            if focus {
                response.request_focus();
            }
            ui.add(egui::TextEdit::singleline(&mut second).id(next));
        });
        println!("text={value:?} second={second:?} ime={}", r.d.composing());
        assert!(actions.is_empty());
        value.clone()
    };
    edit(&mut r, vec![], true);
    edit(&mut r, vec![], false);
    assert!(r.ctx.text_edit_focused());
    assert_eq!(
        edit(
            &mut r,
            vec![
                down(Questionmark),
                Event::Text("?".into()),
                up(Questionmark)
            ],
            false
        ),
        "?"
    );
    assert_eq!(
        edit(
            &mut r,
            vec![primary(Z), key(Z, true, true, Modifiers::COMMAND), up(Z)],
            false
        ),
        ""
    );
    assert_eq!(
        r.d.deliveries
            .iter()
            .filter(|d| d.owner == Owner::Text(Text::Other) && d.forwarded)
            .count(),
        1
    );
    edit(&mut r, vec![preedit("zhong")], false);
    assert!(r.d.composing());
    let commit = vec![
        down(Enter),
        preedit(""),
        Event::Ime(ImeEvent::Commit("中".into())),
        Event::Text("中".into()),
        repeated(Enter),
        up(Enter),
    ];
    assert_eq!(edit(&mut r, commit, false), "中");
    assert!(!r.d.composing());
    assert!(r.ctx.text_edit_focused());
    assert_eq!(
        r.d.deliveries
            .iter()
            .filter(|d| d.owner == Owner::Ime && d.forwarded)
            .count(),
        2
    );
    edit(&mut r, vec![down(Tab), up(Tab)], false);
    edit(&mut r, vec![], false);
    assert_eq!(r.ctx.memory(|m| m.focused()), Some(next));
    assert!(!r.d.zen);
    assert_eq!(r.tap(Escape), [Action::Blur(Text::Other)]);
    assert!(r.ctx.memory(|m| m.focused()).is_none());
    assert_eq!(commands(r.step(vec![primary(Z), up(Z)])), [Command::Undo]);
}

#[test]
fn rejected_replayed_candidate_and_stale_motion_serial() {
    let mut r = Replay::new();
    r.d.text = Some(Text::Numeric);
    let mut raw = RawInput {
        events: vec![
            preedit("zi"),
            Event::Ime(ImeEvent::Commit("字".into())),
            down(Key::Enter),
        ],
        ..Default::default()
    };
    for (frame, n) in [(5, 2), (5, 0), (6, 0)] {
        let mut copy = raw.clone();
        r.d.collect(frame, &mut copy, |idx| (idx as u64 + 11, false));
        println!(
            "frame={frame} replay={:?} delivered={:?} sent={:?}",
            raw.events, r.d.deliveries, copy.events
        );
        assert_eq!(copy.events.len(), n);
    }
    r.d.text = None;
    r.d.set_fly(true);
    raw.events = vec![down(Key::W)];
    r.d.collect(7, &mut raw, |_| (11, false));
    assert!(r.d.held().is_empty());
    assert_eq!(r.d.velocity(), [0.; 3]);
}

#[test]
fn capture_owns_drag_until_release_and_cancellation() {
    use PointerButton::Primary;
    let mut r = Replay::new();
    let start = r.d.camera();
    r.step(vec![
        button(Primary, true),
        Event::PointerMoved(pos2(510., 100.)),
        down(Key::G),
    ]);
    assert_ne!(start, r.d.camera());
    assert!(!r.d.grid);
    assert_eq!(r.d.capture, Some(Capture::Orbit));
    r.step(vec![button(Primary, false)]);
    assert!(r.d.capture.is_none());
    r.d.context.mode = Mode::Clean;
    let view = r.d.camera();
    r.step(vec![
        button(Primary, true),
        Event::PointerMoved(pos2(130., 130.)),
    ]);
    assert_eq!(r.d.capture, Some(Capture::Stroke));
    assert_eq!(r.step(vec![wheel()]), [Action::Cancel(Capture::Stroke)]);
    assert_eq!(r.d.camera(), view);
}

#[test]
fn script_menu_and_key_dispatch_share_the_same_intent() {
    let mut r = Replay::new();
    let by_name = r.d.invoke("edit.rotate").unwrap();
    assert_eq!(r.tap(Key::E), std::slice::from_ref(&by_name));
    r.d.open(layer(3, LayerKind::Hud, None));
    assert_eq!(
        r.d.invoke("edit.rotate"),
        Some(Action::Disabled(Command::Rotate, Disabled::OutsideScope))
    );
    assert_eq!(
        r.d.invoke("view.escape"),
        Some(Action::Dismiss(egui::Id::new(3u8)))
    );
    assert_eq!(r.d.invoke("edit.rotate"), Some(by_name));
    assert!(r.d.invoke("unknown").is_none());
    r.d.invoke("camera.fly").unwrap();
    assert!(r.d.flying());
    assert_eq!(r.d.invoke("view.escape"), Some(Action::ExitFly));
}
