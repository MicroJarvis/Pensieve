//! Preserve command key metadata before egui-winit 0.36.1 discards them.
//! Studio has one native window. Its handler and App run on the main thread.
use eframe::{UserEvent, egui};
use std::{cell::RefCell, rc::Rc};
use winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, DeviceId, ElementState, StartCause, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{Key, KeyCode, KeyLocation, NamedKey, PhysicalKey},
    platform::run_on_demand::EventLoopExtRunOnDemand,
    window::WindowId,
};

// kVK_ANSI_Keypad5. A location hint alone cannot establish the source of a digit.
const KEYPAD_5: u16 = 0x57;
fn physical_keypad_five(key: PhysicalKey) -> bool {
    matches!(
        key,
        PhysicalKey::Code(KeyCode::Numpad5)
            | PhysicalKey::Unidentified(winit::keyboard::NativeKeyCode::MacOS(KEYPAD_5))
    )
}

// egui-winit collapses keypad digits and drops the native repeat bit.
// Keep metadata only, including releases to distinguish the two digit rows.
fn command_key(logical: &Key, physical: PhysicalKey) -> Option<egui::Key> {
    use egui::Key as K;
    let logical = match logical {
        Key::Character(c) => K::from_name(c),
        Key::Named(NamedKey::Home) => Some(K::Home),
        Key::Named(NamedKey::Escape) => Some(K::Escape),
        Key::Named(NamedKey::Delete) => Some(K::Delete),
        Key::Named(NamedKey::Backspace) => Some(K::Backspace),
        Key::Named(NamedKey::Enter) => Some(K::Enter),
        Key::Named(NamedKey::Tab) => Some(K::Tab),
        Key::Named(NamedKey::Space) => Some(K::Space),
        Key::Named(NamedKey::F2) => Some(K::F2),
        Key::Named(_) => return None,
        _ => None,
    };
    logical
        .or_else(|| {
            Some(match physical {
                PhysicalKey::Code(code) => match code {
                    KeyCode::Numpad5 | KeyCode::Digit5 => K::Num5,
                    KeyCode::KeyW => K::W,
                    KeyCode::KeyA => K::A,
                    KeyCode::KeyS => K::S,
                    KeyCode::KeyD => K::D,
                    KeyCode::KeyQ => K::Q,
                    KeyCode::KeyE => K::E,
                    KeyCode::KeyF => K::F,
                    KeyCode::Home => K::Home,
                    KeyCode::KeyR => K::R,
                    KeyCode::KeyM => K::M,
                    KeyCode::KeyG => K::G,
                    KeyCode::KeyN => K::N,
                    KeyCode::KeyV => K::V,
                    KeyCode::KeyB => K::B,
                    KeyCode::KeyL => K::L,
                    KeyCode::KeyP => K::P,
                    KeyCode::KeyH => K::H,
                    KeyCode::KeyI => K::I,
                    KeyCode::KeyZ => K::Z,
                    KeyCode::KeyK => K::K,
                    KeyCode::KeyT => K::T,
                    _ => return None,
                },
                _ => return None,
            })
        })
        .filter(|&key| {
            matches!(key, K::Enter | K::Questionmark)
                || pensieve_ui::commands::COMMANDS
                    .iter()
                    .any(|entry| entry.shortcuts.iter().any(|shortcut| shortcut.key == key))
        })
}

#[derive(Default)]
struct Pending {
    keys: Vec<(egui::Key, bool, bool, bool)>,
    focus: Vec<bool>,
}

#[derive(Clone, Default)]
pub(super) struct Presses(Rc<RefCell<Pending>>);

impl Presses {
    fn record(&self, event: &WindowEvent) {
        match event {
            WindowEvent::Focused(gain) => self.0.borrow_mut().focus.push(*gain),
            WindowEvent::KeyboardInput {
                event: key,
                is_synthetic: false,
                ..
            } => self.record_key(
                &key.logical_key,
                key.physical_key,
                key.location,
                key.state,
                key.repeat,
            ),
            _ => {}
        }
    }

    fn record_key(
        &self,
        logical: &Key,
        physical: PhysicalKey,
        location: KeyLocation,
        state: ElementState,
        repeat: bool,
    ) {
        if let Some(key) = command_key(logical, physical) {
            let keypad = if key == egui::Key::Num5 {
                physical_keypad_five(physical)
            } else {
                location == KeyLocation::Numpad
            };
            self.0
                .borrow_mut()
                .keys
                .push((key, state == ElementState::Pressed, repeat, keypad));
        }
    }

    pub(super) fn restore_in(&self, ctx: &egui::Context, input: &mut egui::RawInput) {
        if input.viewport_id != egui::ViewportId::ROOT {
            return;
        }
        let pad = self.restore(input);
        pensieve_studio::input::remember_keypad(ctx, input, &pad);
    }

    fn restore(&self, input: &mut egui::RawInput) -> Vec<usize> {
        let mut pending = self.0.take();
        let mut pad = vec![];
        let mut focus = pending.focus.into_iter();
        let known_fives = pending
            .keys
            .iter()
            .filter(|k| k.0 == egui::Key::Num5)
            .count()
            == input
                .events
                .iter()
                .filter(|e| {
                    matches!(
                        e,
                        egui::Event::Key {
                            key: egui::Key::Num5,
                            ..
                        }
                    )
                })
                .count();
        for (index, event) in input.events.iter_mut().enumerate() {
            match event {
                // On macOS egui-winit re-queries has_focus(). Preserve a
                // rapid loss/gain even if both queries return the final state.
                egui::Event::WindowFocused(value) => {
                    if let Some(native) = focus.next() {
                        *value = native;
                        input.focused = native;
                    }
                }
                egui::Event::Key {
                    key,
                    pressed,
                    repeat,
                    ..
                } => {
                    // Clipboard commands may have become Copy/Cut/Paste.
                    if let Some(i) = pending
                        .keys
                        .iter()
                        .position(|(k, p, _, _)| k == key && p == pressed)
                    {
                        let (_, _, native, numpad) = pending.keys.remove(i);
                        *repeat |= native;
                        if numpad && (*key != egui::Key::Num5 || known_fives) {
                            pad.push(index);
                        }
                    }
                }
                _ => {}
            }
        }
        for gain in focus {
            input.events.push(egui::Event::WindowFocused(gain));
            input.focused = gain;
        }
        pad
    }
}

struct Desktop<'a> {
    app: eframe::EframeWinitApplication<'a>,
    presses: Presses,
}

impl ApplicationHandler<UserEvent> for Desktop<'_> {
    fn window_event(&mut self, el: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        #[cfg(test)]
        if let WindowEvent::Focused(focused) = &event {
            eprintln!("WINIT focused={focused}");
        }
        self.presses.record(&event);
        self.app.window_event(el, id, event);
    }

    fn resumed(&mut self, el: &ActiveEventLoop) {
        self.app.resumed(el);
    }
    fn suspended(&mut self, el: &ActiveEventLoop) {
        self.app.suspended(el);
    }
    fn new_events(&mut self, el: &ActiveEventLoop, cause: StartCause) {
        self.app.new_events(el, cause);
    }
    fn user_event(&mut self, el: &ActiveEventLoop, event: UserEvent) {
        self.app.user_event(el, event);
    }
    fn device_event(&mut self, el: &ActiveEventLoop, id: DeviceId, event: DeviceEvent) {
        self.app.device_event(el, id, event);
    }
    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        self.app.about_to_wait(el);
    }
    fn exiting(&mut self, el: &ActiveEventLoop) {
        self.app.exiting(el);
    }
    fn memory_warning(&mut self, el: &ActiveEventLoop) {
        self.app.memory_warning(el);
    }
}

pub(super) fn run(
    mut options: eframe::NativeOptions,
    creator: eframe::AppCreator<'_>,
    presses: Presses,
) -> eframe::Result {
    let mut builder = EventLoop::with_user_event();
    if let Some(hook) = options.event_loop_builder.take() {
        hook(&mut builder);
    }
    let mut el = builder.build()?;
    // create_native keeps its internal return value private. Propagate app
    // creation failures even when winit reports a clean event loop exit.
    let mut startup = Err(eframe::Error::AppCreation("Studio did not start".into()));
    {
        let create = Box::new(|cc: &eframe::CreationContext<'_>| {
            let result = creator(cc);
            startup = result
                .as_ref()
                .map(|_| ())
                .map_err(|e| eframe::Error::AppCreation(e.to_string().into()));
            result
        });
        let app = eframe::create_native("Pensieve", options, create, &el);
        el.run_app_on_demand(&mut Desktop { app, presses })?;
    }
    startup
}

#[cfg(test)]
mod tests {

    use super::*;
    use winit::platform::scancode::PhysicalKeyExtScancode;

    impl super::super::Native<super::super::Studio> {
        // winit KeyEvent has private platform data. Supply the same public
        // fields as Desktop::window_event before egui collapses both fives.
        #[allow(dead_code)]
        pub(crate) fn record_five(&self, code: u32) {
            for state in [ElementState::Pressed, ElementState::Released] {
                self.presses.record_key(
                    &Key::Character("5".into()),
                    PhysicalKey::from_scancode(code),
                    KeyLocation::Standard,
                    state,
                    false,
                );
            }
        }
    }

    #[test]
    fn physical_five_requires_keypad_code() {
        use pensieve_studio::input::{Action, Dispatcher, Layer, LayerKind, Owner, Text};
        use pensieve_ui::commands::Command;
        use pensieve_viewport::ProjectionMode;
        use winit::keyboard::NativeKeyCode;
        let pad = PhysicalKey::from_scancode(0x57);
        let main = PhysicalKey::from_scancode(0x17);
        assert_eq!(pad, PhysicalKey::Code(KeyCode::Numpad5));
        assert_eq!(main, PhysicalKey::Code(KeyCode::Digit5));
        let native = |n| PhysicalKey::Unidentified(NativeKeyCode::MacOS(n));
        let unknown = PhysicalKey::Unidentified(NativeKeyCode::Unidentified);
        let popup = egui::Id::new("popup");
        for (case, physical, owner, command) in [
            ("0x57", pad, Owner::Command, Some(Command::Projection)),
            ("fallback", pad, Owner::Command, Some(Command::Projection)),
            (
                "native-0x57",
                native(0x57),
                Owner::Command,
                Some(Command::Projection),
            ),
            ("0x17", main, Owner::Command, Some(Command::Animate)),
            (
                "native-0x17",
                native(0x17),
                Owner::Command,
                Some(Command::Animate),
            ),
            ("unknown", unknown, Owner::Command, Some(Command::Animate)),
            ("missing", unknown, Owner::Command, Some(Command::Animate)),
            ("text", pad, Owner::Text(Text::Numeric), None),
            ("ime", pad, Owner::Ime, None),
            ("modal", pad, Owner::Layer(popup), None),
            ("popup", pad, Owner::Widget, None),
            ("repeat", pad, Owner::Suppressed, None),
        ] {
            let presses = Presses::default();
            let ctx = egui::Context::default();
            let mut d = Dispatcher::default();
            d.context.model = true;
            let mut raw = egui::RawInput::default();
            match case {
                "text" => d.text = Some(Text::Numeric),
                "ime" => raw.events.push(egui::Event::Ime(egui::ImeEvent::Preedit {
                    text: "五".into(),
                    active_range_chars: None,
                })),
                "modal" => d.open(Layer {
                    id: popup,
                    kind: LayerKind::Modal,
                    rect: egui::Rect::EVERYTHING,
                    child: None,
                }),
                "popup" => egui::Popup::open_id(&ctx, popup),
                _ => {}
            }
            if case != "missing" {
                let logical = if case == "fallback" { "" } else { "5" };
                // Even a conflicting location hint must not promote the main row.
                let location = if physical == pad {
                    KeyLocation::Standard
                } else {
                    KeyLocation::Numpad
                };
                presses.record_key(
                    &Key::Character(logical.into()),
                    physical,
                    location,
                    ElementState::Pressed,
                    case == "repeat",
                );
            }
            raw.events.push(egui::Event::PointerMoved(egui::Pos2::ZERO));
            raw.events.push(egui::Event::Key {
                key: egui::Key::Num5,
                physical_key: matches!(physical, PhysicalKey::Code(_)).then_some(egui::Key::Num5),
                pressed: true,
                repeat: false,
                modifiers: Default::default(),
            });
            presses.restore_in(&ctx, &mut raw);
            raw.events
                .retain(|e| !matches!(e, egui::Event::PointerMoved(_)));
            d.raw_input_hook(&ctx, &mut raw);
            let delivery = d.deliveries.last().unwrap();
            assert_eq!(delivery.owner, owner, "{case}");
            let routed = match &delivery.action {
                Some(Action::Command(intent)) => Some(intent.command),
                None => None,
                other => panic!("{case}: {other:?}"),
            };
            assert_eq!(routed, command, "{case}");
            assert_eq!(
                d.projection() == ProjectionMode::Orthographic,
                command == Some(Command::Projection),
                "{case}"
            );
            println!("D4 native {case} physical={physical:?} owner={owner:?} command={routed:?}");
        }
    }

    #[test]
    fn matches_layout_and_fallback() {
        use super::*;
        let physical = PhysicalKey::Code(KeyCode::KeyW);
        for (name, expected) in [
            ("d", Some(egui::Key::D)),
            ("X", None),
            ("ц", Some(egui::Key::W)),
        ] {
            assert_eq!(
                command_key(&Key::Character(name.into()), physical),
                expected
            );
        }
        for (physical, expected) in [(KeyCode::KeyQ, egui::Key::Q), (KeyCode::KeyE, egui::Key::E)] {
            assert_eq!(
                command_key(&Key::Character("".into()), PhysicalKey::Code(physical)),
                Some(expected)
            );
        }
    }

    #[test]
    fn repeats_follow_presses_across_focus_and_release_in_one_batch() {
        use super::*;
        use egui::Key::{D, W, X};
        let presses = Presses::default();
        presses.0.borrow_mut().keys.extend(
            [(W, false), (W, true), (D, false), (W, false)].map(|(k, r)| (k, true, r, false)),
        );
        let key = |key, pressed, repeat| egui::Event::Key {
            key,
            pressed,
            repeat,
            physical_key: Some(key),
            modifiers: Default::default(),
        };
        let mut raw = egui::RawInput {
            events: vec![
                key(W, true, false),
                egui::Event::WindowFocused(false),
                egui::Event::WindowFocused(true),
                key(X, true, false),
                key(W, true, false),
                key(W, false, false),
                key(D, true, false),
                key(W, true, false),
            ],
            ..Default::default()
        };
        let mut expected = raw.events.clone();
        expected[4] = key(W, true, true);
        presses.restore(&mut raw);
        assert_eq!(raw.events, expected);
        assert!(presses.0.borrow().keys.is_empty());
        // Offscreen or already tagged input retains its original flags.
        presses.restore(&mut raw);
        assert_eq!(raw.events, expected);
    }

    #[test]
    fn scoped_native_focus_pair_repeat_and_keypad() {
        use super::*;
        use pensieve_studio::input::{Action, Dispatcher};
        use pensieve_ui::commands::Command;
        let presses = Presses::default();
        let mut d = Dispatcher::default();
        d.context.model = true;
        let ctx = egui::Context::default();
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(200., 200.));
        let key = |key| egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers: Default::default(),
        };
        let draw = |d: &mut Dispatcher, events: Vec<egui::Event>| {
            let n = ctx.cumulative_frame_nr();
            let mut raw = egui::RawInput {
                events,
                time: Some(n as f64 / 16.),
                ..Default::default()
            };
            presses.restore_in(&ctx, &mut raw);
            let input = raw.events.clone();
            d.raw_input_hook(&ctx, &mut raw);
            let mut output = ctx.run_ui(raw, |ui| {
                d.viewport(ui.ctx(), rect);
            });
            output.textures_delta.clear();
            println!(
                "macos frame={n} restored={input:?} deliveries={:?} held={:?} velocity={:?} camera={:?}",
                d.deliveries,
                d.held(),
                d.velocity(),
                d.camera()
            );
            d.camera()
        };
        let home = draw(&mut d, vec![]);
        d.set_fly(true);
        let moved = draw(
            &mut d,
            vec![egui::Event::PointerMoved(rect.center()), key(egui::Key::W)],
        );
        assert_ne!(moved, home);
        presses.record(&WindowEvent::Focused(false));
        presses.record(&WindowEvent::Focused(true));
        presses
            .0
            .borrow_mut()
            .keys
            .push((egui::Key::W, true, true, false));
        let gain = egui::Event::WindowFocused(true);
        assert_eq!(
            draw(&mut d, vec![gain.clone(), gain, key(egui::Key::W)]),
            moved
        );
        assert!(!d.flying() && d.held().is_empty());
        assert_eq!(d.velocity(), [0.; 3]);
        for _ in 0..6 {
            assert_eq!(draw(&mut d, vec![]), moved);
        }
        presses.0.borrow_mut().keys.extend([
            (egui::Key::Num5, true, false, true),
            (egui::Key::Num5, true, false, false),
        ]);
        let mut raw = egui::RawInput {
            events: vec![
                egui::Event::PointerMoved(rect.center()),
                key(egui::Key::Num5),
                key(egui::Key::Num5),
            ],
            ..Default::default()
        };
        presses.restore_in(&ctx, &mut raw);
        raw.events.remove(0);
        d.raw_input_hook(&ctx, &mut raw);
        for (delivery, command) in d
            .deliveries
            .iter()
            .zip([Command::Projection, Command::Animate])
        {
            assert!(matches!(&delivery.action, Some(Action::Command(i)) if i.command==command));
        }
        assert_eq!(d.deliveries.len(), 2);
    }
}
