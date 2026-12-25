//! Preserve navigation repeats before egui-winit 0.36.1 discards them.
//! Studio has one native window. Its handler and App run on the main thread.
use eframe::{UserEvent, egui};
use std::{cell::RefCell, rc::Rc};
use winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, DeviceId, ElementState, StartCause, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{Key, KeyCode, NamedKey, PhysicalKey},
    platform::run_on_demand::EventLoopExtRunOnDemand,
    window::WindowId,
};

// Match egui-winit's logical key first, with a physical fallback for layouts
// without Latin characters. Only retain navigation presses, never typed text.
fn navigation_key(logical: &Key, physical: PhysicalKey) -> Option<egui::Key> {
    use egui::Key as K;
    let key = match logical {
        Key::Character(c) => K::from_name(c),
        Key::Named(NamedKey::Home) => Some(K::Home),
        Key::Named(_) => return None,
        _ => None,
    };
    match key {
        Some(k @ (K::W | K::A | K::S | K::D | K::F | K::Home)) => Some(k),
        Some(_) => None,
        None => match physical {
            PhysicalKey::Code(KeyCode::KeyW) => Some(K::W),
            PhysicalKey::Code(KeyCode::KeyA) => Some(K::A),
            PhysicalKey::Code(KeyCode::KeyS) => Some(K::S),
            PhysicalKey::Code(KeyCode::KeyD) => Some(K::D),
            PhysicalKey::Code(KeyCode::KeyF) => Some(K::F),
            PhysicalKey::Code(KeyCode::Home) => Some(K::Home),
            _ => None,
        },
    }
}

#[derive(Clone, Default)]
pub(super) struct Presses(Rc<RefCell<Vec<(egui::Key, bool)>>>);

impl Presses {
    pub(super) fn restore(&self, input: &mut egui::RawInput) {
        if input.viewport_id != egui::ViewportId::ROOT {
            return;
        }
        // The adapter neither filters nor reorders these keys on macOS.
        // Keep each press distinct, including multiple W events in one batch.
        let mut pending = self.0.borrow_mut();
        let mut presses = pending.drain(..).peekable();
        for event in &mut input.events {
            if let egui::Event::Key {
                key,
                pressed: true,
                repeat,
                ..
            } = event
                && let Some((_, native)) = presses.next_if(|(k, _)| k == key)
            {
                *repeat |= native;
            }
        }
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
        if let WindowEvent::KeyboardInput {
            event: key,
            is_synthetic: false,
            ..
        } = &event
            && key.state == ElementState::Pressed
            && let Some(k) = navigation_key(&key.logical_key, key.physical_key)
        {
            #[cfg(test)]
            eprintln!("WINIT key={k:?} pressed=true repeat={}", key.repeat);
            self.presses.0.borrow_mut().push((k, key.repeat));
        }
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
                navigation_key(&Key::Character(name.into()), physical),
                expected
            );
        }
    }

    #[test]
    fn repeats_follow_presses_across_focus_and_release_in_one_batch() {
        use super::*;
        use egui::Key::{D, W, X};
        let presses = Presses::default();
        presses
            .0
            .borrow_mut()
            .extend([(W, false), (W, true), (D, false), (W, false)]);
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
        assert!(presses.0.borrow().is_empty());
        // Offscreen or already tagged input retains its original flags.
        presses.restore(&mut raw);
        assert_eq!(raw.events, expected);
    }
}
