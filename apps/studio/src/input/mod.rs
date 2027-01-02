//! One dispatcher per desktop window. The raw hook owns event order and
//! filtering. Only the first viewport pass integrates continuous movement.
mod motion;
use eframe::egui::{self, Event, ImeEvent, Key, Modifiers, PointerButton, RawInput, Rect};
pub use motion::Capture;
use motion::Motion;
use pensieve_ui::commands::{
    COMMANDS, Command, Context, Disabled, Intent, Mode, Platform, Registry, Shortcut,
};
use pensieve_ui::i18n::Language;
use pensieve_viewport::{Navigation, ProjectionMode};
use std::{
    collections::BTreeSet,
    time::{Duration, Instant},
};

pub(crate) fn activate(mut studio: crate::app::Studio) -> crate::app::Studio {
    studio.input = Some(Dispatcher::default());
    studio
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Text {
    Search { nonempty: bool },
    Rename,
    Numeric,
    Palette,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Modal,
    Popup,
    Hud,
    Help,
    Drop,
}

#[derive(Debug, Clone, Copy)]
pub struct Layer {
    pub id: egui::Id,
    pub kind: LayerKind,
    pub rect: Rect,
    pub child: Option<Text>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Command(Intent),
    Disabled(Command, Disabled),
    Cancel(Capture),
    Dismiss(egui::Id),
    ClearSearch,
    Blur(Text),
    ExitFly,
    CancelLoad,
    ClearSelection,
    EnterFly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    Window,
    Ime,
    Text(Text),
    Layer(egui::Id),
    Widget,
    Capture(Capture),
    Fly,
    Viewport,
    Command,
    Suppressed,
}

#[derive(Debug)]
pub struct Delivery {
    pub frame: u64,
    pub serial: u64,
    pub owner: Owner,
    pub action: Option<Action>,
    pub forwarded: bool,
}

type Route = (Owner, Option<Action>, bool);
fn pass(owner: Owner) -> Route {
    (owner, None, true)
}
fn consume(owner: Owner) -> Route {
    (owner, None, false)
}
fn emit(owner: Owner, action: Action) -> Route {
    (owner, Some(action), false)
}

#[derive(Clone, Copy)]
struct CameraTransition {
    from: Navigation,
    target: Navigation,
    started: Instant,
}

impl CameraTransition {
    const DURATION: Duration = Duration::from_millis(180);

    fn sample(self, now: Instant) -> Option<Navigation> {
        let elapsed = now.saturating_duration_since(self.started);
        if elapsed >= Self::DURATION {
            None
        } else {
            Some(self.from.lerp(
                self.target,
                elapsed.as_secs_f64() / Self::DURATION.as_secs_f64(),
            ))
        }
    }
}

pub struct Dispatcher {
    registry: Registry<'static>,
    pub context: Context,
    pub platform: Platform,
    pub text: Option<Text>,
    pub layers: Vec<Layer>,
    pub capture: Option<Capture>,
    pub load_focused: bool,
    pub selecting: bool,
    pub grid: bool,
    pub zen: bool,
    pub deliveries: Vec<Delivery>,
    motion: Motion,
    rect: Rect,
    scale: f32,
    // Discrete edge latches only. Movement never reads or reconstructs from these.
    down: BTreeSet<(Key, bool)>,
    swallow: Option<PointerButton>,
    frame: Option<u64>,
    last_serial: u64,
    integrated: Option<u64>,
    fly_hint_until: Option<f64>,
    fly_speed_hud_until: Option<f64>,
    fly_hint_pending: bool,
    fly_speed_hud_pending: bool,
    language: Language,
    focused: bool,
    composing: bool,
    widget_text: bool,
    widget_layer: bool,
    camera_transition: Option<CameraTransition>,
    camera_commands: Vec<(Command, Navigation, Navigation)>,
    projection: ProjectionMode,
    projection_locked: bool,
    brush_radius_delta: f32,
}

impl Default for Dispatcher {
    fn default() -> Self {
        Self {
            registry: Registry::new(COMMANDS).expect("conflicting built-in shortcuts"),
            context: Context::default(),
            platform: Platform::NATIVE,
            text: None,
            layers: vec![],
            capture: None,
            load_focused: false,
            selecting: false,
            grid: false,
            zen: false,
            deliveries: vec![],
            motion: Motion::default(),
            rect: Rect::NOTHING,
            scale: 0.,
            // Discrete edge latches only. Movement never reads or reconstructs from these.
            down: BTreeSet::new(),
            swallow: None,
            frame: None,
            last_serial: 0,
            integrated: None,
            fly_hint_until: None,
            fly_speed_hud_until: None,
            fly_hint_pending: false,
            fly_speed_hud_pending: false,
            language: Language::En,
            focused: true,
            composing: false,
            widget_text: false,
            widget_layer: false,
            camera_transition: None,
            camera_commands: Vec::new(),
            projection: ProjectionMode::Perspective,
            projection_locked: false,
            brush_radius_delta: 0.,
        }
    }
}

impl Dispatcher {
    pub fn velocity(&self) -> [f64; 3] {
        self.motion.velocity()
    }
    pub fn held(&self) -> &[Command] {
        &self.motion.keys
    }
    pub fn flying(&self) -> bool {
        self.motion.active()
    }
    pub fn fly_speed(&self) -> f64 {
        self.motion.speed()
    }
    pub fn fly_hint_visible(&self, now: f64) -> bool {
        self.flying()
            && self
                .fly_hint_until
                .is_some_and(|until| now.is_finite() && now < until)
    }
    pub fn fly_speed_hud_visible(&self, now: f64) -> bool {
        self.flying()
            && self
                .fly_speed_hud_until
                .is_some_and(|until| now.is_finite() && now < until)
    }
    pub fn set_language(&mut self, language: Language) {
        self.language = language;
    }
    pub fn camera(&self) -> Navigation {
        self.motion.view
    }

    /// The shell owns playback. Lock only the effective lens, so pausing
    /// restores the user's choice without touching the camera or undo stack.
    pub fn set_projection_locked(&mut self, locked: bool) {
        self.projection_locked = locked;
    }

    pub fn projection(&self) -> ProjectionMode {
        if self.projection_locked {
            ProjectionMode::Perspective
        } else {
            self.projection
        }
    }

    pub fn take_brush_radius_delta(&mut self) -> Option<f32> {
        (self.brush_radius_delta != 0.).then(|| std::mem::take(&mut self.brush_radius_delta))
    }

    pub fn set_projection(&mut self, projection: ProjectionMode) {
        if !self.projection_locked {
            self.projection = projection;
        }
    }

    /// Start the only camera transition owner. The sampled value is written
    /// into Motion, so every renderer and input path observes one truth source.
    pub fn set_camera(&mut self, target: Navigation) {
        self.exit();
        let from = self.motion.view;
        if from == target {
            self.camera_transition = None;
            return;
        }
        self.camera_transition = Some(CameraTransition {
            from,
            target,
            started: Instant::now(),
        });
    }

    pub fn set_camera_from(&mut self, from: Navigation, target: Navigation) {
        self.motion.view = from;
        self.set_camera(target);
    }

    pub fn set_camera_immediate(&mut self, camera: Navigation) {
        self.camera_transition = None;
        self.exit();
        self.motion.view = camera;
    }

    pub fn interrupt_camera(&mut self) {
        self.camera_transition = None;
    }

    pub fn take_camera_commands(&mut self) -> Vec<(Command, Navigation, Navigation)> {
        std::mem::take(&mut self.camera_commands)
    }
    pub fn composing(&self) -> bool {
        self.composing
    }

    fn in_view(&self) -> bool {
        self.context.model && self.motion.pointer.is_some_and(|p| self.rect.contains(p))
    }

    fn local_text(&self) -> Option<Text> {
        if let Some(layer) = self.layers.last() {
            return layer.child;
        }
        self.text.or(self.widget_text.then_some(Text::Other))
    }

    fn stop(&mut self) {
        let temporary = self.motion.temporary;
        self.motion.stop();
        if temporary {
            self.fly_hint_pending = false;
            self.fly_hint_until = None;
            self.fly_speed_hud_pending = false;
            self.fly_speed_hud_until = None;
        }
        self.context.fly = self.flying();
    }

    fn exit(&mut self) {
        self.motion.exit();
        self.stop();
        self.fly_hint_pending = false;
        self.fly_hint_until = None;
        self.fly_speed_hud_pending = false;
        self.fly_speed_hud_until = None;
    }

    pub fn suspend(&mut self) {
        self.exit();
        self.camera_transition = None;
        self.capture = None;
        self.brush_radius_delta = 0.;
        self.motion.pointer = None;
        self.rect = Rect::NOTHING;
    }

    pub fn reset_view(&mut self) {
        self.suspend();
        self.motion.view.reset();
    }

    /// Give a production viewport tool first refusal of the primary pointer.
    /// The capture is still released by the normal pointer-up and Escape
    /// routing, so navigation cannot run concurrently with a gizmo drag.
    pub fn begin_gizmo_capture(&mut self) {
        self.stop();
        self.capture = Some(Capture::Gizmo);
    }

    pub fn fit(&mut self) {
        self.exit();
        self.motion.view.focus();
    }

    pub fn set_fly(&mut self, enabled: bool) {
        if enabled {
            let was_flying = self.flying();
            self.stop();
            self.motion.explicit = true;
            if !was_flying {
                self.fly_hint_pending = true;
            }
        } else {
            self.exit();
        }
        self.context.fly = enabled;
    }

    pub fn open(&mut self, layer: Layer) {
        if self.capture == Some(Capture::Orbit) {
            self.capture = None;
        }
        self.stop();
        self.layers.push(layer);
    }

    /// A layout change invalidates pointer anchors. Use the actual image
    /// rectangle, in logical points, for the next raw batch.
    pub fn viewport(&mut self, ctx: &egui::Context, rect: Rect) -> Navigation {
        let scale = ctx.pixels_per_point();
        if self.rect != rect || self.scale != scale {
            self.suspend();
            self.rect = rect;
            self.scale = scale;
        }
        if ctx.text_edit_focused() || has_layer(ctx) || !ctx.input(|i| i.focused) {
            if self.capture == Some(Capture::Orbit) {
                self.capture = None;
            }
            self.stop();
        }
        if ctx.current_pass_index() == 0 && self.integrated != self.frame {
            self.integrated = self.frame;
            if self.motion.advance(ctx.input(|i| i.unstable_dt)) {
                ctx.request_repaint();
            }
            if let Some(transition) = self.camera_transition {
                if let Some(sample) = transition.sample(Instant::now()) {
                    self.motion.view = sample;
                    ctx.request_repaint_after(Duration::from_millis(8));
                } else {
                    self.motion.view = transition.target;
                    self.camera_transition = None;
                }
            }
        }
        if self.capture == Some(Capture::Orbit) {
            ctx.output_mut(|output| output.cursor_icon = egui::CursorIcon::Grabbing);
        }
        self.paint_fly_hud(ctx, rect);
        self.camera()
    }

    fn paint_fly_hud(&mut self, ctx: &egui::Context, rect: Rect) {
        if !self.context.model || !rect.is_positive() || !self.flying() {
            self.fly_hint_pending = false;
            self.fly_hint_until = None;
            self.fly_speed_hud_pending = false;
            self.fly_speed_hud_until = None;
            return;
        }
        let now = ctx.input(|input| input.time);
        if self.fly_hint_pending {
            self.fly_hint_pending = false;
            self.fly_hint_until = Some(now + 3.);
        }
        if self.fly_speed_hud_pending {
            self.fly_speed_hud_pending = false;
            self.fly_speed_hud_until = Some(now + 3.);
        }
        if let Some(until) = self.fly_hint_until
            && (!now.is_finite() || now >= until)
        {
            self.fly_hint_until = None;
        }
        if let Some(until) = self.fly_speed_hud_until
            && (!now.is_finite() || now >= until)
        {
            self.fly_speed_hud_until = None;
        }
        let show_hint = self.fly_hint_until.is_some();
        let show_speed = self.fly_speed_hud_until.is_some();
        if !show_hint && !show_speed {
            return;
        }
        let speed = format!("{:.2}", self.fly_speed());
        let hint = pensieve_ui::i18n::text("camera.fly_hint", self.language).unwrap_or(match self
            .language
        {
            Language::En => "Fly: WASD move, Q/E rise/fall, Shift speed ×3",
            Language::Zh => "飞行：WASD 移动，Q/E 升降，Shift 速度 ×3",
        });
        let speed_line =
            pensieve_ui::i18n::format("camera.speed", self.language, &[("speed", &speed)])
                .unwrap_or_else(|| match self.language {
                    Language::En => format!("Speed {speed}×"),
                    Language::Zh => format!("速度 {speed}×"),
                });
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("pensieve.navigation.fly-hud"),
        ));
        let mut lines = Vec::with_capacity(2);
        if show_hint {
            lines.push(hint);
        }
        if show_speed {
            lines.push(speed_line.as_str());
        }
        let font = egui::TextStyle::Body.resolve(&ctx.global_style());
        let widths = lines
            .iter()
            .map(|line| {
                painter
                    .layout_no_wrap((*line).to_owned(), font.clone(), egui::Color32::WHITE)
                    .size()
                    .x
            })
            .fold(0., f32::max);
        let size = egui::vec2(widths + 28., 18. * lines.len() as f32 + 20.);
        let panel = egui::Rect::from_center_size(
            egui::pos2(rect.center().x, rect.top() + size.y * 0.5 + 12.),
            size,
        );
        painter.rect_filled(
            panel,
            8.,
            egui::Color32::from_rgba_unmultiplied(18, 24, 35, 230),
        );
        for (index, line) in lines.into_iter().enumerate() {
            painter.text(
                egui::pos2(panel.left() + 14., panel.top() + 10. + index as f32 * 18.),
                egui::Align2::LEFT_TOP,
                line,
                font.clone(),
                egui::Color32::WHITE,
            );
        }
        let next = [self.fly_hint_until, self.fly_speed_hud_until]
            .into_iter()
            .flatten()
            .fold(f64::INFINITY, f64::min);
        if next.is_finite() {
            ctx.request_repaint_after(Duration::from_secs_f64((next - now).max(0.)));
        }
    }

    pub fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut RawInput) {
        if raw.viewport_id != egui::ViewportId::ROOT {
            return;
        }
        let frame = ctx.cumulative_frame_nr();
        self.widget_text = ctx.text_edit_focused();
        self.widget_layer = has_layer(ctx);
        let mut pad = ctx
            .data_mut(|data| data.remove_temp::<Vec<usize>>(numpad_id()))
            .unwrap_or_default();
        if let Some(native) =
            ctx.data_mut(|data| data.remove_temp::<Vec<(Key, bool, bool)>>(numpad_id()))
        {
            let keys = key_edges(raw);
            if keys
                .clone()
                .map(|(_, key, pressed)| (key, pressed))
                .eq(native.iter().map(|&(key, pressed, _)| (key, pressed)))
            {
                pad.extend(
                    keys.zip(native)
                        .filter_map(|((index, _, _), (_, _, on_pad))| on_pad.then_some(index)),
                );
            }
        }
        let start = self.last_serial + 1;
        self.collect(frame, raw, |index| {
            (start + index as u64, pad.contains(&index))
        });
        if self
            .deliveries
            .iter()
            .any(|d| matches!(d.action, Some(Action::Blur(_))))
        {
            ctx.memory_mut(|m| {
                if let Some(id) = m.focused() {
                    m.surrender_focus(id);
                }
            });
        }
    }

    /// The original, monotonically increasing serial is retained on replay.
    /// A repeated batch never reaches egui a second time, including IME commits.
    pub fn collect(
        &mut self,
        frame: u64,
        raw: &mut RawInput,
        serial: impl Fn(usize) -> (u64, bool),
    ) {
        self.deliveries.clear();
        self.camera_commands.clear();
        if self.frame.is_some_and(|prev| frame <= prev) {
            raw.events.clear();
            return;
        }
        self.frame = Some(frame);
        if !raw.focused || !raw.events.contains(&Event::WindowFocused(true)) {
            self.focused = raw.focused;
        }
        if !raw.focused {
            self.lose_focus();
        } else if self.local_text().is_some()
            || self.widget_layer
            || !self.layers.is_empty()
            || self.composing
        {
            if self.capture == Some(Capture::Orbit) {
                self.capture = None;
            }
            self.stop();
        }
        // Some backends deliver the confirming key before a standalone
        // commit (without a preceding preedit).
        let mut candidate = raw
            .events
            .iter()
            .any(|e| matches!(e, Event::Ime(ImeEvent::Commit(_))));
        let mut committed = None;
        let mut index = 0;
        raw.events.retain(|event| {
            let (number, pad) = serial(index);
            index += 1;
            if number <= self.last_serial {
                return false;
            }
            self.last_serial = number;
            let (owner, action, forwarded) = match event {
                Event::WindowFocused(gain) => {
                    if !gain {
                        self.lose_focus();
                    }
                    self.focused = *gain && raw.focused;
                    pass(Owner::Window)
                }
                _ if !self.focused => consume(Owner::Suppressed),
                Event::Ime(ime) => {
                    self.stop();
                    candidate |= self.composing;
                    self.composing = composing(ime, self.composing);
                    if let ImeEvent::Commit(text) = ime {
                        candidate = true;
                        committed = Some(text.clone());
                    }
                    if self
                        .layers
                        .last()
                        .is_some_and(|layer| layer.child.is_none())
                    {
                        consume(Owner::Ime)
                    } else {
                        pass(Owner::Ime)
                    }
                }
                Event::Text(text) if committed.take().as_ref() == Some(text) => consume(Owner::Ime),
                _ => self.route(event, pad, &mut candidate),
            };
            self.deliveries.push(Delivery {
                frame,
                serial: number,
                owner,
                action,
                forwarded,
            });
            forwarded
        });
    }

    fn lose_focus(&mut self) {
        self.down.clear();
        self.exit();
        self.motion.pointer = None;
        self.capture = None;
        self.swallow = None;
        self.composing = false;
        self.focused = false;
    }

    fn route(&mut self, e: &Event, pad: bool, candidate: &mut bool) -> Route {
        use PointerButton::{Middle, Primary, Secondary};
        if self.camera_transition.is_some() && self.is_camera_interrupt(e) {
            self.interrupt_camera();
        }
        match *e {
            Event::ModifiersChanged(m) => {
                self.motion.shift = self.flying() && m.shift;
                return pass(Owner::Window);
            }
            Event::Key { modifiers, .. } if self.flying() => self.motion.shift = modifiers.shift,
            _ => {}
        }
        if let Event::Key {
            key,
            pressed,
            repeat,
            modifiers,
            physical_key,
        } = *e
        {
            let id = (physical_key.unwrap_or(key), pad);
            if !pressed {
                self.down.remove(&id);
                if self.flying()
                    && let Some(binding) = self.registry.lookup(Shortcut::bare(key), &self.context)
                {
                    self.motion.keys.retain(|&cmd| binding.command != cmd);
                }
                if key == Key::Enter {
                    *candidate = false;
                }
                return if key == Key::Escape && !self.widget_layer {
                    consume(Owner::Suppressed)
                } else {
                    pass(Owner::Widget)
                };
            }
            let held = repeat || !self.down.insert(id);
            if self.composing || (*candidate && matches!(key, Key::Enter | Key::Tab | Key::Escape))
            {
                return consume(Owner::Ime);
            }
            if held {
                // Let egui repeat text editing and cursor movement, never
                // confirmation, local undo, Tab, Escape or discrete commands.
                return if let Some(text) = self.local_text()
                    && !modifiers.command
                    && !modifiers.ctrl
                    && !modifiers.mac_cmd
                    && !matches!(key, Key::Enter | Key::Escape | Key::Tab)
                {
                    pass(Owner::Text(text))
                } else {
                    consume(Owner::Suppressed)
                };
            }
            if key == Key::Escape {
                return self.escape();
            }
            if let Some(capture) = self.capture {
                return consume(Owner::Capture(capture));
            }
            if let Some(text) = self.local_text() {
                return local_key(text, key, modifiers);
            }
            if let Some(layer) = self.layers.last() {
                if layer.kind == LayerKind::Help
                    && (key == Key::Questionmark || (key == Key::Slash && modifiers.shift))
                {
                    return self.dismiss();
                }
                return consume(Owner::Layer(layer.id));
            }
            if self.widget_layer {
                return pass(Owner::Widget);
            }
            let Some(shortcut) = Shortcut::from_event(self.platform, key, modifiers, pad) else {
                return pass(Owner::Widget);
            };
            if let Some(entry) = self.registry.lookup(shortcut, &self.context) {
                return self.execute(entry);
            }
            return pass(Owner::Widget);
        }
        if matches!(e, Event::PointerGone) {
            self.exit();
            self.motion.pointer = None;
            self.capture = None;
            self.swallow = None;
            return pass(Owner::Window);
        }
        if let Event::PointerButton {
            button,
            pressed: false,
            ..
        } = *e
            && self.swallow == Some(button)
        {
            self.swallow = None;
            return consume(Owner::Suppressed);
        }
        if let Some(capture) = self.capture {
            let owner = Owner::Capture(capture);
            if self.local_text().is_some() || self.widget_layer || !self.layers.is_empty() {
                if capture == Capture::Orbit {
                    self.capture = None;
                }
                return consume(owner);
            }
            let cancel = matches!(
                e,
                Event::PointerButton {
                    button: Secondary,
                    pressed: true,
                    ..
                }
            ) || (capture == Capture::Stroke
                && matches!(e, Event::MouseWheel { .. } | Event::Zoom(_)));
            if cancel {
                self.capture = None;
                return (
                    owner,
                    Some(Action::Cancel(capture)),
                    capture == Capture::Stroke,
                );
            }
            if let Event::PointerMoved(p) = *e {
                self.motion.moved(p, self.rect, Some(capture));
            }
            if let Event::PointerButton {
                button,
                pressed: false,
                ..
            } = *e
                && button == capture.button()
            {
                self.capture = None;
            }
            return if capture == Capture::Stroke {
                pass(owner)
            } else {
                consume(owner)
            };
        }
        if let Some(layer) = self.layers.last() {
            if let Event::PointerButton {
                pos,
                button,
                pressed: true,
                ..
            } = *e
                && !layer.rect.contains(pos)
                && matches!(
                    layer.kind,
                    LayerKind::Popup | LayerKind::Hud | LayerKind::Help
                )
            {
                self.swallow = Some(button);
                return self.dismiss();
            }
            if let Some(child) = layer.child
                && is_text(e)
            {
                return pass(Owner::Text(child));
            }
            return consume(Owner::Layer(layer.id));
        }
        if self.widget_layer {
            return pass(Owner::Widget);
        }
        if self.composing && is_text(e) {
            return consume(Owner::Ime);
        }
        if let Some(text) = self.local_text() {
            return pass(Owner::Text(text));
        }
        if self.composing {
            return consume(Owner::Ime);
        }
        match *e {
            Event::PointerMoved(p) => {
                if !self.rect.contains(p) {
                    self.stop();
                    if self.capture != Some(Capture::Stroke) {
                        self.capture = None;
                    }
                    self.swallow = None;
                }
                self.motion.moved(p, self.rect, None);
                pass(if self.flying() {
                    Owner::Fly
                } else {
                    Owner::Widget
                })
            }
            Event::PointerButton {
                pos,
                button,
                pressed,
                modifiers,
            } => {
                self.motion.pointer = Some(pos);
                if button == Secondary && !pressed && self.motion.temporary {
                    self.stop();
                    return emit(Owner::Fly, Action::ExitFly);
                }
                if !self.in_view() {
                    self.stop();
                    return pass(Owner::Widget);
                }
                if !pressed {
                    return pass(Owner::Widget);
                }
                if button == Secondary {
                    if self.motion.explicit || self.motion.temporary {
                        return consume(Owner::Fly);
                    }
                    self.motion.temporary = true;
                    self.fly_hint_pending = true;
                    self.context.fly = true;
                    self.motion.shift = modifiers.shift;
                    return emit(Owner::Fly, Action::EnterFly);
                }
                if self.flying() {
                    return consume(Owner::Fly);
                }
                let capture = match button {
                    Middle => Capture::Pan(Middle),
                    Primary
                        if (self.selecting || self.context.mode == Mode::Clean)
                            && !modifiers.alt =>
                    {
                        Capture::Stroke
                    }
                    Primary if modifiers.shift => Capture::Pan(Primary),
                    Primary => Capture::Orbit,
                    _ => return pass(Owner::Widget),
                };
                self.capture = Some(capture);
                (Owner::Capture(capture), None, capture == Capture::Stroke)
            }
            Event::MouseWheel {
                unit,
                delta,
                phase,
                modifiers,
            } if self.in_view() => {
                if self.selecting && self.context.brush && modifiers.alt && delta.y.is_finite() {
                    let points = match unit {
                        egui::MouseWheelUnit::Point => 1.,
                        egui::MouseWheelUnit::Line => 40.,
                        egui::MouseWheelUnit::Page => self.rect.height(),
                    };
                    self.brush_radius_delta =
                        (self.brush_radius_delta + delta.y * points / 12.).clamp(-192., 192.);
                    return consume(Owner::Viewport);
                }
                self.motion.wheel(unit, delta, phase, self.rect);
                if self.flying() && delta.y != 0. {
                    self.fly_speed_hud_pending = true;
                }
                consume(if self.flying() {
                    Owner::Fly
                } else {
                    Owner::Viewport
                })
            }
            Event::Zoom(factor) if self.in_view() => {
                if !self.flying() {
                    self.motion.view.zoom(f64::from(factor).log2());
                }
                consume(Owner::Viewport)
            }
            _ => pass(Owner::Widget),
        }
    }

    /// Menu and script entry point. Close the invoking popup and restore
    /// focus first. Movement requires key edges, not a one-shot invocation.
    pub fn invoke(&mut self, id: &str) -> Option<Action> {
        let entry = self.registry.by_id(id)?;
        if !self.focused || self.composing {
            return None;
        }
        if entry.command == Command::Escape {
            return self.escape().1;
        }
        if self.capture.is_some()
            || self.local_text().is_some()
            || self.widget_layer
            || !self.layers.is_empty()
            || entry.scope == pensieve_ui::commands::Scope::Fly
        {
            return Some(Action::Disabled(entry.command, Disabled::OutsideScope));
        }
        self.execute(entry).1
    }

    fn execute(&mut self, entry: &pensieve_ui::commands::Descriptor) -> Route {
        use Command::*;
        let intent = match entry.resolve(&self.context) {
            Ok(intent) => intent,
            Err(reason) => return emit(Owner::Command, Action::Disabled(entry.command, reason)),
        };
        let mut owner = Owner::Command;
        match entry.command {
            Forward | Back | Left | Right | Up | Down => {
                if !self.in_view() {
                    return consume(Owner::Fly);
                }
                if !self.motion.keys.contains(&entry.command) {
                    self.motion.keys.push(entry.command);
                }
                owner = Owner::Fly;
            }
            FlyMode => self.set_fly(!self.flying()),
            Fit => {
                let from = self.motion.view;
                self.exit();
                self.motion.view.focus();
                self.camera_commands.push((Fit, from, self.motion.view));
            }
            Home => {
                let from = self.motion.view;
                self.exit();
                self.motion.view.reset();
                self.camera_commands.push((Home, from, self.motion.view));
            }
            Projection if self.projection_locked => {
                return emit(owner, Action::Disabled(Projection, Disabled::OutsideScope));
            }
            Projection => {
                self.projection = match self.projection {
                    ProjectionMode::Perspective => ProjectionMode::Orthographic,
                    ProjectionMode::Orthographic => ProjectionMode::Perspective,
                };
            }
            Smaller => self.brush_radius_delta = (self.brush_radius_delta - 8.).max(-192.),
            Larger => self.brush_radius_delta = (self.brush_radius_delta + 8.).min(192.),
            Grid => self.grid = !self.grid,
            Zen => self.zen = !self.zen,
            Timeline => {
                self.zen = false;
                self.context.timeline = !self.context.timeline;
            }
            Histogram => {
                self.zen = false;
                self.context.timeline = false;
            }
            Inspect => self.context.mode = Mode::Inspect,
            Clean | Pick | Rectangle | Lasso | Brush | Sphere | Box | Color | Opacity | Outlier => {
                self.context.mode = Mode::Clean;
                self.context.brush = entry.command == Brush;
            }
            Edit | Translate | Rotate | Scale => self.context.mode = Mode::Edit,
            Train => self.context.mode = Mode::Train,
            Animate => self.context.mode = Mode::Animate,
            _ => {}
        }
        emit(owner, Action::Command(intent))
    }

    fn is_camera_interrupt(&self, event: &Event) -> bool {
        match event {
            Event::Key {
                key: Key::W | Key::A | Key::S | Key::D | Key::Q | Key::E,
                pressed: true,
                ..
            } => true,
            Event::PointerButton { pressed: true, .. }
            | Event::MouseWheel { .. }
            | Event::Zoom(_) => true,
            Event::PointerMoved(_) => self.capture.is_some() || self.flying(),
            _ => false,
        }
    }

    fn dismiss(&mut self) -> Route {
        let layer = self.layers.pop().expect("top layer");
        emit(Owner::Layer(layer.id), Action::Dismiss(layer.id))
    }

    fn escape(&mut self) -> Route {
        if let Some(capture) = self.capture.take() {
            if capture == Capture::Stroke && self.context.selection_escape_passthrough {
                return pass(Owner::Viewport);
            }
            return (
                Owner::Capture(capture),
                Some(Action::Cancel(capture)),
                capture == Capture::Stroke,
            );
        }
        if !self.layers.is_empty() {
            return self.dismiss();
        }
        if self.widget_layer {
            return pass(Owner::Widget);
        }
        if let Some(text) = self.local_text() {
            if text == (Text::Search { nonempty: true }) {
                self.text = Some(Text::Search { nonempty: false });
                return emit(Owner::Text(text), Action::ClearSearch);
            }
            self.text = None;
            self.widget_text = false;
            return emit(Owner::Text(text), Action::Blur(text));
        }
        if self.flying() {
            self.exit();
            return emit(Owner::Fly, Action::ExitFly);
        }
        if self.load_focused {
            self.load_focused = false;
            return emit(Owner::Command, Action::CancelLoad);
        }
        if self.context.selection_escape_passthrough {
            return pass(Owner::Viewport);
        }
        if self.context.selected_points > 0 {
            self.context.selected_points = 0;
            return emit(Owner::Command, Action::ClearSelection);
        }
        consume(Owner::Command)
    }
}

fn has_layer(ctx: &egui::Context) -> bool {
    ctx.memory(|m| m.top_modal_layer().is_some()) || egui::Popup::is_any_open(ctx)
}

fn key_edges(input: &RawInput) -> impl Iterator<Item = (usize, Key, bool)> + Clone + '_ {
    input
        .events
        .iter()
        .enumerate()
        .filter_map(|(i, event)| match event {
            Event::Key { key, pressed, .. } => Some((i, *key, *pressed)),
            _ => None,
        })
}

/// Preserve key order independently of pointer events consumed by Studio's HUD.
pub fn remember_keypad(ctx: &egui::Context, input: &RawInput, pad: &[usize]) {
    let edges: Vec<_> = key_edges(input)
        .map(|(i, key, pressed)| (key, pressed, pad.contains(&i)))
        .collect();
    ctx.data_mut(|data| data.insert_temp(numpad_id(), edges));
}

pub fn numpad_id() -> egui::Id {
    egui::Id::new("studio.native.numpad")
}

#[allow(deprecated)]
fn composing(ime: &ImeEvent, previous: bool) -> bool {
    match ime {
        ImeEvent::Enabled => true,
        ImeEvent::Disabled | ImeEvent::Commit(_) => false,
        ImeEvent::Preedit { text, .. } => !text.is_empty(),
        ImeEvent::DeleteSurrounding { .. } => previous,
    }
}

fn is_text(e: &Event) -> bool {
    matches!(
        e,
        Event::Cut | Event::Copy | Event::Paste(_) | Event::Text(_)
    )
}

fn local_key(text: Text, key: Key, m: Modifiers) -> Route {
    let owner = Owner::Text(text);
    if (m.command || m.ctrl || m.mac_cmd)
        && !matches!(
            key,
            Key::A
                | Key::C
                | Key::V
                | Key::X
                | Key::Z
                | Key::ArrowLeft
                | Key::ArrowRight
                | Key::Backspace
                | Key::Delete
        )
    {
        consume(owner)
    } else {
        pass(owner)
    }
}

impl Dispatcher {
    pub fn sync_scene(
        &mut self,
        viewer: &pensieve_application::viewer::Viewer,
        selecting: bool,
        loading: bool,
    ) {
        self.context.project = viewer.project().is_some();
        self.context.model = viewer.preview().is_some();
        self.context.assets = !viewer.versions().is_empty();
        self.context.editable_target = viewer.visible() == Some(true);
        self.context.selected_nodes = usize::from(viewer.selected().is_some());
        self.context.busy = loading;
        self.load_focused &= loading;
        self.selecting = selecting;
    }

    pub fn cancel_load(&self) -> bool {
        self.deliveries
            .iter()
            .any(|d| d.action == Some(Action::CancelLoad))
    }
}

#[cfg(all(test, target_os = "macos"))]
mod desktop;
