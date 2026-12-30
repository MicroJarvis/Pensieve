//! Exercise the same activation, Native hook, Studio UI and ModelRequest used
//! at launch. Only the window, input source and presentation are omitted.
use super::*;
use crate::app::{self, Native, Studio};
use eframe::{App, egui_wgpu, wgpu};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Debug)]
struct File(PathBuf);
impl egui::DroppedFile for File {
    fn path(&self) -> &Path {
        &self.0
    }
    fn bytes(&self) -> Result<Vec<u8>, String> {
        panic!("synchronous read")
    }
}

fn fixture(root: &Path) -> Arc<File> {
    let path = root.join("point.ply");
    let mut header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n".to_owned();
    for field in
        "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 opacity f_dc_0 f_dc_1 f_dc_2"
            .split_whitespace()
    {
        header.push_str(&format!("property float {field}\n"));
    }
    let mut data = (header + "end_header\n").into_bytes();
    for value in [0f32, 0., 0., 1., 0., 0., 0., -2., -2., -2., 1., 1., 0., 0.] {
        data.extend(value.to_le_bytes());
    }
    std::fs::write(&path, data).unwrap();
    Arc::new(File(path))
}

#[test]
fn scoped_desktop_native_hook_to_submitted_camera() {
    let source = pollster::block_on(pensieve_gpu::Source::request(wgpu::Backends::METAL)).unwrap();
    let owner = pollster::block_on(source.open()).unwrap();
    let config = egui_wgpu::WgpuConfiguration {
        wgpu_setup: app::setup(&owner),
        ..Default::default()
    };
    let state = pollster::block_on(egui_wgpu::RenderState::create(
        &config,
        owner.instance(),
        None,
        Default::default(),
    ))
    .unwrap();
    let studio = Studio::new(owner.clone(), state.renderer.clone()).unwrap();
    assert!(studio.input.is_none());
    let mut native = Native::new(owner, state.renderer.clone(), activate(studio));
    let mut frame = eframe::Frame::_new_kittest();
    frame.wgpu_render_state = Some(state);
    let ctx = egui::Context::default();
    let root = tempfile::tempdir().unwrap();
    let mut drop = Some(fixture(root.path()));
    let mut draw = |app: &mut Native<Studio>, events: Vec<Event>| {
        let n = ctx.cumulative_frame_nr();
        let mut raw = RawInput {
            screen_rect: Some(Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(480., 336.),
            )),
            time: Some(n as f64 / 16.),
            events: events.clone(),
            ..Default::default()
        };
        app.raw_input_hook(&ctx, &mut raw);
        // Feed the fixture directly after the startup gate. No surface or
        // render callbacks are executed by this offscreen UI.
        if let Some(file) = drop.take() {
            raw.dropped_files.push(file);
        }
        let mut output = ctx.run_ui(raw, |ui| app.app.ui(ui, &mut frame));
        output.textures_delta.clear();
        app.app.owner.wait(None).unwrap();
        let d = app.app.input.as_ref().unwrap();
        if !events.is_empty() || d.flying() {
            println!(
                "desktop frame={n} events={events:?} rect={:?} deliveries={:?} keys={:?} velocity={:?} camera={:?}",
                d.rect,
                d.deliveries,
                d.held(),
                d.velocity(),
                d.camera()
            );
        }
        d.camera()
    };
    let start = Instant::now();
    while native.app.sampled.is_none() {
        assert!(start.elapsed() < Duration::from_secs(30));
        draw(&mut native, vec![]);
    }
    let rect = native.app.sampled.unwrap().0;
    let initial = draw(&mut native, vec![]);
    let key = |key, pressed| Event::Key {
        key,
        physical_key: Some(key),
        pressed,
        repeat: false,
        modifiers: Modifiers::NONE,
    };
    assert_eq!(
        draw(
            &mut native,
            vec![
                key(Key::W, true),
                key(Key::W, false),
                key(Key::E, true),
                key(Key::E, false)
            ]
        ),
        initial
    );
    assert_eq!(native.app.input.as_ref().unwrap().context.mode, Mode::Edit);
    let right = Event::PointerButton {
        pos: rect.center(),
        button: PointerButton::Secondary,
        pressed: true,
        modifiers: Modifiers::NONE,
    };
    let moved = draw(&mut native, vec![right.clone(), key(Key::W, true)]);
    assert_ne!(moved, initial);
    assert!(
        native
            .app
            .input
            .as_ref()
            .unwrap()
            .fly_hint_visible(ctx.input(|input| input.time))
    );
    assert_eq!(
        draw(
            &mut native,
            vec![Event::WindowFocused(false), Event::WindowFocused(true)]
        ),
        moved
    );
    for _ in 0..6 {
        assert_eq!(draw(&mut native, vec![]), moved);
    }
    assert_eq!(
        native.app.sampled_request.as_ref().unwrap().navigation(),
        moved
    );
    println!("desktop initial={initial:?} submitted={moved:?} subsequent_frames=6 displacement=0");

    let mut view = moved;
    for (k, cause) in [
        (Key::A, "modal"),
        (Key::D, "ime"),
        (Key::S, "text"),
        (Key::Q, "release"),
        (Key::E, "escape"),
    ] {
        let now = draw(&mut native, vec![right.clone(), key(k, true)]);
        assert_ne!(now, view);
        let input = native.app.input.as_mut().unwrap();
        assert_eq!(input.held().len(), 1);
        assert_eq!(input.deliveries[1].owner, Owner::Fly);
        let mut cancel = vec![];
        match cause {
            "modal" => {
                input.open(Layer {
                    id: egui::Id::new("test"),
                    kind: LayerKind::Modal,
                    rect,
                    child: None,
                });
                cancel.insert(0, key(Key::G, true));
            }
            "ime" => cancel.insert(
                0,
                Event::Ime(ImeEvent::Preedit {
                    text: "zi".into(),
                    active_range_chars: None,
                }),
            ),
            "text" => {
                input.text = Some(Text::Numeric);
                cancel.insert(
                    0,
                    Event::Key {
                        key: Key::Z,
                        physical_key: Some(Key::Z),
                        pressed: true,
                        repeat: false,
                        modifiers: Modifiers::COMMAND,
                    },
                );
            }
            "release" => cancel.insert(
                0,
                Event::PointerButton {
                    pos: rect.center(),
                    button: PointerButton::Secondary,
                    pressed: false,
                    modifiers: Modifiers::NONE,
                },
            ),
            "escape" => cancel.insert(0, key(Key::Escape, true)),
            _ => unreachable!(),
        }
        // Keep the movement key physically down through takeover.

        assert_eq!(draw(&mut native, cancel), now);
        let input = native.app.input.as_ref().unwrap();
        assert!(input.held().is_empty());
        assert_eq!(input.velocity(), [0.; 3]);
        let mut resume = vec![key(k, false)];
        match cause {
            "modal" => {
                assert!(matches!(input.deliveries[0].owner, Owner::Layer(_)));
                resume.extend([
                    key(Key::G, false),
                    key(Key::Escape, true),
                    key(Key::Escape, false),
                ]);
            }
            "text" => {
                assert_eq!(input.deliveries[0].owner, Owner::Text(Text::Numeric));
                assert!(input.deliveries[0].forwarded);
                resume.extend([
                    key(Key::Z, false),
                    key(Key::Escape, true),
                    key(Key::Escape, false),
                ]);
            }
            "ime" => resume.push(Event::Ime(ImeEvent::Commit("字".into()))),
            "escape" => resume.push(key(Key::Escape, false)),
            _ => {}
        }
        assert_eq!(draw(&mut native, resume), now);
        for _ in 0..6 {
            assert_eq!(draw(&mut native, vec![]), now);
        }
        assert_eq!(
            native.app.sampled_request.as_ref().unwrap().navigation(),
            now
        );
        println!(
            "desktop cause={cause} initial={view:?} moved={now:?} subsequent_frames=6 displacement=0"
        );
        view = now;
    }
    let mut repeat = key(Key::G, true);
    if let Event::Key { repeat: flag, .. } = &mut repeat {
        *flag = true;
    }
    draw(
        &mut native,
        vec![key(Key::G, true), repeat, key(Key::G, false)],
    );
    let input = native.app.input.as_ref().unwrap();
    assert!(input.grid);
    assert_eq!(
        input
            .deliveries
            .iter()
            .filter(|d| d.action.is_some())
            .count(),
        1
    );
    let mut first = RawInput {
        events: vec![key(Key::G, true)],
        ..Default::default()
    };
    let mut replay = first.clone();
    native.raw_input_hook(&ctx, &mut first);
    native.raw_input_hook(&ctx, &mut replay);
    assert!(replay.events.is_empty());
    assert!(!native.app.input.as_ref().unwrap().grid);
}
