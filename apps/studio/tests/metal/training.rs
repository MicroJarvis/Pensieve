//! Opt-in, windowless Studio replay with real controls, Metal and paint fences.
use super::*;
use egui::{Event, Pos2, Shape};
use pensieve_viewport::live::Request;
use std::{
    collections::HashMap,
    thread,
    time::{Duration, Instant},
};

struct Replay {
    studio: Studio,
    frame: eframe::Frame,
    ctx: egui::Context,
    labels: HashMap<String, Pos2>,
    target: Option<wgpu::Texture>,
}

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        pressed,
        button: egui::PointerButton::Primary,
        modifiers: Default::default(),
    }
}

impl Replay {
    fn draw(&mut self, events: Vec<Event>) -> Option<std::sync::Arc<Request>> {
        let mut input = egui::RawInput {
            events,
            focused: true,
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(320., 240.),
            )),
            ..Default::default()
        };
        self.studio.raw_input_hook(&self.ctx, &mut input);
        let output = self
            .ctx
            .run_ui(input, |ui| self.studio.ui(ui, &mut self.frame));
        self.labels = output
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                Shape::Text(t) => Some((
                    t.galley.text().to_string(),
                    t.visual_bounding_rect().center(),
                )),
                _ => None,
            })
            .collect();
        let before = self.studio.completed();
        self.target = Some(paint(&self.studio, &self.frame, &self.ctx, output));
        let request = self.studio.sampled_training.clone()?;
        let sample = request.sample();
        // Concurrent polling can run the submission callback on the trainer
        // thread after device.wait has observed the GPU fence.
        let deadline = Instant::now() + Duration::from_secs(2);
        while self.studio.completed() == before && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(self.studio.completed(), before + 1);
        assert_eq!(sample.revision, u64::from(sample.step));
        for label in [
            format!("Step {}", sample.step),
            format!("Loss {:.6}", sample.loss.unwrap()),
            format!("Elapsed {:.2} s", sample.elapsed.as_secs_f64()),
        ] {
            assert!(
                self.labels.contains_key(&label),
                "missing {label} in {:?}",
                self.labels
            );
        }
        Some(request)
    }

    // Diagnostic only. Read a central patch of the final egui pass, excluding
    // controls and telemetry. The live attachments have no copy capability.
    fn patch(&self) -> Vec<u8> {
        use wgpu::*;
        let owner = &self.studio.owner;
        let buffer = owner.device().create_buffer(&BufferDescriptor {
            label: Some("training diagnostic"),
            size: 256 * 48,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = owner.device().create_command_encoder(&Default::default());
        let mut src = self.target.as_ref().unwrap().as_image_copy();
        src.origin = Origin3d {
            x: 128,
            y: 144,
            z: 0,
        };
        encoder.copy_texture_to_buffer(
            src,
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            Extent3d {
                width: 64,
                height: 48,
                depth_or_array_layers: 1,
            },
        );
        let index = owner.queue().submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.map_async(MapMode::Read, .., move |result| tx.send(result).unwrap());
        owner.wait(Some(index)).unwrap();
        rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        let bytes = buffer.get_mapped_range(..).unwrap().to_vec();
        buffer.unmap();
        assert!(bytes.as_chunks::<4>().0.iter().any(|px| px != &bytes[..4]));
        bytes
    }

    fn click(&mut self, label: &str) {
        self.draw(vec![]);
        let pos = *self
            .labels
            .get(label)
            .unwrap_or_else(|| panic!("missing {label} in {:?}", self.labels));
        self.draw(vec![
            Event::PointerMoved(pos),
            button(pos, true),
            button(pos, false),
        ]);
        eprintln!("clicked {label}");
    }

    fn wait(&mut self, ready: impl Fn(&Request) -> bool) -> std::sync::Arc<Request> {
        let start = Instant::now();
        loop {
            thread::sleep(Duration::from_millis(16));
            if let Some(frame) = self.draw(vec![])
                && ready(&frame)
            {
                return frame;
            }
            assert!(
                start.elapsed() < Duration::from_secs(40),
                "no matching frame {:?}",
                self.labels
            );
        }
    }
}

pub fn run() -> eframe::Result {
    let (owner, _) = setup("training");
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
    let studio = Studio::new(owner, state.renderer.clone()).unwrap();
    let initial = studio.viewer.gpu().ledger().snapshot().active;
    let mut frame = eframe::Frame::_new_kittest();
    frame.wgpu_render_state = Some(state);
    let mut ui = Replay {
        studio,
        frame,
        ctx: Default::default(),
        labels: Default::default(),
        target: None,
    };
    ui.click("Training");
    ui.click("Start");
    if pensieve_brush::capabilities().training.is_err() {
        assert!(ui.draw(vec![]).is_none());
        assert!(ui.labels.contains_key("Configured"));
        eprintln!("PASS disabled training");
        return Ok(());
    }
    let first = ui.wait(|_| true);
    let initial_patch = ui.patch();
    let session = first.session();
    for _ in 0..3 {
        let prior = ui.studio.sampled_training.as_ref().unwrap().id();
        let start = Instant::now();
        thread::sleep(Duration::from_millis(680));
        let current = ui.draw(vec![]).unwrap();
        eprintln!(
            "slow before={prior} after={} step={} elapsed_ns={}",
            current.id(),
            current.sample().step,
            start.elapsed().as_nanos()
        );
        assert!(current.id() >= prior + 3);
    }
    assert_ne!(initial_patch, ui.patch(), "unchanged intermediate model");
    let start = Instant::now();
    let mut last = ui.studio.sampled_training.clone().unwrap();
    let mut count = 0;
    let mut losses = std::collections::HashSet::new();
    let window = Duration::from_secs(10);
    while start.elapsed() < window {
        thread::sleep(Duration::from_millis(16));
        let frame = ui.draw(vec![]).unwrap();
        let time = start.elapsed();
        if time >= window {
            break;
        }
        if frame.id() == last.id() {
            continue;
        }
        let sample = frame.sample();
        assert_eq!(frame.session(), session);
        assert!(
            frame.id() > last.id()
                && sample.step > last.sample().step
                && sample.elapsed > last.sample().elapsed
        );
        let loss = sample.loss.unwrap();
        assert!(loss.is_finite());
        losses.insert(loss.to_bits());
        count += 1;
        eprintln!(
            "sample ns={} frame={} step={} loss={loss} elapsed_ns={}",
            time.as_nanos(),
            frame.id(),
            sample.step,
            sample.elapsed.as_nanos()
        );
        last = frame;
    }
    let hz = f64::from(count) / window.as_secs_f64();
    eprintln!(
        "steady window_ns={} samples={count} hz={hz} target={} present=false",
        window.as_nanos(),
        (5.0..=10.0).contains(&hz)
    );
    assert!(losses.len() > 1 && count > 1);
    ui.click("Pause");
    thread::sleep(Duration::from_millis(200));
    let paused = ui.draw(vec![]).unwrap();
    let paused_patch = ui.patch();
    assert!(ui.labels.contains_key("Paused"));
    let p = egui::pos2(150., 175.);
    let q = egui::pos2(184., 186.);
    ui.draw(vec![Event::PointerMoved(p), button(p, true)]);
    ui.draw(vec![Event::PointerMoved(q), button(q, false)]);
    let moved = ui.wait(|f| f.camera() != paused.camera());
    assert_eq!(paused.sample(), moved.sample());
    assert_ne!(
        paused_patch,
        ui.patch(),
        "camera did not affect rendered pixels"
    );
    eprintln!(
        "paused orbit step={} frame={} moved={}",
        paused.sample().step,
        paused.id(),
        moved.id()
    );
    ui.click("Resume");
    let baseline = ui.wait(|f| f.sample().step > paused.sample().step);
    ui.draw(vec![Event::PointerMoved(p), button(p, true)]);
    let drag = Instant::now();
    let mut previous = baseline.clone();
    let mut changes = 0;
    let mut pos = p;
    for i in 1..=90 {
        pos.x = p.x + 40. * (i as f32 * 0.07).sin();
        let frame = ui.draw(vec![Event::PointerMoved(pos)]).unwrap();
        assert!(frame.sample().step >= previous.sample().step && frame.id() >= previous.id());
        changes += usize::from(frame.camera() != previous.camera());
        previous = frame;
        thread::sleep(Duration::from_millis(5));
    }
    let release = Instant::now();
    ui.draw(vec![button(pos, false)]);
    let resumed =
        ui.wait(|f| f.sample().step > previous.sample().step && f.camera() != baseline.camera());
    assert!(changes > 1);
    eprintln!(
        "drag moves=90 changes={changes} duration_ns={} steps={},{},{} release_to_paint_ns={}",
        (release - drag).as_nanos(),
        baseline.sample().step,
        previous.sample().step,
        resumed.sample().step,
        release.elapsed().as_nanos()
    );
    ui.click("Cancel");
    thread::sleep(Duration::from_millis(200));
    assert!(ui.draw(vec![]).is_none());
    assert!(ui.labels.contains_key("Cancelled"));
    assert_eq!(ui.studio.viewer.gpu().ledger().snapshot().active, initial);
    ui.click("Start");
    let next = ui.wait(|_| true);
    assert_ne!(session, next.session());
    ui.click("Stop");
    ui.draw(vec![]);
    assert!(ui.labels.contains_key("Stopped"));
    ui.click("Close");
    assert_eq!(ui.studio.viewer.gpu().ledger().snapshot().active, initial);
    eprintln!(
        "PASS live Metal sessions={session},{} ledger={initial}",
        next.session()
    );
    Ok(())
}
