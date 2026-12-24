//! Automatic offscreen Metal regression on macOS. Explicit modes use run_native.
#[path = "metal/identity.rs"]
mod identity;
use eframe::{App, egui, egui_wgpu, wgpu};
use pensieve_gpu::{Gpu, Rejection};
use pensieve_studio::{Studio, handles};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
};

struct Trace(bool);
static SUBMITS: AtomicUsize = AtomicUsize::new(0);
static CHECKED: AtomicUsize = AtomicUsize::new(0);
static REQUESTS: AtomicUsize = AtomicUsize::new(0);
static COMPLETED: AtomicBool = AtomicBool::new(false);
static OCCLUDED: AtomicBool = AtomicBool::new(false);
static SUBMISSIONS: Mutex<Submissions> = Mutex::new(Submissions {
    preview_bound: false,
    pending: None,
    submitted: Vec::new(),
});

// This single-frame probe serializes the three stages. Match commands to
// actual wgpu-core submit indices, ignoring empty submits and font draws.
#[derive(Debug, PartialEq, Eq)]
enum Work {
    Compute,
    Render,
    Ui,
}

struct Submissions {
    preview_bound: bool,
    pending: Option<Work>,
    submitted: Vec<(Work, u64)>,
}

impl Submissions {
    fn observe(&mut self, msg: &str) {
        if msg.starts_with("ComputePass::dispatch ") {
            self.pending = Some(Work::Compute);
        } else if msg.starts_with("RenderPass::draw ") {
            self.pending = Some(Work::Render);
        } else if msg.starts_with("Pass::set_bind_group 1 ") {
            self.preview_bound = msg.contains("egui_user_image_");
        } else if self.preview_bound && msg.starts_with("RenderPass::draw_indexed ") {
            self.pending = Some(Work::Ui);
        } else if let Some(index) = msg.strip_prefix("Queue::submit returned submit index ") {
            self.preview_bound = false;
            if let Some(work) = self.pending.take() {
                self.submitted.push((work, index.parse().unwrap()));
            }
        }
    }
}

impl log::Log for Trace {
    fn enabled(&self, meta: &log::Metadata<'_>) -> bool {
        meta.target().starts_with("wgpu_core")
    }
    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let msg = record.args().to_string();
        SUBMISSIONS.lock().unwrap().observe(&msg);
        if msg == "Adapter::request_device" {
            REQUESTS.fetch_add(1, SeqCst);
        }
        if msg == "Queue::submit" {
            SUBMITS.fetch_add(1, SeqCst);
        }
        if self.0 {
            eprintln!("{} {msg}", record.target());
        }
    }
    fn flush(&self) {}
}

// Occluded windows on macOS have no drawable. Exercise the same Studio UI,
// renderer and native texture binding on an explicit Metal attachment instead.
fn offscreen(studio: &mut Studio, frame: &mut eframe::Frame) {
    let ctx = egui::Context::default();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(320., 240.),
        )),
        ..Default::default()
    };
    let mut output = ctx.run_ui(input, |ui| studio.ui(ui, frame));
    let jobs = ctx.tessellate(output.shapes, output.pixels_per_point);
    let state = frame.wgpu_render_state().unwrap();
    let device = &state.device;
    let screen = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [320, 240],
        pixels_per_point: output.pixels_per_point,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen UI"),
        size: wgpu::Extent3d {
            width: 320,
            height: 240,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: state.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut renderer = state.renderer.write();
    for (id, deltas) in output.textures_delta.set.drain() {
        for delta in deltas {
            renderer.update_texture(device, &state.queue, id, &delta);
        }
    }
    let mut commands = renderer.update_buffers(device, &state.queue, &mut encoder, &jobs, &screen);
    let mut pass = encoder
        .begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("egui offscreen"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        })
        .forget_lifetime();
    renderer.render(&mut pass, &jobs, &screen);
    drop(pass);
    commands.push(encoder.finish());
    let index = state.queue.submit(commands);
    eprintln!("ui offscreen submit={index:?} present=false");
    handles(state).wait(Some(index)).unwrap();
    for id in output.textures_delta.free.drain() {
        renderer.free_texture(&id);
    }
    assert!(studio.completed() > 0);
}

struct Probe(Studio, usize, Vec<identity::Case>);
impl eframe::App for Probe {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if !self.2.is_empty() {
            identity::check(&mut self.0, frame, &self.2);
            CHECKED.store(self.2.len(), SeqCst);
            self.2.clear();
        }
        let state = frame.wgpu_render_state().unwrap();
        handles(state).wait(None).unwrap();
        if self.0.completed() == 0 && OCCLUDED.load(SeqCst) && self.1 >= 3 {
            offscreen(&mut self.0, frame);
        }
        if self.0.completed() > 0 {
            COMPLETED.store(true, SeqCst);
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
        } else {
            self.0.ui(ui, frame);
            self.1 += 1;
            assert!(self.1 < 60, "no egui completion");
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(50));
        }
    }
}

fn metal_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    })
}

// Only the context and frame are fixtures. Use the real renderer, the
// production Studio callback and three native devices, even without a GUI.
fn headless() -> eframe::Result {
    let state = pollster::block_on(egui_wgpu::RenderState::create(
        &Default::default(),
        &metal_instance(),
        None,
        Default::default(),
    ))
    .unwrap();
    let cases = identity::cases(&state, "all");
    assert_eq!(cases.len(), 4);
    let mut cc = eframe::CreationContext::_new_kittest(egui::Context::default());
    cc.wgpu_render_state = Some(state.clone());
    let mut frame = eframe::Frame::_new_kittest();
    frame.wgpu_render_state = Some(state);
    let mut studio = Studio::new(&cc).unwrap();
    identity::check(&mut studio, &mut frame, &cases);
    offscreen(&mut studio, &mut frame);
    assert_eq!(REQUESTS.load(SeqCst), 3);
    eprintln!("PASS headless Metal 4 replacement cases");
    Ok(())
}

fn main() -> eframe::Result {
    let Ok(mode) = std::env::var("PENSIEVE_METAL") else {
        if cfg!(target_os = "macos") {
            log::set_logger(&Trace(false)).unwrap();
            log::set_max_level(log::LevelFilter::Trace);
            return headless();
        }
        eprintln!("SKIP Metal regression outside macOS");
        return Ok(());
    };
    let (expected_cases, requests) = match mode.as_str() {
        "positive" => (0, 1),
        "device" | "queue" | "foreign-device" | "foreign-queue" => (1, 2),
        "all" => (4, 3),
        _ => panic!("unknown Metal mode {mode}"),
    };
    log::set_logger(&Trace(true)).unwrap();
    log::set_max_level(log::LevelFilter::Trace);
    let mut options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([320., 240.]),
        ..Default::default()
    };
    let original = options.wgpu_options.on_surface_status.clone();
    options.wgpu_options.on_surface_status = std::sync::Arc::new(move |status| {
        eprintln!("surface={status:?}");
        OCCLUDED.store(
            matches!(status, wgpu::CurrentSurfaceTexture::Occluded),
            SeqCst,
        );
        original(status)
    });
    let mut owner = None;
    eframe::run_native(
        "Pensieve Metal",
        options,
        Box::new(|cc| {
            let state = cc.wgpu_render_state.as_ref().unwrap();
            assert_eq!(state.adapter.get_info().backend, wgpu::Backend::Metal);
            owner = Some(handles(state));
            let cases = identity::cases(state, &mode);
            let studio = Studio::new(cc)?;
            assert_eq!(
                Gpu::register(handles(state)).err(),
                Some(Rejection::AlreadyRegistered)
            );
            handles(state).verify(&handles(state)).unwrap();
            eprintln!("duplicate=AlreadyRegistered owner_clone=ok");
            Ok(Box::new(Probe(studio, 0, cases)))
        }),
    )?;
    assert!(COMPLETED.load(SeqCst));
    assert_eq!(CHECKED.load(SeqCst), expected_cases);
    assert_eq!(REQUESTS.load(SeqCst), requests);
    let trace = SUBMISSIONS.lock().unwrap();
    assert!(
        matches!(trace.submitted.as_slice(),
            [(Work::Compute, c), (Work::Render, r), (Work::Ui, u), ..] if c < r && r < u
        ),
        "missing or unordered GPU work: {:?}",
        trace.submitted
    );
    let owner = owner.unwrap();
    for (work, index) in &trace.submitted {
        owner.record(&format!("validated stage={work:?} submit={index}"));
    }
    eprintln!(
        "PASS {mode} requests={} work={:?}",
        REQUESTS.load(SeqCst),
        trace.submitted
    );
    Ok(())
}
