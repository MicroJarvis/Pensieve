//! Automatic offscreen Metal regression on macOS. Explicit modes use the Studio event loop.
#[path = "../src/app.rs"]
mod app;
#[path = "metal/assets.rs"]
mod assets;
#[path = "metal/handoff.rs"]
mod handoff;
#[path = "metal/identity.rs"]
mod identity;
#[path = "metal/loading.rs"]
mod loading;
#[path = "metal/training.rs"]
mod training;
#[cfg(debug_assertions)]
#[path = "metal/viewport.rs"]
mod viewport;
use app::Studio;
use eframe::{App, egui, egui_wgpu, wgpu};
use pensieve_gpu::{Gpu, Handles, Rejection, Source, VIEWPORT_FORMAT, VIEWPORT_USAGE};
thread_local! { static INDEX: std::cell::Cell<usize> = const {std::cell::Cell::new(usize::MAX)}; }
use std::sync::{
    Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
};

struct Trace(bool);
static NATIVE_DRAWS: AtomicUsize = AtomicUsize::new(0);
static DISPLAY_TARGETS: AtomicUsize = AtomicUsize::new(0);
static TEXTURE_COPIES: AtomicUsize = AtomicUsize::new(0);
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
            NATIVE_DRAWS.fetch_add(1, SeqCst);
            self.pending = Some(Work::Ui);
        } else if let Some(index) = msg.strip_prefix("Queue::submit returned submit index ") {
            self.preview_bound = false;
            if let Some(work) = self.pending.take() {
                self.submitted.push((work, index.parse().unwrap()));
            }
        }
    }
}

// Keep the existing trace stream and export/relay controls unchanged.
struct DisplayTrace;

impl log::Log for DisplayTrace {
    fn enabled(&self, meta: &log::Metadata<'_>) -> bool {
        Trace(false).enabled(meta)
    }

    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        Trace(false).log(record);
        let msg = record.args().to_string();
        if msg.starts_with("Device::create_texture(") && msg.contains("\"Pensieve RGBA8\"") {
            // Inspect the actual allocation, not just the narrower sampling view.
            assert!(
                msg.contains(
                    "format: Rgba8Unorm, usage: TextureUsages(TEXTURE_BINDING | RENDER_ATTACHMENT)"
                ),
                "{msg}"
            );
            DISPLAY_TARGETS.fetch_add(1, SeqCst);
            eprintln!("display allocation={msg}");
        }
        if msg.starts_with("CommandEncoder::copy_") && msg.contains("texture") {
            TEXTURE_COPIES.fetch_add(1, SeqCst);
            eprintln!("texture transfer={msg}");
        }
    }

    fn flush(&self) {}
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
        if let Some(index) = msg.strip_prefix("Device::maintain: waiting for submission index ") {
            INDEX.set(index.parse().unwrap());
        }
        if msg == "Queue::submit" {
            SUBMITS.fetch_add(1, SeqCst);
        }
        if self.0 {
            std::io::Write::write_all(
                &mut std::io::stderr(),
                format!("wgpu_event={msg}\n").as_bytes(),
            )
            .unwrap();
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
    let output = ctx.run_ui(input, |ui| studio.ui(ui, frame));
    paint(studio, frame, &ctx, output);
    assert!(studio.completed() > 0);
}

fn paint(
    studio: &Studio,
    frame: &eframe::Frame,
    ctx: &egui::Context,
    mut output: egui::FullOutput,
) -> wgpu::Texture {
    let (target, commands) = encode(studio, frame, ctx, &mut output);
    let index = studio.owner.queue().submit(commands);
    eprintln!("ui offscreen submit={index:?} present=false");
    studio.owner.wait(Some(index)).unwrap();
    for id in output.textures_delta.free.drain() {
        frame
            .wgpu_render_state()
            .unwrap()
            .renderer
            .write()
            .free_texture(&id);
    }
    target
}

fn encode(
    studio: &Studio,
    frame: &eframe::Frame,
    ctx: &egui::Context,
    output: &mut egui::FullOutput,
) -> (wgpu::Texture, Vec<wgpu::CommandBuffer>) {
    let jobs = ctx.tessellate(std::mem::take(&mut output.shapes), output.pixels_per_point);
    let state = frame.wgpu_render_state().unwrap();
    let device = studio.owner.device();
    let queue = studio.owner.queue();
    let size = ctx.input(|i| i.viewport_rect().size()) * output.pixels_per_point;
    let screen = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [size.x as u32, size.y as u32],
        pixels_per_point: output.pixels_per_point,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen UI"),
        size: wgpu::Extent3d {
            width: screen.size_in_pixels[0],
            height: screen.size_in_pixels[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: state.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut renderer = state.renderer.write();
    for (id, deltas) in output.textures_delta.set.drain() {
        for delta in deltas {
            renderer.update_texture(device, queue, id, &delta);
        }
    }
    let mut commands = renderer.update_buffers(device, queue, &mut encoder, &jobs, &screen);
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
    drop(renderer);
    (texture, commands)
}

struct Probe(Studio, usize, Vec<identity::Case>);
impl eframe::App for Probe {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if !self.2.is_empty() {
            identity::check(&mut self.0, frame, &self.2);
            CHECKED.store(self.2.len(), SeqCst);
            self.2.clear();
        }
        self.0.owner.wait(None).unwrap();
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

fn setup(mode: &str) -> (Handles, Vec<identity::Case>) {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let owner = pollster::block_on(source.open()).unwrap();
    owner.record("trusted request");
    let cases = identity::cases(&source, &owner, mode);
    (owner, cases)
}

fn verify_zero_ledgers(owner: &Handles, mode: &str) {
    owner.wait(None).unwrap();
    let host = Gpu::global_cpu_ledger().unwrap().snapshot();
    let gpu = Gpu::global_ledger().unwrap().snapshot();
    eprintln!("PASS {mode} four-ledger host={host:?} gpu={gpu:?}");
    assert_eq!(
        (host.active, host.reserved, gpu.active, gpu.reserved),
        (0, 0, 0, 0),
        "{mode} Host/GPU four-ledger did not drain"
    );
}

fn draw(
    studio: &mut Studio,
    frame: &mut eframe::Frame,
    width: f32,
) -> (egui::Context, egui::FullOutput) {
    let ctx = egui::Context::default();
    let mut input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(width, 940.),
        )),
        ..Default::default()
    };
    studio.raw_input_hook(&ctx, &mut input);
    let output = ctx.run_ui(input, |ui| studio.ui(ui, frame));
    (ctx, output)
}

fn native_mesh(
    ctx: &egui::Context,
    output: &egui::FullOutput,
    frame: &eframe::Frame,
) -> (egui::TextureId, egui::Rect) {
    let jobs = ctx.tessellate(output.shapes.clone(), output.pixels_per_point);
    let rect = jobs
        .iter()
        .find_map(|job| match &job.primitive {
            egui::epaint::Primitive::Callback(c) if c.callback.is::<egui_wgpu::Callback>() => {
                Some(c.rect)
            }
            _ => None,
        })
        .expect("Studio callback");
    let mut images = jobs.iter().filter_map(|s| match &s.primitive {
        egui::epaint::Primitive::Mesh(m) if matches!(m.texture_id, egui::TextureId::User(_)) => {
            assert!(
                s.clip_rect.contains_rect(rect)
                    && rect.is_positive()
                    && m.calc_bounds().contains_rect(rect),
                "clip={:?} mesh={:?} rect={rect:?}",
                s.clip_rect,
                m.calc_bounds()
            );
            Some((m.texture_id, rect))
        }
        _ => None,
    });
    let (image, rect) = images.next().expect("visible native image");
    assert!(images.next().is_none());
    let renderer = frame.wgpu_render_state().unwrap().renderer.read();
    let binding = renderer.texture(&image).expect("registered image");
    assert!(binding.texture.is_none(), "unexpected egui upload");
    eprintln!(
        "display image={image:?} rect={rect:?} bind={:?}",
        binding.bind_group
    );
    (image, rect)
}

// Check two pixels from the *composited diagnostic target*. The native
// display slots must never have COPY_SRC. The startup chart has red and
// green swatches in columns 1 and 2 of its first (opaque) row.
fn startup(studio: &mut Studio, frame: &mut eframe::Frame) -> egui::TextureId {
    let before = studio.completed();
    let (ctx, output) = draw(studio, frame, 1200.);
    assert!(studio.viewer.project().is_none() && studio.viewer.versions().is_empty());
    assert!(studio.viewer.preview().is_none() && studio.load.is_none());
    assert!(
        studio.sampled.is_none()
            && studio.sampled_request.is_none()
            && studio.sampled_training.is_none()
    );
    assert!(output.shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Text(t)
        if t.galley.text().contains("Drop a 3DGS PLY") && s.clip_rect.contains_rect(t.visual_bounding_rect()))));
    let (image, rect) = native_mesh(&ctx, &output, frame);
    assert_eq!(rect.size(), egui::vec2(60., 100.));
    assert_eq!(output.pixels_per_point, 1.);
    let draws = NATIVE_DRAWS.load(SeqCst);
    let target = paint(studio, frame, &ctx, output);
    assert_eq!(NATIVE_DRAWS.load(SeqCst), draws + 1);
    assert_eq!(studio.completed(), before + 1);
    assert_eq!(TEXTURE_COPIES.load(SeqCst), 0);
    let h = &studio.owner;
    let buffer = h.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("startup diagnostic"),
        size: 84,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = h.device().create_command_encoder(&Default::default());
    let mut src = target.as_image_copy();
    src.origin.x = rect.left() as u32 + 30;
    src.origin.y = rect.top() as u32 + 5;
    encoder.copy_texture_to_buffer(
        src,
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: Default::default(),
        },
        wgpu::Extent3d {
            width: 21,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let index = h.queue().submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    h.wait(Some(index)).unwrap();
    let bytes = buffer.get_mapped_range(..).unwrap();
    let red = match target.format() {
        wgpu::TextureFormat::Bgra8Unorm => 2,
        wgpu::TextureFormat::Rgba8Unorm => 0,
        other => panic!("unexpected UI format {other:?}"),
    };
    assert!(bytes[red] > 230 && bytes[1] < 25 && bytes[81] > 230 && bytes[80 + red] < 25);
    assert_eq!(TEXTURE_COPIES.load(SeqCst), 1);
    eprintln!(
        "DLG-01 models=0 hint=visible image={image:?} UI={:?} swatches={:?}/{:?} completed={before}->{}",
        target.format(),
        &bytes[..4],
        &bytes[80..],
        studio.completed()
    );
    image
}

// Encode a real Studio sample, then retire its generation before submitting.
// Once jobs and the UI context are gone only the pass completion can keep
// the old ReadFrame, registration and charged pair alive across a full poll.
fn retired_frame(studio: &mut Studio, frame: &mut eframe::Frame) {
    let h = studio.owner.clone();
    h.wait(None).unwrap();
    let before = studio.completed();
    let (ctx, mut output) = draw(studio, frame, 1200.);
    let (rect, id, generation, slot) = studio.sampled.expect("live model");
    let (image, bounds) = native_mesh(&ctx, &output, frame);
    assert_eq!(bounds, rect);
    let draws = NATIVE_DRAWS.load(SeqCst);
    let (target, commands) = encode(studio, frame, &ctx, &mut output);
    assert_eq!(NATIVE_DRAWS.load(SeqCst), draws + 1);
    output.textures_delta.clear();
    drop((ctx, output));
    let targets = DISPLAY_TARGETS.load(SeqCst);
    draw(studio, frame, 1100.).1.textures_delta.clear();
    assert!(studio.sampled.is_none());
    assert_eq!(DISPLAY_TARGETS.load(SeqCst), targets + 2);
    h.wait(None).unwrap();
    let renderer = &frame.wgpu_render_state().unwrap().renderer;
    assert_eq!(studio.completed(), before);
    assert!(renderer.read().texture(&image).is_some());
    let ledger = studio.viewer.gpu().ledger();
    let held = ledger.snapshot().active;
    eprintln!(
        "display held frame={id} generation={generation} slot={slot} image={image:?} active={held} completed={before}"
    );
    let index = h.queue().submit(commands);
    eprintln!("display offscreen submit={index:?} present=false");
    h.wait(Some(index)).unwrap();
    assert_eq!(studio.completed(), before + 1);
    assert!(renderer.read().texture(&image).is_none());
    let released = held - ledger.snapshot().active;
    assert_eq!(released, 2 * 4 * rect.width() as u64 * rect.height() as u64);
    assert_eq!(TEXTURE_COPIES.load(SeqCst), 1);
    eprintln!(
        "display offscreen callback={} native_draws={} unregistered={image:?} released={released} texture_copies=1 diagnostic_only",
        studio.completed(),
        NATIVE_DRAWS.load(SeqCst)
    );
    drop(target);
}

// Only the context and frame are fixtures. Use the real renderer, the
// production Studio callback and three native devices, even without a GUI.
fn headless() -> eframe::Result {
    let (owner, cases) = setup("all");
    let requests = REQUESTS.load(SeqCst);
    assert_eq!(requests, 3);
    let config = egui_wgpu::WgpuConfiguration {
        wgpu_setup: app::setup(&owner),
        ..Default::default()
    };
    assert_eq!(owner.adapter().get_info().backend, wgpu::Backend::Metal);
    assert_eq!(VIEWPORT_FORMAT, wgpu::TextureFormat::Rgba8Unorm);
    assert_eq!(
        VIEWPORT_USAGE,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT
    );
    let egui_wgpu::WgpuSetup::Existing(existing) = &config.wgpu_setup else {
        panic!("Studio did not reuse the registered owner");
    };
    assert_eq!(&existing.instance, owner.instance());
    assert_eq!(&existing.adapter, owner.adapter());
    assert_eq!(&existing.device, owner.device());
    assert_eq!(&existing.queue, owner.queue());
    let state = pollster::block_on(egui_wgpu::RenderState::create(
        &config,
        owner.instance(),
        None,
        Default::default(),
    ))
    .unwrap();

    assert_eq!(cases.len(), 4);
    assert_eq!(state.instance, existing.instance);
    assert_eq!(state.adapter, existing.adapter);
    assert_eq!(state.device, existing.device);
    assert_eq!(state.queue, existing.queue);
    let mut studio = Studio::new(owner.clone(), state.renderer.clone()).unwrap();
    owner.verify(studio.viewer.gpu().handles()).unwrap();
    assert_eq!(
        Gpu::register(owner.clone()).err(),
        Some(Rejection::AlreadyRegistered)
    );
    assert_eq!(REQUESTS.load(SeqCst), requests);
    owner.record("headless Existing verified duplicate=AlreadyRegistered requests=3 candidates=2");
    assert_eq!(DISPLAY_TARGETS.load(SeqCst), 1);
    let host = studio.assets.cpu_ledger().clone();
    let gpu = studio.viewer.gpu().ledger().clone();
    let mut frame = eframe::Frame::_new_kittest();
    frame.wgpu_render_state = Some(state);
    identity::check(&mut studio, &mut frame, &cases);
    identity::stress(&studio.owner, &cases);
    offscreen(&mut studio, &mut frame);
    let image = startup(&mut studio, &mut frame);
    assets::exercise(&mut studio, &mut frame);
    retired_frame(&mut studio, &mut frame);
    drop(studio);
    owner.wait(None).unwrap();
    assert!(
        frame
            .wgpu_render_state()
            .unwrap()
            .renderer
            .read()
            .texture(&image)
            .is_none()
    );
    eprintln!(
        "display budget={:?} limit={}",
        gpu.budget(),
        gpu.budget().bytes()
    );
    let (host, gpu) = (host.snapshot(), gpu.snapshot());
    eprintln!("display drained host={host:?} gpu={gpu:?}");
    assert!(host.peak_active > 0 && gpu.peak_active > 0);
    assert_eq!(
        (host.active, host.reserved, gpu.active, gpu.reserved),
        (0, 0, 0, 0)
    );
    assert_eq!(REQUESTS.load(SeqCst), 3);
    eprintln!("PASS headless Metal 4 replacement cases");
    Ok(())
}

fn main() -> eframe::Result {
    let Ok(mode) = std::env::var("PENSIEVE_METAL") else {
        if cfg!(target_os = "macos") {
            log::set_logger(&DisplayTrace).unwrap();
            log::set_max_level(log::LevelFilter::Trace);
            return headless();
        }
        eprintln!("SKIP Metal regression outside macOS");
        return Ok(());
    };
    #[cfg(debug_assertions)]
    if matches!(
        mode.as_str(),
        "viewport" | "scene" | "reference" | "navigation" | "capture" | "relay" | "window"
    ) {
        return viewport::run(&mode);
    }
    if mode == "handoff" {
        return handoff::run();
    }
    if mode == "pipeline-home" {
        return training::pipeline_home();
    }
    if mode == "pipeline" {
        return training::pipeline();
    }
    if mode == "pipeline-invalid" {
        return training::pipeline_invalid();
    }
    if mode == "pipeline-large-sog" {
        return training::pipeline_large_sog();
    }
    if mode == "training" {
        return training::run();
    }
    if mode == "load" {
        return loading::run();
    }
    let (expected_cases, requests) = match mode.as_str() {
        "positive" => (0, 1),
        "device" | "queue" | "foreign-device" | "foreign-queue" => (1, 2),
        "all" => (4, 3),
        _ => panic!("unknown Metal mode {mode}"),
    };
    log::set_logger(&Trace(true)).unwrap();
    log::set_max_level(log::LevelFilter::Trace);
    let (owner, cases) = setup(&mode);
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

    app::launch(options, owner.clone(), |studio| {
        assert_eq!(
            studio.owner.adapter().get_info().backend,
            wgpu::Backend::Metal
        );
        if mode == "all" {
            identity::stress(&owner, &cases);
        }
        assert_eq!(
            Gpu::register(owner.clone()).err(),
            Some(Rejection::AlreadyRegistered)
        );
        owner.verify(&owner.clone()).unwrap();
        eprintln!("duplicate=AlreadyRegistered owner_clone=ok");
        Probe(studio, 0, cases)
    })?;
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

    for (work, index) in &trace.submitted {
        owner.record(&format!("validated stage={work:?} submit={index}"));
    }
    eprintln!(
        "PASS {mode} requests={} work={:?}",
        REQUESTS.load(SeqCst),
        trace.submitted
    );
    drop(trace);
    verify_zero_ledgers(&owner, &mode);
    Ok(())
}
