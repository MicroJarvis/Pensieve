//! Opt-in, debug only. Read back the separate egui destination, never a slot.
use super::{Studio, Trace, app, setup};
use eframe::{App, egui, egui_wgpu, wgpu::*};
use pensieve_core::AssetId;
use pensieve_gpu::Handles;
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

// Isotropic splats. Deliberately unsorted, overlapping, asymmetric in X/Y.
// With two sigma padding the known bounds are centered at zero, radius 1.
const ROWS: [[f32; 7]; 5] = [
    [-0.75, -0.35, 0.0, 1., -1., -1., 1.],
    [0.1, 0., -0.25, -1., 1., 0., 1.5],
    [0.75, 0.35, 0., -1., -1., 1., 0.25],
    [0., 0., 0.25, 1., 0., 1., 0.8],
    [0.4, -0.35, 0.1, 0.75, 1., -1., 0.],
];
fn fixture() -> Arc<File> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/viewport");
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join(format!("synthetic-{}.ply", std::process::id()));
    let mut header = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\n",
        ROWS.len()
    );
    for field in
        "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 opacity f_dc_0 f_dc_1 f_dc_2"
            .split_whitespace()
    {
        header.push_str(&format!("property float {field}\n"));
    }
    let mut bytes = (header + "end_header\n").into_bytes();
    let s = 0.125f32.ln();
    for [x, y, z, r, g, b, o] in ROWS {
        for v in [x, y, z, 1., 0., 0., 0., s, s, s, o, r, g, b] {
            bytes.extend(v.to_le_bytes());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    Arc::new(File(path))
}

// Independent f64 pinhole Jacobian, closed-form covariance and SH0. No
// production scene/camera, Brush projection or loaded model as reference.
fn reference(w: usize, h: usize, x: usize, y: usize, visible: bool, reverse: bool) -> [u8; 4] {
    let mut rgb = [0.; 3];
    if visible {
        let f = w.min(h) as f64;
        // At 180 degrees around Y both the X coordinate and depth reverse.
        let order = if reverse {
            [1, 0, 2, 4, 3]
        } else {
            [3, 4, 0, 2, 1]
        };
        for i in order {
            let [px, py, z, r, g, b, o] = ROWS[i].map(f64::from);
            let (px, z) = if reverse { (-px, -z) } else { (px, z) };
            let z = z + 4.;
            let u = px / z;
            let v = py / z;
            let dx = x as f64 + 0.5 - w as f64 / 2. - f * u;
            let dy = y as f64 + 0.5 - h as f64 / 2. - f * v;
            let var = (f * 0.125 / z).powi(2);
            let xx = var * (1. + u * u) + 0.3;
            let yy = var * (1. + v * v) + 0.3;
            let xy = var * u * v;
            let power =
                (yy * dx * dx + xx * dy * dy - 2. * xy * dx * dy) / (2. * (xx * yy - xy * xy));
            let a = ((-power).exp() / (1. + (-o).exp())).min(0.999);
            if a >= 1. / 255. {
                for (dst, sh) in rgb.iter_mut().zip([r, g, b]) {
                    *dst = ((0.5 + sh / (4. * std::f64::consts::PI).sqrt()) * a * 255.
                        + *dst * (1. - a))
                        .round();
                }
            }
        }
    }
    [rgb[0] as u8, rgb[1] as u8, rgb[2] as u8, 255]
}

// Keep the full import toolbar on one line in the compact test windows.
// The navigation oracle expects 96 points of controls above the image.
fn compact(style: &mut egui::Style) {
    style
        .text_styles
        .get_mut(&egui::TextStyle::Body)
        .unwrap()
        .size = 9.5;
    style.spacing.item_spacing = egui::vec2(4., 4.);
}

fn sample_bounds(rect: egui::Rect, ppp: f32, extent: [u32; 2]) -> [usize; 4] {
    assert!(ppp.is_finite() && ppp > 0. && rect.is_finite());
    let [left, top, right, bottom] =
        [rect.left(), rect.top(), rect.right(), rect.bottom()].map(|v| (v * ppp).round());
    assert!(
        rect.left() >= 0.
            && rect.top() >= 0.
            && left < right
            && top < bottom
            && right - left == (rect.width() * ppp).round()
            && bottom - top == (rect.height() * ppp).round()
            && right <= extent[0] as f32
            && bottom <= extent[1] as f32,
        "invalid sample rect={rect:?} ppp={ppp} pixels=({left},{top})..({right},{bottom}) attachment={extent:?}"
    );
    [left, top, right - left, bottom - top].map(|v| v as usize)
}

fn read(
    h: &Handles,
    target: &Texture,
    rect: egui::Rect,
    ppp: f32,
    visible: bool,
    axes: bool,
    reverse: bool,
) -> Vec<[u8; 4]> {
    let extent = [target.width(), target.height()];
    let [left, top, w, height] = sample_bounds(rect, ppp, extent);
    let pitch = (target.width() * 4).next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
    eprintln!(
        "read attachment={extent:?} ppp={ppp} origin=({left},{top}) size={w}x{height} pitch={pitch}"
    );
    let buffer = h.device().create_buffer(&BufferDescriptor {
        label: Some("diagnostic UI only"),
        size: u64::from(pitch) * u64::from(target.height()),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = h.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &buffer,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(pitch),
                rows_per_image: Some(target.height()),
            },
        },
        target.size(),
    );
    let index = h.queue().submit([encoder.finish()]);
    buffer.map_async(MapMode::Read, .., |r| r.unwrap());
    h.wait(Some(index)).unwrap();
    let data = buffer.get_mapped_range(..).unwrap();
    let mut worst = [0u8; 4];
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..w {
            let offset = (y + top) * pitch as usize + 4 * (x + left);
            let mut actual: [u8; 4] = data[offset..offset + 4].try_into().unwrap();
            if target.format() == TextureFormat::Bgra8Unorm {
                actual.swap(0, 2);
            }
            if !axes {
                let expected = reference(w, height, x, y, visible, reverse);
                for i in 0..4 {
                    worst[i] = worst[i].max(actual[i].abs_diff(expected[i]));
                }
            }
            pixels.push(actual);
        }
    }
    if !axes {
        eprintln!(
            "compare size={w}x{height} pixels={} visible={visible} axes={axes} max_abs={worst:?} tolerance=2",
            pixels.len()
        );
        assert!(worst.iter().all(|&v| v <= 2));
        assert_eq!(pixels.iter().any(|p| p[..3] != [0; 3]), visible);
    }
    pixels
}

fn snapshot(studio: &Studio) -> String {
    let h = studio.assets.get(AssetId(1)).unwrap();
    let asset = h.points();
    let model = asset.parameters();
    let bits: Vec<_> = model
        .transforms()
        .iter()
        .chain(model.sh())
        .chain(model.opacity_logits())
        .map(|v| v.to_bits())
        .collect();
    let ids: Vec<_> = (0..model.len())
        .map(|i| {
            let p = asset.point_at(asset.version(), i).unwrap();
            assert_eq!(asset.index_of(p), Ok(i));
            p.id.0
        })
        .collect();
    assert_eq!(ids, [1, 2, 3, 4, 5]);
    pensieve_brush::BrushViewer::check_parameters(studio.viewer.gpu(), AssetId(1)).unwrap();
    let status = studio.viewer.gpu().asset_status(AssetId(1)).unwrap();
    assert_eq!(
        (status.bytes, status.references, status.retiring),
        (280, 1, false)
    );
    assert!(studio.assets.get(AssetId(2)).is_none());
    format!(
        "host={:p} {:?} {:?} ids={ids:?} last={} bits={bits:?}",
        Arc::as_ptr(&h),
        asset.version(),
        asset.masks(),
        asset.last_issued()
    )
}

fn press(input: &mut egui::RawInput, key: egui::Key) {
    for pressed in [true, false] {
        input.events.push(egui::Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: Default::default(),
        });
    }
}

struct Screen {
    ctx: egui::Context,
    ppp: f32,
    size: [u32; 2],
}

impl Screen {
    fn input(&self) -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(self.size[0] as f32, self.size[1] as f32) / self.ppp,
            )),
            ..Default::default()
        }
    }
    fn paint(
        &self,
        mut output: egui::FullOutput,
        frame: &eframe::Frame,
        h: &Handles,
        relay: bool,
        repeat: bool,
    ) -> Texture {
        let device = h.device();
        let queue = h.queue();
        let state = frame.wgpu_render_state().unwrap();
        let desc = TextureDescriptor {
            label: Some("independent UI"),
            size: Extent3d {
                width: self.size[0],
                height: self.size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: state.target_format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        let texture = device.create_texture(&desc);
        let view = texture.create_view(&Default::default());
        eprintln!("screen view={view:?}");
        let jobs = self.ctx.tessellate(output.shapes, output.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: self.size,
            pixels_per_point: output.pixels_per_point,
        };
        let mut renderer = state.renderer.write();
        for (id, deltas) in output.textures_delta.set.drain() {
            for delta in deltas {
                renderer.update_texture(device, queue, id, &delta);
            }
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        if repeat {
            let mut discarded = device.create_command_encoder(&Default::default());
            assert!(
                renderer
                    .update_buffers(device, queue, &mut discarded, &jobs, &screen)
                    .is_empty()
            );
        }
        let mut commands = renderer.update_buffers(device, queue, &mut encoder, &jobs, &screen);
        let mut pass = encoder
            .begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            })
            .forget_lifetime();
        renderer.render(&mut pass, &jobs, &screen);
        drop(pass);
        drop(renderer);
        if relay {
            let relay = device.create_texture(&TextureDescriptor {
                usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
                ..desc
            });
            encoder.copy_texture_to_texture(
                texture.as_image_copy(),
                relay.as_image_copy(),
                texture.size(),
            );
        }
        commands.push(encoder.finish());
        let index = queue.submit(commands);
        h.wait(Some(index)).unwrap();
        for id in output.textures_delta.free.drain() {
            state.renderer.write().free_texture(&id);
        }
        texture
    }
}

#[path = "navigation.rs"]
mod navigation;

#[path = "scene.rs"]
mod scene;

fn offscreen(mode: &str) -> eframe::Result {
    let capture = !matches!(mode, "viewport" | "navigation" | "reference");
    log::set_logger(if capture { &Trace(true) } else { &Trace(false) }).unwrap();
    log::set_max_level(log::LevelFilter::Trace);
    let (h, _) = setup("positive");
    eprintln!("adapter={:?}", h.adapter().get_info());
    let config = egui_wgpu::WgpuConfiguration {
        wgpu_setup: app::setup(&h),
        ..Default::default()
    };
    let state = pollster::block_on(egui_wgpu::RenderState::create(
        &config,
        h.instance(),
        None,
        egui_wgpu::RendererOptions {
            dithering: false,
            ..Default::default()
        },
    ))
    .unwrap();
    let studio = Studio::new(h.clone(), state.renderer.clone()).unwrap();
    assert!(pensieve_brush::BrushViewer::attach(studio.viewer.gpu()).is_err());
    let host = studio.assets.cpu_ledger().clone();
    let gpu = studio.viewer.gpu().ledger().clone();
    let mut native = app::Native::new(h.clone(), state.renderer.clone(), studio);
    let mut frame = eframe::Frame::_new_kittest();
    frame.wgpu_render_state = Some(state);
    let mut screen = Screen {
        ctx: Default::default(),
        ppp: 1.,
        size: [420, 320],
    };
    screen.ctx.global_style_mut(compact);
    let file = fixture();
    let file = if mode == "reference" {
        let run = std::env::var("PENSIEVE_REFERENCE_RUN").unwrap();
        assert!(run.len() == 32 && run.bytes().all(|b| b.is_ascii_hexdigit()));
        let path = Path::new("target/117")
            .join(format!("headless-{run}"))
            .join("studio.ply");
        std::fs::copy(&file.0, &path).unwrap();
        println!(r#"["start","{run}",{}]"#, std::process::id());
        Arc::new(File(path))
    } else {
        file
    };
    if mode == "scene" {
        scene::replay(&mut native, &mut frame, &h, &file.0);
        return Ok(());
    }
    // The only drop is on pass zero. Lose its painter, repeat prepare of
    // the retry, then verify one delivery on the first bound pass.
    let mut saved = egui::TexturesDelta::default();
    for pass in 0..3 {
        let mut input = screen.input();
        if pass == 0 {
            input
                .dropped_files
                .extend([file.clone() as egui::DroppedFileHandle, file.clone()]);
        }
        native.raw_input_hook(&screen.ctx, &mut input);
        let mut out = screen.ctx.run_ui(input, |ui| native.ui(ui, &mut frame));
        if pass == 0 {
            saved = out.textures_delta;
            continue;
        }
        if pass == 1 {
            saved.append(out.textures_delta);
            out.textures_delta = std::mem::take(&mut saved);
        }
        if pass == 2 {
            // Keep the background loader and LLDB input markers separate
            // from the next UI encoding. Only the test waits for publication.
            let start = Instant::now();
            while native
                .app
                .load
                .as_ref()
                .unwrap()
                .progress()
                .result
                .is_none()
            {
                assert!(start.elapsed() < Duration::from_secs(20));
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        screen.paint(out, &frame, &h, false, pass == 1);
        assert_eq!(native.app.load.is_some(), pass == 2);
    }
    eprintln!("PASS startup early lost-paint replay duplicate prepare drops=1");
    let mut baseline = None;
    let mut original = Vec::new();
    for (step, key) in [
        None,
        Some(egui::Key::V),
        Some(egui::Key::V),
        None,
        Some(egui::Key::G),
        Some(egui::Key::G),
    ]
    .into_iter()
    .enumerate()
    {
        if step == 3 {
            screen.size = [537, 391];
        }
        eprintln!("step begin {step}");
        let mut input = screen.input();
        if let Some(key) = key {
            press(&mut input, key);
        }
        for retry in 0..3 {
            native.raw_input_hook(&screen.ctx, &mut input);
            let output = screen.ctx.run_ui(input, |ui| native.ui(ui, &mut frame));
            let texture = screen.paint(
                output,
                &frame,
                &h,
                mode == "relay" && step == 3 && retry == 1,
                false,
            );
            input = screen.input();
            if let Some((rect, id, generation, slot)) = native.app.sampled {
                assert_eq!(
                    (id, generation, slot),
                    [
                        (1, 1, 0),
                        (2, 1, 1),
                        (3, 1, 0),
                        (4, 2, 0),
                        (4, 2, 0),
                        (4, 2, 0)
                    ][step]
                );
                assert_eq!(native.app.viewer.visible(), Some(step != 1));
                assert_eq!(
                    native
                        .app
                        .load
                        .as_ref()
                        .unwrap()
                        .progress()
                        .result
                        .unwrap()
                        .unwrap()
                        .asset,
                    AssetId(1)
                );
                eprintln!(
                    "step end {step} frame={id} generation={generation} slot={slot} rect={rect:?}"
                );
                if !capture {
                    eprintln!("diagnostic begin");
                    let pixels = read(&h, &texture, rect, screen.ppp, step != 1, step == 4, false);
                    let now = snapshot(&native.app);
                    eprintln!("diagnostic {now}");
                    assert_eq!(&now, baseline.get_or_insert(now.clone()));
                    match step {
                        0 | 3 => original = pixels,
                        2 | 5 => assert_eq!(pixels, original),
                        4 => {
                            let changed =
                                pixels.iter().zip(&original).filter(|(a, b)| a != b).count();
                            eprintln!(
                                "axes changed={changed} host+GPU bits and stable IDs unchanged"
                            );
                            assert!(changed > 100 && changed < 1000);
                        }
                        _ => {}
                    }
                    eprintln!("diagnostic end");
                }
                break;
            }
            assert!(retry < 2, "missing Studio sample");
        }
    }
    if matches!(mode, "navigation" | "reference") {
        // Input goes through the real Studio path. Sample the preceding frame
        // during production and the new image after its completion callback.
        let rect = native.app.sampled.unwrap().0;
        let start = rect.min + egui::vec2(50., 100.);
        let end = start + egui::vec2(rect.height(), 0.);
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            pressed,
            button: egui::PointerButton::Primary,
            modifiers: Default::default(),
        };
        for (step, id, reverse) in [(0, 4, false), (1, 5, true), (2, 5, true), (3, 6, false)] {
            let mut input = screen.input();
            match step {
                0 => input.events.extend([
                    button(start, true),
                    egui::Event::PointerMoved(end),
                    button(end, false),
                ]),
                2 => press(&mut input, egui::Key::Home),
                _ => {}
            }
            native.raw_input_hook(&screen.ctx, &mut input);
            let output = screen.ctx.run_ui(input, |ui| native.ui(ui, &mut frame));
            let texture = screen.paint(output, &frame, &h, false, false);
            let (_, frame_id, generation, slot) = native.app.sampled.expect("continuous sampling");
            assert_eq!((frame_id, generation, slot), (id, 2, (id % 2) as usize));
            let pixels = read(&h, &texture, rect, screen.ppp, true, false, reverse);
            if mode == "reference" && matches!(step, 1 | 3) {
                // Read the actual composed viewport after Studio handles drag/Home.
                let request = native.app.sampled_request.clone().unwrap();
                let mut expected = pensieve_viewport::Navigation::default();
                let yaw = if reverse { 180 } else { 0 };
                expected.orbit(f64::from(yaw).to_radians(), 0.);
                assert_eq!(request.navigation(), expected);
                let [w, height] = request.size();
                assert_eq!(pixels.len(), (w * height) as usize);
                let asset = native.app.viewer.selected_asset().unwrap();
                assert_eq!(Some(asset.version.asset), request.asset());
                std::fs::write(
                    file.0.with_extension(format!("{yaw}.rgba")),
                    pixels.as_flattened(),
                )
                .unwrap();
                println!(r#"["frame",{id},{yaw},{w},{height},{}]"#, asset.points);
            }
            let changed = pixels.iter().zip(&original).filter(|(a, b)| a != b).count();
            eprintln!("navigation frame={id} reverse={reverse} changed={changed}");
            assert!(if reverse {
                changed > 1000
            } else {
                changed == 0
            });
            assert_eq!(&snapshot(&native.app), baseline.as_ref().unwrap());
        }
        if mode == "navigation" {
            for scale in [1, 2] {
                navigation::replay(&mut native, &mut frame, &h, &mut screen, scale);
            }
        }
    }
    drop(native);
    h.wait(None).unwrap();
    if mode == "reference" {
        println!(
            r#"["finish","{}"]"#,
            std::env::var("PENSIEVE_REFERENCE_RUN").unwrap()
        );
    }
    drained(host, gpu);
    eprintln!("PASS viewport {mode}");
    Ok(())
}

fn drained(host: pensieve_gpu::AllocationLedger, gpu: pensieve_gpu::AllocationLedger) {
    let (host, gpu) = (host.snapshot(), gpu.snapshot());
    eprintln!("viewport drained host={host:?} gpu={gpu:?}");
    assert!(host.peak_active > 0 && gpu.peak_active > 0);
    assert_eq!(
        (host.active, host.reserved, gpu.active, gpu.reserved),
        (0, 0, 0, 0)
    );
}

struct Window {
    studio: Studio,
    screen: Screen,
    file: Option<Arc<File>>,
    start: Instant,
    key: Option<egui::Key>,
    stage: Arc<std::sync::atomic::AtomicUsize>,
    first: Option<Vec<[u8; 4]>>,
}
impl App for Window {
    fn raw_input_hook(&mut self, _: &egui::Context, input: &mut egui::RawInput) {
        if let Some(file) = self.file.take() {
            input.dropped_files.push(file);
        }
        if let Some(key) = self.key.take() {
            press(input, key);
        }
    }
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        use std::sync::atomic::Ordering::SeqCst;
        assert!(
            self.start.elapsed() < Duration::from_secs(30),
            "window timeout"
        );
        compact(ui.style_mut());
        self.studio.ui(ui, frame);
        ui.ctx().request_repaint_after(Duration::from_millis(30));
        let step = self.stage.load(SeqCst);
        let Some(sample) = self.studio.sampled else {
            return;
        };
        let size = ui.input(|i| i.content_rect().size());
        if step >= 4 || (step == 3 && (size.x - 537.).abs() > 1.) {
            return;
        }
        assert_eq!(self.studio.viewer.visible(), Some(step != 1));
        // Occluded Metal windows can lack a drawable. Exercise the real Studio
        // paint again on a separate attachment with the same physical extent.
        let ppp = ui.ctx().pixels_per_point();
        self.screen.ctx = ui.ctx().clone();
        self.screen.size = [size.x, size.y].map(|x| (x * ppp).round() as u32);
        // Capture the very mesh and completion callback scheduled by winit,
        // without consuming the window's font atlas or drawing its chrome.
        let shapes = ui.ctx().graphics(|g| {
            g.get(ui.layer_id())
                .unwrap()
                .all_entries()
                .filter(|entry| match &entry.shape {
                    egui::Shape::Mesh(mesh) => matches!(mesh.texture_id, egui::TextureId::User(_)),
                    egui::Shape::Callback(_) => true,
                    _ => false,
                })
                .cloned()
                .collect::<Vec<_>>()
        });
        assert_eq!(shapes.len(), 2);
        let output = egui::FullOutput {
            shapes,
            pixels_per_point: ppp,
            ..Default::default()
        };
        let h = &self.studio.owner;
        let completed = self.studio.completed();
        let target = self.screen.paint(output, frame, h, false, false);
        let after = self.studio.completed();
        assert!(after > completed);
        eprintln!("independent attachment GPU callbacks={completed}->{after}");
        eprintln!("window step={step} points={size:?} ppp={ppp} sample={sample:?}");
        let pixels = read(h, &target, sample.0, ppp, step != 1, false, false);
        match step {
            0 => {
                self.first = Some(pixels);
                self.key = Some(egui::Key::V);
            }
            1 => self.key = Some(egui::Key::V),
            2 => {
                assert_eq!(&pixels, self.first.as_ref().unwrap());
                ui.ctx()
                    .send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(537., 391.)));
            }
            _ => {
                assert_ne!(pixels.len(), self.first.as_ref().unwrap().len());
                assert!(sample.2 > 1);
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
        self.stage.fetch_add(1, SeqCst);
    }
}

pub fn run(mode: &str) -> eframe::Result {
    if mode != "window" {
        return offscreen(mode);
    }
    use std::sync::atomic::Ordering::SeqCst;
    let (owner, _) = setup("positive");
    let mut options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([420., 320.]),
        ..Default::default()
    };
    let original = options.wgpu_options.on_surface_status.clone();
    options.wgpu_options.on_surface_status = Arc::new(move |s| {
        eprintln!("window surface={s:?}");
        if matches!(s, CurrentSurfaceTexture::Occluded) {
            super::OCCLUDED.store(true, SeqCst);
        }
        original(s)
    });
    let done = Arc::new(std::sync::atomic::AtomicUsize::default());
    let mut ledgers = None;
    app::launch(options, owner.clone(), |studio| {
        ledgers = Some((
            studio.assets.cpu_ledger().clone(),
            studio.viewer.gpu().ledger().clone(),
        ));
        Window {
            studio,
            screen: Screen {
                ctx: Default::default(),
                ppp: 1.,
                size: [420, 320],
            },
            file: Some(fixture()),
            start: Instant::now(),
            key: None,
            stage: done.clone(),
            first: None,
        }
    })?;
    owner.wait(None).unwrap();
    let (host, gpu) = ledgers.unwrap();
    drained(host, gpu);
    assert_eq!(done.load(SeqCst), 4);
    eprintln!(
        "PASS window occluded={} independent egui attachment",
        super::OCCLUDED.load(SeqCst)
    );
    Ok(())
}
