//! Metal display harness. Diagnostic copies start after egui has completed.
use crate::compute::{preview::draw, with_scalar};
use eframe::{egui, egui_wgpu};
use glam::{UVec2, uvec2};
use pensieve_gpu::{Gpu, Handles, Source, VIEWPORT_FORMAT};
use pensieve_viewport::NativeImage;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use wgpu::*;

struct Trace;
pub(crate) static REQUESTS: AtomicUsize = AtomicUsize::new(0);
pub(crate) static SUBMIT: AtomicUsize = AtomicUsize::new(0);
pub(crate) static DISPATCHES: AtomicUsize = AtomicUsize::new(0);

impl log::Log for Trace {
    fn enabled(&self, meta: &log::Metadata<'_>) -> bool {
        meta.target().starts_with("wgpu_core")
    }
    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let msg = record.args().to_string();
        if [
            "Device::create_buffer",
            "Device::poll",
            "Buffer::unmap",
            "Adapter::request_device",
            "Device::create_texture",
            "Texture::",
            "TextureView::",
            "Queue::write",
            "Queue::submit returned",
            "CommandEncoder::copy",
            "Device::create_bind_group ",
            "Pass::set_bind_group",
            "RenderPass::draw",
            "ComputePass::dispatch",
            "Buffer::map",
        ]
        .iter()
        .any(|p| msg.starts_with(p))
        {
            // Keep a polling thread and LLDB from splitting one API line.
            std::io::Write::write_all(
                &mut std::io::stderr(),
                format!("wgpu_event={msg}\n").as_bytes(),
            )
            .unwrap();
        }
        if msg == "Adapter::request_device" {
            REQUESTS.fetch_add(1, SeqCst);
        } else if let Some(index) = msg.strip_prefix("Queue::submit returned submit index ") {
            SUBMIT.store(index.parse().unwrap(), SeqCst);
        } else if msg.starts_with("ComputePass::dispatch ") {
            DISPATCHES.fetch_add(1, SeqCst);
        }
    }
    fn flush(&self) {}
}

pub(crate) fn setup() -> (Handles, egui_wgpu::RenderState, Gpu) {
    log::set_logger(&Trace).unwrap();
    log::set_max_level(log::LevelFilter::Trace);
    let source = pollster::block_on(Source::request(Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, Backend::Metal);
    let config = egui_wgpu::WgpuConfiguration {
        wgpu_setup: egui_wgpu::WgpuSetup::Existing(egui_wgpu::WgpuSetupExisting {
            instance: handles.instance().clone(),
            adapter: handles.adapter().clone(),
            device: handles.device().clone(),
            queue: handles.queue().clone(),
        }),
        ..Default::default()
    };
    let ui = pollster::block_on(egui_wgpu::RenderState::create(
        &config,
        handles.instance(),
        None,
        egui_wgpu::RendererOptions {
            dithering: false,
            ..Default::default()
        },
    ))
    .unwrap();
    assert_eq!(&ui.instance, handles.instance());
    assert_eq!(&ui.adapter, handles.adapter());
    assert_eq!(&ui.device, handles.device());
    assert_eq!(&ui.queue, handles.queue());
    assert_eq!(ui.target_format, VIEWPORT_FORMAT);
    handles.record("eframe RenderState Existing");
    eprintln!(
        "existing adapter={:?} device={:?} queue={:?}",
        ui.adapter, ui.device, ui.queue
    );
    let gpu = Gpu::register(handles.clone()).unwrap();
    (handles, ui, gpu)
}

fn target(h: &Handles, size: UVec2, label: &str, usage: TextureUsages) -> Texture {
    h.device().create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: VIEWPORT_FORMAT,
        usage,
        view_formats: &[],
    })
}

fn staging(h: &Handles, size: UVec2, usage: BufferUsages) -> (Buffer, TexelCopyBufferLayout) {
    let pitch = (size.x * 4).next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = h.device().create_buffer(&BufferDescriptor {
        label: Some("diagnostic"),
        size: u64::from(pitch * size.y),
        usage,
        mapped_at_creation: false,
    });
    (
        buffer,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(pitch),
            rows_per_image: Some(size.y),
        },
    )
}

pub(crate) enum Input<'a> {
    Direct(&'a NativeImage),
    Relay(&'a TextureView),
}

pub(crate) struct Screen {
    id: u64,
    size: UVec2,
    scale: u32,
    output: Texture,
    background: [u8; 4],
}

impl Screen {
    pub(crate) fn begin(
        h: &Handles,
        id: u64,
        case: &str,
        size: UVec2,
        scale: u32,
        opaque: bool,
    ) -> Self {
        Self::allocate(h, id, case, size, scale, opaque, 0)
    }

    pub(crate) fn buffered(
        h: &Handles,
        frame: &pensieve_viewport::ReadFrame,
        case: &str,
        size: UVec2,
    ) -> Self {
        Self::allocate(h, frame.id(), case, size, 1, false, frame.slot())
    }

    fn allocate(
        h: &Handles,
        id: u64,
        case: &str,
        size: UVec2,
        scale: u32,
        opaque: bool,
        slot: usize,
    ) -> Self {
        let output = target(
            h,
            size * scale,
            "egui offscreen",
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        );
        eprintln!("offscreen frame={id} target={output:?}");
        let background = if opaque { [31, 97, 211, 255] } else { [0; 4] };
        eprintln!(
            "display begin frame={id} slot={slot} case={case} width={} height={} scale={scale} bg={background:?}",
            size.x, size.y
        );
        Self {
            id,
            size,
            scale,
            output,
            background,
        }
    }

    pub(crate) fn sample(
        &self,
        h: &Handles,
        ui: &egui_wgpu::RenderState,
        image: Input<'_>,
        reference: &[[u8; 4]],
    ) {
        let mut renderer = ui.renderer.write();
        let id = match image {
            Input::Direct(native) => {
                assert_eq!(native.device(), h.device());
                pensieve_ui::register_viewport(&mut renderer, native)
            }
            Input::Relay(view) => {
                // Test-only bypass for deliberately invalid intermediate targets.
                let id = renderer.register_native_texture(h.device(), view, FilterMode::Linear);
                let bind = &renderer.texture(&id).unwrap().bind_group;
                eprintln!("viewport registered image={id:?} bind={bind:?} native={view:?}");
                id
            }
        };
        let commands = self.encode(h, &mut renderer, id);
        let submit = h.queue().submit(commands);
        h.record(&format!(
            "display submit={submit:?} image={id:?} present=false"
        ));
        h.wait(Some(submit)).unwrap();
        renderer.free_texture(&id);
        assert!(renderer.texture(&id).is_none());
        eprintln!("display end frame={} complete unregistered={id:?}", self.id);
        assert_eq!(REQUESTS.load(SeqCst), 1);
        self.verify(h, reference);
    }

    pub(crate) fn encode(
        &self,
        h: &Handles,
        renderer: &mut egui_wgpu::Renderer,
        id: egui::TextureId,
    ) -> Vec<CommandBuffer> {
        let size = self.size * self.scale;
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: size.into(),
            pixels_per_point: 1.,
        };
        let rect =
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(size.x as f32, size.y as f32));
        let mut mesh = egui::Mesh::with_texture(id);
        mesh.add_rect_with_uv(
            rect,
            egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
            egui::Color32::WHITE,
        );
        let jobs = [egui::ClippedPrimitive {
            clip_rect: rect,
            primitive: egui::epaint::Primitive::Mesh(mesh),
        }];
        let mut encoder = h.device().create_command_encoder(&Default::default());
        let mut commands =
            renderer.update_buffers(h.device(), h.queue(), &mut encoder, &jobs, &screen);
        let [r, g, b, a] = self.background.map(|v| f64::from(v) / 255.);
        let view = self.output.create_view(&Default::default());
        let mut pass = encoder
            .begin_render_pass(&RenderPassDescriptor {
                label: Some("egui display"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color { r, g, b, a }),
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            })
            .forget_lifetime();
        renderer.render(&mut pass, &jobs, &screen);
        drop(pass);
        commands.push(encoder.finish());
        commands
    }

    pub(crate) fn verify(&self, h: &Handles, reference: &[[u8; 4]]) {
        let size = self.size * self.scale;
        assert_eq!(reference.len(), (self.size.x * self.size.y) as usize);
        let data = self.pixels(h);
        let pitch = (size.x * 4).next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
        let mut worst = [0; 4];
        for (y, row) in data.chunks_exact(size.x as usize).enumerate() {
            for (x, pixel) in row.iter().enumerate() {
                let expected = self.expected(reference, x, y);
                let error: [u8; 4] = std::array::from_fn(|c| pixel[c].abs_diff(expected[c]));
                worst = std::array::from_fn(|c| worst[c].max(error[c]));
                eprintln!(
                    "pixel frame={} x={x} y={y} expected={expected:?} actual={pixel:?} abs={error:?}",
                    self.id
                );
            }
        }
        eprintln!(
            "diagnostic frame={} row={} pitch={pitch} pixels={} max_abs={worst:?}",
            self.id,
            size.x * 4,
            size.x * size.y
        );
        assert!(worst.into_iter().all(|e| e <= 1));
    }

    fn pixels(&self, h: &Handles) -> Vec<[u8; 4]> {
        let size = self.size * self.scale;
        let (buffer, layout) = staging(h, size, BufferUsages::COPY_DST | BufferUsages::MAP_READ);
        let mut encoder = h.device().create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.output.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout,
            },
            self.output.size(),
        );
        let index = h.queue().submit([encoder.finish()]);
        buffer.map_async(MapMode::Read, .., |result| result.unwrap());
        h.wait(Some(index)).unwrap();
        let data = buffer.slice(..).get_mapped_range().unwrap();
        let pitch = layout.bytes_per_row.unwrap() as usize;
        data.chunks_exact(pitch)
            .flat_map(|row| {
                row[..4 * size.x as usize]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
            })
            .collect()
    }

    fn expected(&self, reference: &[[u8; 4]], x: usize, y: usize) -> [u8; 4] {
        let uv = glam::dvec2(x as f64 + 0.5, y as f64 + 0.5) / f64::from(self.scale) - 0.5;
        let p = uv.floor();
        let f = uv - p;
        let read = |dx, dy| {
            let q = (p + glam::dvec2(dx, dy))
                .clamp(glam::DVec2::ZERO, self.size.as_dvec2() - 1.)
                .as_uvec2();
            glam::DVec4::from_array(reference[(q.y * self.size.x + q.x) as usize].map(f64::from))
        };
        let fg = read(0., 0.)
            .lerp(read(1., 0.), f.x)
            .lerp(read(0., 1.).lerp(read(1., 1.), f.x), f.y);
        let bg = glam::DVec4::from_array(self.background.map(f64::from));
        (fg + bg * (1. - fg.w / 255.))
            .round()
            .to_array()
            .map(|v| v as u8)
    }
}

// Independent f64 linear reference. Quantize once after premultiplication.
fn chart(size: UVec2) -> Vec<[u8; 4]> {
    let swatches = [
        [0.75, 121. / 255., 0.125],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [0.; 3],
        [1.; 3],
        [0.18; 3],
        [0.003, 0.0031308, 0.004],
    ];
    (0..size.x * size.y)
        .map(|i| {
            let a = 1. - f64::from(i / size.x) * 0.25;
            let [r, g, b] = swatches[(i % size.x % 8) as usize].map(|v: f64| {
                let encoded = if v <= 0.0031308 {
                    12.92 * v
                } else {
                    1.055 * v.powf(1. / 2.4) - 0.055
                };
                (encoded * a * 255.).round() as u8
            });
            [r, g, b, (a * 255.).round() as u8]
        })
        .collect()
}

fn relay(h: &Handles, size: UVec2, src: &Texture, case: &str) -> TextureView {
    let dst = target(
        h,
        size,
        "relay",
        TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
    );
    let mut encoder = h.device().create_command_encoder(&Default::default());
    match case {
        "texture" => {
            encoder.copy_texture_to_texture(src.as_image_copy(), dst.as_image_copy(), src.size())
        }
        "buffer" => {
            let (buffer, layout) =
                staging(h, size, BufferUsages::COPY_SRC | BufferUsages::COPY_DST);
            let info = TexelCopyBufferInfo {
                buffer: &buffer,
                layout,
            };
            encoder.copy_texture_to_buffer(src.as_image_copy(), info, src.size());
            encoder.copy_buffer_to_texture(info, dst.as_image_copy(), src.size());
        }
        "write" => {
            let bytes: Vec<_> = chart(size).into_iter().flatten().collect();
            h.queue().write_texture(
                dst.as_image_copy(),
                &bytes,
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * size.x),
                    rows_per_image: Some(size.y),
                },
                src.size(),
            );
        }
        _ => unreachable!(),
    }
    let submit = h.queue().submit([encoder.finish()]);
    h.wait(Some(submit)).unwrap();
    dst.create_view(&Default::default())
}

#[test]
fn native_chart() {
    if std::env::var_os("PENSIEVE_NATIVE_CHART_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "display::native_chart", "--nocapture"])
            .env("PENSIEVE_NATIVE_CHART_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let (handles, ui, gpu) = setup();
    with_scalar(&gpu, |scalar| {
        let entries = [scalar.chart_input()?];
        for (id, case, width, scale, opaque) in [
            (1, "chart", 17, 1, false),
            (2, "chart", 63, 1, true),
            (3, "chart", 65, 1, false),
            (4, "chart", 17, 2, true),
            (5, "texture", 65, 1, true),
            (6, "buffer", 65, 1, true),
            (7, "write", 65, 1, true),
        ] {
            let size = uvec2(width, 5);
            let screen = Screen::begin(&handles, id, case, size, scale, opaque);
            if case == "chart" {
                let image = NativeImage::new(&gpu, size.x, size.y)?;
                draw(&handles, image.view(), "chart", &entries)?;
                screen.sample(&handles, &ui, Input::Direct(&image), &chart(size));
            } else {
                let src = target(
                    &handles,
                    size,
                    "control source",
                    TextureUsages::COPY_SRC | TextureUsages::RENDER_ATTACHMENT,
                );
                let view = src.create_view(&Default::default());
                draw(&handles, &view, "chart", &entries)?;
                let copied = relay(&handles, size, &src, case);
                screen.sample(&handles, &ui, Input::Relay(&copied), &chart(size));
            }
        }
        Ok(())
    })
    .unwrap();
}

#[cfg(not(feature = "internal-training"))]
mod buffered;

mod modifiers;

#[cfg(not(feature = "internal-training"))]
#[path = "../../../benchmarks/relay.rs"]
mod controls;

pub(crate) fn finish(h: &Handles) {
    h.wait(None).unwrap();
    let result = h.device().poll(PollType::Poll).unwrap();
    assert!(result.is_queue_empty());
    h.record(&format!(
        "drained status={result:?} dispatches={} submit={} requests={}",
        DISPATCHES.load(SeqCst),
        SUBMIT.load(SeqCst),
        REQUESTS.load(SeqCst)
    ));
}
