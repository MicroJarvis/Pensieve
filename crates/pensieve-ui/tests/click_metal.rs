#![cfg(target_os = "macos")]
use egui::{Context, Event, FullOutput, PointerButton, Pos2, RawInput, Rect, pos2};
use pensieve_brush::BrushViewer;
use pensieve_editor::selection::{Operation::*, PickingMode::*};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::{
    AssetId, SceneNodeId, StablePointId,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_ui::selection::{ClickAction, ClickRecord, ClickViewport};
use pensieve_viewport::{ModelRequest, ReadFrame};
use std::sync::Arc;

const ASSET: AssetId = AssetId(142);
const A: SceneNodeId = SceneNodeId(0x1_0000_0001);
const B: SceneNodeId = SceneNodeId(0x2_0000_0001);
const SMALL: [u32; 2] = [256, 128];
const LARGE: [u32; 2] = [384, 192];
const CENTER: [u32; 2] = [64, 64];

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        pressed,
        button: PointerButton::Primary,
        modifiers: Default::default(),
    }
}
fn click(pos: Pos2) -> Vec<Event> {
    vec![
        Event::PointerMoved(pos),
        button(pos, true),
        button(pos, false),
    ]
}
fn label(output: &FullOutput, name: &str) -> Pos2 {
    output
        .shapes
        .iter()
        .find_map(|s| match &s.shape {
            egui::Shape::Text(t) if t.galley.text() == name => {
                Some(t.visual_bounding_rect().center())
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing control {name}"))
}

struct Harness {
    gpu: Gpu,
    brush: BrushViewer,
    tool: ClickViewport,
    ctx: Context,
    scale: f32,
    focal: f64,
    size: [u32; 2],
    node: SceneNodeId,
}

type Failure = Box<dyn std::error::Error + Send + Sync>;
impl Harness {
    fn pos(&self, x: f32, y: f32) -> Pos2 {
        pos2((313. + x) / self.scale, (191. + y) / self.scale)
    }
    fn draw(
        &mut self,
        events: Vec<Event>,
    ) -> Result<(FullOutput, Option<Arc<ReadFrame>>), Failure> {
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_max(Pos2::ZERO, pos2(1024., 700.))),
            events,
            ..Default::default()
        };
        input
            .viewports
            .get_mut(&input.viewport_id)
            .unwrap()
            .native_pixels_per_point = Some(self.scale);
        let rect = Rect::from_min_max(
            self.pos(0., 0.),
            self.pos(self.size[0] as f32, self.size[1] as f32),
        );
        let camera = Camera {
            pose: Pose::from_colmap([1., 0., 0., 0.], [0.; 3].into()).unwrap(),
            clip: ClipPlanes::new(0.1, 10.).unwrap(),
            intrinsics: Intrinsics::from_colmap(
                self.size.into(),
                "PINHOLE",
                &[self.focal, self.focal, 64.5, 64.5],
            )
            .unwrap(),
        };
        let mut result = None;
        let mut output = self.ctx.run_ui(input, |ui| {
            assert_eq!(ui.ctx().pixels_per_point(), self.scale);
            self.tool.controls(ui, self.node);
            result = Some(self.tool.show(
                ui,
                &self.gpu,
                &self.brush,
                self.node,
                ModelRequest::from_camera(ASSET, camera),
                rect,
            ));
        });
        output.textures_delta.clear();
        Ok((output, result.unwrap()?.map(|(image, _)| image)))
    }
    fn ready(&mut self) -> (FullOutput, Arc<ReadFrame>) {
        for _ in 0..4 {
            self.gpu.handles().wait(None).unwrap();
            let (output, image) = self.draw(vec![]).unwrap();
            if let Some(image) = image {
                return (output, image);
            }
        }
        panic!("preview stalled")
    }
    fn control(&mut self, text: &str) {
        let pos = label(&self.ready().0, text);
        let prior = self.tool.last_record().cloned();
        self.draw(click(pos)).unwrap();
        if text != "Clear" {
            assert_eq!(self.tool.last_record(), prior.as_ref());
        }
    }
    fn assert_ids(&self, node: SceneNodeId, ids: &[u64]) {
        let set = self.tool.selection();
        let actual = set.published(node).unwrap().1;
        assert_eq!(actual, &ids.iter().copied().map(StablePointId).collect());
        let word = ids.iter().fold(0u32, |word, id| word | (1 << (id - 1)));
        assert_eq!(set.read_words(&self.gpu, node).unwrap(), [word]);
    }
    fn verify(&mut self, ids: &[u64]) {
        label(&self.ready().0, &format!("Selected {}", ids.len()));
        self.assert_ids(self.node, ids);
    }
    fn rectangle(&mut self, first: [f32; 2], second: [f32; 2], ids: &[u64]) -> ClickRecord {
        self.ready();
        let first = self.pos(first[0], first[1]);
        let second = self.pos(second[0], second[1]);
        let (_, frame) = self
            .draw(vec![
                Event::PointerMoved(first),
                button(first, true),
                Event::PointerMoved(second),
                button(second, false),
            ])
            .unwrap();
        let record = self.tool.last_record().unwrap().clone();
        assert_eq!(record.frame.rendered_camera(), Some(frame.unwrap().id()));
        assert!(matches!(record.action, ClickAction::Rectangle { .. }));
        self.assert_ids(self.node, ids);
        record
    }
    fn hit(&mut self, pixel: [u32; 2], ids: &[u64]) -> ClickRecord {
        self.ready();
        let pos = self.pos(pixel[0] as f32 + 0.5, pixel[1] as f32 + 0.5);
        let (_, frame) = self.draw(click(pos)).unwrap();
        let record = self.tool.last_record().unwrap().clone();
        assert_eq!(record.frame.rendered_camera(), Some(frame.unwrap().id()));
        assert_eq!(record.instance, self.node);
        assert_eq!(record.frame.snapshot.point_version.data, 7);
        assert_eq!(record.viewport.size, self.size);
        assert_eq!(record.viewport.pixels_per_point, self.scale);
        let ClickAction::Pick {
            logical,
            pixel: actual,
            mode,
            operation,
        } = record.action
        else {
            panic!()
        };
        assert_eq!(actual, pixel);
        assert_eq!(logical, [pos.x, pos.y]);
        self.assert_ids(self.node, ids);
        let n = self.gpu.ledger().snapshot().create_calls;
        self.tool.replay(&self.gpu, &self.brush, &record).unwrap();
        assert!(self.gpu.ledger().snapshot().create_calls > n);
        self.assert_ids(self.node, ids);
        println!(
            "dpi={} origin_px=[313,191] size={:?} logical={logical:?} pixel={actual:?} node={} mode={mode:?} op={operation:?} ids_after={ids:?} words={:?} replay=equal",
            self.scale,
            self.size,
            self.node.0,
            self.tool
                .selection()
                .read_words(&self.gpu, self.node)
                .unwrap()
        );
        record
    }
    fn reject(&mut self, record: &ClickRecord, why: &str) {
        let before = self.tool.selection().read_words(&self.gpu, A).unwrap();
        let ids = self.tool.selection().published(A).unwrap().1.clone();
        let ledger = self.gpu.ledger().snapshot();
        let err = self
            .tool
            .replay(&self.gpu, &self.brush, record)
            .unwrap_err();
        assert_eq!(
            self.gpu.ledger().snapshot().create_calls,
            ledger.create_calls
        );
        assert_eq!(
            self.tool.selection().read_words(&self.gpu, A).unwrap(),
            before
        );
        assert_eq!(self.tool.selection().published(A).unwrap().1, &ids);
        println!("rejected={why} words={before:?} creates=0 error={err}");
    }
}

#[test]
fn headless_metal_click_pick() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    println!(
        "adapter={} backend={:?} debug={}",
        info.name,
        info.backend,
        cfg!(debug_assertions)
    );
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    // Independent pinhole reference: (0,0,z) -> (64.5,64.5). Near ID 2
    // contributes 0.1, rear ID 1 contributes 0.9*0.8=0.72. ID 3 at
    // x=1,z=2 projects 128/2=64 pixels to the right. All are fresh IDs.
    let model = PackedGaussians::from_parts(
        3,
        1,
        vec![
            0., 0., 3., 1., 0., 0., 0., -4., -4., -4., 0., 0., 2., 1., 0., 0., 0., -4., -4., -4.,
            1., 0., 2., 1., 0., 0., 0., -4., -4., -4.,
        ],
        vec![0.; 9],
        vec![4f32.ln(), -9f32.ln(), 2.],
    )
    .unwrap();
    let store = brush.assets(&gpu);
    let mut upload = store.begin(ASSET, 3, 1, 3).unwrap();
    upload.write(&model, || {}).unwrap();
    upload.finish_at(7).unwrap().publish().unwrap();
    let tool = ClickViewport::new(store.get(ASSET).unwrap()).unwrap();
    let mut h = Harness {
        gpu,
        brush,
        tool,
        ctx: Context::default(),
        scale: 1.,
        focal: 128.,
        size: SMALL,
        node: A,
    };
    for dpi in [1., 1.5, 2., 2.5] {
        h.scale = dpi;
        for size in [SMALL, LARGE] {
            h.size = size;
            let record = h.hit(CENTER, &[2]);
            assert!(matches!(
                record.action,
                ClickAction::Pick {
                    mode: VisibleOnly,
                    operation: Replace,
                    ..
                }
            ));
            h.verify(&[2]);
            h.hit([128, 64], &[3]);
            h.hit([size[0] - 1, size[1] - 1], &[]);
            h.verify(&[]);
        }
    }
    let forward = h.rectangle([60., 60.], [68., 68.], &[2]);
    let reverse = h.rectangle([68., 68.], [60., 60.], &[2]);
    let (a, b) = match (forward.action, reverse.action) {
        (ClickAction::Rectangle { rect: a, .. }, ClickAction::Rectangle { rect: b, .. }) => (a, b),
        _ => panic!("expected rectangle replay records"),
    };
    assert_eq!(a, b);
    h.control("Dominant");
    h.hit(CENTER, &[1]);
    h.control("Through");
    h.hit(CENTER, &[1, 2]);
    h.control("Union");
    h.hit([128, 64], &[1, 2, 3]);
    h.hit([0, 0], &[1, 2, 3]);
    h.control("Subtract");
    h.hit([0, 0], &[1, 2, 3]);
    h.hit([128, 64], &[1, 2]);
    h.control("Intersect");
    h.control("Visible");
    h.hit(CENTER, &[2]);
    h.hit([0, 0], &[]);
    h.control("Replace");
    h.hit(CENTER, &[2]);
    h.control("Clear");
    assert_eq!(h.tool.last_record().unwrap().action, ClickAction::Clear);
    h.verify(&[]);
    pixels(&mut h);
    isolation_and_rejections(&mut h);
    drop(h.tool);
    h.gpu.handles().wait(None).unwrap();
    h.gpu.release_asset(ASSET).unwrap();
    h.gpu.handles().wait(None).unwrap();
    let ledger = h.gpu.ledger().snapshot();
    assert_eq!((ledger.active, ledger.reserved), (0, 0));
    println!("ledger active=0 reserved=0 creates={}", ledger.create_calls);
}

#[test]
fn headless_metal_rectangle_selection() {
    headless_metal_click_pick();
}

// Diagnostic textureLoad on the completed UI attachment. Display slots never
// gain COPY_SRC, and picking itself only reads back the local hit table.
fn rgba(gpu: &Gpu, frame: &ReadFrame) -> Vec<[u8; 4]> {
    use wgpu::*;
    let view = frame.registration(|image| image.view().clone());
    let size = view.texture().size();
    let bytes = 4 * u64::from(size.width) * u64::from(size.height);
    let buffer = |usage| {
        gpu.create_buffer(&BufferDescriptor {
            label: Some("click diagnostic"),
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
        .unwrap()
    };
    let output = buffer(BufferUsages::STORAGE | BufferUsages::COPY_SRC);
    let staging = buffer(BufferUsages::COPY_DST | BufferUsages::MAP_READ);
    let h = gpu.handles();
    let device = h.device();
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(
            r#"
        @group(0) @binding(0) var src: texture_2d<f32>;
        @group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
        @compute @workgroup_size(8,8) fn sample_image(@builtin(global_invocation_id) i: vec3u) {
            pixels[i.y * textureDimensions(src).x + i.x] = pack4x8unorm(textureLoad(src, i.xy, 0));
        }"#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        module: &shader,
        layout: None,
        label: None,
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&BindGroupDescriptor {
        layout: &pipeline.get_bind_group_layout(0),
        label: None,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(view),
            },
            BindGroupEntry {
                binding: 1,
                resource: output.resource().as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(size.width / 8, size.height / 8, 1);
    drop(pass);
    let raw = staging.resource();
    encoder.copy_buffer_to_buffer(output.resource(), 0, raw, 0, bytes);
    let submission = h.queue().submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    raw.map_async(MapMode::Read, .., move |r| tx.send(r).unwrap());
    h.wait(Some(submission)).unwrap();
    rx.try_recv().unwrap().unwrap();
    let pixels = raw
        .get_mapped_range(..)
        .unwrap()
        .as_chunks::<4>()
        .0
        .to_vec();
    raw.unmap();
    pixels
}

fn pixels(h: &mut Harness) {
    let capture = |h: &mut Harness| {
        let (_, frame) = h.ready();
        rgba(&h.gpu, &frame)
    };
    let base = capture(h);
    let center = 64 + 64 * h.size[0] as usize;
    assert_ne!(base[center][3], 0);
    h.hit(CENTER, &[2]);
    h.verify(&[2]);
    let selected = capture(h);
    assert_eq!(selected[center], [255, 168, 15, 255]);
    let changed = base.iter().zip(&selected).filter(|(a, b)| a != b).count();
    assert!(changed > 0);
    assert_eq!(base[center + 64], selected[center + 64]);
    h.hit([0, 0], &[]);
    h.verify(&[]);
    assert_eq!(base, capture(h));
    println!(
        "rgba={} highlighted={changed} restored_diff=0 UI_counts=[0,1,0]",
        base.len()
    );
}

fn isolation_and_rejections(h: &mut Harness) {
    let selected = h.hit(CENTER, &[2]);
    let mut stale = selected.clone();
    stale.action = ClickAction::Clear;
    stale.frame.snapshot.point_version.data += 1;
    h.reject(&stale, "data");
    stale = selected.clone();
    stale.frame.snapshot.point_version.topology += 1;
    h.reject(&stale, "topology");
    stale = selected.clone();
    stale.instance = B;
    h.reject(&stale, "foreign-instance");
    stale = selected.clone();
    stale.viewport.min[0] += 1.;
    h.reject(&stale, "layout");
    stale = selected.clone();
    if let ClickAction::Pick { pixel, .. } = &mut stale.action {
        *pixel = [0, 0];
    }
    h.reject(&stale, "pixel");
    h.verify(&[2]);
    h.reject(&selected, "superseded");
    let bg = h.pos(10., 10.);
    let mut ignored = vec![
        click(h.pos(-1., 2.)),
        click(h.pos(1., -1.)),
        click(h.pos(384., 0.)),
        click(h.pos(1., 192.)),
        click(h.pos(20., 200.)),
        vec![
            Event::PointerMoved(bg),
            button(bg, true),
            Event::PointerMoved(h.pos(11., 10.)),
            Event::PointerMoved(bg),
            button(bg, false),
        ],
        vec![Event::PointerMoved(bg), button(bg, true)],
        vec![Event::PointerMoved(h.pos(90., 10.))],
        vec![Event::PointerMoved(bg), button(bg, false)],
    ];
    for other in [PointerButton::Secondary, PointerButton::Middle] {
        let mut events = click(bg);
        for e in &mut events {
            if let Event::PointerButton { button, .. } = e {
                *button = other;
            }
        }
        ignored.push(events);
    }
    for events in ignored {
        let before = h.gpu.ledger().snapshot().create_calls;
        h.draw(events).unwrap();
        assert_eq!(h.gpu.ledger().snapshot().create_calls, before);
        assert_eq!(h.tool.last_record(), Some(&selected));
        h.assert_ids(A, &[2]);
    }
    println!(
        "ignored=outside,right_edge,bottom_edge,returning_drag,split_drag,secondary,middle creates=0"
    );
    h.node = B;
    h.verify(&[]);
    h.hit([128, 64], &[3]);
    h.verify(&[3]);
    h.assert_ids(A, &[2]);
    h.node = A;
    h.verify(&[2]);
    h.assert_ids(B, &[3]);
    println!("shared_asset=A:[2],B:[3] UI_counts=[1,1]");
    // Split press and release across real egui passes.
    let p = h.pos(128.5, 64.5);
    h.draw(vec![Event::PointerMoved(p), button(p, true)])
        .unwrap();
    h.draw(vec![button(p, false)]).unwrap();
    h.assert_ids(A, &[3]);
    let old = h.tool.last_record().unwrap().clone();
    h.tool.suspend();
    h.reject(&old, "expired-lease");
    h.verify(&[3]);
    h.reject(&old, "reacquired");
    h.size = SMALL;
    let ledger = h.gpu.ledger();
    let guard = ledger
        .reserve(ledger.budget().bytes() - ledger.snapshot().active)
        .unwrap();
    let failure = h
        .draw(click(bg))
        .err()
        .expect("resize allocation must fail");
    drop(guard);
    println!("failed_render={failure}");
    h.reject(&old, "failed-render");
    h.assert_ids(A, &[3]);
    assert!(h.draw(click(bg)).unwrap().1.is_none());
    h.reject(&old, "pending-render");
    h.gpu.handles().wait(None).unwrap();
    assert!(h.draw(click(bg)).unwrap().1.is_some());
    h.verify(&[3]);
    h.assert_ids(B, &[3]);
    // Change camera again while the first navigation frame is pending.
    // A transient old image can be painted, but it cannot accept the miss.
    h.focal = 144.;
    assert!(h.draw(click(bg)).unwrap().1.is_none());
    h.gpu.handles().wait(None).unwrap();
    h.focal = 192.;
    assert!(h.draw(click(bg)).unwrap().1.is_some());
    h.reject(&old, "superseded-camera");
    h.verify(&[3]);
    // Pinhole projection for ID 3 moves from 64.5+128/2 to 64.5+192/2.
    h.hit([128, 64], &[]);
    h.hit([160, 64], &[3]);
    h.hit([0, 0], &[]);
    h.assert_ids(B, &[3]);
    h.verify(&[]);
    println!("resize recovered, background clears only A, B:[3]");
}
