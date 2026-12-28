#![cfg(target_os = "macos")]
#[path = "support/selection.rs"]
mod support;
use egui::{Event, PointerButton};
use pensieve_editor::selection::{Operation::*, PickingMode::*};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::Gpu;
use pensieve_ui::selection::{ClickAction, ClickRecord};
use pensieve_viewport::ReadFrame;
use support::*;
const CENTER: [u32; 2] = [64, 64];
impl Harness {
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
}

#[test]
fn headless_metal_click_pick() {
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
    let mut h = Harness::new(&model);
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
    h.finish();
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
