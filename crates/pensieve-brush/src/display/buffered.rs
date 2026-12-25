//! Real queue order on Metal. See viewport::frames for reordered notifications.
use super::*;
use crate::compute::preview::encode;
use pensieve_viewport::{DoubleBuffer, ReadFrame};
use std::time::Duration;

fn balance(gpu: &Gpu, active: u64) {
    let snapshot = gpu.ledger().snapshot();
    assert_eq!((snapshot.active, snapshot.reserved), (active, 0));
    eprintln!("viewport ledger={snapshot:?}");
}

fn solid(image: &NativeImage, red: u8) -> CommandEncoder {
    let mut encoder = image.device().create_command_encoder(&Default::default());
    let color = Color {
        r: f64::from(red) / 255.,
        g: 0.,
        b: 0.,
        a: 1.,
    };
    drop(encoder.begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[Some(RenderPassColorAttachment {
            view: image.view(),
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(color),
                store: StoreOp::Store,
            },
        })],
        ..Default::default()
    }));
    encoder
}

fn sample(
    h: &Handles,
    ui: &egui_wgpu::RenderState,
    frame: ReadFrame,
    reference: &[[u8; 4]],
) -> egui::TextureId {
    let screen = Screen::buffered(h, &frame, "slow", uvec2(17, 5));
    let (image, index) =
        pensieve_ui::sample_viewport(frame, ui, |renderer, id| screen.encode(h, renderer, id));
    eprintln!("slow sample image={image:?} submit={index:?} present=false");
    h.wait(Some(index)).unwrap();
    screen.verify(h, reference);
    image
}

fn slow(gpu: &Gpu, ui: &egui_wgpu::RenderState) {
    let h = gpu.handles();
    let size = uvec2(17, 5);
    let mut frames = DoubleBuffer::default();
    with_scalar(gpu, |scalar| {
        let first = frames.render(gpu, size.into(), 1, |image| {
            encode(h, image.view(), "chart", &[scalar.chart_input()?])
        })?;
        h.wait(Some(first))?;
        Ok(())
    })
    .unwrap();
    let reader = frames.take(Some(1)).unwrap();
    assert_eq!(reader.slot(), 0);
    let before = gpu.ledger().snapshot();
    for id in 2..=9 {
        let index = frames
            .render(gpu, size.into(), id, |image| {
                Ok(solid(image, id as u8 * 20).finish())
            })
            .unwrap();
        h.wait(Some(index)).unwrap();
        assert_eq!(frames.ready(), Some(id));
        assert!(frames.take(None).is_none());
        assert_eq!(gpu.ledger().snapshot(), before);
    }
    // Reject stale requests, encoding failure and a partial resize. Only the
    // first new texture fits. Neither the reader nor latest frame may change.
    for (extent, id) in [([0, 5], 10), ([17, 5], 9)] {
        assert!(frames.render(gpu, extent, id, |_| unreachable!()).is_err());
    }
    assert!(
        frames
            .render(gpu, size.into(), 10, |_| Err("injected".into()))
            .is_err()
    );
    let ledger = gpu.ledger();
    let hold = ledger
        .reserve(ledger.budget().bytes() - before.active - 400)
        .unwrap();
    let err = frames
        .render(gpu, [20, 5], 10, |_| unreachable!())
        .unwrap_err();
    eprintln!("partial resize denied={err}");
    assert_eq!(ledger.snapshot().create_calls, before.create_calls + 1);
    drop(hold);
    balance(gpu, 680);
    assert_eq!(frames.ready(), Some(9));
    // Verify the original chart after eight different writes to the peer.
    let first = sample(h, ui, reader, &chart(size));
    let latest = frames.take(None).unwrap();
    assert_eq!((latest.slot(), latest.id()), (1, 9));
    let other = sample(h, ui, latest, &[[180, 0, 0, 255]; 85]);
    assert_ne!(first, other);
    let index = frames
        .render(gpu, size.into(), 10, |image| Ok(solid(image, 200).finish()))
        .unwrap();
    h.wait(Some(index)).unwrap();
    let next = frames.take(Some(10)).unwrap();
    assert_eq!(next.slot(), 0);
    assert_eq!(sample(h, ui, next, &[[200, 0, 0, 255]; 85]), first);
    assert!(frames.take(None).is_none());
    frames.close();
    frames.close();
    assert!(
        frames
            .render(gpu, size.into(), 11, |_| unreachable!())
            .is_err()
    );
    for id in [first, other] {
        assert!(ui.renderer.read().texture(&id).is_none());
    }
    balance(gpu, 0);
}

// As in #108, extend the actual submission with contended atomic work.
// The small managed test buffer is never an image or a display input.
fn load(h: &Handles, buffer: &Buffer) -> (ComputePipeline, BindGroup) {
    let module = h.device().create_shader_module(ShaderModuleDescriptor {
        label: Some("viewport fence probe"),
        source: ShaderSource::Wgsl(
            "
            @group(0) @binding(0) var<storage, read_write> words: array<atomic<u32>>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                atomicAdd(&words[id.x % 14u], 1u);
            }"
            .into(),
        ),
    });
    let pipeline = h
        .device()
        .create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: None,
            compilation_options: Default::default(),
            cache: None,
        });
    let group = h.device().create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    (pipeline, group)
}

fn outstanding(h: &Handles, index: &SubmissionIndex) -> bool {
    let result = h.device().poll(PollType::Wait {
        submission_index: Some(index.clone()),
        timeout: Some(Duration::ZERO),
    });
    eprintln!("zero-time wait {index:?} result={result:?}");
    if matches!(result, Err(PollError::Timeout)) {
        true
    } else {
        result.unwrap();
        false
    }
}

fn resize(gpu: &Gpu, ui: &egui_wgpu::RenderState) {
    let h = gpu.handles();
    let buffer = gpu
        .create_buffer(&BufferDescriptor {
            label: Some("fence probe"),
            size: 56,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
        .unwrap();
    let (pipeline, group) = load(h, buffer.resource());
    let delay = |mut encoder: CommandEncoder| {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        for _ in 0..16 {
            pass.dispatch_workgroups(32768, 1, 1);
        }
        drop(pass);
        encoder.finish()
    };
    let mut frames = DoubleBuffer::default();
    let start = |frames: &mut DoubleBuffer, width, id| {
        frames
            .render(gpu, [width, 5], id, |image| Ok(solid(image, 255).finish()))
            .unwrap()
    };

    let mut observed = [false; 4];
    for (round, width) in [17, 65, 17, 65].into_iter().enumerate() {
        let id = 1 + 2 * round as u64;
        let generation = round as u64 + 1;
        h.wait(Some(start(&mut frames, width, id))).unwrap();
        let reader = frames.take(None).unwrap();
        assert_eq!(
            (reader.generation(), reader.slot(), reader.id()),
            (generation, 0, id)
        );
        let screen = Screen::buffered(h, &reader, "resize", uvec2(width, 5));
        let render = |frames: &mut DoubleBuffer| {
            frames
                .render(gpu, [width, 5], id + 1, |image| Ok(delay(solid(image, 0))))
                .unwrap()
        };
        let sample = || {
            pensieve_ui::sample_viewport(reader, ui, |renderer, texture| {
                let mut commands = screen.encode(h, renderer, texture);
                commands.push(delay(
                    h.device().create_command_encoder(&Default::default()),
                ));
                commands
            })
        };
        let (image, first, last) = if round % 2 == 0 {
            let (image, first) = sample();
            (image, first, render(&mut frames))
        } else {
            let first = render(&mut frames);
            let (image, last) = sample();
            (image, first, last)
        };
        let next = if width == 17 { 65 } else { 17 };
        let tail = if round % 2 == 0 { "render" } else { "UI" };
        let mut active = 56;
        if round == 3 {
            frames.close();
        } else {
            frames.resize(gpu, [next, 5]).unwrap();
            assert_eq!(frames.ready(), None);
            active += u64::from(next) * 40;
        }
        eprintln!(
            "retiring generation={generation} image={image:?} first={first:?} last={last:?} tail={tail} close={}",
            round == 3
        );
        let check = || {
            assert!(ui.renderer.read().texture(&image).is_some());
            balance(gpu, active + u64::from(width) * 40);
        };
        if outstanding(h, &last) {
            check();
            observed[round] = true;
        }
        h.wait(Some(first.clone())).unwrap();
        eprintln!("completed first={first:?}");
        if outstanding(h, &last) {
            check();
        }
        h.wait(Some(last.clone())).unwrap();
        eprintln!("completed last={last:?} generation={generation}");
        assert!(ui.renderer.read().texture(&image).is_none());
        balance(gpu, active);
        screen.verify(h, &vec![[255, 0, 0, 255]; width as usize * 5]);
    }
    eprintln!("real outstanding by round={observed:?}");
    drop(group);
    drop(buffer);
    balance(gpu, 0);
}

#[test]
fn ownership_on_metal() {
    if std::env::var_os("PENSIEVE_BUFFER_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "display::buffered::ownership_on_metal",
                "--nocapture",
            ])
            .env("PENSIEVE_BUFFER_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let (_, ui, gpu) = setup();
    slow(&gpu, &ui);
    let h = gpu.handles();
    for (id, width) in [(1, 17), (2, 65)] {
        let mut frames = DoubleBuffer::default();
        let index = frames
            .render(&gpu, [width, 5], id, |image| Ok(solid(image, 5).finish()))
            .unwrap();
        h.wait(Some(index)).unwrap();
        let lease = frames.take(None).unwrap();
        frames.resize(&gpu, [31, 5]).unwrap();
        let next = frames
            .render(&gpu, [31, 5], id + 1, |image| Ok(solid(image, 6).finish()))
            .unwrap();
        h.wait(Some(next)).unwrap();
        assert_eq!(frames.ready(), Some(id + 1));
        assert!(frames.take(None).is_none());
        balance(&gpu, u64::from(width + 31) * 40);
        drop(lease);
        let next = frames.take(None).unwrap();
        assert_eq!(next.id(), id + 1);
        frames.close();
        balance(&gpu, 31 * 40);
        drop(next);
        balance(&gpu, 0);
    }

    resize(&gpu, &ui);
    assert_eq!(REQUESTS.load(SeqCst), 1);
}
