#![cfg(all(target_os = "macos", feature = "fault-injection"))]

use pensieve_gpu::{AllocationFault, AllocationKind, Budget, Gpu, Source};
use pensieve_viewport::{DoubleBuffer, NativeImage};
use wgpu::{Color, LoadOp, Operations, RenderPassColorAttachment, RenderPassDescriptor, StoreOp};

fn clear(
    image: &NativeImage,
) -> Result<wgpu::CommandBuffer, Box<dyn std::error::Error + Send + Sync>> {
    let mut encoder = image.device().create_command_encoder(&Default::default());
    drop(encoder.begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[Some(RenderPassColorAttachment {
            view: image.view(),
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(Color::BLACK),
                store: StoreOp::Store,
            },
        })],
        ..Default::default()
    }));
    Ok(encoder.finish())
}

#[test]
fn real_double_buffer_resize_fault_keeps_last_generation_and_releases_four_accounts() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    let gpu = Gpu::register_with_budgets(
        handles,
        Budget::Custom(Budget::STARTUP_BYTES + 64 * 1024),
        64 * 1024,
    )
    .unwrap();
    let mut frames = DoubleBuffer::default();
    let first = frames
        .render(&gpu, [16, 8], 1, clear)
        .expect("initial generation uses real textures");
    gpu.handles().wait(Some(first)).unwrap();
    assert_eq!(frames.ready(), Some(1));

    {
        let faults = gpu.fault_scope();
        faults.inject_next_fault(AllocationKind::Textures, AllocationFault::DeviceLost);
        let error = frames.render(&gpu, [32, 8], 2, clear).unwrap_err();
        assert!(error.to_string().contains("reopen"));
    }
    assert_eq!(frames.ready(), Some(1));
    let snapshot = gpu.ledger().snapshot();
    assert_eq!(snapshot.reserved, 0);
    assert_eq!(snapshot.active, 2 * 16 * 8 * 4);

    frames.close();
    gpu.handles().wait(None).unwrap();
    let gpu_snapshot = gpu.ledger().snapshot();
    let host_snapshot = gpu.asset_store().cpu_ledger().snapshot();
    assert_eq!((gpu_snapshot.reserved, gpu_snapshot.active), (0, 0));
    assert_eq!((host_snapshot.reserved, host_snapshot.active), (0, 0));
}
