//! Metal controls run in the workspace suite. Use allocation.py for the timed probe.
use cubecl::{MemoryScope, client::Client};
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
use pensieve_gpu::{AllocationError, Budget, GaussianLayout, Gpu, Managed, Preview, Source};
use serde_json::json;
use std::{
    io::{self, Write},
    time::{Duration, Instant},
};
use wgpu::{Buffer, BufferDescriptor, BufferUsages};

fn open(budget: Budget) -> Gpu {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
    Gpu::register_with_budget(handles, budget).unwrap()
}

fn buffer(gpu: &Gpu, size: u64) -> Result<Managed<Buffer>, AllocationError> {
    gpu.create_buffer(&BufferDescriptor {
        label: Some("ledger probe"),
        size,
        mapped_at_creation: false,
        usage: BufferUsages::COPY_DST | BufferUsages::STORAGE,
    })
}

#[test]
fn small_limit() {
    let gpu = open(Budget::Custom(64));
    let ledger = Gpu::global_ledger().unwrap();
    let base = buffer(&gpu, 4).unwrap();
    let pending = ledger.reserve(1).unwrap();
    let before = ledger.snapshot();
    assert_eq!(
        (before.create_calls, before.active, before.reserved),
        (1, 4, 1)
    );
    let error = gpu
        .register_scalar(base.resource(), 0)
        .render()
        .err()
        .unwrap();
    let Some(AllocationError::Budget(reason)) = error.downcast_ref() else {
        panic!("{error}")
    };
    assert_eq!(
        (reason.requested, reason.available, reason.limit),
        (60, 59, 64)
    );
    assert!(matches!(buffer(&gpu, 60), Err(AllocationError::Budget(_))));
    assert!(matches!(
        gpu.create_target(u32::MAX, u32::MAX),
        Err(AllocationError::Overflow)
    ));
    assert_eq!(before, ledger.snapshot());
    eprintln!("{error} before={before:?} after={:?}", ledger.snapshot());
    drop(pending);
    let preview = gpu.register_scalar(base.resource(), 0).render().unwrap();
    assert_eq!(ledger.snapshot().active, 64);
    drop(preview);
    // Failed second member of a batch: the first active and second pending
    // charge must both unwind without releasing the unrelated base buffer.
    let batch = || -> Result<(), AllocationError> {
        let _first = buffer(&gpu, 8)?;
        gpu.create_buffer(&BufferDescriptor {
            label: Some("invalid member"),
            size: 16,
            usage: BufferUsages::empty(),
            mapped_at_creation: false,
        })?;
        Ok(())
    };
    assert!(matches!(
        batch(),
        Err(AllocationError::Device(wgpu::Error::Validation { .. }))
    ));
    let after = ledger.snapshot();
    assert_eq!(
        (after.create_calls, after.active, after.reserved),
        (4, 4, 0)
    );
    let stale = base.resource().clone();
    drop(base);
    let scope = gpu
        .handles()
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    gpu.handles().queue().write_buffer(&stale, 0, &[0; 4]);
    let error = pollster::block_on(scope.pop()).expect("detached buffer must be destroyed");
    eprintln!("retired clone rejected: {error}");
    assert_eq!(ledger.snapshot().active, 0);
    eprintln!("invalid batch={after:?} final={:?}", ledger.snapshot());
}

fn texture_bytes(preview: &Preview) -> u64 {
    let texture = preview.view().texture();
    u64::from(texture.width()) * u64::from(texture.height()) * 4
}

#[test]
#[ignore = "requires a fresh process and the allocation.py sampler"]
fn profile() {
    let gpu = open(Budget::Standard);
    let handles = gpu.handles();
    let metal = MTLCreateSystemDefaultDevice().unwrap();
    let adapter = handles.adapter().get_info();
    assert_eq!(adapter.name, metal.name().to_string());
    let layout = GaussianLayout::estimate(1_000_000, 3).unwrap();
    let items = [
        layout.parameters,
        layout.dense_gradients,
        layout.adam_first,
        layout.adam_second,
        layout.selection,
    ];
    let start = Instant::now();
    let sample = |stage: &str, client: Option<&Client>, managed: u64| {
        let pool = client.map(|c| c.memory_report(MemoryScope::Device).usage());
        let allocator = handles.device().generate_allocator_report();
        let s = gpu.ledger().snapshot();
        let row = json!({
            "pid": std::process::id(), "stage":stage, "ns":start.elapsed().as_nanos(),
            "device":adapter.name, "registry":metal.registryID(), "metal":metal.currentAllocatedSize(),
            "managed": managed, "pool":pool,
            "allocator":allocator.map(|a| [a.total_allocated_bytes, a.total_reserved_bytes]),
            "limit":gpu.ledger().budget().bytes(), "reserved":s.reserved, "active":s.active,
            "peak_reserved":s.peak_reserved, "peak_active":s.peak_active, "peak_total":s.peak_total,
            "calls":s.create_calls, "layout":items, "total":layout.total,
        });
        println!("@sample {row}");
        io::stdout().flush().unwrap();
        // Hold all resources until the parent has read this PID's physical counters.
        assert_eq!(io::stdin().read_line(&mut String::new()).unwrap(), 1);
    };
    sample("idle", None, 0);
    let mut pool = None;
    let (_engine, preview) =
        crate::compute::attach_observed(&gpu, |stage, client, scalar, image| {
            sample(stage, Some(client), scalar + image.map_or(0, texture_bytes));
            pool = Some(client.clone());
        })
        .unwrap();
    let client = pool.as_ref();
    let mut held = Vec::new();
    let bytes =
        |buffers: &[Managed<Buffer>]| buffers.iter().map(|b| b.resource().size()).sum::<u64>();
    let device = handles.device();
    for (stage, size) in ["parameters", "gradients", "first", "second", "bitmap"]
        .into_iter()
        .zip(items)
    {
        let item = buffer(&gpu, size).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(item.resource(), 0, None);
        let index = handles.queue().submit([encoder.finish()]);
        handles.wait(Some(index)).unwrap();
        held.push(item);
        sample(stage, client, bytes(&held) + texture_bytes(&preview));
    }
    let cancelled = gpu.ledger().reserve(1 << 20).unwrap();
    sample("pending", client, bytes(&held) + texture_bytes(&preview));
    drop(cancelled);
    for (stage, seconds) in [("warmup", 10), ("hold", 60)] {
        let window = Instant::now();
        while window.elapsed() < Duration::from_secs(seconds) {
            sample(stage, client, bytes(&held) + texture_bytes(&preview));
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    drop(held);
    handles.wait(None).unwrap();
    sample("released", client, texture_bytes(&preview));
    drop(preview);
    handles.wait(None).unwrap();
    sample("final", client, 0);
}
