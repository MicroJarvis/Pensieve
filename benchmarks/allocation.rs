//! Metal controls run in the workspace suite. Use allocation.py for the timed probe.
use crate::Preview;
use cubecl::{MemoryScope, client::Client};
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
use pensieve_gpu::{AllocationError, Budget, GaussianLayout, Gpu, Managed, Source};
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

// Observe actual wgpu-core API events independently of the managed counter.
struct Trace;
static EVENTS: std::sync::Mutex<[usize; 3]> = std::sync::Mutex::new([0; 3]);

impl log::Log for Trace {
    fn enabled(&self, meta: &log::Metadata<'_>) -> bool {
        meta.target().starts_with("wgpu_core")
    }
    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let message = record.args().to_string();
        let index = if message.starts_with("Device::create_buffer(") {
            0
        } else if message.starts_with("Device::create_texture(") {
            1
        } else if message == "Queue::submit" {
            2
        } else {
            return;
        };
        EVENTS.lock().unwrap()[index] += 1;
        eprintln!("{} {message}", record.target());
    }
    fn flush(&self) {}
}

fn counts() -> [usize; 3] {
    *EVENTS.lock().unwrap()
}

#[test]
fn small_limit() {
    // GPU and CubeCL registration are singletons. Never reset either for a test.
    let Ok(value) = std::env::var("PENSIEVE_TEST_LIMIT") else {
        // 63 bytes is rejected before device construction because the fixed
        // startup charge is 64 bytes. Probe the two admissible boundaries in
        // a fresh child process.
        assert!(Budget::Custom(63).validate().is_err());
        for limit in [64, 65] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "allocation::small_limit", "--nocapture"])
                .env("PENSIEVE_TEST_LIMIT", limit.to_string())
                .status()
                .unwrap();
            assert!(status.success(), "{limit} B probe failed");
        }
        return;
    };
    log::set_logger(&Trace).unwrap();
    log::set_max_level(log::LevelFilter::Trace);
    let limit = value.parse().unwrap();
    let gpu = open(Budget::Custom(limit));
    let ledger = Gpu::global_ledger().unwrap();
    crate::compute::with_scalar(&gpu, |scalar| {
        // Leave exactly 59 bytes for a 60-byte preview. At 64 this recreates
        // the review case with the actual charged, pinned CubeCL slice.
        let pending = ledger.reserve(limit - 63)?;
        let before = ledger.snapshot();
        assert_eq!(
            (before.active, before.reserved, before.create_calls),
            (4, limit - 63, 0)
        );
        let start = counts();
        assert!(start[0] > 0 && start[2] > 0);
        let error = scalar.render().err().unwrap();
        let Some(AllocationError::Budget(reason)) = error.downcast_ref() else {
            panic!("{error}")
        };
        assert_eq!(
            (reason.requested, reason.available, reason.limit),
            (60, 59, limit)
        );
        assert!(matches!(buffer(&gpu, 60), Err(AllocationError::Budget(_))));
        assert!(matches!(
            gpu.create_target(u32::MAX, u32::MAX),
            Err(AllocationError::Overflow)
        ));
        assert_eq!(before, ledger.snapshot());
        assert_eq!(counts(), start);
        eprintln!(
            "{error} before={before:?} after={:?} core[buffer,texture,submit]={start:?}->{:?}",
            ledger.snapshot(),
            counts()
        );
        // This diagnostic read is deliberately outside the rejection window.
        scalar.check()?;
        assert!(counts()[2] > start[2]);
        eprintln!(
            "limit={limit} original scalar still 121 after rejection, core={:?}",
            counts()
        );
        drop(pending);
        if limit >= 64 {
            let extra = ledger.reserve(limit - 64)?;
            let [buffers, textures, submits] = counts();
            let preview = scalar.render()?;
            let live = ledger.snapshot();
            assert_eq!(
                (live.active, live.reserved, live.create_calls),
                (64, limit - 64, 1)
            );
            assert_eq!(counts(), [buffers, textures + 1, submits + 1]);
            eprintln!(
                "limit={limit} admitted={live:?} core={:?}->{:?}",
                [buffers, textures, submits],
                counts()
            );
            drop(preview);
            drop(extra);
        }
        assert_eq!(
            (ledger.snapshot().active, ledger.snapshot().reserved),
            (4, 0)
        );
        Ok(())
    })
    .unwrap();
    assert_eq!(
        (ledger.snapshot().active, ledger.snapshot().reserved),
        (0, 0)
    );
    let base = buffer(&gpu, 4).unwrap();
    let baseline = ledger.snapshot();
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
        (baseline.create_calls + 2, 4, 0)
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
    let gpu = std::rc::Rc::new(open(Budget::Standard));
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
        crate::compute::attach_observed(gpu.clone(), |stage, client, scalar, image| {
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
