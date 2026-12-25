//! Instrument the actual CubeCL leases. Keep this outside the frame path in normal builds.
use super::*;
use cubecl::wgpu::{AutoCompiler, WgpuServer};
use eframe::egui_wgpu;
use pensieve_gpu::{Gpu, Handles, Source};
use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use wgpu::Buffer;

struct Trace;
static REQUESTS: AtomicUsize = AtomicUsize::new(0);
static SUBMIT: AtomicUsize = AtomicUsize::new(0);
static DISPATCHES: AtomicUsize = AtomicUsize::new(0);

impl log::Log for Trace {
    fn enabled(&self, meta: &log::Metadata<'_>) -> bool {
        meta.target().starts_with("wgpu_core")
    }
    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let msg = record.args().to_string();
        if msg.starts_with("Device::create_buffer")
            || msg.starts_with("CommandEncoder::copy_buffer_to_buffer")
            || msg == "Queue::write_buffer"
        {
            eprintln!("wgpu_event={msg}");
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

type Slice = (Buffer, u64, u64, usize);
// Share the post-step destinations with the isolated test without exposing
// backend resources through Engine or extending a CubeCL lease.
static CONTROL: Mutex<Option<([Slice; 3], Vec<f32>)>> = Mutex::new(None);

pub(super) struct Allocations {
    slices: [Slice; 3],
    observed: HashSet<usize>,
}

fn tensors(model: &Splats) -> [CubeTensor; 3] {
    [
        resolve_to_cube_float(model.transforms.val().inner()),
        resolve_to_cube_float(model.sh_coeffs.val().inner()),
        resolve_to_cube_float(model.raw_opacities.val().inner()),
    ]
}

fn read(t: &CubeTensor) -> Vec<f32> {
    let bytes = t.client.read_one(t.handle.clone()).unwrap();
    let floats: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect();
    assert!(floats.iter().all(|v| v.is_finite()));
    floats
}

pub(super) fn parameters(model: &Splats, device: &CubeDevice) -> Vec<f32> {
    let params = tensors(model);
    for t in &params {
        assert_eq!(t.device, *device);
        assert_eq!(t.client.service_id(), device.client().service_id());
    }
    let values = params.iter().flat_map(read).collect::<Vec<_>>();
    assert_eq!(values.len(), 56);
    eprintln!("params={values:?}");
    values
}

pub(super) fn updated(before: Vec<f32>, model: &Splats, device: &CubeDevice) -> Allocations {
    let after = parameters(model, device);
    let delta: Vec<_> = before
        .iter()
        .zip(&after)
        .map(|(x, y)| (x - y).abs())
        .collect();
    let changed = delta.iter().filter(|&&v| v > 1e-6).count();
    assert!(delta[40..52].iter().any(|&v| v > 1e-6));
    eprintln!(
        "changed={changed}/56 max_delta={}",
        delta.into_iter().fold(0., f32::max)
    );
    let slices = bindings(model, device);
    let observed = HashSet::from_iter(slices.iter().map(|s| s.3));
    assert_eq!(observed.len(), 3);
    assert_eq!(slices.each_ref().map(|s| s.2), [160, 48, 16]);
    eprintln!(
        "after_step model_slices={slices:?} distinct={0} delta={0}",
        observed.len()
    );
    for (buffer, ..) in &slices {
        assert!(!buffer.usage().contains(wgpu::BufferUsages::MAP_WRITE));
    }
    *CONTROL.lock().unwrap() = Some((slices.clone(), after));
    Allocations { slices, observed }
}

fn bindings(model: &Splats, device: &CubeDevice) -> [Slice; 3] {
    tensors(model).map(|t| {
        assert_eq!(t.device, *device);
        assert_eq!(t.client.service_id(), device.client().service_id());
        let allocation = t.handle.memory.clone().binding().id().value;
        let lease = t
            .client
            .get_resource::<WgpuServer<AutoCompiler>>(t.handle)
            .unwrap();
        let r = lease.resource();
        (r.buffer.clone(), r.offset, r.size, allocation)
    })
}

impl Allocations {
    pub(super) fn check(
        &mut self,
        model: &Splats,
        input: &Splats,
        device: &CubeDevice,
        frame: FrameId,
    ) {
        let slices = bindings(input, device);
        let last = self.observed.len();
        self.observed.extend(slices.iter().map(|s| s.3));
        let total = self.observed.len();
        eprintln!(
            "frame={} model={:p} model_slices={slices:?} distinct={total} delta={}",
            frame.0,
            model,
            total - last
        );
        assert_eq!(slices, self.slices);
        assert_eq!(total, last);
    }
}

pub(super) fn inspect(frame: FrameId, image: &CubeTensor, visible: u32) {
    pollster::block_on(image.client.sync()).unwrap();
    eprintln!(
        "frame={} visible={visible} service={:?} image_bytes={}",
        frame.0,
        image.client.service_id(),
        image.handle.size_in_used()
    );
    if frame.0 != 1 {
        return;
    }
    let rgba = read(image);
    assert_eq!(rgba.len(), 32 * 32 * 4);
    let red: Vec<_> = rgba.iter().step_by(4).copied().collect();
    let min = red.iter().copied().fold(f32::INFINITY, f32::min);
    let max = red.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let covered = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] > 0.01)
        .count();
    eprintln!("red_min={min} red_max={max} alpha_gt_0.01={covered} rgba={rgba:?}");
    assert!(max - min > 0.1 && (1..1024).contains(&covered));
    assert!(rgba.iter().all(|v| (0.0..=1.0001).contains(v)));
}

// Observable in both the wgpu API log and the independent LLDB trace.
#[inline(never)]
fn transfer_phase(id: u64) {
    eprintln!("transfer_phase={id}");
}

fn transfer_controls(handles: &Handles) {
    let (slices, values) = CONTROL.lock().unwrap().take().unwrap();
    let bytes: Vec<_> = values.into_iter().flat_map(f32::to_ne_bytes).collect();
    let queue = handles.queue();
    // Rewrite the same 224 bytes in place twice. No new model or changed ID.
    for phase in [7, 8] {
        transfer_phase(phase);
        let mut data = bytes.as_slice();
        for (buffer, offset, len, _) in &slices {
            let (src, rest) = data.split_at(*len as usize);
            data = rest;
            if phase == 7 {
                queue.write_buffer(buffer, *offset, src);
            } else {
                queue
                    .write_buffer_with(buffer, *offset, (*len).try_into().unwrap())
                    .unwrap()
                    .copy_from_slice(src);
            }
        }
        assert!(data.is_empty());
        queue.submit([]);
        handles.wait(None).unwrap();
    }
    transfer_phase(9);
    let temp = handles.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("transfer control"),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&temp, 0, &bytes);
    queue.submit([]);
    handles.wait(None).unwrap();
    transfer_phase(10);
    let mut encoder = handles.device().create_command_encoder(&Default::default());
    let mut start = 0;
    for (buffer, offset, len, _) in &slices {
        encoder.copy_buffer_to_buffer(&temp, start, buffer, *offset, *len);
        start += len;
    }
    queue.submit([encoder.finish()]);
    handles.wait(None).unwrap();
    transfer_phase(11);
    let (buffer, offset, ..) = &slices[0];
    queue.write_buffer(buffer, offset + 4, &bytes[4..8]);
    queue.submit([]);
    handles.wait(None).unwrap();
    transfer_phase(12);
}

#[test]
fn native_training() {
    // The camera regression also owns a process-global GPU registration.
    // Keep both real tests independent without resetting that singleton.
    if std::env::var_os("PENSIEVE_NATIVE_TRAINING_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                concat!(module_path!(), "::native_training")
                    .split_once("::")
                    .unwrap()
                    .1,
                "--nocapture",
            ])
            .env("PENSIEVE_NATIVE_TRAINING_CHILD", "1")
            .status()
            .unwrap();
        assert!(result.success(), "isolated training probe failed");
        return;
    }
    log::set_logger(&Trace).unwrap();
    log::set_max_level(log::LevelFilter::Trace);
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
    eprintln!(
        "features={:?} storage_limit={}",
        handles.device().features(),
        handles
            .device()
            .limits()
            .max_storage_buffers_per_shader_stage
    );
    // Mirror Studio's closed Existing setup. Keep the real renderer alive
    // through training and viewport submissions, without opening a window.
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
        Default::default(),
    ))
    .unwrap();
    assert_eq!(&ui.instance, handles.instance());
    assert_eq!(&ui.adapter, handles.adapter());
    assert_eq!(&ui.device, handles.device());
    assert_eq!(&ui.queue, handles.queue());
    handles.record("eframe RenderState Existing");
    let gpu = Gpu::register(handles.clone()).unwrap();
    let (mut engine, _preview) = crate::attach(gpu).unwrap();
    let device = engine.device().unwrap();
    handles.record("train");
    let mut request = RenderRequest {
        revision: ModelRevision(1),
        width: SIDE.try_into().unwrap(),
        height: SIDE.try_into().unwrap(),
    };
    assert_eq!(
        engine.render(request),
        Err(EngineError::UnknownRevision(request.revision))
    );
    assert_eq!(
        engine.train_step(TrainingSample(0)),
        Err(EngineError::InvalidSample(TrainingSample(0)))
    );
    assert!(engine.latest_step().is_none());
    let start = DISPATCHES.load(SeqCst);
    let revision = engine.train_step(SYNTHETIC_SAMPLE).unwrap();
    eprintln!(
        "training_dispatches={} submit={}",
        DISPATCHES.load(SeqCst) - start,
        SUBMIT.load(SeqCst)
    );
    assert!(DISPATCHES.load(SeqCst) > start);
    let stats = engine.latest_step().unwrap();
    assert_eq!(stats.revision, revision);
    assert!(stats.loss.is_finite() && stats.loss > 0. && stats.visible == 4);
    eprintln!("device={device:?} {stats:?} lpips_loss_weight=0.0");
    assert_eq!(
        engine.train_step(SYNTHETIC_SAMPLE),
        Err(EngineError::Unavailable(Operation::Train))
    );
    request.revision = ModelRevision(2);
    assert_eq!(
        engine.render(request),
        Err(EngineError::UnknownRevision(request.revision))
    );
    request.revision = revision;
    assert_eq!(
        engine.render(RenderRequest {
            width: 1.try_into().unwrap(),
            ..request
        }),
        Err(EngineError::InvalidExtent)
    );
    for id in 1..=6 {
        transfer_phase(id);
        let start = DISPATCHES.load(SeqCst);
        let last = SUBMIT.load(SeqCst);
        assert_eq!(engine.render(request).unwrap(), FrameId(id));
        handles.wait(None).unwrap();
        handles.record("viewport complete");
        let dispatches = DISPATCHES.load(SeqCst) - start;
        let submit = SUBMIT.load(SeqCst);
        let requests = REQUESTS.load(SeqCst);
        eprintln!("frame={id} dispatches={dispatches} submit={submit} device_requests={requests}");
        assert!(dispatches > 0 && submit > last);
        assert_eq!(requests, 1);
        assert_eq!(engine.device().unwrap(), device);
        assert_eq!(&ui.queue, handles.queue());
    }
    transfer_controls(&handles);
}
