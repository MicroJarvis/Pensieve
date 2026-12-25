//! Instrument the actual CubeCL leases. Keep this outside the frame path in normal builds.
use super::direct::tensors;
use super::*;
use crate::display::{self, DISPATCHES, REQUESTS, SUBMIT};
use cubecl::wgpu::{AutoCompiler, WgpuServer};
use pensieve_gpu::Handles;
use std::{
    collections::{HashMap, HashSet},
    sync::{Mutex, atomic::Ordering::SeqCst},
};
use wgpu::Buffer;

type References = HashMap<glam::UVec2, Vec<[u8; 4]>>;

static REFERENCE: Mutex<Option<References>> = Mutex::new(None);

type Slice = (Buffer, u64, u64, usize);
// Share the post-step destinations with the isolated test without exposing
// backend resources through Engine or extending a CubeCL lease.
static CONTROL: Mutex<Option<([Slice; 3], Vec<f32>)>> = Mutex::new(None);

pub(super) struct Allocations {
    slices: [Slice; 3],
    observed: HashSet<usize>,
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
    let slices = bindings(tensors(model), device);
    *REFERENCE.lock().unwrap() = Some(
        [uvec2(32, 32), uvec2(17, 13), uvec2(65, 31)]
            .map(|size| (size, reference(model, device, size)))
            .into(),
    );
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

fn bindings(input: [CubeTensor; 3], device: &CubeDevice) -> [Slice; 3] {
    input.map(|t| {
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
        input: [CubeTensor; 3],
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

// Diagnostic-only differentiable oracle, before any display phases.
fn reference(model: &Splats, device: &CubeDevice, size: glam::UVec2) -> Vec<[u8; 4]> {
    let out = pollster::block_on(brush_render::bwd::render_splats(
        model.clone(),
        &camera(),
        size,
        Vec3::ZERO,
    ));
    assert_eq!(out.num_visible, 4);
    assert_eq!(out.img.dims(), [size.y as usize, size.x as usize, 4]);
    assert!(out.img.is_tracked());
    if size == uvec2(SIDE, SIDE) {
        let grads = out.img.clone().sum().backward();
        let sh = model.sh_coeffs.val().grad(&grads).unwrap();
        let norm: f32 = sh.abs().sum().into_scalar();
        eprintln!("viewport SH gradient L1={norm}");
        assert!(norm.is_finite() && norm > 0.);
    }
    let image = resolve_to_cube_float(out.img.inner());
    assert_eq!(&image.device, device);
    assert_eq!(image.client.service_id(), device.client().service_id());
    let rgba = read(&image);
    assert_eq!(rgba.len(), (size.x * size.y * 4) as usize);
    let red: Vec<_> = rgba.iter().step_by(4).copied().collect();
    let min = red.iter().copied().fold(f32::INFINITY, f32::min);
    let max = red.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let covered = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] > 0.01)
        .count();
    eprintln!(
        "reference size={size:?} red_min={min} red_max={max} alpha_gt_0.01={covered} rgba={rgba:?}"
    );
    assert!(max - min > 0.1 && (1..rgba.len() / 4).contains(&covered));
    assert!(rgba.iter().all(|v| (0.0..=1.0001).contains(v)));
    rgba.as_chunks::<4>()
        .0
        .iter()
        .map(|p| p.map(|x| (x * 255.).round() as u8))
        .collect()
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
    let (handles, ui, gpu) = display::setup();
    let (mut engine, preview) = crate::attach(gpu).unwrap();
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
    let reference = REFERENCE.lock().unwrap().take().unwrap();
    for id in 1..=6 {
        let size = [uvec2(32, 32), uvec2(17, 13), uvec2(65, 31)][(id as usize - 1) % 3];
        request.width = size.x.try_into().unwrap();
        request.height = size.y.try_into().unwrap();
        transfer_phase(id);
        let start = DISPATCHES.load(SeqCst);
        let last = SUBMIT.load(SeqCst);
        let screen = display::Screen::begin(&handles, id, "model", size, 1, id > 3);
        assert_eq!(engine.render(request).unwrap(), FrameId(id));
        handles.wait(None).unwrap();
        assert!(preview.take_frame(FrameId(id + 1)).is_none());
        let image = preview.take_frame(FrameId(id)).unwrap();
        assert!(preview.take_frame(FrameId(id)).is_none());
        assert_eq!((image.generation(), image.slot(), image.id()), (id, 0, id));
        let (texture, submit) = pensieve_ui::sample_viewport(image, &ui, |renderer, texture| {
            screen.encode(&handles, renderer, texture)
        });
        handles.record(&format!(
            "display submit={submit:?} image={texture:?} present=false"
        ));
        handles.wait(Some(submit)).unwrap();
        eprintln!("display end frame={id} complete sampled={texture:?}");
        screen.verify(&handles, &reference[&size]);
        // End this extent explicitly to include retirement in each capture.
        preview.suspend();
        assert!(ui.renderer.read().texture(&texture).is_none());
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

#[test]
fn buffered_training() {
    if std::env::var_os("PENSIEVE_BUFFER_TRAINING_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "training::probe::buffered_training",
                "--nocapture",
            ])
            .env("PENSIEVE_BUFFER_TRAINING_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let (handles, ui, gpu) = display::setup();
    let ledger = gpu.ledger().clone();
    let (mut engine, preview) = crate::attach(gpu).unwrap();
    let size = uvec2(17, 13);
    let request = RenderRequest {
        revision: engine.train_step(SYNTHETIC_SAMPLE).unwrap(),
        width: size.x.try_into().unwrap(),
        height: size.y.try_into().unwrap(),
    };
    let reference = REFERENCE.lock().unwrap().take().unwrap();
    assert_eq!(engine.render(request), Ok(FrameId(1)));
    handles.wait(None).unwrap();
    let first = preview.take_latest().unwrap();
    let baseline = ledger.snapshot();
    assert_eq!(baseline.active, 60 + 2 * 17 * 13 * 4);
    for id in 2..=9 {
        assert_eq!(engine.render(request), Ok(FrameId(id)));
        handles.wait(None).unwrap();
        assert!(preview.take_latest().is_none());
        assert_eq!(ledger.snapshot(), baseline);
    }
    let sample = |frame: pensieve_viewport::ReadFrame| {
        let screen = display::Screen::buffered(&handles, &frame, "slow_model", size);
        let (image, index) = pensieve_ui::sample_viewport(frame, &ui, |renderer, texture| {
            screen.encode(&handles, renderer, texture)
        });
        handles.record(&format!(
            "slow model submit={index:?} image={image:?} present=false"
        ));
        handles.wait(Some(index)).unwrap();
        screen.verify(&handles, &reference[&size]);
        image
    };
    assert_eq!((first.id(), first.slot()), (1, 0));
    let a = sample(first);
    let latest = preview.take_latest().unwrap();
    assert_eq!((latest.id(), latest.slot()), (9, 1));
    let b = sample(latest);
    assert_ne!(a, b);
    assert!(preview.take_latest().is_none());
    drop(preview);
    for id in [a, b] {
        assert!(ui.renderer.read().texture(&id).is_none());
    }
    assert_eq!(engine.render(request), Err(EngineError::InvalidOutput));
    assert_eq!(
        (ledger.snapshot().active, ledger.snapshot().reserved),
        (0, 0)
    );
    eprintln!("slow model retired ledger={:?}", ledger.snapshot());
}

#[path = "../../../../benchmarks/resident.rs"]
mod evidence;

#[path = "../../../../benchmarks/yield_scheduling.rs"]
mod replay;
