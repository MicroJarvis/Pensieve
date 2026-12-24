//! Shared GPU device, budgets and resource management.

// The workspace shader IR must be accepted by the patched wgpu API.
const _: fn(naga::Module) -> wgpu::ShaderSource<'static> =
    |module| wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(module));

use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::{OnceLock, mpsc},
    thread,
    time::Duration,
};

mod preview;
pub use preview::Preview;

/// Untrusted snapshot. The Instance and Adapter come from eframe. Neither
/// their presence nor a matching local wgpu ID authenticates the other fields.
#[derive(Clone)]
pub struct Handles {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Rejection {
    Instance,
    Adapter,
    Device,
    Queue,
    Unpaired,
    PollFailed,
    AlreadyRegistered,
}

impl std::fmt::Display for Rejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GPU registration rejected: {self:?}")
    }
}
impl std::error::Error for Rejection {}

// For compact log labels only. Local IDs can repeat across Instances.
fn label<T: Hash>(value: &T) -> u64 {
    let mut hash = DefaultHasher::new();
    std::any::type_name::<T>().hash(&mut hash);
    value.hash(&mut hash);
    hash.finish()
}

// Native wgpu-core fires a queue's deferred callbacks synchronously on the
// polling thread (device/global.rs, device/life.rs). Each marker is one-shot.
// A concurrent CubeCL poll on another thread cannot supply our proof. This
// probe assumes serialized, non-reentrant polling on the Studio thread.
fn witnessed_by(
    queue: &wgpu::Queue,
    poll: impl Fn() -> Result<(), wgpu::PollError>,
) -> Result<bool, Rejection> {
    // Drain earlier callbacks before arming the marker. An old callback
    // could itself poll a different device on this very thread.
    poll().map_err(|_| Rejection::PollFailed)?;
    for _ in 0..3 {
        let (sender, receiver) = mpsc::sync_channel(1);
        queue.on_submitted_work_done(move || {
            let _ = sender.send(thread::current().id());
        });
        poll().map_err(|_| Rejection::PollFailed)?;
        match receiver.try_recv() {
            Ok(id) if id == thread::current().id() => return Ok(true),
            Ok(_) => continue,
            Err(_) => return Ok(false),
        }
    }
    Err(Rejection::PollFailed)
}

fn paired(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<bool, Rejection> {
    witnessed_by(queue, || wait(device, None))
}

fn wait(
    device: &wgpu::Device,
    submission_index: Option<wgpu::SubmissionIndex>,
) -> Result<(), wgpu::PollError> {
    device.poll(wgpu::PollType::Wait {
        submission_index,
        timeout: Some(Duration::from_secs(15)),
    })?;
    Ok(())
}

impl Handles {
    pub fn record(&self, event: &str) {
        eprintln!(
            "{event} instance={:x} adapter={:x} device={:x} queue={:x}",
            label(&self.instance),
            label(&self.adapter),
            label(&self.device),
            label(&self.queue)
        );
    }

    pub fn verify(&self, candidate: &Self) -> Result<(), Rejection> {
        let mismatch = if self.instance != candidate.instance {
            Rejection::Instance
        } else if self.adapter != candidate.adapter {
            Rejection::Adapter
        } else {
            return self.verify_pair(&candidate.device, &candidate.queue);
        };
        self.record("expected");
        candidate.record("rejected");
        Err(mismatch)
    }

    /// Cross-check each borrowed handle against the *other* trusted handle.
    /// Checking the candidate pair against itself would accept an entirely
    /// different GPU. Native wgpu exposes one queue per device.
    pub fn verify_pair(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), Rejection> {
        if self.device != *device || !paired(device, &self.queue)? {
            return Err(Rejection::Device);
        }
        if self.queue != *queue || !paired(&self.device, queue)? {
            return Err(Rejection::Queue);
        }
        Ok(())
    }

    pub fn wait(
        &self,
        submission_index: Option<wgpu::SubmissionIndex>,
    ) -> Result<(), wgpu::PollError> {
        wait(&self.device, submission_index)
    }
}

/// Non-cloneable import right. CubeCL registers an Existing device for the
/// lifetime of the process, even if the last application handle is dropped.
pub struct Gpu(&'static Handles);

impl Gpu {
    pub fn register(handles: Handles) -> Result<Self, Rejection> {
        static OWNER: OnceLock<Handles> = OnceLock::new();
        if let Some(owner) = OWNER.get() {
            owner.verify(&handles)?;
            return Err(Rejection::AlreadyRegistered);
        }
        // A failed first import must leave the registration slot untouched.
        // At this point there is no trusted device to attribute a mismatch to.
        if !paired(&handles.device, &handles.queue)? {
            return Err(Rejection::Unpaired);
        }
        // A consistency check only. Identical adapter metadata does not
        // identify a Device or a Queue across Instances.
        if handles.device.adapter_info() != handles.adapter.get_info() {
            return Err(Rejection::Adapter);
        }
        // The device is now idle. Verify even a coherent foreign pair against
        // eframe's Instance, without blocking on unrelated devices.
        if !witnessed_by(&handles.queue, || {
            handles.instance.poll_all(false);
            Ok(())
        })? {
            return Err(Rejection::Instance);
        }
        if let Err(other) = OWNER.set(handles) {
            OWNER.get().unwrap().verify(&other)?;
            return Err(Rejection::AlreadyRegistered);
        }
        let owner = OWNER.get().unwrap();
        owner.record("init owner=eframe");
        eprintln!("adapter_info={:?}", owner.adapter.get_info());
        Ok(Self(owner))
    }

    pub fn handles(&self) -> &Handles {
        self.0
    }
}
