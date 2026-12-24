//! Shared GPU device, budgets and resource management.

// The workspace shader IR must be accepted by the patched wgpu API.
const _: fn(naga::Module) -> wgpu::ShaderSource<'static> =
    |module| wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(module));

use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::OnceLock,
    time::Duration,
};

mod preview;
pub use preview::Preview;

/// A snapshot of the four handles from one RenderState. Native wgpu IDs are
/// local to an Instance, so check the Instance as well as all three objects.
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
    AlreadyRegistered,
}

impl std::fmt::Display for Rejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GPU registration rejected: {self:?}")
    }
}
impl std::error::Error for Rejection {}

// For compact, process-local log labels only. All checks use wgpu Eq.
fn label<T: Hash>(value: &T) -> u64 {
    let mut hash = DefaultHasher::new();
    std::any::type_name::<T>().hash(&mut hash);
    value.hash(&mut hash);
    hash.finish()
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
        } else if self.device != candidate.device {
            Rejection::Device
        } else if self.queue != candidate.queue {
            Rejection::Queue
        } else {
            return Ok(());
        };
        self.record("expected");
        candidate.record("rejected");
        Err(mismatch)
    }

    pub fn wait(
        &self,
        submission_index: Option<wgpu::SubmissionIndex>,
    ) -> Result<(), wgpu::PollError> {
        self.device.poll(wgpu::PollType::Wait {
            submission_index,
            timeout: Some(Duration::from_secs(15)),
        })?;
        Ok(())
    }
}

/// Non-cloneable import right. CubeCL registers an Existing device for the
/// lifetime of the process, even if the last application handle is dropped.
pub struct Gpu(&'static Handles);

impl Gpu {
    pub fn register(handles: Handles) -> Result<Self, Rejection> {
        static OWNER: OnceLock<Handles> = OnceLock::new();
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
