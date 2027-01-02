//! Shared GPU device, budgets and resource management.

const _: fn(naga::Module) -> wgpu::ShaderSource<'static> =
    |module| wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(module));

use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::{Arc, Mutex, OnceLock, Weak},
    time::Duration,
};

mod assets;
pub mod box_select;
pub mod color_select;
mod layout;
mod ledger;
mod managed;
pub mod opacity_select;
pub mod picking;
pub mod scheduling;
pub mod selection;
pub mod sphere_select;
mod world_select;
pub use assets::{
    AssetError, AssetPin, AssetStatus, AssetStore, Holder, Holders, HostPoints, PendingUpload,
    PlyStorage, StagedAsset,
};
pub use box_select::{BoxSelectError, BoxSelectQuery, BoxSelection};
pub use color_select::{
    ColorDistance, ColorSelectError, ColorSelectQuery, ColorSelection, ColorSpace, ReplayRecord,
    ShDegree, ShEvaluation,
};
pub use layout::GaussianLayout;
pub use ledger::{
    Allocation, AllocationBreakdown, AllocationKind, AllocationLedger, Budget, BudgetError,
    OverBudget, Reservation, ReservationError, Snapshot,
};
#[cfg(any(test, feature = "fault-injection"))]
pub use ledger::{AllocationFault, FaultScope};
pub use managed::{AllocationError, Managed, VIEWPORT_FORMAT, VIEWPORT_USAGE};
pub use opacity_select::{OpacityReplay, OpacitySelectError, OpacitySelectQuery, OpacitySelection};
pub use scheduling::{Dispatch, DispatchToken, Priority, Scheduler, Work};
pub use sphere_select::{SphereSelectError, SphereSelectQuery, SphereSelection};

pub type AssetReleaseHook = dyn Fn(pensieve_scene::AssetId) + Send + Sync + 'static;
static ASSET_RELEASE_HOOKS: OnceLock<Mutex<Vec<Weak<AssetReleaseHook>>>> = OnceLock::new();

fn asset_release_hooks() -> &'static Mutex<Vec<Weak<AssetReleaseHook>>> {
    ASSET_RELEASE_HOOKS.get_or_init(|| Mutex::new(Vec::new()))
}

/// A factory with no constructor accepting external adapters or instances.
pub struct Source {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
}

impl Source {
    pub async fn request(backends: wgpu::Backends) -> Result<Self, wgpu::RequestAdapterError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await?;
        Ok(Self { instance, adapter })
    }

    /// Only this request can construct a binding. Keep the returned pair together.
    pub async fn open(&self) -> Result<Handles, wgpu::RequestDeviceError> {
        let (device, queue) = self
            .adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Pensieve shared device"),
                // The native rasterizer needs more storage bindings than the
                // WebGPU default of eight, including in its first projection.
                #[cfg(feature = "compute-limits")]
                required_limits: self.adapter.limits(),
                #[cfg(feature = "compute-limits")]
                required_features: self.adapter.features()
                    & (wgpu::Features::SUBGROUP
                        | wgpu::Features::TIMESTAMP_QUERY
                        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
                        | wgpu::Features::SHADER_INT64
                        | wgpu::Features::SHADER_F16
                        | wgpu::Features::SHADER_FLOAT32_ATOMIC),
                ..Default::default()
            })
            .await?;
        Ok(Handles(Arc::new(Binding {
            instance: self.instance.clone(),
            adapter: self.adapter.clone(),
            device,
            queue,
        })))
    }
}

struct Binding {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

/// Cloning this capability shares all four objects. A raw wgpu handle, even
/// one with the same instance-local ID, cannot be imported as a capability.
///
/// ```compile_fail,E0615
/// fn mix(mut a: pensieve_gpu::Handles, b: pensieve_gpu::Handles) {
///     a.device = b.device().clone();
/// }
/// ```
/// ```compile_fail,E0615
/// fn mix(mut a: pensieve_gpu::Handles, b: pensieve_gpu::Handles) {
///     a.queue = b.queue().clone();
/// }
/// ```
#[derive(Clone)]
pub struct Handles(Arc<Binding>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    DifferentBinding,
    Device,
    Queue,
    AlreadyRegistered,
    Budget,
}

impl std::fmt::Display for Rejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GPU registration rejected: {self:?}")
    }
}
impl std::error::Error for Rejection {}

// Log labels only. The credential is the shared, immutable allocation.
fn label<T: Hash>(value: &T) -> u64 {
    let mut hash = DefaultHasher::new();
    std::any::type_name::<T>().hash(&mut hash);
    value.hash(&mut hash);
    hash.finish()
}

impl Handles {
    pub fn instance(&self) -> &wgpu::Instance {
        &self.0.instance
    }
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.0.adapter
    }
    pub fn device(&self) -> &wgpu::Device {
        &self.0.device
    }
    pub fn queue(&self) -> &wgpu::Queue {
        &self.0.queue
    }

    /// Read the platform allocator's current Metal byte count when the
    /// process is running on macOS. The Objective-C binding is safe at this
    /// call site and reports the same system device used by the Metal adapter.
    #[cfg(target_os = "macos")]
    pub fn current_allocated_size(&self) -> Option<u64> {
        use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
        MTLCreateSystemDefaultDevice().map(|device| device.currentAllocatedSize() as u64)
    }

    /// Use wgpu's backend allocator report on non-Metal platforms when one is
    /// available. An absent report remains unknown instead of becoming zero.
    #[cfg(not(target_os = "macos"))]
    pub fn current_allocated_size(&self) -> Option<u64> {
        self.device()
            .generate_allocator_report()
            .map(|report| report.total_reserved_bytes)
    }

    pub fn record(&self, event: &str) {
        eprintln!(
            "{event} binding={:p} instance={:x} adapter={:x} device={:x} queue={:x}",
            Arc::as_ptr(&self.0),
            label(self.instance()),
            label(self.adapter()),
            label(self.device()),
            label(self.queue())
        );
    }

    pub fn verify(&self, candidate: &Self) -> Result<(), Rejection> {
        if Arc::ptr_eq(&self.0, &candidate.0) {
            Ok(())
        } else {
            Err(Rejection::DifferentBinding)
        }
    }

    /// Accept only borrows from this immutable allocation. Callers clone
    /// Handles, never a detached wgpu wrapper, to retain the credential.
    pub fn verify_pair(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), Rejection> {
        if !std::ptr::eq(self.device(), device) {
            return Err(Rejection::Device);
        }
        if !std::ptr::eq(self.queue(), queue) {
            return Err(Rejection::Queue);
        }
        Ok(())
    }

    /// Bind a lifetime guard to this batch itself, including every command
    /// preceding the last one. Polling before submission cannot release it.
    pub fn submit_tracked(
        &self,
        commands: Vec<wgpu::CommandBuffer>,
        complete: impl FnOnce() + Send + 'static,
    ) -> wgpu::SubmissionIndex {
        commands
            .last()
            .expect("empty GPU batch")
            .on_submitted_work_done(complete);
        self.queue().submit(commands)
    }

    /// Synchronize submitted work only. Identity checks never touch the GPU.
    pub fn wait(
        &self,
        submission_index: Option<wgpu::SubmissionIndex>,
    ) -> Result<(), wgpu::PollError> {
        self.device().poll(wgpu::PollType::Wait {
            submission_index,
            timeout: Some(Duration::from_secs(15)),
        })?;
        Ok(())
    }
}

/// One import right for the process lifetime, matching CubeCL Existing.
/// Raw buffers, including same-device clones, cannot be registered as scalars.
/// ```compile_fail,E0599
/// fn bypass(gpu: &pensieve_gpu::Gpu, raw: &wgpu::Buffer) {
///     gpu.register_scalar(raw, 0);
/// }
/// ```
pub struct Gpu {
    handles: &'static Handles,
    assets: assets::AssetManager,
    host: AllocationLedger,
    picking: OnceLock<[wgpu::ComputePipeline; 2]>,
    scene_pipeline: OnceLock<wgpu::RenderPipeline>,
    rectangle: OnceLock<wgpu::ComputePipeline>,
    lasso: OnceLock<wgpu::ComputePipeline>,
    selection: OnceLock<wgpu::ComputePipeline>,
    box_select: OnceLock<wgpu::ComputePipeline>,
    sphere_select: OnceLock<wgpu::ComputePipeline>,
    color_select: OnceLock<wgpu::ComputePipeline>,
    pub(crate) opacity_select: OnceLock<wgpu::ComputePipeline>,
    highlights: OnceLock<wgpu::RenderPipeline>,
}

static OWNER: OnceLock<(Handles, AllocationLedger)> = OnceLock::new();
static HOST_OWNER: OnceLock<AllocationLedger> = OnceLock::new();

impl Gpu {
    /// Register a weak callback for transient caches owned by a higher-level
    /// renderer. The callback is notified after an asset is retired.
    pub fn register_asset_release_hook(&self, hook: Arc<AssetReleaseHook>) {
        asset_release_hooks()
            .lock()
            .unwrap()
            .push(Arc::downgrade(&hook));
    }

    pub(crate) fn notify_asset_release(id: pensieve_scene::AssetId) {
        let mut hooks = asset_release_hooks().lock().unwrap();
        hooks.retain(|weak| {
            let Some(hook) = weak.upgrade() else {
                return false;
            };
            hook(id);
            true
        });
    }

    pub fn register(handles: Handles) -> Result<Self, Rejection> {
        Self::register_with_budget(handles, Budget::default())
    }

    pub fn register_with_budget(handles: Handles, budget: Budget) -> Result<Self, Rejection> {
        Self::register_with_budgets(handles, budget, 4 << 30)
    }

    pub fn register_with_budgets(
        handles: Handles,
        budget: Budget,
        host_bytes: u64,
    ) -> Result<Self, Rejection> {
        // The tiny startup reservation must be representable before owner
        // registration, otherwise a failed start would poison the singleton.
        if budget.validate().is_err() {
            return Err(Rejection::Budget);
        }
        if let Err((other, _)) = OWNER.set((handles, AllocationLedger::new(budget))) {
            OWNER.get().unwrap().0.verify(&other)?;
            return Err(Rejection::AlreadyRegistered);
        }
        let host = AllocationLedger::host(host_bytes);
        HOST_OWNER
            .set(host.clone())
            .expect("host ledger must be registered with the GPU owner");
        let (owner, _) = OWNER.get().unwrap();
        owner.record("init registered GPU");
        eprintln!("adapter_info={:?}", owner.adapter().get_info());
        Ok(Self {
            handles: owner,
            assets: Default::default(),
            host,
            picking: OnceLock::new(),
            scene_pipeline: OnceLock::new(),
            rectangle: OnceLock::new(),
            lasso: OnceLock::new(),
            selection: OnceLock::new(),
            box_select: OnceLock::new(),
            sphere_select: OnceLock::new(),
            color_select: OnceLock::new(),
            opacity_select: OnceLock::new(),
            highlights: OnceLock::new(),
        })
    }

    /// Only the GPU owner may change the GPU quota. Host limits are independent.
    pub fn change_budget(&self, budget: Budget) -> Result<(), BudgetError> {
        self.ledger().change_budget(budget)
    }

    pub fn ledger(&self) -> &AllocationLedger {
        Self::global_ledger().expect("registered GPU")
    }

    #[cfg(any(test, feature = "fault-injection"))]
    pub fn fault_scope(&self) -> FaultScope {
        self.ledger().fault_scope()
    }

    pub fn global_ledger() -> Option<&'static AllocationLedger> {
        OWNER.get().map(|(_, ledger)| ledger)
    }

    pub fn global_cpu_ledger() -> Option<&'static AllocationLedger> {
        HOST_OWNER.get()
    }

    pub fn handles(&self) -> &Handles {
        self.handles
    }
}
