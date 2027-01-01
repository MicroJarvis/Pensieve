#[cfg(any(test, feature = "fault-injection"))]
use crate::AllocationFault;
use crate::{Allocation, AllocationKind, Gpu, OverBudget};
use wgpu::{Buffer, BufferDescriptor, ErrorFilter, Texture, TextureDescriptor};

#[derive(Debug)]
pub enum AllocationError {
    Budget(OverBudget),
    Overflow,
    #[cfg(any(test, feature = "fault-injection"))]
    Injected(AllocationFault),
    Device(wgpu::Error),
}

impl std::fmt::Display for AllocationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Budget(e) => e.fmt(f),
            Self::Overflow => f.write_str("GPU size or allocation counter overflow"),
            #[cfg(any(test, feature = "fault-injection"))]
            Self::Injected(fault) => write!(f, "injected GPU fault: {fault:?}"),
            Self::Device(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for AllocationError {}

/// Keep the owner until all uses (including submitted GPU work) have finished.
/// On retirement, destroy the resource before releasing the charge so even
/// detached wgpu clones cannot be used to keep the allocation live.
pub struct Managed<T> {
    resource: T,
    destroy: fn(&T),
    _allocation: Allocation,
}

impl<T> Drop for Managed<T> {
    fn drop(&mut self) {
        (self.destroy)(&self.resource);
    }
}

impl<T> Managed<T> {
    pub fn resource(&self) -> &T {
        &self.resource
    }
}

/// Gamma-encoded, premultiplied RGBA. No copy capabilities on display images.
pub const VIEWPORT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const VIEWPORT_USAGE: wgpu::TextureUsages =
    wgpu::TextureUsages::RENDER_ATTACHMENT.union(wgpu::TextureUsages::TEXTURE_BINDING);

impl Gpu {
    fn create<T>(
        &self,
        bytes: u64,
        destroy: fn(&T),
        create: impl FnOnce(&wgpu::Device) -> T,
    ) -> Result<Managed<T>, AllocationError> {
        self.create_kind(AllocationKind::Unknown, bytes, destroy, create)
    }

    fn create_kind<T>(
        &self,
        kind: AllocationKind,
        bytes: u64,
        destroy: fn(&T),
        create: impl FnOnce(&wgpu::Device) -> T,
    ) -> Result<Managed<T>, AllocationError> {
        let pending = self
            .ledger()
            .reserve_kind(kind, bytes)
            .map_err(AllocationError::Budget)?;
        Self::create_reserved(self.handles(), pending, destroy, create)
    }

    pub(crate) fn create_reserved<T>(
        handles: &crate::Handles,
        pending: crate::Reservation,
        destroy: fn(&T),
        create: impl FnOnce(&wgpu::Device) -> T,
    ) -> Result<Managed<T>, AllocationError> {
        #[cfg(any(test, feature = "fault-injection"))]
        {
            let kind = pending.kind();
            if let Some(fault) = Gpu::global_ledger()
                .expect("registered GPU")
                .take_fault(kind)
            {
                return Err(AllocationError::Injected(fault));
            }
        }
        let device = handles.device();
        // Native wgpu scopes are per thread. Invalid placeholder handles must
        // never escape or be committed as live allocations.
        let oom = device.push_error_scope(ErrorFilter::OutOfMemory);
        let internal = device.push_error_scope(ErrorFilter::Internal);
        let validation = device.push_error_scope(ErrorFilter::Validation);
        Self::global_ledger()
            .expect("registered GPU")
            .count_create()?;
        let resource = create(device);
        for scope in [validation, internal, oom] {
            if let Some(error) = pollster::block_on(scope.pop()) {
                return Err(AllocationError::Device(error));
            }
        }
        Ok(Managed {
            resource,
            destroy,
            _allocation: pending.commit(),
        })
    }

    pub fn create_buffer(
        &self,
        desc: &BufferDescriptor<'_>,
    ) -> Result<Managed<Buffer>, AllocationError> {
        self.create(desc.size, Buffer::destroy, |device| {
            device.create_buffer(desc)
        })
    }

    /// Create a buffer while retaining the producer's ledger class.
    pub fn create_buffer_kind(
        &self,
        kind: AllocationKind,
        desc: &BufferDescriptor<'_>,
    ) -> Result<Managed<Buffer>, AllocationError> {
        self.create_kind(kind, desc.size, Buffer::destroy, |device| {
            device.create_buffer(desc)
        })
    }

    /// One RGBA8 attachment, one layer, one mip, one sample.
    pub fn create_target(
        &self,
        width: u32,
        height: u32,
    ) -> Result<Managed<Texture>, AllocationError> {
        self.rgba_target(width, height, VIEWPORT_USAGE)
    }

    /// Create a viewport texture from an admission made by its owner. This is
    /// used when a double-buffer generation admits both attachments together,
    /// so a failed replacement can leave the prior generation untouched.
    pub fn create_target_reserved(
        &self,
        width: u32,
        height: u32,
        pending: crate::Reservation,
    ) -> Result<Managed<Texture>, AllocationError> {
        let desc = TextureDescriptor {
            label: Some("Pensieve RGBA8"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: VIEWPORT_FORMAT,
            usage: VIEWPORT_USAGE,
            view_formats: &[],
        };
        Self::create_reserved(self.handles(), pending, Texture::destroy, |device| {
            device.create_texture(&desc)
        })
    }

    /// Separate offline attachment. Display slots never acquire COPY_SRC.
    pub fn create_export_target(
        &self,
        width: u32,
        height: u32,
    ) -> Result<Managed<Texture>, AllocationError> {
        self.rgba_target(
            width,
            height,
            VIEWPORT_USAGE | wgpu::TextureUsages::COPY_SRC,
        )
    }

    fn rgba_target(
        &self,
        width: u32,
        height: u32,
        usage: wgpu::TextureUsages,
    ) -> Result<Managed<Texture>, AllocationError> {
        let bytes = (u64::from(width) * u64::from(height))
            .checked_mul(4)
            .ok_or(AllocationError::Overflow)?;
        let desc = TextureDescriptor {
            label: Some("Pensieve RGBA8"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: VIEWPORT_FORMAT,
            usage,
            view_formats: &[],
        };
        self.create_kind(
            AllocationKind::Textures,
            bytes,
            Texture::destroy,
            |device| device.create_texture(&desc),
        )
    }

    /// Create a texture while retaining the producer's ledger class.
    pub fn create_texture_kind(
        &self,
        kind: AllocationKind,
        desc: &TextureDescriptor<'_>,
    ) -> Result<Managed<Texture>, AllocationError> {
        let bytes = (u64::from(desc.size.width)
            * u64::from(desc.size.height)
            * u64::from(desc.size.depth_or_array_layers))
        .checked_mul(4)
        .ok_or(AllocationError::Overflow)?;
        self.create_kind(kind, bytes, Texture::destroy, |device| {
            device.create_texture(desc)
        })
    }
}
