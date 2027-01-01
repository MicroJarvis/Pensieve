#[cfg(any(test, feature = "fault-injection"))]
use crate::AllocationFault;
use crate::{Allocation, AllocationKind, AllocationLedger, Gpu, OverBudget, Reservation};
use wgpu::{Buffer, BufferDescriptor, ErrorFilter, Texture, TextureDescriptor};

#[derive(Debug)]
pub enum AllocationError {
    Budget(OverBudget),
    Overflow,
    ReservationLedger,
    ReservationBytes {
        requested: u64,
        available: u64,
    },
    ReservationKind {
        expected: AllocationKind,
        actual: AllocationKind,
    },
    #[cfg(any(test, feature = "fault-injection"))]
    Injected(AllocationFault),
    Device(wgpu::Error),
}

impl std::fmt::Display for AllocationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Budget(e) => e.fmt(f),
            Self::Overflow => f.write_str("GPU size or allocation counter overflow"),
            Self::ReservationLedger => f.write_str("reservation belongs to a different GPU ledger"),
            Self::ReservationBytes {
                requested,
                available,
            } => write!(
                f,
                "reservation covers {available} bytes but texture requires {requested} bytes"
            ),
            Self::ReservationKind { expected, actual } => write!(
                f,
                "reservation kind {actual} is invalid for a {expected} texture"
            ),
            #[cfg(any(test, feature = "fault-injection"))]
            Self::Injected(AllocationFault::Allocation) => {
                f.write_str("injected GPU allocation failure")
            }
            #[cfg(any(test, feature = "fault-injection"))]
            Self::Injected(AllocationFault::DeviceLost) => {
                f.write_str("GPU device lost, reopen the project or restart the GPU session")
            }
            Self::Device(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for AllocationError {}

impl AllocationError {
    /// Synthetic device-loss faults retain their explicit recovery branch at
    /// every caller, while production builds have no injected variant.
    pub fn is_device_lost(&self) -> bool {
        #[cfg(any(test, feature = "fault-injection"))]
        {
            matches!(self, Self::Injected(AllocationFault::DeviceLost))
        }
        #[cfg(not(any(test, feature = "fault-injection")))]
        {
            false
        }
    }
}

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
        let pending = consume_scoped_fault(pending)?;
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
        let bytes = target_bytes(width, height)?;
        let pending = validate_target_reservation(self.ledger(), pending, bytes)?;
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
        let bytes = target_bytes(width, height)?;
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

#[cfg(any(test, feature = "fault-injection"))]
fn consume_scoped_fault(mut pending: Reservation) -> Result<Reservation, AllocationError> {
    if let Some(fault) = pending.take_fault() {
        return Err(AllocationError::Injected(fault));
    }
    Ok(pending)
}

#[cfg(not(any(test, feature = "fault-injection")))]
fn consume_scoped_fault(pending: Reservation) -> Result<Reservation, AllocationError> {
    Ok(pending)
}

fn target_bytes(width: u32, height: u32) -> Result<u64, AllocationError> {
    (u64::from(width) * u64::from(height))
        .checked_mul(4)
        .ok_or(AllocationError::Overflow)
}

fn validate_target_reservation(
    ledger: &AllocationLedger,
    mut pending: Reservation,
    bytes: u64,
) -> Result<Reservation, AllocationError> {
    if !pending.matches_ledger(ledger) {
        return Err(AllocationError::ReservationLedger);
    }
    if pending.kind() != AllocationKind::Textures {
        return Err(AllocationError::ReservationKind {
            expected: AllocationKind::Textures,
            actual: pending.kind(),
        });
    }
    if pending.bytes() < bytes {
        return Err(AllocationError::ReservationBytes {
            requested: bytes,
            available: pending.bytes(),
        });
    }
    if pending.bytes() == bytes {
        return Ok(pending);
    }
    let exact = pending.split_off(bytes);
    drop(pending);
    Ok(exact)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Budget;

    fn ledger() -> AllocationLedger {
        AllocationLedger::new(Budget::Custom(1024))
    }

    #[test]
    fn target_reservation_rejects_foreign_ledger() {
        let owner = ledger();
        let foreign = ledger();
        let pending = foreign.reserve_kind(AllocationKind::Textures, 64).unwrap();
        assert!(matches!(
            validate_target_reservation(&owner, pending, 64),
            Err(AllocationError::ReservationLedger)
        ));
        assert_eq!(foreign.snapshot().reserved, 0);
    }

    #[test]
    fn target_reservation_rejects_short_reservation() {
        let owner = ledger();
        let pending = owner.reserve_kind(AllocationKind::Textures, 63).unwrap();
        assert!(matches!(
            validate_target_reservation(&owner, pending, 64),
            Err(AllocationError::ReservationBytes {
                requested: 64,
                available: 63,
            })
        ));
        assert_eq!(owner.snapshot().reserved, 0);
    }

    #[test]
    fn target_reservation_rejects_wrong_kind() {
        let owner = ledger();
        let pending = owner.reserve_kind(AllocationKind::Sorting, 64).unwrap();
        assert!(matches!(
            validate_target_reservation(&owner, pending, 64),
            Err(AllocationError::ReservationKind {
                expected: AllocationKind::Textures,
                actual: AllocationKind::Sorting,
            })
        ));
        assert_eq!(owner.snapshot().reserved, 0);
    }

    #[test]
    fn target_reservation_accepts_and_trims_texture_charge() {
        let owner = ledger();
        let pending = owner.reserve_kind(AllocationKind::Textures, 96).unwrap();
        let exact = validate_target_reservation(&owner, pending, 64).unwrap();
        assert_eq!(exact.bytes(), 64);
        assert_eq!(owner.snapshot().reserved, 64);
        drop(exact);
        assert_eq!(owner.snapshot().reserved, 0);
    }

    #[test]
    fn device_lost_error_requests_reopen() {
        assert!(
            AllocationError::Injected(AllocationFault::DeviceLost)
                .to_string()
                .contains("reopen")
        );
    }
}
