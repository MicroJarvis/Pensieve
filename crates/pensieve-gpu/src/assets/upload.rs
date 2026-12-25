//! Unpublished writes on the registered queue. No device or buffer escapes.
use super::{
    AssetError, AssetId, Buffer, BufferDescriptor, BufferUsages, Gpu, Managed, Parameters, Table,
};
use crate::{Allocation, AllocationError, Handles, Reservation};
use pensieve_engine::PackedGaussians;
use pensieve_scene::AssetPoints;
use std::sync::Arc;
use wgpu::ErrorFilter;

pub struct HostPoints {
    points: AssetPoints,
    _charge: Allocation,
}

impl HostPoints {
    pub fn points(&self) -> &AssetPoints {
        &self.points
    }
}

/// Clones insert into the same table consulted by the scene manager.
#[derive(Clone)]
pub struct AssetStore {
    owner: &'static Handles,
    table: Table,
    host: crate::AllocationLedger,
}

impl Gpu {
    pub fn asset_store(&self) -> AssetStore {
        AssetStore {
            host: self.host.clone(),
            owner: self.handles,
            table: self.assets.parameters.clone(),
        }
    }
}

impl AssetStore {
    pub fn cpu_ledger(&self) -> &crate::AllocationLedger {
        &self.host
    }

    pub fn get(&self, id: AssetId) -> Option<Arc<HostPoints>> {
        let table = self.table.lock().unwrap();
        let p = table.get(&id)?;
        if p.retiring { None } else { p.host.clone() }
    }

    /// Admit one destination and one batch of transient queue writes together.
    pub fn begin(
        &self,
        id: AssetId,
        count: usize,
        k: usize,
        batch: usize,
    ) -> Result<PendingUpload, AssetError> {
        if self.table.lock().unwrap().contains_key(&id) {
            return Err(AssetError::Duplicate(id));
        }
        if count == 0
            || count > u32::MAX as usize
            || !matches!(k, 1 | 4 | 9 | 16 | 25)
            || batch == 0
        {
            return Err(AssetError::InvalidSize(count as u64));
        }
        let stride = (11 + 3 * k) as u64 * 4;
        let size = count as u64 * stride;
        let staging = batch.min(count) as u64 * stride;
        // Charge stable IDs, the reverse lookup with table slack, and both masks.
        let n = count as u64;
        let host = self
            .host
            .reserve(size + 64 * n + 8 * n.div_ceil(32))
            .map_err(AssetError::HostBudget)?;
        let mut reservation = Gpu::global_ledger()
            .unwrap()
            .reserve(size + staging)
            .map_err(|e| AssetError::Allocation(AllocationError::Budget(e)))?;
        let max = self.owner.device().limits().max_buffer_size;
        if size > max {
            return Err(AssetError::Upload(format!(
                "GPU requires {size} bytes, device buffer limit {max}. Reduce points or SH degree."
            )));
        }
        let empty = |width: usize| {
            let mut v = Vec::new();
            let length = count
                .checked_mul(width)
                .ok_or(AssetError::InvalidSize(size))?;
            v.try_reserve_exact(length)
                .map_err(|_| AssetError::Points(pensieve_scene::PointError::AllocationFailed))?;
            Ok::<_, AssetError>(v)
        };
        let model = PackedGaussians::from_parts(0, k, empty(10)?, empty(3 * k)?, empty(1)?)
            .map_err(|_| AssetError::InvalidSize(size))?;
        let scratch = Arc::new(reservation.split_off(staging));
        let buffer = Gpu::create_reserved(self.owner, reservation, Buffer::destroy, |device| {
            device.create_buffer(&BufferDescriptor {
                label: Some("PLY transforms, SH, opacity"),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
        .map_err(AssetError::Allocation)?;
        Ok(PendingUpload {
            store: self.clone(),
            buffer: Arc::new(buffer),
            id,
            count,
            k,
            batch,
            model,
            host,
            scratch,
        })
    }
}

pub struct PendingUpload {
    store: AssetStore,
    buffer: Arc<Managed<Buffer>>,
    scratch: Arc<Reservation>,
    id: AssetId,
    count: usize,
    k: usize,
    batch: usize,
    model: PackedGaussians,
    host: Reservation,
}

impl PendingUpload {
    /// Each batch has at most one submission in flight. A failed wait leaves
    /// both charges with the actual completion, never with a timeout.
    pub fn write(
        &mut self,
        rows: &PackedGaussians,
        submitted: impl FnOnce(),
    ) -> Result<(), AssetError> {
        if rows.sh_count() != self.k
            || rows.is_empty()
            || rows.len() > self.batch.min(self.count - self.model.len())
        {
            return Err(AssetError::InvalidSize(rows.len() as u64));
        }
        let owner = self.store.owner;
        let device = owner.device();
        let oom = device.push_error_scope(ErrorFilter::OutOfMemory);
        let internal = device.push_error_scope(ErrorFilter::Internal);
        let validation = device.push_error_scope(ErrorFilter::Validation);
        let n = self.count as u64;
        let i = self.model.len() as u64;
        let sh = self.k as u64 * 3;
        for (offset, values) in [
            (10 * i, rows.transforms()),
            (10 * n + sh * i, rows.sh()),
            ((10 + sh) * n + i, rows.opacity_logits()),
        ] {
            owner.queue().write_buffer(
                self.buffer.resource(),
                offset * 4,
                bytemuck::cast_slice(values),
            );
        }
        let hold = (self.buffer.clone(), self.scratch.clone());
        let command = device.create_command_encoder(&Default::default()).finish();
        let index = owner.submit_tracked(vec![command], move || drop(hold));
        submitted();
        let wait = owner.wait(Some(index));
        for scope in [validation, internal, oom] {
            if let Some(error) = pollster::block_on(scope.pop()) {
                return Err(AssetError::Allocation(AllocationError::Device(error)));
            }
        }
        wait.map_err(|e| AssetError::Upload(e.to_string()))?;
        self.model
            .append(rows)
            .map_err(|e| AssetError::Points(pensieve_scene::PointError::Layout(e)))
    }

    /// Only rows that were actually uploaded can receive IDs and be published.
    pub fn finish(self) -> Result<StagedAsset, AssetError> {
        if self.model.len() != self.count {
            return Err(AssetError::InvalidSize(self.model.len() as u64));
        }
        let points = AssetPoints::fresh(self.id, self.model).map_err(AssetError::Points)?;
        Ok(StagedAsset {
            table: self.store.table,
            buffer: self.buffer,
            points,
            host: self.host,
        })
    }
}

/// All decoding, queue waits, masks and indexing are complete before commit.
pub struct StagedAsset {
    table: Table,
    buffer: Arc<Managed<Buffer>>,
    points: AssetPoints,
    host: Reservation,
}

impl StagedAsset {
    pub fn publish(self) -> Result<pensieve_scene::PointVersion, AssetError> {
        let version = self.points.version();
        let mut table = self.table.lock().unwrap();
        if table.contains_key(&version.asset) {
            return Err(AssetError::Duplicate(version.asset));
        }
        table.insert(
            version.asset,
            Parameters {
                retiring: false,
                buffer: self.buffer,
                host: Some(Arc::new(HostPoints {
                    points: self.points,
                    _charge: self.host.commit(),
                })),
            },
        );
        Ok(version)
    }
}
