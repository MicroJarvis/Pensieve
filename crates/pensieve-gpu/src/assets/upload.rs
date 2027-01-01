//! Unpublished writes on the registered queue. No device or buffer escapes.
use super::{
    AssetError, AssetId, Buffer, BufferDescriptor, BufferUsages, Gpu, Parameters, PlyStorage,
    Storage, Table,
};
use super::{AssetPin, Holder};
use crate::{Allocation, AllocationError, AllocationKind, Handles, Reservation};
use pensieve_engine::PackedGaussians;
use pensieve_scene::{AssetPoints, EditMasks, MergeMap, PointError, PointSnapshot};
use std::sync::{
    Arc, Weak,
    atomic::{AtomicU64, Ordering},
};
use wgpu::ErrorFilter;

static HOST_SOURCES: AtomicU64 = AtomicU64::new(0);

pub struct HostPoints {
    table: Weak<super::Catalog>,
    points: AssetPoints,
    _charge: Allocation,
    merge: Option<(MergeMap, Allocation)>,
}

impl HostPoints {
    pub fn merge_map(&self) -> Option<&MergeMap> {
        self.merge.as_ref().map(|(map, _)| map)
    }

    pub fn pin(&self, holder: Holder) -> Result<AssetPin, AssetError> {
        let id = self.points.version().asset;
        let table = self.table.upgrade().ok_or(AssetError::Missing(id))?;
        let guard = table.lock().unwrap();
        let p = guard.get(&id).ok_or(AssetError::Missing(id))?;
        if p.retiring || !p.host.as_deref().is_some_and(|h| std::ptr::eq(h, self)) {
            return Err(AssetError::Missing(id));
        }
        Ok(AssetPin {
            _token: p.tokens[holder as usize].clone(),
        })
    }

    pub fn points(&self) -> &AssetPoints {
        &self.points
    }
}

type Factory = dyn Fn(usize, usize) -> Result<Box<dyn PlyStorage>, AssetError> + Send + Sync;

/// Clones insert into the same table consulted by the scene manager.
#[derive(Clone)]
pub struct AssetStore {
    owner: &'static Handles,
    table: Table,
    host: crate::AllocationLedger,
    factory: Option<Arc<Factory>>,
}

impl Gpu {
    pub fn asset_store(&self) -> AssetStore {
        AssetStore {
            host: self.host.clone(),
            factory: None,
            owner: self.handles,
            table: self.assets.parameters.clone(),
        }
    }
}

impl AssetStore {
    /// Successful host parameter set allocations, including unpublished uploads.
    pub fn source_allocations(&self) -> u64 {
        HOST_SOURCES.load(Ordering::Relaxed)
    }

    /// Select an adapter destination before starting a job. The packed
    /// fallback and adapter path share admission, batching and publication.
    pub fn with_storage(
        mut self,
        factory: impl Fn(usize, usize) -> Result<Box<dyn PlyStorage>, AssetError>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.factory = Some(Arc::new(factory));
        self
    }
    pub fn cpu_ledger(&self) -> &crate::AllocationLedger {
        &self.host
    }

    pub fn get(&self, id: AssetId) -> Option<Arc<HostPoints>> {
        let table = self.table.lock().unwrap();
        let p = table.get(&id)?;
        if p.retiring { None } else { p.host.clone() }
    }

    /// Drop detached, unpinned uploads before a background admission retry.
    /// Scene-owned assets never set `detached`, and in-flight submissions keep
    /// their storage alive through `pending`.
    pub fn reclaim_for_admission(&self) -> usize {
        let mut table = self.table.lock().unwrap();
        let before = table.len();
        table.retain(|_, p| {
            let reclaim = p.detached && p.holders().total() == 0 && p.pending() == 0;
            !reclaim
        });
        before - table.len()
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
        let order_bytes = if self.factory.is_some() { n * 4 } else { 0 };
        let host = self
            .host
            .reserve_kind(
                AllocationKind::Parameters,
                size + 64 * n + 8 * n.div_ceil(32) + order_bytes,
            )
            .map_err(AssetError::HostBudget)?;
        let mut reservation = Gpu::global_ledger().unwrap().reserve_model_kind(
            AllocationKind::Parameters,
            size + staging,
            n,
        )?;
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
        let mut host = host;
        let order = host.split_off_kind(order_bytes, AllocationKind::Parameters);
        let scratch = Arc::new(reservation.split_off_kind(staging, AllocationKind::SaveStaging));
        #[cfg(any(test, feature = "fault-injection"))]
        if let Some(fault) = Gpu::global_ledger()
            .expect("registered GPU")
            .take_fault(AllocationKind::SaveStaging)
        {
            return Err(AssetError::Allocation(AllocationError::Injected(fault)));
        }
        let buffer = if let Some(factory) = &self.factory {
            #[cfg(any(test, feature = "fault-injection"))]
            if let Some(fault) = Gpu::global_ledger()
                .expect("registered GPU")
                .take_fault(AllocationKind::Parameters)
            {
                return Err(AssetError::Allocation(AllocationError::Injected(fault)));
            }
            Storage::Adapter {
                data: factory(count, k)?,
                bytes: size,
                _charge: reservation.commit(),
            }
        } else {
            Storage::Packed(
                Gpu::create_reserved(self.owner, reservation, Buffer::destroy, |device| {
                    device.create_buffer(&BufferDescriptor {
                        label: Some("PLY transforms, SH, opacity"),
                        size,
                        usage: BufferUsages::STORAGE
                            | BufferUsages::COPY_SRC
                            | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                })
                .map_err(AssetError::Allocation)?,
            )
        };
        HOST_SOURCES.fetch_add(1, Ordering::Relaxed);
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
            _order: order,
        })
    }
}

pub struct PendingUpload {
    store: AssetStore,
    buffer: Arc<Storage>,
    scratch: Arc<Reservation>,
    _order: Reservation,
    id: AssetId,
    count: usize,
    k: usize,
    batch: usize,
    model: PackedGaussians,
    host: Reservation,
}

impl PendingUpload {
    pub fn batch_size(&self) -> usize {
        self.batch
    }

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
        let fields =
            [rows.transforms(), rows.sh(), rows.opacity_logits()].map(bytemuck::cast_slice);
        let result = match &*self.buffer {
            Storage::Packed(buffer) => {
                for (offset, bytes) in [10 * i, 10 * n + sh * i, (10 + sh) * n + i]
                    .into_iter()
                    .zip(fields)
                {
                    owner
                        .queue()
                        .write_buffer(buffer.resource(), offset * 4, bytes);
                }
                Ok(())
            }
            Storage::Adapter { data, .. } => data.write(owner, i as usize, fields),
        };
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
        result?;
        self.model
            .append(rows)
            .map_err(|e| AssetError::Points(pensieve_scene::PointError::Layout(e)))
    }

    /// Only rows that were actually uploaded can receive IDs and be published.
    pub fn finish(self) -> Result<StagedAsset, AssetError> {
        self.finish_at(0)
    }

    /// Preserve the training step in the published point version.
    pub fn finish_at(self, step: u32) -> Result<StagedAsset, AssetError> {
        self.finish_points(|id, model| AssetPoints::trained(id, model, step))
    }

    /// Restore a disk snapshot after the GPU upload has completed. This keeps
    /// the persisted point version, stable IDs, masks and last-issued
    /// watermark intact while still using the normal staged publication path.
    pub fn finish_snapshot(self, snapshot: PointSnapshot) -> Result<StagedAsset, AssetError> {
        if snapshot.version.asset != self.id
            || snapshot.parameters.len() != self.count
            || snapshot.parameters.sh_count() != self.k
        {
            return Err(AssetError::InvalidSize(self.count as u64));
        }
        self.finish_points(|_, model| {
            let mut snapshot = snapshot;
            snapshot.parameters = model;
            AssetPoints::restore(snapshot)
        })
    }

    /// Import original editing masks with a fresh asset. Validate the row
    /// count before publication and keep the initial history in sync.
    pub fn finish_with_masks(self, masks: EditMasks) -> Result<StagedAsset, AssetError> {
        self.finish_points(|id, model| AssetPoints::new(id, model, masks, 0))
    }

    /// Charge provenance for exactly the lifetime of the published host.
    pub fn finish_merged(self, map: MergeMap) -> Result<StagedAsset, AssetError> {
        if map.count() != self.count {
            return Err(AssetError::InvalidSize(self.count as u64));
        }
        let charge = self
            .store
            .host
            .reserve_kind(AllocationKind::SaveStaging, map.storage_bytes() as u64)
            .map_err(AssetError::HostBudget)?;
        let masks =
            EditMasks::new(self.count).map_err(|e| AssetError::Points(PointError::Masks(e)))?;
        let mut asset =
            self.finish_points(|id, model| AssetPoints::new(id, model, masks, map.retired()))?;
        asset.merge = Some((map, charge));
        Ok(asset)
    }

    fn finish_points(
        self,
        build: impl FnOnce(AssetId, PackedGaussians) -> Result<AssetPoints, PointError>,
    ) -> Result<StagedAsset, AssetError> {
        if self.model.len() != self.count {
            return Err(AssetError::InvalidSize(self.model.len() as u64));
        }
        if let Storage::Adapter { data, .. } = &*self.buffer {
            data.finish(&self.model)?;
        }
        let points = build(self.id, self.model).map_err(AssetError::Points)?;
        Ok(StagedAsset {
            merge: None,
            table: self.store.table,
            buffer: self.buffer,
            points,
            host: self.host,
        })
    }
}

/// All decoding, queue waits, masks and indexing are complete before commit.
pub struct StagedAsset {
    merge: Option<(MergeMap, Reservation)>,
    table: Table,
    buffer: Arc<Storage>,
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
                detached: false,
                tokens: Default::default(),
                retiring: false,
                buffer: self.buffer,
                host: Some(Arc::new(HostPoints {
                    table: Arc::downgrade(&self.table),
                    points: self.points,
                    merge: self.merge.map(|(m, r)| (m, r.commit())),
                    _charge: self.host.commit(),
                })),
            },
        );
        Ok(version)
    }
}
