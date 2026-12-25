//! Asset-local point identities. A row index is valid only for its snapshot.

use crate::{AssetId, EditMasks, Mask, MaskError};
use pensieve_engine::{LayoutError, PackedGaussians};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct StablePointId(pub u64);

/// Both generations are checked, even for a lookup by stable ID.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PointVersion {
    pub asset: AssetId,
    pub topology: u64,
    pub data: u64,
}

impl PointVersion {
    fn next(mut self, topology_changed: bool) -> Result<Self, PointError> {
        if topology_changed {
            self.topology = self
                .topology
                .checked_add(1)
                .ok_or(PointError::VersionExhausted)?;
        }
        self.data = self
            .data
            .checked_add(1)
            .ok_or(PointError::VersionExhausted)?;
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PointRef {
    pub version: PointVersion,
    pub id: StablePointId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PointError {
    WrongAsset,
    WrongVersion,
    UnknownId(StablePointId),
    InvalidIndex(usize),
    DuplicateIndex(usize),
    LengthMismatch,
    IdExhausted,
    VersionExhausted,
    AllocationFailed,
    Layout(LayoutError),
    Masks(MaskError),
}

/// Single owner of the parameters, masks and index for an asset. Instances
/// share this table. No mutable views or independent forks of the counter.
#[derive(Debug)]
pub struct AssetPoints {
    version: PointVersion,
    last_issued: u64,
    ids: Vec<StablePointId>,
    rows: HashMap<StablePointId, usize>,
    parameters: PackedGaussians,
    masks: EditMasks,
}

impl AssetPoints {
    /// Unpublished, fresh identity namespace with the default masks.
    pub fn fresh(asset: AssetId, model: PackedGaussians) -> Result<Self, PointError> {
        let masks = EditMasks::new(model.len()).map_err(PointError::Masks)?;
        Self::new(asset, model, masks, 0)
    }

    /// Start a fresh asset with the range 1..=last_issued already retired.
    /// Pass zero for a new namespace. Never recreate a live asset to edit it.
    pub fn new(
        asset: AssetId,
        parameters: PackedGaussians,
        masks: EditMasks,
        last_issued: u64,
    ) -> Result<Self, PointError> {
        if parameters.len() != masks.len() {
            return Err(PointError::LengthMismatch);
        }
        let mut points = Self {
            version: PointVersion {
                asset,
                topology: 0,
                data: 0,
            },
            last_issued,
            ids: Vec::new(),
            rows: HashMap::new(),
            parameters,
            masks,
        };
        let end = points.reserve_ids(points.parameters.len())?;
        points.issue_through(end);
        Ok(points)
    }

    fn reserve_ids(&mut self, count: usize) -> Result<u64, PointError> {
        let count64 = u64::try_from(count).map_err(|_| PointError::IdExhausted)?;
        let end = self
            .last_issued
            .checked_add(count64)
            .ok_or(PointError::IdExhausted)?;
        self.ids
            .try_reserve(count)
            .map_err(|_| PointError::AllocationFailed)?;
        self.rows
            .try_reserve(count)
            .map_err(|_| PointError::AllocationFailed)?;
        Ok(end)
    }

    fn issue_through(&mut self, end: u64) {
        while self.last_issued < end {
            self.last_issued += 1;
            let id = StablePointId(self.last_issued);
            self.rows.insert(id, self.ids.len());
            self.ids.push(id);
        }
    }

    pub fn version(&self) -> PointVersion {
        self.version
    }

    /// The allocation high-water mark, including retired IDs.
    pub fn last_issued(&self) -> u64 {
        self.last_issued
    }

    pub fn parameters(&self) -> &PackedGaussians {
        &self.parameters
    }

    pub fn masks(&self) -> &EditMasks {
        &self.masks
    }

    fn check(&self, version: PointVersion) -> Result<(), PointError> {
        if version.asset != self.version.asset {
            return Err(PointError::WrongAsset);
        }
        if version != self.version {
            return Err(PointError::WrongVersion);
        }
        Ok(())
    }

    pub fn point_at(&self, version: PointVersion, index: usize) -> Result<PointRef, PointError> {
        self.check(version)?;
        let &id = self.ids.get(index).ok_or(PointError::InvalidIndex(index))?;
        Ok(PointRef { version, id })
    }

    pub fn index_of(&self, point: PointRef) -> Result<usize, PointError> {
        self.check(point.version)?;
        self.rows
            .get(&point.id)
            .copied()
            .ok_or(PointError::UnknownId(point.id))
    }

    pub fn set_mask(&mut self, point: PointRef, mask: Mask, value: bool) -> Result<(), PointError> {
        let index = self.index_of(point)?;
        if self.masks.get(mask, index).map_err(PointError::Masks)? != value {
            let next = self.version.next(false)?;
            self.masks
                .set(mask, index, value)
                .map_err(PointError::Masks)?;
            self.version = next;
        }
        Ok(())
    }

    /// Publish parameter updates in the same row order and SH layout.
    pub fn replace_parameters(
        &mut self,
        version: PointVersion,
        parameters: PackedGaussians,
    ) -> Result<(), PointError> {
        self.check(version)?;
        if parameters.len() != self.ids.len() {
            return Err(PointError::LengthMismatch);
        }
        if parameters.sh_count() != self.parameters.sh_count() {
            return Err(PointError::Layout(LayoutError::ShShape));
        }
        self.version = self.version.next(false)?;
        self.parameters = parameters;
        Ok(())
    }

    /// Constant work in the number of points, including the reverse map.
    pub fn swap(&mut self, version: PointVersion, a: usize, b: usize) -> Result<(), PointError> {
        let left = self.point_at(version, a)?;
        let right = self.point_at(version, b)?;
        if a == b {
            return Ok(());
        }
        let next = self.version.next(true)?;
        self.parameters.swap(a, b).map_err(PointError::Layout)?;
        self.masks.swap(a, b);
        self.ids.swap(a, b);
        self.rows.insert(left.id, b);
        self.rows.insert(right.id, a);
        self.version = next;
        Ok(())
    }

    /// Each output row names its source in the supplied snapshot.
    pub fn permute(&mut self, version: PointVersion, order: &[usize]) -> Result<(), PointError> {
        self.check(version)?;
        if order.len() != self.ids.len() {
            return Err(PointError::LengthMismatch);
        }
        self.compact(version, order)
    }

    /// Keep the given unique source rows in order. Omitted IDs are retired.
    /// Stage the entire replacement before publishing any of it.
    pub fn compact(&mut self, version: PointVersion, keep: &[usize]) -> Result<(), PointError> {
        self.check(version)?;
        if keep.len() > self.ids.len() {
            return Err(PointError::LengthMismatch);
        }
        if keep.iter().copied().eq(0..self.ids.len()) {
            return Ok(());
        }
        let next = self.version.next(true)?;
        let mut ids = Vec::new();
        let mut rows = HashMap::new();
        ids.try_reserve_exact(keep.len())
            .map_err(|_| PointError::AllocationFailed)?;
        rows.try_reserve(keep.len())
            .map_err(|_| PointError::AllocationFailed)?;
        let mut masks = EditMasks::new(keep.len()).map_err(PointError::Masks)?;
        for (dst, &src) in keep.iter().enumerate() {
            let &id = self.ids.get(src).ok_or(PointError::InvalidIndex(src))?;
            if rows.insert(id, dst).is_some() {
                return Err(PointError::DuplicateIndex(src));
            }
            ids.push(id);
            for mask in [Mask::Selection, Mask::Visibility] {
                let bit = self.masks.get(mask, src).map_err(PointError::Masks)?;
                masks.set(mask, dst, bit).map_err(PointError::Masks)?;
            }
        }
        let parameters = self.parameters.gather(keep).map_err(PointError::Layout)?;
        *self = Self {
            version: next,
            last_issued: self.last_issued,
            ids,
            rows,
            parameters,
            masks,
        };
        Ok(())
    }

    /// Retire all live IDs, even for a same-size replacement. Publish the
    /// new layout, clean masks and ID range as one topology change.
    pub fn reimport(
        &mut self,
        version: PointVersion,
        parameters: PackedGaussians,
    ) -> Result<(), PointError> {
        self.check(version)?;
        let next = self.version.next(true)?;
        let masks = EditMasks::new(parameters.len()).map_err(PointError::Masks)?;
        let mut replacement = Self::new(version.asset, parameters, masks, self.last_issued)?;
        replacement.version = next;
        *self = replacement;
        Ok(())
    }

    /// New points start unselected and visible. Check the entire range and
    /// reserve all storage before committing even the first ID.
    pub fn append(
        &mut self,
        version: PointVersion,
        parameters: &PackedGaussians,
    ) -> Result<(), PointError> {
        self.check(version)?;
        if parameters.sh_count() != self.parameters.sh_count() {
            return Err(PointError::Layout(LayoutError::ShShape));
        }
        if parameters.is_empty() {
            return Ok(());
        }
        let next = self.version.next(true)?;
        let end = self.reserve_ids(parameters.len())?;
        let masks = self
            .masks
            .extended(parameters.len())
            .map_err(PointError::Masks)?;
        self.parameters
            .append(parameters)
            .map_err(PointError::Layout)?;
        self.masks = masks;
        self.issue_through(end);
        self.version = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
