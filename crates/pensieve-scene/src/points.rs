//! Asset-local point identities. A row index is valid only for its snapshot.

use crate::{AssetId, EditMasks, Mask, MaskError};
use pensieve_engine::{LayoutError, PackedGaussians};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct StablePointId(pub u64);

#[derive(Serialize, Deserialize)]
#[serde(remote = "AssetId")]
struct AssetIdRepr(u64);

/// Both generations are checked, even for a lookup by stable ID.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointVersion {
    #[serde(with = "AssetIdRepr")]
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

/// Editing-side values that must follow a stable point through row changes.
/// Training parameters remain in `PackedGaussians` and are not copied here.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PointAttributes {
    pub local: i64,
    pub overrides: BTreeMap<crate::SceneNodeId, i64>,
}

/// A published asset state retained for history and old selection lookups.
#[derive(Clone, Debug)]
pub struct PointSnapshot {
    pub version: PointVersion,
    pub last_issued: u64,
    pub ids: Vec<StablePointId>,
    pub parents: Vec<Option<StablePointId>>,
    pub attributes: Vec<PointAttributes>,
    pub masks: EditMasks,
    pub parameters: PackedGaussians,
}

impl PointSnapshot {
    pub fn ids(&self) -> &[StablePointId] {
        &self.ids
    }
    pub fn masks(&self) -> &EditMasks {
        &self.masks
    }
    pub fn parameters(&self) -> &PackedGaussians {
        &self.parameters
    }
}

/// Row correspondence between two published versions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VersionMapping {
    pub before: PointVersion,
    pub after: PointVersion,
    pub old_to_new: Vec<Vec<usize>>,
    pub new_to_old: Vec<usize>,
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
    Refinement(pensieve_engine::refinement::Error),
    InvalidRefinement,
    InvalidMergeMap,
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
    parents: Vec<Option<StablePointId>>,
    attributes: Vec<PointAttributes>,
    history: Vec<PointSnapshot>,
    mappings: Vec<VersionMapping>,
}

impl AssetPoints {
    /// Start a new editing session at a persisted revision. Retired IDs below
    /// the watermark stay retired even when the last row was removed.
    pub fn restore(snapshot: PointSnapshot) -> Result<Self, PointError> {
        let n = snapshot.ids.len();
        if snapshot.parameters.len() != n
            || snapshot.attributes.len() != n
            || snapshot.masks.len() != n
            || snapshot.parents.len() != n
        {
            return Err(PointError::LengthMismatch);
        }
        let mut rows = HashMap::new();
        rows.try_reserve(n)
            .map_err(|_| PointError::AllocationFailed)?;
        for (i, &id) in snapshot.ids.iter().enumerate() {
            if id.0 == 0
                || id.0 > snapshot.last_issued
                || snapshot.parents[i].is_some_and(|parent| parent.0 == 0 || parent >= id)
            {
                return Err(PointError::InvalidRefinement);
            }
            if rows.insert(id, i).is_some() {
                return Err(PointError::DuplicateIndex(i));
            }
        }
        let mut points = Self {
            version: snapshot.version,
            last_issued: snapshot.last_issued,
            ids: snapshot.ids,
            rows,
            parameters: snapshot.parameters,
            masks: snapshot.masks,
            parents: snapshot.parents,
            attributes: snapshot.attributes,
            history: Vec::new(),
            mappings: Vec::new(),
        };
        points.record_history();
        Ok(points)
    }

    /// Unpublished, fresh identity namespace with the default masks.
    pub fn fresh(asset: AssetId, model: PackedGaussians) -> Result<Self, PointError> {
        let masks = EditMasks::new(model.len()).map_err(PointError::Masks)?;
        Self::new(asset, model, masks, 0)
    }

    /// A terminal, fixed-topology training result starts its edit history at
    /// the committed step. Earlier training steps are not editable versions.
    pub fn trained(asset: AssetId, model: PackedGaussians, step: u32) -> Result<Self, PointError> {
        let mut points = Self::fresh(asset, model)?;
        points.version.data = u64::from(step);
        points.history[0].version = points.version;
        Ok(points)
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
            parents: Vec::new(),
            attributes: Vec::new(),
            history: Vec::new(),
            mappings: Vec::new(),
        };
        let end = points.reserve_ids(points.parameters.len())?;
        points.issue_through(end);
        points.parents = vec![None; points.ids.len()];
        points.attributes = vec![PointAttributes::default(); points.ids.len()];
        points.record_history();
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

    pub fn parents(&self) -> &[Option<StablePointId>] {
        &self.parents
    }

    pub fn attributes(&self) -> &[PointAttributes] {
        &self.attributes
    }

    pub fn history(&self) -> &[PointSnapshot] {
        &self.history
    }

    /// Clone one published state for a consistent read-only operation.
    /// The returned snapshot owns all parameter and editing-side buffers, so
    /// callers can export it without observing a later edit or training step.
    pub fn snapshot_at(&self, version: PointVersion) -> Result<PointSnapshot, PointError> {
        self.history
            .iter()
            .find(|snapshot| snapshot.version == version)
            .cloned()
            .ok_or(PointError::WrongVersion)
    }

    pub fn mappings(&self) -> &[VersionMapping] {
        &self.mappings
    }

    fn snapshot(&self) -> PointSnapshot {
        PointSnapshot {
            version: self.version,
            last_issued: self.last_issued,
            ids: self.ids.clone(),
            parents: self.parents.clone(),
            attributes: self.attributes.clone(),
            masks: self.masks.clone(),
            parameters: self.parameters.clone(),
        }
    }

    fn record_history(&mut self) {
        self.history.push(self.snapshot());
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

    pub fn parent_of(&self, point: PointRef) -> Result<Option<StablePointId>, PointError> {
        let index = self.index_of(point)?;
        Ok(self.parents[index])
    }

    pub fn attributes_of(&self, point: PointRef) -> Result<&PointAttributes, PointError> {
        let index = self.index_of(point)?;
        Ok(&self.attributes[index])
    }

    pub fn set_attributes(
        &mut self,
        point: PointRef,
        attributes: PointAttributes,
    ) -> Result<(), PointError> {
        let index = self.index_of(point)?;
        if self.attributes[index] == attributes {
            return Ok(());
        }
        let next = self.version.next(false)?;
        self.attributes[index] = attributes;
        self.version = next;
        self.record_history();
        Ok(())
    }

    pub fn set_mask(&mut self, point: PointRef, mask: Mask, value: bool) -> Result<(), PointError> {
        let index = self.index_of(point)?;
        if self.masks.get(mask, index).map_err(PointError::Masks)? != value {
            let next = self.version.next(false)?;
            self.masks
                .set(mask, index, value)
                .map_err(PointError::Masks)?;
            self.version = next;
            self.record_history();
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
        self.record_history();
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
        self.parents.swap(a, b);
        self.attributes.swap(a, b);
        self.rows.insert(left.id, b);
        self.rows.insert(right.id, a);
        self.version = next;
        self.record_history();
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
        let mut parents = Vec::new();
        let mut attributes = Vec::new();
        parents
            .try_reserve_exact(keep.len())
            .map_err(|_| PointError::AllocationFailed)?;
        attributes
            .try_reserve_exact(keep.len())
            .map_err(|_| PointError::AllocationFailed)?;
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
            parents.push(self.parents[src]);
            attributes.push(self.attributes[src].clone());
        }
        let parameters = self.parameters.gather(keep).map_err(PointError::Layout)?;
        *self = Self {
            version: next,
            last_issued: self.last_issued,
            ids,
            rows,
            parameters,
            masks,
            parents,
            attributes,
            history: std::mem::take(&mut self.history),
            mappings: std::mem::take(&mut self.mappings),
        };
        self.record_history();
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
        replacement.history = std::mem::take(&mut self.history);
        replacement.mappings = std::mem::take(&mut self.mappings);
        *self = replacement;
        self.record_history();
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
        let mut parents = self.parents.clone();
        let mut attributes = self.attributes.clone();
        parents.extend(std::iter::repeat_n(None, parameters.len()));
        attributes.extend(std::iter::repeat_n(
            PointAttributes::default(),
            parameters.len(),
        ));
        self.parameters
            .append(parameters)
            .map_err(PointError::Layout)?;
        self.masks = masks;
        self.parents = parents;
        self.attributes = attributes;
        self.issue_through(end);
        self.version = next;
        self.record_history();
        Ok(())
    }

    /// Publish one complete #129 refinement event and all scene-side tables
    /// together. The event's direct source row determines child inheritance.
    pub fn apply_refinement(
        &mut self,
        refinement: &pensieve_engine::refinement::Refinement,
    ) -> Result<(), PointError> {
        use pensieve_engine::refinement::{Error, Role};

        let before = refinement.before();
        if before.version.asset != self.version.asset.0 {
            return Err(PointError::WrongAsset);
        }
        if before.version.topology != self.version.topology
            || before.version.data != self.version.data
        {
            return Err(PointError::WrongVersion);
        }
        if before.ids.len() != self.ids.len() || before.last_issued != self.last_issued {
            return Err(PointError::InvalidRefinement);
        }
        if !before
            .ids
            .iter()
            .copied()
            .eq(self.ids.iter().map(|id| id.0))
        {
            return Err(PointError::Refinement(Error::InvalidIdentity));
        }

        // Replay checks both endpoints, roles, append order, high water and
        // both directions of the row map against the captured operation.
        let event = refinement.event();
        let after = refinement
            .replay(event, before.version)
            .map_err(PointError::Refinement)?;

        let mut ids = Vec::new();
        let mut rows = HashMap::new();
        let mut parents = Vec::new();
        let mut attributes = Vec::new();
        let mut masks = EditMasks::new(after.ids.len()).map_err(PointError::Masks)?;
        ids.try_reserve_exact(after.ids.len())
            .map_err(|_| PointError::AllocationFailed)?;
        rows.try_reserve(after.ids.len())
            .map_err(|_| PointError::AllocationFailed)?;
        parents
            .try_reserve_exact(after.ids.len())
            .map_err(|_| PointError::AllocationFailed)?;
        attributes
            .try_reserve_exact(after.ids.len())
            .map_err(|_| PointError::AllocationFailed)?;
        let mut new_to_old = Vec::with_capacity(after.ids.len());
        for row in &event.rows {
            let source = row.source.row;
            let target = row.target.row;
            if source >= self.ids.len()
                || target >= after.ids.len()
                || self.ids[source].0 != row.source.id
                || after.ids[target] != row.target.id
                || row.role == Role::Child && row.target.id <= self.last_issued
            {
                return Err(PointError::InvalidRefinement);
            }
            if rows
                .insert(StablePointId(after.ids[target]), target)
                .is_some()
            {
                return Err(PointError::InvalidRefinement);
            }
            ids.push(StablePointId(after.ids[target]));
            parents.push(if row.role == Role::Child {
                Some(StablePointId(row.source.id))
            } else {
                self.parents[source]
            });
            attributes.push(self.attributes[source].clone());
            for mask in [Mask::Selection, Mask::Visibility] {
                let bit = self.masks.get(mask, source).map_err(PointError::Masks)?;
                masks.set(mask, target, bit).map_err(PointError::Masks)?;
            }
            new_to_old.push(source);
        }
        if ids.len() != after.ids.len()
            || rows.len() != ids.len()
            || after.last_issued
                != self
                    .last_issued
                    .checked_add(event.splits.len() as u64)
                    .ok_or(PointError::IdExhausted)?
        {
            return Err(PointError::InvalidRefinement);
        }
        let mapping = VersionMapping {
            before: self.version,
            after: PointVersion {
                asset: AssetId(after.version.asset),
                topology: after.version.topology,
                data: after.version.data,
            },
            old_to_new: event.old_to_new.clone(),
            new_to_old,
        };
        let mut candidate = Self {
            version: mapping.after,
            last_issued: after.last_issued,
            ids,
            rows,
            parents,
            attributes,
            masks,
            parameters: after.parameters,
            mappings: Vec::new(),
            history: Vec::new(),
        };
        let snapshot = candidate.snapshot();
        self.mappings
            .try_reserve(1)
            .map_err(|_| PointError::AllocationFailed)?;
        self.history
            .try_reserve(1)
            .map_err(|_| PointError::AllocationFailed)?;

        // Replay verifies the engine's own snapshots. Bind the staged result
        // to the live source bits too, even when IDs and versions match.
        before
            .verify_parameters(&self.parameters)
            .map_err(PointError::Refinement)?;

        // Exclusive access, reserved pushes and moves only from here on.
        candidate.mappings = std::mem::take(&mut self.mappings);
        candidate.history = std::mem::take(&mut self.history);
        candidate.mappings.push(mapping);
        candidate.history.push(snapshot);
        *self = candidate;
        Ok(())
    }

    pub fn sync_refinement(
        &mut self,
        refinement: &pensieve_engine::refinement::Refinement,
    ) -> Result<(), PointError> {
        self.apply_refinement(refinement)
    }
}

#[cfg(test)]
mod tests;
