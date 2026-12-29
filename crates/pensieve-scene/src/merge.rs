//! Immutable provenance of a merged publication. Row order is canonical,
//! so the same array is both the direct and the binary-search index.
use crate::{AssetId, PointError, SceneNodeId, StablePointId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SourcePoint {
    pub instance: SceneNodeId,
    pub asset: AssetId,
    pub stable: StablePointId,
}

type MappedRow = (SourcePoint, (SceneNodeId, StablePointId));

#[derive(Debug)]
pub struct MergeMap {
    node: SceneNodeId,
    retired: u64,
    rows: Box<[MappedRow]>,
}

impl MergeMap {
    /// The second key preserves the original depth tie even through multiple
    /// merges. A newly instantiated sibling gets its own node order.
    pub fn new(node: SceneNodeId, retired: u64, rows: Vec<MappedRow>) -> Result<Self, PointError> {
        if rows.is_empty() || !rows.windows(2).all(|w| w[0].0 < w[1].0) {
            return Err(PointError::InvalidMergeMap);
        }
        retired
            .checked_add(rows.len() as u64)
            .ok_or(PointError::IdExhausted)?;
        Ok(Self {
            node,
            retired,
            rows: rows.into_boxed_slice(),
        })
    }

    pub fn retired(&self) -> u64 {
        self.retired
    }
    pub fn count(&self) -> usize {
        self.rows.len()
    }
    pub fn storage_bytes(&self) -> usize {
        std::mem::size_of_val(self.rows.as_ref())
    }

    pub fn source(&self, id: StablePointId) -> Option<SourcePoint> {
        let row = id.0.checked_sub(self.retired + 1)?;
        self.rows.get(usize::try_from(row).ok()?).map(|r| r.0)
    }

    pub fn merged(&self, source: SourcePoint) -> Option<StablePointId> {
        let row = self.rows.binary_search_by_key(&source, |r| r.0).ok()?;
        Some(StablePointId(self.retired + 1 + row as u64))
    }

    pub fn depth_key(
        &self,
        node: SceneNodeId,
        row: usize,
        id: StablePointId,
    ) -> (SceneNodeId, StablePointId) {
        if node == self.node {
            self.rows[row].1
        } else {
            (node, id)
        }
    }
}
