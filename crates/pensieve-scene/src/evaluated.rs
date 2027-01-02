use crate::{AssetId, AssetPoints, PointError, PointSnapshot, PointVersion, StablePointId};
use pensieve_engine::PackedGaussians;
use std::sync::Arc;

impl PointSnapshot {
    /// A detached snapshot has public fields. Check the complete published
    /// state, including signed zero and NaN payloads, before trusting its key.
    pub fn matches(&self, points: &AssetPoints) -> bool {
        let a = &self.parameters;
        let b = points.parameters();
        self.version == points.version()
            && self.last_issued == points.last_issued()
            && self.ids.len() == b.len()
            && self
                .ids
                .iter()
                .enumerate()
                .all(|(i, id)| points.point_at(self.version, i).is_ok_and(|p| p.id == *id))
            && self.parents == points.parents()
            && self.attributes == points.attributes()
            && &self.masks == points.masks()
            && a.sh_count() == b.sh_count()
            && [
                (a.transforms(), b.transforms()),
                (a.sh(), b.sh()),
                (a.opacity_logits(), b.opacity_logits()),
            ]
            .into_iter()
            .all(|(x, y)| {
                x.iter()
                    .map(|v| v.to_bits())
                    .eq(y.iter().map(|v| v.to_bits()))
            })
    }
}

/// A stack can change parameters and visibility. Stable IDs and editing side tables are
/// shared with the immutable source observation. Bypass has no override.
#[derive(Clone, Debug)]
pub struct EvaluatedScene {
    source: Arc<PointSnapshot>,
    stack_version: u64,
    pub(crate) revision: Option<Arc<()>>,
    evaluated: Option<Arc<PackedGaussians>>,
    pub(crate) visibility: Option<Arc<[bool]>>,
    pub(crate) logical_deleted: Option<Arc<[bool]>>,
    pub(crate) crops: Vec<crate::modifiers::CropVolume>,
}

impl EvaluatedScene {
    pub fn new(
        source: Arc<PointSnapshot>,
        stack_version: u64,
        evaluated: Option<Arc<PackedGaussians>>,
    ) -> Result<Self, PointError> {
        if source.ids.len() != source.parameters.len()
            || evaluated.as_ref().is_some_and(|p| {
                p.len() != source.ids.len() || p.sh_count() != source.parameters.sh_count()
            })
        {
            return Err(PointError::LengthMismatch);
        }
        Ok(Self {
            source,
            stack_version,
            revision: None,
            evaluated,
            visibility: None,
            logical_deleted: None,
            crops: Vec::new(),
        })
    }

    pub fn asset(&self) -> AssetId {
        self.source.version.asset
    }
    pub fn source_version(&self) -> PointVersion {
        self.source.version
    }

    /// Identity of the immutable point snapshot backing this publication.
    /// Equal identities are the zero-copy source-sharing contract used by
    /// sibling instances of the same unchanged asset.
    pub fn source_identity(&self) -> usize {
        Arc::as_ptr(&self.source) as usize
    }
    pub fn snapshot_version(&self) -> PointVersion {
        self.source.version
    }
    pub fn stack_version(&self) -> u64 {
        self.stack_version
    }

    /// Serialized scene generation, equivalent to the modifier stack
    /// generation that produced this publication.
    pub fn generation(&self) -> u64 {
        self.stack_version
    }

    /// Identity of the modifier publication that produced this scene. The
    /// pointer is process-local and is intended for cache keys and audits,
    /// while `stack_version` remains the serialized generation number.
    pub fn revision_identity(&self) -> usize {
        self.revision
            .as_ref()
            .map_or(0, |revision| Arc::as_ptr(revision) as usize)
    }
    pub fn ids(&self) -> &[StablePointId] {
        &self.source.ids
    }
    pub fn parameters(&self) -> &PackedGaussians {
        self.evaluated.as_deref().unwrap_or(&self.source.parameters)
    }
    pub fn is_empty(&self) -> bool {
        self.parameters().is_empty()
    }
    pub fn is_bypassed(&self) -> bool {
        self.evaluated.is_none() && !self.has_visibility()
    }
    pub fn crops(&self) -> &[crate::modifiers::CropVolume] {
        &self.crops
    }
    pub fn has_parameter_override(&self) -> bool {
        self.evaluated.is_some()
    }
    pub fn has_visibility(&self) -> bool {
        self.visibility.is_some()
    }
    /// Reuse the original fit order when no row can be hidden.
    pub fn all_visible(&self) -> bool {
        self.visibility.as_ref().map_or_else(
            || {
                self.source
                    .masks()
                    .words(crate::Mask::Visibility)
                    .iter()
                    .map(|v| v.count_ones() as usize)
                    .sum::<usize>()
                    == self.ids().len()
            },
            |mask| mask.iter().all(|&v| v),
        )
    }
    pub fn is_visible(&self, row: usize) -> bool {
        self.visibility
            .as_ref()
            .and_then(|visible| visible.get(row))
            .copied()
            .unwrap_or_else(|| {
                self.source
                    .masks()
                    .get(crate::Mask::Visibility, row)
                    .unwrap_or(false)
            })
    }
    pub fn visibility(&self) -> Option<&[bool]> {
        self.visibility.as_deref()
    }

    /// Rows hidden by a LogicalDelete node remain present in the immutable
    /// source and can be retained by an export that preserves the edit mask.
    pub fn logical_deleted(&self) -> Option<&[bool]> {
        self.logical_deleted.as_deref()
    }

    pub fn is_logically_deleted(&self, row: usize) -> bool {
        self.logical_deleted
            .as_ref()
            .and_then(|mask| mask.get(row))
            .copied()
            .unwrap_or(false)
    }
    pub fn matches_source(&self, points: &AssetPoints) -> bool {
        self.source.matches(points)
    }

    /// Exact renderer storage bytes in transform, SH, opacity order.
    pub fn parameter_bytes(&self) -> Vec<u8> {
        let p = self.parameters();
        p.transforms()
            .iter()
            .chain(p.sh())
            .chain(p.opacity_logits())
            .flat_map(|v| v.to_ne_bytes())
            .collect()
    }

    pub fn parameter_identity(&self) -> [usize; 3] {
        let p = self.parameters();
        [
            p.transforms().as_ptr() as usize,
            p.sh().as_ptr() as usize,
            p.opacity_logits().as_ptr() as usize,
        ]
    }
}
