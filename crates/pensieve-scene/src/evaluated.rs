use crate::{AssetId, PointVersion, StablePointId};
use pensieve_engine::PackedGaussians;

/// An immutable, renderer-ready result produced from one published source
/// snapshot. Source identity and versions remain attached to the result.
#[derive(Clone, Debug)]
pub struct EvaluatedScene {
    source: PointVersion,
    snapshot: PointVersion,
    stack_version: u64,
    ids: Vec<StablePointId>,
    parameters: PackedGaussians,
}

impl EvaluatedScene {
    pub fn new(
        source: PointVersion,
        snapshot: PointVersion,
        stack_version: u64,
        ids: Vec<StablePointId>,
        parameters: PackedGaussians,
    ) -> Self {
        debug_assert_eq!(source.asset, snapshot.asset);
        debug_assert_eq!(ids.len(), parameters.len());
        Self {
            source,
            snapshot,
            stack_version,
            ids,
            parameters,
        }
    }

    pub fn asset(&self) -> AssetId {
        self.source.asset
    }
    pub fn source_version(&self) -> PointVersion {
        self.source
    }
    pub fn snapshot_version(&self) -> PointVersion {
        self.snapshot
    }
    pub fn stack_version(&self) -> u64 {
        self.stack_version
    }
    pub fn ids(&self) -> &[StablePointId] {
        &self.ids
    }
    pub fn parameters(&self) -> &PackedGaussians {
        &self.parameters
    }
    pub fn is_empty(&self) -> bool {
        self.parameters.is_empty()
    }

    /// Exact renderer storage bytes in transform, SH, opacity order.
    pub fn parameter_bytes(&self) -> Vec<u8> {
        let (transforms, sh, opacity) = self.parameters.clone().into_parts();
        transforms
            .into_iter()
            .chain(sh)
            .chain(opacity)
            .flat_map(f32::to_ne_bytes)
            .collect()
    }
}
