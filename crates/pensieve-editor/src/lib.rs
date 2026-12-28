//! Non-destructive, deterministic modifier evaluation over immutable point
//! snapshots. The evaluator owns no source asset memory and never mutates the
//! `AssetPoints` supplied to it.

use pensieve_engine::{LayoutError, PackedGaussians};
use pensieve_scene::{
    AssetPoints, EvaluatedScene, Mask, PointSnapshot, PointVersion, StablePointId,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct ModifierId(pub u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ModifierMask {
    Selection,
    Visibility,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum ModifierScope {
    #[default]
    All,
    Ids(BTreeSet<StablePointId>),
    Mask(ModifierMask),
}

impl ModifierScope {
    pub fn ids(ids: impl IntoIterator<Item = StablePointId>) -> Self {
        Self::Ids(ids.into_iter().collect())
    }

    fn includes(&self, snapshot: &PointSnapshot, row: usize) -> Result<bool, ModifierError> {
        match self {
            Self::All => Ok(true),
            Self::Ids(ids) => Ok(ids.contains(
                snapshot
                    .ids()
                    .get(row)
                    .ok_or(ModifierError::InvalidIndex(row))?,
            )),
            Self::Mask(mask) => {
                let mask = match mask {
                    ModifierMask::Selection => Mask::Selection,
                    ModifierMask::Visibility => Mask::Visibility,
                };
                snapshot
                    .masks()
                    .get(mask, row)
                    .map_err(|_| ModifierError::InvalidIndex(row))
            }
        }
    }

    fn validate(&self, snapshot: &PointSnapshot) -> Result<(), ModifierError> {
        if let Self::Ids(ids) = self
            && let Some(id) = ids.iter().find(|id| !snapshot.ids().contains(id))
        {
            return Err(ModifierError::UnknownPoint(*id));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Modifier {
    Translate { offset: [f32; 3] },
    Scale { factor: [f32; 3] },
}

impl Modifier {
    pub fn translate(offset: [f32; 3]) -> Result<Self, ModifierError> {
        let value = Self::Translate { offset };
        value.validate()?;
        Ok(value)
    }
    pub fn scale(factor: [f32; 3]) -> Result<Self, ModifierError> {
        let value = Self::Scale { factor };
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), ModifierError> {
        match self {
            Self::Translate { offset } if offset.iter().all(|v| v.is_finite()) => Ok(()),
            Self::Scale { factor }
                if factor
                    .iter()
                    .all(|v| v.is_finite() && *v > 0.0 && *v <= 1_000_000.0) =>
            {
                Ok(())
            }
            Self::Translate { .. } => Err(ModifierError::NonFiniteParameter),
            Self::Scale { .. } => Err(ModifierError::InvalidScale),
        }
    }

    fn apply(&self, parameters: &mut PackedGaussians, row: usize) -> Result<(), ModifierError> {
        let transform = parameters
            .transforms_mut()
            .get_mut(row * 10..row * 10 + 10)
            .ok_or(ModifierError::InvalidIndex(row))?;
        match self {
            Self::Translate { offset } => {
                for (dst, delta) in transform[..3].iter_mut().zip(offset) {
                    *dst += *delta;
                }
            }
            Self::Scale { factor } => {
                for (dst, scale) in transform[..3].iter_mut().zip(factor) {
                    *dst *= *scale;
                }
                for (dst, scale) in transform[7..10].iter_mut().zip(factor) {
                    *dst += scale.ln();
                }
            }
        }
        if transform[..3].iter().all(|v| v.is_finite())
            && transform[7..10].iter().all(|v| v.is_finite())
        {
            Ok(())
        } else {
            Err(ModifierError::EvaluationFailed)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModifierNode {
    pub id: ModifierId,
    pub enabled: bool,
    pub scope: ModifierScope,
    pub modifier: Modifier,
}

impl ModifierNode {
    pub fn new(id: ModifierId, modifier: Modifier) -> Self {
        Self {
            id,
            enabled: true,
            scope: ModifierScope::All,
            modifier,
        }
    }
    fn validate(&self, snapshot: &PointSnapshot) -> Result<(), ModifierError> {
        self.modifier.validate()?;
        self.scope.validate(snapshot)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CacheStats {
    pub recomputed_nodes: usize,
    pub reused_nodes: usize,
    pub invalidated_from: Option<usize>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModifierError {
    SourceChanged {
        expected: PointVersion,
        actual: PointVersion,
    },
    DuplicateId(ModifierId),
    UnknownModifier(ModifierId),
    InvalidIndex(usize),
    UnknownPoint(StablePointId),
    NonFiniteParameter,
    InvalidScale,
    EvaluationFailed,
    VersionExhausted,
    Layout(LayoutError),
}

impl std::fmt::Display for ModifierError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "modifier evaluator error: {self:?}")
    }
}
impl std::error::Error for ModifierError {}

#[derive(Clone, Debug)]
struct CacheEntry {
    parameters: PackedGaussians,
}

/// Owns the editable stack and cache while borrowing no mutable source data.
#[derive(Clone, Debug)]
pub struct ModifierEvaluator {
    source: PointSnapshot,
    nodes: Vec<ModifierNode>,
    stack_version: u64,
    cache: Vec<Option<CacheEntry>>,
    dirty_from: Option<usize>,
    last_stats: CacheStats,
}

impl ModifierEvaluator {
    pub fn new(points: &AssetPoints) -> Self {
        Self::from_snapshot(
            points
                .snapshot_at(points.version())
                .expect("current snapshot"),
        )
    }
    pub fn from_snapshot(source: PointSnapshot) -> Self {
        Self {
            source,
            nodes: Vec::new(),
            stack_version: 0,
            cache: Vec::new(),
            dirty_from: Some(0),
            last_stats: CacheStats::default(),
        }
    }
    pub fn source_version(&self) -> PointVersion {
        self.source.version
    }
    pub fn stack_version(&self) -> u64 {
        self.stack_version
    }
    pub fn nodes(&self) -> &[ModifierNode] {
        &self.nodes
    }
    pub fn cache_stats(&self) -> CacheStats {
        self.last_stats
    }

    pub fn refresh_source(&mut self, points: &AssetPoints) -> Result<(), ModifierError> {
        let snapshot =
            points
                .snapshot_at(points.version())
                .map_err(|_| ModifierError::SourceChanged {
                    expected: self.source.version,
                    actual: points.version(),
                })?;
        self.source = snapshot;
        self.invalidate_from(0);
        Ok(())
    }

    pub fn add(&mut self, node: ModifierNode) -> Result<(), ModifierError> {
        node.validate(&self.source)?;
        if self.nodes.iter().any(|existing| existing.id == node.id) {
            return Err(ModifierError::DuplicateId(node.id));
        }
        self.bump_version()?;
        self.nodes.push(node);
        self.invalidate_from(self.nodes.len() - 1);
        Ok(())
    }

    pub fn remove(&mut self, id: ModifierId) -> Result<ModifierNode, ModifierError> {
        let index = self.index(id)?;
        self.bump_version()?;
        let node = self.nodes.remove(index);
        self.invalidate_from(index);
        Ok(node)
    }

    pub fn clear(&mut self) -> Result<(), ModifierError> {
        if self.nodes.is_empty() {
            return Ok(());
        }
        self.bump_version()?;
        self.nodes.clear();
        self.invalidate_from(0);
        Ok(())
    }

    pub fn set_enabled(&mut self, id: ModifierId, enabled: bool) -> Result<(), ModifierError> {
        let index = self.index(id)?;
        if self.nodes[index].enabled != enabled {
            self.bump_version()?;
            self.nodes[index].enabled = enabled;
            self.invalidate_from(index);
        }
        Ok(())
    }

    pub fn set_scope(&mut self, id: ModifierId, scope: ModifierScope) -> Result<(), ModifierError> {
        scope.validate(&self.source)?;
        let index = self.index(id)?;
        if self.nodes[index].scope != scope {
            self.bump_version()?;
            self.nodes[index].scope = scope;
            self.invalidate_from(index);
        }
        Ok(())
    }

    pub fn set_modifier(
        &mut self,
        id: ModifierId,
        modifier: Modifier,
    ) -> Result<(), ModifierError> {
        modifier.validate()?;
        let index = self.index(id)?;
        self.bump_version()?;
        self.nodes[index].modifier = modifier;
        self.invalidate_from(index);
        Ok(())
    }

    pub fn reorder(&mut self, id: ModifierId, new_index: usize) -> Result<(), ModifierError> {
        let old_index = self.index(id)?;
        if new_index >= self.nodes.len() {
            return Err(ModifierError::InvalidIndex(new_index));
        }
        if old_index == new_index {
            return Ok(());
        }
        self.bump_version()?;
        let node = self.nodes.remove(old_index);
        self.nodes.insert(new_index, node);
        self.invalidate_from(old_index.min(new_index));
        Ok(())
    }

    pub fn evaluate(&mut self, points: &AssetPoints) -> Result<EvaluatedScene, ModifierError> {
        let actual = points.version();
        if actual != self.source.version {
            self.cache.clear();
            self.dirty_from = Some(0);
            return Err(ModifierError::SourceChanged {
                expected: self.source.version,
                actual,
            });
        }
        let mut parameters = self.source.parameters().clone();
        let mut recomputed = 0;
        let mut reused = 0;
        let dirty = self.dirty_from.unwrap_or(self.nodes.len());
        let mut cache = self.cache.clone();
        cache.resize_with(self.nodes.len(), || None);
        for index in 0..self.nodes.len() {
            if index < dirty
                && let Some(entry) = &cache[index]
            {
                parameters = entry.parameters.clone();
                reused += 1;
                continue;
            }
            let node = &self.nodes[index];
            if node.enabled {
                let mut candidate = parameters.clone();
                for row in 0..candidate.len() {
                    if node.scope.includes(&self.source, row)? {
                        node.modifier.apply(&mut candidate, row)?;
                    }
                }
                parameters = candidate;
            }
            recomputed += 1;
            cache[index] = Some(CacheEntry {
                parameters: parameters.clone(),
            });
        }
        cache.truncate(self.nodes.len());
        self.cache = cache;
        self.dirty_from = None;
        self.last_stats = CacheStats {
            recomputed_nodes: recomputed,
            reused_nodes: reused,
            invalidated_from: (dirty < self.nodes.len()).then_some(dirty),
        };
        Ok(EvaluatedScene::new(
            self.source.version,
            self.source.version,
            self.stack_version,
            self.source.ids().to_vec(),
            parameters,
        ))
    }

    fn index(&self, id: ModifierId) -> Result<usize, ModifierError> {
        self.nodes
            .iter()
            .position(|node| node.id == id)
            .ok_or(ModifierError::UnknownModifier(id))
    }
    fn bump_version(&mut self) -> Result<(), ModifierError> {
        self.stack_version = self
            .stack_version
            .checked_add(1)
            .ok_or(ModifierError::VersionExhausted)?;
        Ok(())
    }
    fn invalidate_from(&mut self, index: usize) {
        self.dirty_from = Some(self.dirty_from.map_or(index, |old| old.min(index)));
        for entry in self.cache.iter_mut().skip(index) {
            *entry = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_scene::AssetId;

    fn points() -> AssetPoints {
        let parameters = PackedGaussians::from_parts(
            2,
            1,
            vec![
                1., 2., 3., 1., 0., 0., 0., 0., 0., 0., 2., 3., 4., 1., 0., 0., 0., 0., 0., 0.,
            ],
            vec![0.; 6],
            vec![0., 0.],
        )
        .unwrap();
        AssetPoints::fresh(AssetId(151), parameters).unwrap()
    }

    fn positions(scene: &EvaluatedScene) -> Vec<[f32; 3]> {
        scene
            .parameters()
            .transforms()
            .as_chunks::<10>()
            .0
            .iter()
            .map(|row| [row[0], row[1], row[2]])
            .collect()
    }

    #[test]
    fn translate_and_scale_are_order_sensitive_and_match_reference() {
        let points = points();
        let mut first = ModifierEvaluator::new(&points);
        first
            .add(ModifierNode::new(
                ModifierId(1),
                Modifier::translate([1., 1., 1.]).unwrap(),
            ))
            .unwrap();
        first
            .add(ModifierNode::new(
                ModifierId(2),
                Modifier::scale([2., 2., 2.]).unwrap(),
            ))
            .unwrap();
        let ab = first.evaluate(&points).unwrap();
        assert_eq!(positions(&ab), vec![[4., 6., 8.], [6., 8., 10.]]);

        let mut second = ModifierEvaluator::new(&points);
        second
            .add(ModifierNode::new(
                ModifierId(2),
                Modifier::scale([2., 2., 2.]).unwrap(),
            ))
            .unwrap();
        second
            .add(ModifierNode::new(
                ModifierId(1),
                Modifier::translate([1., 1., 1.]).unwrap(),
            ))
            .unwrap();
        let ba = second.evaluate(&points).unwrap();
        assert_eq!(positions(&ba), vec![[3., 5., 7.], [5., 7., 9.]]);
        assert_ne!(ab.parameter_bytes(), ba.parameter_bytes());
    }

    #[test]
    fn source_bytes_and_local_scope_are_preserved() {
        let points = points();
        let original = points.parameters().clone().into_parts();
        let first_id = points.point_at(points.version(), 0).unwrap().id;
        let mut evaluator = ModifierEvaluator::new(&points);
        let mut node = ModifierNode::new(ModifierId(7), Modifier::translate([9., 0., 0.]).unwrap());
        node.scope = ModifierScope::ids([first_id]);
        evaluator.add(node).unwrap();
        let result = evaluator.evaluate(&points).unwrap();
        assert_eq!(positions(&result), vec![[10., 2., 3.], [2., 3., 4.]]);
        assert_eq!(points.parameters().clone().into_parts(), original);
        assert_eq!(
            result.ids(),
            points.snapshot_at(points.version()).unwrap().ids()
        );
    }

    #[test]
    fn disable_and_clear_return_exact_source_and_validate_serialization() {
        let points = points();
        let source = points.parameters().clone().into_parts();
        let mut evaluator = ModifierEvaluator::new(&points);
        evaluator
            .add(ModifierNode::new(
                ModifierId(1),
                Modifier::translate([5., 0., 0.]).unwrap(),
            ))
            .unwrap();
        let encoded = serde_json::to_string(evaluator.nodes()).unwrap();
        let decoded: Vec<ModifierNode> = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, evaluator.nodes());
        evaluator.set_enabled(ModifierId(1), false).unwrap();
        assert_eq!(
            evaluator
                .evaluate(&points)
                .unwrap()
                .parameters()
                .clone()
                .into_parts(),
            source
        );
        evaluator.set_enabled(ModifierId(1), true).unwrap();
        assert_ne!(
            evaluator
                .evaluate(&points)
                .unwrap()
                .parameters()
                .clone()
                .into_parts(),
            source
        );
        evaluator.clear().unwrap();
        assert_eq!(
            evaluator
                .evaluate(&points)
                .unwrap()
                .parameters()
                .clone()
                .into_parts(),
            source
        );
    }

    #[test]
    fn incremental_cache_reuses_upstream_and_rejects_bad_inputs() {
        let mut points = points();
        let mut evaluator = ModifierEvaluator::new(&points);
        evaluator
            .add(ModifierNode::new(
                ModifierId(1),
                Modifier::translate([1., 0., 0.]).unwrap(),
            ))
            .unwrap();
        evaluator
            .add(ModifierNode::new(
                ModifierId(2),
                Modifier::scale([2., 2., 2.]).unwrap(),
            ))
            .unwrap();
        evaluator.evaluate(&points).unwrap();
        evaluator
            .set_modifier(ModifierId(2), Modifier::scale([3., 3., 3.]).unwrap())
            .unwrap();
        evaluator.evaluate(&points).unwrap();
        assert_eq!(evaluator.cache_stats().reused_nodes, 1);
        assert_eq!(evaluator.cache_stats().recomputed_nodes, 1);
        assert_eq!(
            evaluator.reorder(ModifierId(1), 2),
            Err(ModifierError::InvalidIndex(2))
        );
        assert_eq!(
            evaluator.set_enabled(ModifierId(99), false),
            Err(ModifierError::UnknownModifier(ModifierId(99)))
        );
        let replacement =
            PackedGaussians::from_parts(2, 1, vec![0.; 20], vec![0.; 6], vec![0.; 2]).unwrap();
        points
            .replace_parameters(points.version(), replacement)
            .unwrap();
        assert!(matches!(
            evaluator.evaluate(&points),
            Err(ModifierError::SourceChanged { .. })
        ));
        evaluator.refresh_source(&points).unwrap();
        assert!(evaluator.evaluate(&points).is_ok());
    }

    #[test]
    fn empty_assets_and_invalid_parameters_are_safe() {
        let empty = AssetPoints::fresh(
            AssetId(152),
            PackedGaussians::from_parts(0, 1, vec![], vec![], vec![]).unwrap(),
        )
        .unwrap();
        let mut evaluator = ModifierEvaluator::new(&empty);
        assert!(evaluator.evaluate(&empty).unwrap().is_empty());
        assert_eq!(
            Modifier::translate([f32::NAN, 0., 0.]),
            Err(ModifierError::NonFiniteParameter)
        );
        assert_eq!(
            Modifier::scale([0., 1., 1.]),
            Err(ModifierError::InvalidScale)
        );
        assert_eq!(
            evaluator.add(ModifierNode::new(
                ModifierId(1),
                Modifier::translate([1., 0., 0.]).unwrap(),
            )),
            Ok(())
        );
        assert_eq!(
            evaluator.set_scope(ModifierId(1), ModifierScope::ids([StablePointId(99)])),
            Err(ModifierError::UnknownPoint(StablePointId(99)))
        );
    }
}
