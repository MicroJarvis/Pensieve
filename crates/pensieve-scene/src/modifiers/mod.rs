//! Non-destructive, deterministic modifier evaluation over immutable point
//! snapshots. The evaluator owns no source asset memory and never mutates the
//! `AssetPoints` supplied to it.

mod color;
mod crop;
mod opacity;
pub mod outlier;
mod transform;
pub use color::ColorCorrection;
pub use crop::{CropKeep, CropShape, CropVolume};
pub use opacity::OpacityAdjustment;
pub use outlier::OutlierQuery;
pub use transform::{Transform, rotate_sh_coefficients, transform_matrix_preview};

/// Maximum number of modifier cards accepted by one stack. Keeping the cap in
/// the scene evaluator makes every editor entry point enforce the same limit.
pub const MAX_MODIFIER_NODES: usize = 32;

use crate::{AssetPoints, EvaluatedScene, Mask, PointSnapshot, PointVersion, StablePointId};
use glam::DVec3;
use pensieve_engine::PackedGaussians;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;

impl crate::InstanceState {
    /// Match the scene projector's affine and world-space SH convention.
    /// Fold instance gains into the same SH and logit representations used
    /// by the modifier stack, without applying that stack a second time.
    pub fn bake_instance(self, model: &mut PackedGaussians) -> Result<(), ModifierError> {
        if self.local != Default::default() {
            self.local.transform_preview(model)?;
        }
        if self.tint != [255; 3] {
            let gain = self.tint.map(|v| f32::from(v) / 255.);
            let apply = ColorCorrection::new(gain, 0., 1., 1.)?.prepare();
            let width = model.sh_count() * 3;
            for row in model.sh_mut().chunks_exact_mut(width) {
                apply(row)?;
            }
        }
        if self.opacity != 255 {
            let adjustment = OpacityAdjustment::new(f32::from(self.opacity) / 255., 0.)?;
            for logit in model.opacity_logits_mut() {
                *logit = adjustment.apply(*logit)?;
            }
        }
        Ok(())
    }
}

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

    fn includes(
        &self,
        snapshot: &PointSnapshot,
        row: usize,
        visibility: Option<&[bool]>,
    ) -> Result<bool, ModifierError> {
        match self {
            Self::All => Ok(true),
            Self::Ids(ids) => Ok(ids.contains(
                snapshot
                    .ids()
                    .get(row)
                    .ok_or(ModifierError::InvalidIndex(row))?,
            )),
            Self::Mask(mask) => {
                if let (ModifierMask::Visibility, Some(values)) = (mask, visibility) {
                    return values
                        .get(row)
                        .copied()
                        .ok_or(ModifierError::InvalidIndex(row));
                }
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
        if let Self::Ids(ids) = self {
            let mut missing = ids.clone();
            for id in &snapshot.ids {
                missing.remove(id);
            }
            if let Some(id) = missing.first() {
                return Err(ModifierError::UnknownPoint(*id));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Modifier {
    Translate {
        offset: [f32; 3],
    },
    Scale {
        factor: [f32; 3],
    },
    Transform(Transform),
    Crop(CropVolume),
    /// Hide in-scope outliers using all visible rows entering this node.
    NoiseRemoval(OutlierQuery),
    /// Hide the points selected by the node scope while preserving the source.
    Hide,
    /// Logically delete the points selected by the node scope while preserving the source.
    LogicalDelete,
    /// Replace only scoped SH coefficients, preserving geometry and visibility.
    ColorCorrection(ColorCorrection),
    /// Replace only scoped opacity logits, preserving geometry, SH and visibility.
    OpacityAdjustment(OpacityAdjustment),
}

impl Modifier {
    // Architecture §6.1. Hide and LogicalDelete share the Visibility Mask stage.
    fn stage(&self) -> u8 {
        match self {
            Self::Translate { .. } | Self::Scale { .. } | Self::Transform(_) => 0,
            Self::Crop(_) => 1,
            Self::Hide | Self::LogicalDelete => 2,
            Self::NoiseRemoval(_) => 3,
            Self::ColorCorrection(_) => 4,
            Self::OpacityAdjustment(_) => 5,
        }
    }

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

    pub fn noise_removal(radius: f32, min_neighbors: f32) -> Result<Self, ModifierError> {
        let value = Self::NoiseRemoval(OutlierQuery::new(radius, min_neighbors));
        value.validate()?;
        Ok(value)
    }

    pub fn hide() -> Self {
        Self::Hide
    }

    pub fn logical_delete() -> Self {
        Self::LogicalDelete
    }

    pub fn validate(&self) -> Result<(), ModifierError> {
        match self {
            Self::OpacityAdjustment(value) => value.validate(),
            Self::ColorCorrection(value) => value.validate(),
            Self::Transform(value) => value.validate(),
            Self::Crop(value) => value.validate(),
            Self::NoiseRemoval(query) => {
                outlier::validate(*query).map_err(ModifierError::NoiseRemoval)
            }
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
            Self::Hide | Self::LogicalDelete => Ok(()),
        }
    }

    fn apply(&self, parameters: &mut PackedGaussians, row: usize) -> Result<(), ModifierError> {
        let transform = parameters
            .transforms_mut()
            .get_mut(row * 10..row * 10 + 10)
            .ok_or(ModifierError::InvalidIndex(row))?;
        match self {
            Self::Transform(value) => value.apply(transform)?,
            Self::OpacityAdjustment(_) => unreachable!("opacity adjustment only writes logits"),
            Self::ColorCorrection(_) => unreachable!("color correction only writes SH"),
            Self::Crop(_) => unreachable!("crop only writes visibility"),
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
            Self::Hide | Self::LogicalDelete | Self::NoiseRemoval(_) => {
                unreachable!("visibility modifier only writes visibility")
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
    InvalidVolume,
    InvalidColorCorrection,
    InvalidOpacityAdjustment,
    NoiseRemoval(outlier::OutlierError),
    InvalidTranslation,
    InvalidRotation,
    InvalidRotationMatrix,
    InvalidGaussian,
    DecompositionFailed,
    EvaluationFailed,
    VersionExhausted,
    InvalidSnapshot,
    StackLimit,
}

impl std::fmt::Display for ModifierError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "modifier evaluator error: {self:?}")
    }
}
impl std::error::Error for ModifierError {}

#[derive(Clone, Debug, Default)]
struct Prefix {
    parameters: Option<Arc<PackedGaussians>>,
    visibility: Option<Arc<[bool]>>,
    logical_deleted: Option<Arc<[bool]>>,
}

impl Prefix {
    fn apply(&mut self, node: &ModifierNode, source: &PointSnapshot) -> Result<(), ModifierError> {
        node.validate(source)?;
        let input = self.parameters.as_deref().unwrap_or(&source.parameters);
        let visibility_snapshot = self.visibility.clone();
        let mask = visibility_snapshot.as_deref();
        if let Modifier::ColorCorrection(color) = node.modifier {
            if color.is_identity() {
                return Ok(());
            }
            let correct = color.prepare();
            let mut output = input.clone();
            let rows = output.sh_mut().chunks_exact_mut(input.sh_count() * 3);
            for (row, sh) in rows.enumerate() {
                if node.scope.includes(source, row, mask)? {
                    correct(sh)?;
                }
            }
            self.parameters = Some(Arc::new(output));
        } else if let Modifier::OpacityAdjustment(adjustment) = node.modifier {
            if adjustment.is_identity() {
                return Ok(());
            }
            let mut output = input.clone();
            for (row, raw) in output.opacity_logits_mut().iter_mut().enumerate() {
                if node.scope.includes(source, row, mask)? {
                    *raw = adjustment.apply(*raw)?;
                }
            }
            self.parameters = Some(Arc::new(output));
        } else if let Modifier::Crop(volume) = node.modifier {
            let keeps = volume.predicate();
            let mut output = Vec::with_capacity(input.len());
            for (row, values) in input.transforms().as_chunks::<10>().0.iter().enumerate() {
                let visible = match mask {
                    Some(v) => v[row],
                    None => source
                        .masks()
                        .get(Mask::Visibility, row)
                        .map_err(|_| ModifierError::InvalidIndex(row))?,
                };
                let keep = if visible && node.scope.includes(source, row, mask)? {
                    let center = DVec3::new(values[0].into(), values[1].into(), values[2].into());
                    if !center.is_finite() {
                        return Err(ModifierError::InvalidGaussian);
                    }
                    keeps(center)
                } else {
                    visible
                };
                output.push(keep);
            }
            self.visibility = Some(output.into());
        } else if let Modifier::NoiseRemoval(query) = node.modifier {
            let visibility = ModifierScope::Mask(ModifierMask::Visibility);
            let mut output = (0..input.len())
                .map(|row| visibility.includes(source, row, mask))
                .collect::<Result<Vec<_>, _>>()?;
            // Freeze the entire neighborhood before changing any visibility.
            // Scope gates writes only, so outside points can support a neighbor.
            if query.min_neighbors > 0. {
                let hits = outlier::outlier_words(input, &output, source.ids(), query, |_| {})
                    .map_err(ModifierError::NoiseRemoval)?;
                for (row, visible) in output.iter_mut().enumerate() {
                    if hits[row / 32] & (1 << (row % 32)) != 0
                        && node.scope.includes(source, row, mask)?
                    {
                        *visible = false;
                    }
                }
            }
            self.visibility = Some(output.into());
        } else if matches!(node.modifier, Modifier::Hide | Modifier::LogicalDelete) {
            let mut output = Vec::with_capacity(input.len());
            for row in 0..input.len() {
                let visible = match mask {
                    Some(v) => v[row],
                    None => source
                        .masks()
                        .get(Mask::Visibility, row)
                        .map_err(|_| ModifierError::InvalidIndex(row))?,
                };
                output.push(visible && !node.scope.includes(source, row, mask)?);
            }
            self.visibility = Some(output.into());
            if matches!(node.modifier, Modifier::LogicalDelete) {
                let mut deleted = self
                    .logical_deleted
                    .as_deref()
                    .map_or_else(|| vec![false; input.len()], ToOwned::to_owned);
                for (row, value) in deleted.iter_mut().enumerate() {
                    if node.scope.includes(source, row, mask)? {
                        *value = true;
                    }
                }
                self.logical_deleted = Some(deleted.into());
            }
        } else {
            let mut output = input.clone();
            for row in 0..input.len() {
                if node.scope.includes(source, row, mask)? {
                    node.modifier.apply(&mut output, row)?;
                }
            }
            self.parameters = Some(Arc::new(output));
        }
        Ok(())
    }
}

/// A contiguous prefix of completed nodes. Disabled steps share their input.
#[derive(Clone, Debug)]
pub struct ModifierEvaluator {
    source: Arc<PointSnapshot>,
    locked: bool,
    enabled: bool,
    nodes: Vec<ModifierNode>,
    stack_version: u64,
    revision: Arc<()>,
    cache: Vec<Option<Arc<Prefix>>>,
    last_stats: CacheStats,
    evaluations: u64,
    cache_hits: u64,
}

impl ModifierEvaluator {
    /// Follow new publications of the same asset on each evaluate call.
    pub fn new(points: &AssetPoints) -> Self {
        let mut stack = Self::from_snapshot(
            points
                .snapshot_at(points.version())
                .expect("current snapshot"),
        );
        stack.locked = false;
        stack
    }

    /// Pin an edit observation. A new lock needs a new snapshot.
    pub fn from_snapshot(source: PointSnapshot) -> Self {
        Self {
            source: Arc::new(source),
            locked: true,
            enabled: true,
            nodes: Vec::new(),
            stack_version: 0,
            revision: Arc::new(()),
            cache: Vec::new(),
            last_stats: CacheStats::default(),
            evaluations: 0,
            cache_hits: 0,
        }
    }
    pub fn source_version(&self) -> PointVersion {
        self.source.version
    }

    /// Identity of the immutable source snapshot shared by evaluator clones.
    /// This is intended for ownership audits and does not expose the snapshot.
    pub fn source_identity(&self) -> usize {
        Arc::as_ptr(&self.source) as usize
    }
    pub fn stack_version(&self) -> u64 {
        self.stack_version
    }

    /// Monotone modifier generation used by scene and renderer cache keys.
    pub fn generation(&self) -> u64 {
        self.stack_version
    }

    /// Process-local identity of the current modifier revision. Numeric
    /// generations can repeat after history checkout, so async consumers use
    /// this identity together with `generation`.
    pub fn revision_identity(&self) -> usize {
        Arc::as_ptr(&self.revision) as usize
    }

    /// Return total evaluations and evaluations served entirely from the
    /// prefix cache. This is intentionally lightweight and suitable for
    /// release diagnostics and Metal integration assertions.
    pub fn evaluation_counts(&self) -> (u64, u64) {
        (self.evaluations, self.cache_hits)
    }

    /// Restore the published stack version while replaying an already
    /// validated editor delta. The command history owns the monotonic version
    /// allocation, so replay must preserve the original version identity.
    pub fn restore_stack_version(&mut self, version: u64) {
        self.stack_version = version;
    }
    pub fn nodes(&self) -> &[ModifierNode] {
        &self.nodes
    }
    pub fn stack_enabled(&self) -> bool {
        self.enabled
    }

    /// Opt in to §6.1 order. Stable within a stage, including legacy transforms.
    /// Ordinary add, reorder and evaluate never sort the user's stack.
    pub fn sort_default(&mut self) -> Result<(), ModifierError> {
        if !self.nodes.is_sorted_by_key(|node| node.modifier.stage()) {
            self.bump_version()?;
            self.nodes.sort_by_key(|node| node.modifier.stage());
            self.cache.clear();
        }
        Ok(())
    }

    /// Numeric revisions alone can collide across instances and history branches.
    pub fn validate_result(
        &self,
        points: &AssetPoints,
        result: &EvaluatedScene,
    ) -> Result<(), ModifierError> {
        if !result
            .revision
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r, &self.revision))
            || self.source_version() != result.source_version()
            || self.stack_version != result.stack_version()
            || !result.matches_source(points)
        {
            return Err(ModifierError::InvalidSnapshot);
        }
        Ok(())
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.last_stats
    }

    pub fn refresh_source(&mut self, points: &AssetPoints) -> Result<(), ModifierError> {
        let expected = self.source.version;
        let actual = points.version();
        if actual == expected {
            return self
                .source
                .matches(points)
                .then_some(())
                .ok_or(ModifierError::InvalidSnapshot);
        }
        if self.locked
            || actual.asset != expected.asset
            || actual.data <= expected.data
            || actual.topology < expected.topology
        {
            return Err(ModifierError::SourceChanged { expected, actual });
        }
        // Publish the new input with an empty cache even if a node subsequently
        // fails, e.g. because its stable point has been retired.
        let source = points
            .snapshot_at(actual)
            .map_err(|_| ModifierError::InvalidSnapshot)?;
        self.source = Arc::new(source);
        self.revision = Arc::new(());
        self.cache.clear();
        self.last_stats = CacheStats::default();
        Ok(())
    }

    pub fn set_stack_enabled(&mut self, enabled: bool) -> Result<(), ModifierError> {
        if self.enabled != enabled {
            self.bump_version()?;
            self.enabled = enabled;
        }
        Ok(())
    }

    pub fn set_enabled_at(&mut self, index: usize, enabled: bool) -> Result<(), ModifierError> {
        let node = self
            .nodes
            .get(index)
            .ok_or(ModifierError::InvalidIndex(index))?;
        self.set_enabled(node.id, enabled)
    }

    pub fn reorder_at(&mut self, from: usize, to: usize) -> Result<(), ModifierError> {
        let node = self
            .nodes
            .get(from)
            .ok_or(ModifierError::InvalidIndex(from))?;
        self.reorder(node.id, to)
    }

    pub fn add(&mut self, node: ModifierNode) -> Result<(), ModifierError> {
        node.validate(&self.source)?;
        if self.nodes.iter().any(|existing| existing.id == node.id) {
            return Err(ModifierError::DuplicateId(node.id));
        }
        if self.nodes.len() >= MAX_MODIFIER_NODES {
            return Err(ModifierError::StackLimit);
        }
        self.bump_version()?;
        self.nodes.push(node);
        self.cache.truncate(self.nodes.len() - 1);
        Ok(())
    }

    pub fn remove(&mut self, id: ModifierId) -> Result<ModifierNode, ModifierError> {
        let index = self.index(id)?;
        self.bump_version()?;
        let node = self.nodes.remove(index);
        self.cache.truncate(index);
        Ok(node)
    }

    pub fn clear(&mut self) -> Result<(), ModifierError> {
        if self.nodes.is_empty() {
            return Ok(());
        }
        self.bump_version()?;
        self.nodes.clear();
        self.cache.clear();
        Ok(())
    }

    pub fn set_enabled(&mut self, id: ModifierId, enabled: bool) -> Result<(), ModifierError> {
        let index = self.index(id)?;
        if self.nodes[index].enabled != enabled {
            self.bump_version()?;
            self.nodes[index].enabled = enabled;
            self.cache.truncate(index);
        }
        Ok(())
    }

    pub fn set_scope(&mut self, id: ModifierId, scope: ModifierScope) -> Result<(), ModifierError> {
        scope.validate(&self.source)?;
        let index = self.index(id)?;
        if self.nodes[index].scope != scope {
            self.bump_version()?;
            self.nodes[index].scope = scope;
            self.cache.truncate(index);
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
        self.cache.truncate(index);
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
        self.cache.truncate(old_index.min(new_index));
        Ok(())
    }

    pub fn evaluate(&mut self, points: &AssetPoints) -> Result<EvaluatedScene, ModifierError> {
        self.evaluations = self.evaluations.saturating_add(1);
        self.refresh_source(points)?;
        let prefix = self.cache.len();
        let mut output = None;
        let mut staged = Vec::new();
        if self.enabled {
            output = self.cache.last().cloned().flatten();
            for node in &self.nodes[prefix..] {
                if node.enabled {
                    let mut candidate = output.as_deref().cloned().unwrap_or_default();
                    candidate.apply(node, &self.source)?;
                    output = Some(Arc::new(candidate));
                }
                staged.push(output.clone());
            }
        }
        let mut result = EvaluatedScene::new(
            self.source.clone(),
            self.stack_version,
            output.as_ref().and_then(|p| p.parameters.clone()),
        )
        .map_err(|_| ModifierError::InvalidSnapshot)?;
        result.revision = Some(self.revision.clone());
        if let Some(output) = output {
            result.visibility = output.visibility.clone();
            result.logical_deleted = output.logical_deleted.clone();
            result.crops = self
                .nodes
                .iter()
                .filter_map(|node| match node.modifier {
                    Modifier::Crop(volume) if node.enabled => Some(volume),
                    _ => None,
                })
                .collect();
        }
        self.last_stats = CacheStats {
            recomputed_nodes: staged.len(),
            reused_nodes: if self.enabled { prefix } else { 0 },
            invalidated_from: (!staged.is_empty()).then_some(prefix),
        };
        if staged.is_empty() && (self.enabled || self.nodes.is_empty()) {
            self.cache_hits = self.cache_hits.saturating_add(1);
        }
        self.cache.extend(staged);
        Ok(result)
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
        self.revision = Arc::new(());
        Ok(())
    }
}

#[cfg(test)]
mod tests;
