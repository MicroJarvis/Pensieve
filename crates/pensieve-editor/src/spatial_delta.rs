//! Sparse, stable-ID deltas retained by editor history.
//!
//! A history entry stores modifier parameters and only the changed scope IDs.
//! It never stores an editor-state checkpoint, point table, selection bitmap,
//! evaluated parameters, or GPU resource.

use crate::{AttributeChanges, command_history::EditCommandTarget};
use pensieve_scene::{
    StablePointId,
    modifiers::{
        CropKeep, CropShape, Modifier, ModifierId, ModifierMask, ModifierNode, ModifierScope,
        Transform,
    },
};
use std::collections::BTreeSet;
use std::mem::size_of;

/// Memory retained by one history delta. `dynamic_bytes` includes the actual
/// capacities of every sparse vector. `scope_bytes` is exact for sparse ID
/// patches and a conservative allocator-accounting upper bound for a full
/// `BTreeSet` replacement, whose node capacity is not exposed by the standard
/// collection API.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RetainedBreakdown {
    pub fixed_bytes: usize,
    pub dynamic_bytes: usize,
    pub scope_bytes: usize,
    pub total_bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum DeltaOperation {
    Add,
    Update,
    Remove,
    SetEnabled,
    SetScope,
    Reorder,
    SetStackEnabled,
    SortDefault,
    Selection,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransformDelta {
    pub before: Transform,
    pub after: Transform,
    pub before_matrix: [f32; 16],
    pub after_matrix: [f32; 16],
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModifierNodeSnapshot {
    pub id: ModifierId,
    pub enabled: bool,
    pub modifier: Modifier,
}

impl ModifierNodeSnapshot {
    pub fn from_node(node: &ModifierNode) -> Self {
        Self {
            id: node.id,
            enabled: node.enabled,
            modifier: node.modifier.clone(),
        }
    }
    pub fn with_scope(&self, scope: ModifierScope) -> ModifierNode {
        ModifierNode {
            id: self.id,
            enabled: self.enabled,
            scope,
            modifier: self.modifier.clone(),
        }
    }
}

/// A scope transition. When both scopes are ID sets, only the changed IDs are
/// retained. Full scope values are used only when the scope kind changes or a
/// new/deleted node has no existing scope to patch.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ScopeDelta {
    Same,
    /// Affected points and the underlying scope patch. Keep the original
    /// SpatialDelta layout usable by existing struct-literal callers.
    Attributes {
        patch: Box<ScopeDelta>,
        changes: Box<AttributeChanges>,
    },
    /// Stack-scoped edits carry only the switch or the displaced nodes.
    NodeEnabled {
        before: bool,
        after: bool,
    },
    /// (stable node, index before move, index after move), in execution order.
    Order(Vec<(ModifierId, usize, usize)>),
    Ids {
        added: Vec<StablePointId>,
        removed: Vec<StablePointId>,
    },
    Replace {
        before: ModifierScope,
        after: ModifierScope,
    },
}

impl ScopeDelta {
    pub fn between(before: Option<&ModifierScope>, after: Option<&ModifierScope>) -> Self {
        match (before, after) {
            (Some(a), Some(b)) if a == b => Self::Same,
            (Some(ModifierScope::Ids(a)), Some(ModifierScope::Ids(b))) => Self::Ids {
                added: b.difference(a).copied().collect(),
                removed: a.difference(b).copied().collect(),
            },
            (Some(a), Some(b)) => Self::Replace {
                before: a.clone(),
                after: b.clone(),
            },
            (None, Some(after)) => Self::Replace {
                before: ModifierScope::All,
                after: after.clone(),
            },
            (Some(before), None) => Self::Replace {
                before: before.clone(),
                after: ModifierScope::All,
            },
            (None, None) => Self::Same,
        }
    }

    pub fn apply(&self, current: &ModifierScope, forward: bool) -> Result<ModifierScope, String> {
        match self {
            Self::Attributes { patch, .. } => patch.apply(current, forward),
            Self::NodeEnabled { .. } | Self::Order(_) | Self::Same => Ok(current.clone()),
            Self::Replace { before, after } => {
                let expected = if forward { before } else { after };
                if current != expected {
                    return Err("scope binding changed during delta replay".into());
                }
                Ok(if forward {
                    after.clone()
                } else {
                    before.clone()
                })
            }
            Self::Ids { added, removed } => {
                let ModifierScope::Ids(ids) = current else {
                    return Err("scope kind changed during ID delta replay".into());
                };
                let mut next = ids.clone();
                let (insert, delete) = if forward {
                    (added, removed)
                } else {
                    (removed, added)
                };
                for id in insert {
                    if !next.insert(*id) {
                        return Err("scope ID already present during delta replay".into());
                    }
                }
                for id in delete {
                    if !ids.contains(id) || !next.remove(id) {
                        return Err("scope ID missing during delta replay".into());
                    }
                }
                Ok(ModifierScope::Ids(next))
            }
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaskDelta {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_ids: Vec<StablePointId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_ids: Vec<StablePointId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub before_positions: Vec<(StablePointId, usize)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub after_positions: Vec<(StablePointId, usize)>,
}

impl MaskDelta {
    pub fn is_empty(&self) -> bool {
        self.added_ids.is_empty() && self.removed_ids.is_empty()
    }
    pub fn coalesce(&self, next: &Self) -> Self {
        let mut added: BTreeSet<_> = self.added_ids.iter().copied().collect();
        let mut removed: BTreeSet<_> = self.removed_ids.iter().copied().collect();
        for id in &next.added_ids {
            if !removed.remove(id) {
                added.insert(*id);
            }
        }
        for id in &next.removed_ids {
            if !added.remove(id) {
                removed.insert(*id);
            }
        }
        // A surviving change may come from either step. Rows are fixed during
        // a gesture, and a transient ID that cancelled needs no position.
        let positions = |first: &[_], second: &[_]| {
            let mut rows: Vec<(StablePointId, usize)> = first
                .iter()
                .chain(second)
                .filter(|(id, _)| added.contains(id) || removed.contains(id))
                .copied()
                .collect();
            rows.sort_unstable_by_key(|&(_, row)| row);
            rows.dedup();
            rows
        };
        Self {
            before_positions: positions(&self.before_positions, &next.before_positions),
            after_positions: positions(&self.after_positions, &next.after_positions),
            added_ids: added.into_iter().collect(),
            removed_ids: removed.into_iter().collect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpatialDelta {
    pub target: EditCommandTarget,
    pub operation: DeltaOperation,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modifier: Option<ModifierId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before: Option<ModifierNodeSnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after: Option<ModifierNodeSnapshot>,
    pub scope: ScopeDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transform: Option<TransformDelta>,
    #[serde(default, skip_serializing_if = "MaskDelta::is_empty")]
    pub mask: MaskDelta,
    #[serde(default, skip_serializing_if = "MaskDelta::is_empty")]
    pub selection: MaskDelta,
    pub before_stack_enabled: bool,
    pub after_stack_enabled: bool,
    pub before_stack_version: u64,
    pub after_stack_version: u64,
    pub before_mode: u8,
    pub after_mode: u8,
}

impl SpatialDelta {
    /// Overlapping attribute edits need an evaluation of the endpoints.
    /// Without it the safe result is to retain both records.
    pub fn coalesce(&self, next: &Self) -> Option<Self> {
        self.compose(next, None)
    }

    pub(crate) fn compose(&self, next: &Self, changes: Option<AttributeChanges>) -> Option<Self> {
        if self.target != next.target
            || self.modifier != next.modifier
            || self.operation != next.operation
            || self.after_stack_version != next.before_stack_version
            || (self.operation == DeltaOperation::Update && !compatible_updates(self, next))
        {
            return None;
        }
        let transform = match (&self.transform, &next.transform) {
            (Some(a), Some(b)) => Some(TransformDelta {
                before: a.before,
                after: b.after,
                before_matrix: a.before_matrix,
                after_matrix: b.after_matrix,
            }),
            (None, None) => None,
            _ => return None,
        };
        Some(Self {
            target: self.target,
            operation: self.operation,
            modifier: self.modifier,
            before: self.before.clone(),
            after: next.after.clone(),
            scope: match (&self.scope, &next.scope) {
                (
                    ScopeDelta::Attributes { patch: a, .. },
                    ScopeDelta::Attributes { patch: b, .. },
                ) => ScopeDelta::Attributes {
                    patch: Box::new(coalesce_scope(a, b)?),
                    changes: Box::new(changes?),
                },
                _ => coalesce_scope(&self.scope, &next.scope)?,
            },
            before_index: self.before_index,
            after_index: next.after_index,
            transform,
            mask: self.mask.coalesce(&next.mask),
            selection: self.selection.coalesce(&next.selection),
            before_stack_enabled: self.before_stack_enabled,
            after_stack_enabled: next.after_stack_enabled,
            before_stack_version: self.before_stack_version,
            after_stack_version: next.after_stack_version,
            before_mode: self.before_mode,
            after_mode: next.after_mode,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        push_u64(&mut out, self.target.document_id);
        push_u64(&mut out, self.target.asset.0);
        push_u64(&mut out, self.target.instance.0);
        out.push(match self.operation {
            DeltaOperation::Add => 1,
            DeltaOperation::Update => 2,
            DeltaOperation::Remove => 3,
            DeltaOperation::SetEnabled => 4,
            DeltaOperation::SetScope => 5,
            DeltaOperation::Reorder => 6,
            DeltaOperation::SetStackEnabled => 7,
            DeltaOperation::SortDefault => 8,
            DeltaOperation::Selection => 9,
        });
        push_opt_u64(&mut out, self.modifier.map(|id| id.0));
        push_opt_usize(&mut out, self.before_index);
        push_opt_usize(&mut out, self.after_index);
        push_snapshot(&mut out, self.before.as_ref());
        push_snapshot(&mut out, self.after.as_ref());
        push_scope_delta(&mut out, &self.scope);
        match &self.transform {
            Some(value) => {
                out.push(1);
                push_transform(&mut out, &value.before);
                push_transform(&mut out, &value.after);
                for value in value.before_matrix.into_iter().chain(value.after_matrix) {
                    out.extend_from_slice(&value.to_ne_bytes());
                }
            }
            None => out.push(0),
        }
        push_mask(&mut out, &self.mask);
        push_mask(&mut out, &self.selection);
        out.push(self.before_stack_enabled as u8);
        out.push(self.after_stack_enabled as u8);
        push_u64(&mut out, self.before_stack_version);
        push_u64(&mut out, self.after_stack_version);
        out.push(self.before_mode);
        out.push(self.after_mode);
        out
    }
    pub fn encoded_len(&self) -> usize {
        self.to_bytes().len()
    }

    /// Retained bytes for the delta object and its dynamic members. This is
    /// measured from the actual vectors held by the history entry, while the
    /// canonical encoding remains available through `encoded_len`.
    pub fn retained_bytes(&self) -> usize {
        self.retained_breakdown().total_bytes
    }

    pub fn retained_breakdown(&self) -> RetainedBreakdown {
        let dynamic_bytes = self.mask.added_ids.capacity() * size_of::<StablePointId>()
            + self.mask.removed_ids.capacity() * size_of::<StablePointId>()
            + self.mask.before_positions.capacity() * size_of::<(StablePointId, usize)>()
            + self.mask.after_positions.capacity() * size_of::<(StablePointId, usize)>()
            + self.selection.added_ids.capacity() * size_of::<StablePointId>()
            + self.selection.removed_ids.capacity() * size_of::<StablePointId>()
            + self.selection.before_positions.capacity() * size_of::<(StablePointId, usize)>()
            + self.selection.after_positions.capacity() * size_of::<(StablePointId, usize)>()
            + self.scope.heap_bytes().0;
        let scope_bytes = self.scope.heap_bytes().1;
        let fixed_bytes = size_of::<Self>();
        RetainedBreakdown {
            fixed_bytes,
            dynamic_bytes,
            scope_bytes,
            total_bytes: fixed_bytes + dynamic_bytes + scope_bytes,
        }
    }
}

fn compatible_updates(a: &SpatialDelta, b: &SpatialDelta) -> bool {
    let kind = |node: &ModifierNodeSnapshot| std::mem::discriminant(&node.modifier);
    let expected = a.after.as_ref().map(kind);
    a.after == b.before
        && expected == b.after.as_ref().map(kind)
        && a.before
            .as_ref()
            .is_none_or(|node| Some(kind(node)) == expected)
}

impl ScopeDelta {
    pub(crate) fn patch(&self) -> &Self {
        if let Self::Attributes { patch, .. } = self {
            patch
        } else {
            self
        }
    }
    fn heap_bytes(&self) -> (usize, usize) {
        match self {
            Self::Attributes { patch, changes } => {
                let (dynamic, tree) = patch.heap_bytes();
                (
                    size_of::<Self>()
                        + size_of::<AttributeChanges>()
                        + dynamic
                        + changes.color.heap_bytes()
                        + changes.opacity.heap_bytes(),
                    tree,
                )
            }
            Self::Ids { added, removed } => (
                (added.capacity() + removed.capacity()) * size_of::<StablePointId>(),
                0,
            ),
            Self::Replace { before, after } => (
                0,
                scope_heap_upper_bound(before) + scope_heap_upper_bound(after),
            ),
            Self::Order(moves) => (
                moves.capacity() * size_of::<(ModifierId, usize, usize)>(),
                0,
            ),
            _ => (0, 0),
        }
    }
}

fn scope_heap_upper_bound(scope: &ModifierScope) -> usize {
    match scope {
        ModifierScope::Ids(ids) => {
            // A BTreeSet node stores keys and child links. This is a
            // conservative per-item accounting bound, not a size_of shell.
            // Allow even a nearly empty root plus internal links.
            (ids.len() + 1) * 2 * 128
        }
        _ => 0,
    }
}

fn coalesce_scope(a: &ScopeDelta, b: &ScopeDelta) -> Option<ScopeDelta> {
    use ScopeDelta::{Ids, Replace, Same};
    Some(match (a, b) {
        (
            ScopeDelta::NodeEnabled { before, after },
            ScopeDelta::NodeEnabled {
                before: mid,
                after: end,
            },
        ) if after == mid => ScopeDelta::NodeEnabled {
            before: *before,
            after: *end,
        },
        (ScopeDelta::Order(a), ScopeDelta::Order(b)) if b.is_empty() => {
            ScopeDelta::Order(a.clone())
        }
        (
            ScopeDelta::NodeEnabled { .. } | ScopeDelta::Order(_) | ScopeDelta::Attributes { .. },
            _,
        )
        | (
            _,
            ScopeDelta::NodeEnabled { .. } | ScopeDelta::Order(_) | ScopeDelta::Attributes { .. },
        ) => return None,
        (Same, other) | (other, Same) => other.clone(),
        (
            Ids {
                added: aa,
                removed: ar,
            },
            Ids {
                added: ba,
                removed: br,
            },
        ) => {
            // Compose only the changed IDs, even for a multi-million point scope.
            let mut added: BTreeSet<_> = aa.iter().copied().collect();
            let mut removed: BTreeSet<_> = ar.iter().copied().collect();
            if added.len() != aa.len() || removed.len() != ar.len() || !added.is_disjoint(&removed)
            {
                return None;
            }
            let mut seen = BTreeSet::new();
            for id in ba {
                if !seen.insert(*id) || (!removed.remove(id) && !added.insert(*id)) {
                    return None;
                }
            }
            for id in br {
                if !seen.insert(*id) || (!added.remove(id) && !removed.insert(*id)) {
                    return None;
                }
            }
            if added.is_empty() && removed.is_empty() {
                Same
            } else {
                Ids {
                    added: added.into_iter().collect(),
                    removed: removed.into_iter().collect(),
                }
            }
        }
        (Replace { before, after }, Ids { .. }) => {
            let end = b.apply(after, true).ok()?;
            ScopeDelta::between(Some(before), Some(&end))
        }
        (Ids { .. }, Replace { before, after }) => {
            let start = a.apply(before, false).ok()?;
            ScopeDelta::between(Some(&start), Some(after))
        }
        (
            Replace {
                before,
                after: middle,
            },
            Replace {
                before: expected,
                after,
            },
        ) => {
            if middle != expected {
                return None;
            }
            ScopeDelta::between(Some(before), Some(after))
        }
    })
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_ne_bytes());
}
fn push_opt_u64(out: &mut Vec<u8>, value: Option<u64>) {
    out.push(value.is_some() as u8);
    if let Some(value) = value {
        push_u64(out, value);
    }
}
fn push_opt_usize(out: &mut Vec<u8>, value: Option<usize>) {
    out.push(value.is_some() as u8);
    if let Some(value) = value {
        push_u64(out, value as u64);
    }
}
fn push_transform(out: &mut Vec<u8>, value: &Transform) {
    for value in value
        .translation
        .into_iter()
        .chain(value.rotation_xyzw)
        .chain(value.scale)
    {
        out.extend_from_slice(&value.to_ne_bytes());
    }
}
fn push_scope(out: &mut Vec<u8>, value: &ModifierScope) {
    match value {
        ModifierScope::All => out.push(0),
        ModifierScope::Ids(ids) => {
            out.push(1);
            push_ids(out, &ids.iter().copied().collect::<Vec<_>>());
        }
        ModifierScope::Mask(mask) => {
            out.push(2);
            out.push(match mask {
                ModifierMask::Selection => 0,
                ModifierMask::Visibility => 1,
            });
        }
    }
}
fn push_modifier(out: &mut Vec<u8>, value: &Modifier) {
    match value {
        Modifier::Translate { offset } => {
            out.push(1);
            for value in offset {
                out.extend_from_slice(&value.to_ne_bytes());
            }
        }
        Modifier::Scale { factor } => {
            out.push(2);
            for value in factor {
                out.extend_from_slice(&value.to_ne_bytes());
            }
        }
        Modifier::Transform(value) => {
            out.push(3);
            push_transform(out, value);
        }
        Modifier::Crop(value) => {
            out.push(4);
            push_transform(out, &value.transform);
            match value.shape {
                CropShape::Box { half_extents } => {
                    out.push(0);
                    for value in half_extents {
                        out.extend_from_slice(&value.to_ne_bytes());
                    }
                }
                CropShape::Sphere { radius } => {
                    out.push(1);
                    out.extend_from_slice(&radius.to_ne_bytes());
                }
            }
            out.push(match value.keep {
                CropKeep::KeepInside => 0,
                CropKeep::KeepOutside => 1,
            });
        }
        Modifier::NoiseRemoval(value) => {
            out.push(5);
            out.extend_from_slice(&value.radius.to_ne_bytes());
            out.extend_from_slice(&value.min_neighbors.to_ne_bytes());
        }
        Modifier::Hide => out.push(6),
        Modifier::LogicalDelete => out.push(7),
        Modifier::ColorCorrection(value) => {
            out.push(8);
            for gain in value.gain {
                out.extend_from_slice(&gain.to_ne_bytes());
            }
            out.extend_from_slice(&value.bias.to_ne_bytes());
            out.extend_from_slice(&value.saturation.to_ne_bytes());
            out.extend_from_slice(&value.contrast.to_ne_bytes());
        }
        Modifier::OpacityAdjustment(value) => {
            out.push(9);
            out.extend_from_slice(&value.scale.to_ne_bytes());
            out.extend_from_slice(&value.offset.to_ne_bytes());
        }
    }
}
fn push_snapshot(out: &mut Vec<u8>, value: Option<&ModifierNodeSnapshot>) {
    out.push(value.is_some() as u8);
    if let Some(value) = value {
        push_u64(out, value.id.0);
        out.push(value.enabled as u8);
        push_modifier(out, &value.modifier);
    }
}
fn push_scope_delta(out: &mut Vec<u8>, value: &ScopeDelta) {
    match value {
        ScopeDelta::Attributes { patch, changes } => {
            out.push(3);
            push_scope_delta(out, patch);
            push_u64(out, changes.topology);
            push_u64(out, changes.data);
            changes.color.encode(out);
            changes.opacity.encode(out);
        }
        ScopeDelta::NodeEnabled { before, after } => out.extend([4, *before as u8, *after as u8]),
        ScopeDelta::Order(moves) => {
            out.push(5);
            push_u64(out, moves.len() as u64);
            for (id, from, to) in moves {
                push_u64(out, id.0);
                push_u64(out, *from as u64);
                push_u64(out, *to as u64);
            }
        }
        ScopeDelta::Same => out.push(0),
        ScopeDelta::Ids { added, removed } => {
            out.push(1);
            push_ids(out, added);
            push_ids(out, removed);
        }
        ScopeDelta::Replace { before, after } => {
            out.push(2);
            push_scope(out, before);
            push_scope(out, after);
        }
    }
}
fn push_ids(out: &mut Vec<u8>, values: &[StablePointId]) {
    push_u64(out, values.len() as u64);
    for value in values {
        push_u64(out, value.0);
    }
}
fn push_positions(out: &mut Vec<u8>, values: &[(StablePointId, usize)]) {
    push_u64(out, values.len() as u64);
    for (id, row) in values {
        push_u64(out, id.0);
        push_u64(out, *row as u64);
    }
}
fn push_mask(out: &mut Vec<u8>, value: &MaskDelta) {
    push_ids(out, &value.added_ids);
    push_ids(out, &value.removed_ids);
    push_positions(out, &value.before_positions);
    push_positions(out, &value.after_positions);
}

pub(crate) fn transform_matrix(value: Transform) -> [f32; 16] {
    glam::Mat4::from_scale_rotation_translation(
        glam::Vec3::from_array(value.scale),
        glam::Quat::from_array(value.rotation_xyzw),
        glam::Vec3::from_array(value.translation),
    )
    .to_cols_array()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_scene::{AssetId, SceneNodeId};
    fn target() -> EditCommandTarget {
        EditCommandTarget {
            document_id: 7,
            asset: AssetId(9),
            instance: SceneNodeId(11),
        }
    }
    fn transform(x: f32) -> Transform {
        Transform {
            translation: [x, 0., 0.],
            ..Transform::default()
        }
    }
    #[test]
    fn transform_delta_has_both_trs_and_matrix_payloads() {
        let before = transform(1.);
        let after = transform(4.);
        let delta = SpatialDelta {
            target: target(),
            operation: DeltaOperation::Update,
            modifier: Some(ModifierId(3)),
            before: None,
            after: None,
            scope: ScopeDelta::Same,
            before_index: Some(0),
            after_index: Some(0),
            transform: Some(TransformDelta {
                before,
                after,
                before_matrix: transform_matrix(before),
                after_matrix: transform_matrix(after),
            }),
            mask: MaskDelta {
                added_ids: vec![StablePointId(1)],
                removed_ids: vec![StablePointId(2)],
                before_positions: vec![(StablePointId(2), 1)],
                after_positions: vec![(StablePointId(1), 1)],
            },
            selection: MaskDelta::default(),
            before_stack_enabled: true,
            after_stack_enabled: true,
            before_stack_version: 0,
            after_stack_version: 1,
            before_mode: 0,
            after_mode: 1,
        };
        assert_ne!(
            delta.transform.as_ref().unwrap().before_matrix,
            delta.transform.as_ref().unwrap().after_matrix
        );
        assert!(delta.encoded_len() > 0);
        assert_eq!(delta.encoded_len(), delta.to_bytes().len());
    }
    #[test]
    fn sparse_scope_coalesce_cancels_transient_ids() {
        let first = ScopeDelta::Ids {
            added: vec![StablePointId(1), StablePointId(2)],
            removed: vec![StablePointId(4)],
        };
        let second = ScopeDelta::Ids {
            added: vec![StablePointId(4)],
            removed: vec![StablePointId(1)],
        };
        assert_eq!(
            coalesce_scope(&first, &second).unwrap(),
            ScopeDelta::Ids {
                added: vec![StablePointId(2)],
                removed: vec![]
            }
        );
    }

    #[test]
    fn scope_composition_respects_boundaries_and_rejects_invalid_transitions() {
        let lo = StablePointId(0);
        let hi = StablePointId(u64::MAX);
        let a = ModifierScope::ids([lo]);
        let b = ModifierScope::ids([lo, hi]);
        let all = ModifierScope::All;
        let between = |from, to| ScopeDelta::between(Some(from), Some(to));
        let add = between(&a, &b);
        let del = between(&b, &a);
        let to_all = between(&a, &all);
        let from_all = between(&all, &a);
        for (first, second, result) in [
            (&to_all, &between(&all, &b), add.clone()),
            (&to_all, &from_all, ScopeDelta::Same),
            (&add, &del, ScopeDelta::Same),
            (&from_all, &add, between(&all, &b)),
            (&del, &to_all, between(&b, &all)),
            (&ScopeDelta::Same, &add, add.clone()),
        ] {
            assert_eq!(coalesce_scope(first, second), Some(result));
        }
        for (first, second) in [
            (&to_all, &to_all),
            (&add, &add),
            (&del, &del),
            (&to_all, &add),
            (&add, &from_all),
            (&from_all, &del),
            (&add, &to_all),
        ] {
            assert_eq!(coalesce_scope(first, second), None);
        }
    }
}

#[test]
fn legacy_modifier_tags_1_through_9_keep_native_field_order() {
    use crate::{ColorCorrection, CropVolume, OpacityAdjustment};
    let trs = Transform {
        translation: [1., 2., 3.],
        rotation_xyzw: [0., 0., 0., 1.],
        scale: [4., 5., 6.],
    };
    let triple = |values: &[f32]| {
        values
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<_>>()
    };
    let matrix = triple(&[1., 2., 3., 0., 0., 0., 1., 4., 5., 6.]);
    let mut crop = matrix.clone();
    crop.push(1);
    crop.extend_from_slice(&7_f32.to_ne_bytes());
    crop.push(1);
    let cases = [
        (
            Modifier::Translate {
                offset: [-1., -0., 2.],
            },
            triple(&[-1., -0., 2.]),
        ),
        (
            Modifier::Scale {
                factor: [2., 3., 4.],
            },
            triple(&[2., 3., 4.]),
        ),
        (Modifier::Transform(trs), matrix),
        (
            Modifier::Crop(CropVolume::sphere(trs, 7., CropKeep::KeepOutside).unwrap()),
            crop,
        ),
        (Modifier::noise_removal(2., 3.).unwrap(), triple(&[2., 3.])),
        (Modifier::Hide, vec![]),
        (Modifier::LogicalDelete, vec![]),
        (
            Modifier::ColorCorrection(ColorCorrection::new([1., 2., 3.], -0.25, 4., 5.).unwrap()),
            triple(&[1., 2., 3., -0.25, 4., 5.]),
        ),
        (
            Modifier::OpacityAdjustment(OpacityAdjustment::new(0.75, -0.5).unwrap()),
            triple(&[0.75, -0.5]),
        ),
    ];
    for (i, (value, body)) in cases.into_iter().enumerate() {
        let mut expected = vec![(i + 1) as u8];
        expected.extend(body);
        let mut actual = Vec::new();
        push_modifier(&mut actual, &value);
        assert_eq!(actual, expected);
        eprintln!("legacy tag={} bytes={}", i + 1, actual.len());
    }
}
