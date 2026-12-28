//! Sparse, stable-ID deltas retained by editor history.
//!
//! The payload deliberately contains modifier metadata and changed IDs only.
//! Point parameters and masks remain in the shared `PointSnapshot`/GPU source.

use crate::command_history::EditCommandTarget;
use pensieve_scene::{
    StablePointId,
    modifiers::{
        CropKeep, CropShape, Modifier, ModifierId, ModifierMask, ModifierNode, ModifierScope,
        Transform,
    },
};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeltaOperation {
    Add,
    Update,
    Remove,
    SetEnabled,
    SetScope,
    Reorder,
    SetStackEnabled,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransformDelta {
    pub before: Transform,
    pub after: Transform,
    pub before_matrix: [f32; 16],
    pub after_matrix: [f32; 16],
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MaskDelta {
    pub added_ids: Vec<StablePointId>,
    pub removed_ids: Vec<StablePointId>,
    pub before_positions: Vec<(StablePointId, usize)>,
    pub after_positions: Vec<(StablePointId, usize)>,
}

impl MaskDelta {
    pub fn is_empty(&self) -> bool {
        self.added_ids.is_empty() && self.removed_ids.is_empty()
    }

    fn coalesce(&self, next: &Self) -> Self {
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
        Self {
            added_ids: added.into_iter().collect(),
            removed_ids: removed.into_iter().collect(),
            before_positions: self.before_positions.clone(),
            after_positions: next.after_positions.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpatialDelta {
    pub target: EditCommandTarget,
    pub operation: DeltaOperation,
    pub modifier: Option<ModifierId>,
    pub before: Option<ModifierNode>,
    pub after: Option<ModifierNode>,
    pub before_index: Option<usize>,
    pub after_index: Option<usize>,
    pub transform: Option<TransformDelta>,
    pub mask: MaskDelta,
}

impl SpatialDelta {
    pub fn coalesce(&self, next: &Self) -> Option<Self> {
        if self.target != next.target || self.modifier != next.modifier {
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
            before_index: self.before_index,
            after_index: next.after_index,
            transform,
            mask: self.mask.coalesce(&next.mask),
        })
    }

    /// Canonical bytes used by the history budget and evidence report.
    /// This is a compact encoding of the delta, never a point-table snapshot.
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
        });
        push_opt_u64(&mut out, self.modifier.map(|id| id.0));
        push_opt_usize(&mut out, self.before_index);
        push_opt_usize(&mut out, self.after_index);
        push_node(&mut out, self.before.as_ref());
        push_node(&mut out, self.after.as_ref());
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
        push_ids(&mut out, &self.mask.added_ids);
        push_ids(&mut out, &self.mask.removed_ids);
        push_positions(&mut out, &self.mask.before_positions);
        push_positions(&mut out, &self.mask.after_positions);
        out
    }

    pub fn encoded_len(&self) -> usize {
        self.to_bytes().len()
    }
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
    }
}
fn push_node(out: &mut Vec<u8>, value: Option<&ModifierNode>) {
    out.push(value.is_some() as u8);
    if let Some(value) = value {
        push_u64(out, value.id.0);
        out.push(value.enabled as u8);
        push_scope(out, &value.scope);
        push_modifier(out, &value.modifier);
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
        };
        assert_ne!(
            delta.transform.as_ref().unwrap().before_matrix,
            delta.transform.as_ref().unwrap().after_matrix
        );
        assert!(delta.encoded_len() > 0);
        assert_eq!(delta.encoded_len(), delta.to_bytes().len());
    }

    #[test]
    fn sparse_mask_coalesce_cancels_transient_ids() {
        let first = MaskDelta {
            added_ids: vec![StablePointId(1), StablePointId(2)],
            removed_ids: vec![StablePointId(4)],
            before_positions: vec![(StablePointId(4), 3)],
            after_positions: vec![(StablePointId(1), 0)],
        };
        let second = MaskDelta {
            added_ids: vec![StablePointId(4)],
            removed_ids: vec![StablePointId(1)],
            before_positions: vec![(StablePointId(1), 0)],
            after_positions: vec![(StablePointId(4), 3)],
        };
        let merged = first.coalesce(&second);
        assert_eq!(merged.added_ids, vec![StablePointId(2)]);
        assert!(merged.removed_ids.is_empty());
    }
}
