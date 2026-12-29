//! Exact changes in evaluated attributes. IDs refer to the immutable input
//! and the previous stack revision in SpatialDelta. Re-evaluating that revision
//! recovers *all* original SH bands and logits, even after a constant mapping.
//! No per-point coefficients or evaluated scene handles survive in a command.

use crate::{EditCommandState, SpatialDelta, replay_spatial_delta};
use pensieve_scene::{AssetPoints, EvaluatedScene, StablePointId};

/// Stable IDs, never row numbers. All means every ID of this bound asset.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ChangedIds {
    All,
    Sparse(Vec<StablePointId>),
    AllExcept(Vec<StablePointId>),
    Bitmap { first: StablePointId, bits: Vec<u8> },
}

impl ChangedIds {
    pub fn contains(&self, id: StablePointId) -> bool {
        match self {
            Self::All => true,
            Self::Sparse(ids) => ids.binary_search(&id).is_ok(),
            Self::AllExcept(ids) => ids.binary_search(&id).is_err(),
            Self::Bitmap { first, bits } => id.0.checked_sub(first.0).is_some_and(|i| {
                bits.get((i / 8) as usize)
                    .is_some_and(|b| b & (1 << (i % 8)) != 0)
            }),
        }
    }

    fn collect(ids: &[StablePointId], changed: impl Fn(usize) -> bool) -> Self {
        // Delay materialization until the first unchanged point. Global edits
        // commonly change every row and need only a single tag.
        let Some(gap) = (0..ids.len()).find(|&row| !changed(row)) else {
            return if ids.is_empty() {
                Self::Sparse(Vec::new())
            } else {
                Self::All
            };
        };
        let mut hits = ids[..gap].to_vec();
        // A transition All -> one local ID often changes every other row.
        // Track exceptions only while cheaper than a full dense bitmap.
        let limit = ids.len().div_ceil(64);
        let mut exceptions = vec![ids[gap]];
        for (row, &id) in ids.iter().enumerate().skip(gap + 1) {
            if changed(row) {
                hits.push(id);
            } else if exceptions.len() < limit {
                exceptions.push(id);
            }
        }
        let missing = ids.len() - hits.len();
        if missing < hits.len() && missing == exceptions.len() {
            exceptions.sort_unstable();
            exceptions.shrink_to_fit();
            return Self::AllExcept(exceptions);
        }
        hits.sort_unstable();
        if let (Some(&first), Some(last)) = (hits.first(), hits.last()) {
            let bytes = (last.0 - first.0) / 8 + 1;
            if bytes + 8 < (hits.len() * size_of::<StablePointId>()) as u64 {
                let mut bits = vec![0u8; bytes as usize];
                for id in hits {
                    let i = id.0 - first.0;
                    bits[(i / 8) as usize] |= 1 << (i % 8);
                }
                return Self::Bitmap { first, bits };
            }
        }
        hits.shrink_to_fit();
        Self::Sparse(hits)
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        match self {
            Self::All => 0,
            Self::Sparse(ids) | Self::AllExcept(ids) => ids.capacity() * size_of::<StablePointId>(),
            Self::Bitmap { bits, .. } => bits.capacity(),
        }
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::All => out.push(0),
            Self::Sparse(ids) | Self::AllExcept(ids) => {
                out.push(if matches!(self, Self::Sparse(_)) {
                    1
                } else {
                    3
                });
                out.extend_from_slice(&(ids.len() as u64).to_ne_bytes());
                for id in ids {
                    out.extend_from_slice(&id.0.to_ne_bytes());
                }
            }
            Self::Bitmap { first, bits } => {
                out.push(2);
                out.extend_from_slice(&first.0.to_ne_bytes());
                out.extend_from_slice(&(bits.len() as u64).to_ne_bytes());
                out.extend_from_slice(bits);
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttributeChanges {
    pub topology: u64,
    pub data: u64,
    pub color: ChangedIds,
    pub opacity: ChangedIds,
}

impl AttributeChanges {
    pub(crate) fn between(before: &EvaluatedScene, after: &EvaluatedScene) -> Self {
        // Both evaluations use one lease. Compare rows only during capture.
        let ids = before.ids();
        let (a, b) = (before.parameters(), after.parameters());
        let stride = a.sh_count() * 3;
        let version = before.source_version();
        Self {
            topology: version.topology,
            data: version.data,
            color: ChangedIds::collect(ids, |row| {
                let range = row * stride..(row + 1) * stride;
                a.sh()[range.clone()]
                    .iter()
                    .zip(&b.sh()[range])
                    .any(|(x, y)| x.to_bits() != y.to_bits())
            }),
            opacity: ChangedIds::collect(ids, |row| {
                a.opacity_logits()[row].to_bits() != b.opacity_logits()[row].to_bits()
            }),
        }
    }
}

impl SpatialDelta {
    pub fn attributes(&self) -> Option<&AttributeChanges> {
        match &self.scope {
            crate::ScopeDelta::Attributes { changes, .. } => Some(changes),
            _ => None,
        }
    }

    /// Read precisely the affected old attributes from the post-command state.
    /// The scene is temporary. Even clipped logits and signed zeros are recovered
    /// by replay, without trying to invert a lossy color or opacity function.
    pub fn visit_original_attributes(
        &self,
        after: &EditCommandState,
        points: &AssetPoints,
        mut visit: impl FnMut(StablePointId, Option<&[[f32; 3]]>, Option<f32>),
    ) -> Result<(), String> {
        let changes = self.attributes().ok_or("not an attribute command")?;
        let version = points.version();
        if version.asset != self.target.asset
            || version.data != changes.data
            || version.topology != changes.topology
            || after.modifiers.stack_version() != self.after_stack_version
        {
            return Err("attribute source or revision mismatch".into());
        }
        let mut old = after.clone();
        replay_spatial_delta(&mut old, self, false)?;
        let scene = old.modifiers.evaluate(points).map_err(|e| e.to_string())?;
        for (row, &id) in scene.ids().iter().enumerate() {
            let color = changes.color.contains(id);
            let opacity = changes.opacity.contains(id);
            if color || opacity {
                let p = scene
                    .parameters()
                    .point(row)
                    .ok_or("missing original point")?;
                visit(
                    id,
                    color.then_some(p.sh),
                    opacity.then_some(p.opacity_logit),
                );
            }
        }
        Ok(())
    }
}
