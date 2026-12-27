//! Versioned, reversible row changes. All indices are local to one snapshot.
//! The capture boundary takes exact operation indices from the backend.
//! Coincident parameter values never participate in identity assignment.

use crate::PackedGaussians;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Version {
    pub asset: u64,
    pub topology: u64,
    pub data: u64,
}

#[derive(Debug)]
pub struct Model {
    pub version: Version,
    pub ids: Vec<u64>,
    pub last_issued: u64,
    pub parameters: PackedGaussians,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub row: usize,
    pub id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Survivor,
    UpdatedParent,
    Child,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// For a child, this is its parent in the original model.
    pub source: Point,
    pub target: Point,
    pub role: Role,
    /// XOR of FP32 storage bits, including signed zero. SH passes through
    /// unchanged. A split has separate changes for parent and child.
    pub transform_xor: [u32; 10],
    pub opacity_xor: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Deletion {
    pub source: Point,
    pub transform: [u32; 10],
    pub sh: Vec<u32>,
    pub opacity: u32,
}

/// One child append and its associated in-place write. Slots refer to
/// compacted device storage immediately before the final permutation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    pub parent: Point,
    pub retained: Point,
    pub child: Point,
    pub parent_slot: usize,
    pub append_slot: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    pub before: Version,
    pub after: Version,
    pub deleted: Vec<Deletion>,
    pub splits: Vec<Split>,
    /// Indexed by final row. Each record names both endpoint identities.
    pub rows: Vec<Row>,
    /// Final row -> slot after compaction, parent writes and child appends.
    pub order: Vec<usize>,
    /// Indexed by original row. Includes the surviving parent and its children.
    pub old_to_new: Vec<Vec<usize>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Version,
    MissingRow,
    DuplicateId,
    DuplicateTarget,
    InvalidIdentity,
    InvalidSource,
    InvalidParent,
    InvalidSplit,
    InvalidRole,
    Deletion,
    Reorder,
    ReverseMap,
    Parameters,
}

/// Actual model immediately after the operation, before final permutation.
/// Both index slices address the *original* input. Children are listed in
/// append order, not sorted by parent or by final row.
pub struct Operation<'a> {
    pub kept: &'a [usize],
    pub parents: &'a [usize],
    pub parameters: &'a PackedGaussians,
    pub order: &'a [usize],
}

/// Immutable backend observation, separate from the event being audited.
#[derive(Debug)]
pub struct Refinement {
    before: Model,
    after: Model,
    event: Event,
}

fn transform(p: &PackedGaussians, i: usize) -> [u32; 10] {
    p.transforms().as_chunks::<10>().0[i].map(f32::to_bits)
}

fn sh(p: &PackedGaussians, i: usize) -> &[f32] {
    let width = 3 * p.sh_count();
    &p.sh()[i * width..(i + 1) * width]
}

fn opacity(p: &PackedGaussians, i: usize) -> u32 {
    p.opacity_logits()[i].to_bits()
}

fn unique(values: impl Iterator<Item = u64>) -> Result<(), Error> {
    let mut seen = HashSet::new();
    for id in values {
        if !seen.insert(id) {
            return Err(Error::DuplicateId);
        }
    }
    Ok(())
}

impl Model {
    fn point(&self, row: usize) -> Point {
        Point {
            row,
            id: self.ids[row],
        }
    }

    fn check(&self) -> Result<(), Error> {
        if self.ids.len() != self.parameters.len() {
            return Err(Error::MissingRow);
        }
        if self.ids.iter().any(|&id| id == 0 || id > self.last_issued) {
            return Err(Error::InvalidIdentity);
        }
        unique(self.ids.iter().copied())
    }

    /// Compare complete storage, including all SH channels and signed zeros.
    pub fn verify(&self, other: &Self) -> Result<(), Error> {
        if self.version != other.version {
            return Err(Error::Version);
        }
        if self.ids != other.ids || self.last_issued != other.last_issued {
            return Err(Error::InvalidIdentity);
        }
        self.verify_parameters(&other.parameters)
    }

    pub fn verify_parameters(&self, b: &PackedGaussians) -> Result<(), Error> {
        let a = &self.parameters;
        let same = |x: &[f32], y: &[f32]| {
            x.iter()
                .map(|v| v.to_bits())
                .eq(y.iter().map(|v| v.to_bits()))
        };
        if a.sh_count() != b.sh_count()
            || !same(a.transforms(), b.transforms())
            || !same(a.sh(), b.sh())
            || !same(a.opacity_logits(), b.opacity_logits())
        {
            return Err(Error::Parameters);
        }
        Ok(())
    }
}

impl Refinement {
    pub fn capture(before: Model, op: Operation<'_>, after: Model) -> Result<Self, Error> {
        before.check()?;
        after.check()?;
        let (a, b) = (before.version, after.version);
        if a.asset != b.asset || b.topology <= a.topology || b.data <= a.data {
            return Err(Error::Version);
        }
        let n = before.ids.len();
        let m = after.ids.len();
        if op.kept.len() + op.parents.len() != m || op.parameters.len() != m || op.order.len() != m
        {
            return Err(Error::MissingRow);
        }
        if before.parameters.sh_count() != op.parameters.sh_count() {
            return Err(Error::Parameters);
        }
        let mut kept = vec![None; n];
        for (slot, &src) in op.kept.iter().enumerate() {
            if src >= n || kept[src].replace(slot).is_some() {
                return Err(Error::InvalidSource);
            }
        }
        // Stable compaction is distinct from the reported permutation.
        if !op.kept.is_sorted() {
            return Err(Error::Reorder);
        }
        let mut split = vec![false; n];
        for &src in op.parents {
            if src >= n || kept[src].is_none() {
                return Err(Error::InvalidParent);
            }
            split[src] = true;
        }
        if before.last_issued.checked_add(op.parents.len() as u64) != Some(after.last_issued) {
            return Err(Error::InvalidIdentity);
        }
        let old = &before.parameters;
        let deleted = (0..n)
            .filter(|&i| kept[i].is_none())
            .map(|i| Deletion {
                source: before.point(i),
                transform: transform(old, i),
                sh: sh(old, i).iter().map(|x| x.to_bits()).collect(),
                opacity: opacity(old, i),
            })
            .collect();
        let mut destination = vec![usize::MAX; m];
        for (dst, &slot) in op.order.iter().enumerate() {
            if slot >= m || destination[slot] != usize::MAX {
                return Err(Error::Reorder);
            }
            destination[slot] = dst;
        }
        let mut splits = Vec::with_capacity(op.parents.len());
        for (offset, &src) in op.parents.iter().enumerate() {
            let parent_slot = kept[src].ok_or(Error::InvalidParent)?;
            let append_slot = op.kept.len() + offset;
            splits.push(Split {
                parent: before.point(src),
                retained: after.point(destination[parent_slot]),
                child: after.point(destination[append_slot]),
                parent_slot,
                append_slot,
            });
        }
        let mut rows = Vec::with_capacity(m);
        let mut old_to_new = vec![vec![]; n];
        for (dst, &slot) in op.order.iter().enumerate() {
            let (src, role, id) = if slot < op.kept.len() {
                let i = op.kept[slot];
                let role = if split[i] {
                    Role::UpdatedParent
                } else {
                    Role::Survivor
                };
                (i, role, before.ids[i])
            } else {
                let offset = slot - op.kept.len();
                (
                    op.parents[offset],
                    Role::Child,
                    before.last_issued + 1 + offset as u64,
                )
            };
            if after.ids[dst] != id {
                return Err(Error::InvalidIdentity);
            }
            if !sh(old, src)
                .iter()
                .zip(sh(op.parameters, slot))
                .all(|(x, y)| x.to_bits() == y.to_bits())
            {
                return Err(Error::Parameters);
            }
            let start = transform(old, src);
            let end = transform(op.parameters, slot);
            let transform_xor = std::array::from_fn(|i| start[i] ^ end[i]);
            // This operation allows global opacity decay, but only split rows
            // may move. The in-place write must be visible on the parent.
            if (role == Role::Survivor && transform_xor != [0; 10])
                || (role == Role::UpdatedParent && transform_xor == [0; 10])
            {
                return Err(Error::Parameters);
            }
            rows.push(Row {
                source: before.point(src),
                target: after.point(dst),
                role,
                transform_xor,
                opacity_xor: opacity(old, src) ^ opacity(op.parameters, slot),
            });
            old_to_new[src].push(dst);
        }
        let event = Event {
            before: a,
            after: b,
            deleted,
            splits,
            rows,
            order: op.order.to_vec(),
            old_to_new,
        };
        let result = Self {
            before,
            after,
            event,
        };
        result.replay(&result.event, a)?;
        Ok(result)
    }

    pub fn before(&self) -> &Model {
        &self.before
    }
    pub fn after(&self) -> &Model {
        &self.after
    }
    pub fn event(&self) -> &Event {
        &self.event
    }

    fn validate(&self, event: &Event) -> Result<(), Error> {
        let actual = &self.event;
        if event.before != actual.before || event.after != actual.after {
            return Err(Error::Version);
        }
        if event.deleted != actual.deleted {
            return Err(Error::Deletion);
        }
        if event.rows.len() != actual.rows.len() {
            return Err(Error::MissingRow);
        }
        if event.order != actual.order {
            return Err(Error::Reorder);
        }
        let mut targets = HashSet::new();
        if event.rows.iter().any(|r| !targets.insert(r.target.row)) {
            return Err(Error::DuplicateTarget);
        }
        unique(event.rows.iter().map(|r| r.target.id))?;
        for (row, expected) in event.rows.iter().zip(&actual.rows) {
            if row.role != expected.role {
                return Err(Error::InvalidRole);
            }
            if row.source != expected.source {
                return Err(if row.role == Role::Child {
                    Error::InvalidParent
                } else {
                    Error::InvalidSource
                });
            }
            if row.target.row != expected.target.row {
                return Err(Error::Reorder);
            }
            if row.target.id != expected.target.id {
                return Err(Error::InvalidIdentity);
            }
        }
        if event.splits != actual.splits {
            return Err(Error::InvalidSplit);
        }
        if event.old_to_new != actual.old_to_new {
            return Err(Error::ReverseMap);
        }
        Ok(())
    }

    /// Replay from either named endpoint. The other snapshot is used only
    /// as an oracle. Always check both directions, including the appended
    /// rows that would otherwise be discarded on a reverse-only replay.
    pub fn replay(&self, event: &Event, from: Version) -> Result<Model, Error> {
        if from != self.before.version && from != self.after.version {
            return Err(Error::Version);
        }
        self.validate(event)?;
        let forward = event.apply(&self.before, true)?;
        self.after.verify(&forward)?;
        let reverse = event.apply(&self.after, false)?;
        self.before.verify(&reverse)?;
        Ok(if from == event.before {
            forward
        } else {
            reverse
        })
    }
}

impl Event {
    // Called only after topology validation. Reverse traversal uses each
    // surviving row once and restores deleted data from the tombstones.
    fn apply(&self, from: &Model, forward: bool) -> Result<Model, Error> {
        let n = if forward {
            self.rows.len()
        } else {
            self.old_to_new.len()
        };
        let p = &from.parameters;
        let k = p.sh_count();
        let mut ids = vec![0; n];
        let mut transforms = vec![[0.; 10]; n];
        let mut colors = vec![0.; n * k * 3];
        let mut logits = vec![0.; n];
        let mut issued = from.last_issued;
        for r in &self.rows {
            if r.role == Role::Child {
                if forward {
                    issued += 1;
                } else {
                    issued -= 1;
                    continue;
                }
            }
            let (src, dst) = if forward {
                (r.source, r.target)
            } else {
                (r.target, r.source)
            };
            let i = dst.row;
            ids[i] = dst.id;
            let bits = transform(p, src.row);
            transforms[i] = std::array::from_fn(|j| f32::from_bits(bits[j] ^ r.transform_xor[j]));
            logits[i] = f32::from_bits(opacity(p, src.row) ^ r.opacity_xor);
            colors[i * k * 3..(i + 1) * k * 3].copy_from_slice(sh(p, src.row));
        }
        if !forward {
            for d in &self.deleted {
                let i = d.source.row;
                ids[i] = d.source.id;
                transforms[i] = d.transform.map(f32::from_bits);
                logits[i] = f32::from_bits(d.opacity);
                for (dst, &src) in colors[i * k * 3..(i + 1) * k * 3].iter_mut().zip(&d.sh) {
                    *dst = f32::from_bits(src);
                }
            }
        }
        Ok(Model {
            version: if forward { self.after } else { self.before },
            ids,
            last_issued: issued,
            parameters: PackedGaussians::from_parts(
                n,
                k,
                transforms.into_flattened(),
                colors,
                logits,
            )
            .map_err(|_| Error::Parameters)?,
        })
    }
}

#[cfg(test)]
mod tests;
