//! v1 logical state, independent of a file format and of device handles.
mod fields;
mod payload;
mod sampling;
pub use fields::*;
pub use sampling::*;

use crate::{
    LearningRates, PackedGaussians,
    retrain::{AdamState, Planes, Schedule},
};
use std::collections::BTreeSet;

pub const VERSION: u32 = 1;
pub const ENGINE: &str = concat!(
    "pensieve-engine/",
    env!("CARGO_PKG_VERSION"),
    "/adam-v1/brush-f0c682cc"
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Path {
    Photo,
    Fixed,
    Internal,
    /// Synthetic-128 only: retire ID 2, split one survivor, then repack.
    /// Persisted in CONF and the project layout, including before the trigger.
    Replacement = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Dtype {
    F32,
    F16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lineage {
    pub source_run: u64,
    pub source_step: u32,
    /// Digest of the sealed record, including baseline, mapping and bake.
    pub record: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    pub dataset: [u8; 32],
    pub run: u64,
    pub asset: u64,
    pub lineage: Option<Lineage>,
}

/// Immutable expectations established at construction, never taken from an
/// incoming checkpoint. Only the local synthetic audit admits a split.
#[derive(Clone, Debug, PartialEq)]
pub struct Contract {
    pub engine: String,
    pub backend: String,
    pub binding: Binding,
    pub split: Vec<u64>,
    pub seed: Option<u64>,
    pub schedule: Schedule,
    pub path: Path,
    pub split_step: Option<u32>,
    pub degree: u32,
    pub initial_count: u64,
    pub bounds: [[f64; 3]; 2],
}

#[derive(Clone, Debug)]
pub struct Manifest {
    pub version: u32,
    pub contract: Contract,
    pub fields: BTreeSet<Field>,
    pub dtype: Dtype,
    pub step: u32,
    pub cursor: u64,
    pub adam_count: u32,
    pub split_parent: Option<u64>,
    pub topology: u64,
    pub data: u64,
    pub ids: Vec<u64>,
    pub last_issued: u64,
}

#[derive(Clone, Debug)]
pub struct Snapshot {
    pub manifest: Manifest,
    pub model: PackedGaussians,
    pub adam: AdamState,
    pub statistics: Option<Planes>,
}

/// Read-only projection of a validated v1 update. All parameter groups
/// share the independent Adam counter, including newly reset split rows.
/// Only Schedule and Step are stored for rate progression. There is no
/// mutable rate cache or second scheduler to checkpoint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptimizerProgress {
    pub step: u32,
    pub updates: u32,
    pub applied: LearningRates,
    pub next: Option<LearningRates>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rejection {
    NotReady,
    Budget,
    DeviceLost,
    InStep,
    Unflushed,
    Synchronization,
    OutOfSync,
    Readback,
    Upload,
    UploadMismatch(Field),
    Refinement,
    Version,
    Engine,
    Backend,
    Dataset,
    Branch,
    Configuration,
    Degree,
    Dimensions,
    Dtype,
    Missing(Field),
    Unexpected(Field),
    Step,
    Cursor,
    AdamCount,
    Identity,
    Generation,
    Value(Field),
    Bounds,
    Filter,
}

impl Contract {
    /// Replacement consumes one issued ID without increasing the row count.
    pub fn rows_at(&self, step: u32) -> u64 {
        self.initial_count
            + u64::from(self.path == Path::Internal && self.split_step.is_some_and(|s| s <= step))
    }

    fn generations(&self, step: u32) -> [u64; 3] {
        let pos = u64::from(step);
        if !self.split_step.is_some_and(|s| s <= step) {
            [0, pos, self.initial_count]
        } else if self.path == Path::Replacement {
            [3, pos + 4, 5]
        } else {
            [2, pos + 3, 5]
        }
    }

    fn row_ids(&self, step: u32) -> impl Iterator<Item = u64> {
        let mut count = self.initial_count;
        let mut reordered: &[u64] = &[];
        if self.split_step.is_some_and(|s| s <= step) {
            count = 0;
            reordered = if self.path == Path::Replacement {
                &[5, 4, 1, 3]
            } else {
                &[5, 1, 2, 3, 4]
            };
        }
        (1..=count).chain(reordered.iter().copied())
    }

    /// Canonical REFN block, derived from the trusted policy and validated parent.
    pub fn refinement_state(&self, step: u32, parent: u64) -> [u64; 14] {
        let trigger = self.split_step.unwrap_or_default();
        let done = trigger != 0 && step >= trigger;
        let phase = if trigger == 0 {
            0
        } else if !done {
            1
        } else if trigger == step {
            2
        } else {
            3
        };
        let last = if done { trigger } else { 0 };
        let replacement = self.path == Path::Replacement;
        [
            phase, // disabled / waiting / reset / accumulating
            trigger.into(),
            last.into(),
            (step - last).into(),
            0,                              // repeat interval
            0,                              // cooldown
            done as u64,                    // refinement operations
            done as u64,                    // densifications (all splits)
            0,                              // clones
            u64::from(done && replacement), // pruned rows
            parent,
            if done { 5 } else { 0 }, // issued child
            if trigger == 0 || replacement {
                0
            } else {
                0.1_f32.to_bits().into()
            }, // screen threshold
            if trigger == 0 {
                0
            } else {
                self.initial_count + u64::from(!replacement)
            }, // point cap
        ]
    }

    pub fn fields(&self) -> BTreeSet<Field> {
        FIELDS
            .iter()
            .filter(|e| e.required(self.path))
            .map(|e| e.field)
            .collect()
    }

    pub fn check(&self) -> Result<(), Rejection> {
        use Rejection::*;
        if self.engine != ENGINE {
            return Err(Engine);
        }
        if self.backend.is_empty() {
            return Err(Backend);
        }
        let b = &self.binding;
        if b.run == 0
            || b.asset == 0
            || b.lineage.as_ref().is_some_and(|l| {
                l.source_step == 0
                    || l.source_run == 0
                    || l.source_run == b.run
                    || l.record == [0; 32]
            })
        {
            return Err(Branch);
        }
        if b.dataset == [0; 32]
            || self.split.is_empty()
            || self.split.iter().collect::<BTreeSet<_>>().len() != self.split.len()
        {
            return Err(Dataset);
        }
        if self.initial_count == 0 || self.initial_count > u64::from(u32::MAX) {
            return Err(Dimensions);
        }
        if self.degree > 4 {
            return Err(Degree);
        }
        if self.schedule.rates(0).is_err()
            || self.schedule.steps > i32::MAX as u32
            || self.seed.is_none() != (self.path == Path::Photo)
            || (self.path == Path::Replacement && self.split_step.is_none())
            || self.split_step.is_some_and(|s| {
                !matches!(self.path, Path::Internal | Path::Replacement)
                    || s == 0
                    || s > self.schedule.steps
                    || self.initial_count != 4
                    || self.degree != 1
            })
        {
            return Err(Configuration);
        }
        let [lo, hi] = self.bounds;
        if lo
            .into_iter()
            .zip(hi)
            .any(|(a, b)| !a.is_finite() || !b.is_finite() || a > b)
        {
            return Err(Bounds);
        }
        Ok(())
    }

    pub fn epoch_order(&self, position: u64) -> Vec<u64> {
        let mut order = self.split.clone();
        if let Some(seed) = self.seed
            && !order.is_empty()
        {
            let mut indices = vec![0; order.len()];
            permutation(&mut indices, seed, position / order.len() as u64);
            for (id, index) in order.iter_mut().zip(indices) {
                *id = self.split[index];
            }
        }
        order
    }

    /// Validate metadata and all typed blocks before any upload or publication.
    pub fn validate(&self, snapshot: &Snapshot) -> Result<(), Rejection> {
        self.optimizer_progress(snapshot).map(|_| ())
    }

    /// Validate the complete snapshot against this independently bound
    /// contract. Use the training scheduler itself for both sides of the
    /// cut, including the final update (which has no successor).
    pub fn optimizer_progress(&self, snapshot: &Snapshot) -> Result<OptimizerProgress, Rejection> {
        use Rejection::*;
        let m = &snapshot.manifest;
        let c = &m.contract;
        if m.version != VERSION {
            return Err(Version);
        }
        if c.engine != self.engine {
            return Err(Engine);
        }
        if c.backend != self.backend {
            return Err(Backend);
        }
        if c.binding.dataset != self.binding.dataset || c.split != self.split {
            return Err(Dataset);
        }
        if c.binding != self.binding {
            return Err(Branch);
        }
        if c.schedule != self.schedule
            || c.seed != self.seed
            || c.path != self.path
            || c.split_step != self.split_step
        {
            return Err(Configuration);
        }
        if c.degree != self.degree || snapshot.model.sh_count() != (c.degree as usize + 1).pow(2) {
            return Err(Degree);
        }
        if c.initial_count != self.initial_count {
            return Err(Dimensions);
        }
        c.check()?;
        if c.bounds.map(|v| v.map(f64::to_bits)) != self.bounds.map(|v| v.map(f64::to_bits)) {
            return Err(Bounds);
        }
        if m.dtype != crate::checkpoint::Dtype::F32 {
            return Err(Dtype);
        }
        let required = self.fields();
        if let Some(&f) = required.difference(&m.fields).next() {
            return Err(Missing(f));
        }
        if let Some(&f) = m.fields.difference(&required).next() {
            return Err(Unexpected(f));
        }
        if m.step == 0 || m.step > c.schedule.steps {
            return Err(Step);
        }
        if m.cursor != u64::from(m.step) {
            return Err(Cursor);
        }

        if m.adam_count != m.step {
            return Err(AdamCount);
        }
        let split = c.split_step.is_some_and(|s| m.step >= s);
        let n = snapshot.model.len();
        if n as u64 != c.rows_at(m.step) || m.ids.len() != n {
            return Err(Dimensions);
        }
        let [topology, data, issued] = c.generations(m.step);
        if m.topology != topology || m.data != data {
            return Err(Generation);
        }
        if m.last_issued != issued
            || !m.ids.iter().copied().eq(c.row_ids(m.step))
            || m.split_parent.is_some() != split
            || m.split_parent
                .is_some_and(|id| id == 0 || id > c.initial_count || !m.ids.contains(&id))
        {
            return Err(Identity);
        }
        let p = &snapshot.model;
        for (field, values) in [
            (Field::Transform, p.transforms()),
            (Field::Sh, p.sh()),
            (Field::Opacity, p.opacity_logits()),
        ] {
            if !values.iter().all(|v| v.is_finite()) {
                return Err(Value(field));
            }
        }
        let check = |planes: &Planes, fields: [Field; 3], shapes: [&[usize]; 3], positive: bool| {
            for ((plane, shape), field) in planes.iter().zip(shapes).zip(fields) {
                if plane.shape != shape || shape.iter().product::<usize>() != plane.values.len() {
                    return Err(Dimensions);
                }
                if plane
                    .values
                    .iter()
                    .any(|v| !v.is_finite() || (positive && *v < 0.))
                {
                    return Err(Value(field));
                }
            }
            Ok(())
        };
        check(
            &snapshot.adam.first,
            [Field::MeanTransform, Field::MeanSh, Field::MeanOpacity],
            [&[n, 10], &[n, p.sh_count(), 3], &[n]],
            false,
        )?;
        check(
            &snapshot.adam.second,
            [
                Field::VarianceTransform,
                Field::VarianceSh,
                Field::VarianceOpacity,
            ],
            [&[n, 10], &[n, 1, 1], &[n]],
            true,
        )?;
        if c.split_step == Some(m.step) {
            for plane in snapshot.adam.first.iter().chain(&snapshot.adam.second) {
                for (id, row) in m
                    .ids
                    .iter()
                    .zip(plane.values.chunks_exact(plane.values.len() / n))
                {
                    if (*id == m.last_issued || Some(*id) == m.split_parent)
                        && row.iter().any(|&v| v.to_bits() != 0)
                    {
                        return Err(Refinement);
                    }
                }
            }
        }
        match (&snapshot.statistics, c.path) {
            (None, Path::Photo) => (),
            (Some(_), Path::Photo) => return Err(Unexpected(Field::Weight)),
            (None, _) => return Err(Missing(Field::Weight)),
            (Some(planes), _) => {
                let fields = [Field::Weight, Field::Visibility, Field::Radius];
                check(planes, fields, [&[n]; 3], true)?;
                if c.split_step == Some(m.step) {
                    for (plane, field) in planes.iter().zip(fields) {
                        if plane.values.iter().any(|&v| v != 0.) {
                            return Err(Value(field));
                        }
                    }
                }
            }
        }
        let rates = |completed| self.schedule.rates(completed).map_err(|_| Configuration);
        Ok(OptimizerProgress {
            step: m.step,
            updates: m.adam_count,
            applied: rates(m.step - 1)?,
            next: (m.step < self.schedule.steps)
                .then(|| rates(m.step))
                .transpose()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrain::Plane;

    #[test]
    fn photo_contract_accepts_decaying_schedule_and_computes_exact_resume_rates() {
        let initial = LearningRates {
            position: 1e-4,
            rotation: 1e-3,
            scale: 5e-3,
            color_dc: 2e-3,
            color_rest: 2e-4,
            opacity: 1.2e-2,
        };
        let schedule =
            Schedule::with_position_decay(initial, 1_000, Schedule::DEFAULT_POSITION_DECAY_RATIO);
        let contract = Contract {
            engine: ENGINE.into(),
            backend: "Metal/test".into(),
            binding: Binding {
                dataset: [0x5a; 32],
                run: 7,
                asset: 11,
                lineage: None,
            },
            split: vec![1, 2, 3],
            seed: None,
            schedule,
            path: Path::Photo,
            split_step: None,
            degree: 0,
            initial_count: 1,
            bounds: [[-1.0; 3], [1.0; 3]],
        };
        assert_eq!(contract.check(), Ok(()));

        let step = 37_u32;
        let model = PackedGaussians::from_parts(
            1,
            1,
            vec![0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, -2.0, -2.0, -2.0],
            vec![0.1, 0.2, 0.3],
            vec![0.0],
        )
        .unwrap();
        let adam = AdamState {
            first: [
                Plane {
                    shape: vec![1, 10],
                    values: vec![0.0; 10],
                },
                Plane {
                    shape: vec![1, 1, 3],
                    values: vec![0.0; 3],
                },
                Plane {
                    shape: vec![1],
                    values: vec![0.0],
                },
            ],
            second: [
                Plane {
                    shape: vec![1, 10],
                    values: vec![0.0; 10],
                },
                Plane {
                    shape: vec![1, 1, 1],
                    values: vec![0.0],
                },
                Plane {
                    shape: vec![1],
                    values: vec![0.0],
                },
            ],
        };
        let snapshot = Snapshot {
            manifest: Manifest {
                version: VERSION,
                contract: contract.clone(),
                fields: contract.fields(),
                dtype: Dtype::F32,
                step,
                cursor: u64::from(step),
                adam_count: step,
                split_parent: None,
                topology: 0,
                data: u64::from(step),
                ids: vec![1],
                last_issued: 1,
            },
            model,
            adam,
            statistics: None,
        };
        let progress = contract.optimizer_progress(&snapshot).unwrap();
        assert_eq!(
            progress.applied.position.to_bits(),
            schedule.rates(step - 1).unwrap().position.to_bits()
        );
        assert_eq!(
            progress.next.unwrap().position.to_bits(),
            schedule.rates(step).unwrap().position.to_bits()
        );
        assert!(progress.next.unwrap().position < progress.applied.position);

        let mut mismatched = snapshot.clone();
        mismatched.manifest.contract.schedule.position_end = initial.position;
        assert_eq!(
            contract.optimizer_progress(&mismatched),
            Err(Rejection::Configuration)
        );
    }
}
