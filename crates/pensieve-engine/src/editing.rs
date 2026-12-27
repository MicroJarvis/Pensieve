//! Resident optimizer state for an editable model. One row owns both sets
//! of side data so a compaction cannot select different sources for them.
use crate::{
    PackedGaussians, StepError,
    refinement::{Refinement, Role},
};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrainingRow<A, S> {
    pub adam: A,
    pub statistics: S,
}

/// An optimizer result is private until the scheduled refinement has joined.
/// The join consumes the backend's in-flight operation, including its fence.
/// A backend without a complete, readable state cannot use this port.
pub struct Optimized<A, S> {
    pub parameters: PackedGaussians,
    pub rows: Vec<TrainingRow<A, S>>,
    pub refinement: Option<Box<dyn FnOnce() -> Result<Refinement, StepError> + Send>>,
}

pub struct TrainingRows<A, S> {
    pub optimizer_generation: u64,
    pub statistics_generation: u64,
    pub rows: Vec<TrainingRow<A, S>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowError {
    GenerationExhausted,
    InvalidSource,
}

impl<A: Clone + Default, S: Clone + Default> TrainingRows<A, S> {
    fn advance(&self, rows: Vec<TrainingRow<A, S>>) -> Result<Self, RowError> {
        let next = |n: u64| n.checked_add(1).ok_or(RowError::GenerationExhausted);
        Ok(Self {
            optimizer_generation: next(self.optimizer_generation)?,
            statistics_generation: next(self.statistics_generation)?,
            rows,
        })
    }

    /// Gather the optimizer and statistics for an edit in the scene's order.
    pub fn gather(&self, keep: &[usize]) -> Result<Self, RowError> {
        let rows = keep
            .iter()
            .map(|&i| self.rows.get(i).cloned().ok_or(RowError::InvalidSource))
            .collect::<Result<_, _>>()?;
        self.advance(rows)
    }

    /// The optimizer ran on the old row order. Carry surviving rows through
    /// the authenticated permutation, retire pruned rows and initialize new
    /// children with the backend's default moments and statistics.
    pub fn after_step(
        &self,
        rows: Vec<TrainingRow<A, S>>,
        refinement: Option<&Refinement>,
    ) -> Result<Self, RowError> {
        if rows.len() != self.rows.len() {
            return Err(RowError::InvalidSource);
        }
        let Some(refinement) = refinement else {
            return self.advance(rows);
        };
        if refinement.before().ids.len() != rows.len() {
            return Err(RowError::InvalidSource);
        }
        self.advance(
            refinement
                .event()
                .rows
                .iter()
                .map(|r| match r.role {
                    Role::Child => TrainingRow::default(),
                    Role::Survivor | Role::UpdatedParent => rows[r.source.row].clone(),
                })
                .collect(),
        )
    }
}
