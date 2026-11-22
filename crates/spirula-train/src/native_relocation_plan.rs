//! S13.1 decision seam: pair dead destinations with weighted live donors.
//! Model/optimizer migration and publication remain a later transaction.
use crate::{NativeWeightedSampleBudget, native_weighted_sample_cpu};
use spirula_core::{CancelToken, DomainError, ErrorCode};
fn error(m: &str) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, m).expect("relocation error")
}
#[derive(Clone, Copy, Debug)]
pub struct RelocationPlanBudget {
    pub max_sources: u32,
    pub max_host_bytes: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct RelocationPlanInput {
    pub score: f32,
    pub dead: bool,
    pub oversize: f32,
}
#[derive(Clone, Debug, PartialEq)]
pub struct RelocationPlan {
    pub donors: Vec<u32>,
    pub destinations: Vec<u32>,
    pub num_dead: u32,
    pub eligible_donors: u32,
    pub split_budget: u32,
    pub oversize_total: f32,
}
#[allow(clippy::too_many_arguments)]
pub fn plan_relocation(
    inputs: &[RelocationPlanInput],
    current_count: u32,
    capacity: u32,
    seed: u32,
    max_relocate: u32,
    max_split_fraction: f32,
    budget: RelocationPlanBudget,
    cancel: &CancelToken,
) -> Result<RelocationPlan, DomainError> {
    cancel.check()?;
    let n = u32::try_from(inputs.len()).map_err(|_| error("relocation source overflow"))?;
    if n == 0
        || current_count > n
        || capacity < current_count
        || n > budget.max_sources
        || !max_split_fraction.is_finite()
        || !(0.0..=1.0).contains(&max_split_fraction)
    {
        return Err(error("relocation shape/capacity"));
    }
    let mut weights = crate::native_owner_refinement::reserve_rows(inputs.len())?;
    let mut mask = crate::native_owner_refinement::reserve_rows(inputs.len())?;
    let mut destinations = crate::native_owner_refinement::reserve_rows(current_count as usize)?;
    let mut oversize_total = 0.;
    for (i, x) in inputs.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        if !x.score.is_finite() || x.score < 0. || !x.oversize.is_finite() || x.oversize < 0. {
            return Err(error("relocation score input"));
        }
        weights.push([x.score, 0.]);
        mask.push(i32::from(!x.dead && x.score > 0.));
        oversize_total += x.oversize;
        if x.dead && (i as u32) < current_count {
            destinations.push(i as u32);
        }
    }
    let wanted = max_relocate.min(destinations.len() as u32);
    let split_budget = if max_split_fraction >= 1. {
        capacity - current_count
    } else {
        ((max_split_fraction * current_count as f32) as u32)
            .max(1)
            .min(capacity - current_count)
    };
    if wanted == 0 {
        return Ok(RelocationPlan {
            donors: vec![],
            destinations: vec![],
            num_dead: inputs.iter().filter(|x| x.dead).count() as u32,
            eligible_donors: 0,
            split_budget,
            oversize_total,
        });
    }
    let sample = native_weighted_sample_cpu(
        &weights,
        Some(&mask),
        wanted,
        seed,
        NativeWeightedSampleBudget {
            max_sources: n,
            max_host_bytes: budget.max_host_bytes,
        },
        cancel,
    )?;
    let pairs = (sample.eligible as usize)
        .min(sample.selected.len())
        .min(destinations.len());
    destinations.truncate(pairs);
    let mut donors = sample.selected;
    donors.truncate(pairs);
    Ok(RelocationPlan {
        donors,
        destinations,
        num_dead: inputs.iter().filter(|x| x.dead).count() as u32,
        eligible_donors: sample.eligible,
        split_budget,
        oversize_total,
    })
}
