use spirula_core::CancelToken;
use spirula_train::{RelocationPlanBudget, RelocationPlanInput, plan_relocation};
#[test]
fn pairs_dead_destinations_with_live_weighted_donors_and_respects_cap() {
    let xs = vec![
        RelocationPlanInput {
            score: 4.,
            dead: false,
            oversize: 1.,
        },
        RelocationPlanInput {
            score: 1.,
            dead: true,
            oversize: 0.,
        },
        RelocationPlanInput {
            score: 2.,
            dead: false,
            oversize: 2.,
        },
        RelocationPlanInput {
            score: 3.,
            dead: true,
            oversize: 0.,
        },
    ];
    let p = plan_relocation(
        &xs,
        4,
        6,
        5,
        2,
        0.5,
        RelocationPlanBudget {
            max_sources: 8,
            max_host_bytes: 1 << 20,
        },
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(p.donors.len(), 2);
    assert_eq!(p.destinations, [1, 3]);
    assert_eq!(p.num_dead, 2);
    assert_eq!(p.split_budget, 2);
    assert_eq!(p.eligible_donors, 2);
}
#[test]
fn no_dead_or_no_positive_donor_is_a_safe_empty_plan() {
    let xs = vec![
        RelocationPlanInput {
            score: 0.,
            dead: false,
            oversize: 0.
        };
        3
    ];
    let p = plan_relocation(
        &xs,
        3,
        3,
        1,
        2,
        1.,
        RelocationPlanBudget {
            max_sources: 3,
            max_host_bytes: 1 << 20,
        },
        &CancelToken::new(),
    )
    .unwrap();
    assert!(p.donors.is_empty());
    assert!(p.destinations.is_empty());
    assert_eq!(p.split_budget, 0);
}

#[test]
fn relocation_at_capacity_never_uses_dead_or_zero_weight_donors() {
    let inputs = [
        RelocationPlanInput {
            score: 0.0,
            dead: false,
            oversize: 0.0,
        },
        RelocationPlanInput {
            score: 1.0,
            dead: true,
            oversize: 0.0,
        },
        RelocationPlanInput {
            score: 1.0,
            dead: false,
            oversize: 0.0,
        },
        RelocationPlanInput {
            score: 1.0,
            dead: true,
            oversize: 0.0,
        },
    ];
    let plan = plan_relocation(
        &inputs,
        4,
        4,
        5,
        4,
        1.0,
        RelocationPlanBudget {
            max_sources: 4,
            max_host_bytes: 1024,
        },
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(plan.num_dead, 2);
    assert_eq!(plan.donors, [2]);
    assert_eq!(plan.destinations, [1]);
}
