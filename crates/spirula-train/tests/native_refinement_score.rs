use spirula_core::{CancelReason, CancelToken};
use spirula_train::{
    NativeRefinementScoreState, RefinementDeadCriterion, RefinementScoreConfig,
    RefinementScoreInput, RefinementScoreMode,
};
fn cfg(mode: RefinementScoreMode) -> RefinementScoreConfig {
    RefinementScoreConfig {
        mode,
        score_power: 1.,
        max_screen_size: 2.,
        max_weight_half_life: 2.,
        min_opacity: 0.1,
        dead_after_steps: 3,
        dead_criterion: RefinementDeadCriterion::Either,
    }
}
fn input(
    score: f32,
    radius: f32,
    opacity_logit: f32,
    max_weight: f32,
    visits: u32,
) -> RefinementScoreInput {
    RefinementScoreInput {
        radius,
        score,
        score2: None,
        blend_weight: 0.,
        opacity_logit,
        max_weight,
        visits,
    }
}
#[test]
fn mean_max_geom_and_oversize_match_reference_transitions() {
    let c = CancelToken::new();
    let xs = vec![input(2., 4., 0., 0.8, 2), input(4., 1., 0., 0.7, 1)];
    let mut m = NativeRefinementScoreState::new(&xs, 0, &c).unwrap();
    let o = m
        .update(0, &xs, cfg(RefinementScoreMode::Mean), &c)
        .unwrap();
    assert_eq!(o.sample_scores, [2., 2.]);
    assert_eq!(o.oversize[0], 1.);
    let mut x = NativeRefinementScoreState::new(&xs, 0, &c).unwrap();
    let _ = x.update(0, &xs, cfg(RefinementScoreMode::Max), &c).unwrap();
    assert!(
        x.update(1, &xs, cfg(RefinementScoreMode::Max), &c)
            .unwrap()
            .sample_scores[0]
            > 0.
    );
    let mut g = NativeRefinementScoreState::new(&xs, 0, &c).unwrap();
    let _ = g
        .update(0, &xs, cfg(RefinementScoreMode::Geom), &c)
        .unwrap();
    assert!((g.accum()[0][0] - 1.).abs() < 1e-6);
}
#[test]
fn dead_criterion_combines_opacity_weight_and_stale_visit_streak() {
    let c = CancelToken::new();
    let xs = vec![
        input(1., 1., -20., 0.9, 2 << 16),
        input(1., 1., -20., 0.01, 1),
    ];
    let mut s = NativeRefinementScoreState::new(&xs, 4, &c).unwrap();
    assert_eq!(
        s.update(4, &xs, cfg(RefinementScoreMode::Mean), &c)
            .unwrap()
            .dead,
        [true, true]
    );
}
#[test]
fn cancellation_and_invalid_state_do_not_publish() {
    let c = CancelToken::new();
    let xs = vec![input(1., 1., 0., 0.5, 1)];
    let mut s = NativeRefinementScoreState::new(&xs, 0, &c).unwrap();
    c.request(CancelReason::User);
    assert!(
        s.update(0, &xs, cfg(RefinementScoreMode::Mean), &c)
            .is_err()
    );
    assert_eq!(s.accum(), &[[0., 0.]]);
}
