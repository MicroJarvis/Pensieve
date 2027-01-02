use super::*;

#[test]
fn densification_config_validation_and_schedules() {
    let default_cfg = DensificationConfig::default();
    default_cfg.validate().unwrap();
    assert!((default_cfg.ssim_weight - 0.2).abs() < 1e-6);
    assert!(!default_cfg.should_refine(1));
    assert!(!default_cfg.should_refine(99));
    assert!(default_cfg.should_refine(100));
    assert!(!default_cfg.should_refine(150));
    assert!(default_cfg.should_refine(200));
    assert!(default_cfg.should_refine(15_000));
    assert!(!default_cfg.should_refine(15_100));

    // Opacity reset only runs mid-training with >= 500 steps remaining before refine_stop.
    assert!(default_cfg.should_reset_opacity(3_000));
    assert!(default_cfg.should_reset_opacity(12_000));
    assert!(!default_cfg.should_reset_opacity(15_000));

    let short = DensificationConfig::for_total_steps(80);
    short.validate().unwrap();
    assert_eq!(short.refine_start, 20);
    assert_eq!(short.refine_every, 20);
    assert_eq!(short.refine_stop, 60);
    assert_eq!(short.opacity_reset_every, 0);
    assert!(short.should_refine(20));
    assert!(short.should_refine(40));
    assert!(short.should_refine(60));
    assert!(!short.should_refine(80));

    let smoke = DensificationConfig::for_total_steps(8);
    smoke.validate().unwrap();
    assert!(!smoke.should_refine(8));

    let disabled = DensificationConfig::disabled();
    disabled.validate().unwrap();
    assert!(!disabled.should_refine(100));

    // Reject invalid settings.
    for mut bad in [
        DensificationConfig {
            ssim_weight: -0.1,
            ..default_cfg
        },
        DensificationConfig {
            ssim_weight: 1.5,
            ..default_cfg
        },
        DensificationConfig {
            ssim_weight: f32::NAN,
            ..default_cfg
        },
        DensificationConfig {
            refine_every: 0,
            ..default_cfg
        },
        DensificationConfig {
            refine_start: 200,
            refine_stop: 100,
            ..default_cfg
        },
        DensificationConfig {
            max_splats: 0,
            ..default_cfg
        },
        DensificationConfig {
            min_splats: 0,
            ..default_cfg
        },
        DensificationConfig {
            prune_opacity_threshold: 1.0,
            ..default_cfg
        },
        DensificationConfig {
            adam_prune_fraction: -0.01,
            ..default_cfg
        },
        DensificationConfig {
            adam_prune_fraction: 0.6,
            ..default_cfg
        },
        DensificationConfig {
            adam_prune_fraction: f32::NAN,
            ..default_cfg
        },
        DensificationConfig {
            min_growth_opacity: -0.01,
            ..default_cfg
        },
        DensificationConfig {
            min_growth_opacity: 1.0,
            ..default_cfg
        },
        DensificationConfig {
            min_growth_opacity: f32::NAN,
            ..default_cfg
        },
        DensificationConfig {
            max_growth_fraction: -0.01,
            ..default_cfg
        },
        DensificationConfig {
            max_growth_fraction: 1.1,
            ..default_cfg
        },
        DensificationConfig {
            max_growth_fraction: f32::NAN,
            ..default_cfg
        },
        DensificationConfig {
            evidence_vis_prior: -1.0,
            ..default_cfg
        },
        DensificationConfig {
            evidence_vis_prior: f32::NAN,
            ..default_cfg
        },
    ] {
        assert!(bad.validate().is_err(), "expected error for {bad:?}");
        bad.enabled = false;
        if bad.ssim_weight.is_finite() && (0.0..=1.0).contains(&bad.ssim_weight) {
            assert!(bad.validate().is_ok());
        }
    }
}

#[test]
fn opacity_reset_schedule_windows_across_step_budgets() {
    // Short runs (< 900 steps) never trigger opacity reset so late-stage Gaussians
    // are never dimmed without a sufficient recovery window.
    for total in [8_u32, 80, 400, 800] {
        let cfg = DensificationConfig::for_total_steps(total);
        cfg.validate().unwrap();
        assert_eq!(cfg.opacity_reset_every, 0, "unexpected reset for {total}");
        for step in (100..=total).step_by(100) {
            assert!(
                !cfg.should_reset_opacity(step),
                "step {step} should not reset for total={total}"
            );
        }
    }

    // Fast 1,000-step run: single gentle reset at step 400 (600 recovery steps left),
    // never in the late tail (500..=1000).
    let fast = DensificationConfig::for_total_steps(1_000);
    fast.validate().unwrap();
    assert_eq!(fast.opacity_reset_every, 400);
    assert_eq!(fast.opacity_reset_stop, 500);
    assert!((fast.opacity_reset_value - 0.12).abs() < 1e-6);
    assert!(!fast.should_reset_opacity(100));
    assert!(!fast.should_reset_opacity(300));
    assert!(fast.should_reset_opacity(400));
    assert!(!fast.should_reset_opacity(500));
    assert!(!fast.should_reset_opacity(700));
    assert!(!fast.should_reset_opacity(800));
    assert!(!fast.should_reset_opacity(1_000));

    // Medium 3,000-step run: resets at 1,000 and 2,000 (1,000 recovery steps left).
    let medium = DensificationConfig::for_total_steps(3_000);
    medium.validate().unwrap();
    assert_eq!(medium.refine_stop, 2_250);
    assert_eq!(medium.opacity_reset_every, 1_000);
    assert_eq!(medium.opacity_reset_stop, 2_250);
    assert!((medium.opacity_reset_value - 0.05).abs() < 1e-6);
    assert!((medium.adam_prune_fraction - DEFAULT_ADAM_PRUNE_FRACTION).abs() < 1e-6);
    let medium_resets: Vec<u32> = (1..=3_000)
        .filter(|&s| medium.should_reset_opacity(s))
        .collect();
    assert_eq!(medium_resets, vec![1_000, 2_000]);
    assert!(medium.should_refine(2_200));
    assert!(!medium.should_refine(2_300));

    // Quality 7,000-step run: classic 3,000 cadence fires at 3,000 only (4,000
    // recovery steps left) and never triggers a destructive reset at 6,000.
    let quality = DensificationConfig::for_total_steps(7_000);
    quality.validate().unwrap();
    assert_eq!(quality.refine_stop, 5_250);
    assert_eq!(quality.opacity_reset_every, 3_000);
    assert_eq!(quality.opacity_reset_stop, 4_750);
    assert!((quality.opacity_reset_value - 0.01).abs() < 1e-6);
    assert!((quality.adam_prune_fraction - DEFAULT_ADAM_PRUNE_FRACTION).abs() < 1e-6);
    let quality_resets: Vec<u32> = (1..=7_000)
        .filter(|&s| quality.should_reset_opacity(s))
        .collect();
    assert_eq!(quality_resets, vec![3_000]);
    assert!(quality.should_refine(5_200));
    assert!(!quality.should_refine(5_300));
    assert!(!quality.should_reset_opacity(6_000));

    // Long 30,000-step run: classic 3,000 cadence stopping >= 500 steps before refine_stop.
    let long = DensificationConfig::for_total_steps(30_000);
    long.validate().unwrap();
    assert_eq!(long.opacity_reset_every, 3_000);
    assert!(long.should_reset_opacity(3_000));
    assert!(long.should_reset_opacity(12_000));
    assert!(!long.should_reset_opacity(15_000));
}

#[test]
fn adam_second_moment_score_monotonicity_and_ranking() {
    let ref_scale = 0.05;

    // Strictly monotonic in v_opacity at fixed raw_opacity.
    let s_v0 = adam_opacity_importance_score(0.5, 0.0, ref_scale).unwrap();
    let s_v1 = adam_opacity_importance_score(0.5, 1e-4, ref_scale).unwrap();
    let s_v2 = adam_opacity_importance_score(0.5, 1e-2, ref_scale).unwrap();
    let s_v3 = adam_opacity_importance_score(0.5, 1.0, ref_scale).unwrap();
    assert!(s_v0 < s_v1 && s_v1 < s_v2 && s_v2 < s_v3);

    // Strictly monotonic in alpha (raw_opacity) at fixed v_opacity.
    let s_a0 = adam_opacity_importance_score(-3.0, 1e-2, ref_scale).unwrap();
    let s_a1 = adam_opacity_importance_score(0.0, 1e-2, ref_scale).unwrap();
    let s_a2 = adam_opacity_importance_score(2.0, 1e-2, ref_scale).unwrap();
    let s_a3 = adam_opacity_importance_score(4.0, 1e-2, ref_scale).unwrap();
    assert!(s_a0 < s_a1 && s_a1 < s_a2 && s_a2 < s_a3);

    // High-alpha + high-v critical splats score dramatically higher than
    // low-alpha / low-v redundant splats, and lowest-score points are pruned first.
    let raw_opacities = vec![
        2.5,  // 0: high alpha (~0.92), high v -> critical
        2.0,  // 1: high alpha (~0.88), moderate v -> important
        0.5,  // 2: medium alpha (~0.62), high v -> important
        0.0,  // 3: medium alpha (0.50), moderate v
        -1.5, // 4: low alpha (~0.18), moderate v -> redundant
        -2.5, // 5: very low alpha (~0.076), tiny v -> most redundant
        -2.0, // 6: low alpha (~0.12), zero v -> second most redundant
        1.5,  // 7: high alpha (~0.82), moderate v
        1.0,  // 8: high alpha (~0.73), moderate v
        0.8,  // 9: medium-high alpha, moderate v
    ];
    let v_opacity = vec![1e-2, 5e-3, 1e-2, 2e-3, 1e-3, 1e-6, 0.0, 3e-3, 3e-3, 2e-3];
    let survivors: Vec<usize> = (0..10).collect();

    let pruned_20 =
        select_adam_second_moment_prune(&survivors, &raw_opacities, &v_opacity, 0.20, 1);
    assert_eq!(pruned_20.len(), 2);
    assert!(
        pruned_20.contains(&5),
        "expected lowest alpha+v splat 5 pruned: {pruned_20:?}"
    );
    assert!(
        pruned_20.contains(&6),
        "expected low alpha zero-v splat 6 pruned: {pruned_20:?}"
    );
    assert!(!pruned_20.contains(&0));
    assert!(!pruned_20.contains(&1));

    // Scale invariance: scaling all v_opacity by a positive constant preserves ranking.
    let v_scaled: Vec<f32> = v_opacity.iter().map(|v| v * 1e-4).collect();
    let pruned_scaled =
        select_adam_second_moment_prune(&survivors, &raw_opacities, &v_scaled, 0.20, 1);
    assert_eq!(pruned_20, pruned_scaled);
}

#[test]
fn adam_second_moment_prune_caps_degradation_and_floor() {
    let raw_opacities = vec![0.0_f32; 25];
    let v_opacity: Vec<f32> = (1..=25).map(|i| i as f32 * 1e-3).collect();
    let survivors: Vec<usize> = (0..25).collect();

    // Conservative percentage cap: floor(25 * 0.06) == 1 (strictly <= 6%).
    let pruned_6 = select_adam_second_moment_prune(&survivors, &raw_opacities, &v_opacity, 0.06, 1);
    assert_eq!(pruned_6, vec![0]);

    // floor(25 * 0.08) == 2 (strictly <= 8%).
    let pruned_8 = select_adam_second_moment_prune(&survivors, &raw_opacities, &v_opacity, 0.08, 1);
    assert_eq!(pruned_8, vec![0, 1]);

    // Minimum floor constraint prevents pruning below min_keep.
    let pruned_floor =
        select_adam_second_moment_prune(&survivors, &raw_opacities, &v_opacity, 0.50, 24);
    assert_eq!(pruned_floor.len(), 1);

    let pruned_at_floor =
        select_adam_second_moment_prune(&survivors, &raw_opacities, &v_opacity, 0.50, 25);
    assert!(pruned_at_floor.is_empty());

    // Safe degradation on all-zero v_opacity (e.g. cold or freshly reset moments).
    let all_zero = vec![0.0_f32; 25];
    assert!(
        select_adam_second_moment_prune(&survivors, &raw_opacities, &all_zero, 0.20, 1).is_empty()
    );

    // Safe degradation on non-finite or negative v_opacity.
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e-5] {
        let mut bad_v = v_opacity.clone();
        bad_v[12] = bad_val;
        assert!(
            select_adam_second_moment_prune(&survivors, &raw_opacities, &bad_v, 0.20, 1).is_empty(),
            "expected safe degradation for bad v_opacity={bad_val}"
        );
    }

    // Safe degradation on mismatched lengths and zero/invalid fraction.
    assert!(
        select_adam_second_moment_prune(&survivors, &raw_opacities, &v_opacity[..10], 0.20, 1)
            .is_empty()
    );
    assert!(
        select_adam_second_moment_prune(&survivors, &raw_opacities, &v_opacity, 0.0, 1).is_empty()
    );
    assert!(
        select_adam_second_moment_prune(&survivors, &raw_opacities, &v_opacity, f32::NAN, 1)
            .is_empty()
    );
}

#[test]
fn progressive_sh_schedule_across_step_budgets() {
    use crate::{
        DEFAULT_PHOTO_SH_DEGREE, active_sh_degree_for_step, sh_coeffs_for_degree,
        sh_degree_interval_for_total_steps,
    };

    assert_eq!(DEFAULT_PHOTO_SH_DEGREE, 3);
    assert_eq!(sh_coeffs_for_degree(0), 1);
    assert_eq!(sh_coeffs_for_degree(1), 4);
    assert_eq!(sh_coeffs_for_degree(2), 9);
    assert_eq!(sh_coeffs_for_degree(3), 16);

    // Budget-adaptive interval: (total_steps / 4).clamp(150, 1_000).
    assert_eq!(sh_degree_interval_for_total_steps(80), 150);
    assert_eq!(sh_degree_interval_for_total_steps(400), 150);
    assert_eq!(sh_degree_interval_for_total_steps(600), 150);
    assert_eq!(sh_degree_interval_for_total_steps(1_000), 250);
    assert_eq!(sh_degree_interval_for_total_steps(3_000), 750);
    assert_eq!(sh_degree_interval_for_total_steps(4_000), 1_000);
    assert_eq!(sh_degree_interval_for_total_steps(7_000), 1_000);
    assert_eq!(sh_degree_interval_for_total_steps(30_000), 1_000);

    // Fast 1,000-step ramp: 0..250 -> deg 0, 250..500 -> deg 1, 500..750 -> deg 2, 750..1000 -> deg 3.
    let fast_interval = sh_degree_interval_for_total_steps(1_000);
    assert_eq!(active_sh_degree_for_step(0, fast_interval, 3), 0);
    assert_eq!(active_sh_degree_for_step(249, fast_interval, 3), 0);
    assert_eq!(active_sh_degree_for_step(250, fast_interval, 3), 1);
    assert_eq!(active_sh_degree_for_step(499, fast_interval, 3), 1);
    assert_eq!(active_sh_degree_for_step(500, fast_interval, 3), 2);
    assert_eq!(active_sh_degree_for_step(749, fast_interval, 3), 2);
    assert_eq!(active_sh_degree_for_step(750, fast_interval, 3), 3);
    assert_eq!(active_sh_degree_for_step(999, fast_interval, 3), 3);
    assert_eq!(active_sh_degree_for_step(5_000, fast_interval, 3), 3);

    // Quality 7,000-step ramp matches classic 3DGS 1,000 steps per band.
    let quality_interval = sh_degree_interval_for_total_steps(7_000);
    assert_eq!(active_sh_degree_for_step(999, quality_interval, 3), 0);
    assert_eq!(active_sh_degree_for_step(1_000, quality_interval, 3), 1);
    assert_eq!(active_sh_degree_for_step(2_000, quality_interval, 3), 2);
    assert_eq!(active_sh_degree_for_step(3_000, quality_interval, 3), 3);

    // Disabled progressive ramp (interval = 0) activates full max_degree immediately.
    assert_eq!(active_sh_degree_for_step(0, 0, 3), 3);
    assert_eq!(active_sh_degree_for_step(0, 0, 0), 0);

    // Legacy DC-only model (max_degree = 0) stays at degree 0 for any interval.
    assert_eq!(active_sh_degree_for_step(0, 250, 0), 0);
    assert_eq!(active_sh_degree_for_step(999, 250, 0), 0);
}

#[test]
fn evidence_score_monotonicity_floater_gating_and_topk_determinism() {
    // 1. Strict monotonicity in avg_grad, vis_count, and opacity.
    let g1 = densify_evidence_score(0.005, 10.0, 0.7, 4.0).unwrap();
    let g2 = densify_evidence_score(0.010, 10.0, 0.7, 4.0).unwrap();
    assert!(g2 > g1);

    let v1 = densify_evidence_score(0.010, 1.0, 0.7, 4.0).unwrap();
    let v2 = densify_evidence_score(0.010, 5.0, 0.7, 4.0).unwrap();
    let v3 = densify_evidence_score(0.010, 30.0, 0.7, 4.0).unwrap();
    assert!(v1 < v2 && v2 < v3);

    let a1 = densify_evidence_score(0.010, 10.0, 0.08, 4.0).unwrap();
    let a2 = densify_evidence_score(0.010, 10.0, 0.40, 4.0).unwrap();
    let a3 = densify_evidence_score(0.010, 10.0, 0.90, 4.0).unwrap();
    assert!(a1 < a2 && a2 < a3);

    // Zero vis_prior disables visibility attenuation.
    let no_prior_1 = densify_evidence_score(0.010, 1.0, 0.8, 0.0).unwrap();
    let no_prior_20 = densify_evidence_score(0.010, 20.0, 0.8, 0.0).unwrap();
    assert!((no_prior_1 - no_prior_20).abs() < 1e-7);

    // Invalid inputs degrade cleanly to None.
    assert!(densify_evidence_score(-0.01, 10.0, 0.5, 4.0).is_none());
    assert!(densify_evidence_score(f32::NAN, 10.0, 0.5, 4.0).is_none());
    assert!(densify_evidence_score(0.01, 0.0, 0.5, 4.0).is_none());
    assert!(densify_evidence_score(0.01, 10.0, 0.0, 4.0).is_none());
    assert!(densify_evidence_score(0.01, 10.0, 0.5, -1.0).is_none());

    // 2. Low-opacity floater interception, evidence ranking, step budget cap,
    // and deterministic tie-breaking.
    // 8 surviving splats:
    //  0: floater (alpha=0.02 < 0.05) with huge grad & oversized screen -> BLOCKED
    //  1: single-view ghost (vis=1, alpha=0.10, grad=0.010) -> low evidence
    //  2: solid multi-view detail (vis=25, alpha=0.85, grad=0.009) -> high evidence
    //  3: tied solid detail A (vis=20, alpha=0.80, grad=0.008) -> tie with 5
    //  4: oversized screen valid splat (vis=4, alpha=0.40, grad=0.001, rad=0.8) -> prioritized first
    //  5: tied solid detail B (vis=20, alpha=0.80, grad=0.008) -> tie with 3 (loses on kept_pos)
    //  6: below grad threshold (vis=30, alpha=0.95, grad=0.001) -> filtered out
    //  7: tied solid detail C (vis=20, alpha=0.80, grad=0.008) -> tie with 3 & 5
    let survivors: Vec<usize> = (0..8).collect();
    let vis_count = vec![50.0, 1.0, 25.0, 20.0, 4.0, 20.0, 30.0, 20.0];
    let avg_grads = [1.0, 0.010, 0.009, 0.008, 0.001, 0.008, 0.001, 0.008];
    let grad_sum: Vec<f32> = avg_grads
        .iter()
        .zip(&vis_count)
        .map(|(g, v)| g * v)
        .collect();
    let max_radius = vec![0.9, 0.05, 0.05, 0.05, 0.8, 0.05, 0.05, 0.05];
    let raw_opacities = vec![
        inv_sigmoid_scalar(0.02), // 0: floater
        inv_sigmoid_scalar(0.10), // 1: low-vis low-alpha
        inv_sigmoid_scalar(0.85), // 2: strong evidence
        inv_sigmoid_scalar(0.80), // 3: tie A
        inv_sigmoid_scalar(0.40), // 4: oversized valid
        inv_sigmoid_scalar(0.80), // 5: tie B
        inv_sigmoid_scalar(0.95), // 6: low grad
        inv_sigmoid_scalar(0.80), // 7: tie C
    ];
    let mut transforms_host = vec![0.0_f32; 8 * 10];
    for i in 0..8 {
        transforms_host[i * 10 + 3] = 1.0;
        transforms_host[i * 10 + 7] = -2.0;
        transforms_host[i * 10 + 8] = -2.5;
        transforms_host[i * 10 + 9] = -3.0;
    }

    let cfg = DensificationConfig {
        growth_grad_threshold: 0.002,
        growth_select_fraction: 1.0,
        min_growth_opacity: 0.05,
        max_growth_fraction: 0.30, // ceil(8 * 0.30) = 3 top-K cap
        evidence_vis_prior: 4.0,
        max_screen_radius: 0.5,
        ..DensificationConfig::default()
    };

    let (ranked, growth_target) = select_growth_candidates(
        &survivors,
        &grad_sum,
        &vis_count,
        &max_radius,
        &raw_opacities,
        &transforms_host,
        0.05,
        cfg,
        100,
    );

    // Floater 0 and low-grad 6 must be excluded.
    let ranked_ids: Vec<usize> = ranked.iter().map(|c| c.kept_pos).collect();
    assert!(
        !ranked_ids.contains(&0),
        "low-opacity floater must be blocked"
    );
    assert!(
        !ranked_ids.contains(&6),
        "below-threshold splat must be excluded"
    );
    // Expected deterministic order:
    // 4 (oversized_screen=true), 2 (highest evidence despite slightly lower raw grad than 1),
    // then exact tie group 3 < 5 < 7 by kept_pos, then 1 (single-view low-alpha ghost).
    assert_eq!(ranked_ids, vec![4, 2, 3, 5, 7, 1]);
    // Step budget cap: ceil(8 * 0.30) = 3 -> selects [4, 2, 3], strictly deterministic.
    assert_eq!(growth_target, 3);
    let selected_ids: Vec<usize> = ranked[..growth_target].iter().map(|c| c.kept_pos).collect();
    assert_eq!(selected_ids, vec![4, 2, 3]);

    // Headroom cap strictly overrides when tighter than step_budget.
    let (_, tight_target) = select_growth_candidates(
        &survivors,
        &grad_sum,
        &vis_count,
        &max_radius,
        &raw_opacities,
        &transforms_host,
        0.05,
        cfg,
        2,
    );
    assert_eq!(tight_target, 2);
}

#[test]
fn principal_axis_split_scale_offset_and_optical_invariants() {
    // 1. Principal axis identification across x, y, z and deterministic tie-break x > y > z.
    for (log_scales, expected_axis) in [
        ([-1.0, -2.0, -3.0], 0usize),
        ([-2.5, -0.8, -3.0], 1usize),
        ([-2.5, -2.0, -0.5], 2usize),
        ([-1.5, -1.5, -1.5], 0usize),
        ([-2.0, -1.0, -1.0], 1usize),
    ] {
        let (k, offset) = principal_axis_split_factors(log_scales, 0.1, 0.5);
        for axis in 0..3 {
            if axis == expected_axis {
                assert!((k[axis] - FRAC_1_SQRT_2).abs() < 1e-6);
                assert!((offset[axis] - FRAC_1_SQRT_2).abs() < 1e-6);
                // Exact 2nd-moment covariance conservation: k^2 + d^2 == 1.
                assert!((k[axis] * k[axis] + offset[axis] * offset[axis] - 1.0).abs() < 1e-6);
            } else {
                // Orthogonal axes remain untouched -> zero off-diagonal covariance distortion.
                assert_eq!(k[axis], 1.0);
                assert_eq!(offset[axis], 0.0);
            }
        }
    }

    // 2. Oversized screen radius scales principal axis down while preserving k^2 + d^2 == 1.
    let (k_over, off_over) = principal_axis_split_factors([-2.0, -0.5, -1.5], 2.0, 0.5);
    assert_eq!(k_over[0], 1.0);
    assert_eq!(k_over[2], 1.0);
    assert_eq!(off_over[0], 0.0);
    assert_eq!(off_over[2], 0.0);
    assert!((k_over[1] - 0.25).abs() < 1e-6);
    assert!((k_over[1] * k_over[1] + off_over[1] * off_over[1] - 1.0).abs() < 1e-6);

    // Extreme screen radius clamps safely at 0.1 without NaN.
    let (k_clamp, off_clamp) = principal_axis_split_factors([-1.0, -2.0, -3.0], 50.0, 0.5);
    assert!((k_clamp[0] - 0.1).abs() < 1e-6);
    assert!((k_clamp[0] * k_clamp[0] + off_clamp[0] * off_clamp[0] - 1.0).abs() < 1e-6);

    // 3. Split transmittance conservation `1 - (1 - alpha)^(1/sqrt(2))` is strictly monotonic
    // and bounded within (0, alpha).
    let mut prev = 0.0_f32;
    for &alpha in &[0.05_f32, 0.2, 0.5, 0.8, 0.95] {
        let split_alpha = 1.0 - (1.0 - alpha).powf(FRAC_1_SQRT_2);
        assert!(split_alpha > prev && split_alpha < alpha);
        prev = split_alpha;
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use crate::{BrushViewer, PhotoTrainer, RenderCamera, SplatFields};
    use brush_loss::{ImageLossConfig, image_loss_eval, psnr};
    use brush_render::{TextureMode, render_splats};
    use glam::Quat;
    use image::{Rgb, RgbImage};
    use pensieve_engine::{LearningRates, checkpoint::Binding, retrain::Schedule};
    use pensieve_gpu::Source as GpuSource;
    use pensieve_reconstruction::{
        Calibration, Camera as Sensor, CameraId, Frame, Image, ImageId, Manifest, Raster,
        Reconstruction, Scale, ScalePolicy, Source as ReconstructionSource,
        VERSION as RECON_VERSION, WorldFrame, WorldToCamera,
    };
    use pensieve_scene::camera::ClipPlanes;

    fn run_in_child(test_name: &str, env_var: &str, body: impl FnOnce()) {
        if std::env::var_os(env_var).is_none() {
            let full = concat!(module_path!(), "::");
            let suffix = full.split_once("::").unwrap().1;
            let exact = format!("{suffix}{test_name}");
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &exact, "--nocapture"])
                .env(env_var, "1")
                .status()
                .unwrap();
            assert!(status.success(), "{exact} child failed with {status}");
            return;
        }
        body();
    }

    fn open_metal() -> (Gpu, BrushViewer) {
        let source = block_on(GpuSource::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
        drop(preview);
        (gpu, brush)
    }

    fn assert_four_ledgers_zero(gpu: &Gpu) {
        gpu.handles().wait(None).unwrap();
        let host = gpu.asset_store().cpu_ledger().snapshot();
        let dev = gpu.ledger().snapshot();
        assert_eq!(
            (host.active, host.reserved, dev.active, dev.reserved),
            (0, 0, 0, 0),
            "Host/GPU four-ledger did not drain: host={host:?} gpu={dev:?}"
        );
    }

    fn make_textured_views(side: u32, translations: &[[f64; 3]]) -> (tempfile::TempDir, Vec<View>) {
        let dir = tempfile::tempdir().unwrap();
        let focal = f64::from(side) * 1.1;
        let mut manifest = Manifest {
            version: RECON_VERSION,
            source: ReconstructionSource::External("pensieve-synthetic".into()),
            source_version: "ssim-densify-test".into(),
            world_frame: WorldFrame::RightHandedXRightYDownZForward,
            scale: Scale::Unknown,
            cameras: vec![Sensor {
                id: CameraId(1),
                calibration: Calibration {
                    width: side,
                    height: side,
                    model: "PINHOLE".into(),
                    parameters: vec![focal, focal, f64::from(side) / 2.0, f64::from(side) / 2.0],
                },
            }],
            images: vec![],
            frames: vec![],
            points: vec![],
        };
        for (idx, &t) in translations.iter().enumerate() {
            let id = (idx + 1) as u64;
            let filename = format!("view_{id}.png");
            // Project each pixel ray onto the 3D plane z = 2.0 so multi-view
            // camera translations are 100% 3D-geometrically consistent.
            let img = RgbImage::from_fn(side, side, |x, y| {
                let u = (x as f64 + 0.5 - f64::from(side) / 2.0) / focal;
                let v = (y as f64 + 0.5 - f64::from(side) / 2.0) / focal;
                let depth = 2.0 + t[2];
                let wx = (u * depth - t[0]) as f32;
                let wy = (v * depth - t[1]) as f32;
                let r2 = wx * wx + wy * wy;
                if r2 > 0.32 {
                    Rgb([0, 0, 0])
                } else {
                    // 4x4 high-contrast colored tiles on the 3D plane.
                    let gx = ((wx + 0.6) * 5.0).floor() as i32;
                    let gy = ((wy + 0.6) * 5.0).floor() as i32;
                    let checker = (gx + gy).rem_euclid(2) == 0;
                    if wx < 0.0 && wy < 0.0 {
                        if checker {
                            Rgb([235, 55, 45])
                        } else {
                            Rgb([130, 35, 190])
                        }
                    } else if wx >= 0.0 && wy < 0.0 {
                        if checker {
                            Rgb([45, 225, 70])
                        } else {
                            Rgb([230, 175, 40])
                        }
                    } else if wx < 0.0 && wy >= 0.0 {
                        if checker {
                            Rgb([50, 110, 240])
                        } else {
                            Rgb([40, 215, 210])
                        }
                    } else if checker {
                        Rgb([240, 235, 70])
                    } else {
                        Rgb([230, 75, 165])
                    }
                }
            });
            img.save(dir.path().join(&filename)).unwrap();
            manifest.images.push(Image {
                id: ImageId(id),
                original: Raster {
                    path: filename,
                    width: side,
                    height: side,
                },
                mask: None,
                keypoints: vec![],
            });
            manifest.frames.push(Frame {
                image_id: ImageId(id),
                camera_id: CameraId(1),
                world_to_camera: WorldToCamera {
                    rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
                    translation: t,
                },
            });
        }
        let recon = Reconstruction::new(manifest, dir.path(), ScalePolicy::AllowUnknown).unwrap();
        let views = pensieve_io::dataset::synthetic_views(
            &recon,
            dir.path(),
            ClipPlanes::new(0.1, 20.0).unwrap(),
        )
        .unwrap();
        (dir, views)
    }

    fn eval_psnr_and_ssim(trainer: &PhotoTrainer, view: &View) -> (f32, f32) {
        let scene = view.camera();
        let camera = RenderCamera::try_from(scene).unwrap();
        let size = scene.intrinsics.size();
        let mut eval_model = trainer.model.clone();
        eval_model.transforms = eval_model.transforms.map(|v| v.inner());
        eval_model.sh_coeffs = eval_model.sh_coeffs.map(|v| v.inner());
        eval_model.raw_opacities = eval_model.raw_opacities.map(|v| v.inner());
        let (pred_rgba, _) = block_on(render_splats(
            eval_model,
            &camera.raw,
            size,
            Vec3::ZERO,
            None,
            TextureMode::Float,
        ));
        let pred_rgb = pred_rgba.slice(s![.., .., 0..3]);
        let rgb = view.decode().unwrap().into_rgb8().into_raw();
        let w = size.x as usize;
        let h = size.y as usize;
        let packed: Vec<i32> = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[r, g, b]| i32::from_le_bytes([r, g, b, 255]))
            .collect();
        let gt_packed =
            Tensor::<2, Int>::from_data(TensorData::new(packed, [h, w]), &pred_rgb.device());
        let ssim_map = image_loss_eval(
            pred_rgb.clone(),
            gt_packed,
            ImageLossConfig {
                l1_weight: 0.0,
                ssim_weight: 1.0,
                composite_bg: None,
                mask: false,
                alpha_weight: 0.0,
            },
        );
        let ssim: f32 = ssim_map.mean().try_into_scalar().unwrap();
        let target_f32: Vec<f32> = rgb.into_iter().map(|b| f32::from(b) / 255.0).collect();
        let target =
            Tensor::<3>::from_data(TensorData::new(target_f32, [h, w, 3]), &pred_rgb.device());
        let psnr_val: f32 = psnr(pred_rgb, target).try_into_scalar().unwrap();
        (psnr_val, ssim)
    }

    fn test_rates() -> LearningRates {
        LearningRates {
            position: 4e-3,
            rotation: 4e-3,
            scale: 1e-2,
            color_dc: 2.5e-2,
            color_rest: 2.5e-3,
            opacity: 4e-2,
        }
    }

    #[test]
    fn ssim_loss_gradient_small_images_and_quaternion_math_metal() {
        run_in_child(
            "ssim_loss_gradient_small_images_and_quaternion_math_metal",
            "PENSIEVE_DENSIFY_TEST_SSIM",
            || {
                let (gpu, brush) = open_metal();
                {
                    let (_dir, views) = make_textured_views(32, &[[0.0, 0.0, 0.0]]);
                    // Check quaternion rotation helper matches glam on Metal.
                    let q = Quat::from_euler(glam::EulerRot::XYZ, 0.3, -0.5, 0.7).normalize();
                    let v = Vec3::new(0.4, -0.2, 0.8);
                    let expected = q * v;
                    let seed_fields = SplatFields {
                        positions: vec![
                            -0.25, -0.25, 2.0, 0.25, -0.25, 2.0, -0.25, 0.25, 2.0, 0.25, 0.25, 2.0,
                        ],
                        rotations_wxyz: [1.0, 0.0, 0.0, 0.0].repeat(4),
                        log_scales: [-1.4, -1.5, -1.6].repeat(4),
                        sh: [0.0, 0.0, 0.0].repeat(4),
                        opacity_logits: vec![1.0; 4],
                        sh_count: 1,
                    };
                    let mut trainer = brush
                        .photo_trainer(101, seed_fields)
                        .unwrap()
                        .with_densification(DensificationConfig::disabled())
                        .unwrap();
                    let dev = trainer.model.device().inner();
                    let q_t = Tensor::<2>::from_data(
                        TensorData::new(vec![q.w, q.x, q.y, q.z], [1, 4]),
                        &dev,
                    );
                    let v_t =
                        Tensor::<2>::from_data(TensorData::new(vec![v.x, v.y, v.z], [1, 3]), &dev);
                    let rot_out = read_vec_2d(&quaternion_vec_multiply(q_t, v_t)).unwrap();
                    assert!(
                        (Vec3::from_slice(&rot_out) - expected).length() < 1e-5,
                        "quat mismatch: got {rot_out:?} expected {expected:?}"
                    );

                    // Exact-match check for 0.8 L1 + 0.2 * (1 - SSIM) == 0.0.
                    let pred_exact = Tensor::<3>::from_data(
                        TensorData::new(vec![0.5_f32; 16 * 16 * 3], [16, 16, 3]),
                        &trainer.model.device(),
                    );
                    let packed_exact = Tensor::<2, Int>::from_data(
                        TensorData::new(
                            vec![i32::from_le_bytes([128, 128, 128, 255]); 16 * 16],
                            [16, 16],
                        ),
                        &dev,
                    );
                    let near_zero: f32 = composite_rgb_loss_from_packed(
                        pred_exact,
                        packed_exact,
                        UVec2::new(16, 16),
                        0.2,
                    )
                    .inner()
                    .try_into_scalar()
                    .unwrap();
                    assert!(
                        near_zero.is_finite() && (0.0..0.01).contains(&near_zero),
                        "expected near-zero loss on matching images, got {near_zero}"
                    );

                    // Multi-step optimization: loss decreases, SSIM rises, PSNR rises.
                    let (psnr_before, ssim_before) = eval_psnr_and_ssim(&trainer, &views[0]);
                    let first = trainer.step(&views[0], test_rates()).unwrap();
                    let mut last = first;
                    for _ in 1..40 {
                        last = trainer.step(&views[0], test_rates()).unwrap();
                        assert!(last.loss.is_finite() && last.loss >= 0.0);
                    }
                    let (psnr_after, ssim_after) = eval_psnr_and_ssim(&trainer, &views[0]);
                    println!(
                        "SSIM_GRAD loss {:.5}->{:.5} ssim {:.4}->{:.4} psnr {:.2}->{:.2} dB",
                        first.loss, last.loss, ssim_before, ssim_after, psnr_before, psnr_after
                    );
                    assert!(
                        last.loss < first.loss * 0.75,
                        "loss did not drop: {} -> {}",
                        first.loss,
                        last.loss
                    );
                    assert!(
                        ssim_after > ssim_before + 0.1,
                        "SSIM did not rise (wrong sign?): {ssim_before} -> {ssim_after}"
                    );
                    assert!(
                        psnr_after > psnr_before + 0.5,
                        "PSNR did not improve: {psnr_before} -> {psnr_after}"
                    );
                    let snap = trainer.snapshot(40).unwrap();
                    assert_eq!(snap.len(), 4);

                    // Small resolution boundary safety (< 11px and exact 11px).
                    for side in [4_u32, 8, 10, 11] {
                        let (_small_dir, small_views) =
                            make_textured_views(side, &[[0.0, 0.0, 0.0]]);
                        let m = trainer.step(&small_views[0], test_rates()).unwrap();
                        assert!(
                            m.loss.is_finite() && m.loss >= 0.0,
                            "small view {side}x{side} produced invalid loss {}",
                            m.loss
                        );
                    }
                }
                drop(brush);
                assert_four_ledgers_zero(&gpu);
            },
        );
    }

    #[test]
    fn adaptive_densify_clone_split_prune_budget_and_quality_metal() {
        run_in_child(
            "adaptive_densify_clone_split_prune_budget_and_quality_metal",
            "PENSIEVE_DENSIFY_TEST_FULL",
            || {
                let (gpu, brush) = open_metal();
                {
                    let (_dir, views) = make_textured_views(
                        48,
                        &[
                            [-0.08, 0.0, 0.0],
                            [0.08, 0.0, 0.0],
                            [0.0, -0.08, 0.0],
                            [0.0, 0.08, 0.0],
                        ],
                    );

                    // Seed: 4 small splats (eligible for clone), 4 larger splats (eligible for split),
                    // 2 low-opacity floaters (pruned by opacity), 1 oversized splat (pruned by scale).
                    let make_seed = || SplatFields {
                        positions: vec![
                            // 4 small splats
                            -0.25, -0.25, 2.0, 0.25, -0.25, 2.0, -0.25, 0.25, 2.0, 0.25, 0.25, 2.0,
                            // 4 larger splats
                            -0.12, -0.12, 2.02, 0.12, -0.12, 2.02, -0.12, 0.12, 2.02, 0.12, 0.12,
                            2.02, // 2 low-opacity floaters
                            0.0, 0.0, 1.9, 0.05, 0.05, 1.95, // 1 oversized floater
                            0.0, 0.0, 2.1,
                        ],
                        rotations_wxyz: [1.0, 0.0, 0.0, 0.0].repeat(11),
                        log_scales: [
                            // 4 small (exp(-4.6) ~= 0.01 < extent * 0.08)
                            [-4.6, -4.6, -4.6],
                            [-4.6, -4.6, -4.6],
                            [-4.6, -4.6, -4.6],
                            [-4.6, -4.6, -4.6],
                            // 4 large (exp(-1.5) ~= 0.22 > extent * 0.08)
                            [-1.5, -1.6, -1.7],
                            [-1.5, -1.6, -1.7],
                            [-1.5, -1.6, -1.7],
                            [-1.5, -1.6, -1.7],
                            // 2 low-opacity floaters
                            [-2.0, -2.0, -2.0],
                            [-2.0, -2.0, -2.0],
                            // 1 oversized floater (exp(5.5) ~= 244 >> extent * 10)
                            [5.5, 5.5, 5.5],
                        ]
                        .into_iter()
                        .flatten()
                        .collect(),
                        sh: [0.0, 0.0, 0.0].repeat(11),
                        opacity_logits: vec![
                            1.0, 1.0, 1.0, 1.0, // small
                            0.8, 0.8, 0.8, 0.8, // large
                            -8.5, -8.5, // low-opacity floaters (sigmoid < 0.00025 < 0.005)
                            0.5,  // oversized floater
                        ],
                        sh_count: 1,
                    };

                    // 1. Baseline: fixed topology, pure L1.
                    let mut baseline = brush
                        .photo_trainer(201, make_seed())
                        .unwrap()
                        .with_densification(DensificationConfig {
                            enabled: false,
                            ssim_weight: 0.0,
                            ..DensificationConfig::default()
                        })
                        .unwrap();

                    // 2. Upgraded: 0.8 L1 + 0.2 SSIM + adaptive clone/split/prune.
                    let adaptive_cfg = DensificationConfig {
                        enabled: true,
                        refine_start: 12,
                        refine_every: 12,
                        refine_stop: 48,
                        growth_grad_threshold: 1e-4,
                        split_scale_fraction: 0.06,
                        growth_select_fraction: 1.0,
                        max_growth_fraction: 1.0,
                        prune_opacity_threshold: 0.005,
                        max_world_scale_multiplier: 5.0,
                        max_screen_radius: 0.5,
                        max_splats: 64,
                        min_splats: 1,
                        adam_prune_fraction: 0.0,
                        opacity_reset_every: 0,
                        opacity_reset_stop: 0,
                        opacity_reset_value: 0.01,
                        ssim_weight: DEFAULT_SSIM_WEIGHT,
                        ..DensificationConfig::default()
                    };
                    let mut upgraded = brush
                        .photo_trainer(202, make_seed())
                        .unwrap()
                        .with_densification(adaptive_cfg)
                        .unwrap();

                    let total_steps = 96u32;
                    let rates = test_rates();
                    let mut total_pruned = 0usize;
                    let mut total_cloned = 0usize;
                    let mut total_split = 0usize;
                    for step in 0..total_steps {
                        let view = &views[step as usize % views.len()];
                        let b = baseline.step(view, rates).unwrap();
                        let u = upgraded.step(view, rates).unwrap();
                        assert!(b.loss.is_finite() && u.loss.is_finite());
                        if let Some(summary) = upgraded.last_refine()
                            && summary.step == step + 1
                        {
                            println!("REFINE_STEP {summary:?}");
                            total_pruned += summary.pruned;
                            total_cloned += summary.cloned;
                            total_split += summary.split;
                            assert!(summary.after <= adaptive_cfg.max_splats as usize);
                        }
                    }

                    let (base_psnr, base_ssim) = eval_psnr_and_ssim(&baseline, &views[0]);
                    let (up_psnr, up_ssim) = eval_psnr_and_ssim(&upgraded, &views[0]);
                    println!(
                        "QUALITY_COMPARE baseline(n={}, psnr={:.2}dB, ssim={:.4}) upgraded(n={}, psnr={:.2}dB, ssim={:.4}, pruned={}, cloned={}, split={})",
                        baseline.num_splats(),
                        base_psnr,
                        base_ssim,
                        upgraded.num_splats(),
                        up_psnr,
                        up_ssim,
                        total_pruned,
                        total_cloned,
                        total_split,
                    );
                    assert_eq!(baseline.num_splats(), 11);
                    assert!(
                        total_pruned >= 3,
                        "expected floaters pruned, got {total_pruned}"
                    );
                    assert!(total_cloned > 0, "expected clones, got {total_cloned}");
                    assert!(total_split > 0, "expected splits, got {total_split}");
                    assert!(
                        upgraded.num_splats() > 11 && upgraded.num_splats() <= 64,
                        "unexpected upgraded splat count {}",
                        upgraded.num_splats()
                    );
                    assert!(
                        up_psnr > base_psnr + 0.5,
                        "upgraded PSNR ({up_psnr}) did not beat fixed baseline ({base_psnr})"
                    );
                    assert!(
                        up_ssim > base_ssim + 0.02,
                        "upgraded SSIM ({up_ssim}) did not beat fixed baseline ({base_ssim})"
                    );
                    let snap = upgraded.snapshot(total_steps).unwrap();
                    assert_eq!(snap.len(), upgraded.num_splats());

                    // 3. Budget cap test: at max_splats, growth stops while prune STILL works.
                    let mut capped = brush
                        .photo_trainer(203, make_seed())
                        .unwrap()
                        .with_densification(DensificationConfig {
                            refine_start: 4,
                            refine_every: 4,
                            refine_stop: 8,
                            growth_grad_threshold: 0.0,
                            growth_select_fraction: 1.0,
                            max_splats: 8,
                            ..adaptive_cfg
                        })
                        .unwrap();
                    for step in 0..8 {
                        capped.step(&views[step % views.len()], rates).unwrap();
                        assert!(
                            capped.num_splats() <= 11 && (step < 3 || capped.num_splats() <= 8),
                            "cap exceeded at step {}: {}",
                            step + 1,
                            capped.num_splats()
                        );
                    }
                    let cap_summary = capped.last_refine().unwrap();
                    assert!(capped.num_splats() <= 8, "final count exceeded cap 8");
                    assert_eq!(
                        cap_summary.cloned + cap_summary.split,
                        0,
                        "should not grow when at max_splats cap"
                    );

                    // 4. Non-finite pruning + non-empty safety floor test.
                    let all_low_opacity = SplatFields {
                        positions: vec![0.0, 0.0, 2.0, 0.1, 0.0, 2.0, -0.1, 0.0, 2.0],
                        rotations_wxyz: [1.0, 0.0, 0.0, 0.0].repeat(3),
                        log_scales: [-2.0, -2.0, -2.0].repeat(3),
                        sh: [0.0; 9].to_vec(),
                        opacity_logits: vec![-9.0, -9.5, -10.0],
                        sh_count: 1,
                    };
                    let mut floor_trainer = brush
                        .photo_trainer(204, all_low_opacity)
                        .unwrap()
                        .with_densification(DensificationConfig {
                            refine_start: 2,
                            refine_every: 2,
                            refine_stop: 4,
                            growth_grad_threshold: 1e6,
                            min_splats: 1,
                            max_splats: 16,
                            ..adaptive_cfg
                        })
                        .unwrap();
                    // Inject a NaN into splat 2's opacity logit before refine.
                    floor_trainer.step(&views[0], rates).unwrap();
                    floor_trainer.model.raw_opacities =
                        floor_trainer.model.raw_opacities.map(|t| {
                            let inner = t.inner();
                            let bad =
                                Tensor::<1>::from_floats([-9.0, -9.5, f32::NAN], &inner.device());
                            Tensor::from_inner(bad).require_grad()
                        });
                    floor_trainer.step(&views[1], rates).unwrap();
                    let floor_summary = floor_trainer.last_refine().unwrap();
                    println!("FLOOR_PRUNE {floor_summary:?}");
                    assert_eq!(floor_summary.non_finite_pruned, 1);
                    assert_eq!(floor_summary.after, 1);
                    assert_eq!(floor_trainer.num_splats(), 1);
                    // Subsequent step must stay finite and non-panicking.
                    let after_floor = floor_trainer.step(&views[2], rates).unwrap();
                    assert!(after_floor.loss.is_finite());
                    assert_eq!(floor_trainer.snapshot(3).unwrap().len(), 1);

                    // 5. Adaptive StepBoundary pause/lock/verify/resume after densification.
                    let mut boundary_trainer = brush
                        .photo_trainer(205, make_seed())
                        .unwrap()
                        .with_densification(DensificationConfig {
                            refine_start: 4,
                            refine_every: 4,
                            refine_stop: 8,
                            growth_grad_threshold: 1e-4,
                            growth_select_fraction: 1.0,
                            max_splats: 32,
                            ..adaptive_cfg
                        })
                        .unwrap();
                    let schedule = Schedule {
                        initial: rates,
                        position_end: rates.position,
                        steps: 6,
                    };
                    let binding = Binding {
                        dataset: [7; 32],
                        run: 205,
                        asset: 2205,
                        lineage: None,
                    };
                    let mut gate = boundary_trainer
                        .adaptive_step_boundary(&gpu, binding, &views, schedule)
                        .unwrap();
                    for _ in 0..4 {
                        gate.begin_step().unwrap();
                        gate.finish_step_detailed().unwrap();
                        gate.flush().unwrap();
                    }
                    let locked = gate.lock_snapshot().unwrap();
                    gate.verify_snapshot(&locked).unwrap();
                    assert_ne!(locked.model.len(), 11, "expected topology update at step 4");
                    let edit_view = pensieve_application::editing::EditScheduler::<(), (), ()>::checkpoint_view_from_photo_snapshot(
                        pensieve_application::TrainingConfig {
                            max_steps: 6,
                            rates,
                            ..Default::default()
                        },
                        &locked,
                        None,
                    )
                    .unwrap();
                    assert_eq!(edit_view.session().completed_steps(), 4);
                    // Resume and finish steps 5..=6.
                    for _ in 4..6 {
                        gate.begin_step().unwrap();
                        gate.finish_step_detailed().unwrap();
                        gate.flush().unwrap();
                    }
                    let final_locked = gate.lock_snapshot().unwrap();
                    gate.verify_snapshot(&final_locked).unwrap();
                    assert_eq!(final_locked.manifest.step, 6);
                }
                drop(brush);
                assert_four_ledgers_zero(&gpu);
            },
        );
    }

    #[test]
    fn adam_second_moment_prune_and_opacity_reset_metal() {
        run_in_child(
            "adam_second_moment_prune_and_opacity_reset_metal",
            "PENSIEVE_DENSIFY_TEST_ADAM_OPACITY",
            || {
                let (gpu, brush) = open_metal();
                {
                    let (_dir, views) =
                        make_textured_views(32, &[[-0.06, 0.0, 0.0], [0.06, 0.0, 0.0]]);
                    let n_init = 20usize;
                    let mut positions = Vec::with_capacity(n_init * 3);
                    let mut opacity_logits = Vec::with_capacity(n_init);
                    for i in 0..n_init {
                        let gx = (i % 5) as f32 * 0.12 - 0.24;
                        let gy = (i / 5) as f32 * 0.12 - 0.18;
                        positions.extend_from_slice(&[gx, gy, 2.0]);
                        // Half high-opacity, half lower-opacity (all above hard 0.005 floor).
                        opacity_logits.push(if i < 10 { 2.0 } else { -2.0 });
                    }
                    let seed = SplatFields {
                        positions,
                        rotations_wxyz: [1.0, 0.0, 0.0, 0.0].repeat(n_init),
                        log_scales: [-2.2, -2.2, -2.2].repeat(n_init),
                        sh: [0.0, 0.0, 0.0].repeat(n_init),
                        opacity_logits,
                        sh_count: 1,
                    };

                    let cfg = DensificationConfig {
                        enabled: true,
                        refine_start: 4,
                        refine_every: 4,
                        refine_stop: 8,
                        growth_grad_threshold: 1e6, // isolate prune + reset
                        growth_select_fraction: 0.0,
                        prune_opacity_threshold: 0.005,
                        max_world_scale_multiplier: 10.0,
                        max_screen_radius: 0.0,
                        max_splats: 64,
                        min_splats: 4,
                        adam_prune_fraction: 0.20,
                        opacity_reset_every: 4,
                        opacity_reset_stop: 4,
                        opacity_reset_value: 0.12,
                        ssim_weight: DEFAULT_SSIM_WEIGHT,
                        ..DensificationConfig::default()
                    };
                    let mut trainer = brush
                        .photo_trainer(301, seed)
                        .unwrap()
                        .with_densification(cfg)
                        .unwrap();

                    let rates = test_rates();
                    for step in 0..4 {
                        let m = trainer.step(&views[step % views.len()], rates).unwrap();
                        assert!(m.loss.is_finite());
                    }
                    let summary4 = trainer.last_refine().unwrap();
                    assert_eq!(summary4.step, 4);
                    assert!(
                        summary4.adam_pruned > 0 && summary4.adam_pruned <= 4,
                        "expected conservative Adam prune in 1..=4, got {summary4:?}"
                    );
                    assert!(summary4.opacity_reset, "expected opacity reset at step 4");
                    assert_eq!(
                        summary4.after,
                        summary4.before - summary4.pruned + summary4.cloned + summary4.split
                    );

                    // Verify post-reset opacity cap, finiteness, and exact Adam moment shapes.
                    let snap4 = trainer.snapshot(4).unwrap();
                    let n_after = snap4.len();
                    assert_eq!(n_after, summary4.after);
                    for &logit in snap4.opacity_logits() {
                        assert!(logit.is_finite());
                        let alpha = sigmoid_scalar(logit);
                        assert!(
                            alpha <= cfg.opacity_reset_value + 1e-4,
                            "opacity {alpha} exceeded reset cap {}",
                            cfg.opacity_reset_value
                        );
                    }
                    let cap_after = trainer.adam.capacity();
                    assert_eq!(trainer.adam.active_len, n_after);
                    assert!(cap_after >= n_after);
                    assert_eq!(
                        trainer.adam.transform.as_ref().unwrap().first.dims(),
                        [cap_after, 10]
                    );
                    assert_eq!(
                        trainer.adam.transform.as_ref().unwrap().second.dims(),
                        [cap_after, 10]
                    );
                    assert_eq!(
                        trainer.adam.color.as_ref().unwrap().first.dims(),
                        [cap_after, 1, 3]
                    );
                    assert_eq!(
                        trainer.adam.opacity.as_ref().unwrap().first.dims(),
                        [cap_after]
                    );
                    assert_eq!(
                        trainer.adam.opacity.as_ref().unwrap().second.dims(),
                        [cap_after]
                    );

                    // Subsequent steps (5..=10): second refine at step 8 must NOT reset opacity
                    // again (past opacity_reset_stop=4), and all losses/snapshots stay finite.
                    for step in 4..10 {
                        let m = trainer.step(&views[step % views.len()], rates).unwrap();
                        assert!(m.loss.is_finite() && m.loss >= 0.0);
                    }
                    let summary8 = trainer.last_refine().unwrap();
                    assert_eq!(summary8.step, 8);
                    assert!(!summary8.opacity_reset, "unexpected late reset at step 8");
                    let snap10 = trainer.snapshot(10).unwrap();
                    assert_eq!(snap10.len(), trainer.num_splats());
                }
                drop(brush);
                assert_four_ledgers_zero(&gpu);
            },
        );
    }

    #[test]
    fn progressive_sh3_ramp_densify_and_export_roundtrip_metal() {
        run_in_child(
            "progressive_sh3_ramp_densify_and_export_roundtrip_metal",
            "PENSIEVE_DENSIFY_TEST_PROGRESSIVE_SH3",
            || {
                use crate::BrushPly;
                use pensieve_core::Cancellation;
                use pensieve_io::{
                    ply::{Import, PlyAssets},
                    ply_export::PlyExportOptions,
                    sog::{self, SogVersion, SogWriteOptions},
                };
                use pensieve_scene::{AssetId, AssetPoints};

                let (gpu, brush) = open_metal();
                let final_snap = {
                    let (_dir, views) = make_textured_views(
                        32,
                        &[[-0.18, 0.0, 0.0], [0.0, 0.12, 0.0], [0.18, -0.08, 0.0]],
                    );
                    let n_init = 20usize;
                    let sh_count = 16usize;
                    let mut positions = Vec::with_capacity(n_init * 3);
                    let mut sh = vec![0.0_f32; n_init * sh_count * 3];
                    let mut opacity_logits = Vec::with_capacity(n_init);
                    for i in 0..n_init {
                        let gx = (i % 5) as f32 * 0.14 - 0.28;
                        let gy = (i / 5) as f32 * 0.14 - 0.21;
                        positions.extend_from_slice(&[gx, gy, 2.0]);
                        let base = i * sh_count * 3;
                        sh[base] = 0.2;
                        sh[base + 1] = -0.1;
                        sh[base + 2] = 0.15;
                        opacity_logits.push(if i < 12 { 1.5 } else { -1.5 });
                    }
                    let seed = SplatFields {
                        positions,
                        rotations_wxyz: [1.0, 0.0, 0.0, 0.0].repeat(n_init),
                        log_scales: [-2.1, -2.0, -1.9].repeat(n_init),
                        sh,
                        opacity_logits,
                        sh_count,
                    };

                    let cfg = DensificationConfig {
                        enabled: true,
                        refine_start: 4,
                        refine_every: 4,
                        refine_stop: 8,
                        growth_grad_threshold: 1e-6,
                        split_scale_fraction: 0.01,
                        growth_select_fraction: 0.25,
                        prune_opacity_threshold: 0.005,
                        max_world_scale_multiplier: 10.0,
                        max_screen_radius: 0.5,
                        max_splats: 64,
                        min_splats: 4,
                        adam_prune_fraction: 0.10,
                        opacity_reset_every: 0,
                        opacity_reset_stop: 0,
                        opacity_reset_value: 0.12,
                        ssim_weight: DEFAULT_SSIM_WEIGHT,
                        ..DensificationConfig::default()
                    };
                    let mut trainer = brush
                        .photo_trainer(401, seed)
                        .unwrap()
                        .with_densification(cfg)
                        .unwrap()
                        .with_sh_degree_interval(2);
                    assert_eq!(trainer.max_sh_degree(), 3);
                    assert_eq!(trainer.sh_degree_interval(), 2);

                    let rates = LearningRates {
                        color_rest: test_rates().color_dc / 20.0,
                        ..test_rates()
                    };
                    let band_nonzero = |values: &[f32], n: usize, lo: usize, hi: usize| -> usize {
                        let mut count = 0usize;
                        for p in 0..n {
                            for b in lo..hi {
                                let idx = (p * sh_count + b) * 3;
                                if values[idx..idx + 3].iter().any(|v| v.to_bits() != 0) {
                                    count += 1;
                                }
                            }
                        }
                        count
                    };

                    // Steps 1..=2: active_sh_degree == 0 (DC only).
                    for step in 0..2 {
                        assert_eq!(trainer.active_sh_degree(), 0);
                        let m = trainer.step(&views[step % views.len()], rates).unwrap();
                        assert!(m.loss.is_finite());
                    }
                    let snap2 = trainer.snapshot(2).unwrap();
                    assert_eq!(snap2.sh_count(), sh_count);
                    assert_eq!(band_nonzero(snap2.sh(), snap2.len(), 1, 16), 0);
                    let m2 = read_vec(
                        &trainer
                            .adam
                            .color
                            .as_ref()
                            .unwrap()
                            .first
                            .clone()
                            .flatten(0, 2),
                    )
                    .unwrap();
                    assert_eq!(band_nonzero(&m2, snap2.len(), 1, 16), 0);

                    // Steps 3..=4: active_sh_degree == 1 (bands 0..4), refine at step 4.
                    for step in 2..4 {
                        assert_eq!(trainer.active_sh_degree(), 1);
                        let m = trainer.step(&views[step % views.len()], rates).unwrap();
                        assert!(m.loss.is_finite());
                    }
                    let summary4 = trainer.last_refine().unwrap();
                    assert_eq!(summary4.step, 4);
                    assert!(summary4.cloned + summary4.split > 0 || summary4.pruned > 0);
                    let snap4 = trainer.snapshot(4).unwrap();
                    let n4 = snap4.len();
                    assert_eq!(snap4.sh_count(), sh_count);
                    assert!(
                        band_nonzero(snap4.sh(), n4, 1, 4) > 0,
                        "expected degree-1 SH bands updated by step 4"
                    );
                    assert_eq!(
                        band_nonzero(snap4.sh(), n4, 4, 16),
                        0,
                        "inactive degree 2-3 SH bands must remain strictly zero at step 4"
                    );
                    let cap4 = trainer.adam.capacity();
                    assert_eq!(trainer.adam.active_len, n4);
                    assert!(cap4 >= n4);
                    assert_eq!(
                        trainer.adam.color.as_ref().unwrap().first.dims(),
                        [cap4, sh_count, 3]
                    );
                    assert_eq!(
                        trainer.adam.color.as_ref().unwrap().second.dims(),
                        [cap4, 1, 1]
                    );

                    // Steps 5..=6: active_sh_degree == 2 (bands 0..9).
                    for step in 4..6 {
                        assert_eq!(trainer.active_sh_degree(), 2);
                        let m = trainer.step(&views[step % views.len()], rates).unwrap();
                        assert!(m.loss.is_finite());
                    }
                    let snap6 = trainer.snapshot(6).unwrap();
                    assert!(
                        band_nonzero(snap6.sh(), snap6.len(), 4, 9) > 0,
                        "expected degree-2 SH bands updated by step 6"
                    );
                    assert_eq!(
                        band_nonzero(snap6.sh(), snap6.len(), 9, 16),
                        0,
                        "inactive degree-3 SH bands must remain strictly zero at step 6"
                    );

                    // Steps 7..=8: active_sh_degree == 3 (all 16 bands), refine at step 8.
                    for step in 6..8 {
                        assert_eq!(trainer.active_sh_degree(), 3);
                        let m = trainer.step(&views[step % views.len()], rates).unwrap();
                        assert!(m.loss.is_finite());
                    }
                    let snap8 = trainer.snapshot(8).unwrap();
                    let n8 = snap8.len();
                    assert_eq!(snap8.sh_count(), sh_count);
                    assert!(
                        band_nonzero(snap8.sh(), n8, 9, 16) > 0,
                        "expected degree-3 SH bands updated by step 8"
                    );
                    let cap8 = trainer.adam.capacity();
                    assert_eq!(trainer.adam.active_len, n8);
                    assert!(cap8 >= n8);
                    assert_eq!(
                        trainer.adam.color.as_ref().unwrap().first.dims(),
                        [cap8, sh_count, 3]
                    );
                    assert_eq!(
                        trainer.adam.color.as_ref().unwrap().second.dims(),
                        [cap8, 1, 1]
                    );
                    snap8
                };

                // Verify PLY and SOG v2/v3 export/re-import preserve all 16 SH bands.
                let export_dir = tempfile::tempdir().unwrap();
                let cancel = Cancellation::default();
                let points = AssetPoints::trained(AssetId(401), final_snap.clone(), 8).unwrap();
                let point_snap = points.snapshot_at(points.version()).unwrap();
                let ply_path = export_dir.path().join("sh3.ply");
                BrushPly::write_snapshot(
                    &point_snap,
                    &ply_path,
                    PlyExportOptions::default(),
                    &cancel,
                )
                .unwrap();
                let ply_bytes = std::fs::read(&ply_path).unwrap();
                let mut ply_assets = PlyAssets::default();
                ply_assets
                    .import(Import::New(AssetId(402)), &ply_bytes, &BrushPly)
                    .unwrap();
                let ply_model = ply_assets.get(AssetId(402)).unwrap().parameters();
                assert_eq!(ply_model.len(), final_snap.len());
                assert_eq!(ply_model.sh_count(), 16);
                for (a, b) in ply_model.sh().iter().zip(final_snap.sh()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "PLY SH3 round-trip mismatch");
                }

                for version in [SogVersion::V2, SogVersion::V3] {
                    let sog_path = export_dir
                        .path()
                        .join(format!("sh3_v{}.sog", version.number()));
                    sog::write(&sog_path, &final_snap, SogWriteOptions { version }, &cancel)
                        .unwrap();
                    let decoded = sog::read(&sog_path).unwrap();
                    assert_eq!(decoded.model.len(), final_snap.len());
                    assert_eq!(decoded.model.sh_count(), 16);
                    assert!(decoded.model.sh().iter().all(|v| v.is_finite()));
                    let rest_nonzero = decoded
                        .model
                        .sh()
                        .as_chunks::<{ 16 * 3 }>()
                        .0
                        .iter()
                        .flat_map(|row| row[3..].iter())
                        .filter(|v| v.abs() > 1e-6)
                        .count();
                    assert!(
                        rest_nonzero > 0,
                        "SOG v{} lost higher-order SH coefficients",
                        version.number()
                    );
                }

                drop(brush);
                assert_four_ledgers_zero(&gpu);
            },
        );
    }

    #[test]
    fn selective_split_geometry_and_floater_gate_metal() {
        run_in_child(
            "selective_split_geometry_and_floater_gate_metal",
            "PENSIEVE_DENSIFY_TEST_SELECTIVE_SPLIT",
            || {
                let (gpu, brush) = open_metal();
                {
                    let (_dir, views) = make_textured_views(32, &[[0.0, 0.0, 0.0]]);
                    // Splat 0: solid elongated Gaussian along local Y (rotated by 90 deg around Z)
                    // that MUST split strictly along its rotated principal axis.
                    // Splat 1: translucent floater (alpha=0.02, above hard prune 0.005 so it survives,
                    // below min_growth_opacity 0.05 so it MUST NOT split or clone).
                    let rot_z90 = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
                    let solid_scale = [-2.2_f32, -1.1, -2.5];
                    let seed = SplatFields {
                        positions: vec![0.0, 0.0, 2.0, 0.12, -0.08, 2.0],
                        rotations_wxyz: vec![
                            rot_z90.w, rot_z90.x, rot_z90.y, rot_z90.z, 1.0, 0.0, 0.0, 0.0,
                        ],
                        log_scales: vec![
                            solid_scale[0],
                            solid_scale[1],
                            solid_scale[2],
                            -1.2,
                            -1.2,
                            -1.2,
                        ],
                        sh: vec![0.0; 6],
                        opacity_logits: vec![1.5, inv_sigmoid_scalar(0.02)],
                        sh_count: 1,
                    };
                    let cfg = DensificationConfig {
                        enabled: true,
                        refine_start: 2,
                        refine_every: 2,
                        refine_stop: 2,
                        growth_grad_threshold: 0.0,
                        split_scale_fraction: 0.01,
                        growth_select_fraction: 1.0,
                        min_growth_opacity: 0.05,
                        max_growth_fraction: 1.0,
                        evidence_vis_prior: 4.0,
                        prune_opacity_threshold: 0.005,
                        max_world_scale_multiplier: 10.0,
                        max_screen_radius: 0.0,
                        max_splats: 16,
                        min_splats: 1,
                        adam_prune_fraction: 0.0,
                        opacity_reset_every: 0,
                        opacity_reset_stop: 0,
                        opacity_reset_value: 0.05,
                        ssim_weight: DEFAULT_SSIM_WEIGHT,
                    };
                    let mut trainer = brush
                        .photo_trainer(501, seed)
                        .unwrap()
                        .with_densification(cfg)
                        .unwrap();
                    let zero_rates = LearningRates {
                        position: 1e-12,
                        rotation: 1e-12,
                        scale: 1e-12,
                        color_dc: 1e-12,
                        color_rest: 1e-12,
                        opacity: 1e-12,
                    };
                    trainer.step(&views[0], zero_rates).unwrap();
                    let pre = trainer.snapshot(1).unwrap();
                    let pre_p0 = pre.point(0).unwrap();
                    let pre_alpha0 = sigmoid_scalar(pre_p0.opacity_logit);

                    trainer.step(&views[0], zero_rates).unwrap();
                    let summary = trainer.last_refine().unwrap();
                    assert_eq!(summary.step, 2);
                    assert_eq!(summary.before, 2);
                    assert_eq!(
                        summary.pruned, 0,
                        "floater above 0.005 should survive hard prune"
                    );
                    assert_eq!(
                        summary.split, 1,
                        "only solid splat 0 should split; floater 1 blocked"
                    );
                    assert_eq!(summary.cloned, 0);
                    assert_eq!(summary.after, 3);

                    let post = trainer.snapshot(2).unwrap();
                    let parent = post.point(0).unwrap();
                    let floater = post.point(1).unwrap();
                    let child = post.point(2).unwrap();

                    // Floater remains untouched at slot 1 with opacity < min_growth_opacity.
                    assert!(sigmoid_scalar(floater.opacity_logit) < 0.05);

                    // Parent and child share identical shrunk principal log-scale (axis 1)
                    // and untouched orthogonal log-scales (axes 0 and 2).
                    let expected_ln_k = FRAC_1_SQRT_2.ln();
                    assert!((parent.log_scale[0] - pre_p0.log_scale[0]).abs() < 1e-4);
                    assert!(
                        (parent.log_scale[1] - (pre_p0.log_scale[1] + expected_ln_k)).abs() < 1e-4
                    );
                    assert!((parent.log_scale[2] - pre_p0.log_scale[2]).abs() < 1e-4);
                    assert_eq!(
                        parent.log_scale.map(f32::to_bits),
                        child.log_scale.map(f32::to_bits)
                    );

                    // Parent and child share identical normalized rotation.
                    assert_eq!(
                        parent.rotation_wxyz.map(f32::to_bits),
                        child.rotation_wxyz.map(f32::to_bits)
                    );
                    let q_norm = parent
                        .rotation_wxyz
                        .iter()
                        .map(|v| v * v)
                        .sum::<f32>()
                        .sqrt();
                    assert!((q_norm - 1.0).abs() < 1e-5);

                    // Symmetric offset strictly along rotated local Y (which is world -X under rot_z90).
                    let mid = (Vec3::from_array(*parent.position)
                        + Vec3::from_array(*child.position))
                        * 0.5;
                    assert!((mid - Vec3::from_array(*pre_p0.position)).length() < 1e-4);
                    let half_sep = (Vec3::from_array(*child.position)
                        - Vec3::from_array(*parent.position))
                        * 0.5;
                    let expected_off =
                        rot_z90 * Vec3::new(0.0, FRAC_1_SQRT_2 * pre_p0.log_scale[1].exp(), 0.0);
                    assert!(
                        (half_sep - expected_off).length() < 1e-4,
                        "split offset mismatch: got {half_sep:?}, expected {expected_off:?}"
                    );

                    // Optical transmittance conservation on both parent and child.
                    let expected_alpha = 1.0 - (1.0 - pre_alpha0).powf(FRAC_1_SQRT_2);
                    assert!((sigmoid_scalar(parent.opacity_logit) - expected_alpha).abs() < 1e-4);
                    assert_eq!(
                        parent.opacity_logit.to_bits(),
                        child.opacity_logit.to_bits()
                    );

                    // CPU zero-readback bounds must match post-refine GPU transforms AABB.
                    let gpu_bounds = compute_bounds_from_transforms(
                        post.transforms(),
                        (DVec3::ZERO, DVec3::ZERO),
                    );
                    assert!(
                        (trainer.bounds.0 - gpu_bounds.0).length() < 1e-4
                            && (trainer.bounds.1 - gpu_bounds.1).length() < 1e-4,
                        "CPU refine bounds {:?} vs GPU {:?}",
                        trainer.bounds,
                        gpu_bounds
                    );
                }
                drop(brush);
                assert_four_ledgers_zero(&gpu);
            },
        );
    }

    #[test]
    fn preallocated_pool_reuse_and_deferred_loss_equivalence_metal() {
        run_in_child(
            "preallocated_pool_reuse_and_deferred_loss_equivalence_metal",
            "PENSIEVE_A6_POOL_EQUIV_CHILD",
            || {
                let source =
                    block_on(pensieve_gpu::Source::request(wgpu::Backends::METAL)).unwrap();
                let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
                let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
                drop(preview);

                let (_dir, base_model, views, binding) =
                    pensieve_application::pipeline::metal_photo_fixture(128).unwrap();
                let initial = pensieve_application::TrainingConfig::default().rates;
                let steps = 8_u32;
                let schedule =
                    pensieve_engine::retrain::Schedule::with_position_decay(initial, steps, 0.05);
                let prog_res = crate::ProgressiveResolutionConfig {
                    enabled: true,
                    coarse_scale: 0.5,
                    coarse_end_step: 4,
                    medium_scale: 0.75,
                    medium_end_step: 6,
                    min_source_edge: crate::MIN_PROGRESSIVE_SOURCE_EDGE,
                    min_scaled_edge: crate::MIN_PROGRESSIVE_SCALED_EDGE,
                };
                let refine_cfg = DensificationConfig {
                    enabled: true,
                    refine_start: 4,
                    refine_every: 4,
                    refine_stop: 8,
                    growth_grad_threshold: 1e-6,
                    split_scale_fraction: 0.01,
                    growth_select_fraction: 0.5,
                    min_growth_opacity: 0.05,
                    max_growth_fraction: 0.5,
                    evidence_vis_prior: 4.0,
                    prune_opacity_threshold: 0.005,
                    max_world_scale_multiplier: 10.0,
                    max_screen_radius: 0.5,
                    max_splats: 64,
                    min_splats: 1,
                    adam_prune_fraction: 0.0,
                    opacity_reset_every: 0,
                    opacity_reset_stop: 0,
                    opacity_reset_value: 0.05,
                    ssim_weight: DEFAULT_SSIM_WEIGHT,
                };

                // Run A: synchronous per-step loss readback + per-step flush (A5 contract).
                let (sync_loss_1, sync_loss_8, sync_snap) = {
                    let mut trainer = brush
                        .photo_trainer(binding.run, base_model.clone().into())
                        .unwrap()
                        .with_densification(refine_cfg)
                        .unwrap()
                        .with_progressive_resolution(prog_res)
                        .unwrap()
                        .with_visible_only_adam(true);
                    let mut gate = trainer
                        .adaptive_step_boundary(&gpu, binding.clone(), &views, schedule)
                        .unwrap();
                    let mut loss_1 = 0.0_f32;
                    let mut loss_8 = 0.0_f32;
                    for step in 1..=steps {
                        gate.begin_step().unwrap();
                        let report = gate.finish_step().unwrap();
                        gate.flush().unwrap();
                        if step == 1 {
                            loss_1 = report.loss;
                        }
                        if step == steps {
                            loss_8 = report.loss;
                        }
                    }
                    let snap = gate.capture().unwrap();
                    (loss_1, loss_8, snap)
                };

                // Run B: deferred scalar loss readback + on-demand final flush (A6 hot path).
                let (def_loss_1, def_loss_8, def_snap) = {
                    let mut trainer = brush
                        .photo_trainer(binding.run, base_model.into())
                        .unwrap()
                        .with_densification(refine_cfg)
                        .unwrap()
                        .with_progressive_resolution(prog_res)
                        .unwrap()
                        .with_visible_only_adam(true);
                    let mut gate = trainer
                        .adaptive_step_boundary(&gpu, binding, &views, schedule)
                        .unwrap();
                    let mut loss_1 = 0.0_f32;
                    let mut loss_8 = 0.0_f32;
                    for step in 1..=steps {
                        gate.begin_step().unwrap();
                        let read_loss = step == 1 || step == steps;
                        let (report, observed) =
                            gate.finish_step_with_loss_readback(read_loss).unwrap();
                        if read_loss {
                            assert!(observed.is_some());
                        } else {
                            assert!(observed.is_none());
                        }
                        if step == 1 {
                            loss_1 = report.loss;
                        }
                        if step == steps {
                            loss_8 = report.loss;
                        }
                    }
                    gate.flush().unwrap();

                    let live = gate.preview_trainer().unwrap();
                    // Preallocated Adam + DensifyStats pools must hold >= active_n rows.
                    assert!(live.adam_capacity() >= live.num_splats());
                    assert!(
                        live.densify_stats_capacity()
                            .is_some_and(|cap| cap >= live.num_splats())
                    );
                    assert_eq!(
                        live.densify_stats.as_ref().unwrap().active_len(),
                        live.num_splats()
                    );
                    // GPU target cache must have reused views and evicted downsampled stages.
                    assert!(live.target_cache.hits() > 0);
                    assert!(live.target_cache.misses() > 0);
                    assert_eq!(
                        live.target_cache.active_stage(),
                        Some(crate::photo::resolution::TargetStage::Full)
                    );
                    assert!(!live.target_cache.contains_size(64, 64));
                    assert!(!live.target_cache.contains_size(96, 96));

                    let snap = gate.capture().unwrap();
                    (loss_1, loss_8, snap)
                };

                // Strict numerical equivalence between synchronous A5 path and A6 deferred-loss path.
                assert!((def_loss_1 - sync_loss_1).abs() < 1e-5);
                assert!((def_loss_8 - sync_loss_8).abs() < 1e-5);
                assert_eq!(def_snap.model.len(), sync_snap.model.len());
                for (&a, &b) in def_snap
                    .model
                    .transforms()
                    .iter()
                    .zip(sync_snap.model.transforms())
                {
                    assert!((a - b).abs() < 1e-5, "transform drift: {a} vs {b}");
                }
                for (&a, &b) in def_snap.model.sh().iter().zip(sync_snap.model.sh()) {
                    assert!((a - b).abs() < 1e-5, "sh drift: {a} vs {b}");
                }
                for (&a, &b) in def_snap
                    .model
                    .opacity_logits()
                    .iter()
                    .zip(sync_snap.model.opacity_logits())
                {
                    assert!((a - b).abs() < 1e-5, "opacity drift: {a} vs {b}");
                }

                drop(brush);
                assert_four_ledgers_zero(&gpu);
            },
        );
    }
}
