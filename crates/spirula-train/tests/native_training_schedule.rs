use spirula_core::{CancelToken, TrainConfig};
use spirula_train::{
    NativeTrainingScheduleInput, admit_native_progressive_splat_budget, densify_grows_at,
    resolve_native_training_schedule, scheduled_lr,
};

#[test]
fn run_length_does_not_override_lr_horizon() {
    let config = TrainConfig {
        num_iterations: 100,
        max_steps: Some(30_000),
        means_lr: 0.01,
        means_lr_final: Some(0.001),
        ..Default::default()
    };
    let horizon = config.max_steps.unwrap();
    assert_ne!(horizon, config.num_iterations);
    let at_run_end = scheduled_lr(
        config.num_iterations - 1,
        horizon,
        config.means_lr,
        config.means_lr_final,
        None,
    );
    let at_lr_end = scheduled_lr(
        horizon - 1,
        horizon,
        config.means_lr,
        config.means_lr_final,
        None,
    );
    assert!(at_lr_end <= config.means_lr_final.unwrap() * 1.01);
    assert!(at_run_end > at_lr_end);
}

#[test]
fn compositional_schedule_keeps_default_inactive_budget() {
    let cancel = CancelToken::new();
    let config = TrainConfig {
        num_iterations: 10_000,
        refine_every: 50,
        refine_start_iter: 100,
        progressive_splat_budget: true,
        ..Default::default()
    };
    admit_native_progressive_splat_budget(&config).unwrap();
    let step = 500;
    let input = NativeTrainingScheduleInput {
        config: &config,
        train_frame_scale: 1.0,
        splat_linear: false,
        logical_step: step,
        stored_sh_degree: 3,
        run_iterations: config.num_iterations,
    };
    let schedule = resolve_native_training_schedule(input, &cancel).unwrap();
    assert!(schedule.refinement.grows);
    assert_eq!(schedule.growth_cap, i64::from(config.cap_max));
}

#[test]
fn original_cpp_refinement_boundaries_remain_exact() {
    let captured = [
        (0, 30000, 500, 14000, 2500, 100, false),
        (499, 30000, 500, 14000, 2500, 100, false),
        (500, 30000, 500, 14000, 2500, 100, false),
        (501, 30000, 500, 14000, 2500, 100, false),
        (600, 30000, 500, 14000, 2500, 100, true),
        (27400, 30000, 500, 14000, 2500, 100, true),
        (27500, 30000, 500, 14000, 2500, 100, false),
        (27600, 30000, 500, 14000, 2500, 100, false),
        (4999, 20000, 0, 5000, 1000, 1, true),
        (5000, 20000, 0, 5000, 1000, 1, true),
        (19000, 20000, 0, 5000, 1000, 1, false),
        (19000, 20000, 0, 25000, 1000, 1, true),
        (25000, 20000, 0, 25000, 1000, 1, false),
        (600, 30000, 500, 14000, 2500, 0, false),
    ];
    for (step, run, start, stop, tail, every, expected) in captured {
        let config = TrainConfig {
            num_iterations: run,
            refine_start_iter: start,
            refine_stop_iter: stop,
            refine_stop_num_iter: tail,
            refine_every: every,
            ..Default::default()
        };
        assert_eq!(
            densify_grows_at(&config, step, run).unwrap(),
            expected,
            "step {step}, run {run}, start {start}, stop {stop}, tail {tail}, every {every}"
        );
    }
}
