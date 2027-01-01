use pensieve_application::{
    RunState, StepOutcome, TrainingConfig, TrainingFailure, TrainingSession, TrainingWorker,
    offline_eval::{EvaluationSummary, MetricResult},
    pipeline::split_training_validation,
};
use pensieve_brush::{INSPECTION_SAMPLE_LIMIT, sample_indices as brush_sample_indices};
use pensieve_ui::training::TelemetryCurve;
use pensieve_viewport::{inspection::sample_indices as viewport_sample_indices, live::Telemetry};
use std::time::{Duration, Instant};

#[derive(Default)]
struct Worker;

impl TrainingWorker for Worker {
    fn step(&mut self, _: TrainingConfig) -> Result<StepOutcome, TrainingFailure> {
        Ok(StepOutcome::empty())
    }
}

#[test]
fn t4_sparse_views_share_source_order_and_retain_selection() {
    let selected = Some(9_999);
    let brush = brush_sample_indices(10_000, selected, INSPECTION_SAMPLE_LIMIT);
    let viewport = viewport_sample_indices(10_000, selected, INSPECTION_SAMPLE_LIMIT);
    assert_eq!(brush, viewport);
    assert_eq!(brush.len(), INSPECTION_SAMPLE_LIMIT);
    assert!(brush.contains(&9_999));
    assert!(brush.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(
        pensieve_viewport::inspection::ORIGINAL_PREVIEW_FRACTION,
        0.44
    );
}

#[test]
fn t5_controls_keep_distinct_terminal_states_and_curve_queries_exact_steps() {
    let mut curve = TelemetryCurve::default();
    for step in 1..=30_000 {
        curve.push(Telemetry {
            step,
            revision: u64::from(step),
            loss: (step != 17).then(|| 1.0 / step as f32),
            elapsed: Duration::from_millis(u64::from(step)),
        });
    }
    let started = Instant::now();
    assert!(curve.envelope(640).len() <= 640);
    assert!(started.elapsed() < Duration::from_millis(1));
    assert_eq!(curve.raw_step(17).unwrap().loss, None);
    assert_eq!(curve.hover(640., 640.).unwrap().step, 30_000);

    let mut paused = TrainingSession::new(
        TrainingConfig {
            max_steps: 3,
            ..TrainingConfig::default()
        },
        Worker,
    )
    .unwrap();
    paused.start().unwrap();
    paused.pause().unwrap();
    assert_eq!(paused.state(), RunState::Paused);
    paused.resume().unwrap();
    assert_eq!(paused.state(), RunState::Running);
    paused.run_step().unwrap();
    paused.stop().unwrap();
    assert_eq!(paused.state(), RunState::Stopped);
    assert_eq!(paused.completed_steps(), 1);

    let mut cancelled = TrainingSession::new(
        TrainingConfig {
            max_steps: 3,
            ..TrainingConfig::default()
        },
        Worker,
    )
    .unwrap();
    cancelled.start().unwrap();
    cancelled.run_step().unwrap();
    cancelled.cancel().unwrap();
    assert_eq!(cancelled.state(), RunState::Cancelled);
    assert_eq!(cancelled.completed_steps(), 1);
}

#[test]
fn t6_validation_slice_and_missing_metrics_keep_exact_step_and_reason() {
    let views = [10_u8, 20, 30, 40];
    let (training, validation) = split_training_validation(&views).unwrap();
    assert_eq!(training, &[10, 20, 30]);
    assert_eq!(validation, &[40]);

    let summary = EvaluationSummary::unavailable(37, &[], "validation render failed");
    assert_eq!(summary.step, 37);
    assert!(matches!(
        summary.metrics.get("PSNR"),
        Some(MetricResult::Unavailable { reason }) if reason == "validation render failed"
    ));
}
