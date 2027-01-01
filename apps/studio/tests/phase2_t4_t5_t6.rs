use eframe::egui::{Context, Pos2, RawInput, Rect, Shape, vec2};
use pensieve_application::{
    RunState, StepOutcome, TrainingConfig, TrainingFailure, TrainingSession, TrainingWorker,
    offline_eval::{
        EvaluationArchive, EvaluationConfig, EvaluationSummary, Metric, MetricResult, ModelSnapshot,
    },
    pipeline::split_training_validation,
};
use pensieve_brush::{INSPECTION_SAMPLE_LIMIT, sample_indices as brush_sample_indices};
use pensieve_ui::{
    ReconstructionPanel,
    i18n::Language,
    inspection_panel_widths,
    jobs::{Jobs, Kind, State},
    training::TelemetryCurve,
};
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
    let [preview, overview] = inspection_panel_widths(1_000.);
    assert!((preview - 560.).abs() < f32::EPSILON);
    assert!((overview - 440.).abs() < f32::EPSILON);
    let dense = brush_sample_indices(600, Some(599), INSPECTION_SAMPLE_LIMIT);
    assert_eq!(dense.len(), INSPECTION_SAMPLE_LIMIT);
    assert!(dense.contains(&599));
}

#[test]
fn t4_reconstruction_panel_uses_the_language_aware_entry_point() {
    let context = Context::default();
    let mut panel = ReconstructionPanel::default();
    let output = context.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(960., 720.))),
            ..Default::default()
        },
        |ui| {
            assert!(panel.show_with_language(ui, Language::En));
        },
    );
    assert!(output.shapes.iter().any(|shape| {
        matches!(&shape.shape, Shape::Text(text) if text.galley.text() == "Reconstruction")
    }));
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

    let mut stopped_before_first_step = TrainingSession::new(
        TrainingConfig {
            max_steps: 3,
            ..TrainingConfig::default()
        },
        Worker,
    )
    .unwrap();
    stopped_before_first_step.start().unwrap();
    stopped_before_first_step.stop().unwrap();
    assert_eq!(stopped_before_first_step.state(), RunState::Stopped);
    assert_eq!(stopped_before_first_step.completed_steps(), 0);

    let mut jobs = Jobs::default();
    let id = jobs.enqueue(Kind::Training, Instant::now());
    assert!(jobs.set_running(id));
    assert!(jobs.pause(id));
    assert_eq!(jobs.get(id).unwrap().state(), &State::Paused);
    assert!(jobs.resume(id));
    assert_eq!(jobs.get(id).unwrap().state(), &State::Running);
    assert!(jobs.finish(id, State::Stopped, Instant::now()));
    assert_eq!(jobs.get(id).unwrap().state(), &State::Stopped);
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

    let config = EvaluationConfig::new(pensieve_engine::ModelRevision(7), [Metric::Psnr]);
    let snapshot = ModelSnapshot::for_revision(pensieve_engine::ModelRevision(7), "digest");
    let archive = EvaluationArchive {
        schema: EvaluationArchive::SCHEMA,
        command: vec!["pipeline".into()],
        exit_code: 1,
        config,
        summary,
        snapshot_before: snapshot.clone(),
        snapshot_after: snapshot,
        snapshot_unchanged: true,
        negative_controls: Default::default(),
    };
    let root = tempfile::tempdir().unwrap();
    archive
        .write_json(&root.path().join("evaluation.json"))
        .unwrap();
    let bytes = std::fs::read(root.path().join("evaluation.json")).unwrap();
    assert!(
        String::from_utf8(bytes)
            .unwrap()
            .contains("validation render failed")
    );
}
