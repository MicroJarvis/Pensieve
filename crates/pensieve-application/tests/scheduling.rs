use pensieve_application::{
    RunState, SessionError, StepOutcome, TrainingConfig, TrainingFailure, TrainingSession,
    TrainingWorker,
    scheduling::{Scheduler, TrainingScheduler, Work},
};
use std::cell::Cell;
use std::ops::Range;
use std::time::Instant;

#[derive(Default)]
struct DeterministicWorker {
    calls: Cell<u32>,
    fail: bool,
}

impl TrainingWorker for DeterministicWorker {
    fn step(&mut self, _config: TrainingConfig) -> Result<StepOutcome, TrainingFailure> {
        self.calls.set(self.calls.get() + 1);
        if self.fail {
            Err(TrainingFailure::Message("deterministic failure".into()))
        } else {
            Ok(StepOutcome::empty())
        }
    }
}

fn product_scheduler(fail: bool) -> TrainingScheduler<usize, DeterministicWorker> {
    let config = TrainingConfig {
        max_steps: 128,
        ..TrainingConfig::default()
    };
    let mut session = TrainingSession::new(
        config,
        DeterministicWorker {
            calls: Cell::new(0),
            fail,
        },
    )
    .unwrap();
    session.start().unwrap();
    TrainingScheduler::new(session)
}

fn run_window(
    camera_boundaries: Range<usize>,
    boundaries: usize,
) -> (usize, usize, usize, Vec<String>) {
    let mut scheduler = product_scheduler(false);
    let mut train_dispatches = 0;
    let mut cameras = 0;
    let mut trace = Vec::new();
    for boundary in 0..boundaries {
        scheduler.request_training();
        if camera_boundaries.contains(&boundary) {
            scheduler.request_camera(boundary as u64 + 1, boundary);
        }
        let Some(work) = scheduler.dispatch_boundary() else {
            trace.push(format!("{boundary}:idle"));
            continue;
        };
        match work.work() {
            Work::Train => {
                train_dispatches += 1;
                scheduler.run_training_step(&work).unwrap();
            }
            Work::Render { .. } => {
                cameras += 1;
                assert!(scheduler.complete(&work, true));
            }
            Work::Edit { .. } | Work::Save { .. } | Work::Background { .. } | Work::Idle => {}
        }
        trace.push(format!("{boundary}:{:?}", work.work()));
    }
    (
        scheduler.session().completed_steps() as usize,
        train_dispatches,
        cameras,
        trace,
    )
}

#[test]
fn priority_trace_and_quantitative_yield_comparison() {
    let measured_start = Instant::now();
    let (baseline_steps, baseline_dispatches, baseline_cameras, baseline_trace) =
        run_window(0..0, 32);
    let (interactive_steps, interactive_dispatches, interactive_cameras, interactive_trace) =
        run_window(8..16, 32);
    let (recovery_steps, recovery_dispatches, recovery_cameras, recovery_trace) =
        run_window(0..16, 32);
    let measured_ns = measured_start.elapsed().as_nanos();
    assert_eq!((baseline_steps, baseline_cameras), (32, 0));
    assert_eq!((interactive_steps, interactive_cameras), (24, 8));
    assert_eq!((recovery_steps, recovery_cameras), (16, 16));
    assert_eq!(baseline_dispatches, baseline_steps);
    assert_eq!(interactive_dispatches, interactive_steps);
    assert_eq!(recovery_dispatches, recovery_steps);
    assert_eq!(interactive_trace[8], "8:Render { sequence: 9, pose: 8 }");
    assert_eq!(interactive_trace[16], "16:Train");
    assert_eq!(recovery_trace[0], "0:Render { sequence: 1, pose: 0 }");
    assert_eq!(recovery_trace[16], "16:Train");
    println!(
        "baseline window=32 boundaries completed_steps={baseline_steps} train_dispatches={baseline_dispatches} camera_dispatches={baseline_cameras} throughput_steps_per_boundary={:.3}",
        baseline_steps as f64 / 32.0
    );
    println!(
        "interactive window=32 boundaries camera_boundaries=8..16 completed_steps={interactive_steps} train_dispatches={interactive_dispatches} camera_dispatches={interactive_cameras} throughput_steps_per_boundary={:.3} relative_to_baseline={:.3}",
        interactive_steps as f64 / 32.0,
        interactive_steps as f64 / baseline_steps as f64
    );
    println!(
        "recovery window=32 boundaries camera_boundaries=0..16 then released completed_steps={recovery_steps} train_dispatches={recovery_dispatches} camera_dispatches={recovery_cameras} first_recovery_boundary=16 throughput_steps_per_boundary={:.3} relative_to_baseline={:.3}",
        recovery_steps as f64 / 32.0,
        recovery_steps as f64 / baseline_steps as f64
    );
    println!(
        "timed_cpu_scheduler_only windows=3 total_boundaries=96 elapsed_ns={measured_ns} hardware_throughput_not_inferred=true"
    );
    println!("baseline_trace={baseline_trace:?}");
    println!("interactive_trace={interactive_trace:?}");
    println!("recovery_trace={recovery_trace:?}");
}

#[test]
fn product_entry_keeps_training_session_identity_and_boundary_order() {
    let mut first = product_scheduler(false);
    let mut second = product_scheduler(false);
    let first_config = first.session().config();
    let second_config = second.session().config();

    first.request_training();
    second.request_training();
    let first_work = first.dispatch_boundary().unwrap();
    let second_work = second.dispatch_boundary().unwrap();
    let first_task = first_work.training_task().unwrap();
    let second_task = second_work.training_task().unwrap();
    assert_eq!(first_task.step(), 1);
    assert_eq!(second_task.step(), 1);
    assert_eq!(first.session().config(), first_config);
    assert_eq!(second.session().config(), second_config);

    for result in [
        Ok(StepOutcome::empty()),
        Err(TrainingFailure::Message("cross-session error".into())),
    ] {
        assert_eq!(
            second.complete_training(&second_work, first_task, result),
            Err(SessionError::StaleTask)
        );
        assert!(second.session().task_slot_occupied());
        assert_eq!(second.session().completed_steps(), 0);
        assert_eq!(second.session().config(), second_config);
    }
    assert_eq!(
        second.complete_training(&first_work, second_task, Ok(StepOutcome::empty())),
        Err(SessionError::StaleTask)
    );
    assert!(second.session().task_slot_occupied());
    assert!(first.run_training_step(&first_work).is_ok());
    assert!(second.run_training_step(&second_work).is_ok());

    first.request_training();
    let old_work = first.dispatch_boundary().unwrap();
    let old_task = old_work.training_task().unwrap();
    assert!(first.run_training_step(&old_work).is_ok());
    first.request_training();
    let current_work = first.dispatch_boundary().unwrap();
    let current_task = current_work.training_task().unwrap();
    assert_ne!(old_task, current_task);
    for result in [
        Ok(StepOutcome::empty()),
        Err(TrainingFailure::Message("old-generation error".into())),
    ] {
        assert_eq!(
            first.complete_training(&current_work, old_task, result),
            Err(SessionError::StaleTask)
        );
        assert!(first.session().task_slot_occupied());
        assert_eq!(first.session().completed_steps(), 2);
    }
    assert!(first.run_training_step(&current_work).is_ok());
    assert_eq!(first.session().completed_steps(), 3);

    first.request_training();
    let training = first.dispatch_boundary().unwrap();
    first.request_edit(77);
    assert!(first.dispatch_boundary().is_none());
    assert!(first.run_training_step(&training).is_ok());
    let edit = first.dispatch_boundary().unwrap();
    assert_eq!(edit.work(), &Work::Edit { sequence: 77 });
    assert!(first.complete(&edit, true));
}

#[test]
fn product_entry_cancel_failure_and_reschedule_release_only_current_slot() {
    let mut cancelled = product_scheduler(false);
    cancelled.request_training();
    let active = cancelled.dispatch_boundary().unwrap();
    let task = active.training_task().unwrap();
    cancelled.request_edit(9);
    assert_eq!(cancelled.cancel_training(&active), Ok(()));
    assert_eq!(cancelled.session().state(), RunState::Cancelled);
    assert!(!cancelled.session().task_slot_occupied());
    assert_eq!(
        cancelled.complete_training(&active, task, Ok(StepOutcome::empty())),
        Err(SessionError::StaleTask)
    );
    let edit = cancelled.dispatch_boundary().unwrap();
    assert_eq!(edit.work(), &Work::Edit { sequence: 9 });
    assert!(cancelled.complete(&edit, true));

    let mut failed = product_scheduler(true);
    failed.request_training();
    let active = failed.dispatch_boundary().unwrap();
    assert_eq!(
        failed.run_training_step(&active),
        Err(SessionError::StepFailed(TrainingFailure::Message(
            "deterministic failure".into()
        )))
    );
    assert_eq!(failed.session().state(), RunState::Failed);
    assert!(!failed.session().resources_held());
    failed.request_camera(1, 3);
    let camera = failed.dispatch_boundary().unwrap();
    assert_eq!(
        camera.work(),
        &Work::Render {
            sequence: 1,
            pose: 3
        }
    );
    assert!(failed.complete(&camera, true));
}

#[test]
fn product_entry_stop_releases_training_slot_and_rejects_late_callback() {
    let mut stopped = product_scheduler(false);
    stopped.request_training();
    let active = stopped.dispatch_boundary().unwrap();
    let task = active.training_task().unwrap();
    stopped.request_edit(10);
    assert_eq!(stopped.stop_training(&active), Ok(()));
    assert_eq!(stopped.session().state(), RunState::Stopped);
    assert!(!stopped.session().task_slot_occupied());
    assert_eq!(
        stopped.complete_training(&active, task, Ok(StepOutcome::empty())),
        Err(SessionError::StaleTask)
    );
    let edit = stopped.dispatch_boundary().unwrap();
    assert_eq!(edit.work(), &Work::Edit { sequence: 10 });
    assert!(stopped.complete(&edit, true));
}

#[test]
fn mixed_arrival_and_stale_callback_trace() {
    let mut scheduler = Scheduler::<&'static str>::default();
    scheduler.request_background(40);
    scheduler.request_save(30);
    scheduler.request_training();
    scheduler.request_edit(20);
    scheduler.request_camera(1, "camera-1");
    scheduler.request_camera(2, "camera-2");
    let camera = scheduler.dispatch_boundary().unwrap();
    assert_eq!(
        camera,
        Work::Render {
            sequence: 2,
            pose: "camera-2"
        }
    );
    assert!(!scheduler.complete(
        &Work::Render {
            sequence: 99,
            pose: "late-old-result"
        },
        true
    ));
    assert!(scheduler.complete(&camera, true));
    let edit = scheduler.dispatch_boundary().unwrap();
    assert_eq!(edit, Work::Edit { sequence: 20 });
    assert!(scheduler.complete(&edit, true));
    let train = scheduler.dispatch_boundary().unwrap();
    assert_eq!(train, Work::Train);
    assert!(scheduler.complete(&train, true));
    let save = scheduler.dispatch_boundary().unwrap();
    assert_eq!(save, Work::Save { batch: 30 });
    assert!(!scheduler.complete(&save, false));
    let background = scheduler.dispatch_boundary().unwrap();
    assert_eq!(background, Work::Background { task: 40 });
    assert!(scheduler.complete(&background, true));
    println!(
        "mixed_trace=[camera_latest=2, stale_callback_rejected, edit=20, train, save=30(error), background=40]"
    );
}
