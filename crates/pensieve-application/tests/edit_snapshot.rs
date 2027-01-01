use pensieve_application::{
    RunState, SessionError, TaskHandle, TrainingConfig, TrainingFailure,
    editing::{
        EditError::*, EditFrame, EditKind, EditLease, EditPhase, EditScheduler, EditSnapshot,
    },
    scheduling::{Priority, ScheduledWork, Work},
};
use pensieve_core::Cancellation;
use pensieve_engine::{
    ModelRevision, PackedGaussians, StepError,
    editing::{Optimized, RowError, TrainingRow, TrainingRows},
    refinement::{Model, Operation, Refinement, Version},
};
use pensieve_scene::{AssetId, AssetPoints, PointError, PointRef, PointVersion, StablePointId};
use sha2::{Digest, Sha256};
use std::sync::{Arc, Barrier, Mutex, mpsc};

type Run = EditScheduler<u32, [u32; 2], u32>;
type Rows = TrainingRows<[u32; 2], u32>;
type Update = Optimized<[u32; 2], u32>;

fn packed(xs: &[f32]) -> PackedGaussians {
    let transforms = xs
        .iter()
        .flat_map(|&x| [x, 0., 2., 1., 0., 0., 0., -1., -1., -1.])
        .collect();
    PackedGaussians::from_parts(
        xs.len(),
        1,
        transforms,
        vec![0.; xs.len() * 3],
        vec![-0.; xs.len()],
    )
    .unwrap()
}

fn row(i: u32) -> TrainingRow<[u32; 2], u32> {
    TrainingRow {
        adam: [i, i * 2],
        statistics: i * 3,
    }
}

fn start(stats: u64) -> Run {
    Run::start(
        TrainingConfig {
            max_steps: 10,
            ..Default::default()
        },
        AssetPoints::fresh(AssetId(138), packed(&[1., 2., 3.])).unwrap(),
        Rows {
            optimizer_generation: 7,
            statistics_generation: stats,
            rows: vec![row(1), row(2), row(3)],
        },
    )
    .unwrap()
}

fn point(run: &Run, index: usize) -> PointRef {
    let p = run.points().unwrap();
    p.point_at(p.version(), index).unwrap()
}

fn train(run: &mut Run) -> ScheduledWork<u32> {
    run.request_training().unwrap();
    run.dispatch_boundary().unwrap()
}

fn optimizer(_: TaskHandle, points: &AssetPoints, state: &Rows) -> Result<Update, TrainingFailure> {
    let xs = points
        .parameters()
        .transforms()
        .as_chunks::<10>()
        .0
        .iter()
        .map(|t| t[0] + 10.)
        .collect::<Vec<_>>();
    Ok(Update {
        parameters: packed(&xs),
        rows: state.rows.iter().map(|s| row(s.adam[0] + 10)).collect(),
        refinement: None,
    })
}

fn lock(run: &mut Run, kind: EditKind) -> (EditLease, EditFrame) {
    let request = run.request_edit(kind).unwrap();
    let snapshot = run.confirm_pause(request).unwrap();
    let lease = run.acquire(request).unwrap();
    let frame = run.preview().unwrap();
    assert_eq!(frame.snapshot, snapshot);
    (lease, frame)
}

// The optimizer has advanced data once. Prune 2, split 3 into 3 and 4,
// then permute to [3,4,1]. Capture checks real parameter and identity bits.
fn refine(parameters: PackedGaussians) -> Refinement {
    let version = Version {
        asset: 138,
        topology: 0,
        data: 1,
    };
    let before = Model {
        version,
        ids: vec![1, 2, 3],
        last_issued: 3,
        parameters,
    };
    let next = packed(&[11., 12.5, 13.5]);
    let after = Model {
        version: Version {
            topology: 3,
            data: 5,
            ..version
        },
        ids: vec![3, 4, 1],
        last_issued: 4,
        parameters: next.gather(&[1, 2, 0]).unwrap(),
    };
    Refinement::capture(
        before,
        Operation {
            kept: &[0, 2],
            parents: &[2],
            parameters: &next,
            order: &[1, 2, 0],
        },
        after,
    )
    .unwrap()
}

#[test]
fn delete_during_refinement_drains_both_slots_before_lock_and_resumes_in_priority_order() {
    let mut run = start(50);
    let observed = run.preview().unwrap();
    let old_point = point(&run, 0);
    let work = train(&mut run);
    let (started, ready) = mpsc::channel();
    let (finish, waiting) = mpsc::channel();
    run.prepare_step(&work, |task, points, state| {
        let mut update = optimizer(task, points, state)?;
        let model = update.parameters.clone();
        let thread = std::thread::spawn(move || {
            started.send(()).unwrap();
            waiting.recv().unwrap();
            refine(model)
        });
        update.refinement = Some(Box::new(move || Ok(thread.join().unwrap())));
        Ok(update)
    })
    .unwrap();
    ready.recv().unwrap();
    run.request_background(1);
    run.request_save(2);
    run.request_training().unwrap();
    let pause = run.request_edit(EditKind::Delete).unwrap();
    assert_eq!(run.phase(), EditPhase::PauseRequested);
    assert_eq!(run.state().in_flight, Some(Priority::Training));
    assert!(run.session().task_slot_occupied());
    assert_eq!(run.confirm_pause(pause), Err(InFlight));
    assert_eq!(run.acquire(pause), Err(NotPaused));
    assert_eq!(run.request_training(), Err(Busy));
    assert!(run.dispatch_boundary().is_none());
    assert_eq!(run.preview().unwrap().snapshot, observed.snapshot);
    assert_eq!(run.points().unwrap().history().len(), 1);
    assert_eq!(run.training_rows().unwrap().rows, [row(1), row(2), row(3)]);
    finish.send(()).unwrap();
    assert_eq!(run.finish_step(&work).unwrap().step, 1);
    assert_eq!(run.state().in_flight, None);
    assert!(!run.session().task_slot_occupied());
    assert_eq!(run.acquire(pause), Err(NotPaused));
    assert_eq!(run.points().unwrap().history().len(), 3);
    assert_eq!(run.points().unwrap().mappings().len(), 1);
    assert_eq!(
        run.training_rows().unwrap().rows,
        [row(13), TrainingRow::default(), row(11)]
    );
    assert_eq!(point(&run, 2).id, old_point.id);
    assert_eq!(run.points().unwrap().parents()[1], Some(StablePointId(3)));
    let snapshot = run.confirm_pause(pause).unwrap();
    let evaluation = run.session().evaluation_snapshot().unwrap();
    assert_eq!(
        snapshot,
        EditSnapshot {
            session_id: run.session().session_id(),
            training_step: 1,
            revision: ModelRevision(5),
            parameter_digest: evaluation.parameter_digest,
            optimizer_generation: 8,
            statistics_generation: 51,
            refinement_generation: 3,
            point_version: PointVersion {
                asset: AssetId(138),
                topology: 3,
                data: 5
            },
            last_issued: 4,
            id_digest: Sha256::digest([3_u64, 4, 1].map(u64::to_le_bytes).as_flattened()).into(),
        }
    );
    assert_ne!(
        snapshot.parameter_digest,
        observed.snapshot.parameter_digest
    );
    assert_eq!(run.session().state(), RunState::Paused);
    assert_eq!(run.phase(), EditPhase::Paused);
    run.request_camera(11, 4);
    assert_eq!(run.acquire(pause), Err(InFlight));
    let render = run.dispatch_boundary().unwrap();
    assert!(matches!(render.work(), Work::Render { sequence: 11, .. }));
    assert_eq!(run.complete_preview_or_io(&render, true), Ok(true));
    let lease = run.acquire(pause).unwrap();
    assert_eq!(run.phase(), EditPhase::Locked);
    assert_eq!(run.acquire(pause), Err(Busy));
    assert_eq!(run.request_edit(EditKind::Reorder), Err(Busy));
    assert_eq!(run.request_training(), Err(Busy));
    assert!(run.dispatch_boundary().is_none());
    assert_eq!(
        run.finish_step(&work),
        Err(Session(SessionError::StaleTask))
    );
    assert_eq!(
        run.prepare_step(&work, |_, _, _| panic!()),
        Err(Session(SessionError::StaleTask))
    );
    assert_eq!(
        run.complete_preview_or_io(&render, false),
        Err(Session(SessionError::StaleTask))
    );
    let frame = run.preview().unwrap();
    let cancel = Cancellation::default();
    assert_eq!(
        run.commit(lease, &observed, &[old_point], &cancel),
        Err(StaleFrame)
    );
    assert_eq!(
        run.commit(lease, &frame, &[old_point], &cancel),
        Err(Points(PointError::WrongVersion))
    );
    run.commit(lease, &frame, &[point(&run, 2)], &cancel)
        .unwrap();
    assert_eq!(run.phase(), EditPhase::Committed);
    assert_eq!(
        run.commit(lease, &frame, &[old_point], &cancel),
        Err(StaleLease)
    );
    assert_eq!(run.request_training(), Err(Busy));
    let edited = run.preview().unwrap().snapshot;
    assert_eq!(
        edited.point_version,
        PointVersion {
            asset: AssetId(138),
            topology: 4,
            data: 6
        }
    );
    assert_eq!(
        (
            edited.optimizer_generation,
            edited.statistics_generation,
            edited.refinement_generation
        ),
        (9, 52, 4)
    );
    assert_eq!((edited.training_step, edited.last_issued), (1, 4));
    assert_ne!(edited.parameter_digest, snapshot.parameter_digest);
    assert_ne!(edited.id_digest, snapshot.id_digest);
    assert_eq!(
        run.training_rows().unwrap().rows,
        [row(13), TrainingRow::default()]
    );
    assert_eq!(
        run.session()
            .evaluation_snapshot()
            .unwrap()
            .parameter_digest,
        edited.parameter_digest
    );
    run.release(lease).unwrap();
    assert_eq!(run.session().state(), RunState::Running);
    assert_eq!(run.release(lease), Err(StaleLease));
    assert_eq!(run.validate_result(lease, &frame), Err(StaleLease));
    let next = run.dispatch_boundary().unwrap();
    assert_eq!(
        run.finish_step(&work),
        Err(Session(SessionError::StaleTask))
    );
    run.prepare_step(&next, optimizer).unwrap();
    assert_eq!(run.finish_step(&next).unwrap().step, 2);
    assert_eq!(run.training_rows().unwrap().rows, [row(23), row(10)]);
    for expected in [Work::Save { batch: 2 }, Work::Background { task: 1 }] {
        let ticket = run.dispatch_boundary().unwrap();
        assert_eq!(ticket.work(), &expected);
        run.complete_preview_or_io(&ticket, true).unwrap();
    }
    assert_eq!(run.state(), Default::default());
    run.stop().unwrap();
    assert_eq!(run.phase(), EditPhase::Terminal);
}

#[test]
fn every_snapshot_field_and_frame_is_checked_for_callbacks_and_writes() {
    let mut run = start(12);
    let work = train(&mut run);
    run.prepare_step(&work, optimizer).unwrap();
    run.finish_step(&work).unwrap();
    let (lease, old) = lock(&mut run, EditKind::Delete);
    let frame = run.preview().unwrap();
    let selected = [point(&run, 0)];
    let cancel = Cancellation::default();
    assert_eq!(run.validate_result(lease, &old), Err(StaleFrame));
    assert_eq!(run.commit(lease, &old, &selected, &cancel), Err(StaleFrame));
    let mut other = start(12);
    let (foreign, foreign_frame) = lock(&mut other, EditKind::Delete);
    assert_eq!(
        run.validate_result(foreign, &foreign_frame),
        Err(StaleLease)
    );
    assert_eq!(run.release(foreign), Err(StaleLease));
    assert_eq!(
        run.commit(foreign, &frame, &selected, &cancel),
        Err(StaleLease)
    );
    for drift in [
        |s: &mut EditSnapshot| s.session_id ^= 1,
        |s: &mut EditSnapshot| s.training_step -= 1,
        |s: &mut EditSnapshot| s.revision.0 -= 1,
        |s: &mut EditSnapshot| s.parameter_digest.clear(),
        |s: &mut EditSnapshot| s.optimizer_generation -= 1,
        |s: &mut EditSnapshot| s.statistics_generation -= 1,
        |s: &mut EditSnapshot| s.refinement_generation ^= 1,
        |s: &mut EditSnapshot| s.point_version.asset.0 ^= 1,
        |s: &mut EditSnapshot| s.point_version.data -= 1,
        |s: &mut EditSnapshot| s.point_version.topology ^= 1,
        |s: &mut EditSnapshot| s.id_digest[0] ^= 1,
        |s: &mut EditSnapshot| s.last_issued -= 1,
    ] {
        let mut stale = frame.clone();
        drift(&mut stale.snapshot);
        assert_eq!(run.validate_result(lease, &stale), Err(SnapshotChanged));
        assert_eq!(
            run.commit(lease, &stale, &selected, &cancel),
            Err(SnapshotChanged)
        );
        assert_eq!(run.validate_result(lease, &frame), Ok(()));
        assert_eq!(run.state(), Default::default());
        assert_eq!(run.points().unwrap().history().len(), 2);
    }
    run.release(lease).unwrap();
    assert_eq!(
        run.commit(lease, &frame, &selected, &cancel),
        Err(StaleLease)
    );
    let (new, fresh) = lock(&mut run, EditKind::Delete);
    assert_eq!(fresh.snapshot, frame.snapshot);
    assert_eq!(
        run.commit(lease, &fresh, &selected, &cancel),
        Err(StaleLease)
    );
    assert_eq!(run.release(lease), Err(StaleLease));
    run.commit(new, &fresh, &selected, &cancel).unwrap();
    run.release(new).unwrap();
}

#[test]
fn concurrent_acquirers_have_one_winner_and_no_ticket_leak() {
    let mut run = start(16);
    let request = run.request_edit(EditKind::Reorder).unwrap();
    run.confirm_pause(request).unwrap();
    let run = Arc::new(Mutex::new(run));
    let barrier = Arc::new(Barrier::new(2));
    let joins = [0, 1].map(|_| {
        let run = run.clone();
        let barrier = barrier.clone();
        std::thread::spawn(move || {
            barrier.wait();
            run.lock().unwrap().acquire(request)
        })
    });
    let results = joins.map(|t| t.join().unwrap());
    assert_eq!(results.iter().filter(|r| **r == Err(Busy)).count(), 1);
    let lease = results.into_iter().find_map(Result::ok).unwrap();
    let mut run = run.lock().unwrap();
    let frame = run.preview().unwrap();
    let order = [point(&run, 1), point(&run, 2), point(&run, 0)];
    run.commit(lease, &frame, &order, &Cancellation::default())
        .unwrap();
    assert_eq!(run.training_rows().unwrap().rows, [row(2), row(3), row(1)]);
    assert_eq!(point(&run, 2).id, StablePointId(1));
    run.release(lease).unwrap();
    assert_eq!(run.state(), Default::default());
    assert_eq!(run.phase(), EditPhase::Observing);
}

#[test]
fn cancellation_errors_and_epoch_replay_leave_both_tables_untouched() {
    let mut run = start(11);
    let pause = run.request_edit(EditKind::Delete).unwrap();
    run.cancel_request(pause).unwrap();
    let next = run.request_edit(EditKind::Delete).unwrap();
    assert_eq!(run.confirm_pause(pause), Err(StaleRequest));
    run.confirm_pause(next).unwrap();
    assert_eq!(run.acquire(pause), Err(StaleRequest));
    run.cancel_request(next).unwrap();
    assert_eq!(run.state(), Default::default());
    let (lease, frame) = lock(&mut run, EditKind::Delete);
    let a = point(&run, 0);
    let missing = PointRef {
        id: StablePointId(50),
        ..a
    };
    let token = Cancellation::default();
    assert_eq!(
        run.commit(lease, &frame, &[a, a], &token),
        Err(InvalidSelection)
    );
    assert_eq!(
        run.commit(lease, &frame, &[a, missing], &token),
        Err(Points(PointError::UnknownId(missing.id)))
    );
    token.cancel();
    assert_eq!(run.commit(lease, &frame, &[a], &token), Err(Cancelled));
    assert_eq!(run.release(lease), Err(StaleLease));
    assert_eq!(run.validate_result(lease, &frame), Err(StaleLease));
    assert_eq!(run.preview().unwrap().snapshot, frame.snapshot);
    assert_eq!(run.points().unwrap().history().len(), 1);
    assert_eq!(run.training_rows().unwrap().rows, [row(1), row(2), row(3)]);
    let work = train(&mut run);
    assert_eq!(run.finish_step(&work), Err(NotPrepared));
    let pending = run.request_edit(EditKind::Delete).unwrap();
    assert_eq!(run.confirm_pause(pending), Err(InFlight));
    run.prepare_step(&work, optimizer).unwrap();
    assert_eq!(run.prepare_step(&work, optimizer), Err(AlreadyPrepared));
    run.finish_step(&work).unwrap();
    run.confirm_pause(pending).unwrap();
    let current = run.acquire(pending).unwrap();
    run.stop().unwrap();
    assert_eq!(run.release(current), Err(StaleLease));
    assert!(!run.session().resources_held());

    let mut exhausted = start(u64::MAX);
    let (lease, frame) = lock(&mut exhausted, EditKind::Delete);
    assert_eq!(
        exhausted.commit(lease, &frame, &[a], &Cancellation::default()),
        Err(Rows(RowError::GenerationExhausted))
    );
    assert_eq!(exhausted.preview().unwrap().snapshot, frame.snapshot);
    assert_eq!(exhausted.points().unwrap().history().len(), 1);
    exhausted.release(lease).unwrap();
}

#[test]
fn in_flight_camera_blocks_preview_callbacks_and_deletion() {
    let mut run = start(17);
    let (lease, frame) = lock(&mut run, EditKind::Delete);
    let selection = [point(&run, 0)];
    run.request_camera(1, 1);
    let render = run.dispatch_boundary().unwrap();
    assert!(matches!(render.work(), Work::Render { sequence: 1, .. }));
    assert!(!run.state().camera);
    assert_eq!(run.state().in_flight, Some(Priority::Camera));
    assert_eq!(run.preview(), Err(InFlight));
    assert_eq!(run.validate_result(lease, &frame), Err(InFlight));
    assert_eq!(
        run.commit(lease, &frame, &selection, &Cancellation::default()),
        Err(InFlight)
    );
    assert_eq!(run.points().unwrap().parameters().len(), 3);
    assert_eq!(
        run.points().unwrap().version(),
        frame.snapshot.point_version
    );
    assert_eq!(run.phase(), EditPhase::Locked);
    assert_eq!(run.complete_preview_or_io(&render, true), Ok(true));
    assert_eq!(run.validate_result(lease, &frame), Err(StaleFrame));
    let fresh = run.preview().unwrap();
    assert_eq!(fresh.snapshot, frame.snapshot);
    run.commit(lease, &fresh, &selection, &Cancellation::default())
        .unwrap();
    assert_eq!(run.points().unwrap().parameters().len(), 2);
    run.release(lease).unwrap();
}

#[test]
fn camera_streak_is_observation_only_while_pause_requested_paused_and_locked() {
    fn four_camera_only(run: &mut Run) {
        for sequence in 1..=4 {
            run.request_camera(sequence, sequence as u32);
            let ticket = run.dispatch_boundary().expect("camera ticket");
            assert!(matches!(ticket.work(), Work::Render { sequence: id, .. } if *id == sequence));
            assert_eq!(ticket.training_task(), None);
            assert_eq!(run.complete_preview_or_io(&ticket, true), Ok(true));
        }
    }

    let mut requested = start(21);
    requested.request_save(101);
    requested.request_background(102);
    let pause = requested.request_edit(EditKind::Delete).unwrap();
    assert_eq!(requested.phase(), EditPhase::PauseRequested);
    four_camera_only(&mut requested);
    assert_eq!(requested.phase(), EditPhase::PauseRequested);
    assert_eq!(requested.state().in_flight, None);
    assert_eq!(requested.state().saves, 1);
    assert_eq!(requested.state().background, 1);
    requested.cancel_request(pause).unwrap();

    let mut paused = start(22);
    paused.request_save(201);
    paused.request_background(202);
    let pause = paused.request_edit(EditKind::Delete).unwrap();
    paused.confirm_pause(pause).unwrap();
    assert_eq!(paused.phase(), EditPhase::Paused);
    four_camera_only(&mut paused);
    assert_eq!(paused.phase(), EditPhase::Paused);
    assert_eq!(paused.state().edits, 1);
    assert_eq!(paused.state().saves, 1);
    assert_eq!(paused.state().background, 1);
    paused.cancel_request(pause).unwrap();

    let mut locked = start(23);
    locked.request_save(301);
    locked.request_background(302);
    let pause = locked.request_edit(EditKind::Delete).unwrap();
    locked.confirm_pause(pause).unwrap();
    let lease = locked.acquire(pause).unwrap();
    assert_eq!(locked.phase(), EditPhase::Locked);
    four_camera_only(&mut locked);
    assert_eq!(locked.phase(), EditPhase::Locked);
    assert_eq!(locked.state().saves, 1);
    assert_eq!(locked.state().background, 1);
    locked.release(lease).unwrap();
    assert_eq!(locked.phase(), EditPhase::Observing);
}

#[test]
fn failed_camera_blocks_preview_callbacks_and_deletion_until_success() {
    let mut run = start(17);
    run.request_camera(1, 1);
    let first = run.dispatch_boundary().unwrap();
    assert_eq!(run.complete_preview_or_io(&first, true), Ok(true));
    let (lease, frame) = lock(&mut run, EditKind::Delete);
    let selection = [point(&run, 0)];
    let cancel = Cancellation::default();
    run.request_camera(2, 2);
    let failed = run.dispatch_boundary().unwrap();
    assert_eq!(run.complete_preview_or_io(&failed, false), Ok(false));
    assert_eq!(run.state(), Default::default());
    assert_eq!(run.preview(), Err(StaleFrame));
    assert_eq!(run.validate_result(lease, &frame), Err(StaleFrame));
    assert_eq!(
        run.commit(lease, &frame, &selection, &cancel),
        Err(StaleFrame)
    );
    assert_eq!(run.points().unwrap().parameters().len(), 3);
    assert_eq!(
        run.points().unwrap().version(),
        frame.snapshot.point_version
    );
    assert_eq!(run.points().unwrap().history().len(), 1);
    assert_eq!(run.training_rows().unwrap().rows, [row(1), row(2), row(3)]);
    assert_eq!(run.phase(), EditPhase::Locked);

    assert_eq!(
        run.complete_preview_or_io(&failed, true),
        Err(Session(SessionError::StaleTask))
    );
    assert_eq!(run.preview(), Err(StaleFrame));
    run.request_camera(3, 2);
    let retry = run.dispatch_boundary().unwrap();
    assert_eq!(run.preview(), Err(InFlight));
    assert_eq!(run.complete_preview_or_io(&retry, true), Ok(true));
    assert_eq!(run.validate_result(lease, &frame), Err(StaleFrame));
    let fresh = run.preview().unwrap();
    assert_eq!(fresh.snapshot, frame.snapshot);
    run.validate_result(lease, &fresh).unwrap();
    run.commit(lease, &fresh, &selection, &cancel).unwrap();
    assert_eq!(run.points().unwrap().parameters().len(), 2);
    assert_eq!(run.training_rows().unwrap().rows, [row(2), row(3)]);
    run.release(lease).unwrap();
}

#[test]
fn superseded_camera_and_cross_session_tickets_cannot_authorize_a_write() {
    let mut run = start(17);
    let mut other = start(17);
    let foreign = train(&mut other);
    let live = train(&mut run);
    assert_eq!(
        run.prepare_step(&foreign, optimizer),
        Err(Session(SessionError::StaleTask))
    );
    run.prepare_step(&live, optimizer).unwrap();
    assert_eq!(
        run.finish_step(&foreign),
        Err(Session(SessionError::StaleTask))
    );
    run.finish_step(&live).unwrap();
    let (lease, frame) = lock(&mut run, EditKind::Delete);
    run.request_camera(1, 1);
    let old = run.dispatch_boundary().unwrap();
    run.request_camera(2, 2);
    assert_eq!(run.complete_preview_or_io(&old, true), Err(StaleFrame));
    let latest = run.dispatch_boundary().unwrap();
    assert_eq!(
        run.complete_preview_or_io(&old, false),
        Err(Session(SessionError::StaleTask))
    );
    assert_eq!(run.state().in_flight, Some(Priority::Camera));
    run.complete_preview_or_io(&latest, true).unwrap();
    assert_eq!(run.validate_result(lease, &frame), Err(StaleFrame));
    let fresh = run.preview().unwrap();
    run.validate_result(lease, &fresh).unwrap();
    run.release(lease).unwrap();
}

#[test]
fn failed_refinement_never_grants_a_lock_or_leaks_a_ticket() {
    let mut run = start(14);
    let work = train(&mut run);
    run.prepare_step(&work, |task, p, s| {
        let mut update = optimizer(task, p, s)?;
        update.refinement = Some(Box::new(|| Err(StepError::Readback)));
        Ok(update)
    })
    .unwrap();
    let pause = run.request_edit(EditKind::Delete).unwrap();
    assert!(matches!(
        run.finish_step(&work),
        Err(Session(SessionError::StepFailed(_)))
    ));
    assert_eq!(run.session().state(), RunState::Failed);
    assert_eq!(run.state(), Default::default());
    assert!(!run.session().task_slot_occupied());
    assert_eq!(run.confirm_pause(pause), Err(StaleRequest));
    assert_eq!(run.acquire(pause), Err(NotPaused));
}

#[test]
fn last_step_retains_the_committed_worker_only_until_release_or_cancel() {
    for cancel in [true, false] {
        let mut run = Run::start(
            TrainingConfig::default(),
            AssetPoints::fresh(AssetId(138), packed(&[1., 2.])).unwrap(),
            Rows {
                optimizer_generation: 0,
                statistics_generation: 0,
                rows: vec![row(1), row(2)],
            },
        )
        .unwrap();
        let work = train(&mut run);
        let request = run.request_edit(EditKind::Delete).unwrap();
        run.prepare_step(&work, optimizer).unwrap();
        run.finish_step(&work).unwrap();
        assert!(run.session().resources_held());
        if cancel {
            run.cancel_request(request).unwrap();
        } else {
            run.confirm_pause(request).unwrap();
            let lease = run.acquire(request).unwrap();
            let frame = run.preview().unwrap();
            run.commit(lease, &frame, &[point(&run, 0)], &Cancellation::default())
                .unwrap();
            run.release(lease).unwrap();
            assert_eq!(run.release(lease), Err(StaleLease));
        }
        assert_eq!(run.session().state(), RunState::Completed);
        assert!(!run.session().resources_held());
        assert_eq!(run.state(), Default::default());
    }
}

#[test]
fn retired_token_cannot_write_in_observation_or_during_a_new_pause() {
    let mut run = start(31);
    let (old, frame) = lock(&mut run, EditKind::Delete);
    let selection = [point(&run, 0)];
    run.release(old).unwrap();
    let reject = |run: &mut Run| {
        let state = run.state();
        assert_eq!(
            run.commit(old, &frame, &selection, &Cancellation::default()),
            Err(StaleLease)
        );
        assert_eq!(run.state(), state);
        assert_eq!(run.points().unwrap().history().len(), 1);
        assert_eq!(run.training_rows().unwrap().rows, [row(1), row(2), row(3)]);
    };
    reject(&mut run);
    let work = train(&mut run);
    let request = run.request_edit(EditKind::Delete).unwrap();
    reject(&mut run);
    assert!(matches!(
        run.prepare_step(&work, |_, _, _| Err(TrainingFailure::Message(
            "optimizer failed".into()
        ))),
        Err(Session(SessionError::StepFailed(_)))
    ));
    assert_eq!(run.confirm_pause(request), Err(StaleRequest));
    assert_eq!(run.session().state(), RunState::Failed);
    assert_eq!(run.state(), Default::default());
}
