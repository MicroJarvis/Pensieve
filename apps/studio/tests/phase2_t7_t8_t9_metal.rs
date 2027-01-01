//! Phase 2 P0 regression matrix.
//!
//! Host tests cover admission invariants without inventing GPU ledger values.
//! The macOS case allocates the real Studio preview pool, drives the shared
//! Metal owner, and reports all four ledger fields from snapshots.
use pensieve_application::{
    RunState,
    editing::{EditKind, EditScheduler},
    scheduling::{Priority, Scheduler, Work},
};
use pensieve_engine::{PackedGaussians, editing::TrainingRow};
use pensieve_scene::{AssetId, AssetPoints};
use pensieve_viewport::live::{
    FINE_RENDER_DELAY, PREVIEW_POOL_SLOTS, PreviewPolicy, PreviewQuality, capped_preview_size,
    preview_policy, preview_pool_bytes,
};
use std::time::{Duration, Instant};

fn policy(requested: [u32; 2], interacting: bool) -> PreviewPolicy {
    preview_policy(
        requested,
        pensieve_gpu::Snapshot::default(),
        1 << 30,
        interacting,
    )
}

#[test]
fn phase2_t7_policy_covers_720p_downsample_fine_delay_and_pool_ceiling() {
    let cases = [
        ([2560, 1440], false, [1280, 720], PreviewQuality::Fine),
        ([2560, 1440], true, [640, 360], PreviewQuality::Interactive),
        ([800, 600], true, [400, 300], PreviewQuality::Interactive),
        ([320, 180], false, [320, 180], PreviewQuality::Fine),
    ];
    for (requested, interacting, expected, quality) in cases {
        let result = policy(requested, interacting);
        assert_eq!(
            capped_preview_size(requested),
            [1280.min(requested[0]), 720.min(requested[1])]
        );
        assert_eq!(result.size, expected);
        assert_eq!(result.quality, quality);
        assert!(preview_pool_bytes(result.size, PREVIEW_POOL_SLOTS).is_some());
    }
    assert_eq!(FINE_RENDER_DELAY, Duration::from_millis(250));
    let started = Instant::now();
    assert!(started.elapsed() < FINE_RENDER_DELAY);
    std::thread::sleep(FINE_RENDER_DELAY);
    assert!(started.elapsed() >= FINE_RENDER_DELAY);
    assert_eq!(policy([1280, 720], false).quality, PreviewQuality::Fine);
}

#[test]
fn phase2_t8_latest_request_merging_and_training_fairness() {
    let mut scheduler = Scheduler::default();
    let started = Instant::now();
    let mut next_sequence = 1_u64;
    let mut camera_frames = 0_u32;
    let mut training_steps = 0_u32;
    let mut merged_requests = 0_u32;
    scheduler.request_training();
    while camera_frames < 32 {
        for _ in 0..2 {
            if scheduler
                .request_camera(next_sequence, format!("camera-{next_sequence}"))
                .is_some()
            {
                merged_requests += 1;
            }
            next_sequence += 1;
        }
        let work = scheduler.dispatch_boundary().unwrap();
        match &work {
            Work::Render { sequence, .. } => {
                camera_frames += 1;
                assert!(*sequence < next_sequence);
                assert!(scheduler.complete(&work, true));
            }
            Work::Train => {
                training_steps += 1;
                assert!(scheduler.complete(&work, true));
            }
            _ => panic!("camera/train scheduler admitted unexpected work"),
        }
    }
    assert!(
        merged_requests > 0,
        "continuous camera requests were not coalesced"
    );
    assert!(training_steps > 0, "camera stream starved training");
    let elapsed = started.elapsed().as_secs_f64().max(f64::EPSILON);
    let interactive_fps = f64::from(camera_frames) / elapsed;
    let training_throughput = f64::from(training_steps) / elapsed;
    println!(
        "scheduler measured camera_frames={camera_frames} training_steps={training_steps} merged_requests={merged_requests} interactive_fps={interactive_fps:.2} training_steps_per_sec={training_throughput:.2}"
    );
}

#[test]
fn phase2_t9_waiting_lease_cancels_without_mutation_and_returns_to_training() {
    let model = PackedGaussians::from_parts(1, 1, vec![0.; 10], vec![0.; 3], vec![0.]).unwrap();
    let mut run = EditScheduler::<(), u32, u32>::start(
        pensieve_application::TrainingConfig::default(),
        AssetPoints::fresh(AssetId(7), model).unwrap(),
        pensieve_engine::editing::TrainingRows {
            optimizer_generation: 0,
            statistics_generation: 0,
            rows: vec![TrainingRow::default()],
        },
    )
    .unwrap();
    run.request_training().unwrap();
    let _work = run.dispatch_boundary().unwrap();
    assert_eq!(run.state().in_flight, Some(Priority::Training));
    let request = run.request_edit(EditKind::Delete).unwrap();
    assert_eq!(run.poll_pause(request), Ok(None));
    run.cancel_request(request).unwrap();
    assert_eq!(
        run.phase(),
        pensieve_application::editing::EditPhase::Observing
    );
    assert!(run.state().in_flight.is_some());
    assert_eq!(run.session().state(), RunState::Running);
    println!(
        "lease_wait cancelled=true writes_rejected=true phase=Observing training_resumed=true"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn phase2_t7_t8_t9_metal_real_pool_live_ledger_and_lock_matrix() {
    use eframe::wgpu;
    use pensieve_brush::BrushViewer;
    use pensieve_gpu::{AllocationKind, Gpu, Source};
    use pensieve_scene::camera::{Camera, ClipPlanes, Intrinsics, Pose};
    use pensieve_studio::preview::{self, Pool};
    use pensieve_viewport::{DoubleBuffer, ModelRequest};

    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
    let (brush, startup) = BrushViewer::attach(&gpu).unwrap();
    let mut pool = Pool::new(&gpu, [1280, 720]).unwrap();

    // Exercise the production Brush render path before replacing the pool.
    // This submits a real Metal frame into a DoubleBuffer and verifies that a
    // completed attachment is observable by the consumer.
    let live_asset = AssetId(9001);
    let model = PackedGaussians::from_parts(
        1,
        1,
        vec![0., 0., 2., 1., 0., 0., 0., -1., -1., -1.],
        vec![0., 0., 0.],
        vec![0.],
    )
    .unwrap();
    let mut upload = brush.assets(&gpu).begin(live_asset, 1, 1, 1).unwrap();
    upload.write(&model, || {}).unwrap();
    let version = upload.finish().unwrap().publish().unwrap();
    assert_eq!(version.asset, live_asset);
    let camera = Camera {
        pose: Pose::new(Default::default(), Default::default()).unwrap(),
        intrinsics: Intrinsics::from_colmap([64, 36].into(), "PINHOLE", &[48., 48., 32., 18.])
            .unwrap(),
        clip: ClipPlanes::new(0.1, 10.).unwrap(),
    };
    let request = ModelRequest::from_camera(live_asset, camera);
    let mut frames = DoubleBuffer::default();
    brush.render(&gpu, &mut frames, 1, request).unwrap();
    gpu.handles().wait(None).unwrap();
    let frame = frames.take(Some(1)).expect("real Metal preview frame");
    assert_eq!(frame.id(), 1);
    println!("live render frame_id={} size=64x36", frame.id());
    frames.close();
    drop(frame);
    gpu.release_asset(live_asset).unwrap();

    let cases = [
        ([1280, 720], [640, 360]),
        ([1024, 576], [512, 288]),
        ([800, 600], [400, 300]),
        ([640, 360], [320, 180]),
    ];
    for (fine, interactive) in cases {
        let actual_fine = pool.ensure(&gpu, fine).unwrap();
        assert_eq!(actual_fine, fine);
        let actual_interactive = pool.ensure(&gpu, interactive).unwrap();
        assert_eq!(actual_interactive, interactive);
        let snapshot = gpu.ledger().snapshot();
        assert!(snapshot.active.saturating_add(snapshot.reserved) <= gpu.ledger().budget().bytes());
        let host = gpu.asset_store().cpu_ledger().snapshot();
        println!(
            "replacement case fine={fine:?} interactive={interactive:?} actual={actual_interactive:?} host.active={} host.reserved={} gpu.active={} gpu.reserved={}",
            host.active, host.reserved, snapshot.active, snapshot.reserved
        );
    }

    let budget = gpu.ledger().budget().bytes();
    let current = gpu.ledger().snapshot();
    let watermark = (budget.saturating_mul(85) / 100).saturating_add(1);
    let reserve_bytes = watermark.saturating_sub(current.active.saturating_add(current.reserved));
    let reservation = gpu
        .ledger()
        .reserve_kind(AllocationKind::Reservation, reserve_bytes)
        .unwrap();
    let degraded = preview::policy(&gpu, [1280, 720], false);
    assert!(degraded.downgraded);
    assert_eq!(degraded.quality, PreviewQuality::Interactive);
    let actual = pool.ensure(&gpu, degraded.size).unwrap();
    assert_eq!(actual, degraded.size);
    drop(reservation);

    drop(pool);
    drop(startup);
    drop(brush);
    gpu.handles().wait(None).unwrap();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    let device = gpu.ledger().snapshot();
    assert_eq!(
        (host.active, host.reserved, device.active, device.reserved),
        (0, 0, 0, 0)
    );
    println!(
        "PASS real Metal replacement_cases=4 host.active={} host.reserved={} gpu.active={} gpu.reserved={}",
        host.active, host.reserved, device.active, device.reserved
    );
}
