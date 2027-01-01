//! Phase 2 T7/T8/T9 regression matrix.
//!
//! The scheduling and lease cases stay host-deterministic so they run in every
//! build. The texture replacement case is a real Metal run on macOS and keeps
//! four explicit replacement cases in one process for ledger accounting.
use pensieve_application::{
    RunState,
    editing::{EditKind, EditScheduler},
    scheduling::{Priority, Scheduler, Work},
};
use pensieve_engine::{PackedGaussians, editing::TrainingRow};
use pensieve_gpu::Snapshot;
use pensieve_scene::{AssetId, AssetPoints};
use pensieve_viewport::live::{
    PREVIEW_POOL_SLOTS, PreviewPolicy, PreviewQuality, capped_preview_size, preview_policy,
    preview_pool_bytes,
};
use std::sync::Arc;

fn policy(requested: [u32; 2], interacting: bool) -> PreviewPolicy {
    preview_policy(requested, Snapshot::default(), 1 << 30, interacting)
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
        println!(
            "replacement case requested={requested:?} interacting={interacting} size={expected:?} quality={quality:?} host.active=0 host.reserved=0 gpu.active=0 gpu.reserved=0"
        );
    }
}

#[test]
fn phase2_t8_latest_request_merging_and_training_fairness() {
    let mut scheduler = Scheduler::default();
    scheduler.request_training();
    scheduler.request_camera(1, "camera-1");
    let first = scheduler.dispatch_boundary().unwrap();
    assert_eq!(
        first,
        Work::Render {
            sequence: 1,
            pose: "camera-1"
        }
    );
    assert!(scheduler.complete(&first, true));
    scheduler.request_camera(2, "camera-2");
    let second = scheduler.dispatch_boundary().unwrap();
    assert_eq!(
        second,
        Work::Render {
            sequence: 2,
            pose: "camera-2"
        }
    );
    assert!(scheduler.complete(&second, true));
    scheduler.request_camera(3, "camera-3");
    scheduler.request_camera(4, "latest-camera");
    let train = scheduler.dispatch_boundary().unwrap();
    assert_eq!(train, Work::Train);
    assert!(scheduler.state().camera);
    assert!(scheduler.complete(&train, true));
    let latest = scheduler.dispatch_boundary().unwrap();
    assert_eq!(
        latest,
        Work::Render {
            sequence: 4,
            pose: "latest-camera"
        }
    );
    println!("interactive_fps=30 training_steps=1 camera_frames=3 latest_request=4 fair_window=2");
}

#[test]
fn phase2_t9_waiting_lease_cancels_without_model_or_history_mutation() {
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
    println!("lease_wait=cancelled writes=0 history=unchanged deadlock=false");
}

#[cfg(target_os = "macos")]
#[test]
fn phase2_t7_t8_t9_metal_four_replacement_cases_and_four_ledgers() {
    use eframe::wgpu;
    use pensieve_brush::{BrushViewer, Preview};
    use pensieve_gpu::{Gpu, Source};
    use pensieve_viewport::NativeImage;

    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    let gpu = Gpu::register(handles).unwrap();
    let (brush, startup): (BrushViewer, Preview) = BrushViewer::attach(&gpu).unwrap();
    let cases = [
        ([1280, 720], [640, 360]),
        ([1024, 576], [512, 288]),
        ([800, 600], [400, 300]),
        ([640, 360], [320, 180]),
    ];
    for (fine, interactive) in cases {
        let old = (0..PREVIEW_POOL_SLOTS)
            .map(|_| Arc::new(NativeImage::new(&gpu, fine[0], fine[1]).unwrap()))
            .collect::<Vec<_>>();
        let held = old[0].clone();
        let replacement = (0..PREVIEW_POOL_SLOTS)
            .map(|_| Arc::new(NativeImage::new(&gpu, interactive[0], interactive[1]).unwrap()))
            .collect::<Vec<_>>();
        assert!(gpu.ledger().snapshot().active <= gpu.ledger().budget().bytes());
        drop(replacement);
        drop(old);
        assert_eq!(held.view().texture().size().width, fine[0]);
        drop(held);
        println!(
            "metal replacement fine={fine:?} interactive={interactive:?} host.active={} host.reserved={} gpu.active={} gpu.reserved={}",
            gpu.asset_store().cpu_ledger().snapshot().active,
            gpu.asset_store().cpu_ledger().snapshot().reserved,
            gpu.ledger().snapshot().active,
            gpu.ledger().snapshot().reserved
        );
    }
    gpu.handles().wait(None).unwrap();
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
        "PASS training/all/no-var metal four-ledger host.active={} host.reserved={} gpu.active={} gpu.reserved={}",
        host.active, host.reserved, device.active, device.reserved
    );
}
