use pensieve_application::scheduling::{Scheduler, Work};
use std::ops::Range;
use std::time::Instant;

fn run_window(camera_boundaries: Range<usize>, boundaries: usize) -> (usize, usize, Vec<String>) {
    let mut scheduler = Scheduler::<usize>::default();
    let mut train = 0;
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
        match &work {
            Work::Train => train += 1,
            Work::Render { .. } => cameras += 1,
            Work::Edit { .. } | Work::Save { .. } | Work::Background { .. } | Work::Idle => {}
        }
        trace.push(format!("{boundary}:{work:?}"));
        assert!(scheduler.complete(&work, true));
    }
    (train, cameras, trace)
}

#[test]
fn priority_trace_and_quantitative_yield_comparison() {
    let measured_start = Instant::now();
    let (baseline_steps, baseline_cameras, baseline_trace) = run_window(0..0, 32);
    let (interactive_steps, interactive_cameras, interactive_trace) = run_window(8..16, 32);
    let (recovery_steps, recovery_cameras, recovery_trace) = run_window(0..16, 32);
    let measured_ns = measured_start.elapsed().as_nanos();
    assert_eq!((baseline_steps, baseline_cameras), (32, 0));
    assert_eq!((interactive_steps, interactive_cameras), (24, 8));
    assert_eq!((recovery_steps, recovery_cameras), (16, 16));
    assert_eq!(interactive_trace[8], "8:Render { sequence: 9, pose: 8 }");
    assert_eq!(interactive_trace[16], "16:Train");
    assert_eq!(recovery_trace[0], "0:Render { sequence: 1, pose: 0 }");
    assert_eq!(recovery_trace[16], "16:Train");
    println!(
        "baseline window=32 boundaries train_steps={baseline_steps} camera_dispatches={baseline_cameras}"
    );
    println!(
        "interactive window=32 boundaries camera_boundaries=8..16 train_steps={interactive_steps} camera_dispatches={interactive_cameras}"
    );
    println!(
        "recovery window=32 boundaries camera_boundaries=0..16 then released train_steps={recovery_steps} camera_dispatches={recovery_cameras} first_train_boundary=16"
    );
    println!("timed_cpu_scheduler_only windows=3 total_boundaries=96 elapsed_ns={measured_ns}");
    println!("baseline_trace={baseline_trace:?}");
    println!("interactive_trace={interactive_trace:?}");
    println!("recovery_trace={recovery_trace:?}");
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
