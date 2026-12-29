use pensieve_application::save_generation::SaveMonitor;
use std::{sync::mpsc, thread};

#[test]
fn coalesces_progress_and_scopes_cancellation_to_one_generation() {
    let (monitor, mut report) = SaveMonitor::channel();
    let (ready, wait) = mpsc::sync_channel(0);
    let (resume, gate) = mpsc::sync_channel(0);
    let worker = thread::spawn(move || {
        for i in 1..=1000 {
            assert!(report(i));
        }
        ready.send(()).unwrap();
        gate.recv().unwrap();
        report(1001)
    });
    wait.recv().unwrap();
    assert_eq!(monitor.take_progress(), Some(1000));
    assert_eq!(monitor.take_progress(), None);
    monitor.cancel();
    resume.send(()).unwrap();
    assert!(!worker.join().unwrap());
    let (next, mut report) = SaveMonitor::channel();
    assert!(report(1));
    assert_eq!(next.take_progress(), Some(1));
}
