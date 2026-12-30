use super::*;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn six_states_stages_delay_and_publication_race() {
    let now = Instant::now();
    let early = now + Duration::from_millis(199);
    let late = now + Duration::from_millis(200);
    let mut jobs = Jobs::default();
    let id = jobs.enqueue(Kind::Import, now);
    assert_eq!(jobs.get(id).unwrap().state(), &State::Queued);
    assert!(!jobs.finish(id, State::Running, now));
    for stage in [
        Stage::Reading,
        Stage::Converting,
        Stage::Uploading,
        Stage::Indexing,
        Stage::Finalizing,
    ] {
        let p = Progress {
            stage,
            bytes: 101,
            file_bytes: 404,
            converted: 12,
            uploaded: 6,
            points: 24,
            ..Default::default()
        };
        jobs.update(id, p.clone());
        let job = jobs.get(id).unwrap();
        assert_eq!(job.progress(), Some(&p));
        assert_eq!(job.state(), &State::Running);
        assert!(!job.visible(early));
        assert!(job.visible(late));
    }
    assert!(!jobs.cancel(id, || panic!("commit is sealed")));
    let asset = pensieve_scene::AssetId(42);
    assert!(jobs.finish(id, State::Succeeded(Target::Asset(asset)), late));
    assert!(!jobs.finish(id, State::Cancelled, late));
    assert!(!jobs.cancel(id, || panic!("already published")));
    assert_eq!(
        jobs.get(id).unwrap().state(),
        &State::Succeeded(Target::Asset(asset))
    );
    let failed = jobs.enqueue(Kind::Import, now);
    assert!(jobs.finish(
        failed,
        State::Failed(Diagnostic::new(
            Problem::Sog,
            serde_json::json!({"reason":"short"})
        )),
        early
    ));
    assert!(
        !jobs
            .get(failed)
            .unwrap()
            .visible(late + Duration::from_secs(10))
    );
    assert!(!jobs.cancel(failed, || panic!("already failed")));
    let cancelled = jobs.enqueue(Kind::Import, now);
    assert!(jobs.cancel(cancelled, || true));
    assert_eq!(jobs.get(cancelled).unwrap().state(), &State::Cancelling);
    assert!(jobs.finish(cancelled, State::Cancelled, late));
    assert_eq!(jobs.get(cancelled).unwrap().state(), &State::Cancelled);
    assert_eq!(jobs.counts(), (0, 1));
    println!(
        "Queued Running Cancelling Cancelled Succeeded Failed; 5 stages; 199ms hidden forever, 200ms visible; commit sealed"
    );
}

#[test]
fn negative_duplicate_cancel_and_stale_notifications() {
    let now = Instant::now();
    let mut jobs = Jobs::default();
    let id = jobs.enqueue(Kind::Import, now);
    jobs.update(id, Progress::default());
    let jobs = Mutex::new(jobs);
    let calls = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..16 {
            s.spawn(|| {
                jobs.lock().unwrap().cancel(id, || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    true
                });
            });
        }
    });
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let mut jobs = jobs.into_inner().unwrap();
    jobs.update(id, Progress::default());
    assert_eq!(jobs.get(id).unwrap().state(), &State::Cancelling);
    assert!(!jobs.cancel(id, || panic!("second cancel")));
    assert!(jobs.finish(id, State::Cancelled, now));
    jobs.update(id, Progress::default());
    assert!(!jobs.cancel(id, || panic!("terminal cancel")));
    assert!(!jobs.finish(id, State::Succeeded(Target::File("stale".into())), now));
    assert_eq!(jobs.get(id).unwrap().state(), &State::Cancelled);
    let rejected = jobs.enqueue(Kind::Import, now);
    jobs.update(rejected, Progress::default());
    assert!(!jobs.cancel(rejected, || false));
    assert!(!jobs.cancel(rejected, || panic!("retry after losing race")));
    assert_eq!(jobs.get(rejected).unwrap().state(), &State::Running);
    let external = jobs.enqueue(Kind::Import, now);
    jobs.update(
        external,
        Progress {
            cancelling: true,
            ..Default::default()
        },
    );
    assert!(!jobs.cancel(external, || panic!("already cancelling")));
    println!(
        "16 concurrent requests, producer calls=1; rejected, external and stale requests suppressed"
    );
}

#[test]
fn ring_latest_lines_in_order_and_filters() {
    let mut log = Log::default();
    for n in 1..=2001 {
        log.push(Level::Info, &format!("row {n}"));
    }
    let lines: Vec<_> = log.filter(None, "").collect();
    assert_eq!(lines.len(), 2000);
    for (i, (level, text)) in lines.iter().enumerate() {
        assert_eq!(*level, Level::Info);
        assert_eq!(*text, format!("row {}", i + 2));
    }
    let batch: String = (1..=12345).map(|n| format!("batch {n}\r\n")).collect();
    log.push(Level::Warning, &batch);
    let lines: Vec<_> = log.filter(None, "").collect();
    assert_eq!(lines.len(), 2000);
    for (i, (level, text)) in lines.iter().enumerate() {
        assert_eq!(*level, Level::Warning);
        assert_eq!(*text, format!("batch {}", i + 10346));
    }
    log.push(Level::Error, "batch 12345\nother");
    assert_eq!(log.filter(None, "BATCH 12345").count(), 2);
    assert_eq!(
        log.filter(Some(Level::Error), "BATCH").collect::<Vec<_>>(),
        [(Level::Error, "batch 12345")]
    );
    assert_eq!(log.filter(Some(Level::Info), "").count(), 0);
    assert_eq!(log.filter(Some(Level::Warning), "").count(), 1998);
    println!(
        "2001 -> 2000 rows 2..2001; 12345 -> 2000 rows 10346..12345; all strings checked, level AND case-insensitive keyword"
    );
}
