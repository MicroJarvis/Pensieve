use pensieve_application::loading::{Progress, Stage};
use pensieve_core::Cancellation;
use pensieve_engine::PackedGaussians;
use pensieve_io::sog::{self, ReadProgress, SogWriteOptions};
use pensieve_scene::AssetId;
use pensieve_ui::jobs::{Diagnostic, Jobs, Kind, Problem, State, Target};
use std::time::{Duration, Instant};

#[test]
fn four_stages_keep_point_and_byte_counters_and_card_delay() {
    let started = Instant::now();
    let mut jobs = Jobs::default();
    let id = jobs.enqueue(Kind::Import, started);
    for (stage, bytes, converted, uploaded, indexed) in [
        (Stage::Reading, 10, 0, 0, 0),
        (Stage::Converting, 100, 12, 0, 0),
        (Stage::Uploading, 100, 24, 12, 0),
        (Stage::Indexing, 100, 24, 24, 24),
    ] {
        jobs.update(
            id,
            Progress {
                stage,
                bytes,
                file_bytes: 100,
                points: 24,
                converted,
                uploaded,
                indexed,
                gpu_reserved: 4096,
                ..Default::default()
            },
        );
        let snapshot = jobs.get(id).unwrap().progress().unwrap();
        assert_eq!(snapshot.stage, stage);
        assert_eq!((snapshot.bytes, snapshot.file_bytes), (bytes, 100));
        assert_eq!(
            (snapshot.converted, snapshot.uploaded),
            (converted, uploaded)
        );
    }
    assert!(
        !jobs
            .get(id)
            .unwrap()
            .visible(started + Duration::from_millis(199))
    );
    assert!(
        jobs.get(id)
            .unwrap()
            .visible(started + Duration::from_millis(200))
    );
    assert!(jobs.cancel(id, || true));
    assert!(!jobs.cancel(id, || panic!("duplicate cancellation")));
    jobs.update(
        id,
        Progress {
            stage: Stage::Finalizing,
            cancelling: true,
            ..Default::default()
        },
    );
    assert!(jobs.finish(id, State::Cancelled, started + Duration::from_millis(201)));
    assert!(!jobs.finish(
        id,
        State::Succeeded(Target::Asset(AssetId(9))),
        started + Duration::from_millis(202)
    ));
}

#[test]
fn valid_sog_reports_reading_and_converting_before_upload_contract() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("valid.sog");
    let model = PackedGaussians::from_parts(
        3,
        1,
        vec![
            0., 1., 2., 1., 0., 0., 0., -1., -2., -3., 1., 2., 3., 1., 0., 0., 0., -1., -2., -3.,
            2., 3., 4., 1., 0., 0., 0., -1., -2., -3.,
        ],
        vec![0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.1, 0.2, 0.3],
        vec![-0.5, -0.5, -0.5],
    )
    .unwrap();
    sog::write(
        &path,
        &model,
        SogWriteOptions::default(),
        &Cancellation::default(),
    )
    .unwrap();
    let mut events = Vec::new();
    let loaded = sog::read_with(
        &path,
        || Ok(()),
        |event| {
            events.push(event);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(loaded.count, 3);
    assert!(events.iter().any(|event| matches!(event, ReadProgress::Reading { bytes, total } if *bytes > 0 && *bytes <= *total)));
    assert!(events.iter().any(|event| matches!(event, ReadProgress::Converting { points, total } if *points == *total && *total == 3)));
}

#[test]
fn failed_import_diagnostic_is_human_readable_and_debug_free() {
    let mut jobs = Jobs::default();
    let id = jobs.enqueue(Kind::Import, Instant::now());
    let diagnostic = Diagnostic::new(
        Problem::Sog,
        serde_json::json!({"source":"SOG","reason":"truncated package"}),
    );
    assert!(jobs.finish(id, State::Failed(diagnostic), Instant::now()));
    let details = match jobs.get(id).unwrap().state() {
        State::Failed(error) => error.details(),
        state => panic!("unexpected state {state:?}"),
    };
    assert!(details.contains("truncated package"));
    for leaked in ["LoaderError", "Some(", "0x7ff", "{reason:"] {
        assert!(!details.contains(leaked));
    }
}
