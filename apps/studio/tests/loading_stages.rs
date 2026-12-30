use eframe::egui;
use egui::{Event, PointerButton};
use pensieve_application::loading::{Progress, Stage};
use pensieve_core::Cancellation;
use pensieve_engine::PackedGaussians;
use pensieve_io::sog::{self, ReadProgress, SogWriteOptions};
use pensieve_scene::AssetId;
use pensieve_ui::jobs::{Action, Diagnostic, Jobs, Kind, Problem, State, Target};
use pensieve_ui::{i18n, jobs::Panel};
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

#[test]
fn floating_card_stays_compact_on_both_studio_sizes_and_uses_bilingual_loading_labels() {
    for (width, height) in [(959.0, 640.0), (1440.0, 900.0)] {
        let started = Instant::now();
        let mut jobs = Jobs::default();
        let id = jobs.enqueue(Kind::Import, started);
        jobs.update(
            id,
            Progress {
                stage: Stage::Uploading,
                bytes: 512,
                file_bytes: 1024,
                points: 24,
                converted: 24,
                uploaded: 12,
                gpu_reserved: 4096,
                ..Default::default()
            },
        );
        let mut panel = Panel::default();
        let ctx = egui::Context::default();
        let mut language = i18n::Language::En;
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, height),
                )),
                ..Default::default()
            },
            |_| {
                panel.floating(
                    &ctx,
                    &jobs,
                    started + Duration::from_millis(200),
                    &mut language,
                );
            },
        );
        output.textures_delta.clear();
        let rect = panel.floating_rect().expect("delayed card is visible");
        assert!(rect.width() <= 360.0, "{width}x{height}: {rect:?}");
        assert!(rect.height() <= 180.0, "{width}x{height}: {rect:?}");
        assert!(
            rect.left() >= 0.0 && rect.right() <= width,
            "{width}x{height}: {rect:?}"
        );
        assert!(
            rect.top() >= 0.0 && rect.bottom() <= height,
            "{width}x{height}: {rect:?}"
        );

        assert_eq!(i18n::text("loading.cancel", language), Some("Cancel"));
        assert_eq!(i18n::text("loading.uploading", language), Some("Uploading"));
    }
}

#[test]
fn floating_card_cancel_click_reaches_the_card_and_returns_the_shared_job_id() {
    let started = Instant::now();
    let mut jobs = Jobs::default();
    let id = jobs.enqueue(Kind::Import, started);
    jobs.update(
        id,
        Progress {
            stage: Stage::Uploading,
            bytes: 512,
            file_bytes: 1024,
            points: 24,
            converted: 24,
            uploaded: 12,
            gpu_reserved: 4096,
            ..Default::default()
        },
    );
    let mut panel = Panel::default();
    let ctx = egui::Context::default();
    let mut language = i18n::Language::En;
    let draw =
        |panel: &mut Panel, language: &mut i18n::Language, now: Instant, events: Vec<Event>| {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(959.0, 640.0),
                    )),
                    events,
                    ..Default::default()
                },
                |_| {
                    panel.floating(&ctx, &jobs, now, language);
                },
            );
            output.textures_delta.clear();
        };
    draw(
        &mut panel,
        &mut language,
        started + Duration::from_millis(200),
        Vec::new(),
    );
    draw(
        &mut panel,
        &mut language,
        started + Duration::from_millis(201),
        Vec::new(),
    );
    let cancel_rect = panel
        .floating_cancel_rect()
        .expect("floating card exposes a cancel button");
    let pos = cancel_rect.center();
    draw(
        &mut panel,
        &mut language,
        started + Duration::from_millis(202),
        vec![
            Event::PointerMoved(pos),
            Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ],
    );
    let mut action = None;
    let mut output = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(959.0, 640.0),
            )),
            events: vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        },
        |_| {
            action = panel.floating(
                &ctx,
                &jobs,
                started + Duration::from_millis(203),
                &mut language,
            );
        },
    );
    output.textures_delta.clear();
    assert!(matches!(action, Some(Action::Cancel(clicked)) if clicked == id));
}
