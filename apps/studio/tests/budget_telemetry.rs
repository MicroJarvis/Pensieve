use eframe::egui::{self, Event, Key, PointerButton, Pos2, RawInput, Rect, Vec2};
use pensieve_studio::telemetry::{
    CapsuleState, ChannelReading, LedgerReading, TelemetryReadout, TelemetrySampler, VramHealth,
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::Duration;

const GIB: u64 = 1 << 30;

fn available(active_bytes: u64, reserved_bytes: u64, budget_bytes: u64) -> ChannelReading {
    ChannelReading::Available(LedgerReading {
        active_bytes,
        reserved_bytes,
        budget_bytes,
        peak_bytes: active_bytes.saturating_add(reserved_bytes),
    })
}

fn telemetry(gpu: ChannelReading) -> TelemetryReadout {
    TelemetryReadout {
        host: available(11, 13, 2 * GIB),
        gpu,
    }
}

#[test]
fn boundary_health_and_precise_capsule_text() {
    for (used, expected) in [
        (749, VramHealth::Healthy),
        (750, VramHealth::Warning),
        (900, VramHealth::Warning),
        (901, VramHealth::Danger),
        (1_001, VramHealth::Danger),
    ] {
        assert_eq!(
            VramHealth::from_reading(available(used, 0, 1_000)),
            expected
        );
    }
    let reading = available(1_800_000_123, 2_000_000_321, 4 * GIB);
    assert_eq!(
        pensieve_ui::budget::format_capsule(reading, false),
        "VRAM 3.5 / 4.0 GB [Std]"
    );
    assert_eq!(pensieve_ui::budget::format_capsule(reading, true), "3.5/4G");
    assert_eq!(
        pensieve_ui::budget::format_capsule(
            ChannelReading::Unavailable {
                budget_bytes: 4 * GIB
            },
            false
        ),
        "VRAM -- / 4.0 GB [Std]"
    );
    assert_eq!(
        VramHealth::from_reading(ChannelReading::Unavailable {
            budget_bytes: 4 * GIB
        }),
        VramHealth::Missing
    );
}

#[test]
fn sampler_cache_is_frame_stable_and_refreshes_at_500ms() {
    let now = Arc::new(AtomicU64::new(0));
    let calls = Arc::new(AtomicU64::new(0));
    let now_for_clock = now.clone();
    let calls_for_source = calls.clone();
    let mut sampler = TelemetrySampler::with_sources(
        Arc::new(move || Duration::from_millis(now_for_clock.load(Ordering::Relaxed))),
        Arc::new(move || {
            calls_for_source.fetch_add(1, Ordering::Relaxed);
            Some(telemetry(available(7, 11, 100)))
        }),
    );
    let first = sampler.sample();
    assert_eq!(first.gpu_reading().unwrap().active_bytes, 7);
    assert_eq!(sampler.sample().gpu_reading().unwrap().reserved_bytes, 11);
    assert_eq!(sampler.sample_count(), 1);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    now.store(499, Ordering::Relaxed);
    sampler.sample();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    now.store(500, Ordering::Relaxed);
    sampler.sample();
    assert_eq!(sampler.sample_count(), 2);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

fn frame(ctx: &egui::Context, state: &mut CapsuleState, time: f64, events: Vec<Event>) {
    let mut output = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640., 480.))),
            time: Some(time),
            events,
            ..Default::default()
        },
        |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                state.show(ui, telemetry(available(1, 2, 4 * GIB)), false);
            });
        },
    );
    output.textures_delta.clear();
}

#[test]
fn egui_frames_click_open_external_click_and_escape_consume() {
    let ctx = egui::Context::default();
    let mut state = CapsuleState::default();
    frame(&ctx, &mut state, 0., vec![]);
    let capsule = state.capsule_rect.unwrap();
    let center = capsule.center();
    frame(
        &ctx,
        &mut state,
        0.01,
        vec![Event::PointerButton {
            pos: center,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    frame(
        &ctx,
        &mut state,
        0.02,
        vec![Event::PointerButton {
            pos: center,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    assert!(state.open);
    let outside = Pos2::new(610., 450.);
    let mut events = vec![Event::PointerButton {
        pos: outside,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: egui::Modifiers::NONE,
    }];
    state.consume_dismissals(&mut events);
    assert!(!state.open);
    assert!(events.is_empty());

    frame(&ctx, &mut state, 0.04, vec![]);
    let center = state.capsule_rect.unwrap().center();
    frame(
        &ctx,
        &mut state,
        0.05,
        vec![Event::PointerButton {
            pos: center,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    frame(
        &ctx,
        &mut state,
        0.06,
        vec![Event::PointerButton {
            pos: center,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    assert!(state.open);
    let mut events = vec![Event::Key {
        key: Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }];
    state.consume_dismissals(&mut events);
    assert!(!state.open);
    assert!(events.is_empty());
}
