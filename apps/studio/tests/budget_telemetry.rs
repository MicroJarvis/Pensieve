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
        parameters_bytes: 0,
        training_bytes: 0,
        editing_bytes: 0,
        rendering_bytes: 0,
        other_bytes: active_bytes.saturating_add(reserved_bytes),
        platform_delta_bytes: Some(0),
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
    frame_at(
        ctx,
        state,
        time,
        events,
        Vec2::new(640., 480.),
        telemetry(available(1, 2, 4 * GIB)),
    );
}

fn frame_at(
    ctx: &egui::Context,
    state: &mut CapsuleState,
    time: f64,
    events: Vec<Event>,
    size: Vec2,
    readout: TelemetryReadout,
) -> egui::FullOutput {
    let mut output = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
            time: Some(time),
            events,
            ..Default::default()
        },
        |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                state.show(ui, readout, false);
            });
        },
    );
    output.textures_delta.clear();
    output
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

#[test]
fn closed_popup_does_not_consume_escape() {
    let mut state = CapsuleState::default();
    let mut events = vec![Event::Key {
        key: Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }];
    state.consume_dismissals(&mut events);
    assert!(!state.open);
    assert_eq!(events.len(), 1);
}

#[test]
fn popup_internal_pointer_is_forwarded_and_capsule_toggle_is_queued() {
    let mut state = CapsuleState::default();
    state.open = true;
    state.capsule_rect = Some(Rect::from_min_size(
        Pos2::new(20., 20.),
        Vec2::new(168., 28.),
    ));
    state.popup_rect = Some(Rect::from_min_size(
        Pos2::new(12., 56.),
        Vec2::new(300., 180.),
    ));
    let popup_pos = Pos2::new(100., 100.);
    let mut popup_events = vec![
        Event::PointerMoved(popup_pos),
        Event::PointerButton {
            pos: popup_pos,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        },
        Event::PointerButton {
            pos: popup_pos,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        },
    ];
    state.consume_dismissals(&mut popup_events);
    assert!(state.open);
    assert_eq!(popup_events.len(), 3);

    let capsule_pos = Pos2::new(80., 30.);
    let mut capsule_events = vec![
        Event::PointerButton {
            pos: capsule_pos,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        },
        Event::PointerButton {
            pos: capsule_pos,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        },
    ];
    state.consume_dismissals(&mut capsule_events);
    assert!(capsule_events.is_empty());
    assert!(state.open);

    let mut cancelled_capsule_events = vec![
        Event::PointerButton {
            pos: capsule_pos,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        },
        Event::PointerButton {
            pos: Pos2::new(400., 300.),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        },
    ];
    state.consume_dismissals(&mut cancelled_capsule_events);
    assert!(cancelled_capsule_events.is_empty());
    assert!(state.open);

    let ctx = egui::Context::default();
    frame_at(
        &ctx,
        &mut state,
        0.,
        vec![],
        Vec2::new(640., 480.),
        telemetry(available(1, 2, 4 * GIB)),
    );
    assert!(!state.open);
}

#[test]
fn popup_outer_width_stays_within_spec_at_all_breakpoints() {
    for size in [
        Vec2::new(1440., 900.),
        Vec2::new(960., 640.),
        Vec2::new(959., 640.),
        Vec2::new(800., 600.),
    ] {
        let ctx = egui::Context::default();
        let mut state = CapsuleState::default();
        frame_at(
            &ctx,
            &mut state,
            0.,
            vec![],
            size,
            telemetry(available(1, 2, 4 * GIB)),
        );
        let center = state.capsule_rect.unwrap().center();
        frame_at(
            &ctx,
            &mut state,
            0.01,
            vec![Event::PointerButton {
                pos: center,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            }],
            size,
            telemetry(available(1, 2, 4 * GIB)),
        );
        frame_at(
            &ctx,
            &mut state,
            0.02,
            vec![Event::PointerButton {
                pos: center,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
            size,
            telemetry(available(1, 2, 4 * GIB)),
        );
        let width = state.popup_rect.unwrap().width();
        assert!(
            (280.0..=300.0).contains(&width),
            "size={size:?} width={width}"
        );
    }
}

fn output_text(output: &egui::FullOutput) -> String {
    output
        .shapes
        .iter()
        .filter_map(|shape| match &shape.shape {
            egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn unavailable_tooltip_never_fabricates_zero_byte_readings() {
    for channel in [
        ChannelReading::Unavailable { budget_bytes: 0 },
        ChannelReading::Unavailable {
            budget_bytes: 4 * GIB,
        },
        available(1, 2, 0),
    ] {
        let ctx = egui::Context::default();
        let mut state = CapsuleState::default();
        frame_at(
            &ctx,
            &mut state,
            0.,
            vec![],
            Vec2::new(640., 480.),
            telemetry(channel),
        );
        let center = state.capsule_rect.unwrap().center();
        let output = frame_at(
            &ctx,
            &mut state,
            1.,
            vec![Event::PointerMoved(center)],
            Vec2::new(640., 480.),
            telemetry(channel),
        );
        let text = output_text(&output);
        assert!(!text.contains("active=0 B"), "{text}");
        assert!(!text.contains("reserved=0 B"), "{text}");
        assert!(
            text.contains("Unavailable") || text.contains("--"),
            "{text}"
        );
    }
}
