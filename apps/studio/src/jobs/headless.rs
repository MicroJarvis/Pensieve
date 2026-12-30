use super::*;
use egui::{Event, Key, Modifiers, Pos2, RawInput, Rect};
use pensieve_studio::input::Dispatcher;
use pensieve_ui::chrome;

fn pointer(pos: Pos2, pressed: bool) -> Vec<Event> {
    vec![
        Event::PointerMoved(pos),
        Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        },
    ]
}

fn label(out: &egui::FullOutput, name: &str) -> Pos2 {
    out.shapes
        .iter()
        .find_map(|s| match &s.shape {
            egui::Shape::Text(t) if t.galley.text() == name => {
                Some(t.visual_bounding_rect().center())
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing label {name}"))
}

fn input(events: Vec<Event>) -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(960., 640.))),
        events,
        ..Default::default()
    }
}

pub(super) fn drawer() {
    let ctx = egui::Context::default();
    let mut shell = super::super::Shell::default();
    let old = Instant::now() - std::time::Duration::from_secs(1);
    let one = shell.jobs.queue.enqueue(Kind::Import, old);
    let two = shell.jobs.queue.enqueue(Kind::Import, old);
    shell
        .jobs
        .queue
        .update(one, pensieve_application::loading::Progress::default());
    let draw = |shell: &mut super::super::Shell, events| {
        let mut out = ctx.run_ui(input(events), |ui| {
            let screen = ui.available_rect_before_wrap();
            chrome::bar(ui, false, |ui| {
                shell.jobs.badge(ui, &mut shell.chrome, true)
            });
            let tray = &mut shell.chrome.layout.tray;
            if tray.open && tray.tab == Drawer::Tasks {
                chrome::drawer(ui, screen, &mut tray.height, 1., |ui| {
                    shell
                        .jobs
                        .panel
                        .show(ui, &mut shell.jobs.queue, Instant::now());
                });
            }
        });
        out.textures_delta.clear();
        out
    };
    let pos = label(&draw(&mut shell, vec![]), "2 active");
    assert!(pos.y > 612.);
    draw(&mut shell, pointer(pos, true));
    draw(&mut shell, pointer(pos, false));
    assert!(shell.chrome.layout.tray.open);
    assert_eq!(shell.chrome.layout.tray.tab, Drawer::Tasks);
    let out = draw(&mut shell, vec![]);
    label(&out, "Running");
    label(&out, "Queued");
    shell.jobs.queue.finish(
        two,
        State::Failed(diagnose(&LoadError::Read("unavailable".into()), None)),
        Instant::now(),
    );
    let out = draw(&mut shell, vec![]);
    label(&out, "1 active");
    let failed = label(&out, "1 failed");
    draw(&mut shell, pointer(failed, true));
    draw(&mut shell, pointer(failed, false));
    label(&draw(&mut shell, vec![]), "Copy filtered log");
    println!(
        "DRAW-01 960x640 bottom y={} two active -> Tasks drawer -> active + failed -> log",
        pos.y
    );
}

pub(super) fn dialog() {
    for key in [Key::Escape, Key::Enter] {
        let ctx = egui::Context::default();
        let mut dispatcher = Dispatcher::default();
        dispatcher.load_focused = true;
        dispatcher.context.selected_points = 7;
        let mut tasks = Tasks::default();
        let id = tasks.queue.enqueue(Kind::Import, Instant::now());
        let raw = "LoaderError { file: Some(0x7ffdeadbeef) }";
        tasks.fail(id, diagnose(&LoadError::Sog(raw.into()), None));
        let mut draw = |tasks: &mut Tasks, events| {
            let mut input = input(events);
            dispatcher.raw_input_hook(&ctx, &mut input);
            assert!(dispatcher.deliveries.iter().all(|d| d.action.is_none()));
            let mut out = ctx.run_ui(input, |ui| tasks.dialog(ui));
            out.textures_delta.clear();
            out
        };
        draw(&mut tasks, vec![]);
        draw(&mut tasks, vec![]);
        let out = draw(&mut tasks, vec![]);
        for shape in &out.shapes {
            if let egui::Shape::Text(t) = &shape.shape {
                for token in ["LoaderError", "Some(", "0x7ff", "{", "}"] {
                    assert!(
                        !t.galley.text().contains(token),
                        "raw diagnostic escaped into ordinary text"
                    );
                }
            }
        }
        let copy = label(&out, "Copy details");
        draw(&mut tasks, pointer(copy, true));
        let out = draw(&mut tasks, pointer(copy, false));
        let copied: Vec<_> = out
            .platform_output
            .commands
            .into_iter()
            .filter_map(|cmd| match cmd {
                egui::OutputCommand::CopyText(text) => {
                    Some(serde_json::from_str::<Value>(&text).unwrap())
                }
                _ => None,
            })
            .collect();
        assert_eq!(copied, [json!({"source":"SOG","reason":raw})]);
        assert!(tasks.covered());
        let event = |repeat| Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat,
            modifiers: Modifiers::NONE,
        };
        draw(&mut tasks, vec![event(true)]);
        assert!(tasks.covered());
        draw(&mut tasks, vec![event(false)]);
        assert!(!tasks.covered());
        assert!(dispatcher.load_focused);
        assert_eq!(dispatcher.context.selected_points, 7);
        println!(
            "DLG-08 {key:?} closed once, repeat suppressed; no cancel/selection action; CopyText={copied:?}"
        );
    }
}
