#![cfg(target_os = "macos")]
use eframe::{
    egui::{self, Event, Shape},
    wgpu,
};
#[path = "../../../tests/tool_mode/mod.rs"]
mod fixture;
use fixture::*;
use pensieve_editor::workspace::{Action, Script, with_session};
use pensieve_studio::editor::{Desktop, replay};
use serde_json::{Value, json};

fn draw(
    desktop: &mut Desktop,
    ctx: &egui::Context,
    events: Vec<Event>,
) -> Vec<(String, egui::Pos2)> {
    let mut output = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1350., 1450.),
            )),
            events,
            ..Default::default()
        },
        |ui| desktop.show(ui),
    );
    output.textures_delta.clear();
    assert!(
        output
            .shapes
            .iter()
            .any(|s| matches!(s.shape, Shape::Circle(_))),
        "blank point view"
    );
    output
        .shapes
        .iter()
        .filter_map(|s| match &s.shape {
            Shape::Text(t) => Some((
                t.galley.text().to_string(),
                t.visual_bounding_rect().center(),
            )),
            _ => None,
        })
        .collect()
}
fn button(pos: egui::Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        pressed,
        button: egui::PointerButton::Primary,
        modifiers: Default::default(),
    }
}
fn click(desktop: &mut Desktop, ctx: &egui::Context, label: &str) {
    let labels = draw(desktop, ctx, vec![]);
    let pos = labels
        .iter()
        .find(|(t, _)| t.starts_with(label))
        .unwrap_or_else(|| panic!("missing {label} in {labels:?}"))
        .1;
    draw(
        desktop,
        ctx,
        vec![
            Event::PointerMoved(pos),
            button(pos, true),
            button(pos, false),
        ],
    );
}
#[test]
fn tool_mode_wiring_metal() {
    let (gpu, brush) = start();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    seed(root, &gpu, &brush);
    let mut config: Value = serde_json::from_slice(SCRIPT).unwrap();
    config["commands"] = json!([]);
    let ctx = egui::Context::default();
    {
        let mut desktop = Desktop::open_sync(
            gpu.clone(),
            brush.clone(),
            root,
            &serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        assert!(
            desktop
                .submit(Action::Undo)
                .unwrap_err()
                .contains("training running")
        );
        for (button, phase) in [
            ("Pause", "Paused"),
            ("Lock snapshot", "Locked"),
            ("Return", "Observing"),
            ("Pause", "Paused"),
            ("Lock snapshot", "Locked"),
        ] {
            click(&mut desktop, &ctx, button);
            assert_eq!(desktop.state()["phase"], phase);
            println!("DESKTOP {button} {phase}");
        }
        let labels = draw(&mut desktop, &ctx, vec![]);
        assert!(
            labels
                .iter()
                .any(|(s, _)| s.starts_with("Edit locked #2 · snapshot"))
        );
        click(&mut desktop, &ctx, "Sphere");
        for invalid in ["NaN", "-inf", "1e40", "1e500", "abc", "3.25"] {
            click(&mut desktop, &ctx, "1.00");
            draw(&mut desktop, &ctx, vec![]);
            let editing = draw(&mut desktop, &ctx, vec![Event::Text(invalid.into())]);
            assert!(
                editing.iter().any(|p| p.0 == invalid),
                "text did not reach widget {invalid}"
            );
            draw(
                &mut desktop,
                &ctx,
                vec![Event::Key {
                    key: egui::Key::Enter,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Default::default(),
                }],
            );
            let labels = draw(&mut desktop, &ctx, vec![]);
            assert!(
                labels.windows(2).any(|p| p[0].0 == "Radius "
                    && p[1].0 == if invalid == "3.25" { "3.25" } else { "1.00" }),
                "{invalid}: {labels:?}"
            );
        }
        let start = draw(&mut desktop, &ctx, vec![])
            .into_iter()
            .find(|(t, _)| t == "3.25")
            .unwrap()
            .1;
        let end = start - egui::vec2(500., 0.);
        for events in [
            vec![Event::PointerMoved(start), button(start, true)],
            vec![Event::PointerMoved(start - egui::vec2(20., 0.))],
            vec![Event::PointerMoved(end)],
            vec![button(end, false)],
        ] {
            draw(&mut desktop, &ctx, events);
        }
        click(&mut desktop, &ctx, "Box");
        click(&mut desktop, &ctx, "Sphere");
        let labels = draw(&mut desktop, &ctx, vec![]);
        assert!(labels.windows(2).any(|p| {
            p[0].0 == "Radius "
                && p[1]
                    .0
                    .parse::<f32>()
                    .is_ok_and(|x| (0.0..=0.01).contains(&x))
        }));
        println!("UI radius overflow rejected, valid 3.25, drag lower bound, switch and reenter");
        click(&mut desktop, &ctx, "Apply selection");
        assert_eq!(desktop.state()["version"], 1);
        click(&mut desktop, &ctx, "All");
        click(&mut desktop, &ctx, "Add node");
        assert_eq!(desktop.state()["nodes"].as_array().unwrap().len(), 1);
        click(&mut desktop, &ctx, "Undo");
        assert_eq!(desktop.state()["nodes"], json!([]));
    }
    let script: Script = serde_json::from_value(config.clone()).unwrap();
    with_session(&gpu, &brush, root, &script, |s| {
        for a in [
            Action::Pause,
            Action::Lock,
            Action::Return,
            Action::Pause,
            Action::Lock,
        ] {
            s.execute(a, None)?;
        }
        let before = s.state()?;
        assert!(
            s.execute(Action::Stack { enabled: false }, Some(1))
                .unwrap_err()
                .to_string()
                .contains("stale")
        );
        assert_eq!(before, s.state()?);
        Ok(())
    })
    .unwrap();
    config["step"] = json!(2);
    config["commands"] = json!(["Lock",{"Add":{"id":1,"scope":{"Ids":[1]},"value":"Hide"}}, "Return", "Lock", "Undo"]);
    let done = replay(
        gpu.clone(),
        brush.clone(),
        root,
        &serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    assert_eq!(done["initial"]["completed"], true);
    assert_eq!(done["final"]["epoch"], 2);
    assert_eq!(done["status"], "ok");
    assert_eq!(done["steps"][3]["visible"], json!([2, 3, 4, 5]));
    assert_eq!(done["final"]["visible"], json!([1, 2, 3, 4, 5]));
    let full = replay(gpu.clone(), brush.clone(), root, SCRIPT).unwrap();
    println!(
        "RESULT {} {} {}",
        full["status"], full["index"], full["message"]
    );
    for (i, row) in full["steps"].as_array().unwrap().iter().enumerate() {
        println!(
            "STEP {i} selected={} visible={} version={}",
            row["selected"], row["visible"], row["version"]
        );
    }
    assert_eq!(full["status"], "ok");
    assert_eq!(full["steps"][52]["branch"]["record"]["points"], 3);
    release(gpu, brush);
}
