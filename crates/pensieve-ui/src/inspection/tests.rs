use super::*;
use egui::{Context, Event, FullOutput, PointerButton, RawInput, Shape};
use std::path::PathBuf;

#[derive(Default)]
struct Replay {
    context: Context,
    panel: ReconstructionPanel,
    closed: bool,
}

impl Replay {
    fn frame(&mut self, events: Vec<Event>) -> FullOutput {
        let mut output = self.context.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(960., 1050.))),
                events,
                ..Default::default()
            },
            |ui| self.closed = !self.panel.show(ui),
        );
        output.textures_delta.clear();
        output
    }

    fn click(&mut self, label: &str) {
        self.frame(vec![]);
        let output = self.frame(vec![]);
        let pos = output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Text(t) if t.galley.text() == label => {
                    Some(t.visual_bounding_rect().intersect(s.clip_rect).center())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing {label} · {}", self.panel.message));
        let button = |pressed| Event::PointerButton {
            pos,
            pressed,
            button: PointerButton::Primary,
            modifiers: Default::default(),
        };
        self.frame(vec![Event::PointerMoved(pos), button(true), button(false)]);
        println!(
            "clicked {label} · active={:?} · {}",
            self.panel
                .wizard
                .current()
                .map(|s| (s.revision().generation(), s.confirmed())),
            self.panel.message
        );
    }
}

#[test]
#[ignore = "run after the application capture via tools/recheck_handoff.py"]
fn click_replay() {
    let out = PathBuf::from(std::env::var_os("PENSIEVE_REPLAY_126").unwrap());
    let mut replay = Replay::default();
    replay.panel.path = out.join("frontend").display().to_string();
    replay.click("Inspect");
    replay.click("Confirm this review");
    assert!(replay.panel.wizard.current().unwrap().confirmed());
    replay.click("Back to source");
    assert!(replay.panel.wizard.current().is_none());
    replay.click("Inspect");
    replay.click("Confirm this review");
    replay.click("LoopMap · blocked");
    assert!(replay.panel.wizard.current().is_none());
    replay.click("Inspect");
    assert!(replay.panel.message.contains("NoInvocationGrant"));
    replay.click("GLOMAP · blocked");
    replay.click("Inspect");
    assert!(replay.panel.message.contains("NoInvocationGrant"));
    replay.click("Frontend · reviewed v1");
    replay.click("Inspect");
    replay.click("Confirm this review");
    replay.click("Send to local receiver");
    assert!(replay.panel.message.contains("synthetic-v1 · 3 images"));
    assert!(replay.panel.wizard.current().is_none());
    replay.click("Existing · three tables");
    replay.panel.path = out.join("outlier").display().to_string();
    replay.click("Inspect");
    replay.click("! Image 33");
    let output = replay.frame(vec![]);
    assert!(
        output
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text() == "No tracked points"))
    );
    replay.click("! Image 7");
    assert_eq!(replay.panel.selected, 1);
    let output = replay.frame(vec![]);
    assert!(
        output
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, Shape::LineSegment {points,stroke}
        if stroke.color == Color32::LIGHT_RED && points[0].distance(points[1]) > 100.))
    );
    replay.click("Confirm this review");
    replay.click("Send to local receiver");
    assert!(replay.panel.message.contains("synthetic-122 · 4 images"));
    assert!(replay.panel.wizard.current().is_none());
    replay.click("Inspect");
    replay.click("Confirm this review");
    let path = replay.panel.path.clone();
    replay.click(&path);
    replay.frame(vec![Event::Text("x".into())]);
    assert!(replay.panel.wizard.current().is_none());
    replay.panel.path = path;
    replay.click("Inspect");
    replay.click("Confirm this review");
    replay.click("Cancel");
    assert!(replay.closed && replay.panel.wizard.current().is_none());
}
