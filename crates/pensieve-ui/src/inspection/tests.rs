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
    replay.click("LoopMap run · blocked");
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
    replay.click("LoopMap · synthetic");
    replay.panel.path = out.join("loopmap").display().to_string();
    replay.click("Inspect");
    replay.click("Image 2");
    let output = replay.frame(vec![]);
    let data = replay.panel.wizard.current().unwrap();
    assert_eq!(data.revision().source(), Source::LoopMapFixture);
    assert_eq!(data.views().len(), 3);
    assert!(
        data.views()
            .iter()
            .all(|v| !v.warning() && v.tracks.len() == 4)
    );
    assert!(
        output
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, Shape::Text(t)
        if t.galley.text().contains("camera 2 · PINHOLE")))
    );
    for color in [Color32::WHITE, Color32::LIGHT_GREEN] {
        let count = output.shapes.iter().filter(|s| matches!(&s.shape,
            Shape::Circle(c) if c.radius == 3. && c.fill == color && s.clip_rect.contains(c.center)
        )).count();
        assert_eq!(count, 4);
    }
    replay.click("Confirm this review");
    replay.click("Back to source");
    assert!(replay.panel.wizard.current().is_none());
    replay.click("Inspect");
    assert!(!replay.panel.wizard.current().unwrap().confirmed());
    replay.click("Confirm this review");
    replay.click("Send to local receiver");
    assert!(
        replay
            .panel
            .message
            .contains("synthetic-125/loopmap-infer-1.0.0/steps-8 · 3 images")
    );
    assert!(replay.panel.wizard.current().is_none());
    replay.click("Inspect");
    replay.click("Confirm this review");
    replay.click("Existing · three tables");
    assert!(replay.panel.wizard.current().is_none());
    replay.panel.path = out.join("outlier").display().to_string();
    replay.click("Inspect");
    assert!(!replay.panel.wizard.current().unwrap().confirmed());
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
    check_drawing(&output);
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

// Independent #122 off-axis fixture coordinates. Read the actual paint list,
// never the panel's internal overlays or its projection helpers.
fn check_drawing(output: &FullOutput) {
    let shapes = &output.shapes;
    let map = shapes
        .iter()
        .find_map(|s| match &s.shape {
            Shape::Rect(r) if r.fill == Color32::from_gray(22) && r.rect.height() == 130. => {
                assert!(s.clip_rect.contains_rect(r.rect));
                Some(r.rect)
            }
            _ => None,
        })
        .expect("world overview");
    // X spans [-3, 0.625], Z spans [-0.25, 5]. Height limits the scale.
    let world = |x: f32, z: f32| map.center() + vec2(x + 1.1875, 2.375 - z) * (80. / 5.25);
    let near = |a: Pos2, b: Pos2| a.distance(b) < 0.01;
    let mut labels = vec![];
    let mut leaders = vec![];
    let mut white = vec![];
    let mut cameras = vec![];
    let mut ring = vec![];
    let mut arrows = vec![];
    let mut red = vec![];
    for s in shapes {
        match &s.shape {
            Shape::Text(t) if map.contains(t.visual_bounding_rect().center()) => {
                let r = t.visual_bounding_rect();
                assert!(map.contains_rect(r) && s.clip_rect.contains_rect(r));
                assert!(labels.iter().all(|(_, b): &(u64, Rect)| !b.intersects(r)));
                labels.push((t.galley.text().parse::<u64>().unwrap(), r));
            }
            Shape::LineSegment { points, stroke }
                if map.contains(points[0]) && stroke.width == 1. =>
            {
                leaders.push((*points, stroke.color));
            }
            Shape::Circle(c) if map.contains(c.center) && s.clip_rect.contains(c.center) => {
                if c.stroke.color == Color32::YELLOW && c.radius == 6. {
                    ring.push(c.center);
                } else if c.radius == 3. && c.fill == Color32::WHITE {
                    white.push(c.center);
                } else if c.radius == 3. {
                    cameras.push((c.center, c.fill));
                }
            }
            Shape::LineSegment { points, stroke }
                if map.contains(points[0]) && stroke.width == 1.5 =>
            {
                assert!(points.iter().all(|p| s.clip_rect.contains(*p)));
                arrows.push((*points, stroke.color));
            }
            Shape::LineSegment { points, stroke }
                if stroke.color == Color32::LIGHT_RED && stroke.width == 2. =>
            {
                assert!(points.iter().all(|p| s.clip_rect.contains(*p)));
                red.push(*points);
            }
            _ => {}
        }
    }
    assert_eq!(white.len(), 2, "white sparse points");
    for expected in [world(0., 5.), world(0.625, 5.)] {
        assert!(
            white.iter().any(|&p| near(p, expected)),
            "sparse point {expected:?}"
        );
    }
    assert_eq!(ring.len(), 1);
    assert!(near(ring[0], world(0., -0.25)), "image 7 selection");
    assert_eq!(labels.len(), 4);
    assert_eq!(leaders.len(), 4);
    assert_eq!(cameras.len(), 4);
    assert_eq!(arrows.len(), 12);
    let blue = Color32::LIGHT_BLUE;
    let alert = Color32::LIGHT_RED;
    for (i, (origin, direction, color)) in [
        (world(0., 0.), vec2(0., -18.), blue),
        (world(0., -0.25), vec2(0., -18.), alert),
        (world(-1., 0.), vec2(0., -18.), blue),
        (world(-3., 2.), vec2(18., 0.), alert),
    ]
    .into_iter()
    .enumerate()
    {
        let id = [42, 7, 99, 33][i];
        let (_, label) = labels.iter().find(|(n, _)| *n == id).unwrap();
        assert!(leaders.iter().any(|([from, to], tint)| near(*from, origin)
            && *tint == color
            && label.distance_to_pos(*to) < 5.));
        let ([a, b], stroke) = arrows[3 * i];
        assert_eq!((cameras[i].1, stroke), (color, color));
        assert!(near(cameras[i].0, origin) && near(a, origin) && near(b, origin + direction));
    }
    // Measured and distorted pixels in the original 12 x 8 raster.
    let photo = shapes
        .iter()
        .find_map(|s| match &s.shape {
            Shape::Rect(r) if r.brush.is_some() && r.rect.size() == vec2(450., 300.) => {
                Some(r.rect)
            }
            _ => None,
        })
        .expect("image 7 raster");
    assert_eq!(red.len(), 1);
    let pixel = |x, y| photo.min + vec2(x, y) * 37.5;
    assert!(near(red[0][0], pixel(1., 2.)));
    assert!(near(red[0][1], pixel(4.797_461_5, 5.098_353_4)));
    println!(
        "paint sparse={white:?} cameras={cameras:?} arrows={arrows:?} ring={ring:?} residual={red:?}"
    );
}

#[test]
fn dense_camera_labels_stay_in_bounds_without_reversed_clamp() {
    let rect = Rect::from_min_size(Pos2::ZERO, vec2(220., 130.));
    let centers = (0..600).map(|index| index as f32).collect::<Vec<_>>();
    let positions = label_positions(rect, &centers);
    assert_eq!(positions.len(), centers.len());
    assert!(positions.iter().all(|position| {
        position.is_finite() && *position >= rect.top() + 12. && *position <= rect.bottom() - 12.
    }));
}
