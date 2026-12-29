//! Drive the production drop queue, scene and asset widgets on an offscreen frame.
use super::{Studio, paint};
use eframe::{
    App,
    egui::{self, Event, Shape},
};
use pensieve_core::{AssetId, SceneNodeId};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Debug)]
struct File(PathBuf);
impl egui::DroppedFile for File {
    fn path(&self) -> &Path {
        &self.0
    }
    fn bytes(&self) -> Result<Vec<u8>, String> {
        panic!("synchronous read")
    }
}

fn input() -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1200., 940.),
        )),
        ..Default::default()
    }
}

pub(super) fn exercise(studio: &mut Studio, frame: &mut eframe::Frame) {
    let ctx = egui::Context::default();
    let draw = |studio: &mut Studio, frame: &mut eframe::Frame, mut input: egui::RawInput| {
        studio.raw_input_hook(&ctx, &mut input);
        let output = ctx.run_ui(input, |ui| studio.ui(ui, frame));
        let labels = output
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                Shape::Text(t) => Some((
                    t.galley.text().to_string(),
                    t.visual_bounding_rect().center(),
                )),
                _ => None,
            })
            .collect::<Vec<_>>();
        paint(studio, frame, &ctx, output);
        labels
    };
    let click = |studio: &mut Studio, frame: &mut eframe::Frame, label: &str| {
        draw(studio, frame, input());
        let labels = draw(studio, frame, input());
        let pos = labels
            .iter()
            .find(|(s, _)| s == label)
            .unwrap_or_else(|| panic!("missing {label} in {labels:?}"))
            .1;
        let button = |pressed| Event::PointerButton {
            pos,
            pressed,
            button: egui::PointerButton::Primary,
            modifiers: Default::default(),
        };
        let mut i = input();
        i.events = vec![Event::PointerMoved(pos), button(true), button(false)];
        draw(studio, frame, i);
        eprintln!(
            "Studio assets click={label} selected={:?}",
            studio.viewer.selected()
        );
    };
    let root = tempfile::tempdir().unwrap();
    let mut drop = input();
    for (name, red) in [("left", -1f32), ("right", 1.)] {
        let dir = root.path().join(name);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("tree.ply");
        let mut header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n".to_owned();
        for field in
            "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 opacity f_dc_0 f_dc_1 f_dc_2"
                .split_whitespace()
        {
            header.push_str(&format!("property float {field}\n"));
        }
        let mut data = (header + "end_header\n").into_bytes();
        for value in [0., 0., 0., 1., 0., 0., 0., -2., -2., -2., 1., red, 0., 0.] {
            data.extend(value.to_le_bytes());
        }
        std::fs::write(&path, data).unwrap();
        drop.dropped_files.push(Arc::new(File(path)));
    }
    draw(studio, frame, drop);
    let start = Instant::now();
    while studio.viewer.versions().len() < 2 {
        assert!(start.elapsed() < Duration::from_secs(30));
        draw(studio, frame, input());
    }
    click(studio, frame, "Assets");
    click(studio, frame, "Instance #1");
    assert_eq!(studio.viewer.selected(), Some(SceneNodeId(5)));
    let old = studio.viewer.project().unwrap().clone();
    click(studio, frame, "Reimport new version");
    let labels = draw(studio, frame, input());
    assert!(
        labels
            .iter()
            .any(|(s, _)| s.contains("Enter a PLY or SOG path"))
    );
    assert!(
        labels
            .iter()
            .any(|(s, _)| s == "2 instances · 2 references")
    );
    assert_eq!(studio.viewer.project(), Some(&old));
    click(studio, frame, "Replace with #2");
    assert_eq!(
        studio.viewer.selected_asset().unwrap().version.asset,
        AssetId(2)
    );
    assert_eq!(
        studio.viewer.target(SceneNodeId(3)).unwrap().expected.asset,
        AssetId(1)
    );
    click(studio, frame, "Bake new version");
    assert_eq!(
        studio.viewer.selected_asset().unwrap().version.asset,
        AssetId(3)
    );
    click(studio, frame, "Delete selected node");
    assert!(studio.viewer.target(SceneNodeId(5)).is_err());
    click(studio, frame, "Add subgroup");
    click(studio, frame, "Add subgroup");
    click(studio, frame, "#6  Group 6");
    let before = studio.viewer.project().unwrap().clone();
    click(studio, frame, "Move to #7 · Group 7");
    assert!(
        draw(studio, frame, input())
            .iter()
            .any(|(s, _)| s.contains("Cycle"))
    );
    click(studio, frame, "Delete selected node");
    assert!(
        draw(studio, frame, input())
            .iter()
            .any(|(s, _)| s.contains("Referenced"))
    );
    assert_eq!(studio.viewer.project(), Some(&before));
    assert!(studio.sampled_request.as_ref().unwrap().asset().is_some());
    eprintln!(
        "PASS Studio assets drop=2 instance replace bake delete cycle rejection viewport=live"
    );
}
