//! Replay real drop, pointer, and camera events against the native Studio
//! wrapper. Capture the egui draw list and the independently painted target.
use super::{File, Screen, Studio, app, read};
use eframe::{
    App,
    egui::{self, Event, Shape},
};
use pensieve_application::viewer::{NodeKind, SceneNodeId};
use pensieve_core::AssetId;
use pensieve_gpu::Handles;
use std::{
    fs,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Default)]
struct Widgets {
    labels: Vec<(String, egui::Rect)>,
    ticks: Vec<egui::Pos2>,
    selected: Vec<egui::Rect>,
}

impl Widgets {
    fn collect(output: &egui::FullOutput, highlight: egui::Color32) -> Self {
        let mut widgets = Self::default();
        for clipped in &output.shapes {
            match &clipped.shape {
                Shape::Text(t) => {
                    let rect = t.visual_bounding_rect();
                    if clipped.clip_rect.contains(rect.center()) {
                        widgets.labels.push((t.galley.text().into(), rect));
                    }
                }
                Shape::Rect(r) if r.fill == highlight => widgets.selected.push(r.rect),
                Shape::Path(p) if p.points.len() == 3 => widgets.ticks.push(p.points[0]),
                _ => {}
            }
        }
        widgets
    }

    fn row(&self, id: u64) -> egui::Rect {
        self.labels
            .iter()
            .find(|(s, _)| s.starts_with(&format!("#{id}  ")))
            .unwrap()
            .1
    }

    fn click(&self, id: u64, toggle: bool) -> Vec<Event> {
        let rect = self.row(id);
        let pos = if toggle {
            rect.left_center() - egui::vec2(22., 0.)
        } else {
            rect.center()
        };
        let button = |pressed| Event::PointerButton {
            pos,
            pressed,
            button: egui::PointerButton::Primary,
            modifiers: Default::default(),
        };
        vec![Event::PointerMoved(pos), button(true), button(false)]
    }
}

fn fixtures(dir: &Path, original: &Path) {
    let bytes = fs::read(original).unwrap();
    let count = bytes.windows(8).position(|s| s == b"vertex 5").unwrap() + 7;
    for (name, trim) in [("amber", 0), ("blue", 1), ("jade", 2), ("gold", 3)] {
        let mut data = bytes.clone();
        data[count] -= trim;
        data.truncate(data.len() - 56 * usize::from(trim));
        fs::write(dir.join(format!("{name}.ply")), data).unwrap();
    }
    fs::write(dir.join("broken.ply"), &bytes[..bytes.len() - 1]).unwrap();
    let mut invalid = bytes;
    let end = invalid.len();
    invalid[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(dir.join("invalid.ply"), invalid).unwrap();
}

pub(super) fn replay(
    native: &mut app::Native<Studio>,
    frame: &mut eframe::Frame,
    h: &Handles,
    original: &Path,
) {
    let nonce = std::env::var("PENSIEVE_SCENE_RUN").unwrap();
    assert!(nonce.len() == 32 && nonce.bytes().all(|b| b.is_ascii_hexdigit()));
    let dir = Path::new("target").join(format!("scene-{nonce}"));
    fs::create_dir(&dir).unwrap();
    fixtures(&dir, original);
    let screen = Screen {
        ctx: Default::default(),
        ppp: 1.,
        size: [1040, 576],
    };
    let mut widgets = Widgets::default();
    let mut saved = None;
    let mut project = None;
    let mut original_pixels = None;
    let mut last_request = None;
    let mut last_frame = 0;
    let mut passes = 0;
    let mut attempts = 0;
    let steps = [
        "amber", "blue", "-4", "jade", "1", "gold", "3", "2", "-2", "3", "4", "5", "6", "-1", "1",
        "3", "4", "5", "6", "-1", "2", "-2", "5", "4", "3", "-1", "5", "6", "-1", "4", "3", "zoom",
        "broken", "invalid", "missing",
    ];
    println!(r#"["start","{nonce}",{}]"#, std::process::id());
    for (step, action) in steps.into_iter().enumerate() {
        eprintln!("scene begin {nonce} {step} {action}");
        let mut input = screen.input();
        let failure = matches!(action, "broken" | "invalid" | "missing");
        let drop = match action {
            "zoom" => {
                input.events = vec![
                    Event::PointerMoved(native.app.sampled.unwrap().0.center()),
                    Event::Zoom(2.),
                ];
                false
            }
            s if s.parse::<i32>().is_ok() => {
                let id = s.parse::<i32>().unwrap();
                input.events = widgets.click(id.unsigned_abs().into(), id < 0);
                false
            }
            _ => {
                attempts += 1;
                input
                    .dropped_files
                    .push(Arc::new(File(dir.join(format!("{action}.ply")))));
                true
            }
        };
        let before = native.app.completed();
        let mut target = None;
        for pass in 0..if step == 0 { 4 } else { 3 } {
            native.raw_input_hook(&screen.ctx, &mut input);
            let out = screen.ctx.run_ui(input, |ui| native.ui(ui, frame));
            widgets = Widgets::collect(&out, screen.ctx.global_style().visuals.selection.bg_fill);
            target = Some(screen.paint(out, frame, h, false, false));
            passes += 1;
            if drop && pass == usize::from(step == 0) {
                let start = Instant::now();
                let job = native.app.load.as_ref().unwrap();
                while job.progress().result.is_none() {
                    assert!(start.elapsed() < Duration::from_secs(20));
                    std::thread::sleep(Duration::from_millis(2));
                }
                assert_eq!(job.progress().result.unwrap().is_err(), failure);
            }
            if failure {
                assert_eq!(native.app.sampled_request, last_request);
                assert_eq!(native.app.sampled.unwrap().1, last_frame);
                assert_eq!(native.app.viewer.project(), project.as_ref());
                assert_eq!(native.app.viewer.selected(), Some(SceneNodeId(3)));
                assert!(native.app.assets.get(AssetId(attempts)).is_none());
            }
            input = screen.input();
        }
        let studio = &native.app;
        let completed = studio.completed();
        assert!(completed > before);
        let (rect, frame_id, _, _) = studio.sampled.unwrap();
        let request = studio.sampled_request.clone().unwrap();
        assert_eq!(request.size(), [600, 480]);
        if last_request != Some(request.clone()) {
            last_frame += 1;
        }
        assert_eq!(frame_id, last_frame);
        last_request = Some(request.clone());
        let viewer = &studio.viewer;
        let scene = viewer.project().unwrap();
        let selected = viewer.selected().unwrap();
        let preview = viewer.preview().unwrap();
        let mut local = Vec::new();
        let mut effective = Vec::new();
        let mut parents = Vec::new();
        for row in viewer.rows() {
            let id = row.id;
            assert_eq!(&scene.nodes()[&id], row.node);
            let label = format!("#{}  {}", id.0, row.node.name);
            let r = widgets.row(id.0);
            assert!(r.right() < rect.left());
            assert_eq!(
                widgets.selected.iter().any(|bg| bg.contains(r.center())),
                id == selected,
                "selection at {step} node {id:?}"
            );
            assert!(widgets.labels.contains(&(label, r)));
            let checked = widgets
                .ticks
                .iter()
                .any(|p| (p.y - r.center().y).abs() < 3. && p.x < r.left() && p.x > r.left() - 40.);
            assert_eq!(checked, row.visible, "{step} row {}", id.0);
            if let NodeKind::Instance(asset) = row.node.kind {
                assert_eq!(scene.instance(id).unwrap().visible, checked);
                let host = studio.assets.get(asset).unwrap();
                let status = viewer.gpu().asset_status(asset).unwrap();
                assert_eq!(status.references, 1);
                if id == selected {
                    let info = viewer.selected_asset().unwrap();
                    assert_eq!(info.name, scene.assets()[&asset].name);
                    assert_eq!(info.version, host.points().version());
                    assert_eq!(info.points, host.points().parameters().len());
                    assert_eq!(info.sh_count, host.points().parameters().sh_count());
                    assert_eq!(info.bytes, status.bytes);
                }
                if id == preview {
                    assert_eq!(request.asset(), row.effective.then_some(asset));
                }
            }
            local.push(checked);
            effective.push(row.effective);
            parents.push(row.node.parent.map_or(0, |p| p.0));
        }
        let props = widgets
            .labels
            .iter()
            .filter(|(_, r)| r.left() > rect.right() && r.top() > rect.top())
            .map(|(s, _)| s)
            .collect::<Vec<_>>();
        let status = widgets
            .labels
            .iter()
            .find(|(s, _)| s.starts_with("Loaded asset ") || s.contains(" — "))
            .unwrap()
            .0
            .as_str();
        let asset = request.asset().map_or(0, |a| a.0);
        let z = request
            .navigation()
            .camera(request.size(), None)
            .unwrap()
            .pose
            .world_to_camera()
            .translation
            .z;
        let pixels = read(
            h,
            &target.unwrap(),
            rect,
            screen.ppp,
            asset != 0,
            true,
            false,
        );
        let lit = pixels.iter().filter(|p| p[..3] != [0; 3]).count();
        assert_eq!(lit > 0, asset != 0);
        if asset == 1 && action != "zoom" && !failure {
            assert_eq!(
                &pixels,
                original_pixels.get_or_insert_with(|| pixels.clone())
            );
        }
        if action == "zoom" {
            assert_ne!(original_pixels.as_ref(), Some(&pixels));
            saved = Some(pixels.clone());
            project = Some(scene.clone());
        }
        if failure {
            assert_eq!(saved.as_ref(), Some(&pixels));
            pensieve_brush::BrushViewer::check_parameters(viewer.gpu(), AssetId(1)).unwrap();
        }
        eprintln!("scene end {nonce} {step} {frame_id} {completed}");
        fs::write(dir.join(format!("{step}.rgba")), pixels.as_flattened()).unwrap();
        println!(
            r#"["{action}",{step},{},{},{parents:?},{local:?},{effective:?},{props:?},{status:?},{asset},{frame_id},{z:?},{lit},{completed}]"#,
            selected.0, preview.0
        );
    }
    println!(
        r#"["finish","{nonce}",{passes},{}]"#,
        native.app.completed()
    );
}
