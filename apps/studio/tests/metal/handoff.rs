//! Drive the real native Studio window through the production egui entry.
//! Only the input events and the reviewed fixture are synthetic.
use super::{Studio, app, egui, setup};
use egui::{Event, Pos2, Shape};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering::SeqCst},
};

const ENTRY: &str = "Inspect reconstruction";
const FRONT: &str = "Folder containing fixture.json and original PNGs";
const TABLES: &str = "Existing · three tables";
const FOLDER: &str = "Folder containing sparse/0, images and masks · unknown scale allowed";
const RECEIPT: &str = "Received review 1 · synthetic-122 · 4 images · no training";
const FRONT_RECEIPT: &str = "Received review 1 · synthetic-v1 · 3 images · no training";

struct Host {
    studio: Studio,
    root: std::path::PathBuf,
    theme: egui::Theme,
    shot: Option<(&'static str, egui::Rect, f32)>,
    started: std::time::Instant,
    step: usize,
    delay: usize,
    events: Vec<Event>,
    done: Arc<AtomicBool>,
}

impl Host {
    fn click(&mut self, pos: Pos2) {
        self.events.push(Event::PointerMoved(pos));
        for pressed in [true, false] {
            self.events.push(Event::PointerButton {
                pos,
                pressed,
                button: egui::PointerButton::Primary,
                modifiers: Default::default(),
            });
        }
    }

    fn capture(&mut self, ui: &egui::Ui, name: &'static str, rect: egui::Rect) {
        self.shot = Some((name, rect, ui.ctx().pixels_per_point()));
        ui.ctx()
            .send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
    }

    // Capture only the requested label. Keep the premultiplied root RGBA bytes.
    fn save(&mut self, image: &egui::ColorImage) {
        let (name, r, scale) = self.shot.take().unwrap();
        let [w, h] = image.size;
        let x = (r.left() * scale).floor() as usize..(r.right() * scale).ceil() as usize;
        let y = (r.top() * scale).floor() as usize..(r.bottom() * scale).ceil() as usize;
        assert!(x.end <= w && y.end <= h && !x.is_empty() && !y.is_empty());
        let mut bytes = Vec::new();
        for row in y.clone() {
            for col in x.clone() {
                bytes.extend(image.pixels[row * w + col].to_array());
            }
        }
        eprintln!(
            "crop {name} {} {} root={w}x{h} scale={scale} x={} y={}",
            x.len(),
            y.len(),
            x.start,
            y.start
        );
        std::fs::write(
            self.root.join(format!("{:?}-{name}.rgba", self.theme)),
            bytes,
        )
        .unwrap();
    }

    fn advance(&mut self, ui: &egui::Ui) -> Result<(), &'static str> {
        if ui.visuals().dark_mode != (self.theme == egui::Theme::Dark) {
            return Err("wrong theme");
        }
        let mut labels = vec![];
        let mut viewport = false;
        let mut overview = None;
        let mut residual = false;
        ui.ctx().graphics(|g| {
            for entry in g
                .get(ui.layer_id())
                .into_iter()
                .flat_map(|list| list.all_entries())
            {
                match &entry.shape {
                    Shape::Text(t) => {
                        let r = t.visual_bounding_rect();
                        if entry.clip_rect.contains(r.center()) {
                            labels.push((t.galley.text().to_owned(), r));
                        }
                    }
                    Shape::Rect(r)
                        if r.fill == egui::Color32::from_gray(22) && r.rect.height() == 130. =>
                    {
                        overview = Some(r.rect.intersect(entry.clip_rect));
                    }
                    Shape::LineSegment { points, stroke }
                        if stroke.color == egui::Color32::LIGHT_RED
                            && points[0].distance(points[1]) > 100. =>
                    {
                        residual = true
                    }
                    Shape::Callback(_) => viewport = true,
                    _ => {}
                }
            }
        });
        let find = |name| labels.iter().find(|(s, _)| s == name).map(|(_, r)| *r);
        let button = |name| find(name).map(|r| r.center()).ok_or(name);
        let idle = matches!(self.step, 0 | 6 | 15 | 22);
        if idle != viewport || idle != find(ENTRY).is_some() || self.studio.load.is_some() {
            return Err(if matches!(self.step, 1 | 7 | 16) {
                "Studio entry did not open"
            } else {
                "unexpected Studio viewport"
            });
        }
        if !idle && find("Cancel").is_none() {
            return Err("missing wizard");
        }
        match self.step {
            0 | 6 | 15 => self.click(button(ENTRY)?),
            1 | 7 => {
                button(FRONT)?;
                if self.step == 1 {
                    let hint = find("Project fixtures only · local receiver · training disabled")
                        .ok_or("training disabled")?;
                    self.capture(ui, "training", hint);
                }
                self.click(button(TABLES)?);
            }
            2 | 8 | 16 => {
                let prompt = if self.step == 16 { FRONT } else { FOLDER };
                let label = find(prompt).ok_or(prompt)?;
                self.click(label.left_bottom() + egui::vec2(12., 14.));
            }
            3 | 9 | 17 => {
                let dir = match self.step {
                    3 => "bad-mask",
                    9 => "outlier",
                    _ => "frontend",
                };
                self.events
                    .push(Event::Text(self.root.join(dir).display().to_string()));
            }
            4 | 10 | 18 => self.click(button("Inspect")?),
            5 => {
                let error =
                    find("Inspection blocked · Unreviewed").ok_or("bad Mask not rejected")?;
                if find("Confirm this review").is_some() {
                    return Err("bad Mask confirmation enabled");
                }
                self.capture(ui, "mask", error);
                self.click(button("Cancel")?);
            }
            11 => {
                button("! Image 33")?;
                self.click(button("! Image 7")?);
            }
            12 => {
                let (_, camera) = labels
                    .iter()
                    .find(|(name, _)| name.contains("camera 20 · OPENCV"))
                    .ok_or("wrong camera")?;
                let map = overview.ok_or("missing overview")?;
                eprintln!(
                    "map {} {} {} {}",
                    map.left(),
                    map.top(),
                    map.right(),
                    map.bottom()
                );
                let mut boxes = Vec::new();
                for id in ["42", "7", "99", "33"] {
                    let r = find(id).ok_or("missing camera label")?;
                    eprintln!(
                        "label {id} {} {} {} {}",
                        r.left(),
                        r.top(),
                        r.right(),
                        r.bottom()
                    );
                    boxes.push(r);
                }
                let visible = boxes.iter().enumerate().all(|(i, r)| {
                    map.contains_rect(*r) && boxes[..i].iter().all(|b| !b.intersects(*r))
                });
                eprintln!("overview disjoint_visible={visible} residual={residual}");
                self.capture(ui, "camera", *camera);
                self.click(button("Confirm this review")?);
            }
            19 => {
                for image in ["Image 42", "Image 7", "Image 99"] {
                    button(image)?;
                }
                self.click(button("Confirm this review")?);
            }
            13 | 20 => self.click(button("Send to local receiver")?),
            14 | 21 => {
                let (name, message) = if self.step == 14 {
                    ("receipt", RECEIPT)
                } else {
                    ("frontend", FRONT_RECEIPT)
                };
                self.capture(ui, name, find(message).ok_or(message)?);
                eprintln!("native {message}");
                if find("Send to local receiver").is_some() {
                    return Err("receipt replay enabled");
                }
                self.click(button("Cancel")?);
            }
            22 => {
                self.done.store(true, SeqCst);
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
            }
            _ => unreachable!(),
        }
        eprintln!(
            "handoff step={} viewport={viewport} receipt={}",
            self.step,
            find(RECEIPT).is_some() || find(FRONT_RECEIPT).is_some()
        );
        self.step += 1;
        self.delay = 3;
        Ok(())
    }
}

impl eframe::App for Host {
    fn raw_input_hook(&mut self, ctx: &egui::Context, input: &mut egui::RawInput) {
        for event in input.events.drain(..) {
            if let Event::Screenshot {
                viewport_id, image, ..
            } = event
            {
                assert_eq!(viewport_id, egui::ViewportId::ROOT);
                self.save(&image);
            }
        }
        input.dropped_files.clear();
        if self.shot.is_none() {
            self.delay = self.delay.saturating_sub(1);
            input.events.append(&mut self.events);
        }
        self.studio.raw_input_hook(ctx, input);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if self.step == 0 && ui.visuals().dark_mode != (self.theme == egui::Theme::Dark) {
            ui.ctx().set_theme(self.theme);
        }
        self.studio.ui(ui, frame);
        if self.done.load(SeqCst) {
            return;
        }
        if self.started.elapsed().as_secs() > 30 {
            eprintln!("handoff failed timeout step={}", self.step);
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if self.step == 0 && ui.max_rect().height() < 800. {
            ui.ctx().set_zoom_factor(0.75);
        }
        ui.ctx().request_repaint();
        if self.delay == 0
            && self.shot.is_none()
            && !ui.ctx().will_discard()
            && let Err(problem) = self.advance(ui)
        {
            eprintln!("handoff failed step={} reason={problem}", self.step);
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

pub fn run() -> eframe::Result {
    let (owner, _) = setup("positive");
    let root = std::path::PathBuf::from(std::env::var_os("PENSIEVE_REPLAY_126").unwrap());
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([960., 831.]),
        ..Default::default()
    };
    let done = Arc::new(AtomicBool::default());
    app::launch(options, owner, |studio| Host {
        studio,
        root,
        theme: match std::env::var("PENSIEVE_THEME_126").unwrap().as_str() {
            "Light" => egui::Theme::Light,
            "Dark" => egui::Theme::Dark,
            _ => panic!("expected Light or Dark"),
        },
        shot: None,
        started: std::time::Instant::now(),
        step: 0,
        delay: 5,
        events: vec![],
        done: done.clone(),
    })?;
    assert!(done.load(SeqCst), "incomplete Studio handoff");
    eprintln!("PASS Studio handoff");
    Ok(())
}
