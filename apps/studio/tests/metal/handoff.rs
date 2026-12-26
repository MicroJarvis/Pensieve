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

struct Host {
    studio: Studio,
    path: String,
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

    fn advance(&mut self, ui: &egui::Ui) -> Result<(), &'static str> {
        let mut labels = vec![];
        let mut viewport = false;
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
                    Shape::Callback(_) => viewport = true,
                    _ => {}
                }
            }
        });
        let find = |name| labels.iter().find(|(s, _)| s == name).map(|(_, r)| *r);
        let button = |name| find(name).map(|r| r.center()).ok_or(name);
        let idle = matches!(self.step, 0 | 3 | 11);
        if idle != viewport || idle != find(ENTRY).is_some() || self.studio.load.is_some() {
            return Err(if self.step == 1 || self.step == 4 {
                "Studio entry did not open"
            } else {
                "unexpected Studio viewport"
            });
        }
        if !idle && find("Cancel").is_none() {
            return Err("missing wizard");
        }
        match self.step {
            0 | 3 => self.click(button(ENTRY)?),
            1 | 4 => {
                button(FRONT)?;
                self.click(button(TABLES)?);
            }
            2 => {
                button(FOLDER)?;
                self.click(button("Cancel")?);
            }
            5 => {
                let label = find(FOLDER).ok_or(FOLDER)?;
                self.click(label.left_bottom() + egui::vec2(12., 14.));
            }
            6 => self.events.push(Event::Text(self.path.clone())),
            7 => self.click(button("Inspect")?),
            8 => {
                button("! Image 7")?;
                button("! Image 33")?;
                self.click(button("Confirm this review")?);
            }
            9 => self.click(button("Send to local receiver")?),
            10 => {
                button(RECEIPT)?;
                if find("Send to local receiver").is_some() {
                    return Err("receipt replay enabled");
                }
                self.click(button("Cancel")?);
            }
            11 => {
                self.done.store(true, SeqCst);
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
            }
            _ => unreachable!(),
        }
        eprintln!(
            "handoff step={} viewport={viewport} receipt={}",
            self.step,
            find(RECEIPT).is_some()
        );
        self.step += 1;
        self.delay = 3;
        Ok(())
    }
}

impl eframe::App for Host {
    fn raw_input_hook(&mut self, ctx: &egui::Context, input: &mut egui::RawInput) {
        self.delay = self.delay.saturating_sub(1);
        input.events.clear();
        input.dropped_files.clear();
        input.events.append(&mut self.events);
        self.studio.raw_input_hook(ctx, input);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.studio.ui(ui, frame);
        if self.done.load(SeqCst) {
            return;
        }
        if self.step == 0 {
            ui.ctx().set_zoom_factor(0.65);
        }
        ui.ctx().request_repaint();
        if self.delay == 0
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
    let path =
        std::path::PathBuf::from(std::env::var_os("PENSIEVE_REPLAY_126").unwrap()).join("outlier");
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([800., 700.]),
        ..Default::default()
    };
    let done = Arc::new(AtomicBool::default());
    app::launch(options, owner, |studio| Host {
        studio,
        path: path.display().to_string(),
        step: 0,
        delay: 5,
        events: vec![],
        done: done.clone(),
    })?;
    assert!(done.load(SeqCst), "incomplete Studio handoff");
    eprintln!("PASS Studio handoff");
    Ok(())
}
