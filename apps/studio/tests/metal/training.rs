//! Opt-in, windowless Studio replay with real controls, Metal and paint fences.
use super::*;
use egui::{Event, Pos2, Shape};
use pensieve_viewport::live::Request;
use std::{
    collections::HashMap,
    path::Path,
    thread,
    time::{Duration, Instant},
};

struct Replay {
    studio: Studio,
    frame: eframe::Frame,
    ctx: egui::Context,
    labels: HashMap<String, Pos2>,
    target: Option<wgpu::Texture>,
    size: egui::Vec2,
}

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        pressed,
        button: egui::PointerButton::Primary,
        modifiers: Default::default(),
    }
}

impl Replay {
    fn draw(&mut self, events: Vec<Event>) -> Option<std::sync::Arc<Request>> {
        self.draw_input(events, vec![])
    }
    fn draw_input(
        &mut self,
        events: Vec<Event>,
        dropped_files: Vec<egui::DroppedFileHandle>,
    ) -> Option<std::sync::Arc<Request>> {
        let mut input = egui::RawInput {
            dropped_files,
            events,
            focused: true,
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, self.size)),
            ..Default::default()
        };
        self.studio.raw_input_hook(&self.ctx, &mut input);
        let output = self
            .ctx
            .run_ui(input, |ui| self.studio.ui(ui, &mut self.frame));
        self.labels = output
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                Shape::Text(t) => Some((
                    t.galley.text().to_string(),
                    t.visual_bounding_rect().center(),
                )),
                _ => None,
            })
            .collect();
        let before = self.studio.completed();
        self.target = Some(paint(&self.studio, &self.frame, &self.ctx, output));
        let request = self.studio.sampled_training.clone()?;
        let sample = request.sample();
        // Concurrent polling can run the submission callback on the trainer
        // thread after device.wait has observed the GPU fence.
        let deadline = Instant::now() + Duration::from_secs(2);
        while self.studio.completed() == before && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(self.studio.completed(), before + 1);
        assert_eq!(sample.revision, u64::from(sample.step));
        for label in [
            format!("Step {}", sample.step),
            format!("Loss {:.6}", sample.loss.unwrap()),
            format!("Elapsed {:.2} s", sample.elapsed.as_secs_f64()),
        ] {
            assert!(
                self.labels.contains_key(&label),
                "missing {label} in {:?}",
                self.labels
            );
        }
        Some(request)
    }

    // Diagnostic only. Read a central patch of the final egui pass, excluding
    // controls and telemetry. The live attachments have no copy capability.
    fn patch(&self) -> Vec<u8> {
        use wgpu::*;
        let owner = &self.studio.owner;
        let buffer = owner.device().create_buffer(&BufferDescriptor {
            label: Some("training diagnostic"),
            size: 256 * 48,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = owner.device().create_command_encoder(&Default::default());
        let mut src = self.target.as_ref().unwrap().as_image_copy();
        let center = self
            .studio
            .sampled
            .map(|s| s.0.center())
            .unwrap_or(Pos2::new(self.size.x / 2., self.size.y * 0.7));
        src.origin = Origin3d {
            x: center.x as u32 - 32,
            y: center.y as u32 - 24,
            z: 0,
        };
        encoder.copy_texture_to_buffer(
            src,
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            Extent3d {
                width: 64,
                height: 48,
                depth_or_array_layers: 1,
            },
        );
        let index = owner.queue().submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.map_async(MapMode::Read, .., move |result| tx.send(result).unwrap());
        owner.wait(Some(index)).unwrap();
        rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        let bytes = buffer.get_mapped_range(..).unwrap().to_vec();
        buffer.unmap();
        assert!(bytes.as_chunks::<4>().0.iter().any(|px| px != &bytes[..4]));
        bytes
    }

    fn click(&mut self, label: &str) {
        self.draw(vec![]);
        let pos = *self
            .labels
            .get(label)
            .unwrap_or_else(|| panic!("missing {label} in {:?}", self.labels));
        self.draw(vec![
            Event::PointerMoved(pos),
            button(pos, true),
            button(pos, false),
        ]);
        eprintln!("clicked {label}");
    }

    fn wait(&mut self, ready: impl Fn(&Request) -> bool) -> std::sync::Arc<Request> {
        let start = Instant::now();
        loop {
            thread::sleep(Duration::from_millis(16));
            if let Some(frame) = self.draw(vec![])
                && ready(&frame)
            {
                return frame;
            }
            assert!(
                start.elapsed() < Duration::from_secs(40),
                "no matching frame {:?}",
                self.labels
            );
        }
    }
}

fn setup_replay() -> Replay {
    let (owner, cases) = setup("all");
    assert_eq!(cases.len(), 4);
    eprintln!("PASS training 4 replacement cases");
    let config = egui_wgpu::WgpuConfiguration {
        wgpu_setup: app::setup(&owner),
        ..Default::default()
    };
    let state = pollster::block_on(egui_wgpu::RenderState::create(
        &config,
        owner.instance(),
        None,
        Default::default(),
    ))
    .unwrap();
    let mut studio = Studio::new(owner, state.renderer.clone()).unwrap();
    studio.input = Some(Default::default());

    let mut frame = eframe::Frame::_new_kittest();
    frame.wgpu_render_state = Some(state);
    Replay {
        studio,
        frame,
        ctx: Default::default(),
        labels: Default::default(),
        target: None,
        size: egui::vec2(960., 640.),
    }
}

pub fn run() -> eframe::Result {
    log::set_logger(&Trace(true)).unwrap();
    log::set_max_level(log::LevelFilter::Trace);
    let mut ui = setup_replay();
    let owner = ui.studio.owner.clone();
    let initial = ui.studio.viewer.gpu().ledger().snapshot().active;
    ui.draw(vec![]);
    ui.click("Pensieve");
    ui.draw(vec![]);
    if pensieve_brush::capabilities().training.is_err() {
        assert!(
            !ui.labels.contains_key("Training"),
            "default build must hide synthetic menu.training entry"
        );
        ui.click("Train photos / video");
        assert!(ui.draw(vec![]).is_none());
        assert!(ui.labels.contains_key("Train from photos / video"));
        assert!(
            !ui.labels.contains_key(
                pensieve_ui::i18n::text("training.unavailable", pensieve_ui::i18n::Language::En)
                    .unwrap()
            )
        );
        assert!(ui.studio.is_photos_panel_open_for_test());
        assert!(!ui.studio.is_synthetic_training_open_for_test());
        ui.click("Close");
        ui.draw(vec![]);
        ui.studio.open_training_panel_for_test();
        assert!(ui.draw(vec![]).is_none());
        assert!(ui.labels.contains_key("Train from photos / video"));
        assert!(ui.studio.is_photos_panel_open_for_test());
        assert!(!ui.studio.is_synthetic_training_open_for_test());
        eprintln!("PASS disabled training");
        drop(ui);
        super::verify_zero_ledgers(&owner, "training");
        return Ok(());
    }
    ui.click("Training");
    ui.click("Start");
    let first = ui.wait(|_| true);
    let initial_patch = ui.patch();
    let first_step = first.sample().step;
    ui.click("Back to browse / Minimize");
    ui.draw(vec![]);
    thread::sleep(Duration::from_millis(680));
    ui.click("Pensieve");
    ui.draw(vec![]);
    ui.click("Training");
    let resumed = ui.wait(|request| request.sample().step > first_step);
    assert!(resumed.sample().step > first_step);
    eprintln!(
        "PASS training continued while browse mode was visible first_step={} resumed_step={}",
        first_step,
        resumed.sample().step
    );
    let session = first.session();
    for _ in 0..3 {
        let prior = ui.studio.sampled_training.as_ref().unwrap().id();
        let start = Instant::now();
        thread::sleep(Duration::from_millis(680));
        let current = ui.draw(vec![]).unwrap();
        eprintln!(
            "slow before={prior} after={} step={} elapsed_ns={}",
            current.id(),
            current.sample().step,
            start.elapsed().as_nanos()
        );
        assert!(current.id() >= prior + 3);
    }
    assert_ne!(initial_patch, ui.patch(), "unchanged intermediate model");
    let start = Instant::now();
    let mut last = ui.studio.sampled_training.clone().unwrap();
    let mut count = 0;
    let mut losses = std::collections::HashSet::new();
    let window = Duration::from_secs(10);
    while start.elapsed() < window {
        thread::sleep(Duration::from_millis(16));
        let frame = ui.draw(vec![]).unwrap();
        let time = start.elapsed();
        if time >= window {
            break;
        }
        if frame.id() == last.id() {
            continue;
        }
        let sample = frame.sample();
        assert_eq!(frame.session(), session);
        assert!(
            frame.id() > last.id()
                && sample.step > last.sample().step
                && sample.elapsed > last.sample().elapsed
        );
        let loss = sample.loss.unwrap();
        assert!(loss.is_finite());
        losses.insert(loss.to_bits());
        count += 1;
        eprintln!(
            "sample ns={} frame={} step={} loss={loss} elapsed_ns={}",
            time.as_nanos(),
            frame.id(),
            sample.step,
            sample.elapsed.as_nanos()
        );
        last = frame;
    }
    let hz = f64::from(count) / window.as_secs_f64();
    eprintln!(
        "steady window_ns={} samples={count} hz={hz} target={} present=false",
        window.as_nanos(),
        (5.0..=10.0).contains(&hz)
    );
    assert!(losses.len() > 1 && count > 1);
    ui.click("Pause");
    thread::sleep(Duration::from_millis(200));
    let paused = ui.draw(vec![]).unwrap();
    let paused_patch = ui.patch();
    assert!(ui.labels.contains_key("Paused"));
    let p = egui::pos2(150., 175.);
    let q = egui::pos2(184., 186.);
    ui.draw(vec![Event::PointerMoved(p), button(p, true)]);
    ui.draw(vec![Event::PointerMoved(q), button(q, false)]);
    let moved = ui.wait(|f| f.camera() != paused.camera());
    assert_eq!(paused.sample(), moved.sample());
    assert_ne!(
        paused_patch,
        ui.patch(),
        "camera did not affect rendered pixels"
    );
    eprintln!(
        "paused orbit step={} frame={} moved={}",
        paused.sample().step,
        paused.id(),
        moved.id()
    );
    ui.click("Resume");
    let baseline = ui.wait(|f| f.sample().step > paused.sample().step);
    ui.draw(vec![Event::PointerMoved(p), button(p, true)]);
    let drag = Instant::now();
    let mut previous = baseline.clone();
    let mut changes = 0;
    let mut pos = p;
    for i in 1..=90 {
        pos.x = p.x + 40. * (i as f32 * 0.07).sin();
        let frame = ui.draw(vec![Event::PointerMoved(pos)]).unwrap();
        assert!(frame.sample().step >= previous.sample().step && frame.id() >= previous.id());
        changes += usize::from(frame.camera() != previous.camera());
        previous = frame;
        thread::sleep(Duration::from_millis(5));
    }
    let release = Instant::now();
    ui.draw(vec![button(pos, false)]);
    let resumed =
        ui.wait(|f| f.sample().step > previous.sample().step && f.camera() != baseline.camera());
    assert!(changes > 1);
    eprintln!(
        "drag moves=90 changes={changes} duration_ns={} steps={},{},{} release_to_paint_ns={}",
        (release - drag).as_nanos(),
        baseline.sample().step,
        previous.sample().step,
        resumed.sample().step,
        release.elapsed().as_nanos()
    );
    ui.click("Cancel");
    thread::sleep(Duration::from_millis(200));
    assert!(ui.draw(vec![]).is_none());
    assert!(ui.labels.contains_key("Cancelled"));
    assert_eq!(ui.studio.viewer.gpu().ledger().snapshot().active, initial);
    ui.click("Start");
    let next = ui.wait(|_| true);
    assert_ne!(session, next.session());
    ui.click("Stop");
    ui.draw(vec![]);
    assert!(ui.labels.contains_key("Stopped"));
    ui.click("Close");
    assert_eq!(ui.studio.viewer.gpu().ledger().snapshot().active, initial);
    eprintln!(
        "PASS live Metal sessions={session},{} ledger={initial}",
        next.session()
    );
    drop(ui);
    owner.wait(None).unwrap();
    super::verify_zero_ledgers(&owner, "training");
    Ok(())
}

#[derive(Debug)]
struct Dropped(std::path::PathBuf);
impl egui::DroppedFile for Dropped {
    fn path(&self) -> &std::path::Path {
        &self.0
    }
    fn bytes(&self) -> Result<Vec<u8>, String> {
        panic!("path only")
    }
}

impl Replay {
    fn until(&mut self, ready: impl Fn(&Self) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            self.draw(vec![]);
            if ready(self) {
                return;
            }
            assert!(Instant::now() < deadline, "timeout {:?}", self.labels);
            thread::sleep(Duration::from_millis(16));
        }
    }
    fn drop_path(&mut self, path: std::path::PathBuf) {
        self.draw_input(vec![], vec![std::sync::Arc::new(Dropped(path))]);
    }
    fn navigate(&mut self, kind: Option<egui::PointerButton>) {
        let before = self.studio.sampled_request.clone().unwrap();
        let old = self.patch();
        let pos = self.studio.sampled.unwrap().0.center();
        let events = if let Some(button) = kind {
            let end = pos + egui::vec2(45., 18.);
            let press = |pos, pressed| Event::PointerButton {
                pos,
                pressed,
                button,
                modifiers: Default::default(),
            };
            vec![
                Event::PointerMoved(pos),
                press(pos, true),
                Event::PointerMoved(end),
                press(end, false),
            ]
        } else {
            vec![Event::PointerMoved(pos), Event::Zoom(1.2)]
        };
        self.draw(events);
        self.until(|ui| {
            ui.studio
                .sampled_request
                .as_ref()
                .is_some_and(|r| r.navigation() != before.navigation())
        });
        assert_eq!(
            self.studio.sampled_request.clone().unwrap().asset(),
            before.asset()
        );
        assert_ne!(self.patch(), old);
        eprintln!("verified camera {kind:?} changed request and painted pixels");
    }
}

fn write_large_sog_fixture(path: &Path, version: pensieve_io::sog::SogVersion) {
    use pensieve_core::Cancellation;
    use pensieve_engine::PackedGaussians;
    let n = pensieve_io::ply::BATCH_ROWS + 1;
    let mut transforms = Vec::with_capacity(n * 10);
    let mut sh = Vec::with_capacity(n * 3);
    let mut opacity = Vec::with_capacity(n);
    for i in 0..n {
        transforms.extend_from_slice(&[i as f32, 2., 3., 1., 0., 0., 0., -1., -2., -3.]);
        sh.extend_from_slice(&[0.1, 0.2, 0.3]);
        opacity.push(-0.5);
    }
    let model = PackedGaussians::from_parts(n, 1, transforms, sh, opacity).unwrap();
    pensieve_io::sog::write(
        path,
        &model,
        pensieve_io::sog::SogWriteOptions { version },
        &Cancellation::default(),
    )
    .unwrap();
}

pub fn pipeline() -> eframe::Result {
    use pensieve_application::pipeline::{JobConfig, Status};
    use std::{fs, path::PathBuf};
    let root = PathBuf::from(std::env::var_os("PENSIEVE_PIPELINE_TEST").unwrap());
    let mut ui = setup_replay();
    ui.size = egui::vec2(640., 480.);
    let config: JobConfig =
        serde_json::from_slice(&fs::read(root.join("studio.json")).unwrap()).unwrap();
    ui.draw(vec![]);
    ui.drop_path(config.photos.clone());
    ui.until(|u| u.labels.contains_key("Solve and train"));
    assert!(ui.labels.contains_key(&config.photos.display().to_string()));
    ui.drop_path(root.join("studio.json"));
    ui.click("Solve and train");
    ui.until(|u| u.labels.contains_key("Confirm reconstruction and train"));
    ui.click("Confirm reconstruction and train");
    ui.until(|u| u.studio.result.is_some() && u.studio.sampled_request.is_some());
    let result = ui.studio.result.as_ref().unwrap();
    assert_eq!(result.status, Status::Succeeded);
    assert_eq!(result.step, config.steps);
    assert_eq!(result.export, Some(config.destination()));
    assert_eq!(result.sog_export, config.sog_destination());
    assert!(config.sog_destination().unwrap().is_file());
    let asset = ui.studio.viewer.selected_asset().unwrap();
    let previous_asset = asset.version.asset;
    assert_eq!(Some(asset.version), result.version);
    assert_eq!(asset.version.data, config.steps as u64);
    assert_eq!(
        ui.studio.sampled_request.clone().unwrap().asset(),
        Some(asset.version.asset)
    );
    assert!(ui.studio.load.is_none());
    for label in ["PSNR ", "SSIM ", "LPIPS unavailable", "Exported "] {
        assert!(
            ui.labels.keys().any(|text| text.starts_with(label)),
            "{:?}",
            ui.labels
        );
    }
    fs::write(
        root.join("studio-result.json"),
        serde_json::to_vec(result).unwrap(),
    )
    .unwrap();
    ui.navigate(Some(egui::PointerButton::Primary));
    ui.navigate(Some(egui::PointerButton::Secondary));
    ui.navigate(None);
    let manual_ply = config.output_dir.join("step-3.ply");
    fs::write(&manual_ply, b"foreign-PLY-sentinel").unwrap();
    ui.click("Export PLY");
    assert_eq!(fs::read(&manual_ply).unwrap(), b"foreign-PLY-sentinel");
    assert!(
        ui.labels
            .keys()
            .any(|text| text.starts_with("Export failed") && text.contains("step-3.ply"))
    );
    assert!(!fs::read_dir(&config.output_dir).unwrap().any(|entry| {
        entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".pensieve-")
    }));
    let manual_success = config.output_dir.join("manual-export.ply");
    ui.studio
        .set_ply_export_path(manual_success.display().to_string());
    ui.click("Export PLY");
    assert!(manual_success.is_file());
    assert!(
        ui.labels
            .keys()
            .any(|text| text.starts_with("Saved ") && text.contains("manual-export.ply"))
    );
    ui.click("Export SOG");
    let exported_sog = config.output_dir.join("step-3.sog");
    assert!(exported_sog.is_file());
    assert!(
        ui.labels
            .keys()
            .any(|text| text.starts_with("Saved ") && text.contains("step-3.sog"))
    );
    let original_sog = fs::read(&exported_sog).unwrap();
    ui.click("Export SOG");
    assert_eq!(fs::read(&exported_sog).unwrap(), original_sog);
    assert!(
        ui.labels
            .keys()
            .any(|text| text.starts_with("Export failed"))
    );
    let invalid_sog = root.join("invalid-export.ply");
    ui.studio
        .set_sog_export_path(invalid_sog.display().to_string());
    ui.click("Export SOG");
    assert!(!invalid_sog.exists());
    assert!(
        ui.labels
            .keys()
            .any(|text| text.starts_with("Export failed") && text.contains("must end in .sog"))
    );
    ui.studio
        .set_sog_export_path(exported_sog.display().to_string());
    ui.click("Dismiss");
    let before_sog = ui.patch();
    ui.drop_path(exported_sog.clone());
    ui.until(|u| {
        u.studio
            .load
            .as_ref()
            .is_some_and(|load| load.progress().result.is_some())
            && u.studio
                .sampled_request
                .as_ref()
                .is_some_and(|request| request.asset().is_some_and(|id| id != previous_asset))
    });
    let loaded_asset = ui.studio.viewer.selected_asset().unwrap();
    assert_ne!(loaded_asset.version.asset, previous_asset);
    assert_eq!(loaded_asset.points, 450);
    assert_ne!(
        before_sog,
        ui.patch(),
        "SOG drop did not repaint the viewport"
    );
    ui.navigate(Some(egui::PointerButton::Primary));
    ui.navigate(Some(egui::PointerButton::Secondary));
    ui.navigate(None);
    if let Ok(extra) = std::env::var("PENSIEVE_EXTRA_SOGS") {
        for raw in extra.split('|').filter(|path| !path.is_empty()) {
            let path = PathBuf::from(raw);
            if !path.exists() {
                let version = if path.to_string_lossy().contains("v2") {
                    pensieve_io::sog::SogVersion::V2
                } else {
                    pensieve_io::sog::SogVersion::V3
                };
                write_large_sog_fixture(&path, version);
            }
            let expected = pensieve_io::sog::read(&path).unwrap().count;
            let prior = ui.studio.sampled_request.clone().unwrap().asset();
            let before = ui.patch();
            ui.drop_path(path.clone());
            ui.until(|u| {
                u.studio
                    .load
                    .as_ref()
                    .is_some_and(|load| load.progress().result.is_some())
                    && u.studio
                        .sampled_request
                        .as_ref()
                        .is_some_and(|request| request.asset().is_some_and(|id| Some(id) != prior))
                    && u.studio.viewer.selected_asset().is_some_and(|asset| {
                        Some(asset.version.asset) != prior && asset.points == expected
                    })
            });
            let loaded = ui.studio.viewer.selected_asset().unwrap();
            let loaded_points = loaded.points;
            let loaded_asset = loaded.version.asset;
            assert_eq!(loaded_points, expected);
            assert_ne!(before, ui.patch(), "large SOG did not repaint the viewport");
            ui.navigate(Some(egui::PointerButton::Primary));
            ui.navigate(Some(egui::PointerButton::Secondary));
            ui.navigate(None);
            eprintln!(
                "PASS Studio SOG drop {} points={} asset={loaded_asset:?} viewport navigation",
                path.display(),
                expected
            );
        }
    }
    let bad_sog = root.join("bad-ui.sog");
    fs::write(&bad_sog, b"not a sog").unwrap();
    let visible_asset = ui.studio.sampled_request.clone().unwrap().asset();
    ui.drop_path(bad_sog.clone());
    ui.until(|u| {
        u.labels
            .keys()
            .any(|text| text.contains("bad-ui.sog") && text.contains("Invalid SOG"))
    });
    assert_eq!(
        ui.studio.sampled_request.clone().unwrap().asset(),
        visible_asset
    );
    for action in ["Stop", "Cancel"] {
        let mut long = config.clone();
        long.output_dir = root.join(action);
        long.steps = 10000;
        let path = root.join(format!("{action}.json"));
        fs::write(&path, serde_json::to_vec(&long).unwrap()).unwrap();
        ui.drop_path(path);
        ui.click("Solve and train");
        let initial = ui.wait(|s| s.sample().step >= 1);
        ui.click("Pause");
        ui.until(|u| u.labels.contains_key("Paused"));
        let paused = ui.wait(|s| s.sample().step >= initial.sample().step);
        ui.click("Resume");
        let resumed = ui.wait(|s| s.sample().step > paused.sample().step);
        assert_eq!(resumed.session(), paused.session());
        assert!(resumed.sample().elapsed > paused.sample().elapsed);
        ui.click(action);
        if action == "Stop" {
            ui.until(|u| u.studio.result.is_some() && u.studio.sampled_request.is_some());
            let report = ui.studio.result.as_ref().unwrap();
            assert_eq!(report.status, Status::Stopped);
            assert!(report.step >= resumed.sample().step && report.step < long.steps);
            assert_eq!(
                report.version,
                Some(ui.studio.viewer.selected_asset().unwrap().version)
            );
            assert_eq!(report.version.unwrap().data, report.step as u64);
            assert!(long.destination().is_file());
            fs::write(
                root.join("stop-result.json"),
                serde_json::to_vec(report).unwrap(),
            )
            .unwrap();
            ui.navigate(Some(egui::PointerButton::Primary));
            ui.navigate(Some(egui::PointerButton::Secondary));
            ui.navigate(None);
            ui.click("Dismiss");
        } else {
            ui.until(|u| u.labels.keys().any(|t| t.starts_with("Cancelled")));
            assert!(!long.destination().exists());
            assert!(!long.output_dir.join("evaluation.json").exists());
            ui.click("Close");
        }
    }
    eprintln!(
        "PASS photos -> Metal live telemetry, pause, resume, stop, cancel, direct viewport orbit, pan and zoom"
    );
    Ok(())
}

/// Self-contained large-SOG drag/drop regression for both 4097-row versions and the
/// repository's 23,261-row external fixture. No external SOG paths are required.
pub fn pipeline_large_sog() -> eframe::Result {
    use std::{fs, path::PathBuf};
    let root = PathBuf::from(std::env::var_os("PENSIEVE_PIPELINE_TEST").unwrap());
    fs::create_dir_all(&root).unwrap();
    let v2 = root.join("studio-large-4097-v2.sog");
    let v3 = root.join("studio-large-4097-v3.sog");
    write_large_sog_fixture(&v2, pensieve_io::sog::SogVersion::V2);
    write_large_sog_fixture(&v3, pensieve_io::sog::SogVersion::V3);
    let toy = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/pensieve-io/tests/fixtures/sog/external-toy-cat.sog");
    let cases = [
        ("4097-v2", v2, 4097),
        ("4097-v3", v3, 4097),
        ("23261-toy-cat", toy, 23261),
    ];
    let mut ui = setup_replay();
    ui.size = egui::vec2(640., 480.);
    ui.draw(vec![]);
    for (name, path, expected) in cases {
        let before = ui.studio.sampled_request.as_ref().map(|_| ui.patch());
        let prior = ui.studio.sampled_request.as_ref().and_then(|r| r.asset());
        ui.drop_path(path.clone());
        ui.until(|u| {
            u.studio
                .load
                .as_ref()
                .is_some_and(|load| load.progress().result.is_some())
                && u.studio.viewer.selected_asset().is_some_and(|asset| {
                    asset.points == expected && prior.is_none_or(|old| asset.version.asset != old)
                })
                && u.studio
                    .sampled_request
                    .as_ref()
                    .and_then(|r| r.asset())
                    .is_some_and(|id| prior.is_none_or(|old| id != old))
        });
        let asset = ui.studio.viewer.selected_asset().unwrap();
        let loaded_points = asset.points;
        let loaded_asset = asset.version.asset;
        assert_eq!(loaded_points, expected, "{name}");
        if let Some(before) = before {
            assert_ne!(before, ui.patch(), "{name} did not repaint the viewport");
        }
        ui.navigate(Some(egui::PointerButton::Primary));
        ui.navigate(Some(egui::PointerButton::Secondary));
        ui.navigate(None);
        eprintln!(
            "PASS Studio large SOG {name} points={loaded_points} asset={loaded_asset:?} navigation"
        );
    }
    Ok(())
}

/// Studio rejects unsupported SOG versions before launching solver or export work.
pub fn pipeline_invalid() -> eframe::Result {
    use pensieve_application::pipeline::JobConfig;
    use std::{fs, path::PathBuf};
    let root = PathBuf::from(std::env::var_os("PENSIEVE_PIPELINE_TEST").unwrap());
    let path = root.join("studio-invalid.json");
    let job: JobConfig = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let mut ui = setup_replay();
    ui.size = egui::vec2(690., 440.);
    ui.draw(vec![]);
    ui.drop_path(path);
    ui.until(|u| u.labels.contains_key("Solve and train"));
    ui.click("Solve and train");
    ui.until(|u| {
        u.labels
            .keys()
            .any(|text| text.contains("unsupported SOG version 4"))
    });
    assert!(ui.studio.result.is_none());
    assert!(!job.output_dir.exists());
    eprintln!("PASS Studio rejects unsupported SOG version 4 before solver/export");
    Ok(())
}

/// The replay driver supplies a disposable HOME and a synthetic LoopMapper.
/// Launch a fresh process per case, without mutating the test runner's HOME.
pub fn pipeline_home() -> eframe::Result {
    use pensieve_application::pipeline::{JobConfig, Status};
    use std::{fs, path::PathBuf};
    let root = PathBuf::from(std::env::var_os("PENSIEVE_PIPELINE_TEST").unwrap());
    let case = std::env::var("PENSIEVE_DISCOVERY_CASE").unwrap();
    let path = root.join(format!("studio-{case}.json"));
    let job: JobConfig = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let mut ui = setup_replay();
    ui.size = egui::vec2(690., 440.);
    ui.draw(vec![]);
    ui.drop_path(root.join("positional.json"));
    ui.until(|u| u.labels.keys().any(|s| s.contains("job JSON object")));
    ui.drop_path(path);
    ui.click("Solve and train");
    let error = match case.as_str() {
        "missing" => Some("~/Projects/loopmap-local"),
        "invalid" => Some("model.safetensors"),
        "default" | "explicit" => None,
        _ => panic!("unknown discovery case"),
    };
    if error.is_none() {
        ui.until(|u| u.labels.contains_key("Confirm reconstruction and train"));
        ui.click("Confirm reconstruction and train");
    }
    if let Some(message) = error {
        ui.until(|u| {
            u.labels
                .keys()
                .any(|s| s.contains(message) && s.contains("PENSIEVE_LOOPMAP_HOME"))
        });
        assert!(!job.output_dir.exists());
        assert!(ui.studio.result.is_none());
    } else {
        ui.until(|u| u.studio.result.is_some() && u.studio.sampled_request.is_some());
        let result = ui.studio.result.as_ref().unwrap();
        assert_eq!(result.status, Status::Succeeded);
        assert_eq!(result.solver, Some("loopmap-local"));
        assert_eq!(result.export, Some(job.destination()));
        fs::write(
            root.join(format!("studio-{case}-result.json")),
            serde_json::to_vec(result).unwrap(),
        )
        .unwrap();
    }
    eprintln!("PASS Studio loopmap-local {case} and rejection of positional job");
    Ok(())
}
