//! Offscreen Metal. Only the composited destination is readable.
use super::super::{Native, setup};
use super::*;
use eframe::{App, wgpu::*};
use egui::{Id, Modifiers, PointerButton, Pos2, pos2, vec2};
use pensieve_gpu::{Handles, Source};
use pensieve_studio::input::{Owner, Text};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Debug)]
struct File(PathBuf);
impl egui::DroppedFile for File {
    fn path(&self) -> &Path {
        &self.0
    }
    fn bytes(&self) -> Result<Vec<u8>, String> {
        panic!("unexpected UI read")
    }
}

fn fixture(root: &Path) -> Arc<File> {
    let path = root.join("shell.ply");
    let mut header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n".to_owned();
    for field in
        "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 opacity f_dc_0 f_dc_1 f_dc_2"
            .split_whitespace()
    {
        header.push_str(&format!("property float {field}\n"));
    }
    let mut data = (header + "end_header\n").into_bytes();
    for value in [0f32, 0., 0., 1., 0., 0., 0., -2., -2., -2., 1., 1., 0., 0.] {
        data.extend(value.to_le_bytes());
    }
    std::fs::write(&path, data).unwrap();
    Arc::new(File(path))
}

fn button(pos: Pos2, pressed: bool) -> Event {
    button_with(pos, pressed, Modifiers::NONE)
}

fn button_with(pos: Pos2, pressed: bool, modifiers: Modifiers) -> Event {
    Event::PointerButton {
        pos,
        pressed,
        button: PointerButton::Primary,
        modifiers,
    }
}

type TextRuns = Vec<(String, egui::Color32)>;

pub(crate) struct Desktop {
    pub(crate) ctx: egui::Context,
    pub(crate) native: Native<Studio>,
    frame: eframe::Frame,
    pub(crate) size: egui::Vec2,
    dpi: f32,
    zoom: f32,
    pub(crate) labels: Vec<(String, Pos2)>,
    runs: Vec<(String, TextRuns)>,
    pub(crate) fills: Vec<(Rect, egui::Color32)>,
    pub(crate) copied: Option<String>,
    pub(crate) dots: Vec<(Pos2, egui::Color32)>,
    pub(crate) circles: Vec<(Pos2, f32)>,
    pub(crate) lines: Vec<([Pos2; 2], egui::Stroke)>,
    drop: Option<Arc<File>>,
    target: Option<Texture>,
}

impl Desktop {
    fn new(h: Handles) -> Self {
        let config = egui_wgpu::WgpuConfiguration {
            wgpu_setup: setup(&h),
            ..Default::default()
        };
        let egui_wgpu::WgpuSetup::Existing(source) = &config.wgpu_setup else {
            panic!("expected Existing")
        };
        assert_eq!(
            (
                &source.instance,
                &source.adapter,
                &source.device,
                &source.queue
            ),
            (h.instance(), h.adapter(), h.device(), h.queue())
        );
        let state = pollster::block_on(egui_wgpu::RenderState::create(
            &config,
            h.instance(),
            None,
            Default::default(),
        ))
        .unwrap();
        assert_eq!((&state.device, &state.queue), (h.device(), h.queue()));
        assert_eq!(pensieve_gpu::VIEWPORT_FORMAT, TextureFormat::Rgba8Unorm);
        let mut studio = Studio::new(h.clone(), state.renderer.clone()).unwrap();
        h.verify(studio.viewer.gpu().handles()).unwrap();
        studio.input = Some(Default::default());
        let native = Native::new(h, state.renderer.clone(), studio);
        let mut frame = eframe::Frame::_new_kittest();
        frame.wgpu_render_state = Some(state);
        let ctx = egui::Context::default();
        pensieve_ui::apply_darkroom_theme(&ctx);
        Self {
            ctx,
            native,
            frame,
            size: vec2(960., 640.),
            dpi: 1.,
            zoom: 1.,
            labels: vec![],
            runs: vec![],
            fills: vec![],
            copied: None,
            dots: vec![],
            circles: vec![],
            lines: vec![],
            drop: None,
            target: None,
        }
    }
    pub(crate) fn draw(&mut self, events: Vec<Event>) {
        let mut input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
            time: Some(self.ctx.cumulative_frame_nr() as f64 * 0.16),
            events,
            ..Default::default()
        };
        input
            .viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .native_pixels_per_point = Some(self.dpi / self.zoom);
        if let Some(file) = self.drop.take() {
            input.dropped_files.push(file);
        }
        self.native.raw_input_hook(&self.ctx, &mut input);
        let mut output = self
            .ctx
            .run_ui(input, |ui| self.native.ui(ui, &mut self.frame));
        assert_eq!(output.pixels_per_point, self.dpi);
        self.copied = output
            .platform_output
            .commands
            .iter()
            .find_map(|cmd| match cmd {
                egui::OutputCommand::CopyText(s) => Some(s.clone()),
                _ => None,
            });
        self.dots.clear();
        self.circles.clear();
        self.lines.clear();
        self.fills.clear();
        for shape in &output.shapes {
            match &shape.shape {
                egui::Shape::LineSegment { points, stroke } => self.lines.push((*points, *stroke)),
                egui::Shape::Circle(c) if c.center.y < 40. => self.dots.push((c.center, c.fill)),
                egui::Shape::Circle(c) => self.circles.push((c.center, c.radius)),
                egui::Shape::Rect(r) => self.fills.push((r.rect, r.fill)),
                // Popup frames with a shadow group the two rectangles.
                egui::Shape::Vec(parts) => {
                    self.fills.extend(parts.iter().filter_map(|s| match s {
                        egui::Shape::Rect(r) => Some((r.rect, r.fill)),
                        _ => None,
                    }))
                }
                _ => (),
            }
        }
        self.runs = output
            .shapes
            .iter()
            .filter_map(|s| {
                let egui::Shape::Text(t) = &s.shape else {
                    return None;
                };
                let job = &t.galley.job;
                Some((
                    job.text.clone(),
                    job.sections
                        .iter()
                        .map(|section| {
                            let range = &section.byte_range;
                            (
                                job.text[range.start.0..range.end.0].to_owned(),
                                section.format.color,
                            )
                        })
                        .collect(),
                ))
            })
            .collect();
        self.labels = output
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::Text(t) if s.clip_rect.contains(t.visual_bounding_rect().center()) => {
                    Some((
                        t.galley.text().to_owned(),
                        t.visual_bounding_rect().center(),
                    ))
                }
                _ => None,
            })
            .collect();
        let h = &self.native.app.owner;
        let state = self.frame.wgpu_render_state().unwrap();
        let device = h.device();
        let queue = h.queue();
        let size = [self.size.x * self.dpi, self.size.y * self.dpi].map(|v| v as u32);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: size,
            pixels_per_point: self.dpi,
        };
        if self
            .target
            .as_ref()
            .is_none_or(|t| [t.width(), t.height()] != size)
        {
            self.target = Some(device.create_texture(&TextureDescriptor {
                label: Some("shell composite"),
                size: Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: state.target_format,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                view_formats: &[],
            }));
        }
        let view = self
            .target
            .as_ref()
            .unwrap()
            .create_view(&Default::default());
        let jobs = self.ctx.tessellate(output.shapes, output.pixels_per_point);
        let mut renderer = state.renderer.write();
        if let Some((rect, ..)) = self.native.app.sampled {
            let mut images = 0;
            for job in &jobs {
                if let egui::epaint::Primitive::Mesh(m) = &job.primitive
                    && matches!(m.texture_id, egui::TextureId::User(_))
                {
                    assert!(renderer.texture(&m.texture_id).unwrap().texture.is_none());
                    assert_eq!(m.calc_bounds(), rect);
                    assert!(job.clip_rect.contains_rect(rect));
                    images += 1;
                }
            }
            assert_eq!(images, 1);
            assert_eq!(
                self.native.app.sampled_request.as_ref().unwrap().size(),
                [rect.width() * self.dpi, rect.height() * self.dpi].map(|x| x as u32)
            );
        }
        for (id, deltas) in output.textures_delta.set.drain() {
            for delta in deltas {
                renderer.update_texture(device, queue, id, &delta);
            }
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut commands = renderer.update_buffers(device, queue, &mut encoder, &jobs, &screen);
        let mut pass = encoder
            .begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            })
            .forget_lifetime();
        renderer.render(&mut pass, &jobs, &screen);
        drop(pass);
        drop(renderer);
        commands.push(encoder.finish());
        let index = queue.submit(commands);
        h.wait(Some(index)).unwrap();
        for id in output.textures_delta.free.drain() {
            state.renderer.write().free_texture(&id);
        }
    }

    pub(crate) fn snapshot(&self, name: &str) {
        let Some(root) = std::env::var_os("PENSIEVE_SHELL_CAPTURE") else {
            return;
        };
        std::fs::write(
            PathBuf::from(root).join(format!("{}-{}x-{name}.ppm", self.size.x, self.dpi)),
            self.composite_ppm(),
        )
        .unwrap();
    }
    pub(crate) fn composite_ppm(&self) -> Vec<u8> {
        let target = self.target.as_ref().unwrap();
        let mut ppm = format!("P6\n{} {}\n255\n", target.width(), target.height()).into_bytes();
        ppm.extend(self.composite_rgb());
        ppm
    }

    pub(crate) fn composite_rgb(&self) -> Vec<u8> {
        let target = self.target.as_ref().unwrap();
        let h = &self.native.app.owner;
        let pitch = (target.width() * 4).next_multiple_of(256);
        let buffer = h.device().create_buffer(&BufferDescriptor {
            label: Some("composite only"),
            size: u64::from(pitch) * u64::from(target.height()),
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = h.device().create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: None,
                },
            },
            target.size(),
        );
        let index = h.queue().submit([encoder.finish()]);
        buffer.map_async(MapMode::Read, .., |r| r.unwrap());
        h.wait(Some(index)).unwrap();
        let data = buffer.get_mapped_range(..).unwrap();
        let mut ppm = Vec::with_capacity((target.width() * target.height() * 3) as usize);
        let red = match target.format() {
            TextureFormat::Bgra8Unorm => 2,
            TextureFormat::Rgba8Unorm => 0,
            f => panic!("{f:?}"),
        };
        for row in data.chunks_exact(pitch as usize) {
            for px in row.as_chunks::<4>().0.iter().take(target.width() as usize) {
                ppm.extend([px[red], px[1], px[2 - red]]);
            }
        }
        ppm
    }

    pub(crate) fn start_drop(&mut self, path: PathBuf) {
        self.drop = Some(Arc::new(File(path)));
    }
    fn sample(&mut self) -> Rect {
        for _ in 0..12 {
            self.draw(vec![]);
            if let Some((rect, ..)) = self.native.app.sampled {
                return rect;
            }
        }
        panic!("no model sample {:?}", self.labels);
    }
    pub(crate) fn language(&mut self, language: pensieve_ui::i18n::Language) {
        self.native.app.preferences.language = language;
        self.draw(vec![]);
    }
    pub(crate) fn has(&self, text: &str) -> bool {
        self.labels.iter().any(|(label, _)| label == text)
    }
    pub(crate) fn colors(&self, text: &str) -> &[(String, egui::Color32)] {
        &self.runs.iter().find(|(name, _)| name == text).unwrap().1
    }
    pub(crate) fn open_menu(&mut self, pos: Pos2) {
        self.secondary_click(pos);
        assert!(egui::Popup::is_any_open(&self.ctx));
        self.draw(vec![]);
        assert!(pensieve_ui::scene::menu_rect(&self.ctx).is_some());
    }
    pub(crate) fn item(&self, text: &str) -> Pos2 {
        let rect = pensieve_ui::scene::menu_rect(&self.ctx).unwrap();
        self.labels
            .iter()
            .find(|(name, pos)| name == text && rect.contains(*pos))
            .unwrap_or_else(|| panic!("missing menu item {text} in {:?}", self.labels))
            .1
    }
    pub(crate) fn choose(&mut self, text: &str) {
        let pos = self.item(text);
        self.draw(vec![Event::PointerMoved(pos), button(pos, true)]);
        self.draw(vec![button(pos, false)]);
        self.draw(vec![]);
        assert!(!egui::Popup::is_any_open(&self.ctx));
    }
    pub(crate) fn label(&self, s: &str) -> Pos2 {
        self.labels
            .iter()
            .find(|(name, _)| name == s)
            .unwrap_or_else(|| panic!("missing {s} in {:?}", self.labels))
            .1
    }
    pub(crate) fn click(&mut self, p: Pos2) {
        self.draw(vec![
            Event::PointerMoved(p),
            button(p, true),
            button(p, false),
        ]);
    }
    pub(crate) fn click_with(&mut self, p: Pos2, modifiers: Modifiers) {
        self.draw(vec![
            Event::ModifiersChanged(modifiers),
            Event::PointerMoved(p),
            button_with(p, true, modifiers),
            button_with(p, false, modifiers),
        ]);
        self.draw(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    }
    fn secondary_click(&mut self, p: Pos2) {
        self.draw(vec![
            Event::PointerMoved(p),
            Event::PointerButton {
                pos: p,
                pressed: true,
                button: PointerButton::Secondary,
                modifiers: Modifiers::NONE,
            },
        ]);
        self.draw(vec![Event::PointerButton {
            pos: p,
            pressed: false,
            button: PointerButton::Secondary,
            modifiers: Modifiers::NONE,
        }]);
    }
    pub(crate) fn double_click(&mut self, p: Pos2) {
        self.draw(vec![
            Event::PointerMoved(p),
            button(p, true),
            button(p, false),
        ]);
        self.draw(vec![
            Event::PointerMoved(p),
            button(p, true),
            button(p, false),
        ]);
    }
    pub(crate) fn press(&mut self, key: Key, primary: bool) {
        let modifiers = Modifiers {
            command: primary,
            ..Default::default()
        };
        self.draw(
            [true, false]
                .map(|pressed| Event::Key {
                    key,
                    physical_key: Some(key),
                    pressed,
                    modifiers,
                    repeat: false,
                })
                .to_vec(),
        );
    }
    pub(crate) fn drop_model(&mut self, path: PathBuf) {
        self.start_drop(path);
        wait_for_load(self);
        self.draw(vec![]);
    }
    pub(crate) fn tool(&mut self, label: &str) {
        let rect = self
            .ctx
            .read_response(Id::new(("studio.tool", label)))
            .unwrap()
            .rect;
        assert!(
            Rect::from_min_size(Pos2::ZERO, self.size).contains_rect(rect),
            "{label} {rect:?}"
        );
        self.click(rect.center());
    }
    pub(crate) fn drag(&mut self, p: Pos2, q: Pos2) {
        self.draw(vec![Event::PointerMoved(p)]);
        self.draw(vec![button(p, true)]);
        self.draw(vec![Event::PointerMoved(q)]);
        self.draw(vec![button(q, false)]);
    }
    fn shell(&self) -> &Shell {
        &self.native.app.shell
    }
    fn panel(&self, id: Id) -> Rect {
        egui::containers::panel::PanelState::load(&self.ctx, id)
            .unwrap()
            .outer_rect
    }
    fn measure(&mut self, name: &str) {
        let rect = self.sample();
        let screen = Rect::from_min_size(Pos2::ZERO, self.size);
        let top = self.panel(Id::new("studio.top"));
        let bottom = self.panel(Id::new("studio.status"));
        let dock = |side: Option<usize>| self.panel(Id::new(("studio.dock", side)));
        let left = (rect.left() > 0.).then(|| dock(Some(0)));
        let right = (rect.right() < self.size.x).then(|| dock(Some(1)));
        let tray = (rect.bottom() < bottom.top()).then(|| dock(None));
        let overlay = self.shell().overlay;
        assert_eq!(top.height(), 40.);
        assert_eq!(bottom.height(), 28.);
        let mut regions = vec![top, bottom, rect];
        regions.extend([left, right, tray].into_iter().flatten());
        for (i, r) in regions.iter().enumerate() {
            assert!(r.is_positive() && screen.contains_rect(*r), "{regions:?}");
            for other in &regions[..i] {
                assert!(!r.intersect(*other).is_positive(), "{regions:?}");
            }
        }
        assert_eq!(regions.iter().map(Rect::area).sum::<f32>(), screen.area());
        let occlusion = overlay.map_or(0., |o| {
            assert!(rect.contains_rect(o));
            o.area()
        });
        let net = rect.area() - occlusion;
        assert!(net > 0.);
        println!(
            "AREA {}x{} @{} {name} top={top:?} bottom={bottom:?} left={left:?} right={right:?} drawer={tray:?} viewport={rect:?} overlay={overlay:?} subtract={occlusion} net={net}/{} ratio={:.5}%",
            self.size.x,
            self.size.y,
            self.dpi,
            screen.area(),
            net * 100. / screen.area()
        );
        self.snapshot(name);
    }

    fn empty(&mut self) {
        self.draw(vec![]);
        self.draw(vec![]);
        for (i, key) in [
            Key::Num1,
            Key::Num2,
            Key::Num3,
            Key::Num4,
            Key::Num5,
            Key::Tab,
        ]
        .into_iter()
        .enumerate()
        {
            self.press(key, false);
            assert!(matches!(
                self.native.app.input.as_ref().unwrap().deliveries[0].action,
                Some(Action::Disabled(..))
            ));
            if i < 5 {
                self.native.app.invoke_shell(MODES[i].3);
            }
            assert_eq!(self.shell().mode, Mode::Inspect);
            assert_eq!(
                self.native.app.input.as_ref().unwrap().context.mode,
                Mode::Inspect
            );
            assert!(!self.shell().chrome.focused());
        }
        self.click(self.label("Train"));
        assert_eq!(self.shell().mode, Mode::Inspect);
        self.click(self.label("Pensieve"));
        self.draw(vec![]);
        self.draw(vec![]);
        for name in [
            "Project",
            "Project actions",
            "Import model",
            "Inspect reconstruction",
            "Train photos / video",
            "Edit Run",
            "Replay Edit Script",
            "Scene diagnostics",
        ] {
            self.label(name);
        }
        if Studio::synthetic_training_available() {
            self.click(self.label("Training"));
            self.draw(vec![]);
            self.label("Configured");
            self.label("Start");
            self.label("Pensieve");
            self.label("Assets");
            assert!(self.native.app.training.is_some());
            assert_eq!(self.shell().mode, Mode::Inspect);
            assert!(self.native.app.sampled_training.is_none());
            self.click(self.label("Close"));
            assert!(self.native.app.training.is_none());
        } else {
            assert!(!self.has("Training"));
            self.press(Key::Escape, false);
            self.draw(vec![]);
            self.native
                .app
                .open_work_panel(super::super::WorkPanel::Training);
            self.draw(vec![]);
            assert_eq!(
                self.native.app.work_panel,
                Some(super::super::WorkPanel::Photos)
            );
            assert!(self.native.app.training.is_none());
            assert!(self.native.app.photos.is_some());
            self.label("Train from photos / video");
            assert!(!self.has(i18n::text("training.unavailable", Language::En).unwrap()));
            assert!(!self.has(i18n::text("training.unavailable", Language::Zh).unwrap()));
            self.click(self.label("Close"));
            assert_eq!(self.native.app.work_panel, None);
            assert!(self.native.app.training.is_none());
        }

        self.click(self.label("Pensieve"));
        self.draw(vec![]);
        self.click(self.label("Train photos / video"));
        self.draw(vec![]);
        self.label("Train from photos / video");
        self.label("Pensieve");
        self.label("Assets");
        self.click(self.label("Close"));

        self.click(self.label("Pensieve"));
        self.draw(vec![]);
        self.click(self.label("Inspect reconstruction"));
        self.draw(vec![]);
        self.label("Reconstruction");
        self.label("Pensieve");
        self.label("Assets");
        self.label("Inspect");
        self.click(self.label("Cancel"));
        println!(
            "EMPTY disabled=1,2,3,4,5,Tab commands=5 work panels=training/photos/inspection preserve top+docks and disabled admission hint"
        );
    }

    fn entries(&mut self, root: &Path) {
        self.size = vec2(1440., 900.);
        for (entry, heading, back) in [
            ("Project", "Open project", "Cancel"),
            ("Project actions", "Project directory (.pensieve)", "Back"),
            ("Train photos / video", "Train from photos / video", "Close"),
            ("Inspect reconstruction", "Reconstruction", "Cancel"),
            ("Edit Run", "Open checkpoint", "Back to viewer"),
            (
                "Replay Edit Script",
                "Optional JSON script with Run, step, instance and camera",
                "Back to viewer",
            ),
            ("Scene diagnostics", "Assets", "Back to Studio"),
            ("Import model", "Path to PLY or SOG", "Close"),
        ] {
            self.sample();
            self.click(self.label("Pensieve"));
            self.draw(vec![]);
            self.draw(vec![]);
            self.click(self.label(entry));
            self.draw(vec![]);
            self.draw(vec![]);
            self.label(heading);
            self.click(self.label(back));
            self.draw(vec![]);
            self.draw(vec![]);
            println!("ENTRY {entry} -> {heading} -> {back}");
        }
        self.sample();
        self.click(self.label("History"));
        self.draw(vec![]);
        self.click(self.label("Project history"));
        self.draw(vec![]);
        self.label("Open project");
        self.click(self.label("Cancel"));
        self.sample();
        self.click(self.label("Scene"));
        self.draw(vec![]);
        self.click(self.label("Export"));
        self.draw(vec![]);
        self.draw(vec![]);
        self.press(Key::Tab, false);
        assert!(!self.shell().chrome.focused());
        self.label("Export 3DGS model");
        let scene = self.native.app.viewer.scene_state().unwrap();
        let history = self.native.app.scene_bridge.cursor();
        let camera = self.native.app.input.as_ref().unwrap().camera();
        self.press(Key::F2, false);
        self.press(Key::Z, true);
        self.drag(self.label("#3  shell.ply"), self.label("#1  Models"));
        assert_eq!(self.shell().dialog, Dialog::Export);
        assert!(self.shell().rename.is_none());
        assert_eq!(self.native.app.scene_bridge.cursor(), history);
        assert_eq!(self.native.app.viewer.scene_state().unwrap(), scene);
        assert_eq!(self.native.app.input.as_ref().unwrap().camera(), camera);
        println!("C4/F1 export blocks F2, undo and scene drag");
        self.click(self.label("Close"));
        self.draw(vec![]);
        self.top_item("Legacy direct export");
        self.draw(vec![]);
        let ply = root.join("export.ply");
        let sog = root.join("export.sog");
        self.native.app.save_as = ply.display().to_string();
        self.native.app.save_sog_as = sog.display().to_string();
        for (label, path) in [("Export PLY", ply), ("Export SOG", sog)] {
            self.draw(vec![]);
            self.click(self.label(label));
            let started = std::time::Instant::now();
            while self.native.app.export_active() {
                assert!(started.elapsed().as_secs() < 30, "{label} timed out");
                self.draw(vec![]);
            }
            assert_eq!(
                self.native.app.export_status,
                Some("menu.export_complete"),
                "{label} failed, was cancelled or did not start"
            );
            assert!(path.exists(), "{:?}", self.native.app.export_status);
            println!("ENTRY {label} bytes={}", path.metadata().unwrap().len());
        }
        self.draw(vec![]);
        self.click(self.label("Close"));
        self.draw(vec![]);
        self.draw(vec![]);
        self.tool("Commands");
        self.draw(vec![]);
        self.draw(vec![]);
        let pos = self
            .labels
            .iter()
            .find(|(l, p)| l == "Train" && p.y > 40.)
            .unwrap()
            .1;
        self.click(pos);
        for _ in 0..4 {
            self.draw(vec![]);
        }
        assert_eq!(self.shell().mode, Mode::Train);
        if !Studio::synthetic_training_available() {
            assert_eq!(
                self.native.app.work_panel,
                Some(super::super::WorkPanel::Photos)
            );
            assert!(self.native.app.training.is_none());
            self.label("Train from photos / video");
            assert!(!self.has(i18n::text("training.unavailable", Language::En).unwrap()));
        }
        self.tool("Inspect");
        assert_eq!(self.shell().mode, Mode::Inspect);
        assert_eq!(self.native.app.work_panel, None);
        println!("ENTRY history=Project palette=Train modalTab=blocked");
    }

    fn r3_history_and_folded_search(&mut self) {
        self.native.app.project = None;
        self.native.app.shell.page = Page::History;
        self.native.app.shell.clear_filter();
        self.draw(vec![]);
        assert!(
            self.labels
                .iter()
                .any(|(label, _)| label == "No history yet")
        );
        assert!(
            self.labels
                .iter()
                .any(|(label, _)| label == "Project history")
        );
        assert!(self.labels.iter().any(|(label, _)| label == "Edit Run"));

        self.native.app.shell.filter = "history-missing".to_owned();
        self.native.app.shell.pending_filter.clear();
        self.draw(vec![]);
        assert!(
            self.labels
                .iter()
                .any(|(label, _)| label.contains("history-missing"))
        );
        assert!(
            !self
                .labels
                .iter()
                .any(|(label, _)| label == "Project history")
        );
        assert!(!self.labels.iter().any(|(label, _)| label == "Edit Run"));

        self.native.app.viewer.add_group().unwrap();
        let outer = self.native.app.viewer.selected().unwrap();
        self.native.app.viewer.add_group().unwrap();
        let inner = self.native.app.viewer.selected().unwrap();
        assert_ne!(outer, inner);
        self.native.app.shell.page = Page::Scene;
        self.native.app.shell.clear_filter();
        self.native.app.shell.collapsed_groups.insert(outer);
        self.draw(vec![]);
        let inner_name = format!("Group {}", inner.0);
        assert!(
            !self
                .labels
                .iter()
                .any(|(label, _)| label.contains(&inner_name))
        );
        assert!(self.labels.iter().any(|(label, _)| label == "▸"));

        self.native.app.shell.filter = inner_name.clone();
        self.native.app.shell.pending_filter.clear();
        self.draw(vec![]);
        assert!(
            self.labels
                .iter()
                .any(|(label, _)| label.contains(&inner_name))
        );
        assert!(self.labels.iter().any(|(label, _)| label == "▾"));
        assert!(self.native.app.shell.collapsed_groups.contains(&outer));

        self.native.app.shell.clear_filter();
        self.draw(vec![]);
        assert!(
            !self
                .labels
                .iter()
                .any(|(label, _)| label.contains(&inner_name))
        );
        assert!(self.labels.iter().any(|(label, _)| label == "▸"));
        assert!(self.native.app.shell.collapsed_groups.contains(&outer));
        let model = self
            .native
            .app
            .viewer
            .rows()
            .into_iter()
            .find(|row| {
                matches!(
                    row.node.kind,
                    pensieve_application::viewer::NodeKind::Instance(_)
                )
            })
            .unwrap()
            .id;
        self.native.app.viewer.select(model).unwrap();
        println!("R3 HISTORY empty/search-return and folded-group search expansion verified");
    }

    fn matrix(&mut self) {
        let keys = [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5];
        let selected = self.native.app.viewer.selected().unwrap();
        let camera = self.native.app.input.as_ref().unwrap().camera();
        assert_ne!(camera, pensieve_viewport::Navigation::default());
        let ids = |s: &Studio| {
            s.selections[&selected]
                .selection()
                .published(selected)
                .unwrap()
                .1
                .clone()
        };
        let confirmed = ids(&self.native.app);
        assert_eq!(confirmed.len(), 1);
        for (a, from) in MODES.iter().enumerate() {
            for (b, to) in MODES.iter().enumerate() {
                if self.native.app.active_work_panel() {
                    self.tool(from.2);
                } else {
                    self.press(keys[a], false);
                }
                assert_eq!(self.shell().mode, from.0);
                if a == 4 && !self.shell().playing {
                    self.press(Key::Space, false);
                }
                assert_eq!(self.shell().playing, a == 4);
                let frame = self.shell().playhead;
                if self.native.app.active_work_panel() {
                    self.tool(to.2);
                } else {
                    self.press(keys[b], false);
                }
                let redirects_to_photos =
                    to.0 == Mode::Train && !Studio::synthetic_training_available();
                if redirects_to_photos {
                    self.draw(vec![]);
                } else {
                    self.sample();
                }
                assert_eq!(self.shell().mode, to.0);
                assert_eq!(self.shell().playing, a == 4 && b == 4);
                if a == 4 && b != 4 {
                    assert!(frame > 0.);
                    assert_eq!(frame, self.shell().playhead);
                }
                let studio = &self.native.app;
                assert_eq!(studio.viewer.selected(), Some(selected));
                assert_eq!(ids(studio), confirmed);
                if redirects_to_photos {
                    assert_eq!(studio.work_panel, Some(super::super::WorkPanel::Photos));
                    assert!(studio.training.is_none());
                    assert_eq!(studio.input.as_ref().unwrap().camera(), camera);
                } else {
                    assert_eq!(
                        studio.sampled_request.as_ref().unwrap().navigation(),
                        camera
                    );
                }
                assert_eq!(studio.input.as_ref().unwrap().context.mode, to.0);
                println!(
                    "MODE {}x{} @{} {} -> {} camera=preserved selected={confirmed:?} playing={} frame={}",
                    self.size.x,
                    self.size.y,
                    self.dpi,
                    from.2,
                    to.2,
                    self.shell().playing,
                    self.shell().playhead
                );
            }
        }
        if self.native.app.active_work_panel() {
            self.tool("Inspect");
        } else {
            self.press(Key::Num1, false);
        }
    }

    fn zoom_and_resize(&mut self) {
        let rect = self.sample();
        self.drag(rect.left_center(), rect.left_center() + vec2(48.5, 0.));
        self.drag(rect.right_center(), rect.right_center() - vec2(26.5, 0.));
        let resized = self.sample();
        assert_eq!((resized.left(), resized.right()), (288.5, 1137.5));
        self.tool("Inspector");
        self.sample();
        let saved = self.shell().chrome.layout;
        self.tool("Focus");
        self.sample();
        self.zoom = 2.;
        self.ctx.set_zoom_factor(self.zoom);
        self.size = vec2(720., 450.);
        self.dpi = 4.;
        self.draw(vec![]);
        assert_eq!(
            self.sample(),
            Rect::from_min_max(pos2(0., 40.), pos2(720., 422.))
        );
        self.press(Key::Tab, false);
        self.draw(vec![]);
        assert_eq!(self.shell().chrome.layout, saved);
        self.zoom = 1.;
        self.ctx.set_zoom_factor(self.zoom);
        self.size = vec2(1440., 900.);
        self.dpi = 2.;
        self.draw(vec![]);
        let returned = self.sample();
        assert_eq!((returned.left(), returned.right()), (288.5, 1440.));
        self.tool("Inspector");
        assert_eq!(self.sample(), resized);
        self.size = vec2(960., 640.);
        let rect = self.sample();
        self.drag(rect.left_center(), pos2(520., 200.));
        let max = self.sample();
        assert_eq!(max.left(), 307.);
        self.drag(max.left_center(), pos2(10., 250.));
        assert_eq!(self.sample().left(), 180.);
        println!(
            "ZOOM 1->2->1 half-point restore={resized:?} collapsed-right={returned:?} 960 left clamp=180..307"
        );
    }

    fn layout(&mut self) {
        let w = self.size.x;
        let h = self.size.y;
        let narrow = w < 960.;
        let (l, r) = if narrow {
            (0., 0.)
        } else if w < 1440. {
            (240., 252.)
        } else {
            (240., 276.)
        };
        let rect = self.sample();
        assert_eq!(rect, Rect::from_min_max(pos2(l, 40.), pos2(w - r, h - 28.)));
        self.measure("default");
        self.tool("Train");
        assert_eq!(self.shell().mode, Mode::Train);
        self.tool("Inspect");
        assert_eq!(self.shell().mode, Mode::Inspect);
        self.tool("Tasks");
        assert!(self.shell().chrome.layout.tray.open);
        self.tool("Timeline");
        assert_eq!(self.shell().chrome.layout.tray.tab, Drawer::Timeline);
        self.tool("Timeline");
        assert!(!self.shell().chrome.layout.tray.open);
        self.sample();
        if narrow {
            self.tool("Navigation");
            self.measure("left");
            assert_eq!(self.shell().overlay.unwrap().width(), 240.);
            self.tool("Inspector");
            self.measure("right");
            assert_eq!(self.shell().overlay.unwrap().width(), 260.);
            self.press(Key::Escape, false);
            assert!(self.shell().overlay.is_none());
            self.tool("Navigation");
            self.sample();
            self.click(rect.center());
            assert!(self.shell().overlay.is_none());
            self.tool("Navigation");
            self.sample();
        } else {
            self.drag(rect.left_center(), rect.left_center() + vec2(22., 0.));
            self.drag(rect.right_center(), rect.right_center() - vec2(18., 0.));
            let adjusted = self.sample();
            assert_eq!(adjusted.left(), l + 22.);
            assert_eq!(adjusted.right(), w - r - 18.);
        }
        let filter = Id::new("studio.filter");
        self.click(self.label("Filter scene"));
        self.draw(vec![]);
        assert_eq!(self.ctx.memory(|m| m.focused()), Some(filter));
        assert!(self.ctx.text_edit_focused());
        self.press(Key::Tab, false);
        let d = &self.native.app.input.as_ref().unwrap().deliveries[0];
        assert_eq!(d.owner, Owner::Text(Text::Search { nonempty: false }));
        assert!(d.forwarded);
        self.draw(vec![]);
        let next = self.ctx.memory(|m| m.focused()).unwrap();
        assert_ne!(filter, next);
        assert!(!self.shell().chrome.focused());
        if narrow && self.shell().overlay.is_some() {
            self.press(Key::Escape, false);
        }
        self.press(Key::T, true);
        assert_eq!(self.shell().chrome.layout.tray.tab, Drawer::Timeline);
        self.press(Key::D, true);
        assert_eq!(self.shell().chrome.layout.tray.tab, Drawer::Histogram);
        assert!(self.shell().chrome.layout.tray.open);
        self.press(Key::D, true);
        assert!(!self.shell().chrome.layout.tray.open);
        self.press(Key::T, true);
        let initial = self.sample();
        assert_eq!(
            h - 28. - initial.bottom(),
            if narrow {
                150.
            } else if w < 1440. {
                152.
            } else {
                200.
            }
        );
        self.drag(initial.center_bottom(), pos2(initial.center().x, 44.));
        let max = self.sample();
        assert_eq!(h - 28. - max.bottom(), (h * 0.42).min(320.).floor());
        self.drag(max.center_bottom(), pos2(max.center().x, h - 30.));
        let min = self.sample();
        assert_eq!(h - 28. - min.bottom(), 130.);
        self.drag(min.center_bottom(), min.center_bottom() - vec2(41., 41.));
        let adjusted = self.sample();
        assert_eq!(h - 28. - adjusted.bottom(), 171.);
        if narrow {
            self.tool("Navigation");
            self.sample();
        }
        let saved = self.shell().chrome.layout;
        self.measure("adjusted");
        self.press(Key::Tab, false);
        assert!(self.shell().chrome.focused());
        self.draw(vec![]);
        self.measure("focus");
        assert_eq!(
            self.shell().center.unwrap(),
            Rect::from_min_max(pos2(0., 40.), pos2(w, h - 28.))
        );
        assert!(self.shell().overlay.is_none());
        self.press(Key::Tab, false);
        self.draw(vec![]);
        assert_eq!(self.sample(), adjusted);
        assert_eq!(self.shell().chrome.layout, saved);
        self.press(Key::Tab, false);
        self.press(Key::D, true);
        assert!(!self.shell().chrome.focused());
        assert_eq!(self.shell().chrome.layout.tray.tab, Drawer::Histogram);
        assert!(self.shell().chrome.layout.tray.open);
        self.press(Key::D, true);
        self.press(Key::Tab, false);
        self.press(Key::Tab, false);
        assert!(!self.shell().chrome.layout.tray.open);
        println!(
            "LAYOUT {w}x{h} @{} focus={filter:?}->{next:?} textTab=forwarded zen=restored drawer=exclusive saved={saved:?}",
            self.dpi
        );
        self.native.app.shell.chrome = Chrome::default();
        self.draw(vec![]);
    }
}

fn wait_for_load(d: &mut Desktop) {
    let start = std::time::Instant::now();
    loop {
        d.draw(vec![]);
        if d.native
            .app
            .load
            .as_ref()
            .is_some_and(|load| load.progress().result.is_some())
        {
            d.draw(vec![]);
            return;
        }
        assert!(start.elapsed() < std::time::Duration::from_secs(30));
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

fn scene_label(d: &Desktop, id: pensieve_application::viewer::SceneNodeId) -> String {
    let row = d
        .native
        .app
        .viewer
        .rows()
        .into_iter()
        .find(|row| row.id == id)
        .unwrap();
    format!("#{}  {}", id.0, row.name)
}

impl Desktop {
    fn check_navigation(&mut self, p: Pos2) {
        let before = self.native.app.input.as_ref().unwrap().camera();
        self.drag(p, p + vec2(50., 30.));
        assert_ne!(self.native.app.input.as_ref().unwrap().camera(), before);
        for pressed in [true, false] {
            self.draw(vec![
                Event::PointerMoved(p),
                Event::PointerButton {
                    pos: p,
                    button: PointerButton::Secondary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ]);
            assert_eq!(self.native.app.input.as_ref().unwrap().flying(), pressed);
        }
    }
}

/// Real Native<Studio> frame-level coverage for scene targets and menus.
/// This is called by the standalone integration target as well as retained in
/// the shell regression binary so the same Metal fixture exercises both paths.
pub(crate) fn exercise_scene_multiselect(check: impl FnOnce(&mut Desktop, &str, &str, Pos2)) {
    let source = pollster::block_on(Source::request(Backends::METAL)).unwrap();
    let h = pollster::block_on(source.open()).unwrap();
    let mut d = Desktop::new(h.clone());
    let root = tempfile::tempdir().unwrap();
    d.drop = Some(fixture(root.path()));
    wait_for_load(&mut d);

    d.size = vec2(1280., 800.);
    // Build an outer group, a child and a sibling beneath Models.
    let root_id = d.native.app.viewer.rows()[0].id;
    d.native.app.viewer.select(root_id).unwrap();
    d.native.app.viewer.add_group().unwrap();
    d.native
        .app
        .targets
        .adopt_viewer_selection(&d.native.app.viewer);
    d.native.app.viewer.add_group().unwrap();
    d.native
        .app
        .targets
        .adopt_viewer_selection(&d.native.app.viewer);
    d.draw(vec![]);

    let rows = d.native.app.viewer.rows();
    let model = rows
        .iter()
        .find(|row| {
            matches!(
                row.node.kind,
                pensieve_application::viewer::NodeKind::Instance(_)
            )
        })
        .unwrap()
        .id;
    let groups: Vec<_> = rows
        .iter()
        .filter(|row| matches!(row.node.kind, pensieve_application::viewer::NodeKind::Group))
        .map(|row| row.id)
        .filter(|id| id.0 > 2)
        .collect();
    assert_eq!(groups.len(), 2);
    d.native.app.viewer.select(root_id).unwrap();
    d.native.app.viewer.add_group().unwrap();
    let sibling = d.native.app.viewer.selected().unwrap();
    d.native
        .app
        .targets
        .adopt_viewer_selection(&d.native.app.viewer);
    d.draw(vec![]);
    let version = d.native.app.viewer.target(model).unwrap().expected;
    let other = d.native.app.viewer.instantiate(version, sibling).unwrap();
    // The fixture was built outside Studio history. Treat that complete graph
    // as the baseline for the selection and menu isolation assertions below.
    assert_eq!(d.native.app.scene_bridge.undo_len(), 1);
    d.native.app.scene_bridge = Default::default();
    let other_label = scene_label(&d, other);
    d.draw(vec![]);
    let sibling_label = scene_label(&d, sibling);
    let root_label = scene_label(&d, root_id);
    let first_group = groups[0];
    let second_group = groups[1];
    let model_label = scene_label(&d, model);
    let first_group_label = scene_label(&d, first_group);
    let second_group_label = scene_label(&d, second_group);
    d.label(&model_label);
    d.label(&first_group_label);
    d.label(&second_group_label);

    let versions = d.native.app.viewer.versions().len();
    let original = d.native.app.viewer.project().unwrap().clone();
    d.click(d.label(&model_label));
    assert_eq!(d.native.app.targets.selected().len(), 1);
    assert!(d.native.app.targets.selected().contains(&model));
    d.click_with(
        d.label(&second_group_label),
        Modifiers {
            shift: true,
            ..Modifiers::NONE
        },
    );
    let selected = d.native.app.targets.selected();
    assert!(selected.contains(&model));
    assert!(selected.contains(&first_group));
    assert!(selected.contains(&second_group));
    assert_eq!(selected.len(), 3);
    d.click(d.label(&model_label));
    d.click_with(
        d.label(&first_group_label),
        Modifiers {
            command: true,
            ..Modifiers::NONE
        },
    );
    assert_eq!(d.native.app.targets.selected().len(), 2);
    assert!(d.native.app.targets.selected().contains(&model));
    assert!(d.native.app.targets.selected().contains(&first_group));
    d.click_with(
        d.label(&first_group_label),
        Modifiers {
            command: true,
            ..Modifiers::NONE
        },
    );
    assert_eq!(d.native.app.targets.selected().len(), 1);
    assert!(d.native.app.targets.selected().contains(&model));
    assert_eq!(d.native.app.viewer.project(), Some(&original));
    d.native.app.viewer.set_node_visible(model, false).unwrap();
    d.draw(vec![]);
    d.click(d.label(&model_label));
    assert!(d.native.app.targets.selected().contains(&model));
    assert!(
        !d.native
            .app
            .viewer
            .rows()
            .into_iter()
            .find(|r| r.id == model)
            .unwrap()
            .effective
    );
    let before = d.native.app.viewer.project().unwrap().clone();

    // Empty tree space clears all targets and switches the inspector to overview.
    let blank = pos2(20., 580.);
    d.click(blank);
    assert!(d.native.app.targets.selected().is_empty());
    d.label("Scene overview");

    // Double-clicking the name edits it without moving the camera.
    d.click(d.label(&model_label));
    let viewport = d.sample();
    d.drag(viewport.center(), viewport.center() + vec2(32., 12.));
    let before_focus = d.native.app.input.as_ref().unwrap().camera();
    assert_ne!(before_focus, pensieve_viewport::Navigation::default());
    d.double_click(d.label(&model_label));
    assert!(d.shell().rename.is_some());
    assert_eq!(d.native.app.input.as_ref().unwrap().camera(), before_focus);
    d.draw(vec![]);
    let projection = d.native.app.input.as_ref().unwrap().projection();
    for key in [Key::F, Key::Home, Key::Num5] {
        assert!(d.ctx.text_edit_focused());
        if key == Key::Num5 {
            d.native.record_five(0x57);
        }
        d.press(key, false);
        let dispatch = d.native.app.input.as_ref().unwrap();
        assert!(
            dispatch
                .deliveries
                .iter()
                .any(|event| event.owner == Owner::Text(Text::Rename))
        );
        assert!(
            dispatch
                .deliveries
                .iter()
                .all(|event| event.action.is_none())
        );
        assert_eq!(dispatch.camera(), before_focus);
        assert_eq!(dispatch.projection(), projection);
        assert!(d.shell().rename.is_some());
    }
    let rename = d.shell().rename.clone();
    d.press(Key::E, true);
    assert!(d.native.app.export.is_none());
    assert_eq!(d.shell().rename, rename);
    assert!(d.ctx.text_edit_focused());
    assert!(
        d.native
            .app
            .input
            .as_ref()
            .unwrap()
            .deliveries
            .iter()
            .any(|e| e.owner == Owner::Text(Text::Rename))
    );
    println!("C4/F1 inline rename owns primary E");
    d.press(Key::Escape, false);
    d.draw(vec![]);
    assert!(d.shell().rename.is_none());

    // The row's ID prefix is outside the editable name. Focus preserves the
    // one-point fixture's sampled yaw and pitch rather than resetting them.
    d.double_click(d.label(&model_label) - vec2(30., 0.));
    assert!(d.shell().rename.is_none());
    assert_eq!(d.native.app.input.as_ref().unwrap().camera(), before_focus);
    d.open_menu(d.label(&model_label));
    d.choose("Focus");
    assert_eq!(d.native.app.input.as_ref().unwrap().camera(), before_focus);
    // Make an ignored double-click observable even with this degenerate fixture.
    d.draw(vec![
        Event::PointerMoved(viewport.center()),
        Event::Zoom(2.),
    ]);
    assert_ne!(d.native.app.input.as_ref().unwrap().camera(), before_focus);
    d.double_click(d.label(&model_label) - vec2(30., 0.));
    assert!(d.shell().rename.is_none());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while d.native.app.input.as_ref().unwrap().camera() != before_focus
        && std::time::Instant::now() < deadline
    {
        d.draw(vec![]);
    }
    assert_eq!(d.native.app.input.as_ref().unwrap().camera(), before_focus);
    println!(
        "LEFT-05 name rename owns F/Home/Numpad5, LEFT-03 ID prefix refocus after zoom and menu focus"
    );

    // Multi-selection is preserved when the selected row opens its menu.
    d.click(d.label(&model_label));
    d.click_with(
        d.label(&first_group_label),
        Modifiers {
            command: true,
            ..Modifiers::NONE
        },
    );
    let selection = d.native.app.targets.selected().clone();
    d.label("2 nodes selected");
    d.open_menu(d.label(&model_label));
    assert_eq!(*d.native.app.targets.selected(), selection);
    d.press(Key::Escape, false);
    assert!(!egui::Popup::is_any_open(&d.ctx));
    assert_eq!(*d.native.app.targets.selected(), selection);
    println!(
        "LEFT-03 single, command add/remove, Shift, hidden model, clear, double focus, context multi preserved"
    );

    let shift = Modifiers {
        shift: true,
        ..Default::default()
    };
    let y = d.label(&first_group_label).y;
    let arrow = d
        .labels
        .iter()
        .find(|(name, p)| name == "▾" && (p.y - y).abs() < 9.)
        .unwrap()
        .1;
    d.click(arrow);
    d.draw(vec![]);
    assert!(!d.has(&second_group_label));
    d.click(d.label(&first_group_label));
    d.click_with(d.label(&sibling_label), shift);
    assert_eq!(
        *d.native.app.targets.selected(),
        BTreeSet::from([first_group, sibling])
    );
    d.click(d.label("Filter scene"));
    d.draw(vec![Event::Text("rou".into())]);
    assert!(d.has(&model_label));
    d.draw(vec![]);
    assert!(d.has(&second_group_label) && !d.has(&model_label));
    d.click(d.label(&root_label));
    d.click_with(d.label(&first_group_label), shift);
    assert_eq!(
        *d.native.app.targets.selected(),
        BTreeSet::from([root_id, first_group])
    );
    assert!(d.shell().collapsed_groups.contains(&first_group));
    let normal = egui::Color32::from_rgb(230, 232, 236);
    assert_eq!(
        d.colors(&first_group_label),
        &[
            (format!("#{}  G", first_group.0), normal),
            ("rou".into(), theme::FOCUS),
            (format!("p {}", first_group.0), normal)
        ]
    );
    d.click(d.label("×"));
    d.draw(vec![]);
    assert!(!d.has(&second_group_label));
    println!(
        "P0-2 P2-1 fold and debounced search select only visible rows, FOCUS covers rou alone"
    );

    check(&mut d, &model_label, &other_label, blank);
    assert!(d.shell().collapsed_groups.is_empty() && d.has(&second_group_label));
    for key in [true, false] {
        if key {
            d.press(Key::Tab, false);
        } else {
            d.tool("Navigation");
        }
        for _ in 0..3 {
            d.draw(vec![]);
        }
        assert!(d.shell().scene_rect.is_none());
        d.check_navigation(pos2(120., 300.));
        if key {
            d.press(Key::Tab, false);
        } else {
            d.tool("Navigation");
        }
        for _ in 0..3 {
            d.draw(vec![]);
        }
        assert!(d.shell().scene_rect.is_some());
    }
    println!("P0-3 Zen and collapsed Navigation restore x=120 Orbit and temporary Fly");
    d.click(d.shell().vram.capsule_rect.unwrap().center());
    d.draw(vec![]);
    assert!(d.shell().vram.open);
    // The menu overlaps the viewport. An item or outside capsule click
    // must not toggle TOP-09, move the camera or leak the press to Fly.
    let edge = pos2(210., d.label(&model_label).y);
    d.open_menu(edge);
    let camera = d.native.app.input.as_ref().unwrap().camera();
    assert!(d.item("Merge selected").x > d.shell().scene_rect.unwrap().right());
    d.choose("Merge selected");
    assert!(d.shell().vram.open && !d.native.app.input.as_ref().unwrap().flying());
    assert_eq!(d.native.app.input.as_ref().unwrap().camera(), camera);
    d.open_menu(edge);
    d.click(d.shell().vram.capsule_rect.unwrap().center());
    assert!(d.shell().vram.open && !egui::Popup::is_any_open(&d.ctx));
    d.native.app.input.as_mut().unwrap().set_fly(true);
    d.open_menu(d.label(&model_label));
    d.press(Key::Escape, false);
    assert!(!egui::Popup::is_any_open(&d.ctx));
    assert!(d.shell().vram.open && d.native.app.input.as_ref().unwrap().flying());
    d.press(Key::Escape, false);
    assert!(!d.shell().vram.open && d.native.app.input.as_ref().unwrap().flying());
    d.press(Key::Escape, false);
    assert!(!d.native.app.input.as_ref().unwrap().flying());
    println!("P0-4 Esc dismisses only scene menu then TOP-09 then Fly");
    let ctx = &d.native.app.input.as_ref().unwrap().context;
    assert!(!ctx.can_undo && !ctx.can_redo);
    assert!(d.native.app.project.is_none() && d.native.app.editor.is_none());
    assert_eq!(d.native.app.viewer.project(), Some(&before));
    assert_eq!(d.native.app.viewer.versions().len(), versions);
    println!(
        "LEFT-03 unchanged Project graph, version count, no editor or save session, undo/redo unavailable"
    );

    d.native.app.input.as_mut().unwrap().context.read_only = true;
    d.click(d.label(&model_label));
    d.click_with(d.label(&other_label), Modifiers::COMMAND);
    for item in [
        "New group",
        "Duplicate",
        "Rename",
        "Merge selected",
        "Delete  ·  Del",
    ] {
        d.open_menu(d.label(&model_label));
        d.choose(item);
        assert_eq!(d.native.app.viewer.project(), Some(&before));
        assert_eq!(d.shell().dialog, Dialog::None);
        assert!(d.native.app.notice.is_none());
    }
    for item in ["New group", "Import model"] {
        d.open_menu(blank);
        d.choose(item);
        assert_eq!(d.native.app.viewer.project(), Some(&before));
        assert_eq!(d.shell().dialog, Dialog::None);
    }
    for (item, folded) in [("Collapse all", true), ("Expand all", false)] {
        d.open_menu(blank);
        d.choose(item);
        assert_eq!(d.shell().collapsed_groups.contains(&first_group), folded);
    }
    d.drag(viewport.center(), viewport.center() + vec2(60., 30.));
    let before_menu_focus = d.native.app.input.as_ref().unwrap().camera();
    assert_ne!(before_menu_focus, pensieve_viewport::Navigation::default());
    d.open_menu(d.label(&model_label));
    d.choose("Focus");
    assert_eq!(
        d.native.app.input.as_ref().unwrap().camera(),
        before_menu_focus
    );
    d.open_menu(d.label(&model_label));
    d.choose("Export selected");
    assert_eq!(d.shell().dialog, Dialog::Export);
    d.click(d.label("Close"));
    d.draw(vec![]);
    println!("P1-2 read-only rejects five writes + import, allows Focus, Export and folds");
    d.native.app.input.as_mut().unwrap().context.read_only = false;
    d.native.app.viewer.set_node_visible(model, true).unwrap();
    d.draw(vec![]);
    let before_merge = d.native.app.viewer.project().unwrap().clone();
    d.click(d.label(&model_label));
    d.click_with(d.label(&other_label), Modifiers::COMMAND);
    assert_eq!(d.native.app.targets.selected().len(), 2);
    assert!(d.native.app.targets.selected().contains(&model));
    assert!(d.native.app.targets.selected().contains(&other));
    d.open_menu(d.label(&model_label));
    d.choose("Merge selected");
    let merged_node = d.native.app.viewer.selected().unwrap();
    assert!(d.native.app.notice.is_none());
    assert!(d.native.app.error.is_none());
    assert_ne!(d.native.app.viewer.project(), Some(&before_merge));
    assert!(
        !d.native
            .app
            .viewer
            .project()
            .unwrap()
            .nodes()
            .contains_key(&model)
    );
    assert!(
        !d.native
            .app
            .viewer
            .project()
            .unwrap()
            .nodes()
            .contains_key(&other)
    );
    d.press(Key::Z, true);
    assert!(d.native.app.error.is_none());
    assert_eq!(d.native.app.viewer.project(), Some(&before_merge));
    assert!(
        d.native
            .app
            .viewer
            .project()
            .unwrap()
            .nodes()
            .contains_key(&model)
    );
    assert!(
        d.native
            .app
            .viewer
            .project()
            .unwrap()
            .nodes()
            .contains_key(&other)
    );
    assert!(
        !d.native
            .app
            .viewer
            .project()
            .unwrap()
            .nodes()
            .contains_key(&merged_node)
    );
    println!("P1-1 two model instances execute MergeSelected and Cmd+Z restores both nodes");
    d.click(d.label(&first_group_label));
    d.click_with(d.label(&second_group_label), shift);
    d.open_menu(d.label(&first_group_label));
    d.choose("Delete  ·  Del");
    assert!(!d.has(&first_group_label) && !d.has(&second_group_label) && d.has(&sibling_label));
    assert!(d.native.app.targets.selected().is_empty() && d.native.app.viewer.selected().is_none());
    assert!(d.native.app.error.is_none());
    println!("P1-2 selected parent + child removed via Delete, sibling intact");
    d.open_menu(d.label(&sibling_label));
    d.choose("New group");
    let created = d.native.app.viewer.selected().unwrap();
    assert_eq!(
        d.native.app.viewer.project().unwrap().nodes()[&created].parent,
        Some(sibling)
    );
    assert!(d.native.app.scene_draft().is_some());
    d.press(Key::Escape, false);
    d.draw(vec![]);
    d.click(d.label(&sibling_label));
    d.click_with(d.label(&scene_label(&d, created)), Modifiers::COMMAND);
    let graph = d.native.app.viewer.project().unwrap().clone();
    d.open_menu(d.label(&sibling_label));
    assert_eq!(
        *d.native.app.targets.selected(),
        BTreeSet::from([sibling, created])
    );
    // The following job frame consumes the error to open its diagnostics.
    d.click(d.item("Delete  ·  Del"));
    assert!(
        d.native
            .app
            .error
            .as_deref()
            .is_some_and(|s| s.contains("Referenced"))
    );
    d.draw(vec![]);
    assert_eq!(d.native.app.viewer.project(), Some(&graph));
    println!(
        "P1-2 New group works, unselected descendant blocks entire delete before any mutation"
    );
    drop(d);
    h.wait(None).unwrap();
}

pub(super) fn exercise_unify_training_entry() {
    if Studio::synthetic_training_available() {
        return;
    }
    let source = pollster::block_on(Source::request(Backends::METAL)).unwrap();
    let h = pollster::block_on(source.open()).unwrap();
    assert_eq!(h.adapter().get_info().backend, Backend::Metal);
    let mut d = Desktop::new(h.clone());
    let cpu = d.native.app.assets.cpu_ledger().clone();
    let gpu = d.native.app.viewer.gpu().ledger().clone();
    let root = tempfile::tempdir().unwrap();
    d.scene_fixture(root.path());
    d.size = vec2(1440., 1200.);
    d.sample();

    let unavailable_en = i18n::text("training.unavailable", Language::En).unwrap();
    let unavailable_zh = i18n::text("training.unavailable", Language::Zh).unwrap();

    for language in [Language::En, Language::Zh] {
        d.language(language);
        d.draw(vec![]);
        let photos_menu = i18n::text("menu.photos", language).unwrap();
        let training_menu = i18n::text("menu.training", language).unwrap();
        let close_label = i18n::text("photos.close", language).unwrap();
        let solve_label = i18n::text("photos.solve", language).unwrap();

        // Brand menu omits duplicate synthetic menu.training and opens WorkPanel::Photos via menu.photos.
        d.main_menu();
        let popup = d.shell().popup_rect(&d.ctx).expect("main menu popup");
        assert!(
            !d.labels
                .iter()
                .any(|(label, pos)| label == training_menu && popup.contains(*pos)),
            "menu.training must be hidden in default build ({language:?})"
        );
        let photos_pos = d
            .labels
            .iter()
            .find(|(label, pos)| label == photos_menu && popup.contains(*pos))
            .expect("menu.photos must be visible in brand menu")
            .1;
        d.click(photos_pos);
        d.draw(vec![]);
        assert_eq!(
            d.native.app.work_panel,
            Some(super::super::WorkPanel::Photos)
        );
        assert!(d.native.app.photos.is_some());
        assert!(d.native.app.training.is_none());
        d.label(solve_label);
        assert!(!d.has(unavailable_en));
        assert!(!d.has(unavailable_zh));
        d.click(d.label(close_label));
        d.draw(vec![]);
        assert_eq!(d.native.app.work_panel, None);

        // Switching to Mode::Train opens WorkPanel::Photos directly and never synthetic Training.
        d.press(Key::Num4, false);
        d.draw(vec![]);
        assert_eq!(d.shell().mode, Mode::Train);
        assert_eq!(
            d.native.app.work_panel,
            Some(super::super::WorkPanel::Photos)
        );
        assert!(d.native.app.photos.is_some());
        assert!(d.native.app.training.is_none());
        d.label(solve_label);
        assert!(!d.has(unavailable_en));
        assert!(!d.has(unavailable_zh));

        // Closing the work panel keeps Mode::Train; right sidebar exposes menu.photos without menu.training.
        d.click(d.label(close_label));
        d.draw(vec![]);
        assert_eq!(d.shell().mode, Mode::Train);
        assert_eq!(d.native.app.work_panel, None);
        let right_dock = d.panel(Id::new(("studio.dock", Some(1usize))));
        assert!(
            d.labels
                .iter()
                .any(|(label, pos)| label == photos_menu && right_dock.contains(*pos)),
            "Mode::Train sidebar must expose menu.photos ({language:?})"
        );
        let expected_training_labels_in_dock = usize::from(language == Language::Zh);
        let actual_training_labels_in_dock = d
            .labels
            .iter()
            .filter(|(label, pos)| label == training_menu && right_dock.contains(*pos))
            .count();
        assert_eq!(
            actual_training_labels_in_dock, expected_training_labels_in_dock,
            "Mode::Train sidebar must not render duplicate menu.training button ({language:?})"
        );

        // Direct open_work_panel(WorkPanel::Training) redirects to WorkPanel::Photos.
        d.native
            .app
            .open_work_panel(super::super::WorkPanel::Training);
        d.draw(vec![]);
        assert_eq!(
            d.native.app.work_panel,
            Some(super::super::WorkPanel::Photos)
        );
        assert!(d.native.app.photos.is_some());
        assert!(d.native.app.training.is_none());
        d.label(solve_label);
        assert!(!d.has(unavailable_en));
        assert!(!d.has(unavailable_zh));

        // Switching back to Inspect closes WorkPanel::Photos cleanly.
        d.native.app.execute_shell_for_test(Command::Inspect);
        d.draw(vec![]);
        assert_eq!(d.shell().mode, Mode::Inspect);
        assert_eq!(d.native.app.work_panel, None);
    }

    drop(d);
    h.wait(None).unwrap();
    let (host, gpu) = (cpu.snapshot(), gpu.snapshot());
    assert_eq!(
        (host.active, host.reserved, gpu.active, gpu.reserved),
        (0, 0, 0, 0)
    );
}

pub(super) fn exercise() {
    let source = pollster::block_on(Source::request(Backends::METAL)).unwrap();
    let h = pollster::block_on(source.open()).unwrap();
    assert_eq!(h.adapter().get_info().backend, Backend::Metal);
    let mut d = Desktop::new(h.clone());
    let cpu = d.native.app.assets.cpu_ledger().clone();
    let gpu = d.native.app.viewer.gpu().ledger().clone();
    d.empty();
    let root = tempfile::tempdir().unwrap();
    d.drop = Some(fixture(root.path()));
    d.draw(vec![]);
    let start = std::time::Instant::now();
    while d
        .native
        .app
        .load
        .as_ref()
        .unwrap()
        .progress()
        .result
        .is_none()
    {
        assert!(start.elapsed().as_secs() < 30);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    d.entries(root.path());
    d.r3_history_and_folded_search();
    let rect = d.sample();
    d.drag(rect.center(), rect.center() + vec2(15., 0.));
    d.press(Key::Num2, false);
    d.sample();
    d.draw(vec![]);
    d.click(rect.center());
    d.sample();
    let p = rect.center() + vec2(30., 10.);
    d.draw(vec![Event::PointerMoved(p), button(p, true)]);
    assert_eq!(
        d.native.app.input.as_ref().unwrap().capture,
        Some(pensieve_studio::input::Capture::Stroke)
    );
    d.native.app.execute_shell(Command::Inspect);
    assert_eq!(d.native.app.input.as_ref().unwrap().capture, None);
    d.draw(vec![button(p, false)]);
    println!("STROKE cancelled on leave Clean");
    for (w, height) in [(959., 640.), (960., 640.), (1280., 720.), (1440., 900.)] {
        for dpi in [1., 2.] {
            d.size = vec2(w, height);
            d.dpi = dpi;
            d.layout();
            d.matrix();
        }
    }
    d.zoom_and_resize();
    assert!(d.native.app.completed() > 200);
    drop(d);
    h.wait(None).unwrap();
    let (host, gpu) = (cpu.snapshot(), gpu.snapshot());
    println!("SHELL METAL Existing native texture single mesh host={host:?} gpu={gpu:?}");
    assert!(host.peak_active > 0 && gpu.peak_active > 0);
    assert_eq!(
        (host.active, host.reserved, gpu.active, gpu.reserved),
        (0, 0, 0, 0)
    );
}

impl Desktop {
    pub(crate) fn main_menu(&mut self) {
        let p = self.label("Pensieve");
        self.draw(vec![Event::PointerMoved(p)]);
        assert!(
            self.fills
                .iter()
                .any(|(r, c)| r.contains(p) && *c == egui::Color32::from_rgb(39, 42, 48))
        );
        self.click(p);
        assert!(egui::Popup::is_any_open(&self.ctx));
        self.draw(vec![]);
        let r = self.shell().popup_rect(&self.ctx).unwrap();
        assert!((r.width() - 220.).abs() < 6., "{r:?}");
        self.label("ZH");
    }
    pub(crate) fn navigate(&mut self, key: Key, expected: &str) {
        self.press(key, false);
        let p = self.label(expected);
        assert!(
            self.fills
                .iter()
                .any(|(r, c)| r.contains(p) && *c == theme::MODE_FILL),
            "no highlight {expected}"
        );
        println!("TOP-01 {key:?} -> {expected} {p:?}");
    }
    pub(crate) fn dwell(&mut self, p: Pos2) {
        self.draw(vec![Event::PointerMoved(p)]);
        for _ in 0..9 {
            self.draw(vec![]);
        }
    }
    pub(crate) fn top_item(&mut self, name: &str) {
        self.main_menu();
        self.click(self.label(name));
        self.draw(vec![]);
    }
    pub(crate) fn check_reason(&mut self, item: &str, key: &str) {
        self.dwell(self.label(item));
        let hint = self.native.app.tr(key);
        self.label(hint);
        println!("disabled hover {item} -> {hint}");
    }
    pub(crate) fn status(&self, text: &str, rgb: [u8; 3]) {
        let p = self.label(text);
        let [r, g, b] = rgb;
        assert!(
            self.dots
                .iter()
                .any(|(center, c)| center.x < p.x && *c == egui::Color32::from_rgb(r, g, b)),
            "{text} {:?}",
            self.dots
        );
        println!("TOP-02 {text} {rgb:?} {p:?}");
    }
    pub(crate) fn wait_save(&mut self) {
        let start = std::time::Instant::now();
        while self.native.app.document.saving.is_some() {
            assert!(start.elapsed().as_secs() < 30);
            self.draw(vec![]);
        }
        self.draw(vec![]);
    }
    pub(crate) fn enter_path(&mut self, path: &Path, button: &str) {
        self.draw(vec![]);
        self.draw(vec![]);
        let edit = self
            .ctx
            .read_response(Id::new("studio.project.path"))
            .unwrap()
            .rect;
        self.click(edit.center());
        self.draw(vec![Event::Text(path.to_str().unwrap().into())]);
        self.draw(vec![]);
        self.click(self.label(button));
        self.draw(vec![]);
    }
    pub(crate) fn capsule(&mut self, name: &str) {
        let p = self.label(name);
        assert!(p.y < 40., "{name} {p:?}");
        self.click(p);
        self.draw(vec![]);
        assert!(self.shell().popup_rect(&self.ctx).is_some());
    }
    pub(crate) fn no_debug(&self) {
        for (s, _) in &self.runs {
            for bad in ["Err(", "Os { code:", "Custom { kind:"] {
                assert!(!s.contains(bad), "{s}");
            }
        }
    }
    pub(crate) fn save_as_shortcut(&mut self) {
        let modifiers = Modifiers::COMMAND | Modifiers::SHIFT;
        self.draw(
            [true, false]
                .map(|pressed| Event::Key {
                    key: Key::S,
                    physical_key: Some(Key::S),
                    pressed,
                    modifiers,
                    repeat: false,
                })
                .to_vec(),
        );
        self.draw(vec![]);
    }
    pub(crate) fn scene_fixture(&mut self, root: &Path) {
        self.size = vec2(959., 640.);
        self.draw(vec![]);
        self.drop = Some(fixture(root));
        self.draw(vec![]);
        let start = std::time::Instant::now();
        while self.native.app.viewer.preview().is_none() {
            assert!(start.elapsed().as_secs() < 20);
            self.draw(vec![]);
        }
        self.sample();
        self.draw(vec![]);
        let toast = self.label("Import complete shell.ply · 1 points");
        assert!(toast.x < 959. && toast.y > 40.);
        println!("TOP-02 959pt import toast {toast:?} below top bar");
        self.size = vec2(1440., 900.);
        self.sample();
    }

    fn top_gestures(&mut self) {
        let p = self.sample().center();
        for info in [false, true] {
            let show = |d: &mut Self| {
                if info {
                    d.capsule("shell.ply")
                } else {
                    d.main_menu()
                }
            };
            let camera = self.native.app.input.as_ref().unwrap().camera();
            let idle = |d: &Self| {
                let input = d.native.app.input.as_ref().unwrap();
                assert_eq!(input.capture, None);
                assert!(!input.flying() && !d.shell().vram.open);
                assert_eq!(input.camera(), camera);
                assert!(
                    !input
                        .deliveries
                        .iter()
                        .any(|x| x.action == Some(Action::ClearSelection))
                );
            };
            show(self);
            let inside = self.shell().popup_rect(&self.ctx).unwrap().left_top() + vec2(4., 4.);
            self.click(inside);
            idle(self);
            self.press(Key::Escape, false);
            assert!(!egui::Popup::is_any_open(&self.ctx));
            idle(self);
            for outside in [p, self.shell().vram.capsule_rect.unwrap().center()] {
                show(self);
                self.click(outside);
                idle(self);
                assert!(!egui::Popup::is_any_open(&self.ctx));
                for button in [PointerButton::Primary, PointerButton::Secondary] {
                    show(self);
                    let event = |pos, pressed| Event::PointerButton {
                        pos,
                        button,
                        pressed,
                        modifiers: Modifiers::NONE,
                    };
                    self.draw(vec![Event::PointerMoved(outside), event(outside, true)]);
                    idle(self);
                    assert!(!egui::Popup::is_any_open(&self.ctx));
                    self.draw(vec![Event::PointerMoved(p + vec2(51., 25.))]);
                    idle(self);
                    self.draw(vec![event(p, false)]);
                    idle(self);
                    assert!(self.shell().popup_buttons.is_empty());
                }
            }
            println!(
                "TOP info={info} inside, Esc, external click + primary/secondary press-move-release viewport/VRAM idle"
            );
        }
        self.check_navigation(p);
        let vram = self.shell().vram.capsule_rect.unwrap().center();
        self.click(vram);
        assert!(self.shell().vram.open);
        self.press(Key::Escape, false);
        assert!(!self.shell().vram.open);
    }
    pub(crate) fn preferences_and_gestures(&mut self, path: &Path) {
        use pensieve_studio::preferences::UiPreferences;
        self.top_gestures();
        let original = self.native.app.viewer.project().unwrap().clone();
        let status = self.native.app.project_status();
        let history = self.native.app.scene_bridge.cursor();
        assert_eq!(history, 1);
        let rect = self.sample();
        self.drag(rect.left_center(), rect.left_center() + vec2(30., 0.));
        self.drag(rect.right_center(), rect.right_center() - vec2(36., 0.));
        let resized = self.sample();
        let prefs = UiPreferences::load(path).preferences;
        assert_eq!(prefs.left_panel_width, Some(resized.left()));
        assert_eq!(prefs.right_panel_width, Some(self.size.x - resized.right()));
        self.top_item("Reset panel widths");
        assert_eq!(self.sample(), rect);
        assert_eq!(self.shell().chrome.layout.widths, [None; 2]);
        self.top_item("ZH");
        self.draw(vec![]);
        for name in ["浏览", "场景", "检查器", "导出", "任务"] {
            self.label(name);
        }
        assert_eq!(UiPreferences::load(path).preferences.language, Language::Zh);
        self.top_item("EN");
        self.draw(vec![]);
        for factor in [90u8, 115, 125, 100] {
            self.main_menu();
            self.click(self.label(&format!("{factor}%")));
            self.zoom = f32::from(factor) / 100.;
            self.dpi = self.zoom;
            self.draw(vec![]);
            self.draw(vec![]);
            assert_eq!(self.ctx.zoom_factor(), self.zoom);
            let prefs = UiPreferences::load(path).preferences;
            assert_eq!(prefs.interface_scale, self.zoom);
            assert_eq!([prefs.left_panel_width, prefs.right_panel_width], [None; 2]);
            let fresh = egui::Context::default();
            self.native.app.load_preferences(path.to_owned(), &fresh);
            fresh
                .run_ui(Default::default(), |_| {})
                .textures_delta
                .clear();
            assert_eq!(fresh.zoom_factor(), self.zoom);
        }
        assert_eq!(self.native.app.project_status(), status);
        assert_eq!(self.native.app.viewer.project(), Some(&original));
        let d = self.native.app.input.as_ref().unwrap();
        assert_eq!(self.native.app.scene_bridge.cursor(), history);
        assert!(d.context.can_undo && !d.context.can_redo);
        println!(
            "TOP-01 widths {resized:?} -> {rect:?} cleared, ZH/EN, zoom 90/115/125/100 persisted + reloaded, unchanged graph/status/history"
        );
    }
}

pub(crate) fn exercise_top(check: impl FnOnce(&mut Desktop, &Path)) {
    let source = pollster::block_on(Source::request(Backends::METAL)).unwrap();
    let h = pollster::block_on(source.open()).unwrap();
    assert_eq!(h.adapter().get_info().backend, Backend::Metal);
    println!(
        "TOP-01 Native<Studio> {} Metal",
        h.adapter().get_info().name
    );
    let mut d = Desktop::new(h.clone());
    let root = tempfile::tempdir().unwrap();
    d.native
        .app
        .load_preferences(root.path().join("ui.json"), &d.ctx);
    d.size = vec2(1440., 900.);
    d.draw(vec![]);
    d.draw(vec![]);
    check(&mut d, root.path());
    drop(d);
    h.wait(None).unwrap();
}
