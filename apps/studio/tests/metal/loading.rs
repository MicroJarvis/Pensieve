//! Opt-in native window. Only the input source and read rate are synthetic.
use super::{Studio, app, egui, setup};
use pensieve_application::loading::LoadError;
use pensieve_core::AssetId;
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

const N: usize = 24577;
#[derive(Debug)]
struct DropPath(PathBuf);
impl egui::DroppedFile for DropPath {
    fn path(&self) -> &Path {
        &self.0
    }
    fn bytes(&self) -> Result<Vec<u8>, String> {
        panic!("main thread file read")
    }
}

struct Window {
    studio: Studio,
    file: Arc<DropPath>,
    started: Instant,
    last: Instant,
    samples: usize,
    distinct: usize,
    previous: u64,
    max_gap: Duration,
    max_query: Duration,
    dropped: bool,
    cancelled: bool,
    retried: bool,
    resized: bool,
    done: Arc<AtomicBool>,
}

impl eframe::App for Window {
    fn raw_input_hook(&mut self, _: &egui::Context, input: &mut egui::RawInput) {
        if !self.dropped {
            self.dropped = true;
            input.dropped_files.push(self.file.clone());
            return;
        }
        let key = if !self.cancelled && self.distinct >= 8 {
            self.cancelled = true;
            egui::Key::Escape
        } else if self.cancelled
            && !self.retried
            && self.studio.load.as_ref().unwrap().progress().result
                == Some(Err(LoadError::Cancelled))
        {
            assert!(self.studio.assets.get(AssetId(1)).is_none());
            let cpu = self.studio.assets.cpu_ledger().snapshot();
            assert_eq!((cpu.active, cpu.reserved), (0, 0));
            self.retried = true;
            self.studio.interval = Duration::ZERO;
            egui::Key::R
        } else {
            return;
        };
        eprintln!("inject {key:?} at {:?}", self.started.elapsed());
        for pressed in [true, false] {
            input.events.push(egui::Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: Default::default(),
            });
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        assert!(self.started.elapsed() < Duration::from_secs(25));
        if self.done.load(Ordering::Acquire) {
            return;
        }
        self.studio.ui(ui, frame);
        let start = Instant::now();
        let p = self
            .studio
            .load
            .as_ref()
            .expect("Studio accepted file drop")
            .progress();
        let elapsed = start.elapsed();
        if p.bytes > 0 && p.bytes < p.file_bytes && !self.cancelled {
            let gap = start.duration_since(self.last);
            if self.samples > 0 {
                self.max_gap = self.max_gap.max(gap);
            }
            self.last = start;
            self.samples += 1;
            self.max_query = self.max_query.max(elapsed);
            if p.bytes > self.previous {
                self.distinct += 1;
            }
            self.previous = p.bytes;
            if self.samples == 2 {
                ui.ctx()
                    .send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(725., 430.)));
            }
            let width = ui.ctx().input(|i| i.content_rect().width());
            self.resized |= (width - 725.).abs() < 2.;
            eprintln!(
                "main={:?} t={:?} width={width} query={elapsed:?} gap={gap:?} {p:?}",
                std::thread::current().id(),
                self.started.elapsed()
            );
        }
        if let Some(result) = p.result {
            eprintln!("main terminal {result:?} at {:?}", self.started.elapsed());
            if self.retried {
                assert_eq!(result.unwrap().asset, AssetId(2));
                assert_eq!(
                    self.studio
                        .assets
                        .get(AssetId(2))
                        .unwrap()
                        .points()
                        .last_issued(),
                    N as u64
                );
                assert!(self.resized && self.samples >= 8 && self.distinct >= 8);
                assert!(
                    self.max_gap < Duration::from_millis(500)
                        && self.max_query < Duration::from_millis(50)
                );
                eprintln!(
                    "PASS Studio slow read samples={} distinct={} max_gap={:?} max_query={:?} resized={} Esc=cancel R=reopen points={N}",
                    self.samples, self.distinct, self.max_gap, self.max_query, self.resized
                );
                self.done.store(true, Ordering::Release);
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                assert_eq!(result, Err(LoadError::Cancelled));
            }
        }
        ui.ctx().request_repaint_after(Duration::from_millis(16));
    }
}

pub fn run() -> eframe::Result {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/ply");
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join(format!("window-{}.ply", std::process::id()));
    let mut data = format!("ply\nformat binary_little_endian 1.0\nelement vertex {N}\n");
    for field in
        "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 opacity f_dc_0 f_dc_1 f_dc_2"
            .split_whitespace()
    {
        data.push_str(&format!("property float {field}\n"));
    }
    let mut bytes = (data + "end_header\n").into_bytes();
    for _ in 0..N {
        for _ in 0..14 {
            bytes.extend(1f32.to_le_bytes());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    let (owner, _) = setup("positive");
    let done = Arc::new(AtomicBool::new(false));
    let mut options = eframe::NativeOptions {
        centered: true,
        viewport: egui::ViewportBuilder::default().with_inner_size([600., 400.]),
        ..Default::default()
    };
    let original = options.wgpu_options.on_surface_status.clone();
    options.wgpu_options.on_surface_status = Arc::new(move |status| {
        if matches!(status, eframe::wgpu::CurrentSurfaceTexture::Occluded) {
            super::OCCLUDED.store(true, Ordering::Release);
        }
        original(status)
    });
    app::launch(options, owner, |mut studio| {
        studio.interval = Duration::from_millis(100);
        let started = Instant::now();
        Window {
            studio,
            file: Arc::new(DropPath(path)),
            started,
            last: started,
            samples: 0,
            distinct: 0,
            previous: 0,
            max_gap: Duration::ZERO,
            max_query: Duration::ZERO,
            dropped: false,
            cancelled: false,
            retried: false,
            resized: false,
            done: done.clone(),
        }
    })?;
    eprintln!(
        "native surface occluded={}",
        super::OCCLUDED.load(Ordering::Acquire)
    );
    assert!(done.load(Ordering::Acquire));
    Ok(())
}
