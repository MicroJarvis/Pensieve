//! Studio's native Existing path in the local brush test (main-thread only).
#[path = "../../src/existing.rs"]
mod existing;
use super::{END, Run, SECOND, host};
use eframe::{egui, egui_wgpu, wgpu};
use serde_json::json;
use std::{path::Path, sync::Arc};

pub(super) fn launch(run: Run, name: String, nonce: u32) -> eframe::Result {
    let owner = run.gpu.handles().clone();
    let mut options = eframe::NativeOptions {
        // Use the primary display in every process, independent of pointer location.
        centered: true,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([960., 540.])
            .with_resizable(false)
            .with_decorations(false)
            .with_always_on_top()
            .with_title(format!("Pensieve {name} {nonce}")),
        ..Default::default()
    };
    options.wgpu_options.wgpu_setup = existing::setup(&owner);
    options.wgpu_options.surface.present_mode = wgpu::PresentMode::Fifo;
    options.wgpu_options.surface.desired_maximum_frame_latency = Some(1);
    let status = options.wgpu_options.on_surface_status.clone();
    options.wgpu_options.on_surface_status = Arc::new(move |s| {
        eprintln!("surface={s:?} at {}", host());
        status(s)
    });
    eframe::run_native(
        "Pensieve verdict",
        options,
        Box::new(move |cc| {
            let state = cc.wgpu_render_state.as_ref().unwrap();
            assert_eq!(state.instance, *owner.instance());
            assert_eq!(state.adapter, *owner.adapter());
            assert_eq!(state.device, *owner.device());
            assert_eq!(state.queue, *owner.queue());
            owner.record("eframe RenderState Existing");
            let image = pensieve_ui::register_viewport(&mut state.renderer.write(), &run.image);
            Ok(Box::new(Window {
                run,
                name,
                nonce,
                image,
                renderer: state.renderer.clone(),
                start: None,
                end: None,
            }))
        }),
    )
}

struct Window {
    run: Run,
    name: String,
    nonce: u32,
    image: egui::TextureId,
    renderer: Arc<egui::epaint::mutex::RwLock<egui_wgpu::Renderer>>,
    start: Option<u64>,
    end: Option<u64>,
}
impl Drop for Window {
    fn drop(&mut self) {
        self.run.gpu.handles().wait(None).unwrap();
        self.renderer.write().free_texture(&self.image);
    }
}
struct Paint(u64);
impl egui_wgpu::CallbackTrait for Paint {
    fn paint(
        &self,
        _: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        _: &egui_wgpu::CallbackResources,
    ) {
        let op = self.0;
        println!("{}", json!({"paint":op,"host":host()}));
        pass.on_submitted_work_done(move || println!("{}", json!({"complete":op,"host":host()})));
    }
}

impl eframe::App for Window {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        assert!(Arc::ptr_eq(
            &frame.wgpu_render_state().unwrap().renderer,
            &self.renderer
        ));
        // One target, one native reader. Never overwrite a texture in flight.
        self.run.gpu.handles().wait(None).unwrap();
        let r = ui.ctx().viewport_rect();
        let now = host();
        if self.start.is_none() && Path::new("ready").is_file() {
            self.start = Some(now);
            println!(
                "{}",
                json!({"start":now,"scale":ui.ctx().pixels_per_point(),"size":[r.width(),r.height()],
                "active":self.run.gpu.ledger().snapshot().active,"sync":"Fifo","latency":1})
            );
        }
        let t = now - self.start.unwrap_or(now);
        if self.start.is_some() {
            if t < END {
                self.run.work(now - t, t);
            } else if let Some(end) = self.end {
                if now - end > 500_000_000 {
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                }
            } else {
                self.end = Some(now);
                println!(
                    "{}",
                    json!({"elapsed":t,"steps":self.run.step,"frames":self.run.frame,"inputs":self.run.latest})
                );
            }
        }
        let p = ui.painter();
        use egui::{Color32 as Color, Pos2, Rect, pos2, vec2};
        p.image(
            self.image,
            r,
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            Color::WHITE,
        );
        let op = if self.end.is_some() {
            0xffffff
        } else {
            self.run.frame + self.run.step
        };
        assert!(op <= 0xffffff);
        let code = 0xa5_u64 << 56 | (self.nonce as u64) << 24 | op;
        p.rect_filled(
            Rect::from_min_size(Pos2::ZERO, vec2(960., 56.)),
            0.,
            Color::BLACK,
        );
        for i in 0..64 {
            if code & (1 << (63 - i)) != 0 {
                p.rect_filled(
                    Rect::from_min_size(pos2(96. + i as f32 * 12., 0.), vec2(12., 20.)),
                    0.,
                    Color::WHITE,
                );
            }
        }
        let phase = match (self.run.case.as_str(), t / SECOND) {
            (_, 0..10) => "warm-up",
            (_, 70..) => "end",
            ("A", _) => "orbit",
            ("B", 20..50) => "drag",
            ("B", 50..) => "resume",
            _ => "static",
        };
        p.text(
            pos2(24., 37.),
            egui::Align2::LEFT_CENTER,
            format!(
                "PENSIEVE   {}  {:08X}   {phase:8} {:5.2}s   frame {:5}   step {:5}   yaw {:+.3}",
                self.name,
                self.nonce,
                t as f64 / 1e9,
                self.run.frame,
                self.run.step,
                self.run.yaw
            ),
            egui::FontId::monospace(16.),
            Color::WHITE,
        );
        p.add(egui_wgpu::Callback::new_paint_callback(r, Paint(op)));
        ui.ctx().request_repaint();
    }
}
