//! Native assembly. The RenderState supplied by eframe owns the only GPU.
use eframe::{
    egui,
    egui_wgpu::{self, RenderState},
    wgpu,
};
use pensieve_gpu::{Gpu, Handles, Preview};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

pub fn handles(state: &RenderState) -> Handles {
    Handles {
        instance: state.instance.clone(),
        adapter: state.adapter.clone(),
        device: state.device.clone(),
        queue: state.queue.clone(),
    }
}

pub struct Studio {
    state: RenderState,
    engine: pensieve_engine::Engine,
    preview: Preview,
    image: egui::TextureId,
    completed: Arc<AtomicUsize>,
}

impl Studio {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let state = cc.wgpu_render_state.clone().ok_or("eframe requires wgpu")?;
        let gpu = Gpu::register(handles(&state))?;
        let (engine, preview) = pensieve_brush::attach(gpu)?;
        eprintln!(
            "engine bound to {:?}",
            engine.device().map_err(|_| "missing engine device")?
        );
        let image = state.renderer.write().register_native_texture(
            &state.device,
            preview.view(),
            wgpu::FilterMode::Nearest,
        );
        preview.record_sample();
        eprintln!(
            "egui register image={image:?} format={:?}",
            state.target_format
        );
        Ok(Self {
            state,
            engine,
            preview,
            image,
            completed: Arc::default(),
        })
    }

    pub fn completed(&self) -> usize {
        self.completed.load(Ordering::Acquire)
    }
}

impl eframe::App for Studio {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let current = handles(frame.wgpu_render_state().expect("wgpu frame"));
        handles(&self.state)
            .verify(&current)
            .expect("eframe GPU changed");
        let id = self.engine.device().expect("bound device");
        ui.label(format!("GPU {id:?}"));
        let rect = ui.image((self.image, egui::vec2(60., 100.))).rect;
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            Completion {
                owner: current,
                completed: self.completed.clone(),
                image: self.image,
            },
        ));
    }
}

impl Drop for Studio {
    fn drop(&mut self) {
        if let Err(err) = handles(&self.state).wait(None) {
            eprintln!("egui drain failed: {err}");
        }
        self.state.renderer.write().free_texture(&self.image);
        eprintln!(
            "egui unregister image={:?} completed={} size={:?}",
            self.image,
            self.completed(),
            self.preview.view().texture().size()
        );
    }
}

struct Completion {
    owner: Handles,
    completed: Arc<AtomicUsize>,
    image: egui::TextureId,
}

impl egui_wgpu::CallbackTrait for Completion {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _: &egui_wgpu::ScreenDescriptor,
        _: &mut wgpu::CommandEncoder,
        _: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        self.owner
            .verify(&Handles {
                device: device.clone(),
                queue: queue.clone(),
                ..self.owner.clone()
            })
            .expect("egui GPU changed");
        Vec::new()
    }

    fn paint(
        &self,
        _: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        _: &egui_wgpu::CallbackResources,
    ) {
        let completed = self.completed.clone();
        let owner = self.owner.clone();
        let image = self.image;
        owner.record(&format!("ui paint image={image:?}"));
        // Deferred action on the actual egui pass. A discarded encoder or a
        // mere queue poll cannot produce this acknowledgement.
        pass.on_submitted_work_done(move || {
            owner.record(&format!("ui complete image={image:?}"));
            completed.fetch_add(1, Ordering::Release);
        });
    }
}
