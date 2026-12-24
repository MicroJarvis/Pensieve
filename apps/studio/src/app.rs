//! Private native assembly. No RenderState, app creator or paint jobs escape.
use eframe::{egui, egui_wgpu, wgpu};
use pensieve_brush::Preview;
use pensieve_gpu::{Gpu, Handles};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

pub(crate) fn setup(owner: &Handles) -> egui_wgpu::WgpuSetup {
    egui_wgpu::WgpuSetup::Existing(egui_wgpu::WgpuSetupExisting {
        instance: owner.instance().clone(),
        adapter: owner.adapter().clone(),
        device: owner.device().clone(),
        queue: owner.queue().clone(),
    })
}

// Always install Existing here. No caller can pass a pre-mixed setup through
// NativeOptions or supply the CreationContext from which the renderer comes.
pub(crate) fn launch<A: eframe::App + 'static>(
    mut options: eframe::NativeOptions,
    owner: Handles,
    wrap: impl FnOnce(Studio) -> A,
) -> eframe::Result {
    options.wgpu_options.wgpu_setup = setup(&owner);
    eframe::run_native(
        "Pensieve",
        options,
        Box::new(move |cc| {
            let state = cc
                .wgpu_render_state
                .as_ref()
                .ok_or("eframe requires wgpu")?;
            // Diagnostic only. The provenance is the closed Existing setup above,
            // never equality of local IDs or an import from the public state.
            if state.instance != *owner.instance()
                || state.adapter != *owner.adapter()
                || state.device != *owner.device()
                || state.queue != *owner.queue()
            {
                return Err("unexpected eframe setup".into());
            }
            owner.record("eframe RenderState Existing");
            eprintln!("eframe format={:?}", state.target_format);
            let renderer = state.renderer.clone();
            let studio = Studio::new(owner.clone(), renderer.clone())?;
            Ok(Box::new(Native {
                owner,
                renderer,
                app: wrap(studio),
            }))
        }),
    )
}

type Renderer = Arc<egui::epaint::mutex::RwLock<egui_wgpu::Renderer>>;

pub(crate) struct Studio {
    pub(crate) owner: Handles,
    renderer: Renderer,
    engine: pensieve_engine::Engine,
    preview: Preview,
    image: egui::TextureId,
    completed: Arc<AtomicUsize>,
}

impl Studio {
    pub(crate) fn new(
        owner: Handles,
        renderer: Renderer,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let gpu = Gpu::register(owner.clone())?;
        renderer
            .write()
            .callback_resources
            .insert(RendererOwner(owner.clone()));
        let (engine, preview) = pensieve_brush::attach(gpu)?;
        eprintln!(
            "engine bound to {:?}",
            engine.device().map_err(|_| "missing engine device")?
        );
        let image = renderer.write().register_native_texture(
            owner.device(),
            preview.view(),
            wgpu::FilterMode::Nearest,
        );
        preview.record_sample();
        eprintln!("egui register image={image:?}");
        Ok(Self {
            owner,
            renderer,
            engine,
            preview,
            image,
            completed: Arc::default(),
        })
    }

    pub(crate) fn completed(&self) -> usize {
        self.completed.load(Ordering::Acquire)
    }
}

// Only launch() constructs this outer layer, directly inside run_native.
// Neither Studio nor a test wrapper can obtain or replay the startup job.
struct Native<A> {
    owner: Handles,
    renderer: Renderer,
    app: A,
}

impl<A: eframe::App> eframe::App for Native<A> {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let current = frame.wgpu_render_state().expect("wgpu frame");
        assert!(
            Arc::ptr_eq(&self.renderer, &current.renderer),
            "eframe renderer changed"
        );
        // The private winit Painter holds a separate, non-exported clone of
        // RenderState. Bind its field locations before emitting any jobs that
        // depend on them. No borrowed GPU objects are imported by this step.
        if !self
            .renderer
            .read()
            .callback_resources
            .contains::<PainterSlots>()
        {
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                ui.max_rect(),
                PinPainter(self.owner.clone()),
            ));
            ui.ctx().request_repaint();
            return;
        }
        self.app.ui(ui, frame);
    }
}

impl eframe::App for Studio {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let current = frame.wgpu_render_state().expect("wgpu frame");
        assert!(
            Arc::ptr_eq(&self.renderer, &current.renderer),
            "foreign renderer"
        );
        let id = self.engine.device().expect("bound device");
        ui.label(format!("GPU {id:?}"));
        let rect = ui.image((self.image, egui::vec2(60., 100.))).rect;
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            Completion {
                owner: self.owner.clone(),
                completed: self.completed.clone(),
                image: self.image,
            },
        ));
    }
}

impl Drop for Studio {
    fn drop(&mut self) {
        if let Err(err) = self.owner.wait(None) {
            eprintln!("egui drain failed: {err}");
        }
        self.renderer.write().free_texture(&self.image);
        eprintln!(
            "egui unregister image={:?} completed={} size={:?}",
            self.image,
            self.completed(),
            self.preview.view().texture().size()
        );
    }
}

// The capability is installed by the app creator, never by a callback.
// The native Painter owns its RenderState for the lifetime of this renderer.
// Its fields are private, and neither the renderer nor this startup job can
// be supplied by callers of run(). Addresses are never dereferenced or used
// to certify a new binding. Moving a field fails closed.
struct RendererOwner(Handles);

fn verify_renderer(owner: &Handles, resources: &egui_wgpu::CallbackResources) {
    let renderer = resources.get::<RendererOwner>().expect("unbound renderer");
    owner.verify(&renderer.0).expect("foreign renderer");
}

struct PainterSlots(usize, usize);
struct PinPainter(Handles);

impl egui_wgpu::CallbackTrait for PinPainter {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _: &egui_wgpu::ScreenDescriptor,
        _: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        verify_renderer(&self.0, resources);
        assert!(!resources.contains::<PainterSlots>());
        resources.insert(PainterSlots(
            std::ptr::from_ref(device).addr(),
            std::ptr::from_ref(queue).addr(),
        ));
        self.0.record("eframe painter bound");
        Vec::new()
    }

    fn paint(
        &self,
        _: egui::PaintCallbackInfo,
        _: &mut wgpu::RenderPass<'static>,
        _: &egui_wgpu::CallbackResources,
    ) {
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
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        verify_renderer(&self.owner, resources);
        // Accept a complete native Painter borrow or a complete borrow of the
        // sealed allocation (direct rendering). Never combine the two.
        let native = resources.get::<PainterSlots>().is_some_and(|slots| {
            slots.0 == std::ptr::from_ref(device).addr()
                && slots.1 == std::ptr::from_ref(queue).addr()
        });
        if !native {
            self.owner
                .verify_pair(device, queue)
                .expect("egui GPU changed");
        }
        self.owner.record(if native {
            "egui prepare native"
        } else {
            "egui prepare direct"
        });
        Vec::new()
    }

    fn paint(
        &self,
        _: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        verify_renderer(&self.owner, resources);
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
