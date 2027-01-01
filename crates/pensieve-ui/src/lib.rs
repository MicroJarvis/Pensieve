//! Desktop panels and interaction components.

// Check the actual desktop entry point without creating a window.
const _: fn(eframe::CreationContext<'_>) -> egui::Context = |ctx| ctx.egui_ctx;
const _: fn(eframe::CreationContext<'_>) -> Option<egui_wgpu::RenderState> =
    |ctx| ctx.wgpu_render_state;

/// Register the exact attachment view. The caller retains the image until
/// the renderer has finished sampling and freed the returned ID.
pub fn register_viewport(
    renderer: &mut egui_wgpu::Renderer,
    image: &pensieve_viewport::NativeImage,
) -> egui::TextureId {
    let view = image.view();
    let id =
        renderer.register_native_texture(image.device(), view, eframe::wgpu::FilterMode::Linear);
    let binding = &renderer.texture(&id).expect("native image").bind_group;
    eprintln!("viewport registered image={id:?} bind={binding:?} native={view:?}");
    id
}

struct Registration {
    renderer: std::sync::Arc<egui::epaint::mutex::RwLock<egui_wgpu::Renderer>>,
    id: egui::TextureId,
}

impl Drop for Registration {
    fn drop(&mut self) {
        let mut renderer = self.renderer.write();
        renderer.free_texture(&self.id);
        eprintln!("viewport unregister image={:?}", self.id);
    }
}

/// Encode and submit one UI sample on the image owner's queue. Release the
/// renderer lock before submission, which can itself deliver older callbacks.
pub fn sample_viewport(
    frame: pensieve_viewport::ReadFrame,
    ui: &egui_wgpu::RenderState,
    encode: impl FnOnce(&mut egui_wgpu::Renderer, egui::TextureId) -> Vec<eframe::wgpu::CommandBuffer>,
) -> (egui::TextureId, eframe::wgpu::SubmissionIndex) {
    frame.sample(
        |image| {
            assert_eq!(image.device(), &ui.device);
            Registration {
                renderer: ui.renderer.clone(),
                id: register_viewport(&mut ui.renderer.write(), image),
            }
        },
        |binding| {
            assert!(std::sync::Arc::ptr_eq(&binding.renderer, &ui.renderer));
            let commands = encode(&mut ui.renderer.write(), binding.id);
            (commands, binding.id)
        },
    )
}

/// Register an eframe frame once. The caller pins the lease through each paint.
pub fn native_viewport(
    frame: &pensieve_viewport::ReadFrame,
    ui: &egui_wgpu::RenderState,
) -> egui::TextureId {
    let binding = frame.registration(|image| {
        assert_eq!(image.device(), &ui.device);
        Registration {
            renderer: ui.renderer.clone(),
            id: register_viewport(&mut ui.renderer.write(), image),
        }
    });
    assert!(std::sync::Arc::ptr_eq(&binding.renderer, &ui.renderer));
    binding.id
}

pub mod commands;
mod navigation;
pub use navigation::CameraControls;

pub mod scene;
pub use scene::scene_panels;
mod assets;
pub use assets::AssetPanel;

mod inspection;
pub use inspection::{ReconstructionPanel, inspection_panel_widths};

pub mod training;

pub mod editing;
pub mod project;
pub mod selection;

pub mod icons;
pub mod theme;
pub use theme::apply_darkroom_theme;
pub mod budget;

pub mod chrome;
pub mod drawer;
pub mod exit;
pub mod export;
pub mod hud;
/// Localized UI catalog shared by Studio surfaces.
pub mod i18n;
pub mod jobs;
pub mod numeric;
pub mod search;

pub mod welcome;
pub use welcome::{WelcomeAction, WelcomeCard, show as show_welcome};
