//! The only desktop entry point owns creation, options and the app creator.
//! There is no public constructor taking a RenderState or untrusted handles.
mod app;
pub mod preview;

pub fn run() -> eframe::Result {
    let source = pollster::block_on(pensieve_gpu::Source::request(
        if cfg!(target_os = "macos") {
            eframe::wgpu::Backends::METAL
        } else {
            eframe::wgpu::Backends::PRIMARY
        },
    ))
    .map_err(|err| eframe::Error::AppCreation(err.into()))?;
    let owner =
        pollster::block_on(source.open()).map_err(|err| eframe::Error::AppCreation(err.into()))?;
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_inner_size([1440., 900.]),
        ..Default::default()
    };
    app::launch(options, owner, input::activate)
}
pub mod dialogs;
pub mod editor;
pub mod gesture;
pub mod input;
pub use app::intent;
pub mod project_actions;
extern crate self as pensieve_studio;

/// System-font discovery and cached egui fallback installation.
pub mod fonts;
/// UI-only preferences.
pub mod preferences;
/// Frame-cached Host/GPU budget telemetry used by the Studio shell.
pub mod telemetry;
