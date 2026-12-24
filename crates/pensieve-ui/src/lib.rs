//! Desktop panels and interaction components.

// Check the actual desktop entry point without creating a window.
const _: fn(eframe::CreationContext<'_>) -> egui::Context = |ctx| ctx.egui_ctx;
const _: fn(eframe::CreationContext<'_>) -> Option<egui_wgpu::RenderState> =
    |ctx| ctx.wgpu_render_state;
