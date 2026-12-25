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
