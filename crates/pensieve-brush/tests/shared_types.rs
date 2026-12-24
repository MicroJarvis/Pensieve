//! Compile the bridge without opening a window or creating a GPU device.
use cubecl::wgpu::{WgpuSetup, wgpu as compute};
use std::convert::identity;

#[test]
fn ui_and_compute_share_wgpu_and_naga() {
    let _: fn(eframe::egui_wgpu::RenderState) -> WgpuSetup = |state| WgpuSetup {
        backend: state.adapter.get_info().backend,
        instance: state.instance,
        adapter: state.adapter,
        device: state.device,
        queue: state.queue,
    };
    let _: fn(eframe::wgpu::Device) -> wgpu::Device = identity;
    let _: fn(wgpu::TextureView) -> compute::TextureView = identity;
    let _: fn(eframe::wgpu::naga::Module) -> naga::Module = identity;
    let _: fn(naga::Module) -> compute::naga::Module = identity;
}
