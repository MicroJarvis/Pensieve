use eframe::egui_wgpu;
use pensieve_gpu::Handles;
pub(crate) fn setup(owner: &Handles) -> egui_wgpu::WgpuSetup {
    egui_wgpu::WgpuSetup::Existing(egui_wgpu::WgpuSetupExisting {
        instance: owner.instance().clone(),
        adapter: owner.adapter().clone(),
        device: owner.device().clone(),
        queue: owner.queue().clone(),
    })
}
