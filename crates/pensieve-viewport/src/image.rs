use pensieve_gpu::{
    AllocationError, Gpu, Handles, Managed, Reservation, VIEWPORT_FORMAT, VIEWPORT_USAGE,
};
use wgpu::{Texture, TextureAspect, TextureView, TextureViewDescriptor, TextureViewDimension};

/// A single full-size attachment and its one sampling view. Keep this owner
/// through the UI submission fence and unregistration.
pub struct NativeImage {
    owner: Handles,
    view: TextureView,
    target: Managed<Texture>,
}

impl NativeImage {
    pub fn new(gpu: &Gpu, width: u32, height: u32) -> Result<Self, AllocationError> {
        Ok(Self::from_target(gpu, gpu.create_target(width, height)?))
    }

    pub fn new_reserved(
        gpu: &Gpu,
        width: u32,
        height: u32,
        pending: Reservation,
    ) -> Result<Self, AllocationError> {
        Ok(Self::from_target(
            gpu,
            gpu.create_target_reserved(width, height, pending)?,
        ))
    }

    pub fn export(gpu: &Gpu, width: u32, height: u32) -> Result<Self, AllocationError> {
        Ok(Self::from_target(
            gpu,
            gpu.create_export_target(width, height)?,
        ))
    }

    fn from_target(gpu: &Gpu, target: Managed<Texture>) -> Self {
        let desc = TextureViewDescriptor {
            label: Some("Pensieve final RGBA"),
            format: Some(VIEWPORT_FORMAT),
            dimension: Some(TextureViewDimension::D2),
            usage: Some(VIEWPORT_USAGE),
            aspect: TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(1),
        };
        let view = target.resource().create_view(&desc);
        assert_eq!(view.texture(), target.resource());
        eprintln!("viewport create creator=pensieve-gpu desc={desc:?} native={view:?}");
        Self {
            owner: gpu.handles().clone(),
            view,
            target,
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        self.owner.device()
    }

    pub fn view(&self) -> &TextureView {
        &self.view
    }
}

impl Drop for NativeImage {
    fn drop(&mut self) {
        eprintln!("viewport retire target={:?}", self.target.resource());
    }
}
