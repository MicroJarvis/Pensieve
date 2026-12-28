//! Fixed 256 x 192 camera and independent #141 overlay readback.
use pensieve_application::picking::LockedInstance;
use pensieve_editor::SelectionSet;
use pensieve_engine::PackedGaussians;
use pensieve_gpu::Gpu;
use pensieve_scene::camera::{Camera, ClipPlanes, Intrinsics, Pose};
use pensieve_viewport::NativeImage;

pub const WIDTH: usize = 256;
pub const HEIGHT: usize = 192;
pub fn camera() -> Camera {
    Camera {
        pose: Pose::from_colmap([1., 0., 0., 0.], [0.; 3].into()).unwrap(),
        clip: ClipPlanes::new(0.1, 10.).unwrap(),
        intrinsics: Intrinsics::from_colmap(
            [WIDTH as u32, HEIGHT as u32].into(),
            "PINHOLE",
            &[128., 128., 128.5, 96.5],
        )
        .unwrap(),
    }
}

pub fn bytes(model: &PackedGaussians) -> Vec<u8> {
    model
        .transforms()
        .iter()
        .chain(model.sh())
        .chain(model.opacity_logits())
        .flat_map(|v| v.to_ne_bytes())
        .collect()
}

// Only the #141 overlay is drawn. A fresh texture has transparent black
// contents, so an unselected visible center must stay transparent.
pub fn highlights(gpu: &Gpu, set: &SelectionSet, locked: &LockedInstance<'_>) -> Vec<u8> {
    let image = NativeImage::export(gpu, WIDTH as u32, HEIGHT as u32).unwrap();
    let markers = set
        .render(gpu, &image, camera(), &[(locked, Default::default())], true)
        .unwrap();
    let h = gpu.handles();
    let buffer = gpu
        .create_buffer(&wgpu::BufferDescriptor {
            label: Some("modifier highlights"),
            size: (WIDTH * HEIGHT * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
        .unwrap();
    let raw = buffer.resource();
    let mut copy = h.device().create_command_encoder(&Default::default());
    let texture = image.view().texture();
    copy.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: raw,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((WIDTH * 4) as u32),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    let sub = h.queue().submit([markers, copy.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    raw.map_async(wgpu::MapMode::Read, .., move |r| tx.send(r).unwrap());
    h.wait(Some(sub)).unwrap();
    rx.try_recv().unwrap().unwrap();
    let bytes = raw.get_mapped_range(..).unwrap().to_vec();
    raw.unmap();
    bytes
}
