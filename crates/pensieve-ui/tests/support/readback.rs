use pensieve_gpu::Gpu;
use pensieve_viewport::ReadFrame;

// Diagnostic textureLoad on the completed UI attachment. Display slots never
// gain COPY_SRC, and picking itself only reads back the local hit table.
pub fn rgba(gpu: &Gpu, frame: &ReadFrame) -> Vec<[u8; 4]> {
    use wgpu::*;
    let view = frame.registration(|image| image.view().clone());
    let size = view.texture().size();
    assert_eq!((size.width % 8, size.height % 8), (0, 0));
    let bytes = 4 * u64::from(size.width) * u64::from(size.height);
    let buffer = |usage| {
        gpu.create_buffer(&BufferDescriptor {
            label: Some("viewport diagnostic"),
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
        .unwrap()
    };
    let output = buffer(BufferUsages::STORAGE | BufferUsages::COPY_SRC);
    let staging = buffer(BufferUsages::COPY_DST | BufferUsages::MAP_READ);
    let h = gpu.handles();
    let device = h.device();
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(
            r#"
        @group(0) @binding(0) var src: texture_2d<f32>;
        @group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
        @compute @workgroup_size(8,8) fn sample_image(@builtin(global_invocation_id) i: vec3u) {
            pixels[i.y * textureDimensions(src).x + i.x] = pack4x8unorm(textureLoad(src, i.xy, 0));
        }"#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        module: &shader,
        layout: None,
        label: None,
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&BindGroupDescriptor {
        layout: &pipeline.get_bind_group_layout(0),
        label: None,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(view),
            },
            BindGroupEntry {
                binding: 1,
                resource: output.resource().as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(size.width / 8, size.height / 8, 1);
    drop(pass);
    let raw = staging.resource();
    encoder.copy_buffer_to_buffer(output.resource(), 0, raw, 0, bytes);
    let submission = h.queue().submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    raw.map_async(MapMode::Read, .., move |r| tx.send(r).unwrap());
    h.wait(Some(submission)).unwrap();
    rx.try_recv().unwrap().unwrap();
    let pixels = raw
        .get_mapped_range(..)
        .unwrap()
        .as_chunks::<4>()
        .0
        .to_vec();
    raw.unmap();
    pixels
}
