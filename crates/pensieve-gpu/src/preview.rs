use super::{Gpu, label};
use wgpu::*;

/// One immutable render target. Its view owns the underlying texture until
/// the UI has unregistered it. The scalar buffer need only survive the draw.
pub struct Preview {
    view: TextureView,
}

impl Preview {
    pub fn view(&self) -> &TextureView {
        &self.view
    }

    pub fn record_sample(&self) {
        eprintln!(
            "egui sample binding texture={:x} view={:x}",
            label(self.view.texture()),
            label(&self.view)
        );
    }
}

impl Drop for Preview {
    fn drop(&mut self) {
        eprintln!(
            "release preview texture={:x} view={:x}",
            label(self.view.texture()),
            label(&self.view)
        );
    }
}

/// The borrow keeps the registration tied to the live allocation.
pub struct Scalar<'a> {
    gpu: &'a Gpu,
    buffer: &'a Buffer,
    offset: u64,
}

impl Gpu {
    pub fn register_scalar<'a>(&'a self, buffer: &'a Buffer, offset: u64) -> Scalar<'a> {
        assert!(buffer.usage().contains(BufferUsages::STORAGE));
        assert!(
            offset
                .checked_add(4)
                .is_some_and(|end| end <= buffer.size())
        );
        eprintln!(
            "register creator=CubeCL buffer={:x} offset={offset} bytes=4 usage={:?}",
            label(buffer),
            buffer.usage()
        );
        Scalar {
            gpu: self,
            buffer,
            offset,
        }
    }
}

impl Drop for Scalar<'_> {
    fn drop(&mut self) {
        eprintln!("release scalar buffer={:x}", label(self.buffer));
    }
}

impl Scalar<'_> {
    /// Render a full-screen triangle coloured by a single CubeCL u32. The
    /// resource lease is borrowed until the exact render submission finishes.
    pub fn render(self) -> Result<Preview, PollError> {
        let gpu = self.gpu.handles();
        let buffer = self.buffer;
        let offset = self.offset;
        let device = gpu.device();
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("device probe"),
            size: Extent3d {
                width: 3,
                height: 5,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        assert_eq!(view.texture(), &texture);
        eprintln!(
            "register creator=pensieve-gpu texture={:x} view={:x} size={:?} format={:?} usage={:?}",
            label(&texture),
            label(&view),
            texture.size(),
            texture.format(),
            texture.usage()
        );
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("preview"),
            source: ShaderSource::Wgsl(include_str!("preview.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("preview"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(texture.format().into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("compute result"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer,
                    offset,
                    size: BufferSize::new(4),
                }),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("preview"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.record("render begin");
        let index = gpu.queue().submit([encoder.finish()]);
        eprintln!(
            "render submit={index:?} buffer={:x} view={:x}",
            label(buffer),
            label(&view)
        );
        gpu.wait(Some(index))?;
        gpu.record("render complete");
        Ok(Preview { view })
    }
}
