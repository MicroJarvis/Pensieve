use super::{Error as ProbeError, Scalar};
use cubecl::wgpu::wgpu::*;
use pensieve_gpu::Managed;
use std::hash::{DefaultHasher, Hash, Hasher};

fn label<T: Hash>(value: &T) -> u64 {
    let mut hash = DefaultHasher::new();
    std::any::type_name::<T>().hash(&mut hash);
    value.hash(&mut hash);
    hash.finish()
}

/// One immutable render target. Its view owns the underlying texture until
/// the UI has unregistered it. The scalar buffer need only survive the draw.
pub struct Preview {
    view: TextureView,
    _target: Managed<Texture>,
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

impl Scalar<'_> {
    /// Derive both binding fields from the pinned CubeCL lease. No independent
    /// buffer, offset, ledger or charge can be passed to this draw.
    pub(crate) fn render(&self) -> Result<Preview, ProbeError> {
        let gpu = self.gpu.handles();
        let device = gpu.device();
        let buffer = &self.resource.buffer;
        let offset = self.resource.offset;
        if !self.charge.matches(self.gpu.ledger(), 4)
            || self.tensor.handle.size_in_used() != 4
            || self.resource.size != 4
            || !buffer.usage().contains(BufferUsages::STORAGE)
            || !offset.is_multiple_of(u64::from(
                device.limits().min_storage_buffer_offset_alignment,
            ))
            || offset.checked_add(4).is_none_or(|end| end > buffer.size())
        {
            return Err("invalid charged CubeCL scalar slice".into());
        }
        eprintln!(
            "register creator=CubeCL buffer={:x} offset={offset} bytes=4 usage={:?}",
            label(buffer),
            buffer.usage()
        );
        let target = self.gpu.create_target(3, 5)?;
        let texture = target.resource();
        let view = texture.create_view(&Default::default());
        assert_eq!(view.texture(), texture);
        eprintln!(
            "register creator=pensieve-gpu texture={:x} view={:x} size={:?} format={:?} usage={:?}",
            label(texture),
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
        Ok(Preview {
            view,
            _target: target,
        })
    }
}
