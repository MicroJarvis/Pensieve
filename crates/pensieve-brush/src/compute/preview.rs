use super::{Error as ProbeError, Scalar};
use cubecl::wgpu::wgpu::*;
use pensieve_viewport::NativeImage;

pub struct Preview {
    startup: NativeImage,
    #[cfg(feature = "internal-training")]
    pub(super) latest: crate::training::Latest,
}

impl Preview {
    pub fn startup(&self) -> &NativeImage {
        &self.startup
    }

    pub fn view(&self) -> &TextureView {
        self.startup.view()
    }

    #[cfg(feature = "internal-training")]
    pub fn suspend(&self) {
        self.latest.borrow_mut().suspend();
    }

    /// Match only completed frames. Poll the registered device before taking.
    #[cfg(feature = "internal-training")]
    pub fn take_frame(&self, id: pensieve_engine::FrameId) -> Option<pensieve_viewport::ReadFrame> {
        self.latest.borrow_mut().take(Some(id.0))
    }

    #[cfg(feature = "internal-training")]
    pub fn take_latest(&self) -> Option<pensieve_viewport::ReadFrame> {
        self.latest.borrow_mut().take(None)
    }
}

#[cfg(feature = "internal-training")]
impl Drop for Preview {
    fn drop(&mut self) {
        self.latest.borrow_mut().close();
    }
}

impl Scalar<'_> {
    /// Derive both binding fields from the pinned CubeCL lease. No independent
    /// buffer, offset, ledger or charge can be passed to this draw.
    pub(crate) fn chart_input(&self) -> Result<BindGroupEntry<'_>, ProbeError> {
        if !self.charge.matches(self.gpu.ledger(), 4) || self.tensor.handle.size_in_used() != 4 {
            return Err("invalid charged CubeCL scalar slice".into());
        }
        binding(self.resource, 0, 4)
    }

    pub(crate) fn render(&self) -> Result<Preview, ProbeError> {
        let gpu = self.gpu.handles();
        let entry = self.chart_input()?;
        let startup = NativeImage::new(self.gpu, 3, 5)?;
        draw(gpu, startup.view(), "chart", &[entry])?;
        Ok(Preview {
            startup,
            #[cfg(feature = "internal-training")]
            latest: Default::default(),
        })
    }
}

pub(crate) fn binding(
    resource: &cubecl::wgpu::WgpuResource,
    binding: u32,
    bytes: u64,
) -> Result<BindGroupEntry<'_>, ProbeError> {
    let buffer = &resource.buffer;
    let offset = resource.offset;
    if resource.size != bytes
        || !buffer.usage().contains(BufferUsages::STORAGE)
        || offset
            .checked_add(bytes)
            .is_none_or(|end| end > buffer.size())
    {
        return Err("invalid CubeCL storage slice".into());
    }
    eprintln!("viewport input binding={binding} offset={offset} bytes={bytes} buffer={buffer:?}");
    Ok(BindGroupEntry {
        binding,
        resource: BindingResource::Buffer(BufferBinding {
            buffer,
            offset,
            size: BufferSize::new(bytes),
        }),
    })
}

pub(crate) fn draw(
    gpu: &pensieve_gpu::Handles,
    view: &TextureView,
    fragment: &str,
    entries: &[BindGroupEntry<'_>],
) -> Result<(), ProbeError> {
    let command = encode(gpu, view, fragment, entries)?;
    gpu.record("render begin");
    let index = gpu.queue().submit([command]);
    eprintln!("render submit={index:?}");
    gpu.wait(Some(index))?;
    gpu.record("render complete");
    Ok(())
}

pub(crate) fn encode(
    gpu: &pensieve_gpu::Handles,
    view: &TextureView,
    fragment: &str,
    entries: &[BindGroupEntry<'_>],
) -> Result<CommandBuffer, ProbeError> {
    let device = gpu.device();
    for entry in entries {
        let BindingResource::Buffer(b) = &entry.resource else {
            return Err("expected storage slice".into());
        };
        if !b.offset.is_multiple_of(u64::from(
            device.limits().min_storage_buffer_offset_alignment,
        )) {
            return Err("unaligned storage slice".into());
        }
    }
    let texture = view.texture();
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("preview"),
        source: ShaderSource::Wgsl(include_str!("preview.wgsl").into()),
    });
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("preview"),
        layout: None,
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vertex"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some(fragment),
            compilation_options: PipelineCompilationOptions {
                constants: &[
                    ("preview_width", texture.width().into()),
                    ("preview_height", texture.height().into()),
                ],
                ..Default::default()
            },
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
        entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let attachment = RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: Operations {
                load: LoadOp::Clear(Color::TRANSPARENT),
                store: StoreOp::Store,
            },
        };
        eprintln!(
            "viewport write fragment={fragment} native={:?}",
            attachment.view
        );
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("preview"),
            color_attachments: &[Some(attachment)],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }
    Ok(encoder.finish())
}
