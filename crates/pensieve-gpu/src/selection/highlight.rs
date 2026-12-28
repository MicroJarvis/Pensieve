use super::{Bitmap, Failure, buffer};
use crate::{Gpu, VIEWPORT_FORMAT};
use wgpu::*;

/// Projected point centers in original row order. Outside NDC means culled.
pub struct Layer<'a> {
    pub bitmap: &'a Bitmap,
    pub centers: Vec<[f32; 2]>,
}

/// Overlay only selected centers on an existing image, or draw a standalone
/// point preview. Draw highlights last so coincident centers stay visible.
pub fn render(
    gpu: &Gpu,
    view: &TextureView,
    layers: &[Layer<'_>],
    overlay: bool,
) -> Result<CommandBuffer, Failure> {
    let device = gpu.handles().device();
    let size = view.texture().size();
    if view.texture().format() != VIEWPORT_FORMAT {
        return Err("invalid selection target".into());
    }
    let pipeline = gpu.highlights.get_or_init(|| {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("selection markers"),
            source: ShaderSource::Wgsl(include_str!("highlight.wgsl").into()),
        });
        device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("selection markers"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: None,
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(VIEWPORT_FORMAT.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    });
    let mut bindings = Vec::new();
    let mut hold = Vec::new();
    for layer in layers {
        let rows = layer.bitmap.rows;
        let bytes = 8 * (u64::from(rows) + 1);
        if layer.centers.len() != rows as usize
            || bytes > device.limits().max_storage_buffer_binding_size
        {
            return Err("invalid marker rows".into());
        }
        let Some(bits) = &layer.bitmap.bits else {
            continue;
        };
        let centers = buffer(gpu, "projected centers", bytes, BufferUsages::STORAGE, true)?;
        {
            let mut data = centers.resource().get_mapped_range_mut(..)?;
            let pixel = [2. / size.width as f32, 2. / size.height as f32];
            data.slice(..8)
                .copy_from_slice(bytemuck::cast_slice(&pixel));
            data.slice(8..)
                .copy_from_slice(bytemuck::cast_slice(&layer.centers));
        }
        centers.resource().unmap();
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("instance selection"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: bits.resource().as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: centers.resource().as_entire_binding(),
                },
            ],
        });
        bindings.push((group, rows));
        hold.push((bits.clone(), centers));
    }
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some("selection highlights"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: Operations {
                load: if overlay {
                    LoadOp::Load
                } else {
                    LoadOp::Clear(Color::TRANSPARENT)
                },
                store: StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    for start in [0, 6] {
        if start == 0 && overlay {
            continue;
        }
        for (group, rows) in &bindings {
            pass.set_bind_group(0, group, &[]);
            pass.draw(start..start + 6, 0..*rows);
        }
    }
    drop(pass);
    let command = encoder.finish();
    command.on_submitted_work_done(move || drop(hold));
    Ok(command)
}
