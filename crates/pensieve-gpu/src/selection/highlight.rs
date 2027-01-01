use super::{Bitmap, Failure, buffer};
use crate::{Gpu, VIEWPORT_FORMAT};
use wgpu::*;

fn effective_opacity(opacity: f32) -> f32 {
    if opacity <= 0.0 {
        0.0
    } else {
        opacity.clamp(0.2, 1.0)
    }
}

/// Projected point centers in original row order. Outside NDC means culled.
pub struct Layer<'a> {
    pub bitmap: &'a Bitmap,
    pub centers: Vec<[f32; 2]>,
    /// Opacity of the owning instance. Keep marker visibility in the same
    /// 20%-100% range as the darkroom scene instead of dropping low-opacity
    /// selections entirely.
    pub opacity: f32,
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
                targets: &[Some(ColorTargetState {
                    format: VIEWPORT_FORMAT,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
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
        // The first vec4 carries the physical-pixel scale and opacity. The
        // remaining vec4 values are projected centers in original row order.
        // They stay GPU resident for the render pass, with no display readback.
        let bytes = 16 * (u64::from(rows) + 1);
        if layer.centers.len() != rows as usize
            || bytes > device.limits().max_storage_buffer_binding_size
        {
            return Err("invalid marker rows".into());
        }
        let Some(bits) = &layer.bitmap.bits else {
            continue;
        };
        let centers = buffer(
            gpu,
            "projected centers",
            bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
            false,
        )?;
        let opacity = effective_opacity(layer.opacity);
        let mut data = Vec::with_capacity((rows as usize + 1) * 4);
        data.extend_from_slice(&[2. / size.width as f32, 2. / size.height as f32, opacity, 0.]);
        for center in &layer.centers {
            data.extend_from_slice(&[center[0], center[1], 0., 0.]);
        }
        gpu.handles()
            .queue()
            .write_buffer(centers.resource(), 0, bytemuck::cast_slice(&data));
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

#[cfg(test)]
mod tests {
    use super::effective_opacity;

    #[test]
    fn opacity_keeps_zero_hidden_and_clamps_visible_markers() {
        assert_eq!(effective_opacity(0.0), 0.0);
        assert_eq!(effective_opacity(-1.0), 0.0);
        assert_eq!(effective_opacity(0.1), 0.2);
        assert_eq!(effective_opacity(0.6), 0.6);
        assert_eq!(effective_opacity(1.2), 1.0);
    }
}
