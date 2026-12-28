//! Optional editor guides on the same attachment, after the splat pass.
use super::*;

pub(super) fn draw(
    gpu: &Gpu,
    pass: &mut RenderPass<'_>,
    format: TextureFormat,
    lines: &[[f32; 2]],
) -> Result<pensieve_gpu::Managed<Buffer>, Failure> {
    let count = u32::try_from(lines.len())?;
    let vertices = gpu.create_buffer(&BufferDescriptor {
        label: Some("crop lines"),
        size: std::mem::size_of_val(lines) as u64,
        usage: BufferUsages::VERTEX,
        mapped_at_creation: true,
    })?;
    let buffer = vertices.resource();
    buffer
        .slice(..)
        .get_mapped_range_mut()?
        .copy_from_slice(brush_cube::bytemuck::cast_slice(lines));
    buffer.unmap();
    let device = gpu.handles().device();
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("crop volume"),
        source: ShaderSource::Wgsl(
            r#"
            @vertex fn line(@location(0) p: vec2f) -> @builtin(position) vec4f {
                return vec4f(p, 0., 1.);
            }
            @fragment fn color() -> @location(0) vec4f {
                return vec4f(0., 1., 1., 1.);
            }
        "#
            .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("crop volume"),
        layout: None,
        vertex: VertexState {
            module: &shader,
            entry_point: None,
            buffers: &[Some(VertexBufferLayout {
                array_stride: 8,
                step_mode: VertexStepMode::Vertex,
                attributes: &vertex_attr_array![0 => Float32x2],
            })],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: None,
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        primitive: PrimitiveState {
            topology: PrimitiveTopology::LineList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    pass.set_pipeline(&pipeline);
    pass.set_vertex_buffer(0, buffer.slice(..));
    pass.draw(0..count, 0..1);
    Ok(vertices)
}
